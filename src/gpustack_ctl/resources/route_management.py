"""Model route identity resolution, plugin validation, and CRUD."""

import json
import re
from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any

from ..clients.gpustack_adapter import adapt_client as _adapt
from ..core import control_input as CI
from ..core import errors as E
from ..core import value_utils as VU
from . import route_target_management as RTM
from . import write_workflow as WW
from .write_workflow import require_route_write_scope

_gf, _sg, _ig, _req = WW.gf, WW.sn, WW.in_, WW.req
_G1 = "llm embedding image reranker speech_to_text text_to_speech decision unknown;;id created_at updated_at name targets ready_targets;;lb least-load session-affinity decision-service;;lb lb_mode least-load session-affinity decision-service fallback"
_G2 = "name description categories meta generic_proxy;;enabled health reject max_body_bytes;;fail_open unhealthy_threshold cooldown_ms ramp_ms;;enabled sessionKeys enableOnPathSuffix weight;;enabled providerId modelId decisionModel weight modelSelection"
_CAT_S, _RS_S, _SP_S, _RM_S = (WW.t(x) for x in _G1.split(";;"))
_UF_S, _LB_S, _HL_S, _SA_S, _DS_S = (WW.t(x) for x in _G2.split(";;"))
ALLOWED_MODEL_CATEGORIES, ROUTE_SORTABLE_FIELDS = _CAT_S, _RS_S
SUPPORTED_ROUTE_PLUGINS, CAPABILITY_ROUTE_PLUGINS = _SP_S, _SP_S[1:]
RESERVED_ROUTE_PLUGIN_META_KEYS, _UPD_KEYS = frozenset(_RM_S), _UF_S
_LB_KS, _HL_KS, _SA_KS, _DS_KS = set(_LB_S), set(_HL_S), set(_SA_S), set(_DS_S)
_NAME_RE = re.compile(r"[A-Za-z](?:[A-Za-z0-9_.:-]*[A-Za-z0-9])?")
_E_S = "name=Route name must start with a letter, end with a letter or number, and use only letters, numbers, dots, colons, hyphens or underscores.;;lb_cr=Cannot verify plugins.lb on route creation: a new route has no targets yet, so GPUStack sets lb_mode=null and omits plugins.lb from readback. Create the route first, add targets, then configure plugins.lb with `routes update`.;;lb_up=Cannot verify plugins.lb: this route has no weighted or scoring candidates, so GPUStack sets lb_mode=null and omits plugins.lb from readback.;;dup=Multiple GPUStack routes matched the requested route name.;;fb=Plugin 'fallback' uses `gpustackctl route-targets set-fallback`, not --plugins-json.;;sfx=GPUStack route suffix matched but no route exposed the requested effective_name.;;unv=GPUStack did not provide a verified inference name for this route.;;diff=The route's observed inference name differs from the requested name.;;drift=Route or targets changed before writing; inspect them and retry.;;cons=GPUStack consumption view did not match the selected route identity.;;own=GPUStack did not return the requested route owner identity.;;miss=GPUStack model route response was missing route id.;;fbuf=Only one target may be the fallback.;;upid=route update requires a positive id and at least one field;;nstr=Route --name filter must be a non-empty string.;;emp=Route name cannot be empty.;;nf=GPUStack model route was not found.;;srch=search filter must be a string.;;req_n=Route name is required.;;rid_p=route_id must be a positive integer;;desc=Route description must be a string.;;meta=Route meta must be an object.;;gp=generic_proxy must be a boolean.;;t_arr=targets must be an array.;;t_dup=Target IDs cannot be repeated.;;t_oth=GPUStack target inventory contains another route.;;t_inv=GPUStack target inventory contains an unverified target identity.;;t_bel=Target does not belong to this route.;;no_nm=Route response is missing its required name.;;c_yes=Route creation requires --yes.;;u_yes=Route update requires --yes.;;d_yes=Route deletion requires --yes.;;d_id=route id must be a positive integer;;pl_d=Route plugins must be a JSON object.;;p_hl={p}.health must be an object.;;p_rj={p}.reject must be an object.;;p_rjs={p}.reject.status must be an integer between 400 and 599.;;p_rjm={p}.reject.message must be a string of at most 255 characters.;;p_sk={p}.sessionKeys must be a non-empty array.;;p_skf=Each {p}.sessionKeys entry may only set header or bodyKey.;;p_sk1=Each {p}.sessionKeys entry must set strictly one of header or bodyKey.;;p_sks={p}.sessionKeys {k} must be a non-empty string.;;p_suf={p}.enableOnPathSuffix must be null or an array of non-empty strings.;;p_id={p}.{k} must be null or a positive integer.;;p_id1={p} must set strictly one of providerId or modelId.;;p_dm={p}.decisionModel must be a non-blank string.;;p_mso={p}.modelSelection must be null or an object.;;p_msi={p}.modelSelection.instructions must be null or a string.;;p_msc={p}.modelSelection.criteria must be a non-empty object.;;p_msk={p}.modelSelection.criteria keys must be non-blank strings.;;p_msd={p}.modelSelection.criteria['{mk}'] must be a non-blank description.;;p_uns=Unsupported route plugin '{n}'. Supported plugins: {sup}.;;p_nil=Plugin '{n}' cannot be null when creating a route.;;rj_m=no healthy model instance available;;chat=Route category {c} does not accept POST /v1/chat/completions; {op} was not sent.;;r_meta=Route meta cannot include reserved plugin keys ({r}); use --plugins-json for route plugins.;;rn=model route;;rns=model routes"
_E = WW.emap(_E_S)
_ar, _vr = WW.errs(_E)
_red_route, _MR = WW.scrub_basic, "model_routes"
_LB_R = "route_lb_plugin_readback_unavailable"


def _jeq(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _get_r(adp, rid):
    return adp.get_item_json(_MR, rid, resource_name=_E["rn"])


def validate_categories_filter(
    categories: Sequence[str] | None, *, label: str = "Model"
) -> list[str] | None:
    """Validate optional category filters before issuing management requests."""
    if categories is None:
        return None
    msg = f"Invalid {label} categories."
    _req(isinstance(categories, (list, tuple)), msg)
    d = {"categories": list(categories), "allowed_categories": list(_CAT_S)}
    norm = []
    for item in categories:
        _req(isinstance(item, str) and item in _CAT_S, msg, d=d)
        if item not in norm:
            norm.append(item)
    return norm


def ensure_chat_completions_route_category(
    route: Mapping, route_identity: dict, *, operation: str
) -> None:
    """Reject non-LLM route categories before sending POST /v1/chat/completions."""
    raw = route.get("categories")
    if raw is None and isinstance(route.get("raw"), Mapping):
        raw = route["raw"].get("categories")
    if not isinstance(raw, (list, tuple)):
        return
    cats = [i.strip() for i in raw if isinstance(i, str) and i.strip()]
    if not cats or {"llm", "unknown"} & {c.lower() for c in cats}:
        return
    det = {"reason": "unsupported_route_category", "categories": cats}
    det |= {"supported_categories": ["llm"], "request_count": 0}
    det |= {"remote_consumption_unknown": False, "route": route_identity}
    _req(False, _E["chat"].format(c=", ".join(cats), op=operation), d=det)


def _obs_eff_name(adp, route):
    rid = _ig(route, "id")
    try:
        vis = adp.get_json(f"/v2/my-models/{rid}")
    except (E.APIError, E.DependencyError) as exc:
        sc = exc.details.get("status_code")
        d = {"reason": "consumption_view_unavailable", "error_code": exc.code}
        return None, {**d, "status_code": sc}
    own = _gf(route, "owner_principal_id")
    nm, rn = VU.string_or_none(vis.get("name")), VU.string_or_none(_gf(route, "name"))
    has_sfx = nm.count("/") == 1 and nm.rsplit("/", 1)[-1] == rn if nm else False
    bad_id = type(vis.get("id")) is not int or vis["id"] != rid
    bad_n = not nm or nm.startswith("/") or (nm != rn and not has_sfx)
    bad_o = own is not None and vis.get("owner_principal_id") != own
    rsn = "consumption_identity_mismatch"
    _vr(not (bad_id or bad_n or bad_o), "cons", route_id=rid, reason=rsn)
    return nm, {}


def _infer_effective_name_from_owner(adapter, *, route_name, owner_principal_id):
    if (oid_r := owner_principal_id) is None:
        return None, None

    def _from_org(org):
        if _gf(org, "is_personal") is True:
            return route_name, "personal_principal_owner"
        name = _sg(org, "name")
        if _gf(org, "is_platform") is True or name == "default":
            return route_name, "platform_principal_organization"
        if not name:
            return None, None
        return f"{name}/{route_name}", "owner_principal_organization"

    try:
        pl = adapter.request("GET", "/v2/users/me/organizations").json()
        if isinstance(pl, list):
            for e in pl:
                org = e.get("organization") if isinstance(e, dict) else None
                if isinstance(org, dict) and _gf(org, "id") == oid_r:
                    return _from_org(org)
    except (E.APIError, E.DependencyError, AttributeError, ValueError, TypeError):
        pass
    try:
        owner = adapter.get_json(f"/v2/organizations/{oid_r}")
    except (E.APIError, E.DependencyError):
        return None, None
    d = {"owner_principal_id": oid_r, "source": "owner_principal_organization"}
    d["reason"] = "owner_principal_identity_mismatch"
    _vr(type(_gf(owner, "id")) is int and owner["id"] == oid_r, "own", d=d)
    return _from_org(owner)


def resolve_route_identity(
    client: Any, route_name: str, require_effective_name: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Resolve a route selector and report whether identity matching was verified."""
    adp, req = _adapt(client), VU.string_or_none(route_name, coerce=True)
    _vr(req is not None, "emp")
    warns, lookup, id_ok, warn_code, qname, qsrc = [], req, True, None, None, None
    _inf = _infer_effective_name_from_owner

    def _lookup(name):
        kw = {"resource_name": _E["rns"], "params": {"name": name}, "paginate": True}
        rows = adp.list_items_json(_MR, **kw)
        return [i for i in rows if (_sg(i, "name") or "") == name]

    def _qual(route, rn):
        if obs := _sg(route, "effective_name"):
            return obs, "route_effective_name"
        if vis := _obs_eff_name(adp, route)[0]:
            return vis, "my_model_name"
        oi = _ig(route, "owner_principal_id")
        return _inf(adp, route_name=rn, owner_principal_id=oi)

    def _dup_err(cands, msg=_E["dup"], reason=None):
        d = {"route_name": lookup, "requested_route": req, "candidate_routes": cands}
        d["route_ids"] = [c["route_id"] for c in cands]
        if reason:
            d["reason"] = reason
        _req(False, msg, d=d)

    matches = _lookup(lookup)
    if not matches and "/" in req:
        lookup = req.rsplit("/", 1)[-1]
        s_matches, cands, matches = _lookup(lookup), [], []
        for item in s_matches:
            nm, src = _qual(item, VU.string_or_none(_gf(item, "name")) or lookup)
            cands.append({"route_id": _ig(item, "id"), "effective_name": nm})
            if nm == req:
                matches.append(item)
                if len(matches) == 1:
                    qname, qsrc = nm, src
        if s_matches and not matches:
            hf = any(c["effective_name"] is not None for c in cands)
            rsn = "mismatch" if hf else "unverified"
            _dup_err(cands, _E["sfx"], f"effective_route_name_{rsn}")
        if len(matches) > 1:
            _dup_err(cands)
    _vr(bool(matches), "nf", route_name=req)
    if len(matches) > 1:
        g, q, lk = _ig, _qual, lookup
        cs = [{"route_id": g(x, "id"), "effective_name": q(x, lk)[0]} for x in matches]
        _dup_err(cs)
    route, rid = matches[0], _ig(matches[0], "id")
    _vr(rid is not None, "miss", route_name=lookup)
    eff, req_eff = _sg(route, "effective_name"), req if "/" in req else None
    eff_src = "route_effective_name" if eff else None
    if qname is not None:
        eff, eff_src = qname, qsrc
    if require_effective_name and eff is None:
        eff, obs_det = _obs_eff_name(adp, route)
        if eff is None:
            rn = VU.string_or_none(_gf(route, "name")) or lookup
            oi = _ig(route, "owner_principal_id")
            eff, eff_src = _inf(adp, route_name=rn, owner_principal_id=oi)
        if eff is not None:
            eff_src = eff_src or "my_model_name"
        elif _ig(route, "owner_principal_id") is None:
            eff, eff_src = VU.string_or_none(_gf(route, "name")), "raw_route_name"
        else:
            id_ok, warn_code = False, "effective_route_name_unverified"
            d = {"route_id": rid, **obs_det}
            warns = [VU.render_issue(code=warn_code, message=_E["unv"], details=d)]
    if require_effective_name and eff is not None:
        _vr(not (req_eff and req_eff != eff), "diff", route=req, effective_name=eff)
        id_ok, warn_code = True, None
        warns = [w for w in warns if w["code"] != "effective_route_name_unverified"]
    rc = _gf(route, "categories")
    is_c = isinstance(rc, (list, tuple))
    cats = [i.strip() for i in rc if isinstance(i, str) and i.strip()] if is_c else []
    res = {"id": rid, "name": _sg(route, "name") or lookup, "effective_name": eff}
    res |= {"effective_name_source": eff_src, "requested_name": req}
    res |= {"requested_effective_name": req_eff, "lookup_name": lookup}
    res |= {"identity_verified": id_ok, "identity_warning_code": warn_code}
    res |= {"access_policy": _sg(route, "access_policy"), "categories": cats}
    res["ready_targets"] = _ig(route, "ready_targets")
    res["target_count"] = _ig(route, "targets")
    res["owner_principal_id"], res["raw"] = _ig(route, "owner_principal_id"), route
    return res, warns


def validate_route_plugins(plugins: Any, *, allow_null: bool = True) -> dict[str, Any]:
    """Validate and normalize --plugins-json sections against v2.3.1 plugin contracts."""
    _vr(isinstance(plugins, dict), "pl_d")

    def _vf(c, _k, /, **kw):
        _req(c, _E[_k].format(**kw))

    def _vnstr(val, msg):
        _req(isinstance(val, str) and bool(val.strip()), msg)
        return val

    def _vextra(sec, allowed, pfx):
        if ex := set(sec) - allowed:
            m = f"{pfx} contains unsupported field(s): {', '.join(sorted(ex))}."
            _req(False, m)

    def _vbool(val, pfx, *, allow_none=False):
        s = "null or " if allow_none else ""
        ok = (val is None and allow_none) or type(val) is bool
        _req(ok, f"{pfx} must be {s}a boolean.")
        return val

    def _vpos(val, pfx, *, allow_float=False):
        if val is None:
            return None
        if allow_float:
            ok = type(val) in (int, float) and isfinite(val) and val > 0
            _req(ok, f"{pfx} must be null or a positive finite number.")
        else:
            m = f"{pfx} must be null or a integer >= 1."
            _req(type(val) is int and val >= 1, m)
        return val

    def _val_lb(sec, p, en, _w):
        hl = sec.get("health", {})
        _vf(isinstance(hl, dict), "p_hl", p=p)
        _vextra(hl, _HL_KS, f"{p}.health")
        f_o = _vbool(hl.get("fail_open"), f"{p}.health.fail_open", allow_none=True)
        nh = {"fail_open": f_o}
        nh |= {k: _vpos(hl.get(k), f"{p}.health.{k}") for k in _HL_S[1:]}
        rj = sec.get("reject", {"status": 503, "message": _E["rj_m"]})
        _vf(isinstance(rj, dict), "p_rj", p=p)
        _vextra(rj, {"status", "message"}, f"{p}.reject")
        st, msg = rj.get("status", 503), rj.get("message", _E["rj_m"])
        _vf(type(st) is int and 400 <= st <= 599, "p_rjs", p=p)
        _vf(isinstance(msg, str) and len(msg) <= 255, "p_rjm", p=p)
        mbb = _vpos(sec.get("max_body_bytes"), f"{p}.max_body_bytes")
        rj_o = {"status": st, "message": msg}
        return {"enabled": en, "health": nh, "max_body_bytes": mbb, "reject": rj_o}

    def _val_sa(sec, p, en, w):
        rk = sec.get("sessionKeys")
        _vf(isinstance(rk, list) and bool(rk), "p_sk", p=p)
        nkeys = []
        for item in rk:
            ok_i = isinstance(item, dict) and not (set(item) - {"header", "bodyKey"})
            _vf(ok_i, "p_skf", p=p)
            h, bk = item.get("header"), item.get("bodyKey")
            _vf((h is None) != (bk is None), "p_sk1", p=p)
            k, v = ("header", h) if h is not None else ("bodyKey", bk)
            nkeys.append({k: _vnstr(v, _E["p_sks"].format(p=p, k=k))})
        sfx = sec.get("enableOnPathSuffix")
        ok_s = sfx is None
        if isinstance(sfx, list):
            ok_s = all(isinstance(i, str) and i.strip() for i in sfx)
        _vf(ok_s, "p_suf", p=p)
        sf = list(sfx) if sfx is not None else None
        out = {"enabled": en, "sessionKeys": nkeys, "enableOnPathSuffix": sf}
        return out if w is None else {**out, "weight": w}

    def _val_ds(sec, p, en, w):
        pid, mid = sec.get("providerId"), sec.get("modelId")
        for k, val in (("providerId", pid), ("modelId", mid)):
            _vf(val is None or (type(val) is int and val > 0), "p_id", p=p, k=k)
        _vf((pid is None) != (mid is None), "p_id1", p=p)
        dm, nsel = _vnstr(sec.get("decisionModel"), _E["p_dm"].format(p=p)), None
        if (ms := sec.get("modelSelection")) is not None:
            _vf(isinstance(ms, dict), "p_mso", p=p)
            _vextra(ms, {"instructions", "criteria"}, f"{p}.modelSelection")
            inst, crit = ms.get("instructions"), ms.get("criteria")
            _vf(inst is None or isinstance(inst, str), "p_msi", p=p)
            _vf(isinstance(crit, dict) and bool(crit), "p_msc", p=p)
            ncrit = {}
            for mk, desc in crit.items():
                _vnstr(mk, _E["p_msk"].format(p=p))
                ncrit[mk] = _vnstr(desc, _E["p_msd"].format(p=p, mk=mk))
            nsel = {"criteria": ncrit}
            if inst is not None:
                nsel["instructions"] = inst
        out = {"enabled": en, "decisionModel": dm.strip()}
        for k, v in (("providerId", pid), ("modelId", mid), ("modelSelection", nsel)):
            if v is not None:
                out[k] = v
        return out if w is None else {**out, "weight": w}

    ll_k = {"enabled", "weight"}
    specs = {"lb": (_LB_KS, 0, _val_lb), "least-load": (ll_k, 1, None)}
    specs["session-affinity"] = (_SA_KS, 1, _val_sa)
    specs["decision-service"] = (_DS_KS, 1, _val_ds)
    norm: dict[str, Any] = {}
    for name, sec in plugins.items():
        if name == "fallback":
            _vr(False, "fb", True, reason="route_plugin_unsupported", plugin="fallback")
        if name not in SUPPORTED_ROUTE_PLUGINS:
            m = _E["p_uns"].format(n=name, sup=", ".join(SUPPORTED_ROUTE_PLUGINS))
            _req(False, m, True, reason="route_plugin_unsupported", plugin=name)
        if sec is None:
            d_n = {"reason": "route_plugin_null_on_create", "plugin": name}
            _req(allow_null, _E["p_nil"].format(n=name), True, d=d_n)
            norm[name] = None
            continue
        sfx = " or null." if allow_null else "."
        _req(isinstance(sec, dict), f"plugins.{name} must be an object{sfx}")
        ks, has_w, fn = specs[name]
        p = f"plugins.{name}"
        _vextra(sec, ks, p)
        en = _vbool(sec.get("enabled", True), f"{p}.enabled")
        w = _vpos(sec.get("weight"), f"{p}.weight", allow_float=True) if has_w else None
        ll_v = {"enabled": en} if w is None else {"enabled": en, "weight": w}
        norm[name] = fn(sec, p, en, w) if fn else ll_v
    return norm


def _derive_expected_lb_mode(targets, eff_plugins):
    if not (cands := [t for t in targets if not t.get("fallback_status_codes")]):
        return None
    caps_on = False
    for n, s in eff_plugins.items():
        if not isinstance(s, dict) or s.get("enabled") is False:
            continue
        is_ds = n == "decision-service" and s.get("modelSelection") is not None
        if n in ("least-load", "session-affinity") or is_ds:
            caps_on = True
            break
    ws = [t.get("weight") or 0 for t in cands]
    if all(w == 0 for w in ws):
        return "scoring" if caps_on else None
    return "weighted" if all(w > 0 for w in ws) else "invalid"


def _num_eq(ow, ew):
    if ew is None:
        return ow is None
    return type(ow) in (int, float) and isfinite(ow) and float(ow) == float(ew)


def _sa_matches(obs, exp):
    bad = (set(obs) - _SA_KS) or type(obs.get("enabled")) is not bool
    bad = bad or obs.get("enabled") != exp.get("enabled")
    bad = bad or obs.get("enableOnPathSuffix") != exp.get("enableOnPathSuffix")
    ok, ek = obs.get("sessionKeys"), exp.get("sessionKeys")
    if bad or not (isinstance(ok, list) and isinstance(ek, list)) or len(ok) != len(ek):
        return False
    for oi, ei in zip(ok, ek, strict=True):
        if not isinstance(oi, dict) or (set(oi) - {"header", "bodyKey"}):
            return False
        o_nz = {k: v for k, v in oi.items() if v is not None}
        e_nz = {k: v for k, v in ei.items() if v is not None}
        if o_nz != e_nz:
            return False
    return _num_eq(obs.get("weight"), exp.get("weight"))


def _plugins_match(observed, expected):
    obs = {} if observed is None else observed
    exp = {} if expected is None else expected
    if not isinstance(obs, dict) or not isinstance(exp, dict) or set(obs) != set(exp):
        return False

    def _cap_eq(o, e):
        o_r = {k: v for k, v in o.items() if k != "weight"}
        e_r = {k: v for k, v in e.items() if k != "weight"}
        return _num_eq(o.get("weight"), e.get("weight")) and _jeq(o_r, e_r)

    pm = {"session-affinity": _sa_matches, "least-load": _cap_eq}
    pm["decision-service"] = _cap_eq
    for name, esec in exp.items():
        osec = obs.get(name)
        if not isinstance(osec, dict) or not isinstance(esec, dict):
            return False
        if name == "lb":
            ec, oc = esec.get("config"), osec.get("config")
            bk = bool(set(osec) - {"mode", "config"})
            bm = osec.get("mode") != esec.get("mode") or (ec is None) != (oc is None)
            if bk or bm or (ec is not None and not _jeq(oc, ec)):
                return False
        eq_fn = pm.get(name) or (None if name in SUPPORTED_ROUTE_PLUGINS else _jeq)
        if eq_fn and not eq_fn(osec, esec):
            return False
    return True


def _validate_fields(fields):
    if (name := fields.get("name")) is not None:
        _vr(isinstance(name, str) and bool(_NAME_RE.fullmatch(name)), "name")
    _vr((desc := fields.get("description")) is None or isinstance(desc, str), "desc")
    if (meta := fields.get("meta")) is not None:
        _vr(isinstance(meta, dict), "meta")
        if res := sorted(set(meta) & RESERVED_ROUTE_PLUGIN_META_KEYS):
            m = _E["r_meta"].format(r=", ".join(res))
            _req(False, m, True, reason="route_meta_reserved_plugin_keys", fields=res)
    _vr((gp := fields.get("generic_proxy")) is None or type(gp) is bool, "gp")
    if fields.get("categories") is not None:
        validate_categories_filter(fields["categories"], label="Route")


def _rf_matches(key, obs, exp):
    if key == "meta" and ((exp == {} and obs is None) or (exp is None and obs == {})):
        return True
    return _jeq(obs, exp)


def list_routes(client: Any, **opts: Any) -> dict[str, Any]:
    """List visible model routes with optional filters and sorting."""
    name, search = opts.get("name"), opts.get("search")
    ok_n = name is None or (isinstance(name, str) and bool(name.strip()))
    _vr(ok_n, "nstr", True, field="name")
    _vr(search is None or isinstance(search, str), "srch", True, field="search")
    ncats = validate_categories_filter(opts.get("categories"), label="Route")
    sb_k = {"allowed_fields": ROUTE_SORTABLE_FIELDS, "resource_label": "routes"}
    params: dict[str, Any] = {}
    for k, v in (("search", search), ("name", name)):
        if isinstance(v, str) and v.strip():
            params[k] = v.strip()
    if ncats:
        params["categories"] = ncats
    if (sb := CI.validate_sort_by(opts.get("sort_by"), **sb_k)) is not None:
        params["sort_by"] = sb
    kw = {"resource_name": _E["rns"], "params": params or None, "paginate": True}
    safe = [_red_route(i) for i in _adapt(client).list_items_json(_MR, **kw)]
    return {"items": safe, "count": len(safe)}


def get_route(client: Any, *, route_id: int) -> dict[str, Any]:
    """Retrieve one model route by positive ID."""
    if not isinstance(route_id, int) or route_id <= 0:
        raise ValueError(_E["rid_p"])
    return _red_route(_get_r(_adapt(client), route_id))


def create_route(client: Any, **opts: Any) -> dict[str, Any]:
    """Create a model route and verify the readback matches the requested configuration."""
    _vr(bool(opts.get("name")), "req_n")
    payload = {k: opts[k] for k in _UPD_KEYS if opts.get(k) is not None}
    _validate_fields(payload)
    norm_p = None
    if (plugins := opts.get("plugins")) is not None:
        norm_p = validate_route_plugins(plugins, allow_null=False)
        _vr("lb" not in norm_p, "lb_cr", True, reason=_LB_R, plugin="lb")
        payload["plugins"] = norm_p
    if opts.get("dry_run"):
        return WW.dry_p("routes create", "POST", "/v2/model-routes", payload)
    if not opts.get("yes"):
        d = {"operation": "create", "resource": _E["rn"]}
        raise E.UserActionRequiredError(_E["c_yes"], details=d)
    adp = _adapt(client)
    ident = adp.connection_identity()

    def _verify(obs, created):
        req_org = ident.get("requested_organization_id")
        o_own, c_own = obs.get("owner_principal_id"), created.get("owner_principal_id")
        if req_org is not None and not WW.org_matches(req_org, o_own):
            return False
        p_ok = True
        if norm_p is not None:
            p_ok = _plugins_match(obs.get("plugins"), norm_p or None)
            p_ok = p_ok and obs.get("lb_mode") is None
        same_t = type(o_own) is type(c_own) and o_own == c_own
        own_ok = "owner_principal_id" not in created or same_t
        for k, v in payload.items():
            if k != "plugins" and not _rf_matches(k, obs.get(k), v):
                return False
        return own_ok and p_ok

    kw = {"operation": "routes create", "intent": payload, "identify": lambda r: r}
    kw |= {"context": {**(opts.get("context") or {}), **ident}, "verify": _verify}
    kw["write"] = lambda: adp.request("POST", "/v2/model-routes", json_payload=payload)
    kw["observe"] = lambda i: _get_r(adp, i)
    return _red_route(WW.run_creation(**kw))


def validate_route_update_inputs(**opts: Any) -> tuple[dict[str, Any], list | None]:
    """Validate local route update fields, plugins, and targets before remote requests."""
    rid = opts.get("route_id")
    no_f = all(opts.get(k) is None for k in (*_UPD_KEYS, "targets", "plugins"))
    _vr(not ((rid is not None and rid <= 0) or no_f), "upid")
    payload = {k: opts[k] for k in _UPD_KEYS if opts.get(k) is not None}
    _validate_fields(payload)
    if opts.get("plugins") is not None:
        validate_route_plugins(opts["plugins"], allow_null=True)
    if (vt := opts.get("targets")) is not None:
        _vr(isinstance(vt, list), "t_arr")
        vt = [RTM.validate_target(t, allow_id=True) for t in vt]
        ids = [t["id"] for t in vt if "id" in t]
        _vr(len(ids) == len(set(ids)), "t_dup")
        _vr(sum(t["fallback_status_codes"] is not None for t in vt) <= 1, "fbuf")
    return payload, vt


def update_route(client: Any, *, route_id: int, **opts: Any) -> dict[str, Any]:
    """Update one model route, validating targets, plugins, and org scope."""
    payload, targets = validate_route_update_inputs(route_id=route_id, **opts)
    plugins, yes = opts.get("plugins"), opts.get("yes", False)
    url, dry_run = opts.get("url", ""), opts.get("dry_run", False)
    norm_p = None
    if plugins is not None:
        norm_p = validate_route_plugins(plugins, allow_null=True)
    WW.chk_yes(dry_run, yes, _E["u_yes"])
    adp, mf = _adapt(client), RTM.target_field_matches
    cur = _get_r(adp, route_id)
    require_route_write_scope(adp, cur, route_id=route_id)

    def _target_snap():
        items = RTM.list_targets(adp, route_id=route_id)["items"]
        _vr(
            not any(WW.pos_id(t.get("route_id")) != route_id for t in items),
            "t_oth",
            True,
        )
        _vr(
            all(WW.pos_id(t.get("id")) is not None for t in items),
            "t_inv",
            True,
            reason="target_identity_unverified",
        )
        rows = [{k: t.get(k) for k in ("id", *RTM.TARGET_FIELDS)} for t in items]
        return sorted(rows, key=lambda t: t["id"])

    def _snaps_match(b, a):
        if len(b) != len(a):
            return False
        for lf, rt in zip(b, a, strict=True):
            if set(lf) != set(rt) or not all(mf(k, rt.get(k), lf.get(k)) for k in lf):
                return False
        return True

    before = _target_snap()
    base_e = {k: cur.get(k) for k in (*_UPD_KEYS, "owner_principal_id")}
    exp_route, payload = {**base_e, **payload}, {"name": cur.get("name"), **payload}
    _validate_fields(payload)
    _vr(bool(payload["name"]), "no_nm")
    t_given = targets is not None
    if not t_given and payload["name"] != cur.get("name"):
        targets = [RTM.validate_target(t, allow_id=True) for t in before]
    if targets is not None:
        b_ids = {t["id"] for t in before}
        for t in targets:
            d_t = {"id": t.get("id"), "route_id": route_id}
            _vr("id" not in t or t["id"] in b_ids, "t_bel", d=d_t)
            RTM.target_relationship(adp, cur, t)
        payload["targets"] = targets
    exp_targets = before if targets is None else targets
    cur_p = dict(cur["plugins"]) if isinstance(cur.get("plugins"), dict) else {}
    cur_lb = cur_p.get("lb")
    eff_lb_cfg = cur_lb.get("config") if isinstance(cur_lb, dict) else None
    eff_caps = {k: v for k, v in cur_p.items() if k != "lb"}
    if norm_p is not None:
        for pn, sec in norm_p.items():
            if pn == "lb":
                eff_lb_cfg = sec
            elif sec is None:
                eff_caps.pop(pn, None)
            else:
                eff_caps[pn] = sec
        payload["plugins"] = norm_p
    if norm_p is not None or t_given:
        exp_lb = _derive_expected_lb_mode(exp_targets, eff_caps)
        bad_lb = norm_p is not None and norm_p.get("lb") is not None and exp_lb is None
        _vr(not bad_lb, "lb_up", True, reason=_LB_R, plugin="lb")
        pmap = dict(eff_caps)
        if exp_lb is not None:
            lb_c = {"config": eff_lb_cfg} if eff_lb_cfg is not None else {}
            pmap["lb"] = {"mode": exp_lb, **lb_c}
        exp_p: dict[str, Any] | None = pmap or None
    else:
        exp_lb, exp_p = cur.get("lb_mode"), cur_p or None
    if dry_run:
        b_raw = {**cur, "plugins": cur.get("plugins"), "lb_mode": cur.get("lb_mode")}
        b_raw["targets"] = before
        a_raw = {**cur, **exp_route, "plugins": exp_p, "lb_mode": exp_lb}
        a_raw["targets"] = exp_targets
        a_pub = {**cur, **exp_route, "target_items": exp_targets}
        if "plugins" in cur or exp_p is not None:
            a_pub["plugins"] = exp_p
        if "lb_mode" in cur or exp_lb is not None:
            a_pub["lb_mode"] = exp_lb

        def _eq(f, rb, ra):
            if f == "targets":
                return _snaps_match(rb, ra)
            if f == "plugins":
                return _plugins_match(rb, ra)
            return rb == ra if f == "lb_mode" else _rf_matches(f, rb, ra)

        pb, pa = _red_route({**cur, "target_items": before}), _red_route(a_pub)
        flds = (*_UPD_KEYS, "plugins", "lb_mode", "targets")
        return WW.dry_upd("routes update", route_id, b_raw, a_raw, flds, pb, _eq, pa)

    def _recheck():
        lat = _get_r(adp, route_id)
        require_route_write_scope(adp, lat, route_id=route_id)
        bad_f = any(not _rf_matches(k, lat.get(k), cur.get(k)) for k in exp_route)
        bad_p = not _plugins_match(lat.get("plugins"), cur.get("plugins"))
        bad_p = bad_p or lat.get("lb_mode") != cur.get("lb_mode")
        _vr(not (bad_f or bad_p or not _snaps_match(before, _target_snap())), "drift")

    def _verify(obs):
        if not WW.same_id(obs, route_id):
            return False
        ok_f = all(_rf_matches(k, obs.get(k), v) for k, v in exp_route.items())
        ok_p = _plugins_match(obs.get("plugins"), exp_p)
        if not (ok_f and ok_p and obs.get("lb_mode") == exp_lb):
            return False
        r = list(obs["target_items"])
        for t in exp_targets:
            ts = t.items()
            hit = next((x for x in r if all(mf(k, x.get(k), v) for k, v in ts)), None)
            if hit is None:
                return False
            r.remove(hit)
        return not r

    def _w():
        return adp.update_item_json(_MR, route_id, payload, resource_name=_E["rn"])

    chg, ts = _red_route({"fields": payload, "targets_before": before}), _target_snap
    rwk = {"obs": lambda: {**_get_r(adp, route_id), "target_items": ts()}}
    rwk |= {"ver": _verify, "bw": _recheck, "yes": yes, "url": url}
    return _red_route(WW.rw("routes update", "routes", route_id, chg, _w, **rwk))


def delete_route(
    client: Any,
    *,
    route_id: int,
    yes: bool = False,
    dry_run: bool = False,
    url: str = "",
) -> dict:
    """Delete one model route and observe its removal."""
    _vr(route_id > 0, "d_id")
    WW.chk_yes(dry_run, yes, _E["d_yes"])
    adp = _adapt(client)
    if adp.requested_organization_id() is not None:
        require_route_write_scope(adp, _get_r(adp, route_id), route_id=route_id)
    p = f"/v2/model-routes/{route_id}"
    if dry_run:
        return WW.dry_p("routes delete", "DELETE", p, None, route_id)
    kw: dict[str, Any] = {"resource": "routes", "item_id": route_id, "url": url}
    kw["write"] = lambda: adp.delete_item(_MR, route_id, resource_name=_E["rn"])
    kw["observe"] = lambda: WW.observe_deleted(
        adp, resource="model-routes", item_id=route_id
    )
    return WW.run_delete(**kw)
