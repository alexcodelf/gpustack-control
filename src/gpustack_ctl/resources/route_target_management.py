"""Model route target CRUD, validation, and fallback management."""

import json
import re
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from ..clients.gpustack_adapter import adapt_client as _adapt
from ..core import control_input as CI
from ..core import errors as E
from ..core import read_deadline as _DL
from ..core import value_utils as VU
from . import write_workflow as WW

ReadDeadlineExpired, bounded_read = _DL.ReadDeadlineExpired, _DL.bounded_read
validate_read_deadline_runtime = _DL.validate_read_deadline_runtime
_G1 = "model_id provider_id overridden_model_name weight max_running_requests fallback_status_codes;;id created_at updated_at name weight state;;created_at updated_at deleted_at state;;id route_id owner_principal_id created_at route_name"
_PARTS = [WW.t(s) for s in _G1.split(";;")]
TARGET_FIELDS, ROUTE_TARGET_SORTABLE_FIELDS, _VOL, _ID_KS = _PARTS
_LORA_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*:[A-Za-z0-9_.:-]*[A-Za-z0-9]")
_E_S = "fb_put=PUT /v2/model-route-targets/{id} ignores fallback_status_codes; use `gpustackctl route-targets set-fallback` instead.;;ds=ModelProvider {lid} is a decision service (gpustack-lb-typesafe) and cannot serve as a route target.;;mr=Target max_running_requests must be null or a non-negative integer.;;lora=Local target overridden_model_name must be <base_model_name>:<lora_name>.;;rid=GPUStack returned a different route identity than requested; no write was sent.;;chg=Target configuration or identity changed before writing; inspect it before a new operation.;;miss=Route target inventory has missing or conflicting identities.;;drift=Route targets changed before writing; inspect them again.;;rel=Parent route metadata was not loaded for target relationship check.;;belong=route target does not belong to the specified route;;no_rid=Target has no reliable route identity.;;pair=Target requires exactly one model_id or provider_id.;;ids=Target IDs must be positive integers.;;wt=Target weight must be a non-negative integer.;;onm=overridden_model_name must be a non-empty string.;;p_onm=Provider targets require overridden_model_name.;;supp=Target must contain only supported writable fields.;;codes=fallback_status_codes must contain only 4xx or 5xx.;;u_supp=Route target update requires explicit supported changes.;;u_id=Target response is missing a verifiable identity.;;t_id=Target resource identity does not match.;;p_mod=Provider does not expose the requested model.;;m_own=Target model owner disagrees with route owner.;;p_own=Target provider owner disagrees with route owner.;;fb_m=Route-wide fallback effects did not match.;;to=Target observation exceeded its 10 second limit.;;pf_to=Fallback preflight exceeded its observation budget.;;ob_to=Fallback observation exceeded its budget.;;pw_to=Fallback prewrite observation exceeded its budget.;;nf=GPUStack model route target was not found;;tid=target id must be a positive integer;;rid_p=route id must be a positive integer;;u_y=Route target update requires --yes.;;d_y=Route target deletion requires --yes.;;f_y=Setting fallback requires --yes.;;fb_b=fallback status codes must be 4xx or 5xx;;rn=model route target;;rns=model route targets;;mp=model provider"
_E = WW.emap(_E_S)
_MRT, _RTG, _TOC = "model_route_targets", "route-targets", "target_observation_timeout"
_TO_D = {"reason": "observation_timeout"}
_OP_U, _OP_F = "route-targets update", "route-targets set-fallback"
_req, _pos, _rt = WW.req, WW.pos, WW.scrub_basic
_ar, _vr = WW.errs(_E)


def normalize_fallback_codes(value: Any) -> Any:
    """Sort and deduplicate string fallback status code lists."""
    if isinstance(value, list) and all(isinstance(i, str) for i in value):
        return sorted(set(value))
    return value


def target_field_matches(key: str, observed: Any, expected: Any) -> bool:
    """Compare a route target field while normalizing fallback code order."""
    if key == "fallback_status_codes":
        observed = normalize_fallback_codes(observed)
        expected = normalize_fallback_codes(expected)
    return type(observed) is type(expected) and observed == expected


def _parent_scope(adp, rid, *, check_id=False):
    route = adp.get_item_json("model_routes", rid, resource_name="model route")
    if check_id and not WW.same_id(route, rid):
        d = {"reason": "route_identity_mismatch", "requested_route_id": rid}
        _vr(False, "rid", True, d={**d, "observed_route_id": route.get("id")})
    if not check_id or adp.requested_organization_id() is not None:
        WW.require_route_write_scope(adp, route, route_id=rid)
    return route


def _bad_codes(c):
    ok = isinstance(c, list) and c and all(x in ("4xx", "5xx") for x in c)
    return c is not None and not ok


def _check_fields(p, *, partial):
    if not partial or ("model_id" in p and "provider_id" in p):
        _vr((p.get("model_id") is None) != (p.get("provider_id") is None), "pair")
    fs = ("model_id", "provider_id") if partial else ("id", "model_id", "provider_id")
    for f in fs:
        if (val := p.get(f)) is not None:
            _pos(val, _E["ids"], field=f)
    if not partial or "weight" in p:
        _vr(type(w := p.get("weight", 0)) is int and w >= 0, "wt")
    mr = p.get("max_running_requests")
    if (not partial or "max_running_requests" in p) and mr is not None:
        _vr(type(mr) is int and mr >= 0, "mr", field="max_running_requests")
    if not partial or "overridden_model_name" in p:
        if (nm := p.get("overridden_model_name")) is not None:
            _vr(isinstance(nm, str) and bool(nm.strip()), "onm")
        if not partial and p.get("provider_id") is not None:
            _vr(nm is not None, "p_onm")
        if p.get("model_id") is not None and nm is not None:
            _vr(bool(_LORA_RE.fullmatch(nm)), "lora")


def validate_target(payload: dict[str, Any], *, allow_id: bool = False) -> dict:
    """Normalize writable fields without passing unknown keys upstream."""
    allowed = set(TARGET_FIELDS) | ({"id"} if allow_id else set())
    _vr(isinstance(payload, dict) and not (set(payload) - allowed), "supp")
    _check_fields(payload, partial=False)
    fb = payload.get("fallback_status_codes")
    _vr(not _bad_codes(fb), "codes")
    norm = {k: payload[k] for k in TARGET_FIELDS if k in payload}
    norm["weight"] = payload.get("weight", 0)
    norm["fallback_status_codes"] = sorted(set(fb)) if fb is not None else None
    if allow_id and "id" in payload:
        norm["id"] = payload["id"]
    return norm


def list_targets(client: Any, *, route_id: int | None = None, **opts: Any) -> dict:
    """List route targets with optional route filter and sorting."""
    prm: dict[str, Any] = {}
    for k in ("route_id", "model_id", "provider_id"):
        if (v := route_id if k == "route_id" else opts.get(k)) is not None:
            _pos(v, f"{k} must be a positive integer", True, field=k)
            prm[k] = v
    for k in ("route_name", "name", "search"):
        if (v := opts.get(k)) is not None:
            _req(isinstance(v, str), f"{k} filter must be a string.", True, field=k)
            if n := VU.string_or_none(v):
                prm[k] = n
    sk = {"allowed_fields": ROUTE_TARGET_SORTABLE_FIELDS}
    sk["resource_label"] = "route targets"
    if (sb := CI.validate_sort_by(opts.get("sort_by"), **sk)) is not None:
        prm["sort_by"] = sb
    kw = {"resource_name": _E["rns"], "params": prm or None, "paginate": True}
    items = [_rt(i) for i in _adapt(client).list_items_json(_MRT, **kw)]
    return {"items": items, "count": len(items)}


def get_target(client: Any, target_id: int) -> dict[str, Any]:
    """Retrieve one model route target by positive ID."""
    _pos(target_id, _E["tid"])
    for item in list_targets(client)["items"]:
        if WW.same_id(item, target_id):
            return item
    _req(False, _E["nf"], target_id=target_id)
    raise AssertionError("unreachable")


def _owner_matches(p_own: Any, t_own: Any, *, allow_platform_target: bool) -> bool:
    if p_own is None:
        return t_own is None
    p_id = WW.pos_id(p_own)
    if p_id is None:
        return False
    if t_own is None:
        return allow_platform_target
    t_id = WW.pos_id(t_own)
    return t_id is not None and t_id == p_id


def target_relationship(adapter: Any, parent: Any, target: Any) -> None:
    """Reject targets pointing at unknown entities, different orgs, or decision models."""
    rid, p_own = WW.gf(parent, "id"), WW.gf(parent, "owner_principal_id")
    mid, pid = target.get("model_id"), target.get("provider_id")
    if mid is not None:
        mod = adapter.get_item("models", mid, resource_name="model")
        if WW.pos_id(WW.gf(mod, "id")) != mid:
            d = {"reason": "target_identity_mismatch", "model_id": mid}
            _vr(False, "t_id", True, d=d)
        m_own = WW.gf(mod, "owner_principal_id")
        if not _owner_matches(p_own, m_own, allow_platform_target=False):
            _vr(False, "m_own", True, d={"route_id": rid, "model_id": mid})
    if pid is not None:
        prov = adapter.get_item_json("model_providers", pid, resource_name=_E["mp"])
        if WW.pos_id(WW.gf(prov, "id")) != pid:
            d = {"reason": "target_identity_mismatch", "provider_id": pid}
            _vr(False, "t_id", True, d=d)
        p_m_own = WW.gf(prov, "owner_principal_id")
        if not _owner_matches(p_own, p_m_own, allow_platform_target=True):
            _vr(False, "p_own", True, d={"route_id": rid, "provider_id": pid})
        cfg = WW.gf(prov, "config")
        if (
            isinstance(cfg, dict)
            and str(cfg.get("type") or "") == "gpustack-lb-typesafe"
        ):
            lid = WW.gf(prov, "name") or pid
            d = {
                "reason": "provider_decision_service_unsupported",
                "provider_id": pid,
            }
            _req(False, _E["ds"].format(lid=lid), True, d=d)
        raw_models = WW.gf(prov, "models")
        exposed = (
            {
                n
                for m in raw_models
                if isinstance(m, Mapping) and isinstance(n := m.get("name"), str) and n
            }
            if isinstance(raw_models, (list, tuple))
            else set()
        )
        ov = target.get("overridden_model_name")
        if not isinstance(ov, str) or not ov.strip() or ov not in exposed:
            d = {
                "reason": "provider_model_not_exposed",
                "provider_id": pid,
                "overridden_model_name": ov,
            }
            _vr(False, "p_mod", True, d=d)


def _rtgt(adp, tid):
    return WW.bread(bounded_read, lambda: get_target(adp, tid), _E["to"], code=_TOC)


def update_target(client: Any, target_id: int, payload: Any, yes: bool, **opts) -> dict:
    """Update one route target and verify configuration; no-op is never written."""
    route_id, url = opts.get("route_id"), opts.get("url", "")
    dry_run, mf = opts.get("dry_run", False), target_field_matches
    _pos(target_id, _E["tid"])
    if isinstance(payload, dict) and "fallback_status_codes" in payload:
        r_fb = "fallback_status_codes_use_set_fallback"
        _vr(False, "fb_put", True, field="fallback_status_codes", reason=r_fb)
    ok_p = isinstance(payload, dict) and bool(payload)
    _vr(ok_p and not (set(payload) - set(TARGET_FIELDS)), "u_supp")
    if route_id is not None:
        _pos(route_id, _E["rid_p"])
    _check_fields(payload, partial=True)
    WW.chk_yes(dry_run, yes, _E["u_y"])
    validate_read_deadline_runtime()
    adp = _adapt(client)
    cur = _rtgt(adp, target_id)
    _vr(WW.same_id(cur, target_id) and WW.pos_id(cur.get("route_id")), "u_id")
    if route_id is not None:
        _vr(cur["route_id"] == route_id, "belong")
    rel_ks = ("model_id", "provider_id", "overridden_model_name")
    needs_rel = any(k in payload for k in rel_ks)
    need_p = adp.requested_organization_id() is not None or needs_rel
    parent = _parent_scope(adp, cur["route_id"], check_id=True) if need_p else None
    merged = {f: cur.get(f) for f in TARGET_FIELDS}
    merged["weight"] = 0 if merged.get("weight") is None else merged["weight"]
    for ch, clr in (("provider_id", "model_id"), ("model_id", "provider_id")):
        if payload.get(ch) is not None:
            sw, merged[clr] = cur.get(clr) is not None, None
            if sw and "overridden_model_name" not in payload:
                merged["overridden_model_name"] = None
            break
    merged = validate_target({**merged, **payload})
    if needs_rel:
        _vr(parent is not None, "rel", True)
        target_relationship(adp, parent, merged)
    verif = {"configuration": "unknown", "runtime": "not_checked"}
    if dry_run:
        df = {f for f in TARGET_FIELDS if not mf(f, cur.get(f), merged.get(f))}
        chgs = sorted(set(payload) | df)
        return WW.dry_upd(_OP_U, target_id, cur, {**cur, **merged}, chgs, _rt, mf)
    if all(mf(k, cur.get(k), merged.get(k)) for k in set(payload) | set(rel_ks)):
        res = {"operation": _OP_U, "resource": _rt(cur), "phase": "no_changes"}
        res |= {"request_outcome": "not_sent", "observation": {"status": "verified"}}
        return {**res, "verification": {**verif, "configuration": "matched"}}
    ident = {k: cur[k] for k in _ID_KS if k in cur}
    before = {k: cur.get(k) for k in (*TARGET_FIELDS, *ident)}

    def _matches(obs, exp):
        ok = isinstance(obs, dict)
        return ok and all(mf(k, obs.get(k), v) for k, v in exp.items())

    def _recheck():
        _vr(_matches(_rtgt(adp, target_id), before), "chg", reason="target_changed")
        if adp.requested_organization_id() is not None:
            _parent_scope(adp, cur["route_id"])

    def _verify(obs):
        ok = _matches(obs, {**merged, **ident})
        verif["configuration"] = "matched" if ok else "mismatched"
        return ok

    def _w():
        return adp.update_item_json(_MRT, target_id, merged, resource_name=_E["rn"])

    rwk = {"obs": lambda: _rtgt(adp, target_id), "ver": _verify, "bw": _recheck}
    rwk |= {"yes": yes, "url": url}
    try:
        res = WW.rw(_OP_U, _RTG, target_id, _rt(payload), _w, **rwk)
    except E.CLIError as err:
        err.data = _rt({**err.data, "verification": verif})
        raise
    res.update(phase="complete", request_outcome="succeeded", verification=verif)
    return _rt(res)


def delete_target(client: Any, target_id: int, yes: bool = False, **kw_o: Any) -> dict:
    """Delete one model route target after optional scope verification."""
    dry_run = kw_o.get("dry_run", False)
    WW.chk_yes(dry_run, yes, _E["d_y"])
    adp, rid = _adapt(client), None
    if adp.requested_organization_id() is not None:
        rid = _pos(get_target(adp, target_id).get("route_id"), _E["no_rid"])
        _parent_scope(adp, rid)
    path = f"/v2/model-route-targets/{target_id}"
    if dry_run:
        return WW.dry_p("route-targets delete", "DELETE", path, None, target_id)
    kw: dict[str, Any] = {
        "resource": _RTG,
        "item_id": target_id,
        "url": kw_o.get("url", ""),
    }
    if rid is not None:
        kw["before_write"] = lambda: _parent_scope(adp, rid)
    kw["write"] = lambda: adp.delete_item(_MRT, target_id, resource_name=_E["rn"])

    def _obs():
        rows = list_targets(adp)["items"]
        if any(WW.pos_id(WW.gf(i, "id")) is None for i in rows):
            raise E.DependencyError(_E["miss"])
        return {"deleted": all(not WW.same_id(i, target_id) for i in rows)}

    return WW.run_delete(**kw, observe=_obs)


def _snap(adp, rid, tid, dst):
    kw = {"resource_name": _E["rns"], "params": {"route_id": rid}, "paginate": True}
    adp.list_items_json(_MRT, **kw, on_page=lambda items: dst.extend(deepcopy(items)))
    ids = [t.get("id") for t in dst]
    bad_i = any(WW.pos_id(i) is None for i in ids) or len(ids) != len(set(ids))
    bad_r = any(type(t.get("route_id")) is not int or t["route_id"] != rid for t in dst)
    _vr(not (bad_i or bad_r or tid not in ids), "miss")
    return sorted(dst, key=lambda t: t["id"])


def _cfg(items):
    rows = []
    for t in sorted(items, key=lambda x: x["id"]):
        row = {k: v for k, v in t.items() if k not in _VOL}
        fb = t.get("fallback_status_codes")
        row["fallback_status_codes"] = normalize_fallback_codes(fb)
        rows.append(row)
    return json.dumps(rows, sort_keys=True)


def set_fallback(client: Any, target_id: int, codes: Any, yes: bool, **opts) -> dict:
    """Assign or clear route-wide fallback status codes on one target."""
    url, dry_run = opts.get("url", ""), opts.get("dry_run", False)
    _req(WW.pos_id(target_id) is not None and not _bad_codes(codes), _E["fb_b"])
    des = sorted(set(codes)) if codes is not None else None
    path = f"/v2/model-route-targets/{target_id}/set-fallback"
    if dry_run:
        return WW.dry_p(_OP_F, "POST", path, {"fallback_status_codes": des}, target_id)
    WW.chk_yes(False, yes, _E["f_y"])
    adp = _adapt(client)
    ev: dict[str, Any] = {"id": target_id, "phase": "preflight"}
    ev |= {"request_outcome": "not_sent", "observed_before": [], "observed_targets": []}
    ev["observation"] = {"status": "not_requested"}

    def _preflight():
        rid = _pos(get_target(adp, target_id).get("route_id"), _E["no_rid"])
        if adp.requested_organization_id() is not None:
            _parent_scope(adp, rid)
        ev["route_id"] = rid
        return _snap(adp, rid, target_id, ev["observed_before"])

    try:
        before = WW.bread(bounded_read, _preflight, _E["pf_to"], details=_TO_D)
    except E.CLIError as exc:
        exc.data = _rt(ev)
        raise exc from None
    rid, cur = ev["route_id"], next(t for t in before if t["id"] == target_id)
    expected = deepcopy(before)
    cur_fb = normalize_fallback_codes(cur.get("fallback_status_codes"))
    for item in expected:
        if item["id"] == target_id:
            item["fallback_status_codes"] = des
        elif des is not None and cur_fb != des:
            item["fallback_status_codes"] = None
    aff = [b["id"] for b, a in zip(before, expected, strict=True) if b != a]

    def _recheck():
        def _pw():
            if adp.requested_organization_id() is not None:
                _parent_scope(adp, rid)
            return _snap(adp, rid, target_id, [])

        obs_c = bounded_read(10.0, _pw)
        _vr(_cfg(obs_c) == _cfg(before), "drift", reason="configuration_drift")

    def _write_fb():
        ev.update(phase="write", affected_target_ids=aff)
        adp.request("POST", path, json_payload={"fallback_status_codes": des})
        ev.update(phase="observe", request_outcome="succeeded")

    def _observe():
        ev["observation"] = {"status": "incomplete"}
        d = ev["observed_targets"]

        def _sn():
            return _snap(adp, rid, target_id, d)

        after = WW.bread(bounded_read, _sn, _E["ob_to"], details=_TO_D)
        if _cfg(after) != _cfg(expected):
            ev["observation"] = {"status": "mismatched"}
            _vr(False, "fb_m")
        return next(t for t in after if t["id"] == target_id)

    chg = {"fallback_status_codes": des, "affected_target_ids": aff}
    chg["expected_targets"] = _rt(expected)
    rwk = {"obs": _observe, "bw": _recheck, "yes": yes, "url": url}
    try:
        res = WW.rw(_OP_F, _RTG, target_id, chg, _write_fb, **rwk)
    except (E.CLIError, ReadDeadlineExpired) as exc:
        is_c = isinstance(exc, E.CLIError)
        err: E.CLIError = exc if is_c else E.APIError(_E["pw_to"], details=_TO_D)
        ed = err.details
        ev |= {k: ed[k] for k in ("phase", "request_outcome") if k in ed}
        err.data = _rt({**ev, **(err.data or {})})
        raise err from None
    return {**_rt(ev), **_rt(res), "phase": "complete", "request_outcome": "succeeded"}
