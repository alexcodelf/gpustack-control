"""Read-only GPUStack CLI and Server capability discovery."""

import importlib.metadata
from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core import redaction as RD
from ..core import value_utils as VU
from ..core.api_surface import public_api_surface
from ..core.errors import APIError, DependencyError, ValidationError
from ..core.read_deadline import remaining_seconds
from ..models.configuration_identity import writable_schema_properties
from . import write_workflow as WW
from .inventory import _is_clean_param_list, _public_worker

_gf, _sn, _in = WW.gf, WW.sn, WW.in_
_pmw = VU.pinned_key_organization_mismatch_warning
_G1 = "catalog huggingface modelscope model_scope local_path;;clusters workers inference_backends models model_files model_routes api_keys;;model_providers benchmarks cache_services cache_providers cache_service_instances gpu_devices pd_modes draft_models model_sets;;model_providers benchmarks benchmark_profiles cache_services cache_providers cache_service_instances gpu_devices model_evaluations pd_modes draft_models model_sets"
_G2 = "0 1 2 3 4 5 6 130;;ok unknown_error argument_or_validation_error config_error api_or_timeout_error plan_invalid user_action_required interrupted;;capabilities deploy_plan deploy_apply models_status models_wait models_logs models_scale models_update access_scoped_key;;clusters workers backends models model_files routes api_keys"
_KMS, _LC, _VC, _VO = (x.split() for x in _G1.split(";;"))
_EK, _EV, _FT, _RK = (x.split() for x in _G2.split(";;"))
KNOWN_MODEL_SOURCES = set(_KMS)
_V23_COLS = tuple((k, k.replace("_", " "), "/v2/" + k.replace("_", "-")) for k in _VC)
_V23_ORDER, _RMAP = tuple(_VO), list(zip(_RK, _LC, strict=True))
_BP_PATH = "/v2/benchmark-profiles/default-config"
_EVAL_PATHS = ("/v2/model-evaluations", "/model-evaluations")
_EXIT_CODES = dict(zip(_EK, _EV, strict=True))
_E_S = "omit=Extended Org/RBAC endpoints (/v2/users/me/organizations, /v2/clusters/{id}/access) are omitted from Server /openapi.json when GPUSTACK_EXTENDED_API_DOCS=false (Server default); endpoints remain mounted at runtime when authorized. Run 'gpustackctl config check --check-tenant' to verify /v2/users/me/organizations.;;unav=Server /openapi.json paths were unavailable; extended Org/RBAC endpoints (/v2/users/me/organizations, /v2/clusters/{id}/access) are omitted by default when GPUSTACK_EXTENDED_API_DOCS=false.;;cap=Capability discovery uses read-only inventory and schema queries.;;src_u=Unsupported model source for capability discovery.;;src_m=--source requires --model for capability discovery.;;cl_b=Choose either a cluster ID or an exact cluster name.;;cl_i=Cluster ID must be a positive integer.;;cl_n=Cluster name must be a nonempty string."
_E = WW.emap(_E_S)
_MOD_SC = ("/v2/models/{id}", "/v2/models/{model_id}")
_RT_SC = ("/v2/model-routes", "/v2/model-routes/{id}")
_SSU, _scrub = "server_schema_unavailable", WW.scrub_url
_UN, _SU, _FO = "unknown", "supported", "unsupported"
_CU, _CF = "collection_unavailable", "collection_query_failed"


def _ev(src, code, **det):
    return {"source": src, "code": code, "details": det}


def _cap(st, rsn, **det):
    return {"status": st, "reason": rsn, "evidence": [_ev("probe", rsn, **det)]}


def _cap_from(res):
    ev = res["evidence"]
    return {"status": res["status"], "reason": ev[0]["code"], "evidence": ev}


def _worst(*sts):
    return next((s for s in ("forbidden", _UN, _FO) if s in sts), _SU)


def _cli_caps():
    d = {"status": _SU, "features_scope": "summary", "features": list(_FT)}
    d |= {"exit_codes": dict(_EXIT_CODES), "api_surface": public_api_surface()}
    return {**d, "evidence": [_ev("cli", "implemented_command_surface")]}


def _vers(sv=None, ev=None):
    try:
        cv = importlib.metadata.version("gpustackctl")
    except importlib.metadata.PackageNotFoundError:
        cv = None
    d = {"cli": cv, "server": sv}
    return d if ev is None else {**d, "server_evidence": ev}


def _now_iso():
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def local_capabilities() -> dict[str, Any]:
    """Describe implemented CLI interfaces without loading connection settings."""
    caps = {"cli": _cli_caps(), "server": _cap(_UN, "server_not_queried")}
    caps["permissions"] = _cap(_UN, "permissions_not_probed")
    caps["runtime"] = _cap(_UN, "runtime_not_observed")
    out = {"scope": {"local": True, "environment": False}, "versions": _vers()}
    out["environment"] = {"status": _UN, "capabilities": caps}
    return {**out, "write_probe": {"performed": False, "operations": []}}


def _probe(fk, fv, uc, fc, fn):
    try:
        return fn()
    except DependencyError as e:
        return {"status": _UN, fk: fv, "evidence": [_ev("client", uc, **e.details)]}
    except APIError as e:
        sc = e.details.get("status_code")
        fb = sc in {401, 403} or e.code == "remote_access_denied"
        nf = sc == 404 or e.code == "remote_not_found"
        st = "forbidden" if fb else (_FO if nf else _UN)
        return {"status": st, fk: fv, "evidence": [_ev("server", e.code, **e.details)]}
    except Exception as e:
        ev = [_ev("client", fc, reason=type(e).__name__)]
        return {"status": _UN, fk: fv, "evidence": ev}


def _probe_openapi(adp):
    def _run():
        doc = adp.get_openapi_json()
        if not isinstance(doc, dict):
            ev = [_ev("server", "openapi_invalid")]
            return {"status": _UN, "document": {}, "evidence": ev}
        info = doc.get("info") if isinstance(doc.get("info"), dict) else {}
        ev = [_ev("server", "openapi_read_succeeded", path="/openapi.json")]
        ver = VU.string_or_none(info.get("version"))
        return {"status": _SU, "document": doc, "version": ver, "evidence": ev}

    return _probe("document", {}, "openapi_unavailable", "openapi_query_failed", _run)


def _probe_col(adp, *, name, resource_name, prefer_json=False):
    kw = {"resource_name": resource_name, "paginate": True}

    def _run():
        items = None
        if prefer_json or name in {"clusters", "model_routes", "api_keys"}:
            with suppress(DependencyError):
                items = adp.list_items_json(name, **kw)
        if items is None:
            items = adp.list_items(name, **kw)
        ev = [_ev("server", "collection_list_succeeded", count=len(items))]
        return {"status": _SU, "items": [VU.jsonable(i) for i in items], "evidence": ev}

    return _probe("items", [], _CU, _CF, _run)


def _probe_oa_ep(oa, *, cands, method):
    mu, cs = method.upper(), list(cands)
    if (st := oa.get("status")) != _SU:
        rs = st if st in {"forbidden", _FO} else _UN
        return {"status": rs, "items": None, "evidence": list(oa.get("evidence", []))}
    doc = oa.get("document")
    paths = doc.get("paths") if isinstance(doc, dict) else None

    def _ret(s, c, *, src="server", **kw):
        return {"status": s, "items": None, "evidence": [_ev(src, c, **kw)]}

    if not isinstance(paths, dict) or not paths:
        return _ret(_UN, _SSU, src="probe", path_candidates=cs, method=mu)
    if not (ms := [p for p in cands if isinstance(paths.get(p), dict)]):
        return _ret(_FO, "openapi_path_missing", path_candidates=cs, method=mu)
    if (hit := next((p for p in ms if method.lower() in paths[p]), None)) is None:
        return _ret(_FO, "openapi_method_missing", paths=ms, method=mu)
    return _ret(_SU, "openapi_path_declared", path=hit, method=mu)


def _model_update_fields(doc, *, field=None):
    from ..models import model_update_payload as _mu

    try:
        path, props = _mu.model_update_properties(doc)
        if field is not None:
            if field not in props:
                return _cap(_UN, "model_update_field_not_declared")
            props = {field: props[field]}
        fields = []
        for nm, sch in sorted(props.items()):
            s = _mu.field_schema(sch, doc)
            blk = nm in _mu.MODEL_UPDATE_PROTECTED_FIELDS or _mu.is_read_only(s)
            loc = _mu.MODEL_UPDATE_SCHEMA.get(nm)
            flg = loc.cli_flag if loc is not None and not blk else None
            fields.append({"name": nm, "schema": s, "cli_flag": flg, "patch": not blk})
    except DependencyError:
        return _cap(_UN, "model_update_request_schema_unverified")
    res = _cap(_SU, "model_update_request_schema", path=path, method="PUT")
    det = {"path": path, "method": "PUT", "fields": RD.redact_sensitive_fields(fields)}
    res["details"] = {**det, "write_permission": _UN, "runtime": _UN}
    return res


def discover_model_update_fields(client: Any, *, field: str | None = None) -> dict:
    """Read model update fields from OpenAPI without querying resource inventories."""
    oa, muf = _probe_openapi(adapt_client(client)), _model_update_fields
    ev, st = oa["evidence"], oa["status"]
    flds = muf(oa["document"], field=field) if st == _SU else _cap_from(oa)
    caps = {"cli": _cli_caps(), "server": {"model_update_fields": flds}}
    caps["permissions"] = {"update_models": _cap(_UN, "write_permission_not_probed")}
    sc = {"environment": False, "resource": "models", "operation": "update"}
    sc["field"] = field
    env = {"status": flds["status"], "capabilities": caps, "evidence": ev}
    out = {"observed_at": _now_iso(), "scope": sc}
    out |= {"versions": _vers(oa.get("version"), ev), "environment": env}
    return {**out, "write_probe": {"performed": False, "operations": []}}


def _pub_col(res):
    it = res.get("items")
    cnt = len(it) if res["status"] == _SU and isinstance(it, list) else None
    return {"status": res["status"], "count": cnt, "evidence": res["evidence"]}


def _project_cluster_scope(clusters: dict, workers: dict, *, selector: Any) -> dict:
    st = _worst(clusters["status"], workers["status"])
    ev = clusters["evidence"] + workers["evidence"]
    ci = clusters["items"] if clusters["status"] == _SU else []
    wi = workers["items"] if workers["status"] == _SU else []
    kf, fn = (_in, "id") if isinstance(selector, int) else (_sn, "name")
    sel = list(ci) if selector is None else [i for i in ci if kf(i, fn) == selector]
    if selector is not None and clusters["status"] == _SU and len(sel) != 1:
        st = _worst(st, _UN)
        cd = "cluster_not_visible" if not sel else "cluster_selection_ambiguous"
        ev.append(_ev("server", cd, selector=selector, visible_matches=len(sel)))
    sids = {selector} if isinstance(selector, int) else {_in(i, "id") for i in sel}
    gpus, pw = [], []
    for w in wi:
        if selector is not None and _in(w, "cluster_id") not in sids:
            continue
        j = VU.jsonable(w)
        pw.append(_scrub(VU.jsonable(_public_worker(j)) if isinstance(j, dict) else w))
        devs = _gf(_gf(w, "status", {}), "gpu_devices", [])
        if not isinstance(devs, list):
            continue
        wid, wn = _in(w, "id"), _sn(w, "name")
        for d in devs:
            mem = _gf(d, "memory", {})
            md = {k: _in(mem, k) for k in ("total", "used", "allocated")}
            g = {"worker_id": wid, "worker_name": wn, "memory": md}
            gpus.append(g | {k: _sn(d, k) for k in ("name", "vendor", "type")})
    obs = {"clusters": _pub_col(clusters), "workers": _pub_col(workers)}
    out = {"status": st, "complete": st == _SU, "observations": obs}
    out |= {"selector": selector, "items": [_scrub(VU.jsonable(i)) for i in sel]}
    out |= {"workers": pw, "gpus": _scrub(gpus), "evidence": ev}
    return {**out, "scope": "selected" if selector is not None else "environment"}


def _backend_versions(value: Any, *extra: Any) -> list[str]:
    vs, seen, sn = [], set(), VU.string_or_none
    for src in (value, *extra):
        if hasattr(src, "root") and isinstance(src.root, Mapping):
            src = src.root
        if isinstance(src, Mapping):
            seq = [sn(k) for k in src]
        elif isinstance(src, list):
            seq = [sn(i if isinstance(i, str) else _gf(i, "version")) for i in src]
        else:
            continue
        for v in seq:
            if v and v not in seen:
                seen.add(v)
                vs.append(v)
    return vs


def _project_backends(res):
    if res["status"] != _SU:
        return {"status": res["status"], "items": [], "evidence": res["evidence"]}
    items, bv = [], _backend_versions
    for raw in res["items"]:
        rp = _gf(raw, "default_backend_param", [])
        rpl, red_p = [str(i) for i in rp] if isinstance(rp, list) else [], []
        if _is_clean_param_list(rpl):
            rd = RD.redact_sensitive_fields({"default_backend_param": rpl})
            red_p = rd.get("default_backend_param", [])
        u_p = RD.redact_url_credentials(red_p, preserve_locations=True)
        params = RD.scrub_inline_secrets(u_p, preserve_url_locations=True)
        src = VU.string_or_none(_gf(raw, "backend_source"), allow_enum=True)
        if not src and (ib := _gf(raw, "is_built_in")) in {True, False}:
            src = "built_in" if ib else "custom"
        vcs, bvs = _gf(raw, "version_configs"), _gf(raw, "built_in_version_configs")
        vs = bv(vcs, bvs, _gf(raw, "versions"))
        ps = {"status": _SU if params else _UN}
        ps["evidence"] = [_ev("server", "backend_configuration")]
        it = {"id": _in(raw, "id"), "name": _scrub(_sn(raw, "backend_name") or _UN)}
        it |= {"enabled": _gf(raw, "enabled"), "source": _scrub(src)}
        it["type"] = _scrub(_sn(raw, "backend_type") or src)
        it["version"] = _scrub(_sn(raw, "default_version"))
        it |= {"versions": _scrub(vs), "parameters": params, "parameter_support": ps}
        items.append(it)
    return {"status": _SU, "items": items, "evidence": res["evidence"]}


def _project_model_ref(*, model, source):
    if not model:
        d = {"status": _UN, "reference": None}
        d["backend_support"] = _cap(_UN, "model_reference_not_requested")
        d["path_visibility"] = _cap(_UN, "local_path_context_not_provided")
        d["evidence"] = [_ev("input", "model_reference_not_provided")]
        return d
    if source == "local_path":
        ex, st = Path(model).expanduser().exists(), _SU
        ok_r, no_r = "management_host_path_observed", "management_host_path_not_found"
        pv = _cap(_UN, ok_r if ex else no_r, exists_on_management_host=ex)
        ev = [_ev("input", "explicit_local_path", path=model)]
    else:
        st = _SU if source in KNOWN_MODEL_SOURCES else _UN
        pv = _cap(_UN, "remote_model_visibility_not_probed")
        ev = [_ev("input", "exact_model_reference", source=source)]
    bs = _cap(_UN, "backend_model_compatibility_not_probed")
    d = {"status": st, "reference": {"source": source, "model": model}}
    return {**d, "backend_support": bs, "path_visibility": pv, "evidence": ev}


def _ext_docs(paths, *, oa_status):
    def _ed(st, rsn, en, dec, miss, note, ev):
        d = {"status": st, "reason": rsn, "extended_api_docs_enabled": en}
        d |= {"declared_paths": dec, "missing_openapi_paths": miss}
        return {**d, "note": note, "evidence": ev}

    if oa_status != _SU or not paths:
        return _ed(_UN, _SSU, None, [], [], _E["unav"], [_ev("probe", _SSU)])
    me, cl_acc, ca_p = "/v2/users/me/organizations", None, "/v2/clusters/{id}/access"
    me_orgs = me if isinstance(paths.get(me), dict) else None
    for rp, ops in paths.items():
        if isinstance(rp, str) and isinstance(ops, dict):
            ps = [p for p in rp.strip("/").split("/") if p]
            ok_cl = len(ps) == 4 and ps[:2] == ["v2", "clusters"] and ps[3] == "access"
            if ok_cl and ps[2].startswith("{") and ps[2].endswith("}"):
                cl_acc = rp
                break
    dec = [x for x in (me_orgs, cl_acc) if x is not None]
    miss = [p for x, p in ((me_orgs, me), (cl_acc, ca_p)) if x is None]
    r = "extended_api_docs_declared" if not miss else "extended_api_docs_omitted"
    kw = {"declared_paths": dec, **({"missing_openapi_paths": miss} if miss else {})}
    if miss:
        kw["server_toggle"] = "GPUSTACK_EXTENDED_API_DOCS"
    ev = [_ev("server", r, **kw)]
    st, nt = (_SU, None) if not miss else (_UN, _E["omit"])
    return _ed(st, r, not miss, dec, miss, nt, ev)


def _scoped_key_cap(doc):
    paths = doc.get("paths", {}) if isinstance(doc, dict) else {}
    kp, rpfx = ("/v2/api-keys", "/api-keys"), "#/components/requestBodies/"
    p_ok = isinstance(paths, dict)
    cands = [n for n in kp if p_ok and isinstance(paths.get(n), dict)]
    if not cands:
        return _cap(_UN, "scoped_key_schema_unavailable")
    if (path := next((n for n in cands if "post" in paths[n]), None)) is None:
        return _cap(_FO, "scoped_key_create_method_missing", paths=cands)
    try:
        body, seen = paths[path]["post"]["requestBody"], set()
        while isinstance(body, dict) and "$ref" in body:
            ref = body["$ref"]
            bad = not isinstance(ref, str) or not ref.startswith(rpfx)
            if bad or ref in seen or len(seen) >= 16:
                raise ValueError("unresolved")
            seen.add(ref)
            tgt: Any = doc
            for part in ref[2:].split("/"):
                tgt = tgt[part.replace("~1", "/").replace("~0", "~")]
            body = tgt
        sch = body["content"]["application/json"]["schema"]
        props = writable_schema_properties(doc, sch)
    except (KeyError, TypeError, ValueError, RecursionError):
        rsn = "scoped_key_request_schema_unverified"
        return _cap(_UN, rsn, path=path, method="post")
    if not {"scope", "allowed_model_names"} <= props:
        rsn = "scoped_key_fields_not_declared"
        return _cap(_UN, rsn, path=path, properties=sorted(props))
    d = {"path": path, "method": "post", "fields": ["scope", "allowed_model_names"]}
    return _cap(_SU, "scoped_key_schema_path", **d, permission=_UN)


def _server_caps(oa, *, route_col, cols):
    doc = oa.get("document") if oa.get("status") == _SU else {}
    paths = ps if isinstance(ps := _gf(doc, "paths"), dict) else {}
    mu_s = _gf(_gf(_gf(doc, "components", {}), "schemas", {}), "ModelUpdate", {})
    m_props = _gf(mu_s, "properties", {})
    schema_set = set(m_props) if isinstance(m_props, dict) else set()
    if rm := [p for p in _RT_SC if isinstance(paths.get(p), dict)]:
        sm = sorted({m for p in rm for m in ("get", "put", "patch") if m in paths[p]})
        rc_st = _SU if sm else _FO
        route_cap = _cap(rc_st, "schema_path_methods", paths=rm, methods=sm)
    elif route_col["status"] in {"forbidden", _FO}:
        rc_st = route_col["status"]
        route_cap = _cap(rc_st, "route_endpoint_probe", path_candidates=_RT_SC)
    else:
        route_cap = _cap(_UN, _SSU, path_candidates=_RT_SC)

    def _sch_cap(field):
        if not (ms := [p for p in _MOD_SC if isinstance(paths.get(p), dict)]):
            return _cap(_UN, _SSU, path_candidates=_MOD_SC)
        mm = sorted({m for p in ms for m in ("put", "patch", "post") if m in paths[p]})
        if not mm:
            return _cap(_FO, "update_method_missing", paths=ms)
        if field and field not in schema_set:
            return _cap(_UN, "field_support_not_declared", field=field, methods=mm)
        return _cap(_SU, "update_schema_path", paths=ms, methods=mm, field=field)

    eps = {n: (p, "GET") for n, _, p in _V23_COLS}
    eps["benchmark_profiles"] = (_BP_PATH, "GET")
    eps["model_evaluations"] = (_EVAL_PATHS[0], "POST")
    v23_res = {}
    for n in _V23_ORDER:
        if (cn := cols.get(n)) is not None:
            ep, mt = eps[n]
            r = {"status": cn["status"], "endpoint": ep, "method": mt}
            v23_res[n] = {**r, "evidence": cn["evidence"]}
    v23_st = _worst(*(e["status"] for e in v23_res.values())) if v23_res else _UN
    ep_o = _probe_oa_ep(oa, cands=_EVAL_PATHS, method="post")
    ev_p = cols.get("model_evaluations") or ep_o
    out = {"route": route_cap, "scale": _sch_cap("replicas"), "update": _sch_cap(None)}
    out["model_update_fields"] = _model_update_fields(doc)
    out |= {"scoped_key": _scoped_key_cap(doc), "model_evaluations": _cap_from(ev_p)}
    out["v2_3_resources"] = {"status": v23_st, "resources": v23_res}
    out["extended_api_docs"] = _ext_docs(paths, oa_status=oa.get("status", _UN))
    return out


def _skip_probe(rem: float) -> dict[str, Any]:
    ev = [
        _ev("probe", "optional_probe_skipped_deadline", remaining_seconds=round(rem, 3))
    ]
    return {"status": _UN, "items": None, "evidence": ev}


def discover_capabilities_with_warnings(client: Any, **opts: Any) -> tuple[dict, list]:
    """Collect capability evidence and warnings without mutating resources."""
    model, source, cid = opts.get("model"), opts.get("source"), opts.get("cluster_id")
    cname, oat = opts.get("cluster_name"), opts.get("observed_at")
    if source is not None and source not in KNOWN_MODEL_SOURCES:
        d = {"source": source, "supported_sources": sorted(KNOWN_MODEL_SOURCES)}
        raise ValidationError(_E["src_u"], details=d)
    if source is not None and not model:
        raise ValidationError(_E["src_m"], details={"field": "--model"})
    nsrc = "modelscope" if source == "model_scope" else source
    if cid is not None and cname is not None:
        raise ValidationError(_E["cl_b"])
    if cid is not None and (type(cid) is not int or cid <= 0):
        raise ValidationError(_E["cl_i"])
    if cname is not None and (not isinstance(cname, str) or not cname.strip()):
        raise ValidationError(_E["cl_n"])
    cluster = cid if cid is not None else cname
    adp, ts = adapt_client(client), oat or _now_iso()
    cols = {n: _probe_col(adp, name=n, resource_name=n) for n in _LC}
    oa = _probe_openapi(adp)
    skipped_v23: list[str] = []
    for n, rn, _ in _V23_COLS:
        if (rem := remaining_seconds()) is not None and rem <= 2.0:
            cols[n] = _skip_probe(rem)
            skipped_v23.append(n)
            continue
        cols[n] = _probe_col(adp, name=n, resource_name=rn, prefer_json=True)

    def _run_bp():
        pl = adp.get_json(_BP_PATH)
        rp, ri = pl.get("profiles"), pl.get("items")
        raw = rp if isinstance(rp, list) else (ri if isinstance(ri, list) else None)
        items = [VU.jsonable(i) for i in raw] if raw is not None else None
        det = {"path": _BP_PATH, **({"count": len(items)} if items is not None else {})}
        ev = [_ev("server", "collection_list_succeeded", **det)]
        return {"status": _SU, "items": items, "evidence": ev}

    if (rem_bp := remaining_seconds()) is not None and rem_bp <= 2.0:
        cols["benchmark_profiles"] = _skip_probe(rem_bp)
        skipped_v23.append("benchmark_profiles")
    else:
        cols["benchmark_profiles"] = _probe("items", None, _CU, _CF, _run_bp)
    cols["model_evaluations"] = _probe_oa_ep(oa, cands=_EVAL_PATHS, method="post")
    req_org, warns = adp.requested_organization_id(), []
    if skipped_v23:
        msg_sk = (
            "Skipped optional capability probes due to read-timeout budget: "
            f"{', '.join(skipped_v23)}. Pass a higher --read-timeout to probe them."
        )
        warns.append(
            VU.render_issue(
                code="optional_capability_probes_skipped",
                message=msg_sk,
                details={"skipped": skipped_v23},
            )
        )
    if cols["api_keys"]["status"] == _SU:
        aki = cols["api_keys"].get("items", [])
        if (mw := _pmw(aki, requested_organization_id=req_org)) is not None:
            warns.append(mw)
    sc = {"environment": True, "model": model, "source": nsrc, "cluster": cluster}
    sc |= {"cluster_id": cid, "cluster_name": cname}
    if req_org is not None:
        sc["requested_organization_id"] = req_org
    agg = _worst(*[cols[n]["status"] for n in _LC if n in cols], oa["status"])
    ex_v = [(n, n) for n in _V23_ORDER if n != "model_evaluations" and n in cols]
    ps = ("status", "evidence")
    perms = {f"read_{k}": {x: cols[c][x] for x in ps} for k, c in [*_RMAP, *ex_v]}
    unk_w = _cap(_UN, "write_permission_not_probed")
    perms |= {"openapi": _cap_from(oa), "create_scoped_key": unk_w}
    perms["evaluate_models"] = unk_w
    cs = {n: cols[n]["evidence"] for n in cols if cols[n]["evidence"]}
    env_ev = [{**ev[0], "collection": n} for n, ev in cs.items()]
    env_ev.extend(oa.get("evidence", []))
    srv = _server_caps(oa, route_col=cols["model_routes"], cols=cols)
    caps = {"cli": _cli_caps(), "server": srv, "permissions": perms}
    vers = _vers(oa.get("version"), oa.get("evidence", []))
    pcs = _project_cluster_scope
    out = {"observed_at": ts, "scope": sc, "versions": vers}
    out["environment"] = {"status": agg, "capabilities": caps, "evidence": env_ev}
    out["cluster"] = pcs(cols["clusters"], cols["workers"], selector=cluster)
    out["model"] = _project_model_ref(model=model, source=nsrc)
    out["backends"] = _project_backends(cols["inference_backends"])
    out["collections"] = {n: _pub_col(r) for n, r in cols.items()}
    out["write_probe"] = {"performed": False, "operations": [], "reason": _E["cap"]}
    return out, warns


def discover_capabilities(client: Any, **kw: Any) -> dict[str, Any]:
    """Collect capability evidence without creating or modifying resources."""
    return discover_capabilities_with_warnings(client, **kw)[0]
