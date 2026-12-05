"""Read-only fleet status aggregation and backend dependency binding."""

from collections.abc import Mapping
from copy import deepcopy
from functools import cmp_to_key
from math import isfinite
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core import errors as E
from ..core import redaction as RD
from ..core import value_utils as VU
from ..models.configuration_identity import configuration_digest
from ..models.model_observation import normalize_model_list_item
from . import write_workflow as WW
from .inventory import display_backend_name

_DEGRADE = frozenset((403, 404))
_G = "ready maintenance pending provisioning initializing deleting;;id backend_name owner_principal_id created_at updated_at deleted_at description icon common_parameters source_name source_type version_configs built_in_version_configs framework_index_map;;backend_name owner_principal_id version_configs built_in_version_configs id created_at updated_at deleted_at;;clusters:clusters:clusters;workers:workers:workers;gpus:gpu_devices:GPU devices;models:models:models;routes:model_routes:model routes"
_PARTS = _G.split(";;")
_W_OK, _REC_META, _NO_FB = (frozenset(x.split()) for x in _PARTS[:3])
_IK = ("id", "backend_name", "owner_principal_id", "created_at")
_COLS = tuple(tuple(x.split(":")) for x in _PARTS[3].split(";"))
_gf, _sn, _in, _ri, _dn = WW.gf, WW.sn, WW.in_, VU.render_issue, display_backend_name
_E_S = "u1=The deployment backend is not uniquely visible; inspect its scope before planning.;;u2=The backend version cannot be resolved from the visible record.;;miss=This plan has no backend dependency evidence; generate a new plan.;;reobs=Backend dependencies could not be re-observed; no deployment was created.;;chg=Backend configuration changed after planning; generate a new plan.;;sn1=Model routes are tenant-scoped and are not filtered by cluster_id.;;sn2=Model routes are tenant-scoped across visible clusters.;;cid=cluster_id must be a positive integer."
_E = WW.emap(_E_S)
_BM_D = {"reason": "backend_dependency_missing"}


def _redact_text(value: Any) -> str | None:
    t = VU.string_or_none(value, coerce=True, allow_enum=True)
    return None if t is None else RD.scrub_log_text(t, preserve_url_locations=True)


def _redact_record(item: Any) -> dict[str, Any]:
    pl = VU.jsonable(item)
    c = WW.scrub_basic(pl) if isinstance(pl, dict) else {}
    return c if isinstance(c, dict) else {}


def _sec(keys, _items=None, /, **kw):
    if _items is None:
        return {"observed": False, "count": 0, **{k: 0 for k in keys}, **kw}
    return {"observed": True, "count": len(_items), **kw}


def _attn(kind, rid, name, st, msg, **extra):
    r = {"kind": kind, "id": rid, "name": name, "state": st, **extra}
    return _redact_record({**r, "state_message": _redact_text(msg)})


def _sum_workers(items):
    ks = ("ready", "maintenance", "unreachable", "not_ready", "error", "unhealthy")
    if items is None:
        return _sec(ks, states={}), {}, []
    states, cnts, by_c, attn = {}, dict.fromkeys(ks, 0), {}, []
    for raw in items:
        s = _redact_record(raw)
        cid = _in(s, "cluster_id")
        rst = (_sn(s, "state", "unknown") or "unknown").lower()
        m = _gf(s, "maintenance")
        m_en = m is not None and _gf(m, "enabled") is True
        ur = _gf(s, "unreachable") is True and rst == "ready"
        st = "maintenance" if m_en else ("unreachable" if ur else rst)
        states[st] = states.get(st, 0) + 1
        if cid is not None:
            p = by_c.setdefault(cid, [0, 0])
            p[0], p[1] = p[0] + 1, p[1] + (st == "ready")
        if st == "ready":
            cnts["ready"] += 1
            continue
        cnts["maintenance"] += m_en or st == "maintenance"
        if st in ("unreachable", "not_ready", "error"):
            cnts[st] += 1
        cnts["unhealthy"] += st not in _W_OK
        sm = _gf(s, "state_message")
        msg = _redact_text(_gf(m, "message")) if sm is None and m_en else sm
        ex = {"cluster_id": cid, "maintenance_enabled": m_en}
        attn.append(_attn("worker", _in(s, "id"), _sn(s, "name"), st, msg, **ex))
    ws = _sec(ks, items, **cnts, states=dict(sorted(states.items())))
    return ws, {k: tuple(v) for k, v in by_c.items()}, attn


def _sum_gpus(items):
    ks = ("memory_total_bytes", "memory_used_bytes", "memory_allocated_bytes")
    if items is None:
        ex = {"memory_used_ratio": None, "memory_allocated_ratio": None}
        return _sec(ks, **ex, avg_utilization_rate=None, vendors={}), {}
    ms, utils, vendors, by_c = [0, 0, 0], [], {}, {}
    for raw in items:
        if (cid := _in(raw, "cluster_id")) is not None:
            by_c[cid] = by_c.get(cid, 0) + 1
        vk = (_sn(raw, "vendor") or "unknown").lower()
        vendors[vk] = vendors.get(vk, 0) + 1
        if (mem := _gf(raw, "memory")) is not None:
            for i, mk in enumerate(("total", "used", "allocated")):
                if (v := _in(mem, mk)) is not None and v >= 0:
                    ms[i] += v
        if (core := _gf(raw, "core")) is not None:
            ut = _gf(core, "utilization_rate")
            if type(ut) in (int, float) and isfinite(ut):
                utils.append(float(ut))
    mt, mu, ma = ms
    out = _sec(ks, items, **dict(zip(ks, ms, strict=True)))
    out["memory_used_ratio"] = round(mu / mt, 4) if mt > 0 else None
    out["memory_allocated_ratio"] = round(ma / mt, 4) if mt > 0 else None
    out["avg_utilization_rate"] = round(sum(utils) / len(utils), 2) if utils else None
    return {**out, "vendors": dict(sorted(vendors.items()))}, by_c


def _sum_models(items):
    if items is None:
        return _sec(("ready", "not_ready", "stopped", "error"), states={}), {}, []
    states, r, nr, sp, er, by_c, attn = {}, 0, 0, 0, 0, {}, []
    for raw in items:
        it = normalize_model_list_item(raw)
        if (cid := it.get("cluster_id")) is not None:
            by_c[cid] = by_c.get(cid, 0) + 1
        sv = VU.string_or_none(it.get("state"), coerce=True, allow_enum=True)
        st = (sv or "unknown").lower()
        states[st] = states.get(st, 0) + 1
        g = it.get
        rep, rrep, deg = g("replicas"), g("ready_replicas"), g("degradations")
        no_deg = not isinstance(deg, list) or not deg
        rep_ok = rep is None or (rep > 0 and rrep is not None and rrep >= rep)
        if st == "stopped" or (rep == 0 and st != "error"):
            sp += 1
        elif st in {"ready", "running"} and no_deg and rep_ok:
            r += 1
        else:
            nr += 1
            er += st == "error"
            ex = {"cluster_id": cid, "replicas": rep, "ready_replicas": rrep}
            sm = g("state_message")
            attn.append(_attn("model", g("id"), g("name"), st, sm, **ex))
    out = _sec((), items, ready=r, not_ready=nr, stopped=sp, error=er)
    return {**out, "states": dict(sorted(states.items()))}, by_c, attn


def _sum_routes(items, *, cluster_id):
    sn = _E["sn1" if cluster_id is not None else "sn2"]
    base = {"scope": "tenant", "filtered_by_cluster": False, "scope_note": sn}
    if items is None:
        return _sec(("ready", "not_ready", "stopped"), **base), []
    r, nr, sp, attn = 0, 0, 0, []
    for raw in items:
        s = _redact_record(raw)
        tg, rtg, lb = _in(s, "targets"), _in(s, "ready_targets"), _sn(s, "lb_mode")
        bad_rt = tg is None or rtg is None or rtg <= 0 or (tg > 0 and rtg < tg)
        if tg == 0 and lb != "invalid":
            sp += 1
        elif lb == "invalid" or bad_rt:
            nr += 1
            st = "invalid" if lb == "invalid" else "not_ready"
            en, sm = _sn(s, "effective_name"), _gf(s, "state_message")
            ex = {"effective_name": en, "targets": tg, "ready_targets": rtg}
            attn.append(_attn("route", _in(s, "id"), _sn(s, "name"), st, sm, **ex))
        else:
            r += 1
    return _sec((), items, **base, ready=r, not_ready=nr, stopped=sp), attn


def _sum_clusters(items, w_in, g_in, m_in):
    if items is None:
        return _sec(("ready", "not_ready"), states={}, items=[]), []
    (ws_obs, w_c), (gs_obs, g_c), (ms_obs, m_c) = w_in, g_in, m_in
    states, rows, attn, r, nr = {}, [], [], 0, 0
    for raw in items:
        s = _redact_record(raw)
        cid, st = _in(s, "id"), (_sn(s, "state", "unknown") or "unknown").lower()
        w, rw = _in(s, "workers"), _in(s, "ready_workers")
        g, m = _in(s, "gpus"), _in(s, "models")
        if cid is not None and ws_obs:
            ow, orw = w_c.get(cid, (0, 0))
            w, rw = (ow if w is None else w), (orw if rw is None else rw)
        g = g_c.get(cid, 0) if g is None and cid is not None and gs_obs else g
        m = m_c.get(cid, 0) if m is None and cid is not None and ms_obs else m
        states[st] = states.get(st, 0) + 1
        cname = _sn(s, "name")
        if st == "ready":
            r += 1
        else:
            nr += 1
            attn.append(_attn("cluster", cid, cname, st, _gf(s, "state_message")))
        row = {"id": cid, "name": cname, "provider": _sn(s, "provider"), "state": st}
        row |= {"is_default": _gf(s, "is_default") is True, "workers": w}
        rec = _redact_record({**row, "ready_workers": rw, "gpus": g, "models": m})
        rows.append(rec)
    sd = dict(sorted(states.items()))
    return _sec((), rows, ready=r, not_ready=nr, states=sd, items=rows), attn


def collect_fleet_status(client: Any, **opts: Any) -> tuple[dict[str, Any], list]:
    """Collect read-only fleet status across clusters, workers, GPUs, models, and routes."""
    cid, s_url = opts.get("cluster_id"), opts.get("server_url")
    org_id = opts.get("organization_id")
    if cid is not None and (type(cid) is not int or cid <= 0):
        raise E.ValidationError(_E["cid"], details={"cluster_id": cid})
    adp = adapt_client(client)
    try:
        conn = adp.connection_identity()
    except E.DependencyError:
        rb = getattr(adp._client, "base_url", None)
        conn = {"server_url": rb.strip()} if isinstance(rb, str) and rb.strip() else {}
    cu = conn.get("server_url")
    r_url = s_url or (cu if isinstance(cu, str) else None)
    if r_url:
        try:
            r_url = VU.derive_public_server_base(str(r_url))
        except ValueError:
            r_url = None
    ro = str(org_id).strip() if org_id is not None else ""
    org = ro or conn.get("requested_organization_id") or adp.requested_organization_id()
    ident = {"server_url": r_url or None, "organization_id": org or None}
    fetched: dict[str, list[Any] | None] = {}
    degraded, warns, errs, ok = [], [], [], 0
    for sec, col, rname in _COLS:
        in_c = cid is not None and sec in {"workers", "gpus", "models"}
        kw = {"resource_name": rname, "params": {"cluster_id": cid} if in_c else None}
        try:
            items = adp.list_items_json(col, **kw, paginate=True)
        except E.APIError as exc:
            if (sc := exc.details.get("status_code")) not in _DEGRADE:
                raise
            fetched[sec] = None
            degraded.append(sec)
            errs.append(exc)
            m = f"Fleet status section '{sec}' is unavailable (HTTP {sc})."
            dw = {"section": sec, "collection": col, "status_code": sc}
            warns.append(_ri(code="status_section_unavailable", message=m, details=dw))
            continue
        ok += 1
        if sec == "clusters" and cid is not None:
            items = [i for i in items if _in(i, "id") == cid]
            if not items:
                d_nf = {"cluster_id": cid, "reason": "cluster_not_found"}
                raise E.ValidationError(f"Cluster {cid} was not found.", details=d_nf)
        elif in_c:
            items = [i for i in items if _in(i, "cluster_id") in (None, cid)]
        fetched[sec] = items
    if ok == 0:
        d_f = {**errs[0].details, "failed_sections": degraded}
        raise E.APIError(errs[0].message, code=errs[0].code, details=d_f)
    ws, wc, wa = _sum_workers(fetched.get("workers"))
    gs, gc = _sum_gpus(fetched.get("gpus"))
    ms, mc, ma = _sum_models(fetched.get("models"))
    rs, ra = _sum_routes(fetched.get("routes"), cluster_id=cid)
    w_in, g_in = (ws["observed"], wc), (gs["observed"], gc)
    cs, ca = _sum_clusters(fetched.get("clusters"), w_in, g_in, (ms["observed"], mc))
    zeros = (cs["not_ready"], ws["unhealthy"], ws["unreachable"], ms["not_ready"])
    h = not degraded and not any(zeros) and (cid is not None or rs["not_ready"] == 0)
    attn = [*ca, *wa, *ma, *([] if cid is not None else ra)]
    out = {"identity": ident, "filters": {"cluster_id": cid}, "healthy": h}
    out |= {"clusters": cs, "workers": ws, "gpus": gs, "models": ms, "routes": rs}
    return {**out, "degraded_sections": degraded, "attention": attn}, warns


def _select_row(matches, req_org, c_own):
    if not matches:
        return None
    tid = VU.int_or_none(req_org, coerce=True) if req_org is not None else c_own
    has_s = req_org is not None or c_own is not None
    if has_s and (type(tid) is not int or tid <= 0):
        return None
    if len(matches) == 1:
        r = matches[0]
        o = r.get("owner_principal_id")
        if tid is not None and o is not None and (type(o) is not int or o != tid):
            return None
        return r, None
    for r in matches:
        o = r.get("owner_principal_id")
        bad_o = o is not None and (type(o) is not int or o <= 0)
        if "owner_principal_id" not in r or bad_o:
            return None
    plats = [r for r in matches if r.get("owner_principal_id") is None]
    if len(plats) > 1:
        return None
    prow = plats[0] if plats else None
    if tid is not None:
        orgs = [r for r in matches if r.get("owner_principal_id") == tid]
        if len(orgs) > 1:
            return None
        if orgs:
            return (orgs[0], prow) if prow is not None else (orgs[0], None)
    return (prow, None) if prow is not None else None


def _compare_versions(v1, v2):
    def _exp(v):
        if v is None:
            return []
        out, tags = [], {"alpha": -3, "beta": -2, "rc": -1}
        s = v.replace("-", ".").replace("_", ".").replace("+", ".")
        for tok in s.split("."):
            if tok.isascii() and tok.isdigit():
                out.append(int(tok))
            elif hit := next((p for p in tags if tok.startswith(p)), None):
                out.append([tags[hit], *(ord(c) for c in tok[len(hit) :])])
            else:
                out.append([ord(c) for c in tok])
        return out

    l_v, r_v = (v1 or "").removeprefix("v"), (v2 or "").removeprefix("v")
    if l_v == r_v:
        return 0
    p1, p2 = _exp(l_v), _exp(r_v)
    (p2 if len(p1) > len(p2) else p1).extend([0] * abs(len(p1) - len(p2)))
    for a, b in zip(p1, p2, strict=False):
        if isinstance(a, list) != isinstance(b, list):
            a, b = (a, [b]) if isinstance(a, list) else ([a], b)
        if a != b:
            return -1 if a < b else 1
    return 0


def resolve_target_version(
    *,
    version_configs: Mapping[str, Any],
    default_version: str | None = None,
    is_built_in: bool = False,
    version: str | None = None,
) -> str | None:
    """Resolve the effective backend version matching GPUStack 2.3.0 semantics."""
    if (tv := version or default_version) in version_configs:
        return tv
    if version_configs and not is_built_in:
        try:
            return max(version_configs, key=cmp_to_key(_compare_versions))
        except Exception:
            return max(version_configs.keys(), default=None)
    return None


def _dep_rec(target, ident, ver, vals):
    fh = {k: configuration_digest({k: v}) for k, v in sorted(vals.items())}
    d = {"target": target, "status": "bound", "identity": ident}
    d |= {"resolved_version": ver, "configuration_hash": configuration_digest(vals)}
    return {**d, "field_hashes": fh, "image_identity": "digest_unknown"}


def _merge_backend_rows(p_row, o_row):
    merged = deepcopy(o_row)
    for k, pv in p_row.items():
        if k not in _NO_FB and merged.get(k) is None and pv is not None:
            merged[k] = deepcopy(pv)
    for f in ("enabled", "is_built_in"):
        of, pf = o_row.get(f), p_row.get(f)
        ok_b = type(of) in (bool, type(None)) and type(pf) in (bool, type(None))
        if ok_b and (of is not None or pf is not None):
            merged[f] = bool(of) or bool(pf)
    for mf in ("version_configs", "built_in_version_configs"):
        pm, om = p_row.get(mf), o_row.get(mf)
        for mv in (pm, om):
            if mv is not None and not isinstance(mv, dict):
                raise ValueError(f"invalid {mf}")
        if pm is not None or om is not None:
            merged[mf] = {**deepcopy(pm or {}), **deepcopy(om or {})}
    return merged


def _unv(tgt, key):
    d = {"reason": "backend_dependency_unverified", "target": tgt}
    return E.UserActionRequiredError(_E[key], details=d)


def observe_backend_dependency(
    client: Any, spec: Mapping[str, Any], **opts: Any
) -> dict[str, Any]:
    """Hash raw backend configuration so server fields remain bound to the plan."""
    adp, c_own = adapt_client(client), opts.get("cluster_owner_principal_id")
    kw = {"resource_name": "inference backends", "params": {"include_deprecated": True}}
    rows = adp.list_items_json("inference_backends", **kw, paginate=True)
    req_org, records = adp.requested_organization_id(), []
    targets = [("model", spec)]
    for r in spec.get("roles") or []:
        ov = {k: v for k, v in r.items() if v is not None}
        targets.append((f"roles.{r['name']}", {**spec, **ov}))
    for target, stg in targets:
        name = stg.get("backend")
        dn = _dn(name)
        matches = [r for r in rows if r.get("backend_name") == name]
        if not matches:
            matches = [r for r in rows if _dn(r.get("backend_name")) == dn]
        if not matches and dn == "Custom":
            ic = {"id": None, "backend_name": "Custom", "owner_principal_id": None}
            ic["created_at"], ic["scope_status"] = None, "unseeded"
            records.append(_dep_rec(target, ic, None, {}))
            continue
        if (sel := _select_row(matches, req_org, c_own)) is None:
            raise _unv(target, "u1")
        prim, pbase = sel
        try:
            row = _merge_backend_rows(pbase, prim) if pbase is not None else prim
            vs = row.get("version_configs") or {}
            bvs = row.get("built_in_version_configs") or {}
            bn, ib = row.get("backend_name"), row.get("is_built_in", False)
            dv, rt = row.get("default_version"), stg.get("backend_version")
            _st = (str, type(None))
            ok = isinstance(vs, dict) and isinstance(bvs, dict) and isinstance(bn, str)
            ok = ok and type(ib) is bool and isinstance(dv, _st) and isinstance(rt, _st)
            if not (ok and all(isinstance(k, str) for k in {**bvs, **vs})):
                raise ValueError("invalid backend metadata")
            vkw = {"version_configs": {**bvs, **vs}, "default_version": dv}
            ver = resolve_target_version(**vkw, is_built_in=ib, version=rt)
        except (TypeError, ValueError):
            raise _unv(target, "u2") from None
        vals = {k: v for k, v in row.items() if k not in _REC_META}
        env, defs = stg.get("env"), vals.get("default_env")
        if isinstance(env, Mapping):
            if isinstance(defs, dict) and (
                rem := {k: v for k, v in defs.items() if k not in env}
            ):
                vals["default_env"] = rem
            elif defs is None or isinstance(defs, dict):
                vals.pop("default_env", None)
        rv = stg.get("backend_version")
        vk = ver or rv or row.get("default_version")
        if rv and (ver == rv or rv in bvs):
            vals.pop("default_version", None)
        sc, sb = vs.get(vk), bvs.get(vk)
        no_fw = isinstance(sc, dict) and sc.get("run_command")
        no_fw = bool(no_fw and sc.get("built_in_frameworks") is None)
        if stg.get("run_command") or (rv and bool(no_fw)):
            vals.pop("default_run_command", None)
        if any(isinstance(x, dict) and x.get("entrypoint") for x in (sc, sb)):
            vals.pop("default_entrypoint", None)
        for fld, cfg in (("version_config", sc), ("built_in_version_config", sb)):
            c = deepcopy(cfg)
            if isinstance(c, dict):
                for ov in ("image_name", "run_command"):
                    if stg.get(ov):
                        c.pop(ov, None)
                fw = c.get("built_in_frameworks")
                if isinstance(fw, list) and all(isinstance(i, str) for i in fw):
                    c["built_in_frameworks"] = sorted(fw)
            vals[fld] = c
        ss = "declared" if "owner_principal_id" in prim else "unknown"
        ident = {k: prim.get(k) for k in _IK} | {"scope_status": ss}
        if pbase is not None:
            ident["platform_identity"] = {k: pbase.get(k) for k in _IK}
        records.append(_dep_rec(target, ident, ver, vals))
    return {"status": "bound", "records": records}


def validate_backend_dependency(planned: Any) -> None:
    """Ensure a deployment plan carries valid bound backend dependency evidence."""
    recs = planned.get("records") if isinstance(planned, dict) else None
    ok_p = isinstance(planned, dict) and planned.get("status") == "bound"
    if not (ok_p and isinstance(recs, list) and recs):
        raise E.PlanInvalidError(_E["miss"], details=_BM_D)
    for r in recs:
        ok_b = isinstance(r, dict) and r.get("status") == "bound"
        if not (ok_b and isinstance(r.get("target"), str)):
            raise E.PlanInvalidError(_E["miss"], details=_BM_D)
        rg = r.get
        if not (
            isinstance(rg("identity"), dict) and isinstance(rg("field_hashes"), dict)
        ):
            raise E.PlanInvalidError(_E["miss"], details=_BM_D)


def recheck_backend_dependency(
    client: Any, spec: Mapping[str, Any], planned: Any, **opts: Any
) -> dict[str, Any]:
    """Re-observe backend configuration before apply and fail if it drifted."""
    validate_backend_dependency(planned)
    try:
        cid = opts.get("cluster_owner_principal_id")
        cur = observe_backend_dependency(client, spec, cluster_owner_principal_id=cid)
    except E.CLIError as cause:
        d = {"reason": "backend_dependency_unverified", "replan_required": True}
        raise E.UserActionRequiredError(_E["reobs"], details=d) from cause
    if planned != cur:
        chg: set[str] = set()
        bf = {r["target"]: r for r in planned["records"]}
        af = {r["target"]: r for r in cur["records"]}
        for t in bf.keys() | af.keys():
            old, new = bf.get(t, {}), af.get(t, {})
            oh, nh = old.get("field_hashes", {}), new.get("field_hashes", {})
            df = {f"{t}.{f}" for f in oh.keys() | nh.keys() if oh.get(f) != nh.get(f)}
            chg.update(df)
            for f in ("identity", "status", "resolved_version"):
                if old.get(f) != new.get(f):
                    chg.add(f"{t}.{f}")
        d = {"reason": "backend_dependency_changed", "replan_required": True}
        d["changed_fields"] = sorted(chg)
        raise E.PlanExpiredError(_E["chg"], details=d)
    return cur
