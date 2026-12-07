"""Read-only model, instance, route, model-file, and wait-progress observation."""

from __future__ import annotations

import os
import shutil
import sys
import unicodedata
from contextlib import suppress
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..clients.watch_stream import watch_collection
from ..core import control_input as _ci
from ..core import errors as _er
from ..core import redaction as _rd
from ..core import value_utils as _vu
from ..output.event_stream import EventStream, scrub_event_identity
from ..output.rendering import download_percentage
from ..output.terminal import terminal_text
from ..resources import route_management as _rm
from ..resources.write_workflow import redact_instance_record, run_write
from . import configuration_identity as _cfg

resolve_route_identity = _rm.resolve_route_identity
validate_categories_filter = _rm.validate_categories_filter

_t, _w, _z = _cfg._t, _cfg._w, _cfg._z
_NO = "not_sent"
_PK = ("phase", "ready_replicas", "observation_stale")
_G = "name source cluster_id replicas ready_replicas created_at updated_at;;id path local_path resolved_path worker_id worker_name cluster_id state ready;;id local_path local_dir resolved_paths name source model_scope_model_id model_scope_file_path huggingface_repo_id huggingface_filename is_lora base_model cleanup_on_delete state state_message download_progress size worker_id worker_name cluster_id owner_principal_id;;id model_id worker_id cluster_id port pid restart_count;;name model_name worker_name backend;;ports gpu_indexes gpu_addresses;;download_progress computed_resource_claim distributed_servers;;replicas ready_replicas cluster_id;;route_id route_name target_count active_target_count targets;;model_id model_name cluster_id instance_ids instances_observed route_targets_observed route_ids route_names configuration_hash configuration_revision;;source state replicas ready_replicas;;source observed states count;;source observed route_count target_count active_target_count;;id name state worker_id worker_name restart_count state_message updated_at;;id name state route_id route_name model_id weight;;instance_id state instance_name state_message message updated_at"
_GP = [_t(x) for x in _G.split(";;")]
MODEL_SORTABLE_FIELDS, _SAFE_FILE_FIELDS, _FILE_RECORD_FIELDS = _GP[:3]
_INST_INT, _INST_STR, _IL, _IO, _M_INT, _GRT_K = _GP[3:9]
_ID_K, _EK0, _EK1, _EK2, _II_K, _RT_K, _IS_K = _GP[9:]
_BA_S = "ascend-mindie=mindie ascend_mindie=mindie custom=custom lmdeploy=lmdeploy lmdeploy_turbomind=lmdeploy mindie=mindie ollama=ollama sglang=sglang text-generation-inference=tgi tgi=tgi vllm=vllm vox-box=vox-box vox_box=vox-box voxbox=vox-box"
_BD_S = "custom=Custom lmdeploy=LMDeploy mindie=MindIE ollama=Ollama sglang=SGLang tgi=TGI vllm=vLLM vox-box=VoxBox"
_BACKEND_ALIASES = dict(p.split("=") for p in _t(_BA_S))
_BACKEND_DISPLAY = dict(p.split("=") for p in _t(_BD_S))
LOG_FAILURE_STATES = ("error", "unreachable")
_PRIMARY_PATH_FIELDS = ("path", "local_path", "resolved_path")
_FALLBACK_PATH_FIELDS = ("local_dir", "model_path")
_NON_PUBLIC_REL_FIELDS = frozenset({"instances", "draft_instances"})
_M_GS = "id owner_principal_id ready_replicas created_at updated_at has_stale_lora_instances state state_message role_status stale degradations restarting_since deleted_at;;description source backend backend_version placement_strategy image_name run_command access_policy;;backend_parameters speculative_config worker_selector gpu_selector gpu_type_selector extended_kv_cache scaling_schedule lora_list;;cpu_offloading distributed_inference_across_workers restart_on_error distributable generic_proxy native_anthropic_api;;huggingface_repo_id huggingface_filename model_scope_model_id model_scope_file_path local_path"
_MUE, _M_STR, _M_JSON, _M_RAW, _M_OPT = (_w(x) for x in _M_GS.split(";;"))
_MODEL_UPDATE_EXCLUDED_FIELDS = _MUE
_gf, _in, _sn, _js = _vu.get_field, _vu.int_or_none, _vu.string_or_none, _vu.jsonable
_pt = _rd.public_text_or_none
_FP_S = "unknown=observation:model_observation_incomplete;stopped=stopped:model_stopped;error=runtime_failed:model_instance_error;degraded=runtime_partial_ready:partial_model_readiness"
_FIXED_P = {k: tuple(v.split(":")) for k, v in (p.split("=") for p in _FP_S.split(";"))}
_E_S = "lim=Model list limit must be greater than zero.;;cid=Cluster id must be greater than zero.;;w_lim=Client-side --limit is not applied to server watch streams.;;mf_pos=Model file id must be a positive integer.;;mf_yes=Resetting a model file requires explicit --yes; no request was sent.;;sel1=Exactly one model selector must be provided.;;nm_nf=GPUStack model was not found.;;nm_dup=Multiple GPUStack models matched the requested name; choose an id instead.;;rt_unv=The selected route identity could not be verified; use an explicit model id or a route with effective_name.;;rt_nf=GPUStack model route was not found.;;rt_none=The selected route does not currently point to a concrete model target.;;rt_many=The selected route currently points to multiple models; choose a model name or id instead.;;rt_unavail=GPUStack client does not expose model_route_targets; route details are omitted.;;rt_fail=Failed to query model route targets from GPUStack."
_E = dict(p.split("=", 1) for p in _E_S.split(";;"))
_vr = _cfg._errs(_E)[1]
_sdict = _cfg._sdict


def _s(o, k):
    return _sn(_gf(o, k), coerce=True, allow_enum=True)


def _i(o, k):
    return _in(_gf(o, k), coerce=True)


def _j(o, k):
    return _js(_gf(o, k))


def _p(o, k):
    return _pt(_gf(o, k), preserve_url_locations=False)


def _bad_rep(r, rr):
    return r is None or r < 0 or (r > 0 and (rr is None or rr < 0))


def _stamps(d, o):
    d |= {k: stringify(_gf(o, k)) for k in ("created_at", "updated_at")}


def model_file_path(item):
    """Return the first resolved path exposed by a model-file record."""
    res = _gf(item, "resolved_paths")
    seq = list(res) if isinstance(res, list) else []
    vals = [_gf(item, f) for f in _PRIMARY_PATH_FIELDS] + seq
    vals.extend(_gf(item, f) for f in _FALLBACK_PATH_FIELDS)
    return next((p for v in vals if (p := _sn(v))), None)


def absolute_model_file_path(item):
    """Return a model-file path suitable for an explicit local_path input."""
    return p if (p := model_file_path(item)) and p.startswith("/") else None


def model_file_ready(item):
    """Interpret GPUStack's ready state for a model-file record."""
    rs = {"ready", "available", "completed"}
    return _gf(item, "ready") is True or _sn(_gf(item, "state")) in rs


def redact_model_file_changed_fields(payload):
    """Scrub model-file watch changed_fields without projecting missing keys."""
    return _sdict({k: v for k, v in payload.items() if k not in _NON_PUBLIC_REL_FIELDS})


def safe_model_file(item):
    """Project only non-sensitive identity and readiness fields."""
    proj = {k: val for k in _SAFE_FILE_FIELDS if (val := _gf(item, k)) is not None}
    return _sdict(proj) or proj


def model_file_record(item):
    """Project a model-file record for the public list command."""
    if not isinstance(item, dict):
        return _sdict({"raw": item}) or {"raw": item}
    proj = {"path": p} if (p := model_file_path(item)) is not None else {}
    proj |= {k: v for k in _FILE_RECORD_FIELDS if (v := item.get(k)) is not None}
    proj["ready"] = model_file_ready(item)
    return _sdict(proj) or proj


@dataclass(slots=True)
class ModelSelector:
    """One stable way to address a GPUStack model from the CLI."""

    model_id: int | None = None
    name: str | None = None
    route: str | None = None


@dataclass(slots=True)
class ModelObservation:
    """One read-only snapshot shared by status, wait, and log workflows."""

    model: Any
    instances: list[Any]
    route_targets: list[Any]
    route_targets_observed: bool = True
    instances_observed: bool = True

    @property
    def model_id(self) -> int:
        return required_int(self.model, "id", "model")

    def to_status(self):
        m, ins = self.model, [normalize_instance_status(x) for x in self.instances]
        rts = group_route_targets(self.route_targets, True)
        lc = derive_lifecycle_state(m, ins)
        kw = {"lifecycle_state": lc, "instances_observed": self.instances_observed}
        kw["route_targets_observed"] = self.route_targets_observed
        c = build_observation_contract(m, ins, rts, **kw)
        iss = []
        for it in ins:
            if it.get("state") in LOG_FAILURE_STATES or it.get("state_message"):
                sp, st = _p(it, "state_message"), it.get("state")
                v = (it.get("id"), st, _p(it, "name"), sp, sp, it.get("updated_at"))
                iss.append(_z(_IS_K, *v))
        iss.sort(key=lambda x: x.get("updated_at") or "", reverse=True)
        out = {"model": normalize_model_status(m), "lifecycle_state": lc}
        out |= {"instance_summary": summarize_instances(ins), "instances": ins}
        return out | {"routes": rts, "recent_issues": iss[:5]} | c


def observe_model(client, *, selector, **kw):
    """Resolve one model and collect its current instances and route targets."""
    model, warnings = resolve_model_selector(client, selector)
    mid = required_int(model, "id", "model")
    insts, rts, rt_obs = list_model_instances(client, mid), [], False
    if kw.get("include_route_targets", True):
        req = kw.get("route_targets_required", False)
        rts, rw = list_model_route_targets(client, model_id=mid, required=req)
        warnings.extend(rw)
        rt_obs = not rw
    return ModelObservation(model, insts, rts, rt_obs), warnings


def _list_params(opts):
    g = opts.get
    lim, cid, be0 = g("limit"), g("cluster_id"), g("backend")
    cats, sort_by = g("categories"), g("sort_by")
    _vr(lim is not None and lim <= 0, "lim", limit=lim)
    _vr(cid is not None and cid <= 0, "cid", cluster_id=cid)
    cats = validate_categories_filter(cats, label="model")
    sk = {"allowed_fields": MODEL_SORTABLE_FIELDS, "resource_label": "models"}
    ns = _ci.validate_sort_by(sort_by, **sk) if sort_by is not None else None
    be = None
    if be0 is not None and (sb := be0.strip()):
        be = _BACKEND_DISPLAY.get(_BACKEND_ALIASES.get(sb.lower(), ""), sb)
    base = {"search": g("search"), "state": g("state"), "cluster_id": cid}
    raw = base | {"backend": be, "sort_by": ns, "categories": cats or None}
    params = {k: v for k, v in raw.items() if v is not None and v != ""}
    flt = base | {"backend": be0, "categories": cats, "limit": lim}
    if ns is not None:
        flt["sort_by"] = ns
    return params, flt


def list_deployed_models(client, **opts):
    """List deployed models without resolving routes or mutating state."""
    p, flt = _list_params(opts)
    kw = {"resource_name": "models", "params": p, "paginate": True}
    rows = adapt_client(client).list_items_json("models", **kw)
    norm = [normalize_model_list_item(x) for x in rows][: opts.get("limit")]
    return {"models": norm, "count": len(norm), "filters": flt}, []


def watch_models(client, *, events, watch_timeout=60.0, max_events=None, **opts):
    """Stream deployed model collection watch events via EventStream."""

    def _fmt(ev_k, item):
        ps = [f"model {ev_k}"]
        for k in ("id", "name", "state"):
            if (v := item.get(k)) is not None and (k == "id" or v):
                ps.append(f"{k}={v}")
        if item.get("replicas") is not None or item.get("ready_replicas") is not None:
            ps.append(f"ready={item.get('ready_replicas')}/{item.get('replicas')}")
        return " ".join(ps)

    p, _ = _list_params(opts)
    if opts.get("limit") is not None:
        d = {"code": "watch_client_filter_ignored", "message": _E["w_lim"]}
        events.emit("warning", d | {"details": {"client_side_filters": ["limit"]}})
    wk = {"events": events, "pretty_formatter": _fmt, "params": p or None}
    wk |= {"scrub_item": normalize_model_list_item, "watch_timeout": watch_timeout}
    wk |= {"scrub_changed": lambda x: _sdict(x, False), "max_events": max_events}
    return watch_collection(client, "/v2/models", resource_name="model", **wk)


def get_model_status(client, *, selector):
    """Collect model, instance, and route state from one observation snapshot."""
    obs, warnings = observe_model(client, selector=selector)
    return obs.to_status(), warnings


def reset_model_file(client, *, file_id, yes=False, dry_run=False, url=""):
    """Reset one non-ready model file download after preflight checks."""
    op, ra = "models file-reset", "model_file_already_ready"
    bad_id = type(file_id) is not int or file_id <= 0
    _vr(bad_id, "mf_pos", id=file_id, request_outcome=_NO)
    if not dry_run and not yes:
        det = {"reason": "confirmation_required", "operation": op, "id": file_id}
        det |= {"resource": "model-files", "request_outcome": _NO}
        raise _er.UserActionRequiredError(_E["mf_yes"], details=det)
    ad, rpath = adapt_client(client), f"/v2/model-files/{file_id}/reset"
    mf_kw = {"resource_name": "model file"}

    def read_rec():
        return model_file_record(ad.get_item_json("model_files", file_id, **mf_kw))

    def _is_rdy(rec):
        return rec.get("ready") is True or rec.get("state") == "ready"

    def before_write():
        if _is_rdy(rec := read_rec()):
            m = f"Model file {file_id} is already ready; reset was not sent."
            kw = {"reason": ra, "id": file_id, "state": rec.get("state")}
            _vr(True, m, **kw, request_outcome=_NO)
        return rec

    if dry_run:
        rec = read_rec()
        dt = {"id": file_id, "resource": rec, "observation": {"status": "not_written"}}
        if _is_rdy(rec):
            dt |= {"eligible": False, "preflight_blocker": ra}
        kw = {"operation": op, "method": "POST", "path": rpath, "payload": {}}
        return _ci.build_dry_run_preview(**kw, details=dt)
    try:
        rk = {"yes": yes, "url": url, "operation": op, "resource": "model-files"}
        rk |= {"item_id": file_id, "before_write": before_write, "observe": read_rec}
        rk["changes"] = {"id": file_id, "action": "reset"}
        rk["write"] = lambda: ad.post_json(rpath, {})
        ok_s = {"downloading", "ready"}
        rk["verify"] = lambda o: o.get("id") == file_id and o.get("state") in ok_s
        return run_write(**rk)
    except _er.CLIError as err:
        if "recovery_command" in err.details:
            cmd = f"gpustackctl models file-get --id {file_id} --output json"
            err.details["recovery_command"] = cmd
            if isinstance(err.data, dict):
                err.data["recovery_command"] = cmd
        raise


def resolve_model_selector(client, selector, *, require_verified_route=False):
    """Resolve one CLI model selector to its current GPUStack model."""
    s = selector
    ch = sum((s.model_id is not None, bool(s.name), bool(s.route)))
    _vr(ch != 1, "sel1", id=s.model_id, name=s.name, route=s.route)
    if s.model_id is not None:
        return get_model(client, s.model_id), []
    if s.route is None:
        return find_model_by_name(client, s.name), []
    rn = s.route or ""
    resolved, warnings = resolve_route_identity(client, rn)
    bad_v = require_verified_route and not resolved.get("identity_verified", False)
    _vr(bad_v, "rt_unv", route=rn)
    rid = _in(resolved.get("id"), coerce=True)
    rname = _s(resolved, "lookup_name") or _s(resolved, "name") or rn
    rkw = {"route_id": rid, "route_name": None if rid is not None else rname}
    targets, _ = list_model_route_targets(client, **rkw, required=True)
    kf, exp = ("route_id", rid) if rid is not None else ("route_name", rname)
    ok_fn = _i if rid is not None else _s
    exact = [t for t in targets if ok_fn(t, kf) == exp]
    _vr(not exact, "rt_nf", route=rn)
    mids = sorted({mid for t in exact if (mid := _i(t, "model_id")) is not None})
    if not mids:
        raise _er.UserActionRequiredError(_E["rt_none"], details={"route": rn})
    if len(mids) > 1:
        ms = [normalize_model_identity(get_model(client, mid)) for mid in mids]
        det = {"route": rn, "models": ms}
        raise _er.UserActionRequiredError(_E["rt_many"], details=det)
    return get_model(client, mids[0]), warnings


def find_model_by_name(client, name):
    kw = {"resource_name": "models", "params": {"search": name}, "paginate": True}
    ms = adapt_client(client).list_items("models", **kw)
    matches = [x for x in ms if _s(x, "name") == name]
    _vr(not matches, "nm_nf", name=name)
    _vr(len(matches) > 1, "nm_dup", name=name, model_ids=[_i(x, "id") for x in matches])
    return get_model(client, required_int(matches[0], "id", "model"))


def get_model(client, model_id):
    return adapt_client(client).get_item_json("models", model_id, resource_name="model")


def list_model_instances(client, model_id):
    kw = {"resource_name": "model instances", "params": {"model_id": model_id}}
    return adapt_client(client).list_items_json("model_instances", **kw, paginate=True)


def list_model_route_targets(client, *, required, **kw):
    pairs = ((k, kw.get(k)) for k in ("model_id", "route_id", "route_name"))
    params = {k: v for k, v in pairs if v is not None and (k != "route_name" or v)}
    m, ri = "model_route_targets", _vu.render_issue
    lkw = {"resource_name": "model route targets", "params": params or None}
    try:
        return adapt_client(client).list_items_json(m, **lkw, paginate=True), []
    except (_er.DependencyError, _er.APIError) as exc:
        if required:
            raise
        if isinstance(exc, _er.DependencyError):
            d = exc.details if isinstance(exc.details, dict) else {}
            ma, mm = d.get("missing_attribute"), d.get("missing_method")
            if ma == m or mm == f"{m}.list":
                return [], [ri("route_targets_unavailable", _E["rt_unavail"])]
        det = {"reason": _rd.scrub_log_text(str(exc), preserve_url_locations=True)}
        return [], [ri("route_target_lookup_failed", _E["rt_fail"], details=det)]


def group_route_targets(route_targets, _full=False):
    grouped = {}
    for item in route_targets:
        key = (_i(item, "route_id"), _p(item, "route_name"))
        grp = grouped.setdefault(key, _z(_GRT_K, *key, 0, 0, []))
        t = normalize_route_target(item)
        t = {**_sdict(item, False), **t} if _full else t
        grp["target_count"] += 1
        grp["active_target_count"] += int(t["state"] == "active")
        grp["targets"].append(t)
    vs = grouped.values()
    return sorted(vs, key=lambda x: (x["route_name"] or "", x["route_id"] or 0))


def derive_lifecycle_state(model, instances):
    if roles := _gf(model, "roles"):
        if _gf(model, "replicas") == 0:
            return "stopped"
        rs = _gf(model, "role_status")
        ok_s = _gf(model, "state") == "running" and isinstance(rs, dict)
        if ok_s and isinstance(roles, list):
            dis = _gf(model, "disaggregation")
            all_r = isinstance(dis, dict) and dis.get("readiness") == "all"

            def _rok(r):
                st = rs.get(rn) if (rn := _gf(r, "name")) else None
                nd = (_in(_gf(r, "replicas"), coerce=True) or 1) if all_r else 1
                ok_d = isinstance(st, dict)
                return ok_d and (_in(st.get("ready"), coerce=True) or 0) >= nd

            if all(_rok(r) for r in roles):
                return "ready"
        return "error" if _gf(model, "state") == "error" else "not_ready"
    reps, ready_reps = _i(model, "replicas"), _i(model, "ready_replicas")
    if _bad_rep(reps, ready_reps):
        return "unknown"
    ready_reps = ready_reps or 0
    if reps == 0:
        return "stopped"
    if ready_reps >= reps:
        return "ready"
    if {x.get("state") for x in instances}.intersection(LOG_FAILURE_STATES):
        return "error"
    return "degraded" if ready_reps > 0 else "not_ready"


def build_observation_contract(model, instances, routes, *, lifecycle_state, **kw):
    """Build stable machine fields for read-only model observations."""
    robs = kw.get("route_targets_observed", True)
    iobs = kw.get("instances_observed", True)
    reps, ready_reps = _i(model, "replicas"), _i(model, "ready_replicas")
    if _bad_rep(reps, ready_reps):
        lifecycle_state = "unknown"
    rts = [t for r in routes for t in r.get("targets", []) if isinstance(t, dict)]
    act = [t for t in rts if t.get("state") == "active"]
    rev = _cfg.configuration_revision(model)
    rsns, mf = rev["missing_field_reasons"], rev["missing_fields"]
    for field, val in list(rev["configuration"].items()):
        if _cfg.scrub_public(val, preserve_locations=True) != val:
            del rev["configuration"][field]
            if field not in mf:
                mf.append(field)
            rsns[field], rev["complete"] = "redacted_secret", False
    mf.sort()
    rev["hash"] = _cfg.configuration_digest(rev["configuration"])
    rnames = [rn for r in routes if (rn := _p(r, "route_name"))]
    iids = [x.get("id") for x in instances if x.get("id")]
    rids = [r.get("route_id") for r in routes if r.get("route_id")]
    v1 = (_i(model, "id"), _p(model, "name"), _i(model, "cluster_id"), iids, iobs, robs)
    ident = _z(_ID_K, *v1, rids, rnames, rev["hash"], rev)
    for key in ("organization_id", "owner_principal_id"):
        if (val := _i(model, key)) is not None:
            ident[key] = val
    if lifecycle_state in _FIXED_P:
        phase, reason = _FIXED_P[lifecycle_state]
    elif lifecycle_state == "not_ready":
        em = iobs and instances == []
        phase = "model_instance_starting" if em else "runtime_starting"
        reason = "model_instance_missing" if em else "model_not_ready"
    elif not (robs and routes and act):
        r = "route_observation_unknown" if not robs else "route_target_missing"
        phase = "route_readiness"
        reason = "route_target_not_ready" if robs and routes else r
    else:
        phase, reason = "ready", None
    e0 = _z(_EK0, "model", lifecycle_state, reps, ready_reps)
    sts = summarize_instances(instances)["state_counts"] if iobs else None
    e1 = _z(_EK1, "instances", iobs, sts, len(instances) if iobs else None)
    ev2 = (len(routes), len(rts), len(act)) if robs else (None, None, None)
    e2 = _z(_EK2, "route_targets", robs, *ev2)
    nxt = []
    if (sel := ident.get("model_id")) is not None:
        cnt_n = 1 + ((not iobs) or bool(instances))
        for k, s in (("observe", "status"), ("logs", "logs"))[:cnt_n]:
            d = {"kind": k, "requires_confirmation": False, "reason": reason}
            nxt.append(d | {"command": f"gpustackctl models {s} --id {sel}"})
    out = {"state": lifecycle_state, "phase": phase, "reason": reason}
    return out | {"evidence": [e0, e1, e2], "next_actions": nxt, "identity": ident}


def summarize_instances(instances):
    counts = {}
    for item in instances:
        st = item.get("state") or "unknown"
        counts[st] = counts.get(st, 0) + 1
    return {"count": len(instances), "state_counts": counts}


def normalize_model(model):
    """Return the stable public model shape with empty defaults for omitted fields."""
    return _sdict(_norm_model(model), False)


def normalize_model_status(model):
    """Return the complete safe model record used only by models status."""
    return {**_sdict(model, False), **normalize_model(model)}


def normalize_model_for_update(model, *, include_fields=frozenset()):
    """Return a safe mutation snapshot, including requested newer fields."""
    return _sdict(_norm_model(model, True, True, include_fields), False)


def _norm_model(model, pn=False, pu=False, uf=None):
    pl = normalize_model_identity(model)
    cats, meta = _j(model, "categories"), _j(model, "meta")
    pl["categories"] = cats if pn else (cats or [])
    pl["meta"] = meta if pn else (meta or {})
    for ks, fn in ((_M_STR, _s), (_M_INT, _i), (_M_JSON, _j), (_M_RAW, _gf)):
        for k in ks:
            pl[k] = fn(model, k)
    _stamps(pl, model)
    for k in _M_OPT:
        if (val := _gf(model, k)) is not None:
            pl[k] = _js(val)
    if pu and isinstance(raw := _js(model), dict):
        ex = _MODEL_UPDATE_EXCLUDED_FIELDS
        for k, val in raw.items():
            if k not in pl and k not in ex and (uf is None or k in uf):
                pl[k] = _js(val)
    return pl


def normalize_model_list_item(model):
    """Return the complete safe API representation used by models list."""
    pl, st = _sdict(model, False), state(model)
    st = derive_lifecycle_state(model, []) if st == "unknown" else st
    pl |= {"id": _i(model, "id"), "name": _p(model, "name"), "state": st}
    pl |= {"source": _s(model, "source"), "backend": _s(model, "backend")}
    pl |= {k: _i(model, k) for k in _M_INT}
    _stamps(pl, model)
    return pl


def normalize_model_identity(model):
    return {"id": _i(model, "id"), "name": _p(model, "name")}


def normalize_instance(item):
    safe = redact_instance_record(item)
    out = {k: _in(safe.get(k), coerce=True) for k in _INST_INT}
    for k in _INST_STR:
        out[k] = _sn(safe.get(k), coerce=True, allow_enum=True)
    out["state"] = state(safe)
    out["state_message"] = _pt(safe.get("state_message"), preserve_url_locations=False)
    out |= {k: safe.get(k) or [] for k in _IL} | {k: safe.get(k) for k in _IO}
    _stamps(out, item)
    return out


def normalize_instance_status(item):
    """Return the complete safe instance record used only by models status."""
    return {**redact_instance_record(item), **normalize_instance(item)}


def normalize_instance_identity(item):
    v1 = (_i(item, "id"), _p(item, "name"), state(item), _i(item, "worker_id"))
    v2 = (_p(item, "worker_name"), _i(item, "restart_count"), _p(item, "state_message"))
    return _z(_II_K, *v1, *v2, stringify(_gf(item, "updated_at")))


def normalize_route_target(item):
    vals1 = (_i(item, "id"), _p(item, "name"), _s(item, "state"), _i(item, "route_id"))
    vals2 = (_p(item, "route_name"), _i(item, "model_id"), _i(item, "weight"))
    return _z(_RT_K, *vals1, *vals2)


def state(item):
    return _s(item, "state") or "unknown"


def required_int(obj, key, resource_name):
    msg = f"GPUStack {resource_name} is missing {key}."
    _vr((value := _i(obj, key)) is None, msg, resource=resource_name, field=key)
    return value


def parse_timestamp(value):
    if isinstance(value, datetime) or not isinstance(value, str) or not value:
        return value if isinstance(value, datetime) else None
    with suppress(ValueError):
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    return None


def stringify(value):
    if value is None or isinstance(value, Enum):
        return None if value is None else str(value.value)
    return value.isoformat() if isinstance(value, (datetime, date)) else str(value)


def as_list(value):
    if value is None or isinstance(value, list):
        return [] if value is None else value
    return list(value) if isinstance(value, tuple) else [value]


class WaitProgress:
    """Render incremental deploy or restart progress separately from final JSON."""

    def __init__(self, mode, *, pretty, stream=None, identity=None, label="deploy"):
        self.stream, self.label = stream if stream is not None else sys.stderr, label
        m = mode or "auto"
        tty = pretty and self.stream.isatty() and os.environ.get("TERM") != "dumb"
        self.mode = ("tty" if tty else "plain") if m == "auto" else m
        self.events = EventStream(self.stream, jsonl=True, identity=identity)
        self.last = self.emitted = None
        self.last_change, self.active, self.active_lines = 0.0, False, 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.active:
            self.stream.write("\n\x1b[?25h")
            self.stream.flush()
            self.active = self.active_lines = 0
        if isinstance(exc, _er.CLIError) and self.mode == "jsonl":
            self.events.error(exc)

    def __call__(self, entry):
        if self.mode == "quiet":
            return
        e, dl, dp = dict(entry), download_percentage, "download_progress"
        if (pct := dl(e.pop(dp, None))) is not None:
            e[dp] = pct
        if "instances" in e:
            e["instances"] = [{**x, dp: dl(x.get(dp))} for x in e["instances"]]
        el, ks = e.get("elapsed_seconds", 0.0), (*_PK, dp)
        chg = self.last is None or any(e.get(k) != self.last.get(k) for k in ks)
        if chg or self._inst_prog(e) != self._inst_prog(self.last):
            self.last_change = el
        phase_chg = self.last is not None and e.get("phase") != self.last.get("phase")
        if isinstance(e.get("identity"), dict):
            e["identity"] = scrub_event_identity(e["identity"])
        self.last = e
        self.events.identity.update(e.get("identity") or {})
        if self.mode == "jsonl":
            return self.events.emit("progress", scrub_event_identity(e))
        if self.mode == "plain" and not self._should_emit(e):
            return
        self.emitted, phase = e, e.get("phase", "waiting")
        parts = [f"[{self.label}] {phase}"]
        if pct is not None:
            if self.mode == "tty":
                parts.append(f"[{'#' * (b := int(pct / 5))}{'-' * (20 - b)}]")
            parts.append(f"{pct:.2f}% (files)")
        elif phase == "downloading" and not any(
            x.get(dp) is not None for x in e.get("instances", [])
        ):
            parts.append("download progress unavailable")
        if "ready_replicas" in e:
            er = e.get("expected_replicas", "?")
            parts.append(f"ready {e['ready_replicas']}/{er}")
        parts.append(f"elapsed {el:.0f}s")
        if (uc := el - self.last_change) >= 30:
            parts.append(f"unchanged {uc:.0f}s")
        if e.get("observation_stale"):
            lo = e.get("last_observed_at", "unknown")
            parts.append(f"status update failed; last observed at {lo}")
        max_rc = max(
            (
                rc
                for x in e.get("instances", [])
                if isinstance(rc := x.get("restart_count"), int)
            ),
            default=0,
        )
        if phase != "ready" and max_rc > 0:
            mid = self.events.identity.get("model_id")
            hint = f"restarts={max_rc}"
            if mid is not None:
                hint += f"; inspect models logs --id {mid} --previous"
            parts.append(hint)
        if msg := e.get("message"):
            parts.append(msg)
        line = terminal_text(" | ".join(parts)).replace("\n", " ")
        if self.mode == "tty":
            self._write_tty(line, e, phase_changed=phase_chg)
        else:
            ins_s = "".join(_instance_line(x) + "\n" for x in e.get("instances", []))
            self.stream.write(line + "\n" + ins_s)
        self.stream.flush()

    def _write_tty(self, line, entry, *, phase_changed):
        sw = self.stream.write
        if not self.active:
            if (mid := self.events.identity.get("model_id")) is not None:
                sw(f"Logs: gpustackctl --pretty models logs --id {mid} --follow\n")
            sw("Ctrl+C stops waiting; the deployment is not cancelled.\n\x1b[?25l")
            self.active = True
        elif phase_changed:
            sw("\n")
        elif self.active_lines > 1:
            sw(f"\x1b[{self.active_lines - 1}A")
        size = shutil.get_terminal_size((80, 24))
        with suppress(OSError, ValueError):
            s2 = os.get_terminal_size(self.stream.fileno())
            size = s2 if s2.columns > 0 and s2.lines > 0 else size
        w, lim = max(1, size.columns - 1), min(5, max(0, size.lines - 4))
        rs0 = entry.get("instances", [])
        xs = sorted(rs0, key=lambda i: (i.get("state") == "running", str(i.get("id"))))
        rows = [line, *(_instance_line(inst) for inst in xs[:lim])]
        if len(xs) > lim:
            mid, ex = self.events.identity.get("model_id"), len(xs) - lim
            rows.append(f"  +{ex} instances; gpustackctl models status --id {mid}")

        def _fit(t):
            c = 0
            for idx, ch in enumerate(t):
                ea = unicodedata.east_asian_width(ch) in {"W", "F"}
                if (c := c + (0 if unicodedata.combining(ch) else 2 if ea else 1)) > w:
                    return t[:idx]
            return t

        sw("\r\x1b[J" + "\n".join("\x1b[2K" + _fit(r) for r in rows))
        self.active_lines = len(rows)

    def _should_emit(self, entry):
        def _pch(b, a):
            return (b is None) != (a is None) or (b is not None and abs(a - b) >= 5)

        if (prev := self.emitted) is None:
            return True
        dp = _pch(prev.get("download_progress"), entry.get("download_progress"))
        if dp or any(entry.get(k) != prev.get(k) for k in _PK):
            return True
        bi, ai = ({i[0]: i[1:] for i in self._inst_prog(x)} for x in (prev, entry))
        if bi.keys() != ai.keys():
            return True
        if any(
            st != bi[k][0] or rc != bi[k][2] or _pch(bi[k][1], p)
            for k, (st, p, rc) in ai.items()
        ):
            return True
        return entry.get("elapsed_seconds", 0) - prev.get("elapsed_seconds", 0) >= 30

    @staticmethod
    def _inst_prog(entry):
        dp, xs = "download_progress", entry.get("instances", [])
        rows = (
            (str(i.get("id")), i.get("state"), i.get(dp), i.get("restart_count"))
            for i in xs
        )
        return sorted(rows, key=lambda x: x[0])


def _instance_line(instance):
    st = instance.get("state") or "unknown"
    detail = f"  instance {instance.get('id')}: {st}"
    extras = []
    if (pct := instance.get("download_progress")) is not None:
        if str(st).lower() == "downloading":
            detail += f" {pct:.2f}%"
        else:
            extras.append(f"files {pct:.2f}%")
    if isinstance(rc := instance.get("restart_count"), int) and rc > 0:
        extras.append(f"restarts={rc}")
    w_lbl = _sn(instance.get("worker_name"), coerce=True)
    if w_lbl:
        w_lbl = _pt(w_lbl, preserve_url_locations=False)
    elif (wid := _in(instance.get("worker_id"), coerce=True)) is not None:
        w_lbl = str(wid)
    if w_lbl:
        extras.append(f"worker={w_lbl}")
    if extras:
        detail += f" ({', '.join(extras)})"
    raw_msg = _sn(instance.get("state_message"), coerce=True)
    if raw_msg and (clean_msg := _pt(raw_msg, preserve_url_locations=False)):
        collapsed = " ".join(clean_msg.split())
        if len(collapsed) > 100:
            collapsed = collapsed[:97].rstrip() + "..."
        detail += f": {collapsed}"
    return terminal_text(detail).replace("\n", " ")
