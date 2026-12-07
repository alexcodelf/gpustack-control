"""Model mutation, interactive observation, and model-file workflows."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import PurePosixPath
from time import monotonic

from ..clients.gpustack_adapter import adapt_client
from ..core import control_input as _ci
from ..core import errors as _er
from ..core import redaction as _rd
from ..core import value_utils as _vu
from ..core.read_deadline import (
    ReadDeadlineExpired,
    bounded_read,
    validate_read_deadline_runtime,
)
from ..deploy import deployment_readiness as _dr
from ..deploy.deployment_identity import require_requested_model_scope
from ..output.rendering import write_line
from ..resources.access_management import AccessShowOptions, show_route_access
from ..resources.route_management import resolve_route_identity
from ..resources.write_workflow import run_delete, write_outcome
from . import model_observation as _mo
from . import model_update_payload as _mup
from .configuration_identity import _errs, _sdict, _t, _w, _z
from .model_logs import collect_model_log_evidence

ModelObservation, ModelSelector = _mo.ModelObservation, _mo.ModelSelector
get_model_status, observe_model = _mo.get_model_status, _mo.observe_model
list_deployed_models = _mo.list_deployed_models
absolute_model_file_path = _mo.absolute_model_file_path
list_model_route_targets = _mo.list_model_route_targets
model_file_ready, model_file_record = _mo.model_file_ready, _mo.model_file_record
model_file_path, safe_model_file = _mo.model_file_path, _mo.safe_model_file
resolve_model_selector = _mo.resolve_model_selector
redact_model_file_changed_fields = _mo.redact_model_file_changed_fields
ModelUpdateRequest, UNSET = _mup.ModelUpdateRequest, _mup.UNSET
MODEL_UPDATE_SCHEMA = _mup.MODEL_UPDATE_SCHEMA
submit_model_update = _mup.submit_model_update
wait_for_existing_model_readiness = _dr.wait_for_existing_model_readiness
wait_for_instances_stopped = _dr.wait_for_instances_stopped

MODEL_SCOPE_MARKER, HUGGINGFACE_MARKER = "cache/model_scope/", "cache/huggingface/"
_V, _U, _A = _er.ValidationError, _er.UserActionRequiredError, _er.APIError
_gf, _sn, _js = _vu.get_field, _vu.string_or_none, _vu.jsonable
_pt, _sc, _req_int = _rd.public_text_or_none, _rd.scrub_log_text, _mo.required_int
_MI, _RT = "model instance", "route target"
_NO, _WOF = "not_sent", "write_observation_failed"
_MKW, _MFKW = {"resource_name": "model"}, {"resource_name": "model file"}
_REPO_F = {"model_scope": "model_scope_model_id", "huggingface": "huggingface_repo_id"}
_G = "previous_replicas stopped resumed readiness;;total_bytes unreferenced_bytes inactive_reference_bytes unknown_reference_bytes scope note;;id name replicas ready_replicas;;mode model_id previous_replicas model_name old_instance_ids request_outcome phase response readiness;;id dry_run remote_write model_before model_after changed_fields change_summary phase request_outcome verification;;model_before model_after changed_fields change_summary phase request_outcome verification restart_required update_payload next_actions;;routes_before routes_after removed_target_count status;;reference_status referenced_by referenced_model_count active_reference_count;;configuration runtime capacity_released"
_GP = [_t(x) for x in _G.split(";;")]
_RK, _DU_K, _MR_K, _RN_K, _DR_K, _WR_K, _RC_K, _SF_K, _VR_K = _GP
_E_S = "sched_stop=scaling_schedule owns replicas for this model; disable or pause the schedule instead of manually setting replicas to 0.;;sched_scale=scaling_schedule owns replicas for this model; disable the schedule instead of manually setting replicas.;;upd_desc=Inspect saved configuration and runtime state; runtime activation remains unverified.;;scale_desc=Inspect replica convergence; saving the desired count does not prove instance convergence.;;rst_cap=Restart capability discovery was interrupted; no write was sent.;;rst_ctrl=Replica-based restart cannot safely restart a role group or a model controlled by scheduled scaling.;;rst_stop=Cannot restart a stopped model; scale it above zero first.;;rst_pre=Restart preflight was interrupted; no write was sent.;;rst_drift_pre=Model changed before restart; observe it and authorize a new attempt.;;rst_drift=Model changed while observing restart; do not repeat the write.;;rst_resp=Restart was accepted but its response cannot be verified; do not resubmit.;;rst_to=Restart was accepted, but the observation deadline expired.;;rst_obs=Restart observation was interrupted; the accepted operation is retained.;;rst_int=Restart was interrupted; completed stages are retained and no write was retried automatically.;;rst_bad_inv=Restart instance inventory is outside the selected model or exceeds 256 instances.;;del_sum=Deletion accepted for model {label}; managed stop-barrier cleanup is pending on the Server.;;del_desc=Observe whether Server stop-barrier cleanup has removed the model.;;del_warn=Managed stop-barrier cleanup is pending on the Server until workers confirm workload termination.;;del_obs_p=Model deletion was accepted and stop-barrier cleanup is pending; related-target observation failed.;;del_obs_d=Model deletion was accepted and the model is no longer visible; related-target observation failed.;;int_none=No visible deployment is available; use deploy to create one.;;int_rchg=The selected route identity or deployment link changed; select it again.;;int_can=Observation cancelled; no resources were changed or inference sent.;;du_note=Sizes cover returned records only, not filesystem usage or reclaimable space. Reference counts concern visible models; unknown is not zero. An unreferenced file is not authorisation to delete it; confirm the target and disk state first.;;upd_rb=Model update was accepted, but readback failed.;;rst_sch=Restart requires an observed Server API schema.;;rst_dup=Restart instance inventory contains duplicate identities.;;mf_bad=GPUStack returned an unexpected model file payload.;;mf_pos=Model file id must be a positive integer.;;mf_id=GPUStack returned a different model file identity than requested.;;int_chg=The selected deployment changed; select it again.;;int_no_rt=Routes for the selected deployment could not be observed.;;int_miss_rt=The selected deployment has no observed route.;;int_rt_nm=An observed route is missing its name.;;int_lnk=The selected route is no longer linked to the deployment.;;w_not={cap} was not submitted; no request reached the Server.;;w_obs={cap} was accepted, but its response could not be observed safely; do not resubmit.;;w_unk={cap} outcome is unknown; inspect before any new write.;;rep0=Replica count must be zero or greater.;;rt_one=Provide at least one runtime setting to update.;;inv_rcpt=Invalid restart receipt;;stop_wait_desc=Instances stopped; best-effort GPU device telemetry attached and capacity release remains unverified.;;scale_wait_desc=Replica update applied and readiness verified; inspect runtime telemetry if load balance changes.;;dry_wait=--dry-run cannot be combined with --wait; no write is submitted.;;wait_int=Model {op} write succeeded, but waiting for convergence was interrupted; inspect status before retrying.;;gpu_unavail=Best-effort GPU device snapshot failed after stop convergence (HTTP {sc})."
_E = dict(p.split("=", 1) for p in _E_S.split(";;"))
_RSN_S = "int_none=no_visible_deployments;;int_chg=model_identity_changed;;int_no_rt=deployment_routes_unobserved;;int_miss_rt=deployment_route_missing;;int_lnk=deployment_route_changed;;int_rchg=deployment_route_changed"
_RSN = dict(p.split("=", 1) for p in _RSN_S.split(";;"))
_err, _req = _errs(_E, _RSN)
_RM_S = "wait_for_stop=stop_wait resume=resume wait_for_readiness=readiness_wait"
_RMAP = dict(p.split("=") for p in _w(_RM_S))
_RKS = "accepted completed phase observe_url record_deleted runtime_termination_confirmed message"
_BFS = "id created_at owner_principal_id cluster_id name roles disaggregation gather"
_RCPT_KS, _BASE_FS = _w(_RKS), _w(_BFS)
_RBKS = _t("accepted completed record_deleted")
_TO = ["Show status", "Read recent logs (up to 200 lines)", "Show access snippets"]


def _scmd(mid):
    return f"gpustackctl models status --id {mid}"


def _obs_act(mid, desc):
    d = {"kind": "observe", "command": f"{_scmd(mid)} --output json"}
    return d | {"requires_confirmation": False, "description": desc}


def _ver(cfg, **ex):
    return _z(_VR_K, cfg, "not_checked", "not_checked") | ex


def _rst_box(pr, st, res, rdn=None):
    return {"restart": _z(_RK, pr, st, res, rdn)}


def _diff(b_raw, a_raw, fwd, chg):
    b = _mo.normalize_model_for_update(b_raw, include_fields=fwd)
    a = _mo.normalize_model_for_update(a_raw, include_fields=fwd)
    kw = {"changed_fields": chg, "public_before": b, "public_after": a}
    return b, a, _vu.summarize_update_changes(b_raw, a_raw, **kw)


def _route_id(ad, sel, model, mid, bnd=False):
    if r := sel.route:
        rri = resolve_route_identity
        out = bounded_read(10.0, lambda: rri(ad, r)) if bnd else rri(ad, r)
        return out[0]["id"]
    nm = _gf(model, "name") or ""
    return _dr.resolve_existing_model_route_id(ad, model_id=mid, model_name=nm)


def _rpre(cls, k, mid, rsn=None, na=True, **ex):
    d = {"phase": "preflight", "request_outcome": _NO, "model_id": mid}
    if na:
        d["next_action"] = _scmd(mid)
    return _err(k, rsn, cls, **d, **ex)


def scale_model(
    client,
    *,
    selector,
    replicas,
    dry_run=False,
    wait=False,
    wait_timeout_seconds=300.0,
    wait_interval_seconds=2.0,
    progress_callback=None,
):
    """Update the desired replica count for a model."""
    return _scale_model(
        client,
        selector,
        replicas,
        "scale",
        dry_run,
        wait=wait,
        to=wait_timeout_seconds,
        iv=wait_interval_seconds,
        cb=progress_callback,
    )


def _gpu_devices_snapshot(ad, model, warns):
    cid = _gf(model, "cluster_id")
    params = {"cluster_id": cid} if isinstance(cid, int) else None
    try:
        items = bounded_read(
            5.0,
            lambda: ad.list_items_json(
                "gpu_devices",
                resource_name="GPU devices",
                params=params,
                paginate=True,
            ),
        )
    except _A as exc:
        sc = exc.details.get("status_code")
        if sc in {403, 404}:
            return None
        warns.append(
            _vu.render_issue(
                code="gpu_devices_unavailable",
                message=_E["gpu_unavail"].format(sc=sc),
                details={"status_code": sc},
            )
        )
        return None
    except (_er.DependencyError, ReadDeadlineExpired):
        return None
    out = []
    for raw in items:
        if isinstance(cid, int) and _gf(raw, "cluster_id") not in (None, cid):
            continue
        mem = _gf(raw, "memory")
        used = _gf(mem, "used") if mem is not None else _gf(raw, "memory_used")
        total = _gf(mem, "total") if mem is not None else _gf(raw, "memory_total")
        out.append(
            {
                "worker_id": _gf(raw, "worker_id"),
                "index": _gf(raw, "index"),
                "name": _pt(_gf(raw, "name"), preserve_url_locations=False),
                "memory_used": used,
                "memory_total": total,
            }
        )
    return out


def _wait_failure_state(res, v_c, *, reps, to, iv):
    key = "stopped" if reps == 0 else "ready"
    w_box = {
        "requested": True,
        "completed": False,
        key: False,
        "timeout_seconds": to,
        "poll_interval_seconds": iv,
    }
    return {
        **res,
        "verification": res["verification"]
        | _ver(v_c, replica_convergence="not_checked"),
        "wait": w_box,
    }


def _annotate_scale_wait_error(cause, partial, *, mid, op, reps):
    ed = cause.details
    if "phase" in ed:
        ed.setdefault("wait_phase", ed["phase"])
    ed.setdefault("phase", "stop_wait" if reps == 0 else "readiness")
    ed.setdefault("reason", "stop_wait_timeout" if reps == 0 else "wait_timeout")
    ed.setdefault("model_id", mid)
    ed.setdefault("operation", f"models {op}")
    ed.setdefault("replicas", reps)
    ed.setdefault("saved_replicas", partial["model_after"].get("replicas"))
    ed.setdefault("write_performed", True)
    ed.setdefault("request_outcome", "succeeded")
    ed.setdefault("next_action", _scmd(mid))
    c_data = dict(cause.data) if isinstance(cause.data, dict) else {}
    pw = dict(partial["wait"])
    if isinstance(c_data.get("wait"), dict):
        pw |= c_data["wait"]
        pw.setdefault("completed", False)
        key = "stopped" if reps == 0 else "ready"
        pw[key] = bool(pw.get("completed", False))
    cause.data = {**partial, **c_data, "wait": pw}


def _raise_scale_wait_interrupted(partial, *, mid, op, reps):
    det = {
        "reason": f"{op}_wait_interrupted",
        "phase": "stop_wait" if reps == 0 else "readiness",
        "model_id": mid,
        "operation": f"models {op}",
        "replicas": reps,
        "saved_replicas": partial["model_after"].get("replicas"),
        "write_performed": True,
        "request_outcome": "succeeded",
        "next_action": _scmd(mid),
    }
    err = _U(_E["wait_int"].format(op=op), details=det)
    err.data = partial
    raise err from None


def _scale_model(
    c,
    sel,
    reps,
    op,
    dry,
    *,
    wait=False,
    to=300.0,
    iv=2.0,
    cb=None,
):
    _req(reps < 0, "rep0", replicas=reps)
    if wait and dry:
        det = {"reason": "dry_run_conflicts_with_wait", "request_outcome": _NO}
        raise _er.ArgumentError(_E["dry_wait"], details=det)
    if wait:
        _dr.validate_wait_options(wait_timeout_seconds=to, wait_interval_seconds=iv)
        validate_read_deadline_runtime()
    req = ModelUpdateRequest({"replicas": reps})
    res, warns = _update_model_with_preflight(c, sel, req, op, dry)
    res["restart_required"] = False
    v_c = res["verification"]["configuration"]
    res["verification"] |= _ver(v_c, replica_convergence="not_checked")
    if dry:
        p = f"/v2/models/{res['id']}"
        d = {"method": "PUT", "path": p, "payload": {"replicas": reps}}
        res["operation"], res["planned_request"] = f"models {op}", d
        return res, warns
    mid = res["model_after"]["id"]
    if not wait:
        res["next_actions"] = [_obs_act(mid, _E["scale_desc"])]
        return res, warns
    partial = _wait_failure_state(res, v_c, reps=reps, to=to, iv=iv)
    try:
        if reps == 0:
            attempts = 0

            def _on_prog(entry):
                nonlocal attempts
                attempts += 1
                if cb is not None:
                    cb(entry)

            sr = wait_for_instances_stopped(
                c,
                model_id=mid,
                timeout_seconds=to,
                interval_seconds=iv,
                progress_callback=_on_prog,
            )
            res["wait"] = {
                "requested": True,
                "completed": True,
                "stopped": True,
                "attempts": attempts,
                "timeout_seconds": to,
                "poll_interval_seconds": iv,
                **sr,
            }
            res["verification"] |= _ver(v_c, replica_convergence="stopped")
            gpus = _gpu_devices_snapshot(adapt_client(c), res["model_after"], warns)
            if gpus is not None:
                res["gpu_devices"] = gpus
            res["next_actions"] = [_obs_act(mid, _E["stop_wait_desc"])]
            return res, warns
        erid = resolve_route_identity(c, sel.route)[0]["id"] if sel.route else None
        rdn, wait_warns = _wready(c, res["model_after"], sel.route, erid, to, iv, cb)
    except _er.CLIError as cause:
        _annotate_scale_wait_error(cause, partial, mid=mid, op=op, reps=reps)
        raise
    except KeyboardInterrupt:
        _raise_scale_wait_interrupted(partial, mid=mid, op=op, reps=reps)
    warns = [*warns, *wait_warns]
    wb = dict(rdn.get("wait") or {})
    wb["ready"] = bool(wb.get("completed", True))
    res["wait"] = wb
    res["verification"] |= _ver(v_c, replica_convergence="ready") | {"readiness": rdn}
    res["next_actions"] = [_obs_act(mid, _E["scale_wait_desc"])]
    return res, warns


def update_model_runtime(
    client, *, selector, backend_parameters=UNSET, speculative_config=UNSET
):
    """Replace explicitly selected runtime settings on an existing model."""
    opts = _w("--backend-parameters-json --backend-parameter --speculative-config-json")
    bp, sc = backend_parameters, speculative_config
    _req(bp is UNSET and sc is UNSET, "rt_one", options=opts)
    ps = {"backend_parameters": bp, "speculative_config": sc}
    req = ModelUpdateRequest({k: v for k, v in ps.items() if v is not UNSET})
    return update_model(client, selector=selector, request=req)


def update_model(client, *, selector, request, dry_run=False):
    """Apply or preview one explicit, validated GPUStack ModelUpdate request."""
    return _update_model_with_preflight(client, selector, request, dry_run=dry_run)


def _write_err(out, cause, *, op):
    is_c = isinstance(cause, _er.CLIError)
    sc = cause.details.get("status_code") if is_c else None
    if out == "failed":
        cd = cause.code if is_c else "api_error"
        return _A(f"GPUStack rejected the {op}.", code=cd, details={"status_code": sc})
    cap = op.capitalize()
    if out == "succeeded":
        d = {"status_code": sc} if is_c and "status_code" in cause.details else {}
        return _A(_E["w_obs"].format(cap=cap), code=_WOF, details=d)
    k = "w_not" if out == _NO else "w_unk"
    c = "write_not_sent" if out == _NO else "write_outcome_unknown"
    return _A(_E[k].format(cap=cap), code=c)


def _update_model_with_preflight(c, sel, req, scale_op=None, dry_run=False):
    ad = adapt_client(c)
    _mup.validate_model_update_capabilities(ad, req)
    model, warns = resolve_model_selector(c, sel, require_verified_route=True)
    mid = _req_int(model, "id", "model")
    snap = ad.get_item_json("models", mid, **_MKW)
    require_requested_model_scope(snap, ad.requested_organization_id())
    if scale_op is not None and _gf(_gf(snap, "scaling_schedule"), "enabled") is True:
        k = "sched_stop" if scale_op == "stop" else "sched_scale"
        fs = ["replicas", "scaling_schedule"]
        d = {"operation": scale_op, "fields": fs, "request_outcome": _NO}
        raise _err(k, "replicas_managed_by_scaling_schedule", **d)
    resolved_req, inc_warns = _mup.resolve_incremental_model_update(snap, req)
    warns = [*warns, *inc_warns]
    prep = _mup.prepare_model_update(snap, resolved_req)
    fwd = {
        f for f in prep.expected_fields if f not in MODEL_UPDATE_SCHEMA or f == "env"
    }
    chg = sorted(resolved_req.all_values())
    if dry_run:
        b, a, cs = _diff(snap, {**snap, **prep.payload}, fwd, chg)
        vw = _ver("not_written")
        return _z(_DR_K, mid, True, False, b, a, chg, cs, "dry_run", _NO, vw), warns
    b_pre, a_pre, cs_pre = _diff(snap, {**snap, **prep.payload}, fwd, chg)
    if scale_op is None and cs_pre["changed_count"] == 0:
        up = _rd.redact_sensitive_fields(_js(prep.payload), drop_fields={"env"})
        up = _rd.redact_url_credentials(up)
        up = _rd.scrub_inline_secrets(up, preserve_url_locations=True)
        return (
            _z(
                _WR_K,
                b_pre,
                a_pre,
                chg,
                cs_pre,
                "no_changes",
                _NO,
                _ver("matched"),
                False,
                up,
                [],
            ),
            warns,
        )
    rep = {"id": mid, "phase": "write", "request_outcome": "unknown"}
    rep |= {"changed_fields": chg, "recovery_command": f"{_scmd(mid)} --output json"}
    try:
        submit_model_update(ad, model_id=mid, prepared=prep)
    except (Exception, KeyboardInterrupt) as cause:
        rep["request_outcome"] = out = write_outcome(cause)
        e = _write_err(out, cause, op="model update")
        e.data = rep
        e.details.update(rep)
        raise e from None
    rep["phase"], rep["request_outcome"] = "post_write_observation", "succeeded"
    try:
        after_snap = _mup.read_verified_model_update(ad, model_id=mid, prepared=prep)
    except (Exception, KeyboardInterrupt) as cause:
        e = cause if isinstance(cause, _er.CLIError) else _A(_E["upd_rb"], code=_WOF)
        e.data = rep
        ks = _w("reason fields status_code")
        e.details = {k: e.details[k] for k in ks if k in e.details} | rep
        raise e from None
    b, a, cs = _diff(snap, after_snap, fwd, chg)
    up = _rd.redact_sensitive_fields(_js(prep.payload), drop_fields={"env"})
    up = _rd.redact_url_credentials(up)
    up = _rd.scrub_inline_secrets(up, preserve_url_locations=True)
    vm, na = _ver("matched"), [_obs_act(mid, _E["upd_desc"])]
    return _z(_WR_K, b, a, chg, cs, "written", "succeeded", vm, True, up, na), warns


def stop_model(
    client,
    *,
    selector,
    dry_run=False,
    wait=False,
    wait_timeout_seconds=300.0,
    wait_interval_seconds=2.0,
    progress_callback=None,
):
    """Stop a model by scaling it to zero replicas."""
    return _scale_model(
        client,
        selector,
        0,
        "stop",
        dry_run,
        wait=wait,
        to=wait_timeout_seconds,
        iv=wait_interval_seconds,
        cb=progress_callback,
    )


def _rprev(model, mode, method, path, payload, pr):
    nm = _pt(_gf(model, "name"), preserve_url_locations=False)
    d = {"mode": mode, "model_id": _req_int(model, "id", "model"), "model_name": nm}
    d["previous_replicas"], d["request_outcome"] = pr, _NO
    kw = {"operation": "models restart", "method": method, "path": path}
    return _ci.build_dry_run_preview(**kw, details={"restart": d}, payload=payload)


def _wready(c_or_ad, m, route, rid, to, iv, cb, gen=None):
    kw = {"initial_model": m, "default_route_name": route, "timeout_seconds": to}
    kw |= {"interval_seconds": iv, "expected_route_id": rid, "progress_callback": cb}
    if gen is not None:
        kw["generation_check"] = gen
    return wait_for_existing_model_readiness(c_or_ad, **kw)


def restart_model(
    client,
    *,
    selector,
    wait_timeout_seconds,
    wait_interval_seconds,
    progress_callback=None,
    dry_run=False,
):
    """Select an observed restart contract, submit once, then verify readiness."""
    to, iv, cb = wait_timeout_seconds, wait_interval_seconds, progress_callback
    _dr.validate_wait_options(wait_timeout_seconds=to, wait_interval_seconds=iv)
    model, sel_w = resolve_model_selector(client, selector, require_verified_route=True)
    mid, ad = _req_int(model, "id", "model"), adapt_client(client)
    try:
        doc = bounded_read(10.0, ad.get_openapi_json)
    except (ReadDeadlineExpired, KeyboardInterrupt):
        raise _rpre(_U, "rst_cap", mid, na=False) from None
    bad_d = not isinstance(doc, dict) or not isinstance(doc.get("paths"), dict)
    _req(bad_d, "rst_sch", cls=_er.DependencyError, request_outcome=_NO)
    path = f"/v2/models/{mid}/restart"
    decl = doc["paths"].get("/v2/models/{id}/restart", {})
    if isinstance(decl, dict) and isinstance(decl.get("post"), dict):
        if dry_run:
            require_requested_model_scope(model, ad.requested_organization_id())
            r = _gf(model, "replicas")
            return _rprev(model, "native", "POST", path, {}, r), sel_w
        return _restart_native(ad, model, selector, path, to, iv, cb, sel_w)
    if _gf(model, "roles") or _gf(_gf(model, "scaling_schedule"), "enabled") is True:
        raise _rpre(_U, "rst_ctrl", mid, "restart_replica_control_unsupported")
    pinned, pr = ModelSelector(model_id=mid), _req_int(model, "replicas", "model")
    if pr <= 0:
        raise _rpre(_V, "rst_stop", mid, "model_stopped", replicas=pr)
    exp_route = _route_id(client, selector, model, mid)
    if dry_run:
        p = f"/v2/models/{mid}"
        return _rprev(model, "replica", "PUT", p, {"replicas": 0}, pr), sel_w
    stopped, stop_w = scale_model(client, selector=pinned, replicas=0)
    resumed = None

    def run_stage(st, fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except KeyboardInterrupt:
            rw = st == "wait_for_readiness"
            sv = pr if rw else stopped["model_after"].get("replicas")
            ro = "succeeded" if rw else "unknown"
            d = {"reason": f"restart_interrupted_during_{_RMAP[st]}", "stage": st}
            d |= {"saved_replicas": sv, "previous_replicas": pr, "model_id": mid}
            d |= {"next_action": _scmd(mid), "request_outcome": ro}
            e = _U(_E["rst_int"], details=d)
            e.data = _rst_box(pr, stopped, resumed)
            raise e from None
        except _er.CLIError as cause:
            sv = 0 if resumed is None else pr
            ks = (("stage", st), ("saved_replicas", sv), ("previous_replicas", pr))
            for k, v in (*ks, ("next_action", _scmd(mid))):
                cause.details.setdefault(k, v)
            if st in {"wait_for_stop", "wait_for_readiness"}:
                cause.details.setdefault("request_outcome", "succeeded")
            cause.data = {**cause.data, **_rst_box(pr, stopped, resumed)}
            raise

    from time import monotonic

    start_t = monotonic()
    wkw = {
        "model_id": mid,
        "timeout_seconds": to,
        "interval_seconds": iv,
        "progress_callback": cb,
        "start_time": start_t,
    }
    run_stage("wait_for_stop", wait_for_instances_stopped, client, **wkw)
    rkw = {"selector": pinned, "replicas": pr}
    resumed, resume_w = run_stage("resume", scale_model, client, **rkw)
    rem_to = max(0.0, to - (monotonic() - start_t))
    args = (client, resumed["model_after"], selector.route, exp_route, rem_to, iv, cb)
    rdn, wait_w = run_stage("wait_for_readiness", _wready, *args)
    return _rst_box(pr, stopped, resumed, rdn), [*sel_w, *stop_w, *resume_w, *wait_w]


def _restart_native(ad, model, sel, path, to, iv, cb, warns):
    mid = _req_int(model, "id", "model")
    require_requested_model_scope(model, ad.requested_organization_id())
    try:
        old_insts = bounded_read(10.0, lambda: _mo.list_model_instances(ad, mid))
        bad_m = any(_gf(x, "model_id") != mid for x in old_insts)
        _req(len(old_insts) > 256 or bad_m, "rst_bad_inv")
        old_ids = {_req_int(x, "id", _MI) for x in old_insts}
        _req(len(old_ids) != len(old_insts), "rst_dup")
        route_id = _route_id(ad, sel, model, mid, True)
    except (ReadDeadlineExpired, KeyboardInterrupt):
        raise _rpre(_U, "rst_pre", mid, na=False) from None
    nm = _pt(_gf(model, "name"), preserve_url_locations=False)
    pr, oids = _gf(model, "replicas"), sorted(old_ids)
    rst = _z(_RN_K, "native", mid, pr, nm, oids, _NO, "preflight", None, None)

    def retain(e):
        e.details.update(model_id=mid, stage=rst["phase"], next_action=_scmd(mid))
        e.details["request_outcome"] = rst["request_outcome"]
        e.data = {**e.data, "restart": rst}
        return e

    def read_m():
        return ad.get_item_json("models", mid, **_MKW)

    try:
        cur = bounded_read(10.0, read_m)
    except (_er.CLIError, ReadDeadlineExpired, KeyboardInterrupt) as cause:
        c = cause if isinstance(cause, _er.CLIError) else _U(_E["rst_pre"])
        raise retain(c) from None
    cfg_fields = set(_BASE_FS) | MODEL_UPDATE_SCHEMA.keys()
    sched = _gf(model, "scaling_schedule")
    if _gf(sched, "enabled") is True and not _gf(sched, "paused"):
        cfg_fields.discard("replicas")
    exp_bv = _gf(model, "backend_version")

    def drifted(obs):
        nonlocal exp_bv
        for f in cfg_fields:
            ov, ev = _gf(obs, f), exp_bv if f == "backend_version" else _gf(model, f)
            if ov == ev:
                continue
            bv_ok = f == "backend_version" and exp_bv is None
            if bv_ok and isinstance(ov, str) and ov.strip():
                exp_bv = ov
            else:
                return True
        return False

    if drifted(cur):
        raise retain(_err("rst_drift_pre", "restart_model_drift", _U))
    rst["phase"], rst["request_outcome"] = "write", _NO
    try:
        resp = ad.request("POST", path, json_payload={}, timeout=30.0)
    except (Exception, KeyboardInterrupt, ReadDeadlineExpired) as cause:
        rst["request_outcome"] = out = write_outcome(cause)
        is_f = out == "failed" and isinstance(cause, _er.CLIError)
        raise retain(cause if is_f else _write_err(out, cause, op="restart")) from None
    rst["phase"], rst["request_outcome"] = "response", "succeeded"
    try:
        res = resp.json()
        _req(not isinstance(res, dict), "inv_rcpt", cls=ValueError)
        rg = res.get
        rv, sd, di = rg("restarted"), rg("spec_digest"), rg("deleted_instances")
        ph, comp, url = rg("phase"), rg("completed"), rg("observe_url")
        msg, rtc = rg("message"), rg("runtime_termination_confirmed")
        pend = comp is not True and (comp is False or ph in {"stopping", "restarting"})
        b_bad = any(k in res and type(res[k]) is not bool for k in _RBKS)
        ok_d = isinstance(di, list) and all(isinstance(n, str) and n for n in di)
        ok_d = ok_d and len(set(di)) == len(di)
        ok_ph = "phase" not in res or ph in {"stopping", "restarting", "completed"}
        ok_u = url is None or (isinstance(url, str) and bool(url))
        ok_m = msg is None or isinstance(msg, str)
        ok_r = type(rv) is bool and isinstance(sd, str) and bool(sd) and ok_d
        ok_v = ok_u and ok_m and (rtc is None or type(rtc) is bool) and ok_ph
        ok_c = not (rv and rg("accepted") is False) and (rv or not di)
        ok_c = ok_c and (not rv or bool(di) or pend)
        _req(not (ok_r and not b_bad and ok_v and ok_c), "inv_rcpt", cls=ValueError)
        base = {"restarted": rv, "spec_digest": sd, "deleted_instances": list(di)}
        ex_r = {k: res[k] for k in _RCPT_KS if res.get(k) is not None}
        receipt = rst["response"] = base | ex_r
    except (ValueError, TypeError):
        raise retain(_A(_E["rst_resp"], code=_WOF)) from None
    if not receipt["restarted"]:
        rst["phase"], rst["generation_verified"] = "complete", False
        return {"restart": rst}, warns
    rst["phase"], start = "observe", monotonic()
    retired = {_gf(x, "name") for x in old_insts} | set(receipt["deleted_instances"])

    def gen_ready(c, insts):
        ids, ri, oi = [_gf(x, "id") for x in insts], _req_int, old_ids
        bad_t = any(type(v) is not int or v <= 0 for v in ids)
        bad_id = len(ids) != len(set(ids)) or bad_t
        mids_ok = all(_gf(x, "model_id") == mid for x in insts)
        bad_m = bool(_gf(c, "restarting_since")) or not mids_ok
        bad_o = any(_gf(x, "name") in retired or ri(x, "id", _MI) in oi for x in insts)
        if len(insts) > 256 or bad_id or bad_m or bad_o:
            return False
        _req(drifted(c), "rst_drift", "restart_model_drift", _U)
        if _gf(c, "stale") is True or _gf(c, "state") not in (None, "running"):
            return False
        g, ds = _gf, "draining_since"
        run = [x for x in insts if g(x, "state") == "running" and not g(x, ds)]
        if roles := _gf(c, "roles"):
            names, sd = {_gf(r, "name") for r in roles}, receipt["spec_digest"]
            ok = bool(names) and None not in names
            ok = ok and _gf(c, "stale") is False and _gf(c, "state") == "running"
            ok = ok and all(any(_gf(x, "role") == n for x in run) for n in names)
            return ok and all(_gf(x, "spec_digest") == sd for x in run)
        reps = _gf(c, "replicas")
        return type(reps) is int and reps > 0 and len(run) >= reps

    try:
        cur = bounded_read(to or 5.0, read_m)
        _req(drifted(cur), "rst_drift", "restart_model_drift", _U)
        rem = max(0.0, to - (monotonic() - start))
        _req(to > 0 and rem <= 0, "rst_to", "restart_observation_timeout", _U)
        rdn, wait_w = _wready(ad, cur, sel.route, route_id, rem, iv, cb, gen_ready)
    except (Exception, KeyboardInterrupt, ReadDeadlineExpired) as cause:
        c = cause if isinstance(cause, _er.CLIError) else _U(_E["rst_obs"])
        raise retain(c) from None
    rst["phase"], rst["readiness"], rst["generation_verified"] = "complete", rdn, True
    tail_insts = (rdn.get("progress") or [{}])[-1].get("instances", [])
    rst["new_instance_ids"] = [x["id"] for x in tail_insts if type(x.get("id")) is int]
    return {"restart": rst}, [*warns, *wait_w]


def delete_model(client, *, selector, dry_run=False):
    """Delete a model and report the related route target cleanup view."""
    model, warns = resolve_model_selector(client, selector, require_verified_route=True)
    mid, ad = _req_int(model, "id", "model"), adapt_client(client)
    require_requested_model_scope(model, ad.requested_organization_id())
    rk = {"model_id": mid, "required": False}
    rt_before, rw = list_model_route_targets(client, **rk)
    before_obs = not rw
    warns.extend(rw)
    inst_before = _mo.list_model_instances(client, mid)
    ident = _mo.normalize_model_identity(model)
    ni = [_mo.normalize_instance_identity(x) for x in inst_before]
    ib = {"count": len(inst_before), "items": ni}
    if dry_run:
        rc_d = {"status": "dry_run", "before_observed": before_obs}
        rc_d["targets_before_count"] = len(rt_before)
        det = {"id": mid, "deleted": False, "model": ident, "instances_before": ib}
        det |= {"route_cleanup": rc_d, "verification": {"resource": "not_written"}}
        p = f"/v2/models/{mid}"
        kw = {"operation": "models delete", "method": "DELETE", "path": p}
        return _ci.build_dry_run_preview(**kw, details=det), warns
    del_status = None

    def submit_del():
        nonlocal del_status
        st = _delete_model(client, model_id=mid)
        del_status = st if type(st) is int else None

    def observe_del():
        try:
            obs = ad.get_item_json("models", mid, **_MKW)
        except _er.APIError as e:
            if e.details.get("status_code") == 404:
                return {"deleted": True}
            raise
        da = (_sn(_gf(obs, "deleted_at")) or "").strip() or None
        if del_status == 202 or da is not None:
            return {"deleted": False, "cleanup_pending": True, "deleted_at": da}
        return {"deleted": False}

    ob = {"model": ident, "instances": ni, "route_targets_observed": before_obs}
    dkw = {"resource": "models", "item_id": mid, "write": submit_del}
    dkw |= {"observe": observe_del, "observed_before": ob}
    deletion, pending = run_delete(**dkw, allow_pending_cleanup=True), {}
    if is_pend := deletion.get("cleanup_pending") is True:
        s = _E["del_sum"].format(label=ident.get("name") or mid)
        pending = {"summary": s, "next_actions": [_obs_act(mid, _E["del_desc"])]}
        wd = {"model_id": mid, "deleted_at": deletion.get("deleted_at")}
        wd["verification_resource"] = "deletion_pending"
        w_k = "model_deletion_cleanup_pending"
        warns.append(_vu.render_issue(w_k, _E["del_warn"], details=wd))
    try:
        rt_after, rw_after = list_model_route_targets(client, **rk)
    except (Exception, KeyboardInterrupt) as cause:
        ec = type(cause).__name__
        ed = {"reason": "cleanup_observation_failed", "exception_type": ec}
        e = _A(_E["del_obs_p" if is_pend else "del_obs_d"], code=_WOF, details=ed)
        ed2 = {**deletion, **pending, "phase": "cleanup_observation", "model": ident}
        cmd = f"{_scmd(mid)} --output json"
        ed2 |= {"route_cleanup": {"status": "unobserved"}, "recovery_command": cmd}
        e.data, e.warnings = ed2, warns
        raise e from None
    warns.extend(rw_after)
    after_obs = not rw_after
    rem = max(len(rt_before) - len(rt_after), 0) if before_obs and after_obs else None
    rb = _mo.group_route_targets(rt_before) if before_obs else None
    ra = _mo.group_route_targets(rt_after) if after_obs else None
    st_r = "pending" if rt_after else "observed_empty"
    rc = _z(_RC_K, rb, ra, rem, st_r if after_obs else "unobserved")
    out = {**deletion, **pending, "model": ident, "instances_before": ib}
    return out | {"route_cleanup": rc}, warns


def _update_model(client, *, model_id, payload):
    return adapt_client(client).update_item_json("models", model_id, payload, **_MKW)


def _delete_model(client, *, model_id):
    kw = {**_MKW, "return_status": True}
    return adapt_client(client).delete_item("models", model_id, **kw)


def project_model_file(raw):
    """Project one model-file row with timestamps and recursive credential redaction."""
    _req(not isinstance(raw, dict), "mf_bad", cls=_A, resource="model file")
    proj = model_file_record(raw)
    for k in ("created_at", "updated_at"):
        if isinstance(ts := _js(_gf(raw, k)), str) and ts:
            proj[k] = ts
    cleaned = _rd.scrub_inline_secrets(_rd.redact_sensitive_fields(proj))
    return cleaned if isinstance(cleaned, dict) else proj


def get_model_file(client, *, file_id):
    """Read one model-file record by positive ID with redacted credentials."""
    bad = type(file_id) is not int or file_id <= 0
    _req(bad, "mf_pos", id=file_id, request_outcome=_NO)
    raw = adapt_client(client).get_item_json("model_files", file_id, **_MFKW)
    if (obs_id := _vu.int_or_none(_gf(raw, "id"), coerce=True)) != file_id:
        det = {"requested_id": file_id, "observed_id": obs_id}
        raise _A(_E["mf_id"], code="model_file_identity_unverified", details=det)
    return {"resource": project_model_file(raw)}


def _local_reference(model, file):
    path, rp = _sn(_gf(model, "local_path")), _gf(file, "resolved_paths") or []
    raw_c = (_gf(file, "path"), _gf(file, "local_path"), *rp)
    cands = [c for c in raw_c if isinstance(c, str) and c]
    if not path or not cands:
        return None
    nm = PurePosixPath(os.path.normpath(path))
    nc = [PurePosixPath(os.path.normpath(x)) for x in cands]
    if not any(nm == c or nm.is_relative_to(c) or c.is_relative_to(nm) for c in nc):
        ok_p = any(".." in PurePosixPath(r).parts or "/./" in r for r in (path, *cands))
        return None if ok_p else False
    sel, worker = _gf(model, "worker_selector") or {}, _gf(file, "worker_name")
    ok_sel = bool(worker) and isinstance(sel, dict) and set(sel) == {"worker-name"}
    return (sel["worker-name"] == worker) if ok_sel else None


def _model_ref(m):
    t = _sn(_gf(m, "name"), coerce=True, allow_enum=True)
    nm = _sc(t, preserve_url_locations=True) if t is not None else None
    return _z(_MR_K, _gf(m, "id"), nm, _gf(m, "replicas"), _gf(m, "ready_replicas"))


def summarise_file_usage(files, models):
    """Add visible model references without removing file identity or inventing absence."""
    idx, unmatched = {}, False
    locals_m = [m for m in models or [] if _gf(m, "source") == "local_path"]
    for m in models or []:
        src = _sn(_gf(m, "source"))
        fk = "local_path" if src == "local_path" else _REPO_F.get(src or "")
        repo = _sn(_gf(m, fk)) if fk else None
        sp = _gf(_gf(m, "speculative_config"), "draft_model")
        miss_r = not (src and repo) and m not in locals_m
        if miss_r or bool(_gf(m, "roles") or _gf(m, "lora_list") or sp):
            unmatched = True
        if src != "local_path" and src and repo:
            idx.setdefault((src, repo), []).append(_model_ref(m))
    mks = ((MODEL_SCOPE_MARKER, "model_scope"), (HUGGINGFACE_MARKER, "huggingface"))
    out = []
    for item in files:
        src = _sn(_gf(item, "source"))
        repo = _sn(_gf(item, _REPO_F[src])) if src in _REPO_F else None
        if not (src and repo) and (p := _sn(_gf(item, "path"))):
            for mk, msrc in mks:
                if (i := p.find(mk)) != -1:
                    src, repo = msrc, p[i + len(mk) :].strip("/") or None
                    break
        refs = list(idx.get((src, repo), [])) if src and repo else []
        no_sr = not (src and repo) and _gf(item, "source") != "local_path"
        unk = models is None or unmatched or no_sr
        for m in locals_m:
            if (matched := _local_reference(m, item)) is None:
                unk = True
            elif matched:
                refs.append(_model_ref(m))
        unk |= any(type(m.get("replicas")) is not int for m in refs)
        safe = _sdict(item, True) if isinstance(_js(item), dict) else {}
        act = sum(1 for m in refs if (m["replicas"] or 0) > 0)
        cnt, act_c = (None, None) if unk else (len(refs), act)
        p_src = _sc(src, preserve_url_locations=True) if src else src
        s_src = safe.get("source") or p_src
        r_pub = _sc(repo, preserve_url_locations=True) if repo else repo
        row = safe | {"source": s_src, "repository": r_pub}
        out.append(row | _z(_SF_K, "unknown" if unk else "observed", refs, cnt, act_c))
    return out


def summarise_disk_use(annotated):
    """Total size by reference state, so an unused weight stays visible."""
    total = unref = inactive = unknown = 0
    for e in annotated:
        if type(sz := e.get("size") or 0) is not int or sz < 0:
            continue
        total += sz
        if e.get("reference_status") == "unknown":
            unknown += sz
        elif e["referenced_model_count"] == 0:
            unref += sz
        elif e["active_reference_count"] == 0:
            inactive += sz
    args = (total, unref, inactive, unknown, "returned_records_only", _E["du_note"])
    return _z(_DU_K, *args)


def observe_interactively(
    client, *, stdin, stderr, management_base_url, environment, command_prefix
):
    """Interactively select a model and read its status, logs, or access snippet."""
    write_line(
        stderr, "Effective target: " + json.dumps(environment, ensure_ascii=True)
    )
    inv, warns = list_deployed_models(client)
    _req(not (deps := inv["models"]), "int_none", cls=_U, remote_write=False)
    for d in deps:
        _req_int(d, "id", "model")

    def pick(labels, title):
        write_line(stderr, title + ":")
        for idx, label in enumerate(labels, start=1):
            write_line(stderr, f"{idx}. {label}")
        while True:
            stderr.write("Choose a number (q to cancel): ")
            stderr.flush()
            try:
                ans = stdin.readline()
            except KeyboardInterrupt as exc:
                raise _err("int_can", "cancelled", _U, remote_write=False) from exc
            if not ans or ans.strip().lower() in {"q", "quit", "cancel"}:
                rsn = "cancelled" if ans else "end_of_input"
                raise _err("int_can", rsn, _U, remote_write=False)
            val = ans.strip()
            ok_n = val.isascii() and val.isdecimal() and len(val) <= 10
            if ok_n and 1 <= (idx := int(val)) <= len(labels):
                return idx - 1
            write_line(
                stderr, f"Choose a number from 1 to {len(labels)}, or q to cancel."
            )

    lbl = "cluster {cluster_id}, {state}"
    dl = [f"{m['name']} (model ID {m['id']}, {lbl.format(**m)})" for m in deps]
    sel_m = deps[pick(dl, "Select deployment")]
    mid = sel_m["id"]
    task = ("status", "logs", "access")[pick(_TO, "Select observation")]
    obs, obs_w = observe_model(client, selector=ModelSelector(model_id=mid))
    warns.extend(obs_w)
    cur = _mo.normalize_model_list_item(obs.model)
    id_fs = _w("id name cluster_id organization_id owner_principal_id created_at")
    chg = [f for f in id_fs if sel_m.get(f) is not None and sel_m[f] != cur.get(f)]
    _req(bool(chg), "int_chg", model_id=mid, changed_fields=chg)
    obs.instances = [i for i in obs.instances if _req_int(i, "model_id", _MI) == mid]
    rt = obs.route_targets
    obs.route_targets = [t for t in rt if _req_int(t, "model_id", _RT) == mid]
    sel = {"model_id": mid}
    if task == "status":
        res, cmd = obs.to_status(), _t(f"models status --id {mid}")
    elif task == "logs":
        iid = None
        if len(obs.instances) > 1:
            il = []
            for x in obs.instances:
                s = f"worker {_gf(x, 'worker_id')}, {_gf(x, 'state')}"
                mid_x = _req_int(x, "id", _MI)
                il.append(f"{_gf(x, 'name')} (instance ID {mid_x}, {s})")
            iid = _req_int(obs.instances[pick(il, "Select log instance")], "id", _MI)
        res, lw = collect_model_log_evidence(client, obs, instance_id=iid, tail=200)
        warns.extend(lw)
        sel["instance_id"] = si = res["selected_instance"]["id"]
        cmd = _t(f"models logs --id {mid} --instance-id {si} --tail 200")
    else:
        _req(not obs.route_targets_observed, "int_no_rt", model_id=mid)
        routes = obs.to_status()["routes"]
        _req(not routes, "int_miss_rt", cls=_U, model_id=mid)
        for r in routes:
            _req_int(r, "route_id", "route")
            _req(not r["route_name"], "int_rt_nm")
        rlbls = [f"{r['route_name']} (route ID {r['route_id']})" for r in routes]
        route = routes[pick(rlbls, "Select access route") if len(routes) > 1 else 0]
        targets, tw = list_model_route_targets(client, model_id=mid, required=True)
        warns.extend(tw)
        rid = route["route_id"]
        ok_t = [t for t in targets if _req_int(t, "model_id", _RT) == mid]
        lnk = any(_req_int(t, "route_id", _RT) == rid for t in ok_t)
        _req(not lnk, "int_lnk", model_id=mid)
        ao = AccessShowOptions(route_name=route["route_name"])
        akw = {"management_base_url": management_base_url, "options": ao}
        res, aw = show_route_access(client, **akw)
        ok_m = any(m["id"] == mid for m in res["route"]["bound_models"])
        _req(res["route"]["id"] != rid or not ok_m, "int_rchg", model_id=mid)
        warns.extend(aw)
        sel["route_id"], cmd = rid, ("access", "show", "--route", route["route_name"])
    write_line(stderr, "Direct command: " + shlex.join((*command_prefix, *cmd)))
    res["task"], res["selection"] = task, sel
    return res, warns
