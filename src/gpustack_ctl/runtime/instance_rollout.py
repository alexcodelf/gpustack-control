"""Plan/receipt correlation, bounded rollout execution, and runtime verification."""

from __future__ import annotations

import math
import shlex
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core import errors as _er
from ..core import read_deadline as _rd
from ..core.read_deadline import bounded_read
from ..deploy import deployment_change as _dc
from ..deploy import deployment_identity as _di
from ..inference.inference_execution import err_req_info
from ..inference.inference_smoke import run_inference_smoke
from ..models import configuration_identity as _ci
from ..models import configuration_snapshot as _cs
from ..resources.write_workflow import write_outcome
from . import operation_records as _or
from . import runtime_evidence as _re

D, M = dict[str, Any], Mapping[str, Any]
healthy_instances, list_route_targets = _re.healthy_instances, _re.list_route_targets
observe_current_runtime = _re.observe_current_runtime
observe_target = _re.observe_target
read_runtime_evidence, runtime_budget = _re.read_runtime_evidence, _re.runtime_budget
_S_RP = "running error failed starting unreachable"
_S_OB = "pending scheduled initializing downloading analyzing"
_REP_STATES = frozenset(_S_RP.split())
_OBS_STATES = _REP_STATES | frozenset(_S_OB.split())
_INSP_K = ("id", "worker_id", "state", "restart_count")
_REP0 = dict(remote_write=False, inference_requests=0, remote_consumption_unknown=False)
_RB0 = dict(_REP0, operation_phase="planning", journal_created=False)
_REP0 |= dict(operation_phase="observation", runtime_verification="not_run")
_REP0 |= dict(journal_persistence="confirmed")
_RC0 = {"status": "unknown", "reason": "runtime_verification_required"}
_SP0 = {"strategy": "serial", "max_unavailable": 1, "downtime_possible": True}
_OBS_K = ("id", "worker_id")
_M_BLK = "Instance rollout cannot establish the required evidence; no additional deletion was sent."
_M_TTL = "Rollout requires finite positive total/preflight timeouts (<=86400s) and interval (<=60s)."
_M_DEL_UNK = "Resume the same rollout file to observe; the intent will not be resent."
_M_NEXT = "Inspect this same rollout and its persistence status; do not retry uncertain deletions using a new plan."
_M_REV = "Review the fixed old instance ids and affected routes, then run models rollout apply --confirm."


def _map(v):
    return isinstance(v, Mapping)


def _blocked(reason: str, **details: Any) -> None:
    raise _er.UserActionRequiredError(_M_BLK, details={"reason": reason, **details})


def _observe_bounded(seconds: float, operation: Callable[[], Any]) -> Any:
    try:
        return bounded_read(seconds, operation)
    except _rd.ReadDeadlineExpired:
        _blocked("rollout_observation_timeout", status="unknown")


def correlate_receipt(client: Any, plan: M, receipt: M) -> D:
    """Verify plan, apply receipt, server identity, and post-write configuration match."""
    conn = adapt_client(client).connection_identity()
    kw = {"expected_url": conn["server_url"], "allow_expired": True}
    kw["expected_organization_id"] = conn.get("requested_organization_id")
    ch = _dc.validate_change_plan(plan, **kw)
    if not _map(receipt) or receipt.get("request_outcome") != "succeeded":
        _blocked("rollout_apply_receipt_required")
    ident, rid = ch["target_identity"], receipt.get("identity")
    if any(receipt.get(f) != ch[f] for f in ("plan_id", "plan_hash")):
        _blocked("rollout_receipt_mismatch")
    if not _map(rid) or _di.identity_mismatches(ident, rid):
        _blocked("rollout_receipt_identity_mismatch")
    if conn["server_url"] != ident.get("server_url"):
        _blocked("rollout_server_mismatch")
    exp, ver = ch.get("configuration_after_revision"), receipt.get("verification", {})
    comp = {"status": "unknown", "fields": ["configuration_revision"]}
    if _map(exp) and _map(ver):
        kw_r, vr = {"allow_runtime_meta_sync": True}, ver.get("configuration_revision")
        comp = _ci.compare_configuration_revisions(exp, vr, **kw_r)
    vc = ver.get("configuration") if _map(ver) else None
    bad_v = not _map(exp) or exp.get("configuration") != ch.get("configuration_after")
    if bad_v or vc not in {"matched", "unchanged"} or comp["status"] != "matched":
        ec = {"configuration_status": vc, "revision_comparison_status": comp["status"]}
        ec["mismatched_fields"] = list(comp.get("fields") or [])
        _blocked("rollout_configuration_evidence_incomplete", **ec)
    exp_ph = "no_changes" if ch["status"] == "no_changes" else "written"
    if receipt.get("phase") != exp_ph:
        _blocked("rollout_receipt_phase_mismatch")
    return ch


def _recovery_provenance(plan, snapshot_path):
    if plan.get("plan_kind") != "restore" or not snapshot_path:
        _blocked("recovery_snapshot_required")
    snap = _cs.load_snapshot(snapshot_path)
    cr, ar = snap.get("configuration_revision"), plan["configuration_after_revision"]
    rev_c = _ci.compare_configuration_revisions(cr, ar)
    sid, ca = plan.get("source_snapshot_id"), plan["configuration_after"]
    bad = snap.get("restoration_complete") is not True or snap["snapshot_id"] != sid
    bad = bad or snap["configuration"] != ca or rev_c["status"] != "matched"
    if bad or _di.identity_mismatches(snap["identity"], plan["target_identity"]):
        _blocked("recovery_snapshot_mismatch")
    return {"snapshot_id": snap["snapshot_id"], "snapshot_hash": snap["snapshot_hash"]}


def _replacement_health(instances, replicas, pending_old_ids, purpose):
    if purpose == "update":
        return healthy_instances(instances, replicas)
    for i in instances:
        allow = _REP_STATES if i.get("id") in pending_old_ids else {"running"}
        if i.get("state") not in allow:
            return False
    return len(instances) == replicas


def _rec_blocked_data(spec, mid, insts, rep, exc):
    obs = []
    for i in insts:
        row = {k: v if type(v := i.get(k)) is int else None for k in _OBS_K}
        s = i.get("state")
        obs.append(row | {"state": s if s in _OBS_STATES else "unknown"})
    rsn = exc.details.get("reason", exc.code)
    rb = {"status": "blocked", "reason": rsn, "source": "current_model_instances"}
    rb |= {"observed_at": datetime.now(UTC).isoformat(), "observed_instances": obs}
    rb["expected_replicas"] = rep if type(rep) is int else None
    rb["after_observation"] = "operator_decision_required"
    w_cmd = f"gpustackctl models wait --id {mid} --wait-timeout 30 --wait-interval 2"
    cmds = (
        f"gpustackctl models status --id {mid}",
        w_cmd,
        f"gpustackctl models logs --id {mid} --tail 50",
    )
    cfg = {"status": "matched", "revision": spec["configuration_revision"]}
    out = dict(_RB0, identity=spec["identity"], configuration=cfg, recovery=rb)
    d0 = {"kind": "observe", "requires_confirmation": False}
    return out | {"next_actions": [d0 | {"command": c} for c in cmds]}


def prepare_rollout(client: Any, **o) -> D:
    """Create a locked write-ahead journal covering the fixed set of old instances."""
    plan, applied_result, path = o["plan"], o["applied_result"], o["path"]
    ttl, purpose = o.get("ttl_seconds", 1800), o.get("purpose", "update")
    snapshot_path = o.get("snapshot_path")
    _rd.validate_read_deadline_runtime()
    if type(ttl) is not int or not 1 <= ttl <= 86400:
        raise _er.ValidationError("Rollout TTL must be between 1 and 86400 seconds.")
    bad_snap = purpose == "update" and snapshot_path is not None
    if purpose not in {"update", "recovery"} or bad_snap:
        m_s = "Use a baseline snapshot only with --purpose recovery."
        raise _er.ValidationError(m_s)
    ch = correlate_receipt(client, plan, applied_result)
    adapter = adapt_client(client)
    spec: D = {"identity": ch["target_identity"], "source_plan_id": ch["plan_id"]}
    cf = sorted(ch["changes"])
    spec |= {"source_plan_hash": ch["plan_hash"], "changed_fields": cf}
    spec["configuration_revision"] = ch["configuration_after_revision"]
    is_rec = purpose == "recovery"
    rec_p = _recovery_provenance(ch, snapshot_path) if is_rec else None
    spec |= {"purpose": purpose, "recovery": rec_p}

    def _read():
        m, ins = observe_target(adapter, spec, rollout=True)
        return m, ins, list_route_targets(adapter, m["id"])

    model, insts, tgts = _observe_bounded(30.0, _read)
    rep = model.get("replicas")
    try:
        if bool(model.get("roles")):
            gm = "recovery" if is_rec else "rollout"
            _blocked(f"{gm}_group_models_unsupported")
        ids = {i.get("id") for i in insts}
        rep_ok = type(rep) is int and 1 <= rep <= 256
        if not rep_ok or not _replacement_health(insts, rep, ids, purpose):
            pfx = "recovery_requires" if is_rec else "rollout_requires_healthy"
            _blocked(f"{pfx}_fixed_replica_set")
        subs = [i.get("distributed_servers") or {} for i in insts]
        if any(s.get("subordinate_workers") for s in subs):
            _blocked("distributed_runtime_verification_unsupported")
        gens = _re.sorted_generations(insts)
    except _er.CLIError as exc:
        if purpose == "recovery":
            exc.data = _rec_blocked_data(spec, model["id"], insts, rep, exc)
        raise
    now = datetime.now(UTC)
    exp_at = (now + timedelta(seconds=ttl)).isoformat()
    downtime = rep == 1 or purpose == "recovery"
    spec |= dict(_SP0, replicas=rep, old_instances=gens, affected_targets=tgts)
    spec |= {"downtime_ack_required": downtime, "created_at": now.isoformat()}
    spec["expires_at"] = exp_at
    res = {"rollout": _or.create_rollout_record(path, spec), "rollout_file": path}
    return res | {"remote_write": False, "next_action": _M_REV}


def _read_with_budget(adapter, spec, deadline, *, retry_callback=None):
    """Retry transient reads within the rollout budget without repeating mutations."""
    while True:
        if (rem := deadline - time.monotonic()) <= 0:
            _blocked("rollout_wait_timeout")
        try:
            rd_to = min(30.0, rem)
            return bounded_read(
                rd_to, lambda: observe_target(adapter, spec, rollout=True)
            )
        except _rd.ReadDeadlineExpired:
            reason = "observation_read_timeout"
        except _er.CLIError as exc:
            if exc.code != "remote_unavailable":
                raise
            reason = "observation_temporarily_unavailable"
        if (rem := deadline - time.monotonic()) <= 0:
            _blocked("rollout_wait_timeout")
        if retry_callback:
            retry_callback(reason)
        time.sleep(min(1.0, rem))


def _verify_next_actions(purpose: str, rollout_file: str) -> list[D]:
    act = "restore_verify" if purpose == "recovery" else "runtime_verify"
    sub = "restore-verify" if purpose == "recovery" else "runtime verify"
    cmd = f"gpustackctl models {sub} --receipt-file RECEIPT --rollout-file {shlex.quote(rollout_file)}"
    return [{"action": act, "command": cmd}]


def execute_rollout(client, **o):
    """Execute or resume serial replacement of a fixed old-instance set."""
    path, confirmed, allow_downtime = o["path"], o["confirmed"], o["allow_downtime"]
    inf_key = o.get("inference_api_key", "")
    obs_only = o.get("require_observation_only", False)
    ts, iv = o.get("timeout_seconds", 600.0), o.get("interval_seconds", 2.0)
    st_s, pcb = o.get("smoke_timeout_seconds", 30.0), o.get("progress_callback")
    if not confirmed:
        _blocked("rollout_confirmation_required")
    lims = ((ts, 86400), (iv, 60), (st_s, 86400))
    if any(not math.isfinite(v) or not 0 < v <= hi for v, hi in lims):
        raise _er.ValidationError(_M_TTL)
    _rd.validate_read_deadline_runtime()
    adapter, dl = adapt_client(client), time.monotonic() + ts
    with _or.locked_rollout(path) as store:
        rec, sp = store.record, store.record["spec"]
        purpose, no_pend = sp.get("purpose", "update"), _or.observation_only(rec)
        pf_u = "not_repeated" if no_pend else "not_attempted"
        pf = "not_required_for_recovery" if purpose == "recovery" else pf_u
        rep: D = dict(_REP0, rollout=rec, rollout_file=path, identity=sp["identity"])
        rep |= {"deletion_attempts": [], "inference_preflight": pf}
        rep["runtime_configuration"] = dict(_RC0)
        if obs_only and not no_pend:
            _blocked("rollout_observation_only_has_pending_writes")
        if (sp["replicas"] == 1 or purpose == "recovery") and not allow_downtime:
            aff = [t["route_id"] for t in sp["affected_targets"]]
            _blocked("rollout_downtime_ack_required", affected_routes=aff)
        if purpose == "update" and not no_pend:
            adapter.validate_restricted_inference_key(inf_key)

        def _prog(ph, **kw):
            if pcb:
                el = ts - max(0, dl - time.monotonic())
                pd = {"phase": ph, "elapsed_seconds": el, "identity": sp["identity"]}
                pcb(pd | kw)

        def obs_retry(reason):
            m = "State read failed; retrying observation within the remaining budget."
            _prog("observing", observation_stale=True, reason=reason, message=m)

        def _insts():
            return _read_with_budget(adapter, sp, dl, retry_callback=obs_retry)[1]

        def delete_one(old_id, key):
            rep["operation_phase"] = "instance_preflight"
            insts, dels, oi = _insts(), rec["deletions"], sp["old_instances"]
            curr = {i["id"]: i for i in insts}
            old_e = {i["id"]: i for i in oi if dels[str(i["id"])] == "pending"}
            exp = old_e | {i["id"]: i for i in rec["replacements"]}
            ok_h = _replacement_health(insts, sp["replicas"], set(old_e), purpose)
            gen_bad = any(_re.instance_generation(curr[i]) != exp[i] for i in exp)
            if not ok_h or set(curr) != set(exp) or gen_bad:
                _blocked("rollout_instance_drift")
            rep["operation_phase"], rec["phase"] = "write_intent", "running"
            dels[key] = "intent"
            store.save()
            if (rem := dl - time.monotonic()) <= 0:
                dels[key] = "pending"
                store.save()
                _blocked("rollout_wait_timeout")
            att = {"instance_id": old_id, "request_outcome": "unknown"}
            try:
                rep["operation_phase"], rep["remote_write"] = "deletion", True
                rep["deletion_attempts"].append(att)
                dt = min(10.0, rem)
                adapter.delete_runtime_instance_once(old_id, timeout_seconds=dt)
            except (Exception, KeyboardInterrupt) as exc:
                if (out := write_outcome(exc)) not in {"not_sent", "failed"}:
                    kw = {"instance_id": old_id, "next_action": _M_DEL_UNK}
                    _blocked("rollout_delete_outcome_unknown", **kw)
                att["request_outcome"] = out
                dels[key] = "pending" if out == "not_sent" else "rejected"
                atts, ro = rep["deletion_attempts"], "request_outcome"
                rep["remote_write"] = any(a[ro] != "not_sent" for a in atts)
                if out == "not_sent" and not isinstance(exc, _er.CLIError):
                    store.save()
                raise
            att["request_outcome"], dels[key] = "succeeded", "accepted"
            store.save()

        def wait_rep(old_id, key, old_ids):
            rep["operation_phase"] = "replacement_wait"
            while True:
                insts = _insts()
                cids, dels = {i["id"] for i in insts}, rec["deletions"]
                rem_old = {i for i in old_ids if dels[str(i)] == "pending"}
                ok_r = _replacement_health(insts, sp["replicas"], rem_old, purpose)
                if old_id not in cids and ok_r:
                    if cids & old_ids != rem_old:
                        _blocked("rollout_instance_drift")
                    cur_m = {i["id"]: i for i in insts}
                    for er in rec["replacements"]:
                        cur = cur_m.get(er["id"])
                        if cur is None or _re.instance_generation(cur) != er:
                            _blocked("rollout_replacement_drift")
                    rem_ins = [i for i in insts if i["id"] not in old_ids]
                    dels[key] = "gone"
                    rec["replacements"] = _re.sorted_generations(rem_ins)
                    store.save()
                    return
                rr = sum(i.get("state") == "running" for i in insts)
                ik = (
                    "download_progress",
                    "worker_id",
                    "worker_name",
                    "restart_count",
                    "state_message",
                )
                il = [
                    {
                        "id": i.get("id"),
                        "state": i.get("state"),
                        **{k: i.get(k) for k in ik if i.get(k) is not None},
                    }
                    for i in insts
                ]
                kw = {"instance_id": old_id, "ready_replicas": rr, "instances": il}
                _prog("replacing", expected_replicas=sp["replicas"], **kw)
                time.sleep(min(iv, max(0, dl - time.monotonic())))

        try:
            na = _verify_next_actions(purpose, path)
            insts = _insts()
            if rec["phase"] == "complete":
                _require_completed_generations(rec, insts)
                return rep | {"operation_phase": "completed", "next_actions": na}
            cred_ok = purpose == "recovery"
            old_ids, ident = {i["id"] for i in sp["old_instances"]}, sp["identity"]
            for old in sp["old_instances"]:
                key, old_id = str(old["id"]), old["id"]
                if (st := rec["deletions"][key]) == "gone":
                    continue
                if st == "intent":
                    cur_i = {i["id"]: i for i in _insts()}.get(old_id)
                    if cur_i is not None and cur_i.get("state") == "running":
                        _blocked(
                            "rollout_delete_intent_still_running",
                            instance_id=old_id,
                            next_action="Inspect models rollout status and Server instance state; do not auto-replay DELETE without verification.",
                        )
                if st == "rejected":
                    r_rj = "rollout_deletion_rejected_replan_required"
                    _blocked(r_rj, instance_id=old_id)
                if st == "pending":
                    if datetime.fromisoformat(sp["expires_at"]) <= datetime.now(UTC):
                        _blocked("rollout_plan_expired")
                    if not cred_ok:
                        if (rem := dl - time.monotonic()) <= 0:
                            _blocked("rollout_wait_timeout")
                        lim = min(st_s, rem)
                        rep["operation_phase"] = "inference_preflight"
                        _prog(
                            "inference_preflight",
                            message="Running preflight inference smoke.",
                        )
                        lim_d = {"timeout_seconds": lim, "max_tokens": 256}
                        rep["inference_preflight_limits"] = lim_d
                        rn = ident.get("effective_name") or ident["route_name"]
                        kw = {"management_base_url": ident["server_url"]}
                        kw |= {"route_name": rn, "expected_route_id": ident["route_id"]}
                        kw |= {
                            "max_tokens": 256,
                            "api_key": inf_key,
                            "allow_reasoning_only": True,
                        }
                        sm, _ = run_inference_smoke(client, **kw, timeout_seconds=lim)
                        ru = sm["remote_consumption_unknown"]
                        rep |= {"smoke": sm, "inference_requests": sm["request_count"]}
                        rep |= {"inference_preflight": "verified"}
                        rep["remote_consumption_unknown"] = ru
                        cred_ok = True
                    _prog(
                        "deleting",
                        instance_id=old_id,
                        message=f"Deleting old instance {old_id}.",
                    )
                    delete_one(old_id, key)
                wait_rep(old_id, key, old_ids)
            rec["phase"], rec["last_error"] = "complete", None
            store.save()
            rep["operation_phase"] = "completed"
            rep["runtime_verification"] = "required"
            rep["next_actions"] = na
            return rep
        except (_er.CLIError, KeyboardInterrupt) as exc:
            is_c = isinstance(exc, _er.CLIError)
            rsn = exc.details.get("reason", exc.code) if is_c else "rollout_interrupted"
            if not is_c:
                m = "Rollout interrupted; completed operation evidence is retained."
                exc = _er.UserActionRequiredError(m, details={"reason": rsn})
            if rep["operation_phase"] == "inference_preflight" and "smoke" not in rep:
                cnt, unk = err_req_info(exc.details)
                sm_d = {"smoke_success": False, "request_count": cnt}
                sm_d |= {"error": {"code": exc.code, "reason": rsn}}
                sm_d["remote_consumption_unknown"] = unk
                pf_st = "unknown" if unk else "failed"
                rep |= {"inference_requests": cnt, "remote_consumption_unknown": unk}
                rep |= {"smoke": sm_d, "inference_preflight": pf_st}
            j_err = exc if rsn == "rollout_record_write_failed" else None
            rec["last_error"] = rsn
            if j_err is None:
                try:
                    store.save()
                except _er.CLIError as se:
                    j_err = se
            if j_err is not None:
                jr = rsn if j_err is exc else j_err.details.get("reason")
                rep["journal_persistence"] = "unknown"
                rep["journal_error"] = {"code": j_err.code, "reason": jr}
            exc.data = rep
            ec = {"rollout_file": path, "deletion_states": dict(rec["deletions"])}
            exc.details.update(ec, next_action=_M_NEXT)
            raise exc


def _require_completed_generations(record, instances):
    ok = record["phase"] == "complete"
    ok = ok and healthy_instances(instances, record["spec"]["replicas"])
    if not ok or _re.sorted_generations(instances) != record["replacements"]:
        _blocked("rollout_generation_unverified")


def _verify_cold_start_instances(ch: M, ar: M, res: D) -> None:
    insts = res.get("instances") or ()
    if not insts:
        _blocked("runtime_generation_unverified", status="unknown")
    ver = ar.get("verification") if _map(ar) else None
    pre_ids = ver.get("pre_existing_instance_ids") if _map(ver) else None
    if isinstance(pre_ids, list):
        pre_set = set(pre_ids)
        for inst in insts:
            gen = inst.get("generation") if _map(inst) else None
            iid = (
                gen.get("id")
                if _map(gen)
                else (inst.get("instance_id") if _map(inst) else None)
            )
            if iid is None or iid in pre_set:
                _blocked("runtime_generation_unverified", status="unknown")
        return
    try:
        plan_ts = _dc.parse_plan_timestamp(ch.get("created_at"), field="created_at")
    except _er.ValidationError:
        _blocked("runtime_generation_unverified", status="unknown")
    for inst in insts:
        gen = inst.get("generation") if _map(inst) else None
        raw_ts = gen.get("created_at") if _map(gen) else None
        if not isinstance(raw_ts, str) or not raw_ts:
            _blocked("runtime_generation_unverified", status="unknown")
        try:
            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        except ValueError:
            _blocked("runtime_generation_unverified", status="unknown")
        if dt.tzinfo is None or dt.astimezone(UTC) < plan_ts:
            _blocked("runtime_generation_unverified", status="unknown")


def verify_runtime_configuration(client: Any, **o) -> D:
    """Select replacement or fresh-current evidence without causing a restart."""
    path, plan, ar, dl = o["path"], o["plan"], o["applied_result"], o.get("deadline")
    cb, ca = plan.get("configuration_before"), plan.get("configuration_after")
    if path or _dc.assess_change_effect(cb, ca)["instance_replacement_required"]:
        return verify_rollout_runtime(client, **o)
    ch = correlate_receipt(client, plan, ar)
    if unsup := _re.runtime_support(ch["configuration_after"], ch["changes"]):
        _blocked("runtime_verification_unsupported", status="unknown", fields=unsup)
    bef, cb_cfg = ch.get("configuration_revision"), ch["configuration_before"]
    same_cfg = _map(bef) and bef.get("configuration") == cb_cfg
    rev_c = _ci.compare_configuration_revisions(bef, bef)["status"]
    if not same_cfg or rev_c != "matched":
        _blocked("runtime_starting_configuration_unknown", status="unknown")
    ti, rev = ch["target_identity"], ch["configuration_after_revision"]
    res = observe_current_runtime(client, identity=ti, revision=rev, deadline=dl)
    if res.get("status") not in _re.VERIFIED_RUNTIME_STATUSES:
        _blocked("runtime_generation_unverified", status="unknown")
    if cb_cfg.get("replicas") == 0 and ch.get("changes"):
        _verify_cold_start_instances(ch, ar, res)
    return res


def verify_rollout_runtime(client: Any, **o) -> D:
    """Verify startup or generation configuration across finished rollout instances."""
    path, plan, ar, dl = o["path"], o["plan"], o["applied_result"], o.get("deadline")
    if not path:
        _blocked("runtime_rollout_evidence_required", status="unknown")
    adapter, ch = adapt_client(client), correlate_receipt(client, plan, ar)
    ca_cfg, after_rev = ch["configuration_after"], ch["configuration_after_revision"]
    if unsup := _re.runtime_support(ca_cfg, ch["changes"]):
        _blocked("runtime_verification_unsupported", status="unknown", fields=unsup)
    with _or.locked_rollout(path) as store:
        rec, sp = store.record, store.record["spec"]
        bad = sp["source_plan_id"] != ch["plan_id"]
        bad = bad or sp["source_plan_hash"] != ch["plan_hash"]
        cr = sp["configuration_revision"]
        cr_c = _ci.compare_configuration_revisions(cr, after_rev)["status"]
        if bad or cr_c != "matched":
            _blocked("rollout_receipt_mismatch")

        def _obs():
            return observe_target(adapter, sp, rollout=True)

        _, insts = _observe_bounded(runtime_budget(dl), _obs)
        _require_completed_generations(rec, insts)
        ev = read_runtime_evidence(adapter, ca_cfg, insts, deadline=dl)
        _re.validate_instance_evidence_consistency(ev)
        _, fin = _observe_bounded(runtime_budget(dl), _obs)
        _require_completed_generations(rec, fin)
        ex = {"rollout_spec_hash": rec["spec_hash"]}
        res = _re.build_runtime_result(
            ev, ch["target_identity"], after_rev, "verified", ex
        )
        ok_st = _re.verified_runtime_status(ca_cfg)
        if res.get("status") not in _re.VERIFIED_RUNTIME_STATUSES or any(
            i.get("status") != ok_st for i in ev
        ):
            _blocked("runtime_generation_unverified", status="unknown")
        return res


def inspect_rollout(client: Any, path: str) -> D:
    """Inspect a rollout journal alongside current matching instances."""
    with _or.locked_rollout(path) as store:
        sp, ac = store.record["spec"], adapt_client(client)
        _, insts = _observe_bounded(10.0, lambda: observe_target(ac, sp, rollout=True))
        cur = [{k: i.get(k) for k in _INSP_K} for i in insts]
        out = {"rollout": store.record, "current_instances": cur}
        return out | {"remote_write": False}
