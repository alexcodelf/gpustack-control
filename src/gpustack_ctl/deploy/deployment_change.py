"""Reviewed change and restore plans, effect policy, and verified updates."""

import json
import shlex
import time
from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ..clients.gpustack_adapter import adapt_client
from ..core import errors, read_deadline
from ..core.file_input import write_private_file_atomic
from ..core.value_utils import derive_public_server_base, jsonable
from ..models import configuration_identity, model_observation, model_update_payload
from ..models.configuration_snapshot import load_snapshot, restoration_assessment
from ..models.model_update_payload import submit_model_update
from ..resources import inventory, write_workflow
from ..runtime import runtime_evidence as _re
from . import deployment_identity, deployment_readiness
from .planner.contracts import compute_plan_hash, parse_plan_timestamp

_e, _rd, _di = errors, read_deadline, deployment_identity
_ci, _mo, _mu = configuration_identity, model_observation, model_update_payload

CHANGE_PLAN_KIND, RESTORE_PLAN_KIND = "model_change", "restore"
CHANGE_PLAN_VERSION, PLAN_TTL_SECONDS = 1, 900
_U, _KINDS, _M = object(), {CHANGE_PLAN_KIND, RESTORE_PLAN_KIND}, Mapping
_G = "backend backend_version replicas placement_strategy distributed_inference_across_workers worker_selector gpu_selector gpu_type_selector backend_parameters env image_name run_command extended_kv_cache lora_list meta speculative_config scaling_schedule;;gpustack_control_deployment_name gpustack_control_route_name gpustack_control_plan_id gpustack_control_plan_hash gpustack_control_selection;;backend backend_version backend_parameters env image_name run_command extended_kv_cache lora_list speculative_config meta placement_strategy distributed_inference_across_workers worker_selector gpu_selector gpu_type_selector;;unsafe_value redacted_secret external_dependency schema_conflict invalid_backend_parameters invalid_environment;;id route_id model_id weight fallback_status_codes created_at;;id name effective_name owner_principal_id created_at access_policy;;plan_kind created_at expires_at status environment target_identity configuration_revision configuration_before configuration_after configuration_after_revision changes allowed_fields preserved_fields restart_required change_effect follow_up change_impact baseline source_snapshot_id expected_update_payload;;plan_id plan_hash request_outcome phase write_performed identity change_impact changed_fields model_before model_after update_payload restart_required change_effect verification next_actions;;configuration configuration_revision readiness_required readiness instance_replacement runtime_configuration smoke_required restore_verification_required;;request_outcome phase partial_success write_performed model_id;;initial_model default_route_name expected_route_id timeout_seconds interval_seconds progress_callback;;snapshot_file snapshot_id snapshot_hash;;snapshot_file snapshot_id historical_benchmark_reference verification_required;;selector changes server_url organization_id ttl_seconds source_snapshot_id plan_kind route_id;;route_attribution runtime_verification instance_replacement recovery candidate_verification;;version category changed_fields instance_replacement_required runtime_evidence_required verification_scope;;model_id server_url organization_id route_id require_unique_target;;status unsupported_fields scope;;reason cause request_outcome phase partial_success model_id suggested_commands;;model_id targets routes;;action command;;url organization_id;;identity revision deadline;;wait_timeout_seconds wait_interval_seconds;;status reason;;configuration runtime_configuration readiness smoke;;model_id prepared;;id route_id;;plan_version change_plan_version write_scope;;post_write_observation_failed post_write_observation change_route_attribution_unknown configuration_revision missing_configuration_fields empty_external_configuration_fields requested_organization_id;;single_model_observed requires_baseline_and_fresh_plan explicit_rollout_required verify_current_runtime requires_observation requires_rollout not_required preflight_observed not_requested;;rollout_plan;;gpustackctl models rollout plan --plan-file PLAN --apply-result-file RECEIPT --save-to rollout.json;;runtime_verify;;gpustackctl models runtime verify --plan-file PLAN --apply-result-file RECEIPT --api-key-file KEYFILE;;gpustackctl models smoke --route;;gpustackctl models rollout plan --purpose recovery --plan-file PLAN --apply-result-file RECEIPT --save-to rollout.json;;restore_verify;;gpustackctl models restore-verify --plan-file PLAN --apply-result-file RECEIPT --api-key-file KEYFILE;;plan_id plan_hash changed_fields restart_required verification"
_PARTS = _G.split(";;")
ALLOWED_CHANGE_FIELDS, _PROV, _ENG, _UNSAFE = [frozenset(x.split()) for x in _PARTS[:4]]
_PS = [tuple(x.split()) for x in _PARTS[4:29]]
_TK, _RK, _REQ_V, _IR = _PS[0], _PS[1], _PS[21], _PS[23]
_PW_R, _PW_P, _R_CR, _CRV, _MCF, _EECF, _RO_K = _PARTS[29].split()
_S_SMO, _S_RBP, _S_ERR, _S_VCR, _S_RO, _S_RR, _S_NR, _S_PO, _S_NRQ = _PARTS[30].split()
_PI, _UA, _VE = _e.PlanInvalidError, _e.UserActionRequiredError, _e.ValidationError
_CLS = {"PI": _PI, "PE": _e.PlanExpiredError, "UA": _UA, "VE": _VE}
_M_RAW = "np:PI::Provided plan is not an existing-model change plan.;;bv:PI::Existing-model change plan version is unsupported.;;phm:PE:plan_hash_mismatch:Existing-model change plan content does not match its hash; the file may have been edited. Regenerate and review the plan.;;pe:PE:plan_expired:Existing-model change plan has expired.;;em:PI:environment_mismatch:Change plan targets a different GPUStack URL.;;om:PI:organization_mismatch:Change plan targets a different organization.;;inc:PI::Existing-model change plan is incomplete.;;cfa:PI:change_field_not_allowed:Existing-model change plan contains unsupported fields.;;tic:PI:target_identity_incomplete:Existing-model change plan target identity is incomplete.;;tiv:PI:target_identity_invalid:Existing-model change plan target identity is invalid.;;bb:PI:target_identity_invalid:Existing-model change plan target bindings are invalid.;;cem:PI:change_effect_mismatch:Plan change-effect policy does not match its configurations.;;nc:VE::A change plan requires at least one proposed field.;;sc:VE:change_field_not_allowed:The proposed change contains fields outside this plan's supported scope.;;mnr:VE:metadata_not_replayable:Metadata contains fields or values outside the reviewed recovery policy.;;enr:VE:environment_not_replayable:Environment is outside the reviewed recovery policy.;;rcsec:VE:redacted_secret:Run command contains redacted markers or inline credentials.;;rcr:VE:unsafe_value:Run command must be a non-empty single-line command up to 4096 characters without unsafe shell operators or invalid quoting.;;bk:VE::Unsupported model change plan kind.;;bt:VE::Change plan TTL must be an integer between 1 and 86400 seconds.;;br:VE::Route id must be a positive integer.;;ck:VE::A candidate baseline belongs to a model change plan.;;cbi:UA:candidate_baseline_invalid:Candidate baseline is incomplete or belongs to another deployment.;;cbm:UA:candidate_baseline_mismatch:Restore and verify the baseline before planning another candidate.;;cru:UA:candidate_runtime_unsupported:Candidate activation or baseline runtime verification is unsupported.;;crs:UA:candidate_replica_set_unsupported:Candidate and recovery require a positive fixed replica set of at most 256 instances.;;smd:UA:snapshot_missing_dependencies:Snapshot is incomplete and cannot produce a restoration plan.;;ssm:PI:snapshot_server_mismatch:Snapshot belongs to a different GPUStack server.;;som:PI:snapshot_organization_mismatch:Snapshot belongs to a different organization.;;smid:PI::Snapshot does not contain a model identity.;;rtm:UA:restore_target_missing:The snapshot model is no longer available; restoration is blocked.;;rim:UA:restore_identity_mismatch:The current deployment identity differs from the snapshot.;;csd:UA:configuration_schema_drift:Server model capabilities changed; create a fresh snapshot before restoration.;;rpd:PE:restore_planning_drift:The deployment changed while preparing restoration; generate a new plan.;;crq:UA:confirmation_required:Applying an existing-model change requires explicit --confirm (or --yes).;;nom:PI::Change plan target identity is missing model_id.;;sd:PE:configuration_schema_drift:Server model capabilities changed; generate a new plan.;;cd:PE:configuration_drift:The model configuration changed after this plan was generated; replan is required.;;tid:PE:target_identity_drift:The model target identity changed after this plan was generated.;;tcm:PI:target_configuration_mismatch:Plan changes do not match the reviewed target configuration.;;cid:PE:change_impact_drift:Affected model routes changed or were not reviewed; generate a new plan.;;badb:PI::Candidate baseline reference is invalid.;;cbd:PE:candidate_baseline_drift:The reviewed candidate baseline changed; generate a new plan.;;crd:PE:candidate_runtime_drift:The reviewed runtime changed; generate a new candidate plan.;;pi:PE:change_impact_drift:Affected routes changed during preflight; generate a new candidate plan.;;wi:UA:wait_interrupted:The local readiness wait was interrupted; configuration was not rolled back.;;pwr:UA:post_write_readiness_failed:Configuration was observed but readiness verification did not complete.;;pwo:UA:post_write_observation_failed:Model change was accepted, but its response could not be observed safely; do not resubmit.;;pwv:UA:post_write_observation_failed:Model change was written but post-write configuration could not be verified.;;wou:UA:write_outcome_unknown:Model change outcome is unknown; inspect the remote model before retrying.;;mna:UA:model_fields_not_applicable:This server does not expose the requested model fields.;;cci:UA:configuration_comparison_incomplete:Configuration comparison is incomplete; inspect these fields before planning a change.;;ci_i:UA:change_impact_unknown:Model change impact cannot be established from incomplete targets.;;ci_u:UA:change_impact_unknown:Model change impact requires complete, unique route target identities.;;ci_r:UA:change_impact_unknown:An affected route could not be identified."
_TS = [x.split(":", 3) for x in _M_RAW.split(";;")]
_TBL = {k: (_CLS[c], r, m) for k, c, r, m in _TS}
_RP_ACT, _RV_ACT, _C_SMK = tuple(_PARTS[31:33]), tuple(_PARTS[33:35]), _PARTS[35]
_RP_REC, _RST_V_ACT, _WM_K = _PARTS[36], tuple(_PARTS[37:39]), tuple(_PARTS[39].split())
_cr, _du, _j = _ci.configuration_revision, derive_public_server_base, jsonable


def _p(idx, *vs):
    return dict(zip(_PS[idx], vs, strict=True))


_IR_RP, _IR_NR = _p(20, "unknown", _S_ERR), _p(20, "not_required", _S_VCR)
_RT_C = _p(20, "unknown", "runtime_evidence_required")
_ARM_KW, _RMS_KW = {"allow_runtime_meta_sync": True}, {"require_verified_route": True}
_RT_KW = {"resource_name": "route targets", "paginate": True}
_SV_KW = {"label": "Change plan", "exists_reason": "plan_exists"}


def _chk(bad, mk, **det):
    if not bad:
        return
    cls, rsn, msg = _TBL[mk]
    raise cls(msg, details={"reason": rsn, **det} if rsn else det)


def _cmd(mid, op="status"):
    return f"gpustackctl models {op} --id {mid}"


def _obs_id(ad, mid, url, org, rid=None, uniq=True):
    return _di.observe_deployment_identity(ad, **_p(12, mid, url, org, rid, uniq))


def _chk_schema(ad, rev_obj, mk):
    ps = rev_obj.get(_CRV, {}).get("schema_evidence")
    schema = _ci.read_configuration_schema(ad, force=True) if ps else None
    _chk(schema != ps, mk)
    return schema


def assess_change_effect(before, after, *, version=2):
    """Classify the activation requirements for a configuration diff."""

    def _df(a, b):
        return {k for k in set(a) | set(b) if a.get(k, _U) != b.get(k, _U)}

    cat, chg = "unknown", set()
    b_ok, a_ok = isinstance(before, _M), isinstance(after, _M)
    if b_ok and a_ok and all(isinstance(k, str) for k in set(before) | set(after)):
        if not (chg := _df(before, after)):
            cat = "no_op"
        elif (
            chg == {"meta"}
            and _ci.metadata_replayable(bm := before.get("meta"))
            and _ci.metadata_replayable(am := after.get("meta"))
            and (mc := _df(bm or {}, am or {}))
            and mc <= _PROV
        ):
            cat = "provenance_only"
        elif chg == {"replicas"}:
            cat = "replica_reconciliation"
        elif chg <= _ENG | {"replicas"}:
            cat = "engine_activation"
    be = after.get("backend") if a_ok else None
    sc = inventory.runtime_verification_scope(be) if isinstance(be, str) else None
    br = before.get("replicas") if b_ok else None
    ar = after.get("replicas") if a_ok else None
    cold_start = (
        version != 1
        and cat in {"replica_reconciliation", "engine_activation"}
        and not before.get("roles")
        and not after.get("roles")
        and type(br) is int
        and br == 0
        and type(ar) is int
        and ar > 0
    )
    no_r = cat not in {"no_op", "provenance_only"} and not cold_start
    return _p(11, version, cat, sorted(chg), no_r, True, sc)


def validate_change_plan(
    plan, *, expected_url=None, expected_organization_id=None, allow_expired=False
):
    """Validate structure, hash, expiry, environment, identity, and change effect."""
    _chk(not isinstance(plan, _M) or plan.get("plan_kind") not in _KINDS, "np")
    _chk(plan.get("plan_version") != 3 or plan.get("change_plan_version") != 1, "bv")
    eh = compute_plan_hash(plan)
    bh = plan.get("plan_hash") != eh or plan.get("plan_id") != f"plan-{eh[:12]}"
    _chk(bh, "phm", kind="integrity_failure")
    exp_dt = parse_plan_timestamp(plan.get("expires_at"), field="expires_at")
    _chk(exp_dt <= datetime.now(UTC) and not allow_expired, "pe")
    env = raw_e if isinstance((raw_e := plan.get("environment")), _M) else {}
    u, po, eo = env.get("url"), env.get("organization_id"), expected_organization_id
    _chk(expected_url and u and _du(str(u)) != _du(expected_url), "em")
    _chk(eo and po and not _di.same_org_scope(po, eo), "om")
    ch, id_ = plan.get("changes"), plan.get("target_identity")
    _chk(not isinstance(ch, _M) or not isinstance(id_, _M), "inc")
    for cfg in (
        plan.get("configuration_before"),
        plan.get("configuration_after"),
        (
            rev.get("configuration")
            if isinstance(rev := plan.get("configuration_revision"), _M)
            else None
        ),
        (
            arev.get("configuration")
            if isinstance(arev := plan.get("configuration_after_revision"), _M)
            else None
        ),
    ):
        if isinstance(cfg, _M) and "run_command" in cfg:
            rc_v = cfg["run_command"]
            _chk(
                rc_v is not None and not isinstance(rc_v, str),
                "cfa",
                fields=["run_command"],
            )
    bf_cfg = plan.get("configuration_before")
    allowed_legacy = _mu.legacy_space_backend_parameters(
        bf_cfg.get("backend_parameters") if isinstance(bf_cfg, _M) else None
    )
    try:
        validate_model_changes(
            ch,
            restoring=plan.get("plan_kind") == RESTORE_PLAN_KIND,
            allow_empty=plan.get("status") == "no_changes",
            allowed_legacy_parameters=allowed_legacy,
        )
    except _VE as exc:
        det = {"reason": "change_field_not_allowed", **exc.details}
        raise _PI(_TBL["cfa"][2], details=det) from exc
    _chk(plan.get("status") != ("ready" if ch else "no_changes"), "cfa")
    bs, tids = id_.get("target_bindings"), id_.get("target_ids")
    _chk(not {"model_id", "route_id", "cluster_id", "target_ids"} <= set(id_), "tic")
    _chk(not isinstance(tids, list) or any(type(t) is not int for t in tids), "tiv")
    _chk(bs is not None and not isinstance(bs, list), "bb")
    for b in bs if isinstance(bs, list) else ():
        _chk(not isinstance(b, _M) or type(b.get("id")) is not int, "bb")
    if "change_effect" in plan:
        bf, af = plan.get("configuration_before"), plan.get("configuration_after")
        ce = plan["change_effect"]
        ver = ce.get("version") if isinstance(ce, _M) else None
        _chk(type(ver) is not int or ver not in {1, 2}, "cem")
        _chk(ce != assess_change_effect(bf, af, version=ver), "cem")
    return dict(plan)


def validate_model_changes(
    changes,
    *,
    restoring=False,
    allow_empty=False,
    allowed_legacy_parameters=frozenset(),
):
    """Validate proposed changes against the change or restore allowlist."""
    if (restoring or allow_empty) and isinstance(changes, _M) and not changes:
        return {}
    _chk(not isinstance(changes, _M) or not changes, "nc")
    al = _ci.SNAPSHOT_CONFIGURATION_FIELDS if restoring else ALLOWED_CHANGE_FIELDS
    _chk(bool(fs := sorted(set(changes) - al)), "sc", fields=fs)
    if "meta" in changes:
        _chk(not _ci.metadata_replayable(changes["meta"]), "mnr", fields=["meta"])
    if "env" in changes:
        _chk(_ci.environment_issue(changes["env"]) is not None, "enr", fields=["env"])
    if (
        "run_command" in changes
        and changes["run_command"] not in (None, "")
        and (rc_issue := _ci.run_command_issue(changes["run_command"])) is not None
    ):
        mk = "rcsec" if rc_issue == "redacted_secret" else "rcr"
        _chk(True, mk, fields=["run_command"])
    return _mu.ModelUpdateRequest(
        dict(changes),
        allow_legacy_space=restoring,
        allowed_legacy_parameters=allowed_legacy_parameters,
    ).all_values()


def observe_change_impact(adapter, model_id):
    """Project all routes served by a model before planning or applying a change."""
    m, pm = model_id, {"model_id": model_id}
    items = adapter.list_items_json("model_route_targets", params=pm, **_RT_KW)
    _chk(any(type(i.get("model_id")) is not int for i in items), "ci_i", model_id=m)
    ts = [{k: i.get(k) for k in _TK} for i in items if i["model_id"] == m]
    bad_id = any(type(t[k]) is not int or t[k] <= 0 for t in ts for k in _IR)
    _chk(not ts or bad_id or len({t["id"] for t in ts}) != len(ts), "ci_u", model_id=m)
    rts = []
    for rid in sorted({t["route_id"] for t in ts}):
        rt = adapter.get_item_json("model_routes", rid, resource_name="model route")
        _chk(rt.get("id") != rid, "ci_r", route_id=rid)
        _chk(not isinstance(nm := rt.get("name"), str) or not nm, "ci_r", route_id=rid)
        rts.append({k: rt.get(k) for k in _RK})
    return _p(15, m, sorted(ts, key=lambda t: t["id"]), rts)


def build_model_change_plan(
    client,
    *,
    selector,
    changes,
    server_url,
    organization_id,
    ttl_seconds=PLAN_TTL_SECONDS,
    source_snapshot_id=None,
    plan_kind=CHANGE_PLAN_KIND,
    route_id=None,
    baseline_snapshot=None,
    set_backend_parameters=(),
    remove_backend_parameters=(),
    set_env=None,
    unset_env=(),
):
    """Create a read-only, hash-sealed plan bound to current model state."""
    _chk(plan_kind not in _KINDS, "bk")
    _chk(type(ttl_seconds) is not int or not 1 <= ttl_seconds <= 86400, "bt")
    _chk(route_id is not None and (type(route_id) is not int or route_id <= 0), "br")
    rest, oid = plan_kind == RESTORE_PLAN_KIND, organization_id
    sbp = () if set_backend_parameters is None else set_backend_parameters
    rbp = () if remove_backend_parameters is None else remove_backend_parameters
    senv = {} if set_env is None else set_env
    uenv = () if unset_env is None else unset_env
    has_inc = bool(sbp or rbp or senv or uenv)
    if has_inc:
        _chk(not isinstance(changes, _M), "nc")
        nc = validate_model_changes(changes, restoring=rest) if changes else {}
        inc_req = _mu.ModelUpdateRequest(
            nc,
            set_backend_parameters=sbp,
            remove_backend_parameters=rbp,
            set_env=senv,
            unset_env=uenv,
        )
    else:
        nc = validate_model_changes(changes, restoring=rest)
        inc_req = None
    m0, warns = _mo.resolve_model_selector(client, selector, **_RMS_KW)
    mid, ad = _mo.required_int(m0, "id", "model"), adapt_client(client)
    m1, id_ = _obs_id(ad, mid, server_url, oid, route_id, True)
    if inc_req is not None:
        resolved_req, inc_warns = _mu.resolve_incremental_model_update(m1, inc_req)
        warns = [*warns, *inc_warns]
        resolved_vals = resolved_req.all_values()
        for f in ("backend_parameters", "env"):
            if f in resolved_vals and resolved_vals[f] != m1.get(f):
                nc[f] = resolved_vals[f]
    schema = _ci.read_configuration_schema(ad)
    _di.require_route_attribution(ad, id_, reason=_R_CR)
    brev, arev = _checked_revs(m1, nc, schema, rest)
    allowed_legacy = _mu.legacy_space_backend_parameters(m1.get("backend_parameters"))
    prep = (
        _mu.prepare_model_update(
            m1,
            _mu.ModelUpdateRequest(
                nc,
                allow_legacy_space=rest,
                allowed_legacy_parameters=allowed_legacy,
            ),
        )
        if nc
        else None
    )
    bc, ac = brev["configuration"], arev["configuration"]
    eff, imp = assess_change_effect(bc, ac), observe_change_impact(ad, mid)
    unsup, base, rtb = _re.runtime_support(ac, nc), None, None
    if baseline_snapshot is not None:
        _chk(plan_kind != CHANGE_PLAN_KIND, "ck")
        base, rtb = _candidate_preflight(client, baseline_snapshot, id_, brev, arev, nc)
    now, rep = datetime.now(UTC), eff["instance_replacement_required"]
    rv = _p(13, "unsupported" if unsup else _S_RO, unsup, eff["verification_scope"])
    rp_s, cv = _S_RR if rep else _S_NR, _S_PO if base else _S_NRQ
    fu = _p(10, _S_SMO, rv, rp_s, _S_RBP, cv)
    fu |= {"runtime_before": rtb} if rtb is not None else {}
    env = _p(17, _du(server_url), str(oid) if oid is not None else None)
    al = sorted(_ci.SNAPSHOT_CONFIGURATION_FIELDS if rest else ALLOWED_CHANGE_FIELDS)
    pr = sorted(f for f in _mu.MODEL_UPDATE_SCHEMA if f not in nc)
    c0, ex = now.isoformat(), (now + timedelta(seconds=ttl_seconds)).isoformat()
    st, up = "ready" if nc else "no_changes", _j(prep.payload) if prep else {}
    p1 = (plan_kind, c0, ex, st, env, id_, brev, bc, ac, arev, nc)
    p2 = (al, pr, rep, eff, fu, imp, base, source_snapshot_id, up)
    return _seal_plan(_p(2, *p1, *p2)), warns


def _checked_revs(model, changes, schema, restoring):
    brev = _cr(model, schema=schema)
    _require_cmp(brev, changes, require_complete=restoring)
    arev = _cr({**model, **changes}, schema=schema)
    _require_cmp(arev, changes, require_complete=restoring)
    return brev, arev


def _seal_plan(plan):
    plan |= _p(24, 3, CHANGE_PLAN_VERSION, "existing_model_only")
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
    return plan


def _candidate_preflight(client, snap_path, id_, before, after, changes):
    snap = load_snapshot(snap_path)
    bad_i = not snap.get("restoration_complete")
    _chk(bad_i or bool(_di.identity_mismatches(snap["identity"], id_)), "cbi")
    _require_cmp(before, changes, require_complete=True)
    _require_cmp(after, changes, require_complete=True)
    cmp_ = _ci.compare_configuration_revisions(snap[_CRV], before, **_ARM_KW)
    _chk(cmp_["status"] != "matched", "cbm")
    uc = _re.runtime_support(after["configuration"], changes)
    ub = _re.runtime_support(snap["configuration"], {})
    _chk(bool(uc or ub), "cru", unsupported_fields={"candidate": uc, "baseline": ub})
    for cfg in (before["configuration"], after["configuration"], snap["configuration"]):
        r = cfg.get("replicas")
        _chk(type(r) is not int or not 1 <= r <= 256, "crs")
    rt_kw = _p(18, id_, before, time.monotonic() + 30)
    rt = _re.observe_current_runtime(client, **rt_kw)
    sp_a = str(Path(snap_path).expanduser().absolute())
    return _p(7, sp_a, snap["snapshot_id"], snap["snapshot_hash"]), rt


def build_restore_plan(
    client, *, snapshot_path, server_url, organization_id, ttl_seconds=PLAN_TTL_SECONDS
):
    """Compare a snapshot with current state and produce a fresh restore plan."""
    snap = load_snapshot(snapshot_path)
    if not snap.get("restoration_complete"):
        ms_, rs_ = snap.get(_MCF, []), restoration_assessment(snap)
        _chk(True, "smd", missing_fields=ms_, restoration=rs_)
    id_, oid = snap["identity"], organization_id
    _chk(_du(id_["server_url"]) != _du(server_url), "ssm")
    so, rid, ro = _di.identity_org_scope(id_), id_.get("route_id"), id_.get(_RO_K)
    _chk(oid is not None and so is not None and not _di.same_org_scope(so, oid), "som")
    eo = oid if oid is not None else ro
    prm = ro is None and so is not None and oid is not None
    _chk(type(mid := id_.get("model_id")) is not int, "smid")
    ad = adapt_client(client)

    def _imm(tgt):
        return _di.identity_mismatches(id_, tgt, allow_requested_org_promotion=prm)

    try:
        cur, cur_id = _obs_id(ad, mid, server_url, eo, rid, False)
    except _UA:
        raise
    except Exception as exc:
        det = {"reason": _TBL["rtm"][1], "model_id": mid}
        raise _UA(_TBL["rtm"][2], details=det) from exc
    _chk(bool(mm := _imm(cur_id)), "rim", field=next(iter(mm), ""), mismatches=mm)
    sch = _chk_schema(ad, snap, "csd")
    ccfg, tcfg = _cr(cur, schema=sch)["configuration"], snap["configuration"]
    chg = {f: v for f, v in tcfg.items() if f not in ccfg or ccfg[f] != v}
    eecf = snap.get(_EECF, [])
    if "meta" in eecf and cur.get("meta") not in (None, {}):
        chg["meta"] = {}
    rc_empty = "run_command" in eecf or (
        snap.get(_CRV, {}).get("schema_evidence") is None
        and "run_command" not in tcfg
        and "run_command" not in snap.get("missing_fields", [])
    )
    if rc_empty and cur.get("run_command") not in (None, ""):
        chg["run_command"] = ""
    sel, sid = _mo.ModelSelector(model_id=mid), snap["snapshot_id"]
    bk = _p(9, sel, chg, server_url, eo, ttl_seconds, sid, RESTORE_PLAN_KIND, rid)
    plan, warns = build_model_change_plan(ad, **bk)
    mm = _imm(plan["target_identity"])
    _chk(plan["configuration_after"] != tcfg or bool(mm), "rpd")
    rep = plan["change_effect"]["instance_replacement_required"]
    req_v = [*_REQ_V, *(["instance_replacement"] if rep else [])]
    plan["restore"] = _p(8, snapshot_path, sid, snap.get("benchmark_result"), req_v)
    return _seal_plan(plan), warns


def save_change_plan(plan, path):
    """Persist a reviewed change or restore plan with private permissions."""
    dest = Path(path).expanduser().absolute()
    body = json.dumps(dict(plan), indent=2, sort_keys=True, allow_nan=False) + "\n"
    return str(write_private_file_atomic(dest, body, **_SV_KW))


def apply_model_change_plan(
    client,
    *,
    plan,
    confirmed,
    expected_url=None,
    expected_organization_id=None,
    wait=False,
    wait_timeout_seconds=300.0,
    wait_interval_seconds=2.0,
    progress_callback=None,
):
    """Apply a confirmed change or restore plan after pre-write drift checks."""
    t, iv, cb = wait_timeout_seconds, wait_interval_seconds, progress_callback
    u, o = expected_url, expected_organization_id
    if wait:
        deployment_readiness.validate_wait_options(**_p(19, t, iv))
        _rd.validate_read_deadline_runtime()
    chk = validate_change_plan(plan, expected_url=u, expected_organization_id=o)
    exp_at = parse_plan_timestamp(chk.get("expires_at"), field="expires_at")
    _chk(not confirmed, "crq", plan_id=chk["plan_id"])
    id_, env = chk["target_identity"], chk["environment"]
    _chk(type(mid := id_.get("model_id")) is not int, "nom")
    ad = adapt_client(client)
    url, org = u or env["url"], o or env.get("organization_id")
    cur, cur_id = _obs_id(ad, mid, url, org, id_.get("route_id"), False)
    sch = _chk_schema(ad, chk, "sd")
    crev, prev = _cr(cur, schema=sch), chk.get(_CRV)
    _chk(crev != prev, "cd", model_id=mid, planned_revision=prev, current_revision=crev)
    if dr := _di.identity_mismatches(id_, cur_id):
        _chk(True, "tid", field=next(iter(dr)), mismatches=dr)
    is_rst, chgs = chk["plan_kind"] == RESTORE_PLAN_KIND, chk["changes"]
    _, pr_rev = _checked_revs(cur, chgs, sch, is_rst)
    _chk(pr_rev["configuration"] != chk.get("configuration_after"), "tcm")
    eff = assess_change_effect(crev["configuration"], pr_rev["configuration"])
    _di.require_route_attribution(ad, id_, reason=_R_CR)
    imp = observe_change_impact(ad, mid)
    _chk(chk.get("change_impact") != imp, "cid", observed_impact=imp)
    if (base := chk.get("baseline")) is not None:
        sf = base.get("snapshot_file") if isinstance(base, _M) else None
        _chk(not isinstance(sf, str), "badb")
        ob, rtb = _candidate_preflight(client, sf, cur_id, crev, pr_rev, chgs)
        _chk(ob != base, "cbd")
        rt0 = chk.get("follow_up", {}).get("runtime_before")
        _chk(not _re.same_runtime_observation(rtb, rt0), "crd")
        _chk(observe_change_impact(ad, mid) != imp, "pi")
    no_chg, after, upd, rr, rw = chk["status"] == "no_changes", cur, {}, None, []
    pre_inst_ids = None
    if not no_chg and crev["configuration"].get("replicas") == 0:
        insts = _mo.list_model_instances(ad, mid)
        pre_inst_ids = sorted(
            {
                iid
                for it in insts
                if isinstance(it, _M)
                and it.get("model_id") == mid
                and type(iid := it.get("id")) is int
            }
        )
    if not no_chg:
        after, upd = _write_verified_change(
            ad, cur, chgs, mid, expires_at=exp_at, restoring=is_rst
        )
    w_c = _cmd(mid, "wait")
    arev, rep = _cr(after, schema=sch), eff["instance_replacement_required"]
    ir, v_s = _IR_RP if rep else _IR_NR, "unchanged" if no_chg else "matched"
    ver = _p(4, v_s, arev, True, rr, ir, _RT_C, is_rst, is_rst)
    if pre_inst_ids is not None:
        ver["pre_existing_instance_ids"] = pre_inst_ids
    if rep:
        act0 = _p(16, _RP_ACT[0], _RP_REC if is_rst else _RP_ACT[1])
    elif is_rst:
        act0 = _p(16, *_RST_V_ACT)
    else:
        act0 = _p(16, *_RV_ACT)
    acts = [act0, _p(16, "wait", w_c)]
    if is_rst:
        rn_q = shlex.quote(str(id_.get("route_name")))
        acts.append(_p(16, "smoke", f"{_C_SMK} {rn_q}"))
    ps = "no_changes" if no_chg else "written"
    a1 = (chk["plan_id"], chk["plan_hash"], "succeeded", ps, not no_chg, id_, imp)
    a2 = (sorted(chgs), chk["configuration_before"], arev["configuration"], upd, rep)
    rcpt = _p(3, *a1, *a2, eff, ver, acts)
    if wait:
        bd = _p(5, "succeeded", "readiness", not no_chg, not no_chg, mid)
        w_vals = (chk["plan_id"], chk["plan_hash"], sorted(chgs), rep, ver)
        w_meta = dict(zip(_WM_K, w_vals, strict=True))
        w_part = {**rcpt, "wait": {"requested": True, "ready": False}}
        try:
            wk = _p(6, after, id_.get("route_name"), id_["route_id"], t, iv, cb)
            w_fn = deployment_readiness.wait_for_existing_model_readiness
            rr, rw = w_fn(client, **wk)
        except _e.CLIError as exc:
            ed = exc.details
            if "phase" in ed:
                ed["readiness_phase"] = ed["phase"]
            ed |= bd | w_meta
            ed["identity"] = (
                {**id_, **ed["identity"]} if isinstance(ed.get("identity"), _M) else id_
            )
            exc.data = {**w_part, **(exc.data if isinstance(exc.data, _M) else {})}
            raise
        except (KeyboardInterrupt, Exception) as exc:
            mk = "wi" if isinstance(exc, KeyboardInterrupt) else "pwr"
            det = {**bd, **w_meta, "reason": _TBL[mk][1], "suggested_commands": [w_c]}
            det["identity"] = id_
            err = _UA(_TBL[mk][2], details=det)
            err.data = w_part
            raise err from exc
        ver["readiness"] = rr
    return rcpt, rw


def _write_verified_change(
    adapter, current, changes, model_id, *, expires_at=None, restoring=False
):
    """Submit one update and verify every requested field in readback."""

    def _pw_err(exc, mk):
        cd = {"exception_type": type(exc).__name__}
        if isinstance(exc, _e.CLIError):
            cd = {"code": exc.code, "details": exc.details}
        det = _p(14, _PW_R, cd, "succeeded", _PW_P, True, model_id, [_cmd(model_id)])
        return _UA(_TBL[mk][2], details=det)

    allowed_legacy = _mu.legacy_space_backend_parameters(
        current.get("backend_parameters") if isinstance(current, _M) else None
    )
    req = _mu.ModelUpdateRequest(
        dict(changes),
        allow_legacy_space=restoring,
        allowed_legacy_parameters=allowed_legacy,
    )
    _mu.validate_model_update_capabilities(adapter, req)
    prep = _mu.prepare_model_update(current, req)
    _chk(expires_at is not None and expires_at <= datetime.now(UTC), "pe")
    try:
        submit_model_update(adapter, model_id=model_id, prepared=prep)
    except (Exception, KeyboardInterrupt) as exc:
        err = write_workflow.write_error(exc)
        out = err.details["request_outcome"]
        wb = {"phase": "write", "model_id": model_id}
        if out == "failed":
            exc.details |= {"request_outcome": "failed", **wb}
            raise
        if out == "not_sent":
            err.details |= wb
            raise err from exc
        if out == "succeeded":
            raise _pw_err(exc, "pwo") from exc
        obs = None
        with suppress(Exception):
            obs = adapter.get_item_json("models", model_id, resource_name="model")
        det = {"request_outcome": "unknown", "model_id": model_id}
        det["observed_revision"] = _cr(obs) if obs else None
        _chk(True, "wou", **det, suggested_commands=[_cmd(model_id)])
    try:
        after = _mu.read_verified_model_update(adapter, **_p(22, model_id, prep))
    except (Exception, KeyboardInterrupt) as exc:
        raise _pw_err(exc, "pwv") from exc
    return after, prep.payload


def _require_cmp(rev, changes, *, require_complete=False):
    if unsup := set(rev.get("not_applicable_fields", [])) & set(changes):
        _chk(True, "mna", fields=sorted(unsup))
    miss = set(rev.get("missing_fields", []))
    rsns = rev.get("missing_field_reasons", {})
    unsafe = {f for f, r in rsns.items() if r in _UNSAFE}
    unavail = {f for f in miss if rsns.get(f) != "preserved_current"}
    if fs := sorted((unavail if require_complete else miss & set(changes)) | unsafe):
        _chk(True, "cci", fields=fs)
