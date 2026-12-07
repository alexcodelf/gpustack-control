"""Deployment readiness observation, polling, progress, diagnostics, and remediation."""

import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from math import isfinite
from time import monotonic, sleep

from ..clients.gpustack_adapter import adapt_client
from ..core import errors, read_deadline, redaction, value_utils
from ..models import configuration_identity, model_logs, model_observation
from ..output.rendering import download_percentage
from ..runtime.runtime_evidence import analyze_runtime_evidence, phase_for_runtime_cause

_e, _rd, _red, _vu = errors, read_deadline, redaction, value_utils
_ci, _ml, _mo = configuration_identity, model_logs, model_observation

bounded_read, ReadDeadlineExpired = _rd.bounded_read, _rd.ReadDeadlineExpired
WaitProgress, list_model_instances = _mo.WaitProgress, _mo.list_model_instances
DIAGNOSTIC_TIMEOUT_SECONDS = _S_TO = SINGLE_OBSERVATION_TIMEOUT_SECONDS = 5.0
# Unreachable Workers or error states do not prove the instance process exited.
STOPPED_INSTANCE_STATES = frozenset({"stopped", "exited"})
_C_RAW = "known_model_weights_exceed_available_vram low_vram_headroom scheduler_no_suitable_workers insufficient_vram;;analyzing downloading initializing running scheduled starting;;error failed unreachable;;state phase reason evidence next_actions identity;;reason_codes target_cluster available_vram_bytes required_vram_floor_bytes stop_candidates replan_command suggested_commands;;model_id model_name replicas ready_replicas instance_states observed_vram_claim_bytes stop_command restore_command;;identity model_ready route_ready route_lookup_observed ready_replicas expected_replicas route_ready_target_count;;name route_id target_count ready_target_count targets observation_source;;source model_ready route_ready route_lookup_observed attempts;;source route_id route_name target_count ready_target_count observation_source;;model_id model_name cluster_id route_id route_name configuration_hash configuration_revision;;initial_model model_id expected_replicas default_route_name timeout_seconds interval_seconds operation_name expected_route_id progress_callback generation_check start_time discover_existing_route;;gpustackctl deploy plan --source catalog --model-set-id;;attempt elapsed_seconds next_check_seconds model expected_replicas model_ready route_ready route_lookup_observed route_info instances;;tail previous line_count text;;model_id route_name route_ids routes;;reason model_id replicas model route wait progress suggested_commands;;phase model_id replicas next_action;;model_id default_route_name expected_route_id discover_existing_route;;status capacity_decision evidence_source requires_confirmation automatic_stop replan_required_after_action;;status probable_causes suggested_actions;;model_id model_name cluster_id;;replicas model_state download_progress next_check_seconds;;model_instance_state download_progress diagnostic_cause;;logs instances;;observed target_count reason message suggested_commands;;model_id timeout_seconds;;model_id observed_states timeout_seconds;;model_id observed_states instance_count;;requested completed completed_at attempts timeout_seconds poll_interval_seconds model_ready route_ready route_lookup_observed;;model route wait progress;;action_required server_evaluation_required scheduler_diagnostics_and_instance_claims;;reason phase model_id complete wait_timeout_seconds suggested_commands;;expected_replicas route_lookup_observed allowed_replicas;;observation_stale last_observed_at instances_observed;;model route wait diagnostics resource_remediation progress suggested_commands;;route_targets_not_observed readiness_read_timeout scheduled_replicas_zero route_summary_lookup_failed route_summary_lookup_ambiguous worker_not_assigned scheduler_no_suitable_workers model_routes_http download_progress model_readiness_poll_unavailable instances_failed_without_restart route_target_identity_ambiguous route_target_lookup_unavailable route_target_lookup_failed;;model_id observation instance_id;;target_cluster available_vram_bytes required_vram_floor_bytes reason_codes replan_command;;model_ready route_ready route_lookup_observed;;phase message attempt elapsed_seconds;;model_id model resource_remediation existing observation;;diagnostics attempt elapsed_seconds;;route_lookup_succeeded route_targets_seen;;expected_replicas allowed_replicas;;source model cluster backend replicas distributed_across_workers scheduling_preference;;kind requires_confirmation command;;status warnings selected_instance selection analysis;;tail previous line_count;;status requires_confirmation automatic_stop;;reason basis;;reason request_outcome;;organization_id;;phase request_outcome"
_KV_RAW = "--cluster-id:cluster --backend:backend --replicas:replicas --distributed-across-workers:distributed_across_workers --placement-strategy:scheduling_preference||downloading:Model files are still downloading.;;starting:Model runtime is starting.;;runtime_readiness_not_reported:Runtime progress is visible, but readiness is not fully reported.;;ready:Model and route readiness were verified.;;blocked:Observed model state indicates readiness is blocked.;;timeout:Wait timeout elapsed before readiness was fully verified.;;wait_def:Waiting for deployment readiness.||poll_err:GPUStack model readiness poll was temporarily unavailable; continuing with the last observed model state.;;read_to:Timed out reading the model before readiness observation; the deployment was not cancelled.;;sched0:Cannot wait for readiness while the active scaling schedule sets replicas to 0.;;stopped:Cannot wait for a stopped model; scale it above zero first.;;no_route:No route target was linked to this model during the wait; a deployment without a linked route cannot become ready.;;dep_sum:GPUStack client does not expose route target lookup capability; route summary does not prove this model's readiness.;;fail_sum:Failed to query route targets for the created model; route summary does not prove this model's readiness.;;dep_only:GPUStack client does not expose route target lookup capability; returning planned route name only.;;fail_only:Failed to query route targets for the created model.;;rt_ambig:Route targets do not identify one unambiguous route for this model.;;sum_ambig:Multiple GPUStack routes matched the planned route name during readiness lookup.;;sum_fail:Failed to query route summary from GPUStack.;;wt_neg:Wait timeout must be non-negative.;;wi_pos:Wait interval must be greater than zero.;;stop_to:Timed out waiting for model instances to stop.;;shut_to:Timed out observing model shutdown.;;diag_to:Supplementary log diagnostics could not complete within their budget.;;no_wkr:No Worker is assigned; instance logs are not available yet.;;act1:Run gpustackctl models status to inspect instance state and route targets.;;act2:Run gpustackctl models logs with a larger --tail value.;;wt_to:Timed out waiting for {op} readiness; the deployment was not cancelled.;;ua_blk:{op} readiness is blocked and requires intervention.;;sched0_w:Active scaling schedule set replicas to 0 during {op}; cannot wait for serving readiness.;;rt_ch:Multiple routes are linked to this model; select an exact --route before {op}ing.;;req_i:GPUStack {res} response is missing integer field {k}.||huggingface:huggingface_repo_id;;modelscope:model_scope_model_id;;model_scope:model_scope_model_id;;local_path:local_path||downloading:downloading;;running:runtime_readiness_not_reported||current available (?:GPU|gpu) only has\\s+([0-9]+(?:\\.[0-9]+)?)\\s*(GiB|MiB|GB|MB)||model requires approximately\\s+([0-9]+(?:\\.[0-9]+)?)\\s*(GiB|MiB|GB|MB)||observe:status;;logs:logs||logs:--tail 100;;wait:--wait-timeout 1800"
_CP, _KVP = _C_RAW.split(";;"), _KV_RAW.split("||")
VRAM_PRESSURE_CODES = set(_CP[0].split())
ACTIVE_INSTANCE_STATES, _FAIL_STATES = set(_CP[1].split()), set(_CP[2].split())
_KS = [tuple(x.split()) for x in _CP[3:]]
_R_CAT, _R_OPTS = _KS[9], [tuple(x.split(":")) for x in _KVP[0].split()]
_R_RTNO, _R_RTO, _R_SZ, _R_SF, _R_SA, _R_NW, _R_NSW = _KS[33][:7]
_SRC_H, _DL, _C_POLL, _C_FAIL_NOR, _C_RT_AMB, _C_RT_UN, _C_RT_FL = _KS[33][7:]
_PHASE_MESSAGES = dict(x.split(":", 1) for x in _KVP[1].split(";;"))
_MSG = dict(x.split(":", 1) for x in _KVP[2].split(";;"))
_SRC_REF, _ST_PH = (dict(x.split(":") for x in _KVP[i].split(";;")) for i in (3, 4))
_gf, _int, _str = _vu.get_field, _vu.int_or_none, _vu.string_or_none
_pub, _issue = _red.public_text_or_none, _vu.render_issue
_ni, _dp = _mo.normalize_instance, download_percentage
_UA, _VE = _e.UserActionRequiredError, _e.ValidationError
_WT, _AE = _e.WaitTimeoutError, _e.APIError
_ACTS, _TO_A = (tuple(tuple(x.split(":")) for x in _KVP[i].split(";;")) for i in (7, 8))


@dataclass(frozen=True, slots=True)
class ReadinessObservation:
    """Readiness conclusion from model and route observations."""

    model_ready: bool
    route_ready: bool | None
    route_lookup_observed: bool

    @property
    def ready(self) -> bool:
        return self.model_ready and self.route_ready is True

    def as_progress_fields(self) -> dict[str, bool | None]:
        return _p(36, self.model_ready, self.route_ready, self.route_lookup_observed)


@dataclass(frozen=True, slots=True)
class ReadinessWaitResult:
    """Observed model and route, wait metadata, warnings, and progress entries."""

    model: object
    route: dict
    warnings: list
    wait: dict
    progress: list


def _p(idx, *vs):
    return dict(zip(_KS[idx], vs, strict=True))


_REM_BASE = _p(16, *_KS[28], True, False, True)
_UNAVAIL_R, _LG0 = _p(46, "unavailable", True, False), _p(45, 0, False, 0)
_BLK_SEL = _p(47, "blocking_runtime_evidence", ["state", "state_message"])
_IE_AN = _p(17, "insufficient_evidence", [], [_MSG["act1"], _MSG["act2"]])


def _nz(idx, *vs):
    return {k: v for k, v in zip(_KS[idx], vs, strict=True) if v is not None}


def _raise(cls, mk, **det):
    raise cls(_MSG.get(mk, mk), details=det)


def _ri(o, k):
    return _int(_gf(o, k), coerce=True)


def _sa(o, k):
    return _str(_gf(o, k), coerce=True, allow_enum=True)


def _cmd(mid, op="status", extra=""):
    return f"gpustackctl {extra}models {op} --id {mid}".replace("  ", " ")


def _li(ad, ep, rn, *, json=False, **p):
    fn = ad.list_items_json if json else ad.list_items
    return fn(ep, resource_name=rn, params=p or None, paginate=True)


def _br(rem, fn, *a, **kw):
    return bounded_read(rem, partial(fn, *a, **kw))


def _emit(prog, cb, item):
    prog.append(item)
    if cb is not None:
        cb(item)


def _base_prog(ph, att, el):
    m = _PHASE_MESSAGES.get(ph, _PHASE_MESSAGES["wait_def"])
    return _p(37, ph, m, att, round(max(0.0, el), 3))


def _state_str(o):
    return (_sa(o, "state") or "").lower()


def _valid_role_status(model):
    roles, st = _gf(model, "roles"), _gf(model, "role_status")
    if not roles or not isinstance(st, dict):
        return None
    ns = [_gf(r, "name") for r in roles]
    ok = ns and all(isinstance(n, str) and n and n in st for n in ns)
    return (ns, st) if ok and len(ns) == len(set(ns)) else None


def _diag_unavail(code, msg, det=None):
    rsn = {"code": code, "message": msg} | ({"details": det} if det is not None else {})
    return {"status": "unavailable", "reason": rsn}


def _sched(model):
    s = _gf(model, "scaling_schedule")
    if s is None or _gf(s, "enabled") is not True or _gf(s, "paused") is True:
        return None
    b, rs = _gf(s, "baseline_replicas"), _gf(s, "rules")
    out = {b} if type(b) is int and b >= 0 else set()
    if isinstance(rs, list):
        out.update(r for x in rs if type(r := _gf(x, "replicas")) is int and r >= 0)
    return out or None


def resolve_expected_replicas(model, *, expected_replicas, allowed_replicas=None):
    """Track observed scheduled replicas when an active unpaused schedule permits it."""
    ok_s = allowed_replicas is not None and _sched(model) is not None
    if ok_s and (obs := _ri(model, "replicas")) is not None and obs > 0:
        return obs if obs in allowed_replicas else expected_replicas
    return expected_replicas


def observe_readiness(
    model,
    route_info,
    *,
    expected_replicas,
    route_lookup_observed,
    allowed_replicas=None,
):
    """Evaluate readiness without performing I/O or changing lifecycle state."""
    mr = _model_ready(model, expected_replicas, allowed_replicas)
    rr = _route_ready(route_info) if route_lookup_observed else None
    return ReadinessObservation(mr, rr, route_lookup_observed)


def role_replica_counts(model):
    """Sum per-role ready and desired counts from RoleStatus rows."""
    if (vs := _valid_role_status(model)) is None:
        return None
    ps = [(_ri(vs[1][n], "ready"), _ri(vs[1][n], "desired")) for n in vs[0]]
    if any(type(r) is not int or r < 0 or type(d) is not int or d < 0 for r, d in ps):
        return None
    return sum(r for r, _ in ps), sum(d for _, d in ps)


def instances_failed_without_restart(model, instances):
    """Return True when restart_on_error is disabled and every replica has failed."""
    m, ins = model, instances
    if not ins or _ri(m, "ready_replicas") != 0:
        return False
    if _gf(m, "restart_on_error") is not False:
        return False
    if any(_state_str(i) not in {"error", "failed"} for i in ins):
        return False
    if (c := role_replica_counts(m)) is not None:
        return c[0] == 0 and c[1] > 0 and len(ins) == c[1]
    return False if _gf(m, "roles") else len(ins) == _ri(m, "replicas")


def _model_ready(model, exp_reps, allowed_reps=None):
    if _gf(model, "roles"):
        vs = _valid_role_status(model)
        if vs is None or _str(_gf(model, "state"), allow_enum=True) != "running":
            return False
        ra = _gf(_gf(model, "disaggregation"), "readiness") == "all"
        for n in vs[0]:
            need = (_ri(vs[1][n], "desired") or 1) if ra else 1
            if (_ri(vs[1][n], "ready") or 0) < need:
                return False
        return True
    tgt = resolve_expected_replicas(model, **_p(41, exp_reps, allowed_reps))
    return _ri(model, "replicas") == tgt and (_ri(model, "ready_replicas") or 0) >= tgt


def _route_ready(ri):
    if ri.get("observation_source") == _SRC_H:
        return False
    if (rtc := _ri(ri, "ready_target_count")) is not None:
        return rtc >= 1
    if (_ri(ri, "target_count") or 0) < 1:
        return False
    ts = [t for t in ri.get("targets", []) if isinstance(t, dict)]
    return any(_str(t.get("state")) in {"active", "ready"} for t in ts)


def validate_wait_options(*, wait_timeout_seconds, wait_interval_seconds):
    """Validate wait timing options before submitting any write."""
    for v, ok, mk, opt in (
        (wait_timeout_seconds, wait_timeout_seconds >= 0, "wt_neg", "--wait-timeout"),
        (wait_interval_seconds, wait_interval_seconds > 0, "wi_pos", "--wait-interval"),
    ):
        if not (isfinite(v) and ok):
            _raise(_VE, mk, option=opt, value=v if isfinite(v) else str(v))


def _raise_wf(c, ctx, cur, ri, att, wi, to, end=None, insts=(), blk=None):
    mid, prog, cb, rem, st, op = ctx
    ob = None
    if not to:
        if blk is None:
            sel = _ni(insts[0]) if len(insts) == 1 else None
            an = analyze_runtime_evidence(log_text="", selected_instance=sel or {})
            ins_n, rs_fn = [_ni(i) for i in insts], {"reason": _C_FAIL_NOR}
            blk = _p(44, "available", [], sel, rs_fn, an) | {"instances": ins_n}
        ob = _mo.ModelObservation(cur, insts, [], route_targets_observed=False)
    diags, erem = _final_diagnostics(c, **_p(38, mid, cur, rem, blk, ob))
    el = monotonic() - st
    if to:
        rl_ok, rt_seen, stale, lat = end
        if prog:
            prog[-1] |= {"observation_stale": stale, "last_observed_at": lat}
        wi["diagnostic_timeout_seconds"] = DIAGNOSTIC_TIMEOUT_SECONDS
    if (be := build_diagnostics_progress_entry(**_p(39, diags, att, el))) is not None:
        _emit(prog, cb, be)
    if to:
        _emit(prog, cb, _base_prog("timeout", att, el))
        sel = diags.get("selected_instance") if isinstance(diags, dict) else None
        iid = (
            sel.get("id")
            if isinstance(sel, dict) and type(sel.get("id")) is int
            else None
        )
        tail = []
        for o, s in _TO_A:
            ic = f" --instance-id {iid}" if o == "logs" and iid is not None else ""
            tail.append(f"{_cmd(mid, o)}{ic} {s}")
        cmds = [_cmd(mid), *tail]
    else:
        cmds = [_cmd(mid), *erem.get("suggested_commands", [])]
    mdl = normalize_model_info(cur, fallback_name=None)
    ck = {"progress": prog, "reason_override": None if to else "readiness_blocked"}
    ct = build_wait_observation_contract(cur, ri, wi, **ck)
    det = _p(32, mdl, ri, wi, diags, erem, prog, cmds) | ct
    if to and (ro := _route_observation_issue(**_p(40, rl_ok, rt_seen))) is not None:
        det["route_observation"] = ro
    _raise(_WT if to else _UA, _MSG["wt_to" if to else "ua_blk"].format(op=op), **det)


def wait_for_deployment_readiness(
    client,
    *,
    initial_model,
    model_id,
    expected_replicas,
    default_route_name,
    timeout_seconds,
    interval_seconds,
    operation_name="deploy apply",
    expected_route_id=None,
    progress_callback=None,
    resource_remediation=None,
    discover_existing_route=False,
    generation_check=None,
    start_time=None,
):
    """Poll model and route state until both are ready or time expires."""
    ad, st = adapt_client(client), monotonic() if start_time is None else start_time
    t, iv, mid, drn = timeout_seconds, interval_seconds, model_id, default_route_name
    cb, gc, disc = progress_callback, generation_check, discover_existing_route
    # timeout_seconds == 0 still runs one bounded observation cycle.
    dl, att, cur = st + (t or SINGLE_OBSERVATION_TIMEOUT_SECONDS), 0, initial_model
    grp, al_r = bool(_gf(cur, "roles")), _sched(cur)
    ri, warns, prog, seen = _empty_route_info(drn), [], [], set()
    rl_obs, rl_ok, rt_seen, mr, stale, rr = False, False, False, False, False, None
    lat, erid = isoformat(datetime.now(UTC)), expected_route_id
    ctx = (mid, prog, cb, resource_remediation, st, operation_name)

    def _add_warn(w):
        if isinstance(w, dict) and (not (c := _str(w.get("code"))) or c not in seen):
            if c:
                seen.add(c)
            warns.append(w)

    while True:
        att += 1
        try:
            rk = _p(15, mid, drn, erid, disc)
            ri, rw, rl_obs = _br(dl - monotonic(), lookup_route_info, ad, **rk)
        except ReadDeadlineExpired:
            stale = True
            break
        if disc and erid is None:
            _require_route_choice(rw)
        if rl_obs:
            rl_ok, rt_seen = True, rt_seen or bool(_ri(ri, "target_count"))
            erid = ri.get("route_id") if erid is None else erid
        _add_warn(rw)
        xr = resolve_expected_replicas(cur, **_p(41, expected_replicas, al_r))
        rd = observe_readiness(cur, ri, **_p(30, xr, rl_obs, al_r))
        mr, rr, now = rd.model_ready, rd.route_ready, monotonic()
        nxt = None if mr and rr is True else min(iv, max(0.0, dl - now))
        insts, io = [], False
        if not rd.ready or gc is not None:
            try:
                insts = _br(dl - monotonic(), list_model_instances, client, mid)
                io = True
            except (_e.CLIError, ReadDeadlineExpired):
                stale = True
        gen_ok = gc is None or (io and gc(cur, insts))
        mr, now = mr and gen_ok, monotonic()
        if nxt is not None or not gen_ok:
            nxt = min(iv, max(0.0, dl - now))
        pk = _p(10, att, now - st, nxt, cur, xr, mr, rr, rl_obs, ri, insts)
        entry = build_wait_progress_entry(**pk) | _p(31, stale, lat, io)
        if io:
            entry["instances"] = [{**_ni(i), _DL: _dp(_gf(i, _DL))} for i in insts]
        _emit(prog, cb, entry)
        if mr and rr is True and now <= dl:
            ts = isoformat(datetime.now(UTC))
            wi_ok = _p(26, True, True, ts, att, t, iv, mr, rr, rl_obs)
            return ReadinessWaitResult(cur, ri, warns, wi_ok, prog)
        wi_f = _p(26, True, False, None, att, t, iv, mr, rr, rl_obs)
        sc0 = not grp and al_r is not None and _sched(cur) is not None
        if sc0 and _ri(cur, "replicas") == 0 and 0 in al_r:
            mdl = normalize_model_info(cur, fallback_name=drn)
            m0 = _MSG["sched0_w"].format(op=operation_name)
            _raise(_UA, m0, **_p(13, _R_SZ, mid, 0, mdl, ri, wi_f, prog, [_cmd(mid)]))
        blk = None
        for nm_i in (_ni(x) for x in insts):
            an = analyze_runtime_evidence(log_text="", selected_instance=nm_i)
            cs = cs if isinstance(cs := an.get("probable_causes"), list) else ()
            if any(isinstance(c, dict) and c.get("code") == _R_NSW for c in cs):
                blk = _p(44, "available", [], nm_i, _BLK_SEL, an) | {"logs": _LG0}
                break
        if blk is not None or (io and instances_failed_without_restart(cur, insts)):
            _raise_wf(client, ctx, cur, ri, att, wi_f, False, None, insts, blk)
        if t == 0 or (rem := dl - monotonic()) <= 0:
            break
        sleep(min(iv, rem))
        if monotonic() >= dl:
            break
        pfn = ad.get_item_json if (gc is not None or grp) else ad.get_item
        try:
            cur = _br(dl - monotonic(), pfn, "models", mid, resource_name="model")
            stale, lat = False, isoformat(datetime.now(UTC))
        except ReadDeadlineExpired:
            stale = True
            break
        except _AE as exc:
            if exc.code != "remote_unavailable":
                raise
            stale, d = True, exc.details if isinstance(exc.details, dict) else {}
            _add_warn(_issue(_C_POLL, _MSG["poll_err"], details=d))

    wi_t = _p(26, True, False, None, att, t, iv, mr, rr, rl_obs)
    _raise_wf(client, ctx, cur, ri, att, wi_t, True, (rl_ok, rt_seen, stale, lat))


def wait_for_existing_model_readiness(
    client,
    *,
    initial_model,
    default_route_name,
    timeout_seconds,
    interval_seconds,
    progress_callback=None,
    expected_route_id=None,
    generation_check=None,
):
    """Wait for an existing model and its route to become ready."""
    t, iv, st, m = timeout_seconds, interval_seconds, None, initial_model
    validate_wait_options(wait_timeout_seconds=t, wait_interval_seconds=iv)
    mid = required_int(m, "id", "model")

    def _check_replicas(model_obj):
        rep = required_int(model_obj, "replicas", "model")
        if rep <= 0:
            cmd, base = _cmd(mid), _p(14, "preflight", mid, rep, _cmd(mid))
            if _gf(_gf(model_obj, "scaling_schedule"), "enabled") is True:
                _raise(_UA, "sched0", **base, reason=_R_SZ, suggested_commands=[cmd])
            _raise(_VE, "stopped", **base, **_p(48, "model_stopped", "not_sent"))
        return rep

    r = _check_replicas(m)
    need_raw = isinstance(m, Mapping) and (
        "roles" not in m
        or "state" not in m
        or (bool(_gf(m, "roles")) and "role_status" not in m)
    )
    if (_gf(m, "roles") and generation_check is None) or need_raw:
        st, ad = monotonic(), adapt_client(client)
        try:
            rem = (t or SINGLE_OBSERVATION_TIMEOUT_SECONDS) - (monotonic() - st)
            m = _br(rem, ad.get_item_json, "models", mid, resource_name="model")
        except ReadDeadlineExpired:
            d = _p(29, _R_RTO, "preflight", mid, False, t, [_cmd(mid, "wait")])
            raise _WT(_MSG["read_to"], details=d) from None
        r = _check_replicas(m)
        if _gf(m, "roles") and generation_check is None:

            def generation_check(cur, _i):
                return _gf(cur, "state") == "running"

    rn = _str(default_route_name) or _str(_gf(m, "name")) or f"model-{mid}"
    er, cb, gc = expected_route_id, progress_callback, generation_check
    disc = default_route_name is None and er is None
    wk = _p(8, m, mid, r, rn, t, iv, "models wait", er, cb, gc, st, disc)
    x = wait_for_deployment_readiness(client, **wk)
    mdl = normalize_model_info(x.model, fallback_name=rn)
    c = build_wait_observation_contract(x.model, x.route, x.wait, progress=x.progress)
    return _p(27, mdl, x.route, x.wait, x.progress) | c, x.warnings


def resolve_existing_model_route_id(client, *, model_id, model_name):
    """Pin a discovered route before restart and reject route ambiguity."""
    try:
        rk, ad = _p(15, model_id, model_name, None, True), adapt_client(client)
        route, warn, obs = _br(_S_TO, lookup_route_info, ad, **rk)
    except (_AE, _e.DependencyError, ReadDeadlineExpired):
        return None
    _require_route_choice(warn, operation="restart")
    return route.get("route_id") if obs else None


def _route_observation_issue(*, route_lookup_succeeded, route_targets_seen):
    if not route_lookup_succeeded or route_targets_seen:
        return None
    return _p(22, False, 0, _R_RTNO, _MSG["no_route"], ["gpustackctl routes list"])


def _require_route_choice(warning, *, operation="wait"):
    if warning is not None and warning.get("code") == _C_RT_AMB:
        det = warning.get("details", {})
        rs = [r.get("name") for r in det.get("routes") or () if isinstance(r, dict)]
        pfx = f"gpustackctl models {operation} --route "
        cmds = [f"{pfx}{shlex.quote(n)}" for x in rs if (n := _str(x))]
        ex = _p(50, "preflight", "not_sent") if operation == "restart" else {}
        full = {**det, **ex, "reason": _C_RT_AMB, "suggested_commands": cmds}
        raise _UA(_MSG["rt_ch"].format(op=operation), details=full)


def wait_for_instances_stopped(
    client,
    *,
    model_id,
    timeout_seconds,
    interval_seconds,
    progress_callback=None,
    start_time=None,
):
    """Wait until no instance of a model remains active."""
    t, iv = timeout_seconds, interval_seconds
    validate_wait_options(wait_timeout_seconds=t, wait_interval_seconds=iv)
    st = monotonic() if start_time is None else start_time
    dl = monotonic() + (t or SINGLE_OBSERVATION_TIMEOUT_SECONDS)
    while True:
        try:
            rem = max(0.001, dl - monotonic())
            insts = _br(rem, list_model_instances, client, model_id)
        except ReadDeadlineExpired:
            raise _WT(_MSG["shut_to"], details=_p(23, model_id, t)) from None
        sts = [_state_str(i) or "unknown" for i in insts]
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "stopping",
                    "elapsed_seconds": round(max(0.0, monotonic() - st), 3),
                    "instances": [_ni(i) for i in insts],
                    "message": "Waiting for existing instances to stop.",
                }
            )
        if not insts or all(s in STOPPED_INSTANCE_STATES for s in sts):
            return _p(25, model_id, sts, len(insts))
        if t == 0 or monotonic() >= dl:
            raise _WT(_MSG["stop_to"], details=_p(24, model_id, sts, t))
        sleep(min(iv, max(0.0, dl - monotonic())))


def _final_diagnostics(
    client, *, model_id, model, resource_remediation, existing=None, observation=None
):
    dl, diags = monotonic() + DIAGNOSTIC_TIMEOUT_SECONDS, dict(existing or {})
    ck = _p(34, model_id, observation, (diags.get("selected_instance") or {}).get("id"))
    try:
        ev = _br(dl - monotonic(), _collect_wait_timeout_diagnostics, client, **ck)
    except (ReadDeadlineExpired, Exception) as exc:
        is_to = isinstance(exc, ReadDeadlineExpired)
        code = "diagnostic_timeout" if is_to else "diagnostic_unavailable"
        ev = _diag_unavail(code, _MSG["diag_to"])
    if existing is None:
        diags = ev
    else:
        ok_a = ev.get("status") == "available"
        diags["logs"] = ev.get("logs", {}) if ok_a else ev
        if ok_a:
            for key in ("previous_logs", "worker"):
                if key in ev and key not in diags:
                    diags[key] = ev[key]
            if (
                isinstance(ev.get("analysis"), dict)
                and ev["analysis"].get("status") == "matched"
                and (diags.get("analysis") or {}).get("status") != "matched"
            ):
                diags["analysis"] = ev["analysis"]
        if ok_a and diags.get("selection", {}).get("reason") == _C_FAIL_NOR:
            diags.update(ev)
    diags["budget_seconds"] = DIAGNOSTIC_TIMEOUT_SECONDS
    if not (rem := resource_remediation or {}):
        try:
            fn = _build_readiness_remediation
            rem = _br(dl - monotonic(), fn, client, model, diags)
        except (ReadDeadlineExpired, Exception):
            diags["remediation_unavailable"] = True
    return diags, rem


def _diag_budget_deadline() -> float:
    rem = _rd.remaining_seconds()
    budget = (
        DIAGNOSTIC_TIMEOUT_SECONDS
        if rem is None
        else min(DIAGNOSTIC_TIMEOUT_SECONDS, rem)
    )
    return monotonic() + budget


def _bounded_log_payload(res: Mapping[str, object]) -> dict[str, object]:
    logs = res.get("logs") if isinstance(res.get("logs"), Mapping) else {}
    lr = res.get("log_request") if isinstance(res.get("log_request"), Mapping) else {}
    txt = "\n".join(str(logs.get("text") or "").splitlines()[-200:])
    txt = txt.encode("utf-8")[-65536:].decode("utf-8", errors="ignore")
    return _p(11, lr.get("tail"), lr.get("previous"), logs.get("line_count"), txt)


def _is_404_error(exc: _e.CLIError) -> bool:
    det = exc.details if isinstance(exc.details, Mapping) else {}
    return (
        getattr(exc, "code", None) == "remote_not_found"
        or det.get("status_code") == 404
    )


def _fetch_worker_summary(client, selected_instance, *, diag_dl: float):
    if not isinstance(selected_instance, Mapping):
        return None
    wid = _int(_gf(selected_instance, "worker_id"), coerce=True)
    if wid is None or monotonic() >= diag_dl:
        return None
    try:
        w = adapt_client(client).get_item_json("workers", wid, resource_name="worker")
    except (_AE, _e.DependencyError):
        return None
    if not isinstance(w, Mapping):
        return None
    m = _gf(w, "maintenance")
    wstate = _sa(w, "state") or None
    maint = bool(
        (isinstance(m, Mapping) and _gf(m, "enabled") is True)
        or (wstate or "").lower() == "maintenance"
    )
    unreach = bool(
        _gf(w, "unreachable") is True or (wstate or "").lower() == "unreachable"
    )
    return {
        "worker_id": wid,
        "worker_state": wstate,
        "maintenance": maint,
        "unreachable": unreach,
    }


def _select_restart_candidate(client, observation, *, li, instance_id):
    if instance_id is not None:
        return li[0] if li else None
    if len(li) == 1:
        return li[0]
    try:
        sel_i, _, _, _ = _ml.select_log_source(
            client,
            observation,
            instance_id=None,
            worker_id=None,
            container_name=None,
            previous=False,
        )
        return sel_i
    except _e.CLIError:
        return None


def _merge_diagnostic_warnings(base: list, extra: list) -> list:
    out = list(base)
    seen = {w.get("code") for w in out if isinstance(w, Mapping) and w.get("code")}
    for w in extra:
        if not isinstance(w, Mapping) or w.get("code") not in seen:
            out.append(w)
            if isinstance(w, Mapping) and w.get("code"):
                seen.add(w["code"])
    return out


def _recover_404_with_previous(
    client,
    observation,
    *,
    exc: _e.CLIError,
    instance_id,
    li,
    warnings: list,
    diag_dl: float,
):
    cand = _select_restart_candidate(
        client, observation, li=li, instance_id=instance_id
    )
    rc = _int(_gf(cand, "restart_count"), coerce=True) or 0
    cid = _int(_gf(cand, "id"), coerce=True)
    prev_res, prev_warns = None, []
    if cand is not None and rc > 0 and cid is not None and monotonic() < diag_dl:
        try:
            p_kw = {
                "tail": 200,
                "instance_id": cid,
                "previous": True,
                "warnings": warnings,
            }
            prev_res, prev_warns = _ml.collect_model_log_evidence(
                client, observation, **p_kw
            )
        except _e.CLIError:
            prev_res = None
    cur_unavail = _diag_unavail(exc.code, exc.message, exc.details)
    if prev_res is None:
        w_sum = _fetch_worker_summary(client, cand, diag_dl=diag_dl)
        if w_sum is not None:
            cur_unavail["worker"] = w_sum
        return cur_unavail
    prev_an = rv if isinstance(rv := prev_res.get("analysis"), dict) else _IE_AN
    si, sl = prev_res.get("selected_instance"), prev_res.get("selection")
    out = _p(44, "available", list(prev_warns), si, sl, prev_an) | {
        "logs": cur_unavail,
        "previous_logs": _bounded_log_payload(prev_res),
    }
    if (w_sum := _fetch_worker_summary(client, si, diag_dl=diag_dl)) is not None:
        out["worker"] = w_sum
    return out


def _collect_wait_timeout_diagnostics(
    client, *, model_id, observation=None, instance_id=None
):
    iid, diag_dl = instance_id, _diag_budget_deadline()
    li, ow = [], []
    try:
        if observation is None:
            sel_m = _mo.ModelSelector(model_id=model_id)
            kw = {"selector": sel_m, "include_route_targets": False}
            observation, ow = _mo.observe_model(client, **kw)
        li = [i for i in observation.instances if iid is None or _gf(i, "id") == iid]
        if li and all(_gf(i, "worker_id", "unobserved") is None for i in li):
            ins = [_ni(i) for i in observation.instances]
            return _diag_unavail(_R_NW, _MSG["no_wkr"], {"instances": ins})
        kw = {"tail": 200, "instance_id": iid, "warnings": ow}
        res, warns = _ml.collect_model_log_evidence(client, observation, **kw)
    except _e.CLIError as exc:
        if observation is not None and _is_404_error(exc):
            return _recover_404_with_previous(
                client,
                observation,
                exc=exc,
                instance_id=iid,
                li=li,
                warnings=ow,
                diag_dl=diag_dl,
            )
        return _diag_unavail(exc.code, exc.message, exc.details)
    an = rv if isinstance(rv := res.get("analysis"), dict) else _IE_AN
    lg = _bounded_log_payload(res)
    si, sl = res.get("selected_instance"), res.get("selection")
    warns_out = list(warns)
    out = _p(44, "available", warns_out, si, sl, an) | {"logs": lg}
    rc = _int(_gf(si, "restart_count"), coerce=True) or 0
    si_id = _int(_gf(si, "id"), coerce=True) if isinstance(si, Mapping) else iid
    if (
        rc > 0
        and an.get("status") == "insufficient_evidence"
        and si_id is not None
        and monotonic() < diag_dl
    ):
        try:
            p_kw = {"tail": 200, "instance_id": si_id, "previous": True, "warnings": []}
            prev_res, prev_warns = _ml.collect_model_log_evidence(
                client, observation, **p_kw
            )
        except _e.CLIError:
            prev_res, prev_warns = None, []
        if prev_res is not None:
            out["previous_logs"] = _bounded_log_payload(prev_res)
            prev_an = prev_res.get("analysis")
            if isinstance(prev_an, dict) and prev_an.get("status") == "matched":
                out["analysis"] = prev_an
            out["warnings"] = _merge_diagnostic_warnings(warns_out, list(prev_warns))
    if (w_sum := _fetch_worker_summary(client, si, diag_dl=diag_dl)) is not None:
        out["worker"] = w_sum
    return out


def _build_readiness_remediation(client, model, diagnostics):
    an = diagnostics.get("analysis")
    cs = an.get("probable_causes", []) if isinstance(an, dict) else []
    codes = {str(c.get("code")) for c in cs if isinstance(c, dict) and c.get("code")}
    if not codes:
        return {}
    sel = diagnostics.get("selected_instance")
    msg = _str(_gf(sel, "state_message")) or ""
    cid = _ri(model, "cluster_id") or _ri(sel, "cluster_id")
    cname = _pub(_str(_gf(model, "cluster_name")) or _str(_gf(sel, "cluster_name")))
    sl, req = (_str(_gf(model, "source"), allow_enum=True) or "").lower(), {}
    if (ref := _str(_gf(model, _SRC_REF[sl])) if sl in _SRC_REF else None) is not None:
        s_ = "modelscope" if sl == "model_scope" else sl
        d_ = _gf(model, "distributed_inference_across_workers")
        dw = ("true" if d_ else "false") if isinstance(d_, bool) else None
        sc_ = _sa(model, "placement_strategy")
        ps = sc_ if sc_ in {"binpack", "spread"} else None
        c_, b_ = _ri(model, "cluster_id"), _sa(model, "backend")
        req = _nz(42, s_, ref, c_, b_, _ri(model, "replicas"), dw, ps)
    mem = []
    for pat in _KVP[5:7]:
        m = re.search(pat, msg, re.IGNORECASE)
        u = 1024**3 if m and m.group(2).lower() in {"gib", "gb"} else 1024**2
        mem.append(int(float(m.group(1)) * u) if m else None)
    cl_d = {"id": cid, "name": cname}
    rk = _p(35, cl_d, mem[0], mem[1], codes, build_replan_command(req))
    return build_resource_remediation(client, **rk)


def lookup_route_info(
    adapter,
    *,
    model_id,
    default_route_name,
    expected_route_id=None,
    discover_existing_route=False,
):
    """Observe route targets for a model, falling back to route summaries when blocked."""
    m, drn = model_id, default_route_name
    erid, disc = expected_route_id, discover_existing_route
    try:
        targets = _li(adapter, "model_route_targets", "model route targets", model_id=m)
    except (_AE, _e.DependencyError) as exc:
        summary, sw = lookup_route_summary(adapter, route_name=drn)
        code = _C_RT_UN if (dep := isinstance(exc, _e.DependencyError)) else _C_RT_FL
        base = exc.details if dep and isinstance(exc.details, dict) else {}
        if not dep:
            base = {"reason": _pub(str(exc))}
        if summary is not None and (erid is None or summary.get("route_id") == erid):
            msg = _MSG["dep_sum" if dep else "fail_sum"]
            iss = _issue(code, msg, details={**base, "fallback": _SRC_H})
            return summary, iss, False
        sd = sw.get("details") if not dep and isinstance(sw, dict) else None
        if isinstance(sd, dict):
            base["route_summary_reason"] = sd
        msg = _MSG["dep_only" if dep else "fail_only"]
        return _empty_route_info(drn), _issue(code, msg, details=base), False

    kept = []
    for t in targets:
        rid, rnm = _gf(t, "route_id"), _str(_gf(t, "route_name"))
        ok_r = rid == erid if erid is not None else (disc or rnm == drn)
        if _gf(t, "model_id") == m and type(rid) is int and rid > 0 and ok_r:
            kept.append(t)
    if disc and erid is None:
        kept = [t for t in kept if _str(_gf(t, "route_name")) == drn] or kept
    rids = {_gf(t, "route_id") for t in kept}
    rnames = {n for t in kept if (n := _str(_gf(t, "route_name"))) is not None}
    if len(rids) > 1 or len(rnames) > 1:
        ps = {(_gf(t, "route_id"), _str(_gf(t, "route_name")) or "") for t in kept}
        rts = [{"id": rid, "name": _pub(rn) or ""} for rid, rn in sorted(ps)]
        det = _p(12, m, _pub(drn), sorted(rids), rts)
        iss = _issue(_C_RT_AMB, _MSG["rt_ambig"], details=det)
        return _empty_route_info(drn), iss, False
    norm = [_mo.normalize_route_target(t) for t in kept]
    sts = [st for t in norm if (st := _str(t.get("state"))) is not None]
    rn, rid = next(iter(rnames), drn), next(iter(rids), None)
    rtc = sum(st in {"active", "ready"} for st in sts) if sts else None
    return _p(4, _pub(rn), rid, len(norm), rtc, norm, "model_route_targets"), None, True


def lookup_route_summary(adapter, *, route_name):
    """Look up one exact route through the route summary endpoint."""
    try:
        items = _li(adapter, "model_routes", "model routes", json=True, name=route_name)
    except _AE as exc:
        det = {"route_name": _pub(route_name), "reason": _pub(str(exc))}
        return None, _issue(_R_SF, _MSG["sum_fail"], details=det)
    if not (exact := [i for i in items if _str(_gf(i, "name")) == route_name]):
        return None, None
    if len(exact) > 1:
        rn_, ids = _pub(route_name), [_gf(i, "id") for i in exact]
        det = {"route_name": rn_, "route_ids": ids}
        return None, _issue(_R_SA, _MSG["sum_ambig"], details=det)
    r = exact[0]
    rn, rid = _str(_gf(r, "name")) or route_name, _gf(r, "id")
    tc, rc_ = _ri(r, "targets"), _ri(r, "ready_targets")
    return _p(4, _pub(rn), rid, tc, rc_, [], _SRC_H), None


def build_wait_info(
    *,
    requested,
    completed,
    completed_at,
    attempts,
    timeout_seconds,
    poll_interval_seconds,
    model_ready,
    route_ready,
    route_lookup_observed,
):
    """Build the stable wait-result dictionary."""
    return dict(locals())


def build_wait_observation_contract(
    model, route_info, wait_info, *, progress, reason_override=None
):
    """Build decision fields shared between deploy apply and models wait."""
    done, rg, wg = bool(wait_info.get("completed")), route_info.get, wait_info.get
    ph = progress[-1].get("phase") if progress else None
    ph = ph if isinstance(ph, str) and ph else ("ready" if done else "waiting")
    dfb = "readiness_blocked" if ph == "blocked" else "wait_timeout"
    rsn = reason_override if reason_override is not None else (None if done else dfb)
    rev, mid = _ci.configuration_revision(model), _gf(model, "id")
    rid, rnm = rg("route_id"), _pub(rg("name"))
    ew = _p(5, "wait", *(wg(k) for k in _KS[5][1:]))
    _tc, _rc = rg("target_count"), rg("ready_target_count")
    er = _p(6, "route", rid, rnm, _tc, _rc, rg("observation_source"))
    acts = [_p(43, k, False, _cmd(mid, o)) for k, o in _ACTS]
    mn, cid = _pub(_gf(model, "name")), _gf(model, "cluster_id")
    org = _gf(model, "organization_id")
    id_ = _p(7, mid, mn, cid, rid, rnm, rev["hash"], rev) | _nz(49, org)
    return _p(0, "ready" if done else "waiting", ph, rsn, [ew, er], acts, id_)


def normalize_model_info(value, *, fallback_name):
    """Normalize model fields for apply receipts and timeout errors."""
    payload = _mo.normalize_model(value)
    payload["id"] = required_int(value, "id", "model")
    payload["name"] = _pub(_str(_gf(value, "name")) or _str(fallback_name))
    return payload


def required_int(value, key, resource_name):
    """Require an integer identifier from a GPUStack response."""
    if isinstance(fv := _gf(value, key), bool) or not isinstance(fv, int):
        _raise(_AE, _MSG["req_i"].format(res=resource_name, k=key), field=key)
    return fv


def isoformat(value):
    """Format UTC timestamps without microseconds."""
    return value.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _empty_route_info(default_route_name):
    return _p(4, _pub(default_route_name), None, 0, None, [], None)


def _aggregate_instance_download_progress(instances):
    if not instances:
        return None
    dl_progs: list[float] = []
    all_progs: list[float] = []
    has_unreported_dl = False
    for inst in instances:
        is_dl = (_sa(inst, "state") or "").lower() == "downloading"
        prog = _dp(_gf(inst, _DL))
        if prog is None:
            if is_dl:
                has_unreported_dl = True
            continue
        all_progs.append(prog)
        if is_dl:
            dl_progs.append(prog)
    if dl_progs:
        return min(dl_progs)
    if has_unreported_dl or not all_progs:
        return None
    return min(all_progs)


def build_wait_progress_entry(
    *,
    attempt,
    elapsed_seconds,
    next_check_seconds,
    model,
    expected_replicas,
    model_ready,
    route_ready,
    route_lookup_observed,
    route_info,
    instances=None,
):
    """Build one structured progress snapshot from a wait-loop observation."""
    rr, mr = _ri(model, "ready_replicas") or 0, _ri(model, "replicas")
    exp = mr if _gf(model, "roles") and type(mr) is int else expected_replicas
    if (rc := role_replica_counts(model)) is not None:
        rr, exp = rc
    ins = instances or []
    ms, dl = _sa(model, "state"), _dp(_gf(model, _DL))
    if dl is None:
        dl = _aggregate_instance_download_progress(ins)
    sl, m_r, r_r = (ms or "").lower(), model_ready, route_ready
    if sl in _FAIL_STATES or instances_failed_without_restart(model, ins):
        ph = "blocked"
    elif m_r and r_r is True:
        ph = "ready"
    elif sl == "downloading" or (not m_r and dl is not None and dl < 100):
        ph = "downloading"
    elif m_r and r_r is not True:
        ph = "runtime_readiness_not_reported"
    else:
        dl_s = [_str(_gf(i, "state"), allow_enum=True) == "downloading" for i in ins]
        ph = "downloading" if any(dl_s) else "starting"
    id_ = _nz(18, _gf(model, "id"), _pub(_gf(model, "name")), _gf(model, "cluster_id"))
    bp = _base_prog(ph, attempt, elapsed_seconds)
    rtc, nc = _ri(route_info, "ready_target_count"), next_check_seconds
    e = bp | _p(3, id_, m_r, r_r, route_lookup_observed, rr, exp, rtc)
    ncs = None if nc is None else round(max(0.0, nc), 3)
    return e | _nz(19, mr, ms or None, dl, ncs)


def build_diagnostics_progress_entry(*, diagnostics, attempt, elapsed_seconds):
    """Convert terminal runtime evidence into one progress event."""
    sel, an = diagnostics.get("selected_instance"), diagnostics.get("analysis")
    if not isinstance(sel, dict):
        return None
    cs = an.get("probable_causes") if isinstance(an, dict) else None
    codes = [_str(i.get("code")) for i in cs or () if isinstance(i, dict)]
    code = next((c for c in codes if c), None)
    phase, st = phase_for_runtime_cause(code), _state_str(sel)
    fb = "blocked" if st in _FAIL_STATES else _ST_PH.get(st, "starting")
    e = _base_prog(fb if phase is None else phase, attempt, elapsed_seconds)
    return e | _nz(20, _sa(sel, "state") or None, _dp(sel.get(_DL)), code)


def build_resource_remediation(
    client,
    *,
    target_cluster,
    available_vram_bytes,
    required_vram_floor_bytes,
    reason_codes,
    replan_command=None,
):
    """Describe read-only resource actions without mutating running models."""
    if not (matched := sorted(reason_codes.intersection(VRAM_PRESSURE_CODES))):
        return {}
    if (cid := _ri(target_cluster, "id")) is None:
        return {**_UNAVAIL_R, "reason": "target_cluster_identity_unavailable"}
    cl_id = {"id": cid, "name": _pub(target_cluster.get("name"))}
    ad, cands = adapt_client(client), []
    try:
        for m in _li(ad, "models", "models"):
            reps, mid = _ri(m, "replicas") or 0, _ri(m, "id")
            if _ri(m, "cluster_id") != cid or reps <= 0 or mid is None:
                continue
            insts = _li(ad, "model_instances", "model instances", model_id=mid)
            act = [i for i in insts if _state_str(i) in ACTIVE_INSTANCE_STATES]
            if not act:
                continue
            cls_ = [_vu.jsonable(_gf(i, "computed_resource_claim")) for i in act]
            vs = [c.get("vram") for c in cls_ if isinstance(c, dict)]
            rv = [v for vm in vs if isinstance(vm, dict) for v in vm.values()]
            cm = [n for v in rv if (n := _int(v, coerce=True)) is not None and n >= 0]
            sts = sorted({s for i in act if (s := _sa(i, "state"))})
            nm, rr = _pub(_gf(m, "name")), _ri(m, "ready_replicas")
            sc, rc = _cmd(mid, "stop"), f"{_cmd(mid, 'scale')} --replicas {reps}"
            cands.append(_p(2, mid, nm, reps, rr, sts, sum(cm) if cm else None, sc, rc))
    except _AE as exc:
        det = {"code": exc.code, "message": exc.message, "details": exc.details}
        d = _UNAVAIL_R | {"reason": "running_model_inventory_unavailable"}
        return d | {"details": det, "target_cluster": cl_id}
    cands.sort(key=lambda c: c["model_id"])
    cmds = [f"gpustackctl models list --state ready --cluster-id {cid}"]
    cmds.extend(c["stop_command"] for c in cands)
    if rc := replan_command:
        cmds.append(rc)
    av, fl = available_vram_bytes, required_vram_floor_bytes
    return _REM_BASE | _p(1, matched, cl_id, av, fl, cands, rc, cmds)


def build_replan_command(requested):
    """Reconstruct a deploy plan command for a fresh resource evaluation."""
    if (src := _str(requested.get("source"), coerce=True)) is None:
        return None
    if src == "catalog":
        ms_n = requested.get("model_set_name")
        msid, msname = _ri(requested, "model_set_id"), _str(ms_n, coerce=True)
        if msid is None or msname is None:
            return None
        parts = [*_R_CAT, str(msid), "--model-set-name", msname]
        if (idx := _ri(requested, "catalog_spec_index")) is not None and idx >= 0:
            parts.extend(("--catalog-spec-index", str(idx)))
    else:
        if (model := _str(requested.get("model"), coerce=True)) is None:
            return None
        parts = ["gpustackctl", "deploy", "plan", "--source", src, "--model", model]
    for opt, field in _R_OPTS:
        val = requested.get(field)
        if val is not None and not (field in {"cluster", "backend"} and val == ""):
            parts.extend((opt, str(val)))
    return " ".join(shlex.quote(p) for p in parts)
