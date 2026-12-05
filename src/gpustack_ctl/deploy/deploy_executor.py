"""Execution helpers for `gpustackctl deploy apply`."""

import shlex
from datetime import UTC, datetime

from ..clients.gpustack_adapter import adapt_client
from ..core import errors, read_deadline, redaction, value_utils
from ..core.control_input import build_dry_run_preview
from ..models.model_observation import normalize_model
from ..resources.write_workflow import write_outcome
from ..runtime.operation_records import MAX_RECORD_BYTES, read_record_bytes
from . import deployment_readiness as _dr
from .creation_verification import verify_created_model
from .deployment_change import apply_model_change_plan, validate_change_plan
from .deployment_identity import same_org_scope
from .deployment_readiness import wait_for_deployment_readiness
from .planner import contracts as _pc
from .planner.deploy import DEPLOYMENT_PLAN_VERSION, recheck_deployment

_e, _rd, _red, _vu = errors, read_deadline, redaction, value_utils

_gf, _int, _str = _vu.get_field, _vu.int_or_none, _vu.string_or_none
_pub, _pt = _vu.derive_public_server_base, _red.public_text_or_none
_nm = _dr.normalize_model_info
_AE, _PI, _PE = _e.ArgumentError, _e.PlanInvalidError, _e.PlanExpiredError
_UA, _VE = _e.UserActionRequiredError, _e.ValidationError
_CLS = {"AE": _AE, "PI": _PI, "PE": _PE, "UA": _UA, "VE": _VE}
_M_RAW = "oi:AE::deploy apply accepts exactly one plan input.;;ns:AE::No JSON payload was provided on stdin.;;re:AE::Unable to read the deployment plan file.;;tb:PI::Plan payload exceeds the operation record size limit.;;ni:AE::deploy apply requires --plan-file or --plan-json.;;cr:UA:confirmation_required:Deployment writes require --confirm (or --yes) for the exact reviewed plan.;;per:PI:plan_environment_required:Assessed plans require an explicit Server URL at planning and execution.;;upv:PI:unsupported_plan_version:Deployment plan version is unsupported; regenerate the plan with gpustackctl deploy plan.;;bs:PI:assessed_plan_invalid:Assessed plan fields must have their documented object types.;;ba:PI:assessed_plan_invalid:Plan blockers and default_changes must be arrays.;;nsu:PI:plan_environment_required:Assessed plans require their selected Server URL.;;np:VE::Plan is missing plan_id.;;nph:VE::Plan is missing plan_hash.;;hb:PE::Deployment plan content does not match its hash; the file may have been edited. Regenerate and review the plan.;;ib:PE::Deployment plan id does not match the plan hash; the file may have been edited. Regenerate and review the plan.;;du:PI::Deployment plan targets a different GPUStack URL.;;poc:PI:plan_organization_changed:Deployment organization selection changed; re-observe and create a new plan.;;bl:UA::Deployment plan is blocked and cannot be applied.;;ex:PE::Deployment plan has expired and must be regenerated.;;jb:PI::Plan payload must be bounded, unambiguous JSON with finite numbers.;;jo:PI::Plan payload must decode to a JSON object.;;srz:UA:scheduled_replicas_zero:Model was created and verified, but its active scaling schedule currently sets replicas to 0; cannot wait for serving readiness.;;wi:UA:wait_interrupted:Deployment readiness wait was interrupted; the deployment was not deleted.;;roi:UA:route_observation_interrupted:Route observation was interrupted; the created deployment was retained.;;not_sent:UA::Model creation was not submitted; no request reached the Server.;;failed:UA::GPUStack rejected model creation.;;succeeded:UA::Model creation was accepted, but its response could not be observed safely; do not resubmit.;;unknown:UA::Model creation outcome is unknown; inspect the existing deployment before any retry.;;of:UA::Model was created but its response could not be observed safely.||Model was created with route enablement requested, but no route target was returned immediately after creation."
_ES, _RT_MSG = _M_RAW.split("||")
_TBL = {k: (_CLS[c], r, m) for x in _ES.split(";;") for k, c, r, m in [x.split(":", 3)]}
_G = "completed_at timeout_seconds poll_interval_seconds model_ready route_ready route_lookup_observed;;environment requested cluster reviewed_spec evaluation;;resource model_name route_name cluster_id cluster_name plan_version plan_id plan_hash;;plan_id plan_hash request_outcome phase identity validated_at model route model_create_payload resource_validation verification backend_dependency wait progress;;create_response_confirmation configuration_verification route_observation;;plan confirmed expected_url expected_organization_id wait wait_timeout_seconds wait_interval_seconds progress_callback;;initial_model model_id expected_replicas default_route_name timeout_seconds interval_seconds progress_callback;;provided_plan_version supported_plan_version;;kind expected_hash provided_hash;;kind expected_plan_id provided_plan_id;;planned_url expected_url;;planned_organization_id requested_organization_id;;cluster_id validation_mode reservation;;phase operation request_outcome identity recovery_commands recovery_command;;partial_success created_resources incomplete_steps;;status ownership match_count model;;status ownership match_count models;;model request_outcome phase verification;;cause_code cause_message cause_details;;operation method path payload details;;source path reason;;model_id create_payload owner_principal_id;;plan_id plan_kind;;wait_interrupted route_observation_interrupted route_observation route_target_not_observed configuration_verification gpustack_control_plan_hash integrity_failure;;blockers default_changes;;create_response_confirmation route_observation;;model_id default_route_name"
_PS = [tuple(x.split()) for x in _G.split(";;")]
_WN_K, _PL_OBJ, _STEPS_ALL, _BA_K, _CR_ST = _PS[0], _PS[1], _PS[4], _PS[24], _PS[25]
_R_WI, _R_ROI, _R_OBS, _R_TNO, _CFV, _PH_K, _IF = _PS[23]
_C_SC = "write_observation_failed"
_LS_KW = {"resource_name": "models", "paginate": True}
_CODES = {"not_sent": "write_not_sent", "failed": "api_error", "succeeded": _C_SC}
_OBS_B = {"kind": "observe", "requires_confirmation": False}
_WI_D = {"requested": False, "completed": False, "attempts": 0, **dict.fromkeys(_WN_K)}


def _p(idx, *vs):
    return dict(zip(_PS[idx], vs, strict=True))


def _chk(bad, mk, **det):
    if not bad:
        return
    cls, rsn, msg = _TBL[mk]
    raise cls(msg, details={"reason": rsn, **det} if rsn else det)


def load_plan_payload(*, plan_file, plan_json, stdin_text):
    """Load a plan payload from JSON text, file, or piped stdin."""
    if plan_json:
        _chk(plan_file is not None, "oi")
        return parse_json_payload(plan_json, source="--plan-json")
    if plan_file:
        if plan_file == "-":
            _chk(not stdin_text.strip(), "ns")
            return parse_json_payload(stdin_text, source="stdin")
        try:
            content = read_record_bytes(plan_file, require_private=True)
        except OSError as exc:
            det = _p(20, "--plan-file", plan_file, str(exc))
            raise _AE(_TBL["re"][2], details=det) from exc
        except ValueError:
            raise _PI(_TBL["tb"][2], details={"source": plan_file}) from None
        return parse_json_payload(content, source=plan_file)
    _chk(True, "ni")


def preview_deployment_plan(
    raw_plan_payload, *, expected_url=None, expected_organization_id=None
):
    """Validate a reviewed plan locally and return a redacted dry-run preview."""
    p = _pc.extract_plan_document(raw_plan_payload)
    u, o = expected_url, expected_organization_id
    if p.get("plan_kind") in ("model_change", "restore"):
        c = validate_change_plan(p, expected_url=u, expected_organization_id=o)
        m, mid, pl = "PUT", c["target_identity"].get("model_id"), c["changes"]
        path, det = f"/v2/models/{mid}", _p(22, c["plan_id"], c.get("plan_kind"))
    else:
        _validate_deploy_plan(p, u, o, False)
        m, path, pl = "POST", "/v2/models", _pc.build_model_create_payload(p)
        det = _p(22, p.get("plan_id"), p.get("plan_kind", "deploy"))
    return build_dry_run_preview(**_p(19, "deploy apply", m, path, pl, det))


def apply_deployment_plan(
    client,
    *,
    raw_plan_payload,
    wait=False,
    wait_timeout_seconds=300.0,
    wait_interval_seconds=2.0,
    progress_callback=None,
    expected_url=None,
    expected_organization_id=None,
    confirmed=False,
):
    """Validate a plan, recheck Server assessment, and execute model creation."""
    t, iv, cb = wait_timeout_seconds, wait_interval_seconds, progress_callback
    _dr.validate_wait_options(wait_timeout_seconds=t, wait_interval_seconds=iv)
    if wait:
        _rd.validate_read_deadline_runtime()
    p = _pc.extract_plan_document(raw_plan_payload)
    u, o = expected_url, expected_organization_id
    if p.get("plan_kind") in ("model_change", "restore"):
        kw = _p(5, p, confirmed, u, o, wait, t, iv, cb)
        return apply_model_change_plan(client, **kw)
    _validate_deploy_plan(p, u, o, True)
    _chk(not confirmed, "cr")
    _chk(not u or not isinstance(p.get("environment", {}).get("url"), str), "per")
    sev = recheck_deployment(client, p)
    try:
        res, warns = _execute_reviewed(client, p, wait, t, iv, cb, u, o)
    except _e.CLIError as err:
        err.data = {**err.data, "server_evaluation": sev, "evaluation_requests": 1}
        raise
    res["server_evaluation"], res["evaluation_requests"] = sev, 1
    return res, warns


def _validate_deploy_plan(p, exp_url, exp_org, strict_org):
    pv, v = p.get("plan_version"), DEPLOYMENT_PLAN_VERSION
    _chk(type(pv) is not int or pv != v, "upv", **_p(7, pv, v))
    if bad := [f for f in _PL_OBJ if not isinstance(p.get(f), dict)]:
        _chk(True, "bs", fields=bad)
    _chk(any(not isinstance(p.get(k), list) for k in _BA_K), "ba")
    eu = p["environment"].get("url")
    _chk(not isinstance(eu, str) or not eu.strip(), "nsu")
    _chk(not isinstance(pid := p.get("plan_id"), str) or not pid, "np")
    _chk(not isinstance(ph := p.get("plan_hash"), str) or not ph, "nph")
    eh = _pc.compute_plan_hash(p)
    _chk(eh != ph, "hb", **_p(8, _IF, eh, ph))
    _chk(pid != (eid := f"plan-{ph[:12]}"), "ib", **_p(9, _IF, eid, pid))
    if exp_url:
        env_p = p.get("environment") or _gf(p.get("requested"), "environment")
        bad_u = bool(pu := _gf(env_p, "url")) and _pub(str(pu)) != _pub(exp_url)
        _chk(bad_u, "du", **_p(10, pu, exp_url))
    if strict_org or exp_org is not None:
        po = (p.get("environment") or {}).get("organization_id")
        if not same_org_scope(po, exp_org):
            sp, sr = (None if x is None else str(x) for x in (po, exp_org))
            _chk(True, "poc", **_p(11, sp, sr))
    _chk_expiry(p)
    bdet = {"blockers": (bl := p.get("blockers")), "replan_required": True}
    _chk(p.get("status") == "blocked" or bool(bl), "bl", **bdet)


def _chk_expiry(p):
    exp = p.get("expires_at")
    exp_dt = _pc.parse_plan_timestamp(exp, field="expires_at")
    _chk(datetime.now(UTC) >= exp_dt, "ex", expires_at=exp)


def _execute_reviewed(client, p, wait, t, iv, cb, u, o):
    nm_, cl = p["reviewed_spec"]["name"], p["cluster"]
    env = raw_e if isinstance(raw_e := p.get("environment"), dict) else {}
    pn, cn = (_pt(v, coerce=False, allow_enum=False) for v in (nm_, _gf(cl, "name")))
    pv, pid, ph_v = p.get("plan_version"), p.get("plan_id"), p.get("plan_hash")
    id_ = _p(2, "models", pn, pn, _gf(cl, "id"), cn, pv, pid, ph_v)
    if (ru := env.get("url")) is not None or u:
        id_["url"] = id_["server_url"] = _pub(str(u if ru is None else ru))
    ro = env.get("organization_id", o)
    id_["requested_organization_id"] = str(ro) if ro is not None else None
    id_["tenant_context"] = {"status": "unknown"}
    pl = _pc.build_model_create_payload(p)
    _chk_expiry(p)
    ad = adapt_client(client)
    try:
        cr = ad.create_item("models", pl, resource_name="model")
    except BaseException as exc:
        _raise_create_fail(client, exc, p, id_, nm_)
    try:
        mid = _dr.required_int(cr, "id", "model")
    except _e.CLIError as exc:
        _raise_create_fail(client, exc, p, id_, nm_, cr)
    opid = _int(p["cluster"].get("owner_principal_id"))
    try:
        ver = verify_created_model(client, **_p(21, mid, pl, opid))
    except _e.CLIError as err:
        _annotate_failure(err, id_, mid, nm_, _CFV, _STEPS_ALL[1:])
        raise
    ph, stp = ("wait", ["readiness_wait"]) if wait else (_R_OBS, [_R_OBS])
    try:
        if wait:
            sc = pl.get("scaling_schedule")
            sc_on = isinstance(sc, dict) and sc.get("enabled") is True
            if p["reviewed_spec"].get("roles") or sc_on:
                cr = ad.get_item_json("models", mid, resource_name="model")
            exp_r = p["reviewed_spec"]["replicas"]
            if sc_on:
                if (obs_r := _int(_gf(cr, "replicas"), coerce=True)) is not None:
                    exp_r = obs_r
                if exp_r == 0:
                    m, cs = _nm(cr, fallback_name=nm_), _obs_cmds(mid)
                    _chk(True, "srz", model=m, route_name=nm_, suggested_commands=cs)
            kw = _p(6, cr, mid, exp_r, nm_, t, iv, cb)
            r = wait_for_deployment_readiness(client, **kw)
            obs, rt, ws, wi, pg = r.model, r.route, r.warnings, r.wait, r.progress
        else:
            rt, warn, got = _dr.lookup_route_info(ad, **_p(26, mid, nm_))
            ws = [warn] if isinstance(warn, dict) else []
            if got and rt["target_count"] == 0:
                ws.append(_vu.render_issue(_R_TNO, _RT_MSG))
            obs, wi, pg = cr, _dr.build_wait_info(**_WI_D), []
    except (KeyboardInterrupt, _e.CLIError) as exc:
        if isinstance(exc, _e.CLIError):
            _annotate_failure(exc, id_, mid, nm_, ph, stp, ver)
            raise
        mk, d = ("wi", {"reason": _R_WI}) if wait else ("roi", {"reason": _R_ROI})
        if wait:
            m, cs = _nm(cr, fallback_name=nm_), _obs_cmds(mid)
            d |= {"model": m, "route_name": nm_, "suggested_commands": cs}
        err = _UA(_TBL[mk][2], details=d)
        _annotate_failure(err, id_, mid, nm_, ph, stp, ver)
        raise err from exc
    dph = "complete" if not wait or wi.get("completed") else "waiting"
    ro = {**id_, "model_id": mid, "route_id": rt.get("route_id")}
    rv = _p(12, p["cluster"]["id"], "server_assessment", False)
    ts, mn = _dr.isoformat(datetime.now(UTC)), _nm(obs, fallback_name=nm_)
    a1 = (p["plan_id"], p["plan_hash"], "succeeded", dph, ro, ts, mn)
    return _p(3, *a1, rt, pl, rv, ver, p["backend_dependency"], wi, pg), ws


def parse_json_payload(content, *, source):
    """Decode bounded, duplicate-free JSON into a mapping object."""
    try:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        if len(raw) > MAX_RECORD_BYTES:
            raise ValueError("plan too large")
        payload = _vu.strict_json_loads(raw)
    except (ValueError, UnicodeError, RecursionError):
        raise _PI(_TBL["jb"][2], details={"source": source}) from None
    _chk(not isinstance(payload, dict), "jo", source=source)
    return payload


def _obs_cmds(mid=None, name=None, pfx=""):
    qn = f"--name {shlex.quote(name)}" if name else "--id <model_id>"
    sel = f"--id {mid}" if mid is not None else qn
    cs = (f"gpustackctl models status {sel}", f"gpustackctl models logs {sel}")
    return [f"{pfx} {c}" if pfx else c for c in cs]


def _outcome_details(id_, out, phase, mid=None, rec=None, cause=None):
    u, o = id_.get("url"), id_.get("requested_organization_id")
    ep = [f"GPUSTACK_URL={shlex.quote(u)}"] if isinstance(u, str) and u else []
    if o is not None:
        ep.append(f"GPUSTACK_ORGANIZATION_ID={shlex.quote(str(o))}")
    cmds = _obs_cmds(mid, id_.get("model_name"), " ".join(ep))
    det = {**id_, **_p(13, phase, "deploy_apply", out, dict(id_), cmds, cmds[0])}
    det |= {"model_id": mid} if mid is not None else {}
    det |= {"reconciliation": rec} if rec is not None else {}
    if isinstance(cause, _e.CLIError):
        det |= _p(18, cause.code, cause.message, cd := dict(cause.details))
        if (sc := cd.get("status_code")) is not None:
            det["status_code"] = sc
    elif cause is not None:
        det |= {"exception_type": type(cause).__name__, "reason": str(cause)}
    return det


def _reconcile(client, name, phash):
    try:
        pm = {"search": name}
        items = adapt_client(client).list_items("models", params=pm, **_LS_KW)
    except BaseException as exc:
        ic = isinstance(exc, _e.CLIError)
        ec, em = (exc.code, exc.message) if ic else ("unexpected_error", str(exc))
        err = {"code": ec, "message": em, "details": dict(exc.details) if ic else {}}
        return {"status": "unknown", "reason": "reconciliation_failed", "error": err}
    if not (ms := [i for i in items if _str(_gf(i, "name")) == name]):
        return {"status": "not_found", "match_count": 0}
    ow = [i for i in ms if phash and _str(_gf(_gf(i, "meta", {}), _PH_K)) == phash]
    if len(ow) == 1:
        return _p(15, "found", "plan_hash", len(ms), _nm(ow[0], fallback_name=name))
    st = "ambiguous" if len(ms) > 1 else "found"
    ms_n = [_nm(i, fallback_name=name) for i in ms]
    return _p(16, st, "name_only", len(ms), ms_n)


def _mark_partial(det, model_obj, steps, ok=True):
    act = {**_OBS_B, "commands": det["recovery_commands"]}
    cr = {"model": model_obj} if model_obj else {}
    det |= _p(14, ok, cr, list(steps)) | {"next_actions": [act]}


def _raise_create_fail(client, error, p, id_, name, created=None):
    out = "succeeded" if (obs_f := created is not None) else write_outcome(error)
    ph = "create_observation" if obs_f else "create_model"
    nr = obs_f or out in {"unknown", "succeeded"}
    rec = _reconcile(client, name, _str(p.get("plan_hash"))) if nr else None
    rm = normalize_model(created) if obs_f else (rec or {}).get("model")
    rid = _int(_gf(created if obs_f else rm, "id"), coerce=True)
    det = _outcome_details(id_, out, ph, rid, rec, error)
    if not obs_f and rid is not None:
        det["identity"]["model_id"] = rid
    if nr:
        steps = _STEPS_ALL if out == "succeeded" else _CR_ST
        found = isinstance(rec, dict) and rec.get("status") in {"found", "ambiguous"}
        _mark_partial(det, rm, steps, ok=obs_f or out == "succeeded" or found)
    mk = "of" if obs_f else (out if out in _TBL else "unknown")
    code = _C_SC if obs_f else _CODES.get(out, "write_outcome_unknown")
    raise _e.APIError(_TBL[mk][2], code=code, details=det) from error


def _annotate_failure(err, id_, mid, name, phase, steps, ver=None):
    det, out = dict(err.details), _outcome_details(id_, "succeeded", phase, mid)
    if isinstance(prev := det.get("identity"), dict):
        out["identity"] = {**prev, **out["identity"]}
    det |= out
    sn = _pt(name, coerce=False, allow_enum=False)
    _mark_partial(det, {"id": mid, "name": sn}, steps)
    if ver is not None:
        err.data |= _p(17, {"id": mid, "name": sn}, "succeeded", phase, ver)
    err.details = det
