"""Correlate a restore plan, its receipt, and fresh deployment observations."""

from __future__ import annotations

import math
from collections.abc import Mapping
from time import monotonic

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import CLIError, UserActionRequiredError, ValidationError
from ..core.read_deadline import ReadDeadlineExpired, bounded_read
from ..core.redaction import scrub_public_text
from ..core.value_utils import derive_inference_api_base, derive_public_server_base
from ..deploy import deployment_identity as _di
from ..deploy.deployment_change import assess_change_effect, validate_change_plan
from ..runtime.runtime_evidence import same_runtime_observation
from . import configuration_identity as _ci

_REQ_ID_F = _ci._w("server_url organization_id model_id route_id cluster_id target_ids")
_OPT_S = "target_bindings model_created_at owner_principal_id route_owner_principal_id"
_OPT_ID_F = _ci._w(_OPT_S)
_M_BLK = "Restoration evidence is incomplete or does not match the reviewed deployment."
_M_SMK = "Smoke verification requires a finite timeout in (0, 86400] and 1-4096 output tokens."
_M_KEY = "Restoration verification requires a restricted inference key."


def _blk(rsn, st="mismatched", fields=()):
    d = {"reason": rsn, "status": st, "fields": sorted(fields)}
    raise UserActionRequiredError(_M_BLK, details=d)


def _req_id(exp, obs):
    if not isinstance(obs, Mapping) or not obs.keys() >= _REQ_ID_F:
        _blk("restore_identity_unverified", "unknown")
    if miss := {f for f in _OPT_ID_F if exp.get(f) is not None and obs.get(f) is None}:
        _blk("restore_identity_unverified", "unknown", miss)
    if mm := _di.identity_mismatches(exp, obs):
        _blk("restore_identity_mismatch", fields=mm)


def _req_cfg(exp, obs, sync=False):
    c = _ci.compare_configuration_revisions(exp, obs, allow_runtime_meta_sync=sync)
    if c["status"] != "matched":
        _blk("restore_configuration_" + c["status"], c["status"], c["fields"])


def _observe(ad, plan, conn, *, read_timeout_s: float = 15.0):
    ident, after = plan["target_identity"], plan["configuration_after_revision"]

    def read():
        kw = {"server_url": conn["server_url"], "require_unique_target": True}
        kw["organization_id"] = conn.get("requested_organization_id")
        mid, rid = ident["model_id"], ident["route_id"]
        m, cur = _di.observe_deployment_identity(ad, model_id=mid, route_id=rid, **kw)
        _req_id(ident, cur)
        rsn = "restore_route_attribution_unknown"
        _di.require_route_attribution(ad, ident, reason=rsn)
        ev = after.get("schema_evidence")
        sch = _ci.read_configuration_schema(ad, force=True) if ev else None
        rev = _ci.configuration_revision(m, schema=sch)
        _req_cfg(after, rev, True)
        return m, cur, rev

    try:
        return bounded_read(read_timeout_s, read)
    except ReadDeadlineExpired:
        _blk("restore_observation_timeout", "unknown")


def verify_restoration(
    client, *, plan, applied_result, management_base_url, inference_api_key, **kw
):
    """Require correlated receipt, complete configuration, readiness, and smoke."""
    from ..deploy import deployment_readiness as _dr
    from ..inference import inference_smoke as _is
    from ..runtime import instance_rollout as _ir

    g = kw.get
    to, iv = g("wait_timeout_seconds", 300.0), g("wait_interval_seconds", 2.0)
    sto, smt = g("smoke_timeout_seconds", 30.0), g("smoke_max_tokens", 32)
    rfile, amc = g("rollout_file"), g("allow_model_change", False)
    cb = g("progress_callback")
    kw_p = {"expected_url": management_base_url, "allow_expired": True}
    chk = validate_change_plan(plan, **kw_p)
    if not (chk.get("plan_kind") == "restore" or amc):
        raise ValidationError("Restoration verification requires a restore plan.")
    _dr.validate_wait_options(wait_timeout_seconds=to, wait_interval_seconds=iv)
    ok_t = math.isfinite(sto) and 0 < sto <= 86400
    if not (ok_t and type(smt) is int and 0 < smt <= 4096):
        raise ValidationError(_M_SMK)
    if not inference_api_key.strip():
        raise ValidationError(_M_KEY)
    ar = applied_result
    if not isinstance(ar, Mapping) or ar.get("request_outcome") != "succeeded":
        _blk("restore_apply_not_succeeded", "unknown")
    for f in ("plan_id", "plan_hash"):
        if not ar.get(f):
            _blk("restore_receipt_incomplete", "unknown", [f])
        if ar[f] != chk[f]:
            _blk("restore_receipt_mismatch", fields=[f])
    ident, exp = chk["target_identity"], chk.get("configuration_after_revision")
    _req_id(ident, ar.get("identity"))
    ok_e = isinstance(exp, Mapping)
    if not ok_e or exp.get("configuration") != chk.get("configuration_after"):
        _blk("restore_plan_evidence_incomplete", "unknown")
    _req_cfg(exp, exp)
    rv = ar.get("verification")
    rvc = rv.get("configuration") if isinstance(rv, Mapping) else None
    if rvc not in {"matched", "unchanged"}:
        _blk("restore_receipt_incomplete", "unknown")
    _req_cfg(exp, rv.get("configuration_revision"))
    exp_ph = "no_changes" if chk["status"] == "no_changes" else "written"
    if ar.get("phase") != exp_ph:
        _blk("restore_receipt_mismatch", fields=["phase"])
    durl, isrv = derive_public_server_base(management_base_url), ident.get("server_url")
    if not isrv or derive_public_server_base(isrv) != durl:
        _blk("restore_environment_mismatch", fields=["server_url"])
    ad = adapt_client(client)
    conn = ad.connection_identity()
    if conn["server_url"] != durl:
        _blk("restore_environment_mismatch", fields=["server_url"])
    rorg = conn.get("requested_organization_id")
    porg = _di.identity_org_scope(ident, environment=chk.get("environment"))
    if rorg is not None and (porg is None or not _di.same_org_scope(rorg, porg)):
        _blk("restore_environment_mismatch", fields=["organization_id"])
    ok_k_n = "restore_success" if chk["plan_kind"] == "restore" else "runtime_success"
    rep = {ok_k_n: False, "plan_id": chk["plan_id"], "plan_hash": chk["plan_hash"]}
    rep["snapshot_id"], rep["identity"] = chk.get("source_snapshot_id"), ident
    rep["apply"], rep["remote_write"] = dict(ar), False
    rep["inference_request_count"], rep["verification_phase"] = 0, "observation"
    rep["remote_consumption_unknown"] = rep["historical_benchmark_reused"] = False
    warnings = []
    obs_to = min(30.0, max(5.0, to))
    try:
        started_t = monotonic()

        def _vprog(ph, msg):
            if cb is not None:
                el = round(max(0.0, monotonic() - started_t), 3)
                cb(
                    {
                        "phase": ph,
                        "elapsed_seconds": el,
                        "identity": ident,
                        "message": msg,
                    }
                )

        m, cid, rev = _observe(ad, chk, conn, read_timeout_s=obs_to)
        rep["identity"], rep["verification_phase"] = cid, "credential"
        rep["configuration"] = {"status": "matched", "revision": rev}
        if not (rname := cid.get("effective_name") or cid.get("route_name")):
            _blk("restore_route_name_unknown", "unknown")
        ad.validate_restricted_inference_key(inference_api_key)
        rt_kw = {"path": rfile, "plan": chk, "applied_result": ar}
        ce_chk = assess_change_effect(
            chk.get("configuration_before"), chk.get("configuration_after")
        )
        if not rfile and ce_chk["instance_replacement_required"]:
            rep["verification_phase"] = "runtime_before"
            _vprog("runtime_before", "Observing pre-smoke runtime evidence.")
            _ir.verify_runtime_configuration(client, **rt_kw)
        rep["verification_phase"] = "readiness"
        dn, rid = cid.get("route_name") or rname, ident["route_id"]
        wkw = {"initial_model": m, "default_route_name": dn, "expected_route_id": rid}
        wkw |= {"progress_callback": cb, "timeout_seconds": to, "interval_seconds": iv}
        rdn, warnings = _dr.wait_for_existing_model_readiness(client, **wkw)
        rep["readiness"] = rdn
        ok_w = rdn.get("wait", {}).get("completed") is True
        ok_m = rdn.get("model", {}).get("id") == ident["model_id"]
        if not (ok_w and ok_m) or rdn.get("route", {}).get("route_id") != rid:
            _blk("restore_readiness_unverified", "unknown")
        _observe(ad, chk, conn, read_timeout_s=obs_to)
        rep["verification_phase"] = "runtime_before"
        _vprog("runtime_before", "Observing pre-smoke runtime evidence.")
        rt = _ir.verify_runtime_configuration(client, **rt_kw)
        rep["runtime_configuration"] = rt
        rep["verification_phase"] = "smoke"
        _vprog("smoke", "Running verification inference smoke.")
        skw = {"management_base_url": management_base_url, "route_name": rname}
        skw |= {"api_key": inference_api_key, "expected_route_id": rid}
        skw |= {"timeout_seconds": sto, "max_tokens": smt, "allow_reasoning_only": True}
        smk, smk_w = _is.run_inference_smoke(client, **skw)
        cnt = smk.get("request_count")
        rep["smoke"], rep["inference_request_count"] = smk, cnt
        dflt = cnt is None
        rep["remote_consumption_unknown"] = smk.get("remote_consumption_unknown", dflt)
        warnings.extend(smk_w)
        ep = _is.SMOKE_ENDPOINT_PATHS.get(smk.get("protocol") or "chat_completions")
        raw_rt = smk.get("route")
        s_rt = raw_rt if isinstance(raw_rt, Mapping) else {}
        ok_r = s_rt.get("route_id") == rid and s_rt.get("identity_verified") is True
        ok_s = smk.get("smoke_success") is True and cnt == 1 and ok_r and ep is not None
        bad_ep = smk.get("endpoint") != f"{derive_inference_api_base(durl)}{ep}"
        eff_m, ceff = s_rt.get("effective_model_name"), cid.get("effective_name")
        ok_m = isinstance(eff_m, str) and bool(eff_m) and smk.get("model") == eff_m
        exp_n = scrub_public_text(ceff if ceff else cid["route_name"])
        obs_n = eff_m if ceff else s_rt.get("route_name")
        if not ok_s or bad_ep or not ok_m or obs_n != exp_n:
            _blk("restore_smoke_unverified", "unknown")
        rep["verification_phase"] = "final_observation"
        _, fid, rev = _observe(ad, chk, conn, read_timeout_s=obs_to)
        rep["verification_phase"] = "runtime_after"
        _vprog("runtime_after", "Verifying post-smoke runtime evidence.")
        frt = _ir.verify_runtime_configuration(client, **rt_kw)
        rep["final_runtime_configuration"] = frt
        if not same_runtime_observation(rt, frt):
            _blk("runtime_evidence_changed_during_smoke", "unknown")
    except (CLIError, KeyboardInterrupt) as exc:
        if isinstance(exc, KeyboardInterrupt):
            pfx = "runtime" if amc else "restore"
            d = {"reason": f"{pfx}_verification_interrupted"}
            m_int = "Verification interrupted; completed evidence is retained."
            exc = UserActionRequiredError(m_int, details=d)
            if rep["verification_phase"] == "smoke":
                exc.details.update(request_count=None, remote_consumption_unknown=True)
        if rep["verification_phase"] == "smoke" and "smoke" not in rep:
            c = exc.details.get("request_count", 0)
            rep["inference_request_count"] = c
            ed = {"code": exc.code, "details": dict(exc.details)}
            rep["smoke"] = {"smoke_success": False, "request_count": c, "error": ed}
            rcu = exc.details.get("remote_consumption_unknown", bool(c))
            rep["remote_consumption_unknown"] = rcu
        exc.data, exc.warnings = rep, [*warnings, *exc.warnings]
        exc.details.setdefault("remote_write", False)
        raise exc
    ce = assess_change_effect(chk["configuration_before"], chk["configuration_after"])
    rep[ok_k_n], rep["verification_phase"] = True, "completed"
    rep["runtime_configuration"], rep["change_effect"] = frt, ce
    rep["instance_replacement"], rep["identity"] = frt["instance_replacement"], fid
    rep["configuration"] = {"status": "matched", "revision": rev}
    return rep, warnings
