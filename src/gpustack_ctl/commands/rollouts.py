"""Rollout journal and runtime verification subcommands."""

from __future__ import annotations

import shlex
import time
from argparse import ArgumentParser, Namespace
from math import isfinite
from pathlib import Path
from typing import Any

from . import _helpers as _h

_RG = "WaitProgress execute_rollout load_plan_and_receipt load_rollout_record verify_restoration"
for _gn in _RG.split():
    globals().setdefault(_gn, None)

_TREE = "+ runtime ;; Observe runtime evidence or verify it with authorized inference. ;; ;; req=N ;; sub=runtime_action:1 || ++ observe ;; Read current runtime evidence for a snapshot or model selector; sends no inference or mutation. ;; handle_observe_runtime || @msel 0 || --snapshot-file -f ;; ;; Private 0600 configuration snapshot JSON file. || --timeout --read-timeout ;; dest=timeout t=float def=30.0 || @out --result-file ;; --output-file ;; result_file ;; Privately save this fresh instance-bound observation, including failures; existing files are never overwritten. || ++ verify ;; Verify effective runtime settings using effect-scoped generation evidence and one restricted smoke request. ;; handle_verify || @evid || @out --result-file ;; --output-file ;; result_file ;; Reserve a private JSON verification receipt; preserve failures too. || --rollout-file ;; ;; Completed replacement evidence; optional only for no-op, proven provenance-only, or non-role replicas 0 -> N cold-start effects. || --wait-timeout --timeout ;; dest=wait_timeout t=float def=300.0 || --wait-interval ;; t=float def=2.0 || --smoke-timeout ;; t=float def=30.0 || --smoke-max-tokens ;; t=int def=32 || @mx || --api-key-file || --api-key-stdin ;; act=bool || @mx0 || @prog\n+ rollout ;; Plan, apply or observe a fixed-instance replacement journal. ;; ;; req=N ;; sub=rollout_action:1 || ++ plan ;; Review and save the fixed old instance set; performs no deletion. ;; handle_plan || @evid || @out --save-to ;; --output-file ;; save_to ;; Private rollout journal path; omitted writes a timestamped file under the state directory. || --plan-ttl ;; t=int def=1800 || --purpose ;; ch=update,recovery def=update ;; Recovery requires a restore receipt and baseline; it does not require healthy old instances. || --snapshot-file ;; dest=snapshot ;; Complete private source baseline file for --purpose recovery. || ++ status ;; Read the existing rollout journal and current state; no inference or deletion. ;; handle_status || --rollout-file -f ;; req=1 ;; Private 0600 rollout journal JSON file. || ++ apply ;; Replace only reviewed old instances; may interrupt service. Resume using the same file. ;; handle_apply ;; req=_apply_req || --rollout-file -f ;; req=1 ;; Private 0600 rollout journal JSON file. || --confirm --yes ;; dest=confirm act=bool ;; Confirm replacing the reviewed old instances (--yes is accepted as an alias). || @dry || --allow-downtime ;; act=bool || --observation-only ;; act=bool ;; Continue the journal only if no deletion remains pending; never send inference or a new deletion. || --wait-timeout --timeout ;; dest=wait_timeout t=float def=600.0 || --wait-interval ;; t=float def=2.0 || --smoke-timeout ;; t=float def=30.0 ;; Maximum preflight inference time in seconds, also limited by --wait-timeout. || @mx || --api-key-file || --api-key-stdin ;; act=bool || @mx0 || @prog || @out --result-file ;; --output-file ;; result_file ;; Reserve a private JSON rollout receipt; preserve failures too."


def _apply_req(a: Namespace) -> bool:
    return not getattr(a, "dry_run", False)


def _key(a: Namespace, ctx: Any = None) -> str:
    fn = _h.imp("inference.inference_smoke").load_inference_key
    st = getattr(ctx, "settings", None)
    pkf = getattr(st, "gpustack_inference_api_key_file", None)
    return fn(use_stdin=a.api_key_stdin, key_file=a.api_key_file, profile_key_file=pkf)[
        0
    ]


def _sym(name: str, mod: str) -> Any:
    return _h.resolve_symbol(globals()[name], f"..{mod}", name)


def register(children: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    _h.reg_tree(children, _TREE, globals(), parents=parents)


def handle_observe_runtime(a: Namespace, ctx: Any) -> dict[str, Any]:
    if not isfinite(a.timeout) or not 0.01 <= a.timeout <= 86400:
        m = "Runtime observation timeout must be finite and between 0.01 and 86400 seconds."
        _h.fail("V", m)
    has_snap = a.snapshot_file is not None
    has_sel = (
        getattr(a, "model_id", None) is not None
        or bool(getattr(a, "name", None))
        or bool(getattr(a, "route", None))
    )
    if has_snap and has_sel:
        _h.fail("A", "Choose either --snapshot-file or a model selector, not both.")
    if not has_snap and not has_sel:
        _h.fail(
            "A",
            "Specify --snapshot-file or a model selector (--id, --name, or --route).",
        )
    rec = _h.imp("runtime.operation_records")
    snap = None
    if has_snap:
        snap = rec.load_verification_record(a.snapshot_file, require_private=True)
        _h.imp("models.configuration_snapshot").validate_snapshot(snap)

    def _run() -> dict[str, Any]:
        re = _h.imp("runtime.runtime_evidence")
        dl = time.monotonic() + a.timeout
        client = _h.client_of(ctx)
        if snap is not None:
            rev, ident = snap["configuration_revision"], snap["identity"]
        else:
            er = _h.imp("core.errors")
            mo = _h.imp("models.model_observation")
            ci = _h.imp("models.configuration_identity")
            di = _h.imp("deploy.deployment_identity")
            vu = _h.imp("core.value_utils")

            def _prepare() -> tuple[dict[str, Any], dict[str, Any]]:
                ad = _h.imp("clients.gpustack_adapter").adapt_client(client)
                sel = mo.ModelSelector(**_h.pick(a, "model_id name route"))
                model, _ = mo.resolve_model_selector(client, sel)
                mid = mo.required_int(model, "id", "model")
                url = _h.url_of(ctx)
                oid = _h.org_kw(ctx).get("organization_id")
                rid = None
                if sel.route:
                    resolved_rt = mo.resolve_route_identity(client, sel.route)[0]
                    rid = resolved_rt.get("id")
                try:
                    m_cur, ident_ = di.observe_deployment_identity(
                        ad,
                        model_id=mid,
                        server_url=url,
                        organization_id=oid,
                        route_id=rid,
                        require_unique_target=False,
                    )
                except er.UserActionRequiredError:
                    m_cur = model
                    ident_ = {
                        "server_url": vu.derive_public_server_base(url),
                        "requested_organization_id": oid,
                        "model_id": mid,
                        "model_name": model.get("name"),
                        "cluster_id": model.get("cluster_id"),
                        "route_id": None,
                        "route_name": None,
                    }
                sch = ci.read_configuration_schema(ad)
                return ci.configuration_revision(m_cur, schema=sch), ident_

            rev, ident = re.observe_within_budget(dl, _prepare)
        kw = {
            "identity": ident,
            "revision": rev,
            "deadline": dl,
            "allow_unverified": True,
        }
        ev = re.observe_current_runtime(client, **kw)
        d = {"runtime_configuration": ev, "identity": ident, "remote_write": False}
        d["configuration_revision"], d["inference_request_count"] = rev, 0
        st = ev.get("status")
        if st == "generation_verified":
            m = (
                "Current runtime observed (generation_verified); startup-log parameter "
                "checks are unavailable for this backend, and no inference or deployment "
                "mutation performed."
            )
        elif st != "matched":
            m = "Current runtime observed (unverified); no inference or deployment mutation performed."
        else:
            m = "Current runtime observed; no inference or deployment mutation performed."
        return _h.ok(m, d)

    return _h.with_res(getattr(a, "result_file", None), _run)


def handle_plan(a: Namespace, ctx: Any) -> dict[str, Any]:
    lp = _sym("load_plan_and_receipt", "runtime.operation_records")
    rf = a.receipt_file
    plan, rcpt = lp(a.plan_file, a.apply_result_file, linked_receipt_file=rf)
    saved, sp = _h.state_path(a.save_to, "plans", "rollout-plan"), a.snapshot
    need = a.purpose == "recovery" and sp is None and isinstance(plan, dict)
    rest = plan.get("restore") if need else None
    if isinstance(rest, dict) and isinstance(rec := rest.get("snapshot_file"), str):
        sp = rec if Path(rec).is_absolute() else sp
    kw = {"plan": plan, "applied_result": rcpt, "path": saved}
    kw |= {"ttl_seconds": a.plan_ttl, "purpose": a.purpose, "snapshot_path": sp}
    res = _h.imp("runtime.instance_rollout").prepare_rollout(_h.client_of(ctx), **kw)
    dt_req = res.get("downtime_ack_required") is True or (
        isinstance(ro := res.get("rollout"), dict)
        and isinstance(r_sp := ro.get("spec"), dict)
        and r_sp.get("downtime_ack_required") is True
    )
    dt_flag = " --allow-downtime" if dt_req else ""
    cmd = f"gpustackctl models rollout apply -f {shlex.quote(str(res['rollout_file']))} --confirm{dt_flag}"
    m = "Rollout planned; inspect old instances and all affected routes before confirmation."
    return _h.ok(m, res, meta={"suggested_commands": [cmd]})


def handle_status(a: Namespace, ctx: Any) -> dict[str, Any]:
    ir = _h.imp("runtime.instance_rollout").inspect_rollout
    res = ir(_h.client_of(ctx), a.rollout_file)
    return _h.ok("Rollout state observed; no inference or deletion performed.", res)


def handle_apply(a: Namespace, ctx: Any) -> dict[str, Any]:
    rec_m = _h.imp("runtime.operation_records")
    lro = _sym("load_rollout_record", "runtime.operation_records")
    if getattr(a, "dry_run", False):
        rec = lro(a.rollout_file)
        ds = (rec.get("deletions") or {}).items()
        pids = [int(k) for k, v in ds if v == "pending"]
        pl = {"rollout_file": a.rollout_file, "deletions": pids}
        pl["allow_downtime"] = bool(getattr(a, "allow_downtime", False))
        pl["observation_only"] = bool(getattr(a, "observation_only", False))
        det = {"rollout_file": a.rollout_file, "phase": rec.get("phase")}
        det["planned_deletions"] = pids
        m = "Dry-run preview for models rollout apply; no instances were deleted."
        path = "/v2/model-instances/{id}"
        return _h.dry_ok(m, "models rollout apply", "DELETE", path, pl, det)
    if not a.confirm:
        m = "Rollout apply requires --confirm (or --yes); inspect models rollout status first."
        _h.fail("U", m)

    def _run() -> dict[str, Any]:
        ex = _sym("execute_rollout", "runtime.instance_rollout")
        wp, rec = _sym("WaitProgress", "models.model_observation"), lro(a.rollout_file)
        recov = rec["spec"].get("purpose", "update") == "recovery"
        if recov and (a.api_key_file or a.api_key_stdin):
            m = "Recovery uses management credentials. Supply the inference key to restore-verify after repair."
            _h.fail("V", m)
        key = "" if recov or rec_m.observation_only(rec) else _key(a, ctx)
        ident = _h.imp("core.context").environment_identity(ctx.settings)
        with wp(a.progress, pretty=ctx.pretty, identity=ident, label="rollout") as prog:
            fs = "allow_downtime observation_only:require_observation_only wait_timeout:timeout_seconds wait_interval:interval_seconds smoke_timeout:smoke_timeout_seconds"
            kw = {"path": a.rollout_file, "confirmed": a.confirm}
            kw |= {"inference_api_key": key, "progress_callback": prog} | _h.pick(a, fs)
            res = ex(_h.client_of(ctx), **kw)
        m = "Rollout state observed; instance replacement is separate from runtime verification."
        return _h.ok(m, res)

    return _h.with_res(getattr(a, "result_file", None), _run)


def handle_verify(a: Namespace, ctx: Any) -> dict[str, Any]:
    lp = _sym("load_plan_and_receipt", "runtime.operation_records")
    vf = _sym("verify_restoration", "models.restoration_verification")
    wp = _sym("WaitProgress", "models.model_observation")
    im = "Runtime verification interrupted; no deployment write performed."
    m = "Runtime verification passed for the supported configuration effects and fresh inference."
    kw = {"lp": lp, "vf": vf, "wp": wp, "key": lambda: _key(a, ctx), "lbl": "verify"}
    kw |= {"irq": ("runtime_verification_interrupted", im), "allow_chg": True}
    return _h.run_verify(a, ctx, **kw, ok_msg=m)
