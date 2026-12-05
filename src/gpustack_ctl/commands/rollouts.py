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

_TREE = "+ runtime ;; Observe runtime evidence or verify it with authorized inference. ;; ;; req=N ;; sub=runtime_action:1 || ++ observe ;; Read current runtime evidence for a snapshot; sends no inference or mutation. ;; handle_observe_runtime || --snapshot-file -f ;; req=1 ;; Private 0600 configuration snapshot JSON file. || --timeout ;; t=float def=30.0 || @out --result-file ;; --output-file ;; result_file ;; Privately save this fresh instance-bound observation, including failures; existing files are never overwritten. || ++ verify ;; Verify effective runtime settings using effect-scoped generation evidence and one restricted smoke request. ;; handle_verify || @evid || @out --result-file ;; --output-file ;; result_file ;; Reserve a private JSON verification receipt; preserve failures too. || --rollout-file ;; ;; Completed replacement evidence; optional only for no-op or proven provenance-only effects. || --wait-timeout ;; t=float def=300.0 || --wait-interval ;; t=float def=2.0 || --smoke-timeout ;; t=float def=30.0 || --smoke-max-tokens ;; t=int def=32 || @mx || --api-key-file || --api-key-stdin ;; act=bool || @mx0 || @prog\n+ rollout ;; Plan, apply or observe a fixed-instance replacement journal. ;; ;; req=N ;; sub=rollout_action:1 || ++ plan ;; Review and save the fixed old instance set; performs no deletion. ;; handle_plan || @evid || @out --save-to ;; --output-file ;; save_to ;; Private rollout journal path; omitted writes a timestamped file under the state directory. || --plan-ttl ;; t=int def=1800 || --purpose ;; ch=update,recovery def=update ;; Recovery requires a restore receipt and baseline; it does not require healthy old instances. || --snapshot-file ;; dest=snapshot ;; Complete private source baseline file for --purpose recovery. || ++ status ;; Read the existing rollout journal and current state; no inference or deletion. ;; handle_status || --rollout-file -f ;; req=1 ;; Private 0600 rollout journal JSON file. || ++ apply ;; Replace only reviewed old instances; may interrupt service. Resume using the same file. ;; handle_apply ;; req=_apply_req || --rollout-file -f ;; req=1 ;; Private 0600 rollout journal JSON file. || --confirm --yes ;; dest=confirm act=bool ;; Confirm replacing the reviewed old instances (--yes is accepted as an alias). || @dry || --allow-downtime ;; act=bool || --observation-only ;; act=bool ;; Continue the journal only if no deletion remains pending; never send inference or a new deletion. || --wait-timeout ;; t=float def=600.0 || --wait-interval ;; t=float def=2.0 || --smoke-timeout ;; t=float def=30.0 ;; Maximum preflight inference time in seconds, also limited by --wait-timeout. || @mx || --api-key-file || --api-key-stdin ;; act=bool || @mx0 || @prog"


def _apply_req(a: Namespace) -> bool:
    return not getattr(a, "dry_run", False)


def _key(a: Namespace) -> str:
    fn = _h.imp("inference.inference_smoke").load_inference_key
    return fn(use_stdin=a.api_key_stdin, key_file=a.api_key_file)[0]


def _sym(name: str, mod: str) -> Any:
    return _h.resolve_symbol(globals()[name], f"..{mod}", name)


def register(children: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    _h.reg_tree(children, _TREE, globals(), parents=parents)


def handle_observe_runtime(a: Namespace, ctx: Any) -> dict[str, Any]:
    if not isfinite(a.timeout) or not 0.01 <= a.timeout <= 3600:
        m = "Runtime observation timeout must be finite and between 0.01 and 3600 seconds."
        _h.fail("V", m)
    rec = _h.imp("runtime.operation_records")
    snap = rec.load_verification_record(a.snapshot_file, require_private=True)
    _h.imp("models.configuration_snapshot").validate_snapshot(snap)

    def _run() -> dict[str, Any]:
        re = _h.imp("runtime.runtime_evidence")
        rev, ident = snap["configuration_revision"], snap["identity"]
        dl = time.monotonic() + a.timeout
        kw = {"identity": ident, "revision": rev, "deadline": dl}
        ev = re.observe_current_runtime(_h.client_of(ctx), **kw)
        d = {"runtime_configuration": ev, "identity": ident, "remote_write": False}
        d["configuration_revision"], d["inference_request_count"] = rev, 0
        m = "Current runtime observed; no inference or deployment mutation performed."
        return _h.ok(m, d)

    return _h.with_res(getattr(a, "result_file", None), _run)


def handle_plan(a: Namespace, ctx: Any) -> dict[str, Any]:
    lp = _sym("load_plan_and_receipt", "runtime.operation_records")
    rf = a.receipt_file
    plan, rcpt = lp(a.plan_file, a.apply_result_file, linked_receipt_file=rf)
    saved, sp = _h.state_path(a.save_to, "plans", "rollout-plan"), a.snapshot
    need = a.purpose == "recovery" and sp is None and rf is not None
    rest = plan.get("restore") if need else None
    if isinstance(rest, dict) and isinstance(rec := rest.get("snapshot_file"), str):
        sp = rec if Path(rec).is_absolute() else sp
    kw = {"plan": plan, "applied_result": rcpt, "path": saved}
    kw |= {"ttl_seconds": a.plan_ttl, "purpose": a.purpose, "snapshot_path": sp}
    res = _h.imp("runtime.instance_rollout").prepare_rollout(_h.client_of(ctx), **kw)
    cmd = f"gpustackctl models rollout apply -f {shlex.quote(str(res['rollout_file']))} --confirm"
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
    ex = _sym("execute_rollout", "runtime.instance_rollout")
    wp, rec = _sym("WaitProgress", "models.model_observation"), lro(a.rollout_file)
    recov = rec["spec"].get("purpose", "update") == "recovery"
    if recov and (a.api_key_file or a.api_key_stdin):
        m = "Recovery uses management credentials. Supply the inference key to restore-verify after repair."
        _h.fail("V", m)
    key = "" if recov or rec_m.observation_only(rec) else _key(a)
    ident = _h.imp("core.context").environment_identity(ctx.settings)
    with wp(a.progress, pretty=ctx.pretty, identity=ident, label="rollout") as prog:
        fs = "allow_downtime observation_only:require_observation_only wait_timeout:timeout_seconds wait_interval:interval_seconds smoke_timeout:smoke_timeout_seconds"
        kw = {"path": a.rollout_file, "confirmed": a.confirm}
        kw |= {"inference_api_key": key, "progress_callback": prog} | _h.pick(a, fs)
        res = ex(_h.client_of(ctx), **kw)
    m = "Rollout state observed; instance replacement is separate from runtime verification."
    return _h.ok(m, res)


def handle_verify(a: Namespace, ctx: Any) -> dict[str, Any]:
    lp = _sym("load_plan_and_receipt", "runtime.operation_records")
    vf = _sym("verify_restoration", "models.restoration_verification")
    wp = _sym("WaitProgress", "models.model_observation")
    im = "Runtime verification interrupted; no deployment write performed."
    m = "Runtime verification passed for the supported configuration effects and fresh inference."
    kw = {"lp": lp, "vf": vf, "wp": wp, "key": lambda: _key(a), "lbl": "verify"}
    kw |= {"irq": ("runtime_verification_interrupted", im), "allow_chg": True}
    return _h.run_verify(a, ctx, **kw, ok_msg=m)
