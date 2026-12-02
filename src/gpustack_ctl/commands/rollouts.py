"""Thin CLI boundary for explicit rollout and runtime verification."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..core.control_input import (
    register_apply_evidence,
    register_dry_run_option,
    register_output_path_flag,
)
from ._helpers import register_progress_option, resolve_symbol

if TYPE_CHECKING:
    from ..core.context import CLIContext

# Lazy-loaded module attributes preserved as patch targets for unit tests.
WaitProgress: Any = None
execute_rollout: Any = None
load_plan_and_receipt: Any = None
load_rollout_record: Any = None
verify_restoration: Any = None


def _key_options(parser: ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--api-key-file")
    group.add_argument("--api-key-stdin", action="store_true")


def _key(args: Namespace) -> str:
    from ..inference.inference_smoke import load_inference_key

    return load_inference_key(
        use_stdin=args.api_key_stdin,
        key_file=args.api_key_file,
    )[0]


def register(children: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    runtime = children.add_parser(
        "runtime",
        help="Observe runtime evidence or verify it with authorized inference.",
        parents=list(parents),
    ).add_subparsers(dest="runtime_action", required=True)
    rollout = children.add_parser(
        "rollout",
        help="Plan, apply or observe a fixed-instance replacement journal.",
        parents=list(parents),
    ).add_subparsers(dest="rollout_action", required=True)
    observe = runtime.add_parser(
        "observe",
        parents=list(parents),
        help="Read current runtime evidence for a snapshot; sends no inference or mutation.",
    )
    observe.add_argument(
        "--snapshot-file",
        "-f",
        required=True,
        help="Private 0600 configuration snapshot JSON file.",
    )
    observe.add_argument("--timeout", type=float, default=30.0)
    register_output_path_flag(
        observe,
        primary="--result-file",
        aliases=("--output-file",),
        dest="result_file",
        help="Privately save this fresh instance-bound observation, including failures; existing files are never overwritten.",
    )
    observe.set_defaults(
        handler=handle_observe_runtime,
        requires_settings=True,
    )
    plan = rollout.add_parser(
        "plan",
        parents=list(parents),
        help="Review and save the fixed old instance set; performs no deletion.",
    )
    register_apply_evidence(plan)
    register_output_path_flag(
        plan,
        primary="--save-to",
        aliases=("--output-file",),
        dest="save_to",
        help="Private rollout journal path; omitted writes a timestamped file under the state directory.",
    )
    plan.add_argument("--plan-ttl", type=int, default=1800)
    plan.add_argument(
        "--purpose",
        choices=("update", "recovery"),
        default="update",
        help="Recovery requires a restore receipt and baseline; it does not require healthy old instances.",
    )
    plan.add_argument(
        "--snapshot-file",
        dest="snapshot",
        help="Complete private source baseline file for --purpose recovery.",
    )
    plan.set_defaults(handler=handle_plan, requires_settings=True)
    status = rollout.add_parser(
        "status",
        help="Read the existing rollout journal and current state; no inference or deletion.",
        parents=list(parents),
    )
    status.add_argument(
        "--rollout-file",
        "-f",
        required=True,
        help="Private 0600 rollout journal JSON file.",
    )
    status.set_defaults(handler=handle_status, requires_settings=True)
    apply = rollout.add_parser(
        "apply",
        parents=list(parents),
        help="Replace only reviewed old instances; may interrupt service. Resume using the same file.",
    )
    apply.add_argument(
        "--rollout-file",
        "-f",
        required=True,
        help="Private 0600 rollout journal JSON file.",
    )
    apply.add_argument(
        "--confirm",
        "--yes",
        dest="confirm",
        action="store_true",
        help="Confirm replacing the reviewed old instances (--yes is accepted as an alias).",
    )
    register_dry_run_option(apply)
    apply.add_argument("--allow-downtime", action="store_true")
    apply.add_argument(
        "--observation-only",
        action="store_true",
        help="Continue the journal only if no deletion remains pending; never send inference or a new deletion.",
    )
    apply.add_argument("--wait-timeout", type=float, default=600.0)
    apply.add_argument("--wait-interval", type=float, default=2.0)
    apply.add_argument(
        "--smoke-timeout",
        type=float,
        default=30.0,
        help="Maximum preflight inference time in seconds, also limited by --wait-timeout.",
    )
    _key_options(apply)
    register_progress_option(apply)
    apply.set_defaults(
        handler=handle_apply,
        requires_settings=lambda a: not getattr(a, "dry_run", False),
    )
    verify = runtime.add_parser(
        "verify",
        parents=list(parents),
        help="Verify effective runtime settings using effect-scoped generation evidence and one restricted smoke request.",
    )
    register_apply_evidence(verify)
    register_output_path_flag(
        verify,
        primary="--result-file",
        aliases=("--output-file",),
        dest="result_file",
        help="Reserve a private JSON verification receipt; preserve failures too.",
    )
    verify.add_argument(
        "--rollout-file",
        help="Completed replacement evidence; optional only for no-op or proven provenance-only effects.",
    )
    verify.add_argument("--wait-timeout", type=float, default=300.0)
    verify.add_argument("--wait-interval", type=float, default=2.0)
    verify.add_argument("--smoke-timeout", type=float, default=30.0)
    verify.add_argument("--smoke-max-tokens", type=int, default=32)
    _key_options(verify)
    register_progress_option(verify)
    verify.set_defaults(
        handler=handle_verify,
        requires_settings=True,
    )


def handle_observe_runtime(args: Namespace, context: CLIContext) -> dict:
    import time
    from math import isfinite

    from ..core.errors import ValidationError
    from ..models.configuration_snapshot import validate_snapshot
    from ..output import render_success
    from ..runtime.operation_records import (
        load_verification_record,
        private_result_file,
        write_operation_result,
    )
    from ..runtime.runtime_observation import observe_current_runtime

    if not isfinite(args.timeout) or not 0.01 <= args.timeout <= 3600:
        raise ValidationError(
            "Runtime observation timeout must be finite and between 0.01 and 3600 seconds."
        )
    snapshot = load_verification_record(args.snapshot_file, require_private=True)
    validate_snapshot(snapshot)
    with private_result_file(getattr(args, "result_file", None)) as stream:
        evidence = observe_current_runtime(
            context.client_builder(context.settings),
            identity=snapshot["identity"],
            revision=snapshot["configuration_revision"],
            deadline=time.monotonic() + args.timeout,
        )
        result = render_success(
            summary="Current runtime observed; no inference or deployment mutation performed.",
            data={
                "runtime_configuration": evidence,
                "identity": snapshot["identity"],
                "configuration_revision": snapshot["configuration_revision"],
                "remote_write": False,
                "inference_request_count": 0,
            },
        )
        write_operation_result(stream, result)
        return result


def handle_plan(args: Namespace, context: CLIContext) -> dict:
    import shlex
    from pathlib import Path

    from ..core.config import resolve_state_path
    from ..output import render_success
    from ..runtime.instance_rollout import prepare_rollout

    load_pair = resolve_symbol(
        load_plan_and_receipt,
        "..runtime.operation_records",
        "load_plan_and_receipt",
    )
    plan, receipt = load_pair(
        args.plan_file,
        args.apply_result_file,
        linked_receipt_file=args.receipt_file,
    )
    saved = resolve_state_path(args.save_to, category="plans", stem="rollout-plan")
    snapshot_path = args.snapshot
    if (
        args.purpose == "recovery"
        and snapshot_path is None
        and args.receipt_file is not None
    ):
        restoration = plan.get("restore")
        recorded = (
            restoration.get("snapshot_file") if isinstance(restoration, dict) else None
        )
        if isinstance(recorded, str) and Path(recorded).is_absolute():
            snapshot_path = recorded
    result = prepare_rollout(
        context.client_builder(context.settings),
        plan=plan,
        applied_result=receipt,
        path=saved,
        ttl_seconds=args.plan_ttl,
        purpose=args.purpose,
        snapshot_path=snapshot_path,
    )
    saved_journal = str(result["rollout_file"])
    return render_success(
        summary="Rollout planned; inspect old instances and all affected routes before confirmation.",
        data=result,
        meta={
            "suggested_commands": [
                f"gpustackctl models rollout apply -f {shlex.quote(saved_journal)} --confirm"
            ]
        },
    )


def handle_status(args: Namespace, context: CLIContext) -> dict:
    from ..output import render_success
    from ..runtime.instance_rollout import inspect_rollout

    result = inspect_rollout(
        context.client_builder(context.settings), args.rollout_file
    )
    return render_success(
        summary="Rollout state observed; no inference or deletion performed.",
        data=result,
    )


def handle_apply(args: Namespace, context: CLIContext) -> dict:
    from ..core.context import environment_identity
    from ..core.control_input import build_dry_run_preview
    from ..core.errors import UserActionRequiredError, ValidationError
    from ..output import render_success
    from ..runtime.rollout_store import observation_only

    load_rollout = resolve_symbol(
        load_rollout_record, "..runtime.rollout_store", "load_rollout_record"
    )
    if getattr(args, "dry_run", False):
        record = load_rollout(args.rollout_file)
        pending_ids = [
            int(item_id)
            for item_id, status in (record.get("deletions") or {}).items()
            if status == "pending"
        ]
        return render_success(
            summary="Dry-run preview for models rollout apply; no instances were deleted.",
            data=build_dry_run_preview(
                operation="models rollout apply",
                method="DELETE",
                path="/v2/model-instances/{id}",
                payload={
                    "rollout_file": args.rollout_file,
                    "deletions": pending_ids,
                    "allow_downtime": bool(getattr(args, "allow_downtime", False)),
                    "observation_only": bool(getattr(args, "observation_only", False)),
                },
                details={
                    "rollout_file": args.rollout_file,
                    "phase": record.get("phase"),
                    "planned_deletions": pending_ids,
                },
            ),
        )
    if not args.confirm:
        raise UserActionRequiredError(
            "Rollout apply requires --confirm (or --yes); inspect models rollout status first."
        )
    execute_fn = resolve_symbol(
        execute_rollout, "..runtime.instance_rollout", "execute_rollout"
    )
    wait_progress_cls = resolve_symbol(
        WaitProgress, "..models.observation_output", "WaitProgress"
    )
    record = load_rollout(args.rollout_file)
    recovery = record["spec"].get("purpose", "update") == "recovery"
    if recovery and (args.api_key_file or args.api_key_stdin):
        raise ValidationError(
            "Recovery uses management credentials. Supply the inference key to restore-verify after repair."
        )
    key = "" if recovery or observation_only(record) else _key(args)
    with wait_progress_cls(
        args.progress,
        pretty=context.pretty,
        identity=environment_identity(context.settings),
        label="rollout",
    ) as progress:
        result = execute_fn(
            context.client_builder(context.settings),
            path=args.rollout_file,
            confirmed=args.confirm,
            allow_downtime=args.allow_downtime,
            inference_api_key=key,
            require_observation_only=args.observation_only,
            timeout_seconds=args.wait_timeout,
            interval_seconds=args.wait_interval,
            smoke_timeout_seconds=args.smoke_timeout,
            progress_callback=progress,
        )
    return render_success(
        summary="Rollout state observed; instance replacement is separate from runtime verification.",
        data=result,
    )


def handle_verify(args: Namespace, context: CLIContext) -> dict:
    from ..core.context import environment_identity
    from ..core.errors import CLIError, UserActionRequiredError
    from ..output import render_success
    from ..runtime.operation_records import private_result_file, write_operation_result

    load_pair = resolve_symbol(
        load_plan_and_receipt,
        "..runtime.operation_records",
        "load_plan_and_receipt",
    )
    verify_fn = resolve_symbol(
        verify_restoration,
        "..models.restoration_verification",
        "verify_restoration",
    )
    wait_progress_cls = resolve_symbol(
        WaitProgress, "..models.observation_output", "WaitProgress"
    )
    with private_result_file(args.result_file) as stream:
        plan, receipt = load_pair(
            args.plan_file,
            args.apply_result_file,
            linked_receipt_file=args.receipt_file,
        )
        key = _key(args)
        try:
            with wait_progress_cls(
                args.progress,
                pretty=context.pretty,
                identity=environment_identity(context.settings),
                label="verify",
            ) as progress:
                result, warnings = verify_fn(
                    context.client_builder(context.settings),
                    plan=plan,
                    applied_result=receipt,
                    management_base_url=context.settings.gpustack_url or "",
                    inference_api_key=key,
                    rollout_file=args.rollout_file,
                    allow_model_change=True,
                    wait_timeout_seconds=args.wait_timeout,
                    wait_interval_seconds=args.wait_interval,
                    smoke_timeout_seconds=args.smoke_timeout,
                    smoke_max_tokens=args.smoke_max_tokens,
                    progress_callback=progress,
                )
        except KeyboardInterrupt:
            raise UserActionRequiredError(
                "Runtime verification interrupted; no deployment write performed.",
                details={
                    "reason": "runtime_verification_interrupted",
                    "remote_write": False,
                },
            ) from None
        except CLIError as exc:
            exc.details.setdefault("remote_write", False)
            raise
        payload = render_success(
            summary="Runtime verification passed for the supported configuration effects and fresh inference.",
            data=result,
            warnings=warnings,
        )
        write_operation_result(stream, payload)
        return payload
