"""Deploy subcommands."""

from __future__ import annotations

import sys
from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..core.control_input import register_dry_run_option, register_output_path_flag
from . import model_evaluations
from ._helpers import load_user_json_object, register_progress_option

if TYPE_CHECKING:
    from ..core.context import CLIContext


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    parser = subparsers.add_parser(
        "deploy",
        usage="%(prog)s [OPTIONS]\n       %(prog)s {plan,apply,evaluate} ...",
        help="Deploy a new model or review changes to an existing model.",
        parents=list(parents),
    )
    parser.set_defaults(
        handler=handle_launch, requires_settings=_launch_requires_settings
    )
    interactive = parser.add_argument_group(
        "Interactive deployment",
        "Enter a model, then review and confirm. Extra choices appear only when the target is unclear.",
    )
    reference = interactive.add_mutually_exclusive_group()
    reference.add_argument(
        "--model",
        dest="deploy_model",
        metavar="QUERY",
        help="Model search query, exact reference or absolute Worker model path.",
    )
    reference.add_argument(
        "--spec-file",
        "-f",
        dest="deploy_spec_file",
        metavar="PATH",
        help="Native ModelSpec JSON or YAML file for advanced settings; reviewed before creation.",
    )
    interactive.add_argument(
        "--cluster-id",
        dest="deploy_cluster_id",
        metavar="ID",
        help="Exact numeric cluster ID; omitted uses the only visible cluster, or prompts when several are visible.",
    )
    register_output_path_flag(
        interactive,
        primary="--result-file",
        aliases=("--output-file",),
        dest="deploy_result_file",
        help="Private success, cancellation or failure receipt; never overwrite.",
    )
    interactive.add_argument(
        "--dry-run",
        dest="deploy_dry_run",
        action="store_true",
        default=None,
        help="Preview the Server-assessed deployment plan without creating a model; no write is sent.",
    )
    interactive.add_argument(
        "--yes",
        "--confirm",
        dest="deploy_yes",
        action="store_true",
        default=None,
        help="Confirm deployment and skip the final action menu when the plan is ready (required in --no-input, non-TTY, or --spec-file - mode unless --dry-run is set).",
    )
    overrides = parser.add_argument_group(
        "Model-reference options",
        "Optional overrides for --model; put settings in the file when using --spec-file.",
    )
    overrides.add_argument(
        "--sources",
        dest="deploy_sources",
        metavar="SOURCES",
        help="Comma-separated sources: catalog,huggingface,modelscope,local_path.",
    )
    overrides.add_argument(
        "--backend",
        dest="deploy_backend",
        metavar="NAME",
        help="Explicit backend, assessed by Server.",
    )
    overrides.add_argument(
        "--replicas",
        dest="deploy_replicas",
        metavar="COUNT",
        type=int,
        help="New deployment replicas; at least 1. Omitted keeps the specification's value, or 1 if absent.",
    )
    overrides.add_argument(
        "--catalog-spec-index",
        dest="deploy_catalog_spec_index",
        metavar="INDEX",
        type=int,
        help="Zero-based Catalog specification index; omitted prompts when multiple choices remain.",
    )
    overrides.add_argument(
        "--distributed-across-workers",
        dest="deploy_distributed_across_workers",
        choices=("auto", "true", "false"),
        help="Allow inference across Workers; omitted preserves the specification or Server default.",
    )
    overrides.add_argument(
        "--placement-strategy",
        "--scheduling-preference",
        dest="deploy_placement_strategy",
        choices=("auto", "binpack", "spread"),
        help="Placement preference; omitted preserves the specification or Server default.",
    )
    waiting = parser.add_argument_group("Readiness wait")
    waiting.add_argument(
        "--wait-timeout",
        dest="deploy_wait_timeout",
        metavar="SECONDS",
        type=float,
        help="Maximum readiness wait in seconds; omitted: 300. Timeout does not undo creation.",
    )
    waiting.add_argument(
        "--wait-interval",
        dest="deploy_wait_interval",
        metavar="SECONDS",
        type=float,
        help="Readiness polling interval in seconds; omitted: 2.",
    )
    register_progress_option(waiting, dest="deploy_progress")
    children = parser.add_subparsers(
        dest="subcommand", title="Staged and assessment commands", prog=parser.prog
    )
    model_evaluations.register(children, parents=parents)

    plan_parser = children.add_parser(
        "plan",
        usage="%(prog)s [OPTIONS]",
        help="Save a plan for a new deployment or existing-model changes.",
        parents=list(parents),
    )
    plan_parser.set_defaults(
        handler=handle_plan,
        requires_settings=True,
    )
    input_options = plan_parser.add_argument_group(
        "Plan input",
        "New deployment: --source, --candidate-id or --spec-file. Existing-model change: --model-id or --baseline-snapshot.",
    )
    input_options.add_argument(
        "--file",
        "-f",
        dest="plan_input_file",
        metavar="PATH",
        help="ModelSpec JSON or YAML file (or '-' for stdin); with --model-id or --baseline-snapshot, a change object instead.",
    )
    new_options = plan_parser.add_argument_group(
        "New deployment",
        "Always supply --cluster-id. With --spec-file, put backend, replicas and placement in the file.",
    )
    change_options = plan_parser.add_argument_group(
        "Existing-model change",
        "Select --model-id or --baseline-snapshot and supply a change object; new-deployment options do not apply.",
    )
    plan_options = plan_parser.add_argument_group("Plan file and validity")
    reference = input_options.add_mutually_exclusive_group(required=False)
    reference.add_argument(
        "--source",
        choices=("catalog", "huggingface", "modelscope", "local_path"),
        help="New deployment: pair with --model, or with --model-set-id for catalog.",
    )
    reference.add_argument(
        "--candidate-id",
        help="New deployment: full candidate_id from models resolve; replaces --source and model-reference fields.",
    )
    reference.add_argument(
        "--model-id",
        "--id",
        dest="model_id",
        type=int,
        help="Existing-model change: exact model ID; supply --change-file or --change-json.",
    )
    reference.add_argument(
        "--spec-file",
        help="New deployment: private native ModelSpec JSON for advanced settings; supply --cluster-id separately.",
    )
    change_options.add_argument(
        "--route-id",
        type=int,
        help="Pin an existing model change to one of its routes; requires --model-id.",
    )
    change_options.add_argument(
        "--change-json",
        help="Existing-model changes as an allowlisted JSON object; requires --model-id. Choose this or --change-file.",
    )
    change_options.add_argument(
        "--change-file",
        help="File containing an allowlisted change object; requires --model-id. Choose this or --change-json.",
    )
    plan_options.add_argument(
        "--plan-ttl",
        type=int,
        default=900,
        help="Plan lifetime in seconds (1 to 3600).",
    )
    change_options.add_argument(
        "--baseline-snapshot",
        help="Bind a change to a recovery snapshot and require runtime preflight. Omitted model and route IDs come from this snapshot.",
    )
    register_output_path_flag(
        plan_options,
        primary="--save-to",
        aliases=("--output-file",),
        dest="save_to",
        help="Private plan file; never overwrite. Omit for a timestamped file under the state directory.",
    )
    new_options.add_argument(
        "--model",
        help="Exact reference for huggingface/modelscope, or absolute Worker path for local_path; requires --source.",
    )
    new_options.add_argument(
        "--model-set-id",
        help="Positive Catalog model-set ID; use with --source catalog.",
    )
    new_options.add_argument(
        "--model-set-name",
        help="Optional Catalog name check for the selected model-set ID; does not select by name.",
    )
    new_options.add_argument(
        "--cluster-id",
        dest="cluster",
        help="Required positive numeric cluster ID for a new deployment.",
    )
    new_options.add_argument(
        "--catalog-spec-index",
        type=int,
        help="Zero-based index in the selected cluster/backend's Catalog specs; no inferred ranking.",
    )
    new_options.add_argument(
        "--name",
        help="New deployment and route name; must match any name already in --spec-file.",
    )
    new_options.add_argument(
        "--backend",
        help="Select an exact GPUStack backend, for example vllm or sglang.",
    )
    new_options.add_argument(
        "--replicas",
        type=int,
        help="New deployment replicas; at least 1. Omitted: selected specification's value, or 1 if absent.",
    )
    new_options.add_argument(
        "--distributed-across-workers",
        choices=("auto", "true", "false"),
        help="Allow inference across Workers; auto preserves the selected specification or Server default.",
    )
    new_options.add_argument(
        "--placement-strategy",
        "--scheduling-preference",
        dest="scheduling_preference",
        choices=("auto", "binpack", "spread"),
        help="Placement preference; auto preserves the selected specification or Server default.",
    )

    apply_parser = children.add_parser(
        "apply",
        usage="%(prog)s [OPTIONS]",
        help="Execute a reviewed deployment, change, or restore plan.",
        parents=list(parents),
    )
    apply_parser.set_defaults(
        handler=handle_apply,
        requires_settings=False,
    )
    plan_input = apply_parser.add_argument_group(
        "Reviewed plan", "Choose one input; review the plan before confirming."
    )
    execution_options = apply_parser.add_argument_group("Execution and receipt")
    wait_options = apply_parser.add_argument_group(
        "Wait for readiness", "Used with --wait; waiting sends no inference."
    )
    apply_reference = plan_input.add_mutually_exclusive_group(required=True)
    apply_reference.add_argument(
        "--plan-file",
        "-f",
        help="Saved successful plan JSON; use - to read it from stdin.",
    )
    apply_reference.add_argument(
        "--plan-json",
        help="Reviewed plan JSON supplied inline instead of --plan-file.",
    )
    wait_options.add_argument(
        "--wait",
        action="store_true",
        help="Wait for readiness after applying the plan.",
    )
    register_output_path_flag(
        execution_options,
        primary="--result-file",
        aliases=("--output-file",),
        dest="result_file",
        help="Private JSON receipt, including failures. Omit for a timestamped file under the state directory.",
    )
    execution_options.add_argument(
        "--confirm",
        "--yes",
        dest="confirm",
        action="store_true",
        help="Confirm the exact reviewed deployment, change, or restore plan (--yes is accepted as an alias).",
    )
    register_dry_run_option(execution_options)
    wait_options.add_argument(
        "--wait-timeout",
        type=float,
        default=300.0,
        help="Maximum readiness wait in seconds; timeout does not undo the write.",
    )
    wait_options.add_argument(
        "--wait-interval",
        type=float,
        default=2.0,
        help="Readiness polling interval in seconds.",
    )
    register_progress_option(apply_parser)


def validate_arguments(args: Namespace) -> None:
    from ..core.errors import ArgumentError, ValidationError

    if args.subcommand is None:
        from ..deploy.deployment_readiness import validate_wait_options
        from ..models.model_resolution import parse_resolve_sources

        if args.deploy_model is not None and args.deploy_spec_file is not None:
            raise ValidationError(
                "Choose a model reference or a native specification, not both."
            )
        if args.deploy_sources is not None:
            parse_resolve_sources(args.deploy_sources)
        if (
            args.deploy_wait_timeout is not None
            or args.deploy_wait_interval is not None
        ):
            validate_wait_options(
                wait_timeout_seconds=(
                    300.0
                    if args.deploy_wait_timeout is None
                    else args.deploy_wait_timeout
                ),
                wait_interval_seconds=(
                    2.0
                    if args.deploy_wait_interval is None
                    else args.deploy_wait_interval
                ),
            )
        return
    misplaced = [
        "--" + name.removeprefix("deploy_").replace("_", "-")
        for name, value in vars(args).items()
        if name.startswith("deploy_") and value is not None
    ]
    if misplaced:
        raise ArgumentError(
            "Interactive deployment options cannot precede a staged subcommand; place that subcommand's options after its name.",
            details={"reason": "deployment_input_mixed", "options": misplaced},
        )
    if args.subcommand == "plan" and getattr(args, "plan_input_file", None) is not None:
        changing = args.model_id is not None or args.baseline_snapshot is not None
        conflicts = [
            "--" + field.replace("_", "-")
            for field in ("spec_file", "change_file", "change_json")
            if getattr(args, field) is not None
        ]
        if not changing:
            conflicts.extend(
                "--" + field.replace("_", "-")
                for field in ("source", "candidate_id")
                if getattr(args, field) is not None
            )
        if conflicts:
            raise ArgumentError(
                "-f cannot be combined with another specification or change input.",
                details={"reason": "plan_input_conflict", "options": conflicts},
            )
        if changing:
            args.change_file = args.plan_input_file
        else:
            args.spec_file = args.plan_input_file


def handle_plan(args: Namespace, context: CLIContext) -> dict:
    import shlex
    from pathlib import Path

    from ..core.config import resolve_state_path
    from ..core.errors import ValidationError
    from ..deploy.deployment_change import build_model_change_plan, save_change_plan
    from ..deploy.deployment_preparation import DeploymentIntent, prepare_deployment
    from ..models.configuration_snapshot import validate_snapshot
    from ..models.model_observation import ModelSelector
    from ..output import render_success
    from ..runtime.operation_records import (
        load_verification_record,
        private_result_file,
        write_operation_result,
    )

    route_id = getattr(args, "route_id", None)
    model_id = args.model_id
    baseline_snapshot = getattr(args, "baseline_snapshot", None)
    if baseline_snapshot is not None and (model_id is None or route_id is None):
        snapshot = load_verification_record(baseline_snapshot, require_private=True)
        validate_snapshot(snapshot)
        model_id = snapshot["identity"]["model_id"] if model_id is None else model_id
        route_id = snapshot["identity"]["route_id"] if route_id is None else route_id
    if route_id is not None and (model_id is None or route_id <= 0):
        raise ValidationError(
            "--route-id requires an existing model or baseline and a positive route id."
        )
    if (
        model_id is not None
        or args.change_json is not None
        or args.change_file is not None
    ):
        if model_id is None:
            raise ValidationError("Existing-model change plans require --model-id.")
        options = [
            "--cluster-id" if name == "cluster" else "--" + name.replace("_", "-")
            for name in (
                "source",
                "candidate_id",
                "spec_file",
                "model",
                "model_set_id",
                "model_set_name",
                "cluster",
                "catalog_spec_index",
                "name",
                "backend",
                "replicas",
                "distributed_across_workers",
                "scheduling_preference",
            )
            if getattr(args, name) is not None
        ]
        if options:
            raise ValidationError(
                "Existing-model plans accept changes only through --change-json or --change-file; new-deployment options are not applicable.",
                details={"reason": "change_options_conflict", "options": options},
            )
        changes = _load_changes(args)
        plan, warnings = build_model_change_plan(
            context.client_builder(context.settings),
            selector=ModelSelector(model_id=model_id),
            changes=changes,
            server_url=context.settings.gpustack_url,
            organization_id=context.settings.gpustack_organization_id,
            ttl_seconds=args.plan_ttl,
            **({"route_id": route_id} if route_id is not None else {}),
            **(
                {"baseline_snapshot": baseline_snapshot}
                if baseline_snapshot is not None
                else {}
            ),
        )
        saved = resolve_state_path(args.save_to, category="plans", stem="change-plan")
        saved = save_change_plan(plan, saved)
        plan_meta: dict[str, Any] = {"plan_file": saved}
        if plan.get("status") != "blocked":
            plan_meta["suggested_commands"] = [
                f"gpustackctl deploy apply -f {shlex.quote(saved)} --confirm"
            ]
        return render_success(
            summary=f"Generated existing-model change plan {plan['plan_id']}.",
            data=plan,
            meta=plan_meta,
            warnings=warnings,
        )
    if not args.source and not args.candidate_id and not args.spec_file:
        raise ValidationError(
            "deploy plan requires a source, candidate id, --spec-file, or --model-id with changes."
        )
    saved_plan_path = resolve_state_path(
        args.save_to, category="plans", stem="deployment-plan"
    )
    with private_result_file(saved_plan_path) as stream:
        plan, warnings = prepare_deployment(
            context.client_builder(context.settings),
            DeploymentIntent(
                candidate_id=args.candidate_id,
                source=args.source,
                model=args.model,
                model_set_id=args.model_set_id,
                model_set_name=args.model_set_name,
                cluster=args.cluster,
                backend=args.backend,
                replicas=args.replicas,
                distributed_across_workers=args.distributed_across_workers or "auto",
                scheduling_preference=args.scheduling_preference or "auto",
                model_spec=load_user_json_object(
                    args.spec_file,
                    allow_stdin=True,
                    require_private=False,
                    max_bytes=1_000_000,
                    error_message="Unable to read the model specification file.",
                    invalid_reason="spec_input_invalid",
                    type_error_message="Model specification must be a JSON or YAML mapping object.",
                )
                if args.spec_file
                else None,
                catalog_spec_index=args.catalog_spec_index,
                name=args.name,
                ttl_seconds=args.plan_ttl,
            ),
            environment_url=context.settings.gpustack_url,
            environment_organization_id=context.settings.gpustack_organization_id,
        )
        from ..core.redaction import scrub_public_text

        reference = scrub_public_text(
            plan.requested.get("model") or plan.requested.get("model_set_name")
        )
        plan_dict = plan.to_dict()
        saved_abs = str(Path(saved_plan_path).expanduser().absolute())
        plan_meta = {"plan_file": saved_abs}
        if plan_dict.get("status") != "blocked":
            plan_meta["suggested_commands"] = [
                f"gpustackctl deploy apply -f {shlex.quote(saved_abs)} --confirm"
            ]
        result = render_success(
            summary=f"Generated Server-assessed deployment plan for {reference}.",
            data=plan_dict,
            meta=plan_meta,
            warnings=warnings,
        )
        write_operation_result(stream, result)
        return result


def _load_changes(args: Namespace) -> dict[str, Any]:
    from ..core.errors import ValidationError
    from ..core.file_input import MAX_RECORD_BYTES
    from ..core.structured_input import load_structured_file_or_stdin
    from ..core.value_utils import strict_json_loads

    if args.change_json is not None and args.change_file is not None:
        raise ValidationError("Choose only one of --change-json or --change-file.")
    if args.change_file is not None:
        return load_structured_file_or_stdin(
            args.change_file,
            allow_stdin=True,
            require_private=False,
            max_bytes=MAX_RECORD_BYTES,
            error_message="Existing-model changes must be bounded, unambiguous JSON or YAML.",
            invalid_reason="change_input_invalid",
            type_error_message="Existing-model changes must be a JSON or YAML mapping object.",
        )
    try:
        content = (args.change_json if args.change_json is not None else "{}").encode(
            "utf-8"
        )
        if len(content) > MAX_RECORD_BYTES:
            raise ValueError("change input too large")
        changes = strict_json_loads(content)
    except (UnicodeError, ValueError, RecursionError):
        raise ValidationError(
            "Existing-model changes must be bounded, unambiguous JSON with finite numbers.",
            details={"reason": "change_input_invalid"},
        ) from None
    if not isinstance(changes, dict):
        raise ValidationError("Existing-model changes must be a JSON object.")
    return changes


def handle_launch(args: Namespace, context: CLIContext) -> dict:
    from ..core.context import environment_identity, follow_up_prefix
    from ..deploy.launch_deployment import LaunchRequest, run_launch_deployment
    from ..models.model_resolution import parse_resolve_sources
    from ..output import render_success
    from ..runtime.operation_records import private_result_file, write_operation_result

    dry_run = bool(getattr(args, "deploy_dry_run", False))
    with private_result_file(None if dry_run else args.deploy_result_file) as stream:
        sources = parse_resolve_sources(args.deploy_sources)
        command_prefix = follow_up_prefix(args, context.settings)
        client = (
            context.client_builder(context.settings)
            if _launch_requires_settings(args)
            else None
        )
        result, warnings = run_launch_deployment(
            client,
            LaunchRequest(
                query=args.deploy_model,
                spec_file=args.deploy_spec_file,
                sources=tuple(sources),
                explicit_sources=args.deploy_sources is not None,
                cluster=args.deploy_cluster_id,
                backend=args.deploy_backend,
                replicas=1 if args.deploy_replicas is None else args.deploy_replicas,
                replicas_overridden=args.deploy_replicas is not None,
                distributed_across_workers=args.deploy_distributed_across_workers
                or "auto",
                scheduling_preference=args.deploy_placement_strategy or "auto",
                wait_timeout_seconds=300.0
                if args.deploy_wait_timeout is None
                else args.deploy_wait_timeout,
                wait_interval_seconds=2.0
                if args.deploy_wait_interval is None
                else args.deploy_wait_interval,
                no_input=getattr(args, "no_input", False),
                show_wait_progress=context.pretty,
                progress_mode=args.deploy_progress,
                catalog_spec_index=args.deploy_catalog_spec_index,
                dry_run=dry_run,
                confirmed=bool(getattr(args, "deploy_yes", False)),
            ),
            stdin=sys.stdin,
            stderr=sys.stderr,
            command_prefix=command_prefix,
            progress_identity=environment_identity(context.settings),
            environment_url=context.settings.gpustack_url if context.settings else None,
            environment_organization_id=context.settings.gpustack_organization_id
            if context.settings
            else None,
        )
        if result.get("dry_run") is True:
            summary = "Dry-run preview for deployment; no changes were written."
        else:
            from ..core.redaction import scrub_public_text

            route = result.get("route", {})
            route_name = scrub_public_text(
                route.get("name") if isinstance(route, dict) else None
            )
            summary = f"Deployment completed and route {route_name} is ready."
        payload = render_success(
            summary=summary,
            data=result,
            warnings=warnings,
        )
        write_operation_result(stream, payload)
        return payload


def handle_apply(args: Namespace, context: CLIContext) -> dict:
    import shlex
    from pathlib import Path

    from ..core.config import resolve_state_path
    from ..core.context import (
        environment_identity,
        follow_up_prefix,
        load_required_settings,
        scoped_follow_up_errors,
    )
    from ..core.errors import CLIError, ConfigError
    from ..deploy.deploy_executor import (
        apply_deployment_plan,
        load_plan_payload,
        preview_deployment_plan,
    )
    from ..models.observation_output import WaitProgress
    from ..output import render_success
    from ..runtime.operation_records import private_result_file, write_operation_result

    raw_plan = load_plan_payload(
        plan_file=args.plan_file,
        plan_json=args.plan_json,
        stdin_text=_read_stdin_text(args),
    )
    if getattr(args, "dry_run", False):
        settings = None
        try:
            settings = load_required_settings(args)
        except ConfigError:
            settings = None
        preview = preview_deployment_plan(
            raw_plan,
            expected_url=settings.gpustack_url if settings is not None else None,
            expected_organization_id=settings.gpustack_organization_id
            if settings is not None
            else None,
        )
        return render_success(
            summary="Dry-run preview for deployment plan; no changes were written.",
            data=preview,
        )
    settings = load_required_settings(args)
    # ``deploy apply`` accepts an inline/file plan, so the parser cannot
    # require settings up front. Retain the loaded settings on the context so
    # success and error identities use the same normalized environment.
    context.settings = settings
    client = context.client_builder(settings)
    saved_receipt = str(
        Path(
            resolve_state_path(
                args.result_file, category="receipts", stem="apply-result"
            )
        )
        .expanduser()
        .absolute()
    )
    with private_result_file(saved_receipt) as result_stream:
        with (
            WaitProgress(
                args.progress,
                pretty=context.pretty,
                identity=environment_identity(settings),
            ) as progress,
            scoped_follow_up_errors(follow_up_prefix(args, settings)),
        ):
            try:
                result, warnings = apply_deployment_plan(
                    client,
                    raw_plan_payload=raw_plan,
                    wait=args.wait,
                    wait_timeout_seconds=args.wait_timeout,
                    wait_interval_seconds=args.wait_interval,
                    progress_callback=progress,
                    expected_url=settings.gpustack_url,
                    expected_organization_id=settings.gpustack_organization_id,
                    confirmed=args.confirm,
                )
            except CLIError as exc:
                exc.details["result_file"] = saved_receipt
                raise
        if args.plan_file is not None and args.plan_file != "-":
            result["source_plan_file"] = str(
                Path(args.plan_file).expanduser().absolute()
            )
            prefix = follow_up_prefix(args, settings)
            continuations = {
                "rollout_plan": (
                    *prefix,
                    "models",
                    "rollout",
                    "plan",
                    "-f",
                    saved_receipt,
                ),
                "runtime_verify": (
                    *prefix,
                    "models",
                    "runtime",
                    "verify",
                    "-f",
                    saved_receipt,
                ),
            }
            result["next_actions"] = [
                {**action, "command": shlex.join(continuations[action["action"]])}
                if action.get("action") in continuations
                else action
                for action in result.get("next_actions", [])
            ]
        summary = _apply_summary(result)
        payload = render_success(
            summary=summary,
            data=result,
            warnings=warnings,
            meta={"result_file": saved_receipt},
        )
        write_operation_result(result_stream, payload)
        return payload


def _read_stdin_text(args: Namespace) -> str:
    from ..core.errors import ArgumentError
    from ..core.file_input import read_stdin_bytes
    from ..runtime.operation_records import MAX_RECORD_BYTES

    if args.plan_json:
        return ""
    if args.plan_file == "-":
        try:
            return read_stdin_bytes(max_bytes=MAX_RECORD_BYTES).decode("utf-8")
        except (OSError, UnicodeError, ValueError):
            raise ArgumentError(
                "Plan stdin must be piped UTF-8 within the operation record size limit.",
                details={"source": "stdin", "reason": "plan_input_invalid"},
            ) from None
    return ""


def _launch_requires_settings(args: Namespace) -> bool:
    """Return automation guidance before config checks when prompting is disabled and no target is provided."""
    if (
        getattr(args, "deploy_spec_file", None) is not None
        or getattr(args, "deploy_model", None) is not None
    ):
        return True
    return sys.stdin.isatty() and not getattr(args, "no_input", False)


def _apply_summary(result: dict) -> str:
    plan_id = result["plan_id"]
    model = result.get("model") or result.get("identity") or {}
    model_name = (
        model.get("name")
        or model.get("model_name")
        or model.get("route_name")
        or str(model.get("model_id", "unknown"))
    )
    wait = result.get("wait", {})
    if result.get("phase") in {"written", "no_changes"} and "wait" not in result:
        return f"Applied existing-model plan {plan_id} for {model_name}."
    if not wait.get("requested"):
        return f"Applied deployment plan {plan_id} as model {model_name}."
    return f"Applied deployment plan {plan_id} as model {model_name} and waited for readiness."
