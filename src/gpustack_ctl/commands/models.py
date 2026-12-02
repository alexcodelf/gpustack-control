"""Model lifecycle subcommands."""

from __future__ import annotations

import inspect
import os
import sys
import threading
from argparse import ArgumentParser, Namespace
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

from ..clients.watch_stream import (
    validate_watch_arguments,
)
from ..core.errors import (
    ArgumentError,
    CLIError,
    UserActionRequiredError,
    ValidationError,
)
from ..core.exit_codes import ExitCode
from ._helpers import (
    resolve_symbol,
    run_watch_stream,
)

if TYPE_CHECKING:
    from ..core.context import CLIContext
    from ..models.model_management import ModelSelector

from ._models_parsers import register_models_subcommands

# Patchable lazy symbols for unit tests targeting gpustack_ctl.commands.models.*
WaitProgress: Any = None
download_model_logs: Any = None
follow_model_logs: Any = None
get_model_logs: Any = None
get_model_status: Any = None
load_inference_key: Any = None
load_plan_and_receipt: Any = None
load_verification_record: Any = None
resolve_model_selector: Any = None
restart_model: Any = None
run_benchmark: Any = None
run_trials: Any = None
validate_log_download_options: Any = None
wait_for_existing_model_readiness: Any = None


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    register_models_subcommands(
        subparsers,
        parents=parents,
        handlers={
            "handle_restore_verify": handle_restore_verify,
            "handle_smoke": handle_smoke,
            "handle_benchmark": handle_benchmark,
            "handle_interactive": handle_interactive,
            "handle_status": handle_status,
            "handle_list": handle_list,
            "handle_wait": handle_wait,
            "handle_scale": handle_scale,
            "handle_update": handle_update,
            "handle_restart": handle_restart,
            "handle_stop": handle_stop,
            "handle_delete": handle_delete,
            "handle_logs": handle_logs,
        },
        interactive_requires_settings=_interactive_requires_settings,
    )


def validate_snapshot_create_arguments(args: Namespace) -> None:
    if not args.route and args.model_id is None:
        raise ArgumentError("Specify ROUTE, --route, or --model-id.")


def handle_restore_verify(args: Namespace, context: CLIContext) -> dict:
    from ..core.context import environment_identity
    from ..models.restoration_verification import verify_restoration
    from ..output import render_success
    from ..runtime.operation_records import private_result_file, write_operation_result

    plan_receipt_loader = resolve_symbol(
        load_plan_and_receipt, "..runtime.operation_records", "load_plan_and_receipt"
    )
    key_loader = resolve_symbol(
        load_inference_key, "..inference.inference_smoke", "load_inference_key"
    )
    wait_progress_cls = resolve_symbol(
        WaitProgress, "..models.observation_output", "WaitProgress"
    )
    with private_result_file(args.result_file) as stream:
        plan, receipt = plan_receipt_loader(
            args.plan_file,
            args.apply_result_file,
            linked_receipt_file=args.receipt_file,
        )
        key, _ = key_loader(
            use_stdin=args.api_key_stdin,
            key_file=args.api_key_file,
        )
        try:
            with wait_progress_cls(
                args.progress,
                pretty=context.pretty,
                identity=environment_identity(context.settings),
                label="restore",
            ) as progress:
                result, warnings = verify_restoration(
                    context.client_builder(context.settings),
                    plan=plan,
                    applied_result=receipt,
                    management_base_url=context.settings.gpustack_url or "",
                    inference_api_key=key,
                    wait_timeout_seconds=args.wait_timeout,
                    wait_interval_seconds=args.wait_interval,
                    smoke_timeout_seconds=args.smoke_timeout,
                    smoke_max_tokens=args.smoke_max_tokens,
                    rollout_file=args.rollout_file,
                    progress_callback=progress,
                )
        except KeyboardInterrupt:
            raise UserActionRequiredError(
                "Restoration verification was interrupted; no deployment write was performed.",
                details={
                    "reason": "restore_verification_interrupted",
                    "plan_id": plan.get("plan_id"),
                    "remote_write": False,
                },
            ) from None
        except CLIError as exc:
            exc.details.setdefault("plan_id", plan.get("plan_id"))
            exc.details.setdefault("remote_write", False)
            raise
        payload = render_success(
            summary="Restoration verified: persisted configuration, replacement instances, explicit vLLM parameters and inference match.",
            data=result,
            warnings=warnings,
        )
        write_operation_result(stream, payload)
        return payload


def handle_smoke(args: Namespace, context: CLIContext) -> dict:
    from ..core.redaction import scrub_public_text
    from ..inference.inference_smoke import run_inference_smoke
    from ..output import render_success

    key_loader = resolve_symbol(
        load_inference_key, "..inference.inference_smoke", "load_inference_key"
    )
    key, key_source = key_loader(
        use_stdin=args.api_key_stdin,
        key_file=args.api_key_file,
    )
    result, warnings = run_inference_smoke(
        context.client_builder(context.settings),
        management_base_url=context.settings.gpustack_url or "",
        route_name=args.route,
        api_key=key,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        timeout_seconds=args.timeout,
        stream=args.stream,
        max_response_bytes=args.max_response_bytes,
    )
    result["credential_source"] = key_source
    return render_success(
        summary=f"Inference smoke succeeded for route {scrub_public_text(args.route)}.",
        data=result,
        warnings=warnings,
    )


def handle_benchmark(args: Namespace, context: CLIContext) -> dict:
    """Check the destination before measurement and never discard an observed report."""
    from ..runtime.operation_records import reserve_result_file, write_result_document

    if args.result_file and Path(args.result_file).expanduser().exists():
        raise ValidationError(
            "Benchmark result already exists; choose a new result path.",
            details={"reason": "result_exists"},
        )
    # The diagnostic check above is not the guard: exclusive creation below closes the race.
    with reserve_result_file(args.result_file, create_parents=True) as stream:
        try:
            payload = _run_benchmark_command(args, context)
        except CLIError as exc:
            if exc.data:
                try:
                    write_result_document(
                        stream, exc.data, evidence=exc.data, warnings=exc.warnings
                    )
                except CLIError as save_error:
                    exc.details["result_file_error"] = save_error.details
            elif (
                stream is not None
                and not stream.replaced
                and not exc.details.get("request_count")
                and not exc.details.get("remote_consumption_unknown", False)
            ):
                with suppress(OSError):
                    os.unlink(stream.path)
            raise
        report = payload["data"]
        write_result_document(
            stream, report, evidence=report, warnings=payload["warnings"]
        )
    if args.result_file:
        report["result_file"] = str(Path(args.result_file).expanduser())
    return payload


def validate_benchmark_arguments(args: Namespace) -> None:
    evidence = args.snapshot_file or args.runtime_plan_file or args.runtime_receipt_file
    if args.allow_sample_failures and not evidence:
        raise ValidationError(
            "--allow-sample-failures requires runtime evidence and repeated trials."
        )
    if args.runtime_receipt_file and args.apply_result_file:
        raise ArgumentError(
            "--runtime-receipt-file cannot be combined with --apply-result-file."
        )
    if bool(args.runtime_plan_file) != bool(args.apply_result_file) or (
        args.snapshot_file and args.rollout_file
    ):
        raise ValidationError(
            "A runtime plan requires its apply receipt; a snapshot takes no rollout."
        )
    if evidence and not 2 <= args.trials <= 10:
        raise ValidationError(
            "Runtime-attributed measurement requires an explicit --trials count from 2 to 10; no requests were sent.",
            details={"reason": "trials_count_required"},
        )
    if not evidence and args.trials != 1:
        raise ValidationError(
            "--trials requires --snapshot-file, --runtime-plan-file with its receipt, or --runtime-receipt-file."
        )
    if not evidence and (args.apply_result_file or args.rollout_file):
        raise ValidationError("Runtime receipts require --runtime-plan-file.")
    if not args.route and not evidence:
        raise ArgumentError(
            "Specify ROUTE or --route for route-only measurement; runtime evidence can supply the route."
        )


def _benchmark_sample_errors(result: dict) -> list[dict]:
    """Surface the first few sample failures inside the error itself.

    The full report stays in `data`; this keeps the common case diagnosable from
    the error alone, without reading a large payload to find one message.
    """
    entries = result.get("errors") or []
    return entries[:3]


def _benchmark_phase(message: str) -> str:
    """Map benchmark progress text to a concise stage slug for WaitProgress."""
    lower = message.strip().lower()
    prefix = ""
    if lower.startswith("trial ") and ":" in lower:
        trial_part, _, rest = lower.partition(":")
        tokens = trial_part.split()
        trial_token = tokens[1].split("/")[0] if len(tokens) > 1 else ""
        if trial_token.isdigit():
            prefix = f"trial-{trial_token}-"
        lower = rest.strip()
    for keyword, label in (
        ("observing runtime", "observing"),
        ("measuring runtime", "measuring"),
        ("verifying post-trial", "post-trial"),
        ("inspecting", "inspecting"),
        ("warmup", "warmup"),
        ("benchmarking", "benchmarking"),
        ("verifying", "verifying"),
    ):
        if lower.startswith(keyword):
            return f"{prefix}{label}"
    slug = "-".join(lower.split()[:2]).strip(":") or "running"
    return f"{prefix}{slug}"


def _benchmark_progress_callback(progress: Any) -> Callable[[str], None]:
    """Build an on_progress callback forwarding status messages into WaitProgress."""
    started = perf_counter()

    def _emit(message: str) -> None:
        progress(
            {
                "phase": _benchmark_phase(message),
                "elapsed_seconds": perf_counter() - started,
                "message": message,
            }
        )

    return _emit


def _run_benchmark_command(args: Namespace, context: CLIContext) -> dict:
    from ..core.context import environment_identity
    from ..core.urls import derive_public_server_base
    from ..inference.benchmark import load_prompts_file
    from ..output import render_success

    if args.snapshot_file or args.runtime_plan_file or args.runtime_receipt_file:
        return _handle_trials(args, context)
    key_loader = resolve_symbol(
        load_inference_key, "..inference.inference_smoke", "load_inference_key"
    )
    benchmark_runner = resolve_symbol(
        run_benchmark, "..inference.benchmark", "run_benchmark"
    )
    wait_progress_cls = resolve_symbol(
        WaitProgress, "..models.observation_output", "WaitProgress"
    )
    prompts, dataset_digest = load_prompts_file(args.prompts_file)
    key, key_source = key_loader(
        use_stdin=args.api_key_stdin,
        key_file=args.api_key_file,
    )
    stop_event = threading.Event()
    with wait_progress_cls(
        getattr(args, "progress", None),
        pretty=context.pretty,
        identity=environment_identity(context.settings),
        label="benchmark",
    ) as progress:
        extra_kwargs: dict[str, Any] = {}
        with suppress(TypeError, ValueError):
            if "on_progress" in inspect.signature(benchmark_runner).parameters:
                extra_kwargs["on_progress"] = _benchmark_progress_callback(progress)
        result, warnings = benchmark_runner(
            context.client_builder(context.settings),
            management_base_url=context.settings.gpustack_url or "",
            route_name=args.route,
            api_key=key,
            prompts=prompts,
            iterations=args.iterations,
            concurrency=args.concurrency,
            warmup=args.warmup,
            max_tokens=args.max_tokens,
            timeout_seconds=args.timeout,
            max_response_bytes=args.max_response_bytes,
            max_duration_seconds=args.max_duration,
            dataset_digest=dataset_digest,
            stop_event=stop_event,
            **extra_kwargs,
        )
    from ..core.redaction import scrub_public_text

    result["credential_source"] = key_source
    result["environment"] = {
        "server_url": derive_public_server_base(context.settings.gpustack_url or ""),
        "requested_organization_id": context.settings.gpustack_organization_id,
    }
    summary = (
        f"Benchmark {result['run_status']} for route {scrub_public_text(args.route)}: "
        f"{result['counts']['succeeded']}/{result['counts']['planned']} measurements succeeded."
    )
    fatal = result["run_status"] in {"aborted", "failed"}
    strict_failure = args.require_success and not result["benchmark_success"]
    if fatal or strict_failure:
        reason = result["termination_reason"]
        raise CLIError(
            code="benchmark_incomplete"
            if reason in {"user_interrupted", "deadline_exceeded"}
            else "benchmark_failed",
            message=summary,
            exit_code=ExitCode.USER_ACTION_REQUIRED
            if reason in {"user_interrupted", "deadline_exceeded"}
            else ExitCode.API_ERROR,
            details={
                "reason": reason if reason != "completed" else "sample_failures",
                "report_available": True,
                "require_success": args.require_success,
                "run_status": result["run_status"],
                "termination_reason": reason,
                "counts": result["counts"],
                "sample_errors": _benchmark_sample_errors(result),
            },
            data=result,
            warnings=warnings,
        )
    if not result["benchmark_success"]:
        warnings.append(
            {
                "code": "benchmark_sample_failures",
                "message": "Report contains failed samples; use --require-success for a strict gate.",
            }
        )
    return render_success(summary=summary, data=result, warnings=warnings)


def _handle_trials(args: Namespace, context: CLIContext) -> dict:
    from ..core.context import environment_identity
    from ..deploy.planner.contracts import extract_plan_document
    from ..inference.benchmark import load_prompts_file
    from ..models.configuration_snapshot import validate_snapshot
    from ..output import render_success
    from ..runtime.operation_records import extract_apply_receipt

    record_loader = resolve_symbol(
        load_verification_record,
        "..runtime.operation_records",
        "load_verification_record",
    )
    plan_receipt_loader = resolve_symbol(
        load_plan_and_receipt, "..runtime.operation_records", "load_plan_and_receipt"
    )
    key_loader = resolve_symbol(
        load_inference_key, "..inference.inference_smoke", "load_inference_key"
    )
    trials_runner = resolve_symbol(
        run_trials, "..inference.trial_measurement", "run_trials"
    )
    wait_progress_cls = resolve_symbol(
        WaitProgress, "..models.observation_output", "WaitProgress"
    )
    snapshot = (
        record_loader(args.snapshot_file, require_private=True)
        if args.snapshot_file
        else None
    )
    plan = (
        extract_plan_document(
            record_loader(args.runtime_plan_file, require_private=True)
        )
        if args.runtime_plan_file
        else None
    )
    receipt = (
        record_loader(args.apply_result_file, require_private=True)
        if args.apply_result_file
        else None
    )
    if receipt is not None:
        receipt = extract_apply_receipt(receipt)
    if args.runtime_receipt_file:
        plan, receipt = plan_receipt_loader(
            None, None, linked_receipt_file=args.runtime_receipt_file
        )
    route_name = args.route
    if route_name is None:
        if snapshot is not None:
            validate_snapshot(snapshot)
        identity = (
            snapshot.get("identity")
            if snapshot is not None
            else plan.get("target_identity")
        )
        if not isinstance(identity, dict):
            raise ValidationError("Runtime evidence is missing its route identity.")
        route_name = identity.get("effective_name") or identity.get("route_name")
        if not isinstance(route_name, str) or not route_name:
            raise ValidationError("Runtime evidence is missing its route name.")
    prompts, digest = load_prompts_file(args.prompts_file)
    key = key_loader(
        use_stdin=args.api_key_stdin,
        key_file=args.api_key_file,
    )[0]
    with wait_progress_cls(
        getattr(args, "progress", None),
        pretty=context.pretty,
        identity=environment_identity(context.settings),
        label="benchmark",
    ) as progress:
        extra_kwargs: dict[str, Any] = {}
        with suppress(TypeError, ValueError):
            if "on_progress" in inspect.signature(trials_runner).parameters:
                extra_kwargs["on_progress"] = _benchmark_progress_callback(progress)
        result, warnings = trials_runner(
            context.client_builder(context.settings),
            snapshot=snapshot,
            plan=plan,
            receipt=receipt,
            rollout_file=args.rollout_file,
            trials=args.trials,
            trial_seconds=args.trial_seconds,
            cache_policy=args.cache_policy,
            allow_sample_failures=args.allow_sample_failures,
            management_base_url=context.settings.gpustack_url or "",
            route_name=route_name,
            api_key=key,
            prompts=prompts,
            iterations=args.iterations,
            concurrency=args.concurrency,
            warmup=args.warmup,
            max_tokens=args.max_tokens,
            timeout_seconds=args.timeout,
            max_response_bytes=args.max_response_bytes,
            max_duration_seconds=args.max_duration,
            dataset_digest=digest,
            **extra_kwargs,
        )
    if args.require_success and not result["trial_success"]:
        raise CLIError(
            code="benchmark_failed",
            message="Measurement is complete but contains failed samples.",
            exit_code=ExitCode.API_ERROR,
            details={"reason": "sample_failures", "report_available": True},
            data=result,
            warnings=warnings,
        )
    if not result["trial_success"]:
        warnings.append(
            {
                "code": "measurement_contains_failures",
                "message": "Measurement is valid; failed requests still count against business objectives.",
            }
        )
    return render_success(
        summary="Repeated trials completed; attribution is not a performance improvement claim.",
        data=result,
        warnings=warnings,
    )


def _interactive_requires_settings(args: Namespace) -> bool:
    return True


def handle_interactive(args: Namespace, context: CLIContext) -> dict | None:
    from ..core.context import environment_identity, follow_up_prefix
    from ..models.interactive_models import observe_interactively
    from ..output import render_success

    if not sys.stdin.isatty() or getattr(args, "no_input", False):
        return handle_list(args, context)
    result, warnings = observe_interactively(
        context.client_builder(context.settings),
        stdin=sys.stdin,
        stderr=sys.stderr,
        management_base_url=context.settings.gpustack_url or "",
        environment=environment_identity(context.settings),
        command_prefix=follow_up_prefix(args, context.settings),
    )
    _add_runtime_identity(result, context)
    return render_success(
        summary=f"Observed {result['task']} for model ID {result['selection']['model_id']}.",
        data=result,
        warnings=warnings,
    )


def handle_status(args: Namespace, context: CLIContext) -> dict:
    from ..core.redaction import scrub_public_text
    from ..output import render_success

    status_loader = resolve_symbol(
        get_model_status, "..models.model_management", "get_model_status"
    )
    client = context.client_builder(context.settings)
    result, warnings = status_loader(client, selector=_selector(args))
    _add_runtime_identity(result, context)
    model = result["model"]
    summary = (
        f"Model {scrub_public_text(model['name'])} is {result['lifecycle_state']} "
        f"({model.get('ready_replicas')}/{model.get('replicas')} ready replicas)."
    )
    return render_success(summary=summary, data=result, warnings=warnings)


def handle_list(args: Namespace, context: CLIContext) -> dict | None:
    from ..core.control_input import validate_sort_by
    from ..models.model_observation import (
        MODEL_SORTABLE_FIELDS,
        list_deployed_models,
        watch_models,
    )
    from ..output import render_success

    output_mode = getattr(context, "output", None) or (
        "pretty" if context.pretty else "json"
    )
    validate_watch_arguments(args, output_mode=output_mode)
    sort_by = validate_sort_by(
        getattr(args, "sort_by", None),
        allowed_fields=MODEL_SORTABLE_FIELDS,
        resource_label="models",
    )
    client = context.client_builder(context.settings)
    if getattr(args, "watch", False):
        run_watch_stream(
            args,
            output_mode=output_mode,
            runner=lambda events: watch_models(
                client,
                events=events,
                search=getattr(args, "search", None),
                state=getattr(args, "state", None),
                cluster_id=getattr(args, "cluster_id", None),
                backend=getattr(args, "backend", None),
                categories=getattr(args, "categories", None),
                limit=getattr(args, "limit", 200),
                sort_by=sort_by,
                watch_timeout=getattr(args, "watch_timeout", 60.0),
                max_events=getattr(args, "max_events", None),
            ),
        )
        return None
    result, warnings = list_deployed_models(
        client,
        search=getattr(args, "search", None),
        state=getattr(args, "state", None),
        cluster_id=getattr(args, "cluster_id", None),
        backend=getattr(args, "backend", None),
        categories=getattr(args, "categories", None),
        limit=getattr(args, "limit", 200),
        sort_by=sort_by,
    )
    return render_success(
        summary=f"Listed {result['count']} deployed model(s).",
        data=result,
        warnings=warnings,
    )


def handle_wait(args: Namespace, context: CLIContext) -> dict:
    from ..core.context import environment_identity
    from ..core.read_deadline import validate_read_deadline_runtime
    from ..deploy.deployment_readiness import validate_wait_options
    from ..output import render_success
    from ..resources.route_identity import resolve_route_identity

    selector_resolver = resolve_symbol(
        resolve_model_selector, "..models.model_management", "resolve_model_selector"
    )
    wait_progress_cls = resolve_symbol(
        WaitProgress, "..models.observation_output", "WaitProgress"
    )
    readiness_waiter = resolve_symbol(
        wait_for_existing_model_readiness,
        "..deploy.deployment_readiness",
        "wait_for_existing_model_readiness",
    )

    validate_read_deadline_runtime()
    selector = _selector(args)
    validate_wait_options(
        wait_timeout_seconds=args.wait_timeout,
        wait_interval_seconds=args.wait_interval,
    )
    try:
        client = context.client_builder(context.settings)
        model, selector_warnings = selector_resolver(client, selector)
        expected_route_id = None
        if selector.route:
            selected_route, _ = resolve_route_identity(client, selector.route)
            expected_route_id = selected_route["id"]
        with wait_progress_cls(
            args.progress,
            pretty=context.pretty,
            identity=environment_identity(context.settings),
            label="wait",
        ) as progress:
            result, wait_warnings = readiness_waiter(
                client,
                initial_model=model,
                default_route_name=selector.route,
                timeout_seconds=args.wait_timeout,
                interval_seconds=args.wait_interval,
                expected_route_id=expected_route_id,
                progress_callback=progress,
            )
    except KeyboardInterrupt as exc:
        selector_flag, selector_value = _selector_argument(selector)
        raise UserActionRequiredError(
            "Model readiness wait was interrupted; the deployment was not changed.",
            details={
                "reason": "wait_interrupted",
                "selector": {
                    "id": selector.model_id,
                    "name": selector.name,
                    "route": selector.route,
                },
                "suggested_commands": [
                    f"gpustackctl models status {selector_flag} {selector_value}",
                    f"gpustackctl models logs {selector_flag} {selector_value}",
                ],
            },
        ) from exc
    from ..core.redaction import scrub_public_text

    warnings = [*selector_warnings, *wait_warnings]
    model = result["model"]
    _add_runtime_identity(result, context)
    model_label = scrub_public_text(model.get("name") or model.get("id"))
    return render_success(
        summary=f"Model {model_label} is ready.",
        data=result,
        warnings=warnings,
    )


def handle_scale(args: Namespace, context: CLIContext) -> dict:
    from ..core.redaction import scrub_public_text
    from ..models.model_management import scale_model
    from ..output import render_success

    dry_run = bool(getattr(args, "dry_run", False))
    client = context.client_builder(context.settings)
    result, warnings = scale_model(
        client, selector=_selector(args), replicas=args.replicas, dry_run=dry_run
    )
    model_name = scrub_public_text(result["model_after"]["name"])
    summary = (
        f"Dry-run preview for scaling model {model_name} to replicas={result['model_after']['replicas']}; no changes were written."
        if dry_run
        else f"Saved desired replicas={result['model_after']['replicas']} for model {model_name}; instance convergence is not verified."
    )
    return render_success(
        summary=summary,
        data=result,
        warnings=warnings,
    )


def handle_update(args: Namespace, context: CLIContext) -> dict:
    from ..core.read_deadline import validate_read_deadline_runtime
    from ..core.update_summary import describe_update_changes
    from ..deploy.deployment_readiness import validate_wait_options
    from ..models.model_management import update_model
    from ..models.model_update_cli import build_model_update_request
    from ..output import render_success

    dry_run = bool(getattr(args, "dry_run", False))
    wait_requested = bool(getattr(args, "wait", False))
    if dry_run and wait_requested:
        raise ValidationError(
            "--dry-run cannot be combined with --wait; no write is submitted.",
            details={
                "reason": "dry_run_conflicts_with_wait",
                "request_outcome": "not_sent",
            },
        )
    request = build_model_update_request(args)
    if wait_requested:
        validate_read_deadline_runtime()
        validate_wait_options(
            wait_timeout_seconds=args.wait_timeout,
            wait_interval_seconds=args.wait_interval,
        )
        desired_replicas = request.all_values().get("replicas")
        if desired_replicas == 0 and not isinstance(desired_replicas, bool):
            raise ValidationError(
                "Cannot wait for readiness when desired replicas is 0.",
                details={"reason": "wait_requires_positive_replicas"},
            )
    client = context.client_builder(context.settings)
    selector = _selector(args)
    result, warnings = update_model(
        client,
        selector=selector,
        request=request,
        dry_run=dry_run,
    )
    if wait_requested:
        wait_data, wait_warnings = _wait_for_updated_model(
            args,
            context,
            client=client,
            selector=selector,
            result=result,
            warnings=warnings,
        )
        warnings = [*warnings, *wait_warnings]
        result["wait"] = {
            "requested": True,
            "ready": True,
            "readiness": wait_data,
        }

    from ..core.redaction import scrub_public_text

    summary = result.get("change_summary")
    described = scrub_public_text(
        describe_update_changes(summary)
        if summary is not None
        else ", ".join(result["changed_fields"])
    )
    model_name = scrub_public_text(result["model_after"]["name"])
    if dry_run:
        message = f"Dry-run preview for model {model_name}; no changes were written."
    elif wait_requested:
        message = (
            f"Updated model {model_name} ({described}) "
            "and observed readiness; runtime activation is not verified."
        )
    else:
        message = f"Updated model {model_name} ({described})."
    return render_success(
        summary=message,
        data=result,
        warnings=warnings,
    )


def _wait_for_updated_model(
    args: Namespace,
    context: CLIContext,
    *,
    client: Any,
    selector: ModelSelector,
    result: dict[str, Any],
    warnings: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Poll readiness after an update write while preserving the write receipt on failure."""
    after_replicas = result["model_after"].get("replicas")
    if (
        not isinstance(after_replicas, int)
        or isinstance(after_replicas, bool)
        or after_replicas <= 0
    ):
        error = ValidationError(
            "Cannot wait for readiness when desired replicas is 0.",
            details={
                "request_outcome": "succeeded",
                "write_performed": True,
                "reason": "wait_requires_positive_replicas",
            },
        )
        error.data = result
        error.warnings = list(warnings)
        raise error

    from ..core.context import environment_identity
    from ..resources.route_identity import resolve_route_identity

    wait_progress_cls = resolve_symbol(
        WaitProgress, "..models.observation_output", "WaitProgress"
    )
    readiness_waiter = resolve_symbol(
        wait_for_existing_model_readiness,
        "..deploy.deployment_readiness",
        "wait_for_existing_model_readiness",
    )

    with wait_progress_cls(
        getattr(args, "progress", None),
        pretty=context.pretty,
        identity=environment_identity(context.settings),
        label="wait",
    ) as progress:
        try:
            expected_route_id = None
            if selector.route:
                selected_route, _ = resolve_route_identity(client, selector.route)
                expected_route_id = selected_route["id"]
            return readiness_waiter(
                client,
                initial_model=result["model_after"],
                default_route_name=selector.route,
                timeout_seconds=args.wait_timeout,
                interval_seconds=args.wait_interval,
                expected_route_id=expected_route_id,
                progress_callback=progress,
            )
        except KeyboardInterrupt as exc:
            raise _interrupted_update_wait_error(
                result=result, warnings=warnings
            ) from exc
        except CLIError as exc:
            exc.data = {**result, "wait": {"requested": True, "ready": False}}
            if "phase" in exc.details and exc.details["phase"] != "readiness":
                exc.details["readiness_phase"] = exc.details["phase"]
            exc.details.update(
                request_outcome="succeeded",
                write_performed=True,
                phase="readiness",
            )
            if warnings:
                exc.warnings = [*warnings, *exc.warnings]
            raise


def _interrupted_update_wait_error(
    *, result: dict[str, Any], warnings: list[dict[str, Any]]
) -> UserActionRequiredError:
    """Retain the saved model-update receipt when readiness polling is interrupted."""
    model_id = result["model_after"].get("id")
    details: dict[str, Any] = {
        "reason": "wait_interrupted",
        "request_outcome": "succeeded",
        "write_performed": True,
        "phase": "readiness",
    }
    if model_id is not None:
        details["model_id"] = model_id
        details["suggested_commands"] = [
            f"gpustackctl models status --id {model_id}",
            f"gpustackctl models wait --id {model_id}",
        ]
    error = UserActionRequiredError(
        "Model update succeeded, but readiness wait was interrupted.",
        details=details,
    )
    error.data = {**result, "wait": {"requested": True, "ready": False}}
    error.warnings = list(warnings)
    return error


def handle_restart(args: Namespace, context: CLIContext) -> dict:
    """Reserve a receipt before sending any restart request."""
    from ..runtime.operation_records import private_result_file, write_operation_result

    dry_run = bool(getattr(args, "dry_run", False))
    with private_result_file(
        None if dry_run else getattr(args, "result_file", None)
    ) as stream:
        payload = _run_restart(args, context)
        write_operation_result(stream, payload)
        return payload


def _run_restart(args: Namespace, context: CLIContext) -> dict:
    """Run the model-owned restart workflow and render its result."""
    from ..core.context import environment_identity
    from ..core.read_deadline import validate_read_deadline_runtime
    from ..deploy.deployment_readiness import validate_wait_options
    from ..output import render_success

    dry_run = bool(getattr(args, "dry_run", False))
    wait_progress_cls = resolve_symbol(
        WaitProgress, "..models.observation_output", "WaitProgress"
    )
    restart_fn = resolve_symbol(
        restart_model, "..models.model_management", "restart_model"
    )

    validate_read_deadline_runtime()
    validate_wait_options(
        wait_timeout_seconds=args.wait_timeout,
        wait_interval_seconds=args.wait_interval,
    )
    client = context.client_builder(context.settings)
    if dry_run:
        kwargs: dict[str, Any] = {
            "selector": _selector(args),
            "wait_timeout_seconds": args.wait_timeout,
            "wait_interval_seconds": args.wait_interval,
            "progress_callback": None,
            "dry_run": True,
        }
        data, warnings = restart_fn(client, **kwargs)
    else:
        with wait_progress_cls(
            args.progress,
            pretty=context.pretty,
            identity=environment_identity(context.settings),
            label="restart",
        ) as progress:
            data, warnings = restart_fn(
                client,
                selector=_selector(args),
                wait_timeout_seconds=args.wait_timeout,
                wait_interval_seconds=args.wait_interval,
                progress_callback=progress,
            )

    from ..core.redaction import scrub_public_text

    restart = data["restart"]
    if dry_run:
        name = scrub_public_text(restart.get("model_name") or restart["model_id"])
        summary = (
            f"Dry-run preview for restarting model {name}; no changes were written."
        )
    elif restart.get("mode") == "native":
        name = scrub_public_text(restart.get("model_name") or restart["model_id"])
        summary = (
            f"Restarted model {name} and verified replacement readiness."
            if restart["response"]["restarted"]
            else f"Server reported no instances to restart for model {name}; no restart performed."
        )
    else:
        name = scrub_public_text(restart["resumed"]["model_after"]["name"])
        summary = f"Restarted model {name} to replicas={restart['previous_replicas']} and observed readiness."
    return render_success(
        summary=summary,
        data=data,
        warnings=warnings,
    )


def handle_stop(args: Namespace, context: CLIContext) -> dict:
    from ..core.redaction import scrub_public_text
    from ..models.model_management import stop_model
    from ..output import render_success

    dry_run = bool(getattr(args, "dry_run", False))
    client = context.client_builder(context.settings)
    result, warnings = stop_model(client, selector=_selector(args), dry_run=dry_run)
    model_name = scrub_public_text(result["model_after"]["name"])
    summary = (
        f"Dry-run preview for stopping model {model_name}; no changes were written."
        if dry_run
        else f"Saved replicas=0 for model {model_name}; instance shutdown and memory release are not verified."
    )
    return render_success(
        summary=summary,
        data=result,
        warnings=warnings,
    )


def handle_delete(args: Namespace, context: CLIContext) -> dict:
    from ..core.redaction import scrub_public_text
    from ..models.model_management import delete_model
    from ..output import render_success

    dry_run = bool(getattr(args, "dry_run", False))
    client = context.client_builder(context.settings)
    result, warnings = delete_model(client, selector=_selector(args), dry_run=dry_run)
    model_name = scrub_public_text(result["model"]["name"])
    summary = (
        f"Dry-run preview for deleting model {model_name}; no changes were written."
        if dry_run
        else scrub_public_text(result.get("summary")) or f"Deleted model {model_name}."
    )
    return render_success(
        summary=summary,
        data=result,
        warnings=warnings,
    )


def handle_logs(args: Namespace, context: CLIContext) -> dict | None:
    from ..models.log_filter import filter_log_text, validate_grep
    from ..output import render_success

    log_options_validator = resolve_symbol(
        validate_log_download_options,
        "..models.model_logs",
        "validate_log_download_options",
    )
    if args.download_to is not None:
        log_downloader = resolve_symbol(
            download_model_logs, "..models.model_logs", "download_model_logs"
        )
        normalized_download_to, normalized_source = log_options_validator(
            download_to=args.download_to,
            source=args.source,
            worker_id=args.worker_id,
            container_name=args.container,
            previous=args.previous,
            follow=args.follow,
            grep=args.grep,
            grep_context=args.grep_context,
            offset=args.offset,
            limit=args.limit,
            tail=args.tail,
        )
        if normalized_download_to is None:
            raise ValidationError(
                "Log download destination path is required.",
                details={"reason": "invalid_download_path"},
            )
        client = context.client_builder(context.settings)
        result, warnings = log_downloader(
            client,
            selector=_selector(args),
            download_to=normalized_download_to,
            instance_id=args.instance_id,
            worker_id=args.worker_id,
            source=normalized_source,
            container_name=args.container,
            previous=args.previous,
            grep=args.grep,
            grep_context=args.grep_context,
            follow=args.follow,
        )
        from ..core.redaction import scrub_public_text

        _add_runtime_identity(result, context)
        return render_success(
            summary=(
                f"Downloaded logs for model {scrub_public_text(result['model']['name'])} "
                f"instance {scrub_public_text(result['selected_instance']['name'])} "
                f"to {scrub_public_text(result['download']['saved_to'])}."
            ),
            data=result,
            warnings=warnings,
        )
    if args.follow and args.previous:
        raise ValidationError(
            "--previous cannot be combined with --follow; GPUStack Server does not support live-following previous container logs.",
            details={"reason": "previous_follow_incompatible"},
        )
    if args.follow and (args.offset is not None or args.limit is not None):
        raise ArgumentError(
            "--offset and --limit cannot be combined with --follow.",
            details={"reason": "conflicting_log_range_options"},
        )
    if args.follow and (args.grep is not None or args.grep_context):
        raise ArgumentError(
            "--grep applies to one fetched sample; it cannot be combined with --follow.",
            details={"reason": "grep_follow_incompatible"},
        )
    _, normalized_source = log_options_validator(
        download_to=None,
        source=args.source,
        worker_id=args.worker_id,
        container_name=args.container,
        previous=args.previous,
        follow=args.follow,
        grep=args.grep,
        grep_context=args.grep_context,
        offset=args.offset,
        limit=args.limit,
        tail=args.tail,
    )
    if not args.follow:
        validate_grep(args.grep, args.grep_context)
    client = context.client_builder(context.settings)
    if args.follow:
        log_follower = resolve_symbol(
            follow_model_logs, "..models.log_follow", "follow_model_logs"
        )
        try:
            log_follower(
                client,
                selector=_selector(args),
                events=args.log_events,
                instance_id=args.instance_id,
                worker_id=args.worker_id,
                container_name=args.container,
                tail=200 if args.tail is None else args.tail,
                source=normalized_source,
                previous=args.previous,
            )
        except KeyboardInterrupt as exc:
            raise UserActionRequiredError(
                "Log following was interrupted; the deployment was not changed.",
                details={
                    "reason": "log_follow_interrupted",
                    "identity": args.log_events.identity,
                },
            ) from exc
        return None
    logs_fetcher = resolve_symbol(
        get_model_logs, "..models.model_logs", "get_model_logs"
    )
    result, warnings = logs_fetcher(
        client,
        selector=_selector(args),
        instance_id=args.instance_id,
        worker_id=args.worker_id,
        container_name=args.container,
        source=normalized_source,
        tail=args.tail,
        offset=args.offset,
        limit=args.limit,
        previous=args.previous,
    )
    if args.grep is not None or args.grep_context:
        validate_grep(args.grep, args.grep_context)
        filtered = filter_log_text(
            result["logs"]["text"],
            pattern=args.grep,
            context=args.grep_context,
        )
        result["logs"]["unfiltered_line_count"] = result["logs"]["line_count"]
        result["logs"]["text"] = filtered["text"]
        result["logs"]["line_count"] = filtered["selected_line_count"]
        result["log_filter"] = filtered
        # The analysis was computed over the unfiltered sample, so an evidence
        # line it cites may not appear in the returned text. Say so rather than
        # letting a reader treat it as a finding about the filtered lines.
        analysis = result.get("analysis")
        if isinstance(analysis, dict) and analysis:
            analysis["scope"] = {
                "basis": "unfiltered_sample",
                "total_line_count": filtered["total_line_count"],
                "note": (
                    "Analysis covers the whole fetched sample, not only the "
                    "lines the filter kept."
                ),
            }
    from ..core.redaction import scrub_public_text

    _add_runtime_identity(result, context)
    return render_success(
        summary=(
            f"Fetched logs for model {scrub_public_text(result['model']['name'])} "
            f"instance {scrub_public_text(result['selected_instance']['name'])}."
        ),
        data=result,
        warnings=warnings,
    )


def _selector(args: Namespace) -> ModelSelector:
    from ..models.model_management import ModelSelector

    return ModelSelector(
        model_id=getattr(args, "model_id", None),
        name=getattr(args, "name", None),
        route=getattr(args, "route", None),
    )


def _add_runtime_identity(result: dict[str, Any], context: CLIContext) -> None:
    from ..core.urls import derive_public_server_base

    identity = result.get("identity")
    if not isinstance(identity, dict) or context.settings is None:
        return
    url = context.settings.gpustack_url
    if url:
        identity["server_url"] = derive_public_server_base(url)
    organization_id = context.settings.gpustack_organization_id
    if organization_id is not None:
        identity.setdefault("requested_organization_id", str(organization_id))
        identity.setdefault("organization_id", str(organization_id))


def _selector_argument(selector: ModelSelector) -> tuple[str, str]:
    if selector.model_id is not None:
        return "--id", str(selector.model_id)
    if selector.name is not None:
        return "--name", selector.name
    return "--route", selector.route or ""
