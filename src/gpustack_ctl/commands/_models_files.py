"""Model snapshot, source resolution, and model-file inspection handlers."""

from __future__ import annotations

import shlex
from argparse import Namespace
from typing import TYPE_CHECKING, Any

from ..clients.watch_stream import validate_watch_arguments
from ..core.errors import CLIError, ValidationError
from ._helpers import run_watch_stream

if TYPE_CHECKING:
    from ..core.context import CLIContext


def candidate_source(candidate_id: Any) -> str | None:
    if not isinstance(candidate_id, str):
        return None
    return candidate_id.partition(":")[0] or None


def handle_snapshot_show(args: Namespace, context: CLIContext) -> dict:
    from ..models.configuration_snapshot import load_snapshot, restoration_assessment
    from ..output import render_success

    snapshot = load_snapshot(args.snapshot_file)
    return render_success(
        summary="Snapshot validated; restoration "
        + ("can be planned." if snapshot["restoration_complete"] else "is blocked."),
        data={
            "snapshot": snapshot,
            "restoration": restoration_assessment(snapshot),
            "remote_write": False,
        },
    )


def handle_snapshot_create(args: Namespace, context: CLIContext) -> dict:
    from ..core.config import resolve_state_path
    from ..models.configuration_snapshot import create_snapshot
    from ..output import render_success

    destination = resolve_state_path(
        args.save_to, category="snapshots", stem="baseline"
    )
    result, warnings = create_snapshot(
        context.client_builder(context.settings),
        route_name=args.route,
        model_id=args.model_id,
        server_url=context.settings.gpustack_url,
        organization_id=context.settings.gpustack_organization_id,
        path=destination,
        benchmark_result=args.benchmark_result,
    )
    snapshot_file = str(result["snapshot_file"])
    return render_success(
        summary="Deployment configuration snapshot saved; restoration "
        + (
            "can be planned."
            if result["snapshot"]["restoration_complete"]
            else "is blocked by missing evidence."
        ),
        data=result,
        meta={
            "suggested_commands": [
                f"gpustackctl models snapshot show {shlex.quote(snapshot_file)}"
            ]
        },
        warnings=warnings,
    )


def handle_restore(args: Namespace, context: CLIContext) -> dict:
    from ..core.config import resolve_state_path
    from ..deploy.deployment_change import build_restore_plan, save_change_plan
    from ..output import render_success

    plan, warnings = build_restore_plan(
        context.client_builder(context.settings),
        snapshot_path=args.snapshot,
        server_url=context.settings.gpustack_url,
        organization_id=context.settings.gpustack_organization_id,
        ttl_seconds=args.plan_ttl,
    )
    data: dict[str, Any] = {"plan": plan, "remote_write": False}
    saved = resolve_state_path(args.save_to, category="plans", stem="restore-plan")
    saved_plan = save_change_plan(plan, saved)
    data["plan_file"] = saved_plan
    restore_meta: dict[str, Any] = {}
    if plan.get("status") != "blocked":
        restore_meta["suggested_commands"] = [
            f"gpustackctl deploy apply -f {shlex.quote(saved_plan)} --confirm"
        ]
    return render_success(
        summary=f"Generated restoration plan {plan['plan_id']}; no remote write was performed.",
        data=data,
        meta=restore_meta,
        warnings=warnings,
    )


def handle_resolve(args: Namespace, context: CLIContext) -> dict:
    from ..core.redaction import scrub_public_text
    from ..models.model_resolution import (
        parse_resolve_sources,
        resolve_model_candidates,
    )
    from ..output import render_success

    sources = parse_resolve_sources(args.sources)
    client = context.client_builder(context.settings) if "catalog" in sources else None
    result, warnings = resolve_model_candidates(
        client,
        query=args.query,
        sources=sources,
        explicit_sources=args.sources is not None,
    )
    candidate_count = len(result["candidates"])
    query_label = scrub_public_text(result["query"])
    summary = (
        f"Resolved {candidate_count} model candidate(s) for {query_label}."
        if candidate_count
        else f"No model candidates found for {query_label}."
    )
    return render_success(summary=summary, data=result, warnings=warnings)


def handle_inspect(args: Namespace, context: CLIContext) -> dict:
    from ..core.redaction import scrub_public_text
    from ..models.model_inspection import inspect_model_profile
    from ..output import render_success

    client = None
    if candidate_source(args.candidate_id) == "catalog" or args.probe_remote:
        client = context.client_builder(context.settings)
    profile, warnings = inspect_model_profile(
        client,
        candidate_id=args.candidate_id,
        local_path=args.local_path,
        include_source_response=args.include_source_response,
        probe_remote=args.probe_remote,
    )
    reference = scrub_public_text(
        profile.get("candidate_id") or profile.get("model_id")
    )
    return render_success(
        summary=f"Inspected model reference {reference}.",
        data=profile,
        warnings=warnings,
    )


def handle_files(args: Namespace, context: CLIContext) -> dict | None:
    """List read-only GPUStack model-file records for an explicit local_path."""
    from ..clients.gpustack_adapter import adapt_client
    from ..clients.watch_stream import watch_collection
    from ..core.control_input import validate_sort_by
    from ..models.model_discovery import MODEL_FILE_SORTABLE_FIELDS
    from ..models.model_file_observation import (
        model_file_record,
        redact_model_file_changed_fields,
    )
    from ..models.model_file_usage import summarise_disk_use, summarise_file_usage
    from ..models.model_management import list_deployed_models
    from ..output import render_success

    output_mode = getattr(context, "output", None) or (
        "pretty" if context.pretty else "json"
    )
    validate_watch_arguments(args, output_mode=output_mode)
    explicit_limit = getattr(args, "limit", None)
    effective_limit = 200 if explicit_limit is None else explicit_limit
    if effective_limit < 1:
        raise ValidationError(
            "--limit must be greater than zero.", details={"limit": effective_limit}
        )
    sort_by = validate_sort_by(
        getattr(args, "sort_by", None),
        allowed_fields=MODEL_FILE_SORTABLE_FIELDS,
        resource_label="model files",
    )
    search = (getattr(args, "search", None) or "").strip() or None
    worker_id = getattr(args, "worker_id", None)
    params: dict[str, Any] = {}
    if search:
        params["search"] = search
    if worker_id is not None:
        params["worker_id"] = worker_id
    if sort_by is not None:
        params["sort_by"] = sort_by
    client = context.client_builder(context.settings)
    if getattr(args, "watch", False):
        ignored_filters: list[str] = []
        if getattr(args, "ready_only", False):
            ignored_filters.append("ready_only")
        if explicit_limit is not None:
            ignored_filters.append("limit")

        def _watch_runner(events: Any) -> dict[str, Any]:
            if ignored_filters:
                events.emit(
                    "warning",
                    {
                        "code": "watch_client_filter_ignored",
                        "message": (
                            "Client-side "
                            + ", ".join(
                                "--" + name.replace("_", "-")
                                for name in ignored_filters
                            )
                            + " is not applied to server watch streams."
                        ),
                        "details": {"client_side_filters": ignored_filters},
                    },
                )
            return watch_collection(
                client,
                "/v2/model-files",
                params=params or None,
                resource_name="model file",
                scrub_item=model_file_record,
                scrub_changed=redact_model_file_changed_fields,
                watch_timeout=getattr(args, "watch_timeout", 60.0),
                max_events=getattr(args, "max_events", None),
                events=events,
            )

        run_watch_stream(args, output_mode=output_mode, runner=_watch_runner)
        return None

    items = adapt_client(client).list_items_json(
        "model_files",
        resource_name="model_files",
        params=params or None,
        paginate=True,
    )
    records = [model_file_record(item) for item in items]
    if args.ready_only:
        records = [item for item in records if item.get("ready") is True]
    matching_count = len(records)
    records = records[:effective_limit]
    warnings = []
    visible_models = None
    if records:
        from ..core.read_deadline import ReadDeadlineExpired, bounded_read

        try:
            models, warnings = bounded_read(
                5.0,
                lambda: list_deployed_models(client),
            )
            visible_models = models["models"]
        except (CLIError, ReadDeadlineExpired):
            warnings = [
                {
                    "code": "model_file_references_unavailable",
                    "message": "Model references could not be observed; file records remain available.",
                    "details": {"reference_status": "unknown"},
                }
            ]
    annotated = summarise_file_usage(records, visible_models)
    filters_payload: dict[str, Any] = {
        "search": search,
        "worker_id": worker_id,
        "limit": effective_limit,
    }
    if sort_by is not None:
        filters_payload["sort_by"] = sort_by
    return render_success(
        summary=f"Listed {len(records)} GPUStack model file(s); references concern visible models only.",
        data={
            "items": annotated,
            "count": len(annotated),
            "ready_only": args.ready_only,
            "matching_count": matching_count,
            "truncated": matching_count > len(records),
            "filters": filters_payload,
            "disk_use": summarise_disk_use(annotated),
        },
        warnings=warnings,
    )


def handle_file_reset(args: Namespace, context: CLIContext) -> dict:
    """Reset one non-ready model file download."""
    from ..models.model_observation import reset_model_file
    from ..output import render_success

    dry_run = bool(getattr(args, "dry_run", False))
    client = context.client_builder(context.settings)
    result = reset_model_file(
        client,
        file_id=args.id,
        yes=bool(getattr(args, "yes", False)),
        dry_run=dry_run,
        url=context.settings.gpustack_url or "",
    )
    resource = (
        result.get("resource") if isinstance(result.get("resource"), dict) else {}
    )
    state_text = resource.get("state") or "unknown"
    summary = (
        f"Dry-run preview for resetting model file {args.id} (state={state_text}); no changes were written."
        if dry_run
        else f"Reset model file {args.id} (state={state_text})."
    )
    warnings: list[dict[str, Any]] = []
    if dry_run and result.get("preflight_blocker") == "model_file_already_ready":
        from ..core.issues import render_issue

        warnings.append(
            render_issue(
                code="model_file_already_ready",
                message=f"Model file {args.id} is already ready; an actual reset would be refused.",
                details={"id": args.id, "state": state_text},
            )
        )
    return render_success(
        summary=summary,
        data=result,
        warnings=warnings or None,
    )


def handle_file_get(args: Namespace, context: CLIContext) -> dict:
    """Inspect one model-file record by positive ID."""
    from ..models.model_file_management import get_model_file
    from ..output import render_success

    client = context.client_builder(context.settings)
    result = get_model_file(client, file_id=args.id)
    return render_success(
        summary=f"Retrieved model file {args.id}.",
        data=result,
    )
