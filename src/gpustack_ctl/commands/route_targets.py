from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..core.control_input import (
    positive_id,
    register_dry_run_option,
    register_resource_id,
    register_write_confirmation,
)
from ..core.read_deadline import register_read_timeout

if TYPE_CHECKING:
    from ..core.context import CLIContext


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    parser = subparsers.add_parser(
        "route-targets", help="Manage route targets.", parents=list(parents)
    )

    children = parser.add_subparsers(dest="subcommand", required=True)
    p = children.add_parser(
        "list", help="List route-to-model or provider bindings.", parents=list(parents)
    )
    p.add_argument("--route-id", type=positive_id)
    p.add_argument("--route-name", help="Filter targets by owning route name.")
    p.add_argument("--model-id", type=positive_id, help="Filter targets by model ID.")
    p.add_argument(
        "--provider-id", type=positive_id, help="Filter targets by model provider ID."
    )
    p.add_argument("--name", help="Server-side exact route target name filter.")
    p.add_argument(
        "--search", help="Server-side search filter over route target names."
    )
    p.add_argument(
        "--sort-by",
        metavar="FIELDS",
        help="Comma-separated sort fields with optional leading '-' for descending order.",
    )
    register_read_timeout(p)
    p.set_defaults(handler=handle_list, requires_settings=True)
    p = children.add_parser(
        "get", help="Read one route target binding.", parents=list(parents)
    )
    register_resource_id(p)
    register_read_timeout(p)
    p.set_defaults(handler=handle_get, requires_settings=True)
    p = children.add_parser(
        "update",
        help="Update a target's model, provider, overridden model name, weight, or concurrency limit.",
        parents=list(parents),
    )
    register_resource_id(p)
    p.add_argument("--route-id", type=positive_id)
    target_ref = p.add_mutually_exclusive_group()
    target_ref.add_argument("--model-id", type=positive_id)
    target_ref.add_argument("--provider-id", type=positive_id)
    overridden_group = p.add_mutually_exclusive_group()
    overridden_group.add_argument("--overridden-model-name")
    overridden_group.add_argument(
        "--clear-overridden-model-name",
        action="store_true",
        help="Clear overridden_model_name on the target.",
    )
    p.add_argument("--weight", type=int)
    concurrency_group = p.add_mutually_exclusive_group()
    concurrency_group.add_argument("--max-running-requests", type=int)
    concurrency_group.add_argument(
        "--clear-max-running-requests",
        action="store_true",
        help="Clear max_running_requests on the target.",
    )
    register_dry_run_option(p)
    register_write_confirmation(p)
    p.set_defaults(handler=handle_update, requires_settings=True)
    p = children.add_parser(
        "delete",
        help="Remove a target binding; this can interrupt route traffic.",
        parents=list(parents),
    )
    register_resource_id(p)
    p.add_argument("--route-id", type=positive_id)
    register_dry_run_option(p)
    register_write_confirmation(p)
    p.set_defaults(handler=handle_delete, requires_settings=True)
    p = children.add_parser(
        "set-fallback",
        help="Set or clear a target's error-status fallback assignment.",
        parents=list(parents),
    )
    register_resource_id(p)
    fallback = p.add_mutually_exclusive_group(required=True)
    fallback.add_argument("--status-code", action="append", choices=("4xx", "5xx"))
    fallback.add_argument(
        "--clear", action="store_true", help="Remove this target's fallback assignment."
    )
    register_dry_run_option(p)
    register_write_confirmation(p)
    p.set_defaults(
        handler=handle_fallback,
        requires_settings=True,
    )


def handle_list(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.route_target_management import list_targets

    client = context.client_builder(context.settings)
    return render_success(
        summary="Listed route targets.",
        data=list_targets(
            client,
            route_id=args.route_id,
            route_name=getattr(args, "route_name", None),
            model_id=getattr(args, "model_id", None),
            provider_id=getattr(args, "provider_id", None),
            name=getattr(args, "name", None),
            search=getattr(args, "search", None),
            sort_by=getattr(args, "sort_by", None),
        ),
    )


def handle_get(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.route_target_management import get_target

    return render_success(
        summary=f"Retrieved route target {args.id}.",
        data={
            "resource": get_target(context.client_builder(context.settings), args.id)
        },
    )


def handle_update(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..core.errors import ArgumentError
    from ..output import render_success
    from ..resources.route_target_management import update_target

    dry_run = bool(getattr(args, "dry_run", False))
    yes = bool(getattr(args, "yes", False))
    model_id = getattr(args, "model_id", None)
    provider_id = getattr(args, "provider_id", None)
    overridden_model_name = getattr(args, "overridden_model_name", None)
    clear_overridden_model_name = bool(
        getattr(args, "clear_overridden_model_name", False)
    )
    weight = getattr(args, "weight", None)
    max_running_requests = getattr(args, "max_running_requests", None)
    clear_max_running_requests = bool(
        getattr(args, "clear_max_running_requests", False)
    )
    if model_id is not None and provider_id is not None:
        raise ArgumentError("Choose either --model-id or --provider-id, not both.")
    if overridden_model_name is not None and clear_overridden_model_name:
        raise ArgumentError(
            "Choose either --overridden-model-name or --clear-overridden-model-name, not both."
        )
    if max_running_requests is not None and clear_max_running_requests:
        raise ArgumentError(
            "Choose either --max-running-requests or --clear-max-running-requests, not both."
        )
    payload: dict[str, Any] = {}
    if model_id is not None:
        payload["model_id"] = model_id
    if provider_id is not None:
        payload["provider_id"] = provider_id
    if overridden_model_name is not None:
        payload["overridden_model_name"] = overridden_model_name
    elif clear_overridden_model_name:
        payload["overridden_model_name"] = None
    if weight is not None:
        payload["weight"] = weight
    if max_running_requests is not None:
        payload["max_running_requests"] = max_running_requests
    elif clear_max_running_requests:
        payload["max_running_requests"] = None
    result = update_target(
        context.client_builder(context.settings),
        args.id,
        payload,
        yes,
        route_id=args.route_id,
        url=context.settings.gpustack_url or "",
        dry_run=dry_run,
    )
    summary = (
        f"Dry-run preview for route target {args.id}; no changes were written."
        if dry_run
        else f"No changes required for route target {args.id}."
        if result["phase"] == "no_changes"
        else f"Updated and verified route target {args.id}."
    )
    return render_success(summary=summary, data=result)


def handle_delete(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..core.errors import UserActionRequiredError
    from ..output import render_success
    from ..resources.route_target_management import delete_target, get_target

    dry_run = bool(getattr(args, "dry_run", False))
    yes = bool(getattr(args, "yes", False))
    if not dry_run and not yes:
        raise UserActionRequiredError("Route target deletion requires --yes.")
    client = context.client_builder(context.settings)
    if args.route_id is not None:
        target = get_target(client, args.id)
        if int(target.get("route_id", -1)) != args.route_id:
            from ..core.errors import ValidationError

            raise ValidationError("route target does not belong to the specified route")
    result = delete_target(client, args.id, yes, dry_run=dry_run)
    if dry_run:
        return render_success(
            summary=f"Dry-run preview for deleting route target {args.id}; no changes were written.",
            data=result,
        )
    return render_success(
        summary=f"Deleted route target {args.id}.",
        data={"resource": result},
    )


def handle_fallback(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..core.errors import UserActionRequiredError
    from ..output import render_success
    from ..resources.route_target_management import set_fallback

    dry_run = bool(getattr(args, "dry_run", False))
    yes = bool(getattr(args, "yes", False))
    if not dry_run and not yes:
        raise UserActionRequiredError("Setting fallback requires --yes.")
    result = set_fallback(
        context.client_builder(context.settings),
        args.id,
        args.status_code,
        yes,
        url=context.settings.gpustack_url or "",
        dry_run=dry_run,
    )
    summary = (
        f"Dry-run preview for route target {args.id} fallback; no changes were written."
        if dry_run
        else "Updated route target fallback."
    )
    return render_success(summary=summary, data=result)
