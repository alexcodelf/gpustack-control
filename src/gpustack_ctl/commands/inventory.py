from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import Any

from ..clients.watch_stream import (
    register_watch_options,
    validate_watch_arguments,
)
from ..core.control_input import (
    positive_id,
    register_dry_run_option,
    register_resource_id,
    register_resource_selector,
    register_write_confirmation,
)
from ..core.read_deadline import register_read_timeout
from ._helpers import run_watch_stream


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    for name, collection, label in (
        ("workers", "workers", "workers"),
        ("gpu-devices", "gpu_devices", "GPU devices"),
    ):
        parser = subparsers.add_parser(
            name,
            help="Inspect and manage Workers."
            if name == "workers"
            else "Inspect GPU devices.",
            parents=list(parents),
        )
        parser.set_defaults(collection=collection, resource_label=label)
        children = parser.add_subparsers(dest="subcommand", required=True)
        p = children.add_parser(
            "list", help=f"List visible {label}.", parents=list(parents)
        )
        p.add_argument("--cluster-id", type=positive_id)
        p.add_argument(
            "--search",
            help=f"Server-side search filter over {label}.",
        )
        if name == "workers":
            p.add_argument("--name", help="Server-side exact worker name filter.")
            p.add_argument("--uuid", help="Server-side exact worker UUID filter.")
            p.add_argument(
                "--me",
                action="store_true",
                help=(
                    "Restrict to the worker owned by the authenticated worker credential "
                    "(paginated list only; always rejected locally with --watch)."
                ),
            )
            p.add_argument(
                "--label",
                action="append",
                dest="labels",
                help="Filter workers by exact KEY=VALUE label pair (repeat for multiple filters).",
            )
        p.add_argument(
            "--sort-by",
            metavar="FIELDS",
            help="Comma-separated sort fields with optional leading '-' for descending order.",
        )
        register_watch_options(p)
        register_read_timeout(p)
        p.set_defaults(
            handler=handle_inventory_list,
            requires_settings=True,
        )
        p = children.add_parser(
            "get",
            help="Read one Worker by numeric ID or exact name."
            if name == "workers"
            else f"Read one resource from {label} by its exact ID.",
            parents=list(parents),
        )
        if name == "workers":
            register_resource_selector(p, allow_name_flag=True)
        else:
            register_resource_id(p, value_type=str)
        register_read_timeout(p)
        p.set_defaults(
            handler=handle_inventory_get,
            requires_settings=True,
        )
        if name == "workers":
            p = children.add_parser(
                "update",
                help="Update Worker maintenance scheduling state.",
                parents=list(parents),
            )
            register_resource_selector(p, allow_name_flag=True)
            p.add_argument("--maintenance", choices=("enabled", "disabled"))
            p.add_argument(
                "--maintenance-message",
                help="Maintenance reason message; pass an empty string to clear it.",
            )
            register_dry_run_option(p)
            register_write_confirmation(p)
            p.set_defaults(
                handler=handle_worker_update,
                requires_settings=True,
            )


def _resolve_worker_id(client: Any, args: Any) -> int:
    from ..resources.resource_selector import resolve_resource_id

    return resolve_resource_id(
        client,
        args,
        collection="workers",
        resource_label="worker",
        resource_slug="worker",
    )


def handle_inventory_list(args: Namespace, context: Any) -> dict[str, Any] | None:
    from ..output import render_success
    from ..resources.inventory_management import list_inventory, watch_gpu_devices
    from ..resources.worker_management import list_workers, watch_workers

    output_mode = getattr(context, "output", None) or (
        "pretty" if getattr(context, "pretty", False) else "json"
    )
    validate_watch_arguments(args, output_mode=output_mode)
    if args.collection == "workers":
        client = context.client_builder(context.settings)
        if getattr(args, "watch", False):
            run_watch_stream(
                args,
                output_mode=output_mode,
                runner=lambda events: watch_workers(
                    client,
                    events=events,
                    cluster_id=getattr(args, "cluster_id", None),
                    name=getattr(args, "name", None),
                    search=getattr(args, "search", None),
                    uuid=getattr(args, "uuid", None),
                    me=bool(getattr(args, "me", False)),
                    labels=getattr(args, "labels", None),
                    sort_by=getattr(args, "sort_by", None),
                    watch_timeout=getattr(args, "watch_timeout", 60.0),
                    max_events=getattr(args, "max_events", None),
                ),
            )
            return None
        return render_success(
            summary=f"Listed {args.resource_label}.",
            data=list_workers(
                client,
                cluster_id=getattr(args, "cluster_id", None),
                name=getattr(args, "name", None),
                search=getattr(args, "search", None),
                uuid=getattr(args, "uuid", None),
                me=bool(getattr(args, "me", False)),
                labels=getattr(args, "labels", None),
                sort_by=getattr(args, "sort_by", None),
            ),
        )
    client = context.client_builder(context.settings)
    search_val = (getattr(args, "search", None) or "").strip() or None
    if getattr(args, "watch", False):
        run_watch_stream(
            args,
            output_mode=output_mode,
            runner=lambda events: watch_gpu_devices(
                client,
                events=events,
                cluster_id=getattr(args, "cluster_id", None),
                search=search_val,
                sort_by=getattr(args, "sort_by", None),
                watch_timeout=getattr(args, "watch_timeout", 60.0),
                max_events=getattr(args, "max_events", None),
            ),
        )
        return None
    return render_success(
        summary=f"Listed {args.resource_label}.",
        data=list_inventory(
            client,
            args.collection,
            args.resource_label,
            cluster_id=getattr(args, "cluster_id", None),
            search=search_val,
            sort_by=getattr(args, "sort_by", None),
        ),
    )


def handle_inventory_get(args: Namespace, context: Any) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.inventory_management import get_inventory
    from ..resources.worker_management import get_worker

    client = context.client_builder(context.settings)
    if args.collection == "workers":
        worker_id = _resolve_worker_id(client, args)
        return render_success(
            summary=f"Retrieved worker {worker_id}.",
            data={"resource": get_worker(client, worker_id)},
        )
    singular_label = (
        "GPU device"
        if args.collection == "gpu_devices"
        else args.resource_label.rstrip("s")
    )
    return render_success(
        summary=f"Retrieved {singular_label} {args.id}.",
        data={
            "resource": get_inventory(
                client,
                args.collection,
                args.resource_label,
                args.id,
            )
        },
    )


def handle_worker_update(args: Any, context: Any) -> dict[str, Any]:
    from ..core.errors import UserActionRequiredError
    from ..output import render_success
    from ..resources.worker_management import (
        update_worker,
        validate_worker_update_inputs,
    )

    dry_run = bool(getattr(args, "dry_run", False))
    yes = bool(getattr(args, "yes", False))
    maintenance = None if args.maintenance is None else args.maintenance == "enabled"
    update_kwargs: dict[str, Any] = {
        "maintenance": maintenance,
        "yes": yes,
        "url": context.settings.gpustack_url or "",
        "dry_run": dry_run,
    }
    validation_kwargs: dict[str, Any] = {
        "maintenance": maintenance,
    }
    if getattr(args, "maintenance_message", None) is not None:
        update_kwargs["maintenance_message"] = args.maintenance_message
        validation_kwargs["maintenance_message"] = args.maintenance_message
    validate_worker_update_inputs(**validation_kwargs)
    if not dry_run and not yes:
        raise UserActionRequiredError("Worker update requires --yes.")
    client = context.client_builder(context.settings)
    worker_id = _resolve_worker_id(client, args)
    result = update_worker(client, worker_id, **update_kwargs)
    summary = (
        f"Dry-run preview for worker {worker_id}; no changes were written."
        if dry_run
        else f"Updated worker {worker_id}."
    )
    return render_success(summary=summary, data=result)
