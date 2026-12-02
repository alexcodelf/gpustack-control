"""Capability discovery command."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import Any

from ..core.control_input import positive_id
from ..core.read_deadline import register_read_timeout


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    parser = subparsers.add_parser(
        "capabilities",
        help="Discover read-only GPUStack capabilities.",
        parents=list(parents),
    )
    parser.set_defaults(
        handler=handle,
        requires_settings=_requires_settings,
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="List registered commands and any CLI write restrictions without loading settings or contacting Server.",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Include per-command argument JSON Schemas and side-effect metadata; requires --local.",
    )
    parser.add_argument(
        "--full-schema",
        action="store_true",
        help="Include full per-option metadata and descriptions in --local --schema output; requires --local --schema.",
    )
    parser.add_argument(
        "--command",
        dest="target_command",
        default=None,
        metavar="COMMAND",
        help="Filter local capability output to a registered command path or command-group prefix; requires --local.",
    )
    parser.add_argument(
        "--resource",
        choices=("models",),
        help="Query request fields for this resource; requires --operation.",
    )
    parser.add_argument(
        "--operation",
        choices=("update",),
        help="Query this operation's request schema without reading inventories; requires --resource.",
    )
    parser.add_argument(
        "--field",
        help="Select one exact top-level request field, including its nested schema.",
    )
    parser.add_argument(
        "--model", help="Exact model reference; do not pass a guessed id."
    )
    parser.add_argument(
        "--source",
        choices=("catalog", "huggingface", "modelscope", "local_path"),
        help="Source for the exact --model reference.",
    )
    cluster = parser.add_mutually_exclusive_group()
    cluster.add_argument(
        "--cluster-id",
        type=positive_id,
        help="Restrict evidence to one positive numeric cluster ID.",
    )
    cluster.add_argument(
        "--cluster-name",
        help="Restrict evidence to one exact cluster name.",
    )
    register_read_timeout(parser)


def _requires_settings(args: Namespace) -> bool:
    from ..core.errors import ArgumentError

    inventory_selected = any(
        getattr(args, name) is not None
        for name in ("model", "source", "cluster_id", "cluster_name")
    )
    schema_selected = args.resource is not None or args.operation is not None
    raw_command = getattr(args, "target_command", None)
    command_requested = raw_command is not None
    include_schema = bool(getattr(args, "schema", False))
    full_schema = bool(getattr(args, "full_schema", False))
    if (
        (
            args.local
            and (inventory_selected or schema_selected or args.field is not None)
        )
        or (not args.local and (include_schema or command_requested or full_schema))
        or (full_schema and not include_schema)
        or (command_requested and not raw_command.strip())
        or (schema_selected and inventory_selected)
        or ((args.resource is None) != (args.operation is None))
        or (args.field is not None and (not schema_selected or not args.field.strip()))
    ):
        raise ArgumentError(
            "Choose --local [--schema [--full-schema]] [--command COMMAND], inventory discovery, or --resource models --operation update [--field NAME].",
            details={"reason": "capability_query_conflict"},
        )
    if args.local:
        # Pure local inspection performs no remote I/O and should not require
        # POSIX main-thread signal timers.
        args.read_timeout = None
        return False
    return True


def handle(args: Namespace, context: Any) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.capability_management import (
        discover_capabilities_with_warnings,
        discover_model_update_fields,
        local_capabilities,
    )

    if args.local:
        from ..cli import build_parser
        from ..core.api_surface import filter_public_api_surface
        from ..core.cli_schema import build_local_command_entries, suggest_commands
        from ..core.errors import ValidationError
        from .completion import iter_parsers

        include_schema = bool(getattr(args, "schema", False))
        full_schema = bool(getattr(args, "full_schema", False))
        raw_command = getattr(args, "target_command", None)
        command_filter = raw_command.strip() if raw_command is not None else None
        if command_filter is not None:
            command_filter = " ".join(command_filter.split())

        result = local_capabilities()
        commands, global_options, registered_commands = build_local_command_entries(
            build_parser(),
            iter_parsers_fn=iter_parsers,
            include_schema=include_schema,
            command_filter=command_filter,
            full_schema=full_schema,
        )
        if command_filter is not None and not commands:
            raise ValidationError(
                f"Unknown CLI command: {command_filter!r}.",
                details={
                    "reason": "unknown_cli_command",
                    "command": command_filter,
                    "suggested_commands": suggest_commands(
                        command_filter, registered_commands
                    ),
                },
            )
        if include_schema:
            result["scope"]["schema"] = True
        if full_schema:
            result["scope"]["full_schema"] = True
        if command_filter is not None:
            result["scope"]["command"] = command_filter
        cli = result["environment"]["capabilities"]["cli"]
        cli["commands"] = commands
        if command_filter is not None:
            cli["api_surface"] = filter_public_api_surface(
                cli["api_surface"],
                [entry["command"] for entry in commands],
            )
        if global_options is not None:
            cli["global_options"] = global_options
        if command_filter is not None:
            plural = len(commands) != 1
            if include_schema:
                summary = (
                    f"Described local CLI schemas for {command_filter}."
                    if plural
                    else f"Described local CLI schema for {command_filter}."
                )
            else:
                summary = (
                    f"Listed local CLI capabilities for {command_filter}."
                    if plural
                    else f"Listed local CLI capability for {command_filter}."
                )
        elif include_schema:
            summary = "Listed local CLI capabilities with argument schemas."
        else:
            summary = "Listed local CLI capabilities."
        return render_success(summary=summary, data=result)
    if args.resource is not None:
        result = discover_model_update_fields(
            context.client_builder(context.settings), field=args.field
        )
        return render_success(
            summary="Observed model update request fields.", data=result
        )
    result, warnings = discover_capabilities_with_warnings(
        context.client_builder(context.settings),
        model=args.model,
        source=args.source,
        cluster_id=args.cluster_id,
        cluster_name=args.cluster_name,
    )
    return render_success(
        summary="Discovered GPUStack capabilities.",
        data=result,
        warnings=warnings or None,
    )
