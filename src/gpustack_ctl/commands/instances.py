"""Read-only model instance inspection commands."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..clients.watch_stream import (
    register_watch_options,
    validate_watch_arguments,
)
from ..core.control_input import ASCII_INT_RE, positive_id, register_resource_id
from ..core.read_deadline import register_read_timeout
from ._helpers import run_watch_stream

if TYPE_CHECKING:
    from ..core.context import CLIContext


_MODEL_INSTANCE_STATES: tuple[str, ...] = (
    "initializing",
    "pending",
    "starting",
    "running",
    "scheduled",
    "error",
    "downloading",
    "analyzing",
    "unreachable",
)


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    """Register the read-only ``instances`` command group and subcommands."""

    parser = subparsers.add_parser(
        "instances",
        help="Inspect model instances and launch configuration freshness.",
        parents=list(parents),
    )
    children = parser.add_subparsers(dest="subcommand", required=True)

    list_parser = children.add_parser(
        "list",
        help="List visible model instances with optional filters.",
        description=(
            "List model instances from /v2/model-instances with optional model, "
            "worker, cluster, state, or name search filters. Read-only GET query."
        ),
        parents=list(parents),
    )
    model_filter = list_parser.add_mutually_exclusive_group()
    model_filter.add_argument(
        "--model-id",
        type=positive_id,
        metavar="ID",
        help="Filter model instances by positive model ID.",
    )
    model_filter.add_argument(
        "--model",
        dest="model_ref",
        metavar="NAME_OR_ID",
        help="Filter model instances by exact model name or positive numeric ID.",
    )
    list_parser.add_argument(
        "--worker-id",
        type=positive_id,
        metavar="ID",
        help="Filter model instances by positive worker ID.",
    )
    list_parser.add_argument(
        "--cluster-id",
        type=positive_id,
        metavar="ID",
        help="Filter model instances by positive cluster ID.",
    )
    list_parser.add_argument(
        "--state",
        metavar="STATE",
        help=(
            "Filter model instances by state ("
            + ", ".join(_MODEL_INSTANCE_STATES)
            + ")."
        ),
    )
    list_parser.add_argument(
        "--search",
        metavar="TEXT",
        help="Server-side search filter over model instance names.",
    )
    register_watch_options(list_parser)
    register_read_timeout(list_parser)
    list_parser.set_defaults(handler=handle_list, requires_settings=True)

    get_parser = children.add_parser(
        "get",
        help="Inspect one model instance by exact ID.",
        description=(
            "Read one model instance from /v2/model-instances/{id} with credential "
            "redaction, and optionally verify configuration freshness via "
            "?check_configuration=true. Read-only GET query."
        ),
        parents=list(parents),
    )
    register_resource_id(get_parser)
    get_parser.add_argument(
        "--check-configuration",
        action="store_true",
        help="Ask the Server to verify that launch configuration is not stale before launch.",
    )
    register_read_timeout(get_parser)
    get_parser.set_defaults(handler=handle_get, requires_settings=True)

    log_options_parser = children.add_parser(
        "log-options",
        help="Inspect available log workers, restarts, and sources for one model instance.",
        description=(
            "Read per-worker serve log options from GET /v2/model-instances/{id}/log-options "
            "with credential redaction. Read-only GET query."
        ),
        parents=list(parents),
    )
    register_resource_id(log_options_parser)
    register_read_timeout(log_options_parser)
    log_options_parser.set_defaults(handler=handle_log_options, requires_settings=True)


def _parse_model_ref(raw_ref: str | None) -> int | str | None:
    """Validate optional --model selector offline before querying the Server."""
    if raw_ref is None:
        return None
    from ..core.errors import ValidationError

    text = raw_ref.strip()
    if not text:
        raise ValidationError(
            "--model must not be empty.",
            details={"option": "--model", "request_outcome": "not_sent"},
        )
    if ASCII_INT_RE.fullmatch(text):
        value = int(text)
        if value <= 0:
            raise ValidationError(
                "Model ID must be a positive integer.",
                details={
                    "option": "--model",
                    "value": value,
                    "request_outcome": "not_sent",
                },
            )
        return value
    return text


def handle_list(args: Namespace, context: CLIContext) -> dict[str, Any] | None:
    """List visible model instances matching optional CLI filters."""
    from ..core.value_utils import get_field
    from ..models.model_observation import find_model_by_name
    from ..output import render_success
    from ..resources.instance_management import (
        list_instances,
        validate_instance_state,
        watch_instances,
    )

    output_mode = getattr(context, "output", None) or (
        "pretty" if getattr(context, "pretty", False) else "json"
    )
    validate_watch_arguments(args, output_mode=output_mode)
    validated_state = validate_instance_state(getattr(args, "state", None))
    parsed_model_ref = _parse_model_ref(getattr(args, "model_ref", None))
    client = context.client_builder(context.settings)
    model_id = getattr(args, "model_id", None)
    if isinstance(parsed_model_ref, int):
        model_id = parsed_model_ref
    elif isinstance(parsed_model_ref, str):
        resolved_model = find_model_by_name(client, parsed_model_ref)
        model_id = int(get_field(resolved_model, "id"))
    if getattr(args, "watch", False):
        run_watch_stream(
            args,
            output_mode=output_mode,
            runner=lambda events: watch_instances(
                client,
                events=events,
                model_id=model_id,
                worker_id=getattr(args, "worker_id", None),
                cluster_id=getattr(args, "cluster_id", None),
                state=validated_state,
                search=getattr(args, "search", None),
                watch_timeout=getattr(args, "watch_timeout", 60.0),
                max_events=getattr(args, "max_events", None),
            ),
        )
        return None

    result = list_instances(
        client,
        model_id=model_id,
        worker_id=getattr(args, "worker_id", None),
        cluster_id=getattr(args, "cluster_id", None),
        state=validated_state,
        search=getattr(args, "search", None),
    )
    return render_success(
        summary=f"Listed {result['count']} model instance(s).",
        data=result,
    )


def handle_get(args: Namespace, context: CLIContext) -> dict[str, Any]:
    """Retrieve one model instance and optional configuration freshness."""
    from ..output import render_success
    from ..resources.instance_management import get_instance

    check_configuration = bool(getattr(args, "check_configuration", False))
    result = get_instance(
        context.client_builder(context.settings),
        args.id,
        check_configuration=check_configuration,
    )
    summary = (
        f"Retrieved model instance {args.id} (configuration fresh)."
        if check_configuration
        else f"Retrieved model instance {args.id}."
    )
    return render_success(summary=summary, data=result)


def handle_log_options(args: Namespace, context: CLIContext) -> dict[str, Any]:
    """Retrieve available log options for one model instance."""
    from ..output import render_success
    from ..resources.instance_management import get_instance_log_options

    result = get_instance_log_options(
        context.client_builder(context.settings),
        args.id,
    )
    return render_success(
        summary=f"Retrieved log options for model instance {args.id}.",
        data=result,
    )
