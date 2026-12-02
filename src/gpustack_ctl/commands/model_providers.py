"""Model provider inspection commands."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..core.control_input import register_resource_selector
from ..core.read_deadline import register_read_timeout

if TYPE_CHECKING:
    from ..core.context import CLIContext


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    """Register the `model-providers` command group and its read-only subcommands."""
    parser = subparsers.add_parser(
        "model-providers",
        help="Inspect GPUStack external model providers.",
        parents=list(parents),
    )

    children = parser.add_subparsers(dest="subcommand", required=True)

    list_parser = children.add_parser(
        "list",
        help="List visible model providers without revealing raw API tokens.",
        parents=list(parents),
    )
    list_parser.add_argument(
        "--search",
        help="Server-side search filter over model provider names.",
    )
    list_parser.add_argument(
        "--name",
        help="Exact model provider name filter.",
    )
    list_parser.add_argument(
        "--sort-by",
        help="Sort order expression (for example, 'name' or '-created_at').",
    )
    register_read_timeout(list_parser)
    list_parser.set_defaults(handler=handle_list, requires_settings=True)

    get_parser = children.add_parser(
        "get",
        help="Read one model provider with SHA-256 token hashes and redacted URLs.",
        parents=list(parents),
    )
    register_resource_selector(get_parser, allow_name_flag=True)
    register_read_timeout(get_parser)
    get_parser.set_defaults(handler=handle_get, requires_settings=True)


def _resolve_provider_id(client: Any, args: Namespace) -> int:
    from ..resources.resource_selector import resolve_resource_id

    return resolve_resource_id(
        client,
        args,
        collection="model_providers",
        resource_label="model provider",
        resource_slug="model-provider",
    )


def handle_list(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.model_provider_management import list_providers

    search = (getattr(args, "search", None) or "").strip() or None
    name = getattr(args, "name", None)
    sort_by = getattr(args, "sort_by", None)
    client = context.client_builder(context.settings)
    result = list_providers(
        client,
        search=search,
        name=name,
        sort_by=sort_by,
    )
    return render_success(
        summary=f"Listed {result['count']} model provider(s).",
        data=result,
    )


def handle_get(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.model_provider_management import get_provider

    client = context.client_builder(context.settings)
    provider_id = _resolve_provider_id(client, args)
    resource = get_provider(client, provider_id)
    return render_success(
        summary=f"Retrieved model provider {provider_id}.",
        data={"resource": resource},
    )
