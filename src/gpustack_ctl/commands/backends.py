"""Inference backend inspection commands."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..core.control_input import (
    positive_id,
    register_resource_selector,
)
from ..core.read_deadline import register_read_timeout

if TYPE_CHECKING:
    from ..core.context import CLIContext


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    parser = subparsers.add_parser(
        "backends",
        help="Inspect GPUStack inference backends.",
        parents=list(parents),
    )

    children = parser.add_subparsers(dest="subcommand", required=True)
    list_parser = children.add_parser(
        "list", help="List visible inference backends.", parents=list(parents)
    )
    list_parser.add_argument(
        "--search", help="Server-side search filter over inference backends."
    )
    list_parser.add_argument(
        "--backend-source",
        choices=("built_in", "community", "custom"),
        help="Filter by backend source: built_in, community, or custom.",
    )
    list_parser.add_argument(
        "--community",
        choices=("true", "false"),
        help="Show only community catalog entries (true) or visible enabled backends (false).",
    )
    list_parser.add_argument(
        "--include-deprecated",
        action="store_true",
        help="Include deprecated built-in backend versions.",
    )
    register_read_timeout(list_parser)
    list_parser.set_defaults(handler=handle_list, requires_settings=True)

    catalog_parser = children.add_parser(
        "catalog",
        help="List merged resolved inference backends and compatible versions.",
        description=(
            "Query GET /v2/inference-backends/list to inspect merged Platform/Org "
            "backends, clean parameter hints, and worker-detected versions."
        ),
        parents=list(parents),
    )
    catalog_parser.add_argument(
        "--cluster-id",
        type=positive_id,
        help="Optional positive cluster ID to scope worker-detected backend versions.",
    )
    register_read_timeout(catalog_parser)
    catalog_parser.set_defaults(handler=handle_catalog, requires_settings=True)

    get_parser = children.add_parser(
        "get",
        help="Read one inference backend, including its version configurations.",
        parents=list(parents),
    )
    register_resource_selector(get_parser, allow_name_flag=True)
    register_read_timeout(get_parser)
    get_parser.set_defaults(handler=handle_get, requires_settings=True)


def _resolve_backend_id(client: Any, args: Namespace) -> int:
    from ..resources.resource_selector import resolve_resource_id

    return resolve_resource_id(
        client,
        args,
        collection="inference_backends",
        resource_label="inference backend",
        resource_slug="backend",
        name_field="backend_name",
    )


def handle_list(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.inference_backend_management import list_backends

    search = (getattr(args, "search", None) or "").strip() or None
    backend_source = getattr(args, "backend_source", None)
    raw_community = getattr(args, "community", None)
    community = None if raw_community is None else raw_community == "true"
    include_deprecated = True if getattr(args, "include_deprecated", False) else None

    client = context.client_builder(context.settings)
    data = list_backends(
        client,
        search=search,
        backend_source=backend_source,
        community=community,
        include_deprecated=include_deprecated,
    )
    return render_success(
        summary="Listed inference backends.",
        data=data,
    )


def handle_catalog(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.inference_backend_management import list_backend_catalog

    result = list_backend_catalog(
        context.client_builder(context.settings),
        cluster_id=getattr(args, "cluster_id", None),
    )
    return render_success(
        summary=f"Listed {result['count']} resolved inference backend(s).",
        data=result,
    )


def handle_get(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.inference_backend_management import get_backend

    client = context.client_builder(context.settings)
    backend_id = _resolve_backend_id(client, args)
    return render_success(
        summary=f"Retrieved inference backend {backend_id}.",
        data={"resource": get_backend(client, backend_id)},
    )
