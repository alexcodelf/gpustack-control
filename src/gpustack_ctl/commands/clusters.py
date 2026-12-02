from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..core.control_input import register_resource_selector
from ..core.read_deadline import register_read_timeout

if TYPE_CHECKING:
    from ..core.context import CLIContext


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    parser = subparsers.add_parser(
        "clusters",
        help="Inspect GPUStack Server clusters.",
        parents=list(parents),
    )

    children = parser.add_subparsers(dest="subcommand", required=True)
    p = children.add_parser(
        "list", help="List visible Server clusters.", parents=list(parents)
    )
    p.add_argument("--name", help="Server-side exact cluster name filter.")
    p.add_argument("--search", help="Server-side search filter over clusters.")
    p.add_argument(
        "--mine",
        action="store_true",
        help="Restrict to clusters manageable by the current principal.",
    )
    p.add_argument(
        "--gpu-instance-enabled",
        choices=("true", "false"),
        help="Filter clusters by GPU instance support (true or false).",
    )
    p.add_argument(
        "--sort-by",
        metavar="FIELDS",
        help="Comma-separated sort fields with optional leading '-' for descending order.",
    )
    register_read_timeout(p)
    p.set_defaults(handler=handle_list, requires_settings=True)

    p = children.add_parser(
        "get", help="Read one Server cluster's configuration.", parents=list(parents)
    )
    register_resource_selector(p, allow_name_flag=True)
    register_read_timeout(p)
    p.set_defaults(handler=handle_get, requires_settings=True)

    p = children.add_parser(
        "access",
        help="Read principal access grants for one visible Server cluster.",
        description=(
            "Read principal access grants from GET /v2/clusters/{cluster_id}/access "
            "after checking cluster visibility. Read-only GET query.\n\n"
            "Examples:\n"
            "  gpustackctl clusters access 1\n"
            "  gpustackctl clusters access --name prod-cluster"
        ),
        parents=list(parents),
    )
    register_resource_selector(p, allow_name_flag=True)
    register_read_timeout(p)
    p.set_defaults(handler=handle_access, requires_settings=True)

    p = children.add_parser(
        "topology",
        help="Read one Server cluster's topology layers, worker locations, and tree.",
        description=(
            "Read one Server cluster's topology layers, worker locations, and tree."
        ),
        parents=list(parents),
    )
    register_resource_selector(p, allow_name_flag=True)
    register_read_timeout(p)
    p.set_defaults(handler=handle_topology, requires_settings=True)


def _resolve_cluster_id(client: Any, args: Namespace) -> int:
    from ..resources.resource_selector import resolve_resource_id

    return resolve_resource_id(
        client,
        args,
        collection="clusters",
        resource_label="cluster",
        resource_slug="cluster",
    )


def handle_list(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.cluster_management import list_clusters

    raw_gpu_inst = getattr(args, "gpu_instance_enabled", None)
    gpu_instance_enabled = None if raw_gpu_inst is None else raw_gpu_inst == "true"
    client = context.client_builder(context.settings)
    return render_success(
        summary="Listed clusters.",
        data=list_clusters(
            client,
            name=getattr(args, "name", None),
            search=getattr(args, "search", None),
            mine=bool(getattr(args, "mine", False)),
            gpu_instance_enabled=gpu_instance_enabled,
            sort_by=getattr(args, "sort_by", None),
        ),
    )


def handle_get(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.cluster_management import get_cluster

    client = context.client_builder(context.settings)
    cluster_id = _resolve_cluster_id(client, args)
    return render_success(
        summary=f"Retrieved cluster {cluster_id}.",
        data={"resource": get_cluster(client, cluster_id)},
    )


def handle_access(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.cluster_management import get_cluster_access

    client = context.client_builder(context.settings)
    cluster_id = _resolve_cluster_id(client, args)
    result = get_cluster_access(client, cluster_id)
    return render_success(
        summary=f"Listed {result['count']} access grant(s) for cluster {cluster_id}.",
        data=result,
    )


def handle_topology(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.cluster_management import get_cluster_topology

    client = context.client_builder(context.settings)
    cluster_id = _resolve_cluster_id(client, args)
    return render_success(
        summary=f"Retrieved topology for cluster {cluster_id}.",
        data=get_cluster_topology(client, cluster_id),
    )
