"""Top-level read-only fleet status overview command."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..core.control_input import positive_id
from ..core.read_deadline import register_read_timeout

if TYPE_CHECKING:
    from ..core.context import CLIContext


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    """Register the top-level ``status`` command."""

    parser = subparsers.add_parser(
        "status",
        help="Show a read-only overview of clusters, workers, GPUs, models, and routes.",
        description=(
            "Show a read-only overview of clusters, workers, GPUs, models, and routes. "
            "Reads inventory collections only; no write or inference request is sent."
        ),
        parents=list(parents),
    )
    parser.add_argument(
        "--cluster-id",
        type=positive_id,
        help="Filter clusters, workers, GPUs, and models by one positive cluster ID.",
    )
    register_read_timeout(parser)
    parser.set_defaults(
        handler=handle,
        requires_settings=True,
    )


def handle(args: Namespace, context: CLIContext) -> dict[str, Any]:
    """Collect and return the read-only fleet status summary."""
    from ..output import render_success
    from ..resources.fleet_status import collect_fleet_status

    settings = context.settings
    data, warnings = collect_fleet_status(
        context.client_builder(settings),
        cluster_id=getattr(args, "cluster_id", None),
        server_url=settings.gpustack_url if settings is not None else None,
        organization_id=(
            settings.gpustack_organization_id if settings is not None else None
        ),
    )
    return render_success(
        summary=_format_summary(data),
        data=data,
        warnings=warnings or None,
    )


def _format_summary(data: dict[str, Any]) -> str:
    cluster_id = data.get("filters", {}).get("cluster_id")
    prefix = (
        f"Cluster {cluster_id} status" if cluster_id is not None else "Fleet status"
    )
    degraded = data.get("degraded_sections") or []
    if data.get("healthy"):
        clusters = data.get("clusters", {})
        workers = data.get("workers", {})
        models = data.get("models", {})
        return (
            f"{prefix}: healthy "
            f"({clusters.get('ready', 0)}/{clusters.get('count', 0)} clusters, "
            f"{workers.get('ready', 0)}/{workers.get('count', 0)} workers, "
            f"{models.get('ready', 0)}/{models.get('count', 0)} models ready)."
        )
    if degraded:
        return f"{prefix}: degraded ({len(degraded)} section(s) unavailable)."
    attention = data.get("attention") or []
    return f"{prefix}: attention needed ({len(attention)} issue(s))."
