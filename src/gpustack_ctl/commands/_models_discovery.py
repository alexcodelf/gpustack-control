"""Model discovery and catalog handlers."""

from __future__ import annotations

from argparse import Namespace
from typing import TYPE_CHECKING

from ..clients.watch_stream import validate_watch_arguments
from ._helpers import run_watch_stream

if TYPE_CHECKING:
    from ..core.context import CLIContext


def handle_catalog(args: Namespace, context: CLIContext) -> dict:
    """List catalog model sets or read specs for one model set."""
    from ..models.model_discovery import (
        discover_catalog,
        validate_catalog_options,
    )
    from ..output import render_success

    model_set_id = getattr(args, "model_set_id", None)
    cluster_id = getattr(args, "cluster_id", None)
    search = getattr(args, "search", None)
    categories = getattr(args, "categories", None)
    validate_catalog_options(
        model_set_id=model_set_id,
        cluster_id=cluster_id,
        search=search,
        categories=categories,
    )
    client = context.client_builder(context.settings)
    result = discover_catalog(
        client,
        model_set_id=model_set_id,
        cluster_id=cluster_id,
        search=search,
        categories=categories,
    )
    if model_set_id is not None:
        summary = (
            f"Listed {result['count']} model spec(s) for catalog model set "
            f"{model_set_id} on cluster {cluster_id}."
            if cluster_id is not None
            else f"Listed {result['count']} model spec(s) for catalog model set {model_set_id}."
        )
    else:
        summary = f"Listed {result['count']} catalog model set(s)."
    return render_success(summary=summary, data=result)


def handle_pd_modes(args: Namespace, context: CLIContext) -> dict:
    """List PD modes or resolve an eligible PD recipe."""
    from ..models.model_discovery import (
        discover_pd_modes,
        validate_pd_modes_options,
    )
    from ..output import render_success

    resolve = bool(getattr(args, "resolve", False))
    search = getattr(args, "search", None)
    cluster_id = getattr(args, "cluster_id", None)
    backend = getattr(args, "backend", None)
    vendor = getattr(args, "vendor", None)
    validate_pd_modes_options(
        resolve=resolve,
        search=search,
        cluster_id=cluster_id,
        backend=backend,
        vendor=vendor,
    )
    client = context.client_builder(context.settings)
    result = discover_pd_modes(
        client,
        resolve=resolve,
        search=search,
        cluster_id=cluster_id,
        backend=backend,
        vendor=vendor,
    )
    if resolve:
        resolution = result.get("resolution") or {}
        mode = resolution.get("mode")
        summary = (
            f"Resolved PD mode {mode}."
            if mode
            else "No single PD mode was resolved; inspect resolution options."
        )
    else:
        summary = f"Listed {result['count']} PD mode(s)."
    return render_success(summary=summary, data=result)


def handle_draft_models(args: Namespace, context: CLIContext) -> dict:
    """List catalog draft models for speculative decoding."""
    from ..models.model_discovery import discover_draft_models
    from ..output import render_success

    search = getattr(args, "search", None)
    algorithm = getattr(args, "algorithm", None)
    client = context.client_builder(context.settings)
    result = discover_draft_models(
        client,
        search=search,
        algorithm=algorithm,
    )
    return render_success(
        summary=f"Listed {result['count']} catalog draft model(s).",
        data=result,
    )


def handle_my_models(args: Namespace, context: CLIContext) -> dict | None:
    """List accessible model routes or fetch one accessible route by ID."""
    from ..core.control_input import validate_sort_by
    from ..models.model_discovery import (
        MY_MODELS_SORTABLE_FIELDS,
        discover_my_models,
        validate_my_models_options,
        watch_my_models,
    )
    from ..output import render_success

    output_mode = getattr(context, "output", None) or (
        "pretty" if context.pretty else "json"
    )
    validate_watch_arguments(args, output_mode=output_mode)
    route_id = getattr(args, "route_id", None)
    state = getattr(args, "state", None)
    search = getattr(args, "search", None)
    categories = getattr(args, "categories", None)
    raw_sort_by = getattr(args, "sort_by", None)
    watching = bool(getattr(args, "watch", False))
    validate_my_models_options(
        route_id=route_id,
        state=state,
        search=search,
        categories=categories,
        sort_by=raw_sort_by,
        watch=watching,
    )
    sort_by = validate_sort_by(
        raw_sort_by,
        allowed_fields=MY_MODELS_SORTABLE_FIELDS,
        resource_label="accessible model routes",
    )
    client = context.client_builder(context.settings)
    if watching:
        run_watch_stream(
            args,
            output_mode=output_mode,
            runner=lambda events: watch_my_models(
                client,
                events=events,
                state=state,
                search=search,
                categories=categories,
                sort_by=sort_by,
                watch_timeout=getattr(args, "watch_timeout", 60.0),
                max_events=getattr(args, "max_events", None),
            ),
        )
        return None

    result = discover_my_models(
        client,
        route_id=route_id,
        state=state,
        search=search,
        categories=categories,
        sort_by=sort_by,
    )
    if route_id is not None:
        from ..core.redaction import scrub_public_text

        resource = result.get("resource") or {}
        label = scrub_public_text(resource.get("name") or route_id)
        summary = f"Fetched accessible model route {label}."
    else:
        summary = f"Listed {result['count']} accessible model route(s)."
    return render_success(summary=summary, data=result)
