"""Read-only catalog, PD mode, draft model, and route discovery."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..clients.pagination import CollectionPages
from ..core.control_input import validate_sort_by
from ..core.errors import APIError, ArgumentError, ValidationError
from ..core.redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)
from ..core.value_utils import (
    jsonable,
    string_or_none,
)
from ..resources.backends import display_backend_name
from ..resources.route_identity import validate_categories_filter

# Exact sortable fields from gpustack==2.3.1 ModelFileListParams.sortable_fields.
MODEL_FILE_SORTABLE_FIELDS: tuple[str, ...] = (
    "source",
    "worker_id",
    "state",
    "resolved_paths",
    "created_at",
    "updated_at",
)

# Exact sortable fields from gpustack==2.3.1 MyModelListParams.sortable_fields.
MY_MODELS_SORTABLE_FIELDS: tuple[str, ...] = (
    "id",
    "created_at",
    "updated_at",
    "name",
    "targets",
    "ready_targets",
)

ALLOWED_MY_MODEL_STATES: tuple[str, ...] = ("ready", "not_ready", "stopped")


def _redact_value(value: Any) -> Any:
    """Apply sensitive-field, inline-secret, and URL-credential redaction while keeping plain URLs."""

    return scrub_inline_secrets(
        redact_url_credentials(
            redact_sensitive_fields(jsonable(value)),
            preserve_locations=True,
        )
    )


def _require_positive_int(value: Any, *, option: str, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValidationError(
            f"{label} must be a positive integer.",
            details={"option": option, "value": value},
        )
    return value


def _collect_paginated_get(
    adapter: Any,
    path: str,
    *,
    resource_name: str,
    params: dict[str, Any] | None = None,
    per_page: int = 200,
) -> list[dict[str, Any]]:
    """Paginate one GET collection endpoint through ``CollectionPages``."""

    base_params = dict(params or {})
    pages = CollectionPages(resource_name)
    merged: list[dict[str, Any]] = []
    page = 1
    while True:
        page_params = {
            **base_params,
            "page": page,
            "perPage": per_page,
        }
        try:
            payload = adapter.get_json(path, params=page_params)
            page_items = adapter.extract_items(payload, resource_name)
            if not all(isinstance(item, dict) for item in page_items):
                raise APIError(
                    f"GPUStack returned an unexpected {resource_name} payload.",
                    details={"resource": resource_name},
                )
        except APIError as exc:
            exc.details["page"] = page
            raise
        more = pages.more(payload, page_items, page)
        merged.extend(page_items)
        if not more:
            return merged
        page += 1


def validate_catalog_options(
    *,
    model_set_id: int | None = None,
    cluster_id: int | None = None,
    search: str | None = None,
    categories: Sequence[str] | None = None,
) -> tuple[int | None, int | None, str | None, list[str] | None]:
    """Validate ``models catalog`` arguments before issuing requests."""

    if cluster_id is not None:
        _require_positive_int(cluster_id, option="--cluster-id", label="Cluster ID")
        if model_set_id is None:
            raise ArgumentError(
                "--cluster-id requires --id.",
                details={"reason": "cluster_id_requires_model_set_id"},
            )
    if model_set_id is not None:
        _require_positive_int(model_set_id, option="--id", label="Model set ID")
        if search is not None or categories is not None:
            raise ArgumentError(
                "--id cannot be combined with --search or --categories.",
                details={"reason": "catalog_selector_conflict"},
            )
        return model_set_id, cluster_id, None, None
    normalized_categories = validate_categories_filter(categories, label="Model set")
    normalized_search = string_or_none(search)
    return None, None, normalized_search, normalized_categories


def discover_catalog(
    client: Any,
    *,
    model_set_id: int | None = None,
    cluster_id: int | None = None,
    search: str | None = None,
    categories: Sequence[str] | None = None,
) -> dict[str, Any]:
    """List catalog model sets or read specs for one model set."""

    valid_id, valid_cluster_id, normalized_search, normalized_categories = (
        validate_catalog_options(
            model_set_id=model_set_id,
            cluster_id=cluster_id,
            search=search,
            categories=categories,
        )
    )
    adapter = adapt_client(client)
    if valid_id is not None:
        # Upstream v2.3.1 returns all matching specs un-sliced on page 1 while
        # setting totalPage from count/perPage, so fetch a single page without
        # CollectionPages.
        params = (
            {"cluster_id": valid_cluster_id} if valid_cluster_id is not None else None
        )
        payload = adapter.get_json(f"/v2/model-sets/{valid_id}/specs", params=params)
        items = adapter.extract_items(payload, "model set specs")
        if not all(isinstance(item, dict) for item in items):
            raise APIError(
                "GPUStack returned an unexpected model set specs payload.",
                details={"resource": "model set specs"},
            )
        redacted = [_redact_value(item) for item in items]
        return {
            "model_set_id": valid_id,
            "cluster_id": valid_cluster_id,
            "items": redacted,
            "count": len(redacted),
        }

    list_params: dict[str, Any] = {}
    if normalized_search is not None:
        list_params["search"] = normalized_search
    if normalized_categories:
        list_params["categories"] = normalized_categories
    items = adapter.list_items_json(
        "model_sets",
        resource_name="model sets",
        params=list_params or None,
        paginate=True,
    )
    redacted = [_redact_value(item) for item in items]
    return {"items": redacted, "count": len(redacted)}


def validate_pd_modes_options(
    *,
    resolve: bool = False,
    search: str | None = None,
    cluster_id: int | None = None,
    backend: str | None = None,
    vendor: str | None = None,
) -> dict[str, Any]:
    """Validate ``models pd-modes`` arguments before issuing requests."""

    if not resolve:
        if cluster_id is not None or backend is not None or vendor is not None:
            raise ArgumentError(
                "--cluster-id, --backend, and --vendor require --resolve.",
                details={"reason": "pd_modes_resolve_required"},
            )
        return {
            "resolve": False,
            "search": string_or_none(search),
        }
    if search is not None:
        raise ArgumentError(
            "--resolve cannot be combined with --search.",
            details={"reason": "pd_modes_resolve_conflict"},
        )
    if cluster_id is not None:
        _require_positive_int(cluster_id, option="--cluster-id", label="Cluster ID")
    stripped_backend = string_or_none(backend)
    normalized_backend = (
        display_backend_name(stripped_backend) if stripped_backend is not None else None
    )
    normalized_vendor = string_or_none(vendor)
    return {
        "resolve": True,
        "cluster_id": cluster_id,
        "backend": normalized_backend,
        "vendor": normalized_vendor,
    }


def _resolve_pd_modes_from_catalog(
    adapter: Any,
    *,
    backend: str | None,
    vendor: str | None,
) -> dict[str, Any]:
    """Fall back to /v2/pd-modes or an empty catalog summary when /resolve returns 404."""
    try:
        items = _collect_paginated_get(
            adapter,
            "/v2/pd-modes",
            resource_name="pd modes",
        )
    except APIError as exc:
        if (exc.details or {}).get("status_code") != 404:
            raise
        items = []

    redacted_items = [_redact_value(item) for item in items]
    backend_lower = backend.lower() if backend else None
    vendor_lower = vendor.lower() if vendor else None

    options: list[dict[str, Any]] = []
    eligible_built_in: list[dict[str, Any]] = []
    candidate_vendors_set: set[str] = set()

    for item in redacted_items:
        name = item.get("name")
        if not isinstance(name, str) or not name:
            continue
        item_backends = [
            str(b).lower() for b in (item.get("backends") or []) if isinstance(b, str)
        ]
        gpu_filters = item.get("gpu_filters")
        item_vendors = [
            str(v).lower()
            for v in (
                gpu_filters.get("vendor", []) if isinstance(gpu_filters, dict) else []
            )
            if isinstance(v, str)
        ]
        backend_ok = (
            backend_lower is None or not item_backends or backend_lower in item_backends
        )
        vendor_ok = (
            vendor_lower is None or not item_vendors or vendor_lower in item_vendors
        )
        eligible = backend_ok and vendor_ok
        ineligible_reason = None
        ineligible_code = None
        if not backend_ok:
            ineligible_code = "backend_mismatch"
            ineligible_reason = f"Recipe does not target backend {backend}."
        elif not vendor_ok:
            ineligible_code = "vendor_mismatch"
            ineligible_reason = f"Recipe does not target vendor {vendor}."
        if eligible and name != "custom":
            eligible_built_in.append(item)
            candidate_vendors_set.update(item_vendors)
        options.append(
            {
                "name": name,
                "eligible": eligible,
                "recommended": False,
                "ineligible_reason": ineligible_reason,
                "ineligible_code": ineligible_code,
                "ineligible_params": None,
            }
        )

    resolved_mode: str | None = None
    resolved_vendor: str | None = vendor_lower
    unresolved_code: str | None = None
    unresolved_reason: str | None = None
    candidate_vendors = sorted(candidate_vendors_set)

    if not redacted_items:
        unresolved_code = "endpoint_unavailable"
        unresolved_reason = (
            "Server does not expose /v2/pd-modes/resolve or /v2/pd-modes (HTTP 404)."
        )
    elif vendor_lower and len(candidate_vendors) == 1:
        preferred = [m for m in eligible_built_in if m.get("preferred") is True]
        picked = (
            preferred[0]
            if len(preferred) == 1
            else (eligible_built_in[0] if len(eligible_built_in) == 1 else None)
        )
        if picked is not None:
            resolved_mode = picked["name"]
            for opt in options:
                if opt["name"] == resolved_mode:
                    opt["recommended"] = True
        else:
            unresolved_code = "no_preferred_recipe"
            unresolved_reason = (
                "Multiple catalog recipes match without a single preferred mode."
            )
    else:
        unresolved_code = (
            "multiple_vendors" if len(candidate_vendors) > 1 else "vendors_unknown"
        )
        unresolved_reason = (
            "Server does not expose /v2/pd-modes/resolve; inspect catalog options."
        )

    return {
        "resolution": {
            "mode": resolved_mode,
            "vendor": resolved_vendor,
            "unresolved_reason": unresolved_reason,
            "unresolved_code": unresolved_code,
            "unresolved_params": None,
            "candidate_vendors": candidate_vendors,
            "cluster_vendors": [],
            "options": options,
            "fallback": True,
        },
        "items": redacted_items,
        "count": len(redacted_items),
        "fallback": True,
    }


def discover_pd_modes(
    client: Any,
    *,
    resolve: bool = False,
    search: str | None = None,
    cluster_id: int | None = None,
    backend: str | None = None,
    vendor: str | None = None,
) -> dict[str, Any]:
    """List built-in PD recipes or resolve an eligible PD recipe."""

    options = validate_pd_modes_options(
        resolve=resolve,
        search=search,
        cluster_id=cluster_id,
        backend=backend,
        vendor=vendor,
    )
    adapter = adapt_client(client)
    if options["resolve"]:
        params: dict[str, Any] = {}
        if options["cluster_id"] is not None:
            params["cluster_id"] = options["cluster_id"]
        if options["backend"]:
            params["backend"] = options["backend"]
        if options["vendor"]:
            params["vendor"] = options["vendor"]
        try:
            payload = adapter.get_json("/v2/pd-modes/resolve", params=params or None)
        except APIError as exc:
            if (exc.details or {}).get("status_code") != 404:
                raise
            return _resolve_pd_modes_from_catalog(
                adapter,
                backend=options["backend"],
                vendor=options["vendor"],
            )
        return {"resolution": _redact_value(payload)}

    list_params: dict[str, Any] = {}
    if options["search"]:
        list_params["search"] = options["search"]
    items = _collect_paginated_get(
        adapter,
        "/v2/pd-modes",
        resource_name="pd modes",
        params=list_params or None,
    )
    redacted = [_redact_value(item) for item in items]
    return {"items": redacted, "count": len(redacted)}


def validate_draft_models_options(
    *,
    search: str | None = None,
    algorithm: str | None = None,
) -> tuple[str | None, str | None]:
    """Normalize ``models draft-models`` filter options."""

    return string_or_none(search), string_or_none(algorithm)


def discover_draft_models(
    client: Any,
    *,
    search: str | None = None,
    algorithm: str | None = None,
) -> dict[str, Any]:
    """List catalog draft models for speculative decoding."""

    normalized_search, normalized_algorithm = validate_draft_models_options(
        search=search,
        algorithm=algorithm,
    )
    params: dict[str, Any] = {}
    if normalized_search is not None:
        params["search"] = normalized_search
    if normalized_algorithm is not None:
        params["algorithm"] = normalized_algorithm
    adapter = adapt_client(client)
    items = _collect_paginated_get(
        adapter,
        "/v2/draft-models",
        resource_name="draft models",
        params=params or None,
    )
    redacted = [_redact_value(item) for item in items]
    return {"items": redacted, "count": len(redacted)}


def validate_my_models_options(
    *,
    route_id: int | None = None,
    state: str | None = None,
    search: str | None = None,
    categories: Sequence[str] | None = None,
    sort_by: str | None = None,
    watch: bool = False,
) -> tuple[int | None, str | None, str | None, list[str] | None]:
    """Validate ``models my-models`` arguments before issuing requests."""

    if route_id is not None:
        _require_positive_int(route_id, option="--id", label="Route ID")
        if (
            state is not None
            or search is not None
            or categories is not None
            or sort_by is not None
            or watch
        ):
            raise ArgumentError(
                "--id cannot be combined with --state, --search, --categories, --sort-by, or --watch.",
                details={"reason": "my_models_selector_conflict"},
            )
        return route_id, None, None, None
    if state is not None and state not in ALLOWED_MY_MODEL_STATES:
        raise ValidationError(
            "Invalid state filter.",
            details={
                "state": state,
                "allowed_states": list(ALLOWED_MY_MODEL_STATES),
            },
        )
    normalized_categories = validate_categories_filter(categories, label="Route")
    normalized_search = string_or_none(search)
    validate_sort_by(
        sort_by,
        allowed_fields=MY_MODELS_SORTABLE_FIELDS,
        resource_label="accessible model routes",
    )
    return None, state, normalized_search, normalized_categories


def discover_my_models(
    client: Any,
    *,
    route_id: int | None = None,
    state: str | None = None,
    search: str | None = None,
    categories: Sequence[str] | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    """List accessible model routes or read one accessible route by ID."""

    valid_id, valid_state, normalized_search, normalized_categories = (
        validate_my_models_options(
            route_id=route_id,
            state=state,
            search=search,
            categories=categories,
            sort_by=sort_by,
        )
    )
    normalized_sort_by = validate_sort_by(
        sort_by,
        allowed_fields=MY_MODELS_SORTABLE_FIELDS,
        resource_label="accessible model routes",
    )
    adapter = adapt_client(client)
    if valid_id is not None:
        payload = adapter.get_json(f"/v2/my-models/{valid_id}")
        return {"resource": _redact_value(payload)}

    params: dict[str, Any] = {}
    if valid_state is not None:
        params["state"] = valid_state
    if normalized_search is not None:
        params["search"] = normalized_search
    if normalized_categories:
        params["categories"] = normalized_categories
    if normalized_sort_by is not None:
        params["sort_by"] = normalized_sort_by
    items = _collect_paginated_get(
        adapter,
        "/v2/my-models",
        resource_name="my models",
        params=params or None,
    )
    redacted = [_redact_value(item) for item in items]
    return {"items": redacted, "count": len(redacted)}


def watch_my_models(
    client: Any,
    *,
    events: Any,
    state: str | None = None,
    search: str | None = None,
    categories: Sequence[str] | None = None,
    sort_by: str | None = None,
    watch_timeout: float = 60.0,
    max_events: int | None = None,
) -> dict[str, Any]:
    """Stream watch events for accessible model routes."""
    from ..clients.watch_stream import watch_collection

    _, valid_state, normalized_search, normalized_categories = (
        validate_my_models_options(
            state=state,
            search=search,
            categories=categories,
            sort_by=sort_by,
            watch=True,
        )
    )
    normalized_sort_by = validate_sort_by(
        sort_by,
        allowed_fields=MY_MODELS_SORTABLE_FIELDS,
        resource_label="accessible model routes",
    )
    params: dict[str, Any] = {}
    if valid_state is not None:
        params["state"] = valid_state
    if normalized_search is not None:
        params["search"] = normalized_search
    if normalized_categories:
        params["categories"] = normalized_categories
    if normalized_sort_by is not None:
        params["sort_by"] = normalized_sort_by
    return watch_collection(
        client,
        "/v2/my-models",
        params=params or None,
        resource_name="accessible model route",
        scrub_item=_redact_value,
        scrub_changed=_redact_value,
        watch_timeout=watch_timeout,
        max_events=max_events,
        events=events,
    )
