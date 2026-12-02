from __future__ import annotations

from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.control_input import validate_sort_by
from ..core.errors import APIError, ValidationError
from ..core.redaction import (
    is_sensitive_label_key,
    redact_sensitive_fields,
    scrub_inline_secrets,
)
from ..core.value_utils import (
    jsonable,
    string_or_none,
)

# Exact sortable fields from gpustack==2.3.1 ClusterListParams.sortable_fields.
CLUSTER_SORTABLE_FIELDS: tuple[str, ...] = (
    "name",
    "provider",
    "state",
    "workers",
    "ready_workers",
    "gpus",
    "models",
    "created_at",
    "updated_at",
)


def _public_cluster(item: Any) -> Any:
    """Keep cluster output free of field-named, inline, and URL-embedded credentials."""

    return scrub_inline_secrets(redact_sensitive_fields(item))


def _redact_topology_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip field-named secrets, slash-suffixed secret labels, and URL credentials."""
    redacted = _public_cluster(payload)
    if not isinstance(redacted, dict):
        return redacted
    raw_workers = payload.get("workers")
    pub_workers = redacted.get("workers")
    if isinstance(raw_workers, list) and isinstance(pub_workers, list):
        for idx, pub_worker in enumerate(pub_workers):
            if not isinstance(pub_worker, dict):
                continue
            raw_worker = raw_workers[idx] if idx < len(raw_workers) else None
            raw_has_labels = isinstance(raw_worker, dict) and isinstance(
                raw_worker.get("labels"), dict
            )
            labels = pub_worker.get("labels")
            if isinstance(labels, dict):
                pub_worker["labels"] = {
                    str(k): v
                    for k, v in labels.items()
                    if not is_sensitive_label_key(str(k))
                }
            elif raw_has_labels:
                pub_worker["labels"] = {}
            location = pub_worker.get("location")
            if isinstance(location, dict):
                for loc in location.values():
                    if isinstance(loc, dict) and is_sensitive_label_key(
                        str(loc.get("key") or "")
                    ):
                        if loc.get("value") is not None:
                            loc["value"] = "[REDACTED]"
                        if loc.get("discovered_value") is not None:
                            loc["discovered_value"] = "[REDACTED]"
    suggestions = redacted.get("suggestions")
    if isinstance(suggestions, list):
        redacted["suggestions"] = [
            item
            for item in suggestions
            if isinstance(item, dict)
            and not is_sensitive_label_key(str(item.get("key") or ""))
        ]
    return redacted


def _build_cluster_list_params(
    *,
    name: str | None = None,
    search: str | None = None,
    mine: bool = False,
    gpu_instance_enabled: bool | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    for field_name, raw_val in (("name", name), ("search", search)):
        if raw_val is not None and not isinstance(raw_val, str):
            raise ValidationError(
                f"{field_name} filter must be a string.",
                details={"field": field_name, "request_outcome": "not_sent"},
            )
    if not isinstance(mine, bool):
        raise ValidationError(
            "mine filter must be a boolean.",
            details={"field": "mine", "request_outcome": "not_sent"},
        )
    if gpu_instance_enabled is not None and type(gpu_instance_enabled) is not bool:
        raise ValidationError(
            "gpu_instance_enabled filter must be a boolean.",
            details={"field": "gpu_instance_enabled", "request_outcome": "not_sent"},
        )
    normalized_sort_by = validate_sort_by(
        sort_by,
        allowed_fields=CLUSTER_SORTABLE_FIELDS,
        resource_label="clusters",
    )
    params: dict[str, Any] = {}
    normalized_name = string_or_none(name)
    if normalized_name is not None:
        params["name"] = normalized_name
    normalized_search = string_or_none(search)
    if normalized_search is not None:
        params["search"] = normalized_search
    if mine:
        params["mine"] = "true"
    if gpu_instance_enabled is not None:
        params["gpu_instance_enabled"] = "true" if gpu_instance_enabled else "false"
    if normalized_sort_by is not None:
        params["sort_by"] = normalized_sort_by
    return params


def list_clusters(
    client: Any,
    *,
    name: str | None = None,
    search: str | None = None,
    mine: bool = False,
    gpu_instance_enabled: bool | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    """List visible clusters with optional name, search, ownership, GPU-instance, and sort filters."""
    params = _build_cluster_list_params(
        name=name,
        search=search,
        mine=mine,
        gpu_instance_enabled=gpu_instance_enabled,
        sort_by=sort_by,
    )
    items = [
        _public_cluster(i)
        for i in adapt_client(client).list_items_json(
            "clusters",
            resource_name="clusters",
            params=params or None,
            paginate=True,
        )
    ]
    return {"items": items, "count": len(items)}


def get_cluster(client: Any, cluster_id: int) -> dict[str, Any]:
    if type(cluster_id) is not int or cluster_id <= 0:
        raise ValidationError("cluster id must be positive")
    item = adapt_client(client).get_item_json(
        "clusters", cluster_id, resource_name="cluster"
    )
    return _public_cluster(item)


def get_cluster_access(client: Any, cluster_id: int) -> dict[str, Any]:
    """Verify cluster visibility and return redacted principal access grants."""
    if type(cluster_id) is not int or cluster_id <= 0:
        raise ValidationError("cluster id must be positive")
    cluster = get_cluster(client, cluster_id)
    observed_id = cluster.get("id")
    if observed_id is not None and observed_id != cluster_id:
        raise APIError(
            "GPUStack did not return the requested cluster identity.",
            code="cluster_identity_unverified",
            details={"cluster_id": cluster_id, "observed_id": observed_id},
        )
    path = f"/v2/clusters/{cluster_id}/access"
    response = adapt_client(client).request("GET", path)
    try:
        decoded = response.json()
    except Exception as exc:
        raise APIError(
            "GPUStack returned invalid JSON.",
            details={"path": path, "resource": "cluster access"},
        ) from exc
    if not isinstance(decoded, list) or not all(
        isinstance(item, dict) for item in decoded
    ):
        raise APIError(
            "GPUStack returned an unexpected cluster access payload.",
            details={"path": path, "resource": "cluster access"},
        )
    items = [_public_cluster(jsonable(item)) for item in decoded]
    return {"cluster_id": cluster_id, "items": items, "count": len(items)}


def get_cluster_topology(client: Any, cluster_id: int) -> dict[str, Any]:
    """Read and redact the live topology tree and worker labels for one cluster."""
    if type(cluster_id) is not int or cluster_id <= 0:
        raise ValidationError("cluster id must be positive")
    raw = adapt_client(client).get_json(f"/v2/clusters/{cluster_id}/topology")
    return _redact_topology_response(raw)
