from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from urllib.parse import quote

from ..clients.gpustack_adapter import adapt_client
from ..core.control_input import validate_sort_by
from ..core.errors import APIError, DependencyError, ValidationError
from ..core.redaction import (
    is_sensitive_label_key,
    redact_sensitive_fields,
    scrub_inline_secrets,
    scrub_log_text,
)
from ..core.value_utils import get_field

# Exact sortable fields from gpustack==2.3.1 GPUDeviceListParams.sortable_fields.
GPU_DEVICE_SORTABLE_FIELDS: tuple[str, ...] = (
    "name",
    "index",
    "cluster_id",
    "worker_name",
    "vendor",
    "temperature",
    "core.utilization_rate",
    "memory.utilization_rate",
    "created_at",
    "updated_at",
)


def _encode_path_segment(item_id: str) -> str:
    if item_id in {".", ".."}:
        return item_id.replace(".", "%2E")
    return quote(item_id, safe=":")


def _validate_label_filters(labels: Sequence[str]) -> list[str]:
    validated: list[str] = []
    for entry in labels:
        if not isinstance(entry, str):
            raise ValidationError(
                "Each --label filter must be a KEY=VALUE string.",
                details={"field": "label", "reason": "invalid_label_filter"},
            )
        key, sep, _ = entry.partition("=")
        if sep != "=" or not key:
            raise ValidationError(
                "Each --label filter must use KEY=VALUE syntax with a non-empty key.",
                details={"field": "label", "reason": "invalid_label_filter"},
            )
        validated.append(entry)
    return validated


def _build_inventory_list_params(
    collection: str,
    *,
    cluster_id: int | None = None,
    search: str | None = None,
    labels: Sequence[str] | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if cluster_id is not None:
        params["cluster_id"] = cluster_id
    if search:
        params["search"] = search
    if labels:
        if collection != "workers":
            raise ValidationError(
                f"Label filtering is only supported for workers, not {collection}.",
                details={"field": "label", "collection": collection},
            )
        params["label"] = _validate_label_filters(labels)
    if sort_by is not None:
        if collection == "gpu_devices":
            normalized_sort = validate_sort_by(
                sort_by,
                allowed_fields=GPU_DEVICE_SORTABLE_FIELDS,
                resource_label="GPU devices",
            )
        else:
            normalized_sort = validate_sort_by(sort_by, resource_label=collection)
        if normalized_sort is not None:
            params["sort_by"] = normalized_sort
    return params


def _redact_inventory_record(item: Any) -> Any:
    redacted = redact_sensitive_fields(item)
    if isinstance(redacted, dict) and isinstance(redacted.get("labels"), dict):
        redacted["labels"] = {
            (
                scrub_log_text(k, preserve_url_locations=True)
                if isinstance(k, str)
                else k
            ): (
                "[REDACTED]"
                if isinstance(k, str) and is_sensitive_label_key(k)
                else scrub_inline_secrets(v)
            )
            for k, v in redacted["labels"].items()
        }
    return scrub_inline_secrets(redacted)


def list_inventory(
    client: Any,
    collection: str,
    label: str,
    *,
    cluster_id: int | None = None,
    search: str | None = None,
    labels: Sequence[str] | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    params = _build_inventory_list_params(
        collection,
        cluster_id=cluster_id,
        search=search,
        labels=labels,
        sort_by=sort_by,
    )
    items = [
        _redact_inventory_record(i)
        for i in adapt_client(client).list_items_json(
            collection,
            resource_name=label,
            params=params or None,
            paginate=True,
        )
    ]
    return {"items": items, "count": len(items)}


def _format_gpu_device_watch_event(event_kind: str, item: dict[str, Any]) -> str:
    parts = [f"gpu-device {event_kind}"]
    if item.get("id") is not None:
        parts.append(f"id={item['id']}")
    if item.get("name"):
        parts.append(f"name={item['name']}")
    if item.get("worker_name"):
        parts.append(f"worker={item['worker_name']}")
    return " ".join(parts)


def watch_gpu_devices(
    client: Any,
    *,
    events: Any,
    cluster_id: int | None = None,
    search: str | None = None,
    sort_by: str | None = None,
    watch_timeout: float = 60.0,
    max_events: int | None = None,
) -> dict[str, Any]:
    """Stream GPU device collection watch events via EventStream."""
    from ..clients.watch_stream import watch_collection

    params = _build_inventory_list_params(
        "gpu_devices",
        cluster_id=cluster_id,
        search=search,
        sort_by=sort_by,
    )
    return watch_collection(
        client,
        "/v2/gpu-devices",
        params=params or None,
        resource_name="gpu_device",
        scrub_item=_redact_inventory_record,
        scrub_changed=_redact_inventory_record,
        watch_timeout=watch_timeout,
        max_events=max_events,
        events=events,
        pretty_formatter=_format_gpu_device_watch_event,
    )


def get_inventory(
    client: Any, collection: str, label: str, item_id: str
) -> dict[str, Any]:
    if not isinstance(item_id, str) or not item_id.strip():
        raise ValidationError(f"{label} id is required")
    adapter = adapt_client(client)
    path = f"/v2/{collection.replace('_', '-')}/{_encode_path_segment(item_id)}"
    try:
        item = adapter.get_json(path)
    except DependencyError:
        pass
    except APIError as exc:
        if exc.details.get("status_code") != 405:
            raise
    else:
        observed_id = get_field(item, "id")
        if observed_id is None or str(observed_id) != item_id:
            raise APIError(
                f"GPUStack did not return the requested {label} identity.",
                code="inventory_identity_unverified",
                details={"id": item_id},
            )
        return _redact_inventory_record(item)
    for item in list_inventory(client, collection, label)["items"]:
        if str(get_field(item, "id")) == item_id:
            return item
    raise ValidationError(f"GPUStack {label} was not found", details={"id": item_id})
