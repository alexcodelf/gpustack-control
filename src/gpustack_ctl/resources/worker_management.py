from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.control_input import validate_sort_by
from ..core.errors import APIError, UserActionRequiredError, ValidationError
from ..core.issues import normalize_positive_org_id
from ..core.redaction import (
    is_sensitive_label_key,
    redact_sensitive_fields,
    scrub_inline_secrets,
)
from ..core.value_utils import string_or_none
from .inventory_management import _validate_label_filters
from .resource_selector import build_update_dry_run_preview
from .write_workflow import run_write

# Exact sortable fields from gpustack==2.3.1 WorkerListParams.sortable_fields.
WORKER_SORTABLE_FIELDS: tuple[str, ...] = (
    "name",
    "state",
    "ip",
    "status.cpu.utilization_rate",
    "status.memory.utilization_rate",
    "gpus",
    "created_at",
    "updated_at",
)


def _build_worker_list_params(
    *,
    cluster_id: int | None = None,
    name: str | None = None,
    search: str | None = None,
    uuid: str | None = None,
    me: bool = False,
    labels: Sequence[str] | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    if cluster_id is not None and (type(cluster_id) is not int or cluster_id <= 0):
        raise ValidationError(
            "cluster id must be positive",
            details={"field": "cluster_id", "request_outcome": "not_sent"},
        )
    for field_name, raw_val in (("name", name), ("search", search), ("uuid", uuid)):
        if raw_val is not None and not isinstance(raw_val, str):
            raise ValidationError(
                f"{field_name} filter must be a string.",
                details={"field": field_name, "request_outcome": "not_sent"},
            )
    if not isinstance(me, bool):
        raise ValidationError(
            "me filter must be a boolean.",
            details={"field": "me", "request_outcome": "not_sent"},
        )
    normalized_sort_by = validate_sort_by(
        sort_by,
        allowed_fields=WORKER_SORTABLE_FIELDS,
        resource_label="workers",
    )
    params: dict[str, Any] = {}
    if cluster_id is not None:
        params["cluster_id"] = cluster_id
    normalized_name = string_or_none(name)
    if normalized_name is not None:
        params["name"] = normalized_name
    normalized_search = string_or_none(search)
    if normalized_search is not None:
        params["search"] = normalized_search
    normalized_uuid = string_or_none(uuid)
    if normalized_uuid is not None:
        params["uuid"] = normalized_uuid
    if me:
        params["me"] = "true"
    if labels:
        params["label"] = _validate_label_filters(labels)
    if normalized_sort_by is not None:
        params["sort_by"] = normalized_sort_by
    return params


def list_workers(
    client: Any,
    *,
    cluster_id: int | None = None,
    name: str | None = None,
    search: str | None = None,
    uuid: str | None = None,
    me: bool = False,
    labels: Sequence[str] | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    """List workers with server-side filters, sorting, and label redaction."""
    params = _build_worker_list_params(
        cluster_id=cluster_id,
        name=name,
        search=search,
        uuid=uuid,
        me=me,
        labels=labels,
        sort_by=sort_by,
    )
    items = [
        _public_worker(item)
        for item in adapt_client(client).list_items_json(
            "workers",
            resource_name="workers",
            params=params or None,
            paginate=True,
        )
    ]
    return {"items": items, "count": len(items)}


def _format_worker_watch_event(event_kind: str, item: dict[str, Any]) -> str:
    parts = [f"worker {event_kind}"]
    if item.get("id") is not None:
        parts.append(f"id={item['id']}")
    if item.get("name"):
        parts.append(f"name={item['name']}")
    if item.get("state"):
        parts.append(f"state={item['state']}")
    if item.get("ip"):
        parts.append(f"ip={item['ip']}")
    return " ".join(parts)


def watch_workers(
    client: Any,
    *,
    events: Any,
    cluster_id: int | None = None,
    name: str | None = None,
    search: str | None = None,
    uuid: str | None = None,
    me: bool = False,
    labels: Sequence[str] | None = None,
    sort_by: str | None = None,
    watch_timeout: float = 60.0,
    max_events: int | None = None,
) -> dict[str, Any]:
    """Stream worker collection watch events via EventStream."""
    from ..clients.watch_stream import watch_collection

    params = _build_worker_list_params(
        cluster_id=cluster_id,
        name=name,
        search=search,
        uuid=uuid,
        me=me,
        labels=labels,
        sort_by=sort_by,
    )
    if me:
        raise ValidationError(
            "--me cannot be combined with --watch because GPUStack 2.3.1 ignores me=true on /v2/workers?watch=true.",
            details={
                "field": "me",
                "reason": "watch_me_unsupported",
                "request_outcome": "not_sent",
            },
        )
    return watch_collection(
        client,
        "/v2/workers",
        params=params or None,
        resource_name="worker",
        scrub_item=_public_worker,
        scrub_changed=_public_worker,
        watch_timeout=watch_timeout,
        max_events=max_events,
        events=events,
        pretty_formatter=_format_worker_watch_event,
    )


def get_worker(client: Any, worker_id: int) -> dict[str, Any]:
    if worker_id <= 0:
        raise ValidationError("worker id must be positive")
    worker = adapt_client(client).get_item_json(
        "workers", worker_id, resource_name="worker"
    )
    if type(worker.get("id")) is not int or worker["id"] != worker_id:
        raise APIError(
            "GPUStack did not return the requested Worker identity.",
            code="worker_identity_unverified",
            details={"id": worker_id},
        )
    return _public_worker(worker)


_UNSET = object()


def validate_worker_update_inputs(
    *,
    maintenance: bool | None = None,
    maintenance_message: str | None | object = _UNSET,
) -> str | None | object:
    """Validate local worker maintenance update fields before remote calls."""
    if maintenance is None and maintenance_message is _UNSET:
        raise ValidationError(
            "Specify --maintenance or --maintenance-message.",
            details={"request_outcome": "not_sent"},
        )
    if maintenance is not None and not isinstance(maintenance, bool):
        raise ValidationError(
            "--maintenance must be enabled or disabled.",
            details={"field": "maintenance", "request_outcome": "not_sent"},
        )
    normalized_message: str | None | object = _UNSET
    if maintenance_message is not _UNSET:
        if maintenance_message is None or maintenance_message == "":
            normalized_message = None
        elif isinstance(maintenance_message, str):
            if not maintenance_message.strip():
                raise ValidationError(
                    "--maintenance-message must contain non-whitespace text, "
                    "or be an empty string to clear it.",
                    details={
                        "field": "maintenance_message",
                        "request_outcome": "not_sent",
                    },
                )
            normalized_message = maintenance_message
        else:
            raise ValidationError(
                "--maintenance-message (maintenance_message) must be a string.",
                details={"field": "maintenance_message", "request_outcome": "not_sent"},
            )
    return normalized_message


def update_worker(
    client: Any,
    worker_id: int,
    *,
    maintenance: bool | None = None,
    maintenance_message: str | None | object = _UNSET,
    yes: bool = False,
    url: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    if type(worker_id) is not int or worker_id <= 0:
        raise ValidationError("worker id must be positive")
    normalized_message = validate_worker_update_inputs(
        maintenance=maintenance,
        maintenance_message=maintenance_message,
    )
    if not dry_run and not yes:
        raise UserActionRequiredError("Worker update requires --yes.")
    adapter = adapt_client(client)
    current = adapter.get_item_json("workers", worker_id, resource_name="worker")
    _verify_worker_identity_and_scope(adapter, current, worker_id=worker_id)
    existing_labels = current.get("labels")
    preserved_labels = (
        dict(existing_labels) if isinstance(existing_labels, dict) else {}
    )
    raw_existing = current.get("maintenance")
    existing = raw_existing if isinstance(raw_existing, dict) else {}
    payload = {
        "name": current.get("name"),
        "labels": preserved_labels,
        "maintenance": {
            "enabled": maintenance
            if maintenance is not None
            else bool(existing.get("enabled", False)),
            "message": normalized_message
            if normalized_message is not _UNSET
            else existing.get("message"),
        },
    }
    if dry_run:
        after_raw = {**current, **payload}
        if "labels" not in current:
            after_raw.pop("labels", None)
        return build_update_dry_run_preview(
            operation="workers update",
            item_id=worker_id,
            before_raw=current,
            after_raw=after_raw,
            fields=["maintenance"],
            public_before=_public_worker(current),
            public_after=_public_worker(after_raw),
            redact_urls=True,
        )
    result = run_write(
        yes=yes,
        url=url,
        operation="workers update",
        resource="workers",
        item_id=worker_id,
        changes={
            **scrub_inline_secrets(redact_sensitive_fields(payload)),
            "labels": _redact_worker_labels(payload.get("labels")),
        },
        write=lambda: _public_worker(
            adapter.update_item_json(
                "workers", worker_id, payload, resource_name="worker"
            )
        ),
        observe=lambda: adapter.get_item_json(
            "workers", worker_id, resource_name="worker"
        ),
        verify=lambda observed: all(
            observed.get(key) == value for key, value in payload.items()
        ),
        before_write=lambda: _ensure_unchanged(adapter, worker_id, current),
    )
    if isinstance(result, dict):
        if isinstance(result.get("resource"), dict):
            result["resource"] = _public_worker(result["resource"])
        result = scrub_inline_secrets(redact_sensitive_fields(result))
    return result


def _ensure_unchanged(adapter: Any, worker_id: int, expected: dict[str, Any]) -> None:
    latest = adapter.get_item_json("workers", worker_id, resource_name="worker")
    _verify_worker_identity_and_scope(adapter, latest, worker_id=worker_id)
    for field in ("name", "labels", "maintenance", "owner_principal_id"):
        if latest.get(field) != expected.get(field):
            raise ValidationError(
                "worker changed while awaiting confirmation; retry the command"
            )


def _redact_worker_labels(raw_labels: Any) -> dict[str, Any]:
    if not isinstance(raw_labels, dict):
        return {}
    redacted: dict[str, Any] = {}
    for key, value in raw_labels.items():
        key_str = str(key)
        if is_sensitive_label_key(key_str):
            redacted[key_str] = "[REDACTED]"
        else:
            redacted[key_str] = scrub_inline_secrets(value)
    return redacted


def _public_worker(item: dict[str, Any]) -> dict[str, Any]:
    redacted = redact_sensitive_fields(item)
    if isinstance(redacted, dict) and isinstance(item.get("labels"), dict):
        redacted["labels"] = _redact_worker_labels(item["labels"])
    cleaned = scrub_inline_secrets(redacted)
    return cleaned if isinstance(cleaned, dict) else {}


def _verify_worker_identity_and_scope(
    adapter: Any, worker: dict[str, Any], *, worker_id: int
) -> None:
    if type(worker.get("id")) is not int or worker["id"] != worker_id:
        raise APIError(
            "GPUStack did not return the requested Worker identity.",
            code="worker_identity_unverified",
            details={
                "id": worker_id,
                "observed_id": worker.get("id"),
                "request_outcome": "not_sent",
            },
        )
    requested = adapter.requested_organization_id()
    if requested is None:
        return
    owner = worker.get("owner_principal_id")
    owner_id = normalize_positive_org_id(owner) if type(owner) is int else None
    if owner_id is None:
        raise ValidationError(
            "The worker's organization scope could not be verified; no write was sent.",
            details={
                "reason": "organization_scope_unverified",
                "requested_organization_id": requested,
                "worker_id": worker_id,
                "request_outcome": "not_sent",
            },
        )
    requested_id = normalize_positive_org_id(requested)
    mismatch = (
        owner_id != requested_id
        if requested_id is not None
        else str(owner_id) != requested
    )
    if mismatch:
        raise ValidationError(
            "Worker ownership differs from the requested organization scope; no write was sent.",
            details={
                "reason": "organization_mismatch",
                "requested_organization_id": requested,
                "worker_id": worker_id,
                "observed_worker_owner_principal_id": owner,
                "request_outcome": "not_sent",
            },
        )
