"""Read-only GPUStack model instance listing and detail retrieval."""

from __future__ import annotations

from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import APIError, ValidationError
from ..core.redaction import (
    redact_sensitive_fields,
    scrub_inline_secrets,
)
from ..core.value_utils import (
    get_field,
    int_or_none,
    jsonable,
    string_or_none,
)
from .instance_redaction import redact_instance_record

# Exact 9 states from gpustack==2.3.1 ModelInstanceStateEnum.
MODEL_INSTANCE_STATES: tuple[str, ...] = (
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
_MODEL_INSTANCE_STATE_SET = frozenset(MODEL_INSTANCE_STATES)


def _validate_positive_id(value: Any, *, field: str, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValidationError(
            f"{label} must be a positive integer.",
            details={"reason": "invalid_positive_id", "field": field, "value": value},
        )
    return value


def validate_instance_state(state: Any) -> str | None:
    """Validate an optional model instance state filter against gpustack==2.3.1 states."""
    if state is None:
        return None
    if not isinstance(state, str):
        raise ValidationError(
            "Invalid model instance state.",
            details={
                "reason": "invalid_instance_state",
                "state": state,
                "allowed_states": list(MODEL_INSTANCE_STATES),
            },
        )
    stripped_state = state.strip()
    if not stripped_state:
        return None
    if stripped_state not in _MODEL_INSTANCE_STATE_SET:
        raise ValidationError(
            f"Invalid model instance state: {stripped_state!r}.",
            details={
                "reason": "invalid_instance_state",
                "state": state,
                "allowed_states": list(MODEL_INSTANCE_STATES),
            },
        )
    return stripped_state


def _build_instance_list_params(
    *,
    model_id: int | None = None,
    worker_id: int | None = None,
    cluster_id: int | None = None,
    state: str | None = None,
    search: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if model_id is not None:
        _validate_positive_id(model_id, field="model_id", label="Model ID")
    if worker_id is not None:
        _validate_positive_id(worker_id, field="worker_id", label="Worker ID")
    if cluster_id is not None:
        _validate_positive_id(cluster_id, field="cluster_id", label="Cluster ID")

    normalized_state = validate_instance_state(state)

    if search is not None and not isinstance(search, str):
        raise ValidationError(
            "Search filter must be a string.",
            details={"reason": "invalid_search", "search": search},
        )
    normalized_search = string_or_none(search)

    params: dict[str, Any] = {}
    if model_id is not None:
        params["model_id"] = model_id
    if worker_id is not None:
        params["worker_id"] = worker_id
    if cluster_id is not None:
        params["cluster_id"] = cluster_id
    if normalized_state is not None:
        params["state"] = normalized_state
    if normalized_search is not None:
        params["search"] = normalized_search

    filters: dict[str, Any] = {
        "model_id": model_id,
        "worker_id": worker_id,
        "cluster_id": cluster_id,
        "state": normalized_state,
        "search": normalized_search,
    }
    return params, filters


def list_instances(
    client: Any,
    *,
    model_id: int | None = None,
    worker_id: int | None = None,
    cluster_id: int | None = None,
    state: str | None = None,
    search: str | None = None,
) -> dict[str, Any]:
    """List model instances with optional server-side filters and redaction."""

    params, filters = _build_instance_list_params(
        model_id=model_id,
        worker_id=worker_id,
        cluster_id=cluster_id,
        state=state,
        search=search,
    )
    raw_items = adapt_client(client).list_items_json(
        "model_instances",
        resource_name="model instances",
        params=params or None,
        paginate=True,
    )
    items = [redact_instance_record(item) for item in raw_items]
    return {
        "items": items,
        "count": len(items),
        "filters": filters,
    }


def _format_instance_watch_event(event_kind: str, item: dict[str, Any]) -> str:
    parts = [f"model-instance {event_kind}"]
    if item.get("id") is not None:
        parts.append(f"id={item['id']}")
    if item.get("name"):
        parts.append(f"name={item['name']}")
    if item.get("state"):
        parts.append(f"state={item['state']}")
    if item.get("model_name"):
        parts.append(f"model={item['model_name']}")
    return " ".join(parts)


def watch_instances(
    client: Any,
    *,
    events: Any,
    model_id: int | None = None,
    worker_id: int | None = None,
    cluster_id: int | None = None,
    state: str | None = None,
    search: str | None = None,
    watch_timeout: float = 60.0,
    max_events: int | None = None,
) -> dict[str, Any]:
    """Stream model instance collection watch events via EventStream."""
    from ..clients.watch_stream import watch_collection

    params, _ = _build_instance_list_params(
        model_id=model_id,
        worker_id=worker_id,
        cluster_id=cluster_id,
        state=state,
        search=search,
    )
    return watch_collection(
        client,
        "/v2/model-instances",
        params=params or None,
        resource_name="model instance",
        scrub_item=redact_instance_record,
        scrub_changed=redact_instance_record,
        watch_timeout=watch_timeout,
        max_events=max_events,
        events=events,
        pretty_formatter=_format_instance_watch_event,
    )


def get_instance(
    client: Any,
    instance_id: int,
    *,
    check_configuration: bool = False,
) -> dict[str, Any]:
    """Retrieve one model instance and optionally verify configuration freshness."""

    _validate_positive_id(instance_id, field="id", label="Model instance ID")
    adapter = adapt_client(client)
    path = f"/model-instances/{instance_id}"

    if check_configuration:
        try:
            response = adapter.request(
                "GET",
                path,
                params={"check_configuration": "true"},
            )
        except APIError as exc:
            if exc.details.get("status_code") == 409:
                raise APIError(
                    "The deployment configuration changed before launch.",
                    code="configuration_stale",
                    details={
                        "reason": "configuration_stale",
                        "instance_id": instance_id,
                        "status_code": 409,
                    },
                ) from exc
            raise
        try:
            raw = response.json()
        except Exception as exc:
            raise APIError(
                "GPUStack returned invalid JSON.",
                details={"path": path},
            ) from exc
        if not isinstance(raw, dict):
            raise APIError(
                "GPUStack returned a non-object model instance payload.",
                details={"path": path},
            )
    else:
        raw = adapter.get_item_json(
            "model_instances",
            instance_id,
            resource_name="model instance",
        )

    observed_id = int_or_none(get_field(raw, "id"), coerce=True)
    if observed_id != instance_id:
        raise APIError(
            "GPUStack did not return the requested model instance identity.",
            code="instance_identity_unverified",
            details={"instance_id": instance_id, "observed_id": observed_id},
        )

    return {
        "instance": redact_instance_record(raw),
        "check_configuration": bool(check_configuration),
        "configuration_fresh": True if check_configuration else None,
    }


def get_instance_log_options(client: Any, instance_id: int) -> dict[str, Any]:
    """Read and redact per-worker serve log options for one model instance."""

    _validate_positive_id(instance_id, field="id", label="Model instance ID")
    path = f"/v2/model-instances/{instance_id}/log-options"
    raw = adapt_client(client).get_json(path)
    main_worker_id = raw.get("main_worker_id")
    if main_worker_id is not None and type(main_worker_id) is not int:
        raise APIError(
            "GPUStack returned an unexpected model instance log-options payload.",
            details={"path": path, "resource": "model instance log-options"},
        )
    raw_workers = raw.get("workers", [])
    if not isinstance(raw_workers, list) or not all(
        isinstance(item, dict) for item in raw_workers
    ):
        raise APIError(
            "GPUStack returned an unexpected model instance log-options payload.",
            details={"path": path, "resource": "model instance log-options"},
        )
    redacted_workers = [
        scrub_inline_secrets(redact_sensitive_fields(jsonable(worker)))
        for worker in raw_workers
    ]
    return {
        "instance_id": instance_id,
        "main_worker_id": main_worker_id,
        "workers": redacted_workers,
    }
