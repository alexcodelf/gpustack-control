"""Normalize GPUStack model-file records at one observation seam."""

from __future__ import annotations

from typing import Any

from ..core.redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)
from ..core.value_utils import (
    get_field,
    jsonable,
    string_or_none,
)

_PRIMARY_PATH_FIELDS = ("path", "local_path", "resolved_path")
_FALLBACK_PATH_FIELDS = ("local_dir", "model_path")
_SAFE_FIELDS = (
    "id",
    "path",
    "local_path",
    "resolved_path",
    "worker_id",
    "worker_name",
    "cluster_id",
    "state",
    "ready",
)


def model_file_path(item: Any) -> str | None:
    """Return the first resolved path exposed by a model-file record."""

    for field in _PRIMARY_PATH_FIELDS:
        value = string_or_none(get_field(item, field))
        if value:
            return value
    resolved_paths = get_field(item, "resolved_paths")
    if isinstance(resolved_paths, list):
        for value in resolved_paths:
            path = string_or_none(value)
            if path:
                return path
    for field in _FALLBACK_PATH_FIELDS:
        value = string_or_none(get_field(item, field))
        if value:
            return value
    return None


def absolute_model_file_path(item: Any) -> str | None:
    """Return a model-file path suitable for an explicit local_path input."""

    path = model_file_path(item)
    return path if path and path.startswith("/") else None


def model_file_ready(item: Any) -> bool:
    """Interpret GPUStack's ready state for a model-file record."""

    state = string_or_none(get_field(item, "state"))
    return get_field(item, "ready") is True or state in {
        "ready",
        "available",
        "completed",
    }


_NON_PUBLIC_RELATIONSHIP_FIELDS = frozenset({"instances", "draft_instances"})


def _redact_model_file_payload(payload: Any) -> Any:
    cleaned = redact_sensitive_fields(jsonable(payload))
    cleaned = redact_url_credentials(cleaned, preserve_locations=True)
    return scrub_inline_secrets(cleaned, preserve_url_locations=True)


def redact_model_file_changed_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Scrub model-file watch changed_fields without projecting missing keys."""
    filtered = {
        key: value
        for key, value in payload.items()
        if key not in _NON_PUBLIC_RELATIONSHIP_FIELDS
    }
    cleaned = _redact_model_file_payload(filtered)
    return cleaned if isinstance(cleaned, dict) else {}


def safe_model_file(item: Any) -> dict[str, Any]:
    """Project only non-sensitive identity and readiness fields."""

    projected = {
        key: get_field(item, key)
        for key in _SAFE_FIELDS
        if get_field(item, key) is not None
    }
    cleaned = _redact_model_file_payload(projected)
    return cleaned if isinstance(cleaned, dict) else projected


def model_file_record(item: Any) -> dict[str, Any]:
    """Project a model-file record for the public list command."""

    if not isinstance(item, dict):
        cleaned = _redact_model_file_payload({"raw": item})
        return cleaned if isinstance(cleaned, dict) else {"raw": item}
    path = model_file_path(item)
    projected = {
        key: value
        for key, value in {
            "id": item.get("id"),
            "path": path,
            "local_path": item.get("local_path"),
            "local_dir": item.get("local_dir"),
            "resolved_paths": item.get("resolved_paths"),
            "name": item.get("name"),
            "source": item.get("source"),
            # The Server already carries the repository identity per source, so
            # downstream code can match files to deployments without parsing a
            # cache path that only happens to contain it.
            "model_scope_model_id": item.get("model_scope_model_id"),
            "model_scope_file_path": item.get("model_scope_file_path"),
            "huggingface_repo_id": item.get("huggingface_repo_id"),
            "huggingface_filename": item.get("huggingface_filename"),
            "is_lora": item.get("is_lora"),
            "base_model": item.get("base_model"),
            "cleanup_on_delete": item.get("cleanup_on_delete"),
            "state": item.get("state"),
            "state_message": item.get("state_message"),
            "ready": model_file_ready(item),
            "download_progress": item.get("download_progress"),
            "size": item.get("size"),
            "worker_id": item.get("worker_id"),
            "worker_name": item.get("worker_name"),
            "cluster_id": item.get("cluster_id"),
            "owner_principal_id": item.get("owner_principal_id"),
        }.items()
        if value is not None
    }
    cleaned = _redact_model_file_payload(projected)
    return cleaned if isinstance(cleaned, dict) else projected
