"""Inspect GPUStack inference backends."""

from __future__ import annotations

from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import APIError, ValidationError
from ..core.redaction import (
    has_credential_arguments,
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)

COLLECTION = "inference_backends"
PATH = "/v2/inference-backends"
_BACKEND_SOURCES = ("built_in", "community", "custom")

_ALWAYS_OPAQUE_FIELDS = frozenset(
    {
        "default_run_command",
        "default_entrypoint",
        "default_env",
        "run_command",
        "entrypoint",
        "env",
    }
)
_PARAM_LIST_FIELDS = frozenset({"default_backend_param", "common_parameters"})


def _is_clean_param_list(value: Any) -> bool:
    """Return True only when a parameter list contains no credentials or URL secrets."""
    if value is None:
        return True
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        return False
    if has_credential_arguments(value):
        return False
    if redact_sensitive_fields(value) != value:
        return False
    if redact_url_credentials(value, preserve_locations=True) != value:
        return False
    for entry in value:
        if entry.startswith("-"):
            flag = entry.split("=", 1)[0].lstrip("-")
            if flag and redact_sensitive_fields({flag: "probe"}) == {}:
                return False
        elif "=" in entry:
            key = entry.split("=", 1)[0].strip()
            if key and redact_sensitive_fields({key: "probe"}) == {}:
                return False
    return True


def _build_backend_list_params(
    *,
    search: str | None = None,
    backend_source: str | None = None,
    community: bool | None = None,
    include_deprecated: bool | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if search:
        params["search"] = search
    if backend_source is not None:
        if (
            not isinstance(backend_source, str)
            or backend_source not in _BACKEND_SOURCES
        ):
            raise ValidationError(
                "backend_source must be one of: built_in, community, custom.",
                details={
                    "field": "backend_source",
                    "value": backend_source,
                    "request_outcome": "not_sent",
                },
            )
        params["backend_source"] = backend_source
    if community is not None:
        if type(community) is not bool:
            raise ValidationError(
                "community must be a boolean.",
                details={"field": "community", "request_outcome": "not_sent"},
            )
        params["community"] = "true" if community else "false"
    if include_deprecated is not None:
        if type(include_deprecated) is not bool:
            raise ValidationError(
                "include_deprecated must be a boolean.",
                details={"field": "include_deprecated", "request_outcome": "not_sent"},
            )
        params["include_deprecated"] = "true" if include_deprecated else "false"
    return params


def list_backends(
    client: Any,
    *,
    search: str | None = None,
    backend_source: str | None = None,
    community: bool | None = None,
    include_deprecated: bool | None = None,
) -> dict[str, Any]:
    params = _build_backend_list_params(
        search=search,
        backend_source=backend_source,
        community=community,
        include_deprecated=include_deprecated,
    )
    items = [
        _public_backend(item)
        for item in adapt_client(client).list_items_json(
            COLLECTION,
            resource_name="inference backends",
            params=params or None,
            paginate=True,
        )
    ]
    return {"items": items, "count": len(items)}


def list_backend_catalog(
    client: Any,
    *,
    cluster_id: int | None = None,
) -> dict[str, Any]:
    """Read the merged inference-backend catalog from GET /v2/inference-backends/list."""
    if cluster_id is not None and (type(cluster_id) is not int or cluster_id <= 0):
        raise ValidationError(
            "cluster_id must be a positive integer.",
            details={"field": "cluster_id", "request_outcome": "not_sent"},
        )
    params = {"cluster_id": cluster_id} if cluster_id is not None else None
    raw = adapt_client(client).get_json(f"{PATH}/list", params=params)
    if not isinstance(raw, dict) or not isinstance(raw.get("items"), list):
        raise APIError(
            "GPUStack returned an unexpected inference backend catalog payload.",
            code="invalid_response",
            details={"path": f"{PATH}/list"},
        )
    items = [_public_backend(item) for item in raw["items"]]
    result: dict[str, Any] = {"items": items, "count": len(items)}
    if cluster_id is not None:
        result["cluster_id"] = cluster_id
    return result


def get_backend(client: Any, backend_id: int) -> dict[str, Any]:
    if type(backend_id) is not int or backend_id <= 0:
        raise ValidationError("inference backend id must be positive")
    return _public_backend(
        adapt_client(client).get_item_json(
            COLLECTION, backend_id, resource_name="inference backend"
        )
    )


def _strip_dirty_param_fields(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if key in _PARAM_LIST_FIELDS and not _is_clean_param_list(item):
                continue
            cleaned[key] = _strip_dirty_param_fields(item)
        return cleaned
    if isinstance(value, list):
        return [_strip_dirty_param_fields(item) for item in value]
    return value


def _public_backend(raw: Any) -> dict[str, Any]:
    """Omit opaque command and env fields; expose parameter lists only when clean."""
    if not isinstance(raw, dict):
        raise ValidationError("GPUStack returned an unexpected backend payload.")
    stripped = _strip_dirty_param_fields(raw)
    item = redact_sensitive_fields(stripped, drop_fields=_ALWAYS_OPAQUE_FIELDS)
    if not isinstance(item, dict):
        raise ValidationError("GPUStack returned an unexpected backend payload.")
    redacted = redact_url_credentials(item)
    if not isinstance(redacted, dict):
        raise ValidationError("GPUStack returned an unexpected backend payload.")
    scrubbed = scrub_inline_secrets(redacted)
    return scrubbed if isinstance(scrubbed, dict) else redacted
