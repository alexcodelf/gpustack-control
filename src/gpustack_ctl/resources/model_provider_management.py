"""Model provider inspection and redaction helpers."""

from __future__ import annotations

import hashlib
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.control_input import validate_sort_by
from ..core.errors import ValidationError
from ..core.redaction import (
    redact_sensitive_fields,
    scrub_inline_secrets,
)

COLLECTION = "model_providers"

# hunyuanAuthKey is dropped explicitly because _is_sensitive_field only splits
# api_key/access_key/private_key/secret/token, while auth_key holds a secret.
_PUBLIC_DROP_FIELDS = frozenset({"api_tokens", "hunyuanauthkey"})

# Exact sortable fields from gpustack==2.3.1 ModelProviderListParams.sortable_fields.
MODEL_PROVIDER_SORTABLE_FIELDS: tuple[str, ...] = (
    "id",
    "name",
    "created_at",
    "updated_at",
)


def _hash_only_tokens(raw_tokens: Any) -> list[dict[str, str]]:
    """Convert token entries to hash-only dictionaries without retaining raw secrets."""
    if not isinstance(raw_tokens, list):
        return []
    hashes: list[dict[str, str]] = []
    for entry in raw_tokens:
        if isinstance(entry, dict):
            token_hash = entry.get("hash")
            token_input = entry.get("input")
            if isinstance(token_hash, str) and token_hash:
                hashes.append({"hash": token_hash})
            elif isinstance(token_input, str) and token_input:
                digest = hashlib.sha256(token_input.encode("utf-8")).hexdigest()
                hashes.append({"hash": digest})
        elif isinstance(entry, str) and entry:
            digest = hashlib.sha256(entry.encode("utf-8")).hexdigest()
            hashes.append({"hash": digest})
    return hashes


def _public_provider(raw: Any) -> dict[str, Any]:
    """Return a public provider view with SHA-256 token hashes and redacted URLs."""
    if not isinstance(raw, dict):
        raise ValidationError("GPUStack returned an unexpected model provider payload.")
    raw_tokens = raw.get("api_tokens")
    hashed_tokens = _hash_only_tokens(raw_tokens)
    token_count = (
        len(raw_tokens) if isinstance(raw_tokens, list) else len(hashed_tokens)
    )
    redacted = scrub_inline_secrets(
        redact_sensitive_fields(raw, drop_fields=_PUBLIC_DROP_FIELDS)
    )
    if not isinstance(redacted, dict):
        raise ValidationError("GPUStack returned an unexpected model provider payload.")
    redacted["api_tokens"] = hashed_tokens
    redacted["api_token_count"] = token_count
    return redacted


def _build_provider_list_params(
    *,
    search: str | None = None,
    name: str | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if isinstance(search, str) and search.strip():
        params["search"] = search.strip()
    if name is not None:
        if not isinstance(name, str) or not name.strip():
            raise ValidationError(
                "Model provider --name filter must not be empty.",
                details={"field": "name", "request_outcome": "not_sent"},
            )
        params["name"] = name.strip()
    validated_sort = validate_sort_by(
        sort_by,
        allowed_fields=MODEL_PROVIDER_SORTABLE_FIELDS,
        resource_label="model providers",
    )
    if validated_sort is not None:
        params["sort_by"] = validated_sort
    return params


def list_providers(
    client: Any,
    *,
    search: str | None = None,
    name: str | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    """List visible model providers with redacted credentials."""
    params = _build_provider_list_params(
        search=search,
        name=name,
        sort_by=sort_by,
    )
    items = [
        _public_provider(item)
        for item in adapt_client(client).list_items_json(
            COLLECTION,
            resource_name="model providers",
            params=params or None,
            paginate=True,
        )
    ]
    return {"items": items, "count": len(items)}


def get_provider(client: Any, provider_id: int) -> dict[str, Any]:
    """Retrieve one model provider by positive ID with redacted credentials."""
    if type(provider_id) is not int or provider_id <= 0:
        raise ValidationError("model provider id must be positive")
    return _public_provider(
        adapt_client(client).get_item_json(
            COLLECTION, provider_id, resource_name="model provider"
        )
    )
