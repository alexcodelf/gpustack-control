from __future__ import annotations

from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.control_input import build_dry_run_preview, validate_sort_by
from ..core.errors import UserActionRequiredError, ValidationError
from ..core.issues import normalize_positive_org_id
from ..core.redaction import (
    redact_sensitive_fields,
    scrub_inline_secrets,
)
from ..core.value_utils import (
    get_field,
    int_or_none,
)
from .access_management import (
    create_api_key_once,
    delete_api_key_once,
    require_api_key_write_scope,
    validate_created_key,
)
from .resource_selector import build_update_dry_run_preview
from .write_workflow import run_write

# Exact sortable fields from gpustack==2.3.1 ApiKeyListParams.sortable_fields.
API_KEY_SORTABLE_FIELDS: tuple[str, ...] = (
    "name",
    "expires_at",
    "created_at",
    "updated_at",
)


def _scrub_api_key(item: Any) -> Any:
    return scrub_inline_secrets(
        redact_sensitive_fields(item, drop_fields={"value", "key", "token"})
    )


def _key_items(
    client: Any, *, params: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    items = adapt_client(client).list_items_json(
        "api_keys",
        resource_name="api keys",
        params=params,
        paginate=True,
    )
    return [_scrub_api_key(item) for item in items]


def _normalize_user_id_filter(user_id: str | None) -> str | None:
    if user_id is None:
        return None
    normalized = user_id.strip() if isinstance(user_id, str) else ""
    if normalized == "*":
        return "*"
    if normalized.isascii() and normalized.isdigit() and int(normalized) > 0:
        return str(int(normalized))
    raise ValidationError(
        "API key user_id filter must be a positive integer or '*'.",
        details={"user_id": user_id},
    )


def _build_key_list_params(
    *,
    user_id: str | None = None,
    search: str | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    normalized_user_id = _normalize_user_id_filter(user_id)
    if search is not None and not isinstance(search, str):
        raise ValidationError(
            "search filter must be a string.",
            details={"field": "search", "request_outcome": "not_sent"},
        )
    normalized_sort_by = validate_sort_by(
        sort_by,
        allowed_fields=API_KEY_SORTABLE_FIELDS,
        resource_label="API keys",
    )
    params: dict[str, Any] = {}
    if normalized_user_id is not None:
        params["user_id"] = normalized_user_id
    if isinstance(search, str) and search.strip():
        params["search"] = search.strip()
    if normalized_sort_by is not None:
        params["sort_by"] = normalized_sort_by
    return params


def list_keys(
    client: Any,
    *,
    user_id: str | None = None,
    search: str | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    params = _build_key_list_params(
        user_id=user_id,
        search=search,
        sort_by=sort_by,
    )
    items = _key_items(client, params=params or None)
    return {"items": items, "count": len(items)}


def get_key(client: Any, key_id: int) -> dict[str, Any]:
    if key_id <= 0:
        raise ValidationError("api key id must be positive")
    for item in _key_items(client, params={"user_id": "*"}):
        if int_or_none(get_field(item, "id"), coerce=True) == key_id:
            return item
    raise ValidationError("GPUStack API key was not found", details={"id": key_id})


def create_key(
    client: Any,
    payload: dict[str, Any],
    yes: bool = False,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not payload.get("name"):
        raise ValidationError("api key name is required")
    if not payload.get("scope"):
        raise ValidationError("api key scope is required")
    if dry_run:
        return build_dry_run_preview(
            operation="api-keys create",
            method="POST",
            path="/v2/api-keys",
            payload=payload,
        )
    if not yes:
        raise UserActionRequiredError("API key creation requires --yes.")
    adapter = adapt_client(client)
    response = create_api_key_once(adapter, payload)
    raw_value = validate_created_key(
        response,
        payload,
        expected_owner_principal_id=adapter.requested_organization_id(),
    )
    metadata = _scrub_api_key(response)
    metadata["value"] = raw_value
    return metadata


def _field_matches(observed: dict[str, Any], field: str, value: Any) -> bool:
    actual = observed.get(field)
    if field == "description" and value is None:
        return actual is None or actual == ""
    if field == "allowed_model_names" and value is None:
        return actual is None or actual == []
    if (
        field in {"scope", "allowed_model_names"}
        and isinstance(actual, list)
        and isinstance(value, list)
    ):
        return sorted(actual) == sorted(value)
    return type(actual) is type(value) and actual == value


def validate_key_update_payload(payload: dict[str, Any]) -> None:
    """Validate API key update fields locally before remote requests."""
    if not payload:
        raise ValidationError("api key update requires at least one field")
    unsupported = set(payload) - {"description", "scope", "allowed_model_names"}
    if unsupported:
        raise ValidationError(
            "GPUStack API key updates do not support these fields; names are immutable.",
            details={
                "reason": "api_key_update_unsupported_fields",
                "fields": sorted(unsupported),
            },
        )
    if (
        "description" in payload
        and payload["description"] is not None
        and not isinstance(payload["description"], str)
    ):
        raise ValidationError("API key description must be a string or null.")
    if "scope" in payload and (
        not isinstance(payload["scope"], list)
        or not payload["scope"]
        or any(not isinstance(v, str) or not v.strip() for v in payload["scope"])
    ):
        raise ValidationError("API key restrictions must be non-empty string lists.")
    if (
        "allowed_model_names" in payload
        and payload["allowed_model_names"] is not None
        and (
            not isinstance(payload["allowed_model_names"], list)
            or not payload["allowed_model_names"]
            or any(
                not isinstance(v, str) or not v.strip()
                for v in payload["allowed_model_names"]
            )
        )
    ):
        raise ValidationError("API key restrictions must be non-empty string lists.")
    if "scope" in payload and set(payload["scope"]) - {"*", "management", "inference"}:
        raise ValidationError("Unsupported API key permission scope.")


def update_key(
    client: Any,
    key_id: int,
    payload: dict[str, Any],
    yes: bool,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    if key_id <= 0:
        raise ValidationError("api key id must be positive")
    if not payload:
        raise ValidationError("api key update requires at least one field")
    if not dry_run and not yes:
        raise UserActionRequiredError("API key update requires --yes.")
    validate_key_update_payload(payload)
    adapter = adapt_client(client)
    if dry_run:
        if adapter.requested_organization_id() is not None:
            require_api_key_write_scope(adapter, key_id)
        current = get_key(adapter, key_id)
        public_before = _scrub_api_key(current)
        after_raw = {**public_before, **payload}
        public_after = _scrub_api_key(after_raw)
        return build_update_dry_run_preview(
            operation="api-keys update",
            item_id=key_id,
            before_raw=public_before,
            after_raw=after_raw,
            fields=sorted(payload),
            public_before=public_before,
            public_after=public_after,
            equal_fn=lambda field, _before, after: _field_matches(
                public_before, field, after
            ),
            redact_urls=True,
        )
    requested_org = adapter.requested_organization_id()
    requested_org_id = normalize_positive_org_id(requested_org)

    def matches(observed: dict) -> bool:
        if requested_org is not None:
            owner = observed.get("owner_principal_id")
            owner_id = normalize_positive_org_id(owner) if type(owner) is int else None
            mismatch = (
                owner_id != requested_org_id
                if requested_org_id is not None
                else str(owner_id) != requested_org
            )
            if owner_id is None or mismatch:
                return False
        return observed.get("id") == key_id and all(
            _field_matches(observed, field, value) for field, value in payload.items()
        )

    result = run_write(
        yes=yes,
        url="",
        operation="api-keys update",
        resource="api-keys",
        item_id=key_id,
        changes={"fields": sorted(payload)},
        before_write=lambda: require_api_key_write_scope(adapter, key_id),
        write=lambda: adapter.update_item_json(
            "api_keys", key_id, payload, resource_name="api key"
        ),
        observe=lambda: get_key(adapter, key_id),
        verify=matches,
    )
    return _scrub_api_key(result["resource"])


def delete_key(
    client: Any, key_id: int, yes: bool = False, *, dry_run: bool = False
) -> dict[str, Any]:
    if key_id <= 0:
        raise ValidationError("api key id must be positive")
    if dry_run:
        adapter = adapt_client(client)
        if adapter.requested_organization_id() is not None:
            require_api_key_write_scope(adapter, key_id)
        return build_dry_run_preview(
            operation="api-keys delete",
            method="DELETE",
            path=f"/v2/api-keys/{key_id}",
            payload=None,
            details={"id": key_id},
        )
    if not yes:
        raise UserActionRequiredError("API key deletion requires --yes.")
    return delete_api_key_once(adapt_client(client), key_id)
