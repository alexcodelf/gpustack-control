"""Route-level access info and scoped key helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import APIError, CLIError, DependencyError, ValidationError
from ..core.issues import normalize_positive_org_id, render_issue
from ..core.redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)
from ..core.urls import derive_inference_api_base
from ..core.value_utils import (
    get_field,
    int_or_none,
    string_or_none,
)
from ..inference.inference_smoke import build_decision_payload
from .route_identity import resolve_route_identity
from .write_workflow import run_delete, write_error


@dataclass(slots=True)
class AccessShowOptions:
    route_name: str
    api_key_value: str | None = None


def create_route_access(
    client: Any,
    *,
    management_base_url: str,
    route_name: str,
    key_name: str | None = None,
    description: str | None = None,
    expires_in: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Resolve a route and create a scoped inference API key."""

    validate_key_expiry(expires_in)

    route, warnings = _resolve_route(client, route_name, require_effective_name=True)
    if not route.get("effective_name") or not route.get("identity_verified", False):
        raise ValidationError(
            "The selected route identity could not be verified; refusing to create an access key.",
            details={"route": route_name},
        )
    access_url = derive_inference_api_base(management_base_url)
    allowed_model_names = _allowed_model_names(route)
    adapter = adapt_client(client)
    api_key = create_api_key_once(
        adapter,
        {
            "name": key_name or f"gpustack-route-{route['name']}",
            "description": description or "Scoped inference API key",
            "scope": ["inference"],
            "allowed_model_names": allowed_model_names,
            "expires_in": expires_in,
        },
    )
    raw_key = _validate_scoped_key_or_cleanup(
        adapter,
        api_key=api_key,
        expected_scope=["inference"],
        expected_allowed_model_names=allowed_model_names,
    )
    safe_api_key = _scrub_access_view(
        {k: v for k, v in api_key.items() if k != "value"}
    )
    safe_api_key["value"] = raw_key
    result = _access_payload(
        route=route,
        access_url=access_url,
        api_key_value=raw_key,
        api_key=safe_api_key,
    )
    return result, warnings


def _key_creation_failure_message(
    intent: dict[str, Any], *, rejected: bool, conflicted: bool
) -> str:
    """Name the likely cause when the server rejects a duplicate key name.

    A 409 on this endpoint means the name is taken. Saying so costs nothing and
    spares the caller a secret-free debugging round, because the retry is a
    different --key-name rather than a different credential or scope.
    """
    if not rejected:
        return (
            "API key creation outcome is unknown; the key may exist and its "
            "secret may be unavailable."
        )
    if conflicted:
        return (
            f"API key name {intent.get('name')!r} is already in use, so the server "
            "rejected the new key. Retry with a different --key-name."
        )
    return "GPUStack rejected API key creation."


def validate_key_expiry(expires_in: Any) -> None:
    """Zero explicitly requests no expiry; negative or unrepresentable TTLs are invalid."""
    if expires_in is not None and (
        type(expires_in) is not int
        or expires_in < 0
        or expires_in
        > (datetime.max.replace(tzinfo=UTC) - datetime.now(UTC)).total_seconds()
    ):
        raise ValidationError(
            "API key expiry must be a non-negative, representable number of seconds.",
            details={"reason": "invalid_key_expiry", "expires_in": expires_in},
        )


def key_creation_error(response: Any, *, reason: str, message: str) -> ValidationError:
    """Retain only safe observed creation fields; never expose a rejected secret."""
    response = response if isinstance(response, dict) else {}
    key_id = _created_key_id(response)
    metadata = redact_sensitive_fields(
        {
            field: response[field]
            for field in (
                "name",
                "scope",
                "allowed_model_names",
                "owner_principal_id",
                "created_at",
                "updated_at",
                "expires_at",
            )
            if field in response
        },
        drop_fields={"value", "key", "token"},
    )
    metadata["id"] = key_id
    error = ValidationError(message, details={"reason": reason})
    raw = response.get("value")
    error.data = {
        "resource": "api-keys",
        "id": key_id,
        "phase": "response_validation",
        "request_outcome": "succeeded",
        "observation": {"status": "unverified", "scope": "creation_response"},
        "raw_key_available": isinstance(raw, str) and bool(raw.strip()),
        "metadata": metadata,
        "recovery_command": f"gpustackctl api-keys get --id {key_id} --output json"
        if key_id is not None
        else "gpustackctl api-keys list --output json",
        "recovery_note": "Inspect metadata in the original server and credential context. No usable credential was delivered; do not automatically recreate, rename or revoke the key.",
    }
    return error


def _created_key_id(response: dict[str, Any]) -> int | None:
    key_id = response.get("id")
    return key_id if type(key_id) is int and key_id > 0 else None


def validate_created_key(
    response: Any,
    payload: dict[str, Any],
    *,
    expected_owner_principal_id: str | None = None,
) -> str:
    """Check the one-time response before either entrypoint delivers its secret."""
    if not isinstance(response, dict) or _created_key_id(response) is None:
        raise key_creation_error(
            response,
            reason="api_key_identity_unverified",
            message="API key creation was accepted but returned no reliable identity.",
        )
    for field in ("scope", "allowed_model_names"):
        expected = payload.get(field)
        actual = response.get(field)
        if field == "allowed_model_names" and expected is None:
            matches = field in response and (actual is None or actual == [])
        else:
            matches = (
                isinstance(actual, list)
                and all(isinstance(item, str) and item.strip() for item in actual)
                and isinstance(expected, list)
                and set(actual) == set(expected)
            )
        if not matches:
            raise key_creation_error(
                response,
                reason="api_key_restrictions_unverified",
                message="API key creation was accepted but returned unverified permission or model restrictions.",
            )
    if expected_owner_principal_id is not None and "owner_principal_id" in response:
        owner = response.get("owner_principal_id")
        owner_int = normalize_positive_org_id(owner) if type(owner) is int else None
        expected_int = normalize_positive_org_id(expected_owner_principal_id)
        mismatch = owner_int is None or (
            owner_int != expected_int
            if expected_int is not None
            else str(owner_int) != expected_owner_principal_id
        )
        if mismatch:
            raise key_creation_error(
                response,
                reason="api_key_organization_mismatch",
                message="API key creation was accepted in a different organization scope than requested.",
            )
    raw_value = response.get("value")
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise key_creation_error(
            response,
            reason="api_key_secret_unavailable",
            message="GPUStack API key response did not include a usable secret value",
        )
    return raw_value


def _expiry_within_limit(
    response: dict, expires_in: int, submitted_at: datetime
) -> bool:
    try:
        expires = datetime.fromisoformat(response["expires_at"].replace("Z", "+00:00"))
        now = datetime.now(UTC)
        # Bound the deadline by the request interval, allowing five seconds of
        # clock skew without treating a shorter lifetime as the requested TTL.
        return (
            expires.tzinfo is not None
            and expires > now
            and (expires - submitted_at).total_seconds() >= expires_in - 5
            and (expires - now).total_seconds() <= expires_in + 5
        )
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
        return False


def create_api_key_once(adapter: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Preserve safe creation intent when the one-time secret response is lost."""
    validate_key_expiry(payload.get("expires_in"))
    intent = {
        field: payload.get(field)
        for field in ("name", "scope", "allowed_model_names", "expires_in")
    }
    submitted_at = datetime.now(UTC)
    try:
        response = adapter.post_json("/v2/api-keys", payload)
    except (Exception, KeyboardInterrupt) as cause:
        error = write_error(cause)
        outcome = error.details["request_outcome"]
        rejected = outcome == "failed"
        status_code = error.details.get("status_code")
        conflicted = rejected and status_code == 409
        report = {
            "resource": "api-keys",
            "id": None,
            "phase": "write",
            "request_outcome": outcome,
            "intent": intent,
            "recovery_command": "gpustackctl api-keys list --output json",
            "recovery_note": "Inspect visible metadata in the original context. Names or masked values do not prove ownership; do not automatically recreate or revoke a key.",
        }
        if conflicted:
            report["conflict"] = {
                "field": "name",
                "requested_name": intent.get("name"),
                "reason": "name_in_use",
            }
        if outcome == "succeeded":
            error.message = (
                "API key creation was accepted, but its response could not be observed safely; "
                "the key exists and its one-time secret may be unavailable."
            )
        elif outcome != "not_sent":
            error.message = _key_creation_failure_message(
                intent, rejected=rejected, conflicted=conflicted
            )
        error.details["status_code"] = status_code
        if conflicted:
            error.details.update(
                reason="key_name_conflict",
                requested_name=intent.get("name"),
                retry_hint="Choose another name with --key-name.",
            )
        error.data = report
        raise error from None

    if (
        payload.get("expires_in")
        and isinstance(response, dict)
        and isinstance(response.get("value"), str)
        and response["value"].strip()
        and not _expiry_within_limit(response, payload["expires_in"], submitted_at)
    ):
        raise key_creation_error(
            response,
            reason="api_key_expiry_unverified",
            message="API key creation was accepted, but the requested finite expiry was not verified.",
        )
    return response


def show_route_access(
    client: Any,
    *,
    management_base_url: str,
    options: AccessShowOptions,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Show the access shape for an existing route."""

    route, warnings = _resolve_route(
        client, options.route_name, require_effective_name=True
    )
    if "/" not in options.route_name:
        warnings = [
            warning
            for warning in warnings
            if warning.get("code") != "effective_route_name_unverified"
        ]
    access_url = derive_inference_api_base(management_base_url)
    api_key_value = string_or_none(options.api_key_value, coerce=True)
    if api_key_value is None:
        warnings.append(
            render_issue(
                code="api_key_value_unavailable",
                message="Raw API key values are only available when the key is created; access show returns null unless an explicit API key value is provided.",
            )
        )
    result = _access_payload(
        route=route,
        access_url=access_url,
        api_key_value=api_key_value,
        api_key=None,
    )
    return result, warnings


def require_api_key_write_scope(adapter: Any, key_id: int) -> None:
    """Refuse an API key write when its owner does not match the requested Org."""
    requested = adapter.requested_organization_id()
    if requested is None:
        return
    items = adapter.list_items_json(
        "api_keys",
        resource_name="api keys",
        params={"user_id": "*"},
        paginate=True,
    )
    key = next(
        (
            item
            for item in items
            if int_or_none(get_field(item, "id"), coerce=True) == key_id
        ),
        None,
    )
    if key is None:
        raise ValidationError(
            "GPUStack API key was not found; no write was sent.",
            details={
                "reason": "api_key_not_found",
                "id": key_id,
                "requested_organization_id": requested,
                "request_outcome": "not_sent",
            },
        )
    owner = get_field(key, "owner_principal_id")
    if type(owner) is not int or owner <= 0:
        raise ValidationError(
            "The API key's organization scope could not be verified; no write was sent.",
            details={
                "reason": "organization_scope_unverified",
                "requested_organization_id": requested,
                "api_key_id": key_id,
                "request_outcome": "not_sent",
            },
        )
    owner_int = normalize_positive_org_id(owner)
    requested_int = normalize_positive_org_id(requested)
    mismatch = (
        owner_int != requested_int
        if requested_int is not None
        else str(owner) != requested
    )
    if mismatch:
        raise ValidationError(
            "API key ownership differs from the requested organization scope; no write was sent.",
            details={
                "reason": "organization_mismatch",
                "requested_organization_id": requested,
                "api_key_id": key_id,
                "observed_owner_principal_id": owner,
                "request_outcome": "not_sent",
            },
        )


def delete_api_key_once(
    adapter: Any,
    key_id: int,
    *,
    verify_requested_scope: bool = True,
) -> dict[str, Any]:
    """Revoke one explicit ID and check the same context's visible key inventory."""

    def observe() -> dict[str, bool]:
        items = adapter.list_items_json(
            "api_keys",
            resource_name="api keys",
            params={"user_id": "*"},
            paginate=True,
        )
        if any(_created_key_id(item) is None for item in items):
            raise DependencyError("API key inventory contains an unverified identity.")
        return {"deleted": not any(item["id"] == key_id for item in items)}

    return run_delete(
        resource="api-keys",
        item_id=key_id,
        before_write=(
            (lambda: require_api_key_write_scope(adapter, key_id))
            if verify_requested_scope
            else None
        ),
        write=lambda: adapter.request("DELETE", f"/v2/api-keys/{key_id}"),
        observe=observe,
    )


def revoke_api_key(
    client: Any,
    *,
    api_key_id: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Revoke one API key by explicit id without retrieving its secret value."""

    if api_key_id <= 0:
        raise ValidationError(
            "API key id must be greater than zero.",
            details={"api_key_id": api_key_id},
        )
    result = delete_api_key_once(adapt_client(client), api_key_id)
    return {**result, "revoked": True, "api_key": {"id": api_key_id}}, []


def _resolve_route(
    client: Any, route_name: str, *, require_effective_name: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    adapter = adapt_client(client)
    route_identity, warnings = resolve_route_identity(
        client, route_name, require_effective_name=require_effective_name
    )
    bound_models: list[dict[str, Any]] = []
    bound_providers: list[dict[str, Any]] = []
    provider_names: dict[int, str | None] = {}
    seen_provider_targets: set[tuple[int, str | None]] = set()
    route_id = route_identity["id"]
    route_lookup_name = route_identity["lookup_name"]
    try:
        targets = adapter.list_items_json(
            "model_route_targets",
            resource_name="model route targets",
            params={"route_id": route_id},
            paginate=True,
        )
    except DependencyError:
        warnings.append(
            render_issue(
                code="route_binding_lookup_unavailable",
                message="GPUStack client does not expose route binding lookup capability; bound models remain unknown.",
            )
        )
        targets = []

    model_ids = sorted(
        {
            int_or_none(get_field(item, "model_id"), coerce=True)
            for item in targets
            if int_or_none(get_field(item, "model_id"), coerce=True) is not None
        }
    )
    for model_id in model_ids:
        model = adapter.get_item("models", model_id, resource_name="model")
        bound_models.append(
            {
                "id": int_or_none(get_field(model, "id"), coerce=True),
                "name": string_or_none(get_field(model, "name"), coerce=True),
            }
        )

    for item in targets:
        provider_id = int_or_none(get_field(item, "provider_id"), coerce=True)
        if provider_id is None:
            continue
        overridden_model_name = string_or_none(
            get_field(item, "overridden_model_name"), coerce=True
        )
        pair = (provider_id, overridden_model_name)
        if pair in seen_provider_targets:
            continue
        seen_provider_targets.add(pair)
        if provider_id not in provider_names:
            try:
                provider = adapter.get_item_json(
                    "model_providers", provider_id, resource_name="model provider"
                )
                provider_names[provider_id] = string_or_none(
                    get_field(provider, "name"), coerce=True
                )
            except (APIError, DependencyError):
                provider_names[provider_id] = None
        bound_providers.append(
            {
                "provider_id": provider_id,
                "provider_name": provider_names[provider_id],
                "overridden_model_name": overridden_model_name,
            }
        )

    if len(bound_models) > 1:
        warnings.append(
            render_issue(
                code="effective_model_name_ambiguous",
                message="Route currently binds multiple models; using the raw route name for access scoping.",
            )
        )
    elif route_identity.get("effective_name") is None:
        warnings.append(
            render_issue(
                code="effective_model_name_unresolved",
                message="GPUStack route did not expose an effective model name; using the raw route name for access snippets.",
            )
        )

    access_payload = adapter.get_json(f"/v2/model-routes/{route_id}/access")
    return {
        "id": route_id,
        "name": _scrub_access_view(route_lookup_name),
        "effective_name": _scrub_access_view(route_identity["effective_name"]),
        "effective_name_source": route_identity["effective_name_source"],
        "requested_name": _scrub_access_view(route_identity["requested_name"]),
        "requested_effective_name": _scrub_access_view(
            route_identity.get("requested_effective_name")
        ),
        "lookup_name": _scrub_access_view(route_lookup_name),
        "identity_verified": route_identity["identity_verified"],
        "identity_warning_code": route_identity["identity_warning_code"],
        "access_policy": _scrub_access_view(
            route_identity["access_policy"]
            or string_or_none(get_field(access_payload, "access_policy"), coerce=True)
        ),
        "ready_targets": route_identity["ready_targets"],
        "target_count": route_identity["target_count"],
        "owner_principal_id": route_identity["owner_principal_id"],
        "categories": _scrub_access_view(route_identity.get("categories")),
        "bound_models": _scrub_access_view(bound_models),
        "bound_providers": _scrub_access_view(bound_providers),
        "principals": _scrub_access_view(_extract_access_principals(access_payload)),
    }, warnings


def _scrub_access_view(value: Any) -> Any:
    return scrub_inline_secrets(
        redact_url_credentials(
            redact_sensitive_fields(value),
            preserve_locations=True,
        ),
        preserve_url_locations=True,
    )


def _extract_access_principals(access_payload: Any) -> list[Any]:
    if not isinstance(access_payload, dict):
        return []
    if "principals" in access_payload and isinstance(
        access_payload["principals"], list
    ):
        return list(access_payload["principals"])
    items = access_payload.get("items")
    return list(items) if isinstance(items, list) else []


def _allowed_model_names(route: dict[str, Any]) -> list[str]:
    name = route.get("effective_name")
    return [name or route["name"]]


def _validate_scoped_key_or_cleanup(
    adapter: Any,
    *,
    api_key: dict[str, Any],
    expected_scope: list[str],
    expected_allowed_model_names: list[str],
) -> str:
    try:
        return validate_created_key(
            api_key,
            {
                "scope": expected_scope,
                "allowed_model_names": expected_allowed_model_names,
            },
            expected_owner_principal_id=adapter.requested_organization_id(),
        )
    except ValidationError as error:
        reason = error.details["reason"]
    api_key = api_key if isinstance(api_key, dict) else {}
    actual_scope = _string_list(api_key.get("scope"))
    actual_allowed = _string_list(api_key.get("allowed_model_names"))
    raw_key = string_or_none(api_key.get("value"))
    key_id = _created_key_id(api_key)
    cleanup = _cleanup_created_api_key(adapter, key_id=key_id)

    details = {
        "reason": reason,
        "request_outcome": "succeeded",
        "expected_scope": expected_scope,
        "actual_scope": actual_scope,
        "expected_allowed_model_names": expected_allowed_model_names,
        "actual_allowed_model_names": actual_allowed,
        "api_key_id": key_id,
        "raw_key_available": raw_key is not None,
        "cleanup": cleanup,
    }
    if reason == "api_key_organization_mismatch":
        details["requested_organization_id"] = adapter.requested_organization_id()
        details["observed_owner_principal_id"] = api_key.get("owner_principal_id")
    if cleanup["succeeded"] is not True:
        details["cleanup_required"] = True

    raise DependencyError(
        "GPUStack API key creation did not return a usable scoped inference key; refusing to hand out an incomplete key.",
        details=details,
    )


def _cleanup_created_api_key(adapter: Any, *, key_id: int | None) -> dict[str, Any]:
    cleanup: dict[str, Any] = {
        "attempted": False,
        "succeeded": None,
        "api_key_id": key_id,
        "request_outcome": "not_sent",
        "verification": {"resource": "unknown", "scope": "current_context"},
    }
    if key_id is None:
        return cleanup

    cleanup["attempted"] = True
    try:
        result = delete_api_key_once(adapter, key_id, verify_requested_scope=False)
    except CLIError as exc:
        cleanup.update(exc.data)
        cleanup["succeeded"] = False if cleanup["request_outcome"] == "failed" else None
        cleanup["error"] = {"code": exc.code, "message": exc.message}
    else:
        cleanup.update(result)
        cleanup["succeeded"] = True
    return cleanup


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        text = string_or_none(item, coerce=True, allow_enum=True)
        if text is not None:
            result.append(text)
    return result


_ACCESS_CATEGORY_PRIORITY = (
    "llm",
    "embedding",
    "reranker",
    "decision",
    "image",
    "text_to_speech",
    "speech_to_text",
)


def _endpoint_example(
    *,
    access_url: str,
    model_name: str,
    categories: Any,
) -> dict[str, Any]:
    base = access_url.rstrip("/")
    normalized = (
        {
            item.strip().lower()
            for item in categories
            if isinstance(item, str) and item.strip()
        }
        if isinstance(categories, (list, tuple))
        else set()
    )
    category = next(
        (item for item in _ACCESS_CATEGORY_PRIORITY if item in normalized),
        "llm",
    )
    specs: dict[str, tuple[str, str, str, dict[str, Any]]] = {
        "llm": (
            "chat_completions",
            "/chat/completions",
            "application/json",
            {"model": model_name, "messages": [{"role": "user", "content": "Hello"}]},
        ),
        "embedding": (
            "embeddings",
            "/embeddings",
            "application/json",
            {"model": model_name, "input": "Hello"},
        ),
        "reranker": (
            "rerank",
            "/rerank",
            "application/json",
            {"model": model_name, "query": "Hello", "documents": ["Hello"]},
        ),
        "decision": (
            "decision",
            "/systemone",
            "application/json",
            build_decision_payload(
                model_name,
                "Select the right candidate for a quick summary request.",
            ),
        ),
        "image": (
            "image",
            "/images/generations",
            "application/json",
            {"model": model_name, "prompt": "A serene mountain landscape"},
        ),
        "text_to_speech": (
            "text_to_speech",
            "/audio/speech",
            "application/json",
            {"model": model_name, "input": "Hello", "voice": "alloy"},
        ),
        "speech_to_text": (
            "speech_to_text",
            "/audio/transcriptions",
            "multipart/form-data",
            {"model": model_name, "file": "@sample.wav"},
        ),
    }
    protocol, path, content_type, payload = specs[category]
    example: dict[str, Any] = {
        "protocol": protocol,
        "method": "POST",
        "url": f"{base}{path}",
        "content_type": content_type,
    }
    if content_type == "multipart/form-data":
        example["form_fields"] = payload
    else:
        example["body"] = payload
    return example


def _access_payload(
    *,
    route: dict[str, Any],
    access_url: str,
    api_key_value: str | None,
    api_key: dict[str, Any] | None,
) -> dict[str, Any]:
    model_name = route.get("effective_name") or route["name"]
    allowed_model_names = _allowed_model_names(route)
    result = {
        "route": route,
        "access": {
            "access_url": access_url,
            "model": model_name,
            "allowed_model_names": allowed_model_names,
            "scope": ["inference"],
            "api_key": api_key_value,
        },
        "snippets": {
            "openai": {
                "base_url": access_url,
                "api_key": api_key_value,
                "model": model_name,
            },
            "openclaw": {
                "api_base_url": access_url,
                "api_key": api_key_value,
                "model_id": model_name,
            },
            "endpoint_example": _endpoint_example(
                access_url=access_url,
                model_name=model_name,
                categories=route.get("categories"),
            ),
        },
    }
    if api_key is not None:
        result["api_key"] = api_key
    return result
