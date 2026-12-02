"""Shared route identity resolution for model and access workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import APIError, DependencyError, ValidationError
from ..core.issues import normalize_positive_org_id, render_issue
from ..core.value_utils import get_field, int_or_none, string_or_none

ALLOWED_MODEL_CATEGORIES: tuple[str, ...] = (
    "llm",
    "embedding",
    "image",
    "reranker",
    "speech_to_text",
    "text_to_speech",
    "decision",
    "unknown",
)


def validate_categories_filter(
    categories: Sequence[str] | None, *, label: str = "Model"
) -> list[str] | None:
    """Validate optional category filters before issuing management requests."""
    if categories is None:
        return None
    if not isinstance(categories, (list, tuple)):
        raise ValidationError(f"Invalid {label} categories.")
    normalized: list[str] = []
    seen: set[str] = set()
    for item in categories:
        if not isinstance(item, str) or item not in ALLOWED_MODEL_CATEGORIES:
            raise ValidationError(
                f"Invalid {label} categories.",
                details={
                    "categories": list(categories),
                    "allowed_categories": list(ALLOWED_MODEL_CATEGORIES),
                },
            )
        if item not in seen:
            seen.add(item)
            normalized.append(item)
    return normalized


def ensure_chat_completions_route_category(
    route: Mapping[str, Any],
    route_identity: dict[str, Any],
    *,
    operation: str,
) -> None:
    """Reject non-LLM route categories before sending POST /v1/chat/completions."""
    raw = route.get("categories")
    if raw is None and isinstance(route.get("raw"), Mapping):
        raw = route["raw"].get("categories")
    if not isinstance(raw, (list, tuple)):
        return
    categories = [
        item.strip() for item in raw if isinstance(item, str) and item.strip()
    ]
    normalized = {item.lower() for item in categories}
    if not categories or "llm" in normalized or "unknown" in normalized:
        return
    raise ValidationError(
        f"Route category {', '.join(categories)} does not accept POST /v1/chat/completions; {operation} was not sent.",
        details={
            "reason": "unsupported_route_category",
            "categories": categories,
            "supported_categories": ["llm"],
            "request_count": 0,
            "remote_consumption_unknown": False,
            "route": route_identity,
        },
    )


def require_route_write_scope(adapter: Any, route: Any, *, route_id: int) -> None:
    """Refuse a write when the route owner does not match the requested Org."""
    requested = adapter.requested_organization_id()
    if requested is None:
        return
    observed_route_id = int_or_none(get_field(route, "id"), coerce=True)
    if observed_route_id != route_id:
        raise ValidationError(
            "GPUStack returned a different route identity than requested; no write was sent.",
            details={
                "reason": "route_identity_mismatch",
                "requested_route_id": route_id,
                "observed_route_id": observed_route_id,
                "request_outcome": "not_sent",
            },
        )
    owner = get_field(route, "owner_principal_id")
    owner_id = normalize_positive_org_id(owner) if type(owner) is int else None
    if owner_id is None:
        raise ValidationError(
            "The route's organization scope could not be verified; no write was sent.",
            details={
                "reason": "organization_scope_unverified",
                "requested_organization_id": requested,
                "route_id": route_id,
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
            "Route ownership differs from the requested organization scope; no write was sent.",
            details={
                "reason": "organization_mismatch",
                "requested_organization_id": requested,
                "route_id": route_id,
                "observed_route_owner_principal_id": owner,
                "request_outcome": "not_sent",
            },
        )


def resolve_route_identity(
    client: Any, route_name: str, require_effective_name: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Resolve a route selector and report whether identity matching was verified."""

    adapter = adapt_client(client)
    requested = string_or_none(route_name, coerce=True)
    if requested is None:
        raise ValidationError("Route name cannot be empty.")

    warnings: list[dict[str, Any]] = []
    lookup_name = requested
    identity_verified = True
    identity_warning_code: str | None = None
    qualified_name: str | None = None
    qualified_source: str | None = None

    matches = _lookup_routes_by_name(adapter, lookup_name)
    if not matches and "/" in requested:
        lookup_name = requested.rsplit("/", 1)[-1]
        suffix_matches = _lookup_routes_by_name(adapter, lookup_name)
        candidates = []
        matches = []
        for item in suffix_matches:
            route_id = int_or_none(get_field(item, "id"), coerce=True)
            raw_name = string_or_none(get_field(item, "name")) or lookup_name
            name, source = _qualified_effective_name(adapter, item, raw_name)
            candidates.append({"route_id": route_id, "effective_name": name})
            if name == requested:
                matches.append(item)
                if len(matches) == 1:
                    qualified_name, qualified_source = name, source
        if suffix_matches and not matches:
            reason = (
                "effective_route_name_mismatch"
                if any(item["effective_name"] is not None for item in candidates)
                else "effective_route_name_unverified"
            )
            raise ValidationError(
                "GPUStack route suffix matched but no route exposed the requested effective_name.",
                details={
                    "route_name": lookup_name,
                    "requested_route": requested,
                    "route_ids": [item["route_id"] for item in candidates],
                    "candidate_routes": candidates,
                    "reason": reason,
                },
            )
        if len(matches) > 1:
            raise ValidationError(
                "Multiple GPUStack routes matched the requested route name.",
                details={
                    "route_name": lookup_name,
                    "requested_route": requested,
                    "route_ids": [item["route_id"] for item in candidates],
                    "candidate_routes": candidates,
                },
            )
    if not matches:
        raise ValidationError(
            "GPUStack model route was not found.", details={"route_name": requested}
        )
    if len(matches) > 1:
        raise ValidationError(
            "Multiple GPUStack routes matched the requested route name.",
            details={
                "route_name": lookup_name,
                "requested_route": requested,
                "route_ids": [
                    int_or_none(get_field(item, "id"), coerce=True) for item in matches
                ],
                "candidate_routes": [
                    {
                        "route_id": int_or_none(get_field(item, "id"), coerce=True),
                        "effective_name": _candidate_effective_name(
                            adapter,
                            route=item,
                            raw_name=lookup_name,
                        ),
                    }
                    for item in matches
                ],
            },
        )

    route = matches[0]
    route_id = int_or_none(get_field(route, "id"), coerce=True)
    if route_id is None:
        raise ValidationError(
            "GPUStack model route response was missing route id.",
            details={"route_name": lookup_name},
        )

    effective_name = string_or_none(get_field(route, "effective_name"), coerce=True)
    requested_effective_name = requested if "/" in requested else None
    effective_name_source = "route_effective_name" if effective_name else None
    if qualified_name is not None:
        effective_name, effective_name_source = qualified_name, qualified_source
    if require_effective_name and effective_name is None:
        effective_name, observation = _observe_effective_name(adapter, route)
        if effective_name is None:
            effective_name, effective_name_source = _infer_effective_name_from_owner(
                adapter,
                route_name=string_or_none(get_field(route, "name")) or lookup_name,
                owner_principal_id=int_or_none(
                    get_field(route, "owner_principal_id"), coerce=True
                ),
            )
        if effective_name is not None:
            effective_name_source = effective_name_source or "my_model_name"
        else:
            owner_id = int_or_none(get_field(route, "owner_principal_id"), coerce=True)
            if owner_id is None:
                effective_name = string_or_none(get_field(route, "name"))
                effective_name_source = "raw_route_name"
            else:
                identity_verified = False
                identity_warning_code = "effective_route_name_unverified"
            warnings = [w for w in warnings if w["code"] != identity_warning_code]
            if identity_warning_code:
                warnings.append(
                    render_issue(
                        code=identity_warning_code,
                        message="GPUStack did not provide a verified inference name for this route.",
                        details={"route_id": route_id, **observation},
                    )
                )
    if require_effective_name and effective_name is not None:
        if requested_effective_name and requested_effective_name != effective_name:
            raise ValidationError(
                "The route's observed inference name differs from the requested name.",
                details={"route": requested, "effective_name": effective_name},
            )
        identity_verified = True
        identity_warning_code = None
        warnings = [
            w for w in warnings if w["code"] != "effective_route_name_unverified"
        ]

    return {
        "id": route_id,
        "name": string_or_none(get_field(route, "name"), coerce=True) or lookup_name,
        "effective_name": effective_name,
        "effective_name_source": effective_name_source,
        "requested_name": requested,
        "requested_effective_name": requested_effective_name,
        "lookup_name": lookup_name,
        "identity_verified": identity_verified,
        "identity_warning_code": identity_warning_code,
        "access_policy": string_or_none(get_field(route, "access_policy"), coerce=True),
        "ready_targets": int_or_none(get_field(route, "ready_targets"), coerce=True),
        "target_count": int_or_none(get_field(route, "targets"), coerce=True),
        "owner_principal_id": int_or_none(
            get_field(route, "owner_principal_id"), coerce=True
        ),
        "categories": (
            [
                item.strip()
                for item in raw_categories
                if isinstance(item, str) and item.strip()
            ]
            if isinstance(
                raw_categories := get_field(route, "categories"), (list, tuple)
            )
            else []
        ),
        "raw": route,
    }, warnings


def _observe_effective_name(adapter: Any, route: Any) -> tuple[str | None, dict]:
    route_id = int_or_none(get_field(route, "id"), coerce=True)
    try:
        visible = adapter.get_json(f"/v2/my-models/{route_id}")
    except (APIError, DependencyError) as exc:
        return None, {
            "reason": "consumption_view_unavailable",
            "error_code": exc.code,
            "status_code": exc.details.get("status_code"),
        }
    owner = get_field(route, "owner_principal_id")
    name = string_or_none(visible.get("name"))
    raw_name = string_or_none(get_field(route, "name"))
    if (
        type(visible.get("id")) is not int
        or visible["id"] != route_id
        or (owner is not None and visible.get("owner_principal_id") != owner)
        or name is None
        or name.startswith("/")
        or (
            name != raw_name
            and (name.count("/") != 1 or name.rsplit("/", 1)[-1] != raw_name)
        )
    ):
        raise ValidationError(
            "GPUStack consumption view did not match the selected route identity.",
            details={"route_id": route_id, "reason": "consumption_identity_mismatch"},
        )
    return name, {}


def _candidate_effective_name(adapter: Any, *, route: Any, raw_name: str) -> str | None:
    name, _ = _qualified_effective_name(adapter, route, raw_name)
    return name


def _qualified_effective_name(
    adapter: Any, route: Any, raw_name: str
) -> tuple[str | None, str | None]:
    observed = string_or_none(get_field(route, "effective_name"), coerce=True)
    if observed:
        return observed, "route_effective_name"
    visible, _ = _observe_effective_name(adapter, route)
    if visible:
        return visible, "my_model_name"
    return _infer_effective_name_from_owner(
        adapter,
        route_name=raw_name,
        owner_principal_id=int_or_none(
            get_field(route, "owner_principal_id"), coerce=True
        ),
    )


def _effective_name_from_organization(
    owner: Any, *, route_name: str
) -> tuple[str | None, str | None]:
    # GPUStack only prefixes routes owned by non-platform ORG principals;
    # personal USER-owned and platform-Org routes stay unprefixed.
    if get_field(owner, "is_personal") is True:
        return route_name, "personal_principal_owner"
    name = string_or_none(get_field(owner, "name"), coerce=True)
    if get_field(owner, "is_platform") is True or name == "default":
        return route_name, "platform_principal_organization"
    if name:
        return f"{name}/{route_name}", "owner_principal_organization"
    return None, None


def _lookup_my_organization(
    adapter: Any, owner_principal_id: int
) -> dict[str, Any] | None:
    try:
        response = adapter.request("GET", "/v2/users/me/organizations")
        payload = response.json()
    except (APIError, DependencyError, AttributeError, ValueError, TypeError):
        return None
    if not isinstance(payload, list):
        return None
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        org = entry.get("organization")
        if not isinstance(org, dict):
            continue
        org_id = get_field(org, "id")
        if type(org_id) is int and org_id == owner_principal_id:
            return org
    return None


def _infer_effective_name_from_owner(
    adapter: Any,
    *,
    route_name: str,
    owner_principal_id: int | None,
) -> tuple[str | None, str | None]:
    if owner_principal_id is None:
        return None, None
    my_org = _lookup_my_organization(adapter, owner_principal_id)
    if my_org is not None:
        return _effective_name_from_organization(my_org, route_name=route_name)
    try:
        owner = adapter.get_json(f"/v2/organizations/{owner_principal_id}")
    except (APIError, DependencyError):
        return None, None
    if (
        type(get_field(owner, "id")) is not int
        or get_field(owner, "id") != owner_principal_id
    ):
        raise ValidationError(
            "GPUStack did not return the requested route owner identity.",
            details={
                "owner_principal_id": owner_principal_id,
                "source": "owner_principal_organization",
                "reason": "owner_principal_identity_mismatch",
            },
        )
    return _effective_name_from_organization(owner, route_name=route_name)


def _lookup_routes_by_name(adapter: Any, route_name: str) -> list[Any]:
    items = adapter.list_items_json(
        "model_routes",
        resource_name="model routes",
        params={"name": route_name},
        paginate=True,
    )
    return [
        item
        for item in items
        if (string_or_none(get_field(item, "name"), coerce=True) or "") == route_name
    ]
