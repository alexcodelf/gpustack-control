"""Canonical deployment identity projection and drift comparison."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..clients.gpustack_adapter import GPUStackAdapter
from ..core.errors import PlanInvalidError, UserActionRequiredError
from ..core.issues import normalize_positive_org_id
from ..core.urls import derive_public_server_base
from ..core.value_utils import get_field


def same_org_scope(left: Any, right: Any) -> bool:
    """Compare two organization or principal scope values, normalizing positive integers."""
    if left is None or right is None:
        return left is None and right is None
    left_id = normalize_positive_org_id(left)
    right_id = normalize_positive_org_id(right)
    if left_id is not None and right_id is not None:
        return left_id == right_id
    return str(left).strip() == str(right).strip()


def identity_org_scope(
    identity: Mapping[str, Any],
    *,
    environment: Mapping[str, Any] | None = None,
) -> Any:
    """Resolve effective org or principal scope across v2.x and v2.3.1 identity fields."""
    for candidate in (
        identity.get("requested_organization_id"),
        environment.get("organization_id")
        if isinstance(environment, Mapping)
        else None,
        identity.get("organization_id"),
        identity.get("owner_principal_id"),
        identity.get("route_owner_principal_id"),
    ):
        if candidate is not None:
            return candidate
    return None


def require_requested_model_scope(model: Any, organization_id: str | None) -> None:
    """Check the requested resource scope, without claiming authenticated tenancy."""
    if organization_id is None:
        return
    observed = get_field(model, "organization_id")
    if observed is None:
        observed = get_field(model, "owner_principal_id")
    if observed is None:
        raise PlanInvalidError(
            "The model's requested organization scope could not be verified.",
            details={
                "reason": "organization_scope_unverified",
                "requested_organization_id": organization_id,
            },
        )
    if not same_org_scope(observed, organization_id):
        raise PlanInvalidError(
            "Model ownership differs from the requested organization scope.",
            details={
                "reason": "organization_mismatch",
                "requested_organization_id": organization_id,
                "observed_model_scope": observed,
            },
        )


def build_deployment_identity(
    *,
    model: Mapping[str, Any],
    route: Mapping[str, Any],
    targets: Sequence[Mapping[str, Any]],
    server_url: str,
    organization_id: str | None,
    require_unique_target: bool = True,
) -> dict[str, Any]:
    """Project one deployment identity from already observed control-plane data."""

    model_id = get_field(model, "id")
    cluster_id = get_field(model, "cluster_id")
    route_id = get_field(route, "id")
    if (
        type(model_id) is not int
        or type(cluster_id) is not int
        or type(route_id) is not int
    ):
        raise PlanInvalidError(
            "Deployment identity is incomplete.",
            details={"reason": "identity_incomplete"},
        )

    matching_targets = [
        target
        for target in targets
        if target.get("route_id") == route_id and target.get("model_id") == model_id
    ]
    if require_unique_target and (
        len(matching_targets) != 1 or matching_targets[0].get("fallback_status_codes")
    ):
        raise UserActionRequiredError(
            "The deployment does not have one unambiguous route target.",
            details={
                "reason": "target_identity_ambiguous",
                "model_id": model_id,
                "route_id": route_id,
                "target_ids": [target.get("id") for target in matching_targets],
            },
        )

    raw_route = route.get("raw") if isinstance(route.get("raw"), Mapping) else {}
    model_org = get_field(model, "organization_id", None)
    route_org = raw_route.get("organization_id")
    effective_org = model_org if model_org is not None else route_org
    require_requested_model_scope(model, organization_id)

    target_bindings = sorted(
        [
            {
                "id": target.get("id"),
                "weight": target.get("weight"),
                "fallback_status_codes": target.get("fallback_status_codes"),
            }
            for target in matching_targets
            if type(target.get("id")) is int
        ],
        key=lambda binding: binding["id"],
    )
    return {
        "server_url": derive_public_server_base(server_url),
        "organization_id": str(effective_org) if effective_org is not None else None,
        "tenant_context": {
            "status": "unknown",
            "reason": "effective_auth_context_not_observed",
        },
        "requested_organization_id": str(organization_id)
        if organization_id is not None
        else None,
        "model_id": model_id,
        "model_name": get_field(model, "name"),
        "model_created_at": get_field(model, "created_at"),
        "owner_principal_id": get_field(model, "owner_principal_id"),
        "cluster_id": cluster_id,
        "route_id": route_id,
        "route_name": route.get("name"),
        "effective_name": route.get("effective_name"),
        "route_owner_principal_id": route.get("owner_principal_id"),
        "target_ids": [binding["id"] for binding in target_bindings],
        "target_bindings": target_bindings,
    }


def observe_deployment_identity(
    adapter: GPUStackAdapter,
    *,
    model_id: int,
    server_url: str,
    organization_id: str | None,
    route_id: int | None = None,
    require_unique_target: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a model, its route target, and route identity as one projection."""

    model = adapter.get_item_json("models", model_id, resource_name="model")
    targets = adapter.list_items_json(
        "model_route_targets",
        resource_name="route targets",
        params={"model_id": model_id},
        paginate=True,
    )
    model_targets = [target for target in targets if target.get("model_id") == model_id]
    route_ids = sorted(
        {
            target.get("route_id")
            for target in model_targets
            if type(target.get("route_id")) is int
        }
    )
    if route_id is None:
        if len(route_ids) != 1:
            raise UserActionRequiredError(
                "The model does not have one unambiguous route target.",
                details={
                    "reason": "target_identity_ambiguous",
                    "model_id": model_id,
                    "route_ids": route_ids,
                },
            )
        route_id = route_ids[0]
    elif route_id not in route_ids:
        raise UserActionRequiredError(
            "The requested route target is no longer attached to the model.",
            details={
                "reason": "target_identity_drift",
                "field": "route_id",
                "model_id": model_id,
                "route_id": route_id,
            },
        )

    try:
        raw_route = adapter.get_item_json(
            "model_routes", route_id, resource_name="model route"
        )
    except Exception:
        routes = adapter.list_items_json(
            "model_routes",
            resource_name="model routes",
            params={"id": route_id},
            paginate=True,
        )
        raw_route = next((item for item in routes if item.get("id") == route_id), {})
    if raw_route.get("id") != route_id:
        raise UserActionRequiredError(
            "The model route identity could not be verified.",
            details={"reason": "route_identity_unverified", "route_id": route_id},
        )
    route = {
        "id": route_id,
        "name": raw_route.get("name"),
        "effective_name": raw_route.get("effective_name"),
        "owner_principal_id": raw_route.get("owner_principal_id"),
        "raw": raw_route,
    }
    identity = build_deployment_identity(
        model=model,
        route=route,
        targets=model_targets,
        server_url=server_url,
        organization_id=organization_id,
        require_unique_target=require_unique_target,
    )
    return model, identity


def require_route_attribution(
    adapter: GPUStackAdapter, identity: Mapping[str, Any], *, reason: str
) -> None:
    """Require the whole route to serve this model, including fallback targets."""
    targets = adapter.list_items_json(
        "model_route_targets",
        resource_name="route targets",
        params={"route_id": identity["route_id"]},
        paginate=True,
    )
    targets = [item for item in targets if item.get("route_id") == identity["route_id"]]
    if (
        len(targets) != 1
        or targets[0].get("model_id") != identity["model_id"]
        or targets[0].get("fallback_status_codes")
    ):
        raise UserActionRequiredError(
            "This workflow requires a single-model route without fallback targets.",
            details={
                "reason": reason,
                "status": "unknown",
                "model_id": identity["model_id"],
                "route_id": identity["route_id"],
            },
        )


def observe_change_impact(adapter: GPUStackAdapter, model_id: int) -> dict[str, Any]:
    """Project all routes served by a model, independently of the test route."""
    items = adapter.list_items_json(
        "model_route_targets",
        resource_name="route targets",
        params={"model_id": model_id},
        paginate=True,
    )
    if any(type(item.get("model_id")) is not int for item in items):
        raise UserActionRequiredError(
            "Model change impact cannot be established from incomplete targets.",
            details={"reason": "change_impact_unknown", "model_id": model_id},
        )
    targets = [
        {
            key: item.get(key)
            for key in (
                "id",
                "route_id",
                "model_id",
                "weight",
                "fallback_status_codes",
                "created_at",
            )
        }
        for item in items
        if item["model_id"] == model_id
    ]
    if (
        not targets
        or any(
            type(t[k]) is not int or t[k] <= 0
            for t in targets
            for k in ("id", "route_id")
        )
        or len({t["id"] for t in targets}) != len(targets)
    ):
        raise UserActionRequiredError(
            "Model change impact requires complete, unique route target identities.",
            details={"reason": "change_impact_unknown", "model_id": model_id},
        )
    routes = []
    for route_id in sorted({target["route_id"] for target in targets}):
        route = adapter.get_item_json(
            "model_routes", route_id, resource_name="model route"
        )
        if (
            route.get("id") != route_id
            or not isinstance(route.get("name"), str)
            or not route["name"]
        ):
            raise UserActionRequiredError(
                "An affected route could not be identified.",
                details={"reason": "change_impact_unknown", "route_id": route_id},
            )
        routes.append(
            {
                key: route.get(key)
                for key in (
                    "id",
                    "name",
                    "effective_name",
                    "owner_principal_id",
                    "created_at",
                    "access_policy",
                )
            }
        )
    return {
        "model_id": model_id,
        "targets": sorted(targets, key=lambda t: t["id"]),
        "routes": routes,
    }


def identity_mismatches(
    planned: Mapping[str, Any],
    observed: Mapping[str, Any],
    *,
    allow_requested_org_promotion: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return stable field-level differences between two identity projections."""

    mismatches: dict[str, dict[str, Any]] = {}
    for field in ("server_url", "model_id", "cluster_id", "route_id"):
        if planned.get(field) != observed.get(field):
            mismatches[field] = {
                "planned": planned.get(field),
                "current": observed.get(field),
            }
    for field in ("organization_id", "requested_organization_id"):
        if (
            field == "requested_organization_id"
            and allow_requested_org_promotion
            and planned.get(field) is None
        ):
            continue
        if not same_org_scope(planned.get(field), observed.get(field)):
            mismatches[field] = {
                "planned": planned.get(field),
                "current": observed.get(field),
            }
    for field in (
        "model_created_at",
        "owner_principal_id",
        "route_owner_principal_id",
        "route_name",
        "effective_name",
    ):
        if planned.get(field) is not None and planned.get(field) != observed.get(field):
            mismatches[field] = {
                "planned": planned[field],
                "current": observed.get(field),
            }
    if (
        planned.get("target_bindings") is not None
        and observed.get("target_bindings") is not None
    ):
        if planned.get("target_bindings") != observed.get("target_bindings"):
            mismatches["target_bindings"] = {
                "planned": planned.get("target_bindings"),
                "current": observed.get("target_bindings"),
            }
    elif planned.get("target_ids") != observed.get("target_ids"):
        mismatches["route_target"] = {
            "planned": planned.get("target_ids"),
            "current": observed.get("target_ids"),
        }
    return mismatches
