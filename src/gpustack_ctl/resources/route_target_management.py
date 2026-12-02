from __future__ import annotations

import json
import re
from copy import deepcopy
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.control_input import build_dry_run_preview, validate_sort_by
from ..core.errors import APIError, CLIError, UserActionRequiredError, ValidationError
from ..core.read_deadline import (
    ReadDeadlineExpired,
    bounded_read,
    validate_read_deadline_runtime,
)
from ..core.redaction import (
    redact_sensitive_fields,
    scrub_inline_secrets,
)
from ..core.value_utils import (
    get_field,
    int_or_none,
    string_or_none,
)
from .resource_selector import build_update_dry_run_preview
from .route_identity import require_route_write_scope
from .write_workflow import run_delete, run_write

TARGET_FIELDS = (
    "model_id",
    "provider_id",
    "overridden_model_name",
    "weight",
    "max_running_requests",
    "fallback_status_codes",
)


def normalize_fallback_codes(value: Any) -> Any:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return sorted(set(value))
    return value


def target_field_matches(key: str, observed: Any, expected: Any) -> bool:
    if key == "fallback_status_codes":
        observed = normalize_fallback_codes(observed)
        expected = normalize_fallback_codes(expected)
    return type(observed) is type(expected) and observed == expected


def _require_parent_route_scope(adapter: Any, route_id: int) -> None:
    route = adapter.get_item_json("model_routes", route_id, resource_name="model route")
    require_route_write_scope(adapter, route, route_id=route_id)


def validate_target(
    payload: dict[str, Any], *, allow_id: bool = False
) -> dict[str, Any]:
    """Normalize writable fields without passing unknown keys upstream."""
    allowed = set(TARGET_FIELDS) | ({"id"} if allow_id else set())
    if not isinstance(payload, dict) or set(payload) - allowed:
        raise ValidationError("Target must contain only supported writable fields.")
    if (payload.get("model_id") is None) == (payload.get("provider_id") is None):
        raise ValidationError("Target requires exactly one model_id or provider_id.")
    for field in ("id", "model_id", "provider_id"):
        value = payload.get(field)
        if value is not None and (type(value) is not int or value <= 0):
            raise ValidationError(
                "Target IDs must be positive integers.", details={"field": field}
            )
    weight = payload.get("weight", 0)
    if type(weight) is not int or weight < 0:
        raise ValidationError("Target weight must be a non-negative integer.")
    max_running = payload.get("max_running_requests")
    if max_running is not None and (type(max_running) is not int or max_running < 0):
        raise ValidationError(
            "Target max_running_requests must be null or a non-negative integer.",
            details={"field": "max_running_requests"},
        )
    name = payload.get("overridden_model_name")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValidationError("overridden_model_name must be a non-empty string.")
    if payload.get("provider_id") is not None and name is None:
        raise ValidationError("Provider targets require overridden_model_name.")
    if (
        payload.get("model_id") is not None
        and name is not None
        and not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9_.-]*:[A-Za-z0-9_.:-]*[A-Za-z0-9]", name
        )
    ):
        raise ValidationError(
            "Local target overridden_model_name must be <base_model_name>:<lora_name>."
        )
    codes = payload.get("fallback_status_codes")
    if codes is not None and (
        not isinstance(codes, list)
        or not codes
        or any(c not in ("4xx", "5xx") for c in codes)
    ):
        raise ValidationError(
            "fallback_status_codes must be null or a non-empty list of 4xx/5xx."
        )
    result = {field: payload.get(field) for field in TARGET_FIELDS}
    result["weight"] = weight
    result["max_running_requests"] = max_running
    result["fallback_status_codes"] = sorted(set(codes)) if codes is not None else None
    if payload.get("id") is not None:
        result["id"] = payload["id"]
    return result


def _validate_target_patch_fields(payload: dict[str, Any]) -> None:
    """Validate explicit target update fields locally before remote reads."""
    if (
        "model_id" in payload
        and "provider_id" in payload
        and (payload["model_id"] is None) == (payload["provider_id"] is None)
    ):
        raise ValidationError("Target requires exactly one model_id or provider_id.")
    for field in ("model_id", "provider_id"):
        if field in payload and payload[field] is not None:
            value = payload[field]
            if type(value) is not int or value <= 0:
                raise ValidationError(
                    "Target IDs must be positive integers.", details={"field": field}
                )
    if "weight" in payload:
        weight = payload["weight"]
        if type(weight) is not int or weight < 0:
            raise ValidationError("Target weight must be a non-negative integer.")
    if "max_running_requests" in payload:
        max_running = payload["max_running_requests"]
        if max_running is not None and (
            type(max_running) is not int or max_running < 0
        ):
            raise ValidationError(
                "Target max_running_requests must be null or a non-negative integer.",
                details={"field": "max_running_requests"},
            )
    if "overridden_model_name" in payload:
        name = payload["overridden_model_name"]
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValidationError("overridden_model_name must be a non-empty string.")
        if (
            payload.get("model_id") is not None
            and name is not None
            and not re.fullmatch(
                r"[A-Za-z][A-Za-z0-9_.-]*:[A-Za-z0-9_.:-]*[A-Za-z0-9]", name
            )
        ):
            raise ValidationError(
                "Local target overridden_model_name must be <base_model_name>:<lora_name>."
            )


# Exact sortable fields from gpustack==2.3.1 ModelRouteTargetListParams.sortable_fields.
ROUTE_TARGET_SORTABLE_FIELDS: tuple[str, ...] = (
    "id",
    "created_at",
    "updated_at",
    "name",
    "weight",
    "state",
)


def _build_target_list_params(
    *,
    route_id: int | None = None,
    route_name: str | None = None,
    model_id: int | None = None,
    provider_id: int | None = None,
    name: str | None = None,
    search: str | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    for id_name, id_val in (
        ("route_id", route_id),
        ("model_id", model_id),
        ("provider_id", provider_id),
    ):
        if id_val is not None and (type(id_val) is not int or id_val <= 0):
            raise ValidationError(
                f"{id_name} must be a positive integer",
                details={"field": id_name, "request_outcome": "not_sent"},
            )
    for field_name, raw_val in (
        ("route_name", route_name),
        ("name", name),
        ("search", search),
    ):
        if raw_val is not None and not isinstance(raw_val, str):
            raise ValidationError(
                f"{field_name} filter must be a string.",
                details={"field": field_name, "request_outcome": "not_sent"},
            )
    normalized_sort_by = validate_sort_by(
        sort_by,
        allowed_fields=ROUTE_TARGET_SORTABLE_FIELDS,
        resource_label="route targets",
    )
    params: dict[str, Any] = {}
    if route_id is not None:
        params["route_id"] = route_id
    normalized_route_name = string_or_none(route_name)
    if normalized_route_name is not None:
        params["route_name"] = normalized_route_name
    if model_id is not None:
        params["model_id"] = model_id
    if provider_id is not None:
        params["provider_id"] = provider_id
    normalized_name = string_or_none(name)
    if normalized_name is not None:
        params["name"] = normalized_name
    normalized_search = string_or_none(search)
    if normalized_search is not None:
        params["search"] = normalized_search
    if normalized_sort_by is not None:
        params["sort_by"] = normalized_sort_by
    return params


def _redact_target_record(value: Any) -> Any:
    return scrub_inline_secrets(redact_sensitive_fields(value))


def list_targets(
    client: Any,
    *,
    route_id: int | None = None,
    route_name: str | None = None,
    model_id: int | None = None,
    provider_id: int | None = None,
    name: str | None = None,
    search: str | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    params = _build_target_list_params(
        route_id=route_id,
        route_name=route_name,
        model_id=model_id,
        provider_id=provider_id,
        name=name,
        search=search,
        sort_by=sort_by,
    )
    items = adapt_client(client).list_items_json(
        "model_route_targets",
        resource_name="model route targets",
        params=params or None,
        paginate=True,
    )
    items = [_redact_target_record(item) for item in items]
    return {"items": items, "count": len(items)}


def get_target(client: Any, target_id: int) -> dict[str, Any]:
    if target_id <= 0:
        raise ValidationError("target id must be a positive integer")
    result = list_targets(client)
    for item in result["items"]:
        if int_or_none(get_field(item, "id"), coerce=True) == target_id:
            return item
    raise ValidationError(
        "GPUStack model route target was not found", details={"target_id": target_id}
    )


def update_target(
    client: Any,
    target_id: int,
    payload: dict[str, Any],
    yes: bool,
    *,
    route_id: int | None = None,
    url: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Update once and verify configuration; no-op is observed, never written."""
    if type(target_id) is not int or target_id <= 0:
        raise ValidationError("target id must be a positive integer")
    if isinstance(payload, dict) and "fallback_status_codes" in payload:
        raise ValidationError(
            "PUT /v2/model-route-targets/{id} ignores fallback_status_codes; "
            "use `gpustackctl route-targets set-fallback` instead.",
            details={
                "field": "fallback_status_codes",
                "reason": "fallback_status_codes_use_set_fallback",
                "request_outcome": "not_sent",
            },
        )
    if (
        not isinstance(payload, dict)
        or not payload
        or set(payload) - set(TARGET_FIELDS)
    ):
        raise ValidationError(
            "Route target update requires explicit supported changes."
        )
    if route_id is not None and (type(route_id) is not int or route_id <= 0):
        raise ValidationError("route id must be a positive integer")
    _validate_target_patch_fields(payload)
    if not dry_run and not yes:
        raise UserActionRequiredError("Route target update requires --yes.")
    validate_read_deadline_runtime()
    adapter = adapt_client(client)

    def read_target():
        try:
            return bounded_read(10.0, lambda: get_target(adapter, target_id))
        except ReadDeadlineExpired:
            raise APIError(
                "Target observation exceeded its 10 second limit.",
                code="target_observation_timeout",
            ) from None

    current = read_target()
    if (
        type(current.get("id")) is not int
        or current["id"] != target_id
        or type(current.get("route_id")) is not int
        or current["route_id"] <= 0
    ):
        raise ValidationError("Target response is missing a verifiable identity.")
    if route_id is not None and current["route_id"] != route_id:
        raise ValidationError("route target does not belong to the specified route")
    needs_relationship = any(
        key in payload for key in ("model_id", "provider_id", "overridden_model_name")
    )
    parent_route: dict[str, Any] | None = None
    if adapter.requested_organization_id() is not None or needs_relationship:
        parent_route = adapter.get_item_json(
            "model_routes", current["route_id"], resource_name="model route"
        )
        if (
            type(parent_route.get("id")) is not int
            or parent_route["id"] != current["route_id"]
        ):
            raise ValidationError(
                "GPUStack returned a different route identity than requested; no write was sent.",
                details={
                    "reason": "route_identity_mismatch",
                    "requested_route_id": current["route_id"],
                    "observed_route_id": parent_route.get("id"),
                    "request_outcome": "not_sent",
                },
            )
        if adapter.requested_organization_id() is not None:
            require_route_write_scope(
                adapter, parent_route, route_id=current["route_id"]
            )
    merged = {field: current.get(field) for field in TARGET_FIELDS}
    if merged.get("weight") is None:
        merged["weight"] = 0
    if payload.get("provider_id") is not None:
        type_switched = current.get("model_id") is not None
        merged["model_id"] = None
        if type_switched and "overridden_model_name" not in payload:
            merged["overridden_model_name"] = None
    elif payload.get("model_id") is not None:
        type_switched = current.get("provider_id") is not None
        merged["provider_id"] = None
        if type_switched and "overridden_model_name" not in payload:
            merged["overridden_model_name"] = None
    merged.update(payload)
    merged = validate_target(merged)
    if needs_relationship:
        if parent_route is None:
            raise ValidationError(
                "Parent route metadata was not loaded for target relationship check.",
                details={"request_outcome": "not_sent"},
            )
        target_relationship(adapter, parent_route, merged)
    verification = {"configuration": "unknown", "runtime": "not_checked"}
    check_keys = set(payload) | {"model_id", "provider_id", "overridden_model_name"}
    no_changes = all(
        target_field_matches(key, current.get(key), merged.get(key))
        for key in check_keys
    )
    if dry_run:
        public_before = _redact_target_record(current)
        after_raw = {**current, **merged}
        public_after = _redact_target_record(after_raw)
        diff_fields = sorted(
            set(payload)
            | {
                field
                for field in TARGET_FIELDS
                if not target_field_matches(
                    field, current.get(field), merged.get(field)
                )
            }
        )
        return build_update_dry_run_preview(
            operation="route-targets update",
            item_id=target_id,
            before_raw=current,
            after_raw=after_raw,
            fields=diff_fields,
            public_before=public_before,
            public_after=public_after,
            equal_fn=target_field_matches,
            redact_urls=True,
        )
    if no_changes:
        return {
            "operation": "route-targets update",
            "resource": _redact_target_record(current),
            "phase": "no_changes",
            "request_outcome": "not_sent",
            "observation": {"status": "verified"},
            "verification": {**verification, "configuration": "matched"},
        }
    identity = {
        key: current[key]
        for key in ("id", "route_id", "owner_principal_id", "created_at", "route_name")
        if key in current
    }
    before = {key: current.get(key) for key in (*TARGET_FIELDS, *identity)}

    def matches(observed, expected):
        return isinstance(observed, dict) and all(
            target_field_matches(key, observed.get(key), value)
            for key, value in expected.items()
        )

    def recheck():
        if not matches(read_target(), before):
            raise ValidationError(
                "Target configuration or identity changed before writing; inspect it before a new operation.",
                details={"reason": "target_changed"},
            )
        if adapter.requested_organization_id() is not None:
            _require_parent_route_scope(adapter, current["route_id"])

    def verify(observed):
        matched = matches(observed, {**merged, **identity})
        verification["configuration"] = "matched" if matched else "mismatched"
        return matched

    try:
        result = run_write(
            yes=yes,
            url=url,
            operation="route-targets update",
            resource="route-targets",
            item_id=target_id,
            changes=_redact_target_record(payload),
            before_write=recheck,
            write=lambda: adapter.update_item_json(
                "model_route_targets",
                target_id,
                merged,
                resource_name="model route target",
            ),
            observe=read_target,
            verify=verify,
        )
    except CLIError as error:
        error.data.update(verification=verification)
        error.data = _redact_target_record(error.data)
        raise
    result.update(
        phase="complete", request_outcome="succeeded", verification=verification
    )
    return _redact_target_record(result)


def delete_target(
    client: Any, target_id: int, yes: bool = False, *, dry_run: bool = False
) -> dict[str, Any]:
    if not dry_run and not yes:
        raise UserActionRequiredError("Route target deletion requires --yes.")
    adapter = adapt_client(client)
    route_id: int | None = None
    if adapter.requested_organization_id() is not None:
        current = get_target(adapter, target_id)
        route_id = current.get("route_id")
        if type(route_id) is not int or route_id <= 0:
            raise ValidationError("Target has no reliable route identity.")
        _require_parent_route_scope(adapter, route_id)
    if dry_run:
        return build_dry_run_preview(
            operation="route-targets delete",
            method="DELETE",
            path=f"/v2/model-route-targets/{target_id}",
            payload=None,
            details={"id": target_id},
        )

    def remove() -> dict[str, Any]:
        return adapter.delete_item(
            "model_route_targets", target_id, resource_name="model route target"
        )

    return run_delete(
        resource="route-targets",
        item_id=target_id,
        before_write=(
            (lambda: _require_parent_route_scope(adapter, route_id))
            if route_id is not None
            else None
        ),
        write=remove,
        observe=lambda: {
            "deleted": not any(
                item.get("id") == target_id for item in list_targets(adapter)["items"]
            )
        },
    )


def target_relationship(adapter: Any, route: dict, payload: dict) -> dict:
    collection, linked_id = (
        ("models", payload["model_id"])
        if payload["model_id"] is not None
        else ("model_providers", payload["provider_id"])
    )
    linked = adapter.get_item_json(
        collection, linked_id, resource_name="target resource"
    )
    if type(linked.get("id")) is not int or linked["id"] != linked_id:
        raise ValidationError("Target resource identity does not match.")
    if collection == "model_providers":
        provider_config = linked.get("config")
        if (
            isinstance(provider_config, dict)
            and provider_config.get("type") == "gpustack-lb-typesafe"
        ):
            raise ValidationError(
                f"ModelProvider {linked_id} is a decision service (gpustack-lb-typesafe) "
                "and cannot serve as a route target.",
                details={
                    "reason": "provider_decision_service_unsupported",
                    "provider_id": linked_id,
                    "request_outcome": "not_sent",
                },
            )
    owner, route_owner = (
        linked.get("owner_principal_id"),
        route.get("owner_principal_id"),
    )
    if (
        owner is not None
        and route_owner is not None
        and (type(owner) is not type(route_owner) or owner != route_owner)
    ):
        raise ValidationError("Route and target resource belong to different owners.")
    if collection == "model_providers" and payload["overridden_model_name"] not in [
        m.get("name") for m in (linked.get("models") or []) if isinstance(m, dict)
    ]:
        raise ValidationError("Provider does not expose the requested model.")
    return {
        "route_id": route["id"],
        "route_owner_principal_id": route_owner,
        "resource": collection,
        "id": linked_id,
        "owner_principal_id": owner,
    }


def set_fallback(
    client: Any,
    target_id: int,
    codes: list[str] | None,
    yes: bool,
    *,
    url: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    if (
        type(target_id) is not int
        or target_id <= 0
        or (
            codes is not None
            and (
                not isinstance(codes, list)
                or not codes
                or any(code not in ("4xx", "5xx") for code in codes)
            )
        )
    ):
        raise ValidationError("fallback status codes must be 4xx or 5xx")
    desired = sorted(set(codes)) if codes is not None else None
    if dry_run:
        return build_dry_run_preview(
            operation="route-targets set-fallback",
            method="POST",
            path=f"/v2/model-route-targets/{target_id}/set-fallback",
            payload={"fallback_status_codes": desired},
            details={"id": target_id},
        )
    if not yes:
        raise UserActionRequiredError("Setting fallback requires --yes.")
    adapter = adapt_client(client)
    evidence: dict[str, Any] = {
        "id": target_id,
        "phase": "preflight",
        "request_outcome": "not_sent",
        "observed_before": [],
        "observed_targets": [],
        "observation": {"status": "not_requested"},
    }

    def snapshot(route_id: int, destination: list) -> list[dict]:
        adapter.list_items_json(
            "model_route_targets",
            resource_name="model route targets",
            params={"route_id": route_id},
            paginate=True,
            on_page=lambda items: destination.extend(deepcopy(items)),
        )
        ids = [t.get("id") for t in destination]
        if (
            any(type(i) is not int or i <= 0 for i in ids)
            or len(ids) != len(set(ids))
            or any(
                type(t.get("route_id")) is not int or t["route_id"] != route_id
                for t in destination
            )
            or target_id not in ids
        ):
            raise ValidationError(
                "Route target inventory has missing or conflicting identities."
            )
        return sorted(destination, key=lambda t: t["id"])

    def configuration(items: list[dict]) -> str:
        # Timestamps and runtime state can change independently of this write.
        return json.dumps(
            [
                {
                    **{
                        k: v
                        for k, v in t.items()
                        if k not in {"created_at", "updated_at", "deleted_at", "state"}
                    },
                    "fallback_status_codes": normalize_fallback_codes(
                        t.get("fallback_status_codes")
                    ),
                }
                for t in sorted(items, key=lambda t: t["id"])
            ],
            sort_keys=True,
        )

    def preflight() -> list[dict]:
        current = get_target(adapter, target_id)
        route_id = current.get("route_id")
        if type(route_id) is not int or route_id <= 0:
            raise ValidationError("Target has no reliable route identity.")
        if adapter.requested_organization_id() is not None:
            _require_parent_route_scope(adapter, route_id)
        evidence["route_id"] = route_id
        return snapshot(route_id, evidence["observed_before"])

    try:
        before = bounded_read(10.0, preflight)
    except (CLIError, ReadDeadlineExpired) as exc:
        error = (
            exc
            if isinstance(exc, CLIError)
            else APIError(
                "Fallback preflight exceeded its observation budget.",
                details={"reason": "observation_timeout"},
            )
        )
        error.data = _redact_target_record(evidence)
        raise error from None
    route_id = evidence["route_id"]
    current = next(t for t in before if t["id"] == target_id)
    expected = deepcopy(before)
    # Upstream returns early if this exact assignment already exists. Clearing
    # changes only the selected target; a new non-null assignment clears peers.
    for item in expected:
        if item["id"] == target_id:
            item["fallback_status_codes"] = desired
        elif (
            desired is not None
            and normalize_fallback_codes(current.get("fallback_status_codes"))
            != desired
        ):
            item["fallback_status_codes"] = None
    evidence["expected_targets"] = expected
    evidence["affected_target_ids"] = [
        b["id"]
        for b, e in zip(before, expected, strict=True)
        if configuration([b]) != configuration([e])
    ]

    def recheck() -> None:
        evidence["prewrite_targets"] = []
        latest = bounded_read(
            10.0, lambda: snapshot(route_id, evidence["prewrite_targets"])
        )
        if configuration(latest) != configuration(before):
            raise ValidationError(
                "Route targets changed before writing; inspect them again.",
                details={"reason": "configuration_drift"},
            )
        if adapter.requested_organization_id() is not None:
            _require_parent_route_scope(adapter, route_id)

    def write_fallback() -> None:
        evidence.update(phase="write", request_outcome="unknown")
        adapter.request(
            "POST",
            f"/v2/model-route-targets/{target_id}/set-fallback",
            json_payload={"fallback_status_codes": desired},
        )
        evidence.update(phase="observe", request_outcome="succeeded")

    def observe() -> dict:
        evidence["observation"] = {"status": "incomplete"}
        try:
            after = bounded_read(
                10.0, lambda: snapshot(route_id, evidence["observed_targets"])
            )
        except ReadDeadlineExpired:
            raise APIError(
                "Fallback observation exceeded its budget.",
                details={"reason": "observation_timeout"},
            ) from None
        if configuration(after) != configuration(expected):
            evidence["observation"] = {"status": "mismatched"}
            raise ValidationError("Route-wide fallback effects did not match.")
        return next(t for t in after if t["id"] == target_id)

    try:
        result = run_write(
            yes=yes,
            url=url,
            operation="route-targets set-fallback",
            resource="route-targets",
            item_id=target_id,
            changes={
                "fallback_status_codes": desired,
                "affected_target_ids": evidence["affected_target_ids"],
                "expected_targets": _redact_target_record(expected),
            },
            write=write_fallback,
            observe=observe,
            before_write=recheck,
        )
    except (CLIError, ReadDeadlineExpired) as exc:
        error = (
            exc
            if isinstance(exc, CLIError)
            else APIError(
                "Fallback prewrite observation exceeded its budget.",
                details={"reason": "observation_timeout"},
            )
        )
        evidence.update(
            {
                k: error.details[k]
                for k in ("phase", "request_outcome")
                if k in error.details
            }
        )
        error.data = _redact_target_record({**evidence, **(error.data or {})})
        raise error from None
    return {
        **_redact_target_record(evidence),
        **_redact_target_record(result),
        "phase": "complete",
        "request_outcome": "succeeded",
    }
