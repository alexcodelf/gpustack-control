"""Model Route management and target replacement rules."""

from __future__ import annotations

import json
import re
from math import isfinite
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.control_input import build_dry_run_preview, validate_sort_by
from ..core.errors import UserActionRequiredError, ValidationError
from ..core.issues import normalize_positive_org_id
from ..core.redaction import (
    redact_sensitive_fields,
    scrub_inline_secrets,
)
from .resource_selector import build_update_dry_run_preview
from .route_identity import require_route_write_scope, validate_categories_filter
from .route_target_management import (
    TARGET_FIELDS,
    list_targets,
    target_field_matches,
    target_relationship,
    validate_target,
)
from .write_workflow import observe_deleted, run_creation, run_delete, run_write

RESERVED_ROUTE_PLUGIN_META_KEYS = frozenset(
    {"lb", "lb_mode", "least-load", "session-affinity", "decision-service", "fallback"}
)
SUPPORTED_ROUTE_PLUGINS = ("lb", "least-load", "session-affinity", "decision-service")
CAPABILITY_ROUTE_PLUGINS = ("least-load", "session-affinity", "decision-service")


def _positive_plugin_weight(value: Any, *, plugin: str) -> int | float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValidationError(
            f"plugins.{plugin}.weight must be null or a positive finite number."
        )
    return value


def _validate_lb_plugin(section: dict[str, Any]) -> dict[str, Any]:
    extra = set(section) - {"enabled", "health", "reject", "max_body_bytes"}
    if extra:
        raise ValidationError(
            f"plugins.lb contains unsupported field(s): {', '.join(sorted(extra))}."
        )
    enabled = section.get("enabled", True)
    if type(enabled) is not bool:
        raise ValidationError("plugins.lb.enabled must be a boolean.")
    health = section.get("health", {})
    if not isinstance(health, dict):
        raise ValidationError("plugins.lb.health must be an object.")
    health_extra = set(health) - {
        "fail_open",
        "unhealthy_threshold",
        "cooldown_ms",
        "ramp_ms",
    }
    if health_extra:
        raise ValidationError(
            "plugins.lb.health contains unsupported field(s): "
            f"{', '.join(sorted(health_extra))}."
        )
    fail_open = health.get("fail_open")
    if fail_open is not None and type(fail_open) is not bool:
        raise ValidationError("plugins.lb.health.fail_open must be null or a boolean.")
    normalized_health: dict[str, Any] = {"fail_open": fail_open}
    for key in ("unhealthy_threshold", "cooldown_ms", "ramp_ms"):
        val = health.get(key)
        if val is not None and (type(val) is not int or val < 1):
            raise ValidationError(
                f"plugins.lb.health.{key} must be null or an integer >= 1."
            )
        normalized_health[key] = val
    reject = section.get(
        "reject", {"status": 503, "message": "no healthy model instance available"}
    )
    if not isinstance(reject, dict):
        raise ValidationError("plugins.lb.reject must be an object.")
    reject_extra = set(reject) - {"status", "message"}
    if reject_extra:
        raise ValidationError(
            "plugins.lb.reject contains unsupported field(s): "
            f"{', '.join(sorted(reject_extra))}."
        )
    status = reject.get("status", 503)
    if type(status) is not int or not (400 <= status <= 599):
        raise ValidationError(
            "plugins.lb.reject.status must be an integer between 400 and 599."
        )
    message = reject.get("message", "no healthy model instance available")
    if not isinstance(message, str) or len(message) > 255:
        raise ValidationError(
            "plugins.lb.reject.message must be a string of at most 255 characters."
        )
    max_body_bytes = section.get("max_body_bytes")
    if max_body_bytes is not None and (
        type(max_body_bytes) is not int or max_body_bytes < 1
    ):
        raise ValidationError(
            "plugins.lb.max_body_bytes must be null or an integer >= 1."
        )
    return {
        "enabled": enabled,
        "health": normalized_health,
        "reject": {"status": status, "message": message},
        "max_body_bytes": max_body_bytes,
    }


def _validate_least_load_plugin(section: dict[str, Any]) -> dict[str, Any]:
    extra = set(section) - {"enabled", "weight"}
    if extra:
        raise ValidationError(
            "plugins.least-load contains unsupported field(s): "
            f"{', '.join(sorted(extra))}."
        )
    enabled = section.get("enabled", True)
    if type(enabled) is not bool:
        raise ValidationError("plugins.least-load.enabled must be a boolean.")
    weight = _positive_plugin_weight(section.get("weight"), plugin="least-load")
    return {"enabled": enabled, **({"weight": weight} if weight is not None else {})}


def _validate_session_affinity_plugin(section: dict[str, Any]) -> dict[str, Any]:
    extra = set(section) - {"enabled", "sessionKeys", "enableOnPathSuffix", "weight"}
    if extra:
        raise ValidationError(
            "plugins.session-affinity contains unsupported field(s): "
            f"{', '.join(sorted(extra))}."
        )
    enabled = section.get("enabled", True)
    if type(enabled) is not bool:
        raise ValidationError("plugins.session-affinity.enabled must be a boolean.")
    raw_keys = section.get("sessionKeys")
    if not isinstance(raw_keys, list) or not raw_keys:
        raise ValidationError(
            "plugins.session-affinity.sessionKeys must be a non-empty array."
        )
    normalized_keys: list[dict[str, str]] = []
    for item in raw_keys:
        if not isinstance(item, dict) or set(item) - {"header", "bodyKey"}:
            raise ValidationError(
                "Each plugins.session-affinity.sessionKeys entry may only set header or bodyKey."
            )
        header = item.get("header")
        body_key = item.get("bodyKey")
        if (header is None) == (body_key is None):
            raise ValidationError(
                "Each plugins.session-affinity.sessionKeys entry must set strictly one of header or bodyKey."
            )
        if header is not None:
            if not isinstance(header, str) or not header.strip():
                raise ValidationError(
                    "plugins.session-affinity.sessionKeys header must be a non-empty string."
                )
            normalized_keys.append({"header": header})
        else:
            if not isinstance(body_key, str) or not body_key.strip():
                raise ValidationError(
                    "plugins.session-affinity.sessionKeys bodyKey must be a non-empty string."
                )
            normalized_keys.append({"bodyKey": body_key})
    suffixes = section.get("enableOnPathSuffix")
    if suffixes is not None and (
        not isinstance(suffixes, list)
        or any(not isinstance(item, str) or not item.strip() for item in suffixes)
    ):
        raise ValidationError(
            "plugins.session-affinity.enableOnPathSuffix must be null or an array of non-empty strings."
        )
    weight = _positive_plugin_weight(section.get("weight"), plugin="session-affinity")
    return {
        "enabled": enabled,
        "sessionKeys": normalized_keys,
        "enableOnPathSuffix": list(suffixes) if suffixes is not None else None,
        **({"weight": weight} if weight is not None else {}),
    }


def _validate_decision_service_plugin(section: dict[str, Any]) -> dict[str, Any]:
    extra = set(section) - {
        "enabled",
        "providerId",
        "modelId",
        "decisionModel",
        "weight",
        "modelSelection",
    }
    if extra:
        raise ValidationError(
            "plugins.decision-service contains unsupported field(s): "
            f"{', '.join(sorted(extra))}."
        )
    enabled = section.get("enabled", True)
    if type(enabled) is not bool:
        raise ValidationError("plugins.decision-service.enabled must be a boolean.")
    provider_id = section.get("providerId")
    if provider_id is not None and (type(provider_id) is not int or provider_id <= 0):
        raise ValidationError(
            "plugins.decision-service.providerId must be null or a positive integer."
        )
    model_id = section.get("modelId")
    if model_id is not None and (type(model_id) is not int or model_id <= 0):
        raise ValidationError(
            "plugins.decision-service.modelId must be null or a positive integer."
        )
    if (provider_id is None) == (model_id is None):
        raise ValidationError(
            "plugins.decision-service must set strictly one of providerId or modelId."
        )
    decision_model = section.get("decisionModel")
    if not isinstance(decision_model, str) or not decision_model.strip():
        raise ValidationError(
            "plugins.decision-service.decisionModel must be a non-blank string."
        )
    decision_model = decision_model.strip()
    weight = _positive_plugin_weight(section.get("weight"), plugin="decision-service")
    model_selection = section.get("modelSelection")
    normalized_selection: dict[str, Any] | None = None
    if model_selection is not None:
        if not isinstance(model_selection, dict):
            raise ValidationError(
                "plugins.decision-service.modelSelection must be null or an object."
            )
        ms_extra = set(model_selection) - {"instructions", "criteria"}
        if ms_extra:
            raise ValidationError(
                "plugins.decision-service.modelSelection contains unsupported field(s): "
                f"{', '.join(sorted(ms_extra))}."
            )
        instructions = model_selection.get("instructions")
        if instructions is not None and not isinstance(instructions, str):
            raise ValidationError(
                "plugins.decision-service.modelSelection.instructions must be null or a string."
            )
        criteria = model_selection.get("criteria")
        if not isinstance(criteria, dict) or not criteria:
            raise ValidationError(
                "plugins.decision-service.modelSelection.criteria must be a non-empty object."
            )
        normalized_criteria: dict[str, str] = {}
        for model_key, description in criteria.items():
            if not isinstance(model_key, str) or not model_key.strip():
                raise ValidationError(
                    "plugins.decision-service.modelSelection.criteria keys must be non-blank strings."
                )
            if not isinstance(description, str) or not description.strip():
                raise ValidationError(
                    f"plugins.decision-service.modelSelection.criteria['{model_key}'] "
                    "must be a non-blank description."
                )
            normalized_criteria[model_key] = description
        normalized_selection = {
            "criteria": normalized_criteria,
            **({"instructions": instructions} if instructions is not None else {}),
        }
    return {
        "enabled": enabled,
        **({"providerId": provider_id} if provider_id is not None else {}),
        **({"modelId": model_id} if model_id is not None else {}),
        "decisionModel": decision_model,
        **(
            {"modelSelection": normalized_selection}
            if normalized_selection is not None
            else {}
        ),
        **({"weight": weight} if weight is not None else {}),
    }


_PLUGIN_VALIDATORS = {
    "lb": _validate_lb_plugin,
    "least-load": _validate_least_load_plugin,
    "session-affinity": _validate_session_affinity_plugin,
    "decision-service": _validate_decision_service_plugin,
}


def validate_route_plugins(plugins: Any, *, allow_null: bool = True) -> dict[str, Any]:
    """Validate and normalize --plugins-json sections against v2.3.1 plugin contracts."""
    if not isinstance(plugins, dict):
        raise ValidationError("Route plugins must be a JSON object.")
    normalized: dict[str, Any] = {}
    for name, section in plugins.items():
        if name == "fallback":
            raise ValidationError(
                "Plugin 'fallback' uses `gpustackctl route-targets set-fallback`, not --plugins-json.",
                details={
                    "reason": "route_plugin_unsupported",
                    "plugin": "fallback",
                    "request_outcome": "not_sent",
                },
            )
        if name not in SUPPORTED_ROUTE_PLUGINS:
            raise ValidationError(
                f"Unsupported route plugin '{name}'. Supported plugins: "
                f"{', '.join(SUPPORTED_ROUTE_PLUGINS)}.",
                details={
                    "reason": "route_plugin_unsupported",
                    "plugin": name,
                    "request_outcome": "not_sent",
                },
            )
        if section is None:
            if not allow_null:
                raise ValidationError(
                    f"Plugin '{name}' cannot be null when creating a route.",
                    details={
                        "reason": "route_plugin_null_on_create",
                        "plugin": name,
                        "request_outcome": "not_sent",
                    },
                )
            normalized[name] = None
            continue
        if not isinstance(section, dict):
            suffix = " or null." if allow_null else "."
            raise ValidationError(f"plugins.{name} must be an object{suffix}")
        normalized[name] = _PLUGIN_VALIDATORS[name](section)
    return normalized


def _capability_plugin_effective(name: str, section: Any) -> bool:
    if not isinstance(section, dict) or section.get("enabled") is False:
        return False
    # DecisionServicePlugin.is_effective_on requires modelSelection alongside enabled.
    if name == "decision-service":
        return section.get("modelSelection") is not None
    return name in ("least-load", "session-affinity")


def _derive_expected_lb_mode(
    targets: list[dict[str, Any]], effective_plugins: dict[str, Any]
) -> str | None:
    """Mirror LBPlugin._derive_lb_mode from candidate target weights and active capabilities."""
    candidates = [t for t in targets if not t.get("fallback_status_codes")]
    if not candidates:
        return None
    capabilities_on = any(
        _capability_plugin_effective(name, section)
        for name, section in effective_plugins.items()
    )
    weights = [t.get("weight") or 0 for t in candidates]
    if all(w == 0 for w in weights):
        return "scoring" if capabilities_on else None
    if all(w > 0 for w in weights):
        return "weighted"
    return "invalid"


def _session_affinity_matches(
    observed: dict[str, Any], expected: dict[str, Any]
) -> bool:
    if set(observed) - {"enabled", "sessionKeys", "enableOnPathSuffix", "weight"}:
        return False
    if type(observed.get("enabled")) is not bool or observed.get(
        "enabled"
    ) != expected.get("enabled"):
        return False
    if observed.get("enableOnPathSuffix") != expected.get("enableOnPathSuffix"):
        return False
    obs_keys = observed.get("sessionKeys")
    exp_keys = expected.get("sessionKeys")
    if (
        not isinstance(obs_keys, list)
        or not isinstance(exp_keys, list)
        or len(obs_keys) != len(exp_keys)
    ):
        return False
    for obs_item, exp_item in zip(obs_keys, exp_keys, strict=True):
        if not isinstance(obs_item, dict) or set(obs_item) - {"header", "bodyKey"}:
            return False
        clean_obs = {k: v for k, v in obs_item.items() if v is not None}
        clean_exp = {k: v for k, v in exp_item.items() if v is not None}
        if clean_obs != clean_exp:
            return False
    exp_weight = expected.get("weight")
    obs_weight = observed.get("weight")
    if exp_weight is None:
        return obs_weight is None
    return (
        type(obs_weight) in (int, float)
        and isfinite(obs_weight)
        and float(obs_weight) == float(exp_weight)
    )


def _capability_section_matches(
    observed: dict[str, Any], expected: dict[str, Any]
) -> bool:
    exp_weight = expected.get("weight")
    obs_weight = observed.get("weight")
    if exp_weight is None:
        if obs_weight is not None:
            return False
    elif (
        type(obs_weight) not in (int, float)
        or not isfinite(obs_weight)
        or float(obs_weight) != float(exp_weight)
    ):
        return False
    obs_rest = {k: v for k, v in observed.items() if k != "weight"}
    exp_rest = {k: v for k, v in expected.items() if k != "weight"}
    return json.dumps(obs_rest, sort_keys=True) == json.dumps(exp_rest, sort_keys=True)


def _plugins_match(observed: Any, expected: Any) -> bool:
    obs = {} if observed is None else observed
    exp = {} if expected is None else expected
    if not isinstance(obs, dict) or not isinstance(exp, dict):
        return False
    if set(obs) != set(exp):
        return False
    for name, exp_section in exp.items():
        obs_section = obs.get(name)
        if not isinstance(obs_section, dict) or not isinstance(exp_section, dict):
            return False
        if name == "lb":
            if set(obs_section) - {"mode", "config"}:
                return False
            if obs_section.get("mode") != exp_section.get("mode"):
                return False
            exp_cfg = exp_section.get("config")
            obs_cfg = obs_section.get("config")
            if (exp_cfg is None) != (obs_cfg is None):
                return False
            if exp_cfg is not None and json.dumps(
                obs_cfg, sort_keys=True
            ) != json.dumps(exp_cfg, sort_keys=True):
                return False
        elif name == "session-affinity":
            if not _session_affinity_matches(obs_section, exp_section):
                return False
        elif name in ("least-load", "decision-service"):
            if not _capability_section_matches(obs_section, exp_section):
                return False
        elif json.dumps(obs_section, sort_keys=True) != json.dumps(
            exp_section, sort_keys=True
        ):
            return False
    return True


def _validate_fields(fields: dict[str, Any]) -> None:
    name = fields.get("name")
    if name is not None and (
        not isinstance(name, str)
        or not re.fullmatch(r"[A-Za-z](?:[A-Za-z0-9_.:-]*[A-Za-z0-9])?", name)
    ):
        raise ValidationError(
            "Route name must start with a letter, end with a letter or number, and use only letters, numbers, dots, colons, hyphens or underscores."
        )
    if fields.get("description") is not None and not isinstance(
        fields["description"], str
    ):
        raise ValidationError("Route description must be a string.")
    if fields.get("meta") is not None:
        meta = fields["meta"]
        if not isinstance(meta, dict):
            raise ValidationError("Route meta must be an object.")
        reserved = sorted(set(meta) & RESERVED_ROUTE_PLUGIN_META_KEYS)
        if reserved:
            raise ValidationError(
                "Route meta cannot include reserved plugin keys "
                f"({', '.join(reserved)}); use --plugins-json for route plugins.",
                details={
                    "reason": "route_meta_reserved_plugin_keys",
                    "fields": reserved,
                    "request_outcome": "not_sent",
                },
            )
    if (
        fields.get("generic_proxy") is not None
        and type(fields["generic_proxy"]) is not bool
    ):
        raise ValidationError("generic_proxy must be a boolean.")
    categories = fields.get("categories")
    if categories is not None:
        validate_categories_filter(categories, label="Route")


def _target_snapshot(adapter: Any, route_id: int) -> list[dict[str, Any]]:
    targets = list_targets(adapter, route_id=route_id)["items"]
    if any(t.get("route_id") != route_id for t in targets):
        raise ValidationError("GPUStack target inventory contains another route.")
    return sorted(
        ({key: t.get(key) for key in ("id", *TARGET_FIELDS)} for t in targets),
        key=lambda t: t["id"],
    )


def _route_field_matches(key: str, observed: Any, expected: Any) -> bool:
    if key == "meta" and (
        (expected == {} and observed is None) or (expected is None and observed == {})
    ):
        return True
    return json.dumps(observed, sort_keys=True) == json.dumps(expected, sort_keys=True)


def _snapshots_match(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> bool:
    if len(before) != len(after):
        return False
    return all(
        set(left) == set(right)
        and all(
            target_field_matches(key, right.get(key), left.get(key)) for key in left
        )
        for left, right in zip(before, after, strict=True)
    )


def _targets_match(
    expected: list[dict[str, Any]], observed: list[dict[str, Any]]
) -> bool:
    remaining = list(observed)
    for target in expected:
        match = next(
            (
                item
                for item in remaining
                if all(
                    target_field_matches(k, item.get(k), v) for k, v in target.items()
                )
            ),
            None,
        )
        if match is None:
            return False
        remaining.remove(match)
    return not remaining


# Exact sortable fields from gpustack==2.3.1 ModelRouteListParams.sortable_fields.
ROUTE_SORTABLE_FIELDS: tuple[str, ...] = (
    "id",
    "created_at",
    "updated_at",
    "name",
    "targets",
    "ready_targets",
)


def _build_route_list_params(
    *,
    search: str | None = None,
    name: str | None = None,
    categories: list[str] | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValidationError(
            "Route --name filter must be a non-empty string.",
            details={"field": "name", "request_outcome": "not_sent"},
        )
    if search is not None and not isinstance(search, str):
        raise ValidationError(
            "search filter must be a string.",
            details={"field": "search", "request_outcome": "not_sent"},
        )
    normalized_categories = validate_categories_filter(categories, label="Route")
    normalized_sort_by = validate_sort_by(
        sort_by,
        allowed_fields=ROUTE_SORTABLE_FIELDS,
        resource_label="routes",
    )
    params: dict[str, Any] = {}
    if isinstance(search, str) and search.strip():
        params["search"] = search.strip()
    if isinstance(name, str) and name.strip():
        params["name"] = name.strip()
    if normalized_categories:
        params["categories"] = normalized_categories
    if normalized_sort_by is not None:
        params["sort_by"] = normalized_sort_by
    return params


def _redact_route_record(value: Any) -> Any:
    return scrub_inline_secrets(redact_sensitive_fields(value))


def list_routes(
    client: Any,
    *,
    search: str | None = None,
    name: str | None = None,
    categories: list[str] | None = None,
    sort_by: str | None = None,
) -> dict[str, Any]:
    params = _build_route_list_params(
        search=search,
        name=name,
        categories=categories,
        sort_by=sort_by,
    )
    items = adapt_client(client).list_items_json(
        "model_routes",
        resource_name="model routes",
        params=params or None,
        paginate=True,
    )
    safe_items = [_redact_route_record(item) for item in items]
    return {"items": safe_items, "count": len(safe_items)}


def get_route(client: Any, *, route_id: int) -> dict[str, Any]:
    if not isinstance(route_id, int) or route_id <= 0:
        raise ValueError("route_id must be a positive integer")
    return _redact_route_record(
        adapt_client(client).get_item_json(
            "model_routes", route_id, resource_name="model route"
        )
    )


def create_route(
    client: Any,
    *,
    name: str,
    description: str | None = None,
    categories: list[str] | None = None,
    meta: dict[str, Any] | None = None,
    generic_proxy: bool | None = None,
    plugins: dict[str, Any] | None = None,
    yes: bool = False,
    context: dict[str, Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not name:
        raise ValidationError("Route name is required.")
    _validate_fields(
        {
            "name": name,
            "description": description,
            "categories": categories,
            "meta": meta,
            "generic_proxy": generic_proxy,
        }
    )
    normalized_plugins: dict[str, Any] | None = None
    if plugins is not None:
        normalized_plugins = validate_route_plugins(plugins, allow_null=False)
        if "lb" in normalized_plugins:
            raise ValidationError(
                "Cannot verify plugins.lb on route creation: a new route has no targets "
                "yet, so GPUStack sets lb_mode=null and omits plugins.lb from readback. "
                "Create the route first, add targets, then configure plugins.lb with `routes update`.",
                details={
                    "reason": "route_lb_plugin_readback_unavailable",
                    "plugin": "lb",
                    "request_outcome": "not_sent",
                },
            )
    payload: dict[str, Any] = {"name": name}
    if description is not None:
        payload["description"] = description
    if categories is not None:
        payload["categories"] = categories
    if meta is not None:
        payload["meta"] = meta
    if generic_proxy is not None:
        payload["generic_proxy"] = generic_proxy
    if normalized_plugins is not None:
        payload["plugins"] = normalized_plugins
    if dry_run:
        return build_dry_run_preview(
            operation="routes create",
            method="POST",
            path="/v2/model-routes",
            payload=payload,
        )
    if not yes:
        raise UserActionRequiredError(
            "Route creation requires --yes.",
            details={"operation": "create", "resource": "model route"},
        )
    expected_plugins = normalized_plugins or None
    adapter = adapt_client(client)
    identity = adapter.connection_identity()

    def verify(observed: dict, created: dict) -> bool:
        requested = identity.get("requested_organization_id")
        observed_owner = observed.get("owner_principal_id")
        if requested is not None:
            owner_id = (
                normalize_positive_org_id(observed_owner)
                if type(observed_owner) is int
                else None
            )
            requested_id = normalize_positive_org_id(requested)
            mismatch = (
                owner_id != requested_id
                if requested_id is not None
                else str(owner_id) != requested
            )
            if owner_id is None or mismatch:
                return False
        plugins_ok = (
            True
            if normalized_plugins is None
            else (
                _plugins_match(observed.get("plugins"), expected_plugins)
                and observed.get("lb_mode") is None
            )
        )
        return (
            all(
                _route_field_matches(k, observed.get(k), v)
                for k, v in payload.items()
                if k != "plugins"
            )
            and plugins_ok
            and (
                "owner_principal_id" not in created
                or (
                    type(observed_owner) is type(created["owner_principal_id"])
                    and observed_owner == created["owner_principal_id"]
                )
            )
        )

    return _redact_route_record(
        run_creation(
            operation="routes create",
            intent=payload,
            context={**(context or {}), **identity},
            write=lambda: adapter.request(
                "POST", "/v2/model-routes", json_payload=payload
            ),
            identify=lambda response: response,
            observe=lambda item_id: adapter.get_item_json(
                "model_routes", item_id, resource_name="model route"
            ),
            verify=verify,
        )
    )


def validate_route_update_inputs(
    *,
    route_id: int | None = None,
    name: str | None = None,
    description: str | None = None,
    categories: list[str] | None = None,
    meta: dict[str, Any] | None = None,
    generic_proxy: bool | None = None,
    targets: list[dict[str, Any]] | None = None,
    plugins: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    """Validate local route update fields, plugins, and targets before remote requests."""
    if (route_id is not None and route_id <= 0) or all(
        v is None
        for v in (name, description, categories, meta, generic_proxy, targets, plugins)
    ):
        raise ValidationError(
            "route update requires a positive id and at least one field"
        )
    payload = {
        key: value
        for key, value in {
            "name": name,
            "description": description,
            "categories": categories,
            "meta": meta,
            "generic_proxy": generic_proxy,
        }.items()
        if value is not None
    }
    _validate_fields(payload)
    if plugins is not None:
        validate_route_plugins(plugins, allow_null=True)
    validated_targets = targets
    if validated_targets is not None:
        if not isinstance(validated_targets, list):
            raise ValidationError("targets must be an array.")
        validated_targets = [
            validate_target(t, allow_id=True) for t in validated_targets
        ]
        ids = [t["id"] for t in validated_targets if "id" in t]
        if len(ids) != len(set(ids)):
            raise ValidationError("Target IDs cannot be repeated.")
        if sum(t["fallback_status_codes"] is not None for t in validated_targets) > 1:
            raise ValidationError("Only one target may be the fallback.")
    return payload, validated_targets


def update_route(
    client: Any,
    *,
    route_id: int,
    name: str | None = None,
    description: str | None = None,
    categories: list[str] | None = None,
    meta: dict[str, Any] | None = None,
    generic_proxy: bool | None = None,
    targets: list[dict[str, Any]] | None = None,
    plugins: dict[str, Any] | None = None,
    yes: bool = False,
    url: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    payload, targets = validate_route_update_inputs(
        route_id=route_id,
        name=name,
        description=description,
        categories=categories,
        meta=meta,
        generic_proxy=generic_proxy,
        targets=targets,
        plugins=plugins,
    )
    normalized_plugins = (
        validate_route_plugins(plugins, allow_null=True)
        if plugins is not None
        else None
    )
    if not dry_run and not yes:
        raise UserActionRequiredError("Route update requires --yes.")
    adapter = adapt_client(client)
    current = adapter.get_item_json(
        "model_routes", route_id, resource_name="model route"
    )
    require_route_write_scope(adapter, current, route_id=route_id)
    before = _target_snapshot(adapter, route_id)
    expected_route = {
        k: current.get(k)
        for k in (
            "name",
            "description",
            "categories",
            "meta",
            "generic_proxy",
            "owner_principal_id",
        )
    }
    expected_route.update(payload)
    payload = {"name": current.get("name"), **payload}
    _validate_fields(payload)
    if not payload["name"]:
        raise ValidationError("Route response is missing its required name.")
    targets_provided = targets is not None
    if not targets_provided and payload["name"] != current.get("name"):
        targets = [validate_target(t, allow_id=True) for t in before]
    if targets is not None:
        for target in targets:
            if "id" in target and target["id"] not in {t["id"] for t in before}:
                raise ValidationError(
                    "Target does not belong to this route.",
                    details={"id": target["id"], "route_id": route_id},
                )
            target_relationship(adapter, current, target)
        payload["targets"] = targets
    expected_targets = before if targets is None else targets

    current_plugins_raw = current.get("plugins")
    current_plugins = (
        dict(current_plugins_raw) if isinstance(current_plugins_raw, dict) else {}
    )
    current_lb_section = current_plugins.get("lb")
    current_lb_config = (
        current_lb_section.get("config")
        if isinstance(current_lb_section, dict)
        else None
    )
    effective_capabilities = {
        key: value for key, value in current_plugins.items() if key != "lb"
    }
    effective_lb_config = current_lb_config
    if normalized_plugins is not None:
        for plugin_name, section in normalized_plugins.items():
            if plugin_name == "lb":
                effective_lb_config = section
            elif section is None:
                effective_capabilities.pop(plugin_name, None)
            else:
                effective_capabilities[plugin_name] = section

    if normalized_plugins is not None or targets_provided:
        expected_lb_mode = _derive_expected_lb_mode(
            expected_targets, effective_capabilities
        )
        if (
            normalized_plugins is not None
            and normalized_plugins.get("lb") is not None
            and expected_lb_mode is None
        ):
            raise ValidationError(
                "Cannot verify plugins.lb: this route has no weighted or scoring "
                "candidates, so GPUStack sets lb_mode=null and omits plugins.lb from readback.",
                details={
                    "reason": "route_lb_plugin_readback_unavailable",
                    "plugin": "lb",
                    "request_outcome": "not_sent",
                },
            )
        expected_plugins_map = dict(effective_capabilities)
        if expected_lb_mode is not None:
            lb_entry: dict[str, Any] = {"mode": expected_lb_mode}
            if effective_lb_config is not None:
                lb_entry["config"] = effective_lb_config
            expected_plugins_map["lb"] = lb_entry
        expected_plugins: dict[str, Any] | None = expected_plugins_map or None
    else:
        expected_lb_mode = current.get("lb_mode")
        expected_plugins = current_plugins or None

    if normalized_plugins is not None:
        payload["plugins"] = normalized_plugins

    if dry_run:
        before_raw = {
            **current,
            "plugins": current.get("plugins"),
            "lb_mode": current.get("lb_mode"),
            "targets": before,
        }
        after_raw = {
            **current,
            **expected_route,
            "plugins": expected_plugins,
            "lb_mode": expected_lb_mode,
            "targets": expected_targets,
        }
        public_before = _redact_route_record({**current, "target_items": before})
        after_public_source = {
            **current,
            **expected_route,
            "target_items": expected_targets,
        }
        if "plugins" in current or expected_plugins is not None:
            after_public_source["plugins"] = expected_plugins
        if "lb_mode" in current or expected_lb_mode is not None:
            after_public_source["lb_mode"] = expected_lb_mode
        public_after = _redact_route_record(after_public_source)
        return build_update_dry_run_preview(
            operation="routes update",
            item_id=route_id,
            before_raw=before_raw,
            after_raw=after_raw,
            fields=(
                "name",
                "description",
                "categories",
                "meta",
                "generic_proxy",
                "plugins",
                "lb_mode",
                "targets",
            ),
            public_before=public_before,
            public_after=public_after,
            equal_fn=lambda field, raw_b, raw_a: (
                _snapshots_match(raw_b, raw_a)
                if field == "targets"
                else _plugins_match(raw_b, raw_a)
                if field == "plugins"
                else (raw_b == raw_a)
                if field == "lb_mode"
                else _route_field_matches(field, raw_b, raw_a)
            ),
            redact_urls=True,
        )

    def recheck():
        latest = adapter.get_item_json(
            "model_routes", route_id, resource_name="model route"
        )
        if (
            any(
                not _route_field_matches(k, latest.get(k), current.get(k))
                for k in expected_route
            )
            or not _plugins_match(latest.get("plugins"), current.get("plugins"))
            or latest.get("lb_mode") != current.get("lb_mode")
            or not _snapshots_match(before, _target_snapshot(adapter, route_id))
        ):
            raise ValidationError(
                "Route or targets changed before writing; inspect them and retry."
            )

    def observe():
        observed = adapter.get_item_json(
            "model_routes", route_id, resource_name="model route"
        )
        observed["target_items"] = _target_snapshot(adapter, route_id)
        return observed

    result = run_write(
        yes=yes,
        url=url,
        operation="routes update",
        resource="routes",
        item_id=route_id,
        changes=_redact_route_record({"fields": payload, "targets_before": before}),
        before_write=recheck,
        write=lambda: adapter.update_item_json(
            "model_routes", route_id, payload, resource_name="model route"
        ),
        observe=observe,
        verify=lambda observed: (
            all(
                _route_field_matches(k, observed.get(k), v)
                for k, v in expected_route.items()
            )
            and _plugins_match(observed.get("plugins"), expected_plugins)
            and observed.get("lb_mode") == expected_lb_mode
            and _targets_match(expected_targets, observed["target_items"])
        ),
    )
    return _redact_route_record(result)


def delete_route(
    client: Any, *, route_id: int, yes: bool = False, dry_run: bool = False
) -> dict[str, Any]:
    if route_id <= 0:
        raise ValidationError("route id must be a positive integer")
    if not dry_run and not yes:
        raise UserActionRequiredError("Route deletion requires --yes.")
    adapter = adapt_client(client)
    if adapter.requested_organization_id() is not None:
        current = adapter.get_item_json(
            "model_routes", route_id, resource_name="model route"
        )
        require_route_write_scope(adapter, current, route_id=route_id)
    if dry_run:
        return build_dry_run_preview(
            operation="routes delete",
            method="DELETE",
            path=f"/v2/model-routes/{route_id}",
            payload=None,
            details={"id": route_id},
        )
    return run_delete(
        resource="routes",
        item_id=route_id,
        write=lambda: adapter.delete_item(
            "model_routes", route_id, resource_name="model route"
        ),
        observe=lambda: observe_deleted(
            adapter, resource="model-routes", item_id=route_id
        ),
    )
