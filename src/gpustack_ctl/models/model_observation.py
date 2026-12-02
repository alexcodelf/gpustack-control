"""Read-only model, instance, route, and log observation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from typing import Any

from ..clients.gpustack_adapter import (
    adapt_client,
)
from ..core.errors import (
    APIError,
    CLIError,
    DependencyError,
    UserActionRequiredError,
    ValidationError,
)
from ..core.issues import render_issue
from ..core.redaction import (
    public_text_or_none,
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
    scrub_log_text,
)
from ..core.value_utils import (
    get_field,
    int_or_none,
    jsonable,
    string_or_none,
)
from ..resources.backends import display_backend_name
from ..resources.instance_redaction import redact_instance_record
from ..resources.route_identity import (
    resolve_route_identity,
    validate_categories_filter,
)
from ..resources.write_workflow import run_write
from .configuration_identity import (
    configuration_digest,
    configuration_revision,
)
from .model_file_observation import model_file_record

# Exact sortable fields from gpustack==2.3.1 ModelListParams.sortable_fields.
MODEL_SORTABLE_FIELDS: tuple[str, ...] = (
    "name",
    "source",
    "cluster_id",
    "replicas",
    "ready_replicas",
    "created_at",
    "updated_at",
)

LOG_FAILURE_STATES = ("error", "unreachable")


@dataclass(slots=True)
class ModelSelector:
    """One stable way to address a GPUStack model from the CLI."""

    model_id: int | None = None
    name: str | None = None
    route: str | None = None


@dataclass(slots=True)
class ModelObservation:
    """One read-only snapshot shared by status, wait, and log workflows."""

    model: Any
    instances: list[Any]
    route_targets: list[Any]
    route_targets_observed: bool = True
    instances_observed: bool = True

    @property
    def model_id(self) -> int:
        return required_int(self.model, "id", "model")

    def to_status(self) -> dict[str, Any]:
        instance_payloads = [normalize_instance_status(item) for item in self.instances]
        routes = group_status_route_targets(self.route_targets)
        lifecycle_state = derive_lifecycle_state(self.model, instance_payloads)
        contract = build_observation_contract(
            self.model,
            instance_payloads,
            routes,
            lifecycle_state=lifecycle_state,
            route_targets_observed=self.route_targets_observed,
            instances_observed=self.instances_observed,
        )
        return {
            "model": normalize_model_status(self.model),
            "lifecycle_state": lifecycle_state,
            "instance_summary": summarize_instances(instance_payloads),
            "instances": instance_payloads,
            "routes": routes,
            "recent_issues": collect_recent_issues(instance_payloads),
            **contract,
        }


def observe_model(
    client: Any,
    *,
    selector: ModelSelector,
    include_route_targets: bool = True,
    route_targets_required: bool = False,
) -> tuple[ModelObservation, list[dict[str, Any]]]:
    """Resolve one model and collect its current instances and route targets."""

    model, warnings = resolve_model_selector(client, selector)
    model_id = required_int(model, "id", "model")
    instances = list_model_instances(client, model_id)
    route_targets: list[Any] = []
    route_targets_observed = False
    if include_route_targets:
        route_targets, route_warnings = list_model_route_targets(
            client,
            model_id=model_id,
            required=route_targets_required,
        )
        warnings.extend(route_warnings)
        route_targets_observed = not route_warnings
    return ModelObservation(
        model, instances, route_targets, route_targets_observed
    ), warnings


def _build_model_list_params(
    *,
    search: str | None = None,
    state: str | None = None,
    cluster_id: int | None = None,
    backend: str | None = None,
    categories: list[str] | None = None,
    limit: int | None = None,
    sort_by: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if limit is not None and limit <= 0:
        raise ValidationError(
            "Model list limit must be greater than zero.",
            details={"limit": limit},
        )
    if cluster_id is not None and cluster_id <= 0:
        raise ValidationError(
            "Cluster id must be greater than zero.",
            details={"cluster_id": cluster_id},
        )

    normalized_categories = validate_categories_filter(categories, label="model")
    backend_filter = display_backend_name(backend)
    normalized_sort_by: str | None = None
    if sort_by is not None:
        from ..core.control_input import validate_sort_by

        normalized_sort_by = validate_sort_by(
            sort_by,
            allowed_fields=MODEL_SORTABLE_FIELDS,
            resource_label="models",
        )
    params: dict[str, Any] = {
        key: value
        for key, value in {
            "search": search,
            "state": state,
            "cluster_id": cluster_id,
            "backend": backend_filter,
            "sort_by": normalized_sort_by,
        }.items()
        if value is not None and value != ""
    }
    if normalized_categories:
        params["categories"] = normalized_categories
    filters: dict[str, Any] = {
        "search": search,
        "state": state,
        "cluster_id": cluster_id,
        "backend": backend,
        "categories": normalized_categories,
        "limit": limit,
    }
    if normalized_sort_by is not None:
        filters["sort_by"] = normalized_sort_by
    return params, filters


def list_deployed_models(
    client: Any,
    *,
    search: str | None = None,
    state: str | None = None,
    cluster_id: int | None = None,
    backend: str | None = None,
    categories: list[str] | None = None,
    limit: int | None = None,
    sort_by: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """List deployed models without resolving routes or mutating state."""

    params, filters = _build_model_list_params(
        search=search,
        state=state,
        cluster_id=cluster_id,
        backend=backend,
        categories=categories,
        limit=limit,
        sort_by=sort_by,
    )
    items = adapt_client(client).list_items_json(
        "models",
        resource_name="models",
        params=params,
        paginate=True,
    )
    normalized = [normalize_model_list_item(item) for item in items]
    if limit is not None:
        normalized = normalized[:limit]
    return {
        "models": normalized,
        "count": len(normalized),
        "filters": filters,
    }, []


def _format_model_watch_event(event_kind: str, item: dict[str, Any]) -> str:
    parts = [f"model {event_kind}"]
    if item.get("id") is not None:
        parts.append(f"id={item['id']}")
    if item.get("name"):
        parts.append(f"name={item['name']}")
    if item.get("state"):
        parts.append(f"state={item['state']}")
    if item.get("replicas") is not None or item.get("ready_replicas") is not None:
        parts.append(f"ready={item.get('ready_replicas')}/{item.get('replicas')}")
    return " ".join(parts)


def watch_models(
    client: Any,
    *,
    events: Any,
    search: str | None = None,
    state: str | None = None,
    cluster_id: int | None = None,
    backend: str | None = None,
    categories: list[str] | None = None,
    limit: int | None = None,
    sort_by: str | None = None,
    watch_timeout: float = 60.0,
    max_events: int | None = None,
) -> dict[str, Any]:
    """Stream deployed model collection watch events via EventStream."""
    from ..clients.watch_stream import watch_collection

    params, _ = _build_model_list_params(
        search=search,
        state=state,
        cluster_id=cluster_id,
        backend=backend,
        categories=categories,
        limit=limit,
        sort_by=sort_by,
    )
    if limit is not None:
        events.emit(
            "warning",
            {
                "code": "watch_client_filter_ignored",
                "message": "Client-side --limit is not applied to server watch streams.",
                "details": {"client_side_filters": ["limit"]},
            },
        )
    return watch_collection(
        client,
        "/v2/models",
        params=params or None,
        resource_name="model",
        scrub_item=normalize_model_list_item,
        scrub_changed=_normalize_public_record,
        watch_timeout=watch_timeout,
        max_events=max_events,
        events=events,
        pretty_formatter=_format_model_watch_event,
    )


def get_model_status(
    client: Any,
    *,
    selector: ModelSelector,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Collect model, instance, and route state from one observation snapshot."""

    observation, warnings = observe_model(client, selector=selector)
    return observation.to_status(), warnings


def reset_model_file(
    client: Any,
    *,
    file_id: int,
    yes: bool = False,
    dry_run: bool = False,
    url: str = "",
) -> dict[str, Any]:
    """Reset one non-ready model file download after preflight checks."""
    from ..core.control_input import build_dry_run_preview

    if type(file_id) is not int or file_id <= 0:
        raise ValidationError(
            "Model file id must be a positive integer.",
            details={"id": file_id, "request_outcome": "not_sent"},
        )
    if not dry_run and not yes:
        raise UserActionRequiredError(
            "Resetting a model file requires explicit --yes; no request was sent.",
            details={
                "reason": "confirmation_required",
                "operation": "models file-reset",
                "resource": "model-files",
                "id": file_id,
                "request_outcome": "not_sent",
            },
        )
    adapter = adapt_client(client)

    def before_write() -> dict[str, Any]:
        raw_before = adapter.get_item_json(
            "model_files", file_id, resource_name="model file"
        )
        before_record = model_file_record(raw_before)
        if before_record.get("ready") is True or before_record.get("state") == "ready":
            raise ValidationError(
                f"Model file {file_id} is already ready; reset was not sent.",
                details={
                    "reason": "model_file_already_ready",
                    "id": file_id,
                    "state": before_record.get("state"),
                    "request_outcome": "not_sent",
                },
            )
        return before_record

    if dry_run:
        raw_before = adapter.get_item_json(
            "model_files", file_id, resource_name="model file"
        )
        before_record = model_file_record(raw_before)
        already_ready = (
            before_record.get("ready") is True or before_record.get("state") == "ready"
        )
        details: dict[str, Any] = {
            "id": file_id,
            "resource": before_record,
            "observation": {"status": "not_written"},
        }
        if already_ready:
            details["eligible"] = False
            details["preflight_blocker"] = "model_file_already_ready"
        return build_dry_run_preview(
            operation="models file-reset",
            method="POST",
            path=f"/v2/model-files/{file_id}/reset",
            payload={},
            details=details,
        )

    try:
        return run_write(
            yes=yes,
            url=url,
            operation="models file-reset",
            resource="model-files",
            item_id=file_id,
            changes={"id": file_id, "action": "reset"},
            before_write=before_write,
            write=lambda: adapter.post_json(f"/v2/model-files/{file_id}/reset", {}),
            observe=lambda: model_file_record(
                adapter.get_item_json(
                    "model_files", file_id, resource_name="model file"
                )
            ),
            verify=lambda observed: (
                observed.get("id") == file_id
                and observed.get("state") in {"downloading", "ready"}
            ),
        )
    except CLIError as error:
        if "recovery_command" in error.details:
            command = "gpustackctl models files --output json"
            error.details["recovery_command"] = command
            if isinstance(error.data, dict):
                error.data["recovery_command"] = command
        raise


def resolve_model_selector(
    client: Any, selector: ModelSelector, *, require_verified_route: bool = False
) -> tuple[Any, list[dict[str, Any]]]:
    """Resolve one CLI model selector to its current GPUStack model."""

    validate_selector(selector)
    if selector.model_id is not None:
        return get_model(client, selector.model_id), []
    if selector.name is not None:
        return find_model_by_name(client, selector.name), []
    return find_model_by_route(
        client, selector.route or "", require_verified=require_verified_route
    )


def validate_selector(selector: ModelSelector) -> None:
    chosen = [
        selector.model_id is not None,
        bool(selector.name),
        bool(selector.route),
    ]
    if sum(chosen) != 1:
        raise ValidationError(
            "Exactly one model selector must be provided.",
            details={
                "id": selector.model_id,
                "name": selector.name,
                "route": selector.route,
            },
        )


def find_model_by_name(client: Any, name: str) -> Any:
    models = adapt_client(client).list_items(
        "models",
        resource_name="models",
        params={"search": name},
        paginate=True,
    )
    matches = [
        item
        for item in models
        if string_or_none(get_field(item, "name"), coerce=True, allow_enum=True) == name
    ]
    if not matches:
        raise ValidationError(
            "GPUStack model was not found.",
            details={"name": name},
        )
    if len(matches) > 1:
        raise ValidationError(
            "Multiple GPUStack models matched the requested name; choose an id instead.",
            details={
                "name": name,
                "model_ids": [
                    int_or_none(get_field(item, "id"), coerce=True) for item in matches
                ],
            },
        )
    model_id = required_int(matches[0], "id", "model")
    return get_model(client, model_id)


def find_model_by_route(
    client: Any, route_name: str, *, require_verified: bool = False
) -> tuple[Any, list[dict[str, Any]]]:
    resolved_route, warnings = resolve_route_identity(client, route_name)
    if require_verified and not resolved_route.get("identity_verified", False):
        raise ValidationError(
            "The selected route identity could not be verified; use an explicit model id or a route with effective_name.",
            details={"route": route_name},
        )
    route_id = int_or_none(resolved_route.get("id"), coerce=True)
    raw_route_name = (
        string_or_none(resolved_route.get("lookup_name"), coerce=True, allow_enum=True)
        or string_or_none(resolved_route.get("name"), coerce=True, allow_enum=True)
        or route_name
    )
    route_targets, _route_warnings = list_model_route_targets(
        client,
        route_id=route_id,
        route_name=None if route_id is not None else raw_route_name,
        required=True,
    )
    exact_targets = [
        item
        for item in route_targets
        if (
            (
                route_id is not None
                and int_or_none(get_field(item, "route_id"), coerce=True) == route_id
            )
            or (
                route_id is None
                and string_or_none(
                    get_field(item, "route_name"), coerce=True, allow_enum=True
                )
                == raw_route_name
            )
        )
    ]
    if not exact_targets:
        raise ValidationError(
            "GPUStack model route was not found.",
            details={"route": route_name},
        )

    model_ids = sorted(
        {
            int_or_none(get_field(item, "model_id"), coerce=True)
            for item in exact_targets
            if int_or_none(get_field(item, "model_id"), coerce=True) is not None
        }
    )
    if not model_ids:
        raise UserActionRequiredError(
            "The selected route does not currently point to a concrete model target.",
            details={"route": route_name},
        )
    if len(model_ids) > 1:
        models = [
            normalize_model_identity(get_model(client, model_id))
            for model_id in model_ids
        ]
        raise UserActionRequiredError(
            "The selected route currently points to multiple models; choose a model name or id instead.",
            details={"route": route_name, "models": models},
        )
    return get_model(client, model_ids[0]), warnings


def get_model(client: Any, model_id: int) -> Any:
    return adapt_client(client).get_item_json("models", model_id, resource_name="model")


def list_model_instances(client: Any, model_id: int) -> list[Any]:
    return adapt_client(client).list_items_json(
        "model_instances",
        resource_name="model instances",
        params={"model_id": model_id},
        paginate=True,
    )


def list_model_route_targets(
    client: Any,
    *,
    model_id: int | None = None,
    route_id: int | None = None,
    route_name: str | None = None,
    required: bool,
) -> tuple[list[Any], list[dict[str, Any]]]:
    params: dict[str, Any] = {}
    if model_id is not None:
        params["model_id"] = model_id
    if route_id is not None:
        params["route_id"] = route_id
    if route_name:
        params["route_name"] = route_name

    try:
        items = adapt_client(client).list_items_json(
            "model_route_targets",
            resource_name="model route targets",
            params=params or None,
            paginate=True,
        )
    except DependencyError as exc:
        details = exc.details if isinstance(exc.details, dict) else {}
        if not required and (
            details.get("missing_attribute") == "model_route_targets"
            or details.get("missing_method") == "model_route_targets.list"
        ):
            return [], [
                render_issue(
                    "route_targets_unavailable",
                    "GPUStack client does not expose model_route_targets; route details are omitted.",
                )
            ]
        if required:
            raise
        return [], [
            render_issue(
                "route_target_lookup_failed",
                "Failed to query model route targets from GPUStack.",
                details={
                    "reason": scrub_log_text(str(exc), preserve_url_locations=True)
                },
            )
        ]
    except APIError as exc:
        if required:
            raise
        return [], [
            render_issue(
                "route_target_lookup_failed",
                "Failed to query model route targets from GPUStack.",
                details={
                    "reason": scrub_log_text(str(exc), preserve_url_locations=True)
                },
            )
        ]

    return items, []


def group_route_targets(route_targets: list[Any]) -> list[dict[str, Any]]:
    return _group_route_targets(route_targets, target_normalizer=normalize_route_target)


def group_status_route_targets(route_targets: list[Any]) -> list[dict[str, Any]]:
    return _group_route_targets(
        route_targets, target_normalizer=normalize_route_target_status
    )


def _group_route_targets(
    route_targets: list[Any],
    *,
    target_normalizer: Callable[[Any], dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int | None, str | None], dict[str, Any]] = {}
    for item in route_targets:
        route_id = int_or_none(get_field(item, "route_id"), coerce=True)
        route_name = public_text_or_none(
            get_field(item, "route_name"), preserve_url_locations=False
        )
        key = (route_id, route_name)
        group = grouped.get(key)
        if group is None:
            group = {
                "route_id": route_id,
                "route_name": route_name,
                "target_count": 0,
                "active_target_count": 0,
                "targets": [],
            }
            grouped[key] = group

        target = target_normalizer(item)
        group["target_count"] += 1
        if target["state"] == "active":
            group["active_target_count"] += 1
        group["targets"].append(target)

    return sorted(
        grouped.values(),
        key=lambda item: (item["route_name"] or "", item["route_id"] or 0),
    )


def derive_lifecycle_state(model: Any, instances: list[dict[str, Any]]) -> str:
    if get_field(model, "roles"):
        if get_field(model, "replicas") == 0:
            return "stopped"
        from ..deploy.readiness_observation import observe_readiness

        observed = observe_readiness(
            model, {}, expected_replicas=1, route_lookup_observed=False
        )
        if observed.model_ready:
            return "ready"
        return "error" if get_field(model, "state") == "error" else "not_ready"
    replicas = int_or_none(get_field(model, "replicas"), coerce=True)
    ready_replicas = int_or_none(get_field(model, "ready_replicas"), coerce=True)
    if replicas is None or replicas < 0:
        return "unknown"
    if replicas > 0 and (ready_replicas is None or ready_replicas < 0):
        return "unknown"
    ready_replicas = ready_replicas or 0
    if replicas == 0:
        return "stopped"
    if ready_replicas >= replicas and replicas > 0:
        return "ready"
    states = {item.get("state") for item in instances}
    if states.intersection(LOG_FAILURE_STATES):
        return "error"
    if ready_replicas > 0:
        return "degraded"
    return "not_ready"


def build_observation_contract(
    model: Any,
    instances: list[dict[str, Any]],
    routes: list[dict[str, Any]],
    *,
    lifecycle_state: str,
    route_targets_observed: bool = True,
    instances_observed: bool = True,
) -> dict[str, Any]:
    """Build stable machine fields for read-only model observations."""

    replicas = int_or_none(get_field(model, "replicas"), coerce=True)
    ready_replicas = int_or_none(get_field(model, "ready_replicas"), coerce=True)
    if (
        replicas is None
        or replicas < 0
        or (replicas > 0 and (ready_replicas is None or ready_replicas < 0))
    ):
        lifecycle_state = "unknown"
    route_targets = [
        target
        for route in routes
        for target in route.get("targets", [])
        if isinstance(target, dict)
    ]
    active_targets = [
        target for target in route_targets if target.get("state") == "active"
    ]
    revision = configuration_revision(model)
    for field, value in list(revision["configuration"].items()):
        if (
            redact_sensitive_fields(value) != value
            or redact_url_credentials(value, preserve_locations=True) != value
            or scrub_inline_secrets(value, preserve_url_locations=True) != value
        ):
            del revision["configuration"][field]
            if field not in revision["missing_fields"]:
                revision["missing_fields"].append(field)
            revision["missing_field_reasons"][field] = "redacted_secret"
            revision["complete"] = False
    revision["missing_fields"].sort()
    revision["hash"] = configuration_digest(revision["configuration"])
    identity = {
        "model_id": int_or_none(get_field(model, "id"), coerce=True),
        "model_name": public_text_or_none(
            get_field(model, "name"), preserve_url_locations=False
        ),
        "cluster_id": int_or_none(get_field(model, "cluster_id"), coerce=True),
        "instance_ids": [item.get("id") for item in instances if item.get("id")],
        "instances_observed": instances_observed,
        "route_targets_observed": route_targets_observed,
        "route_ids": [
            route.get("route_id") for route in routes if route.get("route_id")
        ],
        "route_names": [
            redacted_name
            for route in routes
            if (
                redacted_name := public_text_or_none(
                    route.get("route_name"), preserve_url_locations=False
                )
            )
        ],
        "configuration_hash": revision["hash"],
        "configuration_revision": revision,
    }
    organization_id = int_or_none(get_field(model, "organization_id"), coerce=True)
    if organization_id is not None:
        identity["organization_id"] = organization_id
    owner_principal_id = int_or_none(
        get_field(model, "owner_principal_id"), coerce=True
    )
    if owner_principal_id is not None:
        identity["owner_principal_id"] = owner_principal_id

    phase, reason = _observation_phase_and_reason(
        lifecycle_state,
        instances=instances if instances_observed else None,
        routes=routes,
        active_target_count=len(active_targets),
        route_targets_observed=route_targets_observed,
    )
    evidence: list[dict[str, Any]] = [
        {
            "source": "model",
            "state": lifecycle_state,
            "replicas": replicas,
            "ready_replicas": ready_replicas,
        },
        {
            "source": "instances",
            "observed": instances_observed,
            "count": len(instances) if instances_observed else None,
            "states": summarize_instances(instances)["state_counts"]
            if instances_observed
            else None,
        },
        {
            "source": "route_targets",
            "observed": route_targets_observed,
            "route_count": len(routes) if route_targets_observed else None,
            "target_count": len(route_targets) if route_targets_observed else None,
            "active_target_count": len(active_targets)
            if route_targets_observed
            else None,
        },
    ]
    return {
        "state": lifecycle_state,
        "phase": phase,
        "reason": reason,
        "evidence": evidence,
        "next_actions": _observation_next_actions(
            reason=reason,
            identity=identity,
            has_instances=(not instances_observed) or bool(instances),
        ),
        "identity": identity,
    }


def _observation_phase_and_reason(
    lifecycle_state: str,
    *,
    instances: list[dict[str, Any]] | None,
    routes: list[dict[str, Any]],
    active_target_count: int,
    route_targets_observed: bool,
) -> tuple[str, str | None]:
    if lifecycle_state == "unknown":
        return "observation", "model_observation_incomplete"
    if lifecycle_state == "stopped":
        return "stopped", "model_stopped"
    if lifecycle_state == "error":
        return "runtime_failed", "model_instance_error"
    if lifecycle_state == "degraded":
        return "runtime_partial_ready", "partial_model_readiness"
    if lifecycle_state == "not_ready":
        if instances == []:
            return "model_instance_starting", "model_instance_missing"
        return "runtime_starting", "model_not_ready"
    if not route_targets_observed:
        return "route_readiness", "route_observation_unknown"
    if not routes:
        return "route_readiness", "route_target_missing"
    if active_target_count == 0:
        return "route_readiness", "route_target_not_ready"
    return "ready", None


def _observation_next_actions(
    *,
    reason: str | None,
    identity: dict[str, Any],
    has_instances: bool = True,
) -> list[dict[str, Any]]:
    selector = identity.get("model_id")
    if selector is None:
        return []
    selector_text = f"--id {selector}"
    actions = [
        {
            "kind": "observe",
            "requires_confirmation": False,
            "command": f"gpustackctl models status {selector_text}",
            "reason": reason,
        },
    ]
    if has_instances:
        actions.append(
            {
                "kind": "logs",
                "requires_confirmation": False,
                "command": f"gpustackctl models logs {selector_text}",
                "reason": reason,
            }
        )
    return actions


def summarize_instances(instances: list[dict[str, Any]]) -> dict[str, Any]:
    state_counts: dict[str, int] = {}
    for item in instances:
        state = item.get("state") or "unknown"
        state_counts[state] = state_counts.get(state, 0) + 1
    return {"count": len(instances), "state_counts": state_counts}


def collect_recent_issues(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for item in instances:
        if item.get("state") not in LOG_FAILURE_STATES and not item.get(
            "state_message"
        ):
            continue
        state_message = public_text_or_none(
            item.get("state_message"), preserve_url_locations=False
        )
        issues.append(
            {
                "instance_id": item.get("id"),
                "instance_name": public_text_or_none(
                    item.get("name"), preserve_url_locations=False
                ),
                "state": item.get("state"),
                "state_message": state_message,
                "message": state_message,
                "updated_at": item.get("updated_at"),
            }
        )
    issues.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
    return issues[:5]


_MODEL_UPDATE_EXCLUDED_FIELDS = frozenset(
    {
        "id",
        "owner_principal_id",
        "ready_replicas",
        "created_at",
        "updated_at",
        "has_stale_lora_instances",
        "state",
        "state_message",
        "role_status",
        "stale",
        "degradations",
        "restarting_since",
        "deleted_at",
    }
)


def normalize_model(model: Any) -> dict[str, Any]:
    """Return the stable public model shape.

    Bounded lifecycle consumers historically receive empty collections for omitted
    ``categories`` and ``meta``.
    """

    return _normalize_public_record(
        _normalize_model(model, preserve_null=False, preserve_unknown=False)
    )


def normalize_model_status(model: Any) -> dict[str, Any]:
    """Return the complete safe model record used only by ``models status``."""

    payload = _normalize_public_record(model)
    payload.update(normalize_model(model))
    return payload


def normalize_model_for_update(
    model: Any, *, include_fields: set[str] | frozenset[str] = frozenset()
) -> dict[str, Any]:
    """Return a safe mutation snapshot, including requested newer fields."""

    cleaned = redact_url_credentials(
        redact_sensitive_fields(
            _normalize_model(
                model,
                preserve_null=True,
                preserve_unknown=True,
                unknown_fields=include_fields,
            )
        )
    )
    scrubbed = scrub_inline_secrets(cleaned, preserve_url_locations=False)
    return scrubbed if isinstance(scrubbed, dict) else {}


def _normalize_model(
    model: Any,
    *,
    preserve_null: bool,
    preserve_unknown: bool,
    unknown_fields: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:

    payload = normalize_model_identity(model)
    categories = jsonable(get_field(model, "categories"))
    meta = jsonable(get_field(model, "meta"))
    if not preserve_null:
        categories = categories or []
        meta = meta or {}
    payload.update(
        {
            "description": string_or_none(
                get_field(model, "description"), coerce=True, allow_enum=True
            ),
            "source": string_or_none(
                get_field(model, "source"), coerce=True, allow_enum=True
            ),
            "replicas": int_or_none(get_field(model, "replicas"), coerce=True),
            "ready_replicas": int_or_none(
                get_field(model, "ready_replicas"), coerce=True
            ),
            "backend": string_or_none(
                get_field(model, "backend"), coerce=True, allow_enum=True
            ),
            "backend_version": string_or_none(
                get_field(model, "backend_version"), coerce=True, allow_enum=True
            ),
            "backend_parameters": jsonable(get_field(model, "backend_parameters")),
            "speculative_config": jsonable(get_field(model, "speculative_config")),
            "cluster_id": int_or_none(get_field(model, "cluster_id"), coerce=True),
            "placement_strategy": string_or_none(
                get_field(model, "placement_strategy"), coerce=True, allow_enum=True
            ),
            "cpu_offloading": get_field(model, "cpu_offloading"),
            "distributed_inference_across_workers": get_field(
                model, "distributed_inference_across_workers"
            ),
            "categories": categories,
            "meta": meta,
            "worker_selector": jsonable(get_field(model, "worker_selector")),
            "gpu_selector": jsonable(get_field(model, "gpu_selector")),
            "gpu_type_selector": jsonable(get_field(model, "gpu_type_selector")),
            "image_name": string_or_none(
                get_field(model, "image_name"), coerce=True, allow_enum=True
            ),
            "run_command": string_or_none(
                get_field(model, "run_command"), coerce=True, allow_enum=True
            ),
            "restart_on_error": get_field(model, "restart_on_error"),
            "distributable": get_field(model, "distributable"),
            "extended_kv_cache": jsonable(get_field(model, "extended_kv_cache")),
            "scaling_schedule": jsonable(get_field(model, "scaling_schedule")),
            "generic_proxy": get_field(model, "generic_proxy"),
            "native_anthropic_api": get_field(model, "native_anthropic_api"),
            "lora_list": jsonable(get_field(model, "lora_list")),
            "access_policy": string_or_none(
                get_field(model, "access_policy"), coerce=True, allow_enum=True
            ),
            "created_at": stringify(get_field(model, "created_at")),
            "updated_at": stringify(get_field(model, "updated_at")),
        }
    )
    for field in (
        "huggingface_repo_id",
        "huggingface_filename",
        "model_scope_model_id",
        "model_scope_file_path",
        "local_path",
    ):
        value = get_field(model, field)
        if value is not None:
            payload[field] = jsonable(value)
    raw_payload = jsonable(model)
    if preserve_unknown and isinstance(raw_payload, dict):
        for field, value in raw_payload.items():
            if (
                field not in payload
                and field not in _MODEL_UPDATE_EXCLUDED_FIELDS
                and (unknown_fields is None or field in unknown_fields)
            ):
                payload[field] = jsonable(value)
    return payload


def _normalize_public_record(value: Any) -> dict[str, Any]:
    """Preserve a JSON API record while redacting credential-shaped fields.

    ``env`` is ordinary configuration: deployment targets name their own
    variables, so it is published with the same recursive credential redaction
    as every other field instead of being withheld wholesale.
    """

    payload = jsonable(value)
    if not isinstance(payload, dict):
        return {}
    safe_payload = redact_sensitive_fields(payload)
    # Public locations retain the service origin; execution uses the raw record.
    safe_payload = redact_url_credentials(safe_payload)
    safe_payload = scrub_inline_secrets(safe_payload, preserve_url_locations=False)
    return safe_payload if isinstance(safe_payload, dict) else {}


def normalize_model_list_item(model: Any) -> dict[str, Any]:
    """Return the complete safe API representation used by ``models list``.

    The generated GPUStack client can expose fields that are newer than this
    CLI's typed model shape.  Inventory output must not silently discard those
    fields: callers often use ``models list`` to discover values needed by a
    later command.  Keep the server representation intact, while applying the
    same recursive credential redaction as the other public model payloads and
    adding the CLI-derived readiness state when the API omits it.
    """

    payload = _normalize_public_record(model)

    current_state = state(model)
    if current_state == "unknown":
        current_state = derive_lifecycle_state(model, [])

    # Keep the established scalar representation stable for existing callers;
    # unknown and newer API fields remain untouched in ``payload``.
    payload.update(
        {
            "id": int_or_none(get_field(model, "id"), coerce=True),
            "name": public_text_or_none(
                get_field(model, "name"), preserve_url_locations=False
            ),
            "state": current_state,
            "source": string_or_none(
                get_field(model, "source"), coerce=True, allow_enum=True
            ),
            "replicas": int_or_none(get_field(model, "replicas"), coerce=True),
            "ready_replicas": int_or_none(
                get_field(model, "ready_replicas"), coerce=True
            ),
            "backend": string_or_none(
                get_field(model, "backend"), coerce=True, allow_enum=True
            ),
            "cluster_id": int_or_none(get_field(model, "cluster_id"), coerce=True),
            "created_at": stringify(get_field(model, "created_at")),
            "updated_at": stringify(get_field(model, "updated_at")),
        }
    )
    return payload


def normalize_model_identity(model: Any) -> dict[str, Any]:
    return {
        "id": int_or_none(get_field(model, "id"), coerce=True),
        "name": public_text_or_none(
            get_field(model, "name"), preserve_url_locations=False
        ),
    }


def normalize_instance(item: Any) -> dict[str, Any]:
    safe = redact_instance_record(item)
    return {
        "id": int_or_none(safe.get("id"), coerce=True),
        "name": string_or_none(safe.get("name"), coerce=True, allow_enum=True),
        "state": state(safe),
        "state_message": public_text_or_none(
            safe.get("state_message"), preserve_url_locations=False
        ),
        "model_id": int_or_none(safe.get("model_id"), coerce=True),
        "model_name": string_or_none(
            safe.get("model_name"), coerce=True, allow_enum=True
        ),
        "worker_id": int_or_none(safe.get("worker_id"), coerce=True),
        "worker_name": string_or_none(
            safe.get("worker_name"), coerce=True, allow_enum=True
        ),
        "cluster_id": int_or_none(safe.get("cluster_id"), coerce=True),
        "backend": string_or_none(safe.get("backend"), coerce=True, allow_enum=True),
        "port": int_or_none(safe.get("port"), coerce=True),
        "ports": safe.get("ports") or [],
        "pid": int_or_none(safe.get("pid"), coerce=True),
        "restart_count": int_or_none(safe.get("restart_count"), coerce=True),
        "download_progress": safe.get("download_progress"),
        "gpu_indexes": safe.get("gpu_indexes") or [],
        "gpu_addresses": safe.get("gpu_addresses") or [],
        "computed_resource_claim": safe.get("computed_resource_claim"),
        "distributed_servers": safe.get("distributed_servers"),
        "created_at": stringify(get_field(item, "created_at")),
        "updated_at": stringify(get_field(item, "updated_at")),
    }


def normalize_instance_status(item: Any) -> dict[str, Any]:
    """Return the complete safe instance record used only by ``models status``."""

    payload = redact_instance_record(item)
    payload.update(normalize_instance(item))
    return payload


def normalize_instance_identity(item: Any) -> dict[str, Any]:
    return {
        "id": int_or_none(get_field(item, "id"), coerce=True),
        "name": public_text_or_none(
            get_field(item, "name"), preserve_url_locations=False
        ),
        "state": state(item),
        "worker_id": int_or_none(get_field(item, "worker_id"), coerce=True),
        "worker_name": public_text_or_none(
            get_field(item, "worker_name"), preserve_url_locations=False
        ),
        "restart_count": int_or_none(get_field(item, "restart_count"), coerce=True),
        "updated_at": stringify(get_field(item, "updated_at")),
        "state_message": public_text_or_none(
            get_field(item, "state_message"), preserve_url_locations=False
        ),
    }


def normalize_route_target(item: Any) -> dict[str, Any]:
    return {
        "id": int_or_none(get_field(item, "id"), coerce=True),
        "name": public_text_or_none(
            get_field(item, "name"), preserve_url_locations=False
        ),
        "route_id": int_or_none(get_field(item, "route_id"), coerce=True),
        "route_name": public_text_or_none(
            get_field(item, "route_name"), preserve_url_locations=False
        ),
        "model_id": int_or_none(get_field(item, "model_id"), coerce=True),
        "weight": int_or_none(get_field(item, "weight"), coerce=True),
        "state": string_or_none(get_field(item, "state"), coerce=True, allow_enum=True),
    }


def normalize_route_target_status(item: Any) -> dict[str, Any]:
    """Return the complete safe route target used only by ``models status``."""

    payload = _normalize_public_record(item)
    payload.update(normalize_route_target(item))
    return payload


def state(item: Any) -> str:
    return (
        string_or_none(get_field(item, "state"), coerce=True, allow_enum=True)
        or "unknown"
    )


def required_int(obj: Any, key: str, resource_name: str) -> int:
    value = int_or_none(get_field(obj, key), coerce=True)
    if value is None:
        raise ValidationError(
            f"GPUStack {resource_name} is missing {key}.",
            details={"resource": resource_name, "field": key},
        )
    return value


def parse_timestamp(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def stringify(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]
