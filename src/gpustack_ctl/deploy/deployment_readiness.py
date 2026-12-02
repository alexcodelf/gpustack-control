"""Deployment readiness polling and timeout diagnostics."""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from time import monotonic, sleep
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import (
    APIError,
    CLIError,
    DependencyError,
    UserActionRequiredError,
    ValidationError,
    WaitTimeoutError,
)
from ..core.issues import render_issue
from ..core.read_deadline import ReadDeadlineExpired, bounded_read
from ..core.redaction import (
    public_text_or_none,
)
from ..core.value_utils import (
    get_field,
    int_or_none,
    string_or_none,
)
from ..deploy.wait_progress import (
    build_diagnostics_progress_entries,
    build_diagnostics_progress_entry,
    build_wait_progress_entry,
)
from ..models.configuration_identity import configuration_revision
from ..models.model_logs import collect_model_log_evidence
from ..models.model_observation import (
    ModelObservation,
    ModelSelector,
    list_model_instances,
    normalize_instance,
    normalize_model,
    normalize_route_target,
    observe_model,
)
from ..output.rendering import download_percentage
from ..runtime.runtime_evidence import analyze_runtime_evidence
from .readiness_observation import (
    active_unpaused_schedule,
    allowed_scheduled_replicas,
    instances_failed_without_restart,
    observe_readiness,
    resolve_expected_replicas,
)
from .resource_remediation import build_replan_command, build_resource_remediation

DIAGNOSTIC_TIMEOUT_SECONDS = 5.0
SINGLE_OBSERVATION_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True, slots=True)
class ReadinessWaitResult:
    """Observed model and route, wait metadata, warnings, and emitted progress."""

    model: Any
    route: dict[str, Any]
    warnings: list[dict[str, Any]]
    wait: dict[str, Any]
    progress: list[dict[str, Any]]


def validate_wait_options(
    *,
    wait_timeout_seconds: float,
    wait_interval_seconds: float,
) -> None:
    """Validate wait timing before any deployment write."""

    if not isfinite(wait_timeout_seconds) or wait_timeout_seconds < 0:
        raise ValidationError(
            "Wait timeout must be non-negative.",
            details={
                "option": "--wait-timeout",
                "value": _json_safe_number(wait_timeout_seconds),
            },
        )
    if not isfinite(wait_interval_seconds) or wait_interval_seconds <= 0:
        raise ValidationError(
            "Wait interval must be greater than zero.",
            details={
                "option": "--wait-interval",
                "value": _json_safe_number(wait_interval_seconds),
            },
        )


def _json_safe_number(value: float) -> float | str:
    return value if isfinite(value) else str(value)


def collect_route_info(
    client: Any,
    *,
    model_id: int,
    default_route_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the current route observation and non-blocking warnings."""

    route_info, warning, route_lookup_observed = lookup_route_info(
        adapt_client(client),
        model_id=model_id,
        default_route_name=default_route_name,
    )
    warnings: list[dict[str, Any]] = []
    _append_warning_once(warnings, warning)
    if route_lookup_observed and route_info["target_count"] == 0:
        warnings.append(
            render_issue(
                "route_target_not_observed",
                "Model was created with route enablement requested, but no route target was returned immediately after creation.",
            )
        )
    return route_info, warnings


def wait_for_deployment_readiness(
    client: Any,
    *,
    initial_model: Any,
    model_id: int,
    expected_replicas: int,
    default_route_name: str,
    timeout_seconds: float,
    interval_seconds: float,
    operation_name: str = "deploy apply",
    expected_route_id: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    resource_remediation: dict[str, Any] | None = None,
    discover_existing_route: bool = False,
    generation_check: Callable[[Any, list[Any]], bool] | None = None,
    start_time: float | None = None,
) -> ReadinessWaitResult:
    """Poll model and route state until both are ready or time expires."""

    adapter = adapt_client(client)
    if start_time is None:
        start_time = monotonic()
    # Zero retains the existing single-observation contract, with finite I/O.
    deadline = start_time + (timeout_seconds or SINGLE_OBSERVATION_TIMEOUT_SECONDS)
    attempts = 0
    current_model = initial_model
    group = bool(get_field(initial_model, "roles"))
    initial_schedule = active_unpaused_schedule(initial_model)
    allowed_replicas = (
        allowed_scheduled_replicas(initial_schedule)
        if initial_schedule is not None
        else None
    )
    route_info = _empty_route_info(default_route_name)
    warnings: list[dict[str, Any]] = []
    progress: list[dict[str, Any]] = []
    seen_warning_codes: set[str] = set()
    route_lookup_observed = False
    route_lookup_succeeded = False
    route_targets_seen = False
    model_ready = False
    route_ready: bool | None = None
    observation_stale = False
    last_observed_at = isoformat(datetime.now(UTC))

    while True:
        attempts += 1
        try:
            route_info, route_warning, observed_now = bounded_read(
                deadline - monotonic(),
                lambda expected_route_id=expected_route_id: lookup_route_info(
                    adapter,
                    model_id=model_id,
                    default_route_name=default_route_name,
                    expected_route_id=expected_route_id,
                    discover_existing_route=discover_existing_route,
                ),
            )
        except ReadDeadlineExpired:
            observation_stale = True
            break
        if discover_existing_route and expected_route_id is None:
            _require_route_choice(route_warning)
        route_lookup_observed = observed_now
        if observed_now:
            route_lookup_succeeded = True
            if int_or_none(route_info.get("target_count")):
                route_targets_seen = True
        if expected_route_id is None and observed_now:
            expected_route_id = route_info.get("route_id")
        _append_warning_once(warnings, route_warning, seen_codes=seen_warning_codes)
        effective_expected_replicas = resolve_expected_replicas(
            current_model,
            expected_replicas=expected_replicas,
            allowed_replicas=allowed_replicas,
        )
        readiness = observe_readiness(
            current_model,
            route_info,
            expected_replicas=effective_expected_replicas,
            route_lookup_observed=route_lookup_observed,
            allowed_replicas=allowed_replicas,
        )
        model_ready = readiness.model_ready
        route_ready = readiness.route_ready
        now = monotonic()
        remaining = max(0.0, deadline - now)
        next_check_seconds = (
            None
            if model_ready and route_ready is True
            else min(interval_seconds, remaining)
        )
        instances = []
        instances_observed = False
        if not readiness.ready or generation_check is not None:
            try:
                instances = bounded_read(
                    deadline - monotonic(),
                    lambda: list_model_instances(client, model_id),
                )
                instances_observed = True
            except (CLIError, ReadDeadlineExpired):
                observation_stale = True
        generation_ready = generation_check is None or (
            instances_observed and generation_check(current_model, instances)
        )
        model_ready = model_ready and generation_ready
        now = monotonic()
        remaining = max(0.0, deadline - now)
        if next_check_seconds is not None or not generation_ready:
            next_check_seconds = min(interval_seconds, remaining)
        progress_entry = build_wait_progress_entry(
            attempt=attempts,
            elapsed_seconds=now - start_time,
            next_check_seconds=next_check_seconds,
            model=current_model,
            expected_replicas=effective_expected_replicas,
            model_ready=model_ready,
            route_ready=route_ready,
            route_lookup_observed=route_lookup_observed,
            route_info=route_info,
            instances=instances,
        )
        progress_entry.update(
            observation_stale=observation_stale, last_observed_at=last_observed_at
        )
        progress_entry["instances_observed"] = instances_observed
        if instances_observed:
            progress_entry["instances"] = [
                {
                    **normalize_instance(item),
                    "download_progress": download_percentage(
                        get_field(item, "download_progress")
                    ),
                }
                for item in instances
            ]
        progress.append(progress_entry)
        if progress_callback is not None:
            progress_callback(progress_entry)

        if model_ready and route_ready is True and now <= deadline:
            return ReadinessWaitResult(
                model=current_model,
                route=route_info,
                warnings=warnings,
                wait=build_wait_info(
                    requested=True,
                    completed=True,
                    completed_at=isoformat(datetime.now(UTC)),
                    attempts=attempts,
                    timeout_seconds=timeout_seconds,
                    poll_interval_seconds=interval_seconds,
                    model_ready=model_ready,
                    route_ready=route_ready,
                    route_lookup_observed=route_lookup_observed,
                ),
                progress=progress,
            )

        if (
            not group
            and allowed_replicas is not None
            and active_unpaused_schedule(current_model) is not None
            and int_or_none(get_field(current_model, "replicas"), coerce=True) == 0
            and 0 in allowed_replicas
        ):
            wait_info = build_wait_info(
                requested=True,
                completed=False,
                completed_at=None,
                attempts=attempts,
                timeout_seconds=timeout_seconds,
                poll_interval_seconds=interval_seconds,
                model_ready=model_ready,
                route_ready=route_ready,
                route_lookup_observed=route_lookup_observed,
            )
            raise UserActionRequiredError(
                f"Active scaling schedule set replicas to 0 during {operation_name}; cannot wait for serving readiness.",
                details={
                    "reason": "scheduled_replicas_zero",
                    "model_id": model_id,
                    "replicas": 0,
                    "model": normalize_model_info(
                        current_model, fallback_name=default_route_name
                    ),
                    "route": route_info,
                    "wait": wait_info,
                    "progress": progress,
                    "suggested_commands": [
                        f"gpustackctl models status --id {model_id}"
                    ],
                },
            )

        blocking_diagnostics = _collect_blocking_readiness_diagnostics(
            client,
            model_id=model_id,
            instances=instances,
        )
        terminal_failure = instances_observed and instances_failed_without_restart(
            current_model, instances
        )
        if terminal_failure and blocking_diagnostics is None:
            selected = normalize_instance(instances[0]) if len(instances) == 1 else None
            blocking_diagnostics = {
                "status": "available",
                "selected_instance": selected,
                "instances": [normalize_instance(item) for item in instances],
                "selection": {"reason": "instances_failed_without_restart"},
                "analysis": analyze_runtime_evidence(
                    log_text="", selected_instance=selected or {}
                ),
            }
        if blocking_diagnostics is not None or terminal_failure:
            blocking_diagnostics, effective_remediation = _final_diagnostics(
                client,
                model_id=model_id,
                model=current_model,
                resource_remediation=resource_remediation,
                existing=blocking_diagnostics,
                observation=ModelObservation(
                    current_model, instances, [], route_targets_observed=False
                ),
            )
            wait_info = build_wait_info(
                requested=True,
                completed=False,
                completed_at=None,
                attempts=attempts,
                timeout_seconds=timeout_seconds,
                poll_interval_seconds=interval_seconds,
                model_ready=model_ready,
                route_ready=route_ready,
                route_lookup_observed=route_lookup_observed,
            )
            blocked_entry = build_diagnostics_progress_entry(
                diagnostics=blocking_diagnostics,
                attempt=attempts,
                elapsed_seconds=monotonic() - start_time,
            )
            if blocked_entry is not None:
                progress.append(blocked_entry)
                if progress_callback is not None:
                    progress_callback(blocked_entry)
            raise UserActionRequiredError(
                f"{operation_name} readiness is blocked and requires intervention.",
                details={
                    "reason": "readiness_blocked",
                    "model": normalize_model_info(current_model, fallback_name=None),
                    "route": route_info,
                    "wait": wait_info,
                    "diagnostics": blocking_diagnostics,
                    "resource_remediation": effective_remediation,
                    "progress": progress,
                    "suggested_commands": [
                        f"gpustackctl models status --id {model_id}",
                        *effective_remediation.get("suggested_commands", []),
                    ],
                    **build_wait_observation_contract(
                        current_model,
                        route_info,
                        wait_info,
                        progress=progress,
                        reason_override="readiness_blocked",
                    ),
                },
            )

        if timeout_seconds == 0 or monotonic() >= deadline:
            break
        remaining = deadline - monotonic()
        if remaining > 0:
            sleep(min(interval_seconds, remaining))
        if monotonic() >= deadline:
            break
        try:
            current_model = bounded_read(
                deadline - monotonic(),
                lambda: (
                    adapter.get_item_json("models", model_id, resource_name="model")
                    if generation_check is not None or group
                    else adapter.get_item("models", model_id, resource_name="model")
                ),
            )
            observation_stale = False
            last_observed_at = isoformat(datetime.now(UTC))
        except ReadDeadlineExpired:
            observation_stale = True
            break
        except APIError as exc:
            if exc.code != "remote_unavailable":
                raise
            observation_stale = True
            _append_warning_once(
                warnings,
                render_issue(
                    "model_readiness_poll_unavailable",
                    "GPUStack model readiness poll was temporarily unavailable; continuing with the last observed model state.",
                    details=exc.details if isinstance(exc.details, dict) else {},
                ),
                seen_codes=seen_warning_codes,
            )

    wait_info = build_wait_info(
        requested=True,
        completed=False,
        completed_at=None,
        attempts=attempts,
        timeout_seconds=timeout_seconds,
        poll_interval_seconds=interval_seconds,
        model_ready=model_ready,
        route_ready=route_ready,
        route_lookup_observed=route_lookup_observed,
    )
    diagnostics, effective_remediation = _final_diagnostics(
        client,
        model_id=model_id,
        model=current_model,
        resource_remediation=resource_remediation,
    )
    if progress:
        progress[-1].update(
            observation_stale=observation_stale, last_observed_at=last_observed_at
        )
    wait_info["diagnostic_timeout_seconds"] = DIAGNOSTIC_TIMEOUT_SECONDS
    diagnostic_progress = build_diagnostics_progress_entries(
        diagnostics=diagnostics,
        attempt=attempts,
        elapsed_seconds=monotonic() - start_time,
    )
    progress.extend(diagnostic_progress)
    if progress_callback is not None:
        for progress_entry in diagnostic_progress:
            progress_callback(progress_entry)
    timeout_details: dict[str, Any] = {
        "suggested_commands": [
            f"gpustackctl models status --id {model_id}",
            f"gpustackctl --pretty models logs --id {model_id} --tail 100",
            f"gpustackctl --pretty models wait --id {model_id} --wait-timeout 1800",
        ],
        "model": normalize_model_info(current_model, fallback_name=None),
        "route": route_info,
        "wait": wait_info,
        "diagnostics": diagnostics,
        "resource_remediation": effective_remediation,
        "progress": progress,
        **build_wait_observation_contract(
            current_model,
            route_info,
            wait_info,
            progress=progress,
        ),
    }
    route_observation = _route_observation_issue(
        route_lookup_succeeded=route_lookup_succeeded,
        route_targets_seen=route_targets_seen,
    )
    if route_observation is not None:
        timeout_details["route_observation"] = route_observation
    raise WaitTimeoutError(
        f"Timed out waiting for {operation_name} readiness; the deployment was not cancelled.",
        details=timeout_details,
    )


def wait_for_existing_model_readiness(
    client: Any,
    *,
    initial_model: Any,
    default_route_name: str | None,
    timeout_seconds: float,
    interval_seconds: float,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    expected_route_id: int | None = None,
    generation_check: Callable[[Any, list[Any]], bool] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Wait for one resolved model and its route to become ready."""

    validate_wait_options(
        wait_timeout_seconds=timeout_seconds,
        wait_interval_seconds=interval_seconds,
    )
    start_time = None
    model = initial_model
    if get_field(model, "roles") and generation_check is None:
        start_time = monotonic()
        adapter = adapt_client(client)

        def generation_check(current, _instances):
            return get_field(current, "state") == "running"

        try:
            model = bounded_read(
                (timeout_seconds or SINGLE_OBSERVATION_TIMEOUT_SECONDS)
                - (monotonic() - start_time),
                lambda: adapter.get_item_json(
                    "models", required_int(model, "id", "model"), resource_name="model"
                ),
            )
        except ReadDeadlineExpired:
            model_id = required_int(model, "id", "model")
            raise WaitTimeoutError(
                "Timed out reading the model before readiness observation; the deployment was not cancelled.",
                details={
                    "reason": "readiness_read_timeout",
                    "phase": "preflight",
                    "model_id": model_id,
                    "wait_timeout_seconds": timeout_seconds,
                    "complete": False,
                    "suggested_commands": [f"gpustackctl models wait --id {model_id}"],
                },
            ) from None
    model_id = required_int(model, "id", "model")
    expected_replicas = required_int(model, "replicas", "model")
    if expected_replicas <= 0:
        schedule = get_field(model, "scaling_schedule")
        if get_field(schedule, "enabled") is True:
            raise UserActionRequiredError(
                "Cannot wait for readiness while the active scaling schedule sets replicas to 0.",
                details={
                    "reason": "scheduled_replicas_zero",
                    "phase": "preflight",
                    "model_id": model_id,
                    "replicas": expected_replicas,
                    "next_action": f"gpustackctl models status --id {model_id}",
                    "suggested_commands": [
                        f"gpustackctl models status --id {model_id}"
                    ],
                },
            )
        raise ValidationError(
            "Cannot wait for a stopped model; scale it above zero first.",
            details={
                "reason": "model_stopped",
                "phase": "preflight",
                "request_outcome": "not_sent",
                "model_id": model_id,
                "replicas": expected_replicas,
                "next_action": f"gpustackctl models status --id {model_id}",
            },
        )
    resolved_route_name = (
        _string_or_none(default_route_name)
        or _string_or_none(_get(model, "name"))
        or f"model-{model_id}"
    )
    readiness = wait_for_deployment_readiness(
        client,
        initial_model=model,
        model_id=model_id,
        expected_replicas=expected_replicas,
        default_route_name=resolved_route_name,
        timeout_seconds=timeout_seconds,
        interval_seconds=interval_seconds,
        operation_name="models wait",
        expected_route_id=expected_route_id,
        progress_callback=progress_callback,
        generation_check=generation_check,
        start_time=start_time,
        discover_existing_route=default_route_name is None
        and expected_route_id is None,
    )
    result = {
        "model": normalize_model_info(
            readiness.model, fallback_name=resolved_route_name
        ),
        "route": readiness.route,
        "wait": readiness.wait,
        "progress": readiness.progress,
    }
    result.update(
        build_wait_observation_contract(
            readiness.model,
            readiness.route,
            readiness.wait,
            progress=readiness.progress,
        )
    )
    return result, readiness.warnings


def resolve_existing_model_route_id(
    client: Any, *, model_id: int, model_name: str
) -> int | None:
    """Pin a discovered route before restart; reject known route ambiguity."""
    try:
        route, warning, observed = bounded_read(
            SINGLE_OBSERVATION_TIMEOUT_SECONDS,
            lambda: lookup_route_info(
                adapt_client(client),
                model_id=model_id,
                default_route_name=model_name,
                discover_existing_route=True,
            ),
        )
    except (APIError, DependencyError, ReadDeadlineExpired):
        return None
    try:
        _require_route_choice(warning, operation="restart")
    except UserActionRequiredError as error:
        error.details.update(phase="preflight", request_outcome="not_sent")
        raise
    return route.get("route_id") if observed else None


def _route_observation_issue(
    *, route_lookup_succeeded: bool, route_targets_seen: bool
) -> dict[str, Any] | None:
    """Name a missing route link when the wait timed out without one.

    A model with no linked route can never report readiness, and the generic
    timeout message sends readers to the Worker instead of the routing table.
    Only claim this after a lookup succeeded: an unreachable route list is
    absence of evidence, not evidence of no route.
    """

    if not route_lookup_succeeded or route_targets_seen:
        return None
    return {
        "observed": False,
        "target_count": 0,
        "reason": "route_targets_not_observed",
        "message": (
            "No route target was linked to this model during the wait; "
            "a deployment without a linked route cannot become ready."
        ),
        "suggested_commands": ["gpustackctl routes list"],
    }


def _route_choice_commands(
    details: dict[str, Any], *, operation: str = "wait"
) -> list[str]:
    """Exact commands that disambiguate the routes the Server reported.

    The selector keeps ``--route`` exclusive with ``--id`` and ``--name``, so a
    caller told to "select an exact --route" cannot act on that instruction
    without the route name. Deriving the commands from the observed targets
    keeps the suggestion true to this Server's routes instead of a placeholder.
    """

    names = [
        route["name"]
        for route in details.get("routes") or []
        if isinstance(route, dict)
        and isinstance(route.get("name"), str)
        and route["name"]
    ]
    return [
        f"gpustackctl models {operation} --route {shlex.quote(name)}" for name in names
    ]


def _require_route_choice(
    warning: dict[str, Any] | None, *, operation: str = "wait"
) -> None:
    if warning is not None and warning.get("code") == "route_target_identity_ambiguous":
        details = warning.get("details", {})
        raise UserActionRequiredError(
            f"Multiple routes are linked to this model; select an exact --route before {operation}ing.",
            details={
                **details,
                "reason": "route_target_identity_ambiguous",
                "suggested_commands": _route_choice_commands(
                    details, operation=operation
                ),
            },
        )


# An unreachable Worker or an error state does not prove process exit.
STOPPED_INSTANCE_STATES = frozenset({"stopped", "exited"})


def wait_for_instances_stopped(
    client: Any,
    *,
    model_id: int,
    timeout_seconds: float,
    interval_seconds: float,
) -> dict[str, Any]:
    """Wait until no instance of one model is still serving.

    A stopped deployment is the precondition for restarting it: scaling to zero
    only saves the desired count, and releasing device memory is not implied by
    that write. A timeout is raised rather than ignored, so the caller does not
    start a new instance while the old one still holds its resources.
    """
    validate_wait_options(
        wait_timeout_seconds=timeout_seconds,
        wait_interval_seconds=interval_seconds,
    )
    start = monotonic()
    deadline = start + (timeout_seconds or SINGLE_OBSERVATION_TIMEOUT_SECONDS)
    observed_states: list[str] = []
    while True:
        try:
            instances = bounded_read(
                max(0.001, deadline - monotonic()),
                lambda: list_model_instances(client, model_id),
            )
        except ReadDeadlineExpired:
            raise WaitTimeoutError(
                "Timed out observing model shutdown.",
                details={"model_id": model_id, "timeout_seconds": timeout_seconds},
            ) from None
        observed_states = [
            str(
                string_or_none(get_field(item, "state"), coerce=True, allow_enum=True)
                or "unknown"
            ).lower()
            for item in instances
        ]
        if not instances or all(
            state in STOPPED_INSTANCE_STATES for state in observed_states
        ):
            return {
                "model_id": model_id,
                "observed_states": observed_states,
                "instance_count": len(instances),
            }
        if timeout_seconds == 0 or monotonic() >= deadline:
            raise WaitTimeoutError(
                "Timed out waiting for model instances to stop.",
                details={
                    "model_id": model_id,
                    "observed_states": observed_states,
                    "timeout_seconds": _json_safe_number(timeout_seconds),
                },
            )
        sleep(min(interval_seconds, max(0.0, deadline - monotonic())))


def _final_diagnostics(
    client: Any,
    *,
    model_id: int,
    model: Any,
    resource_remediation: dict[str, Any] | None,
    existing: dict[str, Any] | None = None,
    observation: ModelObservation | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Spend one shared diagnostic budget, without replacing the primary error."""
    deadline = monotonic() + DIAGNOSTIC_TIMEOUT_SECONDS
    diagnostics = dict(existing or {})
    selected = diagnostics.get("selected_instance") or {}
    try:
        evidence = bounded_read(
            deadline - monotonic(),
            lambda: _collect_wait_timeout_diagnostics(
                client,
                model_id=model_id,
                observation=observation,
                instance_id=selected.get("id"),
            ),
        )
    except (ReadDeadlineExpired, Exception) as exc:
        evidence = {
            "status": "unavailable",
            "reason": {
                "code": "diagnostic_timeout"
                if isinstance(exc, ReadDeadlineExpired)
                else "diagnostic_unavailable",
                "message": "Supplementary log diagnostics could not complete within their budget.",
            },
        }
    if existing is None:
        diagnostics = evidence
    elif evidence.get("status") == "available":
        diagnostics["logs"] = evidence.get("logs", {})
        if (
            diagnostics.get("selection", {}).get("reason")
            == "instances_failed_without_restart"
        ):
            diagnostics.update(evidence)
    else:
        diagnostics["logs"] = evidence
    diagnostics["budget_seconds"] = DIAGNOSTIC_TIMEOUT_SECONDS
    remediation = resource_remediation or {}
    if not remediation:
        try:
            remediation = bounded_read(
                deadline - monotonic(),
                lambda: _build_readiness_remediation(
                    client, model=model, diagnostics=diagnostics
                ),
            )
        except (ReadDeadlineExpired, Exception):
            diagnostics["remediation_unavailable"] = True
    return diagnostics, remediation


def _collect_wait_timeout_diagnostics(
    client: Any,
    *,
    model_id: int,
    observation: ModelObservation | None = None,
    instance_id: int | None = None,
) -> dict[str, Any]:
    try:
        observation_warnings = []
        if observation is None:
            observation, observation_warnings = observe_model(
                client,
                selector=ModelSelector(model_id=model_id),
                include_route_targets=False,
            )
        log_instances = [
            item
            for item in observation.instances
            if instance_id is None or get_field(item, "id") == instance_id
        ]
        if log_instances and all(
            get_field(item, "worker_id", "unobserved") is None for item in log_instances
        ):
            return {
                "status": "unavailable",
                "reason": {
                    "code": "worker_not_assigned",
                    "message": "No Worker is assigned; instance logs are not available yet.",
                    "details": {
                        "instances": [
                            normalize_instance(item) for item in observation.instances
                        ]
                    },
                },
            }
        result, warnings = collect_model_log_evidence(
            client,
            observation,
            tail=200,
            instance_id=instance_id,
            warnings=observation_warnings,
        )
    except CLIError as exc:
        return {
            "status": "unavailable",
            "reason": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            },
        }

    logs = result.get("logs", {}) if isinstance(result.get("logs"), dict) else {}
    analysis = result.get("analysis")
    if not isinstance(analysis, dict):
        analysis = {
            "status": "insufficient_evidence",
            "probable_causes": [],
            "suggested_actions": [
                "Run gpustackctl models status to inspect instance state and route targets.",
                "Run gpustackctl models logs with a larger --tail value.",
            ],
        }
    return {
        "status": "available",
        "warnings": warnings,
        "selected_instance": result.get("selected_instance"),
        "selection": result.get("selection"),
        "analysis": analysis,
        "logs": {
            "tail": result.get("log_request", {}).get("tail"),
            "previous": result.get("log_request", {}).get("previous"),
            "line_count": logs.get("line_count"),
            "text": "\n".join(str(logs.get("text") or "").splitlines()[-200:])
            .encode("utf-8")[-65536:]
            .decode("utf-8", errors="ignore"),
        },
    }


def _collect_blocking_readiness_diagnostics(
    client: Any,
    *,
    model_id: int,
    instances: list[Any] | None = None,
) -> dict[str, Any] | None:
    """Return scheduler/runtime evidence that requires intervention, without logs."""

    if instances is None:
        try:
            instances = list_model_instances(client, model_id)
        except CLIError:
            return None
    for instance in instances:
        normalized = normalize_instance(instance)
        analysis = analyze_runtime_evidence(log_text="", selected_instance=normalized)
        causes = analysis.get("probable_causes")
        if not isinstance(causes, list) or not any(
            isinstance(cause, dict)
            and cause.get("code") == "scheduler_no_suitable_workers"
            for cause in causes
        ):
            continue
        return {
            "status": "available",
            "warnings": [],
            "selected_instance": normalized,
            "selection": {
                "reason": "blocking_runtime_evidence",
                "basis": ["state", "state_message"],
            },
            "analysis": analysis,
            "logs": {"tail": 0, "previous": False, "line_count": 0},
        }
    return None


def _build_readiness_remediation(
    client: Any,
    *,
    model: Any,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    """Build read-only resource actions from scheduler VRAM evidence."""

    analysis = diagnostics.get("analysis")
    if not isinstance(analysis, dict):
        return {}
    reason_codes = {
        str(item.get("code"))
        for item in analysis.get("probable_causes", [])
        if isinstance(item, dict) and item.get("code")
    }
    if not reason_codes:
        return {}

    selected_instance = diagnostics.get("selected_instance")
    state_message = _string_or_none(_get(selected_instance, "state_message")) or ""
    cluster_id = _int_or_none(_get(model, "cluster_id"))
    if cluster_id is None:
        cluster_id = _int_or_none(_get(selected_instance, "cluster_id"))
    target_cluster = {
        "id": cluster_id,
        "name": public_text_or_none(
            _string_or_none(_get(model, "cluster_name"))
            or _string_or_none(_get(selected_instance, "cluster_name"))
        ),
    }
    return build_resource_remediation(
        client,
        target_cluster=target_cluster,
        available_vram_bytes=_parse_scheduler_memory(
            state_message,
            r"current available (?:GPU|gpu) only has\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB)",
        ),
        required_vram_floor_bytes=_parse_scheduler_memory(
            state_message,
            r"model requires approximately\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB)",
        ),
        reason_codes=reason_codes,
        replan_command=build_replan_command(_model_replan_request(model)),
    )


def _model_replan_request(model: Any) -> dict[str, Any]:
    """Project an observed model into supported deploy-plan inputs."""

    source = string_or_none(_get(model, "source"), allow_enum=True)
    if source is None:
        return {}
    source = source.lower()
    model_reference = {
        "huggingface": "huggingface_repo_id",
        "modelscope": "model_scope_model_id",
        "model_scope": "model_scope_model_id",
        "local_path": "local_path",
    }.get(source)
    reference = (
        _string_or_none(_get(model, model_reference)) if model_reference else None
    )
    if reference is None:
        return {}
    request: dict[str, Any] = {
        "source": "modelscope" if source == "model_scope" else source,
        "model": reference,
        "cluster": _int_or_none(_get(model, "cluster_id")),
        "backend": string_or_none(_get(model, "backend"), allow_enum=True),
        "replicas": _int_or_none(_get(model, "replicas")),
    }
    distributed = _get(model, "distributed_inference_across_workers")
    if isinstance(distributed, bool):
        request["distributed_across_workers"] = "true" if distributed else "false"
    scheduling = string_or_none(_get(model, "placement_strategy"), allow_enum=True)
    if scheduling in {"binpack", "spread"}:
        request["scheduling_preference"] = scheduling
    return {key: value for key, value in request.items() if value is not None}


def _parse_scheduler_memory(text: str, pattern: str) -> int | None:
    match = re.search(pattern, text, re.IGNORECASE)
    if match is None:
        return None
    try:
        value = float(match.group(1))
    except (TypeError, ValueError):
        return None
    unit = match.group(2).lower()
    multiplier = 1024**3 if unit in {"gib", "gb"} else 1024**2
    return int(value * multiplier)


def lookup_route_info(
    adapter: Any,
    *,
    model_id: int,
    default_route_name: str,
    expected_route_id: int | None = None,
    discover_existing_route: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, bool]:
    """Observe route targets, with route-summary fallback when necessary."""

    try:
        targets = adapter.list_items(
            "model_route_targets",
            resource_name="model route targets",
            params={"model_id": model_id},
            paginate=True,
        )
    except APIError as exc:
        route_summary, route_summary_warning = lookup_route_summary(
            adapter,
            route_name=default_route_name,
        )
        if route_summary is not None and (
            expected_route_id is None
            or route_summary.get("route_id") == expected_route_id
        ):
            return (
                route_summary,
                render_issue(
                    "route_target_lookup_failed",
                    "Failed to query route targets for the created model; route summary does not prove this model's readiness.",
                    details={
                        "reason": public_text_or_none(str(exc)),
                        "fallback": "model_routes_http",
                    },
                ),
                False,
            )
        return (
            _empty_route_info(default_route_name),
            render_issue(
                "route_target_lookup_failed",
                "Failed to query route targets for the created model.",
                details={
                    "reason": public_text_or_none(str(exc)),
                    **(
                        {"route_summary_reason": route_summary_warning["details"]}
                        if isinstance(route_summary_warning, dict)
                        and isinstance(route_summary_warning.get("details"), dict)
                        else {}
                    ),
                },
            ),
            False,
        )
    except DependencyError as exc:
        route_summary, _route_summary_warning = lookup_route_summary(
            adapter,
            route_name=default_route_name,
        )
        if route_summary is not None and (
            expected_route_id is None
            or route_summary.get("route_id") == expected_route_id
        ):
            return (
                route_summary,
                render_issue(
                    "route_target_lookup_unavailable",
                    "GPUStack client does not expose route target lookup capability; route summary does not prove this model's readiness.",
                    details={
                        **(exc.details if isinstance(exc.details, dict) else {}),
                        "fallback": "model_routes_http",
                    },
                ),
                False,
            )
        return (
            _empty_route_info(default_route_name),
            render_issue(
                "route_target_lookup_unavailable",
                "GPUStack client does not expose route target lookup capability; returning planned route name only.",
                details=exc.details if isinstance(exc.details, dict) else {},
            ),
            False,
        )

    targets = [
        target
        for target in targets
        if _get(target, "model_id") == model_id
        and type(_get(target, "route_id")) is int
        and _get(target, "route_id") > 0
        and (
            _get(target, "route_id") == expected_route_id
            if expected_route_id is not None
            else discover_existing_route
            or _string_or_none(_get(target, "route_name")) == default_route_name
        )
    ]
    if discover_existing_route and expected_route_id is None:
        named_targets = [
            target
            for target in targets
            if _string_or_none(_get(target, "route_name")) == default_route_name
        ]
        targets = named_targets or targets
    route_ids = {_get(target, "route_id") for target in targets}
    route_names = {
        name
        for target in targets
        if (name := _string_or_none(_get(target, "route_name"))) is not None
    }
    if len(route_ids) > 1 or len(route_names) > 1:
        return (
            _empty_route_info(default_route_name),
            render_issue(
                "route_target_identity_ambiguous",
                "Route targets do not identify one unambiguous route for this model.",
                details={
                    "model_id": model_id,
                    "route_name": public_text_or_none(default_route_name),
                    "route_ids": sorted(route_ids),
                    "routes": [
                        {"id": route_id, "name": public_text_or_none(name) or ""}
                        for route_id, name in sorted(
                            {
                                (
                                    _get(target, "route_id"),
                                    _string_or_none(_get(target, "route_name")) or "",
                                )
                                for target in targets
                            }
                        )
                    ],
                },
            ),
            False,
        )
    route_name = next(iter(route_names), default_route_name)
    route_id = next(iter(route_ids), None)
    normalized_targets = [normalize_route_target(target) for target in targets]
    ready_target_count = _count_ready_targets(normalized_targets)
    return (
        {
            "name": public_text_or_none(route_name),
            "route_id": route_id,
            "target_count": len(normalized_targets),
            "ready_target_count": ready_target_count,
            "targets": normalized_targets,
            "observation_source": "model_route_targets",
        },
        None,
        True,
    )


def lookup_route_summary(
    adapter: Any,
    *,
    route_name: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Look up one exact route through the route summary endpoint."""

    try:
        items = adapter.list_items_json(
            "model_routes",
            resource_name="model routes",
            params={"name": route_name},
            paginate=True,
        )
    except APIError as exc:
        return None, render_issue(
            "route_summary_lookup_failed",
            "Failed to query route summary from GPUStack.",
            details={
                "route_name": public_text_or_none(route_name),
                "reason": public_text_or_none(str(exc)),
            },
        )

    exact = [
        item for item in items if _string_or_none(_get(item, "name")) == route_name
    ]
    if not exact:
        return None, None
    if len(exact) > 1:
        return None, render_issue(
            "route_summary_lookup_ambiguous",
            "Multiple GPUStack routes matched the planned route name during readiness lookup.",
            details={
                "route_name": public_text_or_none(route_name),
                "route_ids": [_get(item, "id") for item in exact],
            },
        )
    route = exact[0]
    return {
        "name": public_text_or_none(_string_or_none(_get(route, "name")) or route_name),
        "route_id": _get(route, "id"),
        "target_count": _int_or_none(_get(route, "targets")),
        "ready_target_count": _int_or_none(_get(route, "ready_targets")),
        "targets": [],
        "observation_source": "model_routes_http",
    }, None


def build_wait_info(
    *,
    requested: bool,
    completed: bool,
    completed_at: str | None,
    attempts: int,
    timeout_seconds: float | None,
    poll_interval_seconds: float | None,
    model_ready: bool | None,
    route_ready: bool | None,
    route_lookup_observed: bool | None,
) -> dict[str, Any]:
    """Build the stable wait-result payload."""

    return {
        "requested": requested,
        "completed": completed,
        "completed_at": completed_at,
        "attempts": attempts,
        "timeout_seconds": timeout_seconds,
        "poll_interval_seconds": poll_interval_seconds,
        "model_ready": model_ready,
        "route_ready": route_ready,
        "route_lookup_observed": route_lookup_observed,
    }


def build_wait_observation_contract(
    model: Any,
    route_info: dict[str, Any],
    wait_info: dict[str, Any],
    *,
    progress: list[dict[str, Any]],
    reason_override: str | None = None,
) -> dict[str, Any]:
    """Expose the same decision fields for the existing-model wait path."""

    completed = bool(wait_info.get("completed"))
    progress_entry = progress[-1] if progress else {}
    phase = progress_entry.get("phase")
    if not isinstance(phase, str) or not phase:
        phase = "ready" if completed else "waiting"
    reason = (
        None
        if completed
        else ("readiness_blocked" if phase == "blocked" else "wait_timeout")
    )
    if reason_override is not None:
        reason = reason_override
    revision = configuration_revision(model)
    model_id = get_field(model, "id")
    organization_id = get_field(model, "organization_id")
    return {
        "state": "ready" if completed else "waiting",
        "phase": phase,
        "reason": reason,
        "evidence": [
            {
                "source": "wait",
                "model_ready": wait_info.get("model_ready"),
                "route_ready": wait_info.get("route_ready"),
                "route_lookup_observed": wait_info.get("route_lookup_observed"),
                "attempts": wait_info.get("attempts"),
            },
            {
                "source": "route",
                "route_id": route_info.get("route_id"),
                "route_name": public_text_or_none(route_info.get("name")),
                "target_count": route_info.get("target_count"),
                "ready_target_count": route_info.get("ready_target_count"),
                "observation_source": route_info.get("observation_source"),
            },
        ],
        "next_actions": [
            {
                "kind": "observe",
                "requires_confirmation": False,
                "command": f"gpustackctl models status --id {model_id}",
            },
            {
                "kind": "logs",
                "requires_confirmation": False,
                "command": f"gpustackctl models logs --id {model_id}",
            },
        ],
        "identity": {
            "model_id": get_field(model, "id"),
            "model_name": public_text_or_none(get_field(model, "name")),
            "cluster_id": get_field(model, "cluster_id"),
            "route_id": route_info.get("route_id"),
            "route_name": public_text_or_none(route_info.get("name")),
            "configuration_hash": revision["hash"],
            "configuration_revision": revision,
            **(
                {"organization_id": organization_id}
                if organization_id is not None
                else {}
            ),
        },
    }


def normalize_model_info(value: Any, *, fallback_name: str | None) -> dict[str, Any]:
    """Normalize the model fields exposed by apply and timeout errors."""

    payload = normalize_model(value)
    payload["id"] = required_int(value, "id", "model")
    raw_name = _string_or_none(_get(value, "name")) or _string_or_none(fallback_name)
    payload["name"] = public_text_or_none(raw_name)
    return payload


def required_int(value: Any, key: str, resource_name: str) -> int:
    """Require an integer identifier from a GPUStack response."""

    field_value = _get(value, key)
    if isinstance(field_value, bool) or not isinstance(field_value, int):
        raise APIError(
            f"GPUStack {resource_name} response is missing integer field {key}.",
            details={"field": key},
        )
    return field_value


def isoformat(value: datetime) -> str:
    """Format runtime timestamps for stable JSON output."""

    return value.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _empty_route_info(default_route_name: str) -> dict[str, Any]:
    return {
        "name": public_text_or_none(default_route_name),
        "route_id": None,
        "target_count": 0,
        "ready_target_count": None,
        "targets": [],
        "observation_source": None,
    }


def _count_ready_targets(targets: list[dict[str, Any]]) -> int | None:
    ready_states = {"active", "ready"}
    saw_state = False
    ready_count = 0
    for target in targets:
        state = _string_or_none(target.get("state"))
        if state is None:
            continue
        saw_state = True
        if state in ready_states:
            ready_count += 1
    if not saw_state:
        return None
    return ready_count


def _append_warning_once(
    warnings: list[dict[str, Any]],
    warning: dict[str, Any] | None,
    *,
    seen_codes: set[str] | None = None,
) -> None:
    if not isinstance(warning, dict):
        return
    code = _string_or_none(warning.get("code"))
    if seen_codes is not None and code:
        if code in seen_codes:
            return
        seen_codes.add(code)
    warnings.append(warning)


def _get(value: Any, key: str, default: Any = None) -> Any:
    return get_field(value, key, default)


def _string_or_none(value: Any) -> str | None:
    return string_or_none(value)


def _int_or_none(value: Any) -> int | None:
    return int_or_none(value, coerce=True)
