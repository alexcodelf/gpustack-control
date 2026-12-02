"""Shared model and route readiness observation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.value_utils import get_field, int_or_none, string_or_none


@dataclass(frozen=True, slots=True)
class ReadinessObservation:
    """One stable conclusion from model and route observations."""

    model_ready: bool
    route_ready: bool | None
    route_lookup_observed: bool

    @property
    def ready(self) -> bool:
        return self.model_ready and self.route_ready is True

    def as_progress_fields(self) -> dict[str, bool | None]:
        return {
            "model_ready": self.model_ready,
            "route_ready": self.route_ready,
            "route_lookup_observed": self.route_lookup_observed,
        }


def active_unpaused_schedule(model: Any) -> Any:
    """Return the active unpaused scaling_schedule, or None."""
    schedule = get_field(model, "scaling_schedule")
    if (
        schedule is not None
        and get_field(schedule, "enabled") is True
        and get_field(schedule, "paused") is not True
    ):
        return schedule
    return None


def allowed_scheduled_replicas(schedule: Any) -> set[int] | None:
    """Return replica counts the Server may compute for an enabled schedule."""
    if schedule is None or get_field(schedule, "enabled") is not True:
        return None
    if get_field(schedule, "paused") is True:
        return {0}
    allowed: set[int] = set()
    baseline = get_field(schedule, "baseline_replicas")
    if type(baseline) is int and baseline >= 0:
        allowed.add(baseline)
    rules = get_field(schedule, "rules")
    if isinstance(rules, list):
        for rule in rules:
            replicas = get_field(rule, "replicas")
            if type(replicas) is int and replicas >= 0:
                allowed.add(replicas)
    return allowed or None


def resolve_expected_replicas(
    model: Any,
    *,
    expected_replicas: int,
    allowed_replicas: set[int] | None = None,
) -> int:
    """Track observed scheduled replicas when an active unpaused schedule permits it."""
    if allowed_replicas is None or active_unpaused_schedule(model) is None:
        return expected_replicas
    observed = int_or_none(get_field(model, "replicas"), coerce=True)
    if observed is not None and observed > 0 and observed in allowed_replicas:
        return observed
    return expected_replicas


def observe_readiness(
    model: Any,
    route_info: dict[str, Any],
    *,
    expected_replicas: int,
    route_lookup_observed: bool,
    allowed_replicas: set[int] | None = None,
) -> ReadinessObservation:
    """Evaluate readiness without performing I/O or changing lifecycle state."""

    model_ready = _model_ready(
        model,
        expected_replicas=expected_replicas,
        allowed_replicas=allowed_replicas,
    )
    route_ready = _route_ready(route_info) if route_lookup_observed else None
    return ReadinessObservation(
        model_ready=model_ready,
        route_ready=route_ready,
        route_lookup_observed=route_lookup_observed,
    )


def role_replica_counts(model: Any) -> tuple[int, int] | None:
    """Sum complete per-role counts from the Server's RoleStatus rows."""

    roles = get_field(model, "roles")
    status = get_field(model, "role_status")
    if not roles or not isinstance(status, dict):
        return None
    names = [get_field(role, "name") for role in roles]
    if (
        not names
        or not all(isinstance(name, str) and name for name in names)
        or len(names) != len(set(names))
    ):
        return None
    ready_total = desired_total = 0
    for name in names:
        if name not in status:
            return None
        row = status[name]
        ready = int_or_none(get_field(row, "ready"), coerce=True)
        desired = int_or_none(get_field(row, "desired"), coerce=True)
        if (
            type(ready) is not int
            or ready < 0
            or type(desired) is not int
            or desired < 0
        ):
            return None
        ready_total += ready
        desired_total += desired
    return ready_total, desired_total


def instances_failed_without_restart(model: Any, instances: list[Any]) -> bool:
    """A failed replica may recover unless restart is explicitly disabled.

    Require zero ready replicas and one failed instance per configured replica.
    Keep waiting when the replica count or restart policy is unknown.
    """
    if get_field(model, "restart_on_error") is not False:
        return False
    if int_or_none(get_field(model, "ready_replicas"), coerce=True) != 0:
        return False
    if not instances or not all(
        (string_or_none(get_field(item, "state"), allow_enum=True) or "").lower()
        in {"error", "failed"}
        for item in instances
    ):
        return False
    counts = role_replica_counts(model)
    if counts is not None:
        ready, desired = counts
        return ready == 0 and desired > 0 and len(instances) == desired
    if get_field(model, "roles"):
        return False
    return len(instances) == int_or_none(get_field(model, "replicas"), coerce=True)


def _model_ready(
    model: Any,
    *,
    expected_replicas: int,
    allowed_replicas: set[int] | None = None,
) -> bool:
    roles = get_field(model, "roles")
    if roles:
        status = get_field(model, "role_status")
        names = [get_field(role, "name") for role in roles]
        require_all = (
            get_field(get_field(model, "disaggregation"), "readiness") == "all"
        )
        if not all(isinstance(name, str) and name for name in names):
            return False
        return (
            string_or_none(get_field(model, "state"), allow_enum=True) == "running"
            and isinstance(status, dict)
            and len(names) == len(set(names))
            and all(
                isinstance(name, str)
                and name in status
                and (int_or_none(get_field(status[name], "ready")) or 0)
                >= (
                    (int_or_none(get_field(status[name], "desired")) or 1)
                    if require_all
                    else 1
                )
                for name in names
            )
        )
    target_replicas = resolve_expected_replicas(
        model,
        expected_replicas=expected_replicas,
        allowed_replicas=allowed_replicas,
    )
    replicas = int_or_none(get_field(model, "replicas"), coerce=True)
    ready_replicas = int_or_none(get_field(model, "ready_replicas"), coerce=True) or 0
    return replicas == target_replicas and ready_replicas >= target_replicas


def _route_ready(route_info: dict[str, Any]) -> bool:
    if route_info.get("observation_source") == "model_routes_http":
        return False
    ready_target_count = int_or_none(route_info.get("ready_target_count"), coerce=True)
    if ready_target_count is not None:
        return ready_target_count >= 1
    target_count = int_or_none(route_info.get("target_count"), coerce=True) or 0
    if target_count < 1:
        return False
    return any(
        string_or_none(target.get("state")) in {"active", "ready"}
        for target in route_info.get("targets", [])
        if isinstance(target, dict)
    )
