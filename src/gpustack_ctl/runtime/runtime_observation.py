"""Deployment-bound runtime observation over a fixed, reviewed target.

A caller reads current instance/route/configuration facts and bounded startup
logs here. Instance replacement and its journal stay in ``instance_rollout``.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import UserActionRequiredError
from ..core.read_deadline import ReadDeadlineExpired, bounded_read
from ..deploy.deployment_identity import (
    identity_mismatches,
    observe_deployment_identity,
    require_route_attribution,
)
from ..models.configuration_identity import (
    compare_configuration_revisions,
    configuration_revision,
)
from ..models.configuration_schema import read_configuration_schema
from ..resources.backends import runtime_verification_scope
from .runtime_configuration import (
    instance_generation,
    parse_runtime_startup,
    runtime_binding,
    runtime_support,
    unverified_runtime_fields,
)


def _blocked(reason: str, **details: Any) -> None:
    raise UserActionRequiredError(
        "Runtime observation cannot establish the required evidence; no deployment mutation was sent.",
        details={"reason": reason, **details},
    )


def _rollout_blocked(reason: str, **details: Any) -> None:
    """Keep the established rollout error wording for its own callers."""

    raise UserActionRequiredError(
        "Instance rollout cannot establish the required evidence; no additional deletion was sent.",
        details={"reason": reason, **details},
    )


def _observe_bounded(
    seconds: float,
    operation: Callable[[], Any],
    *,
    timeout_reason: str,
    rollout: bool = False,
) -> Any:
    try:
        return bounded_read(seconds, operation)
    except ReadDeadlineExpired:
        (_rollout_blocked if rollout else _blocked)(timeout_reason, status="unknown")


def observe_target(
    adapter: Any,
    spec: Mapping[str, Any],
    *,
    rollout: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Observe one already-resolved deployment identity and configuration."""

    blocked = _rollout_blocked if rollout else _blocked
    identity = spec["identity"]
    connection = adapter.connection_identity()
    if connection["server_url"] != identity["server_url"] or connection.get(
        "requested_organization_id"
    ) not in (
        None,
        identity.get("requested_organization_id", identity.get("organization_id")),
    ):
        blocked("rollout_environment_mismatch")
    model, observed_identity = observe_deployment_identity(
        adapter,
        model_id=identity["model_id"],
        route_id=identity["route_id"],
        server_url=connection["server_url"],
        organization_id=connection.get("requested_organization_id"),
        require_unique_target=True,
    )
    if model.get("id") != identity["model_id"] or identity_mismatches(
        identity, observed_identity
    ):
        blocked("rollout_identity_drift")
    schema = (
        read_configuration_schema(adapter, force=True)
        if spec["configuration_revision"].get("schema_evidence")
        else None
    )
    comparison = compare_configuration_revisions(
        spec["configuration_revision"],
        configuration_revision(model, schema=schema),
        allow_runtime_meta_sync=True,
    )
    if comparison["status"] != "matched":
        blocked("rollout_configuration_drift", comparison=comparison)
    targets = list_route_targets(adapter, identity["model_id"])
    if spec.get("affected_targets") is not None and targets != spec["affected_targets"]:
        blocked("rollout_route_membership_drift")
    require_route_attribution(
        adapter, identity, reason="rollout_route_attribution_unknown"
    )
    items = adapter.list_items_json(
        "model_instances",
        resource_name="model instances",
        params={"model_id": identity["model_id"]},
        paginate=True,
    )
    instances = [item for item in items if item.get("model_id") == identity["model_id"]]
    if len(instances) > 32 or len({i.get("id") for i in instances}) != len(instances):
        blocked("rollout_instance_set_invalid")
    return model, instances


def list_route_targets(adapter: Any, model_id: int) -> list[dict[str, Any]]:
    items = adapter.list_items_json(
        "model_route_targets",
        resource_name="route targets",
        params={"model_id": model_id},
        paginate=True,
    )
    targets = [
        {
            key: item.get(key)
            for key in ("id", "route_id", "model_id", "weight", "fallback_status_codes")
        }
        for item in items
        if item.get("model_id") == model_id
    ]
    if not targets or any(
        type(item["id"]) is not int or type(item["route_id"]) is not int
        for item in targets
    ):
        _blocked("rollout_route_evidence_incomplete")
    return sorted(targets, key=lambda item: item["id"])


def healthy_instances(instances: list[dict[str, Any]], replicas: int) -> bool:
    return len(instances) == replicas and all(
        i.get("state") == "running" for i in instances
    )


def runtime_budget(deadline: float | None) -> float:
    remaining = 10.0 if deadline is None else min(10.0, deadline - time.monotonic())
    if remaining <= 0:
        _blocked("runtime_observation_deadline", status="unknown")
    return remaining


def read_runtime_evidence(
    adapter: Any,
    configuration: Mapping[str, Any],
    instances: list[dict[str, Any]],
    *,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    evidence = []
    for instance in sorted(instances, key=lambda item: item["id"]):
        generation = instance_generation(instance)
        if (instance.get("distributed_servers") or {}).get("subordinate_workers"):
            _blocked("distributed_runtime_verification_unsupported", status="unknown")
        log_deadline = time.monotonic() + min(8.0, runtime_budget(deadline))
        remaining_bytes = 2_000_000
        windows = []
        read_bytes = getattr(adapter, "read_runtime_logs_bytes", None)
        for tail in (2000, 10_000):
            if callable(read_bytes):
                raw = _observe_bounded(
                    runtime_budget(log_deadline),
                    lambda reader=read_bytes, instance_id=instance["id"], tail=tail, bound=remaining_bytes: (
                        reader(instance_id, tail=tail, max_bytes=bound)
                    ),
                    timeout_reason="runtime_observation_timeout",
                )
                logs = raw.decode("utf-8", errors="replace")
            else:
                logs = _observe_bounded(
                    runtime_budget(log_deadline),
                    lambda instance_id=instance["id"], tail=tail, bound=remaining_bytes: (
                        adapter.read_runtime_logs(
                            instance_id, tail=tail, max_bytes=bound
                        )
                    ),
                    timeout_reason="runtime_observation_timeout",
                )
                raw = logs.encode("utf-8")
            remaining_bytes -= len(raw)
            windows.append(
                {
                    "tail": tail,
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
            result = parse_runtime_startup(configuration, logs)
            # Only missing startup evidence permits a second, larger read window.
            # A mismatch, ambiguous boot or denied read is never masked by retry.
            if (
                result.get("reason") != "runtime_startup_record_missing"
                or remaining_bytes <= 0
            ):
                break
        result["log_observation"] = {
            "windows": windows,
            "requests": len(windows),
            "observed_at": datetime.now(UTC).isoformat(),
            "current_container_only": True,
            "limit": "At most two windows and 2000000 bytes total per instance; missing records remain unknown.",
        }
        if result["status"] != "matched":
            _blocked(
                "runtime_configuration_" + result["status"],
                status=result["status"],
                evidence=result,
                instance_id=instance["id"],
            )
        evidence.append({"generation": generation, **result})
    return evidence


def observe_current_runtime(
    client: Any,
    *,
    identity: Mapping[str, Any],
    revision: Mapping[str, Any],
    deadline: float | None = None,
) -> dict[str, Any]:
    """Read current activation evidence without inventing a plan or an apply receipt."""

    if compare_configuration_revisions(revision, revision)["status"] != "matched":
        _blocked("runtime_starting_configuration_unknown", status="unknown")
    unsupported = runtime_support(revision["configuration"], {})
    if unsupported:
        _blocked(
            "runtime_verification_unsupported", status="unknown", fields=unsupported
        )
    adapter = adapt_client(client)
    spec = {"identity": identity, "configuration_revision": revision}
    model, instances = _observe_bounded(
        runtime_budget(deadline),
        lambda: observe_target(adapter, spec),
        timeout_reason="runtime_observation_timeout",
    )
    replicas = model.get("replicas")
    if (
        type(replicas) is not int
        or replicas <= 0
        or not healthy_instances(instances, replicas)
    ):
        _blocked("runtime_generation_unverified", status="unknown")
    generations = sorted(
        [instance_generation(i) for i in instances], key=lambda i: i["id"]
    )
    evidence = read_runtime_evidence(
        adapter, revision["configuration"], instances, deadline=deadline
    )
    _, final_instances = _observe_bounded(
        runtime_budget(deadline),
        lambda: observe_target(adapter, spec),
        timeout_reason="runtime_observation_timeout",
    )
    if not healthy_instances(final_instances, replicas) or generations != sorted(
        [instance_generation(i) for i in final_instances], key=lambda i: i["id"]
    ):
        _blocked("runtime_generation_changed", status="unknown")
    return {
        "status": "matched",
        "instances": evidence,
        "binding": runtime_binding(identity, revision),
        "scope": runtime_verification_scope(revision["configuration"].get("backend")),
        "instance_replacement": "not_required",
        "unverified_runtime_fields": unverified_runtime_fields(
            revision["configuration"]
        ),
    }
