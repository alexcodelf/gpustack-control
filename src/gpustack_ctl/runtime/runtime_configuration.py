"""Deployment-bound runtime evidence; native startup details belong to adapters."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from ..core.errors import CLIError, UserActionRequiredError
from ..models.configuration_identity import compare_configuration_revisions
from ..resources.backends import canonicalize_backend_name, runtime_verification_scope
from . import vllm_runtime

_GENERATION_FIELDS = (
    "id",
    "model_id",
    "created_at",
    "worker_id",
    "restart_count",
    "last_restart_time",
    "pid",
)


def instance_generation(instance: Mapping[str, Any]) -> dict[str, Any]:
    """Reject incomplete generation identity instead of manufacturing defaults."""
    value = (
        {key: instance.get(key) for key in _GENERATION_FIELDS}
        if isinstance(instance, Mapping)
        else {}
    )
    try:
        if any(
            type(value[k]) is not int or value[k] <= 0
            for k in ("id", "model_id", "worker_id")
        ):
            raise ValueError
        if type(value["restart_count"]) is not int or value["restart_count"] < 0:
            raise ValueError
        if (
            datetime.fromisoformat(value["created_at"].replace("Z", "+00:00")).tzinfo
            is None
        ):
            raise ValueError
    except (ValueError, TypeError, AttributeError, KeyError):
        raise UserActionRequiredError(
            "Instance generation is incomplete.",
            details={"reason": "instance_generation_unknown"},
        ) from None
    return value


def runtime_support(
    configuration: Mapping[str, Any], changes: Mapping[str, Any]
) -> list[str]:
    if canonicalize_backend_name(configuration.get("backend")) != "vllm":
        return ["backend"]
    return vllm_runtime.unsupported_configuration(configuration, changes)


def unverified_runtime_fields(configuration: Mapping[str, Any]) -> list[str]:
    """List environment and backend settings outside the startup checks."""
    fields = ["env." + name for name in sorted(configuration.get("env") or {})]
    if canonicalize_backend_name(configuration.get("backend")) == "vllm":
        fields.extend(
            "backend_parameters." + option
            for option in vllm_runtime.unobservable_options(configuration)
        )
    return fields


def parse_runtime_startup(
    configuration: Mapping[str, Any], log_text: str
) -> dict[str, Any]:
    if canonicalize_backend_name(configuration.get("backend")) != "vllm":
        return {
            "status": "unknown",
            "scope": None,
            "source": "current_instance_startup_logs",
            "checks": [],
            "unknown_fields": ["backend"],
            "reason": "runtime_verification_unsupported",
        }
    return vllm_runtime.parse_startup(configuration, log_text)


def runtime_binding(
    identity: Mapping[str, Any], revision: Mapping[str, Any]
) -> dict[str, Any]:
    """Bind a runtime observation to its exact reviewed deployment and configuration."""
    return {
        "version": 1,
        "identity": dict(identity),
        "configuration_revision_hash": revision["hash"],
    }


def same_runtime_observation(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> bool:
    """Compare proven state, not acquisition timestamps or rolling log windows.

    Both inputs are fresh verified observations. Generation, binding, config,
    field checks and backend identity must all remain identical.
    """

    if not isinstance(before, Mapping) or not isinstance(after, Mapping):
        return False
    if any(
        not isinstance(value.get("instances"), list)
        or any(not isinstance(item, Mapping) for item in value["instances"])
        for value in (before, after)
    ):
        return False

    def stable(value: Mapping[str, Any]) -> dict[str, Any]:
        return {
            **value,
            "instances": [
                {
                    key: item
                    for key, item in instance.items()
                    if key != "log_observation"
                }
                for instance in value.get("instances", [])
            ],
        }

    return stable(before) == stable(after)


def runtime_evidence_matches(
    evidence: Any, *, identity: Mapping[str, Any], revision: Mapping[str, Any]
) -> bool:
    """Validate saved evidence coverage and association, not authenticity or freshness."""
    try:
        if compare_configuration_revisions(revision, revision)["status"] != "matched":
            return False
        configuration = revision["configuration"]
        if runtime_support(configuration, {}):
            return False
        if (
            not isinstance(evidence, Mapping)
            or evidence.get("status") != "matched"
            or evidence.get("scope")
            != runtime_verification_scope(configuration.get("backend"))
            or evidence.get("binding") != runtime_binding(identity, revision)
        ):
            return False
        expected_sources = vllm_runtime.expected_sources(configuration)
        instances = evidence["instances"]
        replicas = configuration["replicas"]
        if (
            type(replicas) is not int
            or replicas <= 0
            or not isinstance(instances, list)
            or len(instances) != replicas
            or not expected_sources
        ):
            return False
        seen = set()
        for instance in instances:
            generation = instance_generation(instance["generation"])
            if (
                generation["model_id"] != identity["model_id"]
                or generation["id"] in seen
            ):
                return False
            seen.add(generation["id"])
            if (
                instance.get("status") != "matched"
                or instance.get("source") != "current_instance_startup_logs"
                or instance.get("scope") != evidence["scope"]
                or instance.get("unknown_fields") != []
                or instance.get("configuration_hash") != revision["hash"]
            ):
                return False
            checks = instance["checks"]
            if not isinstance(checks, list) or len(checks) != len(expected_sources):
                return False
            observed_sources = {}
            for check in checks:
                field = check["field"]
                if field in observed_sources or check.get("status") != "matched":
                    return False
                if field == "disable-cascade-attn" and (
                    check.get("effect") != "reset_by_backend"
                    or check.get("effective_value") is not False
                ):
                    return False
                observed_sources[field] = check.get("source")
            if observed_sources != expected_sources:
                return False
        return True
    except (KeyError, TypeError, ValueError, AttributeError, CLIError):
        return False
