"""Observe persisted model inputs after creation, independently of readiness."""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import APIError, CLIError
from ..core.read_deadline import ReadDeadlineExpired, read_timeout

# These objects have Server schema defaults. Extra returned properties do not
# change an explicitly supplied member. Free-form maps are compared exactly.
_DEFAULTED_OBJECTS = frozenset(
    {
        "gpu_selector",
        "gpu_type_selector",
        "extended_kv_cache",
        "speculative_config",
        "scaling_schedule",
        "disaggregation",
        "gather",
    }
)


def _normalize_gpu_type_selector(
    selector: dict[str, Any], *, include_default_profile: bool = False
) -> dict[str, Any]:
    """Mirror Server GPUTypeSelector.normalize_slice_percentages."""
    normalized = deepcopy(selector)
    if normalized.get("accelerator_partitioned_profile"):
        return normalized
    if include_default_profile:
        normalized.setdefault("accelerator_partitioned_profile", None)
    memory = normalized.get("accelerator_sliced_memory_percentage")
    cores = normalized.get("accelerator_sliced_cores_percentage")
    memory_sliced = type(memory) is int and memory > 0
    cores_sliced = type(cores) is int and cores > 0
    if not memory_sliced and not cores_sliced:
        if memory in (None, 0) and cores in (None, 0):
            normalized["accelerator_sliced_memory_percentage"] = 0
            normalized["accelerator_sliced_cores_percentage"] = 0
        return normalized
    if memory_sliced and cores is None:
        normalized["accelerator_sliced_cores_percentage"] = 100
    return normalized


def _normalize_scaling_schedule(schedule: dict[str, Any]) -> dict[str, Any]:
    """Mirror Server _preserve_scaling_schedule_pause for disabled schedules."""
    normalized = deepcopy(schedule)
    if not normalized.get("enabled", False) and "paused" in normalized:
        normalized["paused"] = False
    return normalized


def _normalize_extended_kv_cache(
    ext: dict[str, Any], *, populate_cleared_knobs: bool = False
) -> dict[str, Any]:
    """Mirror Server _drop_local_only_cache_knobs for enabled shared caches."""
    normalized = deepcopy(ext)
    if normalized.get("enabled") is True and normalized.get("mode") == "shared":
        if populate_cleared_knobs or "ram_size" in normalized:
            normalized["ram_size"] = None
        if populate_cleared_knobs or "ram_ratio" in normalized:
            normalized["ram_ratio"] = None
    return normalized


def _allowed_scheduled_replicas(schedule: Any) -> set[int] | None:
    """Return replica counts the Server may compute for an enabled schedule."""
    if not isinstance(schedule, dict) or schedule.get("enabled") is not True:
        return None
    if schedule.get("paused") is True:
        return {0}
    allowed: set[int] = set()
    baseline = schedule.get("baseline_replicas")
    if type(baseline) is int and baseline >= 0:
        allowed.add(baseline)
    rules = schedule.get("rules")
    if isinstance(rules, list):
        for rule in rules:
            if isinstance(rule, dict):
                replicas = rule.get("replicas")
                if type(replicas) is int and replicas >= 0:
                    allowed.add(replicas)
    return allowed or None


def expected_model_configuration(
    create_payload: dict[str, Any],
    *,
    model_id: int | None = None,
    owner_principal_id: int | None = None,
) -> dict[str, Any]:
    """Project request fields into their ModelPublic representation."""
    expected = deepcopy(create_payload)
    expected.pop(
        "enable_model_route", None
    )  # creation switch, not a stored model field
    if model_id is not None:
        expected["id"] = model_id
    if owner_principal_id is not None:
        expected["owner_principal_id"] = owner_principal_id
    # ModelPublic strips the model-name prefix from LoRA names (Server v2.2.3).
    prefix = f"{expected.get('name')}:"
    for entry in expected.get("lora_list") or []:
        if isinstance(entry, dict) and isinstance(entry.get("lora_name"), str):
            entry["lora_name"] = entry["lora_name"].strip().removeprefix(prefix)
    if expected.get("access_policy") == "allowed_users":
        expected["access_policy"] = "allowed_principals"
    if isinstance(expected.get("gpu_type_selector"), dict):
        expected["gpu_type_selector"] = _normalize_gpu_type_selector(
            expected["gpu_type_selector"]
        )
    if isinstance(expected.get("scaling_schedule"), dict):
        schedule = _normalize_scaling_schedule(expected["scaling_schedule"])
        expected["scaling_schedule"] = schedule
        if (
            schedule.get("enabled") is True
            and schedule.get("paused") is True
            and "replicas" in expected
        ):
            expected["replicas"] = 0
    if isinstance(expected.get("extended_kv_cache"), dict):
        expected["extended_kv_cache"] = _normalize_extended_kv_cache(
            expected["extended_kv_cache"]
        )
    for role in expected.get("roles") or []:
        if not isinstance(role, dict):
            continue
        if isinstance(role.get("gpu_type_selector"), dict):
            role["gpu_type_selector"] = _normalize_gpu_type_selector(
                role["gpu_type_selector"]
            )
        if isinstance(role.get("extended_kv_cache"), dict):
            role["extended_kv_cache"] = _normalize_extended_kv_cache(
                role["extended_kv_cache"]
            )
    return expected


def verify_created_model(
    client: Any,
    *,
    model_id: int,
    create_payload: dict[str, Any],
    owner_principal_id: int | None = None,
) -> dict[str, Any]:
    """Read the created ID once; report known writes even if verification fails."""
    expected = expected_model_configuration(
        create_payload, model_id=model_id, owner_principal_id=owner_principal_id
    )
    scheduled_replicas = _allowed_scheduled_replicas(expected.get("scaling_schedule"))
    verification = {
        "configuration": "unknown",
        "runtime": "not_checked",
        "checked_fields": sorted(expected),
        "mismatched_fields": [],
        "missing_fields": [],
        "source": "model_detail",
        "observed_at": None,
    }
    report = {
        "model": {"id": model_id, "name": create_payload.get("name")},
        "phase": "configuration_verification",
        "request_outcome": "succeeded",
        "verification": verification,
        "next_actions": [
            "Observe the created model in the original Server and organization context; do not replay creation."
        ],
    }
    try:
        with read_timeout(10.0):
            observed = adapt_client(client).get_item_json(
                "models", model_id, resource_name="model"
            )
        verification["observed_at"] = datetime.now(UTC).isoformat()
        for field, value in expected.items():
            if field not in observed:
                verification["missing_fields"].append(field)
            elif field == "replicas" and scheduled_replicas is not None:
                if (
                    type(observed[field]) is not int
                    or observed[field] not in scheduled_replicas
                ):
                    verification["mismatched_fields"].append(field)
            elif not model_field_matches(field, value, observed[field]):
                verification["mismatched_fields"].append(field)
        if verification["mismatched_fields"]:
            verification["configuration"] = "mismatched"
        elif not verification["missing_fields"]:
            verification["configuration"] = "matched"
            return verification
        cause_details = {"reason": "created_fields_not_verified"}
    except (Exception, KeyboardInterrupt, ReadDeadlineExpired) as cause:
        cause_details = {
            "reason": "created_model_readback_failed",
            "cause_code": cause.code
            if isinstance(cause, CLIError)
            else type(cause).__name__,
        }
        if isinstance(cause, CLIError) and cause.details.get("status_code") is not None:
            cause_details["status_code"] = cause.details["status_code"]
    error = APIError(
        "Model creation was accepted, but its persisted configuration could not be verified. The model was retained.",
        code="deployment_configuration_unverified",
        details=cause_details,
    )
    error.data = report
    raise error from None


def model_field_matches(field: str, expected: Any, observed: Any) -> bool:
    """Compare supplied fields, allowing declared object defaults in readback."""
    if field == "access_policy":
        if expected == "allowed_users":
            expected = "allowed_principals"
        if observed == "allowed_users":
            observed = "allowed_principals"
    if (
        field == "gpu_type_selector"
        and isinstance(expected, dict)
        and isinstance(observed, dict)
    ):
        expected = _normalize_gpu_type_selector(expected, include_default_profile=True)
        if not expected.get("accelerator_partitioned_profile"):
            observed = dict(observed)
            observed.setdefault("accelerator_partitioned_profile", None)
    if (
        field == "scaling_schedule"
        and isinstance(expected, dict)
        and isinstance(observed, dict)
    ):
        expected = _normalize_scaling_schedule(expected)
        if (
            not expected.get("enabled", False)
            and "paused" not in expected
            and "paused" in observed
        ):
            expected["paused"] = False
    if (
        field == "extended_kv_cache"
        and isinstance(expected, dict)
        and isinstance(observed, dict)
    ):
        expected = _normalize_extended_kv_cache(expected, populate_cleared_knobs=True)
        if expected.get("enabled") is True and expected.get("mode") == "shared":
            observed = dict(observed)
            observed.setdefault("ram_size", None)
            observed.setdefault("ram_ratio", None)
    if field == "roles" and isinstance(expected, list) and isinstance(observed, list):
        return len(expected) == len(observed) and all(
            isinstance(before, dict)
            and isinstance(after, dict)
            and all(
                key in after and model_field_matches(key, value, after[key])
                for key, value in before.items()
            )
            for before, after in zip(expected, observed, strict=True)
        )
    if (
        field == "lora_list"
        and isinstance(expected, list)
        and isinstance(observed, list)
    ):
        return len(expected) == len(observed) and all(
            _matches(before, after, allow_defaults=True)
            for before, after in zip(expected, observed, strict=True)
        )
    return _matches(expected, observed, allow_defaults=field in _DEFAULTED_OBJECTS)


def _matches(expected: Any, observed: Any, *, allow_defaults: bool = False) -> bool:
    if isinstance(expected, dict):
        if not isinstance(observed, dict):
            return False
        if not allow_defaults and set(expected) != set(observed):
            return False
        return all(
            key in observed
            and _matches(value, observed[key], allow_defaults=allow_defaults)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(observed, list)
            and len(expected) == len(observed)
            and all(
                _matches(before, after, allow_defaults=allow_defaults)
                for before, after in zip(expected, observed, strict=True)
            )
        )
    # JSON numeric normalization is harmless; bool is never an integer fact.
    if type(expected) in (int, float):
        return type(observed) in (int, float) and expected == observed
    return type(expected) is type(observed) and expected == observed
