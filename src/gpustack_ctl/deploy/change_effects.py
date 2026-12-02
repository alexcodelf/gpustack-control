"""Pure activation policy shared by plan presentation and runtime verification.

Inputs are configuration projections, not caller-authored restart flags. An effect
classification selects evidence; it never proves activation or authorizes a write.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..models.configuration_policy import metadata_replayable
from ..resources.backends import runtime_verification_scope

_PROVENANCE_KEYS = frozenset(
    {
        "gpustack_control_deployment_name",
        "gpustack_control_route_name",
        "gpustack_control_plan_id",
        "gpustack_control_plan_hash",
        "gpustack_control_selection",
    }
)
_ENGINE_FIELDS = frozenset(
    {
        "backend",
        "backend_version",
        "backend_parameters",
        "env",
        "speculative_config",
        "meta",
        "placement_strategy",
        "distributed_inference_across_workers",
        "worker_selector",
        "gpu_selector",
        "gpu_type_selector",
    }
)
_MISSING = object()


def assess_change_effect(before: Any, after: Any) -> dict[str, Any]:
    """Return a conservative requirement, leaving unknown effects unverified."""
    category = "unknown"
    changed: set[str] = set()
    if isinstance(before, Mapping) and isinstance(after, Mapping):
        keys = set(before) | set(after)
        if all(isinstance(key, str) for key in keys):
            changed = {
                key
                for key in keys
                if before.get(key, _MISSING) != after.get(key, _MISSING)
            }
            if not changed:
                category = "no_op"
            elif changed == {"meta"} and _provenance_only(
                before.get("meta"), after.get("meta")
            ):
                category = "provenance_only"
            elif changed == {"replicas"}:
                category = "replica_reconciliation"
            elif changed <= _ENGINE_FIELDS | {"replicas"}:
                category = "engine_activation"
    replacement = category not in {"no_op", "provenance_only"}
    return {
        "version": 1,
        "category": category,
        "changed_fields": sorted(changed),
        "instance_replacement_required": replacement,
        "runtime_evidence_required": True,
        "verification_scope": runtime_verification_scope(after.get("backend"))
        if isinstance(after, Mapping) and isinstance(after.get("backend"), str)
        else None,
    }


def _provenance_only(before: Any, after: Any) -> bool:
    if not metadata_replayable(before) or not metadata_replayable(after):
        return False
    before, after = before or {}, after or {}
    changed = {
        key
        for key in set(before) | set(after)
        if before.get(key, _MISSING) != after.get(key, _MISSING)
    }
    return bool(changed) and changed <= _PROVENANCE_KEYS
