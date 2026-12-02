"""Shared contract for reviewed model-change and restore plans."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from ..core.errors import PlanExpiredError, PlanInvalidError, ValidationError
from ..core.urls import derive_public_server_base
from ..models.configuration_identity import SNAPSHOT_CONFIGURATION_FIELDS
from ..models.configuration_policy import environment_issue, metadata_replayable
from ..models.model_update_payload import ModelUpdateRequest
from .change_effects import assess_change_effect
from .deployment_identity import same_org_scope
from .planner.contracts import compute_plan_hash, parse_plan_timestamp

CHANGE_PLAN_KIND = "model_change"
RESTORE_PLAN_KIND = "restore"
CHANGE_PLAN_VERSION = 1

# These fields are safe tuning controls. Source, image, cluster, route access,
# and runner/environment fields stay outside the reviewed change surface.
ALLOWED_CHANGE_FIELDS = frozenset(
    {
        "backend",
        "backend_version",
        "replicas",
        "placement_strategy",
        "distributed_inference_across_workers",
        "worker_selector",
        "gpu_selector",
        "gpu_type_selector",
        "backend_parameters",
        "meta",
        "speculative_config",
        "scaling_schedule",
    }
)


def validate_change_plan(
    plan: Mapping[str, Any],
    *,
    expected_url: str | None = None,
    expected_organization_id: str | None = None,
    allow_expired: bool = False,
) -> dict[str, Any]:
    """Validate structure, hash, expiry, and execution environment."""

    if not isinstance(plan, Mapping) or plan.get("plan_kind") not in {
        CHANGE_PLAN_KIND,
        RESTORE_PLAN_KIND,
    }:
        raise PlanInvalidError("Provided plan is not an existing-model change plan.")
    if (
        plan.get("plan_version") != 3
        or plan.get("change_plan_version") != CHANGE_PLAN_VERSION
    ):
        raise PlanInvalidError("Existing-model change plan version is unsupported.")
    expected_hash = compute_plan_hash(plan)
    if (
        plan.get("plan_hash") != expected_hash
        or plan.get("plan_id") != f"plan-{expected_hash[:12]}"
    ):
        raise PlanExpiredError(
            "Existing-model change plan content does not match its hash; the file may have been edited. Regenerate and review the plan.",
            details={"reason": "plan_hash_mismatch", "kind": "integrity_failure"},
        )
    expires_at = parse_plan_timestamp(plan.get("expires_at"), field="expires_at")
    if expires_at <= datetime.now(UTC) and not allow_expired:
        raise PlanExpiredError(
            "Existing-model change plan has expired.",
            details={"reason": "plan_expired"},
        )
    environment = (
        plan.get("environment") if isinstance(plan.get("environment"), Mapping) else {}
    )
    if (
        expected_url
        and environment.get("url")
        and derive_public_server_base(str(environment["url"]))
        != derive_public_server_base(expected_url)
    ):
        raise PlanInvalidError(
            "Change plan targets a different GPUStack URL.",
            details={"reason": "environment_mismatch"},
        )
    planned_org = environment.get("organization_id")
    if (
        expected_organization_id
        and planned_org
        and not same_org_scope(planned_org, expected_organization_id)
    ):
        raise PlanInvalidError(
            "Change plan targets a different organization.",
            details={"reason": "organization_mismatch"},
        )
    if not isinstance(plan.get("changes"), Mapping) or not isinstance(
        plan.get("target_identity"), Mapping
    ):
        raise PlanInvalidError("Existing-model change plan is incomplete.")
    try:
        validate_model_changes(
            plan["changes"],
            restoring=plan.get("plan_kind") == RESTORE_PLAN_KIND,
        )
        if plan.get("status") != ("ready" if plan["changes"] else "no_changes"):
            raise ValidationError("Change plan status does not match its changes.")
    except ValidationError as exc:
        raise PlanInvalidError(
            "Existing-model change plan contains unsupported fields.",
            details={"reason": "change_field_not_allowed", **exc.details},
        ) from exc
    identity = plan["target_identity"]
    required_identity = {"model_id", "route_id", "cluster_id", "target_ids"}
    if not required_identity <= set(identity):
        raise PlanInvalidError(
            "Existing-model change plan target identity is incomplete.",
            details={"reason": "target_identity_incomplete"},
        )
    if not isinstance(identity["target_ids"], list) or any(
        type(target_id) is not int for target_id in identity["target_ids"]
    ):
        raise PlanInvalidError(
            "Existing-model change plan target identity is invalid.",
            details={"reason": "target_identity_invalid"},
        )
    target_bindings = identity.get("target_bindings")
    if target_bindings is not None and (
        not isinstance(target_bindings, list)
        or any(
            not isinstance(binding, Mapping) or type(binding.get("id")) is not int
            for binding in target_bindings
        )
    ):
        raise PlanInvalidError(
            "Existing-model change plan target bindings are invalid.",
            details={"reason": "target_identity_invalid"},
        )
    effect = assess_change_effect(
        plan.get("configuration_before"), plan.get("configuration_after")
    )
    if "change_effect" in plan and plan["change_effect"] != effect:
        raise PlanInvalidError(
            "Plan change-effect policy does not match its configurations.",
            details={"reason": "change_effect_mismatch"},
        )
    return dict(plan)


def validate_model_changes(
    changes: Mapping[str, Any],
    *,
    restoring: bool = False,
) -> dict[str, Any]:
    if restoring and isinstance(changes, Mapping) and not changes:
        return {}
    if not isinstance(changes, Mapping) or not changes:
        raise ValidationError("A change plan requires at least one proposed field.")
    allowed = SNAPSHOT_CONFIGURATION_FIELDS if restoring else ALLOWED_CHANGE_FIELDS
    fields = sorted(set(changes) - allowed)
    if fields:
        raise ValidationError(
            "The proposed change contains fields outside this plan's supported scope.",
            details={"reason": "change_field_not_allowed", "fields": fields},
        )
    if "meta" in changes and not metadata_replayable(changes["meta"]):
        raise ValidationError(
            "Metadata contains fields or values outside the reviewed recovery policy.",
            details={"reason": "metadata_not_replayable", "fields": ["meta"]},
        )
    if "env" in changes and environment_issue(changes["env"]) is not None:
        raise ValidationError(
            "Environment is outside the reviewed recovery policy.",
            details={"reason": "environment_not_replayable", "fields": ["env"]},
        )
    return ModelUpdateRequest(dict(changes)).all_values()
