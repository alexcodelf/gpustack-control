"""Reviewed plans for changing and restoring an existing model deployment."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import (
    CLIError,
    PlanExpiredError,
    PlanInvalidError,
    UserActionRequiredError,
    ValidationError,
)
from ..core.file_input import write_private_file_atomic
from ..core.read_deadline import validate_read_deadline_runtime
from ..core.urls import derive_public_server_base
from ..core.value_utils import jsonable
from ..models.configuration_identity import (
    SNAPSHOT_CONFIGURATION_FIELDS,
    compare_configuration_revisions,
    configuration_revision,
)
from ..models.configuration_schema import read_configuration_schema
from ..models.configuration_snapshot import load_snapshot, restoration_assessment
from ..models.model_observation import (
    ModelSelector,
    required_int,
    resolve_model_selector,
)
from ..models.model_update_payload import (
    MODEL_UPDATE_SCHEMA,
    ModelUpdateRequest,
    prepare_model_update,
    read_verified_model_update,
    submit_model_update,
    validate_model_update_capabilities,
)
from ..resources.write_workflow import write_error
from ..runtime.runtime_configuration import runtime_support, same_runtime_observation
from .change_effects import assess_change_effect
from .change_plan import (
    ALLOWED_CHANGE_FIELDS,
    CHANGE_PLAN_KIND,
    CHANGE_PLAN_VERSION,
    RESTORE_PLAN_KIND,
    validate_change_plan,
    validate_model_changes,
)
from .deployment_identity import (
    identity_mismatches,
    identity_org_scope,
    observe_change_impact,
    observe_deployment_identity,
    require_route_attribution,
    same_org_scope,
)
from .planner.contracts import compute_plan_hash, parse_plan_timestamp

PLAN_TTL_SECONDS = 900


def build_model_change_plan(
    client: Any,
    *,
    selector: ModelSelector,
    changes: Mapping[str, Any],
    server_url: str,
    organization_id: str | None,
    ttl_seconds: int = PLAN_TTL_SECONDS,
    source_snapshot_id: str | None = None,
    plan_kind: str = CHANGE_PLAN_KIND,
    route_id: int | None = None,
    baseline_snapshot: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Create a read-only, hash-covered plan bound to current model state."""

    if plan_kind not in {CHANGE_PLAN_KIND, RESTORE_PLAN_KIND}:
        raise ValidationError("Unsupported model change plan kind.")
    if type(ttl_seconds) is not int or not 1 <= ttl_seconds <= 3600:
        raise ValidationError(
            "Change plan TTL must be an integer between 1 and 3600 seconds."
        )
    if route_id is not None and (type(route_id) is not int or route_id <= 0):
        raise ValidationError("Route id must be a positive integer.")
    normalized_changes = validate_model_changes(
        changes,
        restoring=plan_kind == RESTORE_PLAN_KIND,
    )
    model, warnings = resolve_model_selector(
        client, selector, require_verified_route=True
    )
    model_id = required_int(model, "id", "model")
    adapter = adapt_client(client)
    model, identity = observe_deployment_identity(
        adapter,
        model_id=model_id,
        server_url=server_url,
        organization_id=organization_id,
        require_unique_target=True,
        route_id=route_id,
    )
    schema = read_configuration_schema(adapter)
    require_route_attribution(
        adapter, identity, reason="change_route_attribution_unknown"
    )
    before_revision = configuration_revision(model, schema=schema)
    _require_comparable_configuration(
        before_revision,
        normalized_changes,
        require_complete=plan_kind == RESTORE_PLAN_KIND,
    )
    prepared = (
        prepare_model_update(model, ModelUpdateRequest(normalized_changes))
        if normalized_changes
        else None
    )
    after_model = dict(model)
    after_model.update(normalized_changes)
    after_revision = configuration_revision(after_model, schema=schema)
    _require_comparable_configuration(
        after_revision,
        normalized_changes,
        require_complete=plan_kind == RESTORE_PLAN_KIND,
    )
    effect = assess_change_effect(
        before_revision["configuration"], after_revision["configuration"]
    )
    unsupported_runtime = runtime_support(
        after_revision["configuration"], normalized_changes
    )
    impact = observe_change_impact(adapter, model_id)
    baseline = None
    runtime_before = None
    if baseline_snapshot is not None:
        if plan_kind != CHANGE_PLAN_KIND:
            raise ValidationError(
                "A candidate baseline belongs to a model change plan."
            )
        baseline, runtime_before = _candidate_preflight(
            client,
            baseline_snapshot,
            identity,
            before_revision,
            after_revision,
            normalized_changes,
        )
    now = datetime.now(UTC)
    plan: dict[str, Any] = {
        "plan_version": 3,
        "change_plan_version": CHANGE_PLAN_VERSION,
        "plan_kind": plan_kind,
        "plan_id": "",
        "plan_hash": "",
        "created_at": now.isoformat(),
        "expires_at": (now + timedelta(seconds=ttl_seconds)).isoformat(),
        "status": "ready" if normalized_changes else "no_changes",
        "environment": {
            "url": derive_public_server_base(server_url),
            "organization_id": str(organization_id)
            if organization_id is not None
            else None,
        },
        "target_identity": identity,
        "configuration_revision": before_revision,
        "configuration_before": before_revision["configuration"],
        "configuration_after": after_revision["configuration"],
        "configuration_after_revision": after_revision,
        "changes": normalized_changes,
        "allowed_fields": sorted(
            SNAPSHOT_CONFIGURATION_FIELDS
            if plan_kind == RESTORE_PLAN_KIND
            else ALLOWED_CHANGE_FIELDS
        ),
        "preserved_fields": sorted(
            field for field in MODEL_UPDATE_SCHEMA if field not in normalized_changes
        ),
        "restart_required": effect["instance_replacement_required"],
        "change_effect": effect,
        "follow_up": {
            "route_attribution": "single_model_observed",
            "instance_replacement": "requires_rollout"
            if effect["instance_replacement_required"]
            else "not_required",
            "runtime_verification": {
                "status": "unsupported"
                if unsupported_runtime
                else "requires_observation",
                "unsupported_fields": unsupported_runtime,
                "scope": effect["verification_scope"],
            },
            "recovery": "requires_baseline_and_fresh_plan",
        },
        "write_scope": "existing_model_only",
        "change_impact": impact,
        "baseline": baseline,
        "source_snapshot_id": source_snapshot_id,
        "expected_update_payload": jsonable(prepared.payload) if prepared else {},
    }
    plan["follow_up"]["candidate_verification"] = (
        "preflight_observed" if baseline is not None else "not_requested"
    )
    if runtime_before is not None:
        plan["follow_up"]["runtime_before"] = runtime_before
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
    return plan, warnings


def _candidate_preflight(client, snapshot_path, identity, before, after, changes):
    """Validate recovery input and observe current runtime without inference or writes."""
    from ..runtime.runtime_observation import observe_current_runtime

    snapshot = load_snapshot(snapshot_path)
    if not snapshot.get("restoration_complete") or identity_mismatches(
        snapshot["identity"], identity
    ):
        raise UserActionRequiredError(
            "Candidate baseline is incomplete or belongs to another deployment.",
            details={"reason": "candidate_baseline_invalid"},
        )
    _require_comparable_configuration(before, changes, require_complete=True)
    _require_comparable_configuration(after, changes, require_complete=True)
    if (
        compare_configuration_revisions(
            snapshot["configuration_revision"],
            before,
            allow_runtime_meta_sync=True,
        )["status"]
        != "matched"
    ):
        raise UserActionRequiredError(
            "Restore and verify the baseline before planning another candidate.",
            details={"reason": "candidate_baseline_mismatch"},
        )
    unsupported = {
        "candidate": runtime_support(after["configuration"], changes),
        "baseline": runtime_support(snapshot["configuration"], {}),
    }
    if any(unsupported.values()):
        raise UserActionRequiredError(
            "Candidate activation or baseline runtime verification is unsupported.",
            details={
                "reason": "candidate_runtime_unsupported",
                "unsupported_fields": unsupported,
            },
        )
    if any(
        type(c.get("replicas")) is not int or not 1 <= c["replicas"] <= 32
        for c in (
            before["configuration"],
            after["configuration"],
            snapshot["configuration"],
        )
    ):
        raise UserActionRequiredError(
            "Candidate and recovery require a positive fixed replica set of at most 32 instances.",
            details={"reason": "candidate_replica_set_unsupported"},
        )
    runtime = observe_current_runtime(
        client, identity=identity, revision=before, deadline=time.monotonic() + 10
    )
    return {
        "snapshot_file": str(Path(snapshot_path).expanduser().absolute()),
        "snapshot_id": snapshot["snapshot_id"],
        "snapshot_hash": snapshot["snapshot_hash"],
    }, runtime


def build_restore_plan(
    client: Any,
    *,
    snapshot_path: str,
    server_url: str,
    organization_id: str | None,
    ttl_seconds: int = PLAN_TTL_SECONDS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare a snapshot with current state and create a fresh restore plan."""

    snapshot = load_snapshot(snapshot_path)
    if not snapshot.get("restoration_complete"):
        raise UserActionRequiredError(
            "Snapshot is incomplete and cannot produce a restoration plan.",
            details={
                "reason": "snapshot_missing_dependencies",
                "missing_fields": snapshot.get("missing_configuration_fields", []),
                "restoration": restoration_assessment(snapshot),
            },
        )
    identity = snapshot["identity"]
    if derive_public_server_base(identity["server_url"]) != derive_public_server_base(
        server_url
    ):
        raise PlanInvalidError(
            "Snapshot belongs to a different GPUStack server.",
            details={"reason": "snapshot_server_mismatch"},
        )
    snapshot_org = identity_org_scope(identity)
    if (
        organization_id is not None
        and snapshot_org is not None
        and not same_org_scope(snapshot_org, organization_id)
    ):
        raise PlanInvalidError(
            "Snapshot belongs to a different organization.",
            details={"reason": "snapshot_organization_mismatch"},
        )
    effective_requested_org = (
        organization_id
        if organization_id is not None
        else identity.get("requested_organization_id")
    )
    allow_requested_org_promotion = (
        identity.get("requested_organization_id") is None
        and snapshot_org is not None
        and organization_id is not None
    )
    model_id = identity.get("model_id")
    if type(model_id) is not int:
        raise PlanInvalidError("Snapshot does not contain a model identity.")
    adapter = adapt_client(client)
    try:
        current, current_identity = observe_deployment_identity(
            adapter,
            model_id=model_id,
            server_url=server_url,
            organization_id=effective_requested_org,
            route_id=identity.get("route_id"),
            require_unique_target=False,
        )
    except UserActionRequiredError:
        raise
    except Exception as exc:
        raise UserActionRequiredError(
            "The snapshot model is no longer available; restoration is blocked.",
            details={"reason": "restore_target_missing", "model_id": model_id},
        ) from exc
    mismatches = identity_mismatches(
        identity,
        current_identity,
        allow_requested_org_promotion=allow_requested_org_promotion,
    )
    if mismatches:
        first_field = next(iter(mismatches))
        raise UserActionRequiredError(
            "The current deployment identity differs from the snapshot.",
            details={
                "reason": "restore_identity_mismatch",
                "field": first_field,
                "mismatches": mismatches,
            },
        )
    schema = (
        read_configuration_schema(adapter, force=True)
        if snapshot.get("configuration_revision", {}).get("schema_evidence")
        else None
    )
    if snapshot.get("configuration_revision", {}).get("schema_evidence") != schema:
        raise UserActionRequiredError(
            "Server model capabilities changed; create a fresh snapshot before restoration.",
            details={"reason": "configuration_schema_drift"},
        )
    current_revision = configuration_revision(current, schema=schema)
    target_configuration = snapshot["configuration"]
    changes = {
        field: value
        for field, value in target_configuration.items()
        if field not in current_revision["configuration"]
        or current_revision["configuration"][field] != value
    }
    # Older snapshots represent known-empty meta outside the configuration.
    # Restore that explicit evidence to an empty object, never infer emptiness
    # from an absent field. The current metadata still passes the policy below.
    if "meta" in snapshot.get(
        "empty_external_configuration_fields", []
    ) and current.get("meta") not in (None, {}):
        changes["meta"] = {}
    plan, warnings = build_model_change_plan(
        adapter,
        selector=ModelSelector(model_id=model_id),
        changes=changes,
        server_url=server_url,
        organization_id=effective_requested_org,
        ttl_seconds=ttl_seconds,
        source_snapshot_id=snapshot["snapshot_id"],
        plan_kind=RESTORE_PLAN_KIND,
        route_id=identity["route_id"],
    )
    if plan["configuration_after"] != target_configuration or identity_mismatches(
        identity,
        plan["target_identity"],
        allow_requested_org_promotion=allow_requested_org_promotion,
    ):
        raise PlanExpiredError(
            "The deployment changed while preparing restoration; generate a new plan.",
            details={"reason": "restore_planning_drift"},
        )
    plan["restore"] = {
        "snapshot_file": snapshot_path,
        "snapshot_id": snapshot["snapshot_id"],
        "historical_benchmark_reference": snapshot.get("benchmark_result"),
        "verification_required": [
            "configuration",
            "runtime_configuration",
            "readiness",
            "smoke",
            *(
                ["instance_replacement"]
                if plan["change_effect"]["instance_replacement_required"]
                else []
            ),
        ],
    }
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
    return plan, warnings


def save_change_plan(plan: Mapping[str, Any], path: str) -> str:
    """Persist a reviewed plan privately without overwriting another plan."""

    destination = Path(path).expanduser().absolute()
    serialized = (
        json.dumps(dict(plan), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    saved = write_private_file_atomic(
        destination,
        serialized,
        label="Change plan",
        exists_reason="plan_exists",
    )
    return str(saved)


def apply_model_change_plan(
    client: Any,
    *,
    plan: Mapping[str, Any],
    confirmed: bool,
    expected_url: str | None = None,
    expected_organization_id: str | None = None,
    wait: bool = False,
    wait_timeout_seconds: float = 300.0,
    wait_interval_seconds: float = 2.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply one confirmed plan with a pre-write drift check and readback."""

    if wait:
        from .deployment_readiness import validate_wait_options

        validate_wait_options(
            wait_timeout_seconds=wait_timeout_seconds,
            wait_interval_seconds=wait_interval_seconds,
        )
        validate_read_deadline_runtime()
    checked = validate_change_plan(
        plan,
        expected_url=expected_url,
        expected_organization_id=expected_organization_id,
    )
    expires_at = parse_plan_timestamp(checked.get("expires_at"), field="expires_at")
    if not confirmed:
        raise UserActionRequiredError(
            "Applying an existing-model change requires explicit --confirm (or --yes).",
            details={"reason": "confirmation_required", "plan_id": checked["plan_id"]},
        )
    identity = checked["target_identity"]
    model_id = identity.get("model_id")
    if type(model_id) is not int:
        raise PlanInvalidError("Change plan target identity is missing model_id.")
    adapter = adapt_client(client)
    current, current_identity = observe_deployment_identity(
        adapter,
        model_id=model_id,
        server_url=expected_url or checked["environment"]["url"],
        organization_id=expected_organization_id
        or checked["environment"].get("organization_id"),
        route_id=identity.get("route_id"),
        require_unique_target=False,
    )
    planned_schema = checked.get("configuration_revision", {}).get("schema_evidence")
    schema = read_configuration_schema(adapter, force=True) if planned_schema else None
    if schema != planned_schema:
        raise PlanExpiredError(
            "Server model capabilities changed; generate a new plan.",
            details={"reason": "configuration_schema_drift"},
        )
    current_revision = configuration_revision(current, schema=schema)
    planned_revision = checked.get("configuration_revision")
    if current_revision != planned_revision:
        raise PlanExpiredError(
            "The model configuration changed after this plan was generated; replan is required.",
            details={
                "reason": "configuration_drift",
                "model_id": model_id,
                "planned_revision": planned_revision,
                "current_revision": current_revision,
            },
        )
    identity_drift = identity_mismatches(identity, current_identity)
    if identity_drift:
        first_field = next(iter(identity_drift))
        raise PlanExpiredError(
            "The model target identity changed after this plan was generated.",
            details={
                "reason": "target_identity_drift",
                "field": first_field,
                "mismatches": identity_drift,
            },
        )
    _require_comparable_configuration(
        current_revision,
        checked["changes"],
        require_complete=checked["plan_kind"] == RESTORE_PLAN_KIND,
    )
    # A valid hash is not permission to send an unreviewed runtime option.
    # Re-evaluate the resulting model under the current policy before the PUT.
    proposed_revision = configuration_revision(
        {**current, **checked["changes"]}, schema=schema
    )
    _require_comparable_configuration(
        proposed_revision,
        checked["changes"],
        require_complete=checked["plan_kind"] == RESTORE_PLAN_KIND,
    )
    if proposed_revision["configuration"] != checked.get("configuration_after"):
        raise PlanInvalidError(
            "Plan changes do not match the reviewed target configuration.",
            details={"reason": "target_configuration_mismatch"},
        )
    effect = assess_change_effect(
        current_revision["configuration"], proposed_revision["configuration"]
    )
    no_changes = checked["status"] == "no_changes"
    require_route_attribution(
        adapter, identity, reason="change_route_attribution_unknown"
    )
    impact = observe_change_impact(adapter, model_id)
    if checked.get("change_impact") != impact:
        raise PlanExpiredError(
            "Affected model routes changed or were not reviewed; generate a new plan.",
            details={"reason": "change_impact_drift", "observed_impact": impact},
        )
    baseline = checked.get("baseline")
    if baseline is not None:
        if not isinstance(baseline, Mapping) or not isinstance(
            baseline.get("snapshot_file"), str
        ):
            raise PlanInvalidError("Candidate baseline reference is invalid.")
        observed_baseline, runtime_before = _candidate_preflight(
            client,
            baseline["snapshot_file"],
            current_identity,
            current_revision,
            proposed_revision,
            checked["changes"],
        )
        if observed_baseline != baseline:
            raise PlanExpiredError(
                "The reviewed candidate baseline changed; generate a new plan.",
                details={"reason": "candidate_baseline_drift"},
            )
        if not same_runtime_observation(
            runtime_before, checked.get("follow_up", {}).get("runtime_before")
        ):
            raise PlanExpiredError(
                "The reviewed runtime changed; generate a new candidate plan.",
                details={"reason": "candidate_runtime_drift"},
            )
        if observe_change_impact(adapter, model_id) != impact:
            raise PlanExpiredError(
                "Affected routes changed during preflight; generate a new plan.",
                details={"reason": "change_impact_drift"},
            )
    if no_changes:
        after, update_payload = current, {}
    else:
        after, update_payload = _write_verified_change(
            adapter,
            current,
            checked["changes"],
            model_id,
            expires_at=expires_at,
        )
    readiness = None
    if wait:
        from .deployment_readiness import wait_for_existing_model_readiness

        try:
            readiness, readiness_warnings = wait_for_existing_model_readiness(
                client,
                initial_model=after,
                default_route_name=identity.get("route_name"),
                expected_route_id=identity["route_id"],
                timeout_seconds=wait_timeout_seconds,
                interval_seconds=wait_interval_seconds,
                progress_callback=progress_callback,
            )
        except KeyboardInterrupt as exc:
            raise UserActionRequiredError(
                "The local readiness wait was interrupted; configuration was not rolled back.",
                details={
                    "reason": "wait_interrupted",
                    "request_outcome": "succeeded",
                    "phase": "readiness",
                    "partial_success": not no_changes,
                    "write_performed": not no_changes,
                    "model_id": model_id,
                    "identity": identity,
                    "suggested_commands": [f"gpustackctl models wait --id {model_id}"],
                },
            ) from exc
        except CLIError as exc:
            if "phase" in exc.details:
                exc.details["readiness_phase"] = exc.details["phase"]
            exc.details.update(
                phase="readiness",
                request_outcome="succeeded",
                partial_success=not no_changes,
                write_performed=not no_changes,
                model_id=model_id,
            )
            exc.details.setdefault("identity", identity)
            raise
        except Exception as exc:
            raise UserActionRequiredError(
                "Configuration was observed but readiness verification did not complete.",
                details={
                    "reason": "post_write_readiness_failed",
                    "request_outcome": "succeeded",
                    "phase": "readiness",
                    "partial_success": not no_changes,
                    "write_performed": not no_changes,
                    "model_id": model_id,
                    "suggested_commands": [f"gpustackctl models wait --id {model_id}"],
                },
            ) from exc
    else:
        readiness_warnings = []
    return {
        "plan_id": checked["plan_id"],
        "plan_hash": checked["plan_hash"],
        "request_outcome": "succeeded",
        "phase": "no_changes" if no_changes else "written",
        "write_performed": not no_changes,
        "identity": identity,
        "change_impact": impact,
        "changed_fields": sorted(checked["changes"]),
        "model_before": checked["configuration_before"],
        "model_after": configuration_revision(after, schema=schema)["configuration"],
        "update_payload": update_payload,
        "restart_required": effect["instance_replacement_required"],
        "change_effect": effect,
        "verification": {
            "configuration": "unchanged" if no_changes else "matched",
            "configuration_revision": configuration_revision(after, schema=schema),
            "readiness_required": True,
            "readiness": readiness,
            "instance_replacement": {
                "status": "unknown"
                if effect["instance_replacement_required"]
                else "not_required",
                "reason": "explicit_rollout_required"
                if effect["instance_replacement_required"]
                else "verify_current_runtime",
            },
            "runtime_configuration": {
                "status": "unknown",
                "reason": "runtime_evidence_required",
            },
            "smoke_required": checked.get("plan_kind") == RESTORE_PLAN_KIND,
        },
        "next_actions": [
            {
                "action": "rollout_plan"
                if effect["instance_replacement_required"]
                else "runtime_verify",
                "command": (
                    "gpustackctl models rollout plan --plan-file PLAN --apply-result-file RECEIPT --save-to rollout.json"
                    if effect["instance_replacement_required"]
                    else "gpustackctl models runtime verify --plan-file PLAN --apply-result-file RECEIPT --api-key-file KEYFILE"
                ),
            },
            {"action": "wait", "command": f"gpustackctl models wait --id {model_id}"},
            *(
                [
                    {
                        "action": "smoke",
                        "command": f"gpustackctl models smoke --route {identity.get('route_name')}",
                    }
                ]
                if checked.get("plan_kind") == RESTORE_PLAN_KIND
                else []
            ),
        ],
    }, readiness_warnings


def _write_verified_change(
    adapter: Any,
    current: Mapping[str, Any],
    changes: Mapping[str, Any],
    model_id: int,
    *,
    expires_at: datetime | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Issue one mutation and verify every requested field, not just SDK extras."""
    request = ModelUpdateRequest(dict(changes))
    validate_model_update_capabilities(adapter, request)
    prepared = prepare_model_update(current, request)
    if expires_at is not None and expires_at <= datetime.now(UTC):
        raise PlanExpiredError(
            "Existing-model change plan has expired.",
            details={"reason": "plan_expired"},
        )
    try:
        submit_model_update(adapter, model_id=model_id, prepared=prepared)
    except (Exception, KeyboardInterrupt) as exc:
        error = write_error(exc)
        outcome = error.details["request_outcome"]
        if outcome == "failed":
            exc.details.update(
                request_outcome="failed", phase="write", model_id=model_id
            )
            raise
        if outcome == "not_sent":
            error.details.update(phase="write", model_id=model_id)
            raise error from exc
        if outcome == "succeeded":
            cause = (
                {"code": exc.code, "details": exc.details}
                if isinstance(exc, CLIError)
                else {"exception_type": type(exc).__name__}
            )
            raise UserActionRequiredError(
                "Model change was accepted, but its response could not be observed safely; do not resubmit.",
                details={
                    "reason": "post_write_observation_failed",
                    "cause": cause,
                    "request_outcome": "succeeded",
                    "phase": "post_write_observation",
                    "partial_success": True,
                    "model_id": model_id,
                    "suggested_commands": [
                        f"gpustackctl models status --id {model_id}"
                    ],
                },
            ) from exc
        observed = None
        with suppress(Exception):
            observed = adapter.get_item_json("models", model_id, resource_name="model")
        raise UserActionRequiredError(
            "Model change outcome is unknown; inspect the remote model before retrying.",
            details={
                "reason": "write_outcome_unknown",
                "request_outcome": "unknown",
                "model_id": model_id,
                "observed_revision": configuration_revision(observed)
                if observed
                else None,
                "suggested_commands": [f"gpustackctl models status --id {model_id}"],
            },
        ) from exc
    try:
        after = read_verified_model_update(
            adapter,
            model_id=model_id,
            prepared=prepared,
        )
    except (Exception, KeyboardInterrupt) as exc:
        cause = (
            {"code": exc.code, "details": exc.details}
            if isinstance(exc, CLIError)
            else {"exception_type": type(exc).__name__}
        )
        raise UserActionRequiredError(
            "Model change was written but post-write configuration could not be verified.",
            details={
                "reason": "post_write_observation_failed",
                "cause": cause,
                "request_outcome": "succeeded",
                "phase": "post_write_observation",
                "partial_success": True,
                "model_id": model_id,
                "suggested_commands": [f"gpustackctl models status --id {model_id}"],
            },
        ) from exc
    return after, prepared.payload


def _require_comparable_configuration(
    revision: Mapping[str, Any],
    changes: Mapping[str, Any],
    *,
    require_complete: bool = False,
) -> None:
    """Never authorize a write using equality of omitted critical values."""
    unsupported = set(revision.get("not_applicable_fields", [])) & set(changes)
    if unsupported:
        raise UserActionRequiredError(
            "This server does not expose the requested model fields.",
            details={
                "reason": "model_fields_not_applicable",
                "fields": sorted(unsupported),
            },
        )
    missing = set(revision.get("missing_fields", []))
    unsafe = {
        field
        for field, reason in revision.get("missing_field_reasons", {}).items()
        if reason
        in {
            "unsafe_value",
            "redacted_secret",
            "external_dependency",
            "schema_conflict",
            "invalid_backend_parameters",
            "invalid_environment",
        }
    }
    unavailable = {
        field
        for field in missing
        if revision.get("missing_field_reasons", {}).get(field) != "preserved_current"
    }
    fields = sorted(
        (unavailable if require_complete else missing & set(changes)) | unsafe
    )
    if fields:
        raise UserActionRequiredError(
            "Configuration comparison is incomplete; inspect these fields before planning a change.",
            details={"reason": "configuration_comparison_incomplete", "fields": fields},
        )
