"""Reviewed replacement of a fixed instance set, with write-ahead recovery.

Only DELETE of a reviewed old instance is permitted. This module never changes a
model, scales replicas, creates keys, or retries an uncertain mutation. A resumed
intent observes the same old id; it cannot turn a replacement into a new target.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import CLIError, UserActionRequiredError, ValidationError
from ..core.read_deadline import (
    ReadDeadlineExpired,
    bounded_read,
    validate_read_deadline_runtime,
)
from ..deploy.change_effects import assess_change_effect
from ..deploy.change_plan import validate_change_plan
from ..deploy.deployment_identity import (
    identity_mismatches,
)
from ..inference.inference_smoke import run_inference_smoke
from ..models.configuration_identity import compare_configuration_revisions
from ..models.configuration_snapshot import load_snapshot
from ..resources.backends import runtime_verification_scope
from ..resources.write_workflow import write_outcome
from .rollout_store import create_rollout_record, locked_rollout, observation_only
from .runtime_configuration import (
    instance_generation,
    runtime_binding,
    runtime_support,
    unverified_runtime_fields,
)
from .runtime_observation import (
    healthy_instances,
    list_route_targets,
    observe_current_runtime,
    observe_target,
    read_runtime_evidence,
    runtime_budget,
)


def _blocked(reason: str, **details: Any) -> None:
    raise UserActionRequiredError(
        "Instance rollout cannot establish the required evidence; no additional deletion was sent.",
        details={"reason": reason, **details},
    )


def _observe_bounded(seconds: float, operation: Callable[[], Any]) -> Any:
    try:
        return bounded_read(seconds, operation)
    except ReadDeadlineExpired:
        _blocked("rollout_observation_timeout", status="unknown")


def correlate_receipt(
    client: Any, plan: Mapping[str, Any], receipt: Mapping[str, Any]
) -> dict[str, Any]:
    adapter = adapt_client(client)
    connection = adapter.connection_identity()
    checked = validate_change_plan(
        plan,
        expected_url=connection["server_url"],
        expected_organization_id=connection.get("requested_organization_id"),
        allow_expired=True,
    )
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("request_outcome") != "succeeded"
    ):
        _blocked("rollout_apply_receipt_required")
    if any(receipt.get(field) != checked[field] for field in ("plan_id", "plan_hash")):
        _blocked("rollout_receipt_mismatch")
    identity = checked["target_identity"]
    if not isinstance(receipt.get("identity"), Mapping) or identity_mismatches(
        identity, receipt["identity"]
    ):
        _blocked("rollout_receipt_identity_mismatch")
    if connection["server_url"] != identity.get("server_url"):
        _blocked("rollout_server_mismatch")
    expected = checked.get("configuration_after_revision")
    verification = receipt.get("verification", {})
    comparison = (
        compare_configuration_revisions(
            expected,
            verification.get("configuration_revision"),
            allow_runtime_meta_sync=True,
        )
        if isinstance(expected, Mapping) and isinstance(verification, Mapping)
        else {"status": "unknown", "fields": ["configuration_revision"]}
    )
    if (
        not isinstance(expected, Mapping)
        or expected.get("configuration") != checked.get("configuration_after")
        or not isinstance(verification, Mapping)
        or verification.get("configuration") not in {"matched", "unchanged"}
        or comparison["status"] != "matched"
    ):
        _blocked(
            "rollout_configuration_evidence_incomplete",
            configuration_status=(
                verification.get("configuration")
                if isinstance(verification, Mapping)
                else None
            ),
            revision_comparison_status=comparison["status"],
            mismatched_fields=list(comparison.get("fields") or []),
        )
    if receipt.get("phase") != (
        "no_changes" if checked["status"] == "no_changes" else "written"
    ):
        _blocked("rollout_receipt_phase_mismatch")
    return checked


def _recovery_provenance(
    plan: Mapping[str, Any], snapshot_path: str | None
) -> dict[str, str]:
    """Recovery is a reviewed baseline restore, not a force flag on any plan."""
    if plan.get("plan_kind") != "restore" or not snapshot_path:
        _blocked("recovery_snapshot_required")
    snapshot = load_snapshot(snapshot_path)
    if (
        snapshot.get("restoration_complete") is not True
        or snapshot["snapshot_id"] != plan.get("source_snapshot_id")
        or snapshot["configuration"] != plan["configuration_after"]
        or identity_mismatches(snapshot["identity"], plan["target_identity"])
        or compare_configuration_revisions(
            snapshot.get("configuration_revision"), plan["configuration_after_revision"]
        )["status"]
        != "matched"
    ):
        _blocked("recovery_snapshot_mismatch")
    return {
        "snapshot_id": snapshot["snapshot_id"],
        "snapshot_hash": snapshot["snapshot_hash"],
    }


def _replacement_health(
    instances: list[dict[str, Any]],
    replicas: int,
    pending_old_ids: set[int],
    purpose: str,
) -> bool:
    """Recovery tolerates failed old instances, never a failed new replacement."""
    if purpose == "update":
        return healthy_instances(instances, replicas)
    allowed = {"running", "error", "failed", "starting", "unreachable"}
    return len(instances) == replicas and all(
        i.get("state") in allowed
        if i.get("id") in pending_old_ids
        else i.get("state") == "running"
        for i in instances
    )


def prepare_rollout(
    client: Any,
    *,
    plan: Mapping[str, Any],
    applied_result: Mapping[str, Any],
    path: str,
    ttl_seconds: int = 1800,
    purpose: str = "update",
    snapshot_path: str | None = None,
) -> dict[str, Any]:
    validate_read_deadline_runtime()
    if type(ttl_seconds) is not int or not 1 <= ttl_seconds <= 3600:
        raise ValidationError("Rollout TTL must be between 1 and 3600 seconds.")
    if purpose not in {"update", "recovery"} or (
        purpose == "update" and snapshot_path is not None
    ):
        raise ValidationError("Use a baseline snapshot only with --purpose recovery.")
    checked = correlate_receipt(client, plan, applied_result)
    recovery = (
        _recovery_provenance(checked, snapshot_path) if purpose == "recovery" else None
    )
    adapter = adapt_client(client)
    spec = {
        "identity": checked["target_identity"],
        "configuration_revision": checked["configuration_after_revision"],
        "source_plan_id": checked["plan_id"],
        "source_plan_hash": checked["plan_hash"],
        "changed_fields": sorted(checked["changes"]),
        "purpose": purpose,
        "recovery": recovery,
    }

    def observe():
        model, instances = observe_target(adapter, spec, rollout=True)
        return model, instances, list_route_targets(adapter, model["id"])

    model, instances, targets = _observe_bounded(10.0, observe)
    replicas = model.get("replicas")
    try:
        if model.get("roles"):
            _blocked(
                "rollout_group_models_unsupported"
                if purpose == "update"
                else "recovery_group_models_unsupported"
            )
        if (
            type(replicas) is not int
            or not 1 <= replicas <= 32
            or not _replacement_health(
                instances, replicas, {i.get("id") for i in instances}, purpose
            )
        ):
            _blocked(
                "rollout_requires_healthy_fixed_replica_set"
                if purpose == "update"
                else "recovery_requires_fixed_replica_set"
            )
        if any(
            (i.get("distributed_servers") or {}).get("subordinate_workers")
            for i in instances
        ):
            _blocked("distributed_runtime_verification_unsupported")
        generations = sorted(
            [instance_generation(i) for i in instances], key=lambda i: i["id"]
        )
    except CLIError as exc:
        if purpose == "recovery":
            exc.data = {
                "operation_phase": "planning",
                "identity": spec["identity"],
                "configuration": {
                    "status": "matched",
                    "revision": spec["configuration_revision"],
                },
                "remote_write": False,
                "inference_requests": 0,
                "remote_consumption_unknown": False,
                "journal_created": False,
                "recovery": {
                    "status": "blocked",
                    "reason": exc.details.get("reason", exc.code),
                    "source": "current_model_instances",
                    "observed_at": datetime.now(UTC).isoformat(),
                    "expected_replicas": replicas if type(replicas) is int else None,
                    "observed_instances": [
                        {
                            "id": i.get("id") if type(i.get("id")) is int else None,
                            "worker_id": i.get("worker_id")
                            if type(i.get("worker_id")) is int
                            else None,
                            "state": i.get("state")
                            if i.get("state")
                            in (
                                "running",
                                "error",
                                "failed",
                                "starting",
                                "unreachable",
                                "pending",
                                "scheduled",
                                "initializing",
                                "downloading",
                                "analyzing",
                            )
                            else "unknown",
                        }
                        for i in instances
                    ],
                    "after_observation": "operator_decision_required",
                },
                "next_actions": [
                    {
                        "kind": "observe",
                        "command": command,
                        "requires_confirmation": False,
                    }
                    for command in (
                        f"gpustackctl models status --id {model['id']}",
                        f"gpustackctl models wait --id {model['id']} --wait-timeout 30 --wait-interval 2",
                        f"gpustackctl models logs --id {model['id']} --tail 50",
                    )
                ],
            }
        raise
    now = datetime.now(UTC)
    spec.update(
        replicas=replicas,
        old_instances=generations,
        affected_targets=targets,
        strategy="serial",
        max_unavailable=1,
        downtime_possible=True,
        downtime_ack_required=replicas == 1 or purpose == "recovery",
        created_at=now.isoformat(),
        expires_at=(now + timedelta(seconds=ttl_seconds)).isoformat(),
    )
    record = create_rollout_record(path, spec)
    return {
        "rollout": record,
        "rollout_file": path,
        "remote_write": False,
        "next_action": "Review the fixed old instance ids and affected routes, then run models rollout apply --confirm.",
    }


def _read_with_budget(
    adapter: Any,
    spec: dict[str, Any],
    deadline: float,
    *,
    retry_callback: Callable[[str], None] | None = None,
):
    """Retry transient reads within the original budget; never retry a mutation.

    A ten-second observation ceiling is not the rollout's total deadline. Each
    retry repeats the whole identity/configuration observation, so stale or
    partially collected facts cannot authorize the next deletion.
    """
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _blocked("rollout_wait_timeout")
        try:
            return bounded_read(
                min(10.0, remaining),
                lambda: observe_target(adapter, spec, rollout=True),
            )
        except ReadDeadlineExpired:
            reason = "observation_read_timeout"
        except CLIError as exc:
            if exc.code != "remote_unavailable":
                raise
            reason = "observation_temporarily_unavailable"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _blocked("rollout_wait_timeout")
        if retry_callback:
            retry_callback(reason)
        time.sleep(min(1.0, remaining))


def execute_rollout(
    client: Any,
    *,
    path: str,
    confirmed: bool,
    allow_downtime: bool,
    inference_api_key: str = "",
    require_observation_only: bool = False,
    timeout_seconds: float = 600.0,
    interval_seconds: float = 2.0,
    smoke_timeout_seconds: float = 30.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if not confirmed:
        _blocked("rollout_confirmation_required")
    if (
        not math.isfinite(timeout_seconds)
        or not 0 < timeout_seconds <= 3600
        or not math.isfinite(interval_seconds)
        or not 0 < interval_seconds <= 60
        or not math.isfinite(smoke_timeout_seconds)
        or not 0 < smoke_timeout_seconds <= 3600
    ):
        raise ValidationError(
            "Rollout requires finite positive total/preflight timeouts (<=3600s) and interval (<=60s)."
        )
    validate_read_deadline_runtime()
    adapter = adapt_client(client)
    deadline = time.monotonic() + timeout_seconds
    with locked_rollout(path) as store:
        record, spec = store.record, store.record["spec"]
        purpose = spec.get(
            "purpose", "update"
        )  # v1 always retains normal-update semantics.
        no_pending_writes = observation_only(record)
        report = {
            "rollout": record,
            "rollout_file": path,
            "identity": spec["identity"],
            "operation_phase": "observation",
            "remote_write": False,
            "inference_requests": 0,
            "remote_consumption_unknown": False,
            "deletion_attempts": [],
            "journal_persistence": "confirmed",
            "inference_preflight": "not_required_for_recovery"
            if purpose == "recovery"
            else "not_repeated"
            if no_pending_writes
            else "not_attempted",
            "runtime_configuration": {
                "status": "unknown",
                "reason": "runtime_verification_required",
            },
        }
        if require_observation_only and not no_pending_writes:
            _blocked("rollout_observation_only_has_pending_writes")
        if purpose == "update" and not no_pending_writes:
            adapter.validate_restricted_inference_key(inference_api_key)

        def observation_retry(reason: str) -> None:
            if progress_callback:
                progress_callback(
                    {
                        "phase": "observing",
                        "observation_stale": True,
                        "reason": reason,
                        "message": "State read failed; retrying observation within the remaining budget.",
                        "elapsed_seconds": timeout_seconds
                        - max(0, deadline - time.monotonic()),
                        "identity": spec["identity"],
                    }
                )

        if (spec["replicas"] == 1 or purpose == "recovery") and not allow_downtime:
            _blocked(
                "rollout_downtime_ack_required",
                affected_routes=[t["route_id"] for t in spec["affected_targets"]],
            )
        try:
            _, instances = _read_with_budget(
                adapter, spec, deadline, retry_callback=observation_retry
            )
            if record["phase"] == "complete":
                _require_completed_generations(record, instances)
                report["operation_phase"] = "completed"
                return report
            credential_verified = purpose == "recovery"
            old_ids = {i["id"] for i in spec["old_instances"]}
            for old in spec["old_instances"]:
                key = str(old["id"])
                if record["deletions"][key] == "gone":
                    continue
                if record["deletions"][key] == "rejected":
                    _blocked(
                        "rollout_deletion_rejected_replan_required",
                        instance_id=old["id"],
                    )
                if record["deletions"][key] == "pending":
                    if datetime.fromisoformat(spec["expires_at"]) <= datetime.now(UTC):
                        _blocked("rollout_plan_expired")
                    if not credential_verified:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            _blocked("rollout_wait_timeout")
                        report["operation_phase"] = "inference_preflight"
                        report["inference_preflight_limits"] = {
                            "timeout_seconds": min(smoke_timeout_seconds, remaining),
                            "max_tokens": 256,
                        }
                        smoke, _ = run_inference_smoke(
                            client,
                            management_base_url=spec["identity"]["server_url"],
                            route_name=spec["identity"].get("effective_name")
                            or spec["identity"]["route_name"],
                            expected_route_id=spec["identity"]["route_id"],
                            api_key=inference_api_key,
                            timeout_seconds=min(smoke_timeout_seconds, remaining),
                            max_tokens=256,
                        )
                        report.update(
                            smoke=smoke,
                            inference_requests=smoke["request_count"],
                            remote_consumption_unknown=smoke[
                                "remote_consumption_unknown"
                            ],
                            inference_preflight="verified",
                        )
                        credential_verified = True
                    report["operation_phase"] = "instance_preflight"
                    _, instances = _read_with_budget(
                        adapter, spec, deadline, retry_callback=observation_retry
                    )
                    current = {i["id"]: i for i in instances}
                    expected = {
                        i["id"]: i
                        for i in spec["old_instances"]
                        if record["deletions"][str(i["id"])] == "pending"
                    }
                    expected.update({i["id"]: i for i in record["replacements"]})
                    if (
                        not _replacement_health(
                            instances,
                            spec["replicas"],
                            {
                                i["id"]
                                for i in spec["old_instances"]
                                if record["deletions"][str(i["id"])] == "pending"
                            },
                            purpose,
                        )
                        or set(current) != set(expected)
                        or any(
                            instance_generation(current[i]) != expected[i]
                            for i in expected
                        )
                    ):
                        _blocked("rollout_instance_drift")
                    report["operation_phase"] = "write_intent"
                    record["phase"] = "running"
                    record["deletions"][key] = "intent"
                    store.save()  # Durable before submission, including crashes after send.
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        # Nothing was sent; keep the journal retryable.
                        record["deletions"][key] = "pending"
                        store.save()
                        _blocked("rollout_wait_timeout")
                    try:
                        report["operation_phase"] = "deletion"
                        report["remote_write"] = True
                        attempt = {
                            "instance_id": old["id"],
                            "request_outcome": "unknown",
                        }
                        report["deletion_attempts"].append(attempt)
                        adapter.delete_runtime_instance_once(
                            old["id"], timeout_seconds=min(10.0, remaining)
                        )
                    except (Exception, KeyboardInterrupt) as exc:
                        outcome = write_outcome(exc)
                        if outcome == "not_sent":
                            attempt["request_outcome"] = "not_sent"
                            report["remote_write"] = any(
                                item["request_outcome"] != "not_sent"
                                for item in report["deletion_attempts"]
                            )
                            record["deletions"][key] = "pending"
                            if not isinstance(exc, CLIError):
                                store.save()
                            raise
                        if outcome == "failed":
                            attempt["request_outcome"] = "failed"
                            record["deletions"][key] = "rejected"
                            raise
                        _blocked(
                            "rollout_delete_outcome_unknown",
                            instance_id=old["id"],
                            next_action="Resume the same rollout file to observe; the intent will not be resent.",
                        )
                    attempt["request_outcome"] = "succeeded"
                    record["deletions"][key] = "accepted"
                    store.save()
                # Both accepted and uncertain intents are observation-only on resume.
                report["operation_phase"] = "replacement_wait"
                while True:
                    _, instances = _read_with_budget(
                        adapter, spec, deadline, retry_callback=observation_retry
                    )
                    current_ids = {i["id"] for i in instances}
                    remaining_old = {
                        i for i in old_ids if record["deletions"][str(i)] == "pending"
                    }
                    if old["id"] not in current_ids and _replacement_health(
                        instances, spec["replicas"], remaining_old, purpose
                    ):
                        if current_ids & old_ids != remaining_old:
                            _blocked("rollout_instance_drift")
                        for existing in record["replacements"]:
                            current = next(
                                (i for i in instances if i["id"] == existing["id"]),
                                None,
                            )
                            if (
                                current is None
                                or instance_generation(current) != existing
                            ):
                                _blocked("rollout_replacement_drift")
                        record["deletions"][key] = "gone"
                        record["replacements"] = sorted(
                            [
                                instance_generation(i)
                                for i in instances
                                if i["id"] not in old_ids
                            ],
                            key=lambda i: i["id"],
                        )
                        store.save()
                        break
                    if progress_callback:
                        progress_callback(
                            {
                                "phase": "replacing",
                                "instance_id": old["id"],
                                "ready_replicas": sum(
                                    i.get("state") == "running" for i in instances
                                ),
                                "expected_replicas": spec["replicas"],
                                "elapsed_seconds": timeout_seconds
                                - max(0, deadline - time.monotonic()),
                                "identity": spec["identity"],
                                "instances": [
                                    {"id": i.get("id"), "state": i.get("state")}
                                    for i in instances
                                ],
                            }
                        )
                    time.sleep(
                        min(interval_seconds, max(0, deadline - time.monotonic()))
                    )
            record["phase"] = "complete"
            record["last_error"] = None
            store.save()
            report["operation_phase"] = "completed"
            report["runtime_verification"] = "required"
            return report
        except (CLIError, KeyboardInterrupt) as exc:
            reason = (
                exc.details.get("reason", exc.code)
                if isinstance(exc, CLIError)
                else "rollout_interrupted"
            )
            if isinstance(exc, KeyboardInterrupt):
                exc = UserActionRequiredError(
                    "Rollout interrupted; completed operation evidence is retained.",
                    details={"reason": reason},
                )
            if (
                report["operation_phase"] == "inference_preflight"
                and "smoke" not in report
            ):
                raw_count = exc.details.get("request_count")
                count = raw_count if type(raw_count) is int and raw_count >= 0 else 0
                unknown = exc.details.get("remote_consumption_unknown", raw_count != 0)
                report.update(
                    inference_requests=count,
                    remote_consumption_unknown=unknown,
                    inference_preflight="unknown" if unknown else "failed",
                    smoke={
                        "smoke_success": False,
                        "request_count": count,
                        "remote_consumption_unknown": unknown,
                        "error": {"code": exc.code, "reason": reason},
                    },
                )
            record["last_error"] = reason
            if reason == "rollout_record_write_failed":
                report["journal_persistence"] = "unknown"
                report["journal_error"] = {"code": exc.code, "reason": reason}
            else:
                try:
                    store.save()
                except CLIError as save_error:
                    report["journal_persistence"] = "unknown"
                    report["journal_error"] = {
                        "code": save_error.code,
                        "reason": save_error.details.get("reason"),
                    }
            exc.data = report
            exc.details.update(
                rollout_file=path,
                deletion_states=dict(record["deletions"]),
                next_action="Inspect this same rollout and its persistence status; do not retry uncertain deletions using a new plan.",
            )
            raise exc


def _require_completed_generations(
    record: dict[str, Any], instances: list[dict[str, Any]]
) -> None:
    observed = sorted(
        [instance_generation(i) for i in instances], key=lambda i: i["id"]
    )
    if (
        record["phase"] != "complete"
        or not healthy_instances(instances, record["spec"]["replicas"])
        or observed != record["replacements"]
    ):
        _blocked("rollout_generation_unverified")


def verify_runtime_configuration(
    client: Any,
    *,
    path: str | None,
    plan: Mapping[str, Any],
    applied_result: Mapping[str, Any],
    deadline: float | None = None,
) -> dict[str, Any]:
    """Select replacement or fresh-current evidence without causing a restart."""
    effect = assess_change_effect(
        plan.get("configuration_before"), plan.get("configuration_after")
    )
    if path or effect["instance_replacement_required"]:
        return verify_rollout_runtime(
            client,
            path=path,
            plan=plan,
            applied_result=applied_result,
            deadline=deadline,
        )
    checked = correlate_receipt(client, plan, applied_result)
    # Legacy/partial before evidence cannot qualify for a non-replacement path.
    before = checked.get("configuration_revision")
    if (
        not isinstance(before, Mapping)
        or before.get("configuration") != checked["configuration_before"]
        or compare_configuration_revisions(before, before)["status"] != "matched"
    ):
        _blocked("runtime_starting_configuration_unknown", status="unknown")
    return observe_current_runtime(
        client,
        identity=checked["target_identity"],
        revision=checked["configuration_after_revision"],
        deadline=deadline,
    )


def verify_rollout_runtime(
    client: Any,
    *,
    path: str | None,
    plan: Mapping[str, Any],
    applied_result: Mapping[str, Any],
    deadline: float | None = None,
) -> dict[str, Any]:
    if not path:
        _blocked("runtime_rollout_evidence_required", status="unknown")
    checked = correlate_receipt(client, plan, applied_result)
    adapter = adapt_client(client)
    unsupported = runtime_support(checked["configuration_after"], checked["changes"])
    if unsupported:
        _blocked(
            "runtime_verification_unsupported", status="unknown", fields=unsupported
        )
    with locked_rollout(path) as store:
        record, spec = store.record, store.record["spec"]
        if (
            spec["source_plan_id"] != checked["plan_id"]
            or spec["source_plan_hash"] != checked["plan_hash"]
            or compare_configuration_revisions(
                spec["configuration_revision"], checked["configuration_after_revision"]
            )["status"]
            != "matched"
        ):
            _blocked("rollout_receipt_mismatch")
        _, instances = _observe_bounded(
            runtime_budget(deadline),
            lambda: observe_target(adapter, spec, rollout=True),
        )
        _require_completed_generations(record, instances)
        evidence = read_runtime_evidence(
            adapter, checked["configuration_after"], instances, deadline=deadline
        )
        _, final_instances = _observe_bounded(
            runtime_budget(deadline),
            lambda: observe_target(adapter, spec, rollout=True),
        )
        _require_completed_generations(record, final_instances)
        return {
            "status": "matched",
            "rollout_spec_hash": record["spec_hash"],
            "instances": evidence,
            "binding": runtime_binding(
                checked["target_identity"], checked["configuration_after_revision"]
            ),
            "scope": runtime_verification_scope(
                checked["configuration_after"].get("backend")
            ),
            "instance_replacement": "verified",
            "unverified_runtime_fields": unverified_runtime_fields(
                checked["configuration_after_revision"]["configuration"]
            ),
        }


def inspect_rollout(client: Any, path: str) -> dict[str, Any]:
    with locked_rollout(path) as store:
        _, instances = _observe_bounded(
            10.0,
            lambda: observe_target(
                adapt_client(client), store.record["spec"], rollout=True
            ),
        )
        return {
            "rollout": store.record,
            "current_instances": [
                {
                    key: i.get(key)
                    for key in ("id", "model_id", "state", "worker_id", "restart_count")
                }
                for i in instances
            ],
            "remote_write": False,
        }
