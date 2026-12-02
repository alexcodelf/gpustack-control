"""Correlate a restore plan, its receipt, and fresh deployment observations.

No individual success flag proves restoration. The verifier owns the complete
read-only evidence chain and never performs a deployment mutation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import CLIError, UserActionRequiredError, ValidationError
from ..core.read_deadline import ReadDeadlineExpired, bounded_read
from ..core.redaction import scrub_public_text
from ..core.urls import derive_inference_api_base, derive_public_server_base
from ..deploy.change_effects import assess_change_effect
from ..deploy.change_plan import validate_change_plan
from ..deploy.deployment_identity import (
    identity_mismatches,
    identity_org_scope,
    observe_deployment_identity,
    require_route_attribution,
    same_org_scope,
)
from ..runtime.runtime_configuration import same_runtime_observation
from .configuration_identity import (
    compare_configuration_revisions,
    configuration_revision,
)
from .configuration_schema import read_configuration_schema


def _blocked(reason: str, *, status: str = "mismatched", fields=()) -> None:
    raise UserActionRequiredError(
        "Restoration evidence is incomplete or does not match the reviewed deployment.",
        details={"reason": reason, "status": status, "fields": sorted(fields)},
    )


def _require_identity(expected: Mapping[str, Any], observed: Any) -> None:
    required = {
        "server_url",
        "organization_id",
        "model_id",
        "route_id",
        "cluster_id",
        "target_ids",
    }
    if not isinstance(observed, Mapping) or not required <= observed.keys():
        _blocked("restore_identity_unverified", status="unknown")
    missing = {
        field
        for field in (
            "target_bindings",
            "model_created_at",
            "owner_principal_id",
            "route_owner_principal_id",
        )
        if expected.get(field) is not None and observed.get(field) is None
    }
    if missing:
        _blocked("restore_identity_unverified", status="unknown", fields=missing)
    mismatches = identity_mismatches(expected, observed)
    if mismatches:
        _blocked("restore_identity_mismatch", fields=mismatches)


def _require_configuration(
    expected: Mapping[str, Any],
    observed: Any,
    *,
    allow_runtime_meta_sync: bool = False,
) -> None:
    comparison = compare_configuration_revisions(
        expected, observed, allow_runtime_meta_sync=allow_runtime_meta_sync
    )
    if comparison["status"] != "matched":
        _blocked(
            "restore_configuration_" + comparison["status"],
            status=comparison["status"],
            fields=comparison["fields"],
        )


def _observe(adapter, plan, connection):
    """Check exact resource membership, not just a route display name."""
    identity = plan["target_identity"]

    def read():
        model, current = observe_deployment_identity(
            adapter,
            model_id=identity["model_id"],
            route_id=identity["route_id"],
            server_url=connection["server_url"],
            organization_id=connection.get("requested_organization_id"),
            require_unique_target=True,
        )
        _require_identity(identity, current)
        require_route_attribution(
            adapter, identity, reason="restore_route_attribution_unknown"
        )
        planned_schema = plan["configuration_after_revision"].get("schema_evidence")
        schema = (
            read_configuration_schema(adapter, force=True) if planned_schema else None
        )
        revision = configuration_revision(model, schema=schema)
        _require_configuration(
            plan["configuration_after_revision"],
            revision,
            allow_runtime_meta_sync=True,
        )
        return model, current, revision

    try:
        return bounded_read(5.0, read)
    except ReadDeadlineExpired:
        _blocked("restore_observation_timeout", status="unknown")


def verify_restoration(
    client: Any,
    *,
    plan: Mapping[str, Any],
    applied_result: Mapping[str, Any],
    management_base_url: str,
    inference_api_key: str,
    wait_timeout_seconds: float = 300.0,
    wait_interval_seconds: float = 2.0,
    smoke_timeout_seconds: float = 30.0,
    smoke_max_tokens: int = 32,
    rollout_file: str | None = None,
    allow_model_change: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Require correlated receipt, complete configuration, readiness and smoke."""
    from ..deploy.deployment_readiness import (
        validate_wait_options,
        wait_for_existing_model_readiness,
    )
    from ..inference.inference_smoke import SMOKE_ENDPOINT_PATHS, run_inference_smoke
    from ..runtime.instance_rollout import verify_runtime_configuration

    # Expiry limits mutation authorization, not read-only verification of a
    # correlated completed write. Hash, version, identity and fresh state still apply.
    checked = validate_change_plan(
        plan, expected_url=management_base_url, allow_expired=True
    )
    if checked.get("plan_kind") != "restore" and not allow_model_change:
        raise ValidationError("Restoration verification requires a restore plan.")
    validate_wait_options(
        wait_timeout_seconds=wait_timeout_seconds,
        wait_interval_seconds=wait_interval_seconds,
    )
    if (
        not math.isfinite(smoke_timeout_seconds)
        or not 0 < smoke_timeout_seconds <= 3600
        or type(smoke_max_tokens) is not int
        or not 0 < smoke_max_tokens <= 256
    ):
        raise ValidationError(
            "Smoke verification requires a finite timeout in (0, 3600] and 1-256 output tokens."
        )
    if not inference_api_key.strip():
        raise ValidationError(
            "Restoration verification requires a restricted inference key."
        )
    if (
        not isinstance(applied_result, Mapping)
        or applied_result.get("request_outcome") != "succeeded"
    ):
        _blocked("restore_apply_not_succeeded", status="unknown")
    for field in ("plan_id", "plan_hash"):
        if not applied_result.get(field):
            _blocked("restore_receipt_incomplete", status="unknown", fields=[field])
        if applied_result[field] != checked[field]:
            _blocked("restore_receipt_mismatch", fields=[field])
    identity = checked["target_identity"]
    _require_identity(identity, applied_result.get("identity"))
    expected = checked.get("configuration_after_revision")
    if not isinstance(expected, Mapping) or expected.get(
        "configuration"
    ) != checked.get("configuration_after"):
        _blocked("restore_plan_evidence_incomplete", status="unknown")
    _require_configuration(expected, expected)
    receipt_verification = applied_result.get("verification")
    if not isinstance(receipt_verification, Mapping) or receipt_verification.get(
        "configuration"
    ) not in {"matched", "unchanged"}:
        _blocked("restore_receipt_incomplete", status="unknown")
    _require_configuration(expected, receipt_verification.get("configuration_revision"))
    expected_phase = "no_changes" if checked["status"] == "no_changes" else "written"
    if applied_result.get("phase") != expected_phase:
        _blocked("restore_receipt_mismatch", fields=["phase"])

    declared_url = derive_public_server_base(management_base_url)
    if (
        not identity.get("server_url")
        or derive_public_server_base(identity["server_url"]) != declared_url
    ):
        _blocked("restore_environment_mismatch", fields=["server_url"])
    adapter = adapt_client(client)
    connection = adapter.connection_identity()
    if connection["server_url"] != declared_url:
        _blocked("restore_environment_mismatch", fields=["server_url"])
    requested_org = connection.get("requested_organization_id")
    planned_org = identity_org_scope(identity, environment=checked.get("environment"))
    if requested_org is not None and (
        planned_org is None or not same_org_scope(requested_org, planned_org)
    ):
        _blocked("restore_environment_mismatch", fields=["organization_id"])

    success_field = (
        "restore_success" if checked["plan_kind"] == "restore" else "runtime_success"
    )
    report = {
        success_field: False,
        "plan_id": checked["plan_id"],
        "plan_hash": checked["plan_hash"],
        "snapshot_id": checked.get("source_snapshot_id"),
        "identity": identity,
        "apply": dict(applied_result),
        "remote_write": False,
        "inference_request_count": 0,
        "remote_consumption_unknown": False,
        "verification_phase": "observation",
        "historical_benchmark_reused": False,
    }
    warnings = []
    try:
        model, current_identity, revision = _observe(adapter, checked, connection)
        report.update(
            identity=current_identity,
            configuration={"status": "matched", "revision": revision},
        )
        route_name = current_identity.get("effective_name") or current_identity.get(
            "route_name"
        )
        if not route_name:
            _blocked("restore_route_name_unknown", status="unknown")
        report["verification_phase"] = "credential"
        adapter.validate_restricted_inference_key(inference_api_key)
        report["verification_phase"] = "runtime_before"
        runtime = verify_runtime_configuration(
            client, path=rollout_file, plan=checked, applied_result=applied_result
        )
        report["runtime_configuration"] = runtime
        report["verification_phase"] = "readiness"
        readiness, warnings = wait_for_existing_model_readiness(
            client,
            initial_model=model,
            default_route_name=current_identity.get("route_name") or route_name,
            expected_route_id=identity["route_id"],
            timeout_seconds=wait_timeout_seconds,
            interval_seconds=wait_interval_seconds,
            progress_callback=progress_callback,
        )
        report["readiness"] = readiness
        if (
            readiness.get("wait", {}).get("completed") is not True
            or readiness.get("model", {}).get("id") != identity["model_id"]
            or readiness.get("route", {}).get("route_id") != identity["route_id"]
        ):
            _blocked("restore_readiness_unverified", status="unknown")
        _observe(adapter, checked, connection)
        report["verification_phase"] = "smoke"
        smoke, smoke_warnings = run_inference_smoke(
            client,
            management_base_url=management_base_url,
            route_name=route_name,
            api_key=inference_api_key,
            expected_route_id=identity["route_id"],
            timeout_seconds=smoke_timeout_seconds,
            max_tokens=smoke_max_tokens,
        )
        report.update(
            smoke=smoke,
            inference_request_count=smoke.get("request_count"),
            remote_consumption_unknown=smoke.get(
                "remote_consumption_unknown", smoke.get("request_count") is None
            ),
        )
        warnings.extend(smoke_warnings)
        expected_smoke_path = SMOKE_ENDPOINT_PATHS.get(
            smoke.get("protocol") or "chat_completions"
        )
        if (
            smoke.get("smoke_success") is not True
            or smoke.get("request_count") != 1
            or smoke.get("route", {}).get("route_id") != identity["route_id"]
            or smoke.get("route", {}).get("identity_verified") is not True
            or smoke.get("model") != scrub_public_text(route_name)
            or expected_smoke_path is None
            or smoke.get("endpoint")
            != f"{derive_inference_api_base(declared_url)}{expected_smoke_path}"
        ):
            _blocked("restore_smoke_unverified", status="unknown")
        report["verification_phase"] = "final_observation"
        _, final_identity, revision = _observe(adapter, checked, connection)
        report["verification_phase"] = "runtime_after"
        final_runtime = verify_runtime_configuration(
            client, path=rollout_file, plan=checked, applied_result=applied_result
        )
        report["final_runtime_configuration"] = final_runtime
        if not same_runtime_observation(runtime, final_runtime):
            _blocked("runtime_evidence_changed_during_smoke", status="unknown")
    except (CLIError, KeyboardInterrupt) as exc:
        if isinstance(exc, KeyboardInterrupt):
            exc = UserActionRequiredError(
                "Verification interrupted; completed evidence is retained.",
                details={
                    "reason": "restore_verification_interrupted"
                    if not allow_model_change
                    else "runtime_verification_interrupted"
                },
            )
            if report["verification_phase"] == "smoke":
                exc.details.update(request_count=None, remote_consumption_unknown=True)
        if report["verification_phase"] == "smoke" and "smoke" not in report:
            count = exc.details.get("request_count", 0)
            report.update(
                inference_request_count=count,
                remote_consumption_unknown=exc.details.get(
                    "remote_consumption_unknown", bool(count)
                ),
                smoke={
                    "smoke_success": False,
                    "request_count": count,
                    "error": {"code": exc.code, "details": dict(exc.details)},
                },
            )
        exc.data = report
        exc.warnings = [*warnings, *exc.warnings]
        exc.details.setdefault("remote_write", False)
        raise exc
    report.update(
        **{success_field: True},
        verification_phase="completed",
        runtime_configuration=final_runtime,
        instance_replacement=final_runtime["instance_replacement"],
        change_effect=assess_change_effect(
            checked["configuration_before"], checked["configuration_after"]
        ),
        identity=final_identity,
        configuration={"status": "matched", "revision": revision},
    )
    return report, warnings
