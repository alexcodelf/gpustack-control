"""Model mutation workflows and compatibility exports for observation."""

from __future__ import annotations

from time import monotonic
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.control_input import build_dry_run_preview
from ..core.errors import (
    APIError,
    CLIError,
    DependencyError,
    UserActionRequiredError,
    ValidationError,
)
from ..core.issues import render_issue
from ..core.read_deadline import ReadDeadlineExpired, bounded_read
from ..core.redaction import (
    public_text_or_none,
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)
from ..core.update_summary import summarize_update_changes
from ..core.value_utils import (
    get_field,
    jsonable,
    string_or_none,
)
from ..deploy.deployment_identity import require_requested_model_scope
from ..deploy.deployment_readiness import (
    resolve_existing_model_route_id,
    validate_wait_options,
    wait_for_existing_model_readiness,
    wait_for_instances_stopped,
)
from ..resources.route_identity import resolve_route_identity
from ..resources.write_workflow import run_delete, write_outcome
from .model_observation import (
    ModelObservation,
    ModelSelector,
    get_model_status,
    group_route_targets,
    list_deployed_models,
    list_model_instances,
    list_model_route_targets,
    normalize_instance_identity,
    normalize_model_for_update,
    normalize_model_identity,
    observe_model,
    required_int,
    resolve_model_selector,
)
from .model_update_payload import (
    MODEL_UPDATE_SCHEMA,
    UNSET,
    ModelUpdateRequest,
    prepare_model_update,
    read_verified_model_update,
    submit_model_update,
    validate_model_update_capabilities,
)

__all__ = [
    "ModelObservation",
    "ModelSelector",
    "ModelUpdateRequest",
    "delete_model",
    "get_model_status",
    "list_deployed_models",
    "observe_model",
    "resolve_model_selector",
    "restart_model",
    "scale_model",
    "stop_model",
    "update_model",
    "update_model_runtime",
]


def scale_model(
    client: Any,
    *,
    selector: ModelSelector,
    replicas: int,
    dry_run: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Update the desired replica count for a model."""

    return _scale_model(
        client,
        selector=selector,
        replicas=replicas,
        operation="scale",
        dry_run=dry_run,
    )


def _scale_model(
    client: Any,
    *,
    selector: ModelSelector,
    replicas: int,
    operation: str,
    dry_run: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if replicas < 0:
        raise ValidationError(
            "Replica count must be zero or greater.",
            details={"replicas": replicas},
        )

    result, warnings = _update_model_with_preflight(
        client,
        selector=selector,
        request=ModelUpdateRequest({"replicas": replicas}),
        before_prepare=lambda snapshot: _require_manual_replica_control(
            snapshot, operation=operation
        ),
        dry_run=dry_run,
    )
    result["restart_required"] = False
    result["verification"] = {
        **result["verification"],
        "runtime": "not_checked",
        "replica_convergence": "not_checked",
    }
    if dry_run:
        result["operation"] = f"models {operation}"
        result["planned_request"] = {
            "method": "PUT",
            "path": f"/v2/models/{result['id']}",
            "payload": {"replicas": replicas},
        }
    else:
        result["next_actions"] = [
            {
                "kind": "observe",
                "command": f"gpustackctl models status --id {result['model_after']['id']} --output json",
                "requires_confirmation": False,
                "description": "Inspect replica convergence; saving the desired count does not prove instance convergence.",
            }
        ]
    return result, warnings


def _require_manual_replica_control(snapshot: Any, *, operation: str) -> None:
    schedule = get_field(snapshot, "scaling_schedule")
    if get_field(schedule, "enabled") is not True:
        return
    if operation == "stop":
        message = (
            "scaling_schedule owns replicas for this model; "
            "disable or pause the schedule instead of manually setting replicas to 0."
        )
    else:
        message = (
            "scaling_schedule owns replicas for this model; "
            "disable the schedule instead of manually setting replicas."
        )
    raise ValidationError(
        message,
        details={
            "reason": "replicas_managed_by_scaling_schedule",
            "fields": ["replicas", "scaling_schedule"],
            "operation": operation,
            "request_outcome": "not_sent",
        },
    )


def update_model_runtime(
    client: Any,
    *,
    selector: ModelSelector,
    backend_parameters: list[str] | None | object = UNSET,
    speculative_config: dict[str, Any] | None | object = UNSET,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replace explicitly selected runtime settings on an existing model."""

    if backend_parameters is UNSET and speculative_config is UNSET:
        raise ValidationError(
            "Provide at least one runtime setting to update.",
            details={
                "options": [
                    "--backend-parameters-json",
                    "--backend-parameter",
                    "--speculative-config-json",
                ]
            },
        )

    overrides = {
        field: value
        for field, value in {
            "backend_parameters": backend_parameters,
            "speculative_config": speculative_config,
        }.items()
        if value is not UNSET
    }

    return update_model(
        client,
        selector=selector,
        request=ModelUpdateRequest(overrides),
    )


def update_model(
    client: Any,
    *,
    selector: ModelSelector,
    request: ModelUpdateRequest,
    dry_run: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply or preview one explicit, validated GPUStack ``ModelUpdate`` request."""

    return _update_model_with_preflight(
        client, selector=selector, request=request, dry_run=dry_run
    )


def _update_model_with_preflight(
    client: Any,
    *,
    selector: ModelSelector,
    request: ModelUpdateRequest,
    before_prepare: Any = None,
    dry_run: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    adapter = adapt_client(client)
    validate_model_update_capabilities(adapter, request)
    model, warnings = resolve_model_selector(
        client, selector, require_verified_route=True
    )
    model_id = required_int(model, "id", "model")
    snapshot = adapter.get_item_json("models", model_id, resource_name="model")
    require_requested_model_scope(snapshot, adapter.requested_organization_id())
    if before_prepare is not None:
        before_prepare(snapshot)
    prepared = prepare_model_update(snapshot, request)
    normalized_overrides = request.all_values()
    forward_compatible_fields = {
        field for field in prepared.expected_fields if field not in MODEL_UPDATE_SCHEMA
    }
    if dry_run:
        preview_snapshot = {**snapshot, **prepared.payload}
        before = normalize_model_for_update(
            snapshot, include_fields=forward_compatible_fields
        )
        after = normalize_model_for_update(
            preview_snapshot, include_fields=forward_compatible_fields
        )
        return {
            "id": model_id,
            "dry_run": True,
            "remote_write": False,
            "model_before": before,
            "model_after": after,
            "changed_fields": sorted(normalized_overrides),
            "change_summary": summarize_update_changes(
                snapshot,
                preview_snapshot,
                changed_fields=sorted(normalized_overrides),
                public_before=before,
                public_after=after,
            ),
            "phase": "dry_run",
            "request_outcome": "not_sent",
            "verification": {
                "configuration": "not_written",
                "runtime": "not_checked",
                "capacity_released": "not_checked",
            },
        }, warnings
    report = {
        "id": model_id,
        "phase": "write",
        "request_outcome": "unknown",
        "changed_fields": sorted(request.all_values()),
        "recovery_command": f"gpustackctl models status --id {model_id} --output json",
    }
    try:
        submit_model_update(adapter, model_id=model_id, prepared=prepared)
    except (Exception, KeyboardInterrupt) as cause:
        outcome = write_outcome(cause)
        report["request_outcome"] = outcome
        if outcome == "failed":
            error = APIError(
                "GPUStack rejected the model update.",
                code=cause.code if isinstance(cause, CLIError) else "api_error",
                details={
                    "status_code": cause.details.get("status_code")
                    if isinstance(cause, CLIError)
                    else None
                },
            )
        elif outcome == "not_sent":
            error = APIError(
                "Model update was not submitted; no request reached the Server.",
                code="write_not_sent",
            )
        elif outcome == "succeeded":
            details = (
                {"status_code": cause.details["status_code"]}
                if isinstance(cause, CLIError) and "status_code" in cause.details
                else {}
            )
            error = APIError(
                "Model update was accepted, but its response could not be observed safely; do not resubmit.",
                code="write_observation_failed",
                details=details,
            )
        else:
            error = APIError(
                "Model update outcome is unknown; inspect before any new write.",
                code="write_outcome_unknown",
            )
        error.data = report
        error.details.update(report)
        raise error from None
    report.update(phase="post_write_observation", request_outcome="succeeded")
    try:
        after_snapshot = read_verified_model_update(
            adapter, model_id=model_id, prepared=prepared
        )
    except (Exception, KeyboardInterrupt) as cause:
        error = (
            cause
            if isinstance(cause, CLIError)
            else APIError(
                "Model update was accepted, but readback failed.",
                code="write_observation_failed",
            )
        )
        error.data = report
        error.details = {
            k: error.details[k]
            for k in ("reason", "fields", "status_code")
            if k in error.details
        }
        error.details.update(report)
        raise error from None
    before = normalize_model_for_update(
        snapshot, include_fields=forward_compatible_fields
    )
    after = normalize_model_for_update(
        after_snapshot, include_fields=forward_compatible_fields
    )
    return {
        "model_before": before,
        "model_after": after,
        "changed_fields": sorted(normalized_overrides),
        "change_summary": summarize_update_changes(
            snapshot,
            after_snapshot,
            changed_fields=sorted(normalized_overrides),
            public_before=before,
            public_after=after,
        ),
        "phase": "written",
        "request_outcome": "succeeded",
        "verification": {
            "configuration": "matched",
            "runtime": "not_checked",
            "capacity_released": "not_checked",
        },
        "next_actions": [
            {
                "kind": "observe",
                "command": f"gpustackctl models status --id {model_id} --output json",
                "requires_confirmation": False,
                "description": "Inspect saved configuration and runtime state; runtime activation remains unverified.",
            }
        ],
        "restart_required": True,
        "update_payload": scrub_inline_secrets(
            redact_url_credentials(
                redact_sensitive_fields(jsonable(prepared.payload), drop_fields={"env"})
            ),
            preserve_url_locations=True,
        ),
    }, warnings


def stop_model(
    client: Any,
    *,
    selector: ModelSelector,
    dry_run: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Stop a model by scaling it to zero replicas."""

    return _scale_model(
        client, selector=selector, replicas=0, operation="stop", dry_run=dry_run
    )


def restart_model(
    client: Any,
    *,
    selector: ModelSelector,
    wait_timeout_seconds: float,
    wait_interval_seconds: float,
    progress_callback: Any = None,
    dry_run: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Select an observed restart contract, submit once, then verify readiness.

    A sent native write never falls back to replica changes. Accepted or unknown
    effects remain in the returned evidence if subsequent observation fails.
    """

    validate_wait_options(
        wait_timeout_seconds=wait_timeout_seconds,
        wait_interval_seconds=wait_interval_seconds,
    )
    model, selector_warnings = resolve_model_selector(
        client, selector, require_verified_route=True
    )
    model_id = required_int(model, "id", "model")
    adapter = adapt_client(client)
    try:
        document = bounded_read(10.0, adapter.get_openapi_json)
    except (ReadDeadlineExpired, KeyboardInterrupt):
        raise UserActionRequiredError(
            "Restart capability discovery was interrupted; no write was sent.",
            details={
                "phase": "preflight",
                "request_outcome": "not_sent",
                "model_id": model_id,
            },
        ) from None
    if not isinstance(document, dict) or not isinstance(document.get("paths"), dict):
        raise DependencyError(
            "Restart requires an observed Server API schema.",
            details={"request_outcome": "not_sent"},
        )
    path = f"/v2/models/{model_id}/restart"
    declared = document["paths"].get("/v2/models/{id}/restart", {})
    if isinstance(declared, dict) and isinstance(declared.get("post"), dict):
        if dry_run:
            require_requested_model_scope(model, adapter.requested_organization_id())
            return (
                build_dry_run_preview(
                    operation="models restart",
                    method="POST",
                    path=path,
                    payload={},
                    details={
                        "restart": {
                            "mode": "native",
                            "model_id": model_id,
                            "model_name": public_text_or_none(
                                get_field(model, "name"), preserve_url_locations=False
                            ),
                            "previous_replicas": get_field(model, "replicas"),
                            "request_outcome": "not_sent",
                        }
                    },
                ),
                selector_warnings,
            )
        return _restart_native(
            adapter,
            model=model,
            selector=selector,
            path=path,
            timeout_seconds=wait_timeout_seconds,
            interval_seconds=wait_interval_seconds,
            progress_callback=progress_callback,
            warnings=selector_warnings,
        )
    schedule = get_field(model, "scaling_schedule")
    if get_field(model, "roles") or get_field(schedule, "enabled") is True:
        raise UserActionRequiredError(
            "Replica-based restart cannot safely restart a role group or a model "
            "controlled by scheduled scaling.",
            details={
                "reason": "restart_replica_control_unsupported",
                "model_id": model_id,
                "request_outcome": "not_sent",
                "phase": "preflight",
                "next_action": f"gpustackctl models status --id {model_id}",
            },
        )
    pinned = ModelSelector(model_id=model_id)
    previous_replicas = required_int(model, "replicas", "model")
    if previous_replicas <= 0:
        raise ValidationError(
            "Cannot restart a stopped model; scale it above zero first.",
            details={
                "reason": "model_stopped",
                "phase": "preflight",
                "request_outcome": "not_sent",
                "model_id": model_id,
                "replicas": previous_replicas,
                "next_action": f"gpustackctl models status --id {model_id}",
            },
        )
    expected_route_id = None
    if selector.route:
        expected_route_id = resolve_route_identity(client, selector.route)[0]["id"]
    else:
        expected_route_id = resolve_existing_model_route_id(
            adapter, model_id=model_id, model_name=get_field(model, "name") or ""
        )

    if dry_run:
        return (
            build_dry_run_preview(
                operation="models restart",
                method="PUT",
                path=f"/v2/models/{model_id}",
                payload={"replicas": 0},
                details={
                    "restart": {
                        "mode": "replica",
                        "model_id": model_id,
                        "model_name": public_text_or_none(
                            get_field(model, "name"), preserve_url_locations=False
                        ),
                        "previous_replicas": previous_replicas,
                        "request_outcome": "not_sent",
                    }
                },
            ),
            selector_warnings,
        )

    stopped, stop_warnings = scale_model(client, selector=pinned, replicas=0)
    resumed: dict[str, Any] | None = None

    def interrupted(stage: str) -> UserActionRequiredError:
        reason = {
            "wait_for_stop": "restart_interrupted_during_stop_wait",
            "resume": "restart_interrupted_during_resume",
            "wait_for_readiness": "restart_interrupted_during_readiness_wait",
        }[stage]
        error = UserActionRequiredError(
            "Restart was interrupted; completed stages are retained and no write "
            "was retried automatically.",
            details={
                **interrupted_details(
                    stage=stage,
                    reason=reason,
                    previous_replicas=previous_replicas,
                    model_id=model_id,
                    saved_replicas=(
                        previous_replicas
                        if stage == "wait_for_readiness"
                        else stopped["model_after"].get("replicas")
                    ),
                ),
                "request_outcome": (
                    "unknown" if stage != "wait_for_readiness" else "succeeded"
                ),
            },
        )
        error.data = {
            "restart": {
                "previous_replicas": previous_replicas,
                "stopped": stopped,
                "resumed": resumed,
                "readiness": None,
            }
        }
        return error

    try:
        wait_for_instances_stopped(
            client,
            model_id=model_id,
            timeout_seconds=wait_timeout_seconds,
            interval_seconds=wait_interval_seconds,
        )
    except KeyboardInterrupt:
        raise interrupted("wait_for_stop") from None
    except CLIError as cause:
        annotate_restart_failure(
            cause,
            stage="wait_for_stop",
            model_id=model_id,
            previous_replicas=previous_replicas,
            stopped=stopped,
        )
        raise

    try:
        resumed, resume_warnings = scale_model(
            client, selector=pinned, replicas=previous_replicas
        )
    except KeyboardInterrupt:
        raise interrupted("resume") from None
    except CLIError as cause:
        annotate_restart_failure(
            cause,
            stage="resume",
            model_id=model_id,
            previous_replicas=previous_replicas,
            stopped=stopped,
        )
        raise

    try:
        readiness, wait_warnings = wait_for_existing_model_readiness(
            client,
            initial_model=resumed["model_after"],
            default_route_name=selector.route,
            timeout_seconds=wait_timeout_seconds,
            interval_seconds=wait_interval_seconds,
            expected_route_id=expected_route_id,
            progress_callback=progress_callback,
        )
    except KeyboardInterrupt:
        raise interrupted("wait_for_readiness") from None
    except CLIError as cause:
        annotate_restart_failure(
            cause,
            stage="wait_for_readiness",
            model_id=model_id,
            previous_replicas=previous_replicas,
            stopped=stopped,
            resumed=resumed,
        )
        raise

    return {
        "restart": {
            "previous_replicas": previous_replicas,
            "stopped": stopped,
            "resumed": resumed,
            "readiness": readiness,
        }
    }, [*selector_warnings, *stop_warnings, *resume_warnings, *wait_warnings]


def _restart_native(
    adapter,
    *,
    model,
    selector,
    path,
    timeout_seconds,
    interval_seconds,
    progress_callback,
    warnings,
):
    """Submit one native restart and retain its receipt through observation failures."""
    model_id = required_int(model, "id", "model")
    require_requested_model_scope(model, adapter.requested_organization_id())
    try:
        old_instances = bounded_read(
            10.0, lambda: list_model_instances(adapter, model_id)
        )
        if len(old_instances) > 256 or any(
            get_field(item, "model_id") != model_id for item in old_instances
        ):
            raise ValidationError(
                "Restart instance inventory is outside the selected model or exceeds 256 instances."
            )
        old_ids = {required_int(item, "id", "model instance") for item in old_instances}
        if len(old_ids) != len(old_instances):
            raise ValidationError(
                "Restart instance inventory contains duplicate identities."
            )
        route_id = None
        if selector.route:
            route_id = bounded_read(
                10.0, lambda: resolve_route_identity(adapter, selector.route)
            )[0]["id"]
        else:
            route_id = resolve_existing_model_route_id(
                adapter, model_id=model_id, model_name=get_field(model, "name") or ""
            )
    except (ReadDeadlineExpired, KeyboardInterrupt):
        raise UserActionRequiredError(
            "Restart preflight was interrupted; no write was sent.",
            details={
                "phase": "preflight",
                "request_outcome": "not_sent",
                "model_id": model_id,
            },
        ) from None
    restart = {
        "mode": "native",
        "model_id": model_id,
        "model_name": public_text_or_none(
            get_field(model, "name"), preserve_url_locations=False
        ),
        "previous_replicas": get_field(model, "replicas"),
        "old_instance_ids": sorted(old_ids),
        "request_outcome": "not_sent",
        "phase": "preflight",
        "response": None,
        "readiness": None,
    }

    def retain(error):
        error.details.update(
            model_id=model_id,
            stage=restart["phase"],
            request_outcome=restart["request_outcome"],
            next_action=f"gpustackctl models status --id {model_id}",
        )
        error.data = {**error.data, "restart": restart}
        return error

    try:
        current = bounded_read(
            10.0,
            lambda: adapter.get_item_json("models", model_id, resource_name="model"),
        )
    except (CLIError, ReadDeadlineExpired, KeyboardInterrupt) as cause:
        error = (
            cause
            if isinstance(cause, CLIError)
            else UserActionRequiredError(
                "Restart preflight was interrupted; no write was sent."
            )
        )
        raise retain(error) from None
    identity_fields = {
        "id",
        "created_at",
        "owner_principal_id",
        "cluster_id",
        "name",
        "roles",
    }
    configuration_fields = (
        identity_fields | set(MODEL_UPDATE_SCHEMA) | {"disaggregation", "gather"}
    )
    schedule = get_field(model, "scaling_schedule")
    if get_field(schedule, "enabled") is True and not get_field(schedule, "paused"):
        # An active scheduler owns replicas; the rest still identify the authorized configuration.
        configuration_fields.discard("replicas")
    expected_backend_version = get_field(model, "backend_version")

    def configuration_drifted(observed: Any) -> bool:
        nonlocal expected_backend_version
        for field in configuration_fields:
            observed_value = get_field(observed, field)
            expected_value = (
                expected_backend_version
                if field == "backend_version"
                else get_field(model, field)
            )
            if observed_value == expected_value:
                continue
            # Workers resolve an unpinned backend_version on startup and write
            # the concrete version back to the Model row.
            if (
                field == "backend_version"
                and expected_backend_version is None
                and isinstance(observed_value, str)
                and bool(observed_value.strip())
            ):
                expected_backend_version = observed_value
                continue
            return True
        return False

    if configuration_drifted(current):
        raise retain(
            UserActionRequiredError(
                "Model changed before restart; observe it and authorize a new attempt.",
                details={"reason": "restart_model_drift"},
            )
        )
    restart.update(phase="write", request_outcome="not_sent")
    try:
        response = adapter.request("POST", path, json_payload={}, timeout=30.0)
    except (Exception, KeyboardInterrupt, ReadDeadlineExpired) as cause:
        outcome = write_outcome(cause)
        restart["request_outcome"] = outcome
        if outcome == "failed":
            raise retain(cause) from None
        if outcome == "not_sent":
            error = APIError(
                "Restart was not submitted; no request reached the Server.",
                code="write_not_sent",
            )
        elif outcome == "succeeded":
            error = APIError(
                "Restart was accepted, but its response cannot be verified; do not resubmit.",
                code="write_observation_failed",
            )
        else:
            error = APIError(
                "Restart outcome is unknown; observe the original target and do not resubmit.",
                code="write_outcome_unknown",
            )
        raise retain(error) from None
    restart.update(phase="response", request_outcome="succeeded")
    try:
        result = response.json()
        pending_stop_barrier = (
            isinstance(result, dict)
            and result.get("completed") is not True
            and (
                result.get("completed") is False
                or result.get("phase") in {"stopping", "restarting"}
            )
        )
        if (
            not isinstance(result, dict)
            or type(result.get("restarted")) is not bool
            or not isinstance(result.get("spec_digest"), str)
            or not result["spec_digest"]
            or not isinstance(result.get("deleted_instances"), list)
            or any(
                not isinstance(name, str) or not name
                for name in result["deleted_instances"]
            )
            or len(set(result["deleted_instances"])) != len(result["deleted_instances"])
            or ("accepted" in result and type(result["accepted"]) is not bool)
            or (result["restarted"] and result.get("accepted") is False)
            or ("completed" in result and type(result["completed"]) is not bool)
            or (
                "phase" in result
                and result["phase"] not in {"stopping", "restarting", "completed"}
            )
            or (
                result.get("observe_url") is not None
                and (
                    not isinstance(result["observe_url"], str)
                    or not result["observe_url"]
                )
            )
            or (
                "record_deleted" in result
                and type(result["record_deleted"]) is not bool
            )
            or (
                result.get("runtime_termination_confirmed") is not None
                and type(result["runtime_termination_confirmed"]) is not bool
            )
            or (
                result.get("message") is not None
                and not isinstance(result["message"], str)
            )
            or (not result["restarted"] and bool(result["deleted_instances"]))
            or (
                result["restarted"]
                and not result["deleted_instances"]
                and not pending_stop_barrier
            )
        ):
            raise ValueError("Invalid restart receipt")
        receipt: dict[str, Any] = {
            "restarted": result["restarted"],
            "spec_digest": result["spec_digest"],
            "deleted_instances": list(result["deleted_instances"]),
        }
        for key in (
            "accepted",
            "completed",
            "phase",
            "observe_url",
            "record_deleted",
            "runtime_termination_confirmed",
            "message",
        ):
            if result.get(key) is not None:
                receipt[key] = result[key]
        restart["response"] = receipt
    except (ValueError, TypeError):
        raise retain(
            APIError(
                "Restart was accepted but its response cannot be verified; do not resubmit.",
                code="write_observation_failed",
            )
        ) from None
    if not result["restarted"]:
        restart.update(phase="complete", generation_verified=False)
        return {"restart": restart}, warnings
    restart["phase"] = "observe"
    old_names = {get_field(item, "name") for item in old_instances}
    retired_names = old_names | set(result["deleted_instances"])
    start = monotonic()

    def generation_ready(current, instances):
        ids = [get_field(item, "id") for item in instances]
        if (
            len(instances) > 256
            or any(type(value) is not int or value <= 0 for value in ids)
            or len(ids) != len(set(ids))
        ):
            return False
        if any(get_field(item, "model_id") != model_id for item in instances):
            return False
        if get_field(current, "restarting_since"):
            return False
        if any(
            required_int(item, "id", "model instance") in old_ids
            or get_field(item, "name") in retired_names
            for item in instances
        ):
            return False
        if configuration_drifted(current):
            raise UserActionRequiredError(
                "Model changed while observing restart; do not repeat the write.",
                details={"reason": "restart_model_drift"},
            )
        if get_field(current, "stale") is True:
            return False
        if get_field(current, "state") not in (None, "running"):
            return False
        running = [
            item
            for item in instances
            if get_field(item, "state") == "running"
            and not get_field(item, "draining_since")
        ]
        roles = get_field(current, "roles")
        if roles:
            names = {get_field(role, "name") for role in roles}
            return (
                bool(names)
                and None not in names
                and get_field(current, "state") == "running"
                and get_field(current, "stale") is False
                and all(
                    any(get_field(item, "role") == name for item in running)
                    for name in names
                )
                and all(
                    get_field(item, "spec_digest") == result["spec_digest"]
                    for item in running
                )
            )
        replicas = get_field(current, "replicas")
        return type(replicas) is int and replicas > 0 and len(running) >= replicas

    try:
        current = bounded_read(
            timeout_seconds or 5.0,
            lambda: adapter.get_item_json("models", model_id, resource_name="model"),
        )
        if configuration_drifted(current):
            raise UserActionRequiredError(
                "Model changed while observing restart; do not repeat the write.",
                details={"reason": "restart_model_drift"},
            )
        remaining = timeout_seconds - (monotonic() - start)
        if timeout_seconds > 0 and remaining <= 0:
            raise UserActionRequiredError(
                "Restart was accepted, but the observation deadline expired.",
                details={"reason": "restart_observation_timeout"},
            )
        readiness, wait_warnings = wait_for_existing_model_readiness(
            adapter,
            initial_model=current,
            default_route_name=selector.route,
            timeout_seconds=max(0.0, remaining),
            interval_seconds=interval_seconds,
            expected_route_id=route_id,
            progress_callback=progress_callback,
            generation_check=generation_ready,
        )
    except (Exception, KeyboardInterrupt, ReadDeadlineExpired) as cause:
        error = (
            cause
            if isinstance(cause, CLIError)
            else UserActionRequiredError(
                "Restart observation was interrupted; the accepted operation is retained."
            )
        )
        raise retain(error) from None
    restart.update(phase="complete", readiness=readiness, generation_verified=True)
    restart["new_instance_ids"] = [
        item["id"]
        for item in (readiness.get("progress") or [{}])[-1].get("instances", [])
        if type(item.get("id")) is int
    ]
    return {"restart": restart}, [*warnings, *wait_warnings]


def interrupted_details(
    *,
    stage: str,
    reason: str,
    previous_replicas: int,
    model_id: int,
    saved_replicas: Any,
) -> dict[str, Any]:
    return {
        "reason": reason,
        "stage": stage,
        "saved_replicas": saved_replicas,
        "previous_replicas": previous_replicas,
        "next_action": f"gpustackctl models status --id {model_id}",
    }


def annotate_restart_failure(
    cause: CLIError,
    *,
    stage: str,
    model_id: int,
    previous_replicas: int,
    stopped: dict[str, Any],
    resumed: dict[str, Any] | None = None,
) -> None:
    """Keep the original error, adding only the stages that completed."""

    cause.details.setdefault("stage", stage)
    if stage in {"wait_for_stop", "wait_for_readiness"}:
        cause.details.setdefault("request_outcome", "succeeded")
    cause.details.setdefault(
        "saved_replicas", 0 if resumed is None else previous_replicas
    )
    cause.details.setdefault("previous_replicas", previous_replicas)
    cause.details.setdefault(
        "next_action", f"gpustackctl models status --id {model_id}"
    )
    cause.data = {
        **cause.data,
        "restart": {
            "previous_replicas": previous_replicas,
            "stopped": stopped,
            "resumed": resumed,
            "readiness": None,
        },
    }


def delete_model(
    client: Any,
    *,
    selector: ModelSelector,
    dry_run: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Delete a model and report the related route target cleanup view."""

    model, warnings = resolve_model_selector(
        client, selector, require_verified_route=True
    )
    model_id = required_int(model, "id", "model")
    adapter = adapt_client(client)
    require_requested_model_scope(model, adapter.requested_organization_id())
    route_targets_before, route_warnings = list_model_route_targets(
        client,
        model_id=model_id,
        required=False,
    )
    before_observed = not route_warnings
    warnings.extend(route_warnings)
    instances_before = list_model_instances(client, model_id)
    model_identity = normalize_model_identity(model)
    if dry_run:
        return (
            build_dry_run_preview(
                operation="models delete",
                method="DELETE",
                path=f"/v2/models/{model_id}",
                details={
                    "id": model_id,
                    "deleted": False,
                    "model": model_identity,
                    "instances_before": {
                        "count": len(instances_before),
                        "items": [
                            normalize_instance_identity(item)
                            for item in instances_before
                        ],
                    },
                    "route_cleanup": {
                        "status": "dry_run",
                        "before_observed": before_observed,
                        "targets_before_count": len(route_targets_before),
                    },
                    "verification": {"resource": "not_written"},
                },
            ),
            warnings,
        )

    delete_status: int | None = None

    def submit_delete() -> None:
        nonlocal delete_status
        status = _delete_model(client, model_id=model_id)
        delete_status = status if type(status) is int else None

    def observe_deletion() -> dict[str, Any]:
        try:
            observed = adapter.get_item_json("models", model_id, resource_name="model")
        except APIError as error:
            if error.details.get("status_code") == 404:
                return {"deleted": True}
            raise
        raw_deleted_at = string_or_none(get_field(observed, "deleted_at"))
        deleted_at = (
            raw_deleted_at.strip()
            if raw_deleted_at is not None and raw_deleted_at.strip()
            else None
        )
        if delete_status == 202 or deleted_at is not None:
            return {
                "deleted": False,
                "cleanup_pending": True,
                "deleted_at": deleted_at,
            }
        return {"deleted": False}

    model_identity = normalize_model_identity(model)
    deletion = run_delete(
        resource="models",
        item_id=model_id,
        write=submit_delete,
        observe=observe_deletion,
        observed_before={
            "model": model_identity,
            "instances": [
                normalize_instance_identity(item) for item in instances_before
            ],
            "route_targets_observed": before_observed,
        },
        allow_pending_cleanup=True,
    )
    pending_fields: dict[str, Any] = {}
    if deletion.get("cleanup_pending") is True:
        model_label = model_identity.get("name") or model_id
        pending_fields["summary"] = (
            f"Deletion accepted for model {model_label}; managed stop-barrier "
            "cleanup is pending on the Server."
        )
        pending_fields["next_actions"] = [
            {
                "kind": "observe",
                "command": f"gpustackctl models status --id {model_id} --output json",
                "requires_confirmation": False,
                "description": "Observe whether Server stop-barrier cleanup has removed the model.",
            }
        ]
        warnings.append(
            render_issue(
                code="model_deletion_cleanup_pending",
                message=(
                    "Managed stop-barrier cleanup is pending on the Server "
                    "until workers confirm workload termination."
                ),
                details={
                    "model_id": model_id,
                    "deleted_at": deletion.get("deleted_at"),
                    "verification_resource": "deletion_pending",
                },
            )
        )

    try:
        route_targets_after, route_warnings = list_model_route_targets(
            client,
            model_id=model_id,
            required=False,
        )
    except (Exception, KeyboardInterrupt) as cause:
        error_message = (
            "Model deletion was accepted and stop-barrier cleanup is pending; related-target observation failed."
            if deletion.get("cleanup_pending") is True
            else "Model deletion was accepted and the model is no longer visible; related-target observation failed."
        )
        error = APIError(
            error_message,
            code="write_observation_failed",
            details={
                "reason": "cleanup_observation_failed",
                "exception_type": type(cause).__name__,
            },
        )
        error.data = {
            **deletion,
            **pending_fields,
            "phase": "cleanup_observation",
            "model": model_identity,
            "route_cleanup": {"status": "unobserved"},
            "recovery_command": f"gpustackctl models status --id {model_id} --output json",
        }
        error.warnings = warnings
        raise error from None
    warnings.extend(route_warnings)

    after_observed = not route_warnings
    cleanup_status = (
        "unobserved"
        if not after_observed
        else "pending"
        if route_targets_after
        else "observed_empty"
    )

    return {
        **deletion,
        **pending_fields,
        "model": model_identity,
        "instances_before": {
            "count": len(instances_before),
            "items": [normalize_instance_identity(item) for item in instances_before],
        },
        "route_cleanup": {
            "routes_before": group_route_targets(route_targets_before)
            if before_observed
            else None,
            "routes_after": group_route_targets(route_targets_after)
            if after_observed
            else None,
            "removed_target_count": max(
                len(route_targets_before) - len(route_targets_after), 0
            )
            if before_observed and after_observed
            else None,
            "status": cleanup_status,
        },
    }, warnings


def _update_model(client: Any, *, model_id: int, payload: dict[str, Any]) -> Any:
    return adapt_client(client).update_item_json(
        "models", model_id, payload, resource_name="model"
    )


def _delete_model(client: Any, *, model_id: int) -> int | None:
    return adapt_client(client).delete_item(
        "models", model_id, resource_name="model", return_status=True
    )
