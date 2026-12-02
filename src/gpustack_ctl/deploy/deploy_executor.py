"""Execution helpers for `gpustackctl deploy apply`."""

from __future__ import annotations

import shlex
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, NoReturn

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import (
    APIError,
    ArgumentError,
    CLIError,
    PlanExpiredError,
    PlanInvalidError,
    UserActionRequiredError,
    ValidationError,
)
from ..core.read_deadline import validate_read_deadline_runtime
from ..core.redaction import (
    public_text_or_none,
)
from ..core.urls import derive_public_server_base
from ..core.value_utils import get_field as _get
from ..core.value_utils import (
    int_or_none,
    strict_json_loads,
)
from ..core.value_utils import string_or_none as _string_or_none
from ..models.model_observation import normalize_model
from ..resources.write_workflow import write_outcome
from ..runtime.operation_records import MAX_RECORD_BYTES, read_record_bytes
from .creation_verification import verify_created_model
from .deployment_identity import same_org_scope
from .deployment_readiness import (
    build_wait_info,
    collect_route_info,
    isoformat,
    normalize_model_info,
    required_int,
    validate_wait_options,
    wait_for_deployment_readiness,
)
from .planner.contracts import (
    build_model_create_payload,
    compute_plan_hash,
    extract_plan_document,
    parse_plan_timestamp,
)
from .planner.deploy import (
    DEPLOYMENT_PLAN_VERSION,
    recheck_deployment,
)


def load_plan_payload(
    *,
    plan_file: str | None,
    plan_json: str | None,
    stdin_text: str,
) -> dict[str, Any]:
    """Load a plan payload from JSON text, file, or stdin."""

    if plan_json:
        if plan_file is not None:
            raise ArgumentError("deploy apply accepts exactly one plan input.")
        return parse_json_payload(plan_json, source="--plan-json")

    if plan_file:
        if plan_file == "-":
            if not stdin_text.strip():
                raise ArgumentError("No JSON payload was provided on stdin.")
            return parse_json_payload(stdin_text, source="stdin")

        try:
            content = read_record_bytes(plan_file, require_private=True)
        except OSError as exc:
            raise ArgumentError(
                "Unable to read the deployment plan file.",
                details={
                    "source": "--plan-file",
                    "path": plan_file,
                    "reason": str(exc),
                },
            ) from exc
        except ValueError:
            raise PlanInvalidError(
                "Plan payload exceeds the operation record size limit.",
                details={"source": plan_file},
            ) from None
        return parse_json_payload(content, source=plan_file)

    raise ArgumentError("deploy apply requires --plan-file or --plan-json.")


def preview_deployment_plan(
    raw_plan_payload: dict[str, Any],
    *,
    expected_url: str | None = None,
    expected_organization_id: str | None = None,
) -> dict[str, Any]:
    """Validate a reviewed plan locally and return a redacted dry-run preview."""
    from ..core.control_input import build_dry_run_preview

    plan = extract_plan_document(raw_plan_payload)
    if plan.get("plan_kind") in ("model_change", "restore"):
        from .change_plan import validate_change_plan

        checked = validate_change_plan(
            plan,
            expected_url=expected_url,
            expected_organization_id=expected_organization_id,
        )
        model_id = checked["target_identity"].get("model_id")
        return build_dry_run_preview(
            operation="deploy apply",
            method="PUT",
            path=f"/v2/models/{model_id}",
            payload=checked["changes"],
            details={
                "plan_id": checked["plan_id"],
                "plan_kind": checked.get("plan_kind"),
            },
        )
    _validate_plan_version(plan)
    _validate_assessed_plan_shape(plan)
    _validate_plan_identity(plan)
    if expected_url:
        planned_url = (
            plan.get("environment")
            or plan.get("requested", {}).get("environment")
            or {}
        ).get("url")
        if planned_url and derive_public_server_base(
            str(planned_url)
        ) != derive_public_server_base(expected_url):
            raise PlanInvalidError(
                "Deployment plan targets a different GPUStack URL.",
                details={"planned_url": planned_url, "expected_url": expected_url},
            )
    if expected_organization_id is not None:
        planned_org = (plan.get("environment") or {}).get("organization_id")
        planned_scope = str(planned_org) if planned_org is not None else None
        requested_scope = str(expected_organization_id)
        if not same_org_scope(planned_org, expected_organization_id):
            raise PlanInvalidError(
                "Deployment organization selection changed; re-observe and create a new plan.",
                details={
                    "reason": "plan_organization_changed",
                    "planned_organization_id": planned_scope,
                    "requested_organization_id": requested_scope,
                },
            )
    _validate_plan_not_expired(plan)
    if plan.get("status") == "blocked" or plan.get("blockers"):
        raise UserActionRequiredError(
            "Deployment plan is blocked and cannot be applied.",
            details={"blockers": plan.get("blockers"), "replan_required": True},
        )
    create_payload = build_model_create_payload(plan)
    return build_dry_run_preview(
        operation="deploy apply",
        method="POST",
        path="/v2/models",
        payload=create_payload,
        details={
            "plan_id": plan.get("plan_id"),
            "plan_kind": plan.get("plan_kind", "deploy"),
        },
    )


def apply_deployment_plan(
    client: Any,
    *,
    raw_plan_payload: dict[str, Any],
    wait: bool = False,
    wait_timeout_seconds: float = 300.0,
    wait_interval_seconds: float = 2.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    expected_url: str | None = None,
    expected_organization_id: str | None = None,
    confirmed: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate a plan and create the GPUStack model deployment."""

    validate_wait_options(
        wait_timeout_seconds=wait_timeout_seconds,
        wait_interval_seconds=wait_interval_seconds,
    )
    if wait:
        validate_read_deadline_runtime()
    plan = extract_plan_document(raw_plan_payload)
    if plan.get("plan_kind") in ("model_change", "restore"):
        from .deployment_change import apply_model_change_plan

        return apply_model_change_plan(
            client,
            plan=plan,
            confirmed=confirmed,
            expected_url=expected_url,
            expected_organization_id=expected_organization_id,
            wait=wait,
            wait_timeout_seconds=wait_timeout_seconds,
            wait_interval_seconds=wait_interval_seconds,
            progress_callback=progress_callback,
        )
    _validate_plan_version(plan)
    _validate_assessed_plan_shape(plan)
    _validate_plan_identity(plan)
    if expected_url:
        planned_url = (
            plan.get("environment")
            or plan.get("requested", {}).get("environment")
            or {}
        ).get("url")
        if planned_url and derive_public_server_base(
            str(planned_url)
        ) != derive_public_server_base(expected_url):
            raise PlanInvalidError(
                "Deployment plan targets a different GPUStack URL.",
                details={"planned_url": planned_url, "expected_url": expected_url},
            )
    planned_org = (plan.get("environment") or {}).get("organization_id")
    planned_scope = str(planned_org) if planned_org is not None else None
    requested_scope = (
        str(expected_organization_id) if expected_organization_id is not None else None
    )
    if not same_org_scope(planned_org, expected_organization_id):
        raise PlanInvalidError(
            "Deployment organization selection changed; re-observe and create a new plan.",
            details={
                "reason": "plan_organization_changed",
                "planned_organization_id": planned_scope,
                "requested_organization_id": requested_scope,
            },
        )
    _validate_plan_not_expired(plan)
    if not confirmed:
        raise UserActionRequiredError(
            "Deployment writes require --confirm (or --yes) for the exact reviewed plan.",
            details={"reason": "confirmation_required"},
        )
    if not expected_url or not isinstance(plan.get("environment", {}).get("url"), str):
        raise PlanInvalidError(
            "Assessed plans require an explicit Server URL at planning and execution.",
            details={"reason": "plan_environment_required"},
        )

    if plan.get("status") == "blocked" or plan.get("blockers"):
        raise UserActionRequiredError(
            "Deployment plan is blocked and cannot be applied.",
            details={"blockers": plan.get("blockers"), "replan_required": True},
        )
    server_evaluation = recheck_deployment(client, plan)
    try:
        result, warnings = _execute_reviewed_deployment(
            client,
            plan=plan,
            wait=wait,
            wait_timeout_seconds=wait_timeout_seconds,
            wait_interval_seconds=wait_interval_seconds,
            progress_callback=progress_callback,
            expected_url=expected_url,
            expected_organization_id=expected_organization_id,
        )
    except CLIError as error:
        error.data = {
            **error.data,
            "server_evaluation": server_evaluation,
            "evaluation_requests": 1,
        }
        raise
    result.update(server_evaluation=server_evaluation, evaluation_requests=1)
    return result, warnings


def _wait_for_created_model_readiness(
    client: Any,
    *,
    plan: dict[str, Any],
    create_payload: dict[str, Any],
    created_model: Any,
    model_id: int,
    model_name: str,
    planned_route_name: str,
    deployment_identity: dict[str, Any],
    verification: dict[str, Any],
    wait_timeout_seconds: float,
    wait_interval_seconds: float,
    progress_callback: Callable[[dict[str, Any]], None] | None,
) -> tuple[
    Any, dict[str, Any], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]
]:
    try:
        schedule = create_payload.get("scaling_schedule")
        schedule_enabled = (
            isinstance(schedule, dict) and schedule.get("enabled") is True
        )
        if plan["reviewed_spec"].get("roles") or schedule_enabled:
            created_model = adapt_client(client).get_item_json(
                "models", model_id, resource_name="model"
            )
        expected_replicas = plan["reviewed_spec"]["replicas"]
        if schedule_enabled:
            observed_replicas = int_or_none(
                _get(created_model, "replicas"), coerce=True
            )
            if observed_replicas is not None:
                expected_replicas = observed_replicas
            if expected_replicas == 0:
                raise UserActionRequiredError(
                    "Model was created and verified, but its active scaling schedule currently sets replicas to 0; cannot wait for serving readiness.",
                    details={
                        "reason": "scheduled_replicas_zero",
                        "model": normalize_model_info(
                            created_model, fallback_name=model_name
                        ),
                        "route_name": planned_route_name,
                        "suggested_commands": _model_observation_commands(model_id),
                    },
                )
        readiness = wait_for_deployment_readiness(
            client,
            initial_model=created_model,
            model_id=model_id,
            expected_replicas=expected_replicas,
            default_route_name=planned_route_name,
            timeout_seconds=wait_timeout_seconds,
            interval_seconds=wait_interval_seconds,
            progress_callback=progress_callback,
        )
        return (
            readiness.model,
            readiness.route,
            readiness.warnings,
            readiness.wait,
            readiness.progress,
        )
    except KeyboardInterrupt as exc:
        error = UserActionRequiredError(
            "Deployment readiness wait was interrupted; the deployment was not deleted.",
            details={
                "reason": "wait_interrupted",
                "model": normalize_model_info(created_model, fallback_name=model_name),
                "route_name": planned_route_name,
                "suggested_commands": _model_observation_commands(model_id),
            },
        )
        _annotate_post_create_failure(
            error,
            deployment_identity=deployment_identity,
            model_id=model_id,
            model_name=model_name,
            phase="wait",
            verification=verification,
            incomplete_steps=["readiness_wait"],
        )
        raise error from exc
    except CLIError as exc:
        _annotate_post_create_failure(
            exc,
            deployment_identity=deployment_identity,
            model_id=model_id,
            model_name=model_name,
            phase="wait",
            verification=verification,
            incomplete_steps=["readiness_wait"],
        )
        raise


def _observe_created_model_route(
    client: Any,
    *,
    created_model: Any,
    model_id: int,
    model_name: str,
    planned_route_name: str,
    deployment_identity: dict[str, Any],
    verification: dict[str, Any],
) -> tuple[
    Any, dict[str, Any], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]
]:
    try:
        route_info, route_warnings = collect_route_info(
            client,
            model_id=model_id,
            default_route_name=planned_route_name,
        )
    except (CLIError, KeyboardInterrupt) as cause:
        error = (
            cause
            if isinstance(cause, CLIError)
            else UserActionRequiredError(
                "Route observation was interrupted; the created deployment was retained.",
                details={"reason": "route_observation_interrupted"},
            )
        )
        _annotate_post_create_failure(
            error,
            deployment_identity=deployment_identity,
            model_id=model_id,
            model_name=model_name,
            phase="route_observation",
            verification=verification,
            incomplete_steps=["route_observation"],
        )
        if error is cause:
            raise
        raise error from cause
    wait_info = build_wait_info(
        requested=False,
        completed=False,
        completed_at=None,
        attempts=0,
        timeout_seconds=None,
        poll_interval_seconds=None,
        model_ready=None,
        route_ready=None,
        route_lookup_observed=None,
    )
    return created_model, route_info, route_warnings, wait_info, []


def _execute_reviewed_deployment(
    client: Any,
    *,
    plan: dict,
    wait: bool,
    wait_timeout_seconds: float,
    wait_interval_seconds: float,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    expected_url: str,
    expected_organization_id: str | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model_name = plan["reviewed_spec"]["name"]
    planned_route_name = model_name
    create_payload = build_model_create_payload(plan)
    deployment_identity = _deployment_identity(
        plan=plan,
        model_name=model_name,
        planned_route_name=planned_route_name,
        expected_url=expected_url,
        expected_organization_id=expected_organization_id,
    )
    # Server owns scoped name uniqueness; assessment may outlast approval.
    _validate_plan_not_expired(plan)
    try:
        created_model = _create_model(client, create_payload)
    except BaseException as exc:
        _raise_model_create_outcome(
            client,
            error=exc,
            plan=plan,
            deployment_identity=deployment_identity,
            model_name=model_name,
        )
    try:
        model_id = required_int(created_model, "id", "model")
    except CLIError as exc:
        _raise_model_create_observation_failure(
            client,
            error=exc,
            plan=plan,
            deployment_identity=deployment_identity,
            model_name=model_name,
            created_model=created_model,
        )
    try:
        verification = verify_created_model(
            client,
            model_id=model_id,
            create_payload=create_payload,
            owner_principal_id=int_or_none(plan["cluster"].get("owner_principal_id")),
        )
    except CLIError as error:
        _annotate_post_create_failure(
            error,
            deployment_identity=deployment_identity,
            model_id=model_id,
            model_name=model_name,
            phase="configuration_verification",
            incomplete_steps=["configuration_verification", "readiness_wait"],
        )
        raise
    if wait:
        observed_model, route_info, route_warnings, wait_info, progress = (
            _wait_for_created_model_readiness(
                client,
                plan=plan,
                create_payload=create_payload,
                created_model=created_model,
                model_id=model_id,
                model_name=model_name,
                planned_route_name=planned_route_name,
                deployment_identity=deployment_identity,
                verification=verification,
                wait_timeout_seconds=wait_timeout_seconds,
                wait_interval_seconds=wait_interval_seconds,
                progress_callback=progress_callback,
            )
        )
    else:
        observed_model, route_info, route_warnings, wait_info, progress = (
            _observe_created_model_route(
                client,
                created_model=created_model,
                model_id=model_id,
                model_name=model_name,
                planned_route_name=planned_route_name,
                deployment_identity=deployment_identity,
                verification=verification,
            )
        )

    result = {
        "plan_id": plan["plan_id"],
        "plan_hash": plan["plan_hash"],
        "request_outcome": "succeeded",
        "phase": "complete" if not wait or wait_info.get("completed") else "waiting",
        "identity": {
            **deployment_identity,
            "model_id": model_id,
            "route_id": route_info.get("route_id"),
        },
        "validated_at": isoformat(datetime.now(UTC)),
        "model": normalize_model_info(observed_model, fallback_name=model_name),
        "route": route_info,
        "model_create_payload": create_payload,
        "verification": verification,
        "backend_dependency": plan["backend_dependency"],
        "resource_validation": {
            "cluster_id": plan["cluster"]["id"],
            "validation_mode": "server_assessment",
            "reservation": False,
        },
        "wait": wait_info,
        "progress": progress,
    }
    return result, route_warnings


def parse_json_payload(content: str | bytes, *, source: str) -> dict[str, Any]:
    try:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        if len(raw) > MAX_RECORD_BYTES:
            raise ValueError("plan too large")
        payload = strict_json_loads(raw)
    except (ValueError, UnicodeError, RecursionError):
        raise PlanInvalidError(
            "Plan payload must be bounded, unambiguous JSON with finite numbers.",
            details={"source": source},
        ) from None
    if not isinstance(payload, dict):
        raise PlanInvalidError(
            "Plan payload must decode to a JSON object.",
            details={"source": source},
        )
    return payload


def _validate_plan_version(plan: dict[str, Any]) -> None:
    plan_version = plan.get("plan_version")
    if type(plan_version) is int and plan_version == DEPLOYMENT_PLAN_VERSION:
        return
    raise PlanInvalidError(
        "Deployment plan version is unsupported; regenerate the plan with gpustackctl deploy plan.",
        details={
            "provided_plan_version": plan_version,
            "supported_plan_version": DEPLOYMENT_PLAN_VERSION,
            "reason": "unsupported_plan_version",
        },
    )


def _validate_assessed_plan_shape(plan: dict[str, Any]) -> None:
    required_objects = (
        "environment",
        "requested",
        "cluster",
        "reviewed_spec",
        "evaluation",
    )
    malformed = [
        field for field in required_objects if not isinstance(plan.get(field), dict)
    ]
    if malformed:
        raise PlanInvalidError(
            "Assessed plan fields must have their documented object types.",
            details={"reason": "assessed_plan_invalid", "fields": malformed},
        )
    if not isinstance(plan.get("blockers"), list) or not isinstance(
        plan.get("default_changes"), list
    ):
        raise PlanInvalidError(
            "Plan blockers and default_changes must be arrays.",
            details={"reason": "assessed_plan_invalid"},
        )
    environment = plan["environment"]
    if not isinstance(environment.get("url"), str) or not environment["url"].strip():
        raise PlanInvalidError(
            "Assessed plans require their selected Server URL.",
            details={"reason": "plan_environment_required"},
        )


def _validate_plan_identity(plan: dict[str, Any]) -> None:
    plan_id = plan.get("plan_id")
    plan_hash = plan.get("plan_hash")
    if not isinstance(plan_id, str) or not plan_id:
        raise ValidationError("Plan is missing plan_id.")
    if not isinstance(plan_hash, str) or not plan_hash:
        raise ValidationError("Plan is missing plan_hash.")

    expected_hash = compute_plan_hash(plan)
    if expected_hash != plan_hash:
        raise PlanExpiredError(
            "Deployment plan content does not match its hash; the file may have been edited. Regenerate and review the plan.",
            details={
                "kind": "integrity_failure",
                "expected_hash": expected_hash,
                "provided_hash": plan_hash,
            },
        )
    expected_id = f"plan-{plan_hash[:12]}"
    if plan_id != expected_id:
        raise PlanExpiredError(
            "Deployment plan id does not match the plan hash; the file may have been edited. Regenerate and review the plan.",
            details={
                "kind": "integrity_failure",
                "expected_plan_id": expected_id,
                "provided_plan_id": plan_id,
            },
        )


def _validate_plan_not_expired(plan: dict[str, Any]) -> None:
    expires_at = parse_plan_timestamp(plan.get("expires_at"), field="expires_at")
    if datetime.now(UTC) >= expires_at:
        raise PlanExpiredError(
            "Deployment plan has expired and must be regenerated.",
            details={"expires_at": plan.get("expires_at")},
        )


def _create_model(client: Any, payload: dict[str, Any]) -> Any:
    return adapt_client(client).create_item("models", payload, resource_name="model")


def _deployment_identity(
    *,
    plan: dict[str, Any],
    model_name: str,
    planned_route_name: str,
    expected_url: str | None = None,
    expected_organization_id: str | None = None,
) -> dict[str, Any]:
    """Build stable identity carried through every post-plan write outcome."""

    cluster = plan["cluster"]
    environment = plan.get("environment")
    if not isinstance(environment, dict):
        environment = {}
    identity: dict[str, Any] = {
        "resource": "models",
        "model_name": public_text_or_none(model_name, coerce=False, allow_enum=False),
        "route_name": public_text_or_none(
            planned_route_name, coerce=False, allow_enum=False
        ),
        "cluster_id": _get(cluster, "id"),
        "cluster_name": public_text_or_none(
            _get(cluster, "name"), coerce=False, allow_enum=False
        ),
        "plan_version": plan.get("plan_version"),
        "plan_id": plan.get("plan_id"),
        "plan_hash": plan.get("plan_hash"),
    }
    raw_url = environment.get("url")
    if raw_url is not None:
        identity["url"] = derive_public_server_base(str(raw_url))
    elif expected_url:
        identity["url"] = derive_public_server_base(expected_url)
    if identity.get("url"):
        identity["server_url"] = derive_public_server_base(str(identity["url"]))
    requested_org = environment.get("organization_id", expected_organization_id)
    identity["requested_organization_id"] = (
        str(requested_org) if requested_org is not None else None
    )
    identity["tenant_context"] = {"status": "unknown"}
    return identity


def _model_observation_commands(
    model_id: int | None = None, *, model_name: str | None = None
) -> list[str]:
    selector = (
        f"--id {model_id}"
        if model_id is not None
        else (f"--name {shlex.quote(model_name)}" if model_name else "--id <model_id>")
    )
    return [
        f"gpustackctl models status {selector}",
        f"gpustackctl models logs {selector}",
    ]


def _runtime_prefix(identity: dict[str, Any]) -> str:
    prefix: list[str] = []
    url = identity.get("url")
    if isinstance(url, str) and url:
        prefix.append(f"GPUSTACK_URL={shlex.quote(url)}")
    organization_id = identity.get("requested_organization_id")
    if organization_id is not None:
        prefix.append(f"GPUSTACK_ORGANIZATION_ID={shlex.quote(str(organization_id))}")
    return " ".join(prefix)


def _with_runtime_prefix(command: str, identity: dict[str, Any]) -> str:
    prefix = _runtime_prefix(identity)
    return f"{prefix} {command}" if prefix else command


def _reconcile_created_model(
    client: Any, *, model_name: str, plan_hash: str | None
) -> dict[str, Any]:
    """Perform one read-only name lookup after an ambiguous create response."""

    try:
        items = adapt_client(client).list_items(
            "models",
            resource_name="models",
            params={"search": model_name},
            paginate=True,
        )
    except BaseException as exc:
        return {
            "status": "unknown",
            "reason": "reconciliation_failed",
            "error": {
                "code": exc.code if isinstance(exc, CLIError) else "unexpected_error",
                "message": exc.message if isinstance(exc, CLIError) else str(exc),
                "details": dict(exc.details) if isinstance(exc, CLIError) else {},
            },
        }

    matches = [
        item for item in items if _string_or_none(_get(item, "name")) == model_name
    ]
    if not matches:
        return {"status": "not_found", "match_count": 0}

    owned = [
        item
        for item in matches
        if plan_hash
        and _string_or_none(_get(_get(item, "meta", {}), "gpustack_control_plan_hash"))
        == plan_hash
    ]
    if len(owned) == 1:
        observed = owned[0]
        return {
            "status": "found",
            "ownership": "plan_hash",
            "match_count": len(matches),
            "model": normalize_model_info(observed, fallback_name=model_name),
        }
    return {
        "status": "ambiguous" if len(matches) > 1 else "found",
        "ownership": "name_only",
        "match_count": len(matches),
        "models": [
            normalize_model_info(item, fallback_name=model_name) for item in matches
        ],
    }


def _write_outcome_details(
    *,
    identity: dict[str, Any],
    request_outcome: str,
    phase: str,
    model_id: int | None = None,
    reconciliation: dict[str, Any] | None = None,
    cause: BaseException | None = None,
) -> dict[str, Any]:
    details: dict[str, Any] = dict(identity)
    details.update(
        {
            "phase": phase,
            "operation": "deploy_apply",
            "request_outcome": request_outcome,
            "identity": dict(identity),
            "recovery_commands": [
                _with_runtime_prefix(command, identity)
                for command in _model_observation_commands(
                    model_id, model_name=identity.get("model_name")
                )
            ],
        }
    )
    details["recovery_command"] = details["recovery_commands"][0]
    if model_id is not None:
        details["model_id"] = model_id
    if reconciliation is not None:
        details["reconciliation"] = reconciliation
    if cause is not None:
        if isinstance(cause, CLIError):
            details["cause_code"] = cause.code
            details["cause_message"] = cause.message
            details["cause_details"] = dict(cause.details)
            status = cause.details.get("status_code")
            if status is not None:
                details["status_code"] = status
        else:
            details["exception_type"] = type(cause).__name__
            details["reason"] = str(cause)
    return details


def _raise_model_create_outcome(
    client: Any,
    *,
    error: BaseException,
    plan: dict[str, Any],
    deployment_identity: dict[str, Any],
    model_name: str,
) -> NoReturn:
    outcome = write_outcome(error)
    reconciliation = None
    if outcome in {"unknown", "succeeded"}:
        reconciliation = _reconcile_created_model(
            client,
            model_name=model_name,
            plan_hash=_string_or_none(plan.get("plan_hash")),
        )
    reconciled_model_id = None
    if isinstance(reconciliation, dict):
        reconciled_model_id = int_or_none(
            _get(reconciliation.get("model"), "id"), coerce=True
        )
    details = _write_outcome_details(
        identity=deployment_identity,
        request_outcome=outcome,
        phase="create_model",
        model_id=reconciled_model_id,
        reconciliation=reconciliation,
        cause=error,
    )
    if reconciled_model_id is not None:
        details["identity"]["model_id"] = reconciled_model_id
    if outcome in {"unknown", "succeeded"}:
        details.update(
            {
                "partial_success": True
                if outcome == "succeeded"
                else (
                    reconciliation is not None
                    and reconciliation.get("status") in {"found", "ambiguous"}
                ),
                "created_resources": (
                    {"model": reconciliation.get("model")}
                    if reconciliation and reconciliation.get("model")
                    else {}
                ),
                "incomplete_steps": [
                    "create_response_confirmation",
                    "configuration_verification",
                    "route_observation",
                ]
                if outcome == "succeeded"
                else [
                    "create_response_confirmation",
                    "route_observation",
                ],
                "next_actions": [
                    {
                        "kind": "observe",
                        "requires_confirmation": False,
                        "commands": details["recovery_commands"],
                    }
                ],
            }
        )
    if outcome == "not_sent":
        message = "Model creation was not submitted; no request reached the Server."
        code = "write_not_sent"
    elif outcome == "failed":
        message = "GPUStack rejected model creation."
        code = "api_error"
    elif outcome == "succeeded":
        message = "Model creation was accepted, but its response could not be observed safely; do not resubmit."
        code = "write_observation_failed"
    else:
        message = "Model creation outcome is unknown; inspect the existing deployment before any retry."
        code = "write_outcome_unknown"
    raise APIError(message, code=code, details=details) from error


def _raise_model_create_observation_failure(
    client: Any,
    *,
    error: CLIError,
    plan: dict[str, Any],
    deployment_identity: dict[str, Any],
    model_name: str,
    created_model: Any,
) -> NoReturn:
    model_id = int_or_none(_get(created_model, "id"), coerce=True)
    reconciliation = _reconcile_created_model(
        client,
        model_name=model_name,
        plan_hash=_string_or_none(plan.get("plan_hash")),
    )
    details = _write_outcome_details(
        identity=deployment_identity,
        request_outcome="succeeded",
        phase="create_observation",
        model_id=model_id,
        reconciliation=reconciliation,
        cause=error,
    )
    details.update(
        {
            "partial_success": True,
            # The successful response is incomplete. Do not require its missing
            # ID a second time while preserving the accepted-write facts.
            "created_resources": {"model": normalize_model(created_model)},
            "incomplete_steps": [
                "create_response_confirmation",
                "configuration_verification",
                "route_observation",
            ],
            "next_actions": [
                {
                    "kind": "observe",
                    "requires_confirmation": False,
                    "commands": details["recovery_commands"],
                }
            ],
        }
    )
    raise APIError(
        "Model was created but its response could not be observed safely.",
        code="write_observation_failed",
        details=details,
    ) from error


def _annotate_post_create_failure(
    error: CLIError,
    *,
    deployment_identity: dict[str, Any],
    model_id: int,
    model_name: str,
    phase: str,
    incomplete_steps: list[str],
    verification: dict[str, Any] | None = None,
) -> None:
    details = dict(error.details)
    previous_identity = details.get("identity")
    outcome_details = _write_outcome_details(
        identity=deployment_identity,
        request_outcome="succeeded",
        phase=phase,
        model_id=model_id,
    )
    if isinstance(previous_identity, dict):
        outcome_details["identity"] = {
            **previous_identity,
            **outcome_details["identity"],
        }
    details.update(outcome_details)
    safe_model_name = public_text_or_none(model_name, coerce=False, allow_enum=False)
    details.update(
        {
            "partial_success": True,
            "created_resources": {
                "model": {"id": model_id, "name": safe_model_name},
            },
            "incomplete_steps": incomplete_steps,
            "next_actions": [
                {
                    "kind": "observe",
                    "requires_confirmation": False,
                    "commands": details["recovery_commands"],
                }
            ],
        }
    )
    if verification is not None:
        error.data = {
            **error.data,
            "model": {"id": model_id, "name": safe_model_name},
            "request_outcome": "succeeded",
            "phase": phase,
            "verification": verification,
        }
    error.details = details
