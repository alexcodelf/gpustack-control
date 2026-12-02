"""Reviewable new-deployment requests backed by one Server assessment."""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Any

from ...clients.gpustack_adapter import adapt_client
from ...core.errors import (
    APIError,
    PlanExpiredError,
    PlanInvalidError,
    UserActionRequiredError,
    ValidationError,
)
from ...core.urls import derive_public_server_base
from ...core.value_utils import int_or_none
from ...models.model_evaluation import (
    evaluate_model,
    validate_evaluation_request,
    validate_evaluation_result,
    validate_group_properties,
)
from ...resources.backend_dependency import (
    observe_backend_dependency,
    recheck_backend_dependency,
    validate_backend_dependency,
)
from .base import DeploymentPlan
from .contracts import compute_plan_hash

DEPLOYMENT_PLAN_VERSION = 1
SOURCE_REFERENCE_FIELDS = {
    "huggingface": "huggingface_repo_id",
    "model_scope": "model_scope_model_id",
    "local_path": "local_path",
}


def observe_cluster(client: Any, cluster_id: int) -> dict[str, Any]:
    items = adapt_client(client).list_items_json(
        "clusters", resource_name="clusters", paginate=True
    )
    matches = [item for item in items if int_or_none(item.get("id")) == cluster_id]
    if len(matches) != 1:
        raise ValidationError(
            "The selected cluster is not uniquely visible in this context.",
            details={"reason": "cluster_not_visible", "cluster_id": cluster_id},
        )
    item = matches[0]
    return {
        key: item.get(key) for key in ("id", "name", "owner_principal_id", "created_at")
    }


def build_deployment_plan(
    client: Any,
    *,
    spec: dict[str, Any],
    cluster_id: int,
    requested: dict[str, Any],
    server_url: str,
    organization_id: str | None = None,
    ttl_seconds: int = 900,
) -> tuple[DeploymentPlan, list[dict[str, Any]]]:
    request = {"cluster_id": cluster_id, "model_specs": [deepcopy(spec)]}
    validate_evaluation_request(request)
    if type(ttl_seconds) is not int or not 1 <= ttl_seconds <= 3600:
        raise ValidationError("Plan lifetime must be between 1 and 3600 seconds.")
    _validate_deployment_input(spec)
    cluster = observe_cluster(client, cluster_id)
    evaluation = evaluate_model(
        client, request=request, server_url=server_url, preserve_locations=True
    )
    reviewed, changes, blockers = review_server_defaults(spec, evaluation)
    if evaluation["status"] != "compatible":
        blockers.append(
            _blocker(
                "server_evaluation_incompatible",
                "Server did not find this specification compatible; inspect its assessment.",
            )
        )
    status = "blocked" if blockers else "ready"
    now = datetime.now(UTC)
    environment = {"url": derive_public_server_base(server_url)}
    if organization_id is not None:
        environment["organization_id"] = str(organization_id)
    plan = DeploymentPlan(
        plan_version=DEPLOYMENT_PLAN_VERSION,
        status=status,
        created_at=now.isoformat(),
        expires_at=(now + timedelta(seconds=ttl_seconds)).isoformat(),
        requested=deepcopy(requested),
        cluster=cluster,
        blockers=blockers,
        environment=environment,
        evaluation=evaluation,
        reviewed_spec=reviewed,
        default_changes=changes,
        backend_dependency=(
            observe_backend_dependency(
                client,
                reviewed,
                cluster_owner_principal_id=cluster.get("owner_principal_id"),
            )
            if status == "ready"
            else {"status": "not_assessed"}
        ),
    )
    plan.plan_hash = compute_plan_hash(plan)
    plan.plan_id = f"plan-{plan.plan_hash[:12]}"
    return plan, []


def _validate_deployment_input(spec: dict[str, Any]) -> None:
    name = spec.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("The deployment requires an explicit non-empty name.")
    if type(spec.get("replicas")) is not int or spec["replicas"] < 1:
        raise ValidationError("Deployment replicas must be at least one.")
    if any(
        str(key).startswith("gpustack_control_") for key in (spec.get("meta") or {})
    ):
        raise ValidationError("Model metadata cannot replace CLI receipt provenance.")


def review_server_defaults(
    spec: dict[str, Any], evaluation: dict[str, Any]
) -> tuple[dict, list[dict], list[dict]]:
    """Propose missing values, but never overwrite an explicit caller value."""
    reviewed = deepcopy(spec)
    changes: list[dict] = []
    blockers: list[dict] = []
    result = evaluation["result"]
    proposal = result.get("default_spec")
    if evaluation.get("result_redacted"):
        blockers.append(
            _blocker(
                "server_defaults_redacted",
                "Server returned redacted evidence; it cannot supply an executable specification.",
            )
        )
    if proposal is not None:
        proposal = deepcopy(proposal)
        ready = proposal.pop("ready_replicas", 0)
        if ready not in (0, None) or isinstance(ready, bool):
            blockers.append(
                _blocker(
                    "server_defaults_invalid",
                    "A default specification included runtime state.",
                )
            )
        _merge_defaults(reviewed, proposal, changes, blockers)
    try:
        validate_evaluation_request(
            {
                "cluster_id": evaluation["request"]["cluster_id"],
                "model_specs": [reviewed],
            }
        )
        _validate_deployment_input(reviewed)
    except ValidationError:
        blockers.append(
            _blocker(
                "server_defaults_unrepresentable",
                "Server defaults cannot be safely represented by this deployment contract.",
            )
        )
    if not isinstance(reviewed.get("backend"), str) or not reviewed["backend"].strip():
        blockers.append(
            _blocker(
                "deployment_backend_unresolved",
                "Select an explicit backend or a Catalog specification with a backend.",
            )
        )
    if reviewed.get("gpu_filters"):
        blockers.append(
            _blocker(
                "evaluation_only_placement",
                "Catalog GPU filters are not ModelCreate placement constraints; select an explicit native specification with a worker/gpu selector.",
            )
        )
    changes.sort(key=lambda item: item["field"])
    blockers.sort(key=lambda item: (item["code"], item["message"]))
    return reviewed, changes, blockers


def _merge_defaults(
    target: dict,
    proposal: dict,
    changes: list[dict],
    blockers: list[dict],
    prefix: str = "",
) -> None:
    for key, value in proposal.items():
        path = f"{prefix}.{key}" if prefix else key
        if key not in target:
            target[key] = deepcopy(value)
            changes.append(
                {"field": path, "kind": "added", "proposed": deepcopy(value)}
            )
        elif isinstance(target[key], dict) and isinstance(value, dict):
            _merge_defaults(target[key], value, changes, blockers, path)
        elif target[key] != value or type(target[key]) is not type(value):
            changes.append(
                {
                    "field": path,
                    "kind": "conflict",
                    "requested": deepcopy(target[key]),
                    "proposed": deepcopy(value),
                }
            )
            blockers.append(
                _blocker(
                    "server_defaults_conflict",
                    f"Server proposed changing explicit input {path}; create and review a new specification.",
                )
            )


def _blocker(code: str, message: str) -> dict[str, Any]:
    return {"code": code, "message": message, "details": {}}


def model_reference(spec: dict[str, Any]) -> dict[str, str]:
    source = spec["source"]
    return {
        "source": "modelscope" if source == "model_scope" else source,
        "model": spec[SOURCE_REFERENCE_FIELDS[source]],
    }


def validate_assessed_plan(plan: dict[str, Any]) -> None:
    """Recompute executable facts from the recorded assessment, not its labels."""
    validate_backend_dependency(plan.get("backend_dependency"))
    try:
        if plan.get("plan_kind") != "deployment":
            raise ValueError("unknown deployment contract")
        evaluation = plan["evaluation"]
        request = evaluation["request"]
        validate_evaluation_request(request)
        validate_evaluation_result(evaluation["result"], request["cluster_id"])
        if (
            evaluation.get("status") != "compatible"
            or evaluation.get("request_outcome") != "succeeded"
            or evaluation["result"].get("error") is True
            or evaluation["result"]["compatible"] is not True
        ):
            raise ValueError("assessment did not complete compatibly")
        reviewed, changes, blockers = review_server_defaults(
            request["model_specs"][0], evaluation
        )
        if (
            blockers
            or reviewed != plan["reviewed_spec"]
            or changes != plan["default_changes"]
        ):
            raise ValueError("review differs from evidence")
        if plan.get("status") != "ready" or plan.get("blockers") != []:
            raise ValueError("plan is not ready for confirmation")
        if set(plan) - set(DeploymentPlan.__dataclass_fields__):
            raise ValueError("unsupported plan fields")
        environment = plan["environment"]
        if evaluation["context"]["server_url"] != environment["url"] or evaluation[
            "context"
        ].get("requested_organization_id") != environment.get("organization_id"):
            raise ValueError("assessment context differs")
        if (
            type(plan["cluster"]["id"]) is not int
            or plan["cluster"]["id"] != request["cluster_id"]
        ):
            raise ValueError("target differs")
        requested = plan["requested"]
        if "revision" in requested:
            raise ValueError("deployment revision pinning is unsupported")
        reference = model_reference(reviewed)
        if requested.get("source") != "catalog" and any(
            requested.get(key) != reference[key] for key in ("source", "model")
        ):
            raise ValueError("requested source differs")
    except (KeyError, TypeError, ValueError, ValidationError, APIError) as error:
        raise PlanInvalidError(
            "The deployment plan does not bind one complete Server assessment to its reviewed input; regenerate it.",
            details={"reason": "assessed_plan_invalid"},
        ) from error


def recheck_deployment(client: Any, plan: dict[str, Any]) -> dict[str, Any]:
    validate_assessed_plan(plan)
    previous = plan["cluster"]
    try:
        current = observe_cluster(client, previous["id"])
    except ValidationError as error:
        raise PlanExpiredError(
            "The selected cluster is no longer uniquely visible; re-observe the target.",
            details={"reason": "cluster_identity_changed"},
        ) from error
    if any(
        previous.get(key) != current.get(key)
        for key in ("id", "owner_principal_id", "created_at")
    ):
        raise PlanExpiredError(
            "Selected cluster identity changed; create a new plan.",
            details={"reason": "cluster_identity_changed"},
        )
    spec = plan["reviewed_spec"]
    if spec.get("roles"):
        from ...models.model_update_schema import field_schema

        adapter = adapt_client(client)
        document = adapter.get_openapi_json(refresh=True)
        try:
            schema = document["paths"]["/v2/models"]["post"]["requestBody"]["content"][
                "application/json"
            ]["schema"]
            properties = field_schema(schema, document)["properties"]
        except (KeyError, TypeError):
            raise ValidationError(
                "Server does not declare a group creation request.",
                details={"reason": "group_create_schema_unavailable"},
            ) from None
        validate_group_properties(document, spec, properties)
    result = evaluate_model(
        client,
        request={"cluster_id": previous["id"], "model_specs": [deepcopy(spec)]},
        server_url=plan["environment"]["url"],
        preserve_locations=True,
    )
    reviewed, changes, blockers = review_server_defaults(spec, result)
    if result["status"] != "compatible" or blockers or reviewed != spec:
        error = UserActionRequiredError(
            "Server recheck did not preserve the approved specification; no deployment was created.",
            details={
                "reason": "server_evaluation_changed",
                "replan_required": True,
                "changes": changes,
                "blockers": blockers,
            },
        )
        error.data = {
            "server_evaluation": result,
            "evaluation_requests": 1,
            "deployment_mutation": False,
        }
        raise error
    try:
        recheck_backend_dependency(
            client,
            spec,
            plan["backend_dependency"],
            cluster_owner_principal_id=previous.get("owner_principal_id"),
        )
    except (PlanExpiredError, PlanInvalidError, UserActionRequiredError) as error:
        error.data = {
            "server_evaluation": result,
            "evaluation_requests": 1,
            "deployment_mutation": False,
            "request_outcome": "not_sent",
        }
        raise
    return result
