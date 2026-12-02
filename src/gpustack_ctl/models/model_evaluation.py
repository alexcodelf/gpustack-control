"""One Server assessment; no client compatibility or scheduling predictions."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from math import isfinite
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import APIError, CLIError, ValidationError
from ..core.file_input import object_contains_secrets
from ..core.read_deadline import ReadDeadlineExpired, read_timeout
from ..core.redaction import (
    has_credential_arguments,
    has_credential_url,
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)
from ..core.urls import derive_public_server_base
from .configuration_policy import environment_issue
from .model_update_payload import (
    MODEL_UPDATE_SCHEMA,
    validate_model_update_request,
)
from .reviewed_compatibility import NEUTRAL_FIELDS

MAX_EVALUATION_SPECS = 20


def evaluate_model(
    client: Any,
    *,
    request: dict[str, Any],
    server_url: str,
    timeout_seconds: float = 60.0,
    preserve_locations: bool = False,
    allow_multiple_specs: bool = False,
) -> dict[str, Any]:
    """Return the selected Server's result without applying its proposed defaults."""
    if not isfinite(timeout_seconds) or not 0.01 <= timeout_seconds <= 3600:
        raise ValidationError(
            "Evaluation timeout must be between 0.01 and 3600 seconds."
        )
    validate_evaluation_request(request, allow_multiple_specs=allow_multiple_specs)
    adapter = adapt_client(client)
    report = {
        "evaluation_version": 1,
        "schema_baseline": "GPUStack v2.3.1",
        "status": "unknown",
        "request": scrub_inline_secrets(
            redact_url_credentials(
                redact_sensitive_fields(request), preserve_locations=preserve_locations
            ),
            preserve_url_locations=True,
        ),
        "request_outcome": "not_sent",
        "phase": "preflight",
        "evaluation_requests": 0,
        "deployment_mutation": False,
        "inference_requests": 0,
        "remote_execution_unknown": False,
        "context": {
            "server_url": derive_public_server_base(server_url),
            "requested_organization_id": adapter.requested_organization_id(),
            "effective_tenant": "unknown",
        },
        "freshness": {
            "requested_at": datetime.now(UTC).isoformat(),
            "received_at": None,
            "server_computed_at": None,
            "cache_age_seconds": None,
        },
        "result": None,
        "result_redacted": None,
    }
    specs = request["model_specs"]
    spec_count = len(specs)
    try:
        with read_timeout(timeout_seconds):
            if any(spec.get("roles") for spec in specs):
                validate_group_server_schema(adapter.get_openapi_json(), request)
                report["schema_baseline"] = "observed group request schema"
            report["evaluation_requests"] = 1
            report.update(phase="request", request_outcome="unknown")
            response = adapter.evaluate_model_json(
                request, timeout_seconds=timeout_seconds
            )
        report["request_outcome"] = "succeeded"
        report["phase"] = "response_validation"
        report["freshness"]["received_at"] = datetime.now(UTC).isoformat()
        results = response.get("results") if isinstance(response, dict) else None
        if (
            not isinstance(results, list)
            or len(results) != spec_count
            or any(not isinstance(item, dict) for item in results)
        ):
            raise APIError(
                "GPUStack returned an uncorrelatable model evaluation.",
                code="evaluation_response_invalid",
            )
        if spec_count == 1:
            result = results[0]
            report["result"] = public_evaluation_result(
                result, preserve_locations=preserve_locations
            )
            report["result_redacted"] = report["result"] != result
            validate_evaluation_result(result, request["cluster_id"])
            if result.get("error") is True:
                report["status"] = "failed"
                raise APIError(
                    "GPUStack could not complete the model assessment.",
                    code="evaluation_failed",
                )
            report["status"] = "compatible" if result["compatible"] else "incompatible"
            report["phase"] = "complete"
        else:
            public_results = [
                public_evaluation_result(item, preserve_locations=preserve_locations)
                for item in results
            ]
            report["results"] = public_results
            report["result"] = public_results[0]
            report["result_redacted"] = public_results != results
            for item in results:
                validate_evaluation_result(item, request["cluster_id"])
            error_count = sum(1 for item in results if item.get("error") is True)
            compatible_count = sum(
                1
                for item in results
                if item.get("error") is not True and item.get("compatible") is True
            )
            incompatible_count = sum(
                1
                for item in results
                if item.get("error") is not True and item.get("compatible") is not True
            )
            report["spec_count"] = spec_count
            report["compatible_count"] = compatible_count
            report["incompatible_count"] = incompatible_count
            report["error_count"] = error_count
            report["independent_evaluation"] = True
            if error_count == spec_count:
                report["status"] = "failed"
                raise APIError(
                    "GPUStack could not complete any model assessment.",
                    code="evaluation_failed",
                )
            if compatible_count == spec_count:
                report["status"] = "compatible"
            elif incompatible_count == spec_count:
                report["status"] = "incompatible"
            else:
                report["status"] = "partial"
            report["phase"] = "complete"
    except (ReadDeadlineExpired, KeyboardInterrupt) as cause:
        report["remote_execution_unknown"] = True
        error = APIError(
            "Evaluation was interrupted; Server computation may continue. Do not infer compatibility or retry automatically.",
            code="evaluation_timeout"
            if isinstance(cause, ReadDeadlineExpired)
            else "evaluation_interrupted",
        )
        error.data = report
        raise error from None
    except RecursionError:
        report["result"] = None
        if "results" in report:
            report["results"] = None
        error = APIError(
            "Evaluation response is too deeply nested to inspect safely.",
            code="evaluation_response_invalid",
        )
        error.data = report
        raise error from None
    except CLIError as error:
        if report["request_outcome"] != "succeeded":
            report["evaluation_requests"] = error.details.get(
                "evaluation_requests", report["evaluation_requests"]
            )
            report["request_outcome"] = error.details.get(
                "request_outcome",
                "unknown" if report["evaluation_requests"] else "not_sent",
            )
            report["remote_execution_unknown"] = error.details.get(
                "remote_execution_unknown", report["request_outcome"] == "unknown"
            )
            if report["request_outcome"] == "succeeded":
                report["phase"] = "response_validation"
            elif not report["evaluation_requests"]:
                report["phase"] = "preflight"
        error.data = report
        raise
    return report


# Future ModelUpdate fields do not implicitly expand the reviewed ModelSpec input.
_SPEC_FIELDS = frozenset(
    {
        "source",
        "huggingface_repo_id",
        "huggingface_filename",
        "model_scope_model_id",
        "model_scope_file_path",
        "local_path",
        "name",
        "description",
        "meta",
        "replicas",
        "categories",
        "placement_strategy",
        "cpu_offloading",
        "distributed_inference_across_workers",
        "worker_selector",
        "gpu_selector",
        "gpu_type_selector",
        "backend",
        "backend_version",
        "backend_parameters",
        "image_name",
        "run_command",
        "env",
        "restart_on_error",
        "scaling_schedule",
        "distributable",
        "extended_kv_cache",
        "speculative_config",
        "generic_proxy",
        "native_anthropic_api",
        "lora_list",
        "quantization",
        "mode",
        "gpu_filters",
    }
)
_SOURCE_FIELDS = {
    "huggingface": "huggingface_repo_id",
    "model_scope": "model_scope_model_id",
    "local_path": "local_path",
}
_REQUIRED_RESULT_FIELDS = frozenset(
    {
        "compatible",
        "compatibility_messages",
        "scheduling_messages",
        "default_spec",
        "resource_claim",
        "resource_claim_by_cluster_id",
        "error",
        "error_message",
    }
)
_OPTIONAL_RESULT_FIELDS = frozenset(
    {
        "role_resource_claims",
        "role_resource_claims_by_cluster_id",
        "role_resource_demands_by_cluster_id",
    }
)
_RESULT_FIELDS = _REQUIRED_RESULT_FIELDS | _OPTIONAL_RESULT_FIELDS


def _contains_credential_url(value: Any) -> bool:
    if isinstance(value, str):
        return has_credential_url(value)
    if isinstance(value, dict):
        return any(
            _contains_credential_url(key) or _contains_credential_url(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_credential_url(item) for item in value)
    return False


def _validate_evaluation_spec(spec: dict[str, Any]) -> None:
    """Validate one model specification entry against the reviewable evaluation contract."""
    unknown = set(spec) - _SPEC_FIELDS - NEUTRAL_FIELDS.keys()
    if unknown:
        raise ValidationError(
            "Evaluation includes server-owned or unreviewed fields.",
            details={"fields": sorted(unknown)},
        )
    source = spec.get("source")
    if not isinstance(source, str) or source not in _SOURCE_FIELDS:
        raise ValidationError(
            "Use a concrete native model source, not a Catalog set or an inferred source."
        )
    reference = spec.get(_SOURCE_FIELDS[source])
    if not isinstance(reference, str) or not reference.strip():
        raise ValidationError("The selected source requires its exact model reference.")
    if any(
        spec.get(field) is not None
        for other, field in _SOURCE_FIELDS.items()
        if other != source
    ):
        raise ValidationError("Evaluation cannot mix model source identities.")
    if source == "local_path" and not reference.startswith("/"):
        raise ValidationError("Evaluation requires an absolute Worker model path.")
    for field in ("name", "description", "quantization", "mode"):
        if spec.get(field) is not None and not isinstance(spec[field], str):
            raise ValidationError(
                "Evaluation label fields must be strings or null.",
                details={"field": field},
            )
    environment = spec.get("env")
    if environment_issue(environment) is not None:
        raise ValidationError(
            "Environment settings are outside this reviewable input contract; use supported non-secret process settings.",
            details={"reason": "evaluation_environment_unsupported"},
        )
    # Reuse structural field validation; its normalized return must never replace
    # the exact specification sent by the caller. Server chooses all defaults.
    validate_model_update_request(
        {
            key: value
            for key, value in spec.items()
            if (key in MODEL_UPDATE_SCHEMA or key in NEUTRAL_FIELDS)
            and key not in {"name", "description", "roles", "disaggregation", "gather"}
        }
    )
    _validate_group_spec(spec)
    filters = spec.get("gpu_filters")
    if filters is not None:
        if not isinstance(filters, dict) or set(filters) - {
            "vendor",
            "vendor_variant",
            "compute_capability",
        }:
            raise ValidationError("gpu_filters contains unreviewed fields.")
        for key, value in filters.items():
            if (
                value is not None
                and not isinstance(value, str)
                and not (
                    key != "compute_capability"
                    and isinstance(value, list)
                    and all(isinstance(item, str) for item in value)
                )
            ):
                raise ValidationError(
                    "Invalid GPU filter input.", details={"field": key}
                )
    try:
        sensitive = (
            spec.get("run_command")
            or redact_sensitive_fields(spec) != spec
            or object_contains_secrets(spec)
            or _contains_credential_url(spec)
            or has_credential_arguments(spec.get("backend_parameters"))
        )
    except (ValueError, TypeError, RecursionError):
        raise ValidationError(
            "Evaluation input must contain finite JSON values."
        ) from None
    if sensitive:
        raise ValidationError(
            "This evaluation input cannot safely represent credential-bearing configuration.",
            details={"reason": "evaluation_sensitive_input"},
        )


def validate_evaluation_request(
    request: Any, *, allow_multiple_specs: bool = False
) -> None:
    """Validate representable input, not compatibility, placement or backend choice."""
    if (
        not isinstance(request, dict)
        or set(request) != {"cluster_id", "model_specs"}
        or type(request["cluster_id"]) is not int
        or request["cluster_id"] <= 0
    ):
        raise ValidationError(
            "Evaluation requires one positive cluster_id and model_specs.",
            details={"reason": "evaluation_spec_invalid"},
        )
    specs = request["model_specs"]
    if not isinstance(specs, list) or not specs:
        raise ValidationError(
            "Evaluation requires at least one non-empty model specification."
            if allow_multiple_specs
            else "Evaluation requires exactly one non-empty model specification.",
            details={"reason": "evaluation_spec_invalid"},
        )
    if not allow_multiple_specs and len(specs) != 1:
        raise ValidationError(
            "Evaluation requires exactly one non-empty model specification.",
            details={"reason": "evaluation_spec_invalid"},
        )
    if allow_multiple_specs and len(specs) > MAX_EVALUATION_SPECS:
        raise ValidationError(
            f"Evaluation accepts at most {MAX_EVALUATION_SPECS} model specifications per request.",
            details={
                "reason": "evaluation_spec_count_exceeded",
                "spec_count": len(specs),
                "max_specs": MAX_EVALUATION_SPECS,
            },
        )
    if any(not isinstance(spec, dict) or not spec for spec in specs):
        raise ValidationError(
            "Evaluation requires non-empty model specification objects."
            if allow_multiple_specs
            else "Evaluation requires exactly one non-empty model specification.",
            details={"reason": "evaluation_spec_invalid"},
        )
    for spec in specs:
        _validate_evaluation_spec(spec)
    try:
        size = len(json.dumps(request, allow_nan=False).encode("utf-8"))
    except (ValueError, TypeError, RecursionError):
        raise ValidationError(
            "Evaluation input must contain finite JSON values."
        ) from None
    if size > 1_000_000:
        raise ValidationError("Evaluation input exceeds 1000000 bytes.")


def _validate_group_spec(spec: dict[str, Any]) -> None:
    roles = spec.get("roles")
    if roles is None:
        if spec.get("disaggregation") is not None or spec.get("gather") is not None:
            raise ValidationError("Role placement requires explicit roles.")
        return
    if not isinstance(roles, list) or not 1 <= len(roles) <= 3:
        raise ValidationError("Declare one to three explicit deployment roles.")
    fields = {
        "name",
        "replicas",
        "backend",
        "backend_version",
        "image_name",
        "run_command",
        "backend_parameters",
        "env",
        "gpu_selector",
        "worker_selector",
        "gpu_type_selector",
        "extended_kv_cache",
        "speculative_config",
        "lora_list",
        "dependencies",
        "resources",
    }
    names = []
    for role in roles:
        if (
            not isinstance(role, dict)
            or set(role) - fields
            or not isinstance(role.get("name"), str)
            or role.get("name") not in {"prefill", "decode", "router"}
        ):
            raise ValidationError("Role fields or name are not supported.")
        names.append(role["name"])
        if type(role.get("replicas", 1)) is not int or role.get("replicas", 1) < 1:
            raise ValidationError("Role replicas must be positive integers.")
        if role.get("run_command") or has_credential_arguments(
            role.get("backend_parameters")
        ):
            raise ValidationError(
                "Credential-bearing or opaque role configuration cannot be evaluated.",
                details={"reason": "evaluation_sensitive_input"},
            )
        if environment_issue(role.get("env")) is not None:
            raise ValidationError(
                "Role environment must map usable names to single-line strings.",
                details={"reason": "evaluation_environment_unsupported"},
            )
        local = {
            key: value
            for key, value in role.items()
            if key in MODEL_UPDATE_SCHEMA and key != "name"
        }
        if local:
            validate_model_update_request(local)
    if len(set(names)) != len(names) or spec.get("replicas", 1) not in (0, 1):
        raise ValidationError("Roles must be unique and model replicas must be 0 or 1.")


def validate_group_server_schema(document: dict, request: dict) -> None:
    """Check group fields against the actual request schema before assessment."""
    from .model_update_schema import field_schema

    role_specs = [spec for spec in request["model_specs"] if spec.get("roles")]
    if not role_specs:
        return
    try:
        schema = document["paths"]["/v2/model-evaluations"]["post"]["requestBody"][
            "content"
        ]["application/json"]["schema"]
        normalized = field_schema(schema, document)
        array = normalized["properties"]["model_specs"]
        array = array.get("anyOf", [array])[0]
        properties = array["items"]["properties"]
    except (KeyError, TypeError):
        raise ValidationError(
            "Server does not declare a supported group assessment request.",
            details={"reason": "group_schema_unavailable"},
        ) from None
    for spec in role_specs:
        validate_group_properties(document, spec, properties)


def validate_group_properties(document: dict, spec: dict, properties: dict) -> None:
    """Require declared group fields and reject fields Server would silently ignore."""
    from .model_update_schema import field_schema, validate_patch_value

    for field in ("roles", "disaggregation", "gather"):
        if field not in spec:
            continue
        if field not in properties:
            raise ValidationError(
                "Server does not support the requested group field.",
                details={"field": field},
            )
        schema = field_schema(properties[field], document)
        validate_patch_value(field, spec[field], schema)
        member = next(
            (
                part
                for part in schema.get("anyOf", [schema])
                if isinstance(part, dict) and part.get("type") in {"array", "object"}
            ),
            None,
        )
        if spec[field] is None:
            continue
        if member is None:
            raise ValidationError("Group request shape is not declared by Server.")
        if field == "roles":
            declared = member.get("items", {}).get("properties", {})
            members = spec[field]
            unknown = set().union(*(set(role) - set(declared) for role in members))
        else:
            unknown = set(spec[field]) - set(member.get("properties", {}))
        if unknown:
            raise ValidationError(
                "Group input contains fields absent from Server schema.",
                details={"field": field, "fields": sorted(unknown)},
            )


def _public_environment(environment: Any) -> dict[str, str]:
    """Keep valid process settings and omit credential-bearing entries."""
    if not isinstance(environment, dict):
        return {}
    public = {}
    for key, value in environment.items():
        entry = {key: value}
        if environment_issue(entry) is not None:
            continue
        if redact_sensitive_fields(entry) != entry:
            continue
        if redact_url_credentials(entry, preserve_locations=True) != entry:
            continue
        public[key] = value
    return public


def _project_process_fields(
    public: dict, original: dict, *, preserve_locations: bool
) -> None:
    for field in ("env", "run_command"):
        if field in original and original[field] in (None, "", {}):
            public[field] = original[field]
    source_environment = original.get("env")
    environment = _public_environment(source_environment)
    if environment:
        public["env"] = scrub_inline_secrets(
            redact_url_credentials(environment, preserve_locations=preserve_locations),
            preserve_url_locations=True,
        )
    if isinstance(source_environment, dict) and len(environment) != len(
        source_environment
    ):
        public["env_omitted_fields"] = scrub_inline_secrets(
            redact_url_credentials(sorted(set(source_environment) - set(environment))),
            preserve_url_locations=True,
        )


def public_evaluation_result(result: dict, *, preserve_locations: bool = False) -> dict:
    """Remove opaque inputs and project locations for the selected consumer."""
    public = scrub_inline_secrets(
        redact_url_credentials(
            redact_sensitive_fields(result, drop_fields={"env", "run_command"}),
            preserve_locations=preserve_locations,
        ),
        preserve_url_locations=True,
    )
    original_roles = (
        (result.get("default_spec") or {}).get("roles")
        if isinstance(result.get("default_spec"), dict)
        else None
    )
    public_roles = (
        (public.get("default_spec") or {}).get("roles")
        if isinstance(public.get("default_spec"), dict)
        else None
    )
    if isinstance(original_roles, list) and isinstance(public_roles, list):
        for original, cleaned in zip(original_roles, public_roles, strict=False):
            if isinstance(original, dict) and isinstance(cleaned, dict):
                _project_process_fields(
                    cleaned, original, preserve_locations=preserve_locations
                )
    default = public.get("default_spec")
    original_default = result.get("default_spec")
    if isinstance(default, dict) and isinstance(original_default, dict):
        _project_process_fields(
            default, original_default, preserve_locations=preserve_locations
        )
    if isinstance(default, dict) and has_credential_arguments(
        default.get("backend_parameters")
    ):
        default.pop("backend_parameters", None)
    return public


def validate_evaluation_result(result: dict, cluster_id: int) -> None:
    """Validate returned facts without filling Server defaults or deriving feasibility."""
    invalid = set(_REQUIRED_RESULT_FIELDS) - set(result)
    if type(result.get("compatible")) is not bool:
        invalid.add("compatible")
    if result.get("error") is not None and type(result["error"]) is not bool:
        invalid.add("error")
    if result.get("error_message") is not None and not isinstance(
        result["error_message"], str
    ):
        invalid.add("error_message")
    for field in ("compatibility_messages", "scheduling_messages"):
        value = result.get(field)
        if value is not None and (
            not isinstance(value, list)
            or any(not isinstance(item, str) for item in value)
        ):
            invalid.add(field)
    default = result.get("default_spec")
    if default is not None:
        source = default.get("source") if isinstance(default, dict) else None
        if not isinstance(source, str) or source not in _SOURCE_FIELDS:
            invalid.add("default_spec.source")
        else:
            reference = default.get(_SOURCE_FIELDS[source])
            if not isinstance(reference, str) or not reference.strip():
                invalid.add("default_spec.reference")
            try:
                validate_model_update_request(
                    {
                        key: value
                        for key, value in default.items()
                        if key in MODEL_UPDATE_SCHEMA
                        and key not in {"name", "description"}
                    }
                )
            except ValidationError:
                invalid.add("default_spec")

    def claim_valid(claim: Any) -> bool:
        return isinstance(claim, dict) and all(
            type(claim.get(field)) is int and claim[field] >= 0
            for field in ("ram", "vram")
        )

    def role_claim_valid(item: Any) -> bool:
        if not isinstance(item, dict):
            return False
        role = item.get("role")
        per_replica = item.get("per_replica")
        return (
            isinstance(role, str)
            and bool(role.strip())
            and all(
                type(item.get(field)) is int and item[field] >= 0
                for field in ("replicas", "ram", "vram")
            )
            and (per_replica is None or claim_valid(per_replica))
        )

    def role_demand_valid(item: Any) -> bool:
        return (
            role_claim_valid(item)
            and type(item.get("placeable")) is int
            and item["placeable"] >= 0
        )

    claim = result.get("resource_claim")
    if claim is not None and not claim_valid(claim):
        invalid.add("resource_claim")
    claims = result.get("resource_claim_by_cluster_id")
    if claims is not None and (
        not isinstance(claims, dict)
        or set(claims) - {str(cluster_id)}
        or any(not claim_valid(value) for value in claims.values())
    ):
        invalid.add("resource_claim_by_cluster_id")
    role_claims = result.get("role_resource_claims")
    if role_claims is not None and (
        not isinstance(role_claims, list)
        or any(not role_claim_valid(item) for item in role_claims)
    ):
        invalid.add("role_resource_claims")
    role_claims_by_cluster = result.get("role_resource_claims_by_cluster_id")
    if role_claims_by_cluster is not None and (
        not isinstance(role_claims_by_cluster, dict)
        or set(role_claims_by_cluster) - {str(cluster_id)}
        or any(
            not isinstance(items, list)
            or any(not role_claim_valid(item) for item in items)
            for items in role_claims_by_cluster.values()
        )
    ):
        invalid.add("role_resource_claims_by_cluster_id")
    role_demands_by_cluster = result.get("role_resource_demands_by_cluster_id")
    if role_demands_by_cluster is not None and (
        not isinstance(role_demands_by_cluster, dict)
        or set(role_demands_by_cluster) - {str(cluster_id)}
        or any(
            not isinstance(items, list)
            or any(not role_demand_valid(item) for item in items)
            for items in role_demands_by_cluster.values()
        )
    ):
        invalid.add("role_resource_demands_by_cluster_id")
    if result.get("error") is not True and result.get("error_message"):
        invalid.add("error_message")
    if invalid:
        raise APIError(
            "GPUStack returned incomplete or inconsistent evaluation fields.",
            code="evaluation_response_invalid",
            details={"fields": sorted(invalid)},
        )
