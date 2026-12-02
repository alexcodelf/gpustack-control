"""Model update request contract and safe GPUStack payload projection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any

from ..core.errors import APIError, DependencyError, ValidationError
from ..core.value_utils import get_field, jsonable, string_or_none
from ..deploy.creation_verification import (
    expected_model_configuration,
    model_field_matches,
)
from ..resources.catalog_reference import project_catalog_model_create_fields
from .model_update_schema import (
    field_schema,
    is_read_only,
    model_update_properties,
    validate_patch_value,
)
from .reviewed_compatibility import NEUTRAL_FIELDS, neutral_value, reviewed_property


class _Unset:
    def __repr__(self) -> str:  # pragma: no cover - diagnostic only
        return "UNSET"


UNSET = _Unset()

MODEL_UPDATE_PROTECTED_FIELDS = frozenset(
    {
        "id",
        "owner_principal_id",
        "ready_replicas",
        "created_at",
        "updated_at",
        "has_stale_lora_instances",
        "state",
        "state_message",
        "role_status",
        "stale",
        "degradations",
        "restarting_since",
        "deleted_at",
    }
)

# These fields are present in newer GPUStack model representations but are not
# writable on every ModelUpdate API version. Require an explicit server schema
# declaration before sending them.
# ``revision_history_limit`` first appears in Server v2.3.0, so an older Server
# must declare it before this CLI sends or predicts restoration for it.
MODEL_UPDATE_VERSION_GATED_FIELDS = frozenset(
    {"gpu_type_selector", "scaling_schedule", "revision_history_limit"}
)


@dataclass(frozen=True, slots=True)
class ModelUpdateField:
    kind: str
    nullable: bool = True
    choices: tuple[str, ...] = ()
    element_kind: str | None = None
    cli_flag: str | None = None
    cli_dest: str | None = None
    cli_json_kind: str | None = None
    source: str | None = None
    identity_role: str | None = None


@dataclass(frozen=True, slots=True)
class ModelUpdateRequest:
    """Explicit fields for one model update.

    ``values`` contains only fields the caller supplied. A value of ``None``
    therefore means an intentional JSON ``null`` rather than an omitted flag.
    """

    values: Mapping[str, Any] = dataclass_field(default_factory=dict)
    patch: Mapping[str, Any] = dataclass_field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.values, Mapping):
            raise ValidationError(
                "Model update request must be an object.",
                details={"field": "overrides"},
            )
        if not isinstance(self.patch, Mapping):
            raise ValidationError(
                "Model update patch must be an object.",
                details={"field": "patch"},
            )
        normalized_values = (
            validate_model_update_request(self.values) if self.values else {}
        )
        normalized_patch = validate_model_update_patch(self.patch)
        overlap = sorted(set(normalized_values).intersection(normalized_patch))
        if overlap:
            raise ValidationError(
                "Model update patch conflicts with explicit fields.",
                details={"fields": overlap},
            )
        merged = {**normalized_values, **normalized_patch}
        schedule = merged.get("scaling_schedule")
        schedule_enabled = (
            isinstance(schedule, dict) and schedule.get("enabled") is True
        )
        if schedule_enabled and "replicas" in merged:
            raise ValidationError(
                "The Server computes replicas from an enabled scaling schedule; "
                "disable the schedule before setting replicas explicitly.",
                details={
                    "reason": "replicas_managed_by_scaling_schedule",
                    "fields": ["replicas", "scaling_schedule"],
                },
            )
        if not normalized_values and not normalized_patch:
            raise ValidationError("Provide at least one model setting to update.")
        object.__setattr__(self, "values", normalized_values)
        object.__setattr__(self, "patch", normalized_patch)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.values)

    def patch_dict(self) -> dict[str, Any]:
        return dict(self.patch)

    def all_values(self) -> dict[str, Any]:
        return {**self.values, **self.patch}


@dataclass(frozen=True, slots=True)
class PreparedModelUpdate:
    """Validated payload and the fields whose round-trip must be verified."""

    payload: dict[str, Any]
    expected_fields: dict[str, Any]


MODEL_UPDATE_SCHEMA: dict[str, ModelUpdateField] = {
    "name": ModelUpdateField(
        "string", nullable=False, cli_flag="--new-name", cli_dest="update_name"
    ),
    "description": ModelUpdateField("string", cli_flag="--description"),
    "source": ModelUpdateField(
        "string",
        nullable=False,
        choices=("huggingface", "modelscope", "model_scope", "local_path"),
        cli_flag="--source",
    ),
    "replicas": ModelUpdateField(
        "int", nullable=False, cli_flag="--replicas", cli_dest="replicas"
    ),
    "categories": ModelUpdateField(
        "list",
        nullable=False,
        element_kind="string",
        cli_flag="--categories-json",
        cli_dest="categories_json",
        cli_json_kind="list",
    ),
    "meta": ModelUpdateField(
        "object",
        cli_flag="--meta-json",
        cli_dest="meta_json",
        cli_json_kind="object",
    ),
    "cpu_offloading": ModelUpdateField(
        "bool", cli_flag="--cpu-offloading", cli_dest="cpu_offloading"
    ),
    "backend": ModelUpdateField("string", cli_flag="--backend"),
    "backend_version": ModelUpdateField("string", cli_flag="--backend-version"),
    "backend_parameters": ModelUpdateField(
        "list",
        element_kind="string",
        cli_flag="--backend-parameters-json",
        cli_dest="backend_parameters_json",
        cli_json_kind="list",
    ),
    "cluster_id": ModelUpdateField("int", cli_flag="--cluster-id"),
    "placement_strategy": ModelUpdateField(
        "string",
        nullable=False,
        choices=("spread", "binpack"),
        cli_flag="--placement-strategy",
    ),
    "distributed_inference_across_workers": ModelUpdateField(
        "bool",
        cli_flag="--distributed-across-workers",
        cli_dest="distributed_inference_across_workers",
    ),
    "worker_selector": ModelUpdateField(
        "object",
        cli_flag="--worker-selector-json",
        cli_dest="worker_selector_json",
        cli_json_kind="object",
    ),
    "gpu_selector": ModelUpdateField(
        "object",
        cli_flag="--gpu-selector-json",
        cli_dest="gpu_selector_json",
        cli_json_kind="object",
    ),
    "gpu_type_selector": ModelUpdateField(
        "object",
        cli_flag="--gpu-type-selector-json",
        cli_dest="gpu_type_selector_json",
        cli_json_kind="object",
    ),
    "env": ModelUpdateField(
        "object", cli_flag="--env-json", cli_dest="env_json", cli_json_kind="object"
    ),
    "image_name": ModelUpdateField("string", cli_flag="--image-name"),
    "run_command": ModelUpdateField("string", cli_flag="--run-command"),
    "restart_on_error": ModelUpdateField(
        "bool", cli_flag="--restart-on-error", cli_dest="restart_on_error"
    ),
    "distributable": ModelUpdateField(
        "bool", cli_flag="--distributable", cli_dest="distributable"
    ),
    "extended_kv_cache": ModelUpdateField(
        "object",
        cli_flag="--extended-kv-cache-json",
        cli_dest="extended_kv_cache_json",
        cli_json_kind="object",
    ),
    "speculative_config": ModelUpdateField(
        "object",
        cli_flag="--speculative-config-json",
        cli_dest="speculative_config_json",
        cli_json_kind="object",
    ),
    "revision_history_limit": ModelUpdateField(
        "int",
        nullable=False,
        cli_flag="--revision-history-limit",
        cli_dest="revision_history_limit",
    ),
    "scaling_schedule": ModelUpdateField(
        "object",
        cli_flag="--scaling-schedule-json",
        cli_dest="scaling_schedule_json",
        cli_json_kind="object",
    ),
    "generic_proxy": ModelUpdateField(
        "bool", cli_flag="--generic-proxy", cli_dest="generic_proxy"
    ),
    "native_anthropic_api": ModelUpdateField(
        "bool",
        nullable=False,
        cli_flag="--native-anthropic-api",
        cli_dest="native_anthropic_api",
    ),
    "lora_list": ModelUpdateField(
        "list",
        element_kind="object",
        cli_flag="--lora-list-json",
        cli_dest="lora_list_json",
        cli_json_kind="list",
    ),
    "access_policy": ModelUpdateField(
        "string",
        nullable=False,
        choices=("public", "authed", "allowed_users", "allowed_principals"),
        cli_flag="--access-policy",
    ),
    "huggingface_repo_id": ModelUpdateField(
        "string",
        cli_flag="--huggingface-repo-id",
        source="huggingface",
        identity_role="required",
    ),
    "huggingface_filename": ModelUpdateField(
        "string",
        cli_flag="--huggingface-filename",
        source="huggingface",
        identity_role="optional",
    ),
    "model_scope_model_id": ModelUpdateField(
        "string",
        cli_flag="--model-scope-model-id",
        source="model_scope",
        identity_role="required",
    ),
    "model_scope_file_path": ModelUpdateField(
        "string",
        cli_flag="--model-scope-file-path",
        source="model_scope",
        identity_role="optional",
    ),
    "local_path": ModelUpdateField(
        "string", cli_flag="--local-path", source="local_path", identity_role="required"
    ),
}

MODEL_UPDATE_FIELDS = tuple(
    field for field, spec in MODEL_UPDATE_SCHEMA.items() if spec.identity_role is None
)
SOURCE_IDENTITY_FIELDS = tuple(
    field
    for field, spec in MODEL_UPDATE_SCHEMA.items()
    if spec.identity_role is not None
)
_SOURCE_FIELDS = set(SOURCE_IDENTITY_FIELDS)


def normalize_source(value: Any) -> str | None:
    source = string_or_none(value, coerce=True, allow_enum=True)
    if source == "modelscope":
        return "model_scope"
    return source


def validate_model_update_request(
    request: ModelUpdateRequest | Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and normalize a request before any remote lookup occurs."""

    if isinstance(request, ModelUpdateRequest):
        return request.as_dict()
    elif isinstance(request, Mapping):
        values = dict(request)
    else:
        raise ValidationError(
            "Model update request must be an object.",
            details={"field": "overrides"},
        )
    if not values:
        raise ValidationError(
            "Provide at least one model setting to update.",
            details={"options": list(MODEL_UPDATE_FIELDS)},
        )
    unknown = sorted(
        (
            field
            for field in values
            if field not in MODEL_UPDATE_SCHEMA and field not in NEUTRAL_FIELDS
        ),
        key=str,
    )
    if unknown:
        raise ValidationError(
            "Model update contains unsupported fields.",
            details={"fields": unknown},
        )

    normalized: dict[str, Any] = {}
    for field, value in values.items():
        if field in NEUTRAL_FIELDS:
            if not neutral_value(field, value):
                raise ValidationError(
                    "This workflow supports only the reviewed neutral value.",
                    details={"field": field, "reason": "unreviewed_field_value"},
                )
            normalized[field] = value
            continue
        if field in _SOURCE_FIELDS:
            _validate_identity(field, value)
            normalized[field] = value
            continue
        spec = MODEL_UPDATE_SCHEMA[field]
        if value is None:
            if not spec.nullable:
                raise ValidationError(
                    f"{field} cannot be null.", details={"field": field}
                )
            normalized[field] = None
            continue
        _validate_value(field, value, spec)
        if field == "source":
            normalized[field] = normalize_source(value)
        elif field == "gpu_selector":
            selector = {key: item for key, item in value.items() if item is not None}
            normalized[field] = selector or None
        elif field == "lora_list":
            normalized[field] = _normalize_lora_list(value)
        else:
            normalized[field] = value
    return normalized


def validate_model_update_server_capabilities(
    fields: set[str] | frozenset[str],
    *,
    openapi_document: Mapping[str, Any],
) -> None:
    """Require version-gated fields to be writable in the server schema."""

    requested = sorted(
        set(fields).intersection(
            MODEL_UPDATE_VERSION_GATED_FIELDS | NEUTRAL_FIELDS.keys()
        )
    )
    if not requested:
        return
    _, properties = model_update_properties(openapi_document)
    unsupported = [field for field in requested if field not in properties]
    if unsupported:
        raise DependencyError(
            "GPUStack does not support the requested model update fields.",
            details={
                "reason": "model_update_fields_unsupported",
                "fields": unsupported,
            },
        )
    read_only = [
        field
        for field in requested
        if is_read_only(field_schema(properties[field], openapi_document))
    ]
    if read_only:
        raise DependencyError(
            "GPUStack declares the requested model update fields read-only.",
            details={
                "reason": "model_update_fields_read_only",
                "fields": read_only,
            },
        )
    unreviewed = [
        field
        for field in requested
        if field in NEUTRAL_FIELDS and not reviewed_property(field, properties[field])
    ]
    if unreviewed:
        raise DependencyError(
            "Server field definitions do not match the reviewed compatibility policy.",
            details={"reason": "unreviewed_field_schema", "fields": unreviewed},
        )


def validate_model_update_patch(
    patch: Mapping[str, Any],
    *,
    openapi_document: Mapping[str, Any] | None = None,
    require_openapi: bool = False,
) -> dict[str, Any]:
    """Validate a sparse patch and protect the server-managed field surface.

    Local fields use the same value rules as explicit flags. Unknown fields are
    accepted only when a caller supplies the server schema and it declares them;
    GPUStack remains responsible for their full runtime semantics.
    """

    if not isinstance(patch, Mapping):
        raise ValidationError(
            "Model update patch must be a JSON object.",
            details={"field": "patch"},
        )
    values = dict(patch)
    invalid_keys = [
        repr(key) for key in values if not isinstance(key, str) or not key.strip()
    ]
    if invalid_keys:
        raise ValidationError(
            "Model update patch keys must be non-empty strings.",
            details={"field": "patch"},
        )
    protected = sorted(set(values).intersection(MODEL_UPDATE_PROTECTED_FIELDS))
    if protected:
        raise ValidationError(
            "Model update patch contains server-managed fields.",
            details={"fields": protected},
        )

    normalized: dict[str, Any] = {}
    local_values = {
        field: value for field, value in values.items() if field in MODEL_UPDATE_SCHEMA
    }
    if local_values:
        normalized.update(validate_model_update_request(local_values))

    unknown = {
        field: value
        for field, value in values.items()
        if field not in MODEL_UPDATE_SCHEMA
    }
    if unknown:
        if openapi_document is None:
            if not require_openapi:
                normalized.update(unknown)
                return normalized
            raise DependencyError(
                "GPUStack OpenAPI schema is required to validate unknown model update fields.",
                details={"reason": "schema_unavailable", "fields": sorted(unknown)},
            )
        _, properties = model_update_properties(openapi_document)
        undeclared = sorted(field for field in unknown if field not in properties)
        if undeclared:
            raise ValidationError(
                "Model update patch contains fields unsupported by GPUStack.",
                details={"fields": undeclared},
            )
        for field, value in unknown.items():
            property_schema = field_schema(properties[field], openapi_document)
            if is_read_only(property_schema):
                raise ValidationError(
                    "Model update patch contains server-managed fields.",
                    details={"fields": [field]},
                )
            validate_patch_value(field, value, property_schema)
            normalized[field] = value
    return normalized


def validate_model_update_capabilities(
    adapter: Any, request: ModelUpdateRequest
) -> None:
    """Validate server-dependent fields before a model selector is resolved."""

    normalized = request.all_values()
    unknown_patch_fields = {
        field for field in request.patch_dict() if field not in MODEL_UPDATE_SCHEMA
    }
    version_gated_fields = set(normalized).intersection(
        MODEL_UPDATE_VERSION_GATED_FIELDS
        | (request.as_dict().keys() & NEUTRAL_FIELDS.keys())
    )
    nested_schema_fields = {
        field
        for field, additions in (
            ("extended_kv_cache", {"mode", "cache_service_id"}),
            ("scaling_schedule", {"paused"}),
        )
        if isinstance(normalized.get(field), dict)
        and additions.intersection(normalized[field])
    }
    schema_validated_fields = (
        unknown_patch_fields | version_gated_fields | nested_schema_fields
    )
    if schema_validated_fields:
        try:
            openapi_document = adapter.get_openapi_json()
        except DependencyError as exc:
            details = {
                "reason": "schema_unavailable",
                "fields": sorted(schema_validated_fields),
            }
            if exc.details:
                details["cause"] = exc.details
            raise DependencyError(
                "GPUStack OpenAPI schema is unavailable; model update fields cannot be validated.",
                details=details,
            ) from exc
        except APIError as exc:
            if exc.code != "remote_not_found":
                raise
            raise DependencyError(
                "GPUStack OpenAPI schema is unavailable; model update fields cannot be validated.",
                details={
                    "reason": "schema_unavailable",
                    "fields": sorted(schema_validated_fields),
                },
            ) from exc
        if unknown_patch_fields:
            validate_model_update_patch(
                {
                    field: value
                    for field, value in request.patch_dict().items()
                    if field in unknown_patch_fields
                },
                openapi_document=openapi_document,
                require_openapi=True,
            )
        if nested_schema_fields:
            _, properties = model_update_properties(openapi_document)
            for field in sorted(nested_schema_fields):
                if field not in properties:
                    raise DependencyError(
                        "GPUStack does not declare the requested model setting.",
                        details={
                            "reason": "model_update_fields_unsupported",
                            "fields": [field],
                        },
                    )
                schema = field_schema(properties[field], openapi_document)
                if is_read_only(schema):
                    raise DependencyError(
                        "GPUStack declares the requested model setting read-only.",
                        details={
                            "reason": "model_update_fields_read_only",
                            "fields": [field],
                        },
                    )
                validate_patch_value(field, normalized[field], schema)
                additions = (
                    {"mode", "cache_service_id"}
                    if field == "extended_kv_cache"
                    else {"paused"}
                )
                members = schema.get("anyOf", [schema])
                if not any(
                    isinstance(member, dict)
                    and additions.intersection(normalized[field])
                    <= set(member.get("properties", {}))
                    for member in members
                ):
                    raise DependencyError(
                        "GPUStack does not declare the requested nested model fields.",
                        details={
                            "reason": "model_update_fields_unsupported",
                            "fields": [field],
                        },
                    )
        validate_model_update_server_capabilities(
            version_gated_fields,
            openapi_document=openapi_document,
        )


def prepare_model_update(
    model: Any,
    request: ModelUpdateRequest,
) -> PreparedModelUpdate:
    """Build one sparse model update payload after capability validation."""

    payload = build_model_update_payload(model, overrides=request)
    values = request.all_values()
    stored_schedule = get_field(model, "scaling_schedule")
    if (
        "scaling_schedule" not in values
        and get_field(stored_schedule, "enabled") is True
        and "replicas" in values
        and values["replicas"] != get_field(model, "replicas")
    ):
        raise ValidationError(
            "The Server computes replicas from an enabled scaling schedule; "
            "disable the schedule before setting replicas explicitly.",
            details={
                "reason": "replicas_managed_by_scaling_schedule",
                "fields": ["replicas", "scaling_schedule"],
            },
        )
    expected = expected_model_configuration(payload)
    return PreparedModelUpdate(
        payload=payload,
        expected_fields={field: expected[field] for field in request.all_values()},
    )


def submit_model_update(
    adapter: Any, *, model_id: int, prepared: PreparedModelUpdate
) -> None:
    """Submit one prepared update exactly once; the caller classifies the outcome."""

    adapter.update_item_json(
        "models", model_id, prepared.payload, resource_name="model"
    )


def read_verified_model_update(
    adapter: Any, *, model_id: int, prepared: PreparedModelUpdate
) -> dict[str, Any]:
    """Read the accepted update back and require every requested field."""

    after = adapter.get_item_json("models", model_id, resource_name="model")
    verify_model_update_persistence(after, prepared, model_id=model_id)
    return after


def verify_model_update_persistence(
    model_after: Mapping[str, Any],
    prepared: PreparedModelUpdate,
    *,
    model_id: int | None = None,
) -> None:
    """Verify every explicit update; HTTP acceptance alone is not persistence."""

    not_persisted = sorted(
        field
        for field, expected in prepared.expected_fields.items()
        if field not in model_after
        or not model_field_matches(field, expected, model_after[field])
    )
    if not_persisted:
        details: dict[str, Any] = {
            "reason": "fields_not_persisted",
            "fields": not_persisted,
        }
        if model_id is not None:
            details["model_id"] = model_id
        raise DependencyError(
            "GPUStack accepted the model update but did not persist all requested fields.",
            details=details,
        )


def _validate_identity(field: str, value: Any) -> None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValidationError(
            f"{field} must be a non-empty string or null.",
            details={"field": field},
        )


def _validate_value(field: str, value: Any, spec: ModelUpdateField) -> None:
    if spec.kind == "string":
        if not isinstance(value, str):
            raise ValidationError(
                f"{field} must be a string.", details={"field": field}
            )
        if (not spec.nullable or field == "backend") and not value.strip():
            raise ValidationError(
                f"{field} must be a non-empty string.", details={"field": field}
            )
        if spec.choices and value not in spec.choices:
            raise ValidationError(
                f"{field} must be one of: {', '.join(spec.choices)}.",
                details={"field": field, "choices": list(spec.choices)},
            )
    elif spec.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValidationError(
                f"{field} must be an integer.", details={"field": field}
            )
        if field in {"replicas", "cluster_id", "revision_history_limit"} and value < 0:
            raise ValidationError(
                f"{field} must be zero or greater.", details={"field": field}
            )
    elif spec.kind == "bool":
        if not isinstance(value, bool):
            raise ValidationError(
                f"{field} must be a boolean or null.", details={"field": field}
            )
    elif spec.kind == "list":
        if not isinstance(value, list):
            raise ValidationError(
                f"{field} must be a JSON array or null.", details={"field": field}
            )
        for index, item in enumerate(value):
            if spec.element_kind == "string" and (
                not isinstance(item, str) or not item.strip()
            ):
                raise ValidationError(
                    f"{field}[{index}] must be a non-empty string.",
                    details={"field": field, "index": index},
                )
            if spec.element_kind == "object":
                if not isinstance(item, dict):
                    raise ValidationError(
                        f"{field}[{index}] must be an object.",
                        details={"field": field, "index": index},
                    )
                _validate_lora_entry(field, index, item)
    elif spec.kind == "object":
        if not isinstance(value, dict):
            raise ValidationError(
                f"{field} must be a JSON object or null.", details={"field": field}
            )
        _validate_object(field, value)


def _validate_lora_entry(field: str, index: int, item: dict[str, Any]) -> None:
    name = item.get("lora_name")
    if not isinstance(name, str) or not name.strip():
        raise ValidationError(
            f"{field}[{index}].lora_name must be a non-empty string.",
            details={"field": field, "index": index},
        )
    source = item.get("source", "huggingface")
    if not isinstance(source, str) or not source.strip():
        raise ValidationError(
            f"{field}[{index}].source must be a supported source string.",
            details={"field": f"{field}[{index}].source"},
        )
    if normalize_source(source) not in {"huggingface", "model_scope", "local_path"}:
        raise ValidationError(
            f"{field}[{index}].source is unsupported.",
            details={"field": f"{field}[{index}].source"},
        )
    for key in (
        "lora_repo_name",
        "huggingface_filename",
        "model_scope_file_path",
        "local_path",
    ):
        if key in item and item[key] is not None and not isinstance(item[key], str):
            raise ValidationError(
                f"{field}[{index}].{key} must be a string or null.",
                details={"field": f"{field}[{index}].{key}"},
            )


def _normalize_lora_list(value: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in value:
        copy = dict(item)
        if "source" in copy:
            copy["source"] = normalize_source(copy["source"])
        normalized.append(copy)
    return normalized


def _validate_object(field: str, value: dict[str, Any]) -> None:
    if field in {"env", "worker_selector"}:
        if not all(
            isinstance(key, str) and isinstance(item, str)
            for key, item in value.items()
        ):
            raise ValidationError(
                f"{field} must map strings to strings.", details={"field": field}
            )
    elif field == "gpu_selector":
        _validate_gpu_selector(value)
    elif field == "gpu_type_selector":
        _validate_gpu_type_selector(value)
    elif field == "speculative_config":
        try:
            project_catalog_model_create_fields({"speculative_config": value})
        except ValueError as exc:
            raise ValidationError(
                "Speculative config contains unsupported fields or value types.",
                details={"field": field},
            ) from exc
    elif field == "extended_kv_cache":
        _validate_extended_kv_cache(value)
    elif field == "scaling_schedule":
        _validate_scaling_schedule(value)


def _validate_gpu_selector(value: dict[str, Any]) -> None:
    allowed = {"gpu_ids", "gpus_per_replica"}
    if set(value) - allowed:
        raise ValidationError(
            "gpu_selector contains unsupported fields.",
            details={"field": "gpu_selector"},
        )
    ids = value.get("gpu_ids")
    if ids is not None and (
        not isinstance(ids, list)
        or any(not isinstance(item, str) or not item.strip() for item in ids)
    ):
        raise ValidationError(
            "gpu_selector.gpu_ids must be a string array.",
            details={"field": "gpu_selector.gpu_ids"},
        )
    count = value.get("gpus_per_replica")
    if count is not None and (isinstance(count, bool) or not isinstance(count, int)):
        raise ValidationError(
            "gpu_selector.gpus_per_replica must be an integer or null.",
            details={"field": "gpu_selector.gpus_per_replica"},
        )


def _validate_gpu_type_selector(value: dict[str, Any]) -> None:
    allowed = {
        "type",
        "accelerator_sliced_memory_percentage",
        "accelerator_sliced_cores_percentage",
        "accelerator_partitioned_profile",
    }
    if set(value) - allowed:
        raise ValidationError(
            "gpu_type_selector contains unsupported fields.",
            details={"field": "gpu_type_selector"},
        )
    if not isinstance(value.get("type"), str) or not value["type"].strip():
        raise ValidationError(
            "gpu_type_selector.type is required.",
            details={"field": "gpu_type_selector.type"},
        )
    for key in (
        "accelerator_sliced_memory_percentage",
        "accelerator_sliced_cores_percentage",
    ):
        item = value.get(key)
        if item is not None and (
            isinstance(item, bool) or not isinstance(item, int) or not 0 <= item <= 100
        ):
            raise ValidationError(
                f"{key} must be an integer from 0 to 100.",
                details={"field": f"gpu_type_selector.{key}"},
            )
    profile = value.get("accelerator_partitioned_profile")
    if profile is not None and not isinstance(profile, str):
        raise ValidationError(
            "accelerator_partitioned_profile must be a string or null.",
            details={"field": "gpu_type_selector.accelerator_partitioned_profile"},
        )
    if profile:
        if any(
            isinstance(value.get(key), int) and value[key] > 0
            for key in (
                "accelerator_sliced_memory_percentage",
                "accelerator_sliced_cores_percentage",
            )
        ):
            raise ValidationError(
                "gpu_type_selector partition profile cannot use slicing percentages.",
                details={"field": "gpu_type_selector"},
            )
        return

    memory = value.get("accelerator_sliced_memory_percentage")
    cores = value.get("accelerator_sliced_cores_percentage")
    memory_sliced = isinstance(memory, int) and memory > 0
    cores_sliced = isinstance(cores, int) and cores > 0
    if not memory_sliced and not cores_sliced:
        return
    if not memory_sliced:
        raise ValidationError(
            "accelerator_sliced_memory_percentage is required for a sliced request.",
            details={"field": "gpu_type_selector.accelerator_sliced_memory_percentage"},
        )
    if cores is not None and not cores_sliced:
        raise ValidationError(
            "accelerator_sliced_cores_percentage must be positive for a sliced request.",
            details={"field": "gpu_type_selector.accelerator_sliced_cores_percentage"},
        )


def _validate_extended_kv_cache(value: dict[str, Any]) -> None:
    allowed = {
        "enabled",
        "mode",
        "cache_service_id",
        "ram_ratio",
        "ram_size",
        "chunk_size",
    }
    if set(value) - allowed:
        raise ValidationError(
            "extended_kv_cache contains unsupported fields.",
            details={"field": "extended_kv_cache"},
        )
    if "enabled" in value and not isinstance(value["enabled"], bool):
        raise ValidationError(
            "extended_kv_cache.enabled must be boolean.",
            details={"field": "extended_kv_cache.enabled"},
        )
    if (
        "ram_ratio" in value
        and value["ram_ratio"] is not None
        and (
            isinstance(value["ram_ratio"], bool)
            or not isinstance(value["ram_ratio"], (int, float))
        )
    ):
        raise ValidationError(
            "ram_ratio must be numeric or null.",
            details={"field": "extended_kv_cache.ram_ratio"},
        )
    for key in ("ram_size", "chunk_size"):
        item = value.get(key)
        if item is not None and (isinstance(item, bool) or not isinstance(item, int)):
            raise ValidationError(
                f"{key} must be an integer or null.",
                details={"field": f"extended_kv_cache.{key}"},
            )
    mode = value.get("mode")
    if mode is not None and (
        not isinstance(mode, str) or mode not in {"local", "shared"}
    ):
        raise ValidationError(
            "extended_kv_cache.mode must be local or shared or null.",
            details={"field": "extended_kv_cache.mode"},
        )
    service_id = value.get("cache_service_id")
    if service_id is not None and (
        isinstance(service_id, bool)
        or not isinstance(service_id, int)
        or service_id <= 0
    ):
        raise ValidationError(
            "cache_service_id must be a positive integer or null.",
            details={"field": "extended_kv_cache.cache_service_id"},
        )
    if mode == "shared" and service_id is None:
        raise ValidationError(
            "A shared extended KV cache requires cache_service_id.",
            details={"field": "extended_kv_cache.cache_service_id"},
        )
    if value.get("enabled") is True and mode != "shared" and service_id is not None:
        raise ValidationError(
            "cache_service_id is only valid when extended_kv_cache.mode is shared.",
            details={"field": "extended_kv_cache.cache_service_id"},
        )


def _validate_scaling_schedule(value: dict[str, Any]) -> None:
    allowed = {"enabled", "paused", "baseline_replicas", "rules"}
    if "paused" in value and not isinstance(value["paused"], bool):
        raise ValidationError(
            "scaling_schedule.paused must be boolean.",
            details={"field": "scaling_schedule.paused"},
        )
    if set(value) - allowed:
        raise ValidationError(
            "scaling_schedule contains unsupported fields.",
            details={"field": "scaling_schedule"},
        )
    if "enabled" in value and not isinstance(value["enabled"], bool):
        raise ValidationError(
            "scaling_schedule.enabled must be boolean.",
            details={"field": "scaling_schedule.enabled"},
        )
    baseline = value.get("baseline_replicas")
    if baseline is not None and (
        isinstance(baseline, bool) or not isinstance(baseline, int) or baseline < 0
    ):
        raise ValidationError(
            "baseline_replicas must be a non-negative integer or null.",
            details={"field": "scaling_schedule.baseline_replicas"},
        )
    rules = value.get("rules", [])
    if not isinstance(rules, list) or any(not isinstance(rule, dict) for rule in rules):
        raise ValidationError(
            "scaling_schedule.rules must be an object array.",
            details={"field": "scaling_schedule.rules"},
        )
    if value.get("enabled"):
        if value.get("baseline_replicas") is None:
            raise ValidationError(
                "baseline_replicas is required when scaling schedule is enabled.",
                details={"field": "scaling_schedule.baseline_replicas"},
            )
        if not rules:
            raise ValidationError(
                "At least one rule is required when scaling schedule is enabled.",
                details={"field": "scaling_schedule.rules"},
            )
    for index, rule in enumerate(rules):
        if "start_cron" not in rule:
            if value.get("enabled"):
                raise ValidationError(
                    "start_cron is required for every enabled scaling rule.",
                    details={"field": f"scaling_schedule.rules[{index}].start_cron"},
                )
        elif not isinstance(rule["start_cron"], str):
            raise ValidationError(
                "start_cron must be a string.",
                details={"field": f"scaling_schedule.rules[{index}].start_cron"},
            )
        if value.get("enabled") and not rule.get("start_cron"):
            raise ValidationError(
                "start_cron is required for every enabled scaling rule.",
                details={"field": f"scaling_schedule.rules[{index}].start_cron"},
            )
        if "replicas" not in rule:
            raise ValidationError(
                "replicas is required for every scaling rule.",
                details={"field": f"scaling_schedule.rules[{index}].replicas"},
            )
        replicas = rule["replicas"]
        if isinstance(replicas, bool) or not isinstance(replicas, int) or replicas < 0:
            raise ValidationError(
                "replicas must be a non-negative integer.",
                details={"field": f"scaling_schedule.rules[{index}].replicas"},
            )
        duration_seconds = rule.get("duration_seconds")
        if duration_seconds is not None and (
            isinstance(duration_seconds, bool)
            or not isinstance(duration_seconds, int)
            or duration_seconds < 1
            or duration_seconds > 366 * 24 * 3600
        ):
            raise ValidationError(
                "duration_seconds must be a positive integer.",
                details={"field": f"scaling_schedule.rules[{index}].duration_seconds"},
            )

        if value.get("enabled") and not rule.get("duration_seconds"):
            raise ValidationError(
                "duration_seconds is required for every enabled scaling rule.",
                details={"field": f"scaling_schedule.rules[{index}].duration_seconds"},
            )
        if (
            "name" in rule
            and rule["name"] is not None
            and not isinstance(rule["name"], str)
        ):
            raise ValidationError(
                "rule name must be a string or null.",
                details={"field": f"scaling_schedule.rules[{index}].name"},
            )


def build_model_update_payload(
    model: Any,
    *,
    overrides: Mapping[str, Any] | ModelUpdateRequest | None = None,
) -> dict[str, Any]:
    """Construct a sparse, safe ``ModelUpdate`` payload."""

    if isinstance(overrides, ModelUpdateRequest):
        normalized = overrides.all_values()
    else:
        raw_overrides = dict(overrides or {})
        normalized = (
            validate_model_update_request(raw_overrides) if raw_overrides else {}
        )
    source = normalize_source(normalized.get("source", get_field(model, "source")))
    name = string_or_none(
        normalized.get("name", get_field(model, "name")),
        coerce=True,
        allow_enum=True,
    )
    if not name:
        raise ValidationError(
            "GPUStack model is missing required field name.", details={"field": "name"}
        )
    if source is None:
        raise ValidationError(
            "GPUStack model is missing required field source.",
            details={"field": "source"},
        )

    old_source = normalize_source(get_field(model, "source"))
    old_name = string_or_none(get_field(model, "name"), coerce=True, allow_enum=True)
    source_changed = "source" in normalized and source != old_source
    # GPUStack persists only fields present in ModelUpdate.model_fields_set.
    # Keep the request sparse so an update cannot overwrite changes made after
    # this snapshot was read.
    payload: dict[str, Any] = {"name": name, "source": source}

    # ModelUpdate's validator derives this field from its submitted backend.
    # Carry the observed value when the caller did not change it, otherwise a
    # runtime-only update can silently change the stored setting.
    distributed_field = "distributed_inference_across_workers"
    if distributed_field not in normalized:
        observed = get_field(model, distributed_field, UNSET)
        if observed is not UNSET:
            payload[distributed_field] = jsonable(observed)

    # `image_name` and `run_command` are sparse like every other optional field:
    # an update that does not name them leaves them off the request. Re-sending
    # one of the pair protects nothing the other does not, so the asymmetry of
    # carrying only `image_name` was removed rather than extended.

    # The update route clears custom runner fields when the submitted backend
    # is not Custom. Preserve that discriminator for existing custom models.
    if (
        "backend" not in normalized
        and string_or_none(get_field(model, "backend"), coerce=True, allow_enum=True)
        == "Custom"
        and (get_field(model, "run_command") or get_field(model, "image_name"))
    ):
        payload["backend"] = "Custom"

    # GPUStack stores LoRA names with the base model prefix. A rename must
    # carry the existing list once so the controller can rebase those names.
    if old_name and name != old_name and "lora_list" not in normalized:
        observed_lora_list = get_field(model, "lora_list", UNSET)
        if observed_lora_list is not UNSET and observed_lora_list is not None:
            payload["lora_list"] = jsonable(
                _rebase_lora_names(observed_lora_list, old_name)
            )

    source_required, source_optional = _source_identity_fields(source)
    provided_identity = _SOURCE_FIELDS.intersection(normalized)
    allowed_identity = set(source_required) | set(source_optional)
    invalid_identity = sorted(
        field
        for field in provided_identity - allowed_identity
        if normalized[field] is not None
    )
    if invalid_identity:
        raise ValidationError(
            "Source identity fields do not match the selected source.",
            details={"source": source, "fields": invalid_identity},
        )

    # A source switch must clear the identity fields persisted for the old
    # source. Omitting them leaves stale backend identity on GPUStack because
    # ModelUpdate only mutates fields included in the request.
    if source_changed and old_source is not None:
        old_required, old_optional = _source_identity_fields(old_source)
        for field in (*old_required, *old_optional):
            payload[field] = None

    for field in source_required:
        value = normalized.get(field, UNSET)
        if value is UNSET and not source_changed:
            value = get_field(model, field, UNSET)
        if value is UNSET or value is None or not str(value).strip():
            raise ValidationError(
                f"GPUStack model is missing required field {field}.",
                details={"field": field, "source": source},
            )
        payload[field] = jsonable(value)
    for field in source_optional:
        value = normalized.get(field, UNSET)
        if value is not UNSET:
            payload[field] = jsonable(value)

    for field, value in normalized.items():
        if field in SOURCE_IDENTITY_FIELDS:
            if field in source_required or field in source_optional or value is None:
                payload[field] = jsonable(value)
            continue
        payload[field] = jsonable(value)
    return payload


def _rebase_lora_names(value: Any, old_name: str) -> Any:
    if not isinstance(value, list):
        return value
    prefix = f"{old_name}:"
    rebased: list[Any] = []
    for item in value:
        if not isinstance(item, Mapping):
            rebased.append(item)
            continue
        entry = dict(item)
        lora_name = entry.get("lora_name")
        if isinstance(lora_name, str) and lora_name.startswith(prefix):
            entry["lora_name"] = lora_name[len(prefix) :]
        rebased.append(entry)
    return rebased


def _source_identity_fields(source: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    fields = tuple(
        (field, spec)
        for field, spec in MODEL_UPDATE_SCHEMA.items()
        if spec.source == source and spec.identity_role is not None
    )
    if not fields:
        raise ValidationError(
            "GPUStack model source is unsupported for update payload construction.",
            details={"source": source},
        )
    return (
        tuple(field for field, spec in fields if spec.identity_role == "required"),
        tuple(field for field, spec in fields if spec.identity_role == "optional"),
    )
