"""Private, versioned configuration snapshots for existing deployments."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import UserActionRequiredError, ValidationError
from ..core.file_input import read_record_bytes, write_private_file_atomic
from ..deploy.deployment_identity import build_deployment_identity
from ..resources.route_identity import resolve_route_identity
from .configuration_identity import (
    EXTERNAL_CONFIGURATION_FIELDS,
    PRESERVED_CONFIGURATION_FIELDS,
    SNAPSHOT_CONFIGURATION_FIELDS,
    configuration_digest,
    configuration_revision,
    project_configuration_revision,
)
from .configuration_schema import (
    read_configuration_schema,
    unmodeled_schema_fields,
    validate_schema_evidence,
)
from .model_update_payload import MODEL_UPDATE_SCHEMA

SNAPSHOT_VERSION = 3


def project_snapshot_configuration(
    model: dict[str, Any],
    *,
    schema: dict[str, Any] | None = None,
    preserve_environment: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    return project_configuration_revision(
        model,
        require_complete=True,
        schema=schema,
        preserve_environment=preserve_environment,
    )


def read_snapshot_target(
    client: Any,
    *,
    route_name: str | None,
    model_id: int | None,
    server_url: str,
    organization_id: str | None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Resolve the exact route membership, then read the untruncated model."""
    adapter = adapt_client(client)
    if route_name is None:
        if model_id is None:
            raise ValidationError(
                "Select a route or --model-id for snapshot creation.",
                details={"reason": "snapshot_target_missing"},
            )
        model_targets = adapter.list_items_json(
            "model_route_targets",
            resource_name="route targets",
            params={"model_id": model_id},
            paginate=True,
        )
        model_targets = [
            item for item in model_targets if item.get("model_id") == model_id
        ]
        route_ids = sorted(
            {
                item["route_id"]
                for item in model_targets
                if type(item.get("route_id")) is int
            }
        )
        if len(route_ids) != 1:
            raise UserActionRequiredError(
                "Select an explicit --route for this model.",
                details={"reason": "snapshot_route_ambiguous", "route_ids": route_ids},
            )
        route_record = adapter.get_item_json(
            "model_routes", route_ids[0], resource_name="route"
        )
        route_name = str(
            route_record.get("effective_name") or route_record.get("name") or ""
        ).strip()
        if not route_name:
            raise UserActionRequiredError(
                "Snapshot requires verified route identity.",
                details={"reason": "route_identity_unverified"},
            )
    route, warnings = resolve_route_identity(adapter, route_name)
    if not route["identity_verified"]:
        raise UserActionRequiredError(
            "Snapshot requires verified route identity.",
            details={"reason": "route_identity_unverified"},
        )
    targets = adapter.list_items_json(
        "model_route_targets",
        resource_name="route targets",
        params={"route_id": route["id"]},
        paginate=True,
    )
    targets = [item for item in targets if item.get("route_id") == route["id"]]
    model_ids = sorted(
        {item["model_id"] for item in targets if type(item.get("model_id")) is int}
    )
    ambiguous = len(targets) != 1 or any(
        item.get("fallback_status_codes") for item in targets
    )
    if model_id is None:
        if ambiguous or len(model_ids) != 1:
            raise UserActionRequiredError(
                "Select an explicit --model-id for this route.",
                details={"reason": "snapshot_target_ambiguous", "model_ids": model_ids},
            )
        model_id = model_ids[0]
    if model_id not in model_ids:
        raise ValidationError(
            "Selected model is not a target of this route.",
            details={"reason": "snapshot_target_mismatch"},
        )
    model = adapter.get_item_json("models", model_id, resource_name="model")
    if model.get("id") != model_id or type(model.get("cluster_id")) is not int:
        raise ValidationError(
            "Model response lacks the selected deployment identity.",
            details={"reason": "snapshot_identity_incomplete"},
        )
    identity = build_deployment_identity(
        model=model,
        route=route,
        targets=targets,
        server_url=server_url,
        organization_id=organization_id,
    )
    return model, identity, warnings


def create_snapshot(
    client: Any,
    *,
    route_name: str | None,
    model_id: int | None,
    server_url: str,
    organization_id: str | None,
    path: str,
    benchmark_result: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    destination = Path(path).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise ValidationError(
            "Snapshot already exists; choose a new path.",
            details={"reason": "snapshot_exists"},
        )
    model, identity, warnings = read_snapshot_target(
        client,
        route_name=route_name,
        model_id=model_id,
        server_url=server_url,
        organization_id=organization_id,
    )
    schema = read_configuration_schema(adapt_client(client))
    revision = configuration_revision(model, schema=schema, require_complete=True)
    configuration = revision["configuration"]
    revision_missing = revision["missing_fields"]
    revision_missing_reasons = revision["missing_field_reasons"]
    preserved_fields = sorted(
        field
        for field in revision_missing
        if revision_missing_reasons.get(field) == "preserved_current"
    )
    missing = sorted(set(revision_missing) - set(preserved_fields))
    missing_reasons = {field: revision_missing_reasons[field] for field in missing}
    snapshot = {
        "snapshot_version": SNAPSHOT_VERSION,
        "snapshot_id": f"snapshot-{uuid4().hex}",
        "created_at": datetime.now(UTC).isoformat(),
        "identity": identity,
        "configuration": configuration,
        "configuration_hash": configuration_digest(configuration),
        "missing_configuration_fields": missing,
        "missing_field_reasons": missing_reasons,
        "preserved_configuration_fields": preserved_fields,
        "empty_external_configuration_fields": sorted(
            field
            for field in EXTERNAL_CONFIGURATION_FIELDS - PRESERVED_CONFIGURATION_FIELDS
            if field not in configuration
            and field in model
            and model[field] in (None, {}, "")
        ),
        "configuration_revision": revision,
        "not_applicable_configuration_fields": revision.get(
            "not_applicable_fields", []
        ),
        "restoration_complete": not missing,
        "benchmark_result": str(Path(benchmark_result).expanduser().absolute())
        if benchmark_result
        else None,
    }
    snapshot["snapshot_hash"] = configuration_digest(snapshot)
    validate_snapshot(snapshot)
    try:
        serialized = (
            json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    except (ValueError, TypeError) as exc:
        raise ValidationError(
            "Unable to finish writing snapshot.",
            details={"reason": "snapshot_write_failed"},
        ) from exc
    write_private_file_atomic(
        destination,
        serialized,
        label="snapshot",
        exists_reason="snapshot_write_failed",
        unavailable_reason="snapshot_write_failed",
        unsafe_reason="snapshot_write_failed",
        invalid_path_reason="snapshot_write_failed",
    )
    assessment = restoration_assessment(snapshot)
    if assessment["blockers"]:
        warnings = [
            *warnings,
            {
                "code": "snapshot_not_restorable",
                "message": "Snapshot saved for inspection, but automatic restoration is blocked.",
                "details": {"fields": missing},
            },
        ]
    return {
        "snapshot": snapshot,
        "snapshot_file": str(destination),
        "restoration": assessment,
        "remote_write": False,
    }, warnings


def restoration_assessment(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Explain recovery blockers without exposing values or weakening checks."""
    actions = {
        "unavailable": "Check model-read and OpenAPI permissions, then create a fresh snapshot.",
        "invalid_backend_parameters": "Backend parameter encoding or values violate the bounded serialization contract; inspect the protected original configuration.",
        "unsafe_value": "This parameter set is not replayable under the safe snapshot policy; retain its protected source configuration for manual recovery.",
        "external_dependency": "Retain the original external configuration in its protected source; automatic full restoration is unavailable.",
        "invalid_environment": "Environment values must be single-line strings; names must be nonempty and contain no equals sign, newline or NUL. Inspect the private source; do not drop the field.",
        "redacted_secret": "Retain the original secret in its protected source; never replay a redacted placeholder.",
        "schema_conflict": "The model response contradicts its schema; resolve the server capability mismatch before replanning.",
        "unsupported_server_field": "This server exposes a writable setting unknown to the CLI; add a reviewed field policy before automatic restoration.",
    }
    reasons = snapshot.get("missing_field_reasons", {})
    blockers = [
        {
            "field": field,
            "reason": reasons.get(field, "unavailable"),
            "action": actions.get(
                reasons.get(field, "unavailable"), actions["unavailable"]
            ),
        }
        for field in snapshot["missing_configuration_fields"]
    ]
    return {
        "status": "blocked" if blockers else "plan_available",
        "blockers": blockers,
        "not_applicable_fields": snapshot.get(
            "not_applicable_configuration_fields", []
        ),
        "preserved_fields": snapshot.get("preserved_configuration_fields", []),
        "requires_fresh_observation": True,
    }


def load_snapshot(path: str) -> dict[str, Any]:
    try:
        raw = read_record_bytes(path, require_private=True)
        snapshot = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValidationError(
            "Unable to read snapshot JSON.", details={"reason": "snapshot_read_failed"}
        ) from exc
    validate_snapshot(snapshot)
    return snapshot


def validate_snapshot(snapshot: Any) -> None:
    def invalid(reason: str) -> None:
        raise ValidationError(
            "Snapshot is invalid; no restoration plan was generated.",
            details={"reason": reason},
        )

    if (
        not isinstance(snapshot, dict)
        or type(snapshot.get("snapshot_version")) is not int
        or snapshot["snapshot_version"] not in {1, 2, SNAPSHOT_VERSION}
    ):
        invalid("unsupported_snapshot_version")
    required = {
        "snapshot_version",
        "snapshot_id",
        "created_at",
        "identity",
        "configuration",
        "configuration_hash",
        "missing_configuration_fields",
        "restoration_complete",
        "benchmark_result",
        "snapshot_hash",
    }
    allowed = required | {
        "missing_field_reasons",
        "configuration_revision",
        "preserved_configuration_fields",
        "empty_external_configuration_fields",
    }
    if snapshot["snapshot_version"] in {2, 3}:
        allowed.add("not_applicable_configuration_fields")
    if not required <= set(snapshot) or not set(snapshot) <= allowed:
        invalid("snapshot_structure_invalid")
    if not isinstance(snapshot["snapshot_id"], str) or not re.fullmatch(
        r"snapshot-[0-9a-f]{32}", snapshot["snapshot_id"]
    ):
        invalid("snapshot_identity_invalid")
    try:
        timestamp = datetime.fromisoformat(snapshot["created_at"])
        if timestamp.tzinfo is None:
            invalid("snapshot_timestamp_invalid")
    except (ValueError, TypeError):
        invalid("snapshot_timestamp_invalid")
    identity = snapshot["identity"]
    if (
        not isinstance(identity, dict)
        or any(
            type(identity.get(field)) is not int
            for field in ("model_id", "route_id", "cluster_id")
        )
        or not identity.get("server_url")
    ):
        invalid("snapshot_identity_invalid")
    configuration = snapshot["configuration"]
    if (
        not isinstance(configuration, dict)
        or not configuration
        or not set(configuration) <= SNAPSHOT_CONFIGURATION_FIELDS
        or (snapshot["snapshot_version"] < 3 and "env" in configuration)
    ):
        invalid("snapshot_configuration_invalid")
    evidence_revision = snapshot.get("configuration_revision")
    capability = (
        evidence_revision.get("schema_evidence")
        if isinstance(evidence_revision, dict)
        else None
    )
    if capability is not None:
        validate_schema_evidence(capability, server_url=identity["server_url"])
    unmodeled = unmodeled_schema_fields(capability)
    missing_fields = snapshot["missing_configuration_fields"]
    if (
        not isinstance(missing_fields, list)
        or any(
            not isinstance(field, str)
            or (
                field not in SNAPSHOT_CONFIGURATION_FIELDS
                and field not in MODEL_UPDATE_SCHEMA
                and field not in unmodeled
            )
            for field in missing_fields
        )
        or type(snapshot["restoration_complete"]) is not bool
        or snapshot["restoration_complete"] != (not missing_fields)
    ):
        invalid("snapshot_dependencies_invalid")
    missing_reasons = snapshot.get(
        "missing_field_reasons",
        {field: "unavailable" for field in missing_fields},
    )
    if (
        not isinstance(missing_reasons, dict)
        or set(missing_reasons) != set(missing_fields)
        or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in missing_reasons.items()
        )
    ):
        invalid("snapshot_dependencies_invalid")
    preserved_fields = snapshot.get("preserved_configuration_fields", [])
    if not isinstance(preserved_fields, list) or any(
        not isinstance(field, str)
        or field not in PRESERVED_CONFIGURATION_FIELDS
        or field in missing_fields
        for field in preserved_fields
    ):
        invalid("snapshot_dependencies_invalid")
    revision = snapshot.get("configuration_revision")
    if revision is not None:
        if (
            not isinstance(revision, dict)
            or type(revision.get("version")) is not int
            or revision.get("version") not in {1, 2, 3}
        ):
            invalid("snapshot_configuration_revision_invalid")
        if (
            revision.get("hash") != snapshot["configuration_hash"]
            or revision.get("configuration") != configuration
        ):
            invalid("snapshot_configuration_revision_invalid")
        revision_missing_fields = revision.get("missing_fields")
        revision_missing_reasons = revision.get("missing_field_reasons")
        if (
            not isinstance(revision_missing_fields, list)
            or not isinstance(revision_missing_reasons, dict)
            or set(missing_fields) - set(revision_missing_fields)
            or any(
                revision_missing_reasons.get(field) != reason
                for field, reason in missing_reasons.items()
            )
            or any(
                revision_missing_reasons.get(field) != "preserved_current"
                for field in preserved_fields
            )
        ):
            invalid("snapshot_configuration_revision_invalid")
    # Empty external settings are evidence, not replayable configuration. Do not
    # infer emptiness from an omitted field in an older or partial snapshot.
    empty_external = snapshot.get("empty_external_configuration_fields", [])
    if (
        not isinstance(empty_external, list)
        or any(not isinstance(field, str) for field in empty_external)
        or len(empty_external) != len(set(empty_external))
        or not set(empty_external)
        <= EXTERNAL_CONFIGURATION_FIELDS - PRESERVED_CONFIGURATION_FIELDS
        or set(empty_external) & set(missing_fields)
        or (
            revision is not None
            and set(empty_external) & set(revision["missing_fields"])
        )
    ):
        invalid("snapshot_dependencies_invalid")
    schema = revision.get("schema_evidence") if revision is not None else None
    absent = snapshot.get("not_applicable_configuration_fields", [])
    if not isinstance(absent, list) or any(
        not isinstance(field, str) for field in absent
    ):
        invalid("snapshot_dependencies_invalid")
    if absent or (
        revision is not None
        and (
            revision.get("version") == 2
            or (revision.get("version") == 3 and schema is not None)
        )
    ):
        if not isinstance(revision, dict):
            invalid("snapshot_configuration_revision_invalid")
        validate_schema_evidence(schema, server_url=identity["server_url"])
        if (
            snapshot["snapshot_version"] not in {2, 3}
            or not isinstance(revision, dict)
            or revision.get("version") not in {2, 3}
            or absent != revision.get("not_applicable_fields")
            or not set(absent) <= set(schema["not_applicable_fields"])
            or set(absent) & (set(configuration) | set(missing_fields))
            or set(empty_external) != set(revision.get("empty_external_fields", []))
        ):
            invalid("snapshot_dependencies_invalid")
        if set(revision_missing_fields) != set(missing_fields) | set(preserved_fields):
            invalid("snapshot_configuration_revision_invalid")
    elif schema is not None:
        invalid("snapshot_configuration_revision_invalid")
    projected, projected_missing = project_snapshot_configuration(
        {**configuration, **dict.fromkeys(empty_external)},
        schema=schema,
        preserve_environment=snapshot["snapshot_version"] >= 3,
    )
    projected_blocking = {
        field
        for field in projected_missing
        if field not in PRESERVED_CONFIGURATION_FIELDS and field not in absent
    }
    if projected != configuration or not projected_blocking.issubset(missing_fields):
        invalid("snapshot_configuration_unsafe")
    if not {"name", "source"} <= configuration.keys():
        invalid("snapshot_configuration_incomplete")
    if snapshot["benchmark_result"] is not None and not isinstance(
        snapshot["benchmark_result"], str
    ):
        invalid("snapshot_reference_invalid")
    if snapshot["configuration_hash"] != configuration_digest(configuration):
        invalid("snapshot_configuration_hash_mismatch")
    if snapshot["snapshot_hash"] != configuration_digest(
        {key: value for key, value in snapshot.items() if key != "snapshot_hash"}
    ):
        invalid("snapshot_hash_mismatch")
