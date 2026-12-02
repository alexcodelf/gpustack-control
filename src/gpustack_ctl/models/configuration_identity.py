"""Canonical, redacted model configuration identity shared by read workflows."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from ..core.errors import ValidationError
from ..core.redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)
from ..core.value_utils import (
    get_field,
    jsonable,
)
from .configuration_policy import (
    backend_parameter_items,
    backend_parameters_issue,
    backend_parameters_replayable,
    environment_issue,
    metadata_replayable,
)
from .configuration_schema import unmodeled_schema_fields, validate_schema_evidence
from .model_update_payload import MODEL_UPDATE_SCHEMA, validate_model_update_request
from .reviewed_compatibility import NEUTRAL_FIELDS, neutral_value

# External values are not replayable by default. Meta has a narrowly reviewed
# exception below; empty meta keeps its legacy external-empty representation.
# Never put redacted placeholders into the revision hash.
EXTERNAL_CONFIGURATION_FIELDS = frozenset({"env", "run_command", "meta", "description"})
# These presentation-only fields are intentionally kept from the restore
# payload. Their absence is recorded for observability, but does not make a
# snapshot unusable; restore preserves the current value instead.
PRESERVED_CONFIGURATION_FIELDS = frozenset({"description"})
SNAPSHOT_CONFIGURATION_FIELDS = (
    (frozenset(MODEL_UPDATE_SCHEMA) - EXTERNAL_CONFIGURATION_FIELDS - {"access_policy"})
    | {"meta", "env"}
    | NEUTRAL_FIELDS.keys()
)
CONFIGURATION_REVISION_VERSION = 1

_MISSING = object()


def configuration_digest(value: Mapping[str, Any]) -> str:
    """Return the stable digest for one canonical configuration projection."""

    serialized = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def project_configuration_revision(
    model: Any,
    *,
    require_complete: bool = False,
    schema: dict[str, Any] | None = None,
    preserve_environment: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    """Project model settings into the revision shared by observation and restore.

    Read-only observations may receive partial records, so they retain the
    fields that are available and report invalid or non-replayable fields as
    missing. Snapshot creation passes ``require_complete=True`` to preserve its
    stricter validation contract.
    """

    values, missing, _reasons = project_configuration_details(
        model,
        require_complete=require_complete,
        schema=schema,
        preserve_environment=preserve_environment,
    )
    return values, missing


def project_configuration_details(
    model: Any,
    *,
    require_complete: bool = False,
    schema: dict[str, Any] | None = None,
    preserve_environment: bool = True,
) -> tuple[dict[str, Any], list[str], dict[str, str]]:
    """Return the canonical projection plus stable reasons for missing fields."""

    if schema is not None:
        validate_schema_evidence(schema)
    absent = set(schema["not_applicable_fields"]) if schema is not None else set()
    values: dict[str, Any] = {}
    missing: set[str] = set()
    reasons: dict[str, str] = {}

    def mark_missing(field: str, reason: str) -> None:
        missing.add(field)
        reasons[field] = reason

    for field in MODEL_UPDATE_SCHEMA:
        if field == "access_policy":
            # Access policy is intentionally outside the configuration
            # revision. It is a route authorization fact, not a replayable
            # model setting.
            continue
        value = get_field(model, field, _MISSING)
        if field in absent:
            mark_missing(
                field, "not_applicable" if value is _MISSING else "schema_conflict"
            )
            continue
        if value is _MISSING:
            # An omitted field is unavailable in this observation. Keep it
            # out of the canonical projection while recording that the digest
            # is only partial.
            mark_missing(
                field,
                "preserved_current"
                if field in PRESERVED_CONFIGURATION_FIELDS
                else "unavailable",
            )
            continue
        value = jsonable(value)
        if field in PRESERVED_CONFIGURATION_FIELDS:
            mark_missing(field, "preserved_current")
            continue
        if field == "meta":
            if value is None or value == {}:
                continue
            if not metadata_replayable(value):
                mark_missing(field, "external_dependency")
                continue
        elif field == "env" and preserve_environment:
            issue = environment_issue(value)
            if issue:
                mark_missing(field, issue)
                continue
        elif field in EXTERNAL_CONFIGURATION_FIELDS:
            if value:
                mark_missing(field, "external_dependency")
            continue
        if field == "backend_parameters":
            issue = backend_parameters_issue(value, get_field(model, "backend"))
            if issue:
                mark_missing(field, issue)
                continue
        redacted = redact_sensitive_fields(value)
        if (
            redacted != value
            or redact_url_credentials(value, preserve_locations=True) != value
            or scrub_inline_secrets(value, preserve_url_locations=True) != value
        ):
            mark_missing(field, "redacted_secret")
            continue
        values[field] = value

    extra_fields = unmodeled_schema_fields(schema) | {
        field
        for field in NEUTRAL_FIELDS
        if get_field(model, field, _MISSING) is not _MISSING
    }
    for field in extra_fields:
        value = get_field(model, field, _MISSING)
        if (
            schema is not None
            and field in schema.get("reviewed_fields", [])
            and neutral_value(field, value)
        ):
            values[field] = value
        else:
            mark_missing(field, "unsupported_server_field")
    if values:
        try:
            values = validate_model_update_request(values)
        except Exception:
            if require_complete:
                raise
    elif require_complete:
        # Reuse the model update validator's stable validation error for an
        # empty or otherwise incomplete configuration.
        validate_model_update_request(values)

    return values, sorted(missing), reasons


def _configured_max_model_len(configuration: Mapping[str, Any]) -> int | None:
    parameters = configuration.get("backend_parameters")
    if not isinstance(parameters, list):
        return None
    items = backend_parameter_items(parameters)
    if items is None:
        return None
    for name, argument in items:
        if name not in {"max-model-len", "context-length"} or argument is None:
            continue
        try:
            parsed = int(argument)
        except ValueError:
            return None
        return parsed if 0 < parsed <= 2**31 - 1 else None
    return None


def compare_configuration_revisions(
    expected: Any, observed: Any, *, allow_runtime_meta_sync: bool = False
) -> dict[str, Any]:
    """Compare complete evidence without mistaking equal partial hashes for proof.

    Return field names only: omitted secrets must not leak into mismatch reports.
    Presentation fields intentionally preserved during restore do not block proof.
    """
    for revision in (expected, observed):
        if (
            not isinstance(revision, Mapping)
            or type(revision.get("version")) is not int
            or revision.get("version") not in {1, 2, 3}
            or not isinstance(revision.get("configuration"), Mapping)
            or not isinstance(revision.get("missing_fields"), list)
            or any(not isinstance(field, str) for field in revision["missing_fields"])
            or not isinstance(revision.get("missing_field_reasons"), Mapping)
            or any(not isinstance(field, str) for field in revision["configuration"])
        ):
            return {"status": "unknown", "fields": ["configuration_revision"]}
        try:
            if revision.get("hash") != configuration_digest(revision["configuration"]):
                return {"status": "unknown", "fields": ["configuration_hash"]}
        except (ValueError, TypeError):
            return {"status": "unknown", "fields": ["configuration_hash"]}
        configuration = revision["configuration"]
        if any(
            not neutral_value(field, configuration[field])
            or field
            not in (revision.get("schema_evidence") or {}).get("reviewed_fields", [])
            for field in configuration.keys() & NEUTRAL_FIELDS.keys()
        ):
            return {"status": "unknown", "fields": ["configuration_policy"]}
        if (
            (
                # Unreviewed options stay comparable: their presence is exact
                # evidence even when startup cannot confirm which value took effect.
                "backend_parameters" in configuration
                and not backend_parameters_replayable(
                    configuration["backend_parameters"], configuration.get("backend")
                )
            )
            or (
                "meta" in configuration
                and not metadata_replayable(configuration["meta"])
            )
            or (
                "env" in configuration
                and (
                    revision["version"] != 3
                    or environment_issue(configuration["env"]) is not None
                )
            )
        ):
            return {"status": "unknown", "fields": ["configuration_policy"]}
        if revision["version"] == 2 or (
            revision["version"] == 3 and revision.get("schema_evidence") is not None
        ):
            try:
                validate_schema_evidence(revision.get("schema_evidence"))
                absent = revision.get("not_applicable_fields")
                empty = revision.get("empty_external_fields")
                if not isinstance(absent, list) or not isinstance(empty, list):
                    raise ValueError("missing evidence")
                if any(not isinstance(field, str) for field in [*absent, *empty]):
                    raise ValueError("invalid fields")
                if (
                    not set(absent)
                    <= set(revision["schema_evidence"]["not_applicable_fields"])
                    or not set(empty)
                    <= EXTERNAL_CONFIGURATION_FIELDS - PRESERVED_CONFIGURATION_FIELDS
                    or set(absent + empty)
                    & (set(revision["configuration"]) | set(revision["missing_fields"]))
                    or set(absent) & set(empty)
                    or set(revision["missing_field_reasons"])
                    != set(revision["missing_fields"])
                    or (set(MODEL_UPDATE_SCHEMA) - {"access_policy"})
                    | unmodeled_schema_fields(revision["schema_evidence"])
                    != (
                        set(revision["configuration"])
                        | set(revision["missing_fields"])
                        | set(absent)
                        | set(empty)
                    )
                ):
                    raise ValueError("inconsistent coverage")
                if (
                    absent != sorted(set(absent))
                    or empty != sorted(set(empty))
                    or set(revision["configuration"]) & set(revision["missing_fields"])
                ):
                    raise ValueError("overlapping coverage")
                if any(
                    reason == "preserved_current"
                    and field not in PRESERVED_CONFIGURATION_FIELDS
                    for field, reason in revision["missing_field_reasons"].items()
                ):
                    raise ValueError("invalid preservation")
            except (ValidationError, KeyError, TypeError, ValueError):
                return {"status": "unknown", "fields": ["configuration_schema"]}
    if expected.get("schema_evidence") != observed.get("schema_evidence"):
        return {"status": "unknown", "fields": ["configuration_schema"]}
    before, after = dict(expected["configuration"]), observed["configuration"]
    if allow_runtime_meta_sync and before.get("meta") != after.get("meta"):
        configured_len = _configured_max_model_len(before)
        if configured_len is not None and isinstance(after.get("meta"), Mapping):
            synced_meta = {
                **dict(before.get("meta") or {}),
                "max_model_len": configured_len,
            }
            if metadata_replayable(synced_meta) and after.get("meta") == synced_meta:
                before["meta"] = synced_meta
    mismatched = sorted(
        field for field in before.keys() & after.keys() if before[field] != after[field]
    )
    if mismatched:
        return {"status": "mismatched", "fields": mismatched}
    unavailable = set(before) ^ set(after)
    for revision in (expected, observed):
        unavailable.update(
            field
            for field in revision["missing_fields"]
            if revision["missing_field_reasons"].get(field) != "preserved_current"
        )
    return {
        "status": "unknown" if unavailable else "matched",
        "fields": sorted(unavailable),
    }


def configuration_revision_hash(model: Any) -> str:
    """Hash only the canonical configuration, never readiness or timestamps."""

    configuration, _missing = project_configuration_revision(model)
    return configuration_digest(configuration)


def configuration_revision(
    model: Any, *, schema: dict[str, Any] | None = None, require_complete: bool = False
) -> dict[str, Any]:
    """Return the shared, inspectable configuration revision projection.

    The digest intentionally covers only fields that are safe and available for
    comparison.  ``missing_fields`` keeps a matching digest from being treated
    as proof that two observations are equivalent when one omitted or redacted
    fields that the other observation exposed.
    """

    configuration, missing, reasons = project_configuration_details(
        model, schema=schema, require_complete=require_complete
    )
    absent = [field for field in missing if reasons[field] == "not_applicable"]
    missing = [field for field in missing if field not in absent]
    reasons = {field: reasons[field] for field in missing}
    return {
        "version": 3
        if "env" in configuration
        else 2
        if schema is not None
        else CONFIGURATION_REVISION_VERSION,
        **(
            {
                "schema_evidence": schema,
                "not_applicable_fields": absent,
                "empty_external_fields": sorted(
                    field
                    for field in EXTERNAL_CONFIGURATION_FIELDS
                    - PRESERVED_CONFIGURATION_FIELDS
                    if field not in configuration
                    and get_field(model, field, _MISSING) in (None, {}, "")
                ),
            }
            if schema is not None
            else {}
        ),
        "hash": configuration_digest(configuration),
        "configuration": configuration,
        "missing_fields": missing,
        "missing_field_reasons": reasons,
        "complete": not any(
            reason != "preserved_current" for reason in reasons.values()
        )
        if schema
        else not missing,
    }
