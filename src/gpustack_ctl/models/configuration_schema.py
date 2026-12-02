"""Evidence for version-gated model fields, scoped to one GPUStack server.

Only the CLI's known version-gated fields can be declared not applicable. A
missing ordinary property, an unreadable schema or an ambiguous union is not
proof of absence. Stored evidence is integrity checked, never trusted as write
permission; apply and verification fetch current evidence again.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from ..clients.gpustack_adapter import GPUStackAdapter
from ..core.errors import CLIError, ValidationError
from ..core.urls import derive_public_server_base
from .model_update_payload import (
    MODEL_UPDATE_PROTECTED_FIELDS,
    MODEL_UPDATE_SCHEMA,
    MODEL_UPDATE_VERSION_GATED_FIELDS,
)
from .reviewed_compatibility import NEUTRAL_FIELDS, reviewed_property

_SCHEMA_NAMES = ("ModelCreate", "ModelUpdate", "ModelPublic")
_CORE_FIELDS = frozenset({"name", "source", "replicas", "backend"})


def _fingerprint(record: Mapping[str, Any]) -> str:
    body = {key: value for key, value in record.items() if key != "fingerprint"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _properties(
    document: Mapping[str, Any],
    schema: Any,
    trail: tuple[str, ...] = (),
    *,
    excluded_write_fields: set[str] | None = None,
) -> set[str]:
    if not isinstance(schema, Mapping) or len(trail) > 16:
        raise ValueError("invalid_schema")
    if any(key in schema for key in ("anyOf", "oneOf", "not", "patternProperties")):
        raise ValueError("ambiguous_schema")
    if schema.get("additionalProperties") not in (None, False):
        raise ValueError("open_schema")
    result: set[str] = set()
    if "$ref" in schema:
        ref = schema["$ref"]
        if (
            not isinstance(ref, str)
            or not ref.startswith("#/components/schemas/")
            or ref in trail
        ):
            raise ValueError("unresolved_schema")
        target: Any = document
        for part in ref[2:].split("/"):
            target = target[part.replace("~1", "/").replace("~0", "~")]
        result.update(
            _properties(
                document,
                target,
                (*trail, ref),
                excluded_write_fields=excluded_write_fields,
            )
        )
    if "allOf" in schema:
        parts = schema["allOf"]
        if not isinstance(parts, list) or not parts:
            raise ValueError("invalid_schema")
        for part in parts:
            result.update(
                _properties(
                    document,
                    part,
                    (*trail, "allOf"),
                    excluded_write_fields=excluded_write_fields,
                )
            )
    props = schema.get("properties", {})
    if not isinstance(props, Mapping) or any(not isinstance(key, str) for key in props):
        raise ValueError("invalid_properties")
    result.update(props)
    if excluded_write_fields is not None:
        if schema.get("readOnly"):
            raise ValueError("read_only_schema")
        excluded_write_fields.update(
            name
            for name, field in props.items()
            if not isinstance(field, Mapping)
            or field.get("readOnly")
            or "$ref" in field
        )
    return result


def writable_schema_properties(document: Mapping[str, Any], schema: Any) -> set[str]:
    """Resolve bounded local schema evidence; never infer writable response fields."""
    excluded: set[str] = set()
    return _properties(document, schema, excluded_write_fields=excluded) - excluded


def schema_evidence(document: Any, server_url: str) -> dict[str, Any] | None:
    """Interpret the fixed GPUStack schemas; never fetch external references."""
    try:
        if not isinstance(document, Mapping) or not str(
            document.get("openapi", "")
        ).startswith("3."):
            return None
        schemas = document["components"]["schemas"]
        fields = {
            name: sorted(_properties(document, schemas[name])) for name in _SCHEMA_NAMES
        }
        if any(not set(names) >= _CORE_FIELDS for names in fields.values()):
            return None
    except (KeyError, TypeError, ValueError):
        return None
    advertised = set().union(*(set(names) for names in fields.values()))
    record = {
        "version": 1,
        "server_url": derive_public_server_base(server_url),
        "schema_fields": fields,
        "not_applicable_fields": sorted(MODEL_UPDATE_VERSION_GATED_FIELDS - advertised),
    }
    if advertised & NEUTRAL_FIELDS.keys():
        # Only direct, explicit property definitions are admitted. Inherited
        # or ambiguous definitions remain unsupported rather than guessed.
        record["reviewed_fields"] = sorted(
            field
            for field in NEUTRAL_FIELDS
            if all(
                reviewed_property(field, schemas[name].get("properties", {}).get(field))
                for name in _SCHEMA_NAMES
            )
        )
    record["fingerprint"] = _fingerprint(record)
    return record


def validate_schema_evidence(record: Any, *, server_url: str | None = None) -> None:
    """Validate saved names and their derived decision, not remote authority."""
    valid = isinstance(record, dict) and set(record) - {"reviewed_fields"} == {
        "version",
        "server_url",
        "schema_fields",
        "not_applicable_fields",
        "fingerprint",
    }
    if valid:
        fields = record["schema_fields"]
        valid = (
            type(record["version"]) is int
            and record["version"] == 1
            and isinstance(record["server_url"], str)
            and bool(record["server_url"])
            and record["server_url"] == derive_public_server_base(record["server_url"])
            and isinstance(fields, dict)
            and set(fields) == set(_SCHEMA_NAMES)
        )
    if valid:
        for names in fields.values():
            if (
                not isinstance(names, list)
                or any(not isinstance(name, str) for name in names)
                or names != sorted(set(names))
                or not set(names) >= _CORE_FIELDS
            ):
                valid = False
                break
    if valid:
        advertised = set().union(*(set(names) for names in fields.values()))
        reviewed = record.get("reviewed_fields", [])
        valid = (
            isinstance(reviewed, list)
            and all(
                isinstance(field, str) and field in NEUTRAL_FIELDS for field in reviewed
            )
            and reviewed == sorted(set(reviewed))
            and all(set(reviewed) <= set(names) for names in fields.values())
            and record["not_applicable_fields"]
            == sorted(MODEL_UPDATE_VERSION_GATED_FIELDS - advertised)
            and record["fingerprint"] == _fingerprint(record)
            and (
                server_url is None
                or record["server_url"] == derive_public_server_base(server_url)
            )
        )
    if not valid:
        raise ValidationError(
            "Configuration schema evidence is invalid.",
            details={"reason": "configuration_schema_invalid"},
        )


def unmodeled_schema_fields(record: dict[str, Any] | None) -> set[str]:
    """New writable fields need a CLI policy; their values are not persisted."""
    if record is None:
        return set()
    validate_schema_evidence(record)
    return (
        (
            set(record["schema_fields"]["ModelUpdate"])
            | (
                set().union(*(set(names) for names in record["schema_fields"].values()))
                & NEUTRAL_FIELDS.keys()
            )
        )
        - set(MODEL_UPDATE_SCHEMA)
        - MODEL_UPDATE_PROTECTED_FIELDS
    )


def read_configuration_schema(
    adapter: GPUStackAdapter, *, force: bool = False
) -> dict[str, Any] | None:
    # Cache only within this workflow's adapter. A fresh apply/verification
    # observation must not reuse the plan's capability assertion.
    try:
        connection = adapter.connection_identity()
        document = adapter.get_openapi_json(refresh=force)
    except CLIError:
        return None
    return schema_evidence(document, connection["server_url"])
