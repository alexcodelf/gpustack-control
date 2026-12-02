"""Read and validate the Server's model update request schema."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator, SchemaError, validators
from jsonschema.exceptions import ValidationError as SchemaValidationError

from ..core.errors import DependencyError, ValidationError


def _read_only(validator: Any, read_only: Any, value: Any, schema: Any):
    if read_only is True:
        yield SchemaValidationError("The property is read-only.")


_WriteValidator = validators.extend(Draft202012Validator, {"readOnly": _read_only})


def _unavailable() -> DependencyError:
    return DependencyError(
        "GPUStack model update request schema cannot be resolved safely.",
        details={"reason": "schema_unavailable"},
    )


def _reference(document: Mapping[str, Any], ref: Any, trail: tuple[str, ...]) -> Any:
    if (
        not isinstance(ref, str)
        or not ref.startswith(("#/components/schemas/", "#/components/requestBodies/"))
        or ref in trail
        or len(trail) >= 16
    ):
        raise _unavailable()
    target: Any = document
    try:
        for part in ref[2:].split("/"):
            target = target[part.replace("~1", "/").replace("~0", "~")]
    except (KeyError, TypeError):
        raise _unavailable() from None
    return target


def _normalize(
    schema: Any,
    document: Mapping[str, Any],
    trail: tuple[str, ...] = (),
    depth: int = 0,
    *,
    budget: list[int] | None = None,
) -> Any:
    budget = [4096] if budget is None else budget
    budget[0] -= 1
    if budget[0] < 0:
        raise _unavailable()
    if depth > 32 or not isinstance(schema, (Mapping, bool)):
        raise _unavailable()
    if isinstance(schema, bool):
        return schema
    if any(key in schema for key in ("$id", "$dynamicRef", "$recursiveRef", "$schema")):
        raise _unavailable()
    result = dict(schema)
    for annotation in ("default", "example", "examples"):
        result.pop(annotation, None)
    # OpenAPI 3.0 uses nullable and boolean exclusive bounds.
    if result.pop("nullable", False) is True and isinstance(result.get("type"), str):
        result["type"] = [result["type"], "null"]
    for bound, exclusive in (
        ("minimum", "exclusiveMinimum"),
        ("maximum", "exclusiveMaximum"),
    ):
        if type(result.get(exclusive)) is bool and result.pop(exclusive):
            if bound not in result:
                raise _unavailable()
            result[exclusive] = result.pop(bound)
    for key in ("properties", "patternProperties", "$defs", "dependentSchemas"):
        if key in result:
            if not isinstance(result[key], Mapping):
                raise _unavailable()
            result[key] = {
                name: _normalize(value, document, trail, depth + 1, budget=budget)
                for name, value in result[key].items()
            }
    for key in (
        "items",
        "additionalProperties",
        "unevaluatedProperties",
        "unevaluatedItems",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "propertyNames",
    ):
        if key in result:
            result[key] = _normalize(
                result[key], document, trail, depth + 1, budget=budget
            )
    for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
        if key in result:
            if not isinstance(result[key], list):
                raise _unavailable()
            result[key] = [
                _normalize(value, document, trail, depth + 1, budget=budget)
                for value in result[key]
            ]
    if "$ref" in result:
        ref = result.pop("$ref")
        target = _normalize(
            _reference(document, ref, trail),
            document,
            (*trail, ref),
            depth + 1,
            budget=budget,
        )
        return {"allOf": [target, result]} if result else target
    return result


def model_update_properties(document: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    paths = document.get("paths")
    if not isinstance(paths, Mapping):
        raise _unavailable()
    path = next(
        (
            path
            for path in ("/v2/models/{id}", "/models/{id}")
            if isinstance(paths.get(path), Mapping)
            and isinstance(paths[path].get("put"), Mapping)
        ),
        None,
    )
    if path is None:
        raise _unavailable()
    try:
        body = paths[path]["put"]["requestBody"]
        trail: tuple[str, ...] = ()
        while isinstance(body, Mapping) and "$ref" in body:
            ref = body["$ref"]
            body = _reference(document, ref, trail)
            trail = (*trail, ref)
        schema = body["content"]["application/json"]["schema"]
        properties, declared = _properties(schema, document, budget=[4096])
    except (KeyError, TypeError, SchemaError, RecursionError):
        raise _unavailable() from None
    if not declared:
        raise _unavailable()
    return path, properties


def _properties(
    schema: Any,
    document: Mapping[str, Any],
    depth: int = 0,
    *,
    trail: tuple[str, ...] = (),
    budget: list[int],
) -> tuple[dict[str, Any], bool]:
    budget[0] -= 1
    if depth > 32 or budget[0] < 0:
        raise _unavailable()
    if (
        not isinstance(schema, Mapping)
        or any(
            key in schema
            for key in (
                "anyOf",
                "oneOf",
                "not",
                "$id",
                "$schema",
                "$dynamicRef",
                "$recursiveRef",
            )
        )
        or schema.get("readOnly") is True
    ):
        raise _unavailable()
    if not isinstance(schema.get("properties", {}), Mapping) or not isinstance(
        schema.get("allOf", []), list
    ):
        raise _unavailable()
    properties = dict(schema.get("properties", {}))
    if any(
        not isinstance(name, str) or not isinstance(value, (Mapping, bool))
        for name, value in properties.items()
    ):
        raise _unavailable()
    declared = "properties" in schema
    parts = [(part, trail) for part in schema.get("allOf", [])]
    if "$ref" in schema:
        ref = schema["$ref"]
        parts.append((_reference(document, ref, trail), (*trail, ref)))
    for part, part_trail in parts:
        if part == {}:
            continue
        inherited, inherited_declared = _properties(
            part, document, depth + 1, trail=part_trail, budget=budget
        )
        declared |= inherited_declared
        for name, value in inherited.items():
            properties[name] = (
                {"allOf": [properties[name], value]} if name in properties else value
            )
    return properties, declared


def field_schema(schema: Any, document: Mapping[str, Any]) -> Any:
    try:
        resolved = _normalize(schema, document)
        _WriteValidator.check_schema(resolved)
    except (RecursionError, SchemaError):
        raise _unavailable() from None
    return resolved


def is_read_only(schema: Any) -> bool:
    return isinstance(schema, Mapping) and (
        schema.get("readOnly") is True
        or any(is_read_only(part) for part in schema.get("allOf", []))
    )


def validate_patch_value(field: str, value: Any, schema: Any) -> None:
    try:
        error = next(_WriteValidator(schema).iter_errors(value), None)
    except RecursionError:
        raise _unavailable() from None
    if error is not None:
        raise ValidationError(
            "Model update value does not satisfy the Server request schema.",
            details={
                "reason": "schema_value_invalid",
                "fields": [field],
                "constraint": error.validator,
            },
        )
