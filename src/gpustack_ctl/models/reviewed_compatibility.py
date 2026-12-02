"""Narrow reviewed defaults; see ADR-0019 and the v2.3.0 comparison record."""

from typing import Any

NEUTRAL_FIELDS = {
    "roles": None,
    "disaggregation": None,
    "gather": None,
}

# Server v2.3.0 declared these members as ``anyOf`` without an explicit
# ``default``. The schema still means "absent reads as null", so the reviewed
# shape accepts either spelling instead of treating the same field as unknown.
_IMPLICIT_NULL_DEFAULTS = frozenset({"roles", "disaggregation", "gather"})


def neutral_value(field: str, value: Any) -> bool:
    return field in NEUTRAL_FIELDS and value is NEUTRAL_FIELDS[field]


def reviewed_property(field: str, prop: Any) -> bool:
    """Recognize the reviewed default and shape, not merely a field name."""
    if not isinstance(prop, dict):
        return False
    declared_default = prop.get("default", _UNSET)
    if declared_default is _UNSET:
        if field not in _IMPLICIT_NULL_DEFAULTS:
            return False
    elif not neutral_value(field, declared_default):
        return False
    semantic = {k: v for k, v in prop.items() if k not in {"title", "description"}}
    member = {
        "roles": {"type": "array", "items": {"$ref": "#/components/schemas/RoleSpec"}},
        "disaggregation": {"$ref": "#/components/schemas/DisaggregationSpec"},
        "gather": {"$ref": "#/components/schemas/GatherSpec"},
    }.get(field)
    expected_keys = (
        {"anyOf", "default"} if declared_default is not _UNSET else {"anyOf"}
    )
    return (
        set(semantic) == expected_keys
        and isinstance(semantic["anyOf"], list)
        and len(semantic["anyOf"]) == 2
        and member in semantic["anyOf"]
        and {"type": "null"} in semantic["anyOf"]
    )


_UNSET = object()
