"""Small value normalization helpers shared across modules."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from math import isfinite
from typing import Any

_ASCII_INT = re.compile(r"-?[0-9]+")


def get_field(value: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a mapping or object."""

    if value is None:
        return default
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def header_value(headers: Any, name: str) -> str | None:
    """Read one HTTP header case-insensitively from a mapping or Headers object."""

    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if callable(getter):
        value = getter(name)
        if value is not None:
            return str(value)
        value = getter(name.lower())
        if value is not None:
            return str(value)
    if isinstance(headers, Mapping):
        target_name = name.lower()
        for key, item in headers.items():
            if isinstance(key, str) and key.lower() == target_name:
                return str(item)
    return None


def int_or_none(value: Any, *, coerce: bool = False) -> int | None:
    """Return an integer when the value is usable as one."""

    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if not coerce:
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if _ASCII_INT.fullmatch(text):
            return int(text)
    return None


def string_or_none(
    value: Any,
    *,
    coerce: bool = False,
    allow_enum: bool = False,
) -> str | None:
    """Return a stripped string when the value is string-like."""

    if isinstance(value, Enum):
        if not allow_enum:
            return None
        value = value.value
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if coerce and value is not None and not isinstance(value, bool):
        text = str(value).strip()
        return text or None
    return None


def jsonable(value: Any) -> Any:
    """Convert common Python objects into JSON-friendly values."""

    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return jsonable(value.value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if is_dataclass(value):
        return jsonable(asdict(value))
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return jsonable(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, set):
        return [jsonable(item) for item in sorted(value, key=lambda item: repr(item))]
    return str(value)


def strict_json_loads(content: str | bytes | bytearray) -> Any:
    """Reject ambiguous keys and non-finite numbers at strict protocol boundaries."""

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def finite_number(text):
        value = float(text)
        if not isfinite(value):
            raise ValueError("non-finite JSON number")
        return value

    return json.loads(
        content,
        object_pairs_hook=unique_object,
        parse_constant=finite_number,
        parse_float=finite_number,
    )


def string_list_or_empty(value: Any) -> list[str]:
    """Return non-empty strings from a string or list of strings."""
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str) and item]
    if isinstance(value, str) and value:
        return [value]
    return []
