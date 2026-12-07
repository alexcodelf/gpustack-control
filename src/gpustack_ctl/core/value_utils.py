"""Shared value, URL, issue, and update-summary helpers."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from math import isfinite
from typing import Any
from urllib.parse import urlsplit, urlunsplit

_ASCII_INT = re.compile(r"-?[0-9]+")
_PIN_MSG = "GPUStack returned API keys owned by another principal; the active credential appears pinned and ignores X-Organization-Id."


def get_field(value: Any, key: str, default: Any = None) -> Any:
    """Read a field from a mapping or object."""
    if value is None:
        return default
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def header_value(headers: Any, name: str) -> str | None:
    """Read an HTTP header case-insensitively from a mapping or Headers object."""
    if headers is None:
        return None
    if callable(getter := getattr(headers, "get", None)):
        for cand in (name, name.lower()):
            if (val := getter(cand)) is not None:
                return str(val)
    if isinstance(headers, Mapping):
        t = name.lower()
        for k, v in headers.items():
            if isinstance(k, str) and k.lower() == t:
                return str(v)
    return None


def int_or_none(value: Any, *, coerce: bool = False) -> int | None:
    """Return an integer when the value can be parsed as one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if not coerce:
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and _ASCII_INT.fullmatch(t := value.strip()):
        return int(t)
    return None


def string_or_none(
    value: Any, *, coerce: bool = False, allow_enum: bool = False
) -> Any:
    """Return a stripped non-empty string when the value is string-like."""
    if isinstance(value, Enum):
        if not allow_enum:
            return None
        value = value.value
    if isinstance(value, str):
        return value.strip() or None
    if coerce and value is not None and not isinstance(value, bool):
        return str(value).strip() or None
    return None


def string_list_or_empty(value: Any) -> list[str]:
    """Return non-empty strings from a string or list of strings."""
    if isinstance(value, list):
        return [x for x in value if isinstance(x, str) and x]
    return [value] if isinstance(value, str) and value else []


def jsonable(value: Any) -> Any:
    """Convert Python objects into JSON-serializable values."""
    if value is None or isinstance(value, (str, int, float, bool)):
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
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(x) for x in value]
    if isinstance(value, set):
        return [jsonable(x) for x in sorted(value, key=repr)]
    return str(value)


def strict_json_loads(content: str | bytes | bytearray) -> Any:
    """Parse JSON while rejecting duplicate object keys and non-finite numbers."""

    def _uniq(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("duplicate JSON key")
            out[k] = v
        return out

    def _fin(text: str) -> float:
        if not isfinite(val := float(text)):
            raise ValueError("non-finite JSON number")
        return val

    kw = {"object_pairs_hook": _uniq, "parse_constant": _fin, "parse_float": _fin}
    return json.loads(content, **kw)


def validate_server_url(base_url: str) -> None:
    """Validate that a server URL is an http(s) origin without credentials."""
    p = urlsplit(base_url)
    bad = any(c in "?#\\" or c.isspace() or not c.isprintable() for c in base_url)
    cred = p.username is not None or p.password is not None
    ok = p.scheme in {"http", "https"} and p.hostname and p.port != 0
    if not ok or cred or bad:
        raise ValueError("unsupported server URL")


def public_config_url(value: str | None) -> str | None:
    """Strip URL userinfo and query/fragment for public config display."""
    if value is None:
        return None
    with suppress(ValueError):
        p = urlsplit(value)
        if p.scheme in {"http", "https"} and p.hostname:
            _ = p.port
            return urlunsplit((p.scheme, p.netloc.rsplit("@", 1)[-1], p.path, "", ""))
    return "[invalid URL]"


def derive_public_server_base(base_url: str) -> str:
    """Normalize a GPUStack URL to its public server base without /v1 or /v2."""
    p = urlsplit(base_url)
    path = p.path.rstrip("/")
    path = path[:-3] if path.endswith(("/v2", "/v1")) else path
    host = p.netloc.rsplit("@", 1)[-1]
    return urlunsplit((p.scheme, host, path or "", "", "")).rstrip("/")


def derive_management_api_base(base_url: str) -> str:
    """Return the normalized GPUStack management API base URL."""
    return f"{derive_public_server_base(base_url)}/v2"


def derive_inference_api_base(base_url: str) -> str:
    """Return the normalized GPUStack inference API base URL."""
    return f"{derive_public_server_base(base_url)}/v1"


def render_issue(code: str, message: str, *, details: Any = None) -> dict[str, Any]:
    """Build a warning or error entry with a stable shape."""
    return {"code": code, "message": message, "details": details or {}}


def normalize_positive_org_id(value: Any) -> int | None:
    """Return a positive integer organization or principal ID when valid."""
    p = int_or_none(value, coerce=True)
    return p if p is not None and p > 0 else None


def pinned_key_organization_mismatch_warning(
    api_key_items: Sequence[Any], *, requested_organization_id: str | None
) -> dict[str, Any] | None:
    """Warn when a pinned API key ignores X-Organization-Id on GET /v2/api-keys."""
    req = str(requested_organization_id).strip() if requested_organization_id else ""
    if not req:
        return None
    req_i = normalize_positive_org_id(req)
    for item in api_key_items:
        if not isinstance(item, dict):
            continue
        own = normalize_positive_org_id(item.get("owner_principal_id"))
        if own is not None and (
            (own != req_i) if req_i is not None else (str(own) != req)
        ):
            det = {"requested_organization_id": req}
            det["observed_owner_principal_id"] = own
            c = "organization_header_ignored_by_pinned_key"
            return render_issue(c, _PIN_MSG, details=det)
    return None


def summarize_update_changes(
    before: Any,
    after: Any,
    *,
    changed_fields: list[str],
    public_before: Any = None,
    public_after: Any = None,
) -> dict[str, Any]:
    """Summarize per-field before/after differences for a model update."""
    entries, rem_t, add_t = [], 0, 0
    pb = before if public_before is None else public_before
    pa = after if public_after is None else public_after
    for f in changed_fields:
        bv, av, db, da = before.get(f), after.get(f), pb.get(f), pa.get(f)
        entry = {"field": f, "before": db, "after": da, "changed": bv != av}
        if bv != db or av != da:
            entry["values_projected"] = True
            if (
                (isinstance(bv, Mapping) or bv is None)
                and (isinstance(av, Mapping) or av is None)
                and (bv is not None or av is not None)
            ):
                bk = set(bv) if isinstance(bv, Mapping) else set()
                ak = set(av) if isinstance(av, Mapping) else set()
                entry["added_keys"] = sorted(str(k) for k in (ak - bk))
                entry["removed_keys"] = sorted(str(k) for k in (bk - ak))
                entry["changed_keys"] = sorted(
                    str(k) for k in (bk & ak) if bv[k] != av[k]
                )
                add_t += len(entry["added_keys"])
                rem_t += len(entry["removed_keys"])
        else:
            bi = list(db) if isinstance(db, (list, dict)) else None
            ai = list(da) if isinstance(da, (list, dict)) else None
            bi = [] if db is None and ai is not None else bi
            ai = [] if da is None and bi is not None else ai
            if bi is not None and ai is not None:
                add = [x for x in ai if x not in bi]
                rem = [x for x in bi if x not in ai]
                entry["added"], entry["removed"] = add, rem
                add_t, rem_t = add_t + len(add), rem_t + len(rem)
        entries.append(entry)
    cc = sum(1 for e in entries if e["changed"])
    out: dict[str, Any] = {"fields": entries, "changed_count": cc}
    return {**out, "added_entry_count": add_t, "removed_entry_count": rem_t}


def describe_update_changes(summary: dict[str, Any]) -> str:
    """Build a one-line summary of an update change summary."""
    parts = [e["field"] for e in summary["fields"] if e["changed"]]
    unch = len(summary["fields"]) - len(parts)
    txt = ", ".join(parts) if parts else "no field value changed"
    if unch:
        txt += f"; {unch} requested field(s) already matched"
    if rem := summary["removed_entry_count"]:
        txt += f"; removed {rem} collection {'entry' if rem == 1 else 'entries'}"
    return txt
