"""Sensitive field and argument redaction for GPUStack model instance records."""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any

from ..core.redaction import (
    CAMEL_BOUNDARY_RE,
    KV_ASSIGNMENT_RE,
    has_credential_arguments,
    public_text_or_none,
    redact_kv_or_comma_list,
    redact_sensitive_fields,
    scan_flag_rhs_span,
    scrub_inline_secrets,
    scrub_log_text,
)
from ..core.value_utils import jsonable

_EXTRA_SENSITIVE_PARTS = frozenset({"authkey", "passwd", "passphrase", "pwd"})
_EXTRA_SENSITIVE_PAIRS = (
    frozenset({"auth", "key"}),
    frozenset({"signing", "key"}),
    frozenset({"encryption", "key"}),
    frozenset({"master", "key"}),
    frozenset({"client", "secret"}),
)
_SENSITIVE_PATH_SEGMENTS = frozenset(
    {
        "token",
        "secret",
        "secrets",
        "password",
        "passwd",
        "pwd",
        "credential",
        "credentials",
        "apikey",
        "accesskey",
        "authkey",
        "passphrase",
        "netrc",
        "htpasswd",
    }
)
_SENSITIVE_PATH_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks")
_ARGV_FLAG_PREFIX_RE = re.compile(r"(--?[A-Za-z0-9_.-]+)")
_ARGV_BARE_FLAG_RE = re.compile(r"^\s*--([A-Za-z][A-Za-z0-9_.-]*)\s*$")
_CONFIG_LINE_KV_RE = re.compile(
    r"^(\s*(?:-\s+)?(?:export\s+)?[\"']?([A-Za-z0-9_.-]+)[\"']?\s*(?:=|:(?=\s|$))\s*)(.*?)$"
)


def _normalize_key_parts(key: str) -> set[str]:
    if key.isupper():
        normalized = key.lower().replace("-", "_")
    else:
        normalized = CAMEL_BOUNDARY_RE.sub("_", key).lower().replace("-", "_")
    return {part for part in normalized.split("_") if part}


def _is_sensitive_instance_key(key: str) -> bool:
    if not isinstance(key, str) or not key:
        return False
    if redact_sensitive_fields({key: "probe"}) == {}:
        return True
    for segment in key.split("."):
        parts = _normalize_key_parts(segment)
        if parts.intersection(_EXTRA_SENSITIVE_PARTS):
            return True
        if any(pair.issubset(parts) for pair in _EXTRA_SENSITIVE_PAIRS):
            return True
    return False


def _drop_extra_sensitive_keys(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if _is_sensitive_instance_key(key_str):
                continue
            sub = _drop_extra_sensitive_keys(item)
            if isinstance(item, dict) and item and not sub:
                continue
            cleaned[key] = sub
        return cleaned
    if isinstance(value, list):
        return [_drop_extra_sensitive_keys(item) for item in value]
    return value


def _redact_argv_entry(entry: str) -> tuple[str, bool]:
    """Redact credential flags/assignments in one argv element.

    Returns ``(redacted_entry, expects_secret_next)``.
    """

    expects_next = False
    redacted_marker_added = False
    stripped = entry.strip()
    if stripped and not stripped.startswith("-"):
        span_end, _ = scan_flag_rhs_span(stripped, 0)
        if KV_ASSIGNMENT_RE.match(stripped) or span_end == len(stripped):
            whole_redacted, whole_changed = redact_kv_or_comma_list(
                entry, is_sensitive_key=_is_sensitive_instance_key
            )
            if whole_changed:
                current = scrub_log_text(whole_redacted)
                return current, False

    parts: list[str] = []
    i = 0
    n = len(entry)
    while i < n:
        if entry[i].isspace():
            ws_start = i
            while i < n and entry[i].isspace():
                i += 1
            parts.append(entry[ws_start:i])
            continue
        if entry[i] == "-":
            flag_match = _ARGV_FLAG_PREFIX_RE.match(entry, i)
            if flag_match:
                flag_token = flag_match.group(1)
                flag_name = flag_token.lstrip("-")
                is_long = flag_token.startswith("--")
                pos = flag_match.end()
                if pos < n and entry[pos] == "=":
                    rhs_end, _ = scan_flag_rhs_span(entry, pos + 1)
                    raw_rhs = entry[pos + 1 : rhs_end]
                    if is_long and _is_sensitive_instance_key(flag_name):
                        parts.append(f"{flag_token}=[REDACTED]")
                        redacted_marker_added = True
                    else:
                        new_rhs, changed = redact_kv_or_comma_list(
                            raw_rhs, is_sensitive_key=_is_sensitive_instance_key
                        )
                        if changed:
                            redacted_marker_added = True
                        parts.append(f"{flag_token}={new_rhs}")
                    i = rhs_end
                    continue
                if pos < n and entry[pos].isspace():
                    val_start = pos
                    while val_start < n and entry[val_start].isspace():
                        val_start += 1
                    ws = entry[pos:val_start]
                    if val_start < n:
                        val_end, _ = scan_flag_rhs_span(entry, val_start)
                        raw_val = entry[val_start:val_end]
                        if entry[val_start] in ('"', "'") or not raw_val.startswith(
                            "-"
                        ):
                            if is_long and _is_sensitive_instance_key(flag_name):
                                parts.append(f"{flag_token}{ws}[REDACTED]")
                                redacted_marker_added = True
                                i = val_end
                                continue
                            new_val, changed = redact_kv_or_comma_list(
                                raw_val, is_sensitive_key=_is_sensitive_instance_key
                            )
                            if changed:
                                parts.append(f"{flag_token}{ws}{new_val}")
                                redacted_marker_added = True
                                i = val_end
                                continue
                if (
                    is_long
                    and _is_sensitive_instance_key(flag_name)
                    and _ARGV_BARE_FLAG_RE.match(entry)
                ):
                    expects_next = True
                parts.append(flag_token)
                i = pos
                continue
        tok_end, _ = scan_flag_rhs_span(entry, i)
        if tok_end <= i:
            parts.append(entry[i])
            i += 1
        else:
            raw_tok = entry[i:tok_end]
            new_tok, changed = redact_kv_or_comma_list(
                raw_tok, is_sensitive_key=_is_sensitive_instance_key
            )
            if changed:
                redacted_marker_added = True
            parts.append(new_tok)
            i = tok_end

    current = scrub_log_text("".join(parts))
    if (
        not redacted_marker_added
        and not expects_next
        and has_credential_arguments([current])
    ):
        current = "[REDACTED]"
    return current, expects_next


def _redact_argv_non_str(value: Any) -> Any:
    if isinstance(value, tuple):
        return value
    normalized = jsonable(value) if isinstance(value, (dict, list)) else value
    return scrub_inline_secrets(normalized, preserve_url_locations=False)


def redact_argv(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        redacted, _ = _redact_argv_entry(value)
        return redacted
    if not isinstance(value, list):
        return _redact_argv_non_str(value)

    result: list[Any] = []
    redact_next = False
    for index, entry in enumerate(value):
        if not isinstance(entry, str):
            redact_next = False
            result.append(_redact_argv_non_str(entry))
            continue
        if redact_next:
            redact_next = False
            result.append("[REDACTED]")
            continue
        redacted_entry, expects_next = _redact_argv_entry(entry)
        if expects_next:
            next_item = value[index + 1] if index + 1 < len(value) else None
            if isinstance(next_item, str) and not next_item.startswith("-"):
                redact_next = True
        result.append(redacted_entry)
    return result


def _is_sensitive_file_path(path_text: str) -> bool:
    lowered = path_text.lower().strip()
    if lowered.endswith(_SENSITIVE_PATH_SUFFIXES):
        return True
    segments = [seg for seg in re.split(r"[/\\._-]+", lowered) if seg]
    segment_set = set(segments)
    if segment_set.intersection(_SENSITIVE_PATH_SEGMENTS):
        return True
    return any(pair.issubset(segment_set) for pair in _EXTRA_SENSITIVE_PAIRS) or (
        {"api", "key"}.issubset(segment_set)
        or {"access", "key"}.issubset(segment_set)
        or {"private", "key"}.issubset(segment_set)
    )


def _redact_cache_file_content(content: Any) -> Any:
    if not isinstance(content, str):
        return scrub_inline_secrets(content, preserve_url_locations=False)
    stripped = content.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(content)
        except ValueError:
            parsed = None
        if isinstance(parsed, (dict, list)):
            cleaned = scrub_inline_secrets(
                _drop_extra_sensitive_keys(redact_sensitive_fields(parsed)),
                preserve_url_locations=False,
            )
            return json.dumps(cleaned, ensure_ascii=True)
    redacted_lines: list[str] = []
    for line in content.splitlines(keepends=True):
        ending = ""
        body = line
        if body.endswith("\r\n"):
            ending = "\r\n"
            body = body[:-2]
        elif body.endswith(("\n", "\r")):
            ending = body[-1]
            body = body[:-1]
        kv_match = _CONFIG_LINE_KV_RE.match(body)
        if kv_match and kv_match.group(3).strip():
            key_name = kv_match.group(2)
            if _is_sensitive_instance_key(key_name):
                body = f"{kv_match.group(1)}[REDACTED]"
        body = scrub_log_text(body)
        redacted_lines.append(body + ending)
    return "".join(redacted_lines)


def _redact_cache_files(files: Any) -> Any:
    if not isinstance(files, dict):
        return scrub_inline_secrets(files, preserve_url_locations=False)
    redacted: dict[str, Any] = {}
    for path_key, raw_content in files.items():
        path_text = str(path_key)
        safe_key = scrub_log_text(path_text)
        if _is_sensitive_file_path(path_text):
            redacted[safe_key] = "[REDACTED]"
        else:
            redacted[safe_key] = _redact_cache_file_content(raw_content)
    return redacted


def _redact_cache_config(value: Any) -> Any:
    raw = jsonable(value)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return scrub_inline_secrets(
            _drop_extra_sensitive_keys(redact_sensitive_fields(raw)),
            preserve_url_locations=False,
        )
    out = dict(raw)
    has_files = "files" in out
    raw_files = out.pop("files", None)
    has_env = "env" in out
    raw_env = out.pop("env", None)
    safe_env: Any = None
    if has_env:
        if isinstance(raw_env, dict):
            safe_env_dict: dict[str, Any] = {}
            for env_key, env_val in raw_env.items():
                key_str = str(env_key)
                if _is_sensitive_instance_key(key_str):
                    continue
                if isinstance(env_val, str):
                    assign = KV_ASSIGNMENT_RE.match(env_val)
                    if assign and _is_sensitive_instance_key(assign.group(1)):
                        safe_env_dict[scrub_log_text(key_str)] = (
                            f"{assign.group(1)}=[REDACTED]"
                        )
                        continue
                safe_env_dict[scrub_log_text(key_str)] = scrub_inline_secrets(
                    env_val, preserve_url_locations=False
                )
            safe_env = safe_env_dict
        else:
            safe_env = scrub_inline_secrets(
                _drop_extra_sensitive_keys(redact_sensitive_fields(raw_env)),
                preserve_url_locations=False,
            )
    has_args = "args" in out
    raw_args = out.pop("args", None)
    safe_args = redact_argv(raw_args) if has_args else None
    if "reason" in out and out["reason"] is not None:
        out["reason"] = public_text_or_none(out["reason"], preserve_url_locations=False)
    cleaned = scrub_inline_secrets(
        _drop_extra_sensitive_keys(redact_sensitive_fields(out)),
        preserve_url_locations=False,
    )
    if not isinstance(cleaned, dict):
        cleaned = {}
    if has_env:
        cleaned["env"] = safe_env
    if has_args:
        cleaned["args"] = safe_args
    if has_files:
        cleaned["files"] = _redact_cache_files(raw_files)
    return cleaned


def _redact_distributed_servers(value: Any) -> Any:
    raw = jsonable(value)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return scrub_inline_secrets(
            _drop_extra_sensitive_keys(redact_sensitive_fields(raw)),
            preserve_url_locations=False,
        )
    out = dict(raw)
    has_legacy_stop = "legacy_stop" in out
    raw_legacy_stop = out.pop("legacy_stop", None)
    scrubbed_legacy_stop: Any = raw_legacy_stop
    if isinstance(raw_legacy_stop, dict):
        legacy_stop = {
            key: item
            for key, item in raw_legacy_stop.items()
            if str(key).lower() != "token"
        }
        scrubbed_legacy_stop = scrub_inline_secrets(
            _drop_extra_sensitive_keys(redact_sensitive_fields(legacy_stop)),
            preserve_url_locations=False,
        )
    elif has_legacy_stop:
        scrubbed_legacy_stop = scrub_inline_secrets(
            _drop_extra_sensitive_keys(redact_sensitive_fields(raw_legacy_stop)),
            preserve_url_locations=False,
        )

    has_sub_workers = "subordinate_workers" in out
    raw_sub_workers = out.pop("subordinate_workers", None)
    scrubbed_workers: Any = raw_sub_workers
    if isinstance(raw_sub_workers, list):
        scrubbed_workers_list: list[Any] = []
        for worker in raw_sub_workers:
            if not isinstance(worker, dict):
                scrubbed_workers_list.append(
                    scrub_inline_secrets(worker, preserve_url_locations=False)
                )
                continue
            w = dict(worker)
            has_arguments = "arguments" in w
            raw_arguments = w.pop("arguments", None)
            scrubbed_arguments = redact_argv(raw_arguments) if has_arguments else None
            if "state_message" in w and w["state_message"] is not None:
                w["state_message"] = public_text_or_none(
                    w["state_message"], preserve_url_locations=False
                )
            w = scrub_inline_secrets(
                _drop_extra_sensitive_keys(redact_sensitive_fields(w)),
                preserve_url_locations=False,
            )
            if not isinstance(w, dict):
                w = {}
            if has_arguments:
                w["arguments"] = scrubbed_arguments
            scrubbed_workers_list.append(w)
        scrubbed_workers = scrubbed_workers_list
    elif has_sub_workers:
        scrubbed_workers = scrub_inline_secrets(
            _drop_extra_sensitive_keys(redact_sensitive_fields(raw_sub_workers)),
            preserve_url_locations=False,
        )

    cleaned = scrub_inline_secrets(
        _drop_extra_sensitive_keys(redact_sensitive_fields(out)),
        preserve_url_locations=False,
    )
    if not isinstance(cleaned, dict):
        cleaned = {}
    if has_legacy_stop:
        cleaned["legacy_stop"] = scrubbed_legacy_stop
    if has_sub_workers:
        cleaned["subordinate_workers"] = scrubbed_workers
    return cleaned


def _coerce_instance_mapping(item: Any) -> dict[str, Any]:
    payload = jsonable(item)
    if isinstance(payload, dict):
        return payload
    if (
        item is not None
        and not isinstance(item, (str, bytes, int, float, bool, list, tuple, set, Enum))
        and not callable(item)
        and hasattr(item, "__dict__")
    ):
        attrs = jsonable(vars(item))
        if isinstance(attrs, dict):
            return attrs
    return {}


def redact_instance_record(item: Any) -> dict[str, Any]:
    """Return a copy of one instance record with credentials and tokens scrubbed."""

    raw_map = _coerce_instance_mapping(item)
    if not raw_map:
        return {}
    work_map = dict(raw_map)
    has_cc = "cache_config" in work_map
    raw_cc = work_map.pop("cache_config", None)
    has_ds = "distributed_servers" in work_map
    raw_ds = work_map.pop("distributed_servers", None)
    cleaned = redact_sensitive_fields(work_map)
    if not isinstance(cleaned, dict):
        return {}
    cleaned = _drop_extra_sensitive_keys(cleaned)
    if not isinstance(cleaned, dict):
        return {}
    cleaned = scrub_inline_secrets(cleaned, preserve_url_locations=False)
    if not isinstance(cleaned, dict):
        return {}
    if has_cc:
        cleaned["cache_config"] = (
            _redact_cache_config(raw_cc) if raw_cc is not None else None
        )
    if has_ds:
        cleaned["distributed_servers"] = (
            _redact_distributed_servers(raw_ds) if raw_ds is not None else None
        )
    if "state_message" in cleaned and cleaned["state_message"] is not None:
        raw_message = cleaned["state_message"]
        if isinstance(raw_message, list):
            cleaned["state_message"] = [
                public_text_or_none(item, preserve_url_locations=False)
                if isinstance(item, str)
                else item
                for item in raw_message
            ]
        else:
            cleaned["state_message"] = public_text_or_none(
                raw_message, preserve_url_locations=False
            )
    return cleaned
