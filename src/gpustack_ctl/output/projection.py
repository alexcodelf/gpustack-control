"""Project a small set of fields from one response envelope.

The envelope (`ok` / `data` / `errors` / `meta`) stays authoritative: projection
only selects a value from it and never changes which requests were sent, which
checks ran or whether a write happened. A path that cannot be resolved is an
error, so a missing field never looks like a null value.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..core.errors import ValidationError
from ..core.redaction import (
    ERROR_SAFE_PROVENANCE_KEYS,
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
    scrub_log_text,
)

_DEPLOYMENT_CONFIGURATION_FIELDS = frozenset(
    {
        "reviewed_spec",
        "default_spec",
        "model_specs",
        "default_changes",
        "changes",
        "configuration",
        "configuration_before",
        "configuration_after",
        "model_create_payload",
        "model_before",
        "model_after",
        "update_payload",
        "env",
        "backend_parameters",
        "injected_backend_parameters",
        "run_command",
        "compatibility_messages",
        "scheduling_messages",
        "error_message",
    }
)


def public_deployment_output(value: Any) -> Any:
    """Narrow deployment configuration while retaining connection identities."""
    if isinstance(value, dict):
        return {
            (
                scrub_log_text(key, preserve_url_locations=True)
                if isinstance(key, str)
                else key
            ): scrub_inline_secrets(
                redact_url_credentials(item), preserve_url_locations=True
            )
            if key in _DEPLOYMENT_CONFIGURATION_FIELDS
            else public_deployment_output(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [public_deployment_output(item) for item in value]
    if isinstance(value, str):
        return scrub_log_text(value, preserve_url_locations=True)
    return value


def project_deployment_response(envelope: dict[str, Any]) -> dict[str, Any]:
    """Mark configuration projection on success and failure responses."""
    redacted = {
        key: (
            item
            if key == "meta"
            else redact_sensitive_fields(item, preserve_keys=ERROR_SAFE_PROVENANCE_KEYS)
        )
        for key, item in envelope.items()
    }
    public = public_deployment_output(redacted)
    if public != envelope:
        meta = public.get("meta")
        if isinstance(meta, dict):
            meta["configuration_values_projected"] = True
        else:
            public["meta"] = {"configuration_values_projected": True}
    return public


MAX_PATH_LENGTH = 500

_ARRAY_FANOUT = "[]"
_FIELD_SEGMENT = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)(\??)")
_INDEX_SEGMENT = re.compile(r"\[([0-9]+)\](\??)")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INT_LIT_RE = re.compile(r"^[+-]?[0-9]+$")
_FLOAT_LIT_RE = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")


class _EmptyType:
    pass


_EMPTY = _EmptyType()


class _FanoutStream:
    """Internal stream marker produced by `[]` across pipeline stages."""

    def __init__(self, items: list[Any]) -> None:
        self.items = items


def _unwrap_stream(value: Any) -> Any:
    if isinstance(value, _FanoutStream):
        return [_unwrap_stream(item) for item in value.items if item is not _EMPTY]
    if value is _EMPTY:
        return None
    return value


def _append_alt_value(out: list[Any], value: Any) -> None:
    if isinstance(value, _FanoutStream):
        for sub in value.items:
            _append_alt_value(out, sub)
    elif value is not _EMPTY:
        out.append(value)


def parse_path(path: str) -> list[str | int] | None:
    """Turn `.a.b[0][].c` into segments, or None when the path is not supported.

    Retained for direct callers and simple path checks.
    """
    if not path.startswith("."):
        return None
    segments: list[str | int] = []
    position = 0
    while position < len(path):
        field_match = _FIELD_SEGMENT.match(path, position)
        if field_match is None or field_match.group(2):
            return None
        segments.append(field_match.group(1))
        position = field_match.end()
        while position < len(path) and path[position] == "[":
            if path.startswith(_ARRAY_FANOUT, position):
                if path[position + 2 : position + 3] == "?":
                    return None
                segments.append(_ARRAY_FANOUT)
                position += len(_ARRAY_FANOUT)
                continue
            index_match = _INDEX_SEGMENT.match(path, position)
            if index_match is None or index_match.group(2):
                return None
            segments.append(int(index_match.group(1)))
            position = index_match.end()
    return segments or None


def _parse_path_steps(path: str) -> list[tuple[str, Any, bool]] | None:
    """Parse `.`, `.a.b?`, `.[0]`, `.[]?`, `.a.b[0]?[].c?` into (kind, val, optional)."""
    if not path.startswith("."):
        return None
    if path == ".":
        return []
    steps: list[tuple[str, Any, bool]] = []
    position = 0
    length = len(path)
    if path.startswith(".["):
        position = 1
        while position < length and path[position] == "[":
            if path.startswith(_ARRAY_FANOUT, position):
                position += 2
                opt = position < length and path[position] == "?"
                if opt:
                    position += 1
                steps.append(("fanout", _ARRAY_FANOUT, opt))
                continue
            index_match = _INDEX_SEGMENT.match(path, position)
            if index_match is None:
                return None
            steps.append(
                ("index", int(index_match.group(1)), bool(index_match.group(2)))
            )
            position = index_match.end()
        if position < length and path[position] != ".":
            return None
    while position < length:
        field_match = _FIELD_SEGMENT.match(path, position)
        if field_match is None:
            return None
        steps.append(("field", field_match.group(1), bool(field_match.group(2))))
        position = field_match.end()
        while position < length and path[position] == "[":
            if path.startswith(_ARRAY_FANOUT, position):
                position += 2
                opt = position < length and path[position] == "?"
                if opt:
                    position += 1
                steps.append(("fanout", _ARRAY_FANOUT, opt))
                continue
            index_match = _INDEX_SEGMENT.match(path, position)
            if index_match is None:
                return None
            steps.append(
                ("index", int(index_match.group(1)), bool(index_match.group(2)))
            )
            position = index_match.end()
    return steps


def _resolve_segments(
    current: Any,
    segments: list[str | int],
    *,
    walked: str = "",
) -> Any:
    steps = [
        ("fanout", _ARRAY_FANOUT, False)
        if seg == _ARRAY_FANOUT
        else ("index", seg, False)
        if isinstance(seg, int)
        else ("field", seg, False)
        for seg in segments
    ]
    return _resolve_steps(current, steps, walked=walked, fanout_as_stream=False)


def _resolve_steps(
    current: Any,
    steps: list[tuple[str, Any, bool]],
    *,
    walked: str = "",
    fanout_as_stream: bool = False,
) -> Any:
    for idx, (kind, segment, optional) in enumerate(steps):
        if kind == "fanout":
            if not isinstance(current, list):
                if optional:
                    return [] if not fanout_as_stream else _FanoutStream([])
                raise _path_error(f"{walked}[]", why="not_a_list")
            remaining = steps[idx + 1 :]
            mapped = [
                _resolve_steps(
                    item,
                    remaining,
                    walked=f"{walked}[{i}]",
                    fanout_as_stream=False,
                )
                for i, item in enumerate(current)
            ]
            return _FanoutStream(mapped) if fanout_as_stream else mapped
        if kind == "index":
            walked += f"[{segment}]"
            if not isinstance(current, list):
                if optional:
                    return None
                raise _path_error(walked, why="not_a_list")
            if segment >= len(current):
                if optional:
                    return None
                raise _path_error(walked, why="index_out_of_range", length=len(current))
            current = current[segment]
            continue
        walked += f".{segment}" if walked else segment
        if not isinstance(current, dict):
            if optional:
                return None
            raise _path_error(walked, why="not_an_object")
        if segment not in current:
            if optional:
                return None
            available = sorted(str(key) for key in current)[:20]
            extra: dict[str, Any] = {"available_keys": available}
            if len(current) > 20:
                extra["available_keys_truncated"] = True
            raise _path_error(walked, why="missing_field", **extra)
        current = current[segment]
    return current


def resolve_path(payload: Any, segments: list[str | int]) -> Any:
    """Resolve segments against the payload, raising when a step is missing."""
    return _resolve_segments(payload, segments)


def _path_error(field: str, *, why: str, **extra: Any) -> ValidationError:
    return ValidationError(
        "The projection path does not exist in this response.",
        details={"path_fragment": field, "reason": why, **extra},
    )


def _unsupported_expr(path: str, detail: str | None = None) -> ValidationError:
    if path.lstrip().startswith("{"):
        msg = (
            "Object-literal construction '{...}' is not supported by --jq; use dotted paths or "
            "filters such as '.data.field', '.data.items[].name', or '.data | keys'."
        )
    else:
        msg = (
            "Projection supports '.', dotted paths, '[index]', '[]' fan-out, '?' optional steps, "
            "'|', '//', length, keys, keys_unsorted, values, type, first, last, empty, map(...), and select(...)."
        )
    if detail:
        msg = f"{msg} ({detail})"
    return ValidationError(msg, details={"reason": "unsupported_path", "path": path})


def _split_top_level(expr: str, sep: str) -> list[str]:
    parts: list[str] = []
    paren = 0
    bracket = 0
    brace = 0
    in_quote: str | None = None
    escaped = False
    start = 0
    i = 0
    sep_len = len(sep)
    while i < len(expr):
        ch = expr[i]
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\" and in_quote == '"':
                escaped = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif paren == 0 and bracket == 0 and brace == 0 and expr.startswith(sep, i):
            parts.append(expr[start:i].strip())
            i += sep_len
            start = i
            continue
        i += 1
    parts.append(expr[start:].strip())
    return parts


def _strip_outer_parens(expr: str) -> str:
    text = expr.strip()
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        in_quote: str | None = None
        escaped = False
        wraps_all = True
        for i, ch in enumerate(text):
            if in_quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\" and in_quote == '"':
                    escaped = True
                elif ch == in_quote:
                    in_quote = None
                continue
            if ch in ('"', "'"):
                in_quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(text) - 1:
                    wraps_all = False
                    break
        if not wraps_all:
            break
        text = text[1:-1].strip()
    return text


def _extract_call(text: str, name: str) -> str | None:
    prefix = f"{name}("
    if not text.startswith(prefix) or not text.endswith(")"):
        return None
    depth = 0
    in_quote: str | None = None
    escaped = False
    for i, ch in enumerate(text):
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\" and in_quote == '"':
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[len(prefix) : -1].strip() if i == len(text) - 1 else None
    return None


def _split_keyword_top_level(expr: str, keyword: str) -> list[str]:
    """Split on ` or ` / ` and ` outside quotes and delimiters."""
    parts: list[str] = []
    paren = 0
    bracket = 0
    brace = 0
    in_quote: str | None = None
    escaped = False
    start = 0
    i = 0
    kw_len = len(keyword)
    expr_len = len(expr)
    while i < expr_len:
        ch = expr[i]
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\" and in_quote == '"':
                escaped = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif (
            paren == 0
            and bracket == 0
            and brace == 0
            and i > 0
            and i + kw_len < expr_len
            and expr.startswith(keyword, i)
            and (expr[i - 1].isspace() or expr[i - 1] in (")", "]", '"', "'"))
            and (
                expr[i + kw_len].isspace()
                or expr[i + kw_len] in ("(", "[", '"', "'", ".")
            )
        ):
            parts.append(expr[start:i].strip())
            i += kw_len
            start = i
            continue
        i += 1
    parts.append(expr[start:].strip())
    return parts


def _parse_literal(text: str) -> tuple[bool, Any]:
    s = text.strip()
    if s == "true":
        return True, True
    if s == "false":
        return True, False
    if s == "null":
        return True, None
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return True, json.loads(s)
        except ValueError:
            return False, None
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        inner = s[1:-1]
        i = 0
        while i < len(inner):
            if inner[i] == "\\":
                if i + 1 >= len(inner):
                    return False, None
                i += 2
                continue
            if inner[i] == "'":
                return False, None
            i += 1
        return True, inner
    if _INT_LIT_RE.fullmatch(s):
        return True, int(s)
    if _FLOAT_LIT_RE.fullmatch(s):
        return True, float(s)
    return False, None


def _compile_predicate(expr: str, original_path: str):
    text = _strip_outer_parens(expr)
    if not text:
        raise _unsupported_expr(original_path, "empty predicate")

    or_parts = _split_keyword_top_level(text, "or")
    if len(or_parts) > 1:
        sub = [_compile_predicate(part, original_path) for part in or_parts]
        return lambda val: any(_is_truthy(fn(val)) for fn in sub)

    and_parts = _split_keyword_top_level(text, "and")
    if len(and_parts) > 1:
        sub = [_compile_predicate(part, original_path) for part in and_parts]
        return lambda val: all(_is_truthy(fn(val)) for fn in sub)

    if text == "not":
        return lambda val: not _is_truthy(val)
    if len(text) > 3 and text.startswith("not") and text[3].isspace():
        inner = _compile_predicate(text[4:], original_path)
        return lambda val: not _is_truthy(inner(val))
    not_arg = _extract_call(text, "not")
    if not_arg is not None:
        inner = _compile_predicate(not_arg, original_path)
        return lambda val: not _is_truthy(inner(val))

    for op in ("==", "!=", "<=", ">=", "<", ">"):
        op_parts = _split_top_level(text, op)
        if len(op_parts) == 2:
            lhs_fn = _compile_value_expr(op_parts[0], original_path)
            rhs_fn = _compile_value_expr(op_parts[1], original_path)
            return _make_comparator(op, lhs_fn, rhs_fn)
        if len(op_parts) > 2:
            raise _unsupported_expr(original_path, f"chained '{op}'")

    return _compile_value_expr(text, original_path)


def _make_comparator(op: str, lhs_fn, rhs_fn):
    def _eval(val: Any) -> bool:
        left = _unwrap_stream(lhs_fn(val))
        right = _unwrap_stream(rhs_fn(val))
        if op == "==":
            return (left == right and type(left) is type(right)) or (
                isinstance(left, (int, float))
                and not isinstance(left, bool)
                and isinstance(right, (int, float))
                and not isinstance(right, bool)
                and left == right
            )
        if op == "!=":
            return not (
                (left == right and type(left) is type(right))
                or (
                    isinstance(left, (int, float))
                    and not isinstance(left, bool)
                    and isinstance(right, (int, float))
                    and not isinstance(right, bool)
                    and left == right
                )
            )
        if (
            left is None
            or right is None
            or isinstance(left, bool)
            or isinstance(right, bool)
        ):
            return False
        if type(left) is not type(right) and not (
            isinstance(left, (int, float)) and isinstance(right, (int, float))
        ):
            return False
        if op == "<":
            return left < right
        if op == "<=":
            return left <= right
        if op == ">":
            return left > right
        return left >= right

    return _eval


def _is_truthy(value: Any) -> bool:
    return value is not _EMPTY and value is not None and value is not False


def _compile_value_expr(expr: str, original_path: str):
    text = _strip_outer_parens(expr)
    if not text:
        raise _unsupported_expr(original_path, "empty expression")
    if "|" in text:
        stages = _split_top_level(text, "|")
        if len(stages) > 1:
            return _compile_pipeline(text, original_path)

    is_lit, lit_val = _parse_literal(text)
    if is_lit:
        return lambda _val, _v=lit_val: _v

    for fn_name in ("contains", "startswith", "endswith", "has"):
        arg_text = _extract_call(text, fn_name)
        if arg_text is not None:
            arg_fn = _compile_value_expr(arg_text, original_path)
            return _make_string_or_key_fn(fn_name, arg_fn)

    return _compile_stage(text, original_path)


def _make_string_or_key_fn(fn_name: str, arg_fn):
    def _eval(val: Any) -> bool:
        target = _unwrap_stream(val)
        arg = _unwrap_stream(arg_fn(val))
        if fn_name == "has":
            if isinstance(target, dict) and isinstance(arg, str):
                return arg in target
            if (
                isinstance(target, list)
                and isinstance(arg, int)
                and not isinstance(arg, bool)
            ):
                return 0 <= arg < len(target)
            return False
        if not isinstance(arg, str):
            return False
        if fn_name == "contains":
            if isinstance(target, str):
                return arg in target
            if isinstance(target, list):
                return arg in target
            return False
        if not isinstance(target, str):
            return False
        if fn_name == "startswith":
            return target.startswith(arg)
        return target.endswith(arg)

    return _eval


def _apply_builtin(name: str, value: Any, original_path: str) -> Any:
    if name == "empty":
        return _EMPTY
    if name == "type":
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, (int, float)):
            return "number"
        if isinstance(value, str):
            return "string"
        if isinstance(value, list):
            return "array"
        if isinstance(value, dict):
            return "object"
        return type(value).__name__
    if name == "length":
        if value is None:
            return 0
        if isinstance(value, (str, list, dict)):
            return len(value)
        raise ValidationError(
            "Cannot compute length of a scalar value.",
            details={"reason": "invalid_jq_operand", "filter": "length"},
        )
    if name == "keys":
        if isinstance(value, dict):
            return sorted(str(k) for k in value)
        if isinstance(value, list):
            return list(range(len(value)))
        raise ValidationError(
            "keys requires an object or array.",
            details={"reason": "invalid_jq_operand", "filter": "keys"},
        )
    if name == "keys_unsorted":
        if isinstance(value, dict):
            return list(value.keys())
        if isinstance(value, list):
            return list(range(len(value)))
        raise ValidationError(
            "keys_unsorted requires an object or array.",
            details={"reason": "invalid_jq_operand", "filter": "keys_unsorted"},
        )
    if name == "values":
        if isinstance(value, dict):
            return list(value.values())
        if isinstance(value, list):
            return list(value)
        raise ValidationError(
            "values requires an object or array.",
            details={"reason": "invalid_jq_operand", "filter": "values"},
        )
    if name == "first":
        if isinstance(value, list):
            if not value:
                raise _path_error("first", why="index_out_of_range", length=0)
            return value[0]
        raise ValidationError(
            "first requires an array.",
            details={"reason": "invalid_jq_operand", "filter": "first"},
        )
    if name == "last":
        if isinstance(value, list):
            if not value:
                raise _path_error("last", why="index_out_of_range", length=0)
            return value[-1]
        raise ValidationError(
            "last requires an array.",
            details={"reason": "invalid_jq_operand", "filter": "last"},
        )
    raise _unsupported_expr(original_path, f"unknown filter {name!r}")


def _compile_stage(stage: str, original_path: str):
    text = _strip_outer_parens(stage)
    if not text:
        raise _unsupported_expr(original_path, "empty stage")

    if "|" in text:
        stages = _split_top_level(text, "|")
        if len(stages) > 1:
            return _compile_pipeline(text, original_path)

    alt_parts = _split_top_level(text, "//")
    if len(alt_parts) > 1:
        if any(not p for p in alt_parts):
            raise _unsupported_expr(original_path, "empty operand around '//'")
        sub_fns = [_compile_value_expr(part, original_path) for part in alt_parts]

        def _eval_alt_fns(item: Any, fns: list[Any]) -> Any:
            last_res: Any = None
            for idx, fn in enumerate(fns):
                res = fn(item)
                last_res = res
                if isinstance(res, _FanoutStream):
                    non_empty = [el for el in res.items if el is not _EMPTY]
                    if not non_empty:
                        if idx == len(fns) - 1:
                            return _FanoutStream([])
                        continue
                    tail = fns[idx + 1 :]
                    if not tail:
                        return _FanoutStream(non_empty)
                    mapped: list[Any] = []
                    for el in non_empty:
                        if _is_truthy(el):
                            mapped.append(el)
                        else:
                            _append_alt_value(mapped, _eval_alt_fns(item, tail))
                    return _FanoutStream(mapped)
                if _is_truthy(res):
                    return res
            return last_res

        def _eval_alt(val: Any) -> Any:
            if isinstance(val, _FanoutStream):
                mapped_items: list[Any] = []
                for item in val.items:
                    if item is _EMPTY:
                        continue
                    _append_alt_value(mapped_items, _eval_alt_fns(item, sub_fns))
                return _FanoutStream(mapped_items)
            return _eval_alt_fns(val, sub_fns)

        return _eval_alt

    is_lit, lit_val = _parse_literal(text)
    if is_lit:
        return lambda _val, _v=lit_val: _v

    select_arg = _extract_call(text, "select")
    if select_arg is not None:
        pred_fn = _compile_predicate(select_arg, original_path)

        def _eval_select(val: Any) -> Any:
            if isinstance(val, _FanoutStream):
                kept = [
                    item
                    for item in val.items
                    if item is not _EMPTY and _is_truthy(pred_fn(item))
                ]
                return _FanoutStream(kept)
            return val if _is_truthy(pred_fn(val)) else _EMPTY

        return _eval_select

    map_arg = _extract_call(text, "map")
    if map_arg is not None:
        inner_fn = _compile_pipeline(map_arg, original_path)

        def _eval_map(val: Any) -> Any:
            target = val.items if isinstance(val, _FanoutStream) else val
            if not isinstance(target, list):
                raise _path_error("map", why="not_a_list")
            out = []
            for item in target:
                res = inner_fn(item)
                if res is not _EMPTY:
                    out.append(_unwrap_stream(res))
            return out

        return _eval_map

    for fn_name in ("contains", "startswith", "endswith", "has"):
        arg_text = _extract_call(text, fn_name)
        if arg_text is not None:
            arg_fn = _compile_value_expr(arg_text, original_path)
            return _make_string_or_key_fn(fn_name, arg_fn)

    if text in {
        "length",
        "keys",
        "keys_unsorted",
        "values",
        "type",
        "first",
        "last",
        "empty",
    }:

        def _eval_builtin(val: Any, _name: str = text) -> Any:
            if isinstance(val, _FanoutStream):
                if _name in {"first", "last"}:
                    items = [i for i in val.items if i is not _EMPTY]
                    if not items:
                        return _EMPTY
                    return items[0] if _name == "first" else items[-1]
                return _FanoutStream(
                    [
                        _apply_builtin(_name, item, original_path)
                        for item in val.items
                        if item is not _EMPTY
                    ]
                )
            return _apply_builtin(_name, val, original_path)

        return _eval_builtin

    if text.startswith("."):
        steps = _parse_path_steps(text)
        if steps is None:
            raise _unsupported_expr(original_path)

        def _eval_path(val: Any, _steps=steps) -> Any:
            if not _steps:
                return val
            if isinstance(val, _FanoutStream):
                mapped_items: list[Any] = []
                for item in val.items:
                    if item is _EMPTY:
                        continue
                    res = _resolve_steps(item, _steps, fanout_as_stream=True)
                    if isinstance(res, _FanoutStream):
                        mapped_items.extend(res.items)
                    else:
                        mapped_items.append(res)
                return _FanoutStream(mapped_items)
            return _resolve_steps(val, _steps, fanout_as_stream=True)

        return _eval_path

    raise _unsupported_expr(original_path)


def _compile_pipeline(expr: str, original_path: str):
    stages = _split_top_level(expr.strip(), "|")
    if not stages or any(not stage for stage in stages):
        raise _unsupported_expr(original_path, "empty pipeline stage")
    compiled = [_compile_stage(stage, original_path) for stage in stages]

    def _run(payload: Any) -> Any:
        current = payload
        for fn in compiled:
            if current is _EMPTY:
                return _EMPTY
            current = fn(current)
        return current

    return _run


def project_response(payload: dict[str, Any], *, path: str) -> Any:
    """Return the projected value for `path`, or None when the response is not successful.

    A failed response is never projected: the caller must print the error rather
    than a value that does not exist. Syntax validation always runs first.
    """
    if len(path) > MAX_PATH_LENGTH:
        raise ValidationError(
            "Projection path is too long.",
            details={"length": len(path), "max": MAX_PATH_LENGTH},
        )
    evaluator = _compile_pipeline(path, path)
    if not payload.get("ok"):
        return None
    return _unwrap_stream(evaluator(payload))


def render_value_only(
    payload: Any,
    *,
    pretty: bool = False,
    compact: bool = False,
) -> str:
    """Render a projected value for direct shell use.

    Scalars print as plain text so `$(...)` yields the value itself. Structures
    stay JSON, because a lossy text form would hide the shape.
    """
    if payload is _EMPTY or payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, bool):
        return "true" if payload else "false"
    if isinstance(payload, (int, float)):
        return str(payload)
    if pretty:
        return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if compact:
        return json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        )
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)
