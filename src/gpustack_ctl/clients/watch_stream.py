"""Shared collection watch streaming helpers."""

from __future__ import annotations

from argparse import ArgumentParser, ArgumentTypeError, Namespace
from collections.abc import Callable
from math import isfinite
from time import monotonic
from typing import Any

from ..core.control_input import positive_int
from ..core.errors import (
    APIError,
    ArgumentError,
    DependencyError,
)
from ..core.redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)
from ..core.value_utils import (
    header_value,
    int_or_none,
    strict_json_loads,
)

DEFAULT_WATCH_TIMEOUT_SECONDS = 60.0
MAX_WATCH_TIMEOUT_SECONDS = 3600.0
DEFAULT_MAX_WATCH_EVENTS = 1000
MAX_WATCH_EVENTS_LIMIT = 10000
MAX_WATCH_LINE_BYTES = 1024 * 1024
MAX_WATCH_STREAM_BYTES = 64 * 1024 * 1024

_EVENT_TYPE_MAP: dict[Any, str] = {
    1: "created",
    2: "updated",
    3: "deleted",
    4: "unknown",
    5: "heartbeat",
    "created": "created",
    "updated": "updated",
    "deleted": "deleted",
    "unknown": "unknown",
    "heartbeat": "heartbeat",
    "added": "created",
    "modified": "updated",
}


def _positive_seconds(value: str) -> float:
    """Parse a finite watch timeout in (0, 3600] seconds for argparse."""
    try:
        seconds = float(value)
    except ValueError as exc:
        raise ArgumentTypeError("watch timeout must be finite and positive") from exc
    if not isfinite(seconds) or seconds <= 0 or seconds > MAX_WATCH_TIMEOUT_SECONDS:
        raise ArgumentTypeError(
            f"watch timeout must be finite, positive, and at most {int(MAX_WATCH_TIMEOUT_SECONDS)} seconds"
        )
    return seconds


def register_watch_options(parser: ArgumentParser) -> None:
    """Register --watch, --watch-timeout, and --max-events on a list subparser."""
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Stream live collection events until --max-events, --watch-timeout, or stream EOF.",
    )
    parser.add_argument(
        "--watch-timeout",
        type=_positive_seconds,
        default=DEFAULT_WATCH_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help="Maximum seconds to watch before exiting cleanly (0 < seconds <= 3600; default: 60).",
    )
    parser.add_argument(
        "--max-events",
        type=positive_int,
        default=None,
        metavar="N",
        help="Maximum resource events to emit before exiting (1..10000; default: 1000).",
    )


def validate_watch_timeout(value: Any) -> float:
    """Validate a finite watch timeout in (0, 3600] seconds."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value <= 0
        or value > MAX_WATCH_TIMEOUT_SECONDS
    ):
        raise ArgumentError(
            f"--watch-timeout must be a finite number greater than 0 and at most {int(MAX_WATCH_TIMEOUT_SECONDS)}.",
            details={"reason": "invalid_watch_timeout", "watch_timeout": value},
        )
    return float(value)


def validate_max_events(value: Any) -> int:
    """Validate --max-events when explicitly supplied."""
    if value is None:
        return DEFAULT_MAX_WATCH_EVENTS
    if type(value) is not int or value <= 0 or value > MAX_WATCH_EVENTS_LIMIT:
        raise ArgumentError(
            f"--max-events must be an integer between 1 and {MAX_WATCH_EVENTS_LIMIT}.",
            details={"reason": "invalid_max_events", "max_events": value},
        )
    return value


def validate_watch_arguments(args: Namespace, *, output_mode: str) -> None:
    """Validate --watch option bounds."""
    watch_timeout = getattr(args, "watch_timeout", DEFAULT_WATCH_TIMEOUT_SECONDS)
    if watch_timeout is not None:
        validate_watch_timeout(watch_timeout)
    max_events = getattr(args, "max_events", None)
    if max_events is not None:
        validate_max_events(max_events)


def _collection_path(collection_or_path: str) -> str:
    if collection_or_path.startswith("/"):
        return collection_or_path
    return f"/v2/{collection_or_path.replace('_', '-')}"


def _normalize_event_kind(raw_type: Any) -> str:
    if isinstance(raw_type, str):
        return _EVENT_TYPE_MAP.get(raw_type.strip().lower(), "unknown")
    return _EVENT_TYPE_MAP.get(raw_type, "unknown")


def _default_pretty_event_message(
    resource_name: str,
    event_kind: str,
    event_id: Any,
    item: Any,
) -> str:
    parts = [resource_name]
    if event_id is not None:
        parts.append(f"id={event_id}")
    if isinstance(item, dict):
        name = item.get("name")
        if isinstance(name, str) and name:
            parts.append(f"name={name}")
        state = item.get("state")
        if isinstance(state, str) and state:
            parts.append(f"state={state}")
    return f"{event_kind}: " + " ".join(parts)


def _complete_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped.startswith("{"):
        return None
    try:
        decoded = strict_json_loads(stripped)
    except ValueError:
        return None
    return decoded if isinstance(decoded, dict) else None


def _decode_watch_line(raw_line: bytes, *, path: str, max_line_bytes: int) -> str:
    if len(raw_line) > max_line_bytes:
        raise APIError(
            f"Watch stream line exceeded {max_line_bytes} byte safety limit.",
            code="watch_line_too_large",
            details={
                "path": path,
                "max_line_bytes": max_line_bytes,
                "line_bytes": len(raw_line),
            },
        )
    return raw_line.rstrip(b"\r").decode("utf-8", errors="replace")


def _scrub_changed_side(
    field: Any,
    value: Any,
    scrub_fn: Callable[[dict[str, Any]], Any],
) -> tuple[bool, Any]:
    cleaned = scrub_fn({field: value})
    if not isinstance(cleaned, dict) or field not in cleaned:
        return False, None
    if isinstance(value, list) and any(
        isinstance(elem, (dict, list)) for elem in value
    ):
        cleaned_elements: list[Any] = []
        for elem in value:
            kept, clean_elem = _scrub_changed_side(field, elem, scrub_fn)
            if not kept:
                return False, None
            cleaned_elements.append(clean_elem)
        return True, cleaned_elements
    return True, scrub_inline_secrets(redact_url_credentials(cleaned[field]))


def _scrub_changed_fields(
    raw_changed: Any,
    scrub_changed: Callable[[dict[str, Any]], dict[str, Any]] | None,
) -> dict[str, Any] | None:
    if not isinstance(raw_changed, dict):
        return None
    scrub_fn: Callable[[dict[str, Any]], Any] = (
        scrub_changed if scrub_changed is not None else redact_sensitive_fields
    )
    scrubbed: dict[str, Any] = {}
    for field, diff_val in raw_changed.items():
        safe_field = (
            scrub_inline_secrets(redact_url_credentials(field))
            if isinstance(field, str)
            else field
        )
        if isinstance(diff_val, (list, tuple)) and len(diff_val) == 2:
            kept_a, clean_a = _scrub_changed_side(field, diff_val[0], scrub_fn)
            if not kept_a:
                continue
            kept_b, clean_b = _scrub_changed_side(field, diff_val[1], scrub_fn)
            if not kept_b:
                continue
            scrubbed[safe_field] = [clean_a, clean_b]
        else:
            kept, clean_val = _scrub_changed_side(field, diff_val, scrub_fn)
            if not kept:
                continue
            scrubbed[safe_field] = clean_val
    return scrubbed


def watch_collection(
    client: Any,
    collection_or_path: str,
    *,
    params: dict[str, Any] | None = None,
    resource_name: str,
    scrub_item: Callable[[Any], Any],
    scrub_changed: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    watch_timeout: float = DEFAULT_WATCH_TIMEOUT_SECONDS,
    max_events: int | None = DEFAULT_MAX_WATCH_EVENTS,
    events: Any,
    pretty_formatter: Callable[[str, dict[str, Any]], str] | None = None,
    max_line_bytes: int = MAX_WATCH_LINE_BYTES,
    max_stream_bytes: int = MAX_WATCH_STREAM_BYTES,
) -> dict[str, Any]:
    """Stream bounded watch events for a collection through EventStream."""
    import httpx

    from .gpustack_adapter import HTTP_ERROR_CODE_MAP, adapt_client

    timeout_seconds = validate_watch_timeout(watch_timeout)
    effective_max_events = validate_max_events(max_events)
    path = _collection_path(collection_or_path)
    request_params = dict(params or {})
    ignored_sort = request_params.pop("sort_by", None)
    request_params["watch"] = "true"

    adapter = adapt_client(client)
    httpx_client = adapter._get_httpx_client()
    if not callable(getattr(httpx_client, "stream", None)):
        raise DependencyError(
            f"GPUStack HTTP client does not support watching {resource_name}."
        )
    target = adapter._request_target("get", path, httpx_client)

    events.emit(
        "start",
        {
            "message": f"Watching {resource_name}; waiting for events. Ctrl+C stops watching.",
            "resource": resource_name,
            "watch_timeout": timeout_seconds,
            "max_events": effective_max_events,
        },
    )
    if ignored_sort:
        events.emit(
            "warning",
            {
                "code": "watch_sort_by_ignored",
                "message": "--sort-by is not applied to server watch streams.",
                "details": {"sort_by": str(ignored_sort)},
            },
        )

    emitted_count = 0
    exit_reason = "stream_ended"
    sse_data_lines: list[str] = []
    json_lines: list[str] = []
    json_depth = 0
    json_in_string = False
    json_escape = False
    content_type = ""
    deadline = monotonic() + timeout_seconds

    def _emit_item(
        *,
        event_kind: str,
        raw_item: Any,
        event_id: Any,
        raw_changed: Any,
    ) -> bool:
        nonlocal emitted_count, exit_reason
        scrubbed = scrub_inline_secrets(
            redact_url_credentials(redact_sensitive_fields(scrub_item(raw_item)))
        )
        if event_id is None and isinstance(scrubbed, dict):
            event_id = scrubbed.get("id")
        scrubbed_changed = _scrub_changed_fields(raw_changed, scrub_changed)

        event_payload: dict[str, Any] = {
            "resource": resource_name,
            "event_type": event_kind,
            "id": event_id,
            "item": scrubbed,
        }
        if isinstance(scrubbed_changed, dict) and scrubbed_changed:
            event_payload["changed_fields"] = scrubbed_changed
        if not events.jsonl:
            if pretty_formatter is not None:
                pretty_arg = (
                    scrubbed if isinstance(scrubbed, dict) else {"value": scrubbed}
                )
                message = pretty_formatter(event_kind, pretty_arg)
            else:
                message = _default_pretty_event_message(
                    resource_name, event_kind, event_id, scrubbed
                )
            if message:
                event_payload["message"] = message

        events.emit(event_kind, event_payload)
        emitted_count += 1
        if emitted_count >= effective_max_events:
            exit_reason = "max_events"
            return True
        return False

    def _emit_decoded(decoded: dict[str, Any]) -> bool:
        if "type" in decoded and "data" in decoded:
            event_kind = _normalize_event_kind(decoded.get("type"))
            if event_kind == "heartbeat":
                return False
            return _emit_item(
                event_kind=event_kind,
                raw_item=decoded.get("data"),
                event_id=decoded.get("id"),
                raw_changed=decoded.get("changed_fields"),
            )
        if isinstance(decoded.get("items"), list) and isinstance(
            decoded.get("pagination"), dict
        ):
            events.emit(
                "warning",
                {
                    "code": "watch_non_streaming_snapshot",
                    "message": (
                        f"Upstream {path} returned a non-streaming PaginatedList "
                        "snapshot instead of an SSE stream; emitting snapshot items."
                    ),
                    "path": path,
                },
            )
            for item in decoded["items"]:
                item_id = item.get("id") if isinstance(item, dict) else None
                if _emit_item(
                    event_kind="snapshot",
                    raw_item=item,
                    event_id=item_id,
                    raw_changed=None,
                ):
                    return True
            return False
        return _emit_item(
            event_kind="event",
            raw_item=decoded,
            event_id=decoded.get("id"),
            raw_changed=None,
        )

    def _emit_payload_text(payload_text: str) -> bool:
        try:
            decoded = strict_json_loads(payload_text)
        except ValueError:
            events.emit(
                "warning",
                {
                    "code": "watch_invalid_event",
                    "message": "Skipped malformed watch event payload.",
                },
            )
            return False
        if not isinstance(decoded, dict):
            events.emit(
                "warning",
                {
                    "code": "watch_invalid_event",
                    "message": "Skipped non-object watch event payload.",
                },
            )
            return False
        return _emit_decoded(decoded)

    def _reset_json_buffer() -> None:
        nonlocal json_depth, json_in_string, json_escape
        json_lines.clear()
        json_depth = 0
        json_in_string = False
        json_escape = False

    def _flush_json_buffer() -> bool:
        if not json_lines:
            return False
        payload = "\n".join(json_lines)
        _reset_json_buffer()
        return _emit_payload_text(payload)

    def _accumulate_json_line(line_text: str) -> bool:
        nonlocal json_depth, json_in_string, json_escape
        for ch in line_text:
            if json_in_string:
                if json_escape:
                    json_escape = False
                elif ch == "\\":
                    json_escape = True
                elif ch == '"':
                    json_in_string = False
                continue
            if ch == '"':
                json_in_string = True
            elif ch == "{":
                json_depth += 1
            elif ch == "}":
                json_depth -= 1
        json_lines.append(line_text)
        if json_depth <= 0 and not json_in_string:
            return _flush_json_buffer()
        return False

    def _handle_line(line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            if json_lines:
                return False
            if sse_data_lines:
                payload = "\n".join(sse_data_lines)
                sse_data_lines.clear()
                return _emit_payload_text(payload)
            return False
        if content_type == "application/json":
            if json_lines or stripped.startswith("{"):
                return _accumulate_json_line(stripped)
            return _emit_payload_text(stripped)
        if json_lines and json_in_string:
            return _accumulate_json_line(stripped)
        if (
            stripped.startswith((":", "data:", "event:", "id:", "retry:"))
            and json_lines
            and _flush_json_buffer()
        ):
            return True
        if stripped.startswith(":"):
            return False
        if stripped.startswith("data:"):
            part = stripped[5:]
            if part.startswith(" "):
                part = part[1:]
            if part == "[DONE]":
                sse_data_lines.clear()
                return False
            sse_data_lines.append(part)
            parsed = _complete_json_object("\n".join(sse_data_lines))
            if parsed is not None:
                sse_data_lines.clear()
                return _emit_decoded(parsed)
            return False
        if stripped.startswith(("event:", "id:", "retry:")):
            return False
        if sse_data_lines:
            payload = "\n".join(sse_data_lines)
            sse_data_lines.clear()
            if _emit_payload_text(payload):
                return True
        if json_lines or stripped.startswith("{"):
            return _accumulate_json_line(stripped)
        return _emit_payload_text(stripped)

    headers_received = False
    request_timeout = httpx.Timeout(
        None,
        connect=min(10.0, timeout_seconds),
        read=timeout_seconds,
        write=10.0,
        pool=10.0,
    )
    try:
        with httpx_client.stream(
            "GET",
            target,
            params=request_params,
            headers={
                "Accept": "text/event-stream",
                "Accept-Encoding": "identity",
            },
            timeout=request_timeout,
            follow_redirects=False,
        ) as response:
            headers_received = True
            status_code = (
                int_or_none(getattr(response, "status_code", None), coerce=True) or 0
            )
            if not 200 <= status_code < 300:
                raise APIError(
                    "GPUStack watch stream returned a non-success response.",
                    code=HTTP_ERROR_CODE_MAP.get(status_code, "api_error"),
                    details={
                        "status_code": status_code,
                        "retry_after": header_value(
                            getattr(response, "headers", None), "Retry-After"
                        ),
                        "path": path,
                    },
                )
            encoding = (
                (
                    header_value(getattr(response, "headers", None), "Content-Encoding")
                    or "identity"
                )
                .strip()
                .lower()
            )
            if encoding not in {"", "identity"}:
                raise APIError(
                    "Compressed watch streams are unsupported.",
                    code="watch_encoding_unsupported",
                    details={"path": path, "content_encoding": encoding},
                )
            content_type = (
                (header_value(getattr(response, "headers", None), "Content-Type") or "")
                .split(";", 1)[0]
                .strip()
                .lower()
            )

            buffer = bytearray()
            total_bytes = 0
            stopped = False
            for chunk in response.iter_bytes():
                if monotonic() >= deadline:
                    exit_reason = "watch_timeout"
                    stopped = True
                    break
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > max_stream_bytes:
                    raise APIError(
                        f"Watch stream exceeded {max_stream_bytes} byte safety limit.",
                        code="watch_stream_too_large",
                        details={
                            "path": path,
                            "max_bytes": max_stream_bytes,
                            "bytes_read": total_bytes,
                        },
                    )
                buffer.extend(chunk)
                while True:
                    nl = buffer.find(b"\n")
                    if nl < 0:
                        if len(buffer) > max_line_bytes:
                            raise APIError(
                                f"Watch stream line exceeded {max_line_bytes} byte safety limit.",
                                code="watch_line_too_large",
                                details={
                                    "path": path,
                                    "max_line_bytes": max_line_bytes,
                                    "line_bytes": len(buffer),
                                },
                            )
                        break
                    raw_line = bytes(buffer[:nl])
                    del buffer[: nl + 1]
                    line_text = _decode_watch_line(
                        raw_line, path=path, max_line_bytes=max_line_bytes
                    )
                    if _handle_line(line_text):
                        stopped = True
                        break
                    if monotonic() >= deadline:
                        exit_reason = "watch_timeout"
                        stopped = True
                        break
                if stopped:
                    break

            if not stopped and buffer:
                line_text = _decode_watch_line(
                    bytes(buffer), path=path, max_line_bytes=max_line_bytes
                )
                stopped = _handle_line(line_text)
            if not stopped and sse_data_lines:
                payload = "\n".join(sse_data_lines)
                sse_data_lines.clear()
                _emit_payload_text(payload)
            if not stopped and json_lines:
                _flush_json_buffer()
    except httpx.ReadTimeout:
        if not headers_received:
            raise APIError(
                "GPUStack watch stream connection timed out.",
                code="remote_unavailable",
                details={"path": path, "exception_type": "ReadTimeout"},
            ) from None
        exit_reason = "watch_timeout"
    except httpx.TransportError as exc:
        mapped = adapter._map_transport_exception(
            exc, operation="http_get", details={"path": path}
        )
        if mapped is not None:
            raise mapped from exc
        raise APIError(
            "GPUStack watch stream connection failed.",
            code="remote_unavailable",
            details={"path": path, "exception_type": type(exc).__name__},
        ) from None

    events.emit(
        "end",
        {
            "reason": exit_reason,
            "event_count": emitted_count,
            "exit_code": 0,
        },
    )
    return {
        "resource": resource_name,
        "event_count": emitted_count,
        "reason": exit_reason,
    }
