"""Shared, side-effect-free helpers for human-readable CLI rendering."""

from __future__ import annotations

import json
import os
import re
import shutil
import unicodedata
from collections.abc import Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from math import isfinite
from typing import Any, TextIO

from .terminal import terminal_text

_WIDE_TABLES: ContextVar[bool] = ContextVar("gpustackctl_wide_tables", default=False)
_COMPACT_JSON: ContextVar[bool] = ContextVar("gpustackctl_compact_json", default=False)


@contextmanager
def wide_output_scope(enabled: bool = True) -> Iterator[None]:
    """Control whether pretty tables bypass terminal width truncation."""
    token = _WIDE_TABLES.set(bool(enabled))
    try:
        yield
    finally:
        _WIDE_TABLES.reset(token)


@contextmanager
def compact_output_scope(enabled: bool = True) -> Iterator[None]:
    """Control whether JSON output is emitted without indentation."""
    token = _COMPACT_JSON.set(bool(enabled))
    try:
        yield
    finally:
        _COMPACT_JSON.reset(token)


_ANSI_BOLD = "\x1b[1m"
_ANSI_DIM = "\x1b[2m"
_ANSI_RED = "\x1b[31m"
_ANSI_GREEN = "\x1b[32m"
_ANSI_YELLOW = "\x1b[33m"
_ANSI_BOLD_RED = "\x1b[1;31m"
_ANSI_RESET = "\x1b[0m"
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]"
)

_STATUS_COLORS = {
    "ready": _ANSI_GREEN,
    "running": _ANSI_GREEN,
    "succeeded": _ANSI_GREEN,
    "matched": _ANSI_GREEN,
    "ok": _ANSI_GREEN,
    "healthy": _ANSI_GREEN,
    "verified": _ANSI_GREEN,
    "compatible": _ANSI_GREEN,
    "complete": _ANSI_GREEN,
    "completed": _ANSI_GREEN,
    "passed": _ANSI_GREEN,
    "supported": _ANSI_GREEN,
    "error": _ANSI_RED,
    "failed": _ANSI_RED,
    "unhealthy": _ANSI_RED,
    "mismatched": _ANSI_RED,
    "incompatible": _ANSI_RED,
    "aborted": _ANSI_RED,
    "unverified": _ANSI_RED,
    "unreachable": _ANSI_RED,
    "stopped": _ANSI_YELLOW,
    "paused": _ANSI_YELLOW,
    "blocked": _ANSI_YELLOW,
    "partial": _ANSI_YELLOW,
    "warning": _ANSI_YELLOW,
    "degraded": _ANSI_YELLOW,
    "pending": _ANSI_YELLOW,
    "cleanup_pending": _ANSI_YELLOW,
    "deletion_pending": _ANSI_YELLOW,
    "starting": _ANSI_YELLOW,
    "downloading": _ANSI_YELLOW,
    "incomplete": _ANSI_YELLOW,
    "inconclusive": _ANSI_YELLOW,
    "maintenance": _ANSI_YELLOW,
    "unknown": _ANSI_DIM,
    "not_checked": _ANSI_DIM,
    "not_sent": _ANSI_DIM,
    "not_requested": _ANSI_DIM,
    "skipped": _ANSI_DIM,
    "unavailable": _ANSI_DIM,
}

_STATUS_TABLE_HEADERS = frozenset(
    {
        "STATE",
        "STATUS",
        "HEALTH",
        "HEALTHY",
        "PHASE",
        "VERDICT",
        "COMPATIBLE",
        "OUTCOME",
        "REQUEST_OUTCOME",
        "OBSERVATION",
        "CONFIGURATION",
        "RUNTIME",
        "VERIFICATION",
        "RUN_STATUS",
        "ATTRIBUTION",
        "ELIGIBLE",
    }
)

_STATUS_KEYS = frozenset(
    {
        "state",
        "status",
        "lifecycle_state",
        "run_status",
        "phase",
        "verdict",
        "feasible",
        "compatible",
        "request_outcome",
        "observation",
        "verification",
        "configuration",
        "runtime",
        "capacity_released",
        "replica_convergence",
        "health",
        "healthy",
        "attribution",
        "cleanup_status",
        "recreation_status",
        "route_cleanup",
        "resource",
    }
)

TABLE_LABELS = {
    "worker_name": "WORKER",
    "temperature": "TEMP(°C)",
    "core.utilization_rate": "GPU%",
    "memory.utilization_rate": "VRAM%",
}


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _env_flag_enabled(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if not normalized:
        return None
    return normalized not in {"0", "false", "no", "off"}


def use_ansi_color(stream: TextIO) -> bool:
    """Enable restrained ANSI styling only on interactive color-capable terminals."""
    no_color = os.environ.get("NO_COLOR")
    if no_color:
        return False
    if (
        _env_flag_enabled("FORCE_COLOR") is True
        or _env_flag_enabled("CLICOLOR_FORCE") is True
    ):
        return True
    if no_color is not None:
        return False
    if _env_flag_enabled("CLICOLOR") is False:
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except (OSError, ValueError):
        return False


def _is_status_header(header: str) -> bool:
    upper = header.strip().upper()
    return upper in _STATUS_TABLE_HEADERS or upper.endswith(
        ("_STATE", "_STATUS", "_PHASE", "_OUTCOME")
    )


def _is_status_key(key: str) -> bool:
    lower = key.strip().lower()
    return lower in _STATUS_KEYS or lower.endswith(
        ("_state", "_status", "_phase", "_outcome")
    )


def _style_status_token(text: str, *, color_enabled: bool) -> str:
    safe = terminal_text(text)
    if not color_enabled:
        return safe
    ansi = _STATUS_COLORS.get(safe.strip().lower())
    if ansi is None:
        return safe
    return f"{ansi}{safe}{_ANSI_RESET}"


def style_status_token(stream: TextIO, text: str, *, key: str | None = None) -> str:
    """Style a status token on ANSI streams, optionally resolving color via key."""
    safe = terminal_text(text)
    if not use_ansi_color(stream):
        return safe
    lookup = (key if key is not None else safe).strip().lower()
    ansi = _STATUS_COLORS.get(lookup)
    if ansi is None:
        return safe
    return f"{ansi}{safe}{_ANSI_RESET}"


def style_heading(stream: TextIO, text: str) -> str:
    safe = terminal_text(text)
    if not use_ansi_color(stream):
        return safe
    return f"{_ANSI_BOLD}{safe}{_ANSI_RESET}"


def style_label(stream: TextIO, text: str) -> str:
    safe = terminal_text(text)
    if not use_ansi_color(stream):
        return safe
    return f"{_ANSI_DIM}{safe}{_ANSI_RESET}"


def style_error_prefix(stream: TextIO, prefix: str = "error:") -> str:
    safe = terminal_text(prefix)
    if not use_ansi_color(stream):
        return safe
    return f"{_ANSI_BOLD_RED}{safe}{_ANSI_RESET}"


def stringify_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float, str)):
        return str(value)
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def write_line(stream: TextIO, text: str = "") -> None:
    stream.write(terminal_text(text) + "\n")


def write_heading(stream: TextIO, title: str) -> None:
    stream.write(style_heading(stream, title) + "\n")


def _write_nested_block(
    stream: TextIO,
    value: Any,
    *,
    indent: str,
    depth: int = 0,
    color_enabled: bool = False,
) -> None:
    if depth >= 4:
        write_line(stream, f"{indent}{stringify_scalar(value)}")
        return
    if isinstance(value, dict):
        visible = [
            (sub_key, sub_val)
            for sub_key, sub_val in value.items()
            if sub_val not in (None, "", [], {})
        ]
        if not visible:
            write_line(stream, f"{indent}(none)")
            return
        for sub_key, sub_val in visible:
            if isinstance(sub_val, (dict, list)):
                write_line(stream, f"{indent}{sub_key}:")
                _write_nested_block(
                    stream,
                    sub_val,
                    indent=indent + "  ",
                    depth=depth + 1,
                    color_enabled=color_enabled,
                )
            elif color_enabled and _is_status_key(str(sub_key)):
                styled = _style_status_token(
                    stringify_scalar(sub_val), color_enabled=True
                )
                stream.write(f"{indent}{terminal_text(str(sub_key))}: {styled}\n")
            else:
                write_line(stream, f"{indent}{sub_key}: {stringify_scalar(sub_val)}")
        return
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                entries = [
                    (sub_key, sub_val)
                    for sub_key, sub_val in item.items()
                    if sub_val not in (None, "", [], {})
                ]
                if not entries:
                    write_line(stream, f"{indent}- (none)")
                    continue
                first_key, first_val = entries[0]
                if isinstance(first_val, (dict, list)):
                    write_line(stream, f"{indent}- {first_key}:")
                    _write_nested_block(
                        stream,
                        first_val,
                        indent=indent + "    ",
                        depth=depth + 1,
                        color_enabled=color_enabled,
                    )
                elif color_enabled and _is_status_key(str(first_key)):
                    styled = _style_status_token(
                        stringify_scalar(first_val), color_enabled=True
                    )
                    stream.write(
                        f"{indent}- {terminal_text(str(first_key))}: {styled}\n"
                    )
                else:
                    write_line(
                        stream, f"{indent}- {first_key}: {stringify_scalar(first_val)}"
                    )
                for rest_key, rest_val in entries[1:]:
                    if isinstance(rest_val, (dict, list)):
                        write_line(stream, f"{indent}  {rest_key}:")
                        _write_nested_block(
                            stream,
                            rest_val,
                            indent=indent + "    ",
                            depth=depth + 1,
                            color_enabled=color_enabled,
                        )
                    elif color_enabled and _is_status_key(str(rest_key)):
                        styled = _style_status_token(
                            stringify_scalar(rest_val), color_enabled=True
                        )
                        stream.write(
                            f"{indent}  {terminal_text(str(rest_key))}: {styled}\n"
                        )
                    else:
                        write_line(
                            stream,
                            f"{indent}  {rest_key}: {stringify_scalar(rest_val)}",
                        )
            elif isinstance(item, list):
                if depth + 1 >= 4:
                    write_line(stream, f"{indent}- {stringify_scalar(item)}")
                else:
                    write_line(stream, f"{indent}-")
                    _write_nested_block(
                        stream,
                        item,
                        indent=indent + "  ",
                        depth=depth + 1,
                        color_enabled=color_enabled,
                    )
            else:
                write_line(stream, f"{indent}- {stringify_scalar(item)}")
        return
    write_line(stream, f"{indent}{stringify_scalar(value)}")


def write_key_values(
    stream: TextIO,
    title: str,
    rows: Iterable[tuple[str, Any]],
    *,
    multiline: bool = False,
) -> None:
    filtered = [(key, value) for key, value in rows if value not in (None, "", [], {})]
    if not filtered:
        return

    color_enabled = use_ansi_color(stream)
    write_heading(stream, f"{title}:")
    for key, value in filtered:
        label = style_label(stream, f"- {key}:")
        if multiline and isinstance(value, (dict, list)):
            stream.write(f"{label}\n")
            _write_nested_block(
                stream, value, indent="    ", color_enabled=color_enabled
            )
            continue
        raw_scalar = stringify_scalar(value)
        rendered_value = (
            _style_status_token(raw_scalar, color_enabled=color_enabled)
            if _is_status_key(key)
            else terminal_text(raw_scalar)
        )
        stream.write(f"{label} {rendered_value}\n")


def print_issue_section(stream: TextIO, title: str, items: Any) -> None:
    issue_items = [as_dict(item) for item in as_list(items) if as_dict(item)]
    if not issue_items:
        return

    write_heading(stream, f"{title}:")
    for item in issue_items:
        code = item.get("code")
        prefix = f"[{code}] " if code else ""
        write_line(stream, f"- {prefix}{item.get('message', 'Issue detected.')}")


def display_width(text: str) -> int:
    """Compute terminal cell width, counting East Asian wide/fullwidth chars as 2."""
    visible = _ANSI_ESCAPE_RE.sub("", text)
    width = 0
    for char in visible:
        if unicodedata.combining(char):
            continue
        width += 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
    return width


def truncate_cell(text: str, max_width: int) -> str:
    """Truncate text to fit within max_width terminal cells, appending '...' when room allows."""
    if max_width <= 0:
        return ""
    if display_width(text) <= max_width:
        return text
    if max_width <= 3:
        out: list[str] = []
        used = 0
        for char in text:
            char_w = (
                0
                if unicodedata.combining(char)
                else 2
                if unicodedata.east_asian_width(char) in {"W", "F"}
                else 1
            )
            if used + char_w > max_width:
                break
            out.append(char)
            used += char_w
        return "".join(out)
    target = max_width - 3
    out = []
    used = 0
    for char in text:
        char_w = (
            0
            if unicodedata.combining(char)
            else 2
            if unicodedata.east_asian_width(char) in {"W", "F"}
            else 1
        )
        if used + char_w > target:
            break
        out.append(char)
        used += char_w
    return "".join(out) + "..."


def pad_cell(text: str, width: int) -> str:
    padding = max(0, width - display_width(text))
    return text + (" " * padding)


def _tty_columns(stream: TextIO) -> int | None:
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return None
    try:
        if not isatty():
            return None
    except (OSError, ValueError):
        return None
    size = None
    fileno = getattr(stream, "fileno", None)
    if callable(fileno):
        with suppress(OSError, ValueError):
            size = os.get_terminal_size(fileno())
    if size is None or size.columns <= 0:
        explicit_columns = getattr(stream, "columns", None)
        if isinstance(explicit_columns, int) and explicit_columns > 0:
            return explicit_columns
        size = shutil.get_terminal_size((80, 24))
    return size.columns if size.columns > 0 else None


def _fit_column_widths(
    headers: Sequence[str],
    widths: list[int],
    *,
    max_total: int,
    separator_width: int,
    protected_indexes: Collection[int] = (),
) -> list[int]:
    sep_total = separator_width * max(0, len(widths) - 1)
    fitted = list(widths)
    if sum(fitted) + sep_total <= max_total:
        return fitted
    protected_set = set(protected_indexes)
    # Preserve full header labels and protected columns (such as ID); give
    # other wide data cells at least 4 cells so ellipsis truncation stays legible.
    floors = [
        width if index in protected_set else min(width, max(4, display_width(header)))
        for index, (width, header) in enumerate(zip(fitted, headers, strict=True))
    ]
    while sum(fitted) + sep_total > max_total:
        widest_idx = -1
        widest_excess = 0
        for index, (width, floor) in enumerate(zip(fitted, floors, strict=True)):
            excess = width - floor
            if excess > widest_excess:
                widest_excess = excess
                widest_idx = index
        if widest_idx < 0:
            break
        fitted[widest_idx] -= 1
    return fitted


def _clean_table_cell(text: str) -> str:
    return terminal_text(text).replace("\n", " ").replace("\r", " ").replace("\t", " ")


def write_table(
    stream: TextIO,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    separator: str = "  ",
    protect_columns: Collection[str] = ("ID",),
    wide: bool | None = None,
) -> None:
    """Render an aligned plain-text table with CJK width awareness and TTY-only truncation."""
    safe_headers = [_clean_table_cell(str(header)) for header in headers]
    safe_rows = [[_clean_table_cell(str(cell)) for cell in row] for row in rows]
    widths = [
        max([display_width(header)] + [display_width(row[index]) for row in safe_rows])
        for index, header in enumerate(safe_headers)
    ]
    protected_set = {column.upper() for column in protect_columns}
    protected_indexes = {
        index
        for index, header in enumerate(safe_headers)
        if header.upper() in protected_set
    }
    use_wide = _WIDE_TABLES.get() if wide is None else wide
    tty_columns = None if use_wide else _tty_columns(stream)
    if tty_columns is not None:
        widths = _fit_column_widths(
            safe_headers,
            widths,
            max_total=tty_columns,
            separator_width=display_width(separator),
            protected_indexes=protected_indexes,
        )
    # Keep header cells plain (no ANSI escapes) so both humans and PTY consumers
    # read stable column tokens on the first line.
    header_line = separator.join(
        pad_cell(header, width)
        for header, width in zip(safe_headers, widths, strict=True)
    ).rstrip()
    stream.write(header_line + "\n")
    color_enabled = use_ansi_color(stream)
    status_indexes = (
        {
            index
            for index, header in enumerate(safe_headers)
            if _is_status_header(header)
        }
        if color_enabled
        else set()
    )
    for row in safe_rows:
        rendered_cells: list[str] = []
        for index, (cell, width) in enumerate(zip(row, widths, strict=True)):
            truncated = (
                truncate_cell(cell, width)
                if tty_columns is not None and index not in protected_indexes
                else cell
            )
            padding = " " * max(0, width - display_width(truncated))
            if index in status_indexes and truncated == cell:
                styled = _style_status_token(truncated, color_enabled=True)
                rendered_cells.append(f"{styled}{padding}")
            else:
                rendered_cells.append(f"{truncated}{padding}")
        stream.write(separator.join(rendered_cells).rstrip() + "\n")


def table_field(row: dict[str, Any], key: str) -> Any:
    """Read a flat or dotted nested field; missing paths return None."""
    value: Any = row
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def table_has(row: dict[str, Any], key: str) -> bool:
    """Report whether the field exists, so present-but-null columns stay visible."""
    value: Any = row
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return False
        value = value[part]
    return True


def table_label(key: str) -> str:
    return TABLE_LABELS.get(key, key.upper())


def table_value(value: Any, *, key: str | None = None) -> str:
    if key == "maintenance" and isinstance(value, dict):
        value = "enabled" if value.get("enabled") else "disabled"
    if isinstance(value, list):
        value = ",".join(str(item) for item in value)
    if value in (None, ""):
        return "-"
    text = str(value).replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    return "".join(char for char in text if char in "\t " or ord(char) >= 0x20)


def write_mapped_table(
    stream: TextIO,
    columns: tuple[tuple[str, str], ...],
    rows: list[dict[str, Any]],
) -> None:
    """Render a table from dictionary rows using `(HEADER, dotted_key)` columns."""
    headers = [label for label, _ in columns]
    table_rows = [
        [table_value(table_field(row, key), key=key) for _, key in columns]
        for row in rows
    ]
    write_table(stream, headers, table_rows)


def command_tail(command: str) -> str:
    """Drop the leading program name from a recorded CLI command string."""
    parts = command.split()
    if len(parts) <= 1:
        return ""
    return " ".join(parts[1:])


def format_seconds(value: Any) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "-"
    return f"{value:.2f}s"


def write_server_plan_review(
    stream: TextIO, plan: dict[str, Any], *, interactive: bool = False
) -> None:
    """Present the same reviewed input and Server facts in launch and pretty output."""
    evaluation = as_dict(plan.get("evaluation"))
    freshness = dict(as_dict(evaluation.get("freshness")))
    for key in ("server_computed_at", "cache_age_seconds"):
        if freshness.get(key) is None:
            freshness[key] = "unknown"
    write_line(
        stream, "Server-assessed deployment; not a reservation or performance ranking."
    )
    write_key_values(
        stream,
        "Plan",
        [
            (key, plan.get(key))
            for key in ("plan_id", "plan_hash", "status", "expires_at", "environment")
        ],
        multiline=True,
    )
    write_key_values(
        stream,
        "Submitted assessment",
        list(as_dict(evaluation.get("request")).items()),
        multiline=True,
    )
    write_key_values(
        stream,
        "Server result",
        list(as_dict(evaluation.get("result")).items()),
        multiline=True,
    )
    write_key_values(
        stream,
        "Freshness and scope",
        [
            *freshness.items(),
            (
                "effective_tenant",
                as_dict(evaluation.get("context")).get("effective_tenant"),
            ),
        ],
        multiline=True,
    )
    write_key_values(
        stream,
        "Proposed additions / explicit conflicts",
        [("changes", plan.get("default_changes"))],
        multiline=True,
    )
    write_key_values(
        stream,
        "Exact reviewed specification",
        list(as_dict(plan.get("reviewed_spec")).items()),
        multiline=True,
    )
    print_issue_section(stream, "Execution blockers", plan.get("blockers"))
    write_line(
        stream,
        (
            "Choose action 1 to confirm an available plan."
            if interactive
            else "Apply requires --confirm."
        )
        + " Apply rechecks this specification. Unknown creation is not replayed.",
    )


def write_resource_remediation(stream: TextIO, remediation: dict[str, Any]) -> None:
    """Render manual resource-release choices from structured plan evidence."""

    if not remediation:
        return
    write_heading(stream, "Resource actions (manual confirmation required):")
    write_line(
        stream,
        "- The CLI will not stop or restart an existing model automatically.",
    )
    available = format_bytes(remediation.get("available_vram_bytes"))
    required = format_bytes(remediation.get("required_vram_floor_bytes"))
    if available:
        write_line(stream, f"- available VRAM: {available}")
    if required:
        write_line(stream, f"- known required floor: {required}")
    candidates = [
        as_dict(item)
        for item in as_list(remediation.get("stop_candidates"))
        if as_dict(item)
    ]
    if not candidates:
        write_line(
            stream, "- no running model with observable resource usage was found"
        )
    for candidate in candidates:
        identity = candidate.get("model_name") or candidate.get("model_id")
        claim = format_bytes(candidate.get("observed_vram_claim_bytes")) or "unknown"
        write_line(
            stream,
            f"- model {identity} (id={stringify_scalar(candidate.get('model_id'))}) has an observed claim of {claim}; release and future placement are unverified",
        )
        write_line(stream, f"  stop: {candidate.get('stop_command')}")
        write_line(stream, f"  restore: {candidate.get('restore_command')}")
    replan_command = remediation.get("replan_command")
    if replan_command:
        write_line(stream, f"- after a resource change: {replan_command}")


def format_bytes(value: Any) -> str | None:
    if not isinstance(value, int) or value < 0:
        return value if value not in (None, "") else None
    if value >= 1024**3:
        return f"{value / (1024**3):.1f} GiB ({value} bytes)"
    if value >= 1024**2:
        return f"{value / (1024**2):.1f} MiB ({value} bytes)"
    if value >= 1024:
        return f"{value / 1024:.1f} KiB ({value} bytes)"
    return f"{value} bytes"


def download_percentage(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if isfinite(number) and 0 <= number <= 100 else None


def first_non_none(*values: Any) -> Any:
    """Return the first value that is not None."""
    for value in values:
        if value is not None:
            return value
    return None
