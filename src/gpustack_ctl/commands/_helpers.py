"""Lightweight parser-registration and lazy-resolution helpers for command modules."""

from __future__ import annotations

import importlib
from argparse import ArgumentParser, Namespace, _ArgumentGroup
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..core.errors import UserActionRequiredError

if TYPE_CHECKING:
    from ..output.event_stream import EventStream


def register_progress_option(
    parser: ArgumentParser | _ArgumentGroup, *, dest: str = "progress"
) -> None:
    """Register the wait/benchmark progress mode flag without importing output modules."""
    parser.add_argument(
        "--progress",
        dest=dest,
        choices=("auto", "plain", "jsonl", "quiet"),
        help="Wait progress on stderr (default: auto for pretty, quiet for JSON).",
    )


def resolve_symbol(current: Any, module_path: str, attr: str) -> Any:
    """Return a patched module attribute or lazily import the canonical implementation."""
    if current is not None:
        return current
    return getattr(importlib.import_module(module_path, __package__), attr)


def load_structured_object(
    path: str,
    *,
    allow_stdin: bool = True,
    require_private: bool = True,
    require_private_if_secrets: bool = True,
    max_bytes: int | None = None,
    error_message: str,
    invalid_reason: str,
    yaml_reason: str = "yaml_parse_error",
    type_error_message: str | None = None,
    include_request_outcome: bool = False,
) -> dict[str, Any]:
    """Read one bounded JSON or YAML mapping object from a file or stdin."""
    from ..core.file_input import MAX_RECORD_BYTES
    from ..core.structured_input import load_structured_file_or_stdin

    limit = MAX_RECORD_BYTES if max_bytes is None else max_bytes
    return load_structured_file_or_stdin(
        path,
        allow_stdin=allow_stdin,
        require_private=require_private,
        require_private_if_secrets=require_private_if_secrets,
        max_bytes=limit,
        error_message=error_message,
        invalid_reason=invalid_reason,
        yaml_reason=yaml_reason,
        type_error_message=type_error_message,
        expect_object=True,
        include_request_outcome=include_request_outcome,
    )


def load_user_json_object(
    path: str,
    *,
    allow_stdin: bool = True,
    require_private: bool = True,
    require_private_if_secrets: bool = True,
    max_bytes: int | None = None,
    error_message: str,
    invalid_reason: str,
    type_error_message: str | None = None,
    include_request_outcome: bool = False,
) -> dict[str, Any]:
    """Read one bounded user JSON or YAML object from a file or stdin without eager imports."""
    return load_structured_object(
        path,
        allow_stdin=allow_stdin,
        require_private=require_private,
        require_private_if_secrets=require_private_if_secrets,
        max_bytes=max_bytes,
        error_message=error_message,
        invalid_reason=invalid_reason,
        type_error_message=type_error_message,
        include_request_outcome=include_request_outcome,
    )


def run_watch_stream(
    args: Namespace,
    *,
    output_mode: str,
    runner: Callable[[EventStream], Any],
) -> None:
    """Run a collection watch handler over EventStream and normalize Ctrl+C errors."""
    import sys

    from ..output.event_stream import EventStream

    events = getattr(args, "log_events", None) or EventStream(
        sys.stdout, jsonl=(output_mode != "pretty")
    )
    try:
        runner(events)
    except KeyboardInterrupt as exc:
        raise UserActionRequiredError(
            "Watch stream was interrupted.",
            details={"reason": "watch_interrupted", "identity": events.identity},
        ) from exc
