"""Interactive launch review and progress rendering."""

from __future__ import annotations

from typing import Any, TextIO

from ..output.rendering import (
    as_dict as _as_dict,
)
from ..output.rendering import (
    as_list as _as_list,
)
from ..output.rendering import (
    stringify_scalar as _stringify_scalar,
)
from ..output.rendering import (
    write_key_values as _write_key_values,
)
from ..output.rendering import (
    write_line as _write_line,
)
from ..output.rendering import write_server_plan_review


def write_launch_candidates(resolution: dict[str, Any], *, stream: TextIO) -> None:
    """Render a bounded, source-identifiable model candidate list."""

    candidates = _as_list(resolution.get("candidates"))
    recommended_id = resolution.get("recommended_candidate_id")
    _write_line(stream, "Model candidates:")
    for index, candidate in enumerate(candidates, start=1):
        item = _as_dict(candidate)
        candidate_id = item.get("candidate_id")
        marker = " [recommended]" if candidate_id == recommended_id else ""
        display_name = item.get("display_name") or candidate_id
        model = item.get("model") or item.get("model_set_name")
        identity = f"source={_stringify_scalar(item.get('source'))}"
        if model:
            identity += f" model={_stringify_scalar(model)}"
        _write_line(stream, f"{index}.{marker} {_stringify_scalar(display_name)}")
        _write_line(
            stream,
            f"   {identity} candidate_id={_stringify_scalar(candidate_id)}",
        )
        _write_line(
            stream,
            f"   confidence={_stringify_scalar(item.get('confidence'))} "
            f"reason={_stringify_scalar(item.get('reason'))}",
        )
        metadata = _as_dict(item.get("metadata"))
        _write_key_values(
            stream,
            "   metadata",
            [
                ("license", metadata.get("license")),
                ("private", metadata.get("private")),
                ("gated", metadata.get("gated")),
                ("context_window", metadata.get("context_window")),
                ("tasks", ", ".join(_as_list(metadata.get("tasks")))),
            ],
        )


def write_launch_plan_review(
    plan: dict[str, Any],
    *,
    stream: TextIO,
) -> None:
    """Render the active plan before the user chooses an action."""

    write_server_plan_review(stream, plan, interactive=True)


def write_launch_action_menu(
    plan: dict[str, Any],
    *,
    stream: TextIO,
    apply_available: bool,
) -> None:
    """Each new assessment or deployment is an explicit user action."""
    _write_line(stream, "Choose an action:")
    _write_line(
        stream,
        "1. Apply reviewed plan and wait"
        if apply_available
        else f"1. Apply unavailable ({plan.get('status')})",
    )
    _write_line(
        stream,
        "2. Request a new Server assessment and review it (Server may use cached results)",
    )
    _write_line(stream, "3. Cancel")


def write_launch_progress(message: str, *, stream: TextIO) -> None:
    """Write one launch-flow progress message to stderr."""

    _write_line(stream, message)


def write_launch_wait_progress(progress: dict[str, Any], *, stream: TextIO) -> None:
    """Render one readiness snapshot while an interactive launch waits."""

    phase = _stringify_scalar(progress.get("phase") or "waiting")
    parts = [f"[deploy] {phase}"]
    download_progress = progress.get("download_progress")
    if isinstance(download_progress, (int, float)) and not isinstance(
        download_progress, bool
    ):
        parts.append(f"{download_progress:.2f}%")
    message = progress.get("message")
    if message:
        parts.append(_stringify_scalar(message))
    next_check_seconds = progress.get("next_check_seconds")
    if isinstance(next_check_seconds, (int, float)) and not isinstance(
        next_check_seconds, bool
    ):
        parts.append(f"next check {_format_wait_seconds(next_check_seconds)}")
    _write_line(stream, " | ".join(parts))


def _format_wait_seconds(value: int | float) -> str:
    if float(value).is_integer():
        return f"{int(value)}s"
    return f"{value:.1f}s"
