"""Public output API for JSON envelopes and pretty CLI rendering."""

from __future__ import annotations

from .envelope import (
    attach_follow_up,
    emit,
    ensure_payload_shape,
    print_json,
    print_pretty,
    render_error,
    render_meta,
    render_success,
    render_unexpected_error,
)

__all__ = [
    "attach_follow_up",
    "emit",
    "ensure_payload_shape",
    "print_json",
    "print_pretty",
    "render_error",
    "render_meta",
    "render_success",
    "render_unexpected_error",
]
