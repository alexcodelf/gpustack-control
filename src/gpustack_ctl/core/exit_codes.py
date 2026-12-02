"""Stable CLI exit codes."""

from __future__ import annotations

from enum import IntEnum


class ExitCode(IntEnum):
    """Process exit codes exposed by the CLI."""

    OK = 0
    UNKNOWN_ERROR = 1
    ARGUMENT_ERROR = 2
    CONFIG_ERROR = 3
    API_ERROR = 4
    PLAN_INVALID = 5
    USER_ACTION_REQUIRED = 6
    INTERRUPTED = 130
