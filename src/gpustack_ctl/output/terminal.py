"""Make untrusted text safe to display without changing machine-readable data."""

from __future__ import annotations

import re


def terminal_text(value: str) -> str:
    """Remove terminal control sequences, preserving ordinary text, newlines and tabs."""
    value = re.sub(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)", "", value)
    value = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", value)
    return "".join(c for c in value if c in "\n\t" or (c.isprintable() and c != "\x7f"))
