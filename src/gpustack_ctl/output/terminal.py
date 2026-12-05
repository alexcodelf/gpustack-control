"""Sanitize untrusted text for terminal display."""

import re

_P = r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]"
ANSI_ESCAPE_RE = re.compile(_P)


def terminal_text(value: str) -> str:
    """Strip control sequences while keeping newlines and tabs."""
    s = ANSI_ESCAPE_RE.sub("", value)
    return "".join(c for c in s if c in "\n\t" or (c.isprintable() and c != "\x7f"))
