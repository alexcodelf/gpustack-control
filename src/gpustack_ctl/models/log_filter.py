"""Filter fetched log text for one CLI call.

Filtering stays on the collected text: it never issues another request, so a
grep result describes the same bounded sample as the unfiltered call.
"""

from __future__ import annotations

import re
from typing import Any

from ..core.errors import ValidationError

MAX_GREP_PATTERN_LENGTH = 500
MAX_GREP_CONTEXT = 50


def validate_grep(pattern: str | None, context: int) -> None:
    """Reject a filter that cannot be reviewed or bounded."""
    if context < 0:
        raise ValidationError(
            "Grep context must be zero or greater.", details={"grep_context": context}
        )
    if context > MAX_GREP_CONTEXT:
        raise ValidationError(
            "Grep context is too large.",
            details={"grep_context": context, "max": MAX_GREP_CONTEXT},
        )
    if pattern is None:
        if context:
            raise ValidationError(
                "Grep context requires a grep pattern.",
                details={"grep_context": context},
            )
        return
    if not pattern.strip():
        raise ValidationError("Grep pattern must not be empty.", details={})
    if len(pattern) > MAX_GREP_PATTERN_LENGTH:
        raise ValidationError(
            "Grep pattern is too long.",
            details={"length": len(pattern), "max": MAX_GREP_PATTERN_LENGTH},
        )
    _compile_grep(pattern)


def _compile_grep(pattern: str) -> re.Pattern[str]:
    """Compile the pattern as a case-sensitive regular expression."""
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ValidationError(
            "Grep pattern is not a valid regular expression.",
            details={"pattern": pattern, "error": str(exc)},
        ) from exc


def filter_log_text(
    text: str,
    *,
    pattern: str | None,
    context: int = 0,
) -> dict[str, Any]:
    """Return matching lines with optional surrounding context.

    Lines are selected once and then merged in source order, so an overlapping
    context window never repeats a line.
    """
    lines = text.splitlines()
    total = len(lines)
    if pattern is None:
        return {
            "pattern": None,
            "context": 0,
            "total_line_count": total,
            "matched_line_count": total,
            "selected_line_count": total,
            "text": text,
        }

    regex = _compile_grep(pattern)
    matched_indexes = [index for index, line in enumerate(lines) if regex.search(line)]
    selected: set[int] = set()
    for index in matched_indexes:
        lower = max(0, index - context)
        upper = min(total, index + context + 1)
        selected.update(range(lower, upper))

    selected_lines = [lines[index] for index in sorted(selected)]
    return {
        "pattern": pattern,
        "context": context,
        "total_line_count": total,
        "matched_line_count": len(matched_indexes),
        "selected_line_count": len(selected_lines),
        "text": "\n".join(selected_lines),
    }
