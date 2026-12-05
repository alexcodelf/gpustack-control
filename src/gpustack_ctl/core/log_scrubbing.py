"""Bounded fragment splitting and rolling-tail secret scrubbing for streamed logs."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator

from .redaction import scrub_log_text

_LOG_FRAGMENT_CAP = 65536
_TAIL_WINDOW = 4096
_OVERLAP_HOLD = 512
_US = "authorization basic bearer digest proxy-authorization token"
_UNSAFE_SPLIT_TOKENS = frozenset(_US.split())
_TRAILING_FLAG_RE = re.compile(r"(?:^|[^A-Za-z0-9_-])--?[A-Za-z][A-Za-z0-9_.-]*$")


def _is_unsafe_prefix(text: str, ws_idx: int) -> bool:
    te = ws_idx
    while te > 0 and text[te - 1].isspace():
        te -= 1
    ts = te
    while ts > 0 and not text[ts - 1].isspace():
        ts -= 1
    tok = text[ts:te].strip("\"'\\[{(").rstrip(",;\"'\\")
    if not tok or tok.endswith((":", "=")) or _TRAILING_FLAG_RE.search(tok):
        return True
    low = tok.lower()
    return low in _UNSAFE_SPLIT_TOKENS or any(
        low.endswith(s) for s in _UNSAFE_SPLIT_TOKENS
    )


def _safe_split_point(pending: str, limit: int) -> int:
    if len(pending) <= limit:
        return len(pending)
    floor = max(1, limit - _TAIL_WINDOW)
    in_quote: str | None = None
    safe_cut: int | None = None
    i = 0
    while i < limit:
        ch = pending[i]
        if ch in ('"', "'") and (i == 0 or pending[i - 1] != "\\"):
            in_quote = (
                None if in_quote == ch else (ch if in_quote is None else in_quote)
            )
        elif (
            i >= floor
            and ch.isspace()
            and in_quote is None
            and not (ch == "\r" and i + 1 < len(pending) and pending[i + 1] == "\n")
            and not _is_unsafe_prefix(pending, i)
        ):
            safe_cut = i + 1
        i += 1
    if safe_cut is not None:
        return safe_cut
    while limit > floor and pending[limit - 1] == "\\":
        limit -= 1
    return max(1, limit)


def log_fragments(response) -> Iterator[str]:
    """Yield line or bounded-cap fragments from a streaming HTTP text response."""
    import httpx

    pending, cap = "", _LOG_FRAGMENT_CAP
    try:
        for chunk in response.iter_text():
            pending += chunk
            while pending:
                ends = [p for p in (pending.find("\n"), pending.find("\r")) if p >= 0]
                if ends:
                    end = min(ends)
                    if pending[end] == "\r" and end == len(pending) - 1 and end < cap:
                        break
                    size = end + (2 if pending[end : end + 2] == "\r\n" else 1)
                    if size > cap:
                        cr = end == cap - 1 and pending[end : end + 2] == "\r\n"
                        size = cap - 1 if cr else _safe_split_point(pending, cap)
                elif len(pending) < cap:
                    break
                else:
                    size = _safe_split_point(pending, cap)
                yield pending[:size]
                pending = pending[size:]
    except httpx.TransportError:
        if pending:
            yield pending
        raise
    if pending:
        yield pending


def scrub_log_fragments(
    fragments: Iterable[str], *, scrub_line: Callable[[str], str] = scrub_log_text
) -> Iterator[str]:
    """Scrub streamed log fragments while holding a bounded overlap tail across partial lines."""
    pending = ""
    for fragment in fragments:
        if not fragment:
            continue
        pending += fragment
        if "\n" in pending or "\r" in pending:
            lines = pending.splitlines(keepends=True)
            pending = "" if lines[-1].endswith(("\n", "\r")) else lines.pop()
            if lines:
                yield scrub_line("".join(lines))
        while len(pending) >= _LOG_FRAGMENT_CAP:
            cut = _safe_split_point(pending, _LOG_FRAGMENT_CAP - _OVERLAP_HOLD)
            yield scrub_line(pending[:cut])
            pending = pending[cut:]
        if len(pending) > _OVERLAP_HOLD:
            cut = _safe_split_point(pending, len(pending) - 256)
            if 0 < cut < len(pending) and pending[cut - 1].isspace():
                yield scrub_line(pending[:cut])
                pending = pending[cut:]
    if pending:
        yield scrub_line(pending)
