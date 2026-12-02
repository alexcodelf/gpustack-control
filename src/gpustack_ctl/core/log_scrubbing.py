"""Stateful fragment splitting and secret scrubbing for streamed logs."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator

import httpx

from .redaction import (
    INLINE_VALUE_NEXT_TOKEN_RE,
    advance_in_quote,
    advance_outside_quote,
    is_contraction_or_possessive_apostrophe,
    match_opening_quote,
    scrub_log_text,
)

_LOG_FRAGMENT_CAP = 65536
_LOG_FRAGMENT_TAIL_WINDOW = 4096
_LOG_FRAGMENT_BACKTRACK_LIMIT = 256
_LOG_FRAGMENT_FORWARD_LIMIT = 128
_UNSAFE_SPLIT_PREFIX_TOKENS = frozenset(
    {"authorization", "basic", "bearer", "digest", "proxy-authorization", "token"}
)
_FALLBACK_FLAG_PREFIX_RE = re.compile(
    r"(?:--[A-Za-z][A-Za-z0-9_.-]*|(?<![A-Za-z0-9_-])-[A-Za-z][A-Za-z0-9_.-]*)(?:\s+|=)"
)
_FALLBACK_AUTH_PREFIX_RE = re.compile(
    r"(?:(?:proxy-)?authorization\s*[:=]\s*)?(?:bearer|basic|token|digest)(?:\s+|:)",
    re.IGNORECASE,
)
_FALLBACK_JSON_KV_PREFIX_RE = re.compile(
    r"""(\\\\\\"|\\\\\\'|\\"|\\'|["'])([A-Za-z_][A-Za-z0-9_.-]*)\1\s*:\s*(?:\\\\\\"|\\\\\\'|\\"|\\'|["'])?"""
)
_FALLBACK_JSON_KV_KEY_RE = re.compile(
    r"""(\\\\\\"|\\\\\\'|\\"|\\'|["'])([A-Za-z_][A-Za-z0-9_.-]*)\1"""
)
_UNSAFE_TRAILING_FLAG_RE = re.compile(
    r"(?:--[A-Za-z][A-Za-z0-9_.-]*|(?:^|[^A-Za-z0-9_-])-[A-Za-z][A-Za-z0-9_.-]*)$"
)
_FLAG_TERMINATOR_RE = re.compile(r"^(?:--?[A-Za-z][A-Za-z0-9_.-]*(?:=|\s|$))")
_OPEN_JSON_KV_RE = re.compile(
    r"""(\\\\\\"|\\\\\\'|\\"|\\'|["'])([A-Za-z_][A-Za-z0-9_.-]*)\1\s*:\s*\1"""
)
_TRAILING_JSON_KV_KEY_RE = re.compile(
    r"""(\\\\\\"|\\\\\\'|\\"|\\'|["'])([A-Za-z_][A-Za-z0-9_.-]*)\1$"""
)
_DIGEST_HEADER_START_RE = re.compile(
    r"\b((?:proxy-)?authorization\s*[:=]\s*)?Digest(?=\s|$)",
    re.IGNORECASE,
)
_DIGEST_PARAM_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*=")


def scan_quote_states(
    pending: str, scan_start: int, window_start: int, cap: int
) -> tuple[bytearray, list[tuple[str | None, int]]]:
    """Scan ``[scan_start, cap)`` and return ``(quoted_tail, states_in_backtrack_window)``."""
    quoted_tail = bytearray(cap - window_start)
    min_cut = max(1, window_start - _LOG_FRAGMENT_BACKTRACK_LIMIT)
    states: list[tuple[str | None, int]] = [(None, -1)] * (window_start - min_cut + 1)
    quote: str | None = None
    quote_open_pos = -1
    pos = scan_start
    while pos < cap:
        if min_cut <= pos <= window_start:
            states[pos - min_cut] = (quote, quote_open_pos)
        if quote is not None:
            next_pos, next_quote = advance_in_quote(pending, pos, cap, quote)
            for offset in range(pos, next_pos):
                if offset >= window_start:
                    quoted_tail[offset - window_start] = 1
                if offset > pos and min_cut <= offset <= window_start:
                    states[offset - min_cut] = (quote, quote_open_pos)
            if next_quote is None:
                quote = None
                quote_open_pos = -1
            pos = next_pos
            continue
        if is_contraction_or_possessive_apostrophe(
            pending, pos, len(pending), start=scan_start
        ):
            pos += 1
            continue
        next_pos, opened = advance_outside_quote(pending, pos, cap)
        for offset in range(pos + 1, next_pos):
            if min_cut <= offset <= window_start:
                states[offset - min_cut] = (
                    opened,
                    pos if opened is not None else -1,
                )
        if opened is not None:
            quote = opened
            quote_open_pos = pos
        pos = next_pos
    return quoted_tail, states


def compute_tail_quote_mask(pending: str, window_start: int, cap: int) -> bytearray:
    """Return a byte mask for ``[window_start, cap)`` indicating open quoted spans."""
    return scan_quote_states(pending, 0, window_start, cap)[0]


def _is_unsafe_prev_token(prev_token: str) -> bool:
    if not prev_token:
        return False
    if prev_token.endswith((":", "=")):
        return True
    stripped_outer = prev_token.strip("\"'\\[{(")
    if _UNSAFE_TRAILING_FLAG_RE.search(stripped_outer.rstrip(",;\"'\\")):
        return True
    lower_cleaned = prev_token.lower().rstrip(":=,;\"'\\").lstrip("\"'\\[{(")
    if not lower_cleaned:
        return False
    if lower_cleaned in _UNSAFE_SPLIT_PREFIX_TOKENS:
        return True
    for sep in (":", "="):
        if sep in lower_cleaned:
            parts = [p.strip("\"'\\") for p in lower_cleaned.split(sep) if p]
            if any(part in _UNSAFE_SPLIT_PREFIX_TOKENS for part in parts):
                return True
    return any(lower_cleaned.endswith(scheme) for scheme in _UNSAFE_SPLIT_PREFIX_TOKENS)


def has_unquoted_whitespace(segment: str, *, initial_quote: str | None = None) -> bool:
    quote: str | None = initial_quote
    i = 0
    n = len(segment)
    while i < n:
        if quote is not None:
            i, quote = advance_in_quote(segment, i, n, quote)
            continue
        ch = segment[i]
        if is_contraction_or_possessive_apostrophe(segment, i, n):
            i += 1
            continue
        if ch.isspace():
            return True
        i, quote = advance_outside_quote(segment, i, n)
    return False


def has_valid_opening_quote_bs(text: str, quote_start: int, quote: str) -> bool:
    """Return True when ``quote`` at ``quote_start`` is not part of a larger backslash run."""
    bs = 0
    k = quote_start
    while k > 0 and text[k - 1] == "\\":
        bs += 1
        k -= 1
    mod = 2 if len(quote) == 1 else 4
    return bs % mod == 0


def _preceding_opening_quote(pending: str, pos: int) -> int:
    """Include an immediately preceding opening quote (``"``, ``'``, ``\\"``, ``\\'``, ``\\\\\\"``, ``\\\\\\'``)."""
    if pos < 2 or pending[pos - 1] not in ('"', "'"):
        return pos
    bs = 0
    k = pos - 1
    while k > 0 and pending[k - 1] == "\\":
        bs += 1
        k -= 1
    if bs % 2 == 0:
        return pos - 1
    if bs % 4 == 3 and pos - 4 >= 1:
        return pos - 4
    if bs % 4 == 1 and pos - 2 >= 1:
        return pos - 2
    return pos


def _expand_cut_past_quote(
    pending: str,
    pos: int,
    min_cut: int,
    scan_start: int,
    window_start: int,
    states: list[tuple[str | None, int]],
) -> int:
    if min_cut <= pos <= window_start:
        active_quote, quote_open_pos = states[pos - min_cut]
        if active_quote is not None and quote_open_pos >= max(1, scan_start):
            return quote_open_pos
    return max(min_cut, _preceding_opening_quote(pending, pos))


def _backtrack_prefix_before_quote(
    pending: str, quote_open_pos: int, *, active_quote: str | None = None
) -> int:
    """Walk boundedly before ``quote_open_pos`` to include any attached secret/JSON-KV prefix."""
    if quote_open_pos <= 0:
        return quote_open_pos
    local_min = max(0, quote_open_pos - _LOG_FRAGMENT_BACKTRACK_LIMIT)
    candidate = quote_open_pos
    if active_quote is not None:
        key_end = min(len(pending), quote_open_pos + len(active_quote))
        key_slice = pending[local_min:key_end]
        key_match = _TRAILING_JSON_KV_KEY_RE.search(key_slice)
        if key_match is not None and has_valid_opening_quote_bs(
            pending, local_min + key_match.start(), key_match.group(1)
        ):
            abs_start = local_min + key_match.start()
            if abs_start == 1 and pending[0] in ('"', "'"):
                abs_start = 0
            elif abs_start >= 2:
                abs_start = max(local_min, _preceding_opening_quote(pending, abs_start))
            if abs_start < candidate:
                candidate = abs_start
    if pending[quote_open_pos - 1] == "=":
        key_start = quote_open_pos - 1
        while key_start > local_min and (
            pending[key_start - 1].isalnum() or pending[key_start - 1] in "_.-="
        ):
            key_start -= 1
        if key_start == 1 and pending[0] in ('"', "'"):
            key_start = 0
        elif key_start >= 2:
            key_start = max(local_min, _preceding_opening_quote(pending, key_start))
        if key_start < candidate:
            candidate = key_start

    prefix_slice = pending[local_min:quote_open_pos]
    slice_len = len(prefix_slice)
    for pattern in (
        _FALLBACK_FLAG_PREFIX_RE,
        _FALLBACK_AUTH_PREFIX_RE,
        _FALLBACK_JSON_KV_PREFIX_RE,
    ):
        for match in pattern.finditer(prefix_slice):
            if (
                pattern is _FALLBACK_JSON_KV_PREFIX_RE
                and not has_valid_opening_quote_bs(
                    pending, local_min + match.start(), match.group(1)
                )
            ):
                continue
            m_end = match.end()
            if m_end == slice_len or not prefix_slice[m_end:].strip():
                abs_start = local_min + match.start()
                if abs_start == 1 and pending[0] in ('"', "'"):
                    abs_start = 0
                elif abs_start >= 2:
                    abs_start = max(
                        local_min, _preceding_opening_quote(pending, abs_start)
                    )
                if abs_start < candidate:
                    candidate = abs_start
    return candidate


def safe_fragment_split(pending: str, cap: int = _LOG_FRAGMENT_CAP) -> int:
    """Choose a split index ``<= cap`` without cutting inside secrets, quotes, or auth prefixes."""
    if len(pending) < cap:
        return len(pending)
    window_start = max(1, cap - _LOG_FRAGMENT_TAIL_WINDOW)
    scan_start = 0
    quoted_tail, states = scan_quote_states(pending, scan_start, window_start, cap)
    idx = cap - 1
    while idx >= window_start:
        if pending[idx].isspace():
            if (
                pending[idx] == "\r"
                and idx + 1 < len(pending)
                and pending[idx + 1] == "\n"
            ):
                idx -= 1
                continue
            if quoted_tail[idx - window_start]:
                idx -= 1
                continue
            tok_end = idx
            while tok_end > 0 and pending[tok_end - 1].isspace():
                tok_end -= 1
            tok_start = tok_end
            while tok_start > 0 and not pending[tok_start - 1].isspace():
                tok_start -= 1
            prev_token = pending[tok_start:tok_end]
            if _is_unsafe_prev_token(prev_token):
                idx = tok_start - 1
                continue
            return idx + 1
        idx -= 1

    min_cut = max(1, window_start - _LOG_FRAGMENT_BACKTRACK_LIMIT)
    probe_end = min(len(pending), window_start + _LOG_FRAGMENT_FORWARD_LIMIT)
    cut = window_start
    active_quote, quote_open_pos = states[window_start - min_cut]
    if active_quote is not None and quote_open_pos >= max(1, scan_start):
        if quote_open_pos < min_cut:
            back = _backtrack_prefix_before_quote(
                pending, quote_open_pos, active_quote=active_quote
            )
            cut = window_start if back == 0 else back
        else:
            cut = quote_open_pos

    eq_fwd = pending.find("=", window_start, probe_end)
    if eq_fwd != -1 and all(
        ch.isalnum() or ch in "_.-" for ch in pending[window_start:eq_fwd]
    ):
        key_start = window_start
        while key_start > min_cut and (
            pending[key_start - 1].isalnum() or pending[key_start - 1] in "_.-="
        ):
            key_start -= 1
        key_start = _expand_cut_past_quote(
            pending, key_start, min_cut, scan_start, window_start, states
        )
        if key_start < cut:
            cut = key_start

    eq_back = pending.rfind("=", min_cut, window_start)
    if eq_back != -1:
        init_quote = (
            states[eq_back + 1 - min_cut][0]
            if min_cut <= eq_back + 1 <= window_start
            else None
        )
        if not has_unquoted_whitespace(
            pending[eq_back + 1 : window_start], initial_quote=init_quote
        ):
            key_start = eq_back
            while key_start > min_cut and (
                pending[key_start - 1].isalnum() or pending[key_start - 1] in "_.-="
            ):
                key_start -= 1
            key_start = _expand_cut_past_quote(
                pending, key_start, min_cut, scan_start, window_start, states
            )
            if key_start < cut:
                cut = key_start

    window_slice = pending[min_cut:probe_end]
    cut_rel = window_start - min_cut
    for pattern in (
        _FALLBACK_FLAG_PREFIX_RE,
        _FALLBACK_AUTH_PREFIX_RE,
        _FALLBACK_JSON_KV_PREFIX_RE,
    ):
        for match in pattern.finditer(window_slice):
            m_start, m_end = match.start(), match.end()
            if (
                pattern is _FALLBACK_JSON_KV_PREFIX_RE
                and not has_valid_opening_quote_bs(
                    pending, min_cut + m_start, match.group(1)
                )
            ):
                continue
            abs_end = min_cut + m_end
            init_quote = (
                states[abs_end - min_cut][0]
                if min_cut <= abs_end <= window_start
                else None
            )
            if m_start < cut_rel <= m_end or (
                m_end <= cut_rel
                and not has_unquoted_whitespace(
                    window_slice[m_end:cut_rel], initial_quote=init_quote
                )
            ):
                abs_start = _expand_cut_past_quote(
                    pending,
                    min_cut + m_start,
                    min_cut,
                    scan_start,
                    window_start,
                    states,
                )
                if abs_start < cut:
                    cut = abs_start
    key_probe_end = min(len(pending), window_start + _LOG_FRAGMENT_BACKTRACK_LIMIT)
    key_slice = pending[min_cut:key_probe_end]
    for match in _FALLBACK_JSON_KV_KEY_RE.finditer(key_slice):
        m_start, m_end = match.start(), match.end()
        if not has_valid_opening_quote_bs(pending, min_cut + m_start, match.group(1)):
            continue
        if m_start < cut_rel <= m_end:
            abs_start = _expand_cut_past_quote(
                pending,
                min_cut + m_start,
                min_cut,
                scan_start,
                window_start,
                states,
            )
            if abs_start < cut:
                cut = abs_start
    while cut > min_cut and pending[cut - 1] == "\\":
        cut -= 1
    if cut > min_cut and not pending[cut - 1].isspace():
        last_ws = -1
        for pos in range(cut - 1, min_cut - 1, -1):
            if pending[pos].isspace():
                last_ws = pos
                break
        if last_ws != -1:
            cut = last_ws + 1
    return cut


def log_fragments(response):
    pending = ""
    try:
        for chunk in response.iter_text():
            pending += chunk
            while pending:
                ends = [p for p in (pending.find("\n"), pending.find("\r")) if p >= 0]
                if ends:
                    end = min(ends)
                    # A trailing CR may be the first half of CRLF in the next
                    # HTTP chunk. Keep the pair together, including at the cap.
                    if (
                        pending[end] == "\r"
                        and end == len(pending) - 1
                        and end < _LOG_FRAGMENT_CAP
                    ):
                        break
                    size = end + (2 if pending[end : end + 2] == "\r\n" else 1)
                    if size > _LOG_FRAGMENT_CAP:
                        if (
                            end == _LOG_FRAGMENT_CAP - 1
                            and pending[end : end + 2] == "\r\n"
                        ):
                            size = _LOG_FRAGMENT_CAP - 1
                        else:
                            size = safe_fragment_split(pending, _LOG_FRAGMENT_CAP)
                else:
                    if len(pending) < _LOG_FRAGMENT_CAP:
                        break
                    size = safe_fragment_split(pending, _LOG_FRAGMENT_CAP)
                yield pending[:size]
                pending = pending[size:]
    except httpx.TransportError:
        if pending:
            yield pending
        raise
    if pending:
        yield pending


def _scan_fragment_end_quote(
    text: str, *, initial_quote: str | None = None
) -> str | None:
    """Return the active open quote at the end of ``text`` (resetting on ``\\n``/``\\r``)."""
    quote = initial_quote
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ("\n", "\r"):
            quote = None
            i += 1
            continue
        if quote is not None:
            i, quote = advance_in_quote(text, i, n, quote)
            continue
        if is_contraction_or_possessive_apostrophe(text, i, n):
            i += 1
            continue
        i, quote = advance_outside_quote(text, i, n)
    return quote


class StatefulFragmentScrubber:
    """Scrub streamed log fragments while preserving open-quote context across forced splits."""

    def __init__(self, *, scrub_line: Callable[[str], str] = scrub_log_text) -> None:
        self._scrub_line = scrub_line
        self.active_quote: str | None = None
        self.active_secret_kind: str | None = None
        self.active_inner_quote: str | None = None
        self.active_inner_escaped: bool = False
        self.active_inner_bs: int = 0
        self.active_digest_mode: str | None = None

    def _reset_state(self) -> None:
        self.active_quote = None
        self.active_secret_kind = None
        self.active_inner_quote = None
        self.active_inner_escaped = False
        self.active_inner_bs = 0
        self.active_digest_mode = None

    @staticmethod
    def _has_odd_trailing_bs(text: str) -> bool:
        return (len(text) - len(text.rstrip("\\"))) % 2 == 1

    @staticmethod
    def _trailing_bs_count(text: str) -> int:
        return len(text) - len(text.rstrip("\\"))

    @classmethod
    def _inner_bs_state(cls, text: str, inner_quote: str, *, prior_bs: int = 0) -> int:
        """Return trailing backslash count modulo ``2 * len(inner_quote)``."""
        mod = 2 * len(inner_quote)
        trailing = cls._trailing_bs_count(text)
        if trailing == len(text):
            return (prior_bs + trailing) % mod
        return trailing % mod

    @classmethod
    def _needs_space_before_close_quote(cls, text: str, quote: str) -> bool:
        return cls._inner_bs_state(text, quote) != 0

    @staticmethod
    def _strip_syn_close(text: str, syn_close: str) -> str:
        if not syn_close:
            return text
        if text.endswith(syn_close):
            return text[: -len(syn_close)]
        if syn_close.startswith(" ") and text.endswith(syn_close[1:]):
            return text[: -len(syn_close[1:])]
        return text

    @staticmethod
    def _starts_with_secret_terminator(body: str, open_quote: str) -> bool:
        if not body:
            return True
        if open_quote and body.startswith(open_quote):
            return True
        if body[0] in (",", ";", "|", "&", ")", "]", "}"):
            return True
        if body[0] == "-":
            return False
        stripped = body.lstrip()
        if not stripped:
            return False
        if (open_quote and stripped.startswith(open_quote)) or stripped[0] in (
            ",",
            ";",
            "|",
            "&",
            ")",
            "]",
            "}",
        ):
            return True
        if stripped != body and stripped[0] == "-":
            return bool(_FLAG_TERMINATOR_RE.match(stripped))
        return bool(INLINE_VALUE_NEXT_TOKEN_RE.match(stripped))

    @staticmethod
    def _scan_inner_quote_end(
        text: str, scan: int, n: int, quote: str
    ) -> tuple[int, str | None]:
        active: str | None = quote
        while scan < n and active is not None:
            if len(active) == 1 and text[scan] == "\\" and scan + 1 < n:
                scan += 2
                continue
            scan, active = advance_in_quote(text, scan, n, active)
        return scan, active

    def _detect_unclosed_json_kv(self, body: str) -> tuple[str, str] | None:
        n = len(body)
        pos = 0
        unclosed_inner_quotes: set[str] = set()
        while pos < n:
            match = _OPEN_JSON_KV_RE.search(body, pos)
            if match is None:
                return None
            inner_quote = match.group(1)
            key_name = match.group(2)
            if not has_valid_opening_quote_bs(body, match.start(), inner_quote):
                pos = match.start() + 1
                continue
            if inner_quote in unclosed_inner_quotes:
                probe = (
                    f"{inner_quote}{key_name}{inner_quote}: "
                    f"{inner_quote}__FRAG_CONT__{inner_quote}"
                )
                if self._scrub_line(probe) != probe:
                    return key_name, inner_quote
                pos = match.end()
                continue
            scan, quote = self._scan_inner_quote_end(body, match.end(), n, inner_quote)
            if quote is not None:
                unclosed_inner_quotes.add(inner_quote)
                probe = (
                    f"{inner_quote}{key_name}{inner_quote}: "
                    f"{inner_quote}__FRAG_CONT__{inner_quote}"
                )
                if self._scrub_line(probe) != probe:
                    return key_name, inner_quote
                pos = match.end()
                continue
            pos = scan
        return None

    def _detect_trailing_json_kv_key_in_trimmed(
        self, trimmed: str
    ) -> tuple[str, str] | None:
        if not trimmed:
            return None
        search_start = max(0, len(trimmed) - 256)
        match = _TRAILING_JSON_KV_KEY_RE.search(trimmed, search_start)
        if match is None:
            return None
        inner_quote = match.group(1)
        key_name = match.group(2)
        if not has_valid_opening_quote_bs(trimmed, match.start(), inner_quote):
            return None
        probe = (
            f"{inner_quote}{key_name}{inner_quote}: "
            f"{inner_quote}__FRAG_CONT__{inner_quote}"
        )
        if self._scrub_line(probe) != probe:
            return key_name, inner_quote
        return None

    def _detect_trailing_json_kv_colon(self, body: str) -> tuple[str, str] | None:
        rstripped = body.rstrip()
        if not rstripped.endswith(":"):
            return None
        return self._detect_trailing_json_kv_key_in_trimmed(rstripped[:-1].rstrip())

    def _detect_trailing_json_kv_key(self, body: str) -> tuple[str, str] | None:
        return self._detect_trailing_json_kv_key_in_trimmed(body.rstrip())

    @staticmethod
    def _detect_unclosed_digest(body: str) -> tuple[str, str | None] | None:
        last_match: re.Match[str] | None = None
        for match in _DIGEST_HEADER_START_RE.finditer(body):
            last_match = match
        if last_match is None:
            return None
        has_explicit_header = last_match.group(1) is not None
        pos = last_match.end()
        n = len(body)
        while pos < n and body[pos].isspace():
            pos += 1
        if pos == n:
            if has_explicit_header and pos > last_match.end():
                return ("expect_first_param", None)
            return None
        if _DIGEST_PARAM_KEY_RE.match(body, pos) is None:
            if not has_explicit_header:
                return None
            opened = match_opening_quote(body, pos, n)
            if opened is not None:
                scan, iq = opened
                scan, quote = StatefulFragmentScrubber._scan_inner_quote_end(
                    body, scan, n, iq
                )
                if quote is not None:
                    return ("in_quoted_value", iq)
                return None
            while (
                pos < n
                and not body[pos].isspace()
                and body[pos] not in (",", ";", ")", "]", "}")
            ):
                if body[pos] == "\\" and pos + 1 < n:
                    pos += 2
                else:
                    pos += 1
            if pos == n:
                return ("in_unquoted_token", None)
            return None

        while pos < n:
            km = _DIGEST_PARAM_KEY_RE.match(body, pos)
            if km is None:
                return None
            pos = km.end()
            if pos == n:
                return ("in_unquoted_token", None)
            opened = match_opening_quote(body, pos, n)
            if opened is not None:
                scan, iq = opened
                scan, quote = StatefulFragmentScrubber._scan_inner_quote_end(
                    body, scan, n, iq
                )
                if quote is not None:
                    return ("in_quoted_value", iq)
                pos = scan
            else:
                while (
                    pos < n
                    and not body[pos].isspace()
                    and body[pos] not in (",", ";", ")", "]", "}")
                ):
                    if body[pos] == "\\" and pos + 1 < n:
                        pos += 2
                    else:
                        pos += 1
                if pos == n:
                    return ("in_unquoted_token", None)
            while pos < n and body[pos].isspace():
                pos += 1
            if pos == n:
                return ("after_param", None)
            if body[pos] == ",":
                pos += 1
                while pos < n and body[pos].isspace():
                    pos += 1
                if pos == n:
                    return ("after_comma", None)
                continue
            return None
        return None

    def _scrub_single_line(self, fragment: str) -> str:
        if fragment.endswith("\r\n"):
            body, ending = fragment[:-2], "\r\n"
        elif fragment.endswith(("\n", "\r")):
            body, ending = fragment[:-1], fragment[-1]
        else:
            body, ending = fragment, ""

        open_quote = self.active_quote
        secret_kind = self.active_secret_kind
        inner_quote = self.active_inner_quote
        inner_bs = self.active_inner_bs
        if inner_bs == 0 and self.active_inner_escaped:
            inner_bs = 1
        digest_mode = self.active_digest_mode
        body_end_quote = _scan_fragment_end_quote(body, initial_quote=open_quote)

        if (
            open_quote is None
            and body_end_quote is None
            and secret_kind is None
            and ending
        ):
            self._reset_state()
            return self._scrub_line(fragment)

        if (
            secret_kind in ("json_kv", "quoted_val_skip_close")
            and inner_quote is not None
        ):
            prefix_len = inner_bs % (2 * len(inner_quote)) if body else 0
            effective = ("\\" * prefix_len) + body if prefix_len else body
            scan, quote = self._scan_inner_quote_end(
                effective, 0, len(effective), inner_quote
            )
            if quote is not None:
                if ending:
                    self._reset_state()
                    return ending
                next_bs = self._inner_bs_state(body, inner_quote, prior_bs=inner_bs)
                self.active_quote = body_end_quote
                self.active_secret_kind = secret_kind
                self.active_inner_quote = inner_quote
                self.active_inner_bs = next_bs
                self.active_inner_escaped = next_bs != 0
                self.active_digest_mode = None
                return ""
            close_start = scan - len(inner_quote)
            quote_before_rest = _scan_fragment_end_quote(
                effective[:close_start], initial_quote=open_quote
            )
            if secret_kind == "quoted_val_skip_close":
                rest = body[max(0, scan - prefix_len) :]
                quote_before_rest = _scan_fragment_end_quote(
                    effective[:scan], initial_quote=open_quote
                )
            elif close_start < prefix_len:
                rest = inner_quote + body[scan - prefix_len :]
            else:
                rest = body[close_start - prefix_len :]
            self._reset_state()
            self.active_quote = quote_before_rest
            return self._scrub_single_line(rest + ending)

        if secret_kind == "json_kv_expect_colon" and inner_quote is not None:
            if not body.strip():
                if ending:
                    self._reset_state()
                    return fragment
                self.active_quote = body_end_quote
                self.active_secret_kind = "json_kv_expect_colon"
                self.active_inner_quote = inner_quote
                self.active_inner_escaped = False
                self.active_inner_bs = 0
                self.active_digest_mode = None
                return body
            ws_len = len(body) - len(body.lstrip())
            if body.startswith(":", ws_len):
                leading_ws_and_colon = body[: ws_len + 1]
                after_colon = body[ws_len + 1 :]
                self._reset_state()
                self.active_quote = open_quote
                self.active_secret_kind = "json_kv_expect_quote"
                self.active_inner_quote = inner_quote
                return leading_ws_and_colon + self._scrub_single_line(
                    after_colon + ending
                )
            self._reset_state()
            self.active_quote = open_quote
            return self._scrub_single_line(fragment)

        if secret_kind == "json_kv_expect_quote" and inner_quote is not None:
            if not body.strip():
                if ending:
                    self._reset_state()
                    return fragment
                self.active_quote = body_end_quote
                self.active_secret_kind = "json_kv_expect_quote"
                self.active_inner_quote = inner_quote
                self.active_inner_escaped = False
                self.active_inner_bs = 0
                self.active_digest_mode = None
                return body
            ws_len = len(body) - len(body.lstrip())
            if body.startswith(inner_quote, ws_len):
                leading_ws = body[:ws_len]
                after_open = body[ws_len + len(inner_quote) :]
                scan, quote = self._scan_inner_quote_end(
                    after_open, 0, len(after_open), inner_quote
                )
                if quote is not None:
                    if ending:
                        self._reset_state()
                        return leading_ws + inner_quote + "[REDACTED]" + ending
                    next_bs = self._inner_bs_state(after_open, inner_quote)
                    self.active_quote = body_end_quote
                    self.active_secret_kind = "json_kv"
                    self.active_inner_quote = inner_quote
                    self.active_inner_bs = next_bs
                    self.active_inner_escaped = next_bs != 0
                    self.active_digest_mode = None
                    return leading_ws + inner_quote + "[REDACTED]"
                close_start = scan - len(inner_quote)
                rest = after_open[close_start:]
                quote_before_rest = _scan_fragment_end_quote(
                    body[: ws_len + len(inner_quote) + close_start],
                    initial_quote=open_quote,
                )
                self._reset_state()
                self.active_quote = quote_before_rest
                return (
                    leading_ws
                    + inner_quote
                    + "[REDACTED]"
                    + self._scrub_single_line(rest + ending)
                )
            self._reset_state()
            self.active_quote = open_quote
            return self._scrub_single_line(fragment)

        if secret_kind == "digest" and digest_mode is not None:
            if digest_mode == "in_quoted_value" and inner_quote is not None:
                prefix_len = inner_bs % (2 * len(inner_quote)) if body else 0
                effective = ("\\" * prefix_len) + body if prefix_len else body
                scan, quote = self._scan_inner_quote_end(
                    effective, 0, len(effective), inner_quote
                )
                if quote is not None:
                    if ending:
                        self._reset_state()
                        return ending
                    next_bs = self._inner_bs_state(body, inner_quote, prior_bs=inner_bs)
                    self.active_quote = body_end_quote
                    self.active_secret_kind = "digest"
                    self.active_digest_mode = "in_quoted_value"
                    self.active_inner_quote = inner_quote
                    self.active_inner_bs = next_bs
                    self.active_inner_escaped = next_bs != 0
                    return ""
                after_quote_open = _scan_fragment_end_quote(
                    effective[:scan], initial_quote=open_quote
                )
                body = body[max(0, scan - prefix_len) :]
                digest_mode = "after_param"
                inner_quote = None
                inner_bs = 0
                self.active_inner_bs = 0
                self.active_inner_escaped = False
                if not body:
                    if ending:
                        self._reset_state()
                        return ending
                    self.active_quote = after_quote_open
                    self.active_secret_kind = "digest"
                    self.active_digest_mode = "after_param"
                    self.active_inner_quote = None
                    self.active_inner_escaped = False
                    self.active_inner_bs = 0
                    return ""
                open_quote = after_quote_open
                body_end_quote = _scan_fragment_end_quote(
                    body, initial_quote=open_quote
                )

            if (
                not body.strip()
                and ending == ""
                and (open_quote is None or body_end_quote is not None)
                and digest_mode in ("expect_first_param", "after_comma", "after_param")
            ):
                self.active_quote = body_end_quote
                self.active_secret_kind = "digest"
                self.active_digest_mode = digest_mode
                self.active_inner_quote = None
                self.active_inner_escaped = False
                self.active_inner_bs = 0
                return body

            if digest_mode == "after_param" and not body.lstrip().startswith(","):
                secret_kind = None
                digest_mode = None
            else:
                syn_close = ""
                if ending == "" and body_end_quote is not None:
                    syn_close = (
                        (" " + body_end_quote)
                        if self._needs_space_before_close_quote(body, body_end_quote)
                        else body_end_quote
                    )
                q = open_quote if open_quote is not None else "x "
                if digest_mode == "after_param" or (
                    digest_mode == "in_unquoted_token" and body.lstrip().startswith(",")
                ):
                    syn_prefix = f'{q}Authorization: Digest a="1"'
                elif digest_mode == "after_comma":
                    syn_prefix = f'{q}Authorization: Digest a="1",'
                elif digest_mode == "expect_first_param":
                    syn_prefix = f"{q}Authorization: Digest "
                else:
                    syn_prefix = f"{q}Authorization: Digest k="
                expected_prefix = f"{q}[REDACTED_CREDENTIAL]"

                trailing_digest = (
                    self._detect_unclosed_digest(syn_prefix + body)
                    if ending == ""
                    else None
                )
                if (
                    trailing_digest is not None
                    and trailing_digest[0] == "in_quoted_value"
                ):
                    next_iq = trailing_digest[1]
                    assert next_iq is not None
                    close_iq = (
                        (" " + next_iq)
                        if self._needs_space_before_close_quote(body, next_iq)
                        else next_iq
                    )
                    close_suffix = (
                        syn_close
                        if body_end_quote == next_iq and syn_close
                        else (close_iq + syn_close)
                    )
                    candidate_full = self._scrub_line(syn_prefix + body + close_suffix)
                    if candidate_full.startswith(expected_prefix):
                        scrubbed = self._strip_syn_close(
                            candidate_full[len(expected_prefix) :], syn_close
                        )
                        next_bs = self._inner_bs_state(body, next_iq)
                        self.active_quote = body_end_quote
                        self.active_secret_kind = "digest"
                        self.active_digest_mode = "in_quoted_value"
                        self.active_inner_quote = next_iq
                        self.active_inner_bs = next_bs
                        self.active_inner_escaped = next_bs != 0
                        return scrubbed

                candidate_full = self._scrub_line(
                    syn_prefix + body + syn_close + ending
                )
                candidate_no_end = (
                    candidate_full[: -len(ending)]
                    if ending and candidate_full.endswith(ending)
                    else candidate_full
                )
                if digest_mode == "after_comma" and candidate_no_end.startswith(
                    expected_prefix + ","
                ):
                    scrubbed = self._strip_syn_close(
                        candidate_no_end[len(expected_prefix) + 1 :], syn_close
                    )
                    self._reset_state()
                    if not ending:
                        self.active_quote = body_end_quote
                        if trailing_digest is not None:
                            self.active_secret_kind = "digest"
                            self.active_digest_mode = trailing_digest[0]
                            self.active_inner_quote = trailing_digest[1]
                    return scrubbed + ending
                if candidate_no_end.startswith(expected_prefix):
                    scrubbed = self._strip_syn_close(
                        candidate_no_end[len(expected_prefix) :], syn_close
                    )
                    self._reset_state()
                    if not ending:
                        self.active_quote = body_end_quote
                        if trailing_digest is not None:
                            self.active_secret_kind = "digest"
                            self.active_digest_mode = trailing_digest[0]
                            self.active_inner_quote = trailing_digest[1]
                    return scrubbed + ending
                secret_kind = None
                digest_mode = None

        syn_close = ""
        if ending == "" and body_end_quote is not None:
            syn_close = (
                (" " + body_end_quote)
                if self._needs_space_before_close_quote(body, body_end_quote)
                else body_end_quote
            )

        if (
            open_quote is not None
            and secret_kind in ("kv", "auth")
            and syn_close
            and not body.strip()
        ):
            self.active_quote = body_end_quote
            self.active_secret_kind = secret_kind
            self.active_inner_quote = None
            self.active_inner_escaped = False
            self.active_inner_bs = 0
            self.active_digest_mode = None
            return body

        if secret_kind in ("kv_expect_val", "auth_expect_val") and not body.strip():
            if ending:
                self._reset_state()
                return fragment
            self.active_quote = body_end_quote
            self.active_secret_kind = secret_kind
            self.active_inner_quote = None
            self.active_inner_escaped = False
            self.active_inner_bs = 0
            self.active_digest_mode = None
            return body

        scrubbed_body: str | None = None
        next_secret_kind: str | None = None
        next_inner_quote: str | None = None
        next_inner_escaped = False
        next_inner_bs = 0
        next_digest_mode: str | None = None
        used_continuation = False

        if secret_kind == "kv_expect_val":
            ws_len = len(body) - len(body.lstrip())
            leading_ws = body[:ws_len]
            rest = body[ws_len:]
            if not rest.startswith("-"):
                if (
                    not ending
                    and rest
                    and (opened := match_opening_quote(rest, 0, len(rest))) is not None
                    and opened[1] != open_quote
                ):
                    scan_start, next_iq = opened
                    _, rem_q = self._scan_inner_quote_end(
                        rest, scan_start, len(rest), next_iq
                    )
                    if rem_q is not None:
                        next_bs = self._inner_bs_state(rest[scan_start:], next_iq)
                        self.active_quote = body_end_quote
                        self.active_secret_kind = (
                            "json_kv" if len(next_iq) >= 2 else "quoted_val_skip_close"
                        )
                        self.active_inner_quote = next_iq
                        self.active_inner_bs = next_bs
                        self.active_inner_escaped = next_bs != 0
                        self.active_digest_mode = None
                        return (
                            leading_ws
                            + (next_iq if len(next_iq) >= 2 else "")
                            + "[REDACTED]"
                        )
                q = open_quote if open_quote is not None else ""
                syn_prefix = f"{q}--api-key "
                candidate_full = self._scrub_line(
                    syn_prefix + rest + syn_close + ending
                )
                candidate_no_end = (
                    candidate_full[: -len(ending)]
                    if ending and candidate_full.endswith(ending)
                    else candidate_full
                )
                matched_marker: str | None = None
                expected_prefix = ""
                for quote_tok in ('\\\\\\"', "\\\\\\'", '\\"', "\\'", ""):
                    cand_prefix = f"{q}--api-key {quote_tok}[REDACTED]"
                    if candidate_no_end.startswith(cand_prefix):
                        matched_marker = f"{quote_tok}[REDACTED]"
                        expected_prefix = cand_prefix
                        break
                if matched_marker is not None:
                    used_continuation = True
                    no_close = (
                        self._strip_syn_close(candidate_no_end, syn_close)
                        if syn_close
                        else candidate_no_end
                    )
                    scrubbed_rest = no_close[len(expected_prefix) :]
                    scrubbed_body = leading_ws + matched_marker + scrubbed_rest
                    if (
                        not ending
                        and body
                        and not body[-1].isspace()
                        and not scrubbed_rest.rstrip()
                    ):
                        next_secret_kind = "kv"
        elif secret_kind == "auth_expect_val":
            ws_len = len(body) - len(body.lstrip())
            leading_ws = body[:ws_len]
            rest = body[ws_len:]
            if (
                not ending
                and rest
                and (opened := match_opening_quote(rest, 0, len(rest))) is not None
                and opened[1] != open_quote
            ):
                scan_start, next_iq = opened
                _, rem_q = self._scan_inner_quote_end(
                    rest, scan_start, len(rest), next_iq
                )
                if rem_q is not None:
                    next_bs = self._inner_bs_state(rest[scan_start:], next_iq)
                    self.active_quote = body_end_quote
                    self.active_secret_kind = "quoted_val_skip_close"
                    self.active_inner_quote = next_iq
                    self.active_inner_bs = next_bs
                    self.active_inner_escaped = next_bs != 0
                    self.active_digest_mode = None
                    return "[REDACTED_CREDENTIAL]"
            q = open_quote if open_quote is not None else "x "
            syn_prefix = f"{q}Bearer "
            expected_prefix = f"{q}[REDACTED_CREDENTIAL]"
            candidate_full = self._scrub_line(syn_prefix + body + syn_close + ending)
            candidate_no_end = (
                candidate_full[: -len(ending)]
                if ending and candidate_full.endswith(ending)
                else candidate_full
            )
            if candidate_no_end.startswith(expected_prefix):
                used_continuation = True
                no_close = (
                    self._strip_syn_close(candidate_no_end, syn_close)
                    if syn_close
                    else candidate_no_end
                )
                scrubbed_rest = no_close[len(expected_prefix) :]
                scrubbed_body = "[REDACTED_CREDENTIAL]" + scrubbed_rest
                if (
                    not ending
                    and body
                    and not body[-1].isspace()
                    and not scrubbed_rest.rstrip()
                ):
                    next_secret_kind = "auth"
        elif secret_kind in ("kv", "auth") and (
            (
                open_quote is not None
                and not self._starts_with_secret_terminator(body, open_quote)
            )
            or (
                open_quote is None
                and bool(body)
                and not body[0].isspace()
                and not self._starts_with_secret_terminator(body, "")
            )
        ):
            if secret_kind == "kv":
                q = open_quote if open_quote is not None else ""
                syn_prefix = f"{q}x API_KEY="
                expected_prefixes = tuple(
                    f"{q}x API_KEY={quote_tok}[REDACTED]"
                    for quote_tok in ('\\\\\\"', "\\\\\\'", '\\"', "\\'", "")
                )
            else:
                q = open_quote if open_quote is not None else "x "
                syn_prefix = f"{q}Bearer "
                expected_prefixes = (f"{q}[REDACTED_CREDENTIAL]",)
            candidate_full = self._scrub_line(syn_prefix + body + syn_close + ending)
            candidate_no_end = (
                candidate_full[: -len(ending)]
                if ending and candidate_full.endswith(ending)
                else candidate_full
            )
            matched_prefix = next(
                (p for p in expected_prefixes if candidate_no_end.startswith(p)),
                None,
            )
            if matched_prefix is not None:
                used_continuation = True
                if syn_close:
                    no_close = self._strip_syn_close(candidate_no_end, syn_close)
                    scrubbed_body = no_close[len(matched_prefix) :]
                    scrubbed_rstripped = scrubbed_body.rstrip()
                    body_rstripped = body.rstrip()
                    if not scrubbed_rstripped:
                        next_secret_kind = secret_kind
                    elif scrubbed_rstripped.endswith(
                        "[REDACTED]"
                    ) and not body_rstripped.endswith("[REDACTED]"):
                        next_secret_kind = "kv"
                    elif scrubbed_rstripped.endswith(
                        "[REDACTED_CREDENTIAL]"
                    ) and not body_rstripped.endswith("[REDACTED_CREDENTIAL]"):
                        next_secret_kind = "auth"
                else:
                    scrubbed_body = candidate_no_end[len(matched_prefix) :]
                    if (
                        not ending
                        and body
                        and not body[-1].isspace()
                        and not scrubbed_body.rstrip()
                    ):
                        next_secret_kind = secret_kind

        if not used_continuation:
            syn_prefix = open_quote if open_quote is not None else ""
            expected_prefix = syn_prefix

            trailing_json = (
                self._detect_unclosed_json_kv(body) if ending == "" else None
            )
            trailing_digest = (
                self._detect_unclosed_digest(body)
                if ending == "" and trailing_json is None
                else None
            )
            if trailing_json is not None:
                _, next_iq = trailing_json
                close_iq = (
                    (" " + next_iq)
                    if self._needs_space_before_close_quote(body, next_iq)
                    else next_iq
                )
                close_suffix = (
                    syn_close
                    if body_end_quote == next_iq and syn_close
                    else (close_iq + syn_close)
                )
                candidate_full = self._scrub_line(syn_prefix + body + close_suffix)
                if syn_prefix and candidate_full.startswith(syn_prefix):
                    candidate_full = candidate_full[len(syn_prefix) :]
                scrubbed_body = self._strip_syn_close(candidate_full, close_suffix)
                next_secret_kind = "json_kv"
                next_inner_quote = next_iq
                next_inner_bs = self._inner_bs_state(body, next_iq)
                next_inner_escaped = next_inner_bs != 0
            elif (
                trailing_digest is not None and trailing_digest[0] == "in_quoted_value"
            ):
                next_iq = trailing_digest[1]
                assert next_iq is not None
                close_iq = (
                    (" " + next_iq)
                    if self._needs_space_before_close_quote(body, next_iq)
                    else next_iq
                )
                close_suffix = (
                    syn_close
                    if body_end_quote == next_iq and syn_close
                    else (close_iq + syn_close)
                )
                candidate_full = self._scrub_line(syn_prefix + body + close_suffix)
                if syn_prefix and candidate_full.startswith(syn_prefix):
                    candidate_full = candidate_full[len(syn_prefix) :]
                scrubbed_body = self._strip_syn_close(candidate_full, syn_close)
                next_secret_kind = "digest"
                next_digest_mode = "in_quoted_value"
                next_inner_quote = next_iq
                next_inner_bs = self._inner_bs_state(body, next_iq)
                next_inner_escaped = next_inner_bs != 0
            else:
                candidate_full = self._scrub_line(
                    syn_prefix + body + syn_close + ending
                )
                candidate_no_end = (
                    candidate_full[: -len(ending)]
                    if ending and candidate_full.endswith(ending)
                    else candidate_full
                )
                if syn_prefix and candidate_no_end.startswith(syn_prefix):
                    candidate_no_end = candidate_no_end[len(syn_prefix) :]
                scrubbed_body = (
                    self._strip_syn_close(candidate_no_end, syn_close)
                    if syn_close
                    else candidate_no_end
                )
                if trailing_digest is not None:
                    next_secret_kind = "digest"
                    next_digest_mode = trailing_digest[0]
                elif syn_close:
                    scrubbed_rstripped = scrubbed_body.rstrip()
                    body_rstripped = body.rstrip()
                    if scrubbed_rstripped.endswith(
                        "[REDACTED]"
                    ) and not body_rstripped.endswith("[REDACTED]"):
                        next_secret_kind = "kv"
                    elif scrubbed_rstripped.endswith(
                        "[REDACTED_CREDENTIAL]"
                    ) and not body_rstripped.endswith("[REDACTED_CREDENTIAL]"):
                        next_secret_kind = "auth"
                elif not ending and body and not body[-1].isspace():
                    if scrubbed_body.endswith("[REDACTED]") and not body.endswith(
                        "[REDACTED]"
                    ):
                        next_secret_kind = "kv"
                    elif scrubbed_body.endswith(
                        "[REDACTED_CREDENTIAL]"
                    ) and not body.endswith("[REDACTED_CREDENTIAL]"):
                        next_secret_kind = "auth"

        if (
            not ending
            and next_secret_kind is None
            and (body.endswith("=") or body != body.rstrip())
            and not body.rstrip().endswith(
                ("[REDACTED]", "[REDACTED_CREDENTIAL]", "[REDACTED_URL]")
            )
        ):
            body_rstripped = body.rstrip()
            should_probe = bool(syn_close) or (
                body.endswith("=")
                or body_rstripped.lower().endswith(("bearer", "basic", "token"))
                or bool(_UNSAFE_TRAILING_FLAG_RE.search(body_rstripped[-64:]))
            )
            if should_probe:
                probe_prefix = open_quote if open_quote is not None else ""
                probe_full = self._scrub_line(
                    probe_prefix + body + "__FRAG_CONT__" + syn_close
                )
                if probe_prefix and probe_full.startswith(probe_prefix):
                    probe_full = probe_full[len(probe_prefix) :]
                probe_body = self._strip_syn_close(probe_full, syn_close)
                probe_rstripped = probe_body.rstrip()
                if probe_rstripped.endswith("[REDACTED]"):
                    next_secret_kind = "kv" if body.endswith("=") else "kv_expect_val"
                elif probe_rstripped.endswith("[REDACTED_CREDENTIAL]"):
                    next_secret_kind = (
                        "auth" if body.endswith("=") else "auth_expect_val"
                    )

        if not ending and next_secret_kind is None:
            trailing_json_colon = self._detect_trailing_json_kv_colon(body)
            if trailing_json_colon is not None:
                next_secret_kind = "json_kv_expect_quote"
                next_inner_quote = trailing_json_colon[1]
            else:
                trailing_json_key = self._detect_trailing_json_kv_key(body)
                if trailing_json_key is not None:
                    next_secret_kind = "json_kv_expect_colon"
                    next_inner_quote = trailing_json_key[1]

        if ending:
            self._reset_state()
        else:
            self.active_quote = body_end_quote
            self.active_secret_kind = next_secret_kind
            self.active_inner_quote = next_inner_quote
            self.active_inner_bs = next_inner_bs
            self.active_inner_escaped = next_inner_escaped
            self.active_digest_mode = next_digest_mode
        return (scrubbed_body or "") + ending

    def scrub(self, fragment: str) -> str:
        if not fragment:
            return fragment
        if "\n" in fragment[:-1] or "\r" in fragment[:-1]:
            return "".join(
                self._scrub_single_line(part)
                for part in fragment.splitlines(keepends=True)
            )
        return self._scrub_single_line(fragment)


def scrub_log_fragments(
    fragments: Iterable[str],
    *,
    scrub_line: Callable[[str], str] = scrub_log_text,
) -> Iterator[str]:
    """Scrub streamed log fragments while preserving open-quote state across forced splits."""
    scrubber = StatefulFragmentScrubber(scrub_line=scrub_line)
    for fragment in fragments:
        yield scrubber.scrub(fragment)
