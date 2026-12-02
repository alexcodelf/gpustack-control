"""Secret detection, credential redaction, and log scrubbing helpers."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from .value_utils import string_or_none

SENSITIVE_FIELD_MARKERS = frozenset(
    {
        "api_key",
        "access_key",
        "authorization",
        "bearer",
        "cookie",
        "credential",
        "credentials",
        "gateway_kubeconfig",
        "kubeconfig",
        "password",
        "private_key",
        "proxy_authorization",
        "secret",
        "session",
        "session_id",
        "set_cookie",
        "token",
    }
)

SAFE_TOKEN_FIELD_QUALIFIERS = frozenset(
    {
        "budget",
        "completion",
        "context",
        "count",
        "counts",
        "duration",
        "input",
        "latency",
        "length",
        "limit",
        "limits",
        "max",
        "min",
        "num",
        "output",
        "prompt",
        "size",
        "slots",
        "timeout",
        "ttl",
        "usage",
        "window",
    }
)

_SENSITIVE_TOKEN_MODIFIERS = frozenset(
    {
        "access",
        "admin",
        "api",
        "auth",
        "bearer",
        "client",
        "csrf",
        "encryption",
        "hf",
        "huggingface",
        "id",
        "jwt",
        "master",
        "oauth",
        "pat",
        "private",
        "proxy",
        "refresh",
        "root",
        "secret",
        "service",
        "session",
        "signing",
        "xsrf",
    }
)

SAFE_SESSION_FIELD_QUALIFIERS = frozenset(
    {
        "budget",
        "count",
        "counts",
        "duration",
        "latency",
        "len",
        "length",
        "limit",
        "limits",
        "max",
        "min",
        "num",
        "size",
        "slots",
        "timeout",
        "ttl",
        "usage",
    }
)

_ARGUMENT_NAME = re.compile(r"--([A-Za-z][A-Za-z0-9_.-]*)")
_FLAG_ASSIGNMENT = re.compile(r"^--?[A-Za-z0-9_.-]+=(.+)$", re.S)
_INLINE_FLAG_ASSIGNMENT = re.compile(r"(?:^|(?<=\s))--?[A-Za-z0-9_.-]+=")
_INLINE_SPACED_FLAG = re.compile(r"(?:^|(?<=\s))(--?[A-Za-z0-9_.-]+)(?=\s)")
_BARE_SHORT_OR_LONG_FLAG = re.compile(r"^--?[A-Za-z0-9_.-]+$")
CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SENSITIVE_PARTS = frozenset(
    {
        "apikey",
        "accesskey",
        "authkey",
        "authorization",
        "bearer",
        "cookie",
        "credential",
        "credentials",
        "passphrase",
        "passwd",
        "password",
        "pwd",
        "secret",
    }
)
_SENSITIVE_KEY_PAIRS = (
    frozenset({"api", "key"}),
    frozenset({"access", "key"}),
    frozenset({"auth", "key"}),
    frozenset({"client", "key"}),
    frozenset({"private", "key"}),
)
_SENSITIVE_FILE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks")
_SENSITIVE_FILE_SEGMENTS = frozenset({"secrets", "netrc", "htpasswd"})
_FILE_PATH_SPLIT = re.compile(r"[/\\._-]+")
KV_ASSIGNMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.-]*)=(.*)$")
CONFIG_LINE_KV_RE = re.compile(
    r"^\s*(?:-\s+)?(?:export\s+)?[\"']?([A-Za-z0-9_.-]+)[\"']?\s*(?:=|:(?=\s|$))\s*(.+?)\s*$"
)
PRIVATE_KEY_MARKER_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")


def is_sensitive_field(key: str) -> bool:
    if "." in key:
        return any(is_sensitive_field(part) for part in key.split("."))
    # Upper-case environment names stay one word: without this guard a name
    # such as ``TOKEN`` splits into ``t_o_k_e_n`` and escapes every marker.
    if key.isupper():
        normalized = key.lower().replace("-", "_")
    else:
        normalized = CAMEL_BOUNDARY_RE.sub("_", key).lower().replace("-", "_")
    if key == "sessionKeys" or normalized == "session_affinity":
        return False
    if normalized in SENSITIVE_FIELD_MARKERS:
        return True
    parts = set(normalized.split("_"))
    if parts.intersection(_SENSITIVE_PARTS):
        return True
    if any(pair.issubset(parts) for pair in _SENSITIVE_KEY_PAIRS):
        return True
    if "session" in parts and (
        not parts.intersection(SAFE_SESSION_FIELD_QUALIFIERS)
        or parts.intersection({"id", "key", "token"})
    ):
        return True
    return "token" in parts and (
        bool(parts.intersection(_SENSITIVE_TOKEN_MODIFIERS))
        or not parts.intersection(SAFE_TOKEN_FIELD_QUALIFIERS)
    )


def _has_single_outer_quote_pair(text: str) -> bool:
    if len(text) < 2 or text[0] not in ('"', "'") or text[-1] != text[0]:
        return False
    quote = text[0]
    i = 1
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == quote:
            return i == n - 1
        i += 1
    return False


def match_opening_quote(text: str, i: int, n: int) -> tuple[int, str] | None:
    """Match an unescaped or backslash-escaped opening quote at ``i``."""
    ch = text[i]
    if ch in ('"', "'"):
        return i + 1, ch
    if ch == "\\":
        if i + 3 < n and text[i : i + 4] in ('\\\\\\"', "\\\\\\'"):
            return i + 4, text[i : i + 4]
        if i + 1 < n and text[i : i + 2] in ('\\"', "\\'"):
            return i + 2, text[i : i + 2]
    return None


def advance_in_quote(text: str, i: int, n: int, quote: str) -> tuple[int, str | None]:
    """Advance index ``i`` by one token inside ``quote``."""
    q_len = len(quote)
    if q_len == 1:
        ch = text[i]
        if quote == '"' and ch == "\\" and i + 1 < n:
            return i + 2, quote
        if ch == quote:
            return i + 1, None
        return i + 1, quote
    if q_len == 2:
        esc_inner = "\\\\" + quote
        if i + 3 < n and text[i : i + 4] == "\\\\\\\\":
            return i + 4, quote
        if i + 3 < n and text[i : i + 4] == esc_inner:
            return i + 4, quote
        if i + 1 < n and text[i : i + 2] == "\\\\":
            return i + 2, quote
        if i + 1 < n and text[i : i + 2] == quote:
            return i + 2, None
        if text[i] == "\\" and i + 1 < n:
            return i + 2, quote
        return i + 1, quote
    esc_inner = "\\\\\\\\" + quote
    if i + 7 < n and text[i : i + 8] == esc_inner:
        return i + 8, quote
    if i + 3 < n and text[i : i + 4] == "\\\\\\\\":
        return i + 4, quote
    if i + 3 < n and text[i : i + 4] == quote:
        return i + 4, None
    if i + 1 < n and text[i : i + 2] == "\\\\":
        return i + 2, quote
    if text[i] == "\\" and i + 1 < n:
        return i + 2, quote
    return i + 1, quote


def advance_outside_quote(text: str, i: int, n: int) -> tuple[int, str | None]:
    """Advance index ``i`` by one token outside quotes, returning ``(next_i, opened_quote)``."""
    opened = match_opening_quote(text, i, n)
    if opened is not None:
        return opened
    if i + 3 < n and text[i : i + 4] == "\\\\\\\\":
        return i + 4, None
    if i + 1 < n and text[i : i + 2] == "\\\\":
        return i + 2, None
    return i + 1, None


def _has_single_outer_escaped_pair(text: str, quote_pair: str) -> bool:
    q_len = len(quote_pair)
    if (
        len(text) < 2 * q_len
        or not text.startswith(quote_pair)
        or not text.endswith(quote_pair)
    ):
        return False
    i = q_len
    n = len(text)
    while i < n:
        next_i, next_quote = advance_in_quote(text, i, n, quote_pair)
        if next_quote is None:
            return i == n - q_len
        i = next_i
    return False


def _has_single_outer_escaped_dq_pair(text: str) -> bool:
    return _has_single_outer_escaped_pair(text, '\\"')


def _has_single_outer_escaped_sq_pair(text: str) -> bool:
    return _has_single_outer_escaped_pair(text, "\\'")


def _split_outer_quotes(text: str) -> tuple[str, str]:
    """Strip one matching outer quote pair, returning ``(quote, inner)``."""
    for quote_pair in ('\\\\\\"', "\\\\\\'", '\\"', "\\'"):
        if _has_single_outer_escaped_pair(text, quote_pair):
            q_len = len(quote_pair)
            return quote_pair, text[q_len:-q_len]
    if _has_single_outer_quote_pair(text):
        return text[0], text[1:-1]
    return "", text


_CONTRACTION_SUFFIXES_1 = frozenset({"s", "t", "d", "m"})
_CONTRACTION_SUFFIXES_2 = frozenset({"re", "ve", "ll"})


def _is_short_flag_before_quote(text: str, pos: int, start: int = 0) -> bool:
    """Return True when ``text[pos]`` immediately follows ``-<alnum>+`` flag syntax."""
    k = pos - 1
    if k < start or not text[k].isalnum():
        return False
    while k > start and text[k - 1].isalnum():
        k -= 1
    if k > start and text[k - 1] == "-":
        dash_idx = k - 1
        return dash_idx == start or (
            not text[dash_idx - 1].isalnum() and text[dash_idx - 1] != "_"
        )
    return False


def is_contraction_or_possessive_apostrophe(
    text: str, pos: int, n: int, *, start: int = 0
) -> bool:
    """Return True when ``text[pos] == "'"`` is an English contraction/possessive apostrophe."""
    if pos <= start or text[pos] != "'" or not text[pos - 1].isalnum():
        return False
    if _is_short_flag_before_quote(text, pos, start=start):
        return False
    if pos + 1 >= n or not text[pos + 1].isalnum():
        return True
    c1 = text[pos + 1].lower()
    if c1 in _CONTRACTION_SUFFIXES_1 and (pos + 2 >= n or not text[pos + 2].isalnum()):
        return True
    if pos + 2 < n and text[pos + 1 : pos + 3].lower() in _CONTRACTION_SUFFIXES_2:
        return pos + 3 >= n or not text[pos + 3].isalnum()
    return False


def scan_flag_rhs_span(text: str, start: int) -> tuple[int, str]:
    """Scan one flag assignment RHS starting at ``start``, returning ``(end, unquoted_text)``."""
    n = len(text)
    if start >= n:
        return start, ""
    lead = match_opening_quote(text, start, n)
    if lead is not None:
        i, lead_quote = lead
        q_len = len(lead_quote)
        while i < n:
            next_i, next_quote = advance_in_quote(text, i, n, lead_quote)
            if next_quote is None:
                if next_i < n and text[next_i] == ",":
                    break
                return next_i, text[start + q_len : i]
            i = next_i
        else:
            return n, text[start + q_len :]
    i = start
    quote: str | None = None
    while i < n:
        if quote is not None:
            i, quote = advance_in_quote(text, i, n, quote)
            continue
        if text[i].isspace():
            break
        if is_contraction_or_possessive_apostrophe(text, i, n, start=start):
            i += 1
            continue
        opened = match_opening_quote(text, i, n)
        if opened is not None:
            if i == start or text[i - 1] in (",", "="):
                i, quote = opened
                continue
            break
        if i + 3 < n and text[i : i + 4] == "\\\\\\\\":
            i += 4
        elif i + 1 < n and text[i : i + 2] == "\\\\":
            i += 2
        else:
            i += 1
    return i, text[start:i]


def _split_comma_kv_segments(text: str) -> list[str]:
    """Split comma-joined ``KEY=VAL`` segments outside quotes."""
    if '"' not in text and "'" not in text:
        return [seg.strip() for seg in text.split(",")]
    segments: list[str] = []
    current: list[str] = []
    quote: str | None = None
    i = 0
    n = len(text)
    while i < n:
        if quote is not None:
            next_i, quote = advance_in_quote(text, i, n, quote)
            current.append(text[i:next_i])
            i = next_i
            continue
        if text[i] == ",":
            segments.append("".join(current).strip())
            current = []
            i += 1
            continue
        next_i, quote = advance_outside_quote(text, i, n)
        current.append(text[i:next_i])
        i = next_i
    segments.append("".join(current).strip())
    return segments


def _strip_matching_quotes(text: str) -> str:
    return _split_outer_quotes(text)[1]


def rhs_has_sensitive_value(
    rhs: str, *, check_urls: bool = False, _depth: int = 0
) -> bool:
    candidate = _strip_matching_quotes(rhs.strip())
    if not candidate:
        return False
    kv = KV_ASSIGNMENT_RE.match(candidate)
    if kv and is_sensitive_field(kv.group(1)):
        return True
    if "," in candidate:
        for seg in _split_comma_kv_segments(candidate):
            cleaned_seg = _strip_matching_quotes(seg)
            seg_kv = KV_ASSIGNMENT_RE.match(cleaned_seg)
            if seg_kv and is_sensitive_field(seg_kv.group(1)):
                return True
            if (
                _depth < 4
                and cleaned_seg != seg
                and "," in cleaned_seg
                and rhs_has_sensitive_value(
                    cleaned_seg, check_urls=check_urls, _depth=_depth + 1
                )
            ):
                return True
            if (
                EXPLICIT_AUTH_HEADER_RE.search(cleaned_seg)
                or _DIGEST_AUTH_INLINE.search(cleaned_seg)
                or _INLINE_BEARER_REDACT.search(cleaned_seg)
            ):
                return True
            if check_urls and has_credential_url(cleaned_seg):
                return True
    if (
        EXPLICIT_AUTH_HEADER_RE.search(candidate)
        or _DIGEST_AUTH_INLINE.search(candidate)
        or _INLINE_BEARER_REDACT.search(candidate)
    ):
        return True
    return bool(check_urls and has_credential_url(candidate))


def _read_flag_rhs_with_comma_continuations(text: str, start: int) -> list[str]:
    values: list[str] = []
    n = len(text)
    end, rhs = scan_flag_rhs_span(text, start)
    if rhs:
        values.append(rhs)
    raw_seg = text[start:end]
    pos = end
    while pos < n and raw_seg.endswith(","):
        next_pos = pos
        while next_pos < n and text[next_pos].isspace():
            next_pos += 1
        if next_pos >= n:
            break
        next_end, next_rhs = scan_flag_rhs_span(text, next_pos)
        if not next_rhs or (
            match_opening_quote(text, next_pos, n) is None and next_rhs.startswith("-")
        ):
            break
        values.append(next_rhs)
        raw_seg = text[next_pos:next_end]
        pos = next_end
    return values


def flag_assignment_rhs_values(text: str) -> list[str]:
    values: list[str] = []
    stripped = text.strip()
    full_match = _FLAG_ASSIGNMENT.match(stripped)
    if full_match:
        values.append(full_match.group(1).strip())
    for inline_match in _INLINE_FLAG_ASSIGNMENT.finditer(text):
        values.extend(_read_flag_rhs_with_comma_continuations(text, inline_match.end()))
    n = len(text)
    for spaced_match in _INLINE_SPACED_FLAG.finditer(text):
        rhs_start = spaced_match.end()
        while rhs_start < n and text[rhs_start].isspace():
            rhs_start += 1
        if rhs_start >= n:
            continue
        _, first_rhs = scan_flag_rhs_span(text, rhs_start)
        if first_rhs and (
            match_opening_quote(text, rhs_start, n) is not None
            or not first_rhs.startswith("-")
        ):
            values.extend(_read_flag_rhs_with_comma_continuations(text, rhs_start))
    cleaned: list[str] = []
    for raw in values:
        raw = _strip_matching_quotes(raw)
        if raw:
            cleaned.append(raw)
    return cleaned


def has_sensitive_flag_assignment(text: str, *, check_urls: bool = False) -> bool:
    return any(
        rhs_has_sensitive_value(rhs, check_urls=check_urls)
        for rhs in flag_assignment_rhs_values(text)
    )


def has_credential_arguments(value: Any) -> bool:
    """Recognize credential option names in argv entries or a command string."""
    entries = value if isinstance(value, list) else [value]
    expect_comma_rhs = False
    for index, entry in enumerate(entries):
        if not isinstance(entry, str):
            expect_comma_rhs = False
            continue
        stripped_entry = entry.strip()
        if expect_comma_rhs:
            expect_comma_rhs = False
            if stripped_entry.startswith(('"', "'")) or not stripped_entry.startswith(
                "-"
            ):
                if rhs_has_sensitive_value(entry, check_urls=False):
                    return True
                if stripped_entry.endswith(","):
                    expect_comma_rhs = True
        if any(
            is_sensitive_field(match[1]) for match in _ARGUMENT_NAME.finditer(entry)
        ) or has_sensitive_flag_assignment(entry, check_urls=False):
            return True
        if (
            isinstance(value, list)
            and _BARE_SHORT_OR_LONG_FLAG.fullmatch(stripped_entry)
            and index + 1 < len(entries)
            and isinstance(entries[index + 1], str)
        ):
            next_entry = entries[index + 1]
            stripped_next = next_entry.strip()
            if stripped_next.startswith(('"', "'")) or not stripped_next.startswith(
                "-"
            ):
                if rhs_has_sensitive_value(next_entry, check_urls=False):
                    return True
                if stripped_next.endswith(","):
                    expect_comma_rhs = True
        elif (
            isinstance(value, list)
            and stripped_entry.endswith(",")
            and (
                _FLAG_ASSIGNMENT.match(stripped_entry)
                or _INLINE_FLAG_ASSIGNMENT.search(entry)
            )
        ):
            expect_comma_rhs = True
    return False


URL_TEXT_RE = re.compile(
    r"(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]*://(?:\\\\|\\(?![\"'])|[^\s<>\"'\\\x00-\x1f\x7f])+"
)
_ALREADY_REDACTED_TOKEN = r"\[REDACTED(?:_CREDENTIAL|_URL)?\]"
_ESCAPED_DQ_INNER = r'(?:[^"\\]|\\[^"\\]|\\\\[^"\\]|\\\\\\"|\\\\\\[^"\\]|\\\\\\\\)*'
_ESCAPED_DQ_VALUE_PATTERN = rf'\\"{_ESCAPED_DQ_INNER}\\"'
_ESCAPED_SQ_INNER = r"(?:[^'\\]|\\[^'\\]|\\\\[^'\\]|\\\\\\'|\\\\\\[^'\\]|\\\\\\\\)*"
_ESCAPED_SQ_VALUE_PATTERN = rf"\\'{_ESCAPED_SQ_INNER}\\'"
_ESCAPED2_DQ_INNER = (
    r'(?:[^"\\]|\\[^"\\]|\\\\[^"\\]|\\\\\\[^"\\]|\\\\\\\\[^"\\]'
    r'|\\\\\\\\\\[^"\\]|\\\\\\\\\\\\[^"\\]'
    r'|\\\\\\\\\\\\\\"|\\\\\\\\\\\\\\[^"\\]|\\\\\\\\\\\\\\\\)*'
)
_ESCAPED2_DQ_VALUE_PATTERN = rf'\\\\\\"{_ESCAPED2_DQ_INNER}\\\\\\"'
_ESCAPED2_SQ_INNER = (
    r"(?:[^'\\]|\\[^'\\]|\\\\[^'\\]|\\\\\\[^'\\]|\\\\\\\\[^'\\]"
    r"|\\\\\\\\\\[^'\\]|\\\\\\\\\\\\[^'\\]"
    r"|\\\\\\\\\\\\\\'|\\\\\\\\\\\\\\[^'\\]|\\\\\\\\\\\\\\\\)*"
)
_ESCAPED2_SQ_VALUE_PATTERN = rf"\\\\\\'{_ESCAPED2_SQ_INNER}\\\\\\'"
_AUTH_UNQUOTED_VALUE = (
    rf"(?:{_ALREADY_REDACTED_TOKEN}|\\\\|\\(?![\"'])|[^\s\"'\\),;\]}}])+"
)
_DIGEST_KV_VALUE = (
    rf"(?:{_ESCAPED2_DQ_VALUE_PATTERN}|{_ESCAPED2_SQ_VALUE_PATTERN}"
    rf"|{_ESCAPED_DQ_VALUE_PATTERN}|{_ESCAPED_SQ_VALUE_PATTERN}"
    rf'|"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\''
    rf"|(?:\\\\|\\(?![\"'])|[^\s,\"'\\])+)"
)
_INLINE_AUTH_PROSE_STOPWORDS = (
    "a|an|and|are|as|at|be|budget|by|count|counts|for|from|in|into|is|"
    "length|limit|limits|of|on|or|size|that|the|to|usage|was|were|with"
)
_AUTH_SCHEME = re.compile(
    rf"^(?:Bearer|Basic|Token|Digest)\s+"
    rf"(?!{_ALREADY_REDACTED_TOKEN}(?:\s|$))"
    rf"(?!(?:{_INLINE_AUTH_PROSE_STOPWORDS})(?=[.,;:!?)]*(?:\s|$)))"
    rf"\S",
    re.I,
)
_EXPLICIT_AUTH_HEADER_PREFIX = re.compile(
    rf"^(?:proxy-)?authorization\s*[:=]\s*(?:Bearer|Basic|Token|Digest)\s+(?!{_ALREADY_REDACTED_TOKEN}(?:\s|$))\S",
    re.I,
)
EXPLICIT_AUTH_HEADER_RE = re.compile(
    rf"\b(?:proxy-)?authorization\s*[:=]\s*(?:"
    rf"Digest\s+[A-Za-z_][A-Za-z0-9_-]*={_DIGEST_KV_VALUE}(?:\s*,\s*[A-Za-z_][A-Za-z0-9_-]*={_DIGEST_KV_VALUE})*"
    rf"|(?:Bearer|Basic|Token|Digest)\s+(?!{_ALREADY_REDACTED_TOKEN}(?:\\\\\\[\"']|\\[\"']|[\s\"',;)\]}}]|$))"
    rf"(?:{_ESCAPED2_DQ_VALUE_PATTERN}|{_ESCAPED2_SQ_VALUE_PATTERN}|{_ESCAPED_DQ_VALUE_PATTERN}|{_ESCAPED_SQ_VALUE_PATTERN}|\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|{_AUTH_UNQUOTED_VALUE})"
    rf")",
    re.I,
)
DIGEST_AUTH_SCHEME_RE = re.compile(
    r"\bDigest\s+[A-Za-z_][A-Za-z0-9_-]*=",
    re.I,
)
_DIGEST_AUTH_INLINE = re.compile(
    rf"\bDigest\s+[A-Za-z_][A-Za-z0-9_-]*={_DIGEST_KV_VALUE}(?:\s*,\s*[A-Za-z_][A-Za-z0-9_-]*={_DIGEST_KV_VALUE})*",
    re.I,
)
_INLINE_BEARER_REDACT = re.compile(
    rf"\b(?:Bearer|Basic|Token)\s+(?!{_ALREADY_REDACTED_TOKEN}(?:\\\\\\[\"']|\\[\"']|[\s\"',;)\]}}]|$))"
    rf"(?!(?:{_INLINE_AUTH_PROSE_STOPWORDS})(?=[.,;:!?)]*(?:\\\\\\[\"']|\\[\"']|[\s\"',;)\]}}]|$)))"
    rf"(?:{_ESCAPED2_DQ_VALUE_PATTERN}|{_ESCAPED2_SQ_VALUE_PATTERN}|{_ESCAPED_DQ_VALUE_PATTERN}|{_ESCAPED_SQ_VALUE_PATTERN}|\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|{_AUTH_UNQUOTED_VALUE})",
    re.I,
)
_QUOTED_AUTH_PREFIX = (
    rf"(?:(?:proxy-)?authorization\s*[:=]\s*)?(?:Bearer|Basic|Token)\s+"
    rf"(?!{_ALREADY_REDACTED_TOKEN}(?:\\\\\\[\"']|\\[\"']|[\"']|$))"
    rf"(?!(?:{_INLINE_AUTH_PROSE_STOPWORDS})(?=[.,;:!?)]*(?:\\\\\\[\"']|\\[\"']|[\s\"'])|$))"
)
_QUOTED_INLINE_AUTH_RE = re.compile(
    rf'(\\\\\\"){_QUOTED_AUTH_PREFIX}{_ESCAPED2_DQ_INNER}(\\\\\\")'
    rf"|(\\\\\\'){_QUOTED_AUTH_PREFIX}{_ESCAPED2_SQ_INNER}(\\\\\\')"
    rf'|(\\"){_QUOTED_AUTH_PREFIX}{_ESCAPED_DQ_INNER}(\\")'
    rf"|(\\'){_QUOTED_AUTH_PREFIX}{_ESCAPED_SQ_INNER}(\\')"
    rf'|("){_QUOTED_AUTH_PREFIX}(?:[^"\\]|\\.)*(")'
    rf"|('){_QUOTED_AUTH_PREFIX}(?:[^'\\]|\\.)*(')",
    re.I,
)
_INLINE_AUTH_CANDIDATE_WORD_RE = re.compile(
    r"\b(?:Bearer|Basic|Token)\s+\S", re.IGNORECASE
)
_INLINE_QUOTED_AUTH_BODY_RE = re.compile(
    rf"(?<![A-Za-z0-9_])"
    rf"(?:"
    rf"(?:proxy-)?authorization\s*[:=]\s*(?:Bearer|Basic|Token)\s+"
    rf"(?!{_ALREADY_REDACTED_TOKEN}(?:$|[\s,;)\]}}]))"
    rf"|(?:Bearer|Basic|Token)\s+"
    rf"(?!{_ALREADY_REDACTED_TOKEN}(?:$|[\s,;)\]}}]))"
    rf"(?!(?:{_INLINE_AUTH_PROSE_STOPWORDS})(?=[.,;:!?)]*(?:\s|$)))"
    rf")",
    re.IGNORECASE,
)
_INLINE_AUTH_COMMA_NEXT_RE = re.compile(
    r"\s*(?:(?:--?[A-Za-z][A-Za-z0-9_.-]*|[A-Za-z_][A-Za-z0-9_.-]*)=|[A-Za-z][A-Za-z0-9-]*:\s)",
)
INLINE_VALUE_NEXT_TOKEN_RE = re.compile(
    rf"(?:--?[A-Za-z][A-Za-z0-9_.-]*|[A-Za-z_][A-Za-z0-9_.-]*)="
    rf"|(?:--?[A-Za-z][A-Za-z0-9_.-]*)(?=\s|$)"
    rf"|(?:(?:proxy-)?authorization\s*[:=]\s*)?(?:Bearer|Basic|Token|Digest)\s+"
    rf"(?!(?:{_INLINE_AUTH_PROSE_STOPWORDS})(?=[.,;:!?)]*(?:\s|$)))",
    re.IGNORECASE,
)


def has_inline_auth_scheme(text: str) -> bool:
    """Return True when text contains an HTTP auth scheme credential."""
    return bool(
        EXPLICIT_AUTH_HEADER_RE.search(text)
        or _DIGEST_AUTH_INLINE.search(text)
        or _QUOTED_INLINE_AUTH_RE.search(text)
        or _INLINE_BEARER_REDACT.search(text)
    )


_SENSITIVE_FILE_KEY_PAIRS = (
    *_SENSITIVE_KEY_PAIRS,
    frozenset({"signing", "key"}),
    frozenset({"encryption", "key"}),
    frozenset({"master", "key"}),
    frozenset({"client", "secret"}),
)


def has_credential_url(text: str) -> bool:
    for match in URL_TEXT_RE.finditer(text):
        try:
            parts = urlsplit(match.group())
        except ValueError:
            return True
        if (
            not parts.scheme
            or not parts.netloc
            or parts.username is not None
            or parts.password is not None
            or bool(parts.query)
            or bool(parts.fragment)
        ):
            return True
    return False


def _has_sensitive_backend_param_values(value: Any) -> bool:
    entries = value if isinstance(value, list) else [value]
    for index, entry in enumerate(entries):
        if not isinstance(entry, str):
            continue
        if (
            rhs_has_sensitive_value(entry.strip(), check_urls=True)
            or has_inline_auth_scheme(entry)
            or has_sensitive_flag_assignment(entry, check_urls=True)
        ):
            return True
        if (
            isinstance(value, list)
            and _BARE_SHORT_OR_LONG_FLAG.fullmatch(entry.strip())
            and index + 1 < len(entries)
            and isinstance(entries[index + 1], str)
        ):
            next_entry = entries[index + 1]
            stripped_next = next_entry.strip()
            if (
                stripped_next.startswith(('"', "'"))
                or not stripped_next.startswith("-")
            ) and (
                rhs_has_sensitive_value(next_entry, check_urls=True)
                or has_inline_auth_scheme(next_entry)
            ):
                return True
    return False


def _has_sensitive_argv_values(value: Any) -> bool:
    entries = value if isinstance(value, list) else [value]
    for index, entry in enumerate(entries):
        if not isinstance(entry, str):
            continue
        if (
            rhs_has_sensitive_value(entry.strip(), check_urls=True)
            or has_inline_auth_scheme(entry)
            or has_credential_url(entry)
            or has_sensitive_flag_assignment(entry, check_urls=True)
        ):
            return True
        if (
            isinstance(value, list)
            and _BARE_SHORT_OR_LONG_FLAG.fullmatch(entry.strip())
            and index + 1 < len(entries)
            and isinstance(entries[index + 1], str)
        ):
            next_entry = entries[index + 1]
            stripped_next = next_entry.strip()
            if (
                stripped_next.startswith(('"', "'"))
                or not stripped_next.startswith("-")
            ) and (
                rhs_has_sensitive_value(next_entry, check_urls=True)
                or has_inline_auth_scheme(next_entry)
            ):
                return True
    return False


def is_sensitive_file_path(path_text: str) -> bool:
    lowered = path_text.lower().strip()
    if lowered.endswith(_SENSITIVE_FILE_SUFFIXES):
        return True
    segments = [seg for seg in _FILE_PATH_SPLIT.split(lowered) if seg]
    segment_set = set(segments)
    if segment_set.intersection(_SENSITIVE_FILE_SEGMENTS):
        return True
    if any(is_sensitive_field(seg) for seg in segments):
        return True
    return any(pair.issubset(segment_set) for pair in _SENSITIVE_FILE_KEY_PAIRS)


def _value_contains_secrets(value: Any) -> bool:
    if isinstance(value, dict):
        if redact_sensitive_fields(value) != value:
            return True
        return any(
            _value_contains_secrets(k) or _value_contains_secrets(v)
            for k, v in value.items()
        )
    if isinstance(value, list):
        return any(_value_contains_secrets(item) for item in value)
    if isinstance(value, str):
        return bool(
            has_inline_auth_scheme(value)
            or has_credential_url(value)
            or PRIVATE_KEY_MARKER_RE.search(value)
        )
    return False


def has_sensitive_file_content(content: Any) -> bool:
    if not isinstance(content, str):
        return _value_contains_secrets(content)
    stripped = content.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(content)
        except ValueError:
            parsed = None
        if isinstance(parsed, (dict, list)):
            return _value_contains_secrets(parsed)
    if (
        PRIVATE_KEY_MARKER_RE.search(content)
        or has_inline_auth_scheme(content)
        or has_credential_url(content)
    ):
        return True
    for line in content.splitlines():
        kv = CONFIG_LINE_KV_RE.match(line)
        if kv and is_sensitive_field(kv.group(1)):
            return True
    return False


def _redact_cache_files_dict(
    files: dict[Any, Any], *, drop_fields: set[str] | frozenset[str]
) -> dict[Any, Any]:
    cleaned: dict[Any, Any] = {}
    for file_key, file_val in files.items():
        path_text = str(file_key)
        if (
            path_text.replace("-", "_").lower() in drop_fields
            or is_sensitive_file_path(path_text)
            or has_sensitive_file_content(file_val)
        ):
            continue
        cleaned[file_key] = (
            redact_sensitive_fields(file_val, drop_fields=drop_fields)
            if isinstance(file_val, (dict, list))
            else file_val
        )
    return cleaned


def _redact_cache_env_dict(
    env: dict[Any, Any], *, drop_fields: set[str] | frozenset[str]
) -> dict[Any, Any]:
    cleaned: dict[Any, Any] = {}
    for env_key, env_val in env.items():
        key_text = str(env_key)
        normalized_key = key_text.replace("-", "_")
        if normalized_key.lower() in drop_fields or is_sensitive_field(normalized_key):
            continue
        if isinstance(env_val, str):
            kv = KV_ASSIGNMENT_RE.match(env_val)
            if (
                (kv and is_sensitive_field(kv.group(1)))
                or has_inline_auth_scheme(env_val)
                or has_credential_url(env_val)
            ):
                continue
            cleaned[env_key] = env_val
        elif isinstance(env_val, (dict, list)):
            redacted_val = redact_sensitive_fields(env_val, drop_fields=drop_fields)
            if isinstance(env_val, dict) and env_val and not redacted_val:
                continue
            cleaned[env_key] = redacted_val
        else:
            cleaned[env_key] = env_val
    return cleaned


def _scrub_api_token_entries(
    entries: list[Any],
    *,
    drop_fields: set[str] | frozenset[str],
    argument_fields_only: bool,
    preserve_keys: frozenset[str] = frozenset(),
) -> list[Any]:
    """Strip raw ``input`` secrets from ``api_tokens`` entries while keeping hashes."""
    cleaned: list[Any] = []
    for entry in entries:
        if isinstance(entry, dict):
            scrubbed = {k: v for k, v in entry.items() if k != "input"}
            redacted_entry = _redact_sensitive_fields(
                scrubbed,
                drop_fields=drop_fields,
                argument_fields_only=argument_fields_only,
                preserve_keys=preserve_keys,
            )
            if entry and not redacted_entry:
                continue
            cleaned.append(redacted_entry)
        elif argument_fields_only or not isinstance(entry, str):
            cleaned.append(
                _redact_sensitive_fields(
                    entry,
                    drop_fields=drop_fields,
                    argument_fields_only=argument_fields_only,
                    preserve_keys=preserve_keys,
                )
            )
    return cleaned


def _redact_parameters_dict(
    params: dict[Any, Any],
    *,
    drop_fields: set[str] | frozenset[str],
    argument_fields_only: bool,
    preserve_keys: frozenset[str] = frozenset(),
) -> dict[Any, Any]:
    """Omit sensitive component argv lists inside ``config.parameters`` mappings."""
    cleaned: dict[Any, Any] = {}
    for comp_key, comp_val in params.items():
        comp_name = str(comp_key).replace("-", "_")
        is_preserved = comp_name.lower() in preserve_keys
        if not argument_fields_only and (
            comp_name.lower() in drop_fields
            or (not is_preserved and is_sensitive_field(comp_name))
        ):
            continue
        if isinstance(comp_val, list):
            if has_credential_arguments(comp_val) or _has_sensitive_argv_values(
                comp_val
            ):
                continue
            cleaned[comp_key] = _redact_sensitive_fields(
                comp_val,
                drop_fields=drop_fields,
                argument_fields_only=argument_fields_only,
                preserve_keys=preserve_keys,
            )
        elif isinstance(comp_val, str):
            if has_credential_arguments(comp_val) or _has_sensitive_argv_values(
                comp_val
            ):
                continue
            cleaned[comp_key] = comp_val
        elif isinstance(comp_val, dict):
            redacted_sub = _redact_sensitive_fields(
                comp_val,
                drop_fields=drop_fields,
                argument_fields_only=argument_fields_only,
                preserve_keys=preserve_keys,
            )
            if comp_val and not redacted_sub:
                continue
            cleaned[comp_key] = redacted_sub
        else:
            cleaned[comp_key] = comp_val
    return cleaned


ERROR_SAFE_PROVENANCE_KEYS = frozenset(
    {
        "credential_source",
        "credential_evidence",
        "api_key_configured",
        "api_key_set",
        "api_key_id",
        "api_key_file",
        "api_key_stdin",
        "secret_notice",
        "redacted_secret",
    }
)


def _redact_sensitive_fields(
    value: Any,
    *,
    drop_fields: set[str] | frozenset[str],
    argument_fields_only: bool,
    preserve_keys: frozenset[str],
) -> Any:
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            field_name = str(key).replace("-", "_")
            field_lower = field_name.lower()
            is_preserved = field_lower in preserve_keys
            if (
                field_lower in drop_fields
                or (
                    not argument_fields_only
                    and not is_preserved
                    and is_sensitive_field(field_name)
                )
                or (
                    not is_preserved
                    and field_name
                    in {
                        "backend_parameters",
                        "injected_backend_parameters",
                        "arguments",
                        "args",
                        "run_command",
                        "default_run_command",
                        "default_backend_param",
                    }
                    and (
                        has_credential_arguments(item)
                        or (
                            _has_sensitive_argv_values(item)
                            if field_name
                            in {
                                "arguments",
                                "args",
                                "run_command",
                                "default_run_command",
                            }
                            else _has_sensitive_backend_param_values(item)
                        )
                    )
                )
            ):
                continue
            if (
                not argument_fields_only
                and not is_preserved
                and field_name == "api_tokens"
            ):
                if isinstance(item, list):
                    redacted[key] = _scrub_api_token_entries(
                        item,
                        drop_fields=drop_fields,
                        argument_fields_only=argument_fields_only,
                        preserve_keys=preserve_keys,
                    )
                elif isinstance(item, dict):
                    scrubbed = {k: v for k, v in item.items() if k != "input"}
                    redacted_obj = _redact_sensitive_fields(
                        scrubbed,
                        drop_fields=drop_fields,
                        argument_fields_only=argument_fields_only,
                        preserve_keys=preserve_keys,
                    )
                    if not (item and not redacted_obj):
                        redacted[key] = redacted_obj
                continue
            if (
                not argument_fields_only
                and not is_preserved
                and field_name == "files"
                and isinstance(item, dict)
            ):
                redacted_files = _redact_cache_files_dict(item, drop_fields=drop_fields)
                if item and not redacted_files:
                    continue
                redacted[key] = redacted_files
                continue
            if field_name == "parameters" and isinstance(item, dict):
                redacted_params = _redact_parameters_dict(
                    item,
                    drop_fields=drop_fields,
                    argument_fields_only=argument_fields_only,
                    preserve_keys=preserve_keys,
                )
                if item and not redacted_params:
                    continue
                redacted[key] = redacted_params
                continue
            if (
                not argument_fields_only
                and field_name == "cache_config"
                and isinstance(item, dict)
            ):
                cc_work = {k: v for k, v in item.items() if k != "env"}
                redacted_cc = _redact_sensitive_fields(
                    cc_work,
                    drop_fields=drop_fields,
                    argument_fields_only=argument_fields_only,
                    preserve_keys=preserve_keys,
                )
                if "env" in item and isinstance(item["env"], dict):
                    redacted_env = _redact_cache_env_dict(
                        item["env"], drop_fields=drop_fields
                    )
                    if not (item["env"] and not redacted_env):
                        redacted_cc["env"] = redacted_env
                elif "env" in item:
                    redacted_cc["env"] = _redact_sensitive_fields(
                        item["env"],
                        drop_fields=drop_fields,
                        argument_fields_only=argument_fields_only,
                        preserve_keys=preserve_keys,
                    )
                if item and not redacted_cc:
                    continue
                redacted[key] = redacted_cc
                continue
            redacted_item = _redact_sensitive_fields(
                item,
                drop_fields=drop_fields,
                argument_fields_only=argument_fields_only,
                preserve_keys=preserve_keys,
            )
            if isinstance(item, dict) and item and not redacted_item:
                continue
            redacted[key] = redacted_item
        return redacted
    if isinstance(value, list):
        return [
            _redact_sensitive_fields(
                item,
                drop_fields=drop_fields,
                argument_fields_only=argument_fields_only,
                preserve_keys=preserve_keys,
            )
            for item in value
        ]
    return value


def redact_sensitive_fields(
    value: Any,
    *,
    drop_fields: set[str] | frozenset[str] = frozenset(),
    argument_fields_only: bool = False,
    preserve_keys: set[str] | frozenset[str] = frozenset(),
) -> Any:
    """Remove credential fields, or inspect only argv carriers in error reports.

    Error reports keep provenance such as ``credential_source``; public Server
    records also filter credential-shaped field names.
    """
    normalized_preserve = (
        frozenset(str(item).replace("-", "_").lower() for item in preserve_keys)
        if preserve_keys
        else frozenset()
    )
    return _redact_sensitive_fields(
        value,
        drop_fields=drop_fields,
        argument_fields_only=argument_fields_only,
        preserve_keys=normalized_preserve,
    )


def scrub_inline_secrets(value: Any, *, preserve_url_locations: bool = True) -> Any:
    """Recursively scrub inline secrets (``KEY=VAL``, flags, Bearer/Digest) from strings."""
    if isinstance(value, str):
        return scrub_log_text(value, preserve_url_locations=preserve_url_locations)
    if isinstance(value, list):
        return [
            scrub_inline_secrets(item, preserve_url_locations=preserve_url_locations)
            for item in value
        ]
    if isinstance(value, tuple):
        return [
            scrub_inline_secrets(item, preserve_url_locations=preserve_url_locations)
            for item in value
        ]
    if isinstance(value, dict):
        return {
            (
                scrub_log_text(key, preserve_url_locations=preserve_url_locations)
                if isinstance(key, str)
                else key
            ): scrub_inline_secrets(item, preserve_url_locations=preserve_url_locations)
            for key, item in value.items()
        }
    return value


def redact_error_payload(payload: Any) -> Any:
    """Scrub secrets and URL credentials from error payloads while keeping diagnostic provenance."""
    cleaned = redact_sensitive_fields(payload, preserve_keys=ERROR_SAFE_PROVENANCE_KEYS)
    if not isinstance(cleaned, dict):
        return scrub_inline_secrets(
            redact_url_credentials(cleaned), preserve_url_locations=True
        )
    return {
        scrub_inline_secrets(
            redact_url_credentials(key), preserve_url_locations=True
        ): scrub_inline_secrets(
            redact_url_credentials(value, preserve_locations=(key == "data")),
            preserve_url_locations=True,
        )
        for key, value in cleaned.items()
    }


def _public_url(match: re.Match[str], *, preserve_locations: bool = False) -> str:
    """Show the URL origin; optionally retain locations without credentials."""
    try:
        parts = urlsplit(match.group())
    except ValueError:
        return "[REDACTED_URL]"
    if not parts.scheme or not parts.netloc:
        return "[REDACTED_URL]"
    if preserve_locations:
        sensitive = parts.username is not None or parts.query or parts.fragment
        return "[REDACTED_URL]" if sensitive else match.group()
    host = parts.netloc.rsplit("@", 1)[-1]
    return f"{parts.scheme}://{host}"


def _scan_closed_quote_end(
    text: str, q_start: int, j: int, n: int, quote: str
) -> tuple[int | None, bool]:
    """Scan from ``j`` inside ``quote`` to find its closing end index."""
    q_len = len(quote)
    while j < n:
        if q_len == 1:
            inner_ch = text[j]
            if inner_ch == "\\" and j + 1 < n:
                j += 2
                continue
            if inner_ch == quote:
                if (
                    j > q_start + 1
                    and text[j - 1] == "="
                    and (text[j - 2].isalnum() or text[j - 2] in "_.-")
                    and j + 1 < n
                    and not (text[j + 1].isspace() or text[j + 1] in ",;)]}|&:\"'\\")
                ):
                    return None, True
                return j + 1, False
            j += 1
            continue
        next_j, next_quote = advance_in_quote(text, j, n, quote)
        if next_quote is None:
            if (
                j > q_start + q_len
                and text[j - 1] == "="
                and (text[j - 2].isalnum() or text[j - 2] in "_.-")
                and next_j < n
                and not (text[next_j].isspace() or text[next_j] in ",;)]}|&:\"'\\")
            ):
                return None, True
            return next_j, False
        j = next_j
    return None, False


def _scrub_inline_auth_in_quote_inner(inner: str) -> str:
    m = len(inner)
    out: list[str] = []
    last = 0
    pos = 0
    while pos < m:
        match = _INLINE_QUOTED_AUTH_BODY_RE.search(inner, pos)
        if match is None:
            break
        auth_start = match.start()
        val_start = match.end()
        val_end = val_start
        opened_val = match_opening_quote(inner, val_start, m) if val_start < m else None
        if opened_val is not None:
            vj, val_quote = opened_val
            val_closed, _ = _scan_closed_quote_end(inner, val_start, vj, m, val_quote)
            if val_closed is not None:
                val_end = val_closed
        if val_end == val_start:
            k = val_start
            sq_bracket_depth = 0
            brace_depth = 0
            paren_depth = 0
            while k < m:
                ch = inner[k]
                if ch == "[":
                    sq_bracket_depth += 1
                elif ch == "]":
                    if sq_bracket_depth == 0:
                        break
                    sq_bracket_depth -= 1
                elif ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    if brace_depth == 0:
                        break
                    brace_depth -= 1
                elif ch == "(":
                    paren_depth += 1
                elif ch == ")":
                    if paren_depth == 0:
                        break
                    paren_depth -= 1
                if ch in ";|\n\r":
                    break
                if ch == "&" and (
                    k == val_start
                    or inner[k - 1].isspace()
                    or (k + 1 < m and inner[k + 1] == "&")
                ):
                    break
                if ch == "," and _INLINE_AUTH_COMMA_NEXT_RE.match(inner, k + 1):
                    break
                if ch.isspace():
                    ws_end = k + 1
                    while ws_end < m and inner[ws_end].isspace():
                        ws_end += 1
                    if ws_end >= m:
                        break
                    if (
                        inner[ws_end] in ";|\n\r"
                        or (
                            inner[ws_end] == "&"
                            and (
                                ws_end + 1 >= m
                                or inner[ws_end + 1].isspace()
                                or inner[ws_end + 1] == "&"
                            )
                        )
                        or match_opening_quote(inner, ws_end, m) is not None
                        or INLINE_VALUE_NEXT_TOKEN_RE.match(inner, ws_end)
                    ):
                        break
                    k = ws_end
                    continue
                k += 1
            val_end = k
        if val_end > val_start:
            out.append(inner[last:auth_start])
            out.append("[REDACTED_CREDENTIAL]")
            last = val_end
            pos = val_end
        else:
            pos = val_start
    if last == 0:
        return inner
    out.append(inner[last:])
    return "".join(out)


def _scrub_quoted_inline_auth(text: str, *, _depth: int = 0) -> str:
    """Scrub leading or non-leading inline auth schemes inside closed quotes in O(N) time."""
    if (
        '"' not in text and "'" not in text
    ) or not _INLINE_AUTH_CANDIDATE_WORD_RE.search(text):
        return text
    n = len(text)
    out: list[str] = []
    last = 0
    i = 0
    unclosed_quotes: set[str] = set()
    while i < n:
        if is_contraction_or_possessive_apostrophe(text, i, n):
            i += 1
            continue
        opened = match_opening_quote(text, i, n)
        if opened is None:
            i, _ = advance_outside_quote(text, i, n)
            continue
        q_start = i
        j, quote = opened
        q_len = len(quote)
        if quote in unclosed_quotes:
            i = j
            continue
        closed_end, embedded_open = _scan_closed_quote_end(text, q_start, j, n, quote)
        if closed_end is None:
            if not embedded_open:
                unclosed_quotes.add(quote)
            i = q_start + q_len
            continue
        inner = text[q_start + q_len : closed_end - q_len]
        updated_inner = inner
        if _depth < 2 and ('"' in updated_inner or "'" in updated_inner):
            updated_inner = _scrub_quoted_inline_auth(updated_inner, _depth=_depth + 1)
        updated_inner = _scrub_inline_auth_in_quote_inner(updated_inner)
        if updated_inner != inner:
            out.append(text[last:q_start])
            out.append(f"{quote}{updated_inner}{quote}")
            last = closed_end
        i = closed_end
    if last == 0:
        return text
    out.append(text[last:])
    return "".join(out)


def redact_url_credentials(value: Any, *, preserve_locations: bool = False) -> Any:
    """Project URL and authorization values without changing execution inputs.

    Internal assessment records retain plain locations with
    ``preserve_locations=True``. Command output shows only URL origins.
    """
    if isinstance(value, str):
        stripped = value.lstrip()
        if _AUTH_SCHEME.match(stripped) or _EXPLICIT_AUTH_HEADER_PREFIX.match(stripped):
            return "[REDACTED_CREDENTIAL]"
        masked = URL_TEXT_RE.sub(
            lambda match: _public_url(match, preserve_locations=preserve_locations),
            value,
        )
        masked = _scrub_quoted_inline_auth(masked)
        masked = EXPLICIT_AUTH_HEADER_RE.sub("[REDACTED_CREDENTIAL]", masked)
        masked = _DIGEST_AUTH_INLINE.sub("[REDACTED_CREDENTIAL]", masked)
        return _INLINE_BEARER_REDACT.sub("[REDACTED_CREDENTIAL]", masked)
    if isinstance(value, list):
        return [
            redact_url_credentials(item, preserve_locations=preserve_locations)
            for item in value
        ]
    if isinstance(value, dict):
        return {
            redact_url_credentials(key): redact_url_credentials(
                item, preserve_locations=preserve_locations
            )
            for key, item in value.items()
        }
    return value


_LOG_JSON_KV_DOUBLE_RE = re.compile(
    r'"([A-Za-z_][A-Za-z0-9_.-]*)"(\s*:\s*)"(?:[^"\\]|\\.)*"'
)
_LOG_JSON_KV_SINGLE_RE = re.compile(
    r"'([A-Za-z_][A-Za-z0-9_.-]*)'(\s*:\s*)'(?:[^'\\]|\\.)*'"
)
_LOG_JSON_KV_ESCAPED_RE = re.compile(
    rf'\\"([A-Za-z_][A-Za-z0-9_.-]*)\\"(\s*:\s*)\\"{_ESCAPED_DQ_INNER}\\"'
)
_LOG_JSON_KV_ESCAPED_SINGLE_RE = re.compile(
    rf"\\'([A-Za-z_][A-Za-z0-9_.-]*)\\'(\s*:\s*)\\'{_ESCAPED_SQ_INNER}\\'"
)
_LOG_JSON_KV_ESCAPED2_RE = re.compile(
    rf'\\\\\\"([A-Za-z_][A-Za-z0-9_.-]*)\\\\\\"(\s*:\s*)\\\\\\"{_ESCAPED2_DQ_INNER}\\\\\\"'
)
_LOG_JSON_KV_ESCAPED2_SINGLE_RE = re.compile(
    rf"\\\\\\'([A-Za-z_][A-Za-z0-9_.-]*)\\\\\\'(\s*:\s*)\\\\\\'{_ESCAPED2_SQ_INNER}\\\\\\'"
)
_LOG_UNQUOTED_VALUE = (
    rf"(?:{_ALREADY_REDACTED_TOKEN}|\\\\|\\(?![\"'])|[^\s\"'\\)\]}}`,;])+"
)
_LOG_ATTACHED_FLAG_RE = re.compile(
    rf"(^|[\s\[({{,;\"'])(--?[A-Za-z][A-Za-z0-9_.-]*)=("
    rf"{_ESCAPED2_DQ_VALUE_PATTERN}|"
    rf"{_ESCAPED2_SQ_VALUE_PATTERN}|"
    rf"{_ESCAPED_DQ_VALUE_PATTERN}|"
    rf"{_ESCAPED_SQ_VALUE_PATTERN}|"
    rf'"(?:[^"\\]|\\.)*"|'
    rf"'(?:[^'\\]|\\.)*'|"
    rf"{_LOG_UNQUOTED_VALUE})"
)
_LOG_SPACED_FLAG_RE = re.compile(
    rf"(^|[\s\[({{,;\"'])(--[A-Za-z][A-Za-z0-9_.-]*)(\s+)("
    rf"{_ESCAPED2_DQ_VALUE_PATTERN}|"
    rf"{_ESCAPED2_SQ_VALUE_PATTERN}|"
    rf"{_ESCAPED_DQ_VALUE_PATTERN}|"
    rf"{_ESCAPED_SQ_VALUE_PATTERN}|"
    rf'"(?:[^"\\]|\\.)*"|'
    rf"'(?:[^'\\]|\\.)*'|"
    rf"{_LOG_UNQUOTED_VALUE})"
)
_LOG_QUOTED_KV_RE = re.compile(
    rf'\\\\\\"([A-Za-z_][A-Za-z0-9_.-]*)={_ESCAPED2_DQ_INNER}\\\\\\"'
    rf"|\\\\\\'([A-Za-z_][A-Za-z0-9_.-]*)={_ESCAPED2_SQ_INNER}\\\\\\'"
    rf'|\\"([A-Za-z_][A-Za-z0-9_.-]*)={_ESCAPED_DQ_INNER}\\"'
    rf"|\\'([A-Za-z_][A-Za-z0-9_.-]*)={_ESCAPED_SQ_INNER}\\'"
    r'|"([A-Za-z_][A-Za-z0-9_.-]*)=(?:[^"\\]|\\.)*"'
    r"|'([A-Za-z_][A-Za-z0-9_.-]*)=(?:[^'\\]|\\.)*'"
)
_LOG_KV_RE = re.compile(
    rf"(^|[\s=,(;\[\"'{{:/])([A-Za-z_][A-Za-z0-9_.-]*)=("
    rf"{_ESCAPED2_DQ_VALUE_PATTERN}|"
    rf"{_ESCAPED2_SQ_VALUE_PATTERN}|"
    rf"{_ESCAPED_DQ_VALUE_PATTERN}|"
    rf"{_ESCAPED_SQ_VALUE_PATTERN}|"
    rf'"(?:[^"\\]|\\.)*"|'
    rf"'(?:[^'\\]|\\.)*'|"
    rf"{_LOG_UNQUOTED_VALUE})"
)
_LOG_REDACTION_MARKERS = frozenset(
    {"[REDACTED]", "[REDACTED_CREDENTIAL]", "[REDACTED_URL]"}
)
_FLAG_KV_ASSIGNMENT = re.compile(r"^(--?[A-Za-z][A-Za-z0-9_.-]*)=(.*)$", re.S)
_KV_INLINE_IN_QUOTE_RE = re.compile(
    rf"(^|[\s=,;|&(\[{{:/\\\\])"
    rf"(?:"
    rf"(--?[A-Za-z][A-Za-z0-9_.-]*|[A-Za-z_][A-Za-z0-9_.-]*)="
    rf"(?!{_ALREADY_REDACTED_TOKEN}(?:$|[\s\"',;)\]}}\\]))"
    rf"|(--[A-Za-z][A-Za-z0-9_.-]*)\s+"
    rf"(?!{_ALREADY_REDACTED_TOKEN}(?:$|[\s\"',;)\]}}\\]))"
    rf")"
)


def _is_already_redacted_value(raw_val: str) -> bool:
    _, stripped = _split_outer_quotes(raw_val)
    return stripped in _LOG_REDACTION_MARKERS or (
        stripped.startswith("[REDACTED]")
        and all(ch == "\\" for ch in stripped[len("[REDACTED]") :])
    )


def _scrub_inline_assignments_in_quote(
    inner: str,
    *,
    is_sensitive_key: Callable[[str], bool],
) -> str:
    m = len(inner)
    out: list[str] = []
    last = 0
    pos = 0
    while pos < m:
        match = _KV_INLINE_IN_QUOTE_RE.search(inner, pos)
        if match is None:
            break
        is_spaced_flag = match.group(3) is not None
        key_name = match.group(3) if is_spaced_flag else match.group(2)
        lookup_name = key_name.lstrip("-") if key_name.startswith("-") else key_name
        if not is_sensitive_key(lookup_name):
            pos = (
                match.start(3) + len(match.group(3))
                if is_spaced_flag
                else match.end() - 1
            )
            continue
        val_start = match.end()
        if val_start >= m:
            break
        val_end = val_start
        replacement = "[REDACTED]"
        opened_val = match_opening_quote(inner, val_start, m) if val_start < m else None
        if opened_val is not None:
            vj, val_quote = opened_val
            val_closed, _ = _scan_closed_quote_end(inner, val_start, vj, m, val_quote)
            if val_closed is not None:
                val_end = val_closed
                raw_val = inner[val_start:val_end]
                if _is_already_redacted_value(raw_val):
                    pos = val_end
                    continue
                replacement = _redact_log_value_token(raw_val)
        if val_end == val_start:
            if is_spaced_flag and inner[val_start] == "-":
                pos = match.start(3) + len(match.group(3))
                continue
            k = val_start
            sq_bracket_depth = 0
            brace_depth = 0
            paren_depth = 0
            while k < m:
                ch = inner[k]
                if ch == "[":
                    sq_bracket_depth += 1
                elif ch == "]":
                    if sq_bracket_depth == 0:
                        break
                    sq_bracket_depth -= 1
                elif ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    if brace_depth == 0:
                        break
                    brace_depth -= 1
                elif ch == "(":
                    paren_depth += 1
                elif ch == ")":
                    if paren_depth == 0:
                        break
                    paren_depth -= 1
                if ch in ",;|\n\r":
                    break
                if ch == "&" and (
                    k == val_start
                    or inner[k - 1].isspace()
                    or (k + 1 < m and inner[k + 1] == "&")
                ):
                    break
                if ch.isspace():
                    ws_end = k + 1
                    while ws_end < m and inner[ws_end].isspace():
                        ws_end += 1
                    if ws_end >= m:
                        break
                    if match_opening_quote(
                        inner, ws_end, m
                    ) is not None or INLINE_VALUE_NEXT_TOKEN_RE.match(inner, ws_end):
                        break
                    k = ws_end
                    continue
                k += 1
            val_end = k
            if val_end == val_start:
                pos = val_start
                continue
            if _is_already_redacted_value(inner[val_start:val_end]):
                pos = val_end
                continue
        out.append(inner[last:val_start])
        out.append(replacement)
        last = val_end
        pos = val_end
    if last == 0:
        return inner
    out.append(inner[last:])
    return "".join(out)


def _scrub_quoted_spans_in_line(
    text: str,
    *,
    is_sensitive_key: Callable[[str], bool] = is_sensitive_field,
    _depth: int = 0,
) -> str:
    """Scrub ``KEY=VAL``, sensitive flags, and comma-joined secrets inside closed quotes in O(N) time."""
    if "=" not in text and "--" not in text:
        return text
    n = len(text)
    out: list[str] = []
    last = 0
    i = 0
    unclosed_quotes: set[str] = set()
    while i < n:
        if is_contraction_or_possessive_apostrophe(text, i, n):
            i += 1
            continue
        opened = match_opening_quote(text, i, n)
        if opened is None:
            i, _ = advance_outside_quote(text, i, n)
            continue
        q_start = i
        j, quote = opened
        q_len = len(quote)
        if quote in unclosed_quotes:
            i = j
            continue
        closed_end, embedded_open = _scan_closed_quote_end(text, q_start, j, n, quote)
        if closed_end is None:
            if not embedded_open:
                unclosed_quotes.add(quote)
            i = q_start + q_len
            continue
        span = text[q_start:closed_end]
        inner = text[q_start + q_len : closed_end - q_len]
        updated_span = span
        if "=" in inner or "--" in inner:
            if _depth < 2 and ('"' in inner or "'" in inner):
                rec_inner = _scrub_quoted_spans_in_line(
                    inner, is_sensitive_key=is_sensitive_key, _depth=_depth + 1
                )
                if rec_inner != inner:
                    inner = rec_inner
                    updated_span = f"{quote}{inner}{quote}"
            if "=" in inner:
                redacted_span, changed = redact_kv_or_comma_list(
                    updated_span, is_sensitive_key=is_sensitive_key
                )
                if changed:
                    updated_span = redacted_span
                    inner = updated_span[q_len : len(updated_span) - q_len]
            if "=" in inner or "--" in inner:
                scrubbed_inner = _scrub_inline_assignments_in_quote(
                    inner, is_sensitive_key=is_sensitive_key
                )
                if scrubbed_inner != inner:
                    updated_span = f"{quote}{scrubbed_inner}{quote}"
        if updated_span != span:
            out.append(text[last:q_start])
            out.append(updated_span)
            last = closed_end
        i = closed_end
    if last == 0:
        return text
    out.append(text[last:])
    return "".join(out)


def redact_kv_or_comma_list(
    rhs: str,
    *,
    is_sensitive_key: Any = is_sensitive_field,
    _depth: int = 0,
) -> tuple[str, bool]:
    """Redact sensitive ``KEY=VAL``, sensitive flags, or comma-joined entries."""
    outer_quote, inner = _split_outer_quotes(rhs)
    kv = KV_ASSIGNMENT_RE.match(inner)
    if kv and is_sensitive_key(kv.group(1)):
        return f"{outer_quote}{kv.group(1)}=[REDACTED]{outer_quote}", True
    if "," not in inner:
        flag_kv = _FLAG_KV_ASSIGNMENT.match(inner)
        if (
            flag_kv
            and is_sensitive_key(flag_kv.group(1).lstrip("-"))
            and flag_kv.group(2) not in _LOG_REDACTION_MARKERS
        ):
            return f"{outer_quote}{flag_kv.group(1)}=[REDACTED]{outer_quote}", True
        return rhs, False
    changed = False
    redacted_segments: list[str] = []
    for seg in _split_comma_kv_segments(inner):
        seg_quote, seg_inner = _split_outer_quotes(seg)
        seg_kv = KV_ASSIGNMENT_RE.match(seg_inner)
        seg_flag = (
            _FLAG_KV_ASSIGNMENT.match(seg_inner)
            if seg_kv is None and seg_inner.startswith("-")
            else None
        )
        if seg_kv and is_sensitive_key(seg_kv.group(1)):
            redacted_segments.append(
                f"{seg_quote}{seg_kv.group(1)}=[REDACTED]{seg_quote}"
            )
            changed = True
        elif seg_flag and is_sensitive_key(seg_flag.group(1).lstrip("-")):
            if seg_flag.group(2) in _LOG_REDACTION_MARKERS:
                redacted_segments.append(seg)
            else:
                redacted_segments.append(
                    f"{seg_quote}{seg_flag.group(1)}=[REDACTED]{seg_quote}"
                )
                changed = True
        elif seg_quote and "," in seg_inner and _depth < 4:
            nested_redacted, nested_changed = redact_kv_or_comma_list(
                seg_inner,
                is_sensitive_key=is_sensitive_key,
                _depth=_depth + 1,
            )
            if nested_changed:
                redacted_segments.append(f"{seg_quote}{nested_redacted}{seg_quote}")
                changed = True
            else:
                redacted_segments.append(seg)
        else:
            redacted_segments.append(seg)
    if not changed:
        return rhs, False
    return f"{outer_quote}{','.join(redacted_segments)}{outer_quote}", True


def _redact_log_value_token(val: str) -> str:
    if _has_single_outer_escaped_pair(val, '\\\\\\"'):
        return '\\\\\\"[REDACTED]\\\\\\"'
    if _has_single_outer_escaped_pair(val, "\\\\\\'"):
        return "\\\\\\'[REDACTED]\\\\\\'"
    if _has_single_outer_escaped_dq_pair(val):
        return '\\"[REDACTED]\\"'
    if _has_single_outer_escaped_sq_pair(val):
        return "\\'[REDACTED]\\'"
    return "[REDACTED]"


def _scrub_log_line(
    line_body: str,
    *,
    preserve_url_locations: bool = False,
    is_sensitive_key: Callable[[str], bool] = is_sensitive_field,
) -> str:
    if not line_body:
        return line_body

    def _replace_json_double(match: re.Match[str]) -> str:
        key, sep = match.group(1), match.group(2)
        if is_sensitive_key(key):
            return f'"{key}"{sep}"[REDACTED]"'
        return match.group(0)

    def _replace_json_single(match: re.Match[str]) -> str:
        key, sep = match.group(1), match.group(2)
        if is_sensitive_key(key):
            return f"'{key}'{sep}'[REDACTED]'"
        return match.group(0)

    def _replace_json_escaped(match: re.Match[str]) -> str:
        key, sep = match.group(1), match.group(2)
        if is_sensitive_key(key):
            return f'\\"{key}\\"{sep}\\"[REDACTED]\\"'
        return match.group(0)

    def _replace_json_escaped_single(match: re.Match[str]) -> str:
        key, sep = match.group(1), match.group(2)
        if is_sensitive_key(key):
            return f"\\'{key}\\'{sep}\\'[REDACTED]\\'"
        return match.group(0)

    def _replace_json_escaped2(match: re.Match[str]) -> str:
        key, sep = match.group(1), match.group(2)
        if is_sensitive_key(key):
            return f'\\\\\\"{key}\\\\\\"{sep}\\\\\\"[REDACTED]\\\\\\"'
        return match.group(0)

    def _replace_json_escaped2_single(match: re.Match[str]) -> str:
        key, sep = match.group(1), match.group(2)
        if is_sensitive_key(key):
            return f"\\\\\\'{key}\\\\\\'{sep}\\\\\\'[REDACTED]\\\\\\'"
        return match.group(0)

    scrubbed = _LOG_JSON_KV_ESCAPED2_RE.sub(_replace_json_escaped2, line_body)
    scrubbed = _LOG_JSON_KV_ESCAPED2_SINGLE_RE.sub(
        _replace_json_escaped2_single, scrubbed
    )
    scrubbed = _LOG_JSON_KV_ESCAPED_RE.sub(_replace_json_escaped, scrubbed)
    scrubbed = _LOG_JSON_KV_ESCAPED_SINGLE_RE.sub(
        _replace_json_escaped_single, scrubbed
    )
    scrubbed = _LOG_JSON_KV_DOUBLE_RE.sub(_replace_json_double, scrubbed)
    scrubbed = _LOG_JSON_KV_SINGLE_RE.sub(_replace_json_single, scrubbed)
    scrubbed = _scrub_quoted_spans_in_line(scrubbed, is_sensitive_key=is_sensitive_key)

    def _replace_attached_flag(match: re.Match[str]) -> str:
        prefix, flag, val = match.group(1), match.group(2), match.group(3)
        if is_sensitive_key(flag.lstrip("-")):
            return f"{prefix}{flag}={_redact_log_value_token(val)}"
        redacted_val, changed = redact_kv_or_comma_list(
            val, is_sensitive_key=is_sensitive_key
        )
        if changed:
            return f"{prefix}{flag}={redacted_val}"
        if "=" in val or "--" in val:
            inline_val = _scrub_inline_assignments_in_quote(
                val, is_sensitive_key=is_sensitive_key
            )
            if inline_val != val:
                return f"{prefix}{flag}={inline_val}"
        return match.group(0)

    def _replace_spaced_flag(match: re.Match[str]) -> str:
        prefix, flag, sep, val = (
            match.group(1),
            match.group(2),
            match.group(3),
            match.group(4),
        )
        if not val.startswith("-") and val not in _LOG_REDACTION_MARKERS:
            if is_sensitive_key(flag.lstrip("-")):
                return f"{prefix}{flag}{sep}{_redact_log_value_token(val)}"
            redacted_val, changed = redact_kv_or_comma_list(
                val, is_sensitive_key=is_sensitive_key
            )
            if changed:
                return f"{prefix}{flag}{sep}{redacted_val}"
            if "=" in val or "--" in val:
                inline_val = _scrub_inline_assignments_in_quote(
                    val, is_sensitive_key=is_sensitive_key
                )
                if inline_val != val:
                    return f"{prefix}{flag}{sep}{inline_val}"
        return match.group(0)

    def _replace_quoted_kv(match: re.Match[str]) -> str:
        redacted, changed = redact_kv_or_comma_list(
            match.group(0), is_sensitive_key=is_sensitive_key
        )
        return redacted if changed else match.group(0)

    def _replace_kv(match: re.Match[str]) -> str:
        prefix, key, val = match.group(1), match.group(2), match.group(3)
        if is_sensitive_key(key):
            if val in _LOG_REDACTION_MARKERS or (
                val.startswith("[REDACTED]")
                and all(ch == "\\" for ch in val[len("[REDACTED]") :])
            ):
                return match.group(0)
            return f"{prefix}{key}={_redact_log_value_token(val)}"
        redacted_val, changed = redact_kv_or_comma_list(
            val, is_sensitive_key=is_sensitive_key
        )
        if changed:
            return f"{prefix}{key}={redacted_val}"
        if "=" in val or "--" in val:
            inline_val = _scrub_inline_assignments_in_quote(
                val, is_sensitive_key=is_sensitive_key
            )
            if inline_val != val:
                return f"{prefix}{key}={inline_val}"
        return match.group(0)

    scrubbed = _LOG_ATTACHED_FLAG_RE.sub(_replace_attached_flag, scrubbed)
    scrubbed = _LOG_SPACED_FLAG_RE.sub(_replace_spaced_flag, scrubbed)
    scrubbed = _LOG_QUOTED_KV_RE.sub(_replace_quoted_kv, scrubbed)
    scrubbed = str(
        redact_url_credentials(scrubbed, preserve_locations=preserve_url_locations)
    )
    return _LOG_KV_RE.sub(_replace_kv, scrubbed)


def scrub_log_text(
    text: str,
    *,
    preserve_url_locations: bool = False,
    is_sensitive_key: Callable[[str], bool] = is_sensitive_field,
) -> str:
    """Scrub auth headers, URL credentials, API keys, and sensitive flags/env vars from logs."""
    if not text:
        return text
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.endswith("\r\n"):
            body, ending = line[:-2], "\r\n"
        elif line.endswith(("\n", "\r")):
            body, ending = line[:-1], line[-1]
        else:
            body, ending = line, ""
        out.append(
            _scrub_log_line(
                body,
                preserve_url_locations=preserve_url_locations,
                is_sensitive_key=is_sensitive_key,
            )
            + ending
        )
    return "".join(out)


def scrub_public_text(value: Any) -> Any:
    """Scrub inline secrets and URL credentials while keeping plain URL locations."""
    if isinstance(value, str):
        return scrub_log_text(
            redact_url_credentials(value, preserve_locations=True),
            preserve_url_locations=True,
        )
    return value


def is_sensitive_label_key(key: str) -> bool:
    """Return True when a label or diff key (including slash-prefixed keys) is sensitive."""
    return is_sensitive_field(key) or (
        "/" in key and any(is_sensitive_field(part) for part in key.split("/") if part)
    )


def public_text_or_none(
    value: Any,
    *,
    coerce: bool = True,
    allow_enum: bool = True,
    preserve_url_locations: bool = True,
) -> str | None:
    """Normalize a text value and scrub inline secrets and URL credentials."""
    text = string_or_none(value, coerce=coerce, allow_enum=allow_enum)
    if text is None:
        return None
    if not preserve_url_locations:
        return scrub_log_text(text)
    return scrub_log_text(
        redact_url_credentials(text, preserve_locations=True),
        preserve_url_locations=True,
    )
