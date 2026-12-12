"""Secret detection, credential redaction, and log scrubbing helpers."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Mapping
from contextlib import suppress
from typing import Any
from urllib.parse import unquote, urlsplit

from .value_utils import string_or_none

_SFM = frozenset(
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
_STQ = frozenset(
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
_SSQ = frozenset(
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
ERROR_SAFE_PROVENANCE_KEYS = frozenset(
    {
        "credential_source",
        "credential_evidence",
        "api_key_configured",
        "api_key_set",
        "api_key_id",
        "api_key_name",
        "api_key_file",
        "inference_api_key_file",
        "api_key_stdin",
        "secret_notice",
        "redacted_secret",
    }
)
_TM = frozenset(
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
_SP = frozenset(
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
_AC = frozenset(
    {
        "backend_parameters",
        "injected_backend_parameters",
        "arguments",
        "args",
        "run_command",
        "default_run_command",
        "default_backend_param",
    }
)
_AU = frozenset({"arguments", "args", "run_command", "default_run_command"})
_CR = frozenset(
    {
        "args",
        "arguments",
        "auth",
        "authentication",
        "backend_parameters",
        "cache_config",
        "command",
        "connection",
        "default_backend_param",
        "default_env",
        "dsn",
        "endpoint",
        "entrypoint",
        "env",
        "environment",
        "files",
        "header",
        "headers",
        "image_credentials",
        "injected_backend_parameters",
        "l2_storages",
        "parameters",
        "params",
        "proxy",
        "proxy_url",
        "run_command",
        "uri",
        "url",
        "worker_config",
    }
)
_CT = frozenset(
    {
        "args",
        "arguments",
        "auth",
        "credentials",
        "env",
        "environment",
        "header",
        "headers",
        "parameters",
    }
)
_LM = frozenset(
    {
        "auth",
        "authentication",
        "default_env",
        "env",
        "environment",
        "files",
        "header",
        "headers",
    }
)
_PRK = frozenset(
    {
        "comment",
        "comments",
        "content",
        "description",
        "digest",
        "display_name",
        "label",
        "message",
        "messages",
        "name",
        "note",
        "notes",
        "prompt",
        "prompts",
        "reason",
        "summary",
        "title",
    }
)
_AK = frozenset(
    {
        "args",
        "arguments",
        "backend_parameters",
        "command",
        "default_backend_param",
        "injected_backend_parameters",
        "parameters",
        "run_command",
    }
)
_SW = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)
_TP_T = (
    "sk-",
    "pk-",
    "rk-",
    "hf_",
    "ghp-",
    "ghp_",
    "gho-",
    "gho_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "gsk-",
    "akia",
)
TOKEN_PREFIXES = _TP_T
_TP = frozenset(_TP_T)
_FSEG = frozenset({"secrets", "netrc", "htpasswd"})
_RM = frozenset({"[REDACTED]", "[REDACTED_CREDENTIAL]", "[REDACTED_URL]"})
_KEY_PAIR_SPECS = frozenset(
    {"api:key", "access:key", "auth:key", "client:key", "private:key"}
)
_FILE_PAIR_SPECS = frozenset(
    {"signing:key", "encryption:key", "master:key", "client:secret"}
)
_ST = (
    _SFM,
    _STQ,
    _SSQ,
    ERROR_SAFE_PROVENANCE_KEYS,
    _TM,
    _SP,
    _AC,
    _AU,
    _CR,
    _CT,
    _LM,
    _PRK,
    _AK,
    _SW,
    _TP,
    _FSEG,
    _RM,
    _KEY_PAIR_SPECS,
    _FILE_PAIR_SPECS,
)
_KP = [frozenset(x.split(":")) for x in _KEY_PAIR_SPECS]
_FP = [*_KP, *(frozenset(x.split(":")) for x in _FILE_PAIR_SPECS)]
_BAD_EXT = (".pem", ".key", ".p12", ".pfx", ".jks", ".kdbx", ".netrc", ".htpasswd")
_QUOTES, _C = ('\\\\\\"', "\\\\\\'", '\\"', "\\'", '"', "'"), re.compile
_RED = r"\[REDACTED(?:_CREDENTIAL|_URL)?\]"
_QV = r'"[^"\\]*(?:\\.[^"\\]*)*"|\'[^\'\\]*(?:\\.[^\'\\]*)*\'|\\"(?:[^"\\]|\\\\|\\[^"\\])*\\"|\'(?:[^\'\\]|\\\\|\\[^\'\\])*\\\''
_PR = "a|an|and|are|as|at|be|budget|by|count|counts|for|from|in|into|is|length|limit|limits|of|on|or|size|that|the|to|usage|was|were|with"
_PR_SET = frozenset(_PR.split("|"))
_AUTH_STOPWORDS = _PR_SET | frozenset({"missing", "invalid", "expired"})
_AUTH_PROSE_NOUNS = frozenset(
    {
        "algorithm",
        "budget",
        "cache",
        "check",
        "classification",
        "count",
        "embedding",
        "embeddings",
        "error",
        "format",
        "generation",
        "healing",
        "id",
        "ids",
        "info",
        "latency",
        "length",
        "limit",
        "mismatch",
        "mode",
        "model",
        "policy",
        "scheduler",
        "server",
        "size",
        "status",
        "stream",
        "successfully",
        "summary",
        "throughput",
        "type",
        "verification",
        "verified",
        "warning",
    }
)
_ML_SAFE = frozenset(
    {
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "unk_token_id",
        "sep_token_id",
        "cls_token_id",
        "mask_token_id",
        "token_id",
        "token_type_ids",
        "token_healing",
        "session_cache",
    }
)
_ML_DTYPES = frozenset(
    {
        "bf16",
        "bfloat16",
        "float16",
        "float32",
        "float64",
        "float8_e4m3fn",
        "float8_e5m2",
        "fp16",
        "fp32",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
        "int4",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    }
)
_DP = rf"[A-Za-z_][A-Za-z0-9_-]*=(?:{_QV}|[^\s,\"'\\]+)"
_DT = rf"(?:{_QV}|[^\s\"'\\),;\]}}]+)"
_A0 = r"^\s*(?:-\s+)?(?:export\s+)?[\"']?([A-Za-z0-9_.-]+)[\"']?\s*(?:=|:(?=\s|$))\s*(.+?)\s*$"
_A1 = r"(\\?\x22|\\?')([A-Za-z_][A-Za-z0-9_.-]*)\1(\s*:\s*)\1([^\x22'\\]*(?:\\.[^\x22'\\]*)*)\1"
_A2 = rf"(^|[\s=,(;\[\"'{{:/])([A-Za-z_][A-Za-z0-9_.-]*)([ \t]*=[ \t]*)({_QV}|(?:{_RED}|[^\s\"'\\)\]}}`,;])+)"
_A2C = rf"(^|[\s=,(;\[\"'{{])([A-Za-z_][A-Za-z0-9_.-]*)(:[ \t]*)({_QV}|(?:{_RED}|[^\s\"'\\)\]}}`,;])+)"
_A4 = (
    rf"\b(?:proxy-)?authorization\s*[:=]\s*"
    rf"(?:Digest\s+(?!{_RED}(?:[\s\"',;)\]}}]|$))(?:{_DP}|{_DT})(?:\s*,\s*(?:{_DP}|{_DT}))*"
    rf"|(?:Bearer|Basic|Token)\s+(?!{_RED}(?:[\s\"',;)\]}}]|$)){_DT})"
)
_A5 = rf"\bBearer\s+(?!{_RED}(?:[\s\"',;)\]}}]|$))(?!(?:{_PR})(?=[.,;:!?)]*(?:[\s\"',;)\]}}]|$))){_DT}"
_A5C = rf"\b(?:Bearer|Basic|(?-i:Token))\s*:\s*(?!{_RED}(?:[\s\"',;)\]}}]|$))(?!(?:{_PR}|missing|invalid|expired)(?=[.,;:!?)]*(?:[\s\"',;)\]}}]|$))){_DT}"
_CFG_KV, _JKV, _LKV, _LCV, _EAH = (
    _C(_A0),
    _C(_A1),
    _C(_A2),
    _C(_A2C),
    _C(_A4, re.I),
)
_PKEY, _PS = _C(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"), _C(r"[/\\._-]+")
_URL = _C(r"(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]*://[^\s<>\"'\\\x00-\x1f\x7f]+")
_URL_TRAIL_PUNCT = ".,;:!?)]}"
_SLACK_WEBHOOK_PATH_RE = _C(r"/services/t[a-z0-9]+/", re.I)
_TELEGRAM_BOT_PATH_RE = _C(r"/bot\d+:", re.I)
_LFG = _C(r"(^|[\s\[({,;\"'])(--?[A-Za-z][A-Za-z0-9_.-]*)(?:=|\s+(?![-\s]))")
_AN, _LQ = _C(r"--([A-Za-z][A-Za-z0-9_.-]*)"), _C(r'^(\\\\["\']|\\["\']|["\'])')
_BF, _FKV = _C(r"^--?[A-Za-z0-9_.-]+$"), _C(r"^(--?[A-Za-z0-9_.-]+)=(.*)$", re.S)
_CSEG, _RHSS = _C(rf'(?:{_QV}|[^,"\'])+'), _C(rf'(?:{_QV}|(?:[^\s"\'\\]|\\.)+)')
_IF = _C(r"(?:^|(?<=\s))(--?[A-Za-z0-9_.-]+)(?:=|\s+(?=-|\S))")
CAMEL_BOUNDARY_RE = _C(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
KV_ASSIGNMENT_RE = _C(r"^([A-Za-z_][A-Za-z0-9_.-]*)=(.*)$")
_DIG_M = _C(r"\bDigest\s+[A-Za-z_][A-Za-z0-9_-]*=", re.I)
_URX = _C(rf"{_A4}|\bDigest\s+{_DP}(?:\s*,\s*{_DP})*|{_A5}|{_A5C}", re.I)
_BARE_BT = _C(
    rf"\b(Basic|Token|Digest)\s+(?!{_RED}(?:[\s\"',;)\]}}]|$))({_QV}|[^\s\"'\\),;\]}}]+)",
    re.I,
)
_AUTH_CONTEXT_RE = _C(
    r"(?:\b(?:401|403|authorization|proxy-authorization|www-authenticate|rejected|header)\b|(?:^|[\s(])-H\b|--header\b|[A-Za-z0-9_-]*auth[A-Za-z0-9_-]*\s*[:=])",
    re.I,
)
_OPAQUE_TOK_RE, _LOWER_HYPHEN_RE = (
    _C(r"[A-Za-z0-9._~+/=-]{16,}"),
    _C(r"[a-z-]+"),
)
_SKIP_WS_FLAGS = frozenset({"api_key_file", "api_key_stdin", "inference_api_key_file"})


def _norm_key(key: Any) -> str:
    ks = str(key)
    s = ks.lower() if ks.isupper() else CAMEL_BOUNDARY_RE.sub("_", ks).lower()
    return s.replace("-", "_")


def is_sensitive_field(key: str) -> bool:
    """Return True when a field name looks like a secret or credential."""
    if "." in key:
        return any(is_sensitive_field(p) for p in key.split("."))
    norm = _norm_key(key)
    if key == "sessionKeys" or norm == "session_affinity" or norm in _ML_SAFE:
        return False
    ps = set(norm.split("_"))
    if norm in _SFM or (ps & _SP) or any(p <= ps for p in _KP):
        return True
    if "session" in ps:
        return not (ps & _SSQ) or bool(ps & {"id", "key", "token"})
    return "token" in ps and (bool(ps & _TM) or not (ps & _STQ))


_JWT_VAL_RE = _C(r"^eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+$")
_AWS_KEY_ID_RE = _C(r"^(?:AKIA|ASIA)[A-Z0-9]{16}$")
_MODEL_SLUG_VAL_RE = _C(r"^[a-z0-9]+(?:-[a-z0-9]+){2,}$")
_REAL_SK_PFX = ("sk-live-", "sk-test-", "sk-proj-", "sk-ant-", "sk-svcacct-")
_DELIM_SECRET_PFX = (
    "sk-",
    "rk-",
    "hf_",
    "ghp-",
    "ghp_",
    "gho-",
    "gho_",
    "github_pat_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "gsk-",
)
_INLINE_SECRET_TOK_RE = _C(
    r"(?<![A-Za-z0-9_./:-])(?:"
    r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+"
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}"
    r"|(?i:"
    + "|".join(re.escape(p) for p in sorted(_DELIM_SECRET_PFX, key=len, reverse=True))
    + r")[^\s\"'\\,;)(\[\]{}/:]+"
    r")"
)


def is_secret_token_value(value: Any, *, allow_model_slug: bool = True) -> bool:
    """Return True when a string value matches a known secret token format."""
    if not isinstance(value, str):
        return False
    s = value.strip().strip("\"'")
    if not s or any(ch.isspace() for ch in s):
        return False
    if _JWT_VAL_RE.fullmatch(s):
        return True
    low = s.lower()
    if len(low) < 12 or "/" in low or ":" in low:
        return False
    if low.startswith(("akia", "asia")):
        return bool(_AWS_KEY_ID_RE.fullmatch(s))
    if not low.startswith(_DELIM_SECRET_PFX):
        return False
    if low.startswith("hf_") and "_" in low[3:]:
        return False
    return not (
        allow_model_slug
        and _MODEL_SLUG_VAL_RE.fullmatch(s)
        and not low.startswith(_REAL_SK_PFX)
    )


def _sub_inline_secret_tokens(text: str) -> str:
    return _INLINE_SECRET_TOK_RE.sub(
        lambda m: "[REDACTED]" if is_secret_token_value(m[0]) else m[0],
        text,
    )


def is_sensitive_label_key(key: str) -> bool:
    """Return True when a label or diff key is sensitive."""
    parts = [p for p in key.split("/") if p] if "/" in key else ()
    return is_sensitive_field(key) or any(is_sensitive_field(p) for p in parts)


def _unquote(text: str) -> tuple[str, str]:
    for q in _QUOTES:
        if len(text) >= 2 * len(q) and text.startswith(q) and text.endswith(q):
            return q, text[len(q) : -len(q)]
    return "", text


def scan_flag_rhs_span(text: str, start: int) -> tuple[int, str]:
    """Scan one flag assignment RHS starting at start, returning (end, unquoted)."""
    m = _RHSS.match(text, start) if start < len(text) else None
    return (m.end(), _unquote(m[0])[1]) if m else (start, "")


def _scan_rhs(rhs, fn=is_sensitive_field, urls=False, red=False, _d=0):
    oq, inner = _unquote(rhs if red else rhs.strip())
    if not inner:
        return rhs, False
    has_c = "," in inner
    segs = [m[0].strip() for m in _CSEG.finditer(inner)] if has_c else [inner]
    chg, out = False, []
    for seg in segs:
        sq, si = _unquote(seg) if has_c else ("", seg)
        skv = KV_ASSIGNMENT_RE.match(si)
        sf = _FKV.match(si) if red and not skv and si.startswith("-") else None
        if (skv and (fn(skv[1]) or is_secret_token_value(_unquote(skv[2])[1]))) or (
            sf
            and (fn(sf[1].lstrip("-")) or is_secret_token_value(_unquote(sf[2])[1]))
            and sf[2] not in _RM
        ):
            seg, chg = f"{sq}{(skv or sf)[1]}=[REDACTED]{sq}", True
        elif is_secret_token_value(si):
            seg, chg = f"{sq}[REDACTED]{sq}", True
        elif not red and (
            _has_inline_auth(si, strict=True)
            or (urls and has_credential_url(si))
            or any(fn(mc[2]) for mc in _LCV.finditer(si))
        ):
            return rhs, True
        elif has_c and sq and "," in si and _d < 4:
            nr, nc = _scan_rhs(si, fn, urls, red, _d + 1)
            if nc:
                seg, chg = f"{sq}{nr}{sq}", True
        if not red and chg:
            return rhs, True
        out.append(seg)
    return (f"{oq}{','.join(out)}{oq}", True) if red and chg else (rhs, chg)


def redact_kv_or_comma_list(rhs, *, is_sensitive_key=is_sensitive_field):
    """Redact sensitive KEY=VAL, sensitive flags, or comma-joined entries."""
    return _scan_rhs(rhs, fn=is_sensitive_key, red=True)


def _argv_has_secrets(val, entry_url=False, raw=True):
    is_lst = isinstance(val, list)
    entries, cont = (val if is_lst else [val]), False
    for i, entry in enumerate(entries):
        if not isinstance(entry, str):
            cont = False
            continue
        s = entry.strip()
        iv = s[:1] in "\"'" or not s.startswith("-")
        if cont and iv and _scan_rhs(entry, urls=raw)[1]:
            return True
        cont = cont and iv and s.endswith(",")
        if any(is_sensitive_field(m[1]) for m in _AN.finditer(entry)):
            return True
        if (m := _FKV.match(s)) and (
            _scan_rhs(_unquote(m[2].strip())[1], urls=raw)[1]
            or (
                bool(_AUTH_CONTEXT_RE.search(m[1]))
                and _has_inline_auth(f"{m[1]} {_unquote(m[2].strip())[1]}", strict=True)
            )
        ):
            return True
        for m in _IF.finditer(entry):
            rs = (entry.find("=", m.start()) + 1) if "=" in m[0] else m.end() - 1
            while rs < len(entry):
                rs = len(entry) - len(entry[rs:].lstrip())
                end, rhs = scan_flag_rhs_span(entry, rs)
                if not rhs or (rhs.startswith("-") and not _LQ.match(entry[rs:])):
                    break
                if _scan_rhs(_unquote(rhs)[1], urls=raw)[1]:
                    return True
                rs = end if entry[rs:end].endswith(",") else len(entry)
        if raw and (_scan_rhs(s, urls=True)[1] or _has_inline_auth(entry, strict=True)):
            return True
        if raw and entry_url and has_credential_url(entry):
            return True
        nxt = entries[i + 1] if i + 1 < len(entries) else None
        if isinstance(nxt, str) and _BF.fullmatch(s):
            ns = nxt.strip()
            if ns[:1] in "\"'" or not ns.startswith("-"):
                nh = (raw and _has_inline_auth(nxt, strict=True)) or (
                    bool(_AUTH_CONTEXT_RE.search(s))
                    and _has_inline_auth(f"{s} {nxt}", strict=True)
                )
                if _scan_rhs(nxt, urls=raw)[1] or nh:
                    return True
                cont = ns.endswith(",")
        elif is_lst and s.endswith(",") and "=" in s:
            cont = True
    return False


def has_credential_arguments(value: Any) -> bool:
    """Recognize credential option names or secret values in argv entries."""
    return _argv_has_secrets(value, raw=False)


def _is_bare_secret_token(sch: str, raw_tok: str) -> bool:
    unq = _unquote(raw_tok)[1].strip("\"'")
    if unq.rstrip(".,:;)}\"'") in _RM:
        return False
    tok = unq.rstrip(".,:;)]}\"'")
    low = tok.lower()
    if not tok:
        return False
    if sch == "token":
        if low in _PR_SET or low in _ML_DTYPES:
            return False
        if low.startswith(_TP_T):
            return True
        if (
            len(tok) >= 8
            and any(c.isascii() and c.isalpha() for c in tok)
            and any(c.isdigit() for c in tok)
        ):
            return True
        if (
            len(tok) >= 12
            and any(c.islower() for c in tok)
            and any(c.isupper() for c in tok)
        ):
            return True
        return bool(
            len(tok) >= 16
            and _OPAQUE_TOK_RE.fullmatch(tok)
            and not _LOWER_HYPHEN_RE.fullmatch(tok)
        )
    if sch == "basic":
        if low.startswith(_TP_T):
            return True
        if len(tok) >= 8 and len(tok) % 4 == 0:
            with suppress(ValueError, UnicodeError):
                d = base64.b64decode(tok, validate=True).decode("utf-8")
                return ":" in d and all(c == "\t" or 0x20 <= ord(c) <= 0x7E for c in d)
    return False


def _should_redact_bare_auth(
    m: re.Match[str], text: str, *, strict: bool = False
) -> bool:
    raw_sch, raw_tok = m[1], m[2]
    sch = raw_sch.lower()
    unq = _unquote(raw_tok)[1].strip("\"'")
    if unq.rstrip(".,:;)}\"'") in _RM:
        return False
    tok = unq.rstrip(".,:;)]}\"'")
    low = tok.lower()
    if not tok or low in _AUTH_STOPWORDS or low in _ML_DTYPES:
        return False
    if _is_bare_secret_token(sch, raw_tok):
        return True
    line_start = text.rfind("\n", 0, m.start()) + 1
    line_end = text.find("\n", m.end())
    if line_end == -1:
        line_end = len(text)
    line_prefix = text[line_start : m.start()]
    line_suffix = text[m.end() : line_end]
    if _AUTH_CONTEXT_RE.search(line_prefix):
        return True
    if low in _AUTH_PROSE_NOUNS:
        return False
    if strict:
        return bool(raw_sch[0].isupper())
    return bool(
        raw_sch[0].isupper() and not line_prefix.strip() and not line_suffix.strip()
    )


def _sub_bare_bt(text: str, *, strict: bool = False) -> str:
    return _BARE_BT.sub(
        lambda m: (
            "[REDACTED_CREDENTIAL]"
            if _should_redact_bare_auth(m, text, strict=strict)
            else m[0]
        ),
        text,
    )


def _has_inline_auth(text: str, *, strict: bool = False) -> bool:
    return bool(_URX.search(text)) or _sub_bare_bt(text, strict=strict) != text


def has_inline_auth_scheme(text: str) -> bool:
    """Return True when text contains an HTTP auth scheme credential."""
    return _has_inline_auth(text, strict=False)


def _split_url_trailing_punct(raw: str) -> tuple[str, str]:
    end = len(raw)
    while end > 0 and raw[end - 1] in _URL_TRAIL_PUNCT:
        if raw[end - 1] == ")" and raw[:end].count("(") >= raw[:end].count(")"):
            break
        end -= 1
    return raw[:end], raw[end:]


def has_credential_url(text: str, *, include_query: bool = True) -> bool:
    """Return True when text contains a URL with credentials, secret path, or query/fragment."""
    for m in _URL.finditer(text):
        raw_url, _ = _split_url_trailing_punct(m[0])
        p = None
        with suppress(ValueError):
            p = urlsplit(raw_url)
        if not p or p.username is not None or p.password is not None:
            return True
        if _url_path_has_secret(p.path):
            return True
        if include_query and (not p.scheme or not p.netloc or p.query or p.fragment):
            return True
    return False


def _bad_file(fk: str, fv: Any) -> bool:
    low = fk.lower().strip()
    sset = {s for s in _PS.split(low) if s}
    if low.endswith(_BAD_EXT) or (sset & _FSEG) or any(p <= sset for p in _FP):
        return True
    if any(is_sensitive_field(s) for s in sset):
        return True
    if isinstance(fv, (dict, list)):
        items = (x for kv in fv.items() for x in kv) if isinstance(fv, dict) else fv
        bad_d = isinstance(fv, dict) and redact_sensitive_fields(fv) != fv
        return bad_d or any(_bad_file("", x) for x in items)
    if not isinstance(fv, str):
        return False
    if fv.strip().startswith(("{", "[")):
        with suppress(ValueError):
            if isinstance((parsed := json.loads(fv)), (dict, list)):
                return _bad_file("", parsed)
    if _PKEY.search(fv) or _has_inline_auth(fv, strict=True) or has_credential_url(fv):
        return True
    return any(
        (m := _CFG_KV.match(ln)) and is_sensitive_field(m[1]) for ln in fv.splitlines()
    )


def _obj_secrets(val: Any, carrier: bool = False, lit: bool = False) -> bool:
    if isinstance(val, Mapping):
        for k, v in val.items():
            if has_credential_url(ks := str(k), include_query=False):
                return True
            nk = _norm_key(ks)
            if nk == "api_tokens":
                if not isinstance(v, (list, Mapping)):
                    return True
                lst = isinstance(v, list)
                for e in v if lst else [v]:
                    mh = isinstance(e, Mapping) and ("input" in e or _obj_secrets(e))
                    sh = not isinstance(e, Mapping) and _obj_secrets(e, not lst)
                    if (isinstance(e, str) and lst) or mh or sh:
                        return True
                continue
            if nk == "files" and isinstance(v, Mapping):
                if any(_bad_file(str(fk), fv) for fk, fv in v.items()):
                    return True
                continue
            if is_sensitive_field(nk) or (nk in _AK and has_credential_arguments(v)):
                return True
            is_c = lit or nk in _CR or bool(set(nk.split("_")) & _CT)
            sub = True if is_c else (False if nk in _PRK else carrier)
            if _obj_secrets(v, sub, nk in _LM and isinstance(v, Mapping)):
                return True
        return False
    if isinstance(val, (list, tuple)):
        hit = carrier and has_credential_arguments(list(val))
        return hit or any(_obj_secrets(x, carrier) for x in val)
    if not isinstance(val, str):
        return False
    if is_secret_token_value(val):
        return True
    if has_credential_url(val, include_query=False):
        return True
    if (
        _PKEY.search(val)
        or _EAH.search(val)
        or _DIG_M.search(val)
        or _has_inline_auth(val, strict=carrier)
    ):
        return True
    if not carrier or _argv_has_secrets(val):
        return carrier
    return ("\n" in val or "\r" in val) and any(
        (m := _CFG_KV.match(ln)) and is_sensitive_field(m[1]) for ln in val.splitlines()
    )


def object_contains_secrets(value: Any) -> bool:
    """Return True when a parsed structure contains secret fields or tokens."""
    return _obj_secrets(value)


def _put(out: dict[Any, Any], k: Any, orig: Any, val: Any) -> None:
    if not (isinstance(orig, dict) and orig and not val):
        out[k] = val


def _rn_dict(k: str, v: Any, drop: Any, ao: bool, pr: frozenset[str]) -> Any:
    if k == "api_tokens":
        if not isinstance(v, list):
            return _rn(
                {x: y for x, y in v.items() if str(x).lower() != "input"}, drop, ao, pr
            )
        toks = []
        for e in v:
            if not isinstance(e, str):
                isd = isinstance(e, dict)
                d = (
                    {x: y for x, y in e.items() if str(x).lower() != "input"}
                    if isd
                    else e
                )
                if (rd := _rn(d, drop, ao, pr)) or not isd:
                    toks.append(rd)
        return toks
    if k == "files":
        return {
            fk: _rn(fv, drop)
            for fk, fv in v.items()
            if _norm_key(fk) not in drop and not _bad_file(str(fk), fv)
        }
    if k == "parameters":
        rp: dict[Any, Any] = {}
        for ck, cv in v.items():
            nk = str(ck).replace("-", "_")
            cl = _norm_key(ck)
            bad_k = not ao and (cl in drop or (cl not in pr and is_sensitive_field(nk)))
            bad_v = isinstance(cv, (list, str)) and _argv_has_secrets(cv, True)
            if not bad_k and not bad_v:
                _put(rp, ck, cv, _rn(cv, drop, ao, pr))
        return rp
    rcc = _rn({x: y for x, y in v.items() if str(x).lower() != "env"}, drop, ao, pr)
    for env_k, ev in v.items():
        if str(env_k).lower() != "env":
            continue
        if isinstance(ev, dict):
            re_env = {}
            for ek, evv in ev.items():
                nk = str(ek).replace("-", "_")
                bad = _norm_key(ek) in drop or is_sensitive_field(nk)
                if not (bad or (isinstance(evv, str) and _scan_rhs(evv, urls=True)[1])):
                    _put(re_env, ek, evv, _rn(evv, drop))
            _put(rcc, env_k, ev, re_env)
        elif not (isinstance(ev, (list, str)) and _argv_has_secrets(ev, True)):
            rcc[env_k] = _rn(ev, drop, ao, pr)
    return rcc


def _rn(val: Any, drop: Any, ao: bool = False, pr: frozenset[str] = frozenset()) -> Any:
    if isinstance(val, list):
        return [_rn(x, drop, ao, pr) for x in val]
    if not isinstance(val, dict):
        return "[REDACTED]" if not ao and is_secret_token_value(val) else val
    out: dict[str, Any] = {}
    for k, v in val.items():
        fn = str(k).replace("-", "_")
        fl = _norm_key(k)
        kp = fl in pr
        if fl in drop or (not ao and not kp and is_sensitive_field(fn)):
            continue
        if not kp and fl in _AC and _argv_has_secrets(v, fl in _AU):
            continue
        ex = not ao and not kp
        if ex and fl == "api_tokens" and not isinstance(v, (dict, list)):
            continue
        sp = fl == "parameters" or (not ao and fl == "cache_config")
        tok = ex and fl == "api_tokens" and isinstance(v, (dict, list))
        use_d = tok or (isinstance(v, dict) and (sp or (ex and fl == "files")))
        _put(
            out, k, v, _rn_dict(fl, v, drop, ao, pr) if use_d else _rn(v, drop, ao, pr)
        )
    return out


def redact_sensitive_fields(
    value: Any,
    *,
    drop_fields: Any = frozenset(),
    argument_fields_only: bool = False,
    preserve_keys: Any = frozenset(),
) -> Any:
    """Remove credential fields or inspect only argv carriers in error reports."""
    drop = frozenset(_norm_key(k) for k in drop_fields)
    pr = frozenset(_norm_key(k) for k in preserve_keys)
    return _rn(value, drop, argument_fields_only, pr)


def _map_strs(x: Any, f: Any) -> Any:
    if isinstance(x, str):
        return f(x)
    if isinstance(x, (list, tuple)):
        return [_map_strs(i, f) for i in x]
    if not isinstance(x, dict):
        return x
    return {(f(k) if isinstance(k, str) else k): _map_strs(v, f) for k, v in x.items()}


def scrub_inline_secrets(value: Any, *, preserve_url_locations: bool = True) -> Any:
    """Recursively scrub inline secrets from strings, lists, tuples, and dicts."""
    keep = preserve_url_locations
    return _map_strs(value, lambda s: scrub_log_text(s, preserve_url_locations=keep))


def redact_error_payload(payload: Any) -> Any:
    """Scrub secrets and URL credentials from error payloads."""
    cl = redact_sensitive_fields(payload, preserve_keys=ERROR_SAFE_PROVENANCE_KEYS)
    si, ru = scrub_inline_secrets, redact_url_credentials
    if not isinstance(cl, dict):
        return si(ru(cl))
    return {si(ru(k)): si(ru(v, preserve_locations=k == "data")) for k, v in cl.items()}


def _url_path_has_secret(path: str) -> bool:
    if not path:
        return False
    decoded = path
    for _ in range(2):
        nxt = unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt
    if _SLACK_WEBHOOK_PATH_RE.search(decoded) or _TELEGRAM_BOT_PATH_RE.search(decoded):
        return True
    for raw_seg in decoded.split("/"):
        if not raw_seg:
            continue
        seg = raw_seg.lower()
        if (
            seg.startswith(TOKEN_PREFIXES)
            or seg in {"token", "tokens", "secret", "secrets", "webhooks"}
            or seg.endswith(_BAD_EXT)
        ):
            return True
    return False


def _public_url(m: re.Match[str], keep: bool = False) -> str:
    raw_url, trail = _split_url_trailing_punct(m[0])
    with suppress(ValueError):
        p = urlsplit(raw_url)
        host = p.netloc.rsplit("@", 1)[-1]
        if p.scheme and host:
            if not keep:
                return f"{p.scheme}://{host}{trail}"
            if p.username is not None or p.password is not None:
                return f"[REDACTED_URL]{trail}"
            if _url_path_has_secret(p.path):
                return f"{p.scheme}://{host}{trail}"
            return f"{p.scheme}://{host}{p.path}{trail}"
    return f"[REDACTED_URL]{trail}"


def _redact_url_str(text: str, keep: bool) -> str:
    s = _URL.sub(lambda m: _public_url(m, keep), text)
    s = _URX.sub("[REDACTED_CREDENTIAL]", s)
    return _sub_bare_bt(s)


def redact_url_credentials(value: Any, *, preserve_locations: bool = False) -> Any:
    """Redact URL credentials and inline auth schemes from strings, lists, and dicts."""
    return _map_strs(value, lambda s: _redact_url_str(s, preserve_locations))


def _redact_rhs(
    key: str, raw: str, fn: Any, pre: str | None = None, sep: str = "="
) -> Any:
    oq, inner = _unquote(raw)
    res = None
    skip_prose = (
        (sep.startswith(":") or sep.isspace())
        and not oq
        and inner.rstrip(".,;:!?)]}").lower() in _PR_SET
    )
    if inner not in _RM and not skip_prose:
        if fn(key):
            res = f"{oq}[REDACTED]{oq}" if oq in ('\\"', "\\'") else "[REDACTED]"
        elif (rc := _scan_rhs(raw, fn=fn, red=True))[1]:
            res = rc[0]
    return f"{pre}{key}{sep}{res or raw}" if pre is not None else res


def scrub_log_text(
    text: str,
    *,
    preserve_url_locations: bool = False,
    is_sensitive_key: Any = is_sensitive_field,
) -> str:
    """Scrub auth headers, URL credentials, API keys, and sensitive flags/env vars."""
    fn, lines = is_sensitive_key, []

    def _sub_j(m: re.Match[str]) -> str:
        t = f"{m[1]}{m[2]}{m[1]}{m[3]}{m[1]}[REDACTED]{m[1]}"
        return t if fn(m[2]) else m[0]

    for ln in text.splitlines(keepends=True):
        body = ln.rstrip("\r\n")
        s, out, last, pos = _JKV.sub(_sub_j, body), [], 0, 0
        while (m := _LFG.search(s, pos)) is not None:
            sep = s[m.end(2) : m.end()]
            fk = m[2].lstrip("-")
            pos = m.end()
            if sep.isspace() and fk.replace("-", "_").lower() in _SKIP_WS_FLAGS:
                continue
            e, _ = scan_flag_rhs_span(s, pos)
            if e > pos and (rep := _redact_rhs(fk, s[pos:e], fn, sep=sep)):
                out.extend((s[last:pos], rep))
                last = pos = e
        s = "".join((*out, s[last:])) if last else s
        s = _redact_url_str(s, preserve_url_locations)
        s = _LKV.sub(lambda m: _redact_rhs(m[2], m[4], fn, m[1], m[3]), s)
        cout, clast, cpos = [], 0, 0
        while (mc := _LCV.search(s, cpos)) is not None:
            rep = _redact_rhs(mc[2], mc[4], fn, mc[1], mc[3]) if fn(mc[2]) else mc[0]
            if rep != mc[0]:
                cout.extend((s[clast : mc.start()], rep))
                clast = cpos = mc.end()
            else:
                cpos = mc.end(3) - 1
        s = "".join((*cout, s[clast:])) if clast else s
        s = _sub_inline_secret_tokens(s)
        lines.append(s + ln[len(body) :])
    return "".join(lines)


def scrub_public_text(value: Any) -> Any:
    """Scrub inline secrets and URL credentials while keeping plain URL locations."""
    if not isinstance(value, str):
        return value
    return scrub_log_text(_redact_url_str(value, True), preserve_url_locations=True)


def public_text_or_none(
    value: Any,
    *,
    coerce: bool = True,
    allow_enum: bool = True,
    preserve_url_locations: bool = True,
) -> str | None:
    """Normalize a text value and scrub inline secrets and URL credentials."""
    if (text := string_or_none(value, coerce=coerce, allow_enum=allow_enum)) is None:
        return None
    return scrub_public_text(text) if preserve_url_locations else scrub_log_text(text)
