"""Pure-Python YAML 1.2 subset and strict JSON structured input parser."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from . import errors as _er
from . import file_input as _fi
from . import value_utils as _vu

MAX_YAML_NESTING_DEPTH = _LIM = 256
_DQ = dict(zip('0abtnvfre "/\\', '\0\a\b\t\n\v\f\r\x1b "/\\', strict=True))
_SQ = ("-", "- ")
_ERR_DEF = "Unable to read the structured input file."
_INV = "structured_input_invalid"
_FTOK = re.compile(
    r'[ \t\r]+|\n|(?<!\S)#[^\n]*|"(?:[^"\\]|\\[\s\S])*"'
    r"|(?<![^\s,\[{:])\'(?:[^\']|\'\')*\'|[{}\[\],]|:(?=[\s,{}\[\]]|$)"
    r'|(?:[^\s,{}\[\]#"\':]|:(?![\s,{}\[\]]|$)|(?<=[^\s,\[{:])[\'"]|(?<=\S)#)+|#'
)


class YAMLParseError(ValueError):
    """Raised when YAML input violates supported syntax or safety rules."""


def _need(ok: Any, lno: int, msg: str) -> None:
    if not ok:
        raise YAMLParseError(f"Line {lno}: {msg}")


def _chk(s: str, lno: int) -> None:
    if (st := s.lstrip())[:1] in "!&*":
        k = "tags" if st[0] == "!" else ("anchors" if st[0] == "&" else "aliases")
        _need(False, lno, f"YAML {k} are not supported.")


def _scan(s: str, col: bool = False, q: str = "", br: int = 0) -> Any:
    i, n = -1, len(s)
    while (i := i + 1) < n:
        c = s[i]
        if (q == '"' and c == "\\") or (q == "'" and s[i : i + 2] == "''"):
            i += 1
        elif q or (c in "\"'" and (i == 0 or s[i - 1] in " \t,[:{")):
            q = ("" if c == q else q) if q else c
        elif c == "#" and (i == 0 or s[i - 1] in " \t"):
            return s[:i].rstrip(), None, q, br
        elif col and c == ":" and not br and (i + 1 == n or s[i + 1] in " \t"):
            return s, i, q, br
        else:
            br += (c in "{[") - (br > 0 and c in "}]")
    return (s if col else s.rstrip()), None, q, br


def _plain(text: str, lno: int) -> Any:
    if (s := text.strip()) in ("", "~", "null", "Null", "NULL"):
        return None
    if s in ("true", "True", "TRUE", "false", "False", "FALSE"):
        return s[0] in "tT"
    if re.fullmatch(r"[+-]?\.(?:nan|inf)", s, re.I):
        _need(False, lno, f"non-finite numbers ({s}) are not allowed in YAML.")
    if re.fullmatch(r"[+-]?(?:0|[1-9]\d*)|0x[0-9a-fA-F]+|0o[0-7]+", s, re.A):
        return int(s, 16 if s[:2] == "0x" else (8 if s[:2] == "0o" else 10))
    flt = r"[+-]?(?:(?:0|[1-9]\d*)\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?"
    if re.fullmatch(flt, s, re.A):
        _need(math.isfinite(v := float(s)), lno, f"invalid or non-finite float {s!r}.")
        return v
    return s


def _qval(tok: str, lno: int) -> str:
    if tok[0] == "'":
        return tok[1:-1].replace("''", "'")

    def _rep(m: re.Match[str]) -> str:
        _need(e := m[1], lno, "trailing backslash in double-quoted string.")
        if e[0] == "\n" or e in _DQ:
            return _DQ.get(e, "")
        cp = int(e[1:], 16) if e[0] in "xuU" and len(e) > 1 else -1
        ok = 0 <= cp <= 0x10FFFF and not 0xD800 <= cp <= 0xDFFF
        _need(ok, lno, f"invalid escape '\\{e}' in YAML.")
        return chr(cp)

    p = r"\\(\n[ \t]*|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|.|$)"
    return re.sub(p, _rep, tok[1:-1], flags=re.S)


def _flow_parse(text: str, start_lno: int, depth: int) -> Any:
    toks, lno = [], start_lno
    for m in _FTOK.finditer(text):
        if (t := m[0]) != "\n" and t[0] not in " \t\r#":
            toks.append((t, lno))
        lno += t.count("\n")
    idx, nt = 0, len(toks)

    def _val(stop: str = "", d: int = depth) -> Any:
        nonlocal idx
        _need(idx < nt, lno, "unexpected end of YAML flow expression.")
        t, tl = toks[idx]
        _chk(t, tl)
        if t[0] in "\"'":
            idx += 1
            return _qval(t, tl)
        if t not in "{[":
            ps = []
            while idx < nt and toks[idx][1] == tl and toks[idx][0] not in stop:
                ps.append(toks[idx][0])
                idx += 1
            return _plain(" ".join(ps), tl)
        _need(d < _LIM, tl, f"YAML nesting depth exceeds {_LIM}.")
        m, cl, idx, d1 = t == "{", ("}" if t == "{" else "]"), idx + 1, d + 1
        out: Any = {} if m else []
        while idx < nt and toks[idx][0] != cl:
            if m:
                k, kl = _val(":,}", d1), toks[min(idx, nt - 1)][1]
                ok = type(k) not in (dict, list) and k != "<<"
                if not ok or idx >= nt or toks[idx][0] != ":":
                    _need(0, kl, "invalid or missing ':' in flow mapping key.")
                kl, idx = toks[idx][1], idx + 1
                v = None if idx < nt and toks[idx][0] in ",}" else _val(",}", d1)
                _need(k not in out, kl, f"duplicate YAML mapping key {k!r}.")
                out[k] = v
            else:
                out.append(_val(",]}:", d1))
            if idx < nt and toks[idx][0] != cl:
                _need(toks[idx][0] == ",", toks[idx][1], f"expected ',' or '{cl}'.")
                idx += 1
        _need(idx < nt, tl, f"unclosed '{t}' in YAML flow.")
        idx += 1
        return out

    res = _val()
    if idx < nt:
        _need(0, toks[idx][1], f"unexpected trailing content {toks[idx][0]!r}.")
    return res


def parse_yaml_text(text: str) -> Any:
    """Parse one bounded YAML document into Python objects without PyYAML."""
    norm = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    ends_nl, docs, cur, ended = norm.endswith("\n"), [], [], False
    for idx, ln in enumerate(norm.removesuffix("\n").split("\n"), 1):
        if ln.startswith("%"):
            has_c = any(_scan(x)[0].strip() for _, x in cur)
            if not ln.startswith("%YAML ") or docs or has_c:
                _need(0, idx, f"unexpected or unsupported YAML directive {ln!r}.")
        elif ln[:3] in ("---", "...") and (len(ln) == 3 or ln[3] == " "):
            docs, cur, ended = ([*docs, cur] if cur else docs), [], ln[0] == "."
            if not ended and (inl := ln[3:].strip()):
                cur.append((idx, inl))
        elif ended and _scan(ln)[0].strip():
            _need(0, idx, "unexpected content after YAML document end marker '...'.")
        else:
            cur.append((idx, ln))
    ne = [d for d in (*docs, cur) if any(_scan(r)[0].strip() for _, r in d)]
    if len(ne) > 1:
        raise YAMLParseError("Multi-document YAML streams are not supported.")
    lines = ne[0] if ne else []
    ends_nl, idx, total = ends_nl or ended, 0, len(lines)

    def _peek() -> Any:
        for p in range(idx, total):
            lno, raw = lines[p]
            if "\t" in raw[: len(raw) - len(raw.lstrip(" \t"))]:
                _need(0, lno, "tabs are not allowed in YAML indentation.")
            if (cl := _scan(raw)[0]).strip():
                return p, len(cl) - len(cl.lstrip(" ")), cl
        return None

    def _block(style: str, mods: str, p_ind: int) -> str:
        nonlocal idx
        bind, col = p_ind + int(ds) if (ds := mods.strip("+-")) else None, []
        while idx < total:
            lno, raw = lines[idx]
            ind = len(raw) - len(raw.lstrip(" "))
            req = p_ind + 1 if bind is None else bind
            if raw[ind : ind + 1] == "\t" and ind < req:
                _need(0, lno, "tabs are not allowed in YAML indentation.")
            if (s := raw.strip(" ")) and ind < req:
                break
            bind = ind if s and bind is None else bind
            col.append(raw[bind:] if s or (bind is not None and ind > bind) else "")
            idx += 1
        has_nl, tr = idx < total or ends_nl, 0
        while col and not col[-1]:
            tr, _ = tr + 1, col.pop()
        res = "\n".join(col)
        if style == ">":
            res, prev_i, bl = "", False, 0
            for ln in col:
                if not ln:
                    bl += 1
                else:
                    ii = ln[0] in " \t"
                    sep = "\n" * bl if bl else ("\n" if ii or prev_i else " ")
                    res, bl, prev_i = (f"{res}{sep}{ln}" if res else ln), 0, ii
        kept = tr if has_nl else max(0, tr - 1)
        if "+" in mods:
            return res + "\n" * (bool(col and (has_nl or tr)) + kept)
        tail = "" if "-" in mods or not (has_nl or tr) else "\n"
        return res + tail if col else ""

    def _scalar(text: str, lno: int, p_ind: int, d: int) -> Any:
        nonlocal idx
        _chk(s := text.strip(), lno)
        if hdr := re.fullmatch(r"([|>])([+-]?[1-9]?|[1-9]?[+-]?)", s):
            return _block(hdr[1], hdr[2], p_ind)
        if s[0] not in "{[\"'":
            return _plain(s, lno)
        buf, (_, _, q, br) = [s], _scan(s)
        while (br or q) and idx < total:
            _, _, q, br = _scan(ln := lines[idx][1], False, q, br)
            buf.append(ln)
            idx += 1
        _need(not q, lno, "unterminated quoted string.")
        return _flow_parse("\n".join(buf), lno, d)

    def _node(d: int) -> Any:
        nonlocal idx
        if (sig := _peek()) is None:
            return None
        pos, base, cl = sig
        c, lno = cl[base:], lines[pos][0]
        seq = c[:2] in _SQ
        if not seq and _scan(c, True)[1] is None:
            idx = pos + 1
            return _scalar(c, lno, base, d)
        out: Any = [] if seq else {}
        while (sig := _peek()) is not None and sig[1] >= base:
            pos, ind, cl = sig
            lno, c = lines[pos][0], cl[ind:]
            _need(ind <= base, lno, "unexpected indentation inside YAML container.")
            if (c[:2] in _SQ) != seq:
                break
            _need(d < _LIM, lno, f"YAML nesting depth exceeds {_LIM}.")
            idx, nd = pos + 1, d + 1
            if seq:
                if not (rest := c[1:].lstrip(" ")):
                    out.append(_node(nd) if (nx := _peek()) and nx[1] > base else None)
                elif rest[:2] in _SQ or _scan(rest, True)[1] is not None:
                    sp = base + len(c) - len(rest)
                    lines[pos], idx = (lno, " " * sp + rest), pos
                    out.append(_node(nd))
                else:
                    out.append(_scalar(rest, lno, base, nd))
                continue
            rk = "" if (col := _scan(c, True)[1]) is None else c[:col].strip()
            _need(rk, lno, "expected 'key:' in YAML mapping entry.")
            _chk(rk, lno)
            _need(rk[0] not in "{[" and rk != "<<", lno, "unsupported mapping key.")
            q = len(rk) >= 2 and rk[0] == rk[-1] and rk[0] in "\"'"
            k = _qval(rk, lno) if q else _plain(rk, lno)
            rest, v = c[col + 1 :].lstrip(), None
            if rest:
                v = _scalar(rest, lno, base, nd)
            elif (nx := _peek()) and nx[1] > base - (nx[2][base : base + 2] in _SQ):
                v = _node(nd)
            _need(k not in out, lno, f"duplicate YAML mapping key {k!r}.")
            out[k] = v
        return out

    if sig := _peek():
        _need(sig[1] == 0, lines[sig[0]][0], "unexpected top-level indentation.")
    try:
        v = _node(0)
    except RecursionError:
        raise YAMLParseError(f"YAML nesting depth exceeds {_LIM}.") from None
    if tail := _peek():
        _need(0, lines[tail[0]][0], "unexpected trailing content in YAML document.")
    return v


def _ve(msg: str, rsn: str) -> _er.ValidationError:
    return _er.ValidationError(msg, details={"reason": rsn})


def parse_structured_bytes(raw: bytes, *, source_name: Any = None, **kw: Any) -> Any:
    """Decode UTF-8 bytes as strict JSON or YAML and check container type."""
    err, inv = kw.get("error_message", _ERR_DEF), kw.get("invalid_reason", _INV)
    try:
        text = raw.decode("utf-8")
        low = (source_name or "").strip().lower()
        is_y, is_j = low.endswith((".yaml", ".yml")), low.endswith(".json")
        if is_y or (not is_j and text.lstrip()[:1] not in "{["):
            parsed = parse_yaml_text(text)
        else:
            try:
                parsed = _vu.strict_json_loads(text)
            except ValueError as exc:
                s = str(exc)
                if is_j or "duplicate JSON key" in s or "non-finite JSON number" in s:
                    raise _ve(err, inv) from None
                parsed = parse_yaml_text(text)
    except (UnicodeError, RecursionError):
        raise _ve(err, inv) from None
    except YAMLParseError as exc:
        raise _ve(f"{err} ({exc})", kw.get("yaml_reason", "yaml_parse_error")) from None
    if kw.get("expect_object", True) and not isinstance(parsed, dict):
        d = "Structured input must be a JSON or YAML mapping object."
        raise _ve(kw.get("type_error_message") or d, inv)
    return parsed


def load_structured_file_or_stdin(path: str, **kw: Any) -> Any:
    """Read one bounded JSON or YAML object from a file or piped stdin ('-')."""
    msg, rsn = kw.get("error_message", _ERR_DEF), kw.get("invalid_reason", _INV)
    allow, req_p = kw.get("allow_stdin", True), kw.get("require_private", True)
    src = None if path == "-" else path
    try:
        if src is None and not allow:
            m = "Standard input '-' is not supported for this input; use a saved file path."
            raise _ve(m, rsn)
        try:
            rd = _fi.read_record_or_stdin_bytes_with_privacy
            mb = kw.get("max_bytes", _fi.MAX_RECORD_BYTES)
            raw, priv = rd(path, allow_stdin=allow, require_private=req_p, max_bytes=mb)
        except (OSError, ValueError) as exc:
            det = {"reason": rsn, "cause": type(exc).__name__}
            if src is not None:
                det["path"] = str(Path(path).expanduser())
            raise _er.ValidationError(msg, details=det) from None
        parsed = parse_structured_bytes(raw, source_name=src, **kw)
        if kw.get("require_private_if_secrets", True) and not req_p and src:
            _fi.enforce_private_if_secret_bearing(parsed, Path(path).expanduser(), priv)
        return parsed
    except _er.ValidationError as exc:
        if kw.get("include_request_outcome", False):
            exc.details.setdefault("request_outcome", "not_sent")
        raise
