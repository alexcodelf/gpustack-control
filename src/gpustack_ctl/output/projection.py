"""Project response envelopes and narrow public deployment outputs."""

import hashlib
import json
import operator
import re
from contextlib import suppress
from functools import partial

from ..core import redaction as C
from ..core.errors import ValidationError

_DS = "reviewed_spec default_spec model_specs default_changes changes configuration configuration_before configuration_after model_create_payload model_before model_after update_payload env backend_parameters injected_backend_parameters run_command compatibility_messages scheduling_messages error_message"
_M1 = "Object-literal construction '{...}' is not supported by --jq; use dotted paths or filters such as '.data.field', '.data.items[].name', or '.data | keys'."
_M2 = "Projection supports '.', dotted paths, '[index]', '[]' fan-out, '?' optional steps, '|', '//', length, keys, keys_unsorted, values, type, first, last, empty, map(...), and select(...)."
_DFLDS = frozenset(_DS.split())
MAX_PATH_LENGTH, _FANOUT, _EMPTY = 500, "[]", object()
_TOK = re.compile(r"(?:\.([A-Za-z_][A-Za-z0-9_]*)|\[([0-9]*)\])(\??)")
_INT = re.compile(r"^[+-]?[0-9]+$")
_FLT = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_SQ, _CALL = re.compile(r"'(?:\\.|[^'\\])*'", re.DOTALL), re.compile(r"^([a-z]+)\(")
_OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
_CMPS = ("==", "!=", "<=", ">=", "<", ">")
_STRF = {"contains", "startswith", "endswith", "has"}
_BLT = {"length", "keys", "keys_unsorted", "values", "type", "first", "last", "empty"}
_LITS = {"true": True, "false": False, "null": None}
_TS = "bool:boolean int:number float:number str:string list:array dict:object NoneType:null"
_TMAP = dict(p.split(":") for p in _TS.split())
_pub_s = partial(C.scrub_log_text, preserve_url_locations=True)
_sc_s = partial(C.scrub_inline_secrets, preserve_url_locations=True)


class _F(tuple):
    pass


def _summarize_run_command(rc: str) -> dict[str, object]:
    return {
        "present": True,
        "length": len(rc),
        "sha256": hashlib.sha256(rc.encode("utf-8")).hexdigest(),
    }


def _attach_projected_config_hash(orig: dict, out: dict) -> None:
    cfg, pcfg = orig.get("configuration"), out.get("configuration")
    if (
        isinstance(orig.get("hash"), str)
        and isinstance(cfg, dict)
        and isinstance(cfg.get("run_command"), str)
        and cfg["run_command"]
        and isinstance(pcfg, dict)
    ):
        raw = json.dumps(pcfg, sort_keys=True, separators=(",", ":"), allow_nan=False)
        out["projected_configuration_hash"] = hashlib.sha256(
            raw.encode("utf-8")
        ).hexdigest()


_USER_KV_FIELDS = frozenset(
    {
        "env",
        "default_env",
        "meta",
        "worker_selector",
        "gpu_selector",
        "gpu_type_selector",
    }
)


def _project_run_commands(v):
    if isinstance(v, list):
        return [_project_run_commands(i) for i in v]
    if not isinstance(v, dict):
        return v
    out = {}
    for k, x in v.items():
        if k == "run_command" and isinstance(x, str) and x:
            out[k] = _summarize_run_command(x)
        elif k in _USER_KV_FIELDS:
            out[k] = x
        else:
            out[k] = _project_run_commands(x)
    _attach_projected_config_hash(v, out)
    return out


def _public_output(v, *, project_rc: bool = True):
    if isinstance(v, list):
        return [_public_output(i, project_rc=project_rc) for i in v]
    if not isinstance(v, dict):
        return _pub_s(v) if isinstance(v, str) else v
    out = {}
    for k, x in v.items():
        k2 = _pub_s(k) if isinstance(k, str) else k
        if project_rc and k == "run_command" and isinstance(x, str) and x:
            out[k2] = _summarize_run_command(x)
        elif k in _DFLDS:
            val = (
                _project_run_commands(x)
                if project_rc and k not in _USER_KV_FIELDS
                else x
            )
            out[k2] = _sc_s(C.redact_url_credentials(val, preserve_locations=True))
        elif k in _USER_KV_FIELDS:
            out[k2] = _public_output(x, project_rc=False)
        else:
            out[k2] = _public_output(x, project_rc=project_rc)
    if project_rc:
        _attach_projected_config_hash(v, out)
    return out


def public_deployment_output(v):
    """Narrow deployment configuration while keeping connection identities intact."""
    return _public_output(v, project_rc=True)


def project_deployment_response(envelope: dict) -> dict:
    """Redact and mark projected configuration fields on deployment envelopes."""
    keep, rd = C.ERROR_SAFE_PROVENANCE_KEYS, C.redact_sensitive_fields
    red = {
        k: v if k == "meta" else rd(v, preserve_keys=keep) for k, v in envelope.items()
    }
    if (pub := public_deployment_output(red)) != envelope:
        m = pub.get("meta")
        b = m if isinstance(m, dict) else {}
        pub["meta"] = {**b, "configuration_values_projected": True}
    return pub


def _unwrap(v):
    if isinstance(v, _F):
        return [_unwrap(i) for i in v if i is not _EMPTY]
    return None if v is _EMPTY else v


def _apply(v, fn):
    if not isinstance(v, _F):
        return fn(v)
    out = []
    for it in v:
        if it is not _EMPTY:
            r = fn(it)
            out.extend(r) if isinstance(r, _F) else out.append(r)
    return _F(out)


def _ok(v) -> bool:
    return v is not _EMPTY and v is not None and v is not False


def _bad(p: str, why: str = "", code: str = "unsupported_path", **kw):
    if code != "unsupported_path":
        m = why or "The projection path does not exist in this response."
        return ValidationError(m, details={"reason": code, **kw})
    st_hint = p
    if (parts := _scan(p, "|")) and len(parts) > 1:
        st_hint = next((x for x in parts if x.lstrip().startswith("{")), p)
    msg = _M1 if st_hint.lstrip().startswith("{") else _M2
    m = f"{msg} ({why})" if why else msg
    return ValidationError(m, details={"reason": code, "path": p})


def _inv(msg: str, flt: str) -> ValidationError:
    return ValidationError(msg, details={"reason": "invalid_jq_operand", "filter": flt})


def _parse_steps(path: str):
    if not path.startswith("."):
        return None
    if path == ".":
        return []
    steps, pos = [], 1 if path.startswith(".[") else 0
    while pos < len(path):
        if (m := _TOK.match(path, pos)) is None:
            return None
        f, idx = m.group(1), m.group(2)
        seg = f if f is not None else (_FANOUT if idx == "" else int(idx))
        steps.append((seg, bool(m.group(3))))
        pos = m.end()
        if pos < len(path) and path[pos] not in (".", "["):
            return None
    return steps


def parse_path(path: str):
    """Turn `.a.b[0][].c` into segments, or None for unsupported syntax."""
    steps = _parse_steps(path)
    ok = steps and isinstance(steps[0][0], str) and steps[0][0] != _FANOUT
    return [s for s, _ in steps] if ok and not any(o for _, o in steps) else None


def _miss(code: str, pf: str, **kw) -> ValidationError:
    return _bad("", "", code, path_fragment=pf, **kw)


def _resolve_steps(cur, steps, walked: str = "", stream: bool = False):
    for idx, (seg, opt) in enumerate(steps):
        if seg == _FANOUT:
            if not isinstance(cur, list):
                if opt:
                    return _F() if stream else []
                raise _miss("not_a_list", f"{walked}[]")
            sub = steps[idx + 1 :]
            raw = [
                _resolve_steps(e, sub, f"{walked}[{i}]", stream=stream)
                for i, e in enumerate(cur)
            ]
            if not stream:
                return raw
            flat = []
            for item in raw:
                flat.extend(item) if isinstance(item, _F) else flat.append(item)
            return _F(flat)
        is_i = isinstance(seg, int)
        walked += f"[{seg}]" if is_i else (f".{seg}" if walked else seg)
        ok_i = is_i and isinstance(cur, list) and seg < len(cur)
        ok_d = not is_i and isinstance(cur, dict) and seg in cur
        if ok_i or ok_d:
            cur = cur[seg]
        elif opt:
            return None
        elif is_i:
            ex = {"length": len(cur)} if isinstance(cur, list) else {}
            raise _miss("index_out_of_range" if ex else "not_a_list", walked, **ex)
        elif not isinstance(cur, dict):
            raise _miss("not_an_object", walked)
        else:
            ks = sorted(str(k) for k in cur)
            tr = {"available_keys_truncated": True} if len(cur) > 20 else {}
            raise _miss("missing_field", walked, available_keys=ks[:20], **tr)
    return cur


def resolve_path(payload, segments):
    """Resolve parsed segments against a payload, raising on missing steps."""
    return _resolve_steps(payload, [(s, False) for s in segments])


def _scan(text: str, tok: str | None = None, *, kw: bool = False, fp: int = -1):
    d, q, esc, parts, st, skip = 0, None, False, [], 0, -1
    tl, el = len(tok or ""), len(text)
    for i in range(max(0, fp), el):
        ch = text[i]
        if q:
            esc = not esc and ch == "\\" and q == '"'
            q = None if not esc and ch == q else q
            continue
        if ch in ('"', "'"):
            q = ch
            continue
        d = max(0, d + (ch in "([{") - (ch in ")]}"))
        if fp >= 0:
            if ch == ")" and d == 0:
                return i
            continue
        if tok and i >= skip and d == 0 and text.startswith(tok, i):
            l_ok = i > 0 and (text[i - 1].isspace() or text[i - 1] in ")]\"'")
            r_ok = i + tl < el and (text[i + tl].isspace() or text[i + tl] in "([\"'.")
            if kw and not (l_ok and r_ok):
                continue
            parts.append(text[st:i].strip())
            skip = st = i + tl
    return -1 if fp >= 0 else [*parts, text[st:].strip()]


def _builtin(nm: str, val):
    if isinstance(val, _F):
        if nm in {"first", "last"}:
            its = [i for i in val if i is not _EMPTY]
            return _EMPTY if not its else its[0 if nm == "first" else -1]
        return _apply(val, lambda x: _builtin(nm, x))
    if nm == "empty":
        return _EMPTY
    if nm == "type":
        return _TMAP.get(k := type(val).__name__, k)
    if nm == "length":
        if val is None or isinstance(val, (str, list, dict)):
            return 0 if val is None else len(val)
        raise _inv("Cannot compute length of a scalar value.", nm)
    if nm in {"keys", "keys_unsorted", "values"}:
        if isinstance(val, dict):
            if nm == "keys":
                return sorted(str(k) for k in val)
            return list(val.values() if nm == "values" else val)
        if isinstance(val, list):
            return list(val) if nm == "values" else list(range(len(val)))
        raise _inv(f"{nm} requires an object or array.", nm)
    if not isinstance(val, list):
        raise _inv(f"{nm} requires an array.", nm)
    if not val:
        raise _bad("", "", "index_out_of_range", path_fragment=nm, length=0)
    return val[0 if nm == "first" else -1]


def _alt(fns: list, it):
    last = None
    for idx, n in enumerate(fns):
        if not isinstance(last := _eval(n, it), _F):
            if _ok(last):
                return last
            continue
        ne, rest = [e for e in last if e is not _EMPTY], fns[idx + 1 :]
        if not rest or not ne:
            if not rest:
                return _F(ne)
            continue
        out = []
        for el in ne:
            if _ok(el):
                out.append(el)
            else:
                sub = _alt(rest, it)
                xs = sub if isinstance(sub, _F) else (sub,)
                out.extend(x for x in xs if x is not _EMPTY)
        return _F(out)
    return last


def _eval(node, v):
    op, arg = node
    if op == "lit":
        return arg
    if op == "path":
        return _apply(v, lambda x: _resolve_steps(x, arg, stream=True)) if arg else v
    if op == "|":
        for sub in arg:
            if v is _EMPTY:
                return _EMPTY
            v = _eval(sub, v)
        return v
    if op == "//":
        return _apply(v, lambda it: _alt(arg, it))
    if op in {"or", "and"}:
        return (any if op == "or" else all)(_ok(_eval(s, v)) for s in arg)
    if op == "not":
        return not _ok(v if arg is None else _eval(arg, v))
    if op in _CMPS:
        a, b = _unwrap(_eval(arg[0], v)), _unwrap(_eval(arg[1], v))
        same = type(a) is type(b) or {type(a), type(b)} <= {int, float}
        if op in {"==", "!="}:
            return (a == b) == (op == "==") if same else (op == "!=")
        if not same or None in (a, b) or bool in (type(a), type(b)):
            return False
        return _OPS[op](a, b)
    if op == "select":
        return _apply(v, lambda x: x if _ok(_eval(arg, x)) else _EMPTY)
    if op == "map":
        tgt = list(v) if isinstance(v, _F) else v
        if not isinstance(tgt, list):
            raise _miss("not_a_list", "map")
        return [_unwrap(r) for i in tgt if (r := _eval(arg, i)) is not _EMPTY]
    if op in _STRF:
        tgt, a = _unwrap(v), _unwrap(_eval(arg, v))
        if op == "has":
            if isinstance(tgt, dict):
                return isinstance(a, str) and a in tgt
            return isinstance(tgt, list) and type(a) is int and 0 <= a < len(tgt)
        if not isinstance(a, str):
            return False
        if op == "contains":
            return isinstance(tgt, (str, list)) and a in tgt
        return isinstance(tgt, str) and getattr(tgt, op)(a)
    return _builtin(arg, v)


def _parse(raw: str, orig: str, pred: bool = False):
    t = raw.strip()
    while t.startswith("(") and t.endswith(")") and _scan(t, fp=0) == len(t) - 1:
        t = t[1:-1].strip()
    if not t:
        raise _bad(orig, "empty predicate" if pred else "empty stage")
    if pred:
        for kw in ("or", "and"):
            if len(ps := _scan(t, kw, kw=True)) > 1:
                return kw, [_parse(p, orig, True) for p in ps]
        if t == "not":
            return "not", None
        na = t[3:] if len(t) > 3 and t.startswith("not") and t[3].isspace() else None
        if na is None and t.startswith("not(") and _scan(t, fp=3) == len(t) - 1:
            na = t[4:-1]
        if na is not None:
            return "not", _parse(na, orig, True)
        for op in _CMPS:
            if len(ps := _scan(t, op)) == 2:
                return op, (_parse(ps[0], orig), _parse(ps[1], orig))
            if len(ps) > 2:
                raise _bad(orig, f"chained '{op}'")
    sp = (("|", "empty pipeline stage"), ("//", "empty operand around '//'"))
    for sep, msg in sp:
        if len(ps := _scan(t, sep)) > 1:
            if any(not s for s in ps):
                raise _bad(orig, msg)
            return sep, [_parse(s, orig) for s in ps]
    if t in _LITS:
        return "lit", _LITS[t]
    if len(t) >= 2 and t[0] == '"' == t[-1]:
        with suppress(ValueError):
            return "lit", json.loads(t)
    for rx, fn in ((_SQ, lambda s: s[1:-1]), (_INT, int), (_FLT, float)):
        if rx.fullmatch(t):
            return "lit", fn(t)
    if (m := _CALL.match(t)) and _scan(t, fp=len(nm := m.group(1))) == len(t) - 1:
        arg = t[len(nm) + 1 : -1].strip()
        if nm in {"select", "map", *_STRF}:
            return nm, _parse(arg, orig, nm == "select")
    if t in _BLT:
        return "blt", t
    if t.startswith(".") and (st := _parse_steps(t)) is not None:
        return "path", st
    raise _bad(orig)


def project_response(payload: dict, *, path: str):
    """Return the projected value for path, or None when the response failed."""
    if len(path) > MAX_PATH_LENGTH:
        det = {"length": len(path), "max": MAX_PATH_LENGTH}
        raise ValidationError("Projection path is too long.", details=det)
    if not path.strip():
        raise _bad(path, "empty pipeline stage")
    node = _parse(path, path)
    return None if not payload.get("ok") else _unwrap(_eval(node, payload))


def render_value_only(payload, *, pretty: bool = False, compact: bool = False) -> str:
    """Render a projected value as plain text for scalars or JSON for structures."""
    if payload is _EMPTY or payload is None:
        return ""
    if isinstance(payload, (int, float, str)) and not isinstance(payload, bool):
        return str(payload)
    kw = {"indent": 2} if pretty else ({"separators": (",", ":")} if compact else {})
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, **kw)
