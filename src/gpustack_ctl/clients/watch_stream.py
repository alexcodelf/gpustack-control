"""Shared collection watch streaming helpers."""

from argparse import ArgumentParser, ArgumentTypeError, Namespace
from time import monotonic

from ..core import control_input, errors, redaction, value_utils

_MAX = MAX_WATCH_EVENTS_LIMIT = 10000
_KS = ("created", "updated", "deleted", "unknown", "heartbeat")
_ALIASES = dict(enumerate(_KS, 1)) | {"added": "created", "modified": "updated"}
_DROP, _NF = object(), ("name", "state")


def _check_bounds(wt, me=None):
    if isinstance(wt, bool) or not isinstance(wt, (int, float)) or not 0 < wt <= 3600.0:
        k, v, m = "watch_timeout", wt, "Invalid --watch-timeout."
    elif me is not None and (type(me) is not int or not 1 <= me <= _MAX):
        k, v, m = "max_events", me, "Invalid --max-events."
    else:
        return float(wt), 1000 if me is None else me
    raise errors.ArgumentError(m, details={"reason": f"invalid_{k}", k: v})


def register_watch_options(parser: ArgumentParser) -> None:
    def _positive_seconds(v: str) -> float:
        try:
            return _check_bounds(float(v))[0]
        except (ValueError, errors.ArgumentError) as e:
            raise ArgumentTypeError("watch timeout must be in (0, 3600] seconds") from e

    parser.add_argument("--watch", action="store_true", help="Stream live events.")
    kw = {"type": _positive_seconds, "default": 60.0, "help": "Watch timeout (s)."}
    parser.add_argument("--watch-timeout", **kw)
    parser.add_argument("--max-events", type=control_input.positive_int, help="Max.")


def validate_watch_arguments(args: Namespace, *, output_mode: str) -> None:
    wt = getattr(args, "watch_timeout", 60.0)
    _check_bounds(60.0 if wt is None else wt, getattr(args, "max_events", None))


def _scrub_changed_fields(raw, scrub_changed=None):
    if not isinstance(raw, dict):
        return None
    fn, out = scrub_changed or redaction.redact_sensitive_fields, {}

    def side(k, v):
        if not isinstance(c := fn({k: v}), dict) or k not in c:
            return _DROP
        if isinstance(v, list) and any(isinstance(e, (dict, list)) for e in v):
            sub = [side(k, e) for e in v]
            return _DROP if any(x is _DROP for x in sub) else sub
        return redaction.scrub_inline_secrets(redaction.redact_url_credentials(c[k]))

    for k, v in raw.items():
        pair = isinstance(v, list | tuple) and len(v) == 2
        res = [side(k, x) for x in v] if pair else side(k, v)
        if not (any(x is _DROP for x in res) if pair else res is _DROP):
            if isinstance(k, str):
                k = redaction.scrub_inline_secrets(redaction.redact_url_credentials(k))
            out[k] = res
    return out


def _err(p: str, code: str, **kw):
    raise errors.APIError(code, code=code, details={"path": p, **kw})


def _emit(d, cfg: tuple, st: list) -> bool:
    evs, res, path, max_ev, scrub_fn, opts = cfg
    if not isinstance(d, dict):
        evs.emit("warning", {"code": "watch_invalid_event", "message": "Bad event."})
        return False
    rows = [("event", d, d.get("id"), None)]
    if "type" in d and "data" in d:
        raw_t = d["type"]
        if isinstance(raw_t, str):
            rt: object = raw_t.strip().lower()
        elif type(raw_t) is int:
            rt = raw_t
        else:
            evs.emit(
                "warning", {"code": "watch_invalid_event", "message": "Bad event."}
            )
            return False
        if (kind := rt if rt in _KS else _ALIASES.get(rt, "unknown")) == "heartbeat":
            return False
        rows = [(kind, d["data"], d.get("id"), d.get("changed_fields"))]
    elif isinstance(d.get("items"), list) and isinstance(d.get("pagination"), dict):
        w = dict(code="watch_non_streaming_snapshot", path=path, message="Snapshot.")
        evs.emit("warning", w)
        rows = [("snapshot", x, None, None) for x in d["items"]]
    fmt, sc = opts.get("pretty_formatter"), opts.get("scrub_changed")
    for kind, raw, eid, raw_chg in rows:
        it = redaction.redact_sensitive_fields(scrub_fn(raw))
        it = redaction.scrub_inline_secrets(redaction.redact_url_credentials(it))
        d0 = it if isinstance(it, dict) else {"value": it}
        eid = d0.get("id") if eid is None else eid
        ev = dict(resource=res, event_type=kind, id=eid, item=it)
        if cf := _scrub_changed_fields(raw_chg, sc):
            ev["changed_fields"] = cf
        if not evs.jsonl:
            p = [res, *([f"id={eid}"] if eid is not None else [])]
            q = [f"{k}={v}" for k in _NF if isinstance(v := d0.get(k), str) and v]
            if m := fmt(kind, d0) if fmt else f"{kind}: {' '.join(p + q)}":
                ev["message"] = m
        evs.emit(kind, ev)
        st[0] += 1
        if st[0] >= max_ev:
            return True
    return False


def _stream(resp, dl: float, cfg: tuple, st: list, ml: int, ms: int, cmap: dict):
    path, rh, hv = cfg[2], getattr(resp, "headers", None), value_utils.header_value
    code = value_utils.int_or_none(getattr(resp, "status_code", None), coerce=True) or 0
    if not 200 <= code < 300:
        d = {"status_code": code, "retry_after": hv(rh, "Retry-After")}
        _err(path, cmap.get(code, "api_error"), **d)
    enc = (hv(rh, "Content-Encoding") or "identity").strip().lower()
    if enc not in {"", "identity"}:
        _err(path, "watch_encoding_unsupported", content_encoding=enc)
    ct = (hv(rh, "Content-Type") or "").split(";", 1)[0].strip().lower()
    jb, buf, total, is_sse = [], bytearray(), 0, ct != "application/json"

    def feed(raw: bytes) -> bool:
        if len(raw) > ml:
            _err(path, "watch_line_too_large", max_line_bytes=ml, line_bytes=len(raw))
        s = raw.rstrip(b"\r").decode("utf-8", errors="replace").strip()
        if not s:
            if is_sse and jb:
                jb.clear()
                return _emit(None, cfg, st)
            return False
        if is_sse and s.startswith((":", "event:", "id:", "retry:")):
            return False
        if is_sse and s.startswith("data:"):
            s = s[5 + s.startswith("data: ") :]
            if s == "[DONE]":
                jb.clear()
                return False
        if not jb and not s.startswith("{"):
            return _emit(None, cfg, st)
        jb.append(s)
        try:
            d = value_utils.strict_json_loads(txt := "\n".join(jb))
        except ValueError as e:
            if getattr(e, "pos", -1) >= len(txt) or "Unterminated" in str(e):
                return False
            d = None
        jb.clear()
        return _emit(d, cfg, st)

    for chunk in resp.iter_bytes():
        if monotonic() >= dl:
            return "watch_timeout"
        if (total := total + len(chunk)) > ms:
            _err(path, "watch_stream_too_large", max_bytes=ms, bytes_read=total)
        buf.extend(chunk)
        while (nl := buf.find(b"\n")) >= 0:
            raw = bytes(buf[:nl])
            del buf[: nl + 1]
            if feed(raw):
                return "max_events"
            if monotonic() >= dl:
                return "watch_timeout"
        if len(buf) > ml:
            _err(path, "watch_line_too_large", max_line_bytes=ml, line_bytes=len(buf))
    if (buf and feed(bytes(buf))) or (jb and _emit(None, cfg, st)):
        return "max_events"
    return "stream_ended"


def watch_collection(client, path: str, **opts) -> dict:
    """Stream bounded watch events for a collection through EventStream."""
    import httpx

    from .gpustack_adapter import HTTP_ERROR_CODE_MAP, adapt_client

    res, scrub_item, events = opts["resource_name"], opts["scrub_item"], opts["events"]
    t_s, max_ev = _check_bounds(opts.get("watch_timeout", 60.0), opts.get("max_events"))
    ml, ms = opts.get("max_line_bytes", 1 << 20), opts.get("max_stream_bytes", 1 << 26)
    path = path if path.startswith("/") else f"/v2/{path.replace('_', '-')}"
    params = dict(opts.get("params") or {}) | {"watch": "true"}
    hc = (adapter := adapt_client(client))._get_httpx_client()
    if not callable(getattr(hc, "stream", None)):
        raise errors.DependencyError(f"Cannot watch {res}.")
    cfg = (events, res, path, max_ev, scrub_item, opts)
    st, s_ev = [0], {"message": f"Watching {res}.", "resource": res}
    events.emit("start", s_ev | {"watch_timeout": t_s, "max_events": max_ev})
    if ignored := params.pop("sort_by", None):
        w = {"code": "watch_sort_by_ignored", "details": {"sort_by": str(ignored)}}
        w["message"] = "--sort-by is not applied to server watch streams."
        events.emit("warning", w)
    dl, ok = monotonic() + t_s, False
    to = httpx.Timeout(None, connect=min(10.0, t_s), read=t_s, write=10.0, pool=10.0)
    hdrs = {"Accept": "text/event-stream", "Accept-Encoding": "identity"}
    req = {"params": params, "headers": hdrs, "timeout": to, "follow_redirects": False}
    try:
        tgt = adapter._request_target("get", path, hc)
        with hc.stream("GET", tgt, **req) as resp:
            ok = True
            reason = _stream(resp, dl, cfg, st, ml, ms, HTTP_ERROR_CODE_MAP)
    except httpx.ReadTimeout:
        if not ok:
            _err(path, "remote_unavailable", exception_type="ReadTimeout")
        reason = "watch_timeout"
    except httpx.TransportError as e:
        op = {"path": path}
        if m := adapter._map_transport_exception(e, operation="http_get", details=op):
            raise m from e
        _err(path, "remote_unavailable", exception_type=type(e).__name__)
    events.emit("end", {"reason": reason, "event_count": st[0], "exit_code": 0})
    return {"resource": res, "event_count": st[0], "reason": reason}
