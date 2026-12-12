"""Bounded async inference execution, response parsing, and cleanup."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from time import monotonic, perf_counter
from typing import Any, TypeVar

import httpx

from ..clients.gpustack_adapter import HTTP_ERROR_CODE_MAP, adapt_client
from ..core import errors
from ..core.read_deadline import ReadDeadlineExpired, bounded_read
from ..core.redaction import is_sensitive_field, scrub_public_text
from ..core.value_utils import get_field, int_or_none

T = TypeVar("T")
D, B = dict[str, Any], bool
MAX_RESPONSE_BYTES, MAX_LINE_BYTES = 2_000_000, 262_144
_VRS = "invalid_json invalid_response_object missing_choices missing_text invalid_text_type empty_text missing_finish_reason invalid_finish_reason invalid_stream_event incomplete_stream invalid_completion_usage invalid_embedding_response invalid_rerank_response invalid_decision_response"
_VAL_REASONS = frozenset(_VRS.split())
_FR = "stop length tool_calls function_call content_filter"
_SI = "incomplete_stream invalid_json invalid_stream_event"
_EB = "request_sent request_rejected response_complete remote_consumption_unknown"
_FIN_REASONS = frozenset(_FR.split())
_STREAM_INCOMP = frozenset(_SI.split())
_EX_BOOLS = frozenset(_EB.split())
_CF, _RU = "inference_cleanup_failed", "remote_consumption_unknown"
_ERR_STOP = {"remote_access_denied": "authentication_failed", _CF: "cleanup_failed"}
_H_SEND = {"stream": True, "auth": None, "follow_redirects": False}
_EX0 = dict.fromkeys(_EX_BOOLS, False) | {"http_status": None}
_EX0 |= {"response_cleanup": "not_required", "client_cleanup": "pending"}
_S0 = {"sent": False, "success": False, "latency_seconds": None}
_S0 |= {"result": None, "error": None}


def err_req_info(det: D) -> tuple[int, bool]:
    rc = det.get("request_count")
    cnt = rc if type(rc) is int and rc >= 0 else 0
    return cnt, det.get("remote_consumption_unknown", rc != 0)


def _api(msg: str, code: str = "api_error", **d: Any) -> errors.APIError:
    return errors.APIError(msg, code=code, details=d)


def _uerr(msg: str, rsn: str, **d: Any) -> errors.UserActionRequiredError:
    return errors.UserActionRequiredError(msg, details={"reason": rsn, **d})


def _perr(msg: str, st: int, rsn: str, **d: Any) -> errors.APIError:
    return _api(msg, status_code=st, validation_reason=rsn, **d)


def _limit_err(mb, mlb, lk, st=None):
    d = {"max_bytes": mb, "max_line_bytes": mlb, "limit_kind": lk}
    if st is not None:
        d["status_code"] = st
    sfx = "." if st is None else ""
    m = f"Inference response exceeded the client response limit{sfx}"
    return _api(m, "inference_response_too_large", **d)


def _bv(bad: B, msg: str, **det: Any) -> None:
    if bad:
        raise errors.ValidationError(msg, details=det or None)


def _fin(v: Any) -> B:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _bad_str(v: Any) -> B:
    return not isinstance(v, str) or not v.strip()


def _bad_int(v: Any, lo: int = 1, hi: int | None = None) -> B:
    return type(v) is not int or v < lo or (hi is not None and v > hi)


def _bad_timeout(
    v: Any, lo: float = 0.0, *, strict_lo: B = True, hi: float = 86400.0
) -> B:
    if type(v) not in (int, float) or not math.isfinite(v) or v > hi:
        return True
    return v <= lo if strict_lo else v < lo


def _head_dict(v: Any) -> D | None:
    return v[0] if isinstance(v, list) and v and isinstance(v[0], dict) else None


_MAX_SAFE_TOKENS = 10**15


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _strict_json_loads(raw: str | bytes) -> Any:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw.removeprefix("\ufeff"), parse_constant=_reject_json_constant)


def _is_usage_scalar(v: Any) -> B:
    return v is None or type(v) is int or (type(v) is float and math.isfinite(v))


def _sanitize_usage(u: Any) -> D | None:
    """Keep only scalar usage fields and 1-level scalar subdicts (max depth 2)."""
    if not isinstance(u, Mapping):
        return None
    out: D = {}
    for k, v in u.items():
        if not isinstance(k, str) or is_sensitive_field(k):
            continue
        if _is_usage_scalar(v):
            out[k] = v
        elif isinstance(v, Mapping):
            sub = {
                sk: sv
                for sk, sv in v.items()
                if isinstance(sk, str)
                and not is_sensitive_field(sk)
                and _is_usage_scalar(sv)
            }
            if sub:
                out[k] = sub
    return out


def response_limits(max_response_bytes: int | None) -> tuple[int, int]:
    """Return validated (max_response_bytes, max_line_bytes) limits."""
    if max_response_bytes is None:
        return MAX_RESPONSE_BYTES, MAX_LINE_BYTES
    bad = type(max_response_bytes) is not int or max_response_bytes <= 0
    m = "Max response bytes must be a positive integer."
    _bv(bad, m, max_response_bytes=max_response_bytes)
    return max_response_bytes, max_response_bytes


def run_sync(operation: Callable[[], Awaitable[T]]) -> T:
    """Run an async inference coroutine when no event loop is active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(operation())
    m = "Use the async inference interface inside a running event loop."
    raise errors.DependencyError(m)


def observe_with_deadline(deadline: float, operation: Callable[[], T]) -> T:
    """Run a synchronous management read charged to the total inference deadline."""
    try:
        return bounded_read(deadline - monotonic(), operation)
    except ReadDeadlineExpired:
        det = dict(reason="total_deadline_exceeded", request_count=0)
        m = "Inference observation exceeded the total run deadline."
        raise _api(m, "remote_unavailable", **det) from None


def classify_api_reason(error: errors.APIError, *, timeout_reason: str) -> str:
    """Map an inference APIError status/code into a compact failure reason."""
    st, code = error.details.get("status_code"), error.code
    if st in {401, 403} or code == "remote_access_denied":
        return "authentication_failed"
    if st == 404 or code == "remote_not_found":
        return "route_or_model_not_found"
    if (si := int_or_none(st, coerce=True)) is not None and si >= 500:
        return "inference_service_error"
    ru = "remote_unavailable"
    return timeout_reason if code == ru else "inference_request_failed"


def prepare_route(client, route_name, api_key, deadline, resolver, *args, **kw):
    """Validate key, resolve route identity, and enforce readiness before send."""
    exp_id, op_label, drift_msg, drift_reason = args
    key = api_key.strip()
    cred_ev = adapt_client(client).validate_restricted_inference_key(key)
    rw = observe_with_deadline(deadline, lambda: resolver(client, route_name, True))
    route, warns = rw
    if exp_id is not None and route.get("id") != exp_id:
        raise _uerr(drift_msg, drift_reason, request_count=0)
    eff, _g, _s = route.get("effective_name"), route.get, scrub_public_text
    ri = {"route_id": _g("id"), "requested_route": _s(route_name)}
    ri |= {"route_name": _s(_g("name")), "effective_model_name": _s(eff)}
    ri |= {"identity_verified": _g("identity_verified")}
    ri |= {"ready_targets": _g("ready_targets"), "target_count": _g("target_count")}
    if kw.get("with_categories"):
        ri["categories"] = _g("categories")
    if not _g("identity_verified", False) or not eff:
        m = f"The route-visible model name could not be verified; {op_label} was not sent."
        raise _uerr(m, "route_identity_unverified", request_count=0, route=ri)
    return key, cred_ev, route, ri, warns, str(eff)


def check_route_ready(route: D, ri: D, *, op_label: str, include_cmd: B = False):
    """Require at least one ready route target before sending inference."""
    ready = int_or_none(route.get("ready_targets"), coerce=True)
    if ready is not None and ready > 0:
        return
    sub = "status" if ready is None else "wait"
    rsn = "route_readiness_unknown" if ready is None else "route_not_ready"
    st = "readiness is unknown" if ready is None else "has no ready target"
    cmd = f"gpustackctl models {sub} --route {ri['requested_route']}"
    kw = {"suggested_commands": [cmd]} if include_cmd else {}
    m = f"Route {st}; {op_label} was not sent."
    raise _uerr(m, rsn, request_count=0, route=ri, **kw)


def _text_reason(ct, fin):
    if ct is None:
        return "missing_text"
    if not isinstance(ct, str):
        return "invalid_text_type"
    if not ct.strip():
        return "empty_text"
    inv = fin is not None and not isinstance(fin, str)
    return "invalid_finish_reason" if inv else "missing_finish_reason"


def parse_response(
    response: Any,
    *,
    stream: B,
    protocol: str = "chat_completions",
    allow_reasoning_only: B = False,
):
    """Validate one inference response for the selected protocol."""
    st = int_or_none(get_field(response, "status_code"), coerce=True) or 0
    if stream:
        return parse_stream_response(
            response, status=st, allow_reasoning_only=allow_reasoning_only
        )
    try:
        raw_text = getattr(response, "text", None)
        p = (
            _strict_json_loads(raw_text)
            if isinstance(raw_text, str)
            else response.json()
        )
    except Exception as exc:
        m = "Inference response was not valid JSON"
        raise _perr(m, st, "invalid_json") from exc
    if not isinstance(p, dict):
        m = "Inference response was not a JSON object"
        raise _perr(m, st, "invalid_response_object")
    if protocol == "chat_completions":
        if not isinstance(cs := p.get("choices"), list) or not cs:
            m = "Inference response did not contain choices"
            raise _perr(m, st, "missing_choices", response_shape=sorted(p))
        ch = cs[0] if isinstance(cs[0], dict) else {}
        msg = ch["message"] if isinstance(ch.get("message"), dict) else {}
        ct, fin, usage = (
            msg.get("content"),
            ch.get("finish_reason"),
            _sanitize_usage(p.get("usage")),
        )
        if ct is not None and not isinstance(ct, str):
            m = "Inference response did not contain completed text output"
            raise _perr(
                m, st, "invalid_text_type", finish_reason=fin, content_present=False
            )
        rfs = ("reasoning", "reasoning_content")
        rsn_ok = any(isinstance(msg.get(f), str) and bool(msg[f].strip()) for f in rfs)
        bad_ct = _bad_str(ct)
        if bad_ct or not isinstance(fin, str) or not fin:
            rsn = _text_reason(ct, fin)
            if allow_reasoning_only and rsn_ok and fin == "length" and bad_ct:
                tk = completion_tokens(usage)
                rsn = "invalid_completion_usage" if tk is None or tk <= 0 else None
            if rsn is not None:
                m = "Inference response did not contain completed text output"
                raise _perr(m, st, rsn, finish_reason=fin, content_present=bool(ct))
        out = {"http_status": st, "content": ct or ""}
        out |= {"finish_reason": fin, "usage": usage}
        return out | {"reasoning_present": rsn_ok, "final_text_present": not bad_ct}
    if protocol not in ("embeddings", "rerank", "decision"):
        raise ValueError(f"Unsupported inference protocol: {protocol}")
    ct, fin, extra = None, protocol, {}
    if p.get("error") is None:
        if protocol == "embeddings":
            row = _head_dict(data := p.get("data"))
            emb = row.get("embedding") if row else None
            is_l = isinstance(emb, list) and bool(emb) and all(_fin(x) for x in emb)
            if is_l or (isinstance(emb, str) and bool(emb.strip())):
                tag = "embedding_dim" if is_l else "embedding_base64_len"
                ct = f"{tag}={len(emb)}"
                fin, edim = "embedding", len(emb) if is_l else None
                extra = {"vector_count": len(data), "embedding_dimensions": edim}
        elif protocol == "rerank":
            top = _head_dict(res := p.get("results"))
            sc = top.get("relevance_score") if top else None
            if top and type(top.get("index")) is int and _fin(sc):
                ct = f"top_index={top['index']} relevance_score={sc}"
                extra = {"result_count": len(res), "top_relevance_score": float(sc)}
        else:
            ans = p.get("answers")
            ms = ans.get("model_selection") if isinstance(ans, dict) else None
            ms = ms if isinstance(ms, dict) else {}
            ch, cf, pr = ms.get("choice"), ms.get("confidence"), ms.get("probabilities")
            if not _bad_str(ch) and _fin(cf) and isinstance(pr, dict) and pr:
                ct = f"choice={ch} confidence={cf}"
                extra = {"choice": ch, "confidence": float(cf)}
    if ct is None:
        rsn = f"invalid_{protocol.removesuffix('s')}_response"
        m = f"Inference response did not contain valid {protocol} output"
        raise _perr(m, st, rsn)
    out = {"http_status": st, "content": ct, "finish_reason": fin}
    ps = {"protocol": protocol, **extra}
    return out | {"usage": _sanitize_usage(p.get("usage")), "protocol_summary": ps}


def completion_tokens(usage: Any) -> int | None:
    """Return non-negative completion_tokens from a usage mapping, or None."""
    v = usage.get("completion_tokens") if isinstance(usage, dict) else None
    return v if type(v) is int and 0 <= v <= _MAX_SAFE_TOKENS else None


def prompt_tokens(usage: Any) -> int | None:
    """Return non-negative prompt_tokens from a usage mapping, or None."""
    v = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    return v if type(v) is int and 0 <= v <= _MAX_SAFE_TOKENS else None


def response_validation_details(details: D) -> D:
    """Project safe validation and byte-limit fields from an inference error."""
    out: D = {}
    if isinstance(rsn := details.get("validation_reason"), str) and rsn in _VAL_REASONS:
        out["validation_reason"] = rsn
        if (fin := details.get("finish_reason")) is not None:
            ok_f = isinstance(fin, str) and fin in _FIN_REASONS
            out["finish_reason"] = fin if ok_f else "unknown"
    if (lk := details.get("limit_kind")) in ("response_bytes", "sse_line_bytes"):
        out["limit_kind"] = lk
        ks = ("max_bytes", "max_line_bytes")
        out |= {k: v for k in ks if type(v := details.get(k)) is int and v > 0}
    return out


class StreamResponseParser:
    """Incremental SSE parser enforcing byte and line caps before buffering."""

    def __init__(self, *, status, **o):
        self.status, self.started = status, o.get("started")
        self.max_bytes = o.get("max_bytes", MAX_RESPONSE_BYTES)
        self.max_line_bytes = o.get("max_line_bytes", MAX_LINE_BYTES)
        self.allow_reasoning_only = o.get("allow_reasoning_only", False)
        self.total_bytes, self.pending, self.content_parts = 0, bytearray(), []
        self.finish_reason = self.usage = self.ttft = self.generation_ttft = None
        self.last_delta_at: float | None = None
        self.itl_samples: list[float] = []
        self.reasoning_present = self.done = False

    def _cap(self, lk):
        return _limit_err(self.max_bytes, self.max_line_bytes, lk, self.status)

    def feed(self, chunk: bytes) -> None:
        self.total_bytes += len(chunk)
        if self.total_bytes > self.max_bytes:
            raise self._cap("response_bytes")
        self.pending.extend(chunk)
        if not getattr(self, "_bom_checked", False):
            if len(self.pending) < 3 and b"\xef\xbb\xbf".startswith(self.pending):
                return
            self._bom_checked = True
            if self.pending.startswith(b"\xef\xbb\xbf"):
                del self.pending[:3]
        while not self.done:
            ni, ri = self.pending.find(b"\n"), self.pending.find(b"\r")
            if ni < 0 and ri < 0:
                if len(self.pending) > self.max_line_bytes:
                    raise self._cap("sse_line_bytes")
                break
            if ri >= 0 and (ni < 0 or ri < ni):
                if ri > self.max_line_bytes:
                    raise self._cap("sse_line_bytes")
                if ri == len(self.pending) - 1:
                    break
                raw = bytes(self.pending[:ri])
                step = 2 if self.pending[ri + 1 : ri + 2] == b"\n" else 1
                del self.pending[: ri + step]
            else:
                if ni > self.max_line_bytes:
                    raise self._cap("sse_line_bytes")
                raw = bytes(self.pending[:ni])
                del self.pending[: ni + 1]
            self._line(raw)

    def _process_payload(self, payload: Any) -> None:
        if not isinstance(payload, dict) or payload.get("error") is not None:
            m = "Inference stream contained an invalid or error event"
            raise _perr(m, self.status, "invalid_stream_event")
        choices = payload.get("choices")
        if isinstance(choices, list) and (
            len(choices) > 1
            or any(
                isinstance(c, dict)
                and c.get("index") is not None
                and (type(c.get("index")) is not int or c.get("index") != 0)
                for c in choices
            )
        ):
            m = "Inference stream contained multiple or non-zero choice indices"
            raise _perr(m, self.status, "invalid_stream_event")
        ch = _head_dict(choices) or {}
        dl = ch.get("delta") if isinstance(ch.get("delta"), dict) else {}
        ct, rfs = dl.get("content"), ("reasoning", "reasoning_content")
        rsn = any(isinstance(dl.get(f), str) and bool(dl[f].strip()) for f in rfs)
        self.reasoning_present = self.reasoning_present or rsn
        has_ct = isinstance(ct, str) and bool(ct)
        if has_ct:
            self.content_parts.append(ct)
        if self.started is not None and (has_ct or rsn):
            previous = (
                self.started if self.last_delta_at is None else self.last_delta_at
            )
            now = max(previous, perf_counter())
            el = now - self.started
            if self.generation_ttft is None:
                self.generation_ttft = el
            elif self.last_delta_at is not None:
                self.itl_samples.append(max(0.0, now - self.last_delta_at))
            self.last_delta_at = now
            if has_ct and self.ttft is None:
                self.ttft = el
        if isinstance(fr := ch.get("finish_reason"), str):
            self.finish_reason = fr
        if (u := payload.get("usage")) is not None:
            self.usage = _sanitize_usage(u)

    def _dispatch_data_buf(self) -> None:
        buf = getattr(self, "_data_buf", None)
        if not buf:
            return
        joined = b"\n".join(buf)
        buf.clear()
        ev_type = getattr(self, "_event_type", None)
        self._event_type = None
        if ev_type == "error":
            m = "Inference stream contained an error event"
            raise _perr(m, self.status, "invalid_stream_event")
        if joined.strip() == b"[DONE]":
            self.done = True
            return
        try:
            payload = _strict_json_loads(joined)
        except (ValueError, UnicodeError, RecursionError):
            m = "Inference stream contained invalid JSON"
            raise _perr(m, self.status, "invalid_json") from None
        self._process_payload(payload)

    def _line(self, raw):
        if raw == b"":
            self._dispatch_data_buf()
            self._event_type = None
            return
        if raw.startswith(b":"):
            return
        if raw.startswith(b"event:"):
            self._event_type = raw[6:].strip().decode("utf-8", errors="replace")
            if self._event_type == "error":
                m = "Inference stream contained an error event"
                raise _perr(m, self.status, "invalid_stream_event")
            return
        if not raw.startswith(b"data:"):
            return
        part = raw[5:]
        if part.startswith(b" "):
            part = part[1:]
        if getattr(self, "_event_type", None) == "error":
            m = "Inference stream contained an error event"
            raise _perr(m, self.status, "invalid_stream_event")
        buf = getattr(self, "_data_buf", None)
        if buf is None:
            buf = self._data_buf = []
        if not buf:
            if part == b"":
                buf.append(part)
                return
            if part.strip() == b"[DONE]":
                self.done = True
                return
            try:
                payload = _strict_json_loads(part)
            except json.JSONDecodeError as exc:
                dec = part.decode("utf-8", errors="replace")
                if part.lstrip().startswith(b"{") and (
                    exc.pos >= len(dec) or "Unterminated" in str(exc)
                ):
                    buf.append(part)
                    return
                m = "Inference stream contained invalid JSON"
                raise _perr(m, self.status, "invalid_json") from None
            except (ValueError, UnicodeError, RecursionError):
                m = "Inference stream contained invalid JSON"
                raise _perr(m, self.status, "invalid_json") from None
            self._process_payload(payload)
            return
        buf.append(part)

    def finish(self) -> D:
        if not self.done:
            if not getattr(self, "_bom_checked", False) and self.pending:
                self._bom_checked = True
                if self.pending.startswith(b"\xef\xbb\xbf"):
                    del self.pending[:3]
            if self.pending.endswith(b"\r"):
                raw = bytes(self.pending[:-1])
                self.pending.clear()
                self._line(raw)
            if self.pending and not self.done:
                self.pending.clear()
                m = "Inference stream ended before line termination"
                raise _perr(
                    m,
                    self.status,
                    "incomplete_stream",
                    finish_reason=self.finish_reason,
                    content_present=bool(self.content_parts),
                )
            if getattr(self, "_data_buf", None) and not self.done:
                self._dispatch_data_buf()
        ct, rsn = "".join(self.content_parts), None
        if not ct.strip() or not self.finish_reason:
            rsn = _text_reason(ct, self.finish_reason)
            ok_ro = self.allow_reasoning_only and self.reasoning_present
            if ok_ro and self.finish_reason == "length":
                tk = completion_tokens(self.usage)
                bad_u = "invalid_completion_usage" if tk is None or tk <= 0 else None
                rsn = "incomplete_stream" if not self.done else bad_u
        if rsn is not None:
            m = "Inference stream ended without completed text output"
            fr = self.finish_reason
            raise _perr(m, self.status, rsn, finish_reason=fr, content_present=bool(ct))
        has, ttft = bool(ct.strip()), self.ttft if ct.strip() else None
        out = {"http_status": self.status, "content": ct, "usage": self.usage}
        out |= {"ttft_seconds": ttft, "finish_reason": self.finish_reason}
        out |= {"generation_ttft_seconds": self.generation_ttft}
        out |= {"itl_samples": list(self.itl_samples)}
        out["final_text_present"] = has
        return out | {"reasoning_present": self.reasoning_present}


def parse_stream_response(response: Any, *, status: int, **o) -> D:
    """Parse pre-supplied SSE lines under byte, deadline, and stop checks."""
    mb = o.get("max_bytes", MAX_RESPONSE_BYTES)
    deadline, stop_event = o.get("deadline"), o.get("stop_event")
    parser = StreamResponseParser(
        status=status,
        started=o.get("started"),
        max_bytes=mb,
        allow_reasoning_only=o.get("allow_reasoning_only", False),
    )
    try:
        for raw in response.iter_lines():
            if stop_event is not None and stop_event.is_set():
                raise _uerr("Inference stream was interrupted", "stream_interrupted")
            if deadline is not None and monotonic() >= deadline:
                raise _api("Inference deadline exceeded", "remote_unavailable")
            buf = raw if isinstance(raw, bytes) else str(raw).encode("utf-8")
            parser.feed(buf + b"\n")
            if parser.done:
                break
    except KeyboardInterrupt:
        m = "Inference stream was interrupted"
        raise _uerr(m, "stream_interrupted", status_code=status) from None
    return parser.finish()


class InferenceRun:
    """Own a fresh AsyncClient and sample lifecycle for one inference run."""

    def __init__(self, client, **o):
        g = o.get
        self.adapter, self.endpoint = adapt_client(client), o["endpoint"]
        self.api_key, self.deadline = o["api_key"].strip(), o["deadline"]
        pad = min(0.25, max(0.0, self.deadline - monotonic()) * 0.05)
        self.work_deadline = self.deadline - pad
        self.stop_event, self.stop_reason = g("stop_event"), None
        self.max_bytes = g("max_bytes", MAX_RESPONSE_BYTES)
        self.max_line_bytes = g("max_line_bytes", MAX_LINE_BYTES)
        self.allow_reasoning_only = g("allow_reasoning_only", False)
        self.protocol = g("protocol", "chat_completions")
        self.http, self.cleanup_complete, self.samples = None, False, []

    def _rem(self, cap=None, lo=0.0):
        r = max(lo, self.deadline - monotonic())
        return min(cap, r) if cap is not None else r

    async def __aenter__(self) -> InferenceRun:
        self.http = self.adapter.new_inference_http_client()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        cerr = None
        if self.http is not None:
            try:
                async with asyncio.timeout(self._rem(lo=0.001)):
                    await self.http.aclose()
                self.cleanup_complete = True
            except (Exception, asyncio.CancelledError) as err:
                self.stop_reason, et = "cleanup_failed", type(err).__name__
                cerr = _api("Inference client cleanup failed.", _CF, exception_type=et)
        cu = "completed" if self.cleanup_complete else "failed"
        for s in self.samples:
            s["execution"]["client_cleanup"] = cu
            self._record_execution(s)
        if cerr is not None:
            rc = sum(s["sent"] for s in self.samples)
            unk = any(s["execution"][_RU] for s in self.samples)
            det: D = {"request_count": rc, _RU: unk}
            if len(self.samples) == 1:
                det["execution"] = self.samples[0]["execution"]
            if isinstance(exc, errors.CLIError):
                exc.details.update(det)
            elif exc is None:
                cerr.details.update(det)
                raise cerr from None

    @staticmethod
    def _record_execution(s):
        ex = s["execution"]
        ex["request_sent"] = s["sent"]
        unk = s["sent"] and not ex["response_complete"] and not ex["request_rejected"]
        ex["remote_consumption_unknown"] = unk
        if s["error"] is not None:
            kw_e = {"request_count": int(s["sent"]), "remote_consumption_unknown": unk}
            s["error"].details.update(**kw_e, execution=ex)

    def _stopped(self):
        if self.stop_reason is None:
            if self.stop_event is not None and self.stop_event.is_set():
                self.stop_reason = "user_interrupted"
            elif monotonic() >= self.work_deadline:
                self.stop_reason = "deadline_exceeded"
        return self.stop_reason is not None

    async def execute(
        self, payloads, *, concurrency, timeout_seconds, on_progress=None
    ):
        """Execute planned payloads with bounded concurrency and teardown."""
        if self.http is None:
            raise RuntimeError("InferenceRun must be entered before execute().")
        samples = [{**_S0, "execution": {**_EX0}} for _ in payloads]
        self.samples.extend(samples)
        work, total = iter(enumerate(payloads)), len(payloads)
        done_cnt, last_p = 0, monotonic()

        async def worker():
            nonlocal done_cnt
            for idx, payload in work:
                if self._stopped():
                    return
                s, started = samples[idx], perf_counter()
                try:
                    res = await self._request(payload, timeout_seconds, started, s)
                    if s["error"] is None:
                        s["result"], s["success"] = res, True
                except (asyncio.CancelledError, KeyboardInterrupt) as err:
                    s["error"] = s["error"] or self._cancel_error()
                    if isinstance(err, asyncio.CancelledError):
                        raise
                    self.stop_reason = "user_interrupted"
                    return
                except errors.CLIError as err:
                    s["error"] = s["error"] or err
                    ua = isinstance(err, errors.UserActionRequiredError)
                    dflt = "user_interrupted" if ua else self.stop_reason
                    self.stop_reason = _ERR_STOP.get(err.code, dflt)
                except Exception as err:
                    m, et = "Inference request failed.", type(err).__name__
                    s["error"] = s["error"] or _api(m, exception_type=et)
                finally:
                    done_cnt += 1
                    s["latency_seconds"] = perf_counter() - started
                    self._record_execution(s)
                    if s["execution"]["response_cleanup"] == "failed":
                        self.stop_reason = "cleanup_failed"
                await asyncio.sleep(0)

        nw, fc = min(concurrency, len(payloads)), asyncio.FIRST_COMPLETED
        nm = "gpustack-inference"
        tasks = [asyncio.create_task(worker(), name=nm) for _ in range(nw)]
        try:
            pending = set(tasks)
            while pending and not self._stopped():
                to = min(0.02, max(0.0, self.work_deadline - monotonic()))
                _, pending = await asyncio.wait(pending, timeout=to, return_when=fc)
                if on_progress is not None and (now_t := monotonic()) - last_p >= 15.0:
                    last_p = now_t
                    with suppress(Exception):
                        on_progress(done_cnt, total)
        except asyncio.CancelledError:
            self.stop_reason = "user_interrupted"
        finally:
            if unfinished := [t for t in tasks if not t.done()]:
                [t.cancel() for t in unfinished]
                to = max(0.05, self._rem(cap=0.5, lo=0.0) + 0.1)
                _, still = await asyncio.wait(unfinished, timeout=to)
                if still:
                    self.stop_reason = "cleanup_failed"
                    [t.cancel() for t in still]
            [t.exception() for t in tasks if t.done() and not t.cancelled()]
        for s in samples:
            if not s["success"] and s["error"] is None:
                ex = s["execution"]
                if s["sent"] and ex["response_cleanup"] == "pending":
                    ex["response_cleanup"] = "failed"
                m = "Inference task did not stop before teardown timeout."
                err = _api(m, _CF, reason="task_teardown_timeout")
                s["error"] = err if s["sent"] else self._cancel_error()
            self._record_execution(s)
        return samples

    def _cancel_error(self):
        if self.stop_reason == "deadline_exceeded":
            m = "Inference run deadline exceeded."
            return _api(m, "remote_unavailable", reason="total_deadline_exceeded")
        return _uerr("Inference run was interrupted.", "stream_interrupted")

    async def _request(self, payload, timeout, started, sample):
        if self.http is None:
            m = "Inference client is not initialized."
            raise _api(m, reason="inference_client_uninitialized")
        if (rem := min(timeout, self.work_deadline - monotonic())) <= 0:
            raise _api("Inference deadline exceeded.", "remote_unavailable")
        resp, fail, ex = None, None, sample["execution"]
        try:
            async with asyncio.timeout(rem):
                hd = {"Authorization": f"Bearer {self.api_key}"}
                hd["Accept-Encoding"] = "identity"
                kw = {"json": payload, "headers": hd, "timeout": rem}
                req = self.http.build_request("POST", self.endpoint, **kw)
                sample["sent"] = True
                resp = await self.http.send(req, **_H_SEND)
                sc = resp.status_code
                ex["http_status"], ex["response_cleanup"] = sc, "pending"
                ex["request_rejected"] = 300 <= sc < 500 and sc != 408
                if not 200 <= sc < 300:
                    cd = HTTP_ERROR_CODE_MAP.get(sc, "api_error")
                    m = "Inference returned a non-success response."
                    raise _api(m, cd, status_code=sc)
                if self._stopped():
                    raise self._cancel_error()
                st = bool(payload.get("stream"))
                return await self._read(resp, stream=st, started=started, execution=ex)
        except TimeoutError:
            cu, rsn = "remote_unavailable", "request_deadline_exceeded"
            fail = _api("Inference request deadline exceeded.", cu, reason=rsn)
            raise fail from None
        except httpx.HTTPError:
            fail = _api("Inference transport failed.", "remote_unavailable")
            raise fail from None
        except BaseException as err:
            fail = err
            raise
        finally:
            if resp is not None:
                try:
                    async with asyncio.timeout(self._rem(cap=0.25, lo=0.001)):
                        await resp.aclose()
                    if ex["response_cleanup"] == "pending":
                        ex["response_cleanup"] = "completed"
                except (Exception, asyncio.CancelledError) as err:
                    ex["response_cleanup"] = "failed"
                    if fail is None:
                        m = "Inference response cleanup failed."
                        raise _api(m, _CF, exception_type=type(err).__name__) from None

    async def _read(self, response, *, stream, started, execution):
        ce = response.headers.get("content-encoding", "identity").lower()
        if ce not in ("", "identity"):
            m = "Bounded inference requires identity content encoding."
            raise _api(m, "inference_content_encoding_unsupported")
        kw = {"status": response.status_code, "started": started}
        kw |= {"max_bytes": self.max_bytes, "max_line_bytes": self.max_line_bytes}
        kw["allow_reasoning_only"] = self.allow_reasoning_only
        parser = StreamResponseParser(**kw)
        body, total = bytearray(), 0

        async def _buf():
            yield response.content

        src = _buf() if response.is_stream_consumed else response.stream
        async for chunk in src:
            if self._stopped():
                raise self._cancel_error()
            if (total := total + len(chunk)) > self.max_bytes:
                raise _limit_err(self.max_bytes, self.max_line_bytes, "response_bytes")
            if stream:
                parser.feed(chunk)
                if parser.done:
                    break
            else:
                body.extend(chunk)
        try:
            if stream:
                res = parser.finish()
            else:
                r0 = httpx.Response(response.status_code, content=bytes(body))
                res = parse_response(
                    r0,
                    stream=False,
                    protocol=self.protocol,
                    allow_reasoning_only=self.allow_reasoning_only,
                )
        except errors.APIError as err:
            rsn = err.details.get("validation_reason")
            if rsn is not None and (not stream or rsn not in _STREAM_INCOMP):
                execution["response_complete"] = True
            raise
        execution["response_complete"] = True
        return res
