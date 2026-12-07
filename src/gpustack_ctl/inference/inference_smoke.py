"""Bounded inference smoke checks for an existing GPUStack route."""

from __future__ import annotations

import os
from time import monotonic, perf_counter
from typing import Any

from ..core import errors as _er
from ..core.file_input import read_credential
from ..core.value_utils import derive_inference_api_base
from ..resources.route_management import resolve_route_identity
from . import inference_execution as _ie
from .inference_execution import InferenceRun, parse_response, parse_stream_response

DEFAULT_INFERENCE_KEY_ENV = "GPUSTACK_INFERENCE_API_KEY"
DEFAULT_INFERENCE_KEY_FILE_ENV = "GPUSTACK_INFERENCE_API_KEY_FILE"
MAX_SMOKE_TOKENS = 4096
_SUP_CATS = ["llm", "embedding", "reranker", "decision"]
_SP1 = "chat_completions:/chat/completions embeddings:/embeddings rerank:/rerank decision:/systemone"
_SP2 = "llm:chat_completions embedding:embeddings reranker:rerank decision:decision unknown:chat_completions"
SMOKE_ENDPOINT_PATHS = dict(p.split(":") for p in _SP1.split())
_CP = dict(p.split(":") for p in _SP2.split())
_NS = {"request_count": 0, "remote_consumption_unknown": False}
_DC_F = "Fast general assistant with low latency and shorter reasoning."
_DC_D = "Thorough analytical assistant with stronger reasoning and higher latency."
_DC = {"candidate-fast": _DC_F, "candidate-deep": _DC_D}
_C_SF = "inference_smoke_failed"


def build_decision_payload(model_name: Any, state: str) -> dict[str, Any]:
    """Build one POST /v1/systemone request body."""
    m = "Select the candidate model best suited for the request."
    q = {"type": "choice", "instructions": m, "criteria": dict(_DC)}
    return {"model": model_name, "state": state, "questions": {"model_selection": q}}


def _route_cats(route):
    raw = route.get("categories")
    if raw is None and isinstance(route.get("raw"), dict):
        raw = route["raw"].get("categories")
    ok = isinstance(raw, (list, tuple))
    return [x.strip() for x in raw if isinstance(x, str) and x.strip()] if ok else []


def select_smoke_protocol(route: dict[str, Any], route_identity: dict[str, Any]) -> str:
    """Select the smoke protocol for a route category or reject unsupported ones."""
    if not (cats := _route_cats(route)):
        return "chat_completions"
    norm = {c.lower() for c in cats}
    for cat, proto in _CP.items():
        if cat in norm:
            return proto
    det = dict(_NS, reason="unsupported_route_category", categories=cats)
    det |= dict(supported_categories=list(_SUP_CATS), route=route_identity)
    cs = ", ".join(cats)
    m = f"Route category {cs} is not supported by inference smoke; inference smoke was not sent."
    raise _er.ValidationError(m, details=det)


def _raise_smoke_err(exc, ri, ep, el):
    d = {"route": ri, "elapsed_seconds": el}
    if isinstance(exc, KeyboardInterrupt):
        m = "Inference smoke was interrupted before a complete response was received."
        d |= {"reason": "inference_interrupted", "request_count": 1}
        d["remote_consumption_unknown"] = True
        raise _er.UserActionRequiredError(m, details=d) from exc
    if isinstance(exc, _er.UserActionRequiredError):
        exc.details = _NS | d | exc.details
        raise exc
    if isinstance(exc, _er.APIError):
        ed = exc.details
        rem = {"code": exc.code, "status_code": ed.get("status_code")}
        rem |= _ie.response_validation_details(ed)
        tr = "inference_timeout_or_transport_failure"
        d["reason"] = _ie.classify_api_reason(exc, timeout_reason=tr)
        d["request_count"], d["remote_consumption_unknown"] = _ie.err_req_info(ed)
        d |= {"execution": ed.get("execution"), "endpoint": ep, "remote_error": rem}
        m = "Inference smoke request failed."
        raise _er.APIError(m, code=_C_SF, details=d) from exc
    d |= {"reason": "unexpected_response", "request_count": 1, "endpoint": ep}
    d |= {"remote_consumption_unknown": True, "exception_type": type(exc).__name__}
    m = "Inference smoke response was invalid."
    raise _er.APIError(m, code=_C_SF, details=d) from exc


def run_inference_smoke(client, **o):
    """Send one bounded request after verifying route identity and readiness."""
    rn, key = o["route_name"], o["api_key"]
    prompt, max_tokens = o.get("prompt", "Reply with OK."), o.get("max_tokens", 32)
    ts, stream = o.get("timeout_seconds", 30.0), o.get("stream", False)
    allow_ro = o.get("allow_reasoning_only", True)
    bv, bad_s, mt_s = _ie._bv, _ie._bad_str, MAX_SMOKE_TOKENS
    bv(bad_s(key), "Inference smoke requires a non-empty restricted API key.")
    bv(bad_s(prompt), "Inference smoke prompt cannot be empty.")
    m_mt = f"Smoke max tokens must be between 1 and {mt_s}."
    bv(_ie._bad_int(max_tokens, 1, mt_s), m_mt, max_tokens=max_tokens, maximum=mt_s)
    m_to = "Smoke timeout must be finite and between 0 and 86400 seconds."
    bv(_ie._bad_timeout(ts), m_to, timeout_seconds=ts)
    rb, lb = _ie.response_limits(o.get("max_response_bytes"))
    started, dl = perf_counter(), monotonic() + ts
    try:
        pa = (client, rn, key, dl, resolve_route_identity)
        dm = "The inference route changed before verification; no request was sent."
        pk = ("inference smoke", dm, "route_identity_mismatch")
        erid = o.get("expected_route_id")
        r_i = _ie.prepare_route(*pa, erid, *pk, with_categories=True)
        key, cev, route, ri, warns, eff = r_i
        proto = select_smoke_protocol(route, ri)
        if stream and proto != "chat_completions":
            det = _NS | {"reason": "stream_unsupported_for_category", "protocol": proto}
            det |= {"categories": _route_cats(route), "route": ri}
            s0 = "--stream is only supported for chat_completions smoke routes,"
            m = f"{s0} not {proto}; inference smoke was not sent."
            raise _er.ValidationError(m, details=det)
        _ie.check_route_ready(route, ri, op_label="inference smoke", include_cmd=True)
    except _er.CLIError as exc:
        exc.details = _NS | exc.details
        raise
    if proto == "embeddings":
        payload = {"model": eff, "input": prompt}
    elif proto == "rerank":
        payload = {"model": eff, "query": prompt, "documents": [prompt]}
    elif proto == "decision":
        payload = build_decision_payload(eff, prompt)
    else:
        msg = [{"role": "user", "content": prompt}]
        payload = {"model": eff, "messages": msg, "max_tokens": max_tokens}
        payload["stream"] = stream
    ep = f"{derive_inference_api_base(o['management_base_url'])}{SMOKE_ENDPOINT_PATHS[proto]}"

    async def _once():
        rk = {"endpoint": ep, "api_key": key, "deadline": dl, "protocol": proto}
        rk |= {
            "max_bytes": rb,
            "max_line_bytes": lb,
            "allow_reasoning_only": allow_ro,
        }
        async with InferenceRun(client, **rk) as run:
            ex_s = await run.execute([payload], concurrency=1, timeout_seconds=ts)
            if (s := ex_s[0])["error"] is not None:
                raise s["error"]
        return {**s["result"], "execution": s["execution"]}

    try:
        res = _ie.run_sync(_once)
    except (KeyboardInterrupt, Exception) as exc:
        _raise_smoke_err(exc, ri, ep, perf_counter() - started)
    ex, ct, el = res["execution"], res["content"], perf_counter() - started
    mt = max_tokens if proto == "chat_completions" else None
    lm = {"max_tokens": mt, "timeout_seconds": ts}
    lm |= {"max_response_bytes": rb, "max_line_bytes": lb}
    r = {"smoke_success": True, "credential_evidence": cev, "stream": stream}
    r |= {"request_count": int(ex["request_sent"]), "execution": ex, "route": ri}
    r |= {"endpoint": ep, "protocol": proto, "model": ri["effective_model_name"]}
    r |= {"remote_consumption_unknown": ex["remote_consumption_unknown"]}
    r |= {"http_status": res["http_status"], "finish_reason": res["finish_reason"]}
    r |= {"usage": res.get("usage"), "response_content_length": len(ct)}
    r["response_excerpt"] = ct.replace(key, "[REDACTED]")[:200]
    r |= {"elapsed_seconds": el, "request_limits": lm}
    r["reasoning_present"] = bool(res.get("reasoning_present", False))
    r["final_text_present"] = bool(res.get("final_text_present", bool(ct.strip())))
    if (ps := res.get("protocol_summary")) is not None:
        if isinstance(chv := ps.get("choice"), str):
            ps = ps | {"choice": chv.replace(key, "[REDACTED]")}
        r["protocol_summary"] = ps
    return r, warns


def load_inference_key(
    *, use_stdin=False, key_file=None, profile_key_file=None, env=None
):
    """Load a restricted inference key without exposing its value in metadata."""
    em = os.environ if env is None else env
    env_file = (
        str(ef).strip() or None
        if (ef := em.get(DEFAULT_INFERENCE_KEY_FILE_ENV)) is not None
        else None
    )
    env_val = em.get(DEFAULT_INFERENCE_KEY_ENV)
    has_env_val = env_val is not None and bool(str(env_val).strip())
    if use_stdin:
        src, kf, kv = "stdin", None, None
    elif key_file is not None:
        src, kf, kv = "file", key_file, None
    elif env_file is not None:
        src, kf, kv = "env_file", env_file, None
    elif has_env_val:
        src, kf, kv = "environment", None, env_val
    elif profile_key_file is not None:
        src, kf, kv = "profile_file", profile_key_file, None
    else:
        src, kf, kv = "environment", None, None
    if not (val := read_credential(path=kf, use_stdin=use_stdin, value=kv)):
        d = {
            "source": src,
            "env_var": DEFAULT_INFERENCE_KEY_ENV,
            "file_env_var": DEFAULT_INFERENCE_KEY_FILE_ENV,
        }
        m = (
            "A restricted inference key is required; use --api-key-stdin, "
            "--api-key-file, GPUSTACK_INFERENCE_API_KEY_FILE, "
            "GPUSTACK_INFERENCE_API_KEY, or configure --inference-api-key-file."
        )
        raise _er.ValidationError(m, details=d)
    return val, src


_parse_response, _parse_stream_response = parse_response, parse_stream_response
