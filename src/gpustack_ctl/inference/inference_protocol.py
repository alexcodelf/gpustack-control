"""Protocol parsing shared by bounded inference workflows."""

from __future__ import annotations

import json
import math
from threading import Event
from time import monotonic, perf_counter
from typing import Any

from ..core.errors import APIError, UserActionRequiredError
from ..core.value_utils import get_field, int_or_none


def parse_response(
    response: Any, *, stream: bool, protocol: str = "chat_completions"
) -> dict[str, Any]:
    """Validate one inference response for the selected protocol and return stable fields."""

    status = int_or_none(get_field(response, "status_code"), coerce=True) or 0
    if stream:
        return parse_stream_response(response, status=status)
    try:
        payload = response.json()
    except Exception as exc:
        raise APIError(
            "Inference response was not valid JSON",
            details={"status_code": status, "validation_reason": "invalid_json"},
        ) from exc
    if not isinstance(payload, dict):
        raise APIError(
            "Inference response was not a JSON object",
            details={
                "status_code": status,
                "validation_reason": "invalid_response_object",
            },
        )
    parser = _PROTOCOL_PARSERS.get(protocol)
    if parser is None:
        raise ValueError(f"Unsupported inference protocol: {protocol}")
    return parser(payload, status=status)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _parse_chat_completions_response(
    payload: dict[str, Any], *, status: int
) -> dict[str, Any]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise APIError(
            "Inference response did not contain choices",
            details={
                "status_code": status,
                "response_shape": sorted(payload),
                "validation_reason": "missing_choices",
            },
        )
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    content = message.get("content")
    finish_reason = choice.get("finish_reason")
    if (
        not isinstance(content, str)
        or not content.strip()
        or not isinstance(finish_reason, str)
        or not finish_reason
    ):
        raise APIError(
            "Inference response did not contain completed text output",
            details={
                "status_code": status,
                "finish_reason": finish_reason,
                "content_present": bool(content),
                "validation_reason": _text_validation_reason(content, finish_reason),
            },
        )
    return {
        "http_status": status,
        "content": content,
        "finish_reason": finish_reason,
        "usage": payload.get("usage"),
    }


def _parse_embeddings_response(
    payload: dict[str, Any], *, status: int
) -> dict[str, Any]:
    data = payload.get("data")
    first = data[0] if isinstance(data, list) and data else None
    emb = first.get("embedding") if isinstance(first, dict) else None
    valid_list = (
        isinstance(emb, list)
        and len(emb) > 0
        and all(_is_finite_number(item) for item in emb)
    )
    valid_str = isinstance(emb, str) and bool(emb.strip())
    if payload.get("error") is not None or not (valid_list or valid_str):
        raise APIError(
            "Inference response did not contain valid embeddings output",
            details={
                "status_code": status,
                "validation_reason": "invalid_embedding_response",
            },
        )
    return {
        "http_status": status,
        "content": f"embedding_dim={len(emb)}"
        if isinstance(emb, list)
        else f"embedding_base64_len={len(emb)}",
        "finish_reason": "embedding",
        "usage": payload.get("usage"),
        "protocol_summary": {
            "protocol": "embeddings",
            "vector_count": len(data),
            "embedding_dimensions": len(emb) if isinstance(emb, list) else None,
        },
    }


def _parse_rerank_response(payload: dict[str, Any], *, status: int) -> dict[str, Any]:
    results = payload.get("results")
    top = results[0] if isinstance(results, list) and results else None
    if (
        payload.get("error") is not None
        or not isinstance(top, dict)
        or type(top.get("index")) is not int
        or not _is_finite_number(top.get("relevance_score"))
    ):
        raise APIError(
            "Inference response did not contain valid rerank output",
            details={
                "status_code": status,
                "validation_reason": "invalid_rerank_response",
            },
        )
    return {
        "http_status": status,
        "content": f"top_index={top['index']} relevance_score={top['relevance_score']}",
        "finish_reason": "rerank",
        "usage": payload.get("usage"),
        "protocol_summary": {
            "protocol": "rerank",
            "result_count": len(results),
            "top_relevance_score": float(top["relevance_score"]),
        },
    }


def _parse_decision_response(payload: dict[str, Any], *, status: int) -> dict[str, Any]:
    answers = payload.get("answers")
    ms = answers.get("model_selection") if isinstance(answers, dict) else None
    choice = ms.get("choice") if isinstance(ms, dict) else None
    confidence = ms.get("confidence") if isinstance(ms, dict) else None
    probabilities = ms.get("probabilities") if isinstance(ms, dict) else None
    if (
        payload.get("error") is not None
        or not isinstance(choice, str)
        or not choice.strip()
        or not _is_finite_number(confidence)
        or not isinstance(probabilities, dict)
        or not probabilities
    ):
        raise APIError(
            "Inference response did not contain valid decision output",
            details={
                "status_code": status,
                "validation_reason": "invalid_decision_response",
            },
        )
    return {
        "http_status": status,
        "content": f"choice={ms['choice']} confidence={ms['confidence']}",
        "finish_reason": "decision",
        "usage": payload.get("usage"),
        "protocol_summary": {
            "protocol": "decision",
            "choice": ms["choice"],
            "confidence": float(ms["confidence"]),
        },
    }


_PROTOCOL_PARSERS = {
    "chat_completions": _parse_chat_completions_response,
    "embeddings": _parse_embeddings_response,
    "rerank": _parse_rerank_response,
    "decision": _parse_decision_response,
}


def _text_validation_reason(content: Any, finish_reason: Any) -> str:
    if content is None:
        return "missing_text"
    if not isinstance(content, str):
        return "invalid_text_type"
    if not content.strip():
        return "empty_text"
    if finish_reason is not None and not isinstance(finish_reason, str):
        return "invalid_finish_reason"
    return "missing_finish_reason"


def completion_tokens(usage: Any) -> int | None:
    if not isinstance(usage, dict):
        return None
    value = usage.get("completion_tokens")
    return value if type(value) is int and value >= 0 else None


def response_validation_details(details: dict[str, Any]) -> dict[str, Any]:
    result = {}
    validation_reason = details.get("validation_reason")
    if validation_reason in (
        "invalid_json",
        "invalid_response_object",
        "missing_choices",
        "missing_text",
        "invalid_text_type",
        "empty_text",
        "missing_finish_reason",
        "invalid_finish_reason",
        "invalid_stream_event",
        "incomplete_stream",
        "invalid_completion_usage",
        "invalid_embedding_response",
        "invalid_rerank_response",
        "invalid_decision_response",
    ):
        result["validation_reason"] = validation_reason
        finish_reason = details.get("finish_reason")
        if finish_reason is not None:
            result["finish_reason"] = (
                finish_reason
                if finish_reason
                in ("stop", "length", "tool_calls", "function_call", "content_filter")
                else "unknown"
            )
    limit_kind = details.get("limit_kind")
    if limit_kind in ("response_bytes", "sse_line_bytes"):
        result["limit_kind"] = limit_kind
        for key in ("max_bytes", "max_line_bytes"):
            value = details.get(key)
            if type(value) is int and value > 0:
                result[key] = value
    return result


class StreamResponseParser:
    """Incremental SSE parsing; enforce byte limits BEFORE buffering a line."""

    def __init__(
        self,
        *,
        status: int,
        started: float | None = None,
        max_bytes: int = 2_000_000,
        max_line_bytes: int = 262_144,
        allow_reasoning_only: bool = False,
    ):
        self.status = status
        self.started = started
        self.max_bytes = max_bytes
        self.max_line_bytes = max_line_bytes
        self.allow_reasoning_only = allow_reasoning_only
        self.total_bytes = 0
        self.pending = bytearray()
        self.content_parts: list[str] = []
        self.finish_reason: str | None = None
        self.usage = None
        self.ttft = None
        self.generation_ttft = None
        self.reasoning_present = False
        self.done = False

    def feed(self, chunk: bytes) -> None:
        self.total_bytes += len(chunk)
        if self.total_bytes > self.max_bytes:
            self._too_large("response_bytes")
        self.pending.extend(chunk)
        while not self.done:
            end = self.pending.find(b"\n")
            if end < 0:
                if len(self.pending) > self.max_line_bytes:
                    self._too_large("sse_line_bytes")
                break
            if end > self.max_line_bytes:
                self._too_large("sse_line_bytes")
            raw = bytes(self.pending[:end]).rstrip(b"\r")
            del self.pending[: end + 1]
            self._line(raw)

    def _too_large(self, limit_kind: str) -> None:
        raise APIError(
            "Inference response exceeded the client response limit",
            code="inference_response_too_large",
            details={
                "status_code": self.status,
                "max_bytes": self.max_bytes,
                "max_line_bytes": self.max_line_bytes,
                "limit_kind": limit_kind,
            },
        )

    def _line(self, raw: bytes) -> None:
        raw = raw.removeprefix(b"\xef\xbb\xbf")
        if not raw.startswith(b"data:"):
            return
        text = raw[5:].strip()
        if text == b"[DONE]":
            self.done = True
            return
        try:
            payload = json.loads(text)
        except (ValueError, UnicodeError):
            raise APIError(
                "Inference stream contained invalid JSON",
                details={
                    "status_code": self.status,
                    "validation_reason": "invalid_json",
                },
            ) from None
        if not isinstance(payload, dict) or payload.get("error") is not None:
            raise APIError(
                "Inference stream contained an invalid or error event",
                details={"validation_reason": "invalid_stream_event"},
            )
        choices = payload.get("choices")
        choice = (
            choices[0]
            if isinstance(choices, list) and choices and isinstance(choices[0], dict)
            else {}
        )
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        content = delta.get("content")
        reasoning_present = any(
            isinstance(delta.get(field), str) and bool(delta[field].strip())
            for field in ("reasoning", "reasoning_content")
        )
        self.reasoning_present = self.reasoning_present or reasoning_present
        if isinstance(content, str):
            self.content_parts.append(content)
        content_present = isinstance(content, str) and bool(content)
        if self.started is not None and (
            (content_present and self.ttft is None)
            or ((content_present or reasoning_present) and self.generation_ttft is None)
        ):
            elapsed = perf_counter() - self.started
            if self.generation_ttft is None:
                self.generation_ttft = elapsed
            if content_present and self.ttft is None:
                self.ttft = elapsed
        if isinstance(choice.get("finish_reason"), str):
            self.finish_reason = choice["finish_reason"]
        if payload.get("usage") is not None:
            self.usage = payload["usage"]

    def finish(self) -> dict[str, Any]:
        if self.pending and not self.done:
            self._line(bytes(self.pending).rstrip(b"\r"))
            self.pending.clear()
        content = "".join(self.content_parts)
        validation_reason = None
        if not content.strip() or not self.finish_reason:
            validation_reason = _text_validation_reason(content, self.finish_reason)
            if (
                self.allow_reasoning_only
                and self.reasoning_present
                and self.finish_reason == "length"
            ):
                tokens = completion_tokens(self.usage)
                validation_reason = (
                    "incomplete_stream"
                    if not self.done
                    else "invalid_completion_usage"
                    if tokens is None or tokens <= 0
                    else None
                )
        if validation_reason is not None:
            raise APIError(
                "Inference stream ended without completed text output",
                details={
                    "status_code": self.status,
                    "finish_reason": self.finish_reason,
                    "content_present": bool(content),
                    "validation_reason": validation_reason,
                },
            )
        return {
            "http_status": self.status,
            "content": content,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "ttft_seconds": self.ttft if content.strip() else None,
            "generation_ttft_seconds": self.generation_ttft,
            "final_text_present": bool(content.strip()),
            "reasoning_present": self.reasoning_present,
        }


def parse_stream_response(
    response: Any,
    *,
    status: int,
    started: float | None = None,
    deadline: float | None = None,
    stop_event: Event | None = None,
    max_bytes: int = 2_000_000,
) -> dict[str, Any]:
    """Parse already supplied lines. Live I/O is owned by InferenceRun instead."""
    parser = StreamResponseParser(status=status, started=started, max_bytes=max_bytes)
    try:
        for raw in response.iter_lines():
            if stop_event is not None and stop_event.is_set():
                raise UserActionRequiredError(
                    "Inference stream was interrupted",
                    details={"reason": "stream_interrupted"},
                )
            if deadline is not None and monotonic() >= deadline:
                raise APIError("Inference deadline exceeded", code="remote_unavailable")
            parser.feed(
                (raw if isinstance(raw, bytes) else str(raw).encode("utf-8")) + b"\n"
            )
            if parser.done:
                break
    except KeyboardInterrupt:
        raise UserActionRequiredError(
            "Inference stream was interrupted",
            details={"reason": "stream_interrupted", "status_code": status},
        ) from None
    return parser.finish()
