"""Bounded inference smoke checks for an existing GPUStack route."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from time import monotonic, perf_counter
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.credential_input import read_credential
from ..core.errors import APIError, CLIError, UserActionRequiredError, ValidationError
from ..core.redaction import scrub_public_text
from ..core.urls import derive_inference_api_base
from ..core.value_utils import int_or_none
from ..resources.route_identity import resolve_route_identity
from .inference_execution import (
    InferenceRun,
    observe_with_deadline,
    response_limits,
    run_sync,
)
from .inference_protocol import (
    parse_response,
    parse_stream_response,
    response_validation_details,
)

DEFAULT_INFERENCE_KEY_ENV = "GPUSTACK_INFERENCE_API_KEY"
MAX_SMOKE_TOKENS = 256
_SUPPORTED_SMOKE_CATEGORIES = ["llm", "embedding", "reranker", "decision"]
SMOKE_ENDPOINT_PATHS = {
    "chat_completions": "/chat/completions",
    "embeddings": "/embeddings",
    "rerank": "/rerank",
    "decision": "/systemone",
}
_SMOKE_ENDPOINT_PATHS = SMOKE_ENDPOINT_PATHS
_CATEGORY_PROTOCOL_PRIORITY = (
    ("llm", "chat_completions"),
    ("embedding", "embeddings"),
    ("reranker", "rerank"),
    ("decision", "decision"),
    ("unknown", "chat_completions"),
)
_DECISION_QUESTION: dict[str, Any] = {
    "type": "choice",
    "instructions": "Select the candidate model best suited for the request.",
    "criteria": {
        "candidate-fast": (
            "Fast general assistant with low latency and shorter reasoning."
        ),
        "candidate-deep": (
            "Thorough analytical assistant with stronger reasoning and higher latency."
        ),
    },
}


def build_decision_payload(model_name: Any, state: str) -> dict[str, Any]:
    """Build one jevcompat POST /v1/systemone request body."""

    return {
        "model": model_name,
        "state": state,
        "questions": {
            "model_selection": {
                "type": _DECISION_QUESTION["type"],
                "instructions": _DECISION_QUESTION["instructions"],
                "criteria": dict(_DECISION_QUESTION["criteria"]),
            }
        },
    }


def _route_categories(route: Mapping[str, Any]) -> list[str]:
    raw = route.get("categories")
    if raw is None and isinstance(route.get("raw"), Mapping):
        raw = route["raw"].get("categories")
    if not isinstance(raw, (list, tuple)):
        return []
    return [item.strip() for item in raw if isinstance(item, str) and item.strip()]


def select_smoke_protocol(
    route: Mapping[str, Any], route_identity: dict[str, Any]
) -> str:
    """Select the smoke protocol for a route category or reject unsupported ones."""

    categories = _route_categories(route)
    if not categories:
        return "chat_completions"
    normalized = {item.lower() for item in categories}
    for category, protocol in _CATEGORY_PROTOCOL_PRIORITY:
        if category in normalized:
            return protocol
    raise ValidationError(
        f"Route category {', '.join(categories)} is not supported by inference smoke; inference smoke was not sent.",
        details={
            "reason": "unsupported_route_category",
            "categories": categories,
            "supported_categories": list(_SUPPORTED_SMOKE_CATEGORIES),
            "request_count": 0,
            "remote_consumption_unknown": False,
            "route": route_identity,
        },
    )


def _build_smoke_payload(
    *,
    protocol: str,
    model_name: Any,
    prompt: str,
    max_tokens: int,
    stream: bool,
) -> dict[str, Any]:
    if protocol == "embeddings":
        return {"model": model_name, "input": prompt}
    if protocol == "rerank":
        return {"model": model_name, "query": prompt, "documents": [prompt]}
    if protocol == "decision":
        return build_decision_payload(model_name, prompt)
    return {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": stream,
    }


def run_inference_smoke(
    client: Any,
    *,
    management_base_url: str,
    route_name: str,
    api_key: str,
    prompt: str = "Reply with OK.",
    max_tokens: int = 32,
    timeout_seconds: float = 30.0,
    stream: bool = False,
    max_response_bytes: int | None = None,
    expected_route_id: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Send exactly one bounded request after checking route identity/readiness."""

    _validate_options(
        api_key=api_key,
        prompt=prompt,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )
    response_bytes, line_bytes = response_limits(max_response_bytes)
    normalized_api_key = api_key.strip()
    credential_evidence = adapt_client(client).validate_restricted_inference_key(
        normalized_api_key
    )
    started = perf_counter()
    deadline = monotonic() + timeout_seconds
    try:
        route, warnings = observe_with_deadline(
            deadline,
            lambda: resolve_route_identity(client, route_name, True),
        )
    except CLIError as exc:
        exc.details.update(request_count=0, remote_consumption_unknown=False)
        raise
    if expected_route_id is not None and route.get("id") != expected_route_id:
        raise UserActionRequiredError(
            "The inference route changed before verification; no request was sent.",
            details={"reason": "route_identity_mismatch", "request_count": 0},
        )
    public_requested_route = scrub_public_text(route_name)
    raw_effective_model_name = route.get("effective_name")
    route_identity = {
        "route_id": route.get("id"),
        "route_name": scrub_public_text(route.get("name")),
        "requested_route": public_requested_route,
        "effective_model_name": scrub_public_text(raw_effective_model_name),
        "identity_verified": route.get("identity_verified"),
        "ready_targets": route.get("ready_targets"),
        "target_count": route.get("target_count"),
        "categories": route.get("categories"),
    }
    if not route.get("identity_verified", False) or not raw_effective_model_name:
        raise UserActionRequiredError(
            "The route-visible model name could not be verified; inference smoke was not sent.",
            details={
                "reason": "route_identity_unverified",
                "request_count": 0,
                "route": route_identity,
            },
        )
    protocol = select_smoke_protocol(route, route_identity)
    if stream and protocol != "chat_completions":
        raise ValidationError(
            f"--stream is only supported for chat_completions smoke routes, not {protocol}; inference smoke was not sent.",
            details={
                "reason": "stream_unsupported_for_category",
                "protocol": protocol,
                "categories": _route_categories(route),
                "request_count": 0,
                "remote_consumption_unknown": False,
                "route": route_identity,
            },
        )
    ready_targets = int_or_none(route.get("ready_targets"), coerce=True)
    if ready_targets is None:
        raise UserActionRequiredError(
            "Route readiness is unknown; inference smoke was not sent.",
            details={
                "reason": "route_readiness_unknown",
                "request_count": 0,
                "route": route_identity,
                "suggested_commands": [
                    f"gpustackctl models status --route {public_requested_route}"
                ],
            },
        )
    if ready_targets <= 0:
        raise UserActionRequiredError(
            "Route has no ready target; inference smoke was not sent.",
            details={
                "reason": "route_not_ready",
                "request_count": 0,
                "route": route_identity,
                "suggested_commands": [
                    f"gpustackctl models wait --route {public_requested_route}"
                ],
            },
        )

    payload = _build_smoke_payload(
        protocol=protocol,
        model_name=raw_effective_model_name,
        prompt=prompt,
        max_tokens=max_tokens,
        stream=stream,
    )
    endpoint = f"{derive_inference_api_base(management_base_url)}{_SMOKE_ENDPOINT_PATHS[protocol]}"
    try:
        result = run_sync(
            lambda: _execute_smoke(
                client,
                endpoint=endpoint,
                api_key=normalized_api_key,
                payload=payload,
                deadline=deadline,
                timeout=timeout_seconds,
                max_bytes=response_bytes,
                max_line_bytes=line_bytes,
                protocol=protocol,
            )
        )
    except KeyboardInterrupt as exc:
        raise UserActionRequiredError(
            "Inference smoke was interrupted before a complete response was received.",
            details={
                "reason": "inference_interrupted",
                "request_count": 1,
                "remote_consumption_unknown": True,
                "route": route_identity,
                "elapsed_seconds": perf_counter() - started,
            },
        ) from exc
    except UserActionRequiredError as exc:
        details = dict(exc.details)
        details.setdefault("request_count", 0)
        details.setdefault("remote_consumption_unknown", False)
        details.setdefault("route", route_identity)
        details.setdefault("elapsed_seconds", perf_counter() - started)
        exc.details = details
        raise
    except APIError as exc:
        remote_error = {"code": exc.code, "status_code": exc.details.get("status_code")}
        remote_error.update(response_validation_details(exc.details))
        raise APIError(
            "Inference smoke request failed.",
            code="inference_smoke_failed",
            details={
                "reason": _failure_reason(exc),
                "request_count": exc.details.get("request_count", 0),
                "remote_consumption_unknown": exc.details.get(
                    "remote_consumption_unknown", False
                ),
                "execution": exc.details.get("execution"),
                "route": route_identity,
                "endpoint": endpoint,
                "elapsed_seconds": perf_counter() - started,
                "remote_error": remote_error,
            },
        ) from exc
    except Exception as exc:
        raise APIError(
            "Inference smoke response was invalid.",
            code="inference_smoke_failed",
            details={
                "reason": "unexpected_response",
                "request_count": 1,
                "remote_consumption_unknown": True,
                "route": route_identity,
                "endpoint": endpoint,
                "elapsed_seconds": perf_counter() - started,
                "exception_type": type(exc).__name__,
            },
        ) from exc

    elapsed = perf_counter() - started
    report = {
        "smoke_success": True,
        "credential_evidence": credential_evidence,
        "request_count": int(result["execution"]["request_sent"]),
        "remote_consumption_unknown": result["execution"]["remote_consumption_unknown"],
        "execution": result["execution"],
        "route": route_identity,
        "model": route_identity["effective_model_name"],
        "protocol": protocol,
        "endpoint": endpoint,
        "stream": stream,
        "http_status": result["http_status"],
        "finish_reason": result["finish_reason"],
        "response_content_length": len(result["content"]),
        "response_excerpt": result["content"].replace(normalized_api_key, "[REDACTED]")[
            :200
        ],
        "usage": result.get("usage"),
        "elapsed_seconds": elapsed,
        "request_limits": {
            "max_tokens": max_tokens if protocol == "chat_completions" else None,
            "timeout_seconds": timeout_seconds,
            "max_response_bytes": response_bytes,
            "max_line_bytes": line_bytes,
        },
    }
    if "protocol_summary" in result and result["protocol_summary"] is not None:
        protocol_summary = dict(result["protocol_summary"])
        if isinstance(protocol_summary.get("choice"), str):
            protocol_summary["choice"] = protocol_summary["choice"].replace(
                normalized_api_key, "[REDACTED]"
            )
        report["protocol_summary"] = protocol_summary
    return report, warnings


async def _execute_smoke(
    client: Any,
    *,
    endpoint: str,
    api_key: str,
    payload: dict[str, Any],
    deadline: float,
    timeout: float,
    max_bytes: int,
    max_line_bytes: int,
    protocol: str = "chat_completions",
) -> dict[str, Any]:
    async with InferenceRun(
        client,
        endpoint=endpoint,
        api_key=api_key,
        deadline=deadline,
        max_bytes=max_bytes,
        max_line_bytes=max_line_bytes,
        protocol=protocol,
    ) as run:
        sample = (await run.execute([payload], concurrency=1, timeout_seconds=timeout))[
            0
        ]
        if sample["error"] is not None:
            raise sample["error"]
    return {**sample["result"], "execution": sample["execution"]}


def load_inference_key(
    *,
    use_stdin: bool = False,
    key_file: str | None = None,
    env: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Load a restricted key without ever returning its source value in metadata."""

    source = "stdin" if use_stdin else "file" if key_file is not None else "environment"
    value = read_credential(
        path=key_file,
        use_stdin=use_stdin,
        value=(os.environ if env is None else env).get(DEFAULT_INFERENCE_KEY_ENV)
        if source == "environment"
        else None,
    )
    if not value:
        raise ValidationError(
            "A restricted inference key is required; use stdin, a protected file, or GPUSTACK_INFERENCE_API_KEY.",
            details={"source": source, "env_var": DEFAULT_INFERENCE_KEY_ENV},
        )
    return value, source


def _validate_options(
    *, api_key: str, prompt: str, max_tokens: int, timeout_seconds: float
) -> None:
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValidationError(
            "Inference smoke requires a non-empty restricted API key."
        )
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValidationError("Inference smoke prompt cannot be empty.")
    if type(max_tokens) is not int or max_tokens <= 0 or max_tokens > MAX_SMOKE_TOKENS:
        raise ValidationError(
            "Smoke max tokens must be between 1 and 256.",
            details={"max_tokens": max_tokens, "maximum": MAX_SMOKE_TOKENS},
        )
    if (
        type(timeout_seconds) not in (int, float)
        or not math.isfinite(timeout_seconds)
        or not 0 < timeout_seconds <= 3600
    ):
        raise ValidationError(
            "Smoke timeout must be finite and between 0 and 3600 seconds.",
            details={"timeout_seconds": timeout_seconds},
        )


_parse_response = parse_response
_parse_stream_response = parse_stream_response


def _failure_reason(error: APIError) -> str:
    status = error.details.get("status_code")
    if status in {401, 403} or error.code == "remote_access_denied":
        return "authentication_failed"
    if status == 404 or error.code == "remote_not_found":
        return "route_or_model_not_found"
    if status is not None and status >= 500:
        return "inference_service_error"
    if error.code == "remote_unavailable":
        return "inference_timeout_or_transport_failure"
    return "inference_request_failed"
