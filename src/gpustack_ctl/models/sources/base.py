"""Shared structures and helpers for model source metadata."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib import parse
from urllib.parse import urljoin, urlsplit

import httpx

from ...clients.gpustack_client import (
    tls_context,
    use_proxy_env_for_url,
)
from ...core.errors import APIError, ValidationError
from ...core.issues import render_issue
from ...core.redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
)
from ...core.value_utils import (
    int_or_none,
    strict_json_loads,
    string_or_none,
)

DEFAULT_TIMEOUT = 10.0
MAX_SOURCE_RESPONSE_BYTES = 8_000_000
MAX_SOURCE_REDIRECTS = 5
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_SENSITIVE_REDIRECT_HEADERS = frozenset(
    {"authorization", "proxy-authorization", "cookie"}
)
KNOWN_BACKEND_SIGNALS = (
    "vllm",
    "sglang",
    "lmdeploy",
    "ollama",
    "tgi",
    "text-generation-inference",
)
KNOWN_QUANTIZATION_SIGNALS = (
    "awq",
    "gptq",
    "gguf",
    "bnb-4bit",
    "4bit",
    "8bit",
    "int4",
    "int8",
    "fp8",
)
CONTEXT_KEYS = (
    "max_position_embeddings",
    "max_sequence_length",
    "seq_length",
    "max_seq_len",
    "model_max_length",
    "n_positions",
)
WEIGHT_FILE_EXTENSIONS = (".safetensors", ".bin", ".pt", ".pth", ".gguf")


def complete_weight_bytes(value: Any, *, name_field: str) -> int | None:
    if not isinstance(value, list):
        return None
    sizes: list[int] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        name = string_or_none(item.get(name_field))
        if name is None or not name.lower().endswith(WEIGHT_FILE_EXTENSIONS):
            continue
        size = int_or_none(item.get("size"))
        if size is None or size < 0:
            return None
        sizes.append(size)
    return sum(sizes) if sizes else None


@dataclass(slots=True)
class ModelMetadata:
    """Normalized metadata extracted from a model source response."""

    source: str
    model_id: str
    canonical_model_id: str
    revision: str | None
    private: bool | None
    gated: bool | None
    license: str | None
    pipeline_tag: str | None
    source_url: str | None = None
    parameter_count: int | None = None
    weight_bytes: int | None = None
    dtypes: list[str] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)
    architectures: list[str] = field(default_factory=list)
    model_types: list[str] = field(default_factory=list)
    libraries: list[str] = field(default_factory=list)
    backend_candidates: list[str] = field(default_factory=list)
    tensor_types: list[str] = field(default_factory=list)
    quantizations: list[str] = field(default_factory=list)
    context_window: int | None = None
    file_count: int | None = None
    download_count: int | None = None
    like_count: int | None = None
    tags: list[str] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert the normalized model metadata into a plain dictionary."""

        return asdict(self)

    def to_profile_dict(self) -> dict[str, Any]:
        """Return the stable public profile without upstream response payloads."""

        payload = self.to_dict()
        payload.pop("raw", None)
        payload["dtypes"] = dedupe(self.dtypes or self.tensor_types)
        missing_evidence = _missing_profile_evidence(payload)
        payload["missing_evidence"] = missing_evidence
        warnings = [dict(item) for item in self.warnings]
        if missing_evidence:
            warnings.append(
                render_issue(
                    "model_profile_evidence_incomplete",
                    "The model source did not provide all normalized profile evidence.",
                    details={"fields": missing_evidence},
                )
            )
        payload["warnings"] = warnings
        return payload

    def to_source_response_dict(self) -> dict[str, Any]:
        """Return the complete safe upstream response for explicit inspection."""

        payload = redact_sensitive_fields(self.raw, drop_fields={"env"})
        return payload if isinstance(payload, dict) else {}


def _validate_source_url(url: str) -> tuple[str, str, int | None]:
    """Require an http or https source URL with a valid host and optional port."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise ValidationError(
            "Remote source URL must be a valid http or https URL.",
            details={
                "url": redact_url_credentials(url),
                "reason": "unsupported_url_scheme",
            },
        ) from None
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not parts.netloc or not parts.hostname:
        raise ValidationError(
            "Remote source URL must use the http or https scheme.",
            details={
                "url": redact_url_credentials(url),
                "reason": "unsupported_url_scheme",
            },
        )
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, parts.hostname.lower(), port)


def _strip_sensitive_redirect_headers(headers: dict[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in headers.items()
        if key.lower() not in _SENSITIVE_REDIRECT_HEADERS
    }


def _content_length_exceeds(headers: Any, max_bytes: int) -> bool:
    raw_length = headers.get("content-length") if hasattr(headers, "get") else None
    if not isinstance(raw_length, str):
        return False
    stripped = raw_length.strip()
    return stripped.isascii() and stripped.isdigit() and int(stripped) > max_bytes


def fetch_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Fetch a JSON payload from an HTTP endpoint."""

    payload = fetch_json_payload(url, headers=headers, timeout=timeout)
    if not isinstance(payload, dict):
        raise APIError(
            "Remote source returned a non-object JSON payload.",
            details={"url": redact_url_credentials(url)},
        )
    return payload


def put_json(
    url: str,
    *,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Send a JSON PUT request and return a JSON object response."""

    response = fetch_json_payload(
        url,
        method="PUT",
        json_payload=payload,
        headers=headers,
        timeout=timeout,
    )
    if not isinstance(response, dict):
        raise APIError(
            "Remote source returned a non-object JSON payload.",
            details={"url": redact_url_credentials(url)},
        )
    return response


def fetch_json_payload(
    url: str,
    *,
    method: str = "GET",
    json_payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Any:
    """Fetch a JSON payload from an HTTP endpoint."""

    current_origin = _validate_source_url(url)
    current_url = url
    http_method = method.upper()
    request_headers = {
        "Accept": "application/json",
        **(headers or {}),
    }
    request_body: bytes | None = None
    if json_payload is not None:
        request_body = json.dumps(json_payload).encode("utf-8")
        if not any(name.lower() == "content-type" for name in request_headers):
            request_headers["Content-Type"] = "application/json"

    redirects_followed = 0
    raw_body = b""
    while True:
        try:
            with (
                httpx.Client(
                    timeout=timeout,
                    verify=tls_context(),
                    trust_env=use_proxy_env_for_url(current_url),
                    follow_redirects=False,
                ) as client,
                client.stream(
                    http_method,
                    current_url,
                    content=request_body,
                    headers=request_headers,
                ) as response,
            ):
                if (
                    http_method == "GET"
                    and response.status_code in _REDIRECT_STATUS_CODES
                ):
                    location = response.headers.get("location")
                    if not location:
                        raise APIError(
                            f"Remote source returned HTTP {response.status_code}.",
                            details={
                                "url": redact_url_credentials(current_url),
                                "status_code": response.status_code,
                                "response_body_omitted": True,
                            },
                        )
                    next_url = urljoin(current_url, location)
                    next_origin = _validate_source_url(next_url)
                    if redirects_followed >= MAX_SOURCE_REDIRECTS:
                        raise APIError(
                            "Remote source exceeded the redirect limit.",
                            details={
                                "url": redact_url_credentials(next_url),
                                "status_code": response.status_code,
                                "reason": "too_many_redirects",
                            },
                        )
                    if next_origin != current_origin:
                        request_headers = _strip_sensitive_redirect_headers(
                            request_headers
                        )
                    current_url = next_url
                    current_origin = next_origin
                    redirects_followed += 1
                    continue

                if not 200 <= response.status_code < 300:
                    raise APIError(
                        f"Remote source returned HTTP {response.status_code}.",
                        details={
                            "url": redact_url_credentials(current_url),
                            "status_code": response.status_code,
                            "response_body_omitted": True,
                        },
                    )

                if _content_length_exceeds(response.headers, MAX_SOURCE_RESPONSE_BYTES):
                    raise APIError(
                        "Model source response exceeds the inspection size limit.",
                        details={
                            "url": redact_url_credentials(current_url),
                            "reason": "source_response_too_large",
                        },
                    )

                chunks = bytearray()
                for chunk in response.iter_bytes():
                    if not chunk:
                        continue
                    if len(chunks) + len(chunk) > MAX_SOURCE_RESPONSE_BYTES:
                        raise APIError(
                            "Model source response exceeds the inspection size limit.",
                            details={
                                "url": redact_url_credentials(current_url),
                                "reason": "source_response_too_large",
                            },
                        )
                    chunks.extend(chunk)
                raw_body = bytes(chunks)
                break
        except httpx.HTTPError as exc:
            reason = str(redact_url_credentials(str(exc))).strip() or type(exc).__name__
            raise APIError(
                "Failed to reach remote model source.",
                details={
                    "url": redact_url_credentials(current_url),
                    "reason": reason,
                },
            ) from exc

    try:
        payload = strict_json_loads(raw_body)
    except (ValueError, UnicodeError, RecursionError):
        raise APIError(
            "Remote source returned invalid or ambiguous JSON.",
            details={
                "url": redact_url_credentials(current_url),
                "reason": "source_response_invalid",
            },
        ) from None
    return payload


def _missing_profile_evidence(payload: dict[str, Any]) -> list[str]:
    scalar_fields = (
        "source_url",
        "revision",
        "license",
        "parameter_count",
        "weight_bytes",
        "context_window",
        "private",
        "gated",
        "file_count",
        "download_count",
        "like_count",
    )
    list_fields = ("architectures", "model_types", "tasks", "libraries", "dtypes")
    missing = [field for field in scalar_fields if payload.get(field) is None]
    missing.extend(field for field in list_fields if not payload.get(field))
    return missing


def require_model_id(source: str, model: str) -> str:
    """Validate a model identifier before sending requests."""

    normalized = model.strip()
    if not normalized:
        raise ValidationError(
            "Model identifier cannot be empty.",
            details={"source": source},
        )
    return normalized


def dedupe(items: list[str]) -> list[str]:
    """Return a stable de-duplicated list."""

    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not item:
            continue
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def find_context_window(payload: dict[str, Any]) -> int | None:
    """Report an unambiguous declared text limit, not a runtime context capacity."""

    scopes = [payload]
    text_config = payload.get("text_config")
    if isinstance(text_config, dict):
        scopes.append(text_config)
    limits: set[int] = set()
    for scope in scopes:
        for key in CONTEXT_KEYS:
            value = scope.get(key)
            if value is None:
                continue
            normalized = int_or_none(value)
            if normalized is None and isinstance(value, str) and value.isdecimal():
                normalized = int(value)
            if normalized is None or normalized <= 0:
                return None
            limits.add(normalized)
    # Other nested configurations can describe vision/audio encoders. Conflicting
    # text declarations need inspection, not a locally chosen minimum or maximum.
    return next(iter(limits)) if len(limits) == 1 else None


def find_nested_key(payload: Any, target: str) -> Any:
    """Search nested mappings and lists for the first key match."""

    if isinstance(payload, dict):
        if target in payload:
            return payload[target]
        for value in payload.values():
            found = find_nested_key(value, target)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for item in payload:
            found = find_nested_key(item, target)
            if found is not None:
                return found
    return None


def derive_backend_candidates(*signals: str) -> list[str]:
    """Infer backend candidates from free-form text signals."""

    lowered = " ".join(signal.lower() for signal in signals if signal)
    matches = [name for name in KNOWN_BACKEND_SIGNALS if name in lowered]
    return dedupe(matches)


def derive_quantization_signals(*signals: str) -> list[str]:
    """Infer quantization hints from free-form text signals."""

    lowered = " ".join(signal.lower() for signal in signals if signal)
    matches = [name for name in KNOWN_QUANTIZATION_SIGNALS if name in lowered]
    return dedupe(matches)


def encoded_model_path(model: str) -> str:
    """Percent-encode each slash-separated segment of a model repository path."""
    return "/".join(parse.quote(part, safe="") for part in model.split("/"))
