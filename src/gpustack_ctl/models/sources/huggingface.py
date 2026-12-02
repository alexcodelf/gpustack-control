"""Hugging Face model metadata fetcher."""

from __future__ import annotations

from time import monotonic
from typing import Any
from urllib import parse

from ...core.errors import APIError
from ...core.issues import render_issue
from ...core.value_utils import int_or_none, string_list_or_empty, string_or_none
from .base import (
    ModelMetadata,
    complete_weight_bytes,
    dedupe,
    derive_backend_candidates,
    derive_quantization_signals,
    encoded_model_path,
    fetch_json,
    fetch_json_payload,
    find_context_window,
    require_model_id,
)

_MODEL_INFO_BASE_URL = "https://huggingface.co/api/models"
_MODEL_BASE_URL = "https://huggingface.co"


def fetch_huggingface_metadata(
    *,
    model: str,
    revision: str | None = None,
    timeout: float = 10.0,
) -> ModelMetadata:
    """Fetch and normalize model metadata from Hugging Face."""

    model_id = require_model_id("huggingface", model)
    started_at = monotonic()
    payload = fetch_json(
        _build_model_info_url(model=model_id, revision=revision), timeout=timeout
    )
    embedded_config = (
        payload.get("config", {}) if isinstance(payload.get("config"), dict) else {}
    )
    canonical_model_id = str(payload.get("id") or payload.get("modelId") or model_id)
    resolved_revision = string_or_none(payload.get("sha"))
    config, config_warnings = _hydrate_config(
        model=canonical_model_id,
        revision=resolved_revision,
        embedded_config=embedded_config,
        timeout=_remaining_timeout(started_at=started_at, timeout=timeout),
    )
    card_data = (
        payload.get("cardData", {}) if isinstance(payload.get("cardData"), dict) else {}
    )

    tags = string_list_or_empty(payload.get("tags"))
    libraries = dedupe(
        string_list_or_empty(payload.get("library_name"))
        + string_list_or_empty(card_data.get("library_name"))
    )
    architectures = string_list_or_empty(config.get("architectures"))
    model_types = string_list_or_empty(config.get("model_type"))
    pipeline_tag = (
        payload.get("pipeline_tag")
        if isinstance(payload.get("pipeline_tag"), str)
        else None
    )
    tasks = dedupe(
        ([pipeline_tag] if pipeline_tag else []) + _task_tags_from_tags(tags)
    )
    sibling_names = _collect_sibling_names(payload.get("siblings"))
    safetensors = (
        payload.get("safetensors", {})
        if isinstance(payload.get("safetensors"), dict)
        else {}
    )
    dtypes = _safetensor_dtypes(safetensors)

    warnings = list(config_warnings)
    if not architectures:
        warnings.append(
            render_issue(
                "missing_architectures",
                "Hugging Face payload did not include architectures.",
            )
        )
    if not model_types:
        warnings.append(
            render_issue(
                "missing_model_type", "Hugging Face payload did not include model_type."
            )
        )
    if not pipeline_tag:
        warnings.append(
            render_issue(
                "missing_pipeline_tag",
                "Hugging Face payload did not include pipeline_tag.",
            )
        )

    return ModelMetadata(
        source="huggingface",
        model_id=model_id,
        canonical_model_id=canonical_model_id,
        revision=resolved_revision,
        private=_bool_or_none(payload.get("private")),
        gated=_gated_or_none(payload.get("gated")),
        license=string_or_none(card_data.get("license")) or _license_from_tags(tags),
        pipeline_tag=pipeline_tag,
        source_url=f"https://huggingface.co/{canonical_model_id}",
        parameter_count=_safetensor_parameter_count(safetensors),
        weight_bytes=complete_weight_bytes(
            payload.get("siblings"), name_field="rfilename"
        ),
        dtypes=dtypes,
        tasks=tasks,
        architectures=architectures,
        model_types=model_types,
        libraries=libraries,
        backend_candidates=derive_backend_candidates(
            " ".join(tags), " ".join(sibling_names)
        ),
        tensor_types=dtypes,
        quantizations=derive_quantization_signals(
            " ".join(tags), " ".join(sibling_names)
        ),
        context_window=find_context_window(config) or find_context_window(payload),
        file_count=len(sibling_names) if sibling_names else None,
        download_count=int_or_none(payload.get("downloads")),
        like_count=int_or_none(payload.get("likes")),
        tags=tags,
        warnings=warnings,
        # Keep both upstream responses for opt-in source inspection.  The
        # config request is SHA-pinned and runs only after model-info returns.
        raw={"model_info": payload, "config": config},
    )


def _hydrate_config(
    *,
    model: str,
    revision: str | None,
    embedded_config: dict[str, Any],
    timeout: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if _has_complete_config_evidence(embedded_config):
        return embedded_config, []
    if revision is None:
        return embedded_config, [
            _config_unavailable_warning(
                model=model,
                revision=None,
                reason="resolved_revision_missing",
            )
        ]
    if timeout <= 0:
        return embedded_config, [
            _config_unavailable_warning(
                model=model,
                revision=revision,
                reason="timeout_budget_exhausted",
            )
        ]

    try:
        hydrated_config = fetch_json(
            _build_config_url(model=model, revision=revision),
            timeout=timeout,
        )
    except APIError as exc:
        return embedded_config, [
            _config_unavailable_warning(
                model=model,
                revision=revision,
                reason="remote_request_failed",
                error=exc,
            )
        ]

    return {**embedded_config, **hydrated_config}, []


def _has_complete_config_evidence(config: dict[str, Any]) -> bool:
    return bool(
        string_list_or_empty(config.get("architectures"))
        and string_list_or_empty(config.get("model_type"))
        and find_context_window(config) is not None
    )


def _config_unavailable_warning(
    *,
    model: str,
    revision: str | None,
    reason: str,
    error: APIError | None = None,
) -> dict[str, Any]:
    details: dict[str, Any] = {
        "model": model,
        "revision": revision,
        "reason": reason,
    }
    if error is not None:
        details["error_code"] = error.code
        status_code = error.details.get("status_code")
        if status_code is not None:
            details["status_code"] = status_code
    return render_issue(
        "huggingface_config_unavailable",
        "Hugging Face config.json could not be hydrated; available model-info evidence was preserved.",
        details=details,
    )


def _remaining_timeout(*, started_at: float, timeout: float) -> float:
    return max(0.0, timeout - (monotonic() - started_at))


def _build_model_info_url(*, model: str, revision: str | None) -> str:
    path = f"{_MODEL_INFO_BASE_URL}/{encoded_model_path(model)}"
    if revision is not None:
        path += f"/revision/{parse.quote(revision, safe='')}"
    return f"{path}?{parse.urlencode({'blobs': 'true'})}"


def _build_config_url(*, model: str, revision: str) -> str:
    encoded_revision = parse.quote(revision, safe="")
    return (
        f"{_MODEL_BASE_URL}/{encoded_model_path(model)}"
        f"/resolve/{encoded_revision}/config.json"
    )


def search_huggingface_models(
    *,
    query: str,
    limit: int = 5,
    timeout: float = 5.0,
) -> list[ModelMetadata]:
    """Search Hugging Face Hub models and normalize lightweight metadata."""

    normalized_query = require_model_id("huggingface", query)
    query_string = parse.urlencode(
        {
            "search": normalized_query,
            "limit": str(max(1, min(limit, 20))),
            "sort": "downloads",
            "direction": "-1",
        }
    )
    url = f"https://huggingface.co/api/models?{query_string}"
    payload = fetch_json_payload(url, timeout=timeout)
    if not isinstance(payload, list):
        return []

    results: list[ModelMetadata] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        model_id = string_or_none(item.get("id")) or string_or_none(item.get("modelId"))
        if not model_id:
            continue
        tags = string_list_or_empty(item.get("tags"))
        pipeline_tag = (
            item.get("pipeline_tag")
            if isinstance(item.get("pipeline_tag"), str)
            else None
        )
        results.append(
            ModelMetadata(
                source="huggingface",
                model_id=model_id,
                canonical_model_id=model_id,
                revision=None,
                private=_bool_or_none(item.get("private")),
                gated=_gated_or_none(item.get("gated")),
                license=_license_from_tags(tags),
                pipeline_tag=pipeline_tag,
                source_url=f"https://huggingface.co/{model_id}",
                tasks=dedupe(
                    ([pipeline_tag] if pipeline_tag else [])
                    + _task_tags_from_tags(tags)
                ),
                architectures=[],
                model_types=[],
                libraries=string_list_or_empty(item.get("library_name")),
                backend_candidates=derive_backend_candidates(" ".join(tags)),
                tensor_types=[],
                quantizations=derive_quantization_signals(" ".join(tags)),
                context_window=None,
                file_count=None,
                download_count=int_or_none(item.get("downloads")),
                like_count=int_or_none(item.get("likes")),
                tags=tags,
                warnings=[],
                raw=item,
            )
        )
    return results


def _collect_sibling_names(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    names: list[str] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        filename = item.get("rfilename")
        if isinstance(filename, str) and filename:
            names.append(filename)
    return names


def _safetensor_parameter_count(safetensors: dict[str, Any]) -> int | None:
    total = int_or_none(safetensors.get("total"))
    if total is not None and total >= 0:
        return total
    parameters = safetensors.get("parameters")
    if not isinstance(parameters, dict) or not parameters:
        return None
    counts = [int_or_none(value) for value in parameters.values()]
    if any(value is None or value < 0 for value in counts):
        return None
    return sum(value for value in counts if value is not None)


def _safetensor_dtypes(safetensors: dict[str, Any]) -> list[str]:
    parameters = safetensors.get("parameters")
    if not isinstance(parameters, dict):
        return []
    return dedupe(
        [key.strip().upper() for key in parameters if isinstance(key, str) and key]
    )


def _task_tags_from_tags(tags: list[str]) -> list[str]:
    return [
        tag
        for tag in tags
        if tag in {"text-generation", "feature-extraction", "text-classification"}
    ]


def _license_from_tags(tags: list[str]) -> str | None:
    for tag in tags:
        if tag.startswith("license:"):
            return tag.split(":", 1)[1]
    return None


def _gated_or_none(value: Any) -> bool | None:
    if isinstance(value, str) and value in {"auto", "manual"}:
        return True
    return _bool_or_none(value)


def _bool_or_none(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None
