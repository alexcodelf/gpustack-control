"""ModelScope model metadata fetcher."""

from __future__ import annotations

from typing import Any
from urllib import parse

from ...core.errors import APIError
from ...core.issues import render_issue
from ...core.value_utils import int_or_none, string_list_or_empty, string_or_none
from .base import (
    ModelMetadata,
    complete_weight_bytes,
    dedupe,
    derive_quantization_signals,
    encoded_model_path,
    fetch_json,
    find_context_window,
    put_json,
    require_model_id,
)

_MODEL_INFO_BASE_URL = "https://www.modelscope.cn/api/v1/models"


def fetch_modelscope_metadata(
    *,
    model: str,
    revision: str | None = None,
    timeout: float = 10.0,
) -> ModelMetadata:
    """Fetch and normalize model metadata from ModelScope."""

    model_id = require_model_id("modelscope", model)
    payload = fetch_json(
        _build_model_info_url(model=model_id, revision=revision),
        timeout=timeout,
    )
    if payload.get("Code") != 200:
        raise APIError(
            "ModelScope returned a non-success response.",
            details={"model": model_id, "payload_code": payload.get("Code")},
        )

    data = payload.get("Data")
    if not isinstance(data, dict):
        raise APIError(
            "ModelScope response did not include a Data object.",
            details={"model": model_id},
        )

    backend_support = (
        data.get("BackendSupport", {})
        if isinstance(data.get("BackendSupport"), dict)
        else {}
    )
    backend_info = (
        backend_support.get("backend_info", {})
        if isinstance(backend_support.get("backend_info"), dict)
        else {}
    )
    safetensor_info = _extract_safetensor_info(data.get("ModelInfos"))
    architectures = string_list_or_empty(data.get("Architectures"))
    model_types = string_list_or_empty(data.get("ModelType"))
    tasks = _extract_task_names(data.get("Tasks")) or string_list_or_empty(
        backend_info.get("deploy_task")
    )
    backend_candidates = _backend_candidates_from_backend_info(backend_info)

    warnings: list[dict[str, Any]] = []
    if not architectures:
        warnings.append(
            render_issue(
                "missing_architectures",
                "ModelScope payload did not include Architectures.",
            )
        )
    if not model_types:
        warnings.append(
            render_issue(
                "missing_model_type", "ModelScope payload did not include ModelType."
            )
        )
    if not backend_candidates:
        warnings.append(
            render_issue(
                "missing_backend_candidates",
                "ModelScope payload did not include backend recommendations.",
            )
        )

    if revision is not None and revision != string_or_none(data.get("Revision")):
        warnings.append(
            render_issue(
                "source_revision_unverified",
                "ModelScope did not confirm the requested revision; the reported revision is preserved.",
                details={
                    "requested_revision": revision,
                    "reported_revision": string_or_none(data.get("Revision")),
                },
            )
        )

    file_names = [
        item.get("name", "")
        for item in safetensor_info.get("files", [])
        if isinstance(item, dict)
    ]
    tensor_types = string_list_or_empty(safetensor_info.get("tensor_type"))
    canonical_model_id = string_or_none(backend_support.get("model_id")) or model_id

    return ModelMetadata(
        source="modelscope",
        model_id=model_id,
        canonical_model_id=canonical_model_id,
        revision=string_or_none(data.get("Revision")),
        private=None,
        gated=None,
        license=string_or_none(data.get("License")),
        pipeline_tag=tasks[0] if tasks else None,
        source_url=f"https://modelscope.cn/models/{canonical_model_id}",
        parameter_count=_safetensor_parameter_count(safetensor_info),
        weight_bytes=complete_weight_bytes(
            safetensor_info.get("files"), name_field="name"
        ),
        dtypes=tensor_types,
        tasks=tasks,
        architectures=architectures,
        model_types=model_types,
        libraries=dedupe(
            string_list_or_empty(data.get("Libraries"))
            + string_list_or_empty(data.get("Frameworks"))
        ),
        backend_candidates=backend_candidates,
        tensor_types=tensor_types,
        quantizations=derive_quantization_signals(
            " ".join(model_types),
            " ".join(file_names),
            " ".join(string_list_or_empty(safetensor_info.get("tensor_type"))),
        ),
        context_window=find_context_window(data),
        file_count=len(safetensor_info.get("files", []))
        if safetensor_info.get("files")
        else None,
        download_count=int_or_none(data.get("Downloads")),
        like_count=int_or_none(data.get("Stars")),
        tags=[],
        warnings=warnings,
        raw=payload,
    )


def search_modelscope_models(
    *,
    query: str,
    limit: int = 5,
    timeout: float = 5.0,
) -> list[ModelMetadata]:
    """Search ModelScope models when the query includes an owner/group context."""

    normalized_query = require_model_id("modelscope", query)
    owner, search_text = _owner_search_parts(normalized_query)
    if owner is None:
        return []

    page_size = max(1, min(limit * 4, 20))
    payload = put_json(
        "https://www.modelscope.cn/api/v1/models",
        payload={
            "Path": owner,
            "Search": search_text,
            "PageNumber": 1,
            "PageSize": page_size,
        },
        timeout=timeout,
    )
    if payload.get("Code") != 200:
        raise APIError(
            "ModelScope returned a non-success response.",
            details={"query": normalized_query, "payload_code": payload.get("Code")},
        )

    data = payload.get("Data")
    if not isinstance(data, dict):
        raise APIError(
            "ModelScope response did not include a Data object.",
            details={"query": normalized_query},
        )

    models = data.get("Models")
    if not isinstance(models, list):
        return []

    results: list[ModelMetadata] = []
    for item in models:
        if not isinstance(item, dict):
            continue
        metadata = _metadata_from_search_item(item)
        if metadata is None:
            continue
        results.append(metadata)
        if len(results) >= limit:
            break
    return results


def _metadata_from_search_item(item: dict[str, Any]) -> ModelMetadata | None:
    owner = string_or_none(item.get("Path"))
    name = string_or_none(item.get("Name"))
    backend_support = (
        item.get("BackendSupport", {})
        if isinstance(item.get("BackendSupport"), dict)
        else {}
    )
    model_id = string_or_none(backend_support.get("model_id"))
    if not model_id and owner and name:
        model_id = f"{owner}/{name}"
    if not model_id:
        return None

    backend_info = (
        backend_support.get("backend_info", {})
        if isinstance(backend_support.get("backend_info"), dict)
        else {}
    )
    safetensor_info = _extract_safetensor_info(item.get("ModelInfos"))
    tasks = _extract_task_names(item.get("Tasks"))
    if not tasks:
        tasks = string_list_or_empty(backend_info.get("deploy_task"))
    file_names = [
        file_item.get("name", "")
        for file_item in safetensor_info.get("files", [])
        if isinstance(file_item, dict)
    ]
    return ModelMetadata(
        source="modelscope",
        model_id=model_id,
        canonical_model_id=model_id,
        revision=string_or_none(item.get("Revision")),
        private=None,
        gated=None,
        license=string_or_none(item.get("License")),
        pipeline_tag=tasks[0] if tasks else None,
        source_url=f"https://modelscope.cn/models/{model_id}",
        tasks=tasks,
        architectures=string_list_or_empty(item.get("Architectures")),
        model_types=string_list_or_empty(item.get("ModelType")),
        libraries=dedupe(
            string_list_or_empty(item.get("Libraries"))
            + string_list_or_empty(item.get("Frameworks"))
        ),
        backend_candidates=_backend_candidates_from_backend_info(backend_info),
        tensor_types=string_list_or_empty(safetensor_info.get("tensor_type")),
        quantizations=derive_quantization_signals(
            " ".join(string_list_or_empty(item.get("ModelType"))),
            " ".join(file_names),
            " ".join(string_list_or_empty(safetensor_info.get("tensor_type"))),
        ),
        context_window=find_context_window(item),
        file_count=len(safetensor_info.get("files", []))
        if safetensor_info.get("files")
        else None,
        download_count=int_or_none(item.get("Downloads")),
        like_count=int_or_none(item.get("Stars")),
        tags=string_list_or_empty(item.get("Tags")),
        warnings=[],
        raw=item,
    )


def _owner_search_parts(query: str) -> tuple[str | None, str]:
    if "/" not in query:
        return None, query
    owner, _, model_query = query.partition("/")
    owner = owner.strip()
    model_query = model_query.strip()
    if not owner or not model_query:
        return None, query
    return owner, model_query


def _backend_candidates_from_backend_info(backend_info: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    for key, value in backend_info.items():
        if key == "deploy_task":
            continue
        if value:
            candidates.append(key)
    return dedupe(candidates)


def _extract_safetensor_info(model_infos: Any) -> dict[str, Any]:
    if not isinstance(model_infos, dict):
        return {}
    value = model_infos.get("safetensor")
    return value if isinstance(value, dict) else {}


def _safetensor_parameter_count(safetensor_info: dict[str, Any]) -> int | None:
    for key in ("parameter_count", "total_parameters", "model_size"):
        value = int_or_none(safetensor_info.get(key))
        if value is not None and value >= 0:
            return value
    return None


def _extract_task_names(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return dedupe(
        [
            name
            for item in value
            if isinstance(item, dict)
            if (name := string_or_none(item.get("Name"))) is not None
        ]
    )


def _build_model_info_url(*, model: str, revision: str | None) -> str:
    url = f"{_MODEL_INFO_BASE_URL}/{encoded_model_path(model)}"
    if revision:
        return f"{url}?{parse.urlencode({'Revision': revision})}"
    return url
