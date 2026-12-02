"""GPUStack Catalog identity, spec retrieval, and public normalization."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ..core.errors import APIError
from ..core.value_utils import (
    get_field,
    int_or_none,
    jsonable,
    string_list_or_empty,
    string_or_none,
)
from .backends import canonicalize_backend_name, display_backend_name

CATALOG_PAGE_SIZE = 200
CATALOG_MAX_PAGES = 50
CATALOG_OPTIONAL_MODEL_CREATE_FIELDS = (
    "backend_version",
    "env",
    "speculative_config",
)
CATALOG_SPECULATIVE_CONFIG_FIELDS = frozenset(
    {
        "enabled",
        "algorithm",
        "draft_model",
        "num_draft_tokens",
        "ngram_min_match_length",
        "ngram_max_match_length",
    }
)
CATALOG_SPECULATIVE_ALGORITHMS = frozenset({"eagle3", "mtp", "ngram"})


def find_catalog_model_set(adapter: Any, model_set_id: int) -> dict[str, Any] | None:
    """Return the exact Catalog model-set identity from bounded list pages."""

    for items in _iter_catalog_pages(
        adapter,
        "/model-sets",
        resource_name="model sets",
        error_details={"model_set_id": model_set_id},
    ):
        for item in items:
            if int_or_none(get_field(item, "id"), coerce=True) == model_set_id:
                return {
                    "id": model_set_id,
                    "name": string_or_none(get_field(item, "name"), coerce=True),
                }
    return None


def list_catalog_specs(
    adapter: Any,
    model_set_id: int,
    *,
    cluster_id: int | None = None,
) -> list[Any]:
    """Return all Catalog specs from the single unsliced upstream page."""

    params = {"cluster_id": cluster_id} if cluster_id is not None else None
    try:
        # Upstream v2.3.1 returns all matching specs unsliced on page 1 while
        # setting totalPage from count/perPage, so fetch a single page only.
        payload = adapter.get_json(
            f"/model-sets/{model_set_id}/specs",
            params=params,
        )
        return adapter.extract_items(payload, "model set specs")
    except APIError as exc:
        if exc.code == "remote_not_found":
            return []
        raise


def normalize_catalog_spec(spec: Any) -> dict[str, Any] | None:
    """Project one executable catalog spec into the stable public shape."""

    source = _catalog_source(spec)
    model = _catalog_model(spec, source=source) if source else None
    if source is None or model is None:
        return None

    raw_backend = string_or_none(get_field(spec, "backend"), coerce=True)
    backend = display_backend_name(canonicalize_backend_name(raw_backend))
    create_field_source: dict[str, Any] = {
        "backend_parameters": string_list_or_empty(
            get_field(spec, "backend_parameters")
        )
    }
    for field in CATALOG_OPTIONAL_MODEL_CREATE_FIELDS:
        value = get_field(spec, field)
        if value is not None:
            create_field_source[field] = jsonable(value)
    try:
        create_fields = project_catalog_model_create_fields(create_field_source)
    except ValueError:
        return None

    return {
        "source": source,
        "model": model,
        "mode": string_or_none(get_field(spec, "mode"), coerce=True) or "standard",
        "quantization": string_or_none(get_field(spec, "quantization"), coerce=True),
        "backend": backend,
        **create_fields,
        "gpu_filters": _dict_or_empty(get_field(spec, "gpu_filters")),
    }


def project_catalog_model_create_fields(spec: Any) -> dict[str, Any]:
    """Return the explicit Catalog fields that may reach ``ModelCreate``.

    ``ValueError`` carries the invalid field name so plan validation can map it
    to the stable structured error contract.
    """

    projected: dict[str, Any] = {}

    backend_parameters = get_field(spec, "backend_parameters")
    if backend_parameters is not None:
        if not isinstance(backend_parameters, list) or not all(
            isinstance(item, str) for item in backend_parameters
        ):
            raise ValueError("backend_parameters")
        projected["backend_parameters"] = list(backend_parameters)

    backend_version = get_field(spec, "backend_version")
    if backend_version is not None:
        if not isinstance(backend_version, str) or not backend_version.strip():
            raise ValueError("backend_version")
        projected["backend_version"] = backend_version

    env = get_field(spec, "env")
    if env is not None:
        if not isinstance(env, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in env.items()
        ):
            raise ValueError("env")
        projected["env"] = dict(env)

    speculative_config = get_field(spec, "speculative_config")
    if speculative_config is not None:
        projected["speculative_config"] = _validate_speculative_config(
            speculative_config
        )

    return projected


def _validate_speculative_config(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("speculative_config")
    if set(value) - CATALOG_SPECULATIVE_CONFIG_FIELDS:
        raise ValueError("speculative_config")

    enabled = value.get("enabled")
    if "enabled" in value and not isinstance(enabled, bool):
        raise ValueError("speculative_config")

    algorithm = value.get("algorithm")
    if algorithm is not None and algorithm not in CATALOG_SPECULATIVE_ALGORITHMS:
        raise ValueError("speculative_config")

    draft_model = value.get("draft_model")
    if draft_model is not None and not isinstance(draft_model, str):
        raise ValueError("speculative_config")

    for field in (
        "num_draft_tokens",
        "ngram_min_match_length",
        "ngram_max_match_length",
    ):
        item = value.get(field)
        if item is not None and (not isinstance(item, int) or isinstance(item, bool)):
            raise ValueError("speculative_config")

    return dict(value)


def _iter_catalog_pages(
    adapter: Any,
    path: str,
    *,
    resource_name: str,
    params: dict[str, Any] | None = None,
    error_details: dict[str, Any] | None = None,
) -> Iterator[list[Any]]:
    base_params = dict(params or {})
    for page in range(1, CATALOG_MAX_PAGES + 1):
        request_params = {
            **base_params,
            "page": page,
            "perPage": CATALOG_PAGE_SIZE,
        }
        payload = adapter.get_json(path, params=request_params)
        items = adapter.extract_items(payload, resource_name)
        yield items

        total_pages = _total_pages(payload)
        if total_pages is not None:
            if page >= total_pages:
                return
        elif len(items) < CATALOG_PAGE_SIZE:
            return

    raise APIError(
        "GPUStack Catalog pagination exceeded the safety limit.",
        details={
            "path": path,
            "page_size": CATALOG_PAGE_SIZE,
            "max_pages": CATALOG_MAX_PAGES,
            **(error_details or {}),
        },
    )


def _total_pages(payload: dict[str, Any]) -> int | None:
    pagination = get_field(payload, "pagination")
    total_pages = int_or_none(get_field(pagination, "totalPage"), coerce=True)
    return total_pages if total_pages is not None and total_pages >= 0 else None


def _catalog_source(spec: Any) -> str | None:
    source = string_or_none(get_field(spec, "source"), coerce=True)
    if source in {"huggingface", "hugging_face"}:
        return "huggingface"
    if source in {"modelscope", "model_scope"}:
        return "modelscope"
    if source == "local_path":
        return source
    if string_or_none(get_field(spec, "huggingface_repo_id"), coerce=True):
        return "huggingface"
    if string_or_none(get_field(spec, "model_scope_model_id"), coerce=True):
        return "modelscope"
    if string_or_none(get_field(spec, "local_path"), coerce=True):
        return "local_path"
    return None


def _catalog_model(spec: Any, *, source: str) -> str | None:
    fields = {
        "huggingface": "huggingface_repo_id",
        "modelscope": "model_scope_model_id",
        "local_path": "local_path",
    }
    return string_or_none(get_field(spec, fields[source]), coerce=True)


def _dict_or_empty(value: Any) -> dict[str, Any]:
    payload = jsonable(value)
    return payload if isinstance(payload, dict) else {}
