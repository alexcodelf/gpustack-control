"""Model source metadata fetchers."""

from __future__ import annotations

from ...core.errors import ValidationError
from .base import ModelMetadata
from .huggingface import fetch_huggingface_metadata, search_huggingface_models
from .local_path import fetch_local_path_metadata
from .modelscope import fetch_modelscope_metadata, search_modelscope_models


def fetch_model_metadata(
    *,
    source: str,
    model: str,
    revision: str | None = None,
    timeout: float = 10.0,
) -> ModelMetadata:
    """Fetch metadata from a supported model source."""

    normalized_source = source.strip().lower()
    if normalized_source == "huggingface":
        return fetch_huggingface_metadata(
            model=model, revision=revision, timeout=timeout
        )
    if normalized_source == "modelscope":
        return fetch_modelscope_metadata(
            model=model, revision=revision, timeout=timeout
        )
    if normalized_source == "local_path":
        return fetch_local_path_metadata(
            model=model, revision=revision, timeout=timeout
        )
    raise ValidationError(
        "Unsupported model source.",
        details={"source": source},
    )


__all__ = [
    "ModelMetadata",
    "fetch_huggingface_metadata",
    "fetch_local_path_metadata",
    "fetch_model_metadata",
    "fetch_modelscope_metadata",
    "search_huggingface_models",
    "search_modelscope_models",
]
