"""Model source metadata fetchers."""

from __future__ import annotations

from ...core.errors import ValidationError
from . import base as _b

ModelMetadata = _b.ModelMetadata
fetch_huggingface_metadata = _b.fetch_huggingface_metadata
fetch_local_path_metadata = _b.fetch_local_path_metadata
fetch_modelscope_metadata = _b.fetch_modelscope_metadata
search_huggingface_models = _b.search_huggingface_models
search_modelscope_models = _b.search_modelscope_models
_ALL_S = "ModelMetadata fetch_huggingface_metadata fetch_local_path_metadata fetch_model_metadata fetch_modelscope_metadata search_huggingface_models search_modelscope_models"
__all__ = _ALL_S.split()


def fetch_model_metadata(*, source, model, revision=None, timeout=10.0):
    """Fetch metadata from a supported model source."""
    if (s := source.strip().lower()) in {"huggingface", "modelscope", "local_path"}:
        fn = globals()[f"fetch_{s}_metadata"]
        return fn(model=model, revision=revision, timeout=timeout)
    raise ValidationError("Unsupported model source.", details={"source": source})
