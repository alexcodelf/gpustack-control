"""Backend names and the available runtime verification scope."""

from __future__ import annotations


def runtime_verification_scope(backend: str | None) -> str | None:
    if canonicalize_backend_name(backend) == "vllm":
        return "explicit_vllm_backend_parameters_and_speculation"
    return None


_CANONICAL_DISPLAY_NAMES = {
    "custom": "Custom",
    "lmdeploy": "LMDeploy",
    "mindie": "MindIE",
    "ollama": "Ollama",
    "sglang": "SGLang",
    "tgi": "TGI",
    "vllm": "vLLM",
    "vox-box": "VoxBox",
}

_ALIASES = {
    "ascend-mindie": "mindie",
    "ascend_mindie": "mindie",
    "custom": "custom",
    "lmdeploy": "lmdeploy",
    "lmdeploy_turbomind": "lmdeploy",
    "mindie": "mindie",
    "ollama": "ollama",
    "sglang": "sglang",
    "text-generation-inference": "tgi",
    "tgi": "tgi",
    "vllm": "vllm",
    "vox-box": "vox-box",
    "vox_box": "vox-box",
    "voxbox": "vox-box",
}


def canonicalize_backend_name(value: str | None) -> str | None:
    """Map backend names from metadata and GPUStack into a stable canonical form."""

    if not value:
        return None
    lowered = value.strip().lower()
    if not lowered:
        return None
    return _ALIASES.get(lowered, lowered)


def display_backend_name(value: str | None) -> str | None:
    """Return a stable display label for a canonical or raw backend name."""

    canonical = canonicalize_backend_name(value)
    if canonical is None:
        return None
    return _CANONICAL_DISPLAY_NAMES.get(canonical, value)
