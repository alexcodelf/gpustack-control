"""Local-path model metadata fetcher for control-machine planning."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ...core.errors import ValidationError
from ...core.issues import render_issue
from ...core.value_utils import string_list_or_empty
from .base import (
    ModelMetadata,
    dedupe,
    derive_backend_candidates,
    derive_quantization_signals,
    find_context_window,
    find_nested_key,
    require_model_id,
)

_GGUF_SUFFIX = ".gguf"
_WEIGHT_FILE_SUFFIXES = (
    ".gguf",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
)
_MAX_LOCAL_PATH_SCAN_DEPTH = 4
_MAX_LOCAL_PATH_SCAN_ENTRIES = 1000
_MAX_LOCAL_PATH_FILE_NAMES = 200


def fetch_local_path_metadata(
    *,
    model: str,
    revision: str | None = None,
    timeout: float = 10.0,
) -> ModelMetadata:
    """Inspect a local_path source without assuming the control machine sees worker files."""

    del timeout
    model_path = require_model_id("local_path", model)
    if revision:
        raise ValidationError(
            "local_path source does not support revision selection.",
            details={"source": "local_path", "revision": revision},
        )

    path = Path(model_path)
    if not path.is_absolute():
        raise ValidationError(
            "local_path model identifier must be an absolute path.",
            details={"source": "local_path", "model": model_path},
        )

    warnings: list[dict[str, Any]] = []
    raw: dict[str, Any] = {
        "local_path": model_path,
        "observed_locally": False,
        "path_kind": "unobserved",
    }
    metadata = _empty_metadata(model_path)
    metadata["quantizations"] = _quantizations_from_path(path)
    metadata["backend_candidates"] = _backend_candidates_from_quantizations(
        metadata["quantizations"]
    )
    metadata["pipeline_tag"] = _infer_pipeline_tag(
        architectures=[],
        model_types=[],
        quantizations=metadata["quantizations"],
    )
    metadata["tasks"] = _infer_tasks(
        pipeline_tag=metadata["pipeline_tag"],
        architectures=[],
        model_types=[],
    )

    if not path.exists():
        warnings.append(
            render_issue(
                "local_path_not_observable_from_control_machine",
                "The local_path is not visible on the control machine; GPUStack may still resolve it from the server or workers.",
                details={"local_path": model_path},
            )
        )
        warnings.append(
            render_issue(
                "local_path_metadata_sparse",
                "Only sparse metadata could be inferred from the local_path string; review backend and cluster selection before apply.",
                details={"local_path": model_path, "path_kind": "unobserved"},
            )
        )
        return _build_model_metadata(
            path=path,
            metadata=metadata,
            raw=raw,
            warnings=warnings,
        )

    raw["observed_locally"] = True
    if path.is_file():
        raw["path_kind"] = "file"
        if path.suffix.lower() != _GGUF_SUFFIX:
            raise ValidationError(
                "local_path file inputs must point to a .gguf file. Use the containing model directory for non-GGUF local models.",
                details={"source": "local_path", "model": model_path},
            )

        metadata["file_count"] = 1
        try:
            metadata["weight_bytes"] = path.stat().st_size
        except OSError:
            metadata["weight_bytes"] = None
        _apply_config_metadata(
            metadata,
            _load_optional_config(
                path.parent / "config.json", warnings=warnings, local_path=model_path
            ),
        )
        if _metadata_is_sparse(metadata):
            warnings.append(
                render_issue(
                    "local_path_metadata_sparse",
                    "Observed a GGUF file locally, but companion metadata was limited; review the generated plan before apply.",
                    details={"local_path": model_path, "path_kind": "file"},
                )
            )
        return _build_model_metadata(
            path=path,
            metadata=metadata,
            raw=raw,
            warnings=warnings,
        )

    if not path.is_dir():
        raise ValidationError(
            "local_path must resolve to a regular file or directory when it is visible locally.",
            details={"source": "local_path", "model": model_path},
        )

    raw["path_kind"] = "directory"
    file_names, scan_info = _collect_file_names(path)
    raw["scan"] = scan_info
    if scan_info["truncated"]:
        warnings.append(
            render_issue(
                "local_path_scan_truncated",
                "Local model directory inspection was truncated to keep planning bounded; metadata may be partial.",
                details={
                    "local_path": model_path,
                    "max_depth": scan_info["max_depth"],
                    "max_entries": scan_info["max_entries"],
                    "max_file_names": scan_info["max_file_names"],
                    "scanned_entries": scan_info["scanned_entries"],
                    "observed_file_names": len(file_names),
                },
            )
        )
    metadata["file_count"] = len(file_names) or None
    metadata["weight_bytes"] = (
        scan_info["weight_bytes"] if not scan_info["truncated"] else None
    )
    metadata["quantizations"] = dedupe(
        metadata["quantizations"] + derive_quantization_signals(*file_names)
    )
    metadata["backend_candidates"] = _backend_candidates_from_quantizations(
        metadata["quantizations"]
    )
    metadata["libraries"] = _libraries_from_file_names(file_names)

    config_payload = _load_optional_config(
        path / "config.json", warnings=warnings, local_path=model_path
    )
    if config_payload:
        _apply_config_metadata(metadata, config_payload)
    else:
        warnings.append(
            render_issue(
                "local_path_directory_missing_config",
                "The local model directory did not expose a readable config.json; planner confidence is reduced.",
                details={"local_path": model_path},
            )
        )

    metadata["backend_candidates"] = dedupe(
        metadata["backend_candidates"]
        + derive_backend_candidates(
            json.dumps(config_payload, ensure_ascii=True, sort_keys=True)
            if config_payload
            else "",
            " ".join(file_names),
            " ".join(metadata["libraries"]),
        )
    )
    if _metadata_is_sparse(metadata):
        warnings.append(
            render_issue(
                "local_path_metadata_sparse",
                "Only partial metadata could be inferred from the local model directory; review the generated plan before apply.",
                details={"local_path": model_path, "path_kind": "directory"},
            )
        )

    return _build_model_metadata(
        path=path,
        metadata=metadata,
        raw=raw,
        warnings=warnings,
    )


def _empty_metadata(model_path: str) -> dict[str, Any]:
    return {
        "pipeline_tag": None,
        "tasks": [],
        "architectures": [],
        "model_types": [],
        "libraries": [],
        "backend_candidates": [],
        "tensor_types": [],
        "quantizations": [],
        "context_window": None,
        "file_count": None,
        "weight_bytes": None,
    }


def _build_model_metadata(
    *,
    path: Path,
    metadata: dict[str, Any],
    raw: dict[str, Any],
    warnings: list[dict[str, Any]],
) -> ModelMetadata:
    return ModelMetadata(
        source="local_path",
        model_id=str(path),
        canonical_model_id=_canonical_local_model_id(path),
        revision=None,
        private=None,
        gated=None,
        license=None,
        pipeline_tag=metadata["pipeline_tag"],
        source_url=None,
        parameter_count=None,
        weight_bytes=metadata["weight_bytes"],
        dtypes=metadata["tensor_types"],
        tasks=metadata["tasks"],
        architectures=metadata["architectures"],
        model_types=metadata["model_types"],
        libraries=metadata["libraries"],
        backend_candidates=metadata["backend_candidates"],
        tensor_types=metadata["tensor_types"],
        quantizations=metadata["quantizations"],
        context_window=metadata["context_window"],
        file_count=metadata["file_count"],
        download_count=None,
        like_count=None,
        tags=[],
        warnings=warnings,
        raw=raw,
    )


def _canonical_local_model_id(path: Path) -> str:
    leaf = path.stem if path.suffix.lower() == _GGUF_SUFFIX else path.name
    normalized = leaf.strip() or "model"
    return f"local/{normalized}"


def _quantizations_from_path(path: Path) -> list[str]:
    if path.suffix.lower() == _GGUF_SUFFIX:
        return ["gguf"]
    return []


def _backend_candidates_from_quantizations(quantizations: list[str]) -> list[str]:
    if any(item.lower() == "gguf" for item in quantizations):
        return ["custom"]
    return []


def _collect_file_names(path: Path) -> tuple[list[str], dict[str, Any]]:
    file_names: list[str] = []
    scanned_entries = 0
    truncated = False
    weight_bytes = 0
    weight_size_complete = True
    allowed_suffixes = (*_WEIGHT_FILE_SUFFIXES, ".json")
    try:
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames.sort()
            filenames.sort()
            scanned_entries += len(dirnames)
            if scanned_entries > _MAX_LOCAL_PATH_SCAN_ENTRIES:
                truncated = True
                dirnames.clear()
                break
            current = Path(dirpath)
            try:
                relative = current.relative_to(path)
                depth = 0 if str(relative) == "." else len(relative.parts)
            except ValueError:
                depth = 0
            if depth >= _MAX_LOCAL_PATH_SCAN_DEPTH:
                if dirnames:
                    truncated = True
                dirnames.clear()

            for filename in filenames:
                scanned_entries += 1
                if scanned_entries > _MAX_LOCAL_PATH_SCAN_ENTRIES:
                    truncated = True
                    dirnames.clear()
                    break
                if Path(filename).suffix.lower() in allowed_suffixes:
                    file_names.append(filename)
                    if Path(filename).suffix.lower() in _WEIGHT_FILE_SUFFIXES:
                        try:
                            weight_bytes += (current / filename).stat().st_size
                        except OSError:
                            weight_size_complete = False
                    if len(file_names) >= _MAX_LOCAL_PATH_FILE_NAMES:
                        truncated = True
                        dirnames.clear()
                        break
            if truncated and (
                scanned_entries > _MAX_LOCAL_PATH_SCAN_ENTRIES
                or len(file_names) >= _MAX_LOCAL_PATH_FILE_NAMES
            ):
                break
    except OSError:
        return [], _scan_info(
            scanned_entries=scanned_entries,
            truncated=True,
            weight_bytes=None,
        )
    return sorted(file_names), _scan_info(
        scanned_entries=scanned_entries,
        truncated=truncated,
        weight_bytes=weight_bytes if weight_size_complete and weight_bytes else None,
    )


def _scan_info(
    *, scanned_entries: int, truncated: bool, weight_bytes: int | None
) -> dict[str, Any]:
    return {
        "scanned_entries": scanned_entries,
        "truncated": truncated,
        "max_depth": _MAX_LOCAL_PATH_SCAN_DEPTH,
        "max_entries": _MAX_LOCAL_PATH_SCAN_ENTRIES,
        "max_file_names": _MAX_LOCAL_PATH_FILE_NAMES,
        "weight_bytes": weight_bytes,
    }


def _load_optional_config(
    config_path: Path,
    *,
    warnings: list[dict[str, Any]],
    local_path: str,
) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except OSError:
        warnings.append(
            render_issue(
                "local_path_config_unreadable",
                "config.json exists for the local_path but could not be read from the control machine.",
                details={"local_path": local_path, "config_path": str(config_path)},
            )
        )
        return {}
    except json.JSONDecodeError:
        warnings.append(
            render_issue(
                "local_path_config_invalid_json",
                "config.json exists for the local_path but is not valid JSON.",
                details={"local_path": local_path, "config_path": str(config_path)},
            )
        )
        return {}

    if not isinstance(payload, dict):
        warnings.append(
            render_issue(
                "local_path_config_invalid_json",
                "config.json exists for the local_path but does not decode to a JSON object.",
                details={"local_path": local_path, "config_path": str(config_path)},
            )
        )
        return {}
    return payload


def _apply_config_metadata(metadata: dict[str, Any], config: dict[str, Any]) -> None:
    if not config:
        metadata["pipeline_tag"] = metadata["pipeline_tag"] or _infer_pipeline_tag(
            architectures=metadata["architectures"],
            model_types=metadata["model_types"],
            quantizations=metadata["quantizations"],
        )
        metadata["tasks"] = metadata["tasks"] or _infer_tasks(
            pipeline_tag=metadata["pipeline_tag"],
            architectures=metadata["architectures"],
            model_types=metadata["model_types"],
        )
        return

    metadata["architectures"] = dedupe(
        metadata["architectures"] + string_list_or_empty(config.get("architectures"))
    )
    metadata["model_types"] = dedupe(
        metadata["model_types"] + string_list_or_empty(config.get("model_type"))
    )
    metadata["context_window"] = metadata["context_window"] or find_context_window(
        config
    )
    metadata["tensor_types"] = dedupe(
        metadata["tensor_types"] + _extract_tensor_types(config)
    )
    metadata["quantizations"] = dedupe(
        metadata["quantizations"]
        + derive_quantization_signals(
            json.dumps(config, ensure_ascii=True, sort_keys=True)
        )
    )
    if config:
        metadata["libraries"] = dedupe(metadata["libraries"] + ["transformers"])
    metadata["backend_candidates"] = dedupe(
        metadata["backend_candidates"]
        + _backend_candidates_from_quantizations(metadata["quantizations"])
    )
    metadata["pipeline_tag"] = metadata["pipeline_tag"] or _infer_pipeline_tag(
        architectures=metadata["architectures"],
        model_types=metadata["model_types"],
        quantizations=metadata["quantizations"],
    )
    metadata["tasks"] = metadata["tasks"] or _infer_tasks(
        pipeline_tag=metadata["pipeline_tag"],
        architectures=metadata["architectures"],
        model_types=metadata["model_types"],
    )


def _extract_tensor_types(config: dict[str, Any]) -> list[str]:
    result: list[str] = []
    for key in ("torch_dtype", "dtype"):
        value = find_nested_key(config, key)
        normalized = _normalize_tensor_type(value)
        if normalized is not None:
            result.append(normalized)
    return dedupe(result)


def _normalize_tensor_type(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    lowered = value.strip().lower()
    aliases = {
        "bfloat16": "BF16",
        "float16": "FP16",
        "float32": "FP32",
        "fp16": "FP16",
        "fp32": "FP32",
        "bf16": "BF16",
        "fp8": "FP8",
    }
    return aliases.get(lowered, value.strip().upper())


def _libraries_from_file_names(file_names: list[str]) -> list[str]:
    libraries: list[str] = []
    if any(name.endswith(".safetensors") for name in file_names):
        libraries.append("safetensors")
    if any(name.endswith(".gguf") for name in file_names):
        libraries.append("gguf")
    return libraries


def _infer_pipeline_tag(
    *,
    architectures: list[str],
    model_types: list[str],
    quantizations: list[str],
) -> str | None:
    signals = " ".join(architectures + model_types + quantizations).lower()
    if "causallm" in signals or "text-generation" in signals or "gguf" in signals:
        return "text-generation"
    if "embedding" in signals or "feature-extraction" in signals:
        return "feature-extraction"
    return None


def _infer_tasks(
    *,
    pipeline_tag: str | None,
    architectures: list[str],
    model_types: list[str],
) -> list[str]:
    if pipeline_tag:
        return [pipeline_tag]
    signals = " ".join(architectures + model_types).lower()
    if "causallm" in signals:
        return ["text-generation"]
    if "embedding" in signals:
        return ["feature-extraction"]
    return []


def _metadata_is_sparse(metadata: dict[str, Any]) -> bool:
    return not any(
        (
            metadata["pipeline_tag"],
            metadata["architectures"],
            metadata["model_types"],
            metadata["context_window"],
            metadata["tensor_types"],
        )
    )
