"""Relate cached model files to the deployments that still reference them.

A stopped deployment keeps its downloaded weights. Without this relation an
operator can see total disk use but not which files are safe to retire, so the
listing alone cannot answer the question the cache actually raises.
"""

from __future__ import annotations

import os
from pathlib import PurePosixPath
from typing import Any

from ..core.redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
    scrub_log_text,
)
from ..core.value_utils import (
    get_field,
    jsonable,
    string_or_none,
)

MODEL_SCOPE_MARKER = "cache/model_scope/"
HUGGINGFACE_MARKER = "cache/huggingface/"


def _redact_public_name(value: Any) -> str | None:
    text = string_or_none(value, coerce=True, allow_enum=True)
    if text is None:
        return None
    return scrub_log_text(text, preserve_url_locations=True)


def _scrub_file_item(item: Any) -> dict[str, Any]:
    raw = jsonable(item)
    if not isinstance(raw, dict):
        return {}
    cleaned = redact_sensitive_fields(raw)
    cleaned = redact_url_credentials(cleaned, preserve_locations=True)
    cleaned = scrub_inline_secrets(cleaned, preserve_url_locations=True)
    return cleaned if isinstance(cleaned, dict) else {}


def _repository_of_file(item: Any) -> tuple[str | None, str | None]:
    """Return (source, repository) declared by one model-file record.

    The Server reports the repository identity as its own field per source, so
    that is the primary source. Parsing the cache path remains only as a fallback
    for a record that omits it, and never overrides an explicit field.
    """
    source = string_or_none(get_field(item, "source"))
    if source == "model_scope":
        declared = string_or_none(get_field(item, "model_scope_model_id"))
        if declared:
            return "model_scope", declared
    elif source == "huggingface":
        declared = string_or_none(get_field(item, "huggingface_repo_id"))
        if declared:
            return "huggingface", declared
    return _repository_of_path(string_or_none(get_field(item, "path")))


def _repository_of_path(path: str | None) -> tuple[str | None, str | None]:
    """Fallback: recover (source, repository) from a recognised cache path."""
    if not path:
        return None, None
    for marker, source in (
        (MODEL_SCOPE_MARKER, "model_scope"),
        (HUGGINGFACE_MARKER, "huggingface"),
    ):
        index = path.find(marker)
        if index == -1:
            continue
        remainder = path[index + len(marker) :].strip("/")
        return source, remainder or None
    return None, None


def _model_repository(model: Any) -> tuple[str | None, str | None]:
    """Return (source, repository) declared by one model record."""
    source = string_or_none(get_field(model, "source"))
    if source == "model_scope":
        return "model_scope", string_or_none(get_field(model, "model_scope_model_id"))
    if source == "huggingface":
        return "huggingface", string_or_none(get_field(model, "huggingface_repo_id"))
    if source == "local_path":
        return source, string_or_none(get_field(model, "local_path"))
    return source, None


def _lexical_path(value: str) -> str:
    """Collapse `.` and `..` without touching the filesystem."""

    return PurePosixPath(os.path.normpath(value)).as_posix()


def _identity_ambiguous(path: str, candidates: list[str]) -> bool:
    """True when string inequality cannot settle file identity."""

    for raw in (path, *candidates):
        if ".." in PurePosixPath(raw).parts or "/./" in raw:
            return True
    return False


def _local_reference(model: Any, file: Any) -> bool | None:
    """Return whether this local-path model uses the file, or None if unprovable.

    A disjoint path is False: it proves this model does not use the file, so one
    unrelated local model must not make every other file's reference unknown.
    """
    path = string_or_none(get_field(model, "local_path"))
    candidates = [
        candidate
        for candidate in (
            get_field(file, "path"),
            get_field(file, "local_path"),
            *(get_field(file, "resolved_paths") or []),
        )
        if isinstance(candidate, str) and candidate
    ]
    if not path:
        return None
    # No recorded location proves nothing about this model's placement.
    if not candidates:
        return None
    normalized_model = _lexical_path(path)
    normalized_candidates = [_lexical_path(item) for item in candidates]
    if any(
        normalized_model == candidate
        or PurePosixPath(normalized_model).is_relative_to(candidate)
        or PurePosixPath(candidate).is_relative_to(normalized_model)
        for candidate in normalized_candidates
    ):
        pass
    elif _identity_ambiguous(path, candidates):
        # `..` or a symlink-looking alias can make two different strings name
        # the same file. Report unknown rather than claiming no reference.
        return None
    else:
        return False
    selector = get_field(model, "worker_selector") or {}
    worker = get_field(file, "worker_name")
    if not worker or not isinstance(selector, dict) or set(selector) != {"worker-name"}:
        return None
    return selector["worker-name"] == worker


def summarise_file_usage(
    files: list[Any],
    models: list[Any] | None,
) -> list[dict[str, Any]]:
    """Add visible model references without removing file identity or inventing absence."""
    index: dict[tuple[str, str], list[dict[str, Any]]] = {}
    local_models = [
        model for model in models or [] if get_field(model, "source") == "local_path"
    ]
    unmatched_models = any(
        (not all(_model_repository(model)) and model not in local_models)
        or bool(get_field(model, "roles"))
        or bool(get_field(model, "lora_list"))
        or bool(get_field(get_field(model, "speculative_config"), "draft_model"))
        for model in models or []
    )
    for model in models or []:
        source, repository = _model_repository(model)
        if source == "local_path" or not source or not repository:
            continue
        index.setdefault((source, repository), []).append(
            {
                "id": get_field(model, "id"),
                "name": _redact_public_name(get_field(model, "name")),
                "replicas": get_field(model, "replicas"),
                "ready_replicas": get_field(model, "ready_replicas"),
            }
        )

    annotated: list[dict[str, Any]] = []
    for item in files:
        source, repository = _repository_of_file(item)
        referenced_by = (
            list(index.get((source, repository), [])) if source and repository else []
        )
        unknown = (
            models is None
            or unmatched_models
            or (
                not (source and repository)
                and get_field(item, "source") != "local_path"
            )
        )
        for model in local_models:
            matched = _local_reference(model, item)
            if matched is None:
                unknown = True
            elif matched:
                referenced_by.append(
                    {
                        "id": get_field(model, "id"),
                        "name": _redact_public_name(get_field(model, "name")),
                        "replicas": get_field(model, "replicas"),
                        "ready_replicas": get_field(model, "ready_replicas"),
                    }
                )
        if any(type(model.get("replicas")) is not int for model in referenced_by):
            unknown = True
        safe_repository = (
            scrub_log_text(repository, preserve_url_locations=True)
            if repository
            else repository
        )
        safe_item = _scrub_file_item(item)
        safe_source = safe_item.get("source") or (
            scrub_log_text(source, preserve_url_locations=True) if source else source
        )
        annotated.append(
            {
                **safe_item,
                "source": safe_source,
                "repository": safe_repository,
                "reference_status": "unknown" if unknown else "observed",
                "referenced_by": referenced_by,
                "referenced_model_count": None if unknown else len(referenced_by),
                "active_reference_count": None
                if unknown
                else sum(1 for model in referenced_by if (model["replicas"] or 0) > 0),
            }
        )
    return annotated


def summarise_disk_use(annotated: list[dict[str, Any]]) -> dict[str, Any]:
    """Total size by reference state, so an unused weight stays visible."""
    total = 0
    unreferenced = 0
    inactive = 0
    unknown = 0
    for entry in annotated:
        size = entry.get("size") or 0
        if type(size) is not int or size < 0:
            continue
        total += size
        if entry.get("reference_status") == "unknown":
            unknown += size
        elif entry["referenced_model_count"] == 0:
            unreferenced += size
        elif entry["active_reference_count"] == 0:
            inactive += size
    return {
        "total_bytes": total,
        "unreferenced_bytes": unreferenced,
        "inactive_reference_bytes": inactive,
        "unknown_reference_bytes": unknown,
        "scope": "returned_records_only",
        "note": (
            "Sizes cover returned records only, not filesystem usage or reclaimable space. "
            "Reference counts concern visible models; unknown is not zero. An unreferenced file is "
            "not authorisation to delete it; confirm the target and disk state first."
        ),
    }
