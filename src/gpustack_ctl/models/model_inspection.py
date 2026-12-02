"""Exact model-reference inspection and public profile normalization."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import APIError, DependencyError, ValidationError
from ..core.issues import render_issue
from ..core.redaction import scrub_log_text
from ..core.value_utils import int_or_none
from ..resources.catalog_reference import (
    find_catalog_model_set,
    list_catalog_specs,
    normalize_catalog_spec,
)
from .model_file_observation import model_file_path, model_file_ready, safe_model_file
from .model_resolution import split_candidate_id
from .sources import ModelMetadata, fetch_model_metadata

MetadataFetcher = Callable[..., ModelMetadata]
SOURCE_RESPONSE_SOURCES = frozenset({"huggingface", "modelscope"})


def inspect_model_profile(
    client: Any,
    *,
    candidate_id: str | None = None,
    local_path: str | None = None,
    include_source_response: bool = False,
    probe_remote: bool = False,
    metadata_fetcher: MetadataFetcher | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Inspect one exact candidate or explicit worker-visible local path."""

    if bool(candidate_id) == bool(local_path):
        raise ValidationError(
            "Model inspection requires exactly one of candidate_id or local_path.",
            details={"candidate_id": candidate_id, "local_path": local_path},
        )

    fetcher = metadata_fetcher or fetch_model_metadata
    if local_path is not None:
        _validate_source_response_request(
            source="local_path", include_source_response=include_source_response
        )
        metadata = fetcher(source="local_path", model=local_path)
        profile = _profile_payload(
            metadata,
            candidate_id=None,
            reference_kind="local_path",
            include_source_response=include_source_response,
        )
        profile["path_evidence"] = (
            inspect_local_path_visibility(client, local_path=local_path)
            if probe_remote
            else _unprobed_path_evidence(local_path)
        )
        return profile, list(profile["warnings"])

    source, native_id = split_candidate_id(candidate_id or "")
    _validate_source_response_request(
        source=source, include_source_response=include_source_response
    )
    if source == "catalog":
        profile = _inspect_catalog_model_set(client, native_id=native_id)
        return profile, list(profile["warnings"])

    metadata = fetcher(source=source, model=native_id)
    profile = _profile_payload(
        metadata,
        candidate_id=candidate_id,
        reference_kind="model",
        include_source_response=include_source_response,
    )
    return profile, list(profile["warnings"])


def inspect_local_path_visibility(client: Any, *, local_path: str) -> dict[str, Any]:
    """Compare control-machine evidence with read-only GPUStack model-file evidence."""

    path = Path(local_path)
    management = {
        "status": "supported" if path.exists() else "unknown",
        "exists": path.exists(),
        "kind": "file"
        if path.is_file()
        else "directory"
        if path.is_dir()
        else "unknown",
        "evidence": {
            "source": "management_host",
            "code": "path_observed" if path.exists() else "path_not_observed",
        },
    }
    if client is None:
        return _unprobed_path_evidence(local_path, management=management)

    adapter = adapt_client(client)
    try:
        items = adapter.list_items_json(
            "model_files",
            resource_name="model_files",
            paginate=True,
        )
    except DependencyError as exc:
        return _remote_path_evidence(
            management,
            server_status="unknown",
            worker_status="unknown",
            code="remote_probe_unavailable",
            details=exc.details,
        )
    except APIError as exc:
        status = (
            "forbidden"
            if exc.details.get("status_code") in {401, 403}
            else ("unsupported" if exc.details.get("status_code") == 404 else "unknown")
        )
        return _remote_path_evidence(
            management,
            server_status=status,
            worker_status="unknown",
            code=exc.code,
            details=exc.details,
        )
    except Exception as exc:
        return _remote_path_evidence(
            management,
            server_status="unknown",
            worker_status="unknown",
            code="remote_probe_failed",
            details={"reason": scrub_log_text(str(exc), preserve_url_locations=True)},
        )

    matches = [item for item in items if model_file_path(item) == local_path]
    if not matches:
        return _remote_path_evidence(
            management,
            server_status="supported",
            worker_status="unknown",
            code="path_not_listed",
            details={
                "path": scrub_log_text(local_path, preserve_url_locations=True),
                "observed_file_count": len(items),
            },
        )
    ready = [item for item in matches if model_file_ready(item)]
    worker_status = "supported" if ready else "unknown"
    return {
        "management_host": management,
        "server": {
            "status": "supported",
            "evidence": {
                "source": "gpu_stack_server",
                "code": "path_listed",
                "match_count": len(matches),
            },
        },
        "workers": {
            "status": worker_status,
            "evidence": [
                {
                    "source": "gpu_stack_worker",
                    "code": "path_ready" if ready else "path_not_ready",
                    "items": [safe_model_file(item) for item in (ready or matches)],
                }
            ],
        },
        "next_actions": []
        if ready
        else [
            "Wait for the model file to become ready or provide a worker-visible path.",
            "Do not treat management-host access as proof of Worker visibility.",
        ],
    }


def _unprobed_path_evidence(
    local_path: str, *, management: dict[str, Any] | None = None
) -> dict[str, Any]:
    if management is None:
        path = Path(local_path)
        management = {
            "status": "supported" if path.exists() else "unknown",
            "exists": path.exists(),
            "kind": "file"
            if path.is_file()
            else "directory"
            if path.is_dir()
            else "unknown",
            "evidence": {
                "source": "management_host",
                "code": "path_observed" if path.exists() else "path_not_observed",
            },
        }
    return _remote_path_evidence(
        management,
        server_status="unknown",
        worker_status="unknown",
        code="remote_probe_not_requested",
        details={"path": scrub_log_text(local_path, preserve_url_locations=True)},
    )


def _remote_path_evidence(
    management: dict[str, Any],
    *,
    server_status: str,
    worker_status: str,
    code: str,
    details: dict[str, Any],
) -> dict[str, Any]:
    return {
        "management_host": management,
        "server": {
            "status": server_status,
            "evidence": {
                "source": "gpu_stack_server",
                "code": code,
                "details": details,
            },
        },
        "workers": {
            "status": worker_status,
            "evidence": {
                "source": "gpu_stack_worker",
                "code": code,
                "details": details,
            },
        },
        "next_actions": [
            "Run models inspect --local-path <path> --probe-remote when GPUStack settings are available.",
            "Keep Worker visibility unknown until /v2/model-files reports the exact path as ready.",
        ],
    }


def _profile_payload(
    metadata: ModelMetadata,
    *,
    candidate_id: str | None,
    reference_kind: str,
    include_source_response: bool = False,
) -> dict[str, Any]:
    payload = metadata.to_profile_dict()
    if include_source_response:
        payload["source_response"] = metadata.to_source_response_dict()
    payload["candidate_id"] = candidate_id
    payload["reference_kind"] = reference_kind
    payload["inspection"] = {
        "basis": "source_metadata"
        if metadata.source in SOURCE_RESPONSE_SOURCES
        else "server_catalog"
        if metadata.source == "catalog"
        else "control_machine_metadata",
        "observed_at": datetime.now(UTC).isoformat(),
        "deployment_evaluated": False,
        "runtime_verified": False,
        "field_semantics": {
            "revision": "source_reported_not_deployment_pin",
            "backend_candidates": "source_hints_not_server_compatibility",
            "quantizations": "source_text_hints_not_weight_validation",
            "weight_bytes": "listed_weight_file_sizes_not_runtime_memory",
            "context_window": "unambiguous_declared_text_limit_not_runtime_limit",
            "gated": "source_access_policy_not_server_credential_access",
        },
    }
    return payload


def _validate_source_response_request(
    *, source: str, include_source_response: bool
) -> None:
    if not include_source_response or source in SOURCE_RESPONSE_SOURCES:
        return
    raise ValidationError(
        "Source response inspection is available only for Hugging Face or ModelScope references.",
        details={
            "source": source,
            "supported_sources": sorted(SOURCE_RESPONSE_SOURCES),
        },
    )


def _inspect_catalog_model_set(client: Any, *, native_id: str) -> dict[str, Any]:
    model_set_id = int_or_none(native_id, coerce=True)
    if model_set_id is None:
        raise ValidationError(
            "Catalog candidate id must contain an integer model-set id.",
            details={"candidate_id": f"catalog:{native_id}"},
        )

    adapter = adapt_client(client)
    model_set = find_catalog_model_set(adapter, model_set_id)
    if model_set is None:
        raise ValidationError(
            "Catalog model set was not found.",
            details={"model_set_id": model_set_id},
        )

    model_set_name = model_set.get("name")
    if model_set_name is None:
        raise ValidationError(
            "Catalog model set is missing a name.",
            details={"model_set_id": model_set_id},
        )
    specs = list_catalog_specs(adapter, model_set_id)
    catalog_warning = render_issue(
        "catalog_model_set_not_executable",
        "A catalog candidate is a GPUStack model set; planning must select one executable spec.",
        details={"model_set_id": model_set_id, "spec_count": len(specs)},
    )
    metadata = ModelMetadata(
        source="catalog",
        model_id=str(model_set_id),
        canonical_model_id=model_set_name,
        revision=None,
        private=None,
        gated=None,
        license=None,
        pipeline_tag=None,
        warnings=[catalog_warning],
    )
    profile = _profile_payload(
        metadata,
        candidate_id=f"catalog:{model_set_id}",
        reference_kind="catalog_model_set",
    )
    profile["catalog_model_set"] = {"id": model_set_id, "name": model_set_name}
    profile["available_specs"] = [
        projected
        for spec in specs
        if (projected := normalize_catalog_spec(spec)) is not None
    ]
    return profile
