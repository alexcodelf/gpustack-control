"""Read-only GPUStack capability discovery."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.api_surface import public_api_surface
from ..core.errors import APIError, DependencyError, ValidationError
from ..core.issues import pinned_key_organization_mismatch_warning
from ..core.redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)
from ..core.value_utils import (
    get_field,
    int_or_none,
    jsonable,
    string_or_none,
)
from ..models.configuration_schema import writable_schema_properties
from ..models.model_update_payload import (
    MODEL_UPDATE_PROTECTED_FIELDS,
    MODEL_UPDATE_SCHEMA,
)
from ..models.model_update_schema import (
    field_schema,
    is_read_only,
    model_update_properties,
)
from .inference_backend_management import _is_clean_param_list
from .worker_management import _public_worker

KNOWN_MODEL_SOURCES = {
    "catalog",
    "huggingface",
    "modelscope",
    "model_scope",
    "local_path",
}

_LEGACY_COLLECTION_SPECS: tuple[tuple[str, str], ...] = (
    ("clusters", "clusters"),
    ("workers", "workers"),
    ("inference_backends", "inference_backends"),
    ("models", "models"),
    ("model_files", "model_files"),
    ("model_routes", "model_routes"),
    ("api_keys", "api_keys"),
)

_V23_LIST_COLLECTION_SPECS: tuple[tuple[str, str, str], ...] = (
    ("model_providers", "model providers", "/v2/model-providers"),
    ("benchmarks", "benchmarks", "/v2/benchmarks"),
    ("cache_services", "cache services", "/v2/cache-services"),
    ("cache_providers", "cache providers", "/v2/cache-providers"),
    (
        "cache_service_instances",
        "cache service instances",
        "/v2/cache-service-instances",
    ),
    ("gpu_devices", "gpu devices", "/v2/gpu-devices"),
    ("pd_modes", "pd modes", "/v2/pd-modes"),
    ("draft_models", "draft models", "/v2/draft-models"),
    ("model_sets", "model sets", "/v2/model-sets"),
)

_V23_RESOURCE_ORDER: tuple[str, ...] = (
    "model_providers",
    "benchmarks",
    "benchmark_profiles",
    "cache_services",
    "cache_providers",
    "cache_service_instances",
    "gpu_devices",
    "model_evaluations",
    "pd_modes",
    "draft_models",
    "model_sets",
)

_BENCHMARK_PROFILES_PATH = "/v2/benchmark-profiles/default-config"
_MODEL_EVALUATIONS_CANDIDATES: tuple[str, ...] = (
    "/v2/model-evaluations",
    "/model-evaluations",
)


def _normalize_model_source(source: str | None) -> str | None:
    return "modelscope" if source == "model_scope" else source


def local_capabilities() -> dict[str, Any]:
    """Describe implemented CLI interfaces without loading connection settings."""
    return {
        "scope": {"local": True, "environment": False},
        "versions": {"cli": _package_version("gpustackctl"), "server": None},
        "environment": {
            "status": "unknown",
            "capabilities": {
                "cli": _cli_capabilities(),
                "server": _capability("unknown", "server_not_queried"),
                "permissions": _capability("unknown", "permissions_not_probed"),
                "runtime": _capability("unknown", "runtime_not_observed"),
            },
        },
        "write_probe": {"performed": False, "operations": []},
    }


def discover_model_update_fields(
    client: Any, *, field: str | None = None
) -> dict[str, Any]:
    """Read model update fields from OpenAPI without querying resource inventories."""
    openapi = _probe_openapi(adapt_client(client))
    fields = (
        _model_update_fields(openapi["document"], field=field)
        if openapi["status"] == "supported"
        else _capability_from_probe(openapi)
    )
    return {
        "observed_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "scope": {
            "environment": False,
            "resource": "models",
            "operation": "update",
            "field": field,
        },
        "versions": {
            "cli": _package_version("gpustackctl"),
            "server": openapi.get("version"),
            "server_evidence": openapi["evidence"],
        },
        "environment": {
            "status": fields["status"],
            "capabilities": {
                "cli": _cli_capabilities(),
                "server": {"model_update_fields": fields},
                "permissions": {
                    "update_models": _capability(
                        "unknown", "write_permission_not_probed"
                    )
                },
            },
            "evidence": openapi["evidence"],
        },
        "write_probe": {"performed": False, "operations": []},
    }


def discover_capabilities_with_warnings(
    client: Any,
    *,
    model: str | None = None,
    source: str | None = None,
    cluster_id: int | None = None,
    cluster_name: str | None = None,
    observed_at: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Collect capability evidence and warnings without mutating resources."""

    _validate_model_reference(model=model, source=source)
    normalized_source = _normalize_model_source(source)
    if cluster_id is not None and cluster_name is not None:
        raise ValidationError("Choose either a cluster ID or an exact cluster name.")
    if cluster_id is not None and (type(cluster_id) is not int or cluster_id <= 0):
        raise ValidationError("Cluster ID must be a positive integer.")
    if cluster_name is not None and (
        not isinstance(cluster_name, str) or not cluster_name.strip()
    ):
        raise ValidationError("Cluster name must be a nonempty string.")
    cluster = cluster_id if cluster_id is not None else cluster_name
    adapter = adapt_client(client)
    timestamp = observed_at or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    collection_results = {
        name: _probe_collection(adapter, name=name, resource_name=resource_name)
        for name, resource_name in _LEGACY_COLLECTION_SPECS
    }
    openapi = _probe_openapi(adapter)
    v23_results: dict[str, dict[str, Any]] = {
        name: _probe_collection(
            adapter, name=name, resource_name=resource_name, prefer_json=True
        )
        for name, resource_name, _ in _V23_LIST_COLLECTION_SPECS
    }
    v23_results["benchmark_profiles"] = _probe_benchmark_profiles(adapter)
    v23_results["model_evaluations"] = _probe_openapi_endpoint(
        openapi, candidates=_MODEL_EVALUATIONS_CANDIDATES, method="post"
    )
    for name in _V23_RESOURCE_ORDER:
        collection_results[name] = v23_results[name]
    requested_org_id = adapter.requested_organization_id()
    warnings: list[dict[str, Any]] = []
    if collection_results["api_keys"]["status"] == "supported":
        mismatch_warning = pinned_key_organization_mismatch_warning(
            collection_results["api_keys"].get("items", []),
            requested_organization_id=requested_org_id,
        )
        if mismatch_warning is not None:
            warnings.append(mismatch_warning)
    scope: dict[str, Any] = {
        "environment": True,
        "model": model,
        "source": normalized_source,
        "cluster": cluster,
        "cluster_id": cluster_id,
        "cluster_name": cluster_name,
    }
    if requested_org_id is not None:
        scope["requested_organization_id"] = requested_org_id
    return {
        "observed_at": timestamp,
        "scope": scope,
        "versions": {
            "cli": _package_version("gpustackctl"),
            "server": openapi.get("version"),
            "server_evidence": openapi.get("evidence", []),
        },
        "environment": {
            "status": _aggregate_status(collection_results, openapi),
            "capabilities": {
                "cli": _cli_capabilities(),
                "server": _server_capabilities(
                    openapi,
                    route_collection=collection_results["model_routes"],
                    collections=collection_results,
                ),
                "permissions": _permission_capabilities(collection_results, openapi),
            },
            "evidence": _environment_evidence(collection_results, openapi),
        },
        "cluster": _project_cluster_scope(
            collection_results["clusters"],
            collection_results["workers"],
            selector=cluster,
        ),
        "model": _project_model_reference(model=model, source=normalized_source),
        "backends": _project_backends(collection_results["inference_backends"]),
        "collections": {
            name: _public_collection_result(result)
            for name, result in collection_results.items()
        },
        "write_probe": {
            "performed": False,
            "operations": [],
            "reason": "Capability discovery uses read-only inventory and schema queries.",
        },
    }, warnings


def discover_capabilities(
    client: Any,
    *,
    model: str | None = None,
    source: str | None = None,
    cluster_id: int | None = None,
    cluster_name: str | None = None,
    observed_at: str | None = None,
) -> dict[str, Any]:
    """Collect capability evidence without creating or modifying resources."""

    result, _ = discover_capabilities_with_warnings(
        client,
        model=model,
        source=source,
        cluster_id=cluster_id,
        cluster_name=cluster_name,
        observed_at=observed_at,
    )
    return result


def _validate_model_reference(*, model: str | None, source: str | None) -> None:
    if source is not None and source not in KNOWN_MODEL_SOURCES:
        raise ValidationError(
            "Unsupported model source for capability discovery.",
            details={
                "source": source,
                "supported_sources": sorted(KNOWN_MODEL_SOURCES),
            },
        )
    if source is not None and not model:
        raise ValidationError(
            "--source requires --model for capability discovery.",
            details={"field": "--model"},
        )


def _probe_collection(
    adapter: Any,
    *,
    name: str,
    resource_name: str,
    prefer_json: bool = False,
) -> dict[str, Any]:
    try:
        if prefer_json or name in {"clusters", "model_routes", "api_keys"}:
            try:
                items = adapter.list_items_json(
                    name, resource_name=resource_name, paginate=True
                )
            except DependencyError:
                items = adapter.list_items(
                    name, resource_name=resource_name, paginate=True
                )
        else:
            items = adapter.list_items(name, resource_name=resource_name, paginate=True)
    except DependencyError as exc:
        return {
            "status": "unknown",
            "items": [],
            "evidence": [
                _evidence("client", "collection_unavailable", details=exc.details)
            ],
        }
    except APIError as exc:
        return {
            "status": _status_from_error(exc),
            "items": [],
            "evidence": [_evidence("server", exc.code, details=exc.details)],
        }
    except Exception as exc:
        return {
            "status": "unknown",
            "items": [],
            "evidence": [
                _evidence(
                    "client",
                    "collection_query_failed",
                    details={"reason": type(exc).__name__},
                )
            ],
        }
    return {
        "status": "supported",
        "items": [jsonable(item) for item in items],
        "evidence": [
            _evidence(
                "server", "collection_list_succeeded", details={"count": len(items)}
            )
        ],
    }


def _probe_benchmark_profiles(adapter: Any) -> dict[str, Any]:
    """Read default benchmark profile presets without probing non-existent list routes."""
    try:
        payload = adapter.get_json(_BENCHMARK_PROFILES_PATH)
    except DependencyError as exc:
        return {
            "status": "unknown",
            "items": None,
            "evidence": [
                _evidence("client", "collection_unavailable", details=exc.details)
            ],
        }
    except APIError as exc:
        return {
            "status": _status_from_error(exc),
            "items": None,
            "evidence": [_evidence("server", exc.code, details=exc.details)],
        }
    except Exception as exc:
        return {
            "status": "unknown",
            "items": None,
            "evidence": [
                _evidence(
                    "client",
                    "collection_query_failed",
                    details={"reason": type(exc).__name__},
                )
            ],
        }
    raw_profiles = payload.get("profiles")
    raw_items = payload.get("items")
    items = (
        [jsonable(item) for item in raw_profiles]
        if isinstance(raw_profiles, list)
        else (
            [jsonable(item) for item in raw_items]
            if isinstance(raw_items, list)
            else None
        )
    )
    details: dict[str, Any] = {"path": _BENCHMARK_PROFILES_PATH}
    if items is not None:
        details["count"] = len(items)
    return {
        "status": "supported",
        "items": items,
        "evidence": [_evidence("server", "collection_list_succeeded", details=details)],
    }


def _probe_openapi_endpoint(
    openapi: dict[str, Any],
    *,
    candidates: tuple[str, ...],
    method: str,
) -> dict[str, Any]:
    """Detect POST-only or action endpoints strictly from OpenAPI without writing."""
    if openapi.get("status") != "supported":
        status = openapi.get("status")
        resolved = status if status in {"forbidden", "unsupported"} else "unknown"
        return {
            "status": resolved,
            "items": None,
            "evidence": list(openapi.get("evidence", [])),
        }
    document = openapi.get("document")
    paths = document.get("paths") if isinstance(document, dict) else None
    if not isinstance(paths, dict) or not paths:
        return {
            "status": "unknown",
            "items": None,
            "evidence": [
                _evidence(
                    "probe",
                    "server_schema_unavailable",
                    details={
                        "path_candidates": list(candidates),
                        "method": method.upper(),
                    },
                )
            ],
        }
    matches = [path for path in candidates if isinstance(paths.get(path), dict)]
    if not matches:
        return {
            "status": "unsupported",
            "items": None,
            "evidence": [
                _evidence(
                    "server",
                    "openapi_path_missing",
                    details={
                        "path_candidates": list(candidates),
                        "method": method.upper(),
                    },
                )
            ],
        }
    lowered = method.lower()
    matched_method = next((path for path in matches if lowered in paths[path]), None)
    if matched_method is None:
        return {
            "status": "unsupported",
            "items": None,
            "evidence": [
                _evidence(
                    "server",
                    "openapi_method_missing",
                    details={"paths": matches, "method": method.upper()},
                )
            ],
        }
    return {
        "status": "supported",
        "items": None,
        "evidence": [
            _evidence(
                "server",
                "openapi_path_declared",
                details={"path": matched_method, "method": method.upper()},
            )
        ],
    }


def _probe_openapi(adapter: Any) -> dict[str, Any]:
    try:
        document = adapter.get_openapi_json()
    except DependencyError as exc:
        return {
            "status": "unknown",
            "document": {},
            "evidence": [
                _evidence("client", "openapi_unavailable", details=exc.details)
            ],
        }
    except APIError as exc:
        return {
            "status": _status_from_error(exc),
            "document": {},
            "evidence": [_evidence("server", exc.code, details=exc.details)],
        }
    except Exception as exc:
        return {
            "status": "unknown",
            "document": {},
            "evidence": [
                _evidence(
                    "client",
                    "openapi_query_failed",
                    details={"reason": type(exc).__name__},
                )
            ],
        }
    if not isinstance(document, dict):
        return {
            "status": "unknown",
            "document": {},
            "evidence": [_evidence("server", "openapi_invalid")],
        }
    info = document.get("info") if isinstance(document.get("info"), dict) else {}
    return {
        "status": "supported",
        "document": document,
        "version": string_or_none(info.get("version")),
        "evidence": [
            _evidence(
                "server", "openapi_read_succeeded", details={"path": "/openapi.json"}
            )
        ],
    }


def _project_cluster_scope(
    clusters: dict[str, Any],
    workers: dict[str, Any],
    *,
    selector: str | int | None,
) -> dict[str, Any]:
    status = _worst_status(clusters["status"], workers["status"])
    evidence = clusters["evidence"] + workers["evidence"]
    cluster_items = clusters["items"] if clusters["status"] == "supported" else []
    worker_items = workers["items"] if workers["status"] == "supported" else []
    selected = (
        [item for item in cluster_items if _matches_selector(item, selector)]
        if selector is not None
        else list(cluster_items)
    )
    if (
        selector is not None
        and clusters["status"] == "supported"
        and len(selected) != 1
    ):
        status = _worst_status(status, "unknown")
        evidence.append(
            _evidence(
                "server",
                "cluster_not_visible"
                if not selected
                else "cluster_selection_ambiguous",
                details={"selector": selector, "visible_matches": len(selected)},
            )
        )
    selected_ids = {
        int_or_none(get_field(item, "id"), coerce=True) for item in selected
    }
    if isinstance(selector, int):
        selected_ids = {selector}
    relevant_workers = [
        item
        for item in worker_items
        if selector is None
        or int_or_none(get_field(item, "cluster_id"), coerce=True) in selected_ids
    ]
    gpu_devices = []
    for worker in relevant_workers:
        devices = get_field(get_field(worker, "status", {}), "gpu_devices", [])
        if not isinstance(devices, list):
            continue
        for device in devices:
            gpu_devices.append(
                {
                    "worker_id": int_or_none(get_field(worker, "id"), coerce=True),
                    "worker_name": string_or_none(get_field(worker, "name")),
                    "name": string_or_none(get_field(device, "name")),
                    "vendor": string_or_none(get_field(device, "vendor")),
                    "type": string_or_none(get_field(device, "type")),
                    "memory": _gpu_memory(get_field(device, "memory", {})),
                }
            )
    return {
        "status": status,
        "complete": status == "supported",
        "observations": {
            "clusters": _public_collection_result(clusters),
            "workers": _public_collection_result(workers),
        },
        "selector": selector,
        "items": [_scrub_capability_value(item) for item in selected],
        "workers": [_scrub_capability_worker(item) for item in relevant_workers],
        "gpus": _scrub_capability_value(gpu_devices),
        "evidence": evidence,
        "scope": "selected" if selector is not None else "environment",
    }


def _scrub_capability_worker(item: Any) -> Any:
    raw = jsonable(item)
    if isinstance(raw, dict):
        raw = _public_worker(raw)
    return _scrub_capability_value(raw)


def _scrub_capability_value(value: Any) -> Any:
    return scrub_inline_secrets(
        redact_url_credentials(
            redact_sensitive_fields(jsonable(value)),
            preserve_locations=True,
        ),
        preserve_url_locations=True,
    )


def _project_backends(result: dict[str, Any]) -> dict[str, Any]:
    if result["status"] != "supported":
        return {"status": result["status"], "items": [], "evidence": result["evidence"]}
    items = []
    for raw in result["items"]:
        raw_parameters = _backend_parameters(raw)
        redacted_parameters = (
            redact_sensitive_fields({"default_backend_param": raw_parameters}).get(
                "default_backend_param", []
            )
            if _is_clean_param_list(raw_parameters)
            else []
        )
        parameters = scrub_inline_secrets(
            redact_url_credentials(redacted_parameters, preserve_locations=True),
            preserve_url_locations=True,
        )
        source = _backend_source(raw)
        items.append(
            {
                "id": int_or_none(get_field(raw, "id"), coerce=True),
                "name": _scrub_capability_value(
                    string_or_none(get_field(raw, "backend_name")) or "unknown"
                ),
                "enabled": get_field(raw, "enabled"),
                "type": _scrub_capability_value(
                    string_or_none(get_field(raw, "backend_type")) or source
                ),
                "source": _scrub_capability_value(source),
                "version": _scrub_capability_value(
                    string_or_none(get_field(raw, "default_version"))
                ),
                "versions": _scrub_capability_value(
                    _backend_versions(
                        get_field(raw, "version_configs"),
                        get_field(raw, "built_in_version_configs"),
                        get_field(raw, "versions"),
                    )
                ),
                "parameters": parameters,
                "parameter_support": {
                    "status": "supported" if parameters else "unknown",
                    "evidence": [_evidence("server", "backend_configuration")],
                },
            }
        )
    return {"status": "supported", "items": items, "evidence": result["evidence"]}


def _project_model_reference(
    *, model: str | None, source: str | None
) -> dict[str, Any]:
    source = _normalize_model_source(source)
    if not model:
        return {
            "status": "unknown",
            "reference": None,
            "backend_support": _capability("unknown", "model_reference_not_requested"),
            "path_visibility": _capability(
                "unknown", "local_path_context_not_provided"
            ),
            "evidence": [_evidence("input", "model_reference_not_provided")],
        }
    if source == "local_path":
        exists = Path(model).expanduser().exists()
        return {
            "status": "supported",
            "reference": {"source": source, "model": model},
            "backend_support": _capability(
                "unknown", "backend_model_compatibility_not_probed"
            ),
            "path_visibility": _capability(
                "unknown",
                "management_host_path_observed"
                if exists
                else "management_host_path_not_found",
                details={"exists_on_management_host": exists},
            ),
            "evidence": [
                _evidence("input", "explicit_local_path", details={"path": model})
            ],
        }
    return {
        "status": "supported" if source in KNOWN_MODEL_SOURCES else "unknown",
        "reference": {"source": source, "model": model},
        "backend_support": _capability(
            "unknown", "backend_model_compatibility_not_probed"
        ),
        "path_visibility": _capability("unknown", "remote_model_visibility_not_probed"),
        "evidence": [
            _evidence("input", "exact_model_reference", details={"source": source})
        ],
    }


def _match_openapi_template(
    paths: dict[str, Any], segments: tuple[str, ...]
) -> str | None:
    for raw_path, operations in paths.items():
        if not isinstance(raw_path, str) or not isinstance(operations, dict):
            continue
        parts = [part for part in raw_path.strip("/").split("/") if part]
        if len(parts) != len(segments):
            continue
        if all(
            (part.startswith("{") and part.endswith("}"))
            if expected == "{*}"
            else part == expected
            for part, expected in zip(parts, segments, strict=True)
        ):
            return raw_path
    return None


def _extended_api_docs_capability(
    paths: dict[str, Any], *, openapi_status: str
) -> dict[str, Any]:
    """Explain when Org/RBAC endpoints are hidden by GPUSTACK_EXTENDED_API_DOCS=false."""
    if openapi_status != "supported" or not paths:
        return {
            "status": "unknown",
            "reason": "server_schema_unavailable",
            "extended_api_docs_enabled": None,
            "declared_paths": [],
            "missing_openapi_paths": [],
            "note": (
                "Server /openapi.json paths were unavailable; extended Org/RBAC endpoints "
                "(/v2/users/me/organizations, /v2/clusters/{id}/access) are omitted by "
                "default when GPUSTACK_EXTENDED_API_DOCS=false."
            ),
            "evidence": [_evidence("probe", "server_schema_unavailable")],
        }
    me_orgs = (
        "/v2/users/me/organizations"
        if isinstance(paths.get("/v2/users/me/organizations"), dict)
        else None
    )
    cluster_access = _match_openapi_template(paths, ("v2", "clusters", "{*}", "access"))
    declared = [item for item in (me_orgs, cluster_access) if item is not None]
    missing: list[str] = []
    if me_orgs is None:
        missing.append("/v2/users/me/organizations")
    if cluster_access is None:
        missing.append("/v2/clusters/{id}/access")
    if not missing:
        return {
            "status": "supported",
            "reason": "extended_api_docs_declared",
            "extended_api_docs_enabled": True,
            "declared_paths": declared,
            "missing_openapi_paths": [],
            "note": None,
            "evidence": [
                _evidence(
                    "server",
                    "extended_api_docs_declared",
                    details={"declared_paths": declared},
                )
            ],
        }
    return {
        "status": "unknown",
        "reason": "extended_api_docs_omitted",
        "extended_api_docs_enabled": False,
        "declared_paths": declared,
        "missing_openapi_paths": missing,
        "note": (
            "Extended Org/RBAC endpoints (/v2/users/me/organizations, /v2/clusters/{id}/access) "
            "are omitted from Server /openapi.json when GPUSTACK_EXTENDED_API_DOCS=false "
            "(Server default); endpoints remain mounted at runtime when authorized. "
            "Run 'gpustackctl config check --check-tenant' to verify /v2/users/me/organizations."
        ),
        "evidence": [
            _evidence(
                "server",
                "extended_api_docs_omitted",
                details={
                    "declared_paths": declared,
                    "missing_openapi_paths": missing,
                    "server_toggle": "GPUSTACK_EXTENDED_API_DOCS",
                },
            )
        ],
    }


def _v23_server_resources(
    collections: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    endpoints: dict[str, tuple[str, str]] = {
        **{name: (path, "GET") for name, _, path in _V23_LIST_COLLECTION_SPECS},
        "benchmark_profiles": (_BENCHMARK_PROFILES_PATH, "GET"),
        "model_evaluations": (_MODEL_EVALUATIONS_CANDIDATES[0], "POST"),
    }
    resources: dict[str, dict[str, Any]] = {}
    for name in _V23_RESOURCE_ORDER:
        result = collections.get(name)
        if result is None:
            continue
        endpoint, method = endpoints[name]
        resources[name] = {
            "status": result["status"],
            "endpoint": endpoint,
            "method": method,
            "evidence": result["evidence"],
        }
    statuses = [entry["status"] for entry in resources.values()]
    return {
        "status": _worst_status(*statuses) if statuses else "unknown",
        "resources": resources,
    }


def _server_capabilities(
    openapi: dict[str, Any],
    *,
    route_collection: dict[str, Any],
    collections: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    document = openapi.get("document") if openapi.get("status") == "supported" else {}
    paths = document.get("paths") if isinstance(document, dict) else {}
    if not isinstance(paths, dict):
        paths = {}
    model_schema = _schema_properties(document, "ModelUpdate")
    all_collections = collections or {}
    evaluations_probe = all_collections.get("model_evaluations") or (
        _probe_openapi_endpoint(
            openapi, candidates=_MODEL_EVALUATIONS_CANDIDATES, method="post"
        )
    )
    return {
        "route": _path_capability(
            paths,
            ("/v2/model-routes", "/v2/model-routes/{id}"),
            methods=("get", "put", "patch"),
            fallback=route_collection,
        ),
        "scale": _schema_path_capability(
            paths,
            ("/v2/models/{id}", "/v2/models/{model_id}"),
            field="replicas",
            schema_properties=model_schema,
        ),
        "update": _schema_path_capability(
            paths,
            ("/v2/models/{id}", "/v2/models/{model_id}"),
            field=None,
            schema_properties=model_schema,
        ),
        "model_update_fields": _model_update_fields(document),
        "scoped_key": _scoped_key_capability(document),
        "model_evaluations": _capability_from_probe(evaluations_probe),
        "v2_3_resources": _v23_server_resources(all_collections),
        "extended_api_docs": _extended_api_docs_capability(
            paths, openapi_status=openapi.get("status", "unknown")
        ),
    }


def _model_update_fields(
    document: dict[str, Any], *, field: str | None = None
) -> dict[str, Any]:
    try:
        path, properties = model_update_properties(document)
        if field is not None:
            if field not in properties:
                return _capability("unknown", "model_update_field_not_declared")
            properties = {field: properties[field]}
        fields = []
        for name, schema in sorted(properties.items()):
            schema = field_schema(schema, document)
            blocked = name in MODEL_UPDATE_PROTECTED_FIELDS or is_read_only(schema)
            local = MODEL_UPDATE_SCHEMA.get(name)
            fields.append(
                {
                    "name": name,
                    "schema": schema,
                    "cli_flag": local.cli_flag
                    if local is not None and not blocked
                    else None,
                    "patch": not blocked,
                }
            )
    except DependencyError:
        return _capability("unknown", "model_update_request_schema_unverified")
    result = _capability(
        "supported",
        "model_update_request_schema",
        details={"path": path, "method": "PUT"},
    )
    result["details"] = {
        "path": path,
        "method": "PUT",
        "fields": redact_sensitive_fields(fields),
        "write_permission": "unknown",
        "runtime": "unknown",
    }
    return result


def _permission_capabilities(
    collections: dict[str, dict[str, Any]], openapi: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    read_entries: list[tuple[str, dict[str, Any]]] = [
        ("clusters", collections["clusters"]),
        ("workers", collections["workers"]),
        ("backends", collections["inference_backends"]),
        ("models", collections["models"]),
        ("model_files", collections["model_files"]),
        ("routes", collections["model_routes"]),
        ("api_keys", collections["api_keys"]),
    ]
    for name in _V23_RESOURCE_ORDER:
        if name != "model_evaluations" and name in collections:
            read_entries.append((name, collections[name]))
    return {
        f"read_{name}": _from_collection(result) for name, result in read_entries
    } | {
        "openapi": _capability_from_probe(openapi),
        "create_scoped_key": _capability("unknown", "write_permission_not_probed"),
        "evaluate_models": _capability("unknown", "write_permission_not_probed"),
    }


def _cli_capabilities() -> dict[str, Any]:
    api_surface = public_api_surface()
    return {
        "status": "supported",
        "features_scope": "summary",
        "features": [
            "capabilities",
            "deploy_plan",
            "deploy_apply",
            "models_status",
            "models_wait",
            "models_logs",
            "models_scale",
            "models_update",
            "access_scoped_key",
        ],
        "exit_codes": {
            "0": "ok",
            "1": "unknown_error",
            "2": "argument_or_validation_error",
            "3": "config_error",
            "4": "api_or_timeout_error",
            "5": "plan_invalid",
            "6": "user_action_required",
            "130": "interrupted",
        },
        "api_surface": api_surface,
        "evidence": [_evidence("cli", "implemented_command_surface")],
    }


def _environment_evidence(
    collections: dict[str, dict[str, Any]], openapi: dict[str, Any]
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for name, result in collections.items():
        for item in result["evidence"][:1]:
            evidence.append({**item, "collection": name})
    evidence.extend(openapi.get("evidence", []))
    return evidence


def _public_collection_result(result: dict[str, Any]) -> dict[str, Any]:
    items = result.get("items")
    return {
        "status": result["status"],
        "count": len(items)
        if result["status"] == "supported" and isinstance(items, list)
        else None,
        "evidence": result["evidence"],
    }


def _aggregate_status(
    collections: dict[str, dict[str, Any]], openapi: dict[str, Any]
) -> str:
    core_names = tuple(name for name, _ in _LEGACY_COLLECTION_SPECS)
    statuses = [
        collections[name]["status"] for name in core_names if name in collections
    ] + [openapi["status"]]
    return _worst_status(*statuses)


def _status_from_error(error: APIError) -> str:
    status = error.details.get("status_code")
    if status in {401, 403} or error.code == "remote_access_denied":
        return "forbidden"
    if status == 404 or error.code == "remote_not_found":
        return "unsupported"
    return "unknown"


def _from_collection(result: dict[str, Any]) -> dict[str, Any]:
    return {"status": result["status"], "evidence": result["evidence"]}


def _capability(
    status: str, reason: str, *, details: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "evidence": [_evidence("probe", reason, details=details or {})],
    }


def _capability_from_probe(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": result["status"],
        "reason": result["evidence"][0]["code"],
        "evidence": result["evidence"],
    }


def _path_capability(
    paths: dict[str, Any],
    candidates: tuple[str, ...],
    *,
    methods: tuple[str, ...],
    fallback: dict[str, Any],
) -> dict[str, Any]:
    matches = [path for path in candidates if isinstance(paths.get(path), dict)]
    if not matches:
        if fallback["status"] in {"forbidden", "unsupported"}:
            return _capability(
                fallback["status"],
                "route_endpoint_probe",
                details={"path_candidates": candidates},
            )
        return _capability(
            "unknown",
            "server_schema_unavailable",
            details={"path_candidates": candidates},
        )
    supported_methods = sorted(
        {method for path in matches for method in methods if method in paths[path]}
    )
    return _capability(
        "supported" if supported_methods else "unsupported",
        "schema_path_methods",
        details={"paths": matches, "methods": supported_methods},
    )


def _schema_path_capability(
    paths: dict[str, Any],
    candidates: tuple[str, ...],
    *,
    field: str | None,
    schema_properties: set[str],
) -> dict[str, Any]:
    matches = [path for path in candidates if isinstance(paths.get(path), dict)]
    if not matches:
        return _capability(
            "unknown",
            "server_schema_unavailable",
            details={"path_candidates": candidates},
        )
    methods = sorted(
        {
            method
            for path in matches
            for method in ("put", "patch", "post")
            if method in paths[path]
        }
    )
    if not methods:
        return _capability(
            "unsupported", "update_method_missing", details={"paths": matches}
        )
    if field and field not in schema_properties:
        return _capability(
            "unknown",
            "field_support_not_declared",
            details={"field": field, "methods": methods},
        )
    return _capability(
        "supported",
        "update_schema_path",
        details={"paths": matches, "methods": methods, "field": field},
    )


def _scoped_key_capability(document: dict[str, Any]) -> dict[str, Any]:
    """Describe creation schema only; GET visibility never proves write permission."""
    paths = document.get("paths", {}) if isinstance(document, dict) else {}
    if not isinstance(paths, dict):
        return _capability("unknown", "scoped_key_schema_unavailable")
    candidates = [
        name
        for name in ("/v2/api-keys", "/api-keys")
        if isinstance(paths.get(name), dict)
    ]
    if not candidates:
        return _capability("unknown", "scoped_key_schema_unavailable")
    # Match transport negotiation: a canonical GET does not hide a declared
    # legacy POST. A declared canonical POST with an unreadable schema stays
    # unknown rather than trying another write contract.
    path = next((name for name in candidates if "post" in paths[name]), None)
    if path is None:
        return _capability(
            "unsupported",
            "scoped_key_create_method_missing",
            details={"paths": candidates},
        )
    operation = paths[path]["post"]
    try:
        body = operation["requestBody"]
        seen: set[str] = set()
        while isinstance(body, dict) and "$ref" in body:
            ref = body["$ref"]
            if (
                not isinstance(ref, str)
                or not ref.startswith("#/components/requestBodies/")
                or ref in seen
                or len(seen) >= 16
            ):
                raise ValueError("unresolved_request_body")
            seen.add(ref)
            target: Any = document
            for part in ref[2:].split("/"):
                target = target[part.replace("~1", "/").replace("~0", "~")]
            body = target
        schema = body["content"]["application/json"]["schema"]
        properties = writable_schema_properties(document, schema)
    except (KeyError, TypeError, ValueError, RecursionError):
        return _capability(
            "unknown",
            "scoped_key_request_schema_unverified",
            details={"path": path, "method": "post"},
        )
    if not {"scope", "allowed_model_names"}.issubset(properties):
        return _capability(
            "unknown",
            "scoped_key_fields_not_declared",
            details={"path": path, "properties": sorted(properties)},
        )
    return _capability(
        "supported",
        "scoped_key_schema_path",
        details={
            "path": path,
            "method": "post",
            "fields": ["scope", "allowed_model_names"],
            "permission": "unknown",
        },
    )


def _schema_properties(document: dict[str, Any], name: str) -> set[str]:
    schemas = get_field(get_field(document, "components", {}), "schemas", {})
    schema = get_field(schemas, name, {})
    properties = get_field(schema, "properties", {})
    return set(properties) if isinstance(properties, dict) else set()


def _matches_selector(item: Any, selector: str | int | None) -> bool:
    if selector is None:
        return True
    if isinstance(selector, int):
        return int_or_none(get_field(item, "id"), coerce=True) == selector
    return string_or_none(get_field(item, "name")) == selector


def _gpu_memory(memory: Any) -> dict[str, Any]:
    return {
        "total": int_or_none(get_field(memory, "total"), coerce=True),
        "used": int_or_none(get_field(memory, "used"), coerce=True),
        "allocated": int_or_none(get_field(memory, "allocated"), coerce=True),
    }


def _backend_source(raw: Any) -> str | None:
    source = string_or_none(get_field(raw, "backend_source"), allow_enum=True)
    if source:
        return source
    is_built_in = get_field(raw, "is_built_in")
    if is_built_in is True:
        return "built_in"
    if is_built_in is False:
        return "custom"
    return None


def _backend_versions(value: Any, *extra: Any) -> list[str]:
    versions: list[str] = []
    seen: set[str] = set()
    for source in (value, *extra):
        if hasattr(source, "root") and isinstance(source.root, Mapping):
            source = source.root
        if isinstance(source, Mapping):
            for key in source:
                version = string_or_none(key)
                if version and version not in seen:
                    seen.add(version)
                    versions.append(version)
        elif isinstance(source, list):
            for item in source:
                version = (
                    string_or_none(item)
                    if isinstance(item, str)
                    else string_or_none(get_field(item, "version"))
                )
                if version and version not in seen:
                    seen.add(version)
                    versions.append(version)
    return versions


def _backend_parameters(raw: Any) -> list[str]:
    value = get_field(raw, "default_backend_param", [])
    return [str(item) for item in value] if isinstance(value, list) else []


def _evidence(
    source: str, code: str, *, details: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {"source": source, "code": code, "details": details or {}}


def _worst_status(*statuses: str) -> str:
    """Aggregate observation completeness, never authorize another operation."""
    for status in ("forbidden", "unknown", "unsupported"):
        if status in statuses:
            return status
    return "supported"


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None
