"""Opaque-box E2E alignment tests against pinned ``gpustack==2.3.1``.

Derives expected routes, HTTP methods, query/body schemas, ``sortable_fields``,
``uses_order_by`` behavior, HTTP 202 async shapes, out-of-scope and pruned
surface exclusions, and preflight/scope guards directly from the installed
``gpustack==2.3.1`` package and the retained CLI surface.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import json
import os
from collections.abc import Callable
from contextlib import ExitStack
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args, get_origin
from unittest.mock import patch

import gpustack
import httpx
import jsonschema
import pytest
from gpustack.routes import benchmarks as upstream_benchmarks_route
from gpustack.routes import cluster_topology as upstream_topology_route
from gpustack.routes import model_files as upstream_model_files_route
from gpustack.routes import model_routes as upstream_model_routes_route
from gpustack.routes import resource_usage as upstream_resource_usage_route
from gpustack.routes.routes import api_router
from gpustack.schemas.api_keys import ApiKeyListParams
from gpustack.schemas.benchmark import BenchmarkListParams
from gpustack.schemas.cluster_access import ClusterAccessPublic
from gpustack.schemas.clusters import ClusterCreate, ClusterListParams, ClusterPublic
from gpustack.schemas.common import ListParams
from gpustack.schemas.dashboard import ModelUsageStats, SystemSummary
from gpustack.schemas.gpu_devices import GPUDeviceListParams
from gpustack.schemas.inference_backend import InferenceBackendResponse
from gpustack.schemas.model_files import (
    ModelFileListParams,
    ModelFilePublic,
    ModelFileUpdate,
)
from gpustack.schemas.model_provider import ModelProviderListParams
from gpustack.schemas.model_routes import (
    ModelRouteListParams,
    ModelRouteTargetListParams,
)
from gpustack.schemas.model_usage import ModelUsage
from gpustack.schemas.models import (
    ModelCreate,
    ModelInstanceLogOptions,
    ModelListParams,
    ModelPublic,
    ModelRestartResult,
)
from gpustack.schemas.usage import (
    USAGE_SORTABLE_FIELDS,
    UsageBreakdownRequest,
    UsageBreakdownResponse,
    UsageExportEstimateResponse,
    UsageExportRequest,
    UsageExportShape,
    UsageMetaResponse,
)
from gpustack.schemas.workers import WorkerListParams
from pydantic import ValidationError as PydanticValidationError

from gpustack_ctl.cli import main
from gpustack_ctl.core.api_surface import CLI_WRITE_RESTRICTIONS, public_api_surface
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.exit_codes import ExitCode

# ---------------------------------------------------------------------------
# In-process opaque-box CLI & upstream inspection helpers
# ---------------------------------------------------------------------------


def _route_index() -> dict[tuple[str, str], list[Any]]:
    index: dict[tuple[str, str], list[Any]] = {}
    for route in api_router.routes:
        methods = getattr(route, "methods", None) or {"WS"}
        for method in methods:
            index.setdefault((method.upper(), route.path), []).append(route)
    return index


def _query_param_names(route: Any) -> set[str]:
    dependant = getattr(route, "dependant", None)
    if dependant is None:
        return set()
    names: set[str] = set()
    seen: set[int] = set()
    stack = [dependant]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        for param in getattr(current, "query_params", ()) or ():
            names.add(param.alias or param.name)
        stack.extend(getattr(current, "dependencies", ()) or ())
    return names


def _body_param_types(route: Any) -> list[Any]:
    dependant = getattr(route, "dependant", None)
    if dependant is None:
        return []
    return [param.field_info.annotation for param in dependant.body_params]


def _invoke_cli_with_transport(
    arguments: list[str],
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    env: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    stdout, stderr = StringIO(), StringIO()
    with httpx.Client(
        base_url="http://test-server",
        headers=headers or {},
        transport=httpx.MockTransport(handler),
    ) as http:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: http)
        )
        with ExitStack() as stack:
            stack.enter_context(
                patch(
                    "gpustack_ctl.core.context.load_settings",
                    return_value=Settings("http://test-server", "test-key"),
                )
            )
            stack.enter_context(
                patch("gpustack_ctl.core.context.build_client", return_value=client)
            )
            if env is not None:
                stack.enter_context(patch.dict(os.environ, env, clear=True))
            stack.enter_context(patch("sys.stdin", StringIO()))
            stack.enter_context(patch("sys.stdout", stdout))
            stack.enter_context(patch("sys.stderr", stderr))
            code = main([*arguments, "--output", "json"])
    raw = stdout.getvalue().strip()
    assert raw, (
        f"Expected JSON envelope on stdout for {arguments!r}; stderr={stderr.getvalue()!r}"
    )
    return code, json.loads(raw)


def _invoke_cli_unconfigured(
    arguments: list[str],
    tmp_path: Path,
) -> tuple[int, dict[str, Any]]:
    stdout, stderr = StringIO(), StringIO()
    clean_env = {
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    }
    with (
        patch.dict(os.environ, clean_env, clear=True),
        patch("sys.stdin", StringIO()),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ):
        code = main([*arguments, "--output", "json"])
    raw = stdout.getvalue().strip()
    assert raw, (
        f"Expected JSON envelope on stdout for {arguments!r}; stderr={stderr.getvalue()!r}"
    )
    return code, json.loads(raw)


def _local_capabilities_schema(
    *, full_schema: bool = True
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    stdout, stderr = StringIO(), StringIO()
    argv = ["capabilities", "--local", "--schema"]
    if full_schema:
        argv.append("--full-schema")
    argv.extend(["--output", "json"])
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            side_effect=AssertionError(
                "capabilities --local --schema must not load settings"
            ),
        ),
        patch(
            "gpustack_ctl.core.context.build_client",
            side_effect=AssertionError(
                "capabilities --local --schema must not build client"
            ),
        ),
        patch("sys.stdin", StringIO()),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ):
        code = main(argv)
    assert code == int(ExitCode.OK), stderr.getvalue()
    payload = json.loads(stdout.getvalue())
    assert payload["ok"] is True
    commands = payload["data"]["environment"]["capabilities"]["cli"]["commands"]
    return payload, {entry["command"]: entry for entry in commands}


def _command_flags(entry: dict[str, Any]) -> set[str]:
    flags: set[str] = set()
    for opt in entry.get("options", []):
        flags.update(opt.get("flags", []))
    return flags


def _write_private_json(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    os.chmod(path, 0o600)
    return path


# ---------------------------------------------------------------------------
# 1. Upstream gpustack==2.3.1 Route, Schema & Parameter Ground Truth
# ---------------------------------------------------------------------------


def test_gpustack_231_pin_and_router_baseline():
    assert importlib.metadata.version("gpustack") == "2.3.1"
    assert gpustack.__version__ == "v2.3.1"
    assert len(api_router.routes) >= 316


def test_upstream_231_section_33_routes_and_schemas_match_authoritative_specs():
    routes = _route_index()

    # Dashboard (3 routes)
    assert ("GET", "/v2/dashboard") in routes
    assert "cluster_id" in _query_param_names(routes[("GET", "/v2/dashboard")][0])
    assert {
        "cluster_id",
        "resource_counts",
        "system_load",
        "model_usage",
        "active_models",
    } <= set(SystemSummary.model_fields)

    for usage_path in ("/v2/dashboard/usage", "/v2/dashboard/usage/stats"):
        assert ("GET", usage_path) in routes
        q = _query_param_names(routes[("GET", usage_path)][0])
        assert {
            "start_date",
            "end_date",
            "model_ids",
            "user_ids",
            "provider_model_names",
        } <= q
    assert {
        "id",
        "user_id",
        "model_id",
        "date",
        "prompt_token_count",
        "completion_token_count",
        "request_count",
    } <= set(ModelUsage.model_fields)
    assert {
        "api_request_history",
        "prompt_token_history",
        "completion_token_history",
    } <= set(ModelUsageStats.model_fields)

    # Usage (all 14 user-facing routes)
    expected_usage_routes: list[tuple[str, str, set[str]]] = [
        ("GET", "/v2/usage/meta", {"scope"}),
        (
            "GET",
            "/v2/usage/summary",
            {
                "start_date",
                "end_date",
                "scope",
                "creator_ids",
                "organization_ids",
                "user_group_ids",
            },
        ),
        (
            "GET",
            "/v2/usage/resource-events",
            {
                "start_date",
                "end_date",
                "resource_type",
                "resource_name",
                "event_types",
                "scope",
                "creator_ids",
                "organization_ids",
                "user_group_ids",
                "page",
                "perPage",
            },
        ),
        ("GET", "/v2/usage/resource/meta", {"scope"}),
        ("POST", "/v2/usage/breakdown", set()),
        ("POST", "/v2/usage/breakdown/export", set()),
        ("POST", "/v2/usage/breakdown/export/estimate", set()),
        ("POST", "/v2/usage/resource/breakdown", set()),
        ("POST", "/v2/usage/gpu-instances/breakdown", set()),
        ("POST", "/v2/usage/gpu-instances/breakdown/export", set()),
        ("POST", "/v2/usage/gpu-instances/breakdown/export/estimate", set()),
        ("POST", "/v2/usage/storage/breakdown", set()),
        ("POST", "/v2/usage/storage/breakdown/export", set()),
        ("POST", "/v2/usage/storage/breakdown/export/estimate", set()),
    ]
    for method, path, expected_query in expected_usage_routes:
        assert (method, path) in routes, f"Missing upstream route {method} {path}"
        if expected_query:
            assert expected_query <= _query_param_names(routes[(method, path)][0])

    assert routes[("GET", "/v2/usage/meta")][0].response_model is UsageMetaResponse
    assert (
        routes[("POST", "/v2/usage/breakdown")][0].response_model
        is UsageBreakdownResponse
    )
    assert UsageBreakdownRequest in _body_param_types(
        routes[("POST", "/v2/usage/breakdown")][0]
    )
    for export_path in (
        "/v2/usage/breakdown/export",
        "/v2/usage/breakdown/export/estimate",
    ):
        assert UsageExportRequest in _body_param_types(routes[("POST", export_path)][0])
    for res_export_path in (
        "/v2/usage/gpu-instances/breakdown/export",
        "/v2/usage/gpu-instances/breakdown/export/estimate",
        "/v2/usage/storage/breakdown/export",
        "/v2/usage/storage/breakdown/export/estimate",
    ):
        assert upstream_resource_usage_route.ResourceExportRequest in _body_param_types(
            routes[("POST", res_export_path)][0]
        )
    for estimate_path in (
        "/v2/usage/breakdown/export/estimate",
        "/v2/usage/gpu-instances/breakdown/export/estimate",
        "/v2/usage/storage/breakdown/export/estimate",
    ):
        assert (
            routes[("POST", estimate_path)][0].response_model
            is UsageExportEstimateResponse
        )

    # UsageExportShape XOR group_by vs sheets + USAGE_SORTABLE_FIELDS
    expected_usage_sortable_fields = {
        "last_active",
        "models_called",
        "input_cached_tokens",
        "avg_tokens_per_request",
        "api_requests",
        "input_tokens",
        "api_keys_used",
        "output_tokens",
        "date",
        "total_tokens",
    }
    assert expected_usage_sortable_fields == USAGE_SORTABLE_FIELDS
    with pytest.raises(PydanticValidationError):
        UsageExportShape(
            group_by=["date"], sheets=[{"key": "s1", "group_by": ["date"]}]
        )
    with pytest.raises(PydanticValidationError):
        UsageExportShape()
    assert UsageExportShape(group_by=["date"]).group_by == ["date"]
    assert (
        UsageExportShape(sheets=[{"key": "s1", "group_by": ["date"]}]).sheets[0].key
        == "s1"
    )

    # Clusters, Topology, Access, Workers PrivateKey, Models/Instances/Files, Backends
    assert ("POST", "/v2/clusters") in routes
    assert ClusterCreate in _body_param_types(routes[("POST", "/v2/clusters")][0])
    assert routes[("POST", "/v2/clusters")][0].response_model is ClusterPublic

    assert ("POST", "/v2/clusters/{id}/topology/locations") in routes
    assert upstream_topology_route.LocationsRequest in _body_param_types(
        routes[("POST", "/v2/clusters/{id}/topology/locations")][0]
    )
    assert (
        routes[("POST", "/v2/clusters/{id}/topology/locations")][0].response_model
        is upstream_topology_route.LocationsPublic
    )

    assert ("POST", "/v2/clusters/{id}/topology/preview") in routes
    assert (
        routes[("POST", "/v2/clusters/{id}/topology/preview")][0].response_model
        is upstream_topology_route.TopologyViewPublic
    )

    assert ("GET", "/v2/clusters/{cluster_id}/access") in routes
    cluster_access_route = routes[("GET", "/v2/clusters/{cluster_id}/access")][0]
    assert cluster_access_route.include_in_schema is False
    assert get_origin(cluster_access_route.response_model) is list
    assert get_args(cluster_access_route.response_model) == (ClusterAccessPublic,)

    assert ("GET", "/v2/workers/{id}/privatekey") in routes
    assert ("POST", "/v2/models/spanning-roles") in routes
    assert ModelCreate in _body_param_types(
        routes[("POST", "/v2/models/spanning-roles")][0]
    )

    assert ("GET", "/v2/models/{id}/instances") in routes
    assert ("GET", "/v2/model-instances/{id}/log-options") in routes
    assert (
        routes[("GET", "/v2/model-instances/{id}/log-options")][0].response_model
        is ModelInstanceLogOptions
    )

    assert ("PUT", "/v2/model-files/{id}") in routes
    assert ModelFileUpdate in _body_param_types(
        routes[("PUT", "/v2/model-files/{id}")][0]
    )
    assert routes[("PUT", "/v2/model-files/{id}")][0].response_model is ModelFilePublic
    assert "The target worker cannot be changed" in inspect.getsource(
        upstream_model_files_route.update_model_file
    )

    assert ("GET", "/v2/inference-backends/list") in routes
    assert "cluster_id" in _query_param_names(
        routes[("GET", "/v2/inference-backends/list")][0]
    )
    assert (
        routes[("GET", "/v2/inference-backends/list")][0].response_model
        is InferenceBackendResponse
    )
    assert "InferenceBackendListItem" in repr(
        InferenceBackendResponse.model_fields["items"].annotation
    )


def test_upstream_231_watch_sort_by_uses_order_by_filters_and_logs_matrix():
    routes = _route_index()

    # All 20 upstream ListParams collection endpoints (+ model-sets/{id}/specs) expose ?watch=true
    watch_endpoints = [
        "/v2/clusters",
        "/v2/workers",
        "/v2/gpu-devices",
        "/v2/models",
        "/v2/models/{id}/instances",
        "/v2/model-instances",
        "/v2/model-files",
        "/v2/model-routes",
        "/v2/model-route-targets",
        "/v2/api-keys",
        "/v2/model-providers",
        "/v2/inference-backends",
        "/v2/benchmarks",
        "/v2/cache-services",
        "/v2/cache-service-instances",
        "/v2/model-sets",
        "/v2/model-sets/{id}/specs",
        "/v2/draft-models",
        "/v2/pd-modes",
        "/v2/cache-providers",
        "/v2/my-models",
    ]
    for path in watch_endpoints:
        assert ("GET", path) in routes
        q = _query_param_names(routes[("GET", path)][0])
        assert {"watch", "sort_by", "page", "perPage"} <= q, (
            f"{path} missing ListParams query keys"
        )

    # Exact sortable_fields from gpustack.schemas.*
    expected_sortable: dict[type[ListParams], list[str]] = {
        ClusterListParams: [
            "name",
            "provider",
            "state",
            "workers",
            "ready_workers",
            "gpus",
            "models",
            "created_at",
            "updated_at",
        ],
        WorkerListParams: [
            "name",
            "state",
            "ip",
            "status.cpu.utilization_rate",
            "status.memory.utilization_rate",
            "gpus",
            "created_at",
            "updated_at",
        ],
        GPUDeviceListParams: [
            "name",
            "index",
            "cluster_id",
            "worker_name",
            "vendor",
            "temperature",
            "core.utilization_rate",
            "memory.utilization_rate",
            "created_at",
            "updated_at",
        ],
        ModelListParams: [
            "name",
            "source",
            "cluster_id",
            "replicas",
            "ready_replicas",
            "created_at",
            "updated_at",
        ],
        ModelFileListParams: [
            "source",
            "worker_id",
            "state",
            "resolved_paths",
            "created_at",
            "updated_at",
        ],
        ModelRouteListParams: [
            "id",
            "created_at",
            "updated_at",
            "name",
            "targets",
            "ready_targets",
        ],
        ModelRouteTargetListParams: [
            "id",
            "created_at",
            "updated_at",
            "name",
            "weight",
            "state",
        ],
        ApiKeyListParams: ["name", "expires_at", "created_at", "updated_at"],
        ModelProviderListParams: ["id", "name", "created_at", "updated_at"],
        BenchmarkListParams: [
            "name",
            "dataset_name",
            "model_name",
            "state",
            "created_at",
            "updated_at",
            "requests_per_second_mean",
            "request_latency_mean",
            "time_per_output_token_mean",
            "inter_token_latency_mean",
            "time_to_first_token_mean",
            "time_to_first_token_p95",
            "time_to_first_token_p99",
            "inter_token_latency_p95",
            "inter_token_latency_p99",
            "itl_per_chunk_mean",
            "itl_per_chunk_p95",
            "itl_per_chunk_p99",
            "tokens_per_second_mean",
            "output_tokens_per_second_mean",
            "input_tokens_per_second_mean",
            "request_concurrency_mean",
            "request_concurrency_max",
            "request_total",
            "request_successful",
            "request_errored",
            "request_incomplete",
        ],
        ListParams: [],
    }
    for cls, fields in expected_sortable.items():
        assert cls.sortable_fields == fields

    # Verify upstream uses_order_by=True vs uses_order_by=False directly in route sources
    uses_order_by_true_paths = {
        "/v2/clusters",
        "/v2/workers",
        "/v2/gpu-devices",
        "/v2/models",
        "/v2/model-files",
        "/v2/model-routes",
        "/v2/my-models",
        "/v2/model-route-targets",
        "/v2/api-keys",
        "/v2/model-providers",
        "/v2/benchmarks",
    }
    uses_order_by_false_paths = {
        "/v2/model-instances",
        "/v2/models/{id}/instances",
        "/v2/cache-services",
        "/v2/cache-service-instances",
        "/v2/inference-backends",
        "/v2/model-sets",
        "/v2/draft-models",
        "/v2/pd-modes",
        "/v2/cache-providers",
    }
    for path in uses_order_by_true_paths:
        endpoint = routes[("GET", path)][0].endpoint
        src = inspect.getsource(endpoint)
        if path in ("/v2/model-routes", "/v2/my-models"):
            src += "\n" + inspect.getsource(
                upstream_model_routes_route._get_model_routes
            )
        elif path == "/v2/benchmarks":
            src += "\n" + inspect.getsource(upstream_benchmarks_route._get_benchmarks)
        assert "order_by" in src, f"Expected order_by handling in {path}"

    for path in uses_order_by_false_paths:
        endpoint = routes[("GET", path)][0].endpoint
        src = inspect.getsource(endpoint)
        assert "order_by" not in src, f"Expected uses_order_by=False in {path}"

    # Verify exact upstream collection filter query parameters
    assert {"name", "search", "categories"} <= _query_param_names(
        routes[("GET", "/v2/model-routes")][0]
    )
    assert {
        "route_name",
        "model_id",
        "provider_id",
        "route_id",
        "name",
        "search",
    } <= _query_param_names(routes[("GET", "/v2/model-route-targets")][0])
    assert {"name", "search"} <= _query_param_names(
        routes[("GET", "/v2/model-providers")][0]
    )
    assert {
        "include_deprecated",
        "community",
        "backend_source",
        "search",
    } <= _query_param_names(routes[("GET", "/v2/inference-backends")][0])
    assert {"state", "search", "categories"} <= _query_param_names(
        routes[("GET", "/v2/my-models")][0]
    )
    assert {"categories", "search"} <= _query_param_names(
        routes[("GET", "/v2/model-sets")][0]
    )
    assert {"gpu_instance_enabled", "name", "search", "mine"} <= _query_param_names(
        routes[("GET", "/v2/clusters")][0]
    )

    # Verify log parameters and download route presence/absence
    assert {
        "worker_id",
        "container_name",
        "source",
        "tail",
        "follow",
        "previous",
        "offset",
        "limit",
    } <= _query_param_names(routes[("GET", "/v2/model-instances/{id}/logs")][0])
    assert {"worker_id", "source"} <= _query_param_names(
        routes[("GET", "/v2/model-instances/{id}/logs/download")][0]
    )
    assert "worker_id requires a source for downloads" in inspect.getsource(
        routes[("GET", "/v2/model-instances/{id}/logs/download")][0].endpoint
    )
    assert {"tail", "follow", "previous", "offset", "limit"} <= _query_param_names(
        routes[("GET", "/v2/benchmarks/{id}/logs")][0]
    )
    assert {"tail", "follow", "previous", "offset", "limit"} <= _query_param_names(
        routes[("GET", "/v2/cache-services/{id}/logs")][0]
    )
    assert ("GET", "/v2/cache-services/{id}/logs/download") not in routes


def test_upstream_231_http_202_schemas_and_async_delete_shapes():
    routes = _route_index()

    restart_route = routes[("POST", "/v2/models/{id}/restart")][0]
    assert restart_route.response_model is ModelRestartResult
    assert 202 in (restart_route.responses or {})
    assert set(ModelRestartResult.model_fields) == {
        "accepted",
        "completed",
        "phase",
        "record_deleted",
        "runtime_termination_confirmed",
        "observe_url",
        "spec_digest",
        "restarted",
        "deleted_instances",
        "message",
    }
    phase_annotation = ModelRestartResult.model_fields["phase"].annotation
    assert set(get_args(phase_annotation)) == {"stopping", "restarting", "completed"}

    for delete_path in ("/v2/models/{id}", "/v2/model-instances/{id}"):
        del_route = routes[("DELETE", delete_path)][0]
        assert 202 in (del_route.responses or {})
        assert del_route.responses[202]["description"] == "Cleanup is pending"

    model_public_schema = ModelPublic.model_json_schema()
    assert model_public_schema["properties"]["deleted_at"].get("readOnly") is True


# ---------------------------------------------------------------------------
# 2. gpustackctl CLI & public_api_surface() Section 3.3 Coverage
# ---------------------------------------------------------------------------

_PLAN_C_PRUNED_COMMANDS: tuple[str, ...] = (
    # benchmarks (8)
    "benchmarks list",
    "benchmarks get",
    "benchmarks results",
    "benchmarks profiles",
    "benchmarks logs",
    "benchmarks create",
    "benchmarks stop",
    "benchmarks delete",
    # models (7)
    "models cache-metrics",
    "models spanning-roles",
    "models adapters",
    "models export",
    "models file-create",
    "models file-update",
    "models file-delete",
    # workers (4)
    "workers delete",
    "workers label-options",
    "workers labels",
    "workers privatekey",
    # clusters (5)
    "clusters create",
    "clusters update",
    "clusters delete",
    "clusters set-default",
    "clusters topology-locations",
    # backends (3)
    "backends create",
    "backends update",
    "backends delete",
    # model-providers (6)
    "model-providers create",
    "model-providers update",
    "model-providers delete",
    "model-providers get-models",
    "model-providers test-model",
    "model-providers test-decision-model",
    # route-targets (1)
    "route-targets create",
)


def test_cli_capabilities_schema_and_api_surface_cover_section_33_endpoints():
    _, by_cmd = _local_capabilities_schema(full_schema=True)
    _, compact_by_cmd = _local_capabilities_schema(full_schema=False)
    assert set(compact_by_cmd) == set(by_cmd)
    for cmd_name, compact_entry in compact_by_cmd.items():
        assert "options" not in compact_entry, cmd_name
        jsonschema.Draft202012Validator.check_schema(compact_entry["arguments_schema"])
    surface = public_api_surface()
    surface_resources = {r for e in surface["entries"] for r in e["resources"]}

    # Exact Plan C Option A surface counts
    assert len(by_cmd) == 81
    top_groups = {cmd.split()[0] for cmd in by_cmd}
    assert len(top_groups) == 17
    assert "benchmarks" not in top_groups
    assert len(surface["entries"]) == 44
    assert CLI_WRITE_RESTRICTIONS == {}
    assert surface["execution_restrictions"] == {}

    yes_confirm_cmds = [
        cmd
        for cmd, entry in by_cmd.items()
        if entry["side_effect"]["confirmation"] == "yes"
    ]
    explicit_confirm_cmds = [
        cmd
        for cmd, entry in by_cmd.items()
        if entry["side_effect"]["confirmation"] == "confirm"
    ]
    dry_run_cmds = [
        cmd for cmd, entry in by_cmd.items() if "--dry-run" in _command_flags(entry)
    ]
    assert len(yes_confirm_cmds) == 21
    assert len(explicit_confirm_cmds) == 2
    assert len(dry_run_cmds) == 22

    # Validate every generated JSON schema is valid Draft 2020-12
    for cmd_name, entry in by_cmd.items():
        jsonschema.Draft202012Validator.check_schema(entry["arguments_schema"])
        assert "execution_restriction" not in entry, cmd_name
        assert entry["side_effect"]["effect"] in {
            "local",
            "local_write",
            "read",
            "evaluation",
            "inference",
            "mixed",
            "write",
        }, cmd_name

    # All 34 pruned commands are absent from the registered CLI surface
    assert len(_PLAN_C_PRUNED_COMMANDS) == 34
    for pruned in _PLAN_C_PRUNED_COMMANDS:
        assert pruned not in by_cmd, f"Pruned command still registered: {pruned}"

    # Retained Clusters read-only surface
    for cmd in (
        "clusters list",
        "clusters get",
        "clusters access",
        "clusters topology",
    ):
        assert cmd in by_cmd
        assert by_cmd[cmd]["side_effect"]["effect"] == "read"
    assert "--gpu-instance-enabled" in _command_flags(by_cmd["clusters list"])
    assert "--preview-file" not in _command_flags(by_cmd["clusters topology"])

    # Retained Workers & GPU devices surface (workers update narrowed to maintenance)
    for cmd in ("workers list", "workers get", "gpu-devices list", "gpu-devices get"):
        assert cmd in by_cmd
        assert by_cmd[cmd]["side_effect"]["effect"] == "read"
    assert "workers update" in by_cmd
    assert by_cmd["workers update"]["side_effect"]["effect"] == "write"
    wu_flags = _command_flags(by_cmd["workers update"])
    assert {
        "--maintenance",
        "--maintenance-message",
        "--name",
        "--dry-run",
        "--yes",
    } <= wu_flags
    assert "--new-name" not in wu_flags
    assert "--labels-json" not in wu_flags

    # Retained Models, Instances & Model Files surface
    for cmd in (
        "instances list",
        "instances get",
        "instances log-options",
        "models catalog",
        "models pd-modes",
        "models draft-models",
        "models my-models",
        "models files",
        "models file-get",
    ):
        assert cmd in by_cmd
        assert by_cmd[cmd]["side_effect"]["effect"] == "read"
    assert "--model" in _command_flags(by_cmd["instances list"])
    assert "models file-reset" in by_cmd
    assert by_cmd["models file-reset"]["side_effect"]["effect"] == "write"
    assert {"--dry-run", "--yes"} <= _command_flags(by_cmd["models file-reset"])

    # Retained Backends & Model Providers read-only surfaces
    for cmd in (
        "backends list",
        "backends get",
        "backends catalog",
        "model-providers list",
        "model-providers get",
    ):
        assert cmd in by_cmd
        assert by_cmd[cmd]["side_effect"]["effect"] == "read"
    assert "--cluster-id" in _command_flags(by_cmd["backends catalog"])

    # public_api_surface covers core retained resource families
    assert {
        "clusters",
        "workers",
        "gpu_devices",
        "models",
        "model_instances",
        "model_files",
        "inference_backends",
        "model_providers",
        "model_routes",
        "model_route_targets",
        "api_keys",
    } <= surface_resources


def test_cli_section_33_watch_sort_by_filters_and_log_symmetry():
    _, by_cmd = _local_capabilities_schema()

    # 1. Exact 6 retained --watch commands
    expected_watch_commands = {
        "models list",
        "models files",
        "models my-models",
        "instances list",
        "workers list",
        "gpu-devices list",
    }
    actual_watch_commands = {
        cmd for cmd, entry in by_cmd.items() if "--watch" in _command_flags(entry)
    }
    assert actual_watch_commands == expected_watch_commands

    for cmd in (
        "clusters list",
        "backends list",
        "model-providers list",
        "routes list",
        "route-targets list",
        "api-keys list",
        "models catalog",
        "models pd-modes",
        "models draft-models",
    ):
        flags = _command_flags(by_cmd[cmd])
        assert "--watch" not in flags, f"{cmd} must not expose --watch"
        assert "--watch-timeout" not in flags, f"{cmd} must not expose --watch-timeout"
        assert "--max-events" not in flags, f"{cmd} must not expose --max-events"

    # 2. Exact 10 retained --sort-by commands (all backed by upstream uses_order_by=True)
    expected_sort_by_commands = {
        "models list",
        "models files",
        "models my-models",
        "routes list",
        "route-targets list",
        "model-providers list",
        "api-keys list",
        "clusters list",
        "workers list",
        "gpu-devices list",
    }
    actual_sort_by_commands = {
        cmd for cmd, entry in by_cmd.items() if "--sort-by" in _command_flags(entry)
    }
    assert actual_sort_by_commands == expected_sort_by_commands

    for cmd in (
        "instances list",
        "backends list",
        "models catalog",
        "models pd-modes",
        "models draft-models",
    ):
        assert "--sort-by" not in _command_flags(by_cmd[cmd]), (
            f"{cmd} must not expose --sort-by (upstream uses_order_by=False)"
        )

    # 3. Collection filters
    assert "--name" in _command_flags(by_cmd["routes list"])
    assert {"--route-name", "--model-id", "--provider-id"} <= _command_flags(
        by_cmd["route-targets list"]
    )
    assert "--name" in _command_flags(by_cmd["model-providers list"])
    assert {
        "--include-deprecated",
        "--community",
        "--backend-source",
    } <= _command_flags(by_cmd["backends list"])
    assert {"--state", "--search", "--categories"} <= _command_flags(
        by_cmd["models my-models"]
    )
    assert {"--categories", "--search"} <= _command_flags(by_cmd["models catalog"])
    assert "--gpu-instance-enabled" in _command_flags(by_cmd["clusters list"])

    # 4. Exact 1 retained --follow command (models logs) with full log options
    actual_follow_commands = {
        cmd for cmd, entry in by_cmd.items() if "--follow" in _command_flags(entry)
    }
    assert actual_follow_commands == {"models logs"}
    models_logs_flags = _command_flags(by_cmd["models logs"])
    assert {
        "--tail",
        "--follow",
        "--previous",
        "--offset",
        "--limit",
        "--download-to",
        "--worker-id",
        "--source",
    } <= models_logs_flags


@pytest.mark.parametrize(
    ("command_args", "expected_path", "valid_field", "invalid_field"),
    [
        (
            ["clusters", "list"],
            "/v2/clusters",
            "-ready_workers",
            "nonexistent_sort_col",
        ),
        (["workers", "list"], "/v2/workers", "-gpus", "nonexistent_sort_col"),
        (
            ["gpu-devices", "list"],
            "/v2/gpu-devices",
            "-temperature",
            "nonexistent_sort_col",
        ),
        (["models", "list"], "/v2/models", "-created_at", "nonexistent_sort_col"),
        (["models", "files"], "/v2/model-files", "-created_at", "nonexistent_sort_col"),
        (
            ["routes", "list"],
            "/v2/model-routes",
            "-ready_targets",
            "nonexistent_sort_col",
        ),
        (["models", "my-models"], "/v2/my-models", "name", "nonexistent_sort_col"),
        (
            ["route-targets", "list"],
            "/v2/model-route-targets",
            "-weight",
            "nonexistent_sort_col",
        ),
        (["api-keys", "list"], "/v2/api-keys", "expires_at", "nonexistent_sort_col"),
        (
            ["model-providers", "list"],
            "/v2/model-providers",
            "name",
            "nonexistent_sort_col",
        ),
    ],
)
def test_cli_uses_order_by_true_commands_forward_valid_and_reject_invalid_sort_by(
    command_args: list[str],
    expected_path: str,
    valid_field: str,
    invalid_field: str,
):
    seen_queries: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_queries.append((request.url.path, str(request.url.params)))
        return httpx.Response(
            200,
            json={
                "items": [],
                "pagination": {"page": 1, "perPage": 100, "total": 0, "totalPage": 0},
            },
        )

    code_ok, body_ok = _invoke_cli_with_transport(
        [*command_args, f"--sort-by={valid_field}"], handler
    )
    assert code_ok == int(ExitCode.OK), body_ok
    assert body_ok["ok"] is True
    assert any(
        path == expected_path and f"sort_by={valid_field}" in params
        for path, params in seen_queries
    ), f"Expected sort_by={valid_field} on {expected_path}, got {seen_queries}"

    seen_queries.clear()
    code_bad, body_bad = _invoke_cli_with_transport(
        [*command_args, "--sort-by", invalid_field], handler
    )
    assert code_bad == int(ExitCode.ARGUMENT_ERROR), body_bad
    assert body_bad["ok"] is False
    assert body_bad["errors"][0]["code"] == "validation_error"
    assert body_bad["errors"][0]["details"]["reason"] == "invalid_sort_by"
    assert seen_queries == [], "Invalid sort_by must fail locally with 0 HTTP requests"


@pytest.mark.parametrize(
    ("command_args", "expected_path"),
    [
        (["instances", "list"], "/v2/model-instances"),
        (["backends", "list"], "/v2/inference-backends"),
        (["models", "catalog"], "/v2/model-sets"),
        (["models", "draft-models"], "/v2/draft-models"),
        (["models", "pd-modes"], "/v2/pd-modes"),
    ],
)
def test_cli_uses_order_by_false_commands_reject_removed_sort_by_locally(
    command_args: list[str], expected_path: str
):
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "items": [],
                "pagination": {"page": 1, "perPage": 100, "total": 0, "totalPage": 0},
            },
        )

    # Removed --sort-by fails locally at argument parse with 0 HTTP calls
    code_bad, body_bad = _invoke_cli_with_transport(
        [*command_args, "--sort-by", "name"], handler
    )
    assert code_bad == int(ExitCode.ARGUMENT_ERROR), body_bad
    assert body_bad["ok"] is False
    assert body_bad["errors"][0]["code"] == "argument_error"
    assert seen_paths == []

    # Without --sort-by, command succeeds cleanly with zero server_sort_by_ignored warnings
    code_ok, body_ok = _invoke_cli_with_transport(command_args, handler)
    assert code_ok == int(ExitCode.OK), body_ok
    assert expected_path in seen_paths
    warning_codes = {w.get("code") for w in (body_ok.get("warnings") or [])}
    assert "server_sort_by_ignored" not in warning_codes


@pytest.mark.parametrize(
    ("command_args", "expected_path", "expected_params"),
    [
        (
            ["routes", "list", "--name", "demo-route"],
            "/v2/model-routes",
            {"name": "demo-route"},
        ),
        (
            [
                "route-targets",
                "list",
                "--route-name",
                "r1",
                "--model-id",
                "2",
                "--provider-id",
                "3",
            ],
            "/v2/model-route-targets",
            {"route_name": "r1", "model_id": "2", "provider_id": "3"},
        ),
        (
            ["model-providers", "list", "--name", "openai"],
            "/v2/model-providers",
            {"name": "openai"},
        ),
        (
            [
                "backends",
                "list",
                "--include-deprecated",
                "--community",
                "true",
                "--backend-source",
                "community",
            ],
            "/v2/inference-backends",
            {
                "include_deprecated": "true",
                "community": "true",
                "backend_source": "community",
            },
        ),
        (
            [
                "models",
                "my-models",
                "--state",
                "ready",
                "--search",
                "qwen",
                "--categories",
                "llm",
            ],
            "/v2/my-models",
            {"state": "ready", "search": "qwen", "categories": "llm"},
        ),
        (
            ["models", "catalog", "--categories", "embedding", "--search", "bge"],
            "/v2/model-sets",
            {"categories": "embedding", "search": "bge"},
        ),
        (
            ["clusters", "list", "--gpu-instance-enabled", "false"],
            "/v2/clusters",
            {"gpu_instance_enabled": "false"},
        ),
    ],
)
def test_cli_section_33_collection_filters_forward_exact_query_params(
    command_args: list[str],
    expected_path: str,
    expected_params: dict[str, str],
):
    observed: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed.append((request.url.path, dict(request.url.params)))
        return httpx.Response(
            200,
            json={
                "items": [],
                "pagination": {"page": 1, "perPage": 100, "total": 0, "totalPage": 0},
            },
        )

    code, body = _invoke_cli_with_transport(command_args, handler)
    assert code == int(ExitCode.OK), body
    assert body["ok"] is True
    assert any(
        path == expected_path
        and all(params.get(k) == v for k, v in expected_params.items())
        for path, params in observed
    ), f"Expected {expected_path} with {expected_params}, got {observed}"


def test_cli_section_33_preflight_validators_reject_before_http(tmp_path: Path):
    calls: list[tuple[str, str]] = []

    def forbid_http(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        raise AssertionError(
            f"Expected 0 HTTP calls, got {request.method} {request.url.path}"
        )

    # 1. models logs --worker-id without --source with --download-to
    log_out = tmp_path / "model.log"
    code, body = _invoke_cli_with_transport(
        [
            "models",
            "logs",
            "--id",
            "1",
            "--worker-id",
            "2",
            "--download-to",
            str(log_out),
        ],
        forbid_http,
    )
    assert code == int(ExitCode.ARGUMENT_ERROR), body
    assert body["ok"] is False
    assert body["errors"][0]["code"] == "validation_error"
    assert calls == []

    # 2. workers update with neither --maintenance nor --maintenance-message
    code, body = _invoke_cli_with_transport(
        ["workers", "update", "1", "--yes"],
        forbid_http,
    )
    assert code == int(ExitCode.ARGUMENT_ERROR), body
    assert body["ok"] is False
    assert body["errors"][0]["code"] == "validation_error"
    assert calls == []

    # 3. workers update with whitespace-only --maintenance-message
    code, body = _invoke_cli_with_transport(
        ["workers", "update", "1", "--maintenance-message", "   ", "--yes"],
        forbid_http,
    )
    assert code == int(ExitCode.ARGUMENT_ERROR), body
    assert body["ok"] is False
    assert body["errors"][0]["code"] == "validation_error"
    assert calls == []

    # 4. models file-reset on ready model file must stop before POST
    def get_ready_file_handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path == "/v2/model-files/5":
            return httpx.Response(
                200,
                json={
                    "id": 5,
                    "source": "local_path",
                    "local_path": "/models/a",
                    "worker_id": 1,
                    "state": "ready",
                },
            )
        raise AssertionError(f"Unexpected {request.method} {request.url.path}")

    code, body = _invoke_cli_with_transport(
        ["models", "file-reset", "5", "--yes"],
        get_ready_file_handler,
    )
    assert code == int(ExitCode.ARGUMENT_ERROR), body
    assert body["ok"] is False
    assert body["errors"][0]["code"] == "validation_error"
    assert body["errors"][0]["details"]["reason"] == "model_file_already_ready"
    assert all(method != "POST" for method, _ in calls)


# ---------------------------------------------------------------------------
# 3. Section 3.2 Out-of-Scope & Plan C Pruned Route Exclusions
# ---------------------------------------------------------------------------


def test_section_32_out_of_scope_routes_exist_upstream_and_stay_excluded():
    routes = _route_index()
    _, by_cmd = _local_capabilities_schema()
    surface = public_api_surface()
    cli_commands = set(by_cmd)
    expanded_surface_commands: set[str] = set()
    for entry in surface["entries"]:
        parts = entry["command"].split()
        if parts and "/" in parts[-1]:
            prefix_part = " ".join(parts[:-1])
            for action in parts[-1].split("/"):
                expanded_surface_commands.add(f"{prefix_part} {action}".strip())
        else:
            expanded_surface_commands.add(entry["command"])
    surface_resources = {
        res for entry in surface["entries"] for res in entry["resources"]
    }

    # Verify representative Section 3.2 routes genuinely exist in gpustack==2.3.1 api_router
    section_32_upstream_routes = [
        ("POST", "/v2/models/import"),
        ("POST", "/v2/inference-backends/from-yaml"),
        ("PUT", "/v2/inference-backends/{id}/from-yaml"),
        ("GET", "/v2/inference-backends/all"),
        ("GET", "/v2/inference-backends/backend_name/{backend_name}"),
        ("GET", "/v2/clusters/{id}/registration-token"),
        ("GET", "/v2/clusters/{id}/manifests"),
        ("POST", "/v2/clusters/{id}/worker-pools"),
        ("GET", "/v2/worker-pools"),
        ("GET", "/v2/models/{id}/revisions"),
        ("POST", "/v2/models/{id}/rollback"),
        ("POST", "/v2/models/{id}/rollback-preview"),
        ("GET", "/v2/clusters/{id}/dashboard"),
        ("GET", "/v2/workers/{id}/dashboard"),
        ("GET", "/v2/models/{id}/dashboard"),
        ("GET", "/v2/model-instances/{id}/dashboard"),
        ("GET", "/v2/benchmarks/{id}/dashboard"),
        ("GET", "/v2/cache-services/{id}/dashboard"),
        ("POST", "/v2/usage/gateway-metrics"),
        ("WS", "/connect"),
        ("GET", "/v2/benchmark-proxy/v1/models"),
        ("GET", "/v2/ota-sources/{kind}"),
        ("GET", "/v2/source-probe"),
        ("POST", "/auth/login"),
        ("GET", "/token-auth"),
        ("GET", "/grafana/{path:path}"),
        ("GET", "/prometheus/{path:path}"),
        ("GET", "/proxy"),
        ("GET", "/v2/users"),
        ("GET", "/v2/groups"),
        ("GET", "/v2/organizations"),
        ("POST", "/v2/clusters/{cluster_id}/access"),
        ("DELETE", "/v2/clusters/{cluster_id}/access/{principal_id}"),
        ("GET", "/v2/config"),
        ("GET", "/debug/log_level"),
        ("GET", "/update/"),
        ("GET", "/v2/metrics/config"),
        ("GET", "/v2/cacerts"),
        ("GET", "/wasm-plugins/{plugin_name}/{version}/{filename}"),
        ("GET", "/v2/cloud-credentials"),
        ("GET", "/v2/gpu-instances"),
        ("GET", "/v2/gpu-instance-types"),
        ("GET", "/v1-openai/models"),
        ("GET", "/v1/models"),
    ]
    for method, path in section_32_upstream_routes:
        assert (method, path) in routes, f"Expected upstream route {method} {path}"

    # Verify NONE of those out-of-scope or pruned families are exposed as CLI commands or surface entries
    forbidden_cli_prefixes = (
        "auth",
        "token-auth",
        "grafana",
        "prometheus",
        "proxy",
        "users",
        "groups",
        "organizations",
        "worker-pools",
        "ota-sources",
        "source-probe",
        "benchmark-proxy",
        "benchmarks",
        "cloud-credentials",
        "gpu-instances",
        "gpu-instance-",
        "wasm-plugins",
        "cacerts",
        "debug",
        "update",
        "metrics",
        "models import",
        "models export",
        "models adapters",
        "models cache-metrics",
        "models spanning-roles",
        "models file-create",
        "models file-update",
        "models file-delete",
        "models revisions",
        "models rollback",
        "backends create",
        "backends update",
        "backends delete",
        "backends from-yaml",
        "backends all",
        "clusters create",
        "clusters update",
        "clusters delete",
        "clusters set-default",
        "clusters topology-locations",
        "clusters registration-token",
        "clusters manifests",
        "clusters worker-pools",
        "clusters access grant",
        "clusters access revoke",
        "workers delete",
        "workers labels",
        "workers label-options",
        "workers privatekey",
        "model-providers create",
        "model-providers update",
        "model-providers delete",
        "model-providers get-models",
        "model-providers test-model",
        "model-providers test-decision-model",
        "route-targets create",
        "usage gateway-metrics",
    )
    for prefix in forbidden_cli_prefixes:
        assert not any(
            cmd == prefix or cmd.startswith(f"{prefix} ") for cmd in cli_commands
        ), f"Out-of-scope or pruned CLI command exposed: {prefix}"
        assert not any(
            cmd == prefix or cmd.startswith(f"{prefix} ")
            for cmd in expanded_surface_commands
        ), f"Out-of-scope or pruned surface command exposed: {prefix}"

    forbidden_resources = {
        "auth",
        "benchmarks",
        "cache_services",
        "grafana",
        "prometheus",
        "worker_pools",
        "model_revisions",
        "ota_sources",
        "source_probe",
        "benchmark_proxy",
        "cloud_credentials",
        "gpu_instances",
        "gpu_instance_types",
        "wasm_plugins",
        "cacerts",
        "groups",
        "server_config",
    }
    assert not (surface_resources & forbidden_resources)

    # Browser 302 */dashboard sub-routes are excluded
    for parent_cmd in (
        "clusters",
        "workers",
        "models",
        "instances",
    ):
        assert f"{parent_cmd} dashboard" not in cli_commands

    # Check pruned flags do not leak on retained commands
    assert "--preview-file" not in _command_flags(by_cmd["clusters topology"])
    assert "--new-name" not in _command_flags(by_cmd["workers update"])
    assert "--labels-json" not in _command_flags(by_cmd["workers update"])


# ---------------------------------------------------------------------------
# 4. Pruned Commands Parse Rejection & Retained Scope Pre-Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command_args",
    [
        ["route-targets", "create", "--route-id", "1", "--model-id", "2"],
        ["workers", "delete", "1"],
        ["workers", "delete", "--name", "worker-1"],
        ["clusters", "delete", "1"],
        ["clusters", "delete", "--name", "cluster-1"],
        ["benchmarks", "list"],
        ["clusters", "create", "--name", "c1", "--provider", "Docker"],
        ["backends", "update", "1", "--description", "test"],
        ["model-providers", "create", "-f", "prov.json"],
        ["workers", "privatekey", "1", "--save-to", "key.pem"],
        ["models", "file-update", "5", "--cleanup-on-delete", "true"],
    ],
)
@pytest.mark.parametrize("with_yes", [False, True])
def test_pruned_commands_rejected_at_parse_with_zero_http_calls(
    command_args: list[str],
    with_yes: bool,
    tmp_path: Path,
):
    attempted_http: list[tuple[str, str]] = []

    def forbid_any_http(request: httpx.Request) -> httpx.Response:
        attempted_http.append((request.method, str(request.url)))
        raise AssertionError(
            f"Pruned command {command_args!r} must issue 0 HTTP calls, attempted {request.method} {request.url}"
        )

    full_args = [*command_args, "--yes"] if with_yes else list(command_args)

    # 1. Configured environment: fails at CLI parse with Exit 2 and 0 HTTP calls
    code, body = _invoke_cli_with_transport(full_args, forbid_any_http)
    assert code == int(ExitCode.ARGUMENT_ERROR), (
        f"Expected ExitCode.ARGUMENT_ERROR (2) for {full_args!r}, got {code}: {body}"
    )
    assert body["ok"] is False
    assert body["errors"][0]["code"] == "argument_error"
    assert attempted_http == []

    # 2. Unconfigured environment: still fails at CLI parse with Exit 2, NOT Exit 3/6
    code_unconf, body_unconf = _invoke_cli_unconfigured(full_args, tmp_path)
    assert code_unconf == int(ExitCode.ARGUMENT_ERROR), (
        f"Expected ExitCode.ARGUMENT_ERROR (2) unconfigured for {full_args!r}, got {code_unconf}: {body_unconf}"
    )
    assert body_unconf["ok"] is False
    assert body_unconf["errors"][0]["code"] == "argument_error"


def test_capabilities_api_surface_has_empty_write_restrictions_after_pruning():
    assert CLI_WRITE_RESTRICTIONS == {}
    surface = public_api_surface()
    assert surface["execution_restrictions"] == {}
    _, by_cmd = _local_capabilities_schema()
    assert all("execution_restriction" not in entry for entry in by_cmd.values())


def test_scope_pre_guards_deploy_evaluate_missing_cluster_id_and_workers_update_org_scope(
    tmp_path: Path,
):
    calls: list[tuple[str, str]] = []

    def forbid_http(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        raise AssertionError(
            f"Expected 0 HTTP calls, got {request.method} {request.url.path}"
        )

    # 1. deploy evaluate without cluster_id must reject preflight with 0 HTTP requests
    eval_file = _write_private_json(
        tmp_path / "eval_missing_cluster.json",
        {
            "model_specs": [
                {"name": "m1", "source": "local_path", "local_path": "/models/m1"}
            ]
        },
    )
    code, body = _invoke_cli_with_transport(
        ["deploy", "evaluate", "-f", str(eval_file)],
        forbid_http,
    )
    assert code == int(ExitCode.ARGUMENT_ERROR), body
    assert body["ok"] is False
    assert body["errors"][0]["code"] == "validation_error"
    assert calls == []

    # 2. workers update with mismatched requested organization scope must stop before PUT
    def worker_get_handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path == "/v2/workers/1":
            return httpx.Response(
                200,
                json={
                    "id": 1,
                    "name": "worker-1",
                    "owner_principal_id": 42,
                    "labels": {"zone": "a"},
                    "maintenance": {"enabled": False, "message": None},
                },
            )
        raise AssertionError(f"Unexpected {request.method} {request.url.path}")

    code, body = _invoke_cli_with_transport(
        ["workers", "update", "1", "--maintenance", "enabled", "--yes"],
        worker_get_handler,
        headers={"X-Organization-Id": "99"},
    )
    assert code == int(ExitCode.ARGUMENT_ERROR), body
    assert body["ok"] is False
    assert body["errors"][0]["code"] == "validation_error"
    assert body["errors"][0]["details"]["reason"] == "organization_mismatch"
    assert body["errors"][0]["details"]["request_outcome"] == "not_sent"
    assert all(method != "PUT" for method, _ in calls)
