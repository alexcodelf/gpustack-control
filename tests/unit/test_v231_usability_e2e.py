"""Opaque-box 4-tier E2E usability and v2.3.1 feature suite for ``gpustackctl``.

Covers the retained Plan C Option A CLI surface across four structured tiers:
- Tier 1: Happy-path functional coverage for retained v2.3.1 features & usability contracts.
- Tier 2: Boundary, corner, and negative/error coverage (including pruned command/flag guards).
- Tier 3: Cross-feature pairwise interaction coverage.
- Tier 4: Real-world multi-step user & agent E2E workflows.

All fast tests invoke ``gpustack_ctl.cli.main`` opaque-box against a stateful
``httpx.MockTransport`` server; interactive TTY, piped stdin, and script tests
use subprocess / ``ThreadingHTTPServer`` / ``pty.openpty()`` marked ``@pytest.mark.slow``.
"""

from __future__ import annotations

import copy
import json
import os
import pty
import shlex
import stat
import subprocess
import sys
import threading
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import jsonschema
import pytest

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.core.api_surface import CLI_WRITE_RESTRICTIONS, public_api_surface
from gpustack_ctl.core.exit_codes import ExitCode
from gpustack_ctl.models.model_update_payload import MODEL_UPDATE_SCHEMA

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RecordedRequest:
    method: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]
    content: bytes

    @property
    def json_body(self) -> Any:
        if not self.content:
            return None
        return json.loads(self.content.decode("utf-8"))


@dataclass
class CLIResult:
    code: int
    stdout: str
    stderr: str
    payload: dict[str, Any] | None
    requests: list[RecordedRequest]


class _FakeTTYStream(StringIO):
    def __init__(self, initial: str = "", *, is_tty: bool = False) -> None:
        super().__init__(initial)
        self._is_tty = is_tty

    def isatty(self) -> bool:
        return self._is_tty


class _MockHTTPClientAdapter:
    def __init__(
        self, http: httpx.Client, base_url: str = "http://test-server"
    ) -> None:
        self._http = http
        self.base_url = base_url
        self.versioned_url = f"{base_url}/v2"

    def get_httpx_client(self) -> httpx.Client:
        return self._http

    def with_headers(self, headers: dict[str, str]) -> _MockHTTPClientAdapter:
        return self

    def close(self) -> None:
        self._http.close()


class MockGPUStackServer:
    """Stateful opaque-box mock GPUStack v2.3.1 server for MockTransport & HTTP."""

    def __init__(self) -> None:
        self.requests: list[RecordedRequest] = []
        self.error_overrides: dict[tuple[str, str], tuple[int, Any]] = {}
        self.text_overrides: dict[tuple[str, str], tuple[int, str, dict[str, str]]] = {}
        self.binary_overrides: dict[
            tuple[str, str], tuple[int, bytes, dict[str, str]]
        ] = {}
        self.async_restart_models: set[int] = set()
        self.async_delete_models: set[int] = set()
        self.model_delete_polls: dict[int, int] = {}
        self.model_restart_polls: dict[int, int] = {}

        self.clusters: list[dict[str, Any]] = [
            {
                "id": 1,
                "name": "default-cluster",
                "description": "Primary cluster",
                "provider": "Docker",
                "state": "ready",
                "workers": 2,
                "ready_workers": 2,
                "gpus": 4,
                "models": 1,
                "is_default": True,
                "gpu_instance_enabled": False,
                "worker_config": {"huggingface_token": "hf_cluster_secret"},
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            },
            {
                "id": 2,
                "name": "gpu-cloud-cluster",
                "description": "Secondary cluster",
                "provider": "Docker",
                "state": "ready",
                "workers": 1,
                "ready_workers": 1,
                "gpus": 2,
                "models": 0,
                "is_default": False,
                "gpu_instance_enabled": True,
                "created_at": "2026-10-02T00:00:00Z",
                "updated_at": "2026-10-02T00:00:00Z",
            },
        ]
        self.workers: list[dict[str, Any]] = [
            {
                "id": 1,
                "name": "worker-1",
                "uuid": "w-uuid-1",
                "cluster_id": 1,
                "ip": "127.0.0.1",
                "state": "ready",
                "gpus": 2,
                "owner_principal_id": 42,
                "labels": {"zone": "a", "rack": "r1"},
                "maintenance": {"enabled": False, "message": None},
                "status": {
                    "cpu": {"utilization_rate": 12.0},
                    "memory": {"utilization_rate": 30.0},
                },
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            },
            {
                "id": 2,
                "name": "worker-2",
                "uuid": "w-uuid-2",
                "cluster_id": 1,
                "ip": "127.0.0.1",
                "state": "ready",
                "gpus": 2,
                "owner_principal_id": 42,
                "labels": {"zone": "b"},
                "maintenance": {"enabled": False, "message": None},
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            },
        ]
        self.gpu_devices: list[dict[str, Any]] = [
            {
                "id": "1-0",
                "name": "NVIDIA A100",
                "index": 0,
                "cluster_id": 1,
                "worker_id": 1,
                "worker_name": "worker-1",
                "vendor": "nvidia",
                "temperature": 52,
                "core": {"utilization_rate": 40.0},
                "memory": {"utilization_rate": 50.0, "total": 85899345920},
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            }
        ]
        self.models: list[dict[str, Any]] = [
            {
                "id": 10,
                "name": "demo",
                "description": "Demo model",
                "source": "local_path",
                "local_path": "/models/demo",
                "huggingface_repo_id": None,
                "huggingface_filename": None,
                "model_scope_model_id": None,
                "model_scope_file_path": None,
                "cluster_id": 1,
                "backend": "vLLM",
                "backend_version": "0.11.0",
                "backend_parameters": [
                    "--max-model-len=262144",
                    "--reasoning-parser=qwen3",
                    "--enable-auto-tool-choice",
                    "--tool-call-parser=qwen3_coder",
                    "--kv-cache-dtype=fp8",
                ],
                "env": {"CUDA_VISIBLE_DEVICES": "0"},
                "image_name": None,
                "run_command": None,
                "replicas": 1,
                "ready_replicas": 1,
                "categories": ["llm"],
                "placement_strategy": "spread",
                "distributed_inference_across_workers": False,
                "cpu_offloading": False,
                "distributable": False,
                "generic_proxy": False,
                "restart_on_error": True,
                "revision_history_limit": 10,
                "worker_selector": None,
                "gpu_selector": None,
                "gpu_type_selector": None,
                "extended_kv_cache": None,
                "speculative_config": None,
                "scaling_schedule": None,
                "lora_list": None,
                "native_anthropic_api": False,
                "owner_principal_id": 42,
                "meta": {
                    "gpustack_control_deployment_name": "demo",
                    "gpustack_control_route_name": "demo",
                    "gpustack_control_plan_hash": "a" * 64,
                    "gpustack_control_plan_id": "plan-" + "a" * 12,
                    "gpustack_control_selection": "recommended",
                    "max_model_len": 262144,
                },
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            }
        ]
        self.instances: list[dict[str, Any]] = [
            {
                "id": 20,
                "model_id": 10,
                "model_name": "demo",
                "name": "demo-inst-20",
                "worker_id": 1,
                "worker_name": "worker-1",
                "cluster_id": 1,
                "state": "running",
                "backend": "vLLM",
                "spec_digest": "digest-v1",
                "restart_count": 0,
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            }
        ]
        self.model_files: list[dict[str, Any]] = [
            {
                "id": 5,
                "source": "local_path",
                "local_path": "/models/demo",
                "local_dir": "/models",
                "worker_id": 1,
                "cleanup_on_delete": False,
                "state": "ready",
                "resolved_paths": ["/models/demo"],
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            },
            {
                "id": 6,
                "source": "huggingface",
                "huggingface_repo_id": "org/stalled-model",
                "worker_id": 1,
                "cleanup_on_delete": False,
                "state": "error",
                "state_message": "Download stalled",
                "resolved_paths": [],
                "created_at": "2026-10-02T00:00:00Z",
                "updated_at": "2026-10-02T00:00:00Z",
            },
        ]
        self.routes: list[dict[str, Any]] = [
            {
                "id": 7,
                "name": "demo",
                "effective_name": "demo",
                "description": "Demo route",
                "categories": ["llm"],
                "targets": 1,
                "ready_targets": 1,
                "access_policy": "authed",
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            },
            {
                "id": 8,
                "name": "embed-route",
                "effective_name": "embed-route",
                "description": "Embedding route",
                "categories": ["embedding"],
                "targets": 1,
                "ready_targets": 1,
                "access_policy": "authed",
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            },
        ]
        self.route_targets: list[dict[str, Any]] = [
            {
                "id": 8,
                "route_id": 7,
                "route_name": "demo",
                "model_id": 10,
                "provider_id": None,
                "name": "target-1",
                "weight": 100,
                "state": "active",
                "fallback_status_codes": None,
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            }
        ]
        self.api_keys: list[dict[str, Any]] = [
            {
                "id": 3,
                "name": "ci-key",
                "user_id": 42,
                "scope": ["management", "inference"],
                "expires_at": None,
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            }
        ]
        self.model_providers: list[dict[str, Any]] = [
            {
                "id": 4,
                "name": "openai-main",
                "description": "OpenAI provider",
                "config": {
                    "type": "openai",
                    "openai_base_url": "https://api.openai.com/v1",
                },
                "models": [{"name": "gpt-4o"}],
                "api_tokens": [{"hash": "a" * 64}],
                "timeout": 120,
                "proxy_url": None,
                "proxy_timeout": None,
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            }
        ]
        self.backends: list[dict[str, Any]] = [
            {
                "id": 1,
                "backend_name": "vLLM",
                "is_built_in": True,
                "backend_source": "built_in",
                "default_version": "0.11.0",
                "enabled": True,
                "owner_principal_id": None,
                "versions": [{"version": "0.11.0", "is_deprecated": False}],
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            },
            {
                "id": 2,
                "backend_name": "my-vllm-custom",
                "is_built_in": False,
                "backend_source": "custom",
                "default_version": "1.0.0-custom",
                "default_run_command": None,
                "default_entrypoint": None,
                "default_env": None,
                "default_backend_param": None,
                "common_parameters": None,
                "parameter_format": None,
                "health_check_path": None,
                "description": "Custom backend",
                "version_configs": {"1.0.0-custom": {"image_name": "custom:1.0"}},
                "enabled": True,
                "owner_principal_id": 42,
                "versions": [{"version": "1.0.0-custom", "is_deprecated": False}],
                "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z",
            },
        ]
        self.topology: dict[str, Any] = {
            "layers": [{"name": "rack", "primary_key": "rack"}],
            "nodes": [],
            "locations": [],
        }

    def _paginated(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "items": copy.deepcopy(items),
            "pagination": {
                "page": 1,
                "perPage": 20,
                "total": len(items),
                "totalPage": 1,
            },
        }

    def _find(self, items: list[dict[str, Any]], item_id: Any) -> dict[str, Any] | None:
        return next((item for item in items if str(item["id"]) == str(item_id)), None)

    def handler(self, request: httpx.Request) -> httpx.Response:
        rec = RecordedRequest(
            method=request.method,
            path=request.url.path,
            query={k: request.url.params.get_list(k) for k in request.url.params},
            headers=dict(request.headers),
            content=request.content,
        )
        self.requests.append(rec)
        key = (request.method, request.url.path)
        if key in self.error_overrides:
            status_code, body = self.error_overrides[key]
            return httpx.Response(status_code, json=body)
        if key in self.text_overrides:
            status_code, text, headers = self.text_overrides[key]
            return httpx.Response(status_code, text=text, headers=headers)
        if key in self.binary_overrides:
            status_code, raw, headers = self.binary_overrides[key]
            return httpx.Response(status_code, content=raw, headers=headers)

        path = request.url.path
        method = request.method
        params = request.url.params

        # Basic health & identity
        if path == "/healthz":
            return httpx.Response(200, text="ok")
        if path == "/readyz":
            return httpx.Response(200, text="ready")
        if path == "/version":
            return httpx.Response(200, json={"version": "v2.3.1"})
        if path == "/openapi.json":
            model_props = {
                field: (
                    {"type": "boolean", "default": False}
                    if field == "native_anthropic_api"
                    else {}
                )
                for field in sorted(set(MODEL_UPDATE_SCHEMA) | {"native_anthropic_api"})
            }
            return httpx.Response(
                200,
                json={
                    "openapi": "3.1.0",
                    "info": {"version": "v2.3.1"},
                    "paths": {
                        "/v2/models/{id}": {
                            "put": {
                                "requestBody": {
                                    "required": True,
                                    "content": {
                                        "application/json": {
                                            "schema": {
                                                "$ref": "#/components/schemas/ModelUpdate"
                                            }
                                        }
                                    },
                                }
                            }
                        },
                        "/v2/models/{id}/restart": {"post": {}},
                        "/v2/dashboard": {"get": {}},
                    },
                    "components": {
                        "schemas": {
                            name: {"type": "object", "properties": model_props}
                            for name in ("ModelCreate", "ModelUpdate", "ModelPublic")
                        }
                    },
                },
            )
        if path == "/v2/users/me":
            return httpx.Response(
                200,
                json={
                    "id": 42,
                    "username": "e2e-admin",
                    "is_admin": True,
                    "organization_id": 42,
                },
            )
        if path == "/v2/users/me/organizations":
            return httpx.Response(
                200,
                json=self._paginated([{"id": 42, "name": "default", "role": "owner"}]),
            )

        # Clusters (read-only)
        if method == "GET" and path == "/v2/clusters":
            items = list(self.clusters)
            if "gpu_instance_enabled" in params:
                want = params["gpu_instance_enabled"] == "true"
                items = [
                    c for c in items if bool(c.get("gpu_instance_enabled")) is want
                ]
            if "name" in params:
                items = [c for c in items if c["name"] == params["name"]]
            return httpx.Response(200, json=self._paginated(items))
        if (
            method == "GET"
            and path.startswith("/v2/clusters/")
            and path.endswith("/topology")
        ):
            return httpx.Response(200, json=copy.deepcopy(self.topology))
        if (
            method == "GET"
            and path.startswith("/v2/clusters/")
            and path.endswith("/access")
        ):
            return httpx.Response(200, json=[])
        if method == "GET" and path.startswith("/v2/clusters/"):
            cid = path.split("/")[3]
            cluster = self._find(self.clusters, cid)
            if not cluster:
                return httpx.Response(404, json={"message": "Cluster not found"})
            return httpx.Response(200, json=copy.deepcopy(cluster))

        # Workers (read + narrowed maintenance update)
        if method == "GET" and path == "/v2/workers":
            if params.get("watch") == "true":
                sse = 'data: {"type": 1, "data": {"id": 1, "name": "worker-1", "labels": {"zone": "a", "api_key": "wk_sse_leak"}}}\n\n'
                return httpx.Response(
                    200, text=sse, headers={"Content-Type": "text/event-stream"}
                )
            items = list(self.workers)
            if "name" in params:
                items = [w for w in items if w["name"] == params["name"]]
            return httpx.Response(200, json=self._paginated(items))
        if method in {"GET", "PUT"} and path.startswith("/v2/workers/"):
            wid = path.split("/")[3]
            worker = self._find(self.workers, wid)
            if not worker:
                return httpx.Response(404, json={"message": "Worker not found"})
            if method == "PUT":
                patch_body = rec.json_body or {}
                for k, v in patch_body.items():
                    if k == "maintenance" and isinstance(v, dict):
                        worker["maintenance"] = v
                    else:
                        worker[k] = v
            return httpx.Response(200, json=copy.deepcopy(worker))

        # GPU Devices (read-only)
        if method == "GET" and path == "/v2/gpu-devices":
            if params.get("watch") == "true":
                sse = 'data: {"type": 1, "data": {"id": "1-0", "name": "NVIDIA A100"}}\n\n'
                return httpx.Response(
                    200, text=sse, headers={"Content-Type": "text/event-stream"}
                )
            return httpx.Response(200, json=self._paginated(self.gpu_devices))
        if method == "GET" and path.startswith("/v2/gpu-devices/"):
            gid = path.split("/")[3]
            device = self._find(self.gpu_devices, gid)
            if not device:
                return httpx.Response(404, json={"message": "GPU device not found"})
            return httpx.Response(200, json=copy.deepcopy(device))

        # Inference Backends (read-only)
        if method == "GET" and path == "/v2/inference-backends/list":
            items = [
                {
                    "backend_name": b["backend_name"],
                    "is_built_in": b["is_built_in"],
                    "default_version": b["default_version"],
                    "default_backend_param": [],
                    "versions": b["versions"],
                    "enabled": b["enabled"],
                    "backend_source": b["backend_source"],
                    "source_name": "Custom" if not b["is_built_in"] else "Built-in",
                    "source_type": b["backend_source"],
                }
                for b in self.backends
            ]
            return httpx.Response(200, json={"items": items})
        if method == "GET" and path == "/v2/inference-backends":
            items = list(self.backends)
            if "backend_source" in params:
                items = [
                    b for b in items if b["backend_source"] == params["backend_source"]
                ]
            return httpx.Response(200, json=self._paginated(items))
        if method == "GET" and path.startswith("/v2/inference-backends/"):
            bid = path.split("/")[3]
            backend = self._find(self.backends, bid)
            if not backend:
                return httpx.Response(404, json={"message": "Backend not found"})
            return httpx.Response(200, json=copy.deepcopy(backend))

        # Models & Model Files & Instances
        if method == "GET" and path == "/v2/models":
            if params.get("watch") == "true":
                sse = 'data: {"type": 1, "data": {"id": 10, "name": "demo"}}\n\n'
                return httpx.Response(
                    200, text=sse, headers={"Content-Type": "text/event-stream"}
                )
            return httpx.Response(200, json=self._paginated(self.models))
        if method == "POST" and path == "/v2/models":
            body = rec.json_body or {}
            new_id = max((m["id"] for m in self.models), default=10) + 1
            created = {
                **copy.deepcopy(body),
                "id": new_id,
                "name": body.get("name", f"model-{new_id}"),
                "source": body.get("source", "local_path"),
                "local_path": body.get("local_path"),
                "huggingface_repo_id": body.get("huggingface_repo_id"),
                "cluster_id": body.get("cluster_id", 1),
                "backend": body.get("backend", "vLLM"),
                "replicas": body.get("replicas", 1),
                "ready_replicas": body.get("replicas", 1),
                "categories": body.get("categories", ["llm"]),
                "owner_principal_id": 42,
                "created_at": "2026-10-15T00:00:00Z",
                "updated_at": "2026-10-15T00:00:00Z",
            }
            self.models.append(created)
            if body.get("enable_model_route", True):
                route_id = max((r["id"] for r in self.routes), default=7) + 1
                route_name = created["name"]
                self.routes.append(
                    {
                        "id": route_id,
                        "name": route_name,
                        "effective_name": route_name,
                        "description": f"Route for {route_name}",
                        "categories": copy.deepcopy(created["categories"]),
                        "targets": 1,
                        "ready_targets": 1,
                        "access_policy": "authed",
                        "owner_principal_id": 42,
                        "created_at": "2026-10-15T00:00:00Z",
                        "updated_at": "2026-10-15T00:00:00Z",
                    }
                )
                target_id = max((t["id"] for t in self.route_targets), default=8) + 1
                self.route_targets.append(
                    {
                        "id": target_id,
                        "route_id": route_id,
                        "route_name": route_name,
                        "model_id": new_id,
                        "provider_id": None,
                        "name": route_name,
                        "weight": 100,
                        "state": "active",
                        "fallback_status_codes": None,
                        "created_at": "2026-10-15T00:00:00Z",
                        "updated_at": "2026-10-15T00:00:00Z",
                    }
                )
            return httpx.Response(200, json=copy.deepcopy(created))
        if method == "POST" and path == "/v2/model-evaluations":
            body = rec.json_body or {}
            specs = body.get("model_specs", [])
            cid = str(body.get("cluster_id", 1))
            claim = {"ram": 1024, "vram": 2048}
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "compatible": True,
                            "default_spec": {
                                **dict(spec),
                                "backend": spec.get("backend") or "vLLM",
                            },
                            "compatibility_messages": [],
                            "scheduling_messages": [],
                            "resource_claim": claim,
                            "resource_claim_by_cluster_id": {cid: claim},
                            "error": None,
                            "error_message": None,
                        }
                        for spec in (specs or [{}])
                    ]
                },
            )
        if (
            method == "GET"
            and path.startswith("/v2/models/")
            and path.endswith("/instances")
        ):
            mid = int(path.split("/")[3])
            insts = [i for i in self.instances if i["model_id"] == mid]
            if params.get("watch") == "true":
                sse = 'data: {"type": 1, "data": {"id": 20, "state": "running"}}\n\n'
                return httpx.Response(
                    200, text=sse, headers={"Content-Type": "text/event-stream"}
                )
            return httpx.Response(200, json=self._paginated(insts))
        if (
            method == "POST"
            and path.startswith("/v2/models/")
            and path.endswith("/restart")
        ):
            mid = int(path.split("/")[3])
            if mid in self.async_restart_models:
                self.model_restart_polls[mid] = 0
                for inst in self.instances:
                    if inst["model_id"] == mid:
                        inst["id"] += 100
                        inst["name"] = f"demo-inst-{inst['id']}"
                        inst["spec_digest"] = "digest-v2"
                        inst["state"] = "running"
                return httpx.Response(
                    202,
                    json={
                        "model_id": mid,
                        "accepted": True,
                        "completed": False,
                        "phase": "stopping",
                        "spec_digest": "digest-v2",
                        "restarted": True,
                        "deleted_instances": [],
                    },
                )
            return httpx.Response(
                200, json={"restarted": True, "deleted_instances": [20]}
            )
        if path.startswith("/v2/models/") and len(path.split("/")) == 4:
            mid = int(path.split("/")[3])
            model = self._find(self.models, mid)
            if not model:
                return httpx.Response(404, json={"message": "Model not found"})
            if method == "GET":
                if mid in self.model_delete_polls:
                    self.model_delete_polls[mid] += 1
                    if self.model_delete_polls[mid] >= 2:
                        self.models = [m for m in self.models if m["id"] != mid]
                        return httpx.Response(404, json={"message": "Model not found"})
                    return httpx.Response(
                        200,
                        json={
                            **copy.deepcopy(model),
                            "deleted_at": "2026-10-15T00:01:00Z",
                        },
                    )
                return httpx.Response(200, json=copy.deepcopy(model))
            if method == "PUT":
                patch_body = rec.json_body or {}
                model.update(patch_body)
                return httpx.Response(200, json=copy.deepcopy(model))
            if method == "DELETE":
                if mid in self.async_delete_models:
                    self.model_delete_polls[mid] = 0
                    model["deleted_at"] = "2026-10-15T00:01:00Z"
                    return httpx.Response(
                        202,
                        json={
                            "id": mid,
                            "deleted": False,
                            "cleanup_pending": True,
                            "deleted_at": "2026-10-15T00:01:00Z",
                        },
                    )
                self.models = [m for m in self.models if m["id"] != mid]
                return httpx.Response(200, json={"deleted": True})

        if method == "GET" and path == "/v2/model-files":
            if params.get("watch") == "true":
                sse = 'data: {"type": 1, "data": {"id": 5, "state": "ready"}}\n\n'
                return httpx.Response(
                    200, text=sse, headers={"Content-Type": "text/event-stream"}
                )
            return httpx.Response(200, json=self._paginated(self.model_files))
        if (
            method == "POST"
            and path.startswith("/v2/model-files/")
            and path.endswith("/reset")
        ):
            fid = path.split("/")[3]
            mf = self._find(self.model_files, fid)
            if not mf:
                return httpx.Response(404, json={"message": "Model file not found"})
            mf["state"] = "downloading"
            mf["state_message"] = None
            return httpx.Response(200, json=copy.deepcopy(mf))
        if method == "GET" and path.startswith("/v2/model-files/"):
            fid = path.split("/")[3]
            mf = self._find(self.model_files, fid)
            if not mf:
                return httpx.Response(404, json={"message": "Model file not found"})
            return httpx.Response(200, json=copy.deepcopy(mf))

        if method == "GET" and path == "/v2/model-instances":
            if params.get("watch") == "true":
                sse = 'data: {"type": 1, "data": {"id": 20, "state": "running"}}\n\n'
                return httpx.Response(
                    200, text=sse, headers={"Content-Type": "text/event-stream"}
                )
            return httpx.Response(200, json=self._paginated(self.instances))
        if (
            method == "GET"
            and path.startswith("/v2/model-instances/")
            and path.endswith("/log-options")
        ):
            return httpx.Response(
                200,
                json={
                    "main_worker_id": 1,
                    "workers": [{"worker_id": 1, "sources": ["s1"]}],
                },
            )
        if (
            method == "GET"
            and path.startswith("/v2/model-instances/")
            and path.endswith("/logs/download")
        ):
            if params.get("worker_id") is not None and params.get("source") is None:
                return httpx.Response(
                    400, json={"message": "worker_id requires a source for downloads"}
                )
            return httpx.Response(
                200,
                content=b"2026-10-15 INFO ready\n",
                headers={"Content-Disposition": "attachment; filename=instance-20.log"},
            )
        if (
            method == "GET"
            and path.startswith("/v2/model-instances/")
            and path.endswith("/logs")
        ):
            if params.get("follow") == "true":
                return httpx.Response(
                    200,
                    text="2026-10-15 INFO serving\n",
                    headers={"Content-Type": "text/plain"},
                )
            return httpx.Response(
                200,
                text=(
                    "(APIServer pid=1) INFO 09-19 14:00:00 [api_utils.py:272] non-default args: "
                    + repr(
                        {
                            "enable_auto_tool_choice": True,
                            "tool_call_parser": "qwen3_coder",
                            "reasoning_parser": "qwen3",
                            "max_model_len": 262144,
                        }
                    )
                    + "\n(EngineCore pid=2) INFO 09-19 14:00:01 [core.py:122] Initializing a V1 LLM engine (v0.28.0) with config: "
                    "model='local', max_seq_len=262144, kv_cache_dtype=fp8, tensor_parallel_size=1, pipeline_parallel_size=1, speculative_config=None\n"
                ),
            )
        if method in {"GET", "DELETE"} and path.startswith("/v2/model-instances/"):
            iid = int(path.split("/")[3])
            inst = self._find(self.instances, iid)
            if not inst:
                return httpx.Response(404, json={"message": "Instance not found"})
            if method == "DELETE":
                self.instances = [i for i in self.instances if i["id"] != iid]
                self.instances.append(
                    {
                        **inst,
                        "id": iid + 1,
                        "name": f"demo-inst-{iid + 1}",
                        "spec_digest": "digest-v2",
                        "state": "running",
                    }
                )
                return httpx.Response(200, json={"deleted": True})
            return httpx.Response(200, json=copy.deepcopy(inst))

        if method == "GET" and path == "/v2/model-sets":
            return httpx.Response(
                200,
                json=self._paginated(
                    [{"id": 1, "name": "bge-large-en", "categories": ["embedding"]}]
                ),
            )
        if method == "GET" and path == "/v2/pd-modes":
            return httpx.Response(
                200, json=self._paginated([{"id": 1, "name": "standard"}])
            )
        if method == "GET" and path == "/v2/draft-models":
            return httpx.Response(
                200, json=self._paginated([{"id": 1, "name": "eagle-qwen"}])
            )

        # Routes & Route Targets
        if method == "GET" and path == "/v2/model-routes":
            items = list(self.routes)
            if "name" in params:
                items = [r for r in items if r["name"] == params["name"]]
            return httpx.Response(200, json=self._paginated(items))
        if method == "GET" and path == "/v2/my-models":
            if params.get("watch") == "true":
                sse = 'data: {"type": 1, "data": {"id": 7, "name": "demo"}}\n\n'
                return httpx.Response(
                    200, text=sse, headers={"Content-Type": "text/event-stream"}
                )
            return httpx.Response(200, json=self._paginated(self.routes))
        if method == "POST" and path == "/v2/model-routes":
            body = rec.json_body or {}
            new_id = max((r["id"] for r in self.routes), default=7) + 1
            created = {
                "id": new_id,
                "name": body["name"],
                "effective_name": body["name"],
                "targets": 0,
                "ready_targets": 0,
                "access_policy": "authed",
                "created_at": "2026-10-15T00:00:00Z",
                "updated_at": "2026-10-15T00:00:00Z",
            }
            self.routes.append(created)
            return httpx.Response(200, json=copy.deepcopy(created))
        if path.startswith("/v2/model-routes/") and path.endswith("/access"):
            rid = path.split("/")[3]
            route = self._find(self.routes, rid)
            if not route:
                return httpx.Response(404, json={"message": "Route not found"})
            if method in {"POST", "PUT"}:
                route["access_policy"] = (rec.json_body or {}).get(
                    "access_policy", "authed"
                )
            return httpx.Response(
                200, json={"access_policy": route["access_policy"], "principals": []}
            )
        if method in {"GET", "PUT", "DELETE"} and path.startswith("/v2/model-routes/"):
            rid = path.split("/")[3]
            route = self._find(self.routes, rid)
            if not route:
                return httpx.Response(404, json={"message": "Route not found"})
            if method == "PUT":
                route.update(rec.json_body or {})
            elif method == "DELETE":
                self.routes = [r for r in self.routes if str(r["id"]) != str(rid)]
                return httpx.Response(200, json={"deleted": True})
            return httpx.Response(200, json=copy.deepcopy(route))

        if method == "GET" and path == "/v2/model-route-targets":
            return httpx.Response(200, json=self._paginated(self.route_targets))
        if method in {"GET", "PUT", "DELETE"} and path.startswith(
            "/v2/model-route-targets/"
        ):
            tid = path.split("/")[3]
            target = self._find(self.route_targets, tid)
            if not target:
                return httpx.Response(404, json={"message": "Target not found"})
            if method == "PUT":
                target.update(rec.json_body or {})
            elif method == "DELETE":
                self.route_targets = [
                    t for t in self.route_targets if str(t["id"]) != str(tid)
                ]
                return httpx.Response(200, json={"deleted": True})
            return httpx.Response(200, json=copy.deepcopy(target))

        # API keys
        if method == "GET" and path == "/v2/api-keys":
            return httpx.Response(200, json=self._paginated(self.api_keys))
        if method == "GET" and path.startswith("/v2/api-keys/"):
            kid = path.split("/")[3]
            key = self._find(self.api_keys, kid)
            if not key:
                return httpx.Response(404, json={"message": "API key not found"})
            return httpx.Response(200, json=copy.deepcopy(key))

        # Model Providers (read-only)
        if method == "GET" and path == "/v2/model-providers":
            items = list(self.model_providers)
            if "name" in params:
                items = [p for p in items if p["name"] == params["name"]]
            return httpx.Response(200, json=self._paginated(items))
        if method == "GET" and path.startswith("/v2/model-providers/"):
            pid = path.split("/")[3]
            prov = self._find(self.model_providers, pid)
            if not prov:
                return httpx.Response(404, json={"message": "Provider not found"})
            return httpx.Response(200, json=copy.deepcopy(prov))

        # Inference smoke endpoints
        if method == "POST" and path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]
                },
            )
        if method == "POST" and path == "/v1/embeddings":
            return httpx.Response(
                200,
                json={"data": [{"embedding": [0.1, 0.2], "index": 0}]},
            )

        return httpx.Response(
            404, json={"message": f"Unhandled mock route: {method} {path}"}
        )


def run_cli(
    tmp_path: Path,
    args: list[str],
    *,
    server: MockGPUStackServer | None = None,
    configured: bool = True,
    env_overrides: dict[str, str | None] | None = None,
    stdin_text: str = "",
    stdin_is_tty: bool = False,
    stdout_is_tty: bool = False,
    default_json: bool = True,
) -> CLIResult:
    """Invoke ``gpustackctl`` opaque-box via ``main(...)`` with real config/env resolution."""
    srv = server or MockGPUStackServer()
    before = len(srv.requests)
    argv = list(args)
    if default_json and not any(
        flag in argv
        for flag in ("--output", "-o", "--pretty", "--compact", "--help", "-h", "--jq")
    ):
        argv.extend(["--output", "json"])

    env: dict[str, str] = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACKCTL_STATE_DIR": str(tmp_path / "state"),
        "NO_PROXY": "127.0.0.1,test-server",
    }
    if configured:
        env["GPUSTACK_URL"] = "http://test-server"
        env["GPUSTACK_API_KEY"] = "test-mgmt-secret-key"
        env["GPUSTACK_INFERENCE_API_KEY"] = "test-inf-secret-key"
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v

    stdout = _FakeTTYStream("", is_tty=stdout_is_tty)
    stderr = _FakeTTYStream("", is_tty=stdout_is_tty)
    stdin = _FakeTTYStream(stdin_text, is_tty=stdin_is_tty)

    def _client_obj(_settings: Any) -> Any:
        http = httpx.Client(
            base_url="http://test-server/v2",
            headers={
                "Authorization": f"Bearer {env.get('GPUSTACK_API_KEY', 'test-mgmt-secret-key')}"
            },
            transport=httpx.MockTransport(srv.handler),
        )
        adapter = _MockHTTPClientAdapter(http)
        return type(
            "MockClient",
            (),
            {
                "http_client": adapter,
                "inference_client_factory": lambda self: httpx.AsyncClient(
                    base_url="http://test-server",
                    transport=httpx.MockTransport(srv.handler),
                    trust_env=False,
                ),
                "close": http.close,
            },
        )()

    with (
        patch.dict(os.environ, env, clear=True),
        patch("gpustack_ctl.core.context.build_client", side_effect=_client_obj),
        patch("sys.stdin", stdin),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ):
        try:
            code = int(main(argv))
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 0

    out_text = stdout.getvalue()
    err_text = stderr.getvalue()
    parsed: dict[str, Any] | None = None
    with suppress(ValueError, TypeError):
        candidate = json.loads(out_text)
        if isinstance(candidate, dict):
            parsed = candidate
    return CLIResult(
        code=code,
        stdout=out_text,
        stderr=err_text,
        payload=parsed,
        requests=srv.requests[before:],
    )


def _write_file(path: Path, content: str, mode: int = 0o600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(mode)
    return path


def _write_0644_config(tmp_path: Path, *, with_default: bool = True) -> Path:
    cfg_dir = tmp_path / "gpustackctl"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg_dir / "config.toml"
    body = (
        'default_profile = "prod"\n\n' if with_default else ""
    ) + '[profiles.prod]\nurl = "http://test-server"\napi_key = "config-secret"\n'
    cfg.write_text(body, encoding="utf-8")
    cfg.chmod(0o644)
    return cfg


def _assert_parser_rejected(
    res: CLIResult, *, offending: str | None = None, context: Any = None
) -> None:
    """Assert argparse rejected a pruned flag or subcommand before any HTTP call.

    ``offending`` is the removed flag (``unrecognized argument``) or the removed
    subcommand/group name (``invalid choice``) that must appear in the message.
    """
    assert res.code == int(ExitCode.ARGUMENT_ERROR), (context, res.stdout)
    assert res.requests == [], context
    assert res.payload and res.payload["errors"], (context, res.stdout)
    err = res.payload["errors"][0]
    assert err["code"] == "argument_error", (context, err)
    message = err["message"]
    assert "unrecognized argument" in message or "invalid choice" in message, (
        context,
        message,
    )
    if offending is not None:
        assert offending in message, (context, message)


@contextmanager
def _http_subprocess_cli(tmp_path: Path, server: MockGPUStackServer | None = None):
    """Real subprocess + ThreadingHTTPServer + optional PTY harness for slow tests."""
    srv = server or MockGPUStackServer()

    class _Handler(BaseHTTPRequestHandler):
        def _handle(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b""
            req = httpx.Request(
                self.command,
                f"http://127.0.0.1:{self.server.server_port}{self.path}",
                headers=dict(self.headers),
                content=body,
            )
            resp = srv.handler(req)
            self.send_response(resp.status_code)
            for hk, hv in resp.headers.items():
                if hk.lower() not in {"content-length", "transfer-encoding"}:
                    self.send_header(hk, hv)
            self.send_header("Content-Length", str(len(resp.content)))
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(resp.content)

        do_GET = _handle
        do_POST = _handle
        do_PUT = _handle
        do_DELETE = _handle

        def log_message(self, *args: Any) -> None:
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()

    base_env = {
        "GPUSTACK_URL": f"http://127.0.0.1:{httpd.server_port}",
        "GPUSTACK_API_KEY": "subproc-mgmt-secret",
        "GPUSTACK_INFERENCE_API_KEY": "subproc-inf-secret",
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACKCTL_STATE_DIR": str(tmp_path / "state"),
        "NO_PROXY": "127.0.0.1",
        "PYTHONPATH": str(ROOT / "src"),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    }

    def run_subproc(
        *args: str,
        tty: bool = False,
        input_text: str | None = None,
        env_overrides: dict[str, str | None] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = dict(base_env)
        for k, v in (env_overrides or {}).items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
        master = slave = None
        try:
            if tty:
                master, slave = pty.openpty()
                if input_text is not None:
                    os.write(master, input_text.encode("utf-8"))
                return subprocess.run(
                    [sys.executable, "-B", "-m", "gpustack_ctl", *args],
                    cwd=tmp_path,
                    env=env,
                    stdin=slave,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            return subprocess.run(
                [sys.executable, "-B", "-m", "gpustack_ctl", *args],
                cwd=tmp_path,
                env=env,
                input=input_text,
                stdin=None if input_text is not None else subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
        finally:
            if slave is not None:
                with suppress(OSError):
                    os.close(slave)
            if master is not None:
                with suppress(OSError):
                    os.close(master)

    try:
        yield srv, run_subproc, base_env
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


# =============================================================================
# TIER 1: Happy-Path Feature Coverage (Retained Plan C Option A Surface)
# =============================================================================


# --- F3/F4: Retained Clusters read-only surface (list, get, access, topology) ---
def test_t1_f3_clusters_get_and_access_by_id_and_name(tmp_path: Path) -> None:
    r_get = run_cli(tmp_path, ["clusters", "get", "--name", "default-cluster"])
    r_acc = run_cli(tmp_path, ["clusters", "access", "1"])
    assert r_get.code == 0, r_get.stderr
    assert r_acc.code == 0, r_acc.stderr
    assert "hf_cluster_secret" not in r_get.stdout
    assert any(
        r.method == "GET" and r.path == "/v2/clusters/1/access" for r in r_acc.requests
    )


def test_t1_f4_clusters_topology_read_and_pretty(tmp_path: Path) -> None:
    r_json = run_cli(tmp_path, ["clusters", "topology", "1"])
    r_pretty = run_cli(
        tmp_path,
        ["clusters", "topology", "--name", "default-cluster", "--pretty"],
        default_json=False,
    )
    assert r_json.code == 0, r_json.stderr
    assert r_pretty.code == 0, r_pretty.stderr
    assert any(
        r.method == "GET" and r.path == "/v2/clusters/1/topology"
        for r in r_json.requests
    )


# --- F5: Narrowed Workers update (maintenance only) & inventory inspection ---
def test_t1_f5_workers_update_maintenance_enabled_and_message_yes(
    tmp_path: Path,
) -> None:
    res = run_cli(
        tmp_path,
        [
            "workers",
            "update",
            "1",
            "--maintenance",
            "enabled",
            "--maintenance-message",
            "Scheduled GPU drain",
            "--yes",
        ],
    )
    assert res.code == 0, res.stderr
    puts = [r for r in res.requests if r.method == "PUT" and r.path == "/v2/workers/1"]
    assert len(puts) == 1
    assert puts[0].json_body["maintenance"] == {
        "enabled": True,
        "message": "Scheduled GPU drain",
    }
    assert puts[0].json_body["name"] == "worker-1"


def test_t1_f5_workers_update_by_name_clear_message_confirm(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        [
            "workers",
            "update",
            "--name",
            "worker-1",
            "--maintenance",
            "disabled",
            "--maintenance-message",
            "",
            "--confirm",
        ],
    )
    assert res.code == 0, res.stderr
    puts = [r for r in res.requests if r.method == "PUT" and r.path == "/v2/workers/1"]
    assert len(puts) == 1
    assert puts[0].json_body["maintenance"] == {"enabled": False, "message": None}


def test_t1_f5_workers_update_dry_run_without_yes(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        [
            "workers",
            "update",
            "--name",
            "worker-1",
            "--maintenance",
            "enabled",
            "--dry-run",
        ],
    )
    assert res.code == 0, res.stderr
    assert res.payload and res.payload["data"]["dry_run"] is True
    assert res.payload["data"]["request_outcome"] == "not_sent"
    assert not any(r.method == "PUT" for r in res.requests)


def test_t1_f5_workers_and_gpu_devices_get(tmp_path: Path) -> None:
    r_w = run_cli(tmp_path, ["workers", "get", "--name", "worker-1"])
    r_g = run_cli(tmp_path, ["gpu-devices", "get", "1-0"])
    assert r_w.code == 0, r_w.stderr
    assert r_g.code == 0, r_g.stderr
    assert r_w.payload["data"]["resource"]["id"] == 1
    assert r_g.payload["data"]["resource"]["id"] == "1-0"


# --- F6: Retained Model file inspection & reset ---
def test_t1_f6_models_files_and_file_get(tmp_path: Path) -> None:
    r_list = run_cli(tmp_path, ["models", "files"])
    r_get = run_cli(tmp_path, ["models", "file-get", "5"])
    assert r_list.code == 0, r_list.stderr
    assert r_get.code == 0, r_get.stderr
    assert r_get.payload["data"]["resource"]["id"] == 5


def test_t1_f6_models_file_reset_dry_run_on_stalled_and_ready(tmp_path: Path) -> None:
    r_stalled = run_cli(tmp_path, ["models", "file-reset", "6", "--dry-run"])
    r_ready = run_cli(tmp_path, ["models", "file-reset", "5", "--dry-run"])
    assert r_stalled.code == 0, r_stalled.stderr
    assert r_stalled.payload["data"]["dry_run"] is True
    assert r_stalled.payload["data"]["request_outcome"] == "not_sent"
    assert not any(r.method == "POST" for r in r_stalled.requests)

    assert r_ready.code == 0, r_ready.stderr
    assert r_ready.payload["data"]["preflight_blocker"] == "model_file_already_ready"
    assert any(
        w.get("code") == "model_file_already_ready"
        for w in (r_ready.payload.get("warnings") or [])
    )


def test_t1_f6_models_file_reset_yes_and_confirm_aliases(tmp_path: Path) -> None:
    r_yes = run_cli(tmp_path, ["models", "file-reset", "6", "--yes"])
    assert r_yes.code == 0, r_yes.stderr
    posts = [
        r
        for r in r_yes.requests
        if r.method == "POST" and r.path == "/v2/model-files/6/reset"
    ]
    assert len(posts) == 1

    r_conf = run_cli(tmp_path, ["models", "file-reset", "6", "--confirm"])
    assert r_conf.code == 0, r_conf.stderr
    assert any(
        r.method == "POST" and r.path == "/v2/model-files/6/reset"
        for r in r_conf.requests
    )


# --- F7: Inference backends read-only surface (list, get, catalog) ---
def test_t1_f7_backends_catalog_endpoint(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["backends", "catalog"])
    assert res.code == 0, res.stderr
    assert [(r.method, r.path) for r in res.requests] == [
        ("GET", "/v2/inference-backends/list")
    ]


def test_t1_f7_backends_catalog_cluster_id(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["backends", "catalog", "--cluster-id", "2"])
    assert res.code == 0, res.stderr
    assert res.requests[0].path == "/v2/inference-backends/list"
    assert res.requests[0].query.get("cluster_id") == ["2"]


def test_t1_f7_backends_catalog_preserves_custom_and_versions(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["backends", "catalog"])
    assert res.code == 0, res.stderr
    names = {item["backend_name"] for item in res.payload["data"]["items"]}
    assert {"vLLM", "my-vllm-custom"} <= names


def test_t1_f7_backends_catalog_pretty_and_get(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["backends", "catalog", "--pretty"], default_json=False)
    assert res.code == 0, res.stderr
    assert "vLLM" in res.stdout

    r_get = run_cli(tmp_path, ["backends", "get", "1"])
    assert r_get.code == 0, r_get.stderr
    assert r_get.payload["data"]["resource"]["backend_name"] == "vLLM"


# --- F8: Retained 6 --watch commands & clusters --gpu-instance-enabled ---
def test_t1_f8_clusters_list_gpu_instance_enabled_filter(tmp_path: Path) -> None:
    res_true = run_cli(tmp_path, ["clusters", "list", "--gpu-instance-enabled", "true"])
    res_false = run_cli(
        tmp_path, ["clusters", "list", "--gpu-instance-enabled", "false"]
    )
    assert res_true.code == 0 and res_false.code == 0
    assert res_true.requests[0].query["gpu_instance_enabled"] == ["true"]
    assert res_false.requests[0].query["gpu_instance_enabled"] == ["false"]


def test_t1_f8_workers_and_gpu_devices_watch_jsonl(tmp_path: Path) -> None:
    for cmd in (["workers", "list"], ["gpu-devices", "list"]):
        res = run_cli(
            tmp_path,
            [*cmd, "--watch", "--max-events", "1", "--output", "jsonl"],
            default_json=False,
        )
        assert res.code == 0, (cmd, res.stderr)
        assert res.requests[0].query.get("watch") == ["true"]
        lines = [
            json.loads(line) for line in res.stdout.strip().splitlines() if line.strip()
        ]
        assert lines


def test_t1_f8_models_and_instances_sublists_watch_jsonl(tmp_path: Path) -> None:
    for cmd in (
        ["models", "list"],
        ["models", "files"],
        ["models", "my-models"],
        ["instances", "list", "--model-id", "10"],
    ):
        res = run_cli(
            tmp_path,
            [*cmd, "--watch", "--max-events", "1", "--output", "jsonl"],
            default_json=False,
        )
        assert res.code == 0, (cmd, res.stderr)
        assert any(r.query.get("watch") == ["true"] for r in res.requests)


# --- F9: All 10 retained --sort-by commands (upstream uses_order_by=True) ---
def test_t1_f9_route_targets_sort_by(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["route-targets", "list", "--sort-by=-weight,id"])
    assert res.code == 0, res.stderr
    assert res.requests[0].query.get("sort_by") == ["-weight,id"]


def test_t1_f9_gpu_devices_sort_by(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["gpu-devices", "list", "--sort-by=-temperature"])
    assert res.code == 0, res.stderr
    assert res.requests[0].query.get("sort_by") == ["-temperature"]


def test_t1_f9_api_keys_and_model_providers_sort_by(tmp_path: Path) -> None:
    r1 = run_cli(tmp_path, ["api-keys", "list", "--sort-by", "expires_at"])
    r2 = run_cli(tmp_path, ["model-providers", "list", "--sort-by", "name"])
    assert r1.code == 0 and r2.code == 0
    assert r1.requests[0].query.get("sort_by") == ["expires_at"]
    assert r2.requests[0].query.get("sort_by") == ["name"]


def test_t1_f9_models_files_and_my_models_sort_by(tmp_path: Path) -> None:
    r1 = run_cli(tmp_path, ["models", "files", "--sort-by=-created_at"])
    r2 = run_cli(tmp_path, ["models", "my-models", "--sort-by", "name"])
    assert r1.code == 0 and r2.code == 0
    assert r1.requests[0].query.get("sort_by") == ["-created_at"]
    assert r2.requests[0].query.get("sort_by") == ["name"]


def test_t1_f9_clusters_workers_models_and_routes_sort_by(tmp_path: Path) -> None:
    for cmd, expected_sort in (
        (["clusters", "list", "--sort-by=-ready_workers"], "-ready_workers"),
        (["workers", "list", "--sort-by=-gpus"], "-gpus"),
        (["models", "list", "--sort-by=-created_at"], "-created_at"),
        (["routes", "list", "--sort-by=-ready_targets"], "-ready_targets"),
    ):
        res = run_cli(tmp_path, cmd)
        assert res.code == 0, (cmd, res.stderr)
        assert res.requests[0].query.get("sort_by") == [expected_sort]


# --- F10: Collection filters (5 cases) ---
def test_t1_f10_routes_list_name_filter(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["routes", "list", "--name", "demo"])
    assert res.code == 0, res.stderr
    assert res.requests[0].query.get("name") == ["demo"]


def test_t1_f10_route_targets_list_extended_filters(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        [
            "route-targets",
            "list",
            "--route-name",
            "demo",
            "--model-id",
            "10",
            "--provider-id",
            "4",
        ],
    )
    assert res.code == 0, res.stderr
    q = res.requests[0].query
    assert q.get("route_name") == ["demo"]
    assert q.get("model_id") == ["10"]
    assert q.get("provider_id") == ["4"]


def test_t1_f10_model_providers_list_name_filter(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["model-providers", "list", "--name", "openai-main"])
    assert res.code == 0, res.stderr
    assert res.requests[0].query.get("name") == ["openai-main"]


def test_t1_f10_backends_list_filters(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        [
            "backends",
            "list",
            "--include-deprecated",
            "--community",
            "true",
            "--backend-source",
            "community",
        ],
    )
    assert res.code == 0, res.stderr
    q = res.requests[0].query
    assert q.get("include_deprecated") == ["true"]
    assert q.get("community") == ["true"]
    assert q.get("backend_source") == ["community"]


def test_t1_f10_models_my_models_and_catalog_filters(tmp_path: Path) -> None:
    r1 = run_cli(
        tmp_path,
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
    )
    r2 = run_cli(
        tmp_path, ["models", "catalog", "--categories", "embedding", "--search", "bge"]
    )
    assert r1.code == 0 and r2.code == 0
    assert r1.requests[0].query.get("state") == ["ready"]
    assert r2.requests[0].query.get("categories") == ["embedding"]


# --- F11: Logs symmetry & caveats (5 cases) ---
def test_t1_f11_models_logs_download_to_log_and_zip_0600(tmp_path: Path) -> None:
    out_log = tmp_path / "inst.log"
    res = run_cli(
        tmp_path, ["models", "logs", "--id", "10", "--download-to", str(out_log)]
    )
    assert res.code == 0, res.stderr
    assert out_log.exists() and stat.S_IMODE(out_log.stat().st_mode) == 0o600


def test_t1_f11_models_logs_download_with_worker_id_and_source(tmp_path: Path) -> None:
    out_log = tmp_path / "worker.log"
    res = run_cli(
        tmp_path,
        [
            "models",
            "logs",
            "--id",
            "10",
            "--source",
            "s1",
            "--worker-id",
            "1",
            "--download-to",
            str(out_log),
        ],
    )
    assert res.code == 0, res.stderr
    dl_reqs = [r for r in res.requests if r.path.endswith("/logs/download")]
    assert dl_reqs and dl_reqs[0].query.get("source") == ["s1"]


def test_t1_f11_models_logs_follow_jsonl(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        ["models", "logs", "--id", "10", "--follow", "--output", "jsonl"],
        default_json=False,
    )
    assert res.code == 0, res.stderr
    lines = [
        json.loads(line) for line in res.stdout.strip().splitlines() if line.strip()
    ]
    assert lines


# --- F12: Remaining review defects (retained surface) ---
def test_t1_f12_native_anthropic_api_true_allowed(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            '{"native_anthropic_api": true}',
            "--dry-run",
        ],
    )
    assert res.code == 0, res.stderr
    assert res.payload and res.payload["ok"] is True


def test_t1_f12_model_providers_list_and_get_read_only_redacted(tmp_path: Path) -> None:
    r_list = run_cli(tmp_path, ["model-providers", "list", "--name", "openai-main"])
    r_get = run_cli(tmp_path, ["model-providers", "get", "--name", "openai-main"])
    assert r_list.code == 0, r_list.stderr
    assert r_get.code == 0, r_get.stderr
    assert r_get.payload["data"]["resource"]["name"] == "openai-main"


def test_t1_f12_workers_update_maintenance_succeeds(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path, ["workers", "update", "1", "--maintenance", "enabled", "--yes"]
    )
    assert res.code == 0, res.stderr
    assert any(r.method == "PUT" and r.path == "/v2/workers/1" for r in res.requests)


def test_t1_f12_models_logs_scrubs_inline_secrets(tmp_path: Path) -> None:
    srv = MockGPUStackServer()
    srv.text_overrides[("GET", "/v2/model-instances/20/logs")] = (
        200,
        'INFO starting --api-key "sk-live-secret-999"\nINFO ready\n',
        {"Content-Type": "text/plain"},
    )
    res = run_cli(
        tmp_path, ["models", "logs", "--id", "10", "--tail", "10"], server=srv
    )
    assert res.code == 0, res.stderr
    assert "sk-live-secret-999" not in res.stdout


def test_t1_f12_root_help_documents_exit_codes(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["--help"], default_json=False)
    assert res.code == 0
    for code in ("0", "2", "3", "4", "5", "6", "130"):
        assert code in res.stdout


# --- F13: Plan C empty write restrictions & out-of-scope exclusions ---
def test_t1_f13_capabilities_local_reports_empty_write_restrictions(
    tmp_path: Path,
) -> None:
    res = run_cli(tmp_path, ["capabilities", "--local"], configured=False)
    assert res.code == 0, res.stderr
    cli_caps = res.payload["data"]["environment"]["capabilities"]["cli"]
    assert CLI_WRITE_RESTRICTIONS == {}
    assert cli_caps["api_surface"]["execution_restrictions"] == {}
    assert len(cli_caps["api_surface"]["entries"]) == 44
    assert len(cli_caps["commands"]) == 81


def test_t1_f13_deploy_evaluate_succeeds_and_surface_excludes_v1_bulk_and_pruned(
    tmp_path: Path,
) -> None:
    eval_file = _write_file(
        tmp_path / "eval.json",
        json.dumps(
            {
                "cluster_id": 1,
                "model_specs": [
                    {
                        "source": "local_path",
                        "local_path": "/models/demo",
                        "backend": "vLLM",
                        "replicas": 1,
                    }
                ],
            }
        ),
    )
    res = run_cli(tmp_path, ["deploy", "evaluate", "-f", str(eval_file)])
    assert res.code == 0, res.stderr
    assert any(
        r.method == "POST" and r.path == "/v2/model-evaluations" for r in res.requests
    )
    surface_cmds: set[str] = set()
    for entry in public_api_surface()["entries"]:
        parts = entry["command"].split()
        if parts and "/" in parts[-1]:
            prefix = " ".join(parts[:-1])
            surface_cmds.update(
                f"{prefix} {action}".strip() for action in parts[-1].split("/")
            )
        else:
            surface_cmds.add(entry["command"])
    assert surface_cmds
    assert not any(
        "cloud" in c
        or "worker-pools" in c
        or c.startswith("benchmarks")
        or (c == "gpu-instances" or c.startswith("gpu-instances "))
        or ("gpu-instances" in c and not c.startswith("usage "))
        for c in surface_cmds
    )


# --- F14: Cat 1: Confirmation flags, preflight ordering & --dry-run (5 cases) ---
def test_t1_f14_deploy_apply_accepts_yes_and_confirm(tmp_path: Path) -> None:
    plan_a = tmp_path / "plan-a.json"
    plan_b = tmp_path / "plan-b.json"
    r_pa = run_cli(
        tmp_path,
        [
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--cluster-id",
            "1",
            "--save-to",
            str(plan_a),
        ],
    )
    r_pb = run_cli(
        tmp_path,
        [
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo2",
            "--cluster-id",
            "1",
            "--save-to",
            str(plan_b),
        ],
    )
    assert r_pa.code == 0 and r_pb.code == 0
    r_yes = run_cli(tmp_path, ["deploy", "apply", "-f", str(plan_a), "--yes"])
    r_conf = run_cli(tmp_path, ["deploy", "apply", "-f", str(plan_b), "--confirm"])
    assert r_yes.code == 0, r_yes.stderr
    assert r_conf.code == 0, r_conf.stderr


def test_t1_f14_models_rollout_apply_accepts_yes_and_confirm(tmp_path: Path) -> None:
    srv = MockGPUStackServer()
    snap = tmp_path / "snap.json"
    plan_file = tmp_path / "chg-plan.json"
    apply_res = tmp_path / "apply-res.json"
    rollout_file = tmp_path / "rollout.json"
    assert (
        run_cli(
            tmp_path,
            [
                "models",
                "snapshot",
                "create",
                "--model-id",
                "10",
                "--save-to",
                str(snap),
            ],
            server=srv,
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            [
                "deploy",
                "plan",
                "--baseline-snapshot",
                str(snap),
                "--change-json",
                json.dumps({"backend_parameters": ["--max-model-len=131072"]}),
                "--save-to",
                str(plan_file),
            ],
            server=srv,
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            [
                "deploy",
                "apply",
                "-f",
                str(plan_file),
                "--result-file",
                str(apply_res),
                "--confirm",
            ],
            server=srv,
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            [
                "models",
                "rollout",
                "plan",
                "--plan-file",
                str(plan_file),
                "--apply-result-file",
                str(apply_res),
                "--save-to",
                str(rollout_file),
            ],
            server=srv,
        ).code
        == 0
    )
    res_yes = run_cli(
        tmp_path,
        [
            "models",
            "rollout",
            "apply",
            "-f",
            str(rollout_file),
            "--allow-downtime",
            "--wait-interval",
            "0.01",
            "--yes",
        ],
        server=srv,
    )
    assert res_yes.code == 0, res_yes.stderr


def test_t1_f14_write_commands_accept_confirm_and_yes(tmp_path: Path) -> None:
    r1 = run_cli(tmp_path, ["models", "scale", "10", "--replicas", "2", "--confirm"])
    r2 = run_cli(tmp_path, ["routes", "create", "--name", "r-confirm", "--confirm"])
    assert r1.code == 0, r1.stderr
    assert r2.code == 0, r2.stderr


@pytest.mark.slow
def test_t1_f14_interactive_tty_prompts_y_and_proceeds(tmp_path: Path) -> None:
    with _http_subprocess_cli(tmp_path) as (srv, run_subproc, _):
        proc = run_subproc(
            "models",
            "scale",
            "--id",
            "10",
            "--replicas",
            "2",
            "--output",
            "json",
            tty=True,
            input_text="y\n",
        )
        assert proc.returncode == 0, proc.stderr
        assert any(
            r.method == "PUT" and r.path == "/v2/models/10" for r in srv.requests
        )


def test_t1_f14_dry_run_across_write_commands(tmp_path: Path) -> None:
    for cmd in (
        ["models", "scale", "10", "--replicas", "2", "--dry-run"],
        ["models", "stop", "10", "--dry-run"],
        ["models", "restart", "10", "--dry-run"],
        ["models", "update", "10", "--replicas", "2", "--dry-run"],
        ["models", "file-reset", "6", "--dry-run"],
        ["workers", "update", "1", "--maintenance", "enabled", "--dry-run"],
        ["routes", "delete", "7", "--dry-run"],
        ["route-targets", "update", "8", "--weight", "50", "--dry-run"],
        ["api-keys", "create", "--name", "k-dry", "--scope", "inference", "--dry-run"],
    ):
        res = run_cli(tmp_path, cmd)
        assert res.code == 0, (cmd, res.stderr)
        assert res.payload and res.payload["data"]["dry_run"] is True
        assert res.payload["data"]["request_outcome"] == "not_sent"
        assert not any(
            r.method in {"POST", "PUT", "DELETE", "PATCH"} for r in res.requests
        )


# --- F15: Cat 2: Selectors & rename flags (retained commands) ---
def test_t1_f15_models_status_numeric_positional_id(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["models", "status", "10"])
    assert res.code == 0, res.stderr
    assert any(r.path == "/v2/models/10" for r in res.requests)


def test_t1_f15_models_status_name_flag_disambiguates_numeric_name(
    tmp_path: Path,
) -> None:
    srv = MockGPUStackServer()
    srv.models.append({**srv.models[0], "id": 99, "name": "10"})
    res = run_cli(tmp_path, ["models", "status", "--name", "10"], server=srv)
    assert res.code == 0, res.stderr
    assert res.payload["data"]["model"]["id"] == 99


def test_t1_f15_update_commands_accept_new_name(tmp_path: Path) -> None:
    for cmd in (
        ["models", "update", "10", "--new-name", "demo-r", "--dry-run"],
        ["routes", "update", "7", "--new-name", "rt-r", "--dry-run"],
    ):
        res = run_cli(tmp_path, cmd)
        assert res.code == 0, (cmd, res.stderr)


def test_t1_f15_routes_rename_alias_and_workers_name_selector(tmp_path: Path) -> None:
    r_route = run_cli(
        tmp_path, ["routes", "update", "7", "--name", "rt-r2", "--dry-run"]
    )
    assert r_route.code == 0, r_route.stderr

    r_worker = run_cli(
        tmp_path,
        [
            "workers",
            "update",
            "--name",
            "worker-1",
            "--maintenance",
            "enabled",
            "--dry-run",
        ],
    )
    assert r_worker.code == 0, r_worker.stderr
    assert r_worker.payload["data"]["after"]["name"] == "worker-1"


# --- F16: Cat 3: Config 0644/env vars & -f 0600 consistency (5 cases) ---
def test_t1_f16_pure_env_override_unblocks_api_under_0644_config(
    tmp_path: Path,
) -> None:
    _write_0644_config(tmp_path, with_default=False)
    res = run_cli(tmp_path, ["clusters", "list"], configured=True)
    assert res.code == 0, res.stderr


def test_t1_f16_pure_env_override_unblocks_config_list(tmp_path: Path) -> None:
    _write_0644_config(tmp_path, with_default=False)
    res = run_cli(tmp_path, ["config", "list"], configured=True)
    assert res.code == 0, res.stderr


def test_t1_f16_config_check_0644_emits_chmod_600_and_valid_followups(
    tmp_path: Path,
) -> None:
    cfg = _write_0644_config(tmp_path, with_default=True)
    res = run_cli(tmp_path, ["config", "check"], configured=True)
    assert res.code == 0, res.stderr
    serialized = json.dumps(res.payload)
    assert f"chmod 600 {cfg}" in serialized or "chmod 600" in serialized


def test_t1_f16_secret_bearing_files_enforce_0600(tmp_path: Path) -> None:
    key_file = _write_file(tmp_path / "api.key", "secret-key-val", mode=0o600)
    res = run_cli(
        tmp_path,
        ["configure", "--url", "http://test-server", "--api-key-file", str(key_file)],
        configured=False,
    )
    assert res.code == 0, res.stderr


def test_t1_f16_non_secret_spec_files_follow_consistent_policy(tmp_path: Path) -> None:
    spec = _write_file(
        tmp_path / "spec.json",
        json.dumps(
            {
                "source": "local_path",
                "local_path": "/models/demo",
                "backend": "vLLM",
                "replicas": 1,
            }
        ),
        mode=0o644,
    )
    res = run_cli(
        tmp_path, ["deploy", "plan", "--spec-file", str(spec), "--cluster-id", "1"]
    )
    assert res.code == 0, res.stderr


# --- F17: Cat 4: Headless / non-TTY execution (5 cases) ---
def test_t1_f17_deploy_headless_spec_file(tmp_path: Path) -> None:
    spec = _write_file(
        tmp_path / "launch-spec.json",
        json.dumps(
            {
                "name": "headless-demo",
                "source": "local_path",
                "local_path": "/models/demo",
                "backend": "vLLM",
                "replicas": 1,
                "cluster_id": 1,
            }
        ),
    )
    res = run_cli(
        tmp_path,
        [
            "deploy",
            "--spec-file",
            str(spec),
            "--cluster-id",
            "1",
            "--no-input",
            "--yes",
            "--wait-timeout",
            "5",
        ],
    )
    assert res.code == 0, res.stderr
    assert any(r.method == "POST" and r.path == "/v2/models" for r in res.requests)


def test_t1_f17_deploy_headless_model_and_cluster(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        [
            "deploy",
            "--model",
            "/models/demo",
            "--sources",
            "local_path",
            "--cluster-id",
            "1",
            "--no-input",
            "--confirm",
            "--wait-timeout",
            "5",
        ],
    )
    assert res.code == 0, res.stderr
    assert any(r.method == "POST" and r.path == "/v2/models" for r in res.requests)


def test_t1_f17_deploy_spec_file_stdin_non_tty(tmp_path: Path) -> None:
    spec_yaml = "name: stdin-demo\nsource: local_path\nlocal_path: /models/demo\nbackend: vLLM\nreplicas: 1\ncluster_id: 1\n"
    res = run_cli(
        tmp_path,
        [
            "deploy",
            "--spec-file",
            "-",
            "--cluster-id",
            "1",
            "--no-input",
            "--yes",
            "--wait-timeout",
            "5",
        ],
        stdin_text=spec_yaml,
    )
    assert res.code == 0, res.stderr
    assert any(r.method == "POST" and r.path == "/v2/models" for r in res.requests)


def test_t1_f17_bare_models_non_tty_lists_models(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["models"], stdin_is_tty=False, stdout_is_tty=False)
    assert res.code == 0, res.stderr
    assert res.payload and res.payload["ok"] is True
    assert any(r.method == "GET" and r.path == "/v2/models" for r in res.requests)


def test_t1_f17_errors_in_json_output_emit_single_envelope(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["clusters", "get", "999999"])
    assert res.code == int(ExitCode.API_ERROR)
    assert res.payload is not None
    assert res.payload["ok"] is False
    assert res.payload["errors"]


# --- F18: Cat 5: YAML I/O, jsonl & --jq (5 cases) ---
def test_t1_f18_yaml_spec_parses_in_deploy_plan(tmp_path: Path) -> None:
    spec_yaml = _write_file(
        tmp_path / "single.yaml",
        "name: from-yaml\nsource: local_path\nlocal_path: /models/demo\nbackend: vLLM\nreplicas: 1\n",
    )
    r_plan = run_cli(
        tmp_path, ["deploy", "plan", "-f", str(spec_yaml), "--cluster-id", "1"]
    )
    assert r_plan.code == 0, r_plan.stderr


def test_t1_f18_models_update_yaml_patch(tmp_path: Path) -> None:
    patch_yaml = _write_file(
        tmp_path / "patch.yaml", "replicas: 2\nrestart_on_error: false\n"
    )
    res = run_cli(
        tmp_path, ["models", "update", "10", "-f", str(patch_yaml), "--dry-run"]
    )
    assert res.code == 0, res.stderr
    assert res.payload and res.payload["data"]["dry_run"] is True


def test_t1_f18_streaming_jsonl_ndjson_valid_lines(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        ["models", "list", "--watch", "--max-events", "1", "--output", "jsonl"],
        default_json=False,
    )
    assert res.code == 0, res.stderr
    lines = [
        json.loads(line) for line in res.stdout.strip().splitlines() if line.strip()
    ]
    assert len(lines) >= 1


def test_t1_f18_jq_pipes_length_and_keys(tmp_path: Path) -> None:
    r_len = run_cli(
        tmp_path,
        ["clusters", "list", "--jq", ".data.items[].name | length"],
        default_json=False,
    )
    r_keys = run_cli(
        tmp_path, ["clusters", "list", "--jq", ".data | keys"], default_json=False
    )
    assert r_len.code == 0, r_len.stderr
    assert r_keys.code == 0, r_keys.stderr
    assert "items" in r_keys.stdout


def test_t1_f18_jq_coexists_with_pretty(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        ["clusters", "list", "--jq", ".data.items[0].name", "--pretty"],
        default_json=False,
    )
    assert res.code == 0, res.stderr
    assert "default-cluster" in res.stdout


# --- F19: Cat 6: Flag aliases & --schema compaction (5 cases) ---
def test_t1_f19_output_file_and_save_to_aliases(tmp_path: Path) -> None:
    p1 = tmp_path / "m1.log"
    p2 = tmp_path / "m2.log"
    r1 = run_cli(tmp_path, ["models", "logs", "--id", "10", "--output-file", str(p1)])
    r2 = run_cli(tmp_path, ["models", "logs", "--id", "10", "--save-to", str(p2)])
    assert r1.code == 0 and r2.code == 0
    assert p1.exists() and p2.exists()


def test_t1_f19_result_file_and_dash_f_aliases_preserved(tmp_path: Path) -> None:
    eval_f = _write_file(
        tmp_path / "ev.json",
        json.dumps(
            {
                "cluster_id": 1,
                "model_specs": [
                    {
                        "source": "local_path",
                        "local_path": "/models/demo",
                        "backend": "vLLM",
                        "replicas": 1,
                    }
                ],
            }
        ),
    )
    out_f = tmp_path / "ev-res.json"
    res = run_cli(
        tmp_path, ["deploy", "evaluate", "-f", str(eval_f), "--result-file", str(out_f)]
    )
    assert res.code == 0, res.stderr
    assert out_f.exists()


def test_t1_f19_capabilities_local_schema_compact_under_200kb(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        ["capabilities", "--local", "--schema", "--compact"],
        configured=False,
        default_json=False,
    )
    assert res.code == 0, res.stderr
    assert len(res.stdout.encode("utf-8")) < 200 * 1024
    commands = res.payload["data"]["environment"]["capabilities"]["cli"]["commands"]
    assert commands
    for entry in commands[:10]:
        assert "options" not in entry
        jsonschema.Draft202012Validator.check_schema(entry["arguments_schema"])

    res_default = run_cli(
        tmp_path, ["capabilities", "--local", "--schema"], configured=False
    )
    assert res_default.code == 0, res_default.stderr
    default_bytes = len(res_default.stdout.encode("utf-8"))
    assert default_bytes < 350 * 1024
    default_cmds = res_default.payload["data"]["environment"]["capabilities"]["cli"][
        "commands"
    ]
    assert all("options" not in entry for entry in default_cmds)

    res_full = run_cli(
        tmp_path,
        ["capabilities", "--local", "--schema", "--full-schema"],
        configured=False,
    )
    assert res_full.code == 0, res_full.stderr
    full_bytes = len(res_full.stdout.encode("utf-8"))
    assert default_bytes < full_bytes * 0.5


def test_t1_f19_capabilities_local_schema_full_schema_option(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        ["capabilities", "--local", "--schema", "--full-schema"],
        configured=False,
    )
    assert res.code == 0, res.stderr
    assert (
        res.payload
        and res.payload["data"]["environment"]["capabilities"]["cli"]["commands"]
    )


def test_t1_f19_capabilities_local_command_prefix_filter(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path, ["capabilities", "--local", "--command", "routes"], configured=False
    )
    assert res.code == 0, res.stderr
    cmds = [
        c["command"]
        for c in res.payload["data"]["environment"]["capabilities"]["cli"]["commands"]
    ]
    assert cmds and all(c.startswith("routes") for c in cmds)


# --- F20: Docs, skills & contract parity (5 cases) ---
def test_t1_f20_api_surface_matches_capabilities_local(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["capabilities", "--local", "--schema"], configured=False)
    assert res.code == 0, res.stderr
    registered = {
        entry["command"]
        for entry in res.payload["data"]["environment"]["capabilities"]["cli"][
            "commands"
        ]
    }
    for item in public_api_surface()["entries"]:
        parts = item["command"].split()
        if parts and "/" in parts[-1]:
            prefix = " ".join(parts[:-1])
            expanded = [f"{prefix} {action}".strip() for action in parts[-1].split("/")]
        else:
            expanded = [item["command"]]
        for cmd in expanded:
            assert cmd in registered or any(r.startswith(cmd) for r in registered), cmd


def test_t1_f20_capabilities_local_zero_network_even_with_0644_config(
    tmp_path: Path,
) -> None:
    _write_0644_config(tmp_path, with_default=True)
    res = run_cli(tmp_path, ["capabilities", "--local"], configured=False)
    assert res.code == 0, res.stderr
    assert res.requests == []


@pytest.mark.slow
def test_t1_f20_verify_skills_script_passes() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_skills.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_t1_f20_documented_command_families_registered_in_parser() -> None:
    parser = build_parser()
    text = parser.format_help()
    for family in (
        "deploy",
        "models",
        "instances",
        "clusters",
        "workers",
        "gpu-devices",
        "backends",
        "model-providers",
        "routes",
        "route-targets",
        "api-keys",
    ):
        assert family in text
    assert "benchmarks" not in text


def test_t1_f20_redaction_across_capabilities_and_errors(tmp_path: Path) -> None:
    cap = run_cli(tmp_path, ["capabilities", "--local"], configured=True)
    assert cap.code == 0, cap.stderr
    assert "test-mgmt-secret-key" not in cap.stdout + cap.stderr

    for status_code, body, secret in (
        (
            400,
            {"message": "Bearer secret-leak-400 invalid parameter"},
            "secret-leak-400",
        ),
        (
            422,
            {
                "message": "Authorization: Bearer secret-leak-422 failed",
                "detail": [{"msg": "invalid token sk-secret-422"}],
            },
            "sk-secret-422",
        ),
        (
            500,
            {"message": "Authorization: Bearer secret-leak-xyz failed"},
            "secret-leak-xyz",
        ),
    ):
        srv = MockGPUStackServer()
        srv.error_overrides[("GET", "/v2/clusters")] = (status_code, body)
        res = run_cli(tmp_path, ["clusters", "list"], server=srv)
        assert res.code == int(ExitCode.API_ERROR)
        assert len(res.requests) >= 1
        combined = res.stdout + res.stderr
        assert secret not in combined
        assert "secret-leak-" not in combined


# =============================================================================
# TIER 2: Boundary, Corner & Negative Cases (Retained Plan C Option A Surface)
# =============================================================================


# --- F3/F4: Clusters read-only & pruned flag guards ---
def test_t2_f3_clusters_get_and_access_invalid_or_missing(tmp_path: Path) -> None:
    r_zero = run_cli(tmp_path, ["clusters", "access", "0"])
    assert r_zero.code == int(ExitCode.ARGUMENT_ERROR)
    assert r_zero.requests == []

    r_404 = run_cli(tmp_path, ["clusters", "get", "999999"])
    assert r_404.code == int(ExitCode.API_ERROR)


def test_t2_f4_clusters_topology_removed_preview_file_rejected(tmp_path: Path) -> None:
    preview = _write_file(tmp_path / "preview.json", '{"layers": []}')
    res = run_cli(
        tmp_path, ["clusters", "topology", "1", "--preview-file", str(preview)]
    )
    _assert_parser_rejected(res, offending="--preview-file")


# --- F5: Narrowed Workers update boundary/negative ---
def test_t2_f5_workers_update_missing_yes_exits_6_before_put(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        ["workers", "update", "1", "--maintenance", "enabled", "--no-input"],
        configured=False,
    )
    assert res.code == int(ExitCode.USER_ACTION_REQUIRED)
    assert res.requests == []


def test_t2_f5_workers_update_noop_or_whitespace_message_rejected(
    tmp_path: Path,
) -> None:
    r_noop = run_cli(tmp_path, ["workers", "update", "1", "--yes"])
    r_ws = run_cli(
        tmp_path, ["workers", "update", "1", "--maintenance-message", "   ", "--yes"]
    )
    assert r_noop.code == int(ExitCode.ARGUMENT_ERROR) and r_noop.requests == []
    assert r_ws.code == int(ExitCode.ARGUMENT_ERROR) and r_ws.requests == []
    assert r_noop.payload and r_noop.payload["errors"][0]["code"] == "validation_error"
    assert r_ws.payload and r_ws.payload["errors"][0]["code"] == "validation_error"


def test_t2_f5_workers_update_removed_new_name_and_labels_json_rejected(
    tmp_path: Path,
) -> None:
    r_name = run_cli(
        tmp_path, ["workers", "update", "1", "--new-name", "w-new", "--yes"]
    )
    r_labels = run_cli(
        tmp_path,
        ["workers", "update", "1", "--labels-json", '{"zone": "b"}', "--yes"],
    )
    assert r_name.code == int(ExitCode.ARGUMENT_ERROR) and r_name.requests == []
    assert r_labels.code == int(ExitCode.ARGUMENT_ERROR) and r_labels.requests == []
    _assert_parser_rejected(r_name, offending="--new-name")
    _assert_parser_rejected(r_labels, offending="--labels-json")


def test_t2_f5_workers_update_404_mapped(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path, ["workers", "update", "999", "--maintenance", "enabled", "--yes"]
    )
    assert res.code == int(ExitCode.API_ERROR)


# --- F6: Model file inspection & reset boundary/negative ---
def test_t2_f6_models_file_reset_ready_file_rejected_before_post(
    tmp_path: Path,
) -> None:
    res = run_cli(tmp_path, ["models", "file-reset", "5", "--yes"])
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.payload and res.payload["errors"][0]["code"] == "validation_error"
    assert res.payload["errors"][0]["details"]["reason"] == "model_file_already_ready"
    assert not any(r.method == "POST" for r in res.requests)


def test_t2_f6_models_file_reset_missing_yes_exits_6(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        ["models", "file-reset", "6", "--no-input"],
    )
    assert res.code == int(ExitCode.USER_ACTION_REQUIRED)
    assert not any(r.method == "POST" for r in res.requests)


def test_t2_f6_models_file_reset_and_get_non_positive_id_rejected(
    tmp_path: Path,
) -> None:
    r_reset = run_cli(tmp_path, ["models", "file-reset", "0", "--yes"])
    r_get = run_cli(tmp_path, ["models", "file-get", "0"])
    assert r_reset.code == int(ExitCode.ARGUMENT_ERROR) and r_reset.requests == []
    assert r_get.code == int(ExitCode.ARGUMENT_ERROR) and r_get.requests == []


def test_t2_f6_models_file_reset_404_mapped(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["models", "file-reset", "999", "--yes"])
    assert res.code == int(ExitCode.API_ERROR)


# --- F7: Backends catalog boundary/negative (5 cases) ---
def test_t2_f7_backends_catalog_cluster_id_zero_rejected(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["backends", "catalog", "--cluster-id", "0"])
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.requests == []
    assert res.payload and res.payload["errors"]
    err = res.payload["errors"][0]
    assert "invalid choice" not in err["message"]
    assert "unrecognized argument" not in err["message"]
    assert "positive" in err["message"].lower() or "cluster" in err["message"].lower()


def test_t2_f7_backends_catalog_empty_items(tmp_path: Path) -> None:
    srv = MockGPUStackServer()
    srv.backends = []
    res = run_cli(tmp_path, ["backends", "catalog"], server=srv)
    assert res.code == 0
    assert res.payload and res.payload["data"]["items"] == []


def test_t2_f7_backends_catalog_500_mapped(tmp_path: Path) -> None:
    srv = MockGPUStackServer()
    srv.error_overrides[("GET", "/v2/inference-backends/list")] = (
        500,
        {"message": "DB down"},
    )
    res = run_cli(tmp_path, ["backends", "catalog"], server=srv)
    assert res.code == int(ExitCode.API_ERROR)


def test_t2_f7_backends_catalog_jq_projection(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        ["backends", "catalog", "--jq", ".data.items[].backend_name"],
        default_json=False,
    )
    assert res.code == 0, res.stderr
    assert "vLLM" in res.stdout


# --- F8: --watch & --gpu-instance-enabled boundary/negative (5 cases) ---
def test_t2_f8_clusters_list_invalid_gpu_instance_enabled(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["clusters", "list", "--gpu-instance-enabled", "maybe"])
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.requests == []
    assert res.payload and res.payload["errors"]
    err = res.payload["errors"][0]
    assert "unrecognized argument" not in err["message"]
    assert (
        err["code"] == "validation_error" or "--gpu-instance-enabled" in err["message"]
    )


def test_t2_f8_watch_with_jq_rejected(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path, ["workers", "list", "--watch", "--jq", ".data"], default_json=False
    )
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.requests == []
    assert res.payload and res.payload["errors"]
    err = res.payload["errors"][0]
    assert "unrecognized argument" not in err["message"]
    assert "--jq" in err["message"]


def test_t2_f8_watch_timeout_zero_and_max_events_zero_rejected(tmp_path: Path) -> None:
    r1 = run_cli(
        tmp_path,
        ["workers", "list", "--watch", "--watch-timeout", "0", "--output", "jsonl"],
        default_json=False,
    )
    r2 = run_cli(
        tmp_path,
        ["workers", "list", "--watch", "--max-events", "0", "--output", "jsonl"],
        default_json=False,
    )
    assert r1.code == int(ExitCode.ARGUMENT_ERROR)
    assert r2.code == int(ExitCode.ARGUMENT_ERROR)
    err1 = json.loads(r1.stdout.strip().splitlines()[0])["data"]
    err2 = json.loads(r2.stdout.strip().splitlines()[0])["data"]
    assert "unrecognized argument" not in err1["message"]
    assert "--watch-timeout" in err1["message"]
    assert "unrecognized argument" not in err2["message"]
    assert "--max-events" in err2["message"]


def test_t2_f8_watch_sse_error_disconnect_returns_nonzero(tmp_path: Path) -> None:
    srv = MockGPUStackServer()
    srv.error_overrides[("GET", "/v2/workers")] = (502, {"message": "SSE disconnect"})
    res = run_cli(
        tmp_path,
        ["workers", "list", "--watch", "--max-events", "1", "--output", "jsonl"],
        server=srv,
        default_json=False,
    )
    assert res.code == int(ExitCode.API_ERROR)
    assert len(res.requests) == 1


def test_t2_f8_workers_watch_redacts_sensitive_labels(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        ["workers", "list", "--watch", "--max-events", "1", "--output", "jsonl"],
        default_json=False,
    )
    assert res.code == 0, res.stderr
    assert "wk_sse_leak" not in res.stdout


_PRUNED_WATCH_COMMANDS: list[list[str]] = [
    ["clusters", "list"],
    ["backends", "list"],
    ["model-providers", "list"],
    ["routes", "list"],
    ["route-targets", "list"],
    ["api-keys", "list"],
    ["models", "catalog"],
    ["models", "pd-modes"],
    ["models", "draft-models"],
]


def test_t2_f8_pruned_watch_commands_reject_watch_flag_locally(tmp_path: Path) -> None:
    for cmd in _PRUNED_WATCH_COMMANDS:
        res = run_cli(tmp_path, [*cmd, "--watch"])
        _assert_parser_rejected(res, offending="--watch", context=cmd)


@pytest.mark.parametrize("cmd", _PRUNED_WATCH_COMMANDS, ids=" ".join)
@pytest.mark.parametrize(
    ("flag", "value"), [("--watch-timeout", "5"), ("--max-events", "1")]
)
def test_t2_f8_pruned_watch_commands_reject_watch_tuning_flags_locally(
    tmp_path: Path, cmd: list[str], flag: str, value: str
) -> None:
    res = run_cli(tmp_path, [*cmd, flag, value])
    _assert_parser_rejected(res, offending=flag, context=cmd)


# --- F9: --sort-by boundary/negative ---
@pytest.mark.parametrize(
    "cmd",
    [
        ["clusters", "list"],
        ["workers", "list"],
        ["gpu-devices", "list"],
        ["models", "list"],
        ["models", "files"],
        ["models", "my-models"],
        ["routes", "list"],
        ["route-targets", "list"],
        ["api-keys", "list"],
        ["model-providers", "list"],
    ],
)
def test_t2_f9_invalid_sort_by_rejected_locally(tmp_path: Path, cmd: list[str]) -> None:
    res = run_cli(tmp_path, [*cmd, "--sort-by", "bogus_nonexistent_field"])
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert (
        res.payload
        and res.payload["errors"][0]["details"]["reason"] == "invalid_sort_by"
    )
    assert res.requests == []


@pytest.mark.parametrize(
    "cmd",
    [
        ["instances", "list"],
        ["backends", "list"],
        ["models", "catalog"],
        ["models", "pd-modes"],
        ["models", "draft-models"],
    ],
)
def test_t2_f9_uses_order_by_false_commands_reject_removed_sort_by(
    tmp_path: Path, cmd: list[str]
) -> None:
    res = run_cli(tmp_path, [*cmd, "--sort-by", "id"])
    _assert_parser_rejected(res, offending="--sort-by", context=cmd)


def test_t2_f9_sort_by_empty_or_double_comma_rejected(tmp_path: Path) -> None:
    r1 = run_cli(tmp_path, ["clusters", "list", "--sort-by", ""])
    r2 = run_cli(tmp_path, ["clusters", "list", "--sort-by", "name,,state"])
    assert r1.code == int(ExitCode.ARGUMENT_ERROR) and r1.requests == []
    assert r2.code == int(ExitCode.ARGUMENT_ERROR) and r2.requests == []


def test_t2_f9_sort_by_whitespace_control_chars_rejected(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["clusters", "list", "--sort-by", "name\t"])
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.requests == []


def test_t2_f9_sort_by_server_400_mapped(tmp_path: Path) -> None:
    srv = MockGPUStackServer()
    srv.error_overrides[("GET", "/v2/clusters")] = (400, {"message": "Invalid sort_by"})
    res = run_cli(tmp_path, ["clusters", "list", "--sort-by", "name"], server=srv)
    assert res.code == int(ExitCode.API_ERROR)


def test_t2_f9_sort_by_multi_field_preserved(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["clusters", "list", "--sort-by=-ready_workers,name"])
    assert res.code == 0, res.stderr
    assert res.requests[0].query.get("sort_by") == ["-ready_workers,name"]


# --- F10: Collection filters boundary/negative (5 cases) ---
def test_t2_f10_invalid_categories_rejected_preflight(tmp_path: Path) -> None:
    r1 = run_cli(tmp_path, ["models", "my-models", "--categories", "bogus_cat"])
    r2 = run_cli(tmp_path, ["models", "catalog", "--categories", "bogus_cat"])
    assert r1.code == int(ExitCode.ARGUMENT_ERROR) and r1.requests == []
    assert r2.code == int(ExitCode.ARGUMENT_ERROR) and r2.requests == []
    assert r1.payload and r1.payload["errors"][0]["code"] == "validation_error"
    assert r2.payload and r2.payload["errors"][0]["code"] == "validation_error"


def test_t2_f10_route_targets_zero_model_or_provider_id_rejected(
    tmp_path: Path,
) -> None:
    r1 = run_cli(tmp_path, ["route-targets", "list", "--model-id", "0"])
    r2 = run_cli(tmp_path, ["route-targets", "list", "--provider-id", "0"])
    assert r1.code == int(ExitCode.ARGUMENT_ERROR) and r1.requests == []
    assert r2.code == int(ExitCode.ARGUMENT_ERROR) and r2.requests == []
    assert r1.payload and r1.payload["errors"]
    assert r2.payload and r2.payload["errors"]
    err1 = r1.payload["errors"][0]
    err2 = r2.payload["errors"][0]
    assert "unrecognized argument" not in err1["message"]
    assert "invalid choice" not in err1["message"]
    assert "positive" in err1["message"].lower() or "model" in err1["message"].lower()
    assert "unrecognized argument" not in err2["message"]
    assert "invalid choice" not in err2["message"]
    assert (
        "positive" in err2["message"].lower() or "provider" in err2["message"].lower()
    )


def test_t2_f10_backends_invalid_backend_source_rejected(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["backends", "list", "--backend-source", "unknown_src"])
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.requests == []
    assert res.payload and res.payload["errors"]
    err = res.payload["errors"][0]
    assert "unrecognized argument" not in err["message"]
    assert "--backend-source" in err["message"] or err["code"] == "validation_error"


def test_t2_f10_empty_name_filter_rejected(tmp_path: Path) -> None:
    r1 = run_cli(tmp_path, ["routes", "list", "--name", ""])
    r2 = run_cli(tmp_path, ["model-providers", "list", "--name", ""])
    assert r1.code == int(ExitCode.ARGUMENT_ERROR) and r1.requests == []
    assert r2.code == int(ExitCode.ARGUMENT_ERROR) and r2.requests == []


def test_t2_f10_combined_filters_encode_all_query_params(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        [
            "workers",
            "list",
            "--cluster-id",
            "1",
            "--name",
            "worker-1",
            "--search",
            "worker",
            "--label",
            "zone=a",
        ],
    )
    assert res.code == 0, res.stderr
    q = res.requests[0].query
    assert q.get("cluster_id") == ["1"]
    assert q.get("name") == ["worker-1"]
    assert q.get("search") == ["worker"]
    assert q.get("label") == ["zone=a"]


# --- F11: Logs symmetry boundary/negative ---
def test_t2_f11_models_logs_download_worker_id_without_source_rejected_preflight(
    tmp_path: Path,
) -> None:
    out = tmp_path / "fail.log"
    res = run_cli(
        tmp_path,
        ["models", "logs", "--id", "10", "--worker-id", "1", "--download-to", str(out)],
    )
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.payload and res.payload["errors"][0]["code"] == "validation_error"
    assert (
        res.payload["errors"][0]["details"]["reason"]
        == "source_required_for_worker_download"
    )
    assert not any(r.path.endswith("/logs/download") for r in res.requests)


def test_t2_f11_models_logs_previous_with_follow_rejected(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        ["models", "logs", "--id", "10", "--previous", "--follow", "--output", "jsonl"],
        default_json=False,
    )
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.requests == []
    first = json.loads(res.stdout.strip().splitlines()[0])
    assert first["data"]["details"]["reason"] == "previous_follow_incompatible"


# --- F12: Review defects boundary/negative ---
def test_t2_f12_workers_list_and_get_redact_sensitive_labels(tmp_path: Path) -> None:
    srv = MockGPUStackServer()
    srv.workers[0]["labels"] = {"zone": "a", "api_key": "leak-val"}
    r_list = run_cli(tmp_path, ["workers", "list"], server=srv)
    r_get = run_cli(tmp_path, ["workers", "get", "1"], server=srv)
    assert r_list.code == 0 and r_get.code == 0
    assert "leak-val" not in r_list.stdout + r_get.stdout


def test_t2_f12_deployment_identity_captures_owner_principal_id(tmp_path: Path) -> None:
    snap = tmp_path / "snap-id.json"
    res = run_cli(
        tmp_path,
        ["models", "snapshot", "create", "--model-id", "10", "--save-to", str(snap)],
    )
    assert res.code == 0, res.stderr
    saved = json.loads(snap.read_text(encoding="utf-8"))
    assert saved["identity"].get("owner_principal_id") == 42


# --- F13: Pruned commands & §3.2 exclusions boundary/negative ---
def test_t2_f13_pruned_commands_fail_without_yes_exit_2_not_6(tmp_path: Path) -> None:
    for cmd in (
        [
            "route-targets",
            "create",
            "--route-id",
            "7",
            "--model-id",
            "10",
            "--no-input",
        ],
        ["workers", "delete", "1", "--no-input"],
        ["clusters", "delete", "1", "--no-input"],
    ):
        res = run_cli(tmp_path, cmd)
        _assert_parser_rejected(
            res, offending=f"invalid choice: '{cmd[1]}'", context=cmd
        )


def test_t2_f13_pruned_commands_fail_unconfigured_exit_2_not_3(tmp_path: Path) -> None:
    for cmd in (
        ["route-targets", "create", "--route-id", "7", "--model-id", "10"],
        ["workers", "delete", "1"],
        ["clusters", "delete", "1"],
    ):
        res = run_cli(tmp_path, cmd, configured=False)
        _assert_parser_rejected(
            res, offending=f"invalid choice: '{cmd[1]}'", context=cmd
        )


def test_t2_f13_pruned_commands_issue_zero_gets_even_when_configured(
    tmp_path: Path,
) -> None:
    for cmd, pruned in (
        (
            ["route-targets", "create", "--route-id", "7", "--model-id", "10", "--yes"],
            "create",
        ),
        (["workers", "delete", "1", "--yes"], "delete"),
        (["clusters", "delete", "1", "--yes"], "delete"),
        (["backends", "update", "1", "--description", "hack", "--yes"], "update"),
        (["model-providers", "create", "-f", "prov.json", "--yes"], "create"),
        (["benchmarks", "list"], "benchmarks"),
    ):
        res = run_cli(tmp_path, cmd)
        _assert_parser_rejected(
            res, offending=f"invalid choice: '{pruned}'", context=cmd
        )


def test_t2_f13_deploy_evaluate_missing_cluster_id_blocked_preflight(
    tmp_path: Path,
) -> None:
    ev = _write_file(
        tmp_path / "bad-eval.json",
        json.dumps(
            {
                "model_specs": [
                    {
                        "source": "local_path",
                        "local_path": "/models/demo",
                        "backend": "vLLM",
                    }
                ]
            }
        ),
    )
    res = run_cli(tmp_path, ["deploy", "evaluate", "-f", str(ev)])
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.requests == []


# --- F14: Cat 1 boundary/negative (5 cases) ---
def test_t2_f14_unconfigured_write_without_yes_exits_6_not_3(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        ["models", "scale", "demo", "--replicas", "2", "--no-input"],
        configured=False,
    )
    assert res.code == int(ExitCode.USER_ACTION_REQUIRED)
    assert res.requests == []


@pytest.mark.slow
def test_t2_f14_interactive_tty_prompt_no_aborts_not_sent(tmp_path: Path) -> None:
    with _http_subprocess_cli(tmp_path) as (srv, run_subproc, _):
        proc = run_subproc(
            "models",
            "scale",
            "10",
            "--replicas",
            "2",
            "--output",
            "json",
            tty=True,
            input_text="n\n",
        )
        assert proc.returncode == int(ExitCode.USER_ACTION_REQUIRED)
        assert not any(r.method == "PUT" for r in srv.requests)


def test_t2_f14_dry_run_redacts_secrets_in_planned_request(tmp_path: Path) -> None:
    secret = "hf_dry_secret_123"
    res = run_cli(
        tmp_path,
        [
            "routes",
            "create",
            "--name",
            "r-dry",
            "--description",
            f"API_KEY={secret}",
            "--dry-run",
        ],
    )
    assert res.code == 0, res.stderr
    assert res.payload
    data = res.payload["data"]
    assert data["dry_run"] is True
    assert data["request_outcome"] == "not_sent"
    assert "planned_request" in data
    planned = data["planned_request"]
    assert planned["method"] == "POST"
    assert planned["path"] == "/v2/model-routes"
    assert planned["payload"]["name"] == "r-dry"
    assert planned["payload"]["description"] == "API_KEY=[REDACTED]"
    assert secret not in res.stdout + res.stderr
    assert not any(r.method in {"POST", "PUT", "PATCH", "DELETE"} for r in res.requests)


def test_t2_f14_models_update_dry_run_projects_env_without_secret(
    tmp_path: Path,
) -> None:
    secret = "hf_dry_secret_123"
    res = run_cli(
        tmp_path,
        [
            "models",
            "update",
            "10",
            "--patch-json",
            json.dumps({"env": {"HUGGINGFACE_TOKEN": secret}}),
            "--dry-run",
        ],
    )
    assert res.code == 0, res.stderr
    assert res.payload
    data = res.payload["data"]
    assert data["dry_run"] is True
    assert data["request_outcome"] == "not_sent"
    assert "env" in data["changed_fields"]
    assert secret not in res.stdout + res.stderr
    assert not any(r.method in {"POST", "PUT", "PATCH", "DELETE"} for r in res.requests)


def test_t2_f14_dry_run_does_not_require_yes(tmp_path: Path) -> None:
    for cmd in (
        [
            "workers",
            "update",
            "1",
            "--maintenance",
            "enabled",
            "--dry-run",
            "--no-input",
        ],
        ["models", "file-reset", "6", "--dry-run", "--no-input"],
        ["models", "scale", "10", "--replicas", "2", "--dry-run", "--no-input"],
        ["models", "update", "10", "--replicas", "2", "--dry-run", "--no-input"],
    ):
        res = run_cli(tmp_path, cmd)
        assert res.code == 0, (cmd, res.stderr)


def test_t2_f14_invalid_json_flag_fails_exit_2_before_config_check(
    tmp_path: Path,
) -> None:
    res = run_cli(
        tmp_path,
        ["models", "update", "10", "--patch-json", "{invalid-json", "--yes"],
        configured=False,
    )
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.requests == []


# --- F15: Cat 2 boundary/negative (5 cases) ---
def test_t2_f15_models_status_zero_and_negative_id_rejected(tmp_path: Path) -> None:
    r0 = run_cli(tmp_path, ["models", "status", "0"])
    rn = run_cli(tmp_path, ["models", "status", "-1"])
    assert r0.code == int(ExitCode.ARGUMENT_ERROR) and r0.requests == []
    assert rn.code == int(ExitCode.ARGUMENT_ERROR) and rn.requests == []


def test_t2_f15_models_status_conflicting_positional_and_flag_rejected(
    tmp_path: Path,
) -> None:
    r1 = run_cli(tmp_path, ["models", "status", "10", "--id", "10"])
    r2 = run_cli(tmp_path, ["models", "status", "10", "--name", "demo"])
    assert r1.code == int(ExitCode.ARGUMENT_ERROR) and r1.requests == []
    assert r2.code == int(ExitCode.ARGUMENT_ERROR) and r2.requests == []


def test_t2_f15_models_status_nonexistent_numeric_id_not_found(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["models", "status", "999999"])
    assert res.code == int(ExitCode.API_ERROR)


def test_t2_f15_workers_update_selector_name_does_not_rename(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        [
            "workers",
            "update",
            "--name",
            "worker-1",
            "--maintenance",
            "enabled",
            "--dry-run",
        ],
    )
    assert res.code == 0, res.stderr
    data = res.payload["data"]
    after = data.get("after", {})
    assert after.get("name") == "worker-1"


# --- F16: Cat 3 boundary/negative (5 cases) ---
def test_t2_f16_explicit_profile_with_0644_config_still_fails(tmp_path: Path) -> None:
    _write_0644_config(tmp_path, with_default=True)
    res = run_cli(tmp_path, ["--profile", "prod", "clusters", "list"], configured=True)
    assert res.code == int(ExitCode.CONFIG_ERROR)
    assert (
        res.payload["errors"][0]["details"]["reason"]
        == "config_credentials_not_private"
    )


def test_t2_f16_config_check_0644_suggested_commands_do_not_fail(
    tmp_path: Path,
) -> None:
    cfg_path = _write_0644_config(tmp_path, with_default=True)
    res = run_cli(tmp_path, ["config", "check"], configured=True)
    assert res.code == 0, res.stderr
    suggested: list[str] = []
    for warning in res.payload.get("warnings", []):
        suggested.extend(warning.get("details", {}).get("suggested_commands", []))
    for action in res.payload.get("meta", {}).get("follow_up", {}).get("actions", []):
        if isinstance(action, dict) and isinstance(action.get("command"), str):
            suggested.append(action["command"])
    suggested.extend(res.payload.get("meta", {}).get("suggested_commands") or [])

    assert suggested, f"Expected remediation/follow-up commands in {res.payload}"
    assert any("chmod 600" in cmd and str(cfg_path) in cmd for cmd in suggested), (
        suggested
    )
    for cmd_str in suggested:
        if cmd_str.startswith("gpustackctl "):
            parts = shlex.split(cmd_str)[1:]
            follow = run_cli(tmp_path, parts, configured=True)
            assert follow.code == 0, (cmd_str, follow.stderr)
        elif cmd_str.startswith("chmod 600 "):
            assert Path(shlex.split(cmd_str)[2]).resolve() == cfg_path.resolve()
        else:
            pytest.fail(f"Unexpected suggested command: {cmd_str}")

    assert run_cli(tmp_path, ["config", "list"], configured=True).code == 0
    assert run_cli(tmp_path, ["config", "get"], configured=True).code == 0


def test_t2_f16_secret_bearing_file_0644_rejected(tmp_path: Path) -> None:
    key_file = _write_file(tmp_path / "open.key", "secret-val", mode=0o644)
    res = run_cli(
        tmp_path,
        ["configure", "--url", "http://test-server", "--api-key-file", str(key_file)],
        configured=False,
    )
    assert res.code in (int(ExitCode.ARGUMENT_ERROR), int(ExitCode.CONFIG_ERROR))


def test_t2_f16_logs_download_and_snapshot_always_write_0600(tmp_path: Path) -> None:
    l_out = tmp_path / "inst.log"
    s_out = tmp_path / "snap.json"
    assert (
        run_cli(
            tmp_path, ["models", "logs", "--id", "10", "--download-to", str(l_out)]
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            [
                "models",
                "snapshot",
                "create",
                "--model-id",
                "10",
                "--save-to",
                str(s_out),
            ],
        ).code
        == 0
    )
    for path in (l_out, s_out):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_t2_f16_symlink_input_file_rejected(tmp_path: Path) -> None:
    target = _write_file(tmp_path / "real.json", '{"cluster_id":1,"model_specs":[]}')
    link = tmp_path / "link.json"
    link.symlink_to(target)
    res = run_cli(tmp_path, ["deploy", "evaluate", "-f", str(link)])
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.requests == []


# --- F17: Cat 4 boundary/negative (5 cases) ---
def test_t2_f17_deploy_no_input_without_spec_or_model_fails_cleanly(
    tmp_path: Path,
) -> None:
    res = run_cli(tmp_path, ["deploy", "--no-input"])
    assert res.code in (
        int(ExitCode.ARGUMENT_ERROR),
        int(ExitCode.USER_ACTION_REQUIRED),
    )
    assert not any(r.method == "POST" for r in res.requests)


def test_t2_f17_deploy_spec_file_dash_empty_stdin_structured_error(
    tmp_path: Path,
) -> None:
    res = run_cli(
        tmp_path,
        ["deploy", "--spec-file", "-", "--cluster-id", "1", "--no-input", "--yes"],
        stdin_text="",
    )
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.payload and res.payload["errors"][0]["code"] == "validation_error"


def test_t2_f17_deploy_spec_file_dash_malformed_stdin_structured_error(
    tmp_path: Path,
) -> None:
    res = run_cli(
        tmp_path,
        ["deploy", "--spec-file", "-", "--cluster-id", "1", "--no-input", "--yes"],
        stdin_text="{broken: [unclosed",
    )
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.payload and res.payload["ok"] is False


def test_t2_f17_bare_models_unconfigured_no_input_reports_config_error(
    tmp_path: Path,
) -> None:
    res = run_cli(tmp_path, ["models", "--no-input"], configured=False)
    assert res.code == int(ExitCode.CONFIG_ERROR)
    assert res.payload["errors"][0]["code"] == "config_error"


def test_t2_f17_deploy_apply_non_tty_without_confirm_exits_6(tmp_path: Path) -> None:
    plan_f = tmp_path / "plan-nc.json"
    assert (
        run_cli(
            tmp_path,
            [
                "deploy",
                "plan",
                "--source",
                "local_path",
                "--model",
                "/models/demo",
                "--cluster-id",
                "1",
                "--save-to",
                str(plan_f),
            ],
        ).code
        == 0
    )
    res = run_cli(tmp_path, ["deploy", "apply", "-f", str(plan_f), "--no-input"])
    assert res.code == int(ExitCode.USER_ACTION_REQUIRED)


# --- F18: Cat 5 boundary/negative (5 cases) ---
def test_t2_f18_deploy_evaluate_invalid_yaml_shape_never_restore_record_invalid(
    tmp_path: Path,
) -> None:
    ev_yaml = _write_file(tmp_path / "eval.yaml", "not_cluster_id: 1\n")
    res = run_cli(tmp_path, ["deploy", "evaluate", "-f", str(ev_yaml)])
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.payload["errors"][0]["details"].get("reason") != "restore_record_invalid"


def test_t2_f18_malformed_yaml_syntax_returns_yaml_parse_error(tmp_path: Path) -> None:
    bad_yaml = _write_file(tmp_path / "bad.yaml", "key: [unclosed\n")
    res = run_cli(
        tmp_path, ["deploy", "plan", "-f", str(bad_yaml), "--cluster-id", "1"]
    )
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.payload["errors"][0]["details"].get("reason") == "yaml_parse_error"


def test_t2_f18_non_streaming_clusters_list_rejects_jsonl(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path, ["clusters", "list", "--output", "jsonl"], default_json=False
    )
    assert res.code == int(ExitCode.ARGUMENT_ERROR)


def test_t2_f18_jq_optional_key_and_invalid_syntax(tmp_path: Path) -> None:
    r_opt = run_cli(
        tmp_path, ["clusters", "list", "--jq", ".data.nonexistent?"], default_json=False
    )
    r_fb = run_cli(
        tmp_path,
        ["clusters", "list", "--jq", '.data.nonexistent? // "fallback"'],
        default_json=False,
    )
    r_bad = run_cli(tmp_path, ["clusters", "list", "--jq", "[[["], default_json=False)
    assert r_opt.code == 0, r_opt.stderr
    assert r_opt.stdout.strip() == ""
    assert r_fb.code == 0, r_fb.stderr
    assert r_fb.stdout.strip() == "fallback"
    assert r_bad.code == int(ExitCode.ARGUMENT_ERROR)


def test_t2_f18_yaml_duplicate_keys_and_unsafe_tags_rejected(tmp_path: Path) -> None:
    dup_yaml = _write_file(tmp_path / "dup.yaml", "a: 1\na: 2\n")
    tag_yaml = _write_file(
        tmp_path / "tag.yaml", "x: !!python/object/apply:os.system ['echo hi']\n"
    )
    r1 = run_cli(tmp_path, ["deploy", "plan", "-f", str(dup_yaml), "--cluster-id", "1"])
    r2 = run_cli(tmp_path, ["deploy", "plan", "-f", str(tag_yaml), "--cluster-id", "1"])
    assert r1.code == int(ExitCode.ARGUMENT_ERROR)
    assert r2.code == int(ExitCode.ARGUMENT_ERROR)


# --- F19: Cat 6 boundary/negative (5 cases) ---
def test_t2_f19_models_rollout_plan_f_and_apply_result_conflict(tmp_path: Path) -> None:
    receipt = _write_file(
        tmp_path / "apply-receipt.json", json.dumps({"plan_id": "p1"})
    )
    res = run_cli(
        tmp_path,
        [
            "models",
            "rollout",
            "plan",
            "-f",
            str(receipt),
            "--apply-result-file",
            str(receipt),
        ],
    )
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert (
        res.payload
        and res.payload["errors"][0]["details"]["reason"] == "apply_evidence_conflict"
    )
    assert res.requests == []


def test_t2_f19_models_benchmark_help_and_benchmarks_group_removed(
    tmp_path: Path,
) -> None:
    r_srv = run_cli(tmp_path, ["benchmarks", "--help"], default_json=False)
    r_cli = run_cli(tmp_path, ["models", "benchmark", "--help"], default_json=False)
    assert r_srv.code == int(ExitCode.ARGUMENT_ERROR)
    assert r_cli.code == 0
    assert "route" in r_cli.stdout.lower()


def test_t2_f19_capabilities_unknown_command_suggests_close_matches(
    tmp_path: Path,
) -> None:
    res = run_cli(
        tmp_path, ["capabilities", "--local", "--command", "clustrs"], configured=False
    )
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.payload and "details" in res.payload["errors"][0]


def test_t2_f19_root_help_exposes_v231_families(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["--help"], default_json=False)
    assert res.code == 0
    assert "instances" in res.stdout
    assert "backends" in res.stdout
    assert "model-providers" in res.stdout
    assert "benchmarks" not in res.stdout


def test_t2_f19_deploy_plan_f_with_change_json_conflict(tmp_path: Path) -> None:
    spec = _write_file(
        tmp_path / "s.json", '{"source":"local_path","local_path":"/models/demo"}'
    )
    res = run_cli(
        tmp_path,
        [
            "deploy",
            "plan",
            "-f",
            str(spec),
            "--model-id",
            "10",
            "--change-json",
            '{"replicas":2}',
        ],
    )
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.payload["errors"][0]["details"]["reason"] == "plan_input_conflict"


# --- F20: Docs, skills & contract parity boundary/negative (5 cases) ---
def test_t2_f20_no_unredacted_secrets_in_capabilities_help_or_errors(
    tmp_path: Path,
) -> None:
    cap = run_cli(tmp_path, ["capabilities", "--local"], configured=True)
    assert "test-mgmt-secret-key" not in cap.stdout
    assert "test-inf-secret-key" not in cap.stdout


def test_t2_f20_section_3_2_out_of_scope_routes_excluded(tmp_path: Path) -> None:
    cap = run_cli(tmp_path, ["capabilities", "--local", "--schema"], configured=False)
    cmds = {
        c["command"]
        for c in cap.payload["data"]["environment"]["capabilities"]["cli"]["commands"]
    }
    for forbidden in (
        "benchmarks",
        "cloud-credentials",
        "gpu-instances",
        "worker-pools",
        "users",
        "groups",
        "organizations",
    ):
        assert not any(c == forbidden or c.startswith(f"{forbidden} ") for c in cmds), (
            forbidden
        )
    assert not any("gpu-instances" in c for c in cmds)


def test_t2_f20_write_restrictions_empty_after_plan_c_pruning() -> None:
    assert CLI_WRITE_RESTRICTIONS == {}


def test_t2_f20_capabilities_without_local_fails_unconfigured(tmp_path: Path) -> None:
    res = run_cli(tmp_path, ["capabilities"], configured=False)
    assert res.code == int(ExitCode.CONFIG_ERROR)


def test_t2_f20_capabilities_local_schema_conflict_rejected(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        ["capabilities", "--local", "--schema", "--cluster-id", "1"],
        configured=False,
    )
    assert res.code == int(ExitCode.ARGUMENT_ERROR)
    assert res.payload["errors"][0]["details"]["reason"] == "capability_query_conflict"


# =============================================================================
# TIER 3: Cross-Feature Pairwise Combinations (Retained Plan C Option A Surface)
# =============================================================================


def test_t3_01_f14_f13_pruned_commands_matrix(tmp_path: Path) -> None:
    for base_cmd in (
        ["route-targets", "create", "--route-id", "7", "--model-id", "10"],
        ["workers", "delete", "1"],
        ["clusters", "delete", "1"],
    ):
        for flags, cfg in (
            (["--yes"], True),
            (["--confirm"], True),
            ([], True),
            (["--dry-run"], True),
            ([], False),
        ):
            res = run_cli(tmp_path, [*base_cmd, *flags], configured=cfg)
            _assert_parser_rejected(
                res,
                offending=f"invalid choice: '{base_cmd[1]}'",
                context=(base_cmd, flags, cfg),
            )


def test_t3_02_f14_f16_unconfigured_write_under_0644_exits_6(tmp_path: Path) -> None:
    _write_0644_config(tmp_path, with_default=True)
    res = run_cli(
        tmp_path,
        ["models", "scale", "demo", "--replicas", "2", "--no-input"],
        configured=False,
    )
    assert res.code == int(ExitCode.USER_ACTION_REQUIRED)


def test_t3_03_f16_f18_0644_env_override_yaml_and_jq(tmp_path: Path) -> None:
    _write_0644_config(tmp_path, with_default=False)
    res = run_cli(
        tmp_path, ["clusters", "list", "--jq", ".data.items[].name"], default_json=False
    )
    assert res.code == 0, res.stderr
    assert "default-cluster" in res.stdout


def test_t3_04_f17_f18_headless_deploy_yaml_stdin_jq(tmp_path: Path) -> None:
    spec_yaml = "name: pair-stdin\nsource: local_path\nlocal_path: /models/demo\nbackend: vLLM\nreplicas: 1\ncluster_id: 1\n"
    res = run_cli(
        tmp_path,
        [
            "deploy",
            "--spec-file",
            "-",
            "--cluster-id",
            "1",
            "--no-input",
            "--yes",
            "--wait-timeout",
            "5",
            "--jq",
            ".data.route.name",
        ],
        stdin_text=spec_yaml,
        default_json=False,
    )
    assert res.code == 0, res.stderr


def test_t3_05_f17_f14_headless_deploy_yaml_dry_run(tmp_path: Path) -> None:
    spec = _write_file(
        tmp_path / "d-spec.yaml",
        "name: dry-launch\nsource: local_path\nlocal_path: /models/demo\nbackend: vLLM\nreplicas: 1\ncluster_id: 1\n",
    )
    res = run_cli(
        tmp_path,
        [
            "deploy",
            "--spec-file",
            str(spec),
            "--cluster-id",
            "1",
            "--no-input",
            "--dry-run",
        ],
    )
    assert res.code == 0, res.stderr
    assert res.payload["data"]["dry_run"] is True
    assert not any(r.method == "POST" and r.path == "/v2/models" for r in res.requests)


def test_t3_06_f15_f14_models_scale_selector_and_confirmation_modes(
    tmp_path: Path,
) -> None:
    r_dry = run_cli(tmp_path, ["models", "scale", "10", "--replicas", "2", "--dry-run"])
    r_conf = run_cli(
        tmp_path, ["models", "scale", "10", "--replicas", "2", "--confirm"]
    )
    r_yes = run_cli(tmp_path, ["models", "scale", "10", "--replicas", "1", "--yes"])
    assert r_dry.code == 0 and r_dry.payload["data"]["dry_run"] is True
    assert r_conf.code == 0 and r_yes.code == 0


def test_t3_07_f15_f6_model_file_reset_dry_run_yes_and_ready_guard(
    tmp_path: Path,
) -> None:
    r_dry = run_cli(tmp_path, ["models", "file-reset", "6", "--dry-run"])
    r_yes = run_cli(tmp_path, ["models", "file-reset", "6", "--yes"])
    r_bad = run_cli(tmp_path, ["models", "file-reset", "5", "--yes"])

    assert r_dry.code == 0, r_dry.stderr
    assert r_dry.payload and r_dry.payload["data"]["dry_run"] is True
    assert r_dry.payload["data"]["request_outcome"] == "not_sent"
    assert r_dry.payload["data"]["planned_request"]["path"] == (
        "/v2/model-files/6/reset"
    )
    assert not any(r.method == "POST" for r in r_dry.requests)

    assert r_yes.code == 0, r_yes.stderr
    posts = [r for r in r_yes.requests if r.method == "POST"]
    assert [r.path for r in posts] == ["/v2/model-files/6/reset"]

    assert r_bad.code == int(ExitCode.ARGUMENT_ERROR)
    assert r_bad.payload and r_bad.payload["errors"]
    err = r_bad.payload["errors"][0]
    assert err["code"] == "validation_error"
    assert err["details"]["reason"] == "model_file_already_ready"
    assert not any(r.method == "POST" for r in r_bad.requests)


def test_t3_11_f8_f18_watch_jsonl_workers_and_gpu_devices(tmp_path: Path) -> None:
    r1 = run_cli(
        tmp_path,
        ["workers", "list", "--watch", "--output", "jsonl", "--max-events", "1"],
        default_json=False,
    )
    r2 = run_cli(
        tmp_path,
        ["gpu-devices", "list", "--watch", "--output", "jsonl", "--max-events", "1"],
        default_json=False,
    )
    assert r1.code == 0 and r2.code == 0
    assert json.loads(r1.stdout.splitlines()[0])
    assert json.loads(r2.stdout.splitlines()[0])


def test_t3_12_f9_f10_filters_combined_with_sort_by(tmp_path: Path) -> None:
    r1 = run_cli(
        tmp_path,
        [
            "route-targets",
            "list",
            "--route-name",
            "demo",
            "--model-id",
            "10",
            "--sort-by=-weight",
        ],
    )
    r2 = run_cli(
        tmp_path,
        [
            "models",
            "my-models",
            "--state",
            "ready",
            "--categories",
            "llm",
            "--search",
            "demo",
            "--sort-by",
            "name",
        ],
    )
    assert r1.code == 0 and r2.code == 0
    assert r1.requests[0].query.get("sort_by") == ["-weight"]
    assert r2.requests[0].query.get("sort_by") == ["name"]


def test_t3_13_f9_f8_workers_filter_sort_and_watch_plus_clusters_sort(
    tmp_path: Path,
) -> None:
    res = run_cli(
        tmp_path,
        [
            "workers",
            "list",
            "--cluster-id",
            "1",
            "--sort-by=-gpus",
            "--watch",
            "--max-events",
            "1",
            "--output",
            "jsonl",
        ],
        default_json=False,
    )
    assert res.code == 0, res.stderr
    q = res.requests[0].query
    assert q.get("cluster_id") == ["1"]
    assert "sort_by" not in q
    assert q.get("watch") == ["true"]
    watch_events = [
        json.loads(line) for line in res.stdout.splitlines() if line.strip()
    ]
    assert any(
        ev.get("type") == "warning"
        and ev.get("data", {}).get("code") == "watch_sort_by_ignored"
        and ev.get("data", {}).get("details") == {"sort_by": "-gpus"}
        for ev in watch_events
    )

    r_workers_list = run_cli(
        tmp_path,
        [
            "workers",
            "list",
            "--cluster-id",
            "1",
            "--sort-by=-gpus",
        ],
    )
    assert r_workers_list.code == 0, r_workers_list.stderr
    wq = r_workers_list.requests[0].query
    assert wq.get("cluster_id") == ["1"]
    assert wq.get("sort_by") == ["-gpus"]

    r_clusters = run_cli(
        tmp_path,
        [
            "clusters",
            "list",
            "--gpu-instance-enabled",
            "false",
            "--sort-by=-workers",
        ],
    )
    assert r_clusters.code == 0, r_clusters.stderr
    cq = r_clusters.requests[0].query
    assert cq.get("gpu_instance_enabled") == ["false"]
    assert cq.get("sort_by") == ["-workers"]


def test_t3_14_f11_f19_models_logs_download_to_and_save_to_aliases(
    tmp_path: Path,
) -> None:
    l1 = tmp_path / "l1.log"
    l2 = tmp_path / "l2.log"
    r1 = run_cli(
        tmp_path,
        [
            "models",
            "logs",
            "--id",
            "10",
            "--source",
            "s1",
            "--worker-id",
            "1",
            "--download-to",
            str(l1),
        ],
    )
    r2 = run_cli(
        tmp_path,
        [
            "models",
            "logs",
            "--id",
            "10",
            "--source",
            "s1",
            "--worker-id",
            "1",
            "--save-to",
            str(l2),
        ],
    )
    assert r1.code == 0 and r2.code == 0
    assert l1.exists() and l2.exists()


def test_t3_15_f11_f18_models_logs_follow_jsonl_vs_non_streaming(
    tmp_path: Path,
) -> None:
    r_ok = run_cli(
        tmp_path,
        ["models", "logs", "--id", "10", "--follow", "--output", "jsonl"],
        default_json=False,
    )
    r_bad = run_cli(
        tmp_path,
        ["models", "logs", "--id", "10", "--output", "jsonl"],
        default_json=False,
    )
    assert r_ok.code == 0
    assert r_bad.code == int(ExitCode.ARGUMENT_ERROR)


def test_t3_16_f14_workers_update_dry_run_vs_confirm_maintenance(
    tmp_path: Path,
) -> None:
    r_dry = run_cli(
        tmp_path,
        [
            "workers",
            "update",
            "--name",
            "worker-1",
            "--maintenance",
            "enabled",
            "--maintenance-message",
            "drain node",
            "--dry-run",
        ],
    )
    r_conf = run_cli(
        tmp_path,
        [
            "workers",
            "update",
            "--name",
            "worker-1",
            "--maintenance",
            "enabled",
            "--maintenance-message",
            "drain node",
            "--confirm",
        ],
    )
    assert r_dry.code == 0 and r_conf.code == 0
    assert not any(r.method == "PUT" for r in r_dry.requests)
    assert any(r.method == "PUT" and r.path == "/v2/workers/1" for r in r_conf.requests)


def test_t3_18_f7_f18_backends_catalog_jq_and_pretty(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        [
            "backends",
            "catalog",
            "--cluster-id",
            "1",
            "--jq",
            ".data.items[].backend_name",
            "--pretty",
        ],
        default_json=False,
    )
    assert res.code == 0, res.stderr
    assert "vLLM" in res.stdout


def test_t3_20_f12_f15_workers_update_removed_flags_rejected_with_dry_run(
    tmp_path: Path,
) -> None:
    r1 = run_cli(
        tmp_path,
        ["workers", "update", "1", "--new-name", "w1-new", "--dry-run"],
    )
    r2 = run_cli(
        tmp_path,
        ["workers", "update", "1", "--labels-json", '{"token": "bad"}', "--dry-run"],
    )
    assert r1.code == int(ExitCode.ARGUMENT_ERROR) and r1.requests == []
    assert r2.code == int(ExitCode.ARGUMENT_ERROR) and r2.requests == []
    _assert_parser_rejected(r1, offending="--new-name")
    _assert_parser_rejected(r2, offending="--labels-json")


def test_t3_21_f19_f20_capabilities_models_schema_size_and_benchmarks_absent(
    tmp_path: Path,
) -> None:
    res = run_cli(
        tmp_path,
        ["capabilities", "--local", "--schema", "--command", "models"],
        configured=False,
    )
    assert res.code == 0, res.stderr
    assert len(res.stdout.encode("utf-8")) < 100 * 1024
    for entry in res.payload["data"]["environment"]["capabilities"]["cli"]["commands"]:
        assert entry["command"].startswith("models")
        jsonschema.Draft202012Validator.check_schema(entry["arguments_schema"])

    r_removed = run_cli(
        tmp_path,
        ["capabilities", "--local", "--schema", "--command", "benchmarks"],
        configured=False,
    )
    assert r_removed.code == int(ExitCode.ARGUMENT_ERROR)


def test_t3_23_f10_f15_models_my_models_then_numeric_status(tmp_path: Path) -> None:
    r_list = run_cli(
        tmp_path, ["models", "my-models", "--state", "ready", "--categories", "llm"]
    )
    r_stat = run_cli(tmp_path, ["models", "status", "10"])
    assert r_list.code == 0 and r_stat.code == 0


def test_t3_24_f14_f19_deploy_apply_plan_file_yes_and_confirm(tmp_path: Path) -> None:
    p1 = tmp_path / "p1.json"
    p2 = tmp_path / "p2.json"
    assert (
        run_cli(
            tmp_path,
            [
                "deploy",
                "plan",
                "--source",
                "local_path",
                "--model",
                "/models/demo",
                "--cluster-id",
                "1",
                "--save-to",
                str(p1),
            ],
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            [
                "deploy",
                "plan",
                "--source",
                "local_path",
                "--model",
                "/models/demo2",
                "--cluster-id",
                "1",
                "--save-to",
                str(p2),
            ],
        ).code
        == 0
    )
    assert (
        run_cli(tmp_path, ["deploy", "apply", "--plan-file", str(p1), "--yes"]).code
        == 0
    )
    assert (
        run_cli(tmp_path, ["deploy", "apply", "--plan-file", str(p2), "--confirm"]).code
        == 0
    )


# =============================================================================
# TIER 4: Real-World Multi-Step Application Scenarios (Retained E2E Workflows)
# =============================================================================


def test_t4_01_headless_yaml_deploy_pipeline(tmp_path: Path) -> None:
    """Broken 0644 config -> env vars -> config check -> discovery -> headless stdin YAML deploy -> apply."""
    _write_0644_config(tmp_path, with_default=False)
    srv = MockGPUStackServer()
    assert run_cli(tmp_path, ["config", "check"], server=srv).code == 0
    assert (
        run_cli(
            tmp_path,
            [
                "clusters",
                "list",
                "--gpu-instance-enabled",
                "false",
                "--sort-by=-ready_workers",
            ],
            server=srv,
        ).code
        == 0
    )
    assert run_cli(tmp_path, ["backends", "catalog"], server=srv).code == 0
    plan_file = tmp_path / "headless-plan.json"
    spec_yaml = "name: e2e-yaml-model\nsource: local_path\nlocal_path: /models/demo\nbackend: vLLM\nreplicas: 1\n"
    r_plan = run_cli(
        tmp_path,
        ["deploy", "plan", "-f", "-", "--cluster-id", "1", "--save-to", str(plan_file)],
        server=srv,
        stdin_text=spec_yaml,
    )
    assert r_plan.code == 0, r_plan.stderr
    r_apply = run_cli(
        tmp_path, ["deploy", "apply", "-f", str(plan_file), "--yes"], server=srv
    )
    assert r_apply.code == 0, r_apply.stderr


def test_t4_04_cluster_and_backend_read_only_inspection(tmp_path: Path) -> None:
    """clusters list -> get -> topology -> access -> backends list -> get -> catalog."""
    srv = MockGPUStackServer()
    assert (
        run_cli(
            tmp_path,
            [
                "clusters",
                "list",
                "--gpu-instance-enabled",
                "false",
                "--sort-by=-workers",
            ],
            server=srv,
        ).code
        == 0
    )
    r_get = run_cli(tmp_path, ["clusters", "get", "1"], server=srv)
    assert r_get.code == 0 and "hf_cluster_secret" not in r_get.stdout
    assert run_cli(tmp_path, ["clusters", "topology", "1"], server=srv).code == 0
    assert run_cli(tmp_path, ["clusters", "access", "1"], server=srv).code == 0
    assert (
        run_cli(
            tmp_path,
            ["backends", "list", "--backend-source", "built_in"],
            server=srv,
        ).code
        == 0
    )
    assert run_cli(tmp_path, ["backends", "get", "1"], server=srv).code == 0
    assert (
        run_cli(tmp_path, ["backends", "catalog", "--cluster-id", "1"], server=srv).code
        == 0
    )


def test_t4_05_worker_inspection_and_maintenance_drain(tmp_path: Path) -> None:
    """workers list -> get -> gpu-devices list/get -> workers update maintenance dry-run/enable/disable -> delete rejected."""
    srv = MockGPUStackServer()
    assert (
        run_cli(tmp_path, ["workers", "list", "--sort-by=-gpus"], server=srv).code == 0
    )
    assert (
        run_cli(tmp_path, ["workers", "get", "--name", "worker-1"], server=srv).code
        == 0
    )
    assert (
        run_cli(
            tmp_path, ["gpu-devices", "list", "--sort-by=-temperature"], server=srv
        ).code
        == 0
    )
    assert run_cli(tmp_path, ["gpu-devices", "get", "1-0"], server=srv).code == 0
    drain_args = [
        "workers",
        "update",
        "--name",
        "worker-1",
        "--maintenance",
        "enabled",
        "--maintenance-message",
        "GPU drain",
    ]
    worker_before = copy.deepcopy(srv._find(srv.workers, 1))
    r_dry = run_cli(tmp_path, [*drain_args, "--dry-run"], server=srv)
    assert r_dry.code == 0, r_dry.stderr
    assert r_dry.payload and r_dry.payload["data"]["dry_run"] is True
    assert r_dry.payload["data"]["request_outcome"] == "not_sent"
    assert not any(r.method == "PUT" for r in r_dry.requests)
    assert srv._find(srv.workers, 1) == worker_before

    r_enable = run_cli(tmp_path, [*drain_args, "--yes"], server=srv)
    assert r_enable.code == 0, r_enable.stderr
    enable_puts = [r for r in r_enable.requests if r.method == "PUT"]
    assert [r.path for r in enable_puts] == ["/v2/workers/1"]
    assert enable_puts[0].json_body["maintenance"] == {
        "enabled": True,
        "message": "GPU drain",
    }
    assert srv._find(srv.workers, 1)["maintenance"] == {
        "enabled": True,
        "message": "GPU drain",
    }

    r_disable = run_cli(
        tmp_path,
        [
            "workers",
            "update",
            "1",
            "--maintenance",
            "disabled",
            "--maintenance-message",
            "",
            "--yes",
        ],
        server=srv,
    )
    assert r_disable.code == 0, r_disable.stderr
    disable_puts = [r for r in r_disable.requests if r.method == "PUT"]
    assert [r.path for r in disable_puts] == ["/v2/workers/1"]
    assert disable_puts[0].json_body["maintenance"] == {
        "enabled": False,
        "message": None,
    }
    assert srv._find(srv.workers, 1)["maintenance"] == {
        "enabled": False,
        "message": None,
    }
    r_del = run_cli(tmp_path, ["workers", "delete", "1"], server=srv)
    _assert_parser_rejected(r_del, offending="invalid choice: 'delete'")


def test_t4_06_model_file_inspection_and_reset_guard(tmp_path: Path) -> None:
    """models files --sort-by -> file-get -> file-reset ready refused -> file-reset stalled dry-run -> --yes."""
    srv = MockGPUStackServer()
    assert (
        run_cli(tmp_path, ["models", "files", "--sort-by=-created_at"], server=srv).code
        == 0
    )
    assert run_cli(tmp_path, ["models", "file-get", "5"], server=srv).code == 0
    r_ready_dry = run_cli(
        tmp_path, ["models", "file-reset", "5", "--dry-run"], server=srv
    )
    assert r_ready_dry.code == 0
    assert (
        r_ready_dry.payload["data"]["preflight_blocker"] == "model_file_already_ready"
    )
    r_ready_yes = run_cli(tmp_path, ["models", "file-reset", "5", "--yes"], server=srv)
    assert r_ready_yes.code == int(ExitCode.ARGUMENT_ERROR)
    assert (
        run_cli(tmp_path, ["models", "file-reset", "6", "--dry-run"], server=srv).code
        == 0
    )
    assert (
        run_cli(tmp_path, ["models", "file-reset", "6", "--yes"], server=srv).code == 0
    )


def test_t4_07_multi_category_model_discovery_and_smoke(tmp_path: Path) -> None:
    """catalog -> my-models -> pd-modes -> draft-models -> instances list/get -> smoke (embedding)."""
    srv = MockGPUStackServer()
    assert (
        run_cli(
            tmp_path,
            ["models", "catalog", "--categories", "embedding", "--search", "bge"],
            server=srv,
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            ["models", "my-models", "--state", "ready", "--categories", "llm"],
            server=srv,
        ).code
        == 0
    )
    assert run_cli(tmp_path, ["models", "pd-modes"], server=srv).code == 0
    assert run_cli(tmp_path, ["models", "draft-models"], server=srv).code == 0
    assert (
        run_cli(tmp_path, ["instances", "list", "--model", "10"], server=srv).code == 0
    )
    assert run_cli(tmp_path, ["instances", "get", "20"], server=srv).code == 0
    r_smoke = run_cli(tmp_path, ["models", "smoke", "embed-route"], server=srv)
    assert r_smoke.code == 0, r_smoke.stderr
    assert any(r.path == "/v1/embeddings" for r in r_smoke.requests)


def test_t4_08_multi_worker_log_triage_and_download(tmp_path: Path) -> None:
    """instances log-options -> download without source rejected -> download with source 0600 -> follow jsonl."""
    srv = MockGPUStackServer()
    assert run_cli(tmp_path, ["instances", "log-options", "20"], server=srv).code == 0
    out_log = tmp_path / "triaged.log"
    assert run_cli(
        tmp_path,
        ["models", "logs", "10", "--worker-id", "1", "--download-to", str(out_log)],
        server=srv,
    ).code == int(ExitCode.ARGUMENT_ERROR)
    assert (
        run_cli(
            tmp_path,
            [
                "models",
                "logs",
                "10",
                "--source",
                "s1",
                "--worker-id",
                "1",
                "--download-to",
                str(out_log),
            ],
            server=srv,
        ).code
        == 0
    )
    assert stat.S_IMODE(out_log.stat().st_mode) == 0o600
    assert (
        run_cli(
            tmp_path,
            ["models", "logs", "10", "--follow", "--output", "jsonl"],
            server=srv,
            default_json=False,
        ).code
        == 0
    )


def test_t4_09_v231_async_202_restart_and_delete_convergence(tmp_path: Path) -> None:
    """models restart (202 stop-barrier) -> readiness -> models delete (202 cleanup_pending) -> 404."""
    srv = MockGPUStackServer()
    srv.async_restart_models.add(10)
    srv.async_delete_models.add(10)
    r_restart = run_cli(
        tmp_path,
        [
            "models",
            "restart",
            "--id",
            "10",
            "--yes",
            "--wait-timeout",
            "10",
            "--wait-interval",
            "0.01",
        ],
        server=srv,
    )
    assert r_restart.code == 0, r_restart.stderr
    assert any(
        r.method == "POST" and r.path == "/v2/models/10/restart"
        for r in r_restart.requests
    )
    r_del = run_cli(tmp_path, ["models", "delete", "--id", "10", "--yes"], server=srv)
    assert r_del.code == 0, r_del.stderr
    assert any(
        r.method == "DELETE" and r.path == "/v2/models/10" for r in r_del.requests
    )


def test_t4_10_route_and_target_safe_management(tmp_path: Path) -> None:
    """routes list -> route-targets list -> pruned route-targets create rejected -> update --yes -> policy set --yes."""
    srv = MockGPUStackServer()
    assert (
        run_cli(
            tmp_path,
            ["routes", "list", "--name", "demo", "--sort-by=-ready_targets"],
            server=srv,
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            ["route-targets", "list", "--route-name", "demo", "--sort-by=-weight"],
            server=srv,
        ).code
        == 0
    )
    r_blk = run_cli(
        tmp_path,
        ["route-targets", "create", "--route-id", "7", "--model-id", "10"],
        server=srv,
    )
    assert r_blk.code == int(ExitCode.ARGUMENT_ERROR) and r_blk.requests == []
    assert (
        run_cli(
            tmp_path,
            ["route-targets", "update", "8", "--weight", "50", "--yes"],
            server=srv,
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            ["routes", "policy", "set", "7", "--policy", "public", "--yes"],
            server=srv,
        ).code
        == 0
    )


def test_t4_11_model_provider_read_only_inspection(tmp_path: Path) -> None:
    """model-providers list -> get -> pruned write/probe commands rejected locally."""
    srv = MockGPUStackServer()
    assert (
        run_cli(
            tmp_path,
            ["model-providers", "list", "--name", "openai-main", "--sort-by", "id"],
            server=srv,
        ).code
        == 0
    )
    r_get = run_cli(
        tmp_path, ["model-providers", "get", "--name", "openai-main"], server=srv
    )
    assert r_get.code == 0 and r_get.payload["data"]["resource"]["id"] == 4
    for pruned in (
        ["model-providers", "create", "-f", "oai.json", "--yes"],
        ["model-providers", "test-model", "4", "--model-name", "gpt-4o"],
        ["model-providers", "update", "4", "--description", "e2e", "--dry-run"],
    ):
        res = run_cli(tmp_path, pruned, server=srv)
        assert res.code == int(ExitCode.ARGUMENT_ERROR), pruned
        assert res.requests == []


def test_t4_13_rollout_and_native_anthropic_compatibility(tmp_path: Path) -> None:
    """snapshot create -> update native_anthropic_api --dry-run -> plan -> apply -> rollout plan -> rollout apply."""
    srv = MockGPUStackServer()
    snap = tmp_path / "snap.json"
    plan_f = tmp_path / "plan.json"
    app_f = tmp_path / "apply.json"
    roll_f = tmp_path / "rollout.json"
    assert (
        run_cli(
            tmp_path,
            [
                "models",
                "snapshot",
                "create",
                "--model-id",
                "10",
                "--save-to",
                str(snap),
            ],
            server=srv,
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            [
                "models",
                "update",
                "--id",
                "10",
                "--patch-json",
                '{"native_anthropic_api": true}',
                "--dry-run",
            ],
            server=srv,
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            [
                "deploy",
                "plan",
                "--baseline-snapshot",
                str(snap),
                "--change-json",
                json.dumps({"backend_parameters": ["--max-model-len=131072"]}),
                "--save-to",
                str(plan_f),
            ],
            server=srv,
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            [
                "deploy",
                "apply",
                "-f",
                str(plan_f),
                "--result-file",
                str(app_f),
                "--confirm",
            ],
            server=srv,
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            [
                "models",
                "rollout",
                "plan",
                "--plan-file",
                str(plan_f),
                "--apply-result-file",
                str(app_f),
                "--save-to",
                str(roll_f),
            ],
            server=srv,
        ).code
        == 0
    )
    assert (
        run_cli(
            tmp_path,
            [
                "models",
                "rollout",
                "apply",
                "-f",
                str(roll_f),
                "--allow-downtime",
                "--wait-interval",
                "0.01",
                "--yes",
            ],
            server=srv,
        ).code
        == 0
    )


def test_t4_14_broken_config_and_agent_recovery(tmp_path: Path) -> None:
    """0644 config.toml missing default_profile -> config check remediation -> config list -> compact capabilities."""
    _write_0644_config(tmp_path, with_default=False)
    srv = MockGPUStackServer()
    r_chk = run_cli(tmp_path, ["config", "check"], server=srv)
    assert r_chk.code == 0, r_chk.stderr
    assert "chmod 600" in json.dumps(r_chk.payload)
    assert run_cli(tmp_path, ["config", "list"], server=srv).code == 0
    r_cap = run_cli(
        tmp_path,
        ["capabilities", "--local", "--schema", "--command", "models"],
        configured=False,
    )
    assert r_cap.code == 0
    assert len(r_cap.stdout.encode("utf-8")) < 100 * 1024


def test_t4_15_adversarial_error_and_redaction_audit(tmp_path: Path) -> None:
    """Invalid eval.yaml error accuracy + unconfigured write Exit 6 + zero secret leaks across errors."""
    ev_yaml = _write_file(tmp_path / "bad-eval.yaml", "wrong_key: true\n")
    r_ev = run_cli(tmp_path, ["deploy", "evaluate", "-f", str(ev_yaml)])
    assert r_ev.code == int(ExitCode.ARGUMENT_ERROR)
    assert (
        r_ev.payload["errors"][0]["details"].get("reason") != "restore_record_invalid"
    )

    r_unconf = run_cli(
        tmp_path,
        ["models", "scale", "demo", "--replicas", "2", "--no-input"],
        configured=False,
    )
    assert r_unconf.code == int(ExitCode.USER_ACTION_REQUIRED)

    srv = MockGPUStackServer()
    srv.error_overrides[("GET", "/v2/models")] = (
        500,
        {"message": "Bearer test-mgmt-secret-key rejected on upstream"},
    )
    r_err = run_cli(tmp_path, ["models", "list"], server=srv)
    assert r_err.code == int(ExitCode.API_ERROR)
    assert "test-mgmt-secret-key" not in r_err.stdout + r_err.stderr


@pytest.mark.parametrize(
    ("extra_args", "stdin_is_tty", "stdin_text"),
    [
        (["--model", "/models/demo", "--cluster-id", "1", "--no-input"], True, ""),
        (["--model", "/models/demo", "--cluster-id", "1"], False, ""),
        (["--spec-file", "-", "--cluster-id", "1"], True, "name: demo\n"),
    ],
)
def test_headless_deploy_requires_yes_before_config_error_and_remote_calls(
    tmp_path: Path,
    extra_args: list[str],
    stdin_is_tty: bool,
    stdin_text: str,
) -> None:
    res = run_cli(
        tmp_path,
        ["deploy", *extra_args],
        configured=False,
        stdin_is_tty=stdin_is_tty,
        stdin_text=stdin_text,
    )
    assert res.code == int(ExitCode.USER_ACTION_REQUIRED), res.stdout + res.stderr
    assert res.payload is not None
    err = res.payload["errors"][0]
    assert err["code"] == "user_action_required"
    assert err["details"]["reason"] == "confirmation_required_before_dispatch"
    assert err["details"]["remote_write"] is False
    assert res.requests == []


def test_headless_deploy_model_dry_run_succeeds_without_yes(tmp_path: Path) -> None:
    res = run_cli(
        tmp_path,
        [
            "deploy",
            "--model",
            "/models/demo",
            "--sources",
            "local_path",
            "--cluster-id",
            "1",
            "--no-input",
            "--dry-run",
        ],
    )
    assert res.code == 0, res.stderr
    assert res.payload["data"]["dry_run"] is True
    assert not any(r.method == "POST" and r.path == "/v2/models" for r in res.requests)
