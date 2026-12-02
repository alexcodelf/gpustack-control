"""Local HTTP deployment services and CLI plan setup shared by command tests."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import httpx

from tests.unit.cli_runtime_support import RuntimeService
from tests.unit.server_assessment_support import evaluation_response


class DeploymentService(RuntimeService):
    def __init__(self, fault=None):
        super().__init__()
        self.fault = fault
        self.models = {}
        self.routes = {}
        self.bindings = []
        self.keys = {}
        self.invocations = []
        self.backends = _build_backends()

    def handler(self, request):
        self.calls.append(request)
        path, verb = request.url.path, request.method
        now = "2026-09-20T00:00:00Z"

        def page(values):
            return httpx.Response(
                200,
                json={
                    "items": list(values),
                    "pagination": {
                        "page": 1,
                        "perPage": 100,
                        "totalPage": 1,
                        "total": len(values),
                    },
                },
            )

        if verb == "GET":
            if path == "/v2/clusters":
                return page(
                    [{"id": 1, "name": "prod", "state": "ready", "provider": "Docker"}]
                )
            if path == "/v2/workers":
                return page(
                    [
                        {
                            **w,
                            "ifname": "eth0",
                            "port": 10150,
                            "created_at": now,
                            "updated_at": now,
                        }
                        for w in _build_workers()
                    ]
                )
            if path == "/v2/inference-backends":
                return page(
                    [{**b, "created_at": now, "updated_at": now} for b in self.backends]
                )
            if path == "/v2/model-files":
                return page(
                    [
                        {
                            "id": 1,
                            "source": "local_path",
                            "local_path": "/models/demo",
                            "resolved_path": "/models/demo",
                            "state": "ready",
                            "worker_id": 11,
                            "cluster_id": 1,
                            "size": 1024,
                            "is_dir": True,
                        }
                    ]
                )
            if path == "/v2/models":
                return page(self.models.values())
            if path == "/v2/model-routes":
                return page(self.routes.values())
            if path == "/v2/model-route-targets":
                return page(self.bindings)
            if path == "/v2/model-instances":
                return page([])
            if path == "/v2/api-keys":
                return page(
                    [
                        {k: v for k, v in item.items() if k != "value"}
                        for item in self.keys.values()
                    ]
                )
            if path.startswith("/v2/models/"):
                rest = path.removeprefix("/v2/models/")
                if rest.endswith("/instances"):
                    mid = rest.removesuffix("/instances")
                    if mid.isdigit():
                        identifier = int(mid)
                        if identifier not in self.models:
                            return httpx.Response(404, json={})
                        items = [
                            inst
                            for inst in getattr(self, "instances", [])
                            if inst.get("model_id") == identifier
                        ]
                        return page(items)
                    return httpx.Response(404, json={})
                if rest.isdigit():
                    identifier = int(rest)
                    return httpx.Response(
                        200 if identifier in self.models else 404,
                        json=self.models.get(identifier, {}),
                    )
                return httpx.Response(404, json={})
            if path == "/v2/model-routes/201/access":
                return httpx.Response(
                    200, json={"access_policy": "public", "principals": []}
                )
            if path.startswith("/v2/model-routes/"):
                rest = path.removeprefix("/v2/model-routes/")
                if rest.isdigit():
                    identifier = int(rest)
                    return httpx.Response(
                        200 if identifier in self.routes else 404,
                        json=self.routes.get(identifier, {}),
                    )
                return httpx.Response(404, json={})
            if path == "/openapi.json":
                return httpx.Response(
                    200,
                    json={
                        "openapi": "3.1.0",
                        "info": {"title": "GPUStack", "version": "2.2.3"},
                        "paths": {},
                    },
                )
            return httpx.Response(404, json={})
        if verb == "POST" and path == "/v2/model-evaluations":
            body = json.loads(request.content)
            return httpx.Response(
                200, json=evaluation_response(cluster_id=body["cluster_id"])
            )
        if verb == "POST" and path == "/v2/models":
            payload = json.loads(request.content)
            model = {
                **self.model,
                **payload,
                "id": 101,
                "ready_replicas": 1,
                "created_at": now,
                "updated_at": now,
            }
            if self.fault == "ready_timeout":
                model["ready_replicas"] = 0
            self.models[101] = model
            name = payload["name"]
            self.routes[201] = {
                "id": 201,
                "name": name,
                "effective_name": name,
                "targets": 1,
                "ready_targets": 1,
                "created_at": now,
                "updated_at": now,
                "categories": ["llm"],
                "models": [101],
                "owner_id": 1,
            }
            self.bindings = [
                {
                    "id": 301,
                    "name": name,
                    "route_id": 201,
                    "route_name": name,
                    "model_id": 101,
                    "weight": 100,
                    "state": "active",
                    "created_at": now,
                    "updated_at": now,
                    "provider_id": None,
                    "fallback_status_codes": None,
                    "overridden_model_name": None,
                }
            ]
            return httpx.Response(
                200,
                json=model,
                extensions={"drop_connection": self.fault == "create_lost"},
            )
        if verb == "PUT" and path == "/v2/model-routes/201":
            data = json.loads(request.content)
            self.routes[201].update(data)
            self.routes[201]["effective_name"] = self.routes[201]["name"]
            for binding in self.bindings:
                binding["route_name"] = self.routes[201]["name"]
            return httpx.Response(200, json=self.routes[201])
        if verb == "POST" and path == "/v2/api-keys":
            data = json.loads(request.content)
            key = {
                **data,
                "id": 401,
                "value": "private-created-inference-key",
                "created_at": now,
                "updated_at": now,
                "expires_at": (datetime.now(UTC) + timedelta(minutes=2)).isoformat(),
            }
            self.keys[401] = key
            return httpx.Response(
                200, json=key, extensions={"drop_connection": self.fault == "key_lost"}
            )
        if verb == "POST" and path == "/v1/chat/completions":
            assert (
                request.headers["authorization"]
                == "Bearer private-created-inference-key"
            )
            assert (
                json.loads(request.content)["model"]
                == self.routes[201]["effective_name"]
            )
            if self.fault in {"inference", "inference_and_key"}:
                return httpx.Response(503, json={"error": {"message": "unavailable"}})
            if self.fault == "inference_lost":
                return httpx.Response(200, extensions={"drop_connection": True})
            if self.fault == "empty_stream":
                return httpx.Response(200, text="data: [DONE]\n\n")
            if self.fault == "target_drift":
                self.bindings[0]["weight"] = 50
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"OK"}}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            )
        if verb == "DELETE":
            if path == "/v2/api-keys/401":
                if self.fault in {"key_cleanup", "inference_and_key"}:
                    return httpx.Response(503, json={})
                self.keys.pop(401, None)
                return httpx.Response(
                    204, extensions={"drop_connection": self.fault == "key_delete_lost"}
                )
            if path == "/v2/models/101":
                if self.fault == "model_cleanup":
                    return httpx.Response(503, json={})
                self.models.pop(101, None)
                self.bindings = []
                return httpx.Response(204)
            if path == "/v2/model-routes/201":
                self.routes.pop(201, None)
                return httpx.Response(204)
        return httpx.Response(404, json={})


def _build_workers() -> list[dict]:
    return [
        {
            "id": 11,
            "name": "worker-a",
            "hostname": "worker-a",
            "ip": "10.0.0.11",
            "labels": {},
            "state": "ready",
            "provider": "Docker",
            "cluster_id": 1,
            "cluster_name": "prod",
            "status": {
                "gpu_devices": [
                    {
                        "name": "NVIDIA L40S",
                        "vendor": "NVIDIA",
                        "type": "cuda",
                        "memory": {
                            "total": 48 * 1024**3,
                            "used": 8 * 1024**3,
                            "allocated": 8 * 1024**3,
                            "is_unified_memory": False,
                        },
                        "index": 0,
                    },
                    {
                        "name": "NVIDIA L40S",
                        "vendor": "NVIDIA",
                        "type": "cuda",
                        "memory": {
                            "total": 48 * 1024**3,
                            "used": 10 * 1024**3,
                            "allocated": 10 * 1024**3,
                            "is_unified_memory": False,
                        },
                        "index": 1,
                    },
                ]
            },
        },
        {
            "id": 12,
            "name": "worker-b",
            "hostname": "worker-b",
            "ip": "10.0.0.12",
            "labels": {},
            "state": "ready",
            "provider": "Docker",
            "cluster_id": 1,
            "cluster_name": "prod",
            "status": {
                "gpu_devices": [
                    {
                        "name": "NVIDIA L40S",
                        "vendor": "NVIDIA",
                        "type": "cuda",
                        "memory": {
                            "total": 48 * 1024**3,
                            "used": 9 * 1024**3,
                            "allocated": 9 * 1024**3,
                            "is_unified_memory": False,
                        },
                        "index": 0,
                    },
                    {
                        "name": "NVIDIA L40S",
                        "vendor": "NVIDIA",
                        "type": "cuda",
                        "memory": {
                            "total": 48 * 1024**3,
                            "used": 9 * 1024**3,
                            "allocated": 9 * 1024**3,
                            "is_unified_memory": False,
                        },
                        "index": 1,
                    },
                ]
            },
        },
    ]


def _build_backends() -> list[dict]:
    return [
        {"id": 1, "backend_name": "vllm", "enabled": True, "is_built_in": True},
        {"id": 2, "backend_name": "sglang", "enabled": True, "is_built_in": True},
        {"id": 3, "backend_name": "custom", "enabled": True, "is_built_in": True},
    ]


def plan(cli, tmp_path, *extra):
    return cli(
        "deploy",
        "plan",
        "--source",
        "local_path",
        "--model",
        "/models/demo",
        "--backend",
        "vllm",
        "--cluster-id",
        "1",
        "--save-to",
        tmp_path / "plan.json",
        *extra,
    )["data"]


class AssessedDeploymentService(DeploymentService):
    def __init__(self, *, compatible=True, default_spec=None, status=200):
        super().__init__()
        self.compatible = compatible
        self.default_spec = default_spec
        self.evaluation_status = status
        self.evaluations = []
        self.lose_creation = False

    def handler(self, request):
        if request.method == "POST" and request.url.path == "/v2/model-evaluations":
            self.calls.append(request)
            body = json.loads(request.content)
            self.evaluations.append(body)
            result = {
                "compatible": self.compatible,
                "compatibility_messages": []
                if self.compatible
                else ["Server found no schedulable worker."],
                "scheduling_messages": [],
                "default_spec": deepcopy(self.default_spec),
                "resource_claim": {"ram": 1024, "vram": 2048}
                if self.compatible
                else None,
                "resource_claim_by_cluster_id": {
                    str(body["cluster_id"]): {"ram": 1024, "vram": 2048}
                }
                if self.compatible
                else {},
                "error": None,
                "error_message": None,
            }
            return httpx.Response(self.evaluation_status, json={"results": [result]})
        result = super().handler(request)
        if (
            request.method == "POST"
            and request.url.path == "/v2/models"
            and self.lose_creation
        ):
            result.extensions["drop_connection"] = True
        return result
