"""Stateful rollout service and execution assertions shared by control tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import httpx

from gpustack_ctl.deploy.deployment_change import (
    apply_model_change_plan,
    build_model_change_plan,
)
from gpustack_ctl.models.model_observation import ModelSelector
from gpustack_ctl.runtime.instance_rollout import execute_rollout, prepare_rollout
from tests.unit.configuration_support import (
    RUNTIME_METADATA,
    RUNTIME_PARAMETERS,
    legacy_model,
    schema_document,
    startup_logs,
)


class Service:
    def __init__(self, replicas: int = 1, base_url: str = "https://gpu.example"):
        self.model = legacy_model()
        self.model.update(
            backend="vLLM",
            backend_parameters=copy.deepcopy(RUNTIME_PARAMETERS),
            meta=copy.deepcopy(RUNTIME_METADATA),
            replicas=replicas,
            ready_replicas=replicas,
            created_at="2026-09-01T00:00:00Z",
            updated_at="2026-09-01T00:00:00Z",
        )
        self.instances = [self.instance(20 + n) for n in range(replicas)]
        self.targets = [
            {
                "id": 8,
                "model_id": 10,
                "route_id": 7,
                "route_name": "demo",
                "name": "target",
                "state": "active",
                "weight": 100,
                "fallback_status_codes": None,
                "created_at": "2026-09-01T00:00:00Z",
                "updated_at": "2026-09-01T00:00:00Z",
            }
        ]
        self.calls: list[httpx.Request] = []
        self.mode = "success"
        self.log_mode = "success"
        self.key_ok = True
        self.journal: Path | None = None
        self.log_hook = None
        self.http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": "Bearer management-test"},
            transport=httpx.MockTransport(self.handler),
        )
        self.client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: self.http),
            inference_client_factory=lambda: httpx.AsyncClient(
                base_url=base_url, transport=httpx.MockTransport(self.handler)
            ),
        )

    def instance(self, identifier: int):
        return {
            "id": identifier,
            "model_id": 10,
            "name": f"instance-{identifier}",
            "model_name": "demo",
            "worker_id": 1,
            "created_at": "2026-09-19T14:00:00Z",
            "updated_at": "2026-09-19T14:00:00Z",
            "restart_count": 0,
            "last_restart_time": None,
            "pid": identifier,
            "state": "running",
            "backend": "vLLM",
            "cluster_id": 2,
            "distributed_servers": None,
        }

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        path = request.url.path
        pagination = {"page": 1, "perPage": 100, "total": 1, "totalPage": 1}
        route = {
            "id": 7,
            "name": "demo",
            "effective_name": "team/demo",
            "ready_targets": int(bool(self.instances)),
            "targets": 1,
            "created_at": self.model["created_at"],
            "updated_at": self.model["updated_at"],
        }
        if path == "/v1/chat/completions":
            assert request.headers["authorization"] == "Bearer scoped-test"
            if not self.key_ok:
                return httpx.Response(401)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]
                },
            )
        if request.method == "DELETE":
            assert path.startswith("/v2/model-instances/")
            if self.journal is not None:
                # The request cannot precede durable write intent.
                record = json.loads(self.journal.read_text())
                assert record["deletions"][path.rsplit("/", 1)[-1]] == "intent"
            identifier = int(path.rsplit("/", 1)[-1])
            if self.mode == "rejected":
                return httpx.Response(403)
            if self.mode != "stuck":
                self.instances = [i for i in self.instances if i["id"] != identifier]
                self.instances.append(self.instance(identifier + 100))
            if self.mode == "lost":
                self.mode = "success"
                raise httpx.ReadTimeout("response lost")
            return httpx.Response(204)
        if path == "/v2/models/10":
            if request.method == "PUT":
                self.model.update(json.loads(request.content))
            return httpx.Response(200, json=self.model)
        if path == "/openapi.json":
            return httpx.Response(200, json=schema_document())
        if path == "/v2/model-routes/7":
            return httpx.Response(200, json=route)
        if path == "/v2/model-routes":
            return httpx.Response(
                200, json={"items": [route], "pagination": pagination}
            )
        if path == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": self.targets,
                    "pagination": {**pagination, "total": len(self.targets)},
                },
            )
        if path == "/v2/model-instances":
            return httpx.Response(
                200,
                json={
                    "items": self.instances,
                    "pagination": {**pagination, "total": len(self.instances)},
                },
            )
        if path.endswith("/logs"):
            assert (
                request.url.params["previous"] == "false"
                and request.url.params["follow"] == "false"
            )
            if self.log_hook:
                self.log_hook()
            context = (
                262144
                if self.log_mode == "wrong"
                else self.model["meta"]["max_model_len"]
            )
            return httpx.Response(
                200,
                text="ordinary request log"
                if self.log_mode == "missing"
                else startup_logs(context),
            )
        raise AssertionError(f"Unexpected HTTP request {request.method} {path}")

    def prepare(self, tmp_path: Path):
        changes = {
            "backend_parameters": ["--max-model-len=131072", *RUNTIME_PARAMETERS[1:]],
            "meta": {**RUNTIME_METADATA, "max_model_len": 131072},
        }
        plan, _ = build_model_change_plan(
            self.client,
            selector=ModelSelector(model_id=10),
            changes=changes,
            server_url=str(self.http.base_url),
            organization_id=None,
        )
        applied, _ = apply_model_change_plan(self.client, plan=plan, confirmed=True)
        path = tmp_path / "rollout.json"
        prepare_rollout(self.client, plan=plan, applied_result=applied, path=str(path))
        self.journal = path
        return plan, applied, path


def execute(service: Service, path: Path, **kwargs):
    options = dict(
        confirmed=True,
        allow_downtime=True,
        inference_api_key="scoped-test",
        timeout_seconds=3,
        interval_seconds=0.005,
    )
    options.update(kwargs)
    return execute_rollout(service.client, path=str(path), **options)


def deletions(service: Service):
    return [r.url.path for r in service.calls if r.method == "DELETE"]
