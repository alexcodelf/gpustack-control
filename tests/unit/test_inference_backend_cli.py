"""Inference backend read-only CLI tests and shared backend test doubles."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from tests.unit.recovery_workflow_support import invoke

pytestmark = pytest.mark.slow

CUSTOM_ROW = {
    "id": 7,
    "owner_principal_id": 42,
    "backend_name": "xLLM-custom",
    "backend_source": "custom",
    "is_built_in": False,
    "enabled": True,
    "default_version": "preview-glm53-custom",
    "default_backend_param": [],
    "default_run_command": "{{model_path}} --host {{worker_ip}} --port {{port}}",
    "default_entrypoint": "",
    "health_check_path": "/v1/models",
    "description": "Reviewed engine registration",
    "default_env": {"OMP_NUM_THREADS": "1"},
    "parameter_format": None,
    "common_parameters": None,
    "version_configs": {
        "preview-glm53-custom": {
            "image_name": "registry.local/xllm:preview-glm53",
            "run_command": "{{model_path}} --host {{worker_ip}} --port {{port}}",
            "entrypoint": "xllm serve",
            "custom_framework": "cann",
            "env": {},
            "built_in_frameworks": None,
        }
    },
}


class BackendService:
    """Read-only /v2/inference-backends double; any write request fails the test."""

    def __init__(self, rows=None):
        self.rows = [json.loads(json.dumps(row)) for row in (rows or [CUSTOM_ROW])]
        self.calls: list[tuple[str, str, dict]] = []
        self.http = httpx.Client(
            base_url="https://gpu.example",
            headers={"Authorization": "Bearer management-test"},
            transport=httpx.MockTransport(self.handler),
        )
        self.client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: self.http)
        )

    def row(self, backend_id: int):
        for item in self.rows:
            if item["id"] == backend_id:
                return item
        return None

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        payload = json.loads(request.content) if request.content else {}
        self.calls.append((request.method, path, payload))
        if request.method == "GET" and path == "/v2/inference-backends":
            return httpx.Response(
                200,
                json={
                    "items": json.loads(json.dumps(self.rows)),
                    "pagination": {"page": 1, "totalPage": 1},
                },
            )
        if request.method == "GET" and path.startswith("/v2/inference-backends/"):
            current = self.row(int(path.rsplit("/", 1)[-1]))
            if current is None:
                return httpx.Response(404, text="private")
            return httpx.Response(200, json=json.loads(json.dumps(current)))
        raise AssertionError(f"unexpected request {request.method} {path}")


def test_list_and_get_do_not_write_and_drop_server_owned_extras():
    service = BackendService(
        rows=[{**CUSTOM_ROW, "icon": "data:image/png;base64,AAAA", "internal": "x"}]
    )
    code, result, _ = invoke(service.client, ["backends", "list"])
    assert code == 0, result
    assert result["data"]["count"] == 1
    item = result["data"]["items"][0]
    assert item["backend_name"] == "xLLM-custom"
    assert item["version_configs"]["preview-glm53-custom"]["custom_framework"] == "cann"

    code, result, _ = invoke(service.client, ["backends", "get", "7"])
    assert code == 0, result
    assert result["data"]["resource"]["default_version"] == "preview-glm53-custom"
    assert all(method == "GET" for method, _, _ in service.calls)


def test_backends_are_outside_deployment_planning_and_parameter_review():
    from gpustack_ctl.models.configuration_policy import backend_parameters_issue
    from gpustack_ctl.resources.backends import runtime_verification_scope

    assert runtime_verification_scope("xLLM-custom") is None
    assert backend_parameters_issue(["--any-flag"], "xLLM-custom") is None
    assert backend_parameters_issue(["--max-model-len=32768"], "xLLM-custom") is None
