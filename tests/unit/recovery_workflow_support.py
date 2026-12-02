"""Schema-aware recovery service and in-process CLI invocation helpers."""

from __future__ import annotations

import json
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings
from gpustack_ctl.models.configuration_snapshot import create_snapshot


def service(model, document):
    state = {
        "schema": document,
        "instances": [
            {
                "id": 20,
                "model_id": 10,
                "state": "running",
                "worker_id": 1,
                "created_at": "2026-09-19T14:00:00Z",
                "restart_count": 0,
                "last_restart_time": None,
                "pid": 20,
            }
        ],
    }
    calls = []
    route = {
        "id": 7,
        "name": "demo",
        "effective_name": "team/demo",
        "targets": 1,
        "ready_targets": 1,
    }

    def handler(request):
        calls.append(request)
        path = request.url.path
        if path == "/v2/model-instances":
            return httpx.Response(
                200,
                json={
                    "items": state["instances"],
                    "pagination": {"totalPage": 1, "total": len(state["instances"])},
                },
            )
        if request.method == "DELETE" and path.startswith("/v2/model-instances/"):
            old_id = int(path.rsplit("/", 1)[-1])
            state["instances"] = [
                {**i, "id": old_id + 100, "pid": old_id + 100}
                if i["id"] == old_id
                else i
                for i in state["instances"]
            ]
            return httpx.Response(204)
        if path.endswith("/logs"):
            from tests.unit.configuration_support import startup_logs

            return httpx.Response(
                200,
                text=startup_logs(
                    (model.get("meta") or {}).get("max_model_len", 262144)
                ),
            )
        if path == "/openapi.json":
            return (
                httpx.Response(403)
                if state["schema"] is None
                else httpx.Response(200, json=state["schema"])
            )
        if path == "/v2/models/10":
            if request.method == "PUT":
                model.update(json.loads(request.content))
            return httpx.Response(200, json=model)
        if path == "/v2/model-routes/7":
            return httpx.Response(200, json=route)
        if path == "/v2/model-routes/9":
            return httpx.Response(
                200,
                json={
                    "id": 9,
                    "name": "other",
                    "effective_name": "other",
                    "owner_principal_id": 4,
                    "created_at": "2026-09-01T00:00:00Z",
                    "access_policy": None,
                },
            )
        if path == "/v2/model-routes":
            return httpx.Response(
                200, json={"items": [route], "pagination": {"totalPage": 1, "total": 1}}
            )
        if path == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": [
                        *state.get("extra_targets", []),
                        {
                            "id": 8,
                            "route_id": 7,
                            "model_id": 10,
                            "weight": 100,
                            "fallback_status_codes": None,
                            "state": "active",
                        },
                    ],
                    "pagination": {
                        "totalPage": 1,
                        "total": 1 + len(state.get("extra_targets", [])),
                    },
                },
            )
        if path == "/v1/chat/completions":
            assert request.method == "POST"
            assert request.headers["authorization"] == "Bearer scoped-test"
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]
                },
            )
        raise AssertionError(f"unexpected test request {request.method} {path}")

    http = httpx.Client(
        base_url="https://gpu.example", transport=httpx.MockTransport(handler)
    )
    client = SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        inference_client_factory=lambda: httpx.AsyncClient(
            base_url="https://gpu.example", transport=httpx.MockTransport(handler)
        ),
    )
    return client, state, calls


def invoke(client, args, *, key="", pretty=False):
    if args[:2] == ["models", "restore-verify"] and hasattr(client, "rollout_file"):
        args = [*args, "--rollout-file", client.rollout_file]
    stdout, stderr = StringIO(), StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("https://gpu.example", "management"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=client),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
        patch("sys.stdin", StringIO(key)),
    ):
        code = main([*args, *(["--pretty"] if pretty else ["--output", "json"])])
    return (
        code,
        stdout.getvalue() if pretty else json.loads(stdout.getvalue()),
        stderr.getvalue(),
    )


def snapshot_for(client, tmp_path):
    path = tmp_path / "snapshot.json"
    create_snapshot(
        client,
        route_name="demo",
        model_id=10,
        server_url="https://gpu.example",
        organization_id=None,
        path=str(path),
    )
    return path
