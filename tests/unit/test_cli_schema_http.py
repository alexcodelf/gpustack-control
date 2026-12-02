"""Real CLI subprocess acceptance against an isolated older-schema HTTP server."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests.unit.configuration_support import (
    RUNTIME_METADATA,
    RUNTIME_PARAMETERS,
    legacy_model,
    schema_document,
)

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("runtime_fields", [False, True])
def test_cli_configuration_roundtrip_requires_runtime_evidence(
    tmp_path, runtime_fields
):
    model = legacy_model()
    if runtime_fields:
        model.update(
            backend="vLLM",
            backend_parameters=copy.deepcopy(RUNTIME_PARAMETERS),
            meta=copy.deepcopy(RUNTIME_METADATA),
        )
    model.update(
        ready_replicas=1,
        created_at="2026-09-01T00:00:00Z",
        updated_at="2026-09-01T00:00:00Z",
    )
    route = {
        "id": 7,
        "name": "demo",
        "effective_name": "team/demo",
        "ready_targets": 1,
        "targets": 1,
    }
    targets = [
        {
            "id": 8,
            "route_id": 7,
            "model_id": 10,
            "weight": 100,
            "fallback_status_codes": None,
            "state": "active",
        }
    ]
    route.update(created_at=model["created_at"], updated_at=model["updated_at"])
    targets[0].update(
        created_at=model["created_at"],
        updated_at=model["updated_at"],
        name="demo-target",
        route_name="demo",
    )
    pagination = {"page": 1, "perPage": 100, "total": 1, "totalPage": 1}
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, value):
            data = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            calls.append(("GET", path))
            values = {
                "/openapi.json": schema_document(),
                "/v2/models/10": model,
                "/v2/model-routes/7": route,
                "/v2/model-routes": {"items": [route], "pagination": pagination},
                "/v2/model-route-targets": {"items": targets, "pagination": pagination},
                "/v2/model-instances": {
                    "items": [],
                    "pagination": {"totalPage": 0, "total": 0},
                },
            }
            self.reply(200 if path in values else 404, values.get(path, {}))

        def do_PUT(self):
            calls.append(("PUT", urlsplit(self.path).path))
            assert self.headers.get("Authorization") == "Bearer management-test"
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert not {"gpu_type_selector", "scaling_schedule"} & set(data)
            model.update(data)
            self.reply(200, model)

        def do_POST(self):
            calls.append(("POST", urlsplit(self.path).path))
            assert self.headers.get("Authorization") == "Bearer scoped-test"
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert data["model"] == "team/demo"
            self.reply(
                200,
                {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]},
            )

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    env = {
        **os.environ,
        "GPUSTACK_URL": f"http://127.0.0.1:{server.server_port}",
        "GPUSTACK_API_KEY": "management-test",
        "GPUSTACK_INFERENCE_API_KEY": "scoped-test",
        "NO_PROXY": "127.0.0.1",
        "XDG_CONFIG_HOME": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.pop("GPUSTACK_ORGANIZATION_ID", None)
    root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = str(root / "src")

    def cli(*args, expected=0):
        process = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "gpustack_ctl",
                *args,
                "--output",
                "json",
                "--debug",
            ],
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
        )
        assert process.returncode == expected, process.stdout + process.stderr
        payload = json.loads(process.stdout)
        assert payload["ok"] == (expected == 0)
        return payload

    try:
        snapshot = tmp_path / "snapshot.json"
        saved = cli(
            "models",
            "snapshot",
            "create",
            "--route",
            "demo",
            "--save-to",
            str(snapshot),
        )
        assert saved["data"]["snapshot"]["restoration_complete"]
        if runtime_fields:
            changed = {
                "backend_parameters": [
                    "--max-model-len=131072",
                    *RUNTIME_PARAMETERS[1:],
                ],
                "meta": {**RUNTIME_METADATA, "max_model_len": 131072},
            }
            candidate = cli(
                "deploy",
                "plan",
                "--model-id",
                "10",
                "--route-id",
                "7",
                "--change-json",
                json.dumps(changed),
            )
            candidate_path = tmp_path / "candidate.json"
            candidate_path.write_text(json.dumps(candidate))
            candidate_path.chmod(0o600)
            candidate_result = cli(
                "deploy", "apply", "--plan-file", str(candidate_path), "--confirm"
            )
            assert candidate_result["data"]["write_performed"]
            assert model["backend_parameters"] == changed["backend_parameters"]
            assert model["meta"] == changed["meta"]
        else:
            model["replicas"] = 2
        plan = cli("models", "restore-plan", "--snapshot-file", str(snapshot))
        pp, rp = tmp_path / "plan.json", tmp_path / "receipt.json"
        pp.write_text(json.dumps(plan))
        pp.chmod(0o600)
        receipt = cli("deploy", "apply", "--plan-file", str(pp), "--confirm")
        rp.write_text(json.dumps(receipt))
        rp.chmod(0o600)
        result = cli(
            "models",
            "restore-verify",
            "--plan-file",
            str(pp),
            "--apply-result-file",
            str(rp),
            "--wait-timeout",
            "3",
            expected=6,
        )
        assert (
            result["errors"][0]["details"]["reason"]
            == "runtime_rollout_evidence_required"
        )
        assert model["replicas"] == 1
        assert sum(method == "PUT" for method, _ in calls) == (
            2 if runtime_fields else 1
        )
        if runtime_fields:
            assert model["backend_parameters"] == RUNTIME_PARAMETERS
            assert model["meta"] == RUNTIME_METADATA
        assert sum(method == "POST" for method, _ in calls) == 0
        assert "scoped-test" not in json.dumps(result)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
