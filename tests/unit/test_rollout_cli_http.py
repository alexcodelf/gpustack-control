"""Real CLI subprocess: candidate write/replacement/proof and restoration."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from tests.unit.configuration_support import RUNTIME_METADATA, RUNTIME_PARAMETERS
from tests.unit.rollout_support import Service

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("incident", [False, True])
def test_cli_full_runtime_roundtrip_never_uses_old_ready_as_proof(tmp_path, incident):
    service = Service()

    class Handler(BaseHTTPRequestHandler):
        def handle_request(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            request = httpx.Request(
                self.command,
                f"http://127.0.0.1:{self.server.server_port}{self.path}",
                headers=dict(self.headers),
                content=body,
            )
            # A real server rejects the SDK's duplicated version prefix; the
            # existing read adapter then retries its documented legacy path.
            if request.url.path.startswith("/v2/v2/"):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            result = service.handler(request)
            self.send_response(result.status_code)
            self.send_header("Content-Length", str(len(result.content)))
            self.end_headers()
            self.wfile.write(result.content)

        do_GET = handle_request
        do_PUT = handle_request
        do_POST = handle_request
        do_DELETE = handle_request

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "GPUSTACK_URL": f"http://127.0.0.1:{server.server_port}",
        "GPUSTACK_API_KEY": "management-test",
        "GPUSTACK_INFERENCE_API_KEY": "scoped-test",
        "NO_PROXY": "127.0.0.1",
        "PYTHONPATH": str(root / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "XDG_CONFIG_HOME": str(tmp_path),
    }
    env.pop("GPUSTACK_ORGANIZATION_ID", None)

    def cli(*args, expected=0, environment=None):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "gpustack_ctl",
                *map(str, args),
                "--output",
                "json",
            ],
            env=environment or env,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == expected, result.stdout + result.stderr
        value = json.loads(result.stdout)
        assert value["ok"] == (expected == 0)
        assert (
            "management-test" not in result.stdout
            and "scoped-test" not in result.stdout
        )
        return value

    def save(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        path.chmod(0o600)
        return path

    try:
        baseline = tmp_path / "snapshot.json"
        cli("models", "snapshot", "create", "--route", "demo", "--save-to", baseline)
        changes = {
            "backend_parameters": ["--max-model-len=131072", *RUNTIME_PARAMETERS[1:]],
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
            json.dumps(changes),
        )
        plan_path = save("candidate.json", candidate)
        receipt_path = save(
            "candidate-apply.json",
            cli("deploy", "apply", "--plan-file", plan_path, "--confirm"),
        )
        assert service.instances[0]["id"] == 20  # old service remains ready after PUT
        rollout = tmp_path / "candidate-rollout.json"
        cli(
            "models",
            "rollout",
            "plan",
            "--plan-file",
            plan_path,
            "--apply-result-file",
            receipt_path,
            "--save-to",
            rollout,
        )
        service.journal = rollout
        cli(
            "models",
            "runtime",
            "verify",
            "--plan-file",
            plan_path,
            "--apply-result-file",
            receipt_path,
            "--rollout-file",
            rollout,
            expected=6,
        )
        cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            rollout,
            "--confirm",
            expected=6,
        )
        no_key = {**env, "GPUSTACK_INFERENCE_API_KEY": ""}
        cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            rollout,
            "--confirm",
            "--allow-downtime",
            expected=2,
            environment=no_key,
        )
        assert not any(r.method == "DELETE" for r in service.calls)
        cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            rollout,
            "--confirm",
            "--allow-downtime",
            "--wait-timeout",
            "10",
        )
        assert service.instances[0]["id"] == 120
        proof = cli(
            "models",
            "runtime",
            "verify",
            "--plan-file",
            plan_path,
            "--apply-result-file",
            receipt_path,
            "--rollout-file",
            rollout,
        )
        assert proof["data"]["runtime_success"]
        assert all(
            c["status"] == "matched"
            for c in proof["data"]["runtime_configuration"]["instances"][0]["checks"]
        )
        if incident:
            # The running candidate has now failed persistently. Repair must not
            # need a successful request from it, including in a real subprocess.
            service.instances[0]["state"] = "error"
            service.key_ok = False
        restored_plan = save(
            "restore.json", cli("models", "restore-plan", "--snapshot-file", baseline)
        )
        restored_receipt = save(
            "restore-apply.json",
            cli("deploy", "apply", "--plan-file", restored_plan, "--confirm"),
        )
        restored_rollout = tmp_path / "restore-rollout.json"
        cli(
            "models",
            "rollout",
            "plan",
            "--plan-file",
            restored_plan,
            "--apply-result-file",
            restored_receipt,
            "--save-to",
            restored_rollout,
            *(
                ["--purpose", "recovery", "--snapshot-file", str(baseline)]
                if incident
                else []
            ),
        )
        post_count_before_repair = sum(r.method == "POST" for r in service.calls)
        service.journal = restored_rollout
        cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            restored_rollout,
            "--confirm",
            "--allow-downtime",
            "--wait-timeout",
            "10",
            environment=no_key if incident else env,
        )
        if incident:
            assert (
                sum(r.method == "POST" for r in service.calls)
                == post_count_before_repair
            )
            service.key_ok = True
        proof = cli(
            "models",
            "restore-verify",
            "--plan-file",
            restored_plan,
            "--apply-result-file",
            restored_receipt,
            "--rollout-file",
            restored_rollout,
        )
        assert proof["data"]["restore_success"]
        assert service.model["backend_parameters"] == RUNTIME_PARAMETERS
        assert service.model["meta"] == RUNTIME_METADATA
        assert [r.url.path for r in service.calls if r.method == "DELETE"] == [
            "/v2/model-instances/20",
            "/v2/model-instances/120",
        ]
        noop_plan = save(
            "noop.json", cli("models", "restore-plan", "--snapshot-file", baseline)
        )
        noop_receipt = save(
            "noop-apply.json",
            cli("deploy", "apply", "--plan-file", noop_plan, "--confirm"),
        )
        noop_proof = cli(
            "models",
            "restore-verify",
            "--plan-file",
            noop_plan,
            "--apply-result-file",
            noop_receipt,
        )
        assert noop_proof["data"]["restore_success"]
        assert noop_proof["data"]["instance_replacement"] == "not_required"
        assert len([r for r in service.calls if r.method == "DELETE"]) == 2
        assert service.instances[0]["id"] == 220
        cli(
            "models",
            "rollout",
            "status",
            "--rollout-file",
            restored_rollout,
            environment=no_key,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
