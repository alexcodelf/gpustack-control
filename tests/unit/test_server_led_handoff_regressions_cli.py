"""Approved deployment inputs and completed effects survive the S2 handoff."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

from gpustack_ctl.deploy.planner.contracts import compute_plan_hash
from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.deployment_cli_support import AssessedDeploymentService, plan

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("input_kind", ["flag", "spec"])
def test_explicit_empty_name_is_rejected_instead_of_silently_generated(
    tmp_path, input_kind
):
    if input_kind == "flag":
        arguments = [
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--backend",
            "vllm",
            "--name",
            "",
        ]
    else:
        spec = {
            "source": "local_path",
            "local_path": "/models/demo",
            "backend": "vLLM",
            "name": "",
        }
        arguments = ["--spec-file", save(tmp_path / "spec.json", spec)]
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        failure = cli("deploy", "plan", *arguments, "--cluster-id", 1, expected=2)
        assert failure["errors"][0]["code"] == "validation_error"
        assert service.wire_calls == []


class SlowRecheckService(AssessedDeploymentService):
    expiry = None

    def handler(self, request):
        if (
            request.method == "POST"
            and request.url.path == "/v2/model-evaluations"
            and self.expiry is not None
        ):
            time.sleep(max(0, (self.expiry - datetime.now(UTC)).total_seconds()) + 0.1)
        return super().handler(request)


def test_plan_expiring_during_server_recheck_never_creates_a_model(tmp_path):
    with http_cli(tmp_path, SlowRecheckService()) as (service, cli, _):
        document = plan(cli, tmp_path)
        service.expiry = datetime.now(UTC) + timedelta(seconds=8)
        document["expires_at"] = service.expiry.isoformat()
        document["plan_hash"] = compute_plan_hash(document)
        document["plan_id"] = f"plan-{document['plan_hash'][:12]}"
        path = save(tmp_path / "short-plan.json", document)
        output = tmp_path / "expired-result.json"
        failure = cli(
            "deploy",
            "apply",
            "--plan-file",
            path,
            "--confirm",
            "--result-file",
            output,
            expected=5,
        )
        assert len(service.evaluations) == 2
        assert not service.models
        assert failure["errors"][0]["code"] == "plan_expired"
        assert failure["data"]["evaluation_requests"] == 1
        assert failure["data"]["server_evaluation"]["status"] == "compatible"
        assert json.loads(output.read_text())["data"] == failure["data"]


class InterruptedObservationService(AssessedDeploymentService):
    def __init__(self):
        super().__init__()
        self.lookup_started = threading.Event()
        self.release_lookup = threading.Event()

    def handler(self, request):
        if (
            self.models
            and request.method == "GET"
            and request.url.path in {"/v2/model-routes", "/v2/model-route-targets"}
        ):
            self.lookup_started.set()
            self.release_lookup.wait(timeout=15)
        return super().handler(request)


def test_interrupt_after_creation_without_wait_keeps_identity_and_evaluation(tmp_path):
    with http_cli(tmp_path, InterruptedObservationService()) as (
        service,
        cli,
        environment,
    ):
        plan(cli, tmp_path)
        output = tmp_path / "interrupted-result.json"
        command = [
            sys.executable,
            "-B",
            "-m",
            "gpustack_ctl",
            "deploy",
            "apply",
            "--plan-file",
            str(tmp_path / "plan.json"),
            "--confirm",
            "--result-file",
            str(output),
            "--output",
            "json",
        ]
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert service.lookup_started.wait(timeout=10), (
                "CLI did not reach post-create observation"
            )
            process.send_signal(signal.SIGINT)
            stdout, stderr = process.communicate(timeout=10)
        finally:
            service.release_lookup.set()
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)
        payload = json.loads(stdout)
        assert process.returncode == 6, stdout + stderr
        assert payload["ok"] is False
        details = payload["errors"][0]["details"]
        assert details["request_outcome"] == "succeeded"
        assert details["model_id"] == 101
        assert details["phase"] == "route_observation"
        assert payload["data"]["server_evaluation"]["status"] == "compatible"
        assert payload["data"]["verification"]["configuration"] == "matched"
        assert payload["data"]["verification"]["runtime"] == "not_checked"
        assert payload["data"]["evaluation_requests"] == 1
        assert json.loads(output.read_text())["data"] == payload["data"]
        assert (
            len(
                [
                    r
                    for r in service.wire_calls
                    if r.method == "POST" and r.url.path == "/v2/models"
                ]
            )
            == 1
        )
        assert not [r for r in service.wire_calls if r.method in {"PUT", "DELETE"}]
        assert 101 in service.models
