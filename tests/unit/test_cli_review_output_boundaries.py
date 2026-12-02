"""Check complete command output and recovery context across presentation paths."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys

import pytest

from gpustack_ctl.cli import build_parser
from tests.unit.cli_runtime_support import http_cli
from tests.unit.deployment_cli_support import AssessedDeploymentService
from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_cli_help import run_cli
from tests.unit.test_ordinary_delete_evidence_cli import DeletionService

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "output", [["--output", "json"], ["--output=json"], ["-o", "json"], ["-ojson"]]
)
def test_parsed_json_output_cannot_be_silently_replaced_by_pretty(output):
    result = run_cli("config", "get", "--pretty", *output)
    assert result.returncode == 2
    payload = json.loads(result.stdout)
    assert payload["errors"][0]["code"] == "argument_error"
    assert payload["meta"]["output"] == "json"


def test_native_pretty_key_creation_delivers_secret_only_on_creation(tmp_path):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, environment):
        completed = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "gpustack_ctl",
                "api-keys",
                "create",
                "--name",
                "review-key",
                "--scope",
                "inference",
                "--allowed-model-name",
                "demo",
                "--yes",
                "--pretty",
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert completed.stdout.count("private-created-inference-key") == 1
        assert "401" in completed.stdout
        assert "private-created-inference-key" not in completed.stderr
        metadata = cli("api-keys", "get", "--id", "401")["data"]["resource"]
        assert "value" not in metadata
        assert sum(r.method == "POST" for r in service.wire_calls) == 1
        assert "management-test" not in completed.stdout + completed.stderr


@pytest.mark.parametrize("command", ["api-keys"])
def test_key_delete_failure_keeps_the_selected_profile_and_organization(command):
    service = DeletionService(command, "pending")
    code, result, _ = invoke(
        service.client,
        [
            "--profile",
            "review profile; literal",
            "--organization-id",
            "42",
            command,
            "delete",
            "--id",
            "501",
            "--yes",
        ],
    )
    assert code == 4, result
    data = result["data"]
    assert data["request_outcome"] == "succeeded"
    assert data["verification"]["resource"] == "visible"
    parsed = build_parser().parse_args(shlex.split(data["recovery_command"])[1:])
    assert parsed.profile == "review profile; literal"
    assert parsed.organization_id == 42
    assert parsed.command == "api-keys" and parsed.subcommand == "get"
    assert sum(r.method == "DELETE" for r in service.calls) == 1


@pytest.mark.parametrize("fault", ["create_lost", "ready_timeout"])
def test_jsonl_error_and_saved_apply_receipt_keep_the_same_recovery_context(
    tmp_path, fault
):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, environment):
        cli(
            "configure",
            "--profile",
            "review",
            "--url",
            environment["GPUSTACK_URL"],
            "--api-key",
            "management-test",
        )
        selection = ["--profile", "review", "--organization-id", "42"]
        cli(
            *selection,
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--cluster-id",
            "1",
            "--backend",
            "vllm",
            "--save-to",
            tmp_path / "plan.json",
        )
        service.fault = fault
        completed = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "gpustack_ctl",
                *selection,
                "deploy",
                "apply",
                "--plan-file",
                str(tmp_path / "plan.json"),
                "--confirm",
                "--wait",
                "--wait-timeout",
                "0.1",
                "--wait-interval",
                "0.01",
                "--progress",
                "jsonl",
                "--result-file",
                str(tmp_path / "receipt.json"),
                "--output",
                "json",
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == (4 if fault == "create_lost" else 6)
        result = json.loads(completed.stdout)
        saved = json.loads((tmp_path / "receipt.json").read_text())
        events = [json.loads(line) for line in completed.stderr.splitlines()]
        failures = [event for event in events if event["type"] == "error"]
        assert len(failures) == 1
        details = result["errors"][0]["details"]
        for field in (
            "suggested_commands",
            "recovery_commands",
            "recovery_command",
            "next_actions",
        ):
            assert failures[0]["data"]["details"].get(field) == details.get(field)
            assert saved["errors"][0]["details"].get(field) == details.get(field)
        words = shlex.split(details["recovery_command"])
        parsed = build_parser().parse_args(words[words.index("gpustackctl") + 1 :])
        assert parsed.profile == "review" and parsed.organization_id == 42
        assert saved["data"] == result["data"]
        assert len(service.models) == 1
        assert (
            sum(
                r.method == "POST" and r.url.path == "/v2/models"
                for r in service.wire_calls
            )
            == 1
        )
        assert "management-test" not in completed.stdout + completed.stderr
