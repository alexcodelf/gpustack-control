"""Every plan transport rejects ambiguous JSON before any Server request."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from gpustack_ctl.core.errors import ValidationError
from gpustack_ctl.runtime.operation_records import load_plan_and_receipt
from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.deployment_cli_support import AssessedDeploymentService, plan

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def planned_input(tmp_path_factory):
    directory = tmp_path_factory.mktemp("plan-json-boundary")
    with http_cli(directory, AssessedDeploymentService()) as (
        service,
        cli,
        environment,
    ):
        value = plan(cli, directory)
        yield service, environment, value


def invoke(environment, source, text, tmp_path):
    stdin = None
    if source == "file":
        path = tmp_path / "input.json"
        path.write_text(text)
        path.chmod(0o600)
        args = ["--plan-file", str(path)]
    elif source == "stdin":
        args, stdin = ["--plan-file", "-"], text
    else:
        args = ["--plan-json", text]
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "gpustack_ctl",
            "deploy",
            "apply",
            *args,
            "--confirm",
            "--output",
            "json",
        ],
        env=environment,
        input=stdin,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert "management-test" not in result.stdout + result.stderr
    return result.returncode, json.loads(result.stdout)


@pytest.mark.parametrize("source", ["file", "stdin", "inline"])
@pytest.mark.parametrize(
    "fault",
    ["duplicate_ok", "duplicate_nested", "NaN", "Infinity", "-Infinity", "1e999"],
)
def test_ambiguous_plan_stops_before_any_request(
    planned_input, tmp_path, source, fault
):
    service, environment, value = planned_input
    raw = json.dumps(value)
    if fault == "duplicate_ok":
        text = '{"ok":false,"ok":true,"data":' + raw + "}"
    elif fault == "duplicate_nested":
        assert '"replicas": 1' in raw
        text = raw.replace('"replicas": 1', '"replicas": 9, "replicas": 1', 1)
    else:
        # Extra envelope fields must not hide a non-finite number from validation.
        text = '{"ok":true,"extra":' + fault + ',"data":' + raw + "}"
    before = len(service.wire_calls)
    code, result = invoke(environment, source, text, tmp_path)
    assert code == 5, result
    assert result["errors"][0]["code"] == "plan_invalid"
    assert result["data"] == {}
    assert len(service.wire_calls) == before


@pytest.mark.parametrize("source", ["file", "stdin", "inline"])
@pytest.mark.parametrize("envelope", [False, True])
def test_valid_plan_transport_keeps_single_create(tmp_path, source, envelope):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, environment):
        value = plan(cli, tmp_path)
        raw = json.dumps({"ok": True, "data": value} if envelope else value)
        before = len(service.wire_calls)
        code, result = invoke(environment, source, raw, tmp_path)
        assert code == 0, result
        assert result["data"]["verification"]["configuration"] == "matched"
        calls = service.wire_calls[before:]
        assert (
            sum(r.method == "POST" and r.url.path == "/v2/models" for r in calls) == 1
        )
        assert (
            sum(
                r.method == "POST" and r.url.path == "/v2/model-evaluations"
                for r in calls
            )
            == 1
        )
        assert not any(r.method in {"PUT", "DELETE"} for r in calls)


@pytest.mark.parametrize("record", ["plan", "receipt"])
def test_verification_handoff_uses_the_same_strict_grammar(tmp_path, record):
    plan_file = save(tmp_path / "plan.json", {"plan_version": 1})
    receipt_file = save(tmp_path / "receipt.json", {"ok": True, "data": {}})
    path = tmp_path / ("plan.json" if record == "plan" else "receipt.json")
    raw = path.read_text()
    path.write_text(
        '{"ok":false,"ok":true,' + raw.lstrip()[1:]
        if record == "plan"
        else '{"ok":false,"ok":true,"data":{}}'
    )
    with pytest.raises(ValidationError):
        load_plan_and_receipt(str(plan_file), str(receipt_file))


@pytest.mark.parametrize(
    "fault", ["fifo", "symlink", "invalid_encoding", "oversized", "too_deep"]
)
def test_plan_file_boundary_finishes_without_server_contact(
    planned_input, tmp_path, fault
):
    service, environment, value = planned_input
    path = tmp_path / "input.json"
    if fault == "fifo":
        os.mkfifo(path, 0o600)
    elif fault == "symlink":
        target = save(tmp_path / "target.json", value)
        path.symlink_to(target)
    elif fault == "invalid_encoding":
        path.write_bytes(b"\xff")
    elif fault == "oversized":
        path.write_text(" " * 8_000_001 + json.dumps(value))
    else:
        path.write_text("[" * 2000 + "0" + "]" * 2000)
    before = len(service.wire_calls)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "gpustack_ctl",
            "deploy",
            "apply",
            "--plan-file",
            str(path),
            "--confirm",
            "--output",
            "json",
        ],
        env=environment,
        text=True,
        capture_output=True,
        timeout=8,
    )
    assert result.returncode in {2, 5}, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert len(service.wire_calls) == before
