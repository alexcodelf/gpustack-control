"""Operation evidence survives storage faults without repeating remote effects."""

from __future__ import annotations

import json
import os
from collections import Counter
from io import StringIO
from unittest.mock import patch

import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.errors import CLIError, ValidationError
from gpustack_ctl.core.exit_codes import ExitCode
from gpustack_ctl.output import render_success
from gpustack_ctl.runtime.operation_records import (
    private_result_file,
    reserve_result_file,
    write_operation_result,
)
from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.deployment_cli_support import AssessedDeploymentService
from tests.unit.result_file_support import result_file_fault
from tests.unit.test_cli_contracts import TTYStringIO, _launch_resolution

pytestmark = pytest.mark.slow


def _invoke(environment, arguments, *, interactive=False):
    stdout, stderr = StringIO(), StringIO()
    with (
        patch.dict(os.environ, environment, clear=True),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
        patch(
            "sys.stdin",
            TTYStringIO("1\n1\n") if interactive else StringIO("scoped-test"),
        ),
        patch(
            "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
            return_value=(_launch_resolution(), []),
        ),
    ):
        code = main([*map(str, arguments), "--output", "json"])
    text = stdout.getvalue()
    return code, json.loads(text), text + stderr.getvalue()


@pytest.mark.parametrize("phase", [None, "write", "flush", "fsync", "close"])
@pytest.mark.parametrize(
    "entry",
    ["deploy apply", "deploy", "models restore-verify", "models runtime verify"],
)
def test_command_storage_fault_preserves_completed_operation(tmp_path, entry, phase):
    service = (
        AssessedDeploymentService() if entry.startswith("deploy") else RuntimeService()
    )
    with http_cli(tmp_path, service) as (_, _, environment):
        plan, snapshot, receipt = (
            tmp_path / name for name in ("plan.json", "snapshot.json", "apply.json")
        )

        def prepare(*arguments):
            code, payload, _ = _invoke(environment, arguments)
            assert code == 0, payload

        if entry == "deploy apply":
            prepare(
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
                plan,
            )
            arguments = ["deploy", "apply", "--plan-file", plan, "--confirm"]
        elif entry == "deploy":
            arguments = [
                "deploy",
                "--model",
                "qwen3",
                "--sources",
                "huggingface",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ]
        else:
            prepare(
                "models", "snapshot", "create", "--route", "demo", "--save-to", snapshot
            )
            prepare(
                "models", "restore-plan", "--snapshot-file", snapshot, "--save-to", plan
            )
            prepare(
                "deploy",
                "apply",
                "--plan-file",
                plan,
                "--confirm",
                "--result-file",
                receipt,
            )
            arguments = [
                *entry.split(),
                "--plan-file",
                plan,
                "--apply-result-file",
                receipt,
                "--api-key-stdin",
            ]
        path = tmp_path / "result.json"
        service.wire_calls.clear()
        with result_file_fault(phase) as streams:
            code, payload, output = _invoke(
                environment,
                [*arguments, "--result-file", path],
                interactive=entry == "deploy",
            )
        assert code == (0 if phase is None else 1), payload
        if phase:
            error = payload["errors"][0]
            assert error["code"] == "result_file_write_failed"
            assert error["details"]["reason"] == (
                "result_file_close_failed"
                if phase == "close"
                else "result_file_write_failed"
            )
            assert error["details"]["report_available"] is True
        data = payload["data"]
        if entry.startswith("deploy"):
            assert data["request_outcome"] == "succeeded"
            assert data["route"]["route_id"] in service.routes
            expected = {
                "POST /v2/models": 1,
                "POST /v2/model-evaluations": 2 if entry == "deploy" else 1,
            }
        else:
            assert data["restore_success"] is True
            assert data["remote_write"] is False
            assert data["inference_request_count"] == 1
            expected = {"POST /v1/chat/completions": 1}
        assert (
            Counter(
                f"{call.method} {call.url.path}"
                for call in service.wire_calls
                if call.method in {"POST", "PUT", "PATCH", "DELETE"}
            )
            == expected
        )
        if phase in {None, "close"}:
            saved = json.loads(path.read_text())
            assert saved["ok"] is True
            assert saved["data"] == data
            assert saved["warnings"] == payload["warnings"]
        assert path.stat().st_mode & 0o777 == 0o600
        assert len(streams) == 1 and streams[0].closed
        assert streams[0].close_count == 1
        for secret in ("management-test", "scoped-test", "synthetic-storage-secret"):
            assert secret not in output + path.read_text()


@pytest.mark.parametrize("phases", [("close",), ("write", "close"), ("fsync", "close")])
@pytest.mark.parametrize("outcome", ["succeeded", "unknown"])
def test_original_error_and_write_outcome_survive_storage_fault(
    tmp_path, phases, outcome
):
    original = CLIError(
        code="write_outcome_unknown" if outcome == "unknown" else "wait_timeout",
        message="Keep the original operation failure.",
        exit_code=ExitCode.USER_ACTION_REQUIRED,
        details={"phase": "after_request"},
        data={"request_outcome": outcome, "request_count": 1},
        warnings=[{"code": "keep_evidence", "message": "Do not retry blindly."}],
    )
    path = tmp_path / "error.json"
    with result_file_fault(*phases) as streams, pytest.raises(CLIError) as caught:
        with private_result_file(str(path)):
            raise original
    assert caught.value is original
    assert original.exit_code == ExitCode.USER_ACTION_REQUIRED
    assert original.data == {"request_outcome": outcome, "request_count": 1}
    assert original.warnings[0]["code"] == "keep_evidence"
    assert original.details["phase"] == "after_request"
    assert original.details["result_file_error"]["reason"] == (
        "result_file_close_failed"
        if phases == ("close",)
        else "result_file_write_failed"
    )
    assert streams[0].closed and streams[0].close_count == 1
    if phases == ("close",):
        saved = json.loads(path.read_text())
        assert saved["ok"] is False
        assert saved["errors"][0]["code"] == original.code
        assert saved["data"] == original.data


def test_no_result_path_does_not_open_a_file():
    payload = render_success(
        summary="Completed.", data={"request_outcome": "succeeded"}
    )
    with result_file_fault("close") as streams:
        with private_result_file(None) as destination:
            write_operation_result(destination, payload)
    assert streams == []


@pytest.mark.parametrize("phase", ["write", "flush", "fsync", "close"])
def test_storage_fault_preserves_unknown_creation_without_replay(tmp_path, phase):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, _, environment):
        plan = tmp_path / "plan.json"
        code, payload, _ = _invoke(
            environment,
            [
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
                plan,
            ],
        )
        assert code == 0, payload
        service.lose_creation = True
        service.wire_calls.clear()
        path = tmp_path / "unknown.json"
        with result_file_fault(phase) as streams:
            code, payload, output = _invoke(
                environment,
                [
                    "deploy",
                    "apply",
                    "--plan-file",
                    plan,
                    "--confirm",
                    "--result-file",
                    path,
                ],
            )
        assert code == 4
        error = payload["errors"][0]
        assert error["code"] == "write_outcome_unknown"
        assert error["details"]["result_file_error"]["reason"] == (
            "result_file_close_failed"
            if phase == "close"
            else "result_file_write_failed"
        )
        assert error["details"]["request_outcome"] == "unknown"
        assert payload["data"]["server_evaluation"]["status"] == "compatible"
        assert service.models
        assert (
            sum(
                call.method == "POST" and call.url.path == "/v2/models"
                for call in service.wire_calls
            )
            == 1
        )
        assert len(service.models) == 1
        assert not any(
            call.method in {"PUT", "PATCH", "DELETE"}
            or call.url.path.startswith("/v1/")
            for call in service.wire_calls
        )
        assert path.stat().st_mode & 0o777 == 0o600
        assert len(streams) == 1 and streams[0].closed
        assert streams[0].close_count == 1
        if phase == "close":
            assert json.loads(path.read_text())["data"] == payload["data"]
        else:
            assert path.read_bytes() == b""
        for secret in ("management-test", "synthetic-storage-secret"):
            assert secret not in output + path.read_text()


def test_close_fault_retains_success_evidence_and_warnings(tmp_path):
    payload = render_success(
        summary="Completed.",
        data={"request_outcome": "succeeded", "request_count": 1},
        warnings=[{"code": "source_limited", "message": "Keep the observation limit."}],
    )
    with result_file_fault("close"), pytest.raises(CLIError) as caught:
        with private_result_file(str(tmp_path / "result.json")) as destination:
            write_operation_result(destination, payload)
    assert caught.value.data == payload["data"]
    assert caught.value.warnings == payload["warnings"]


@pytest.mark.parametrize(
    "original", [KeyboardInterrupt(), SystemExit(7), RuntimeError("original")]
)
def test_close_fault_cannot_mask_non_cli_failure(tmp_path, original):
    with result_file_fault("close") as streams, pytest.raises(type(original)) as caught:
        with private_result_file(str(tmp_path / "result.json")):
            raise original
    assert caught.value is original
    assert streams[0].closed and streams[0].close_count == 1


def test_close_fault_without_report_does_not_invent_evidence(tmp_path):
    with result_file_fault("close"), pytest.raises(CLIError) as caught:
        with reserve_result_file(str(tmp_path / "result.json")):
            pass
    assert caught.value.code == "result_file_write_failed"
    assert caught.value.details == {
        "reason": "result_file_close_failed",
        "report_available": False,
        "result_file": str(tmp_path / "result.json"),
    }
    assert caught.value.data == {}


def test_stream_initialization_failure_closes_descriptor_before_effects(tmp_path):
    descriptors = []

    def fail_open(fd, *args, **kwargs):
        descriptors.append(fd)
        raise OSError("synthetic-storage-secret")

    path = tmp_path / "result.json"
    with (
        patch("gpustack_ctl.runtime.operation_records.os.fdopen", fail_open),
        pytest.raises(ValidationError) as caught,
    ):
        with private_result_file(str(path)):
            pytest.fail("An unavailable result stream must prevent effects.")
    assert caught.value.details["reason"] == "result_file_unavailable"
    assert len(descriptors) == 1
    with pytest.raises(OSError):
        os.fstat(descriptors[0])
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []
