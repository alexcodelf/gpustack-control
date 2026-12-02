"""Reserve benchmark output before inference and retain native reports when storage fails."""

from __future__ import annotations

import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import CLIError
from tests.unit.result_file_support import result_file_fault


@pytest.fixture
def measurement(tmp_path, monkeypatch):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("hello\n")
    monkeypatch.setattr(
        "gpustack_ctl.core.context.load_settings",
        lambda **kwargs: Settings(
            "https://fixture.invalid", "synthetic-management-key"
        ),
    )
    monkeypatch.setattr("gpustack_ctl.core.context.build_client", lambda _: object())
    monkeypatch.setenv("GPUSTACK_INFERENCE_API_KEY", "synthetic-inference-key")
    report = {
        "result_version": "v1",
        "benchmark_success": True,
        "trial_success": True,
        "run_status": "completed",
        "termination_reason": "completed",
        "counts": {"planned": 1, "sent": 1, "succeeded": 1},
        "remote_consumption_unknown": False,
    }
    runner = Mock(side_effect=lambda *args, **kwargs: (deepcopy(report), []))
    monkeypatch.setattr("gpustack_ctl.commands.models.run_benchmark", runner)
    monkeypatch.setattr("gpustack_ctl.inference.trial_measurement.run_trials", runner)
    monkeypatch.setattr(
        "gpustack_ctl.commands.models.load_verification_record",
        lambda *args, **kwargs: {},
    )
    args = [
        "models",
        "benchmark",
        "--route",
        "demo",
        "--prompts-file",
        str(prompts),
        "--no-input",
    ]
    return runner, report, args


@pytest.mark.parametrize("trials", [False, True])
@pytest.mark.parametrize("destination", ["existing", "invalid_parent", "dangling_link"])
def test_unavailable_result_path_stops_before_measurement(
    trials, destination, measurement, tmp_path, capsys
):
    runner, _, args = measurement
    path = tmp_path / "report.json"
    if destination == "existing":
        path.write_text("existing evidence")
    elif destination == "invalid_parent":
        parent = tmp_path / "not-a-directory"
        parent.write_text("existing file")
        path = parent / "report.json"
    else:
        path.symlink_to(tmp_path / "absent")
    assert (
        main(
            [
                *args,
                "--result-file",
                str(path),
                *(
                    ["--snapshot-file", "baseline.json", "--trials", "2"]
                    if trials
                    else []
                ),
            ]
        )
        == 2
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["errors"][0]["details"]["reason"] == (
        "result_exists" if destination == "existing" else "result_file_unavailable"
    )
    runner.assert_not_called()
    if destination == "existing":
        assert path.read_text() == "existing evidence"


@pytest.mark.parametrize("trials", [False, True])
def test_destination_is_reserved_with_private_permissions_before_measurement(
    trials, measurement, tmp_path, capsys
):
    runner, report, args = measurement
    path = tmp_path / "new-parent/report.json"

    def execute(*args, **kwargs):
        assert path.is_file()
        assert path.stat().st_mode & 0o077 == 0
        assert path.stat().st_size == 0
        return deepcopy(report), []

    runner.side_effect = execute
    assert (
        main(
            [
                *args,
                "--result-file",
                str(path),
                *(
                    ["--snapshot-file", "baseline.json", "--trials", "2"]
                    if trials
                    else []
                ),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    saved = json.loads(path.read_text())
    assert "ok" not in saved  # Preserve the established native benchmark-file schema.
    assert saved["counts"] == payload["data"]["counts"] == report["counts"]
    assert payload["data"]["result_file"] == str(path)
    assert runner.call_count == 1


@pytest.mark.parametrize("trials", [False, True])
@pytest.mark.parametrize("original_failure", [False, True])
@pytest.mark.parametrize("phase", ["write", "flush", "fsync", "close"])
def test_storage_fault_preserves_measurement_and_original_error(
    trials, original_failure, phase, measurement, tmp_path, capsys
):
    runner, report, args = measurement
    if original_failure:
        runner.side_effect = CLIError(
            code="measurement_interrupted",
            message="Measurement interrupted.",
            data=deepcopy(report),
        )
    path = tmp_path / "report.json"
    with result_file_fault(phase) as streams:
        assert (
            main(
                [
                    *args,
                    "--result-file",
                    str(path),
                    *(
                        ["--snapshot-file", "baseline.json", "--trials", "2"]
                        if trials
                        else []
                    ),
                ]
            )
            != 0
        )
    output = capsys.readouterr()
    payload = json.loads(output.out)
    assert runner.call_count == 1
    assert payload["data"]["counts"] == report["counts"]
    assert payload["data"]["remote_consumption_unknown"] is False
    reason = (
        "result_file_close_failed" if phase == "close" else "result_file_write_failed"
    )
    if original_failure:
        assert payload["errors"][0]["code"] == "measurement_interrupted"
        assert payload["errors"][0]["details"]["result_file_error"]["reason"] == reason
    else:
        assert payload["errors"][0]["code"] == "result_file_write_failed"
        assert payload["errors"][0]["details"]["reason"] == reason
    assert streams[0].closed and streams[0].close_count == 1
    if phase == "close":
        saved = json.loads(path.read_text())
        assert "ok" not in saved
        assert saved == payload["data"]
    assert "synthetic-storage-secret" not in output.out + output.err
    assert "synthetic-inference-key" not in output.out + output.err
    assert "synthetic-management-key" not in output.out + output.err


def test_output_permission_error_stops_before_measurement(
    measurement, monkeypatch, tmp_path, capsys
):
    runner, _, args = measurement
    monkeypatch.setattr(
        "gpustack_ctl.runtime.operation_records.os.open",
        Mock(side_effect=PermissionError("synthetic permission error")),
    )
    assert main([*args, "--result-file", str(tmp_path / "report.json")]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["errors"][0]["details"]["reason"] == "result_file_unavailable"
    runner.assert_not_called()
