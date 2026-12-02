"""Documented commands hand private artifacts to verification and measurement."""

import json
import os
import stat

import pytest

from tests.unit.cli_runtime_support import RuntimeService, candidate, http_cli
from tests.unit.recovery_workflow_support import invoke

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("mask", [0o022, 0o077])
@pytest.mark.parametrize(
    "verification_command",
    [("models", "restore-verify"), ("models", "runtime", "verify")],
)
def test_cli_saved_plan_and_receipt_need_no_permission_repair(
    tmp_path, mask, verification_command
):
    with http_cli(tmp_path) as (service, cli, _):
        before = os.umask(mask)
        try:
            baseline = tmp_path / "baseline.json"
            cli(
                "models", "snapshot", "create", "--route", "demo", "--save-to", baseline
            )
            plan = tmp_path / "plan.json"
            cli(
                "models", "restore-plan", "--snapshot-file", baseline, "--save-to", plan
            )
            receipt = tmp_path / "apply.json"
            cli(
                "deploy",
                "apply",
                "--plan-file",
                plan,
                "--confirm",
                "--result-file",
                receipt,
            )
            assert stat.S_IMODE(plan.stat().st_mode) == 0o600
            assert stat.S_IMODE(receipt.stat().st_mode) == 0o600
            verified_path = tmp_path / "verified.json"
            verified = cli(
                *verification_command,
                "--plan-file",
                plan,
                "--apply-result-file",
                receipt,
                "--result-file",
                verified_path,
            )
            assert stat.S_IMODE(verified_path.stat().st_mode) == 0o600
            assert json.loads(verified_path.read_text())["data"] == verified["data"]
            prompts = tmp_path / "prompts.txt"
            prompts.write_text("Reply OK.\n")
            measured = cli(
                "models",
                "benchmark",
                "--route",
                "demo",
                "--prompts-file",
                prompts,
                "--trials",
                2,
                "--iterations",
                1,
                "--warmup",
                0,
                "--runtime-plan-file",
                plan,
                "--apply-result-file",
                receipt,
            )
            assert measured["data"]["trial_success"]
            assert not any(r.method in {"PUT", "DELETE"} for r in service.calls)
            change_plan = tmp_path / "change.json"
            planned = cli(
                "deploy",
                "plan",
                "--model-id",
                10,
                "--route-id",
                7,
                "--change-json",
                '{"replicas":2}',
                "--save-to",
                change_plan,
            )
            assert stat.S_IMODE(change_plan.stat().st_mode) == 0o600
            assert json.loads(change_plan.read_text()) == planned["data"]
        finally:
            os.umask(before)


def test_existing_result_destination_prevents_put_and_lost_response_is_saved(tmp_path):
    with http_cli(tmp_path) as (service, cli, _):
        plan = candidate(cli, tmp_path)
        receipt = tmp_path / "receipt.json"
        receipt.write_text("keep this record")
        service.calls.clear()
        cli(
            "deploy",
            "apply",
            "--plan-file",
            plan,
            "--confirm",
            "--result-file",
            receipt,
            expected=2,
        )
        assert receipt.read_text() == "keep this record"
        assert not service.calls
        receipt = tmp_path / "lost.json"
        service.drop_put_response = True
        failed = cli(
            "deploy",
            "apply",
            "--plan-file",
            plan,
            "--confirm",
            "--result-file",
            receipt,
            expected=6,
        )
        saved = json.loads(receipt.read_text())
        assert not saved["ok"]
        assert saved["errors"][0]["details"]["request_outcome"] == "unknown"
        assert failed["errors"][0]["code"] == saved["errors"][0]["code"]
        assert stat.S_IMODE(receipt.stat().st_mode) == 0o600
        assert sum(r.method == "PUT" for r in service.calls) == 1


@pytest.mark.parametrize(
    "command",
    [
        ("deploy", "--model", "qwen", "--cluster-id", "1", "--yes"),
        (
            "models",
            "restore-verify",
            "--plan-file",
            "unused.json",
            "--apply-result-file",
            "unused.json",
        ),
        (
            "models",
            "runtime",
            "verify",
            "--plan-file",
            "unused.json",
            "--apply-result-file",
            "unused.json",
        ),
    ],
)
def test_new_result_options_refuse_overwrite_before_any_requests(tmp_path, command):
    with http_cli(tmp_path) as (service, cli, _):
        destination = tmp_path / "existing.json"
        destination.write_text("preserve this record")
        result = cli(*command, "--result-file", destination, expected=2)
        assert result["errors"][0]["details"]["reason"] == "result_file_unavailable"
        assert destination.read_text() == "preserve this record"
        assert not service.wire_calls


def test_unconfirmed_headless_deploy_with_result_file_requires_confirmation_first(
    tmp_path,
):
    with http_cli(tmp_path) as (service, cli, _):
        destination = tmp_path / "existing.json"
        destination.write_text("preserve this record")
        result = cli(
            "deploy",
            "--model",
            "qwen",
            "--cluster-id",
            "1",
            "--result-file",
            destination,
            expected=6,
        )
        assert (
            result["errors"][0]["details"]["reason"]
            == "confirmation_required_before_dispatch"
        )
        assert destination.read_text() == "preserve this record"
        assert not service.wire_calls


@pytest.mark.parametrize(
    "command", [("models", "restore-verify"), ("models", "runtime", "verify")]
)
def test_verification_result_preserves_failed_inference_without_repeating_it(
    tmp_path, command
):
    with http_cli(tmp_path) as (service, cli, _):
        baseline, plan, receipt, verification = (
            tmp_path / name
            for name in (
                "baseline.json",
                "plan.json",
                "receipt.json",
                "verification.json",
            )
        )
        cli("models", "snapshot", "create", "--route", "demo", "--save-to", baseline)
        cli("models", "restore-plan", "--snapshot-file", baseline, "--save-to", plan)
        cli(
            "deploy",
            "apply",
            "--plan-file",
            plan,
            "--confirm",
            "--result-file",
            receipt,
        )
        service.calls.clear()
        service.drop_inference_response = True
        failed = cli(
            *command,
            "--plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--result-file",
            verification,
            expected=4,
        )
        saved = json.loads(verification.read_text())
        assert saved["ok"] is False
        assert saved["data"] == failed["data"]
        assert saved["errors"][0]["code"] == failed["errors"][0]["code"]
        assert saved["errors"][0]["details"]["request_count"] == 1
        assert saved["errors"][0]["details"]["remote_consumption_unknown"] is True
        assert stat.S_IMODE(verification.stat().st_mode) == 0o600
        assert (
            sum(
                r.method == "POST" and r.url.path == "/v1/chat/completions"
                for r in service.calls
            )
            == 1
        )
        assert not any(r.method in {"PUT", "DELETE"} for r in service.calls)


@pytest.mark.parametrize(
    "command", [("models", "restore-verify"), ("models", "runtime", "verify")]
)
@pytest.mark.parametrize("inference_failure", [False, True])
def test_verification_save_failure_retains_evidence_without_repeating_inference(
    tmp_path, monkeypatch, command, inference_failure
):
    service = RuntimeService()
    baseline, plan, receipt = (
        str(tmp_path / name) for name in ("baseline.json", "plan.json", "apply.json")
    )
    for arguments in (
        ["models", "snapshot", "create", "--route", "demo", "--save-to", baseline],
        ["models", "restore-plan", "--snapshot-file", baseline, "--save-to", plan],
        [
            "deploy",
            "apply",
            "--plan-file",
            plan,
            "--confirm",
            "--result-file",
            receipt,
        ],
    ):
        code, result, _ = invoke(service.client, arguments)
        assert code == 0, result
    service.calls.clear()
    service.key_ok = not inference_failure

    def fail_sync(_):
        raise OSError("synthetic disk failure")

    monkeypatch.setattr("gpustack_ctl.runtime.operation_records.os.fsync", fail_sync)
    code, result, stderr = invoke(
        service.client,
        [
            *command,
            "--plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--api-key-stdin",
            "--result-file",
            str(tmp_path / "verify.json"),
        ],
        key="scoped-test",
    )
    assert code != 0
    assert result["data"]["inference_request_count"] == 1
    assert result["data"]["remote_consumption_unknown"] is False
    error = result["errors"][0]
    if inference_failure:
        assert error["code"] == "inference_smoke_failed"
        assert (
            error["details"]["result_file_error"]["reason"]
            == "result_file_write_failed"
        )
    else:
        assert error["code"] == "result_file_write_failed"
        assert result["data"]["restore_success"] is True
    assert (
        sum(
            call.method == "POST" and call.url.path == "/v1/chat/completions"
            for call in service.calls
        )
        == 1
    )
    assert not any(call.method in {"PUT", "DELETE"} for call in service.calls)
    assert "scoped-test" not in json.dumps(result) + stderr
    assert "management-test" not in json.dumps(result) + stderr
