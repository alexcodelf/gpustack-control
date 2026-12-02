from __future__ import annotations

import json
import stat
from collections import Counter
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.output import emit
from gpustack_ctl.runtime.operation_records import load_plan_and_receipt
from tests.live.fresh_cli_support import command_names
from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.configuration_support import RUNTIME_METADATA, RUNTIME_PARAMETERS
from tests.unit.deployment_cli_support import AssessedDeploymentService

pytestmark = pytest.mark.slow


def baseline_and_change(cli, tmp_path):
    baseline = cli("models", "snapshot", "create", "demo")["data"]["snapshot_file"]
    change = save(
        tmp_path / "changes.json",
        {
            "backend_parameters": ["--max-model-len=131072", *RUNTIME_PARAMETERS[1:]],
            "meta": {**RUNTIME_METADATA, "max_model_len": 131072},
        },
    )
    planned = cli("deploy", "plan", "--baseline-snapshot", baseline, "-f", change)
    return baseline, planned["meta"]["plan_file"]


def test_full_candidate_and_recovery_use_short_native_inputs(tmp_path, monkeypatch):
    state = tmp_path / "state"
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(state))
    with http_cli(tmp_path) as (service, cli, _):
        baseline, plan = baseline_and_change(cli, tmp_path)
        applied = cli("deploy", "apply", "-f", plan, "--confirm")
        receipt = applied["meta"]["result_file"]
        assert Path(receipt).parent == state / "receipts"
        assert Path(baseline).parent == state / "snapshots"
        assert applied["data"]["source_plan_file"] == plan
        assert json.loads(Path(receipt).read_text())["data"] == applied["data"]
        for path in (baseline, plan, receipt):
            assert stat.S_IMODE(Path(path).stat().st_mode) == 0o600
        rollout = cli("models", "rollout", "plan", "-f", receipt)["data"][
            "rollout_file"
        ]
        cli(
            "models", "rollout", "apply", "-f", rollout, "--confirm", "--allow-downtime"
        )
        verified = cli(
            "models", "runtime", "verify", "-f", receipt, "--rollout-file", rollout
        )
        assert verified["data"]["runtime_success"] is True
        prompts = tmp_path / "prompts.txt"
        prompts.write_text("Reply OK.\n")
        measured = cli(
            "models",
            "benchmark",
            "-f",
            prompts,
            "--runtime-receipt-file",
            receipt,
            "--rollout-file",
            rollout,
            "--trials",
            2,
        )
        assert measured["data"]["trial_success"] is True
        assert measured["data"]["inference_requests"] == 2
        restored_plan = cli("models", "restore-plan", "-f", baseline)["data"][
            "plan_file"
        ]
        restored_receipt = cli("deploy", "apply", "-f", restored_plan, "--confirm")[
            "meta"
        ]["result_file"]
        recovery = cli(
            "models", "rollout", "plan", "-f", restored_receipt, "--purpose", "recovery"
        )["data"]["rollout_file"]
        cli(
            "models",
            "rollout",
            "apply",
            "-f",
            recovery,
            "--confirm",
            "--allow-downtime",
        )
        restored = cli(
            "models",
            "restore-verify",
            "-f",
            restored_receipt,
            "--rollout-file",
            recovery,
        )
        assert restored["data"]["restore_success"] is True
        assert Counter(
            (request.method, request.url.path)
            for request in service.wire_calls
            if request.method in {"PUT", "DELETE"}
        ) == Counter(
            {
                ("PUT", "/v2/models/10"): 2,
                ("DELETE", "/v2/model-instances/20"): 1,
                ("DELETE", "/v2/model-instances/120"): 1,
            }
        )
        assert not any(
            request.method == "POST" and request.url.path == "/v2/models"
            for request in service.wire_calls
        )


def test_benchmark_baseline_supplies_only_its_observed_route(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path) as (_, cli, _):
        baseline = cli("models", "snapshot", "create", "demo")["data"]["snapshot_file"]
        prompts = tmp_path / "prompts.txt"
        prompts.write_text("Reply OK.\n")
        measured = cli(
            "models",
            "benchmark",
            "-f",
            prompts,
            "--snapshot-file",
            baseline,
            "--trials",
            2,
        )
        assert measured["data"]["trial_success"] is True
        failed = cli(
            "models",
            "benchmark",
            "another-route",
            "-f",
            prompts,
            "--snapshot-file",
            baseline,
            "--trials",
            2,
            expected=2,
        )
        assert "does not match" in failed["summary"]


def test_default_receipt_failure_is_saved_without_replaying_the_write(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path) as (service, cli, _):
        _, plan = baseline_and_change(cli, tmp_path)
        service.drop_put_response = True
        failed = cli("deploy", "apply", "-f", plan, "--confirm", expected=6)
        receipt_path = failed["errors"][0]["details"]["result_file"]
        saved = json.loads(Path(receipt_path).read_text())
        assert saved["ok"] is False
        assert saved["errors"][0]["details"]["request_outcome"] == "unknown"
        before = len(service.wire_calls)
        denied = cli("models", "rollout", "plan", "-f", receipt_path, expected=2)
        assert denied["errors"][0]["details"]["reason"] == "restore_receipt_incomplete"
        assert len(service.wire_calls) == before
        assert sum(request.method == "PUT" for request in service.wire_calls) == 1


def test_missing_default_receipt_directory_prevents_remote_requests(
    tmp_path, monkeypatch
):
    occupied = tmp_path / "occupied"
    occupied.write_text("keep")
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(occupied))
    with http_cli(tmp_path) as (service, cli, _):
        plan = tmp_path / "plan.json"
        cli(
            "deploy",
            "plan",
            "--model-id",
            10,
            "--change-json",
            '{"replicas":1}',
            "--save-to",
            plan,
        )
        before = len(service.wire_calls)
        failed = cli("deploy", "apply", "-f", plan, "--confirm", expected=3)
        assert failed["errors"][0]["details"]["reason"] == "state_directory_unavailable"
        assert len(service.wire_calls) == before


@pytest.mark.parametrize(
    "arguments",
    [
        [
            "models",
            "runtime",
            "verify",
            "-f",
            "receipt.json",
            "--apply-result-file",
            "other.json",
        ],
        ["models", "restore-verify", "--plan-file", "plan.json"],
        ["models", "rollout", "plan", "--plan-file", "plan.json"],
        ["deploy", "plan", "-f", "spec.json", "--spec-file", "other.json"],
        [
            "deploy",
            "plan",
            "-f",
            "patch.json",
            "--model-id",
            "10",
            "--change-file",
            "other.json",
        ],
        ["models", "benchmark", "-f", "prompts.txt"],
        [
            "models",
            "benchmark",
            "-f",
            "prompts.txt",
            "--snapshot-file",
            "baseline.json",
        ],
        [
            "models",
            "benchmark",
            "-f",
            "prompts.txt",
            "--runtime-receipt-file",
            "apply.json",
        ],
    ],
)
def test_incomplete_or_mixed_inputs_fail_before_context(arguments, capsys):
    with patch("gpustack_ctl.cli.create_context") as context:
        assert main([*arguments, "--no-input", "--output", "json"]) == 2
        context.assert_not_called()
    assert json.loads(capsys.readouterr().out)["ok"] is False


@pytest.mark.parametrize("tamper", ["plan", "receipt", "link", "symlink"])
def test_linked_receipt_rejects_changed_or_unsafe_sources(
    tmp_path, monkeypatch, tamper
):
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path) as (service, cli, _):
        _, plan_path = baseline_and_change(cli, tmp_path)
        applied = cli("deploy", "apply", "-f", plan_path, "--confirm")
        receipt_path = applied["meta"]["result_file"]
        plan = json.loads(Path(plan_path).read_text())
        receipt = json.loads(Path(receipt_path).read_text())
        if tamper == "plan":
            plan["changes"]["description"] = "unreviewed"
            save(Path(plan_path), plan)
        elif tamper == "receipt":
            receipt["data"]["plan_hash"] = "0" * 64
            save(Path(receipt_path), receipt)
        elif tamper == "link":
            receipt["data"]["source_plan_file"] = "relative.json"
            save(Path(receipt_path), receipt)
        else:
            link = tmp_path / "link.json"
            link.symlink_to(plan_path)
            receipt["data"]["source_plan_file"] = str(link)
            save(Path(receipt_path), receipt)
        before = len(service.wire_calls)
        cli("models", "rollout", "plan", "-f", receipt_path, expected=2)
        assert len(service.wire_calls) == before


def test_legacy_receipt_pair_still_works_and_never_guesses_a_plan(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path) as (_, cli, _):
        baseline = cli("models", "snapshot", "create", "demo")["data"]["snapshot_file"]
        plan = cli("models", "restore-plan", "-f", baseline)["data"]["plan_file"]
        applied = cli("deploy", "apply", "-f", plan, "--confirm")
        receipt = applied["data"]
        receipt.pop("source_plan_file")
        path = save(tmp_path / "legacy.json", receipt)
        denied = cli("models", "runtime", "verify", "-f", path, expected=2)
        assert (
            denied["errors"][0]["details"]["reason"] == "receipt_plan_reference_missing"
        )
        verified = cli(
            "models",
            "runtime",
            "verify",
            "--plan-file",
            plan,
            "--apply-result-file",
            path,
        )
        assert verified["data"]["restore_success"] is True


def test_linked_plan_path_is_independent_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path) as (_, cli, _):
        _, plan_path = baseline_and_change(cli, tmp_path)
        applied = cli("deploy", "apply", "-f", plan_path, "--confirm")
        monkeypatch.chdir(tmp_path.parent)
        plan, receipt = load_plan_and_receipt(
            None, None, linked_receipt_file=applied["meta"]["result_file"]
        )
        assert plan["plan_hash"] == receipt["plan_hash"]


def test_saved_paths_and_exact_continuations_are_visible_in_pretty_output(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path) as (_, cli, _):
        snapshot = cli("models", "snapshot", "create", "demo")
        output = StringIO()
        emit(snapshot, pretty=True, stream=output)
        assert snapshot["data"]["snapshot_file"] in output.getvalue()
        plan = cli("models", "restore-plan", "-f", snapshot["data"]["snapshot_file"])
        applied = cli("deploy", "apply", "-f", plan["data"]["plan_file"], "--confirm")
        output = StringIO()
        emit(applied, pretty=True, stream=output)
        assert applied["meta"]["result_file"] in output.getvalue()
        assert "models runtime verify -f" in output.getvalue()


def test_native_deployment_file_alias_uses_the_same_assessment(tmp_path):
    with http_cli(tmp_path, AssessedDeploymentService()) as (_, cli, _):
        spec = save(
            tmp_path / "spec.json",
            {
                "name": "native-file",
                "source": "local_path",
                "local_path": "/models/demo",
                "backend": "vLLM",
            },
        )
        planned = cli("deploy", "plan", "-f", spec, "--cluster-id", 1)
        assert planned["data"]["reviewed_spec"]["local_path"] == "/models/demo"
    assert len(command_names(build_parser())) == 81


def test_unknown_raw_receipt_stops_before_follow_up_requests(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path) as (service, cli, _):
        _, plan = baseline_and_change(cli, tmp_path)
        receipt = cli("deploy", "apply", "-f", plan, "--confirm")["data"]
        receipt["request_outcome"] = "unknown"
        path = save(tmp_path / "unknown.json", receipt)
        before = len(service.wire_calls)
        denied = cli("models", "rollout", "plan", "-f", path, expected=2)
        assert denied["errors"][0]["details"]["reason"] == "apply_receipt_not_succeeded"
        assert len(service.wire_calls) == before


def test_moved_plan_uses_the_explicit_pair_without_searching(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path) as (service, cli, _):
        snapshot = cli("models", "snapshot", "create", "demo")["data"]["snapshot_file"]
        plan = cli("models", "restore-plan", "-f", snapshot)["data"]["plan_file"]
        receipt = cli("deploy", "apply", "-f", plan, "--confirm")["meta"]["result_file"]
        moved = tmp_path / "moved-plan.json"
        Path(plan).rename(moved)
        before = len(service.wire_calls)
        cli("models", "runtime", "verify", "-f", receipt, expected=2)
        assert len(service.wire_calls) == before
        verified = cli(
            "models",
            "runtime",
            "verify",
            "--plan-file",
            moved,
            "--apply-result-file",
            receipt,
        )
        assert verified["data"]["restore_success"] is True


def test_inline_apply_receipt_does_not_invent_a_source_file(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path) as (service, cli, _):
        baseline = cli("models", "snapshot", "create", "demo")["data"]["snapshot_file"]
        plan = cli("models", "restore-plan", "-f", baseline)["data"]["plan_file"]
        applied = cli(
            "deploy", "apply", "--plan-json", Path(plan).read_text(), "--confirm"
        )
        assert "source_plan_file" not in applied["data"]
        before = len(service.wire_calls)
        denied = cli(
            "models",
            "runtime",
            "verify",
            "-f",
            applied["meta"]["result_file"],
            expected=2,
        )
        assert (
            denied["errors"][0]["details"]["reason"] == "receipt_plan_reference_missing"
        )
        assert len(service.wire_calls) == before
