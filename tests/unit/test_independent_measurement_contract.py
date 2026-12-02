"""Independent CLI operations retain attributable measurement and recovery evidence."""

from __future__ import annotations

import copy
import json
import os

import pytest

from gpustack_ctl.inference.trial_evidence import complete_trial_evidence
from tests.unit.cli_runtime_support import candidate, http_cli, prepare_baseline, save
from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_attributable_trials import TrialService, trial_args

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def measured_reports(tmp_path_factory):
    directory = tmp_path_factory.mktemp("independent-runtime")
    with http_cli(directory) as (service, cli, _):
        baseline = directory / "baseline.json"
        cli("models", "snapshot", "create", "--route", "demo", "--save-to", baseline)
        prompts = directory / "prompts.txt"
        prompts.write_text(
            "Reply OK.\nTranslate hello into Chinese.\nWhat is 2 plus 3?\n"
        )
        args = [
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
            "--max-duration",
            30,
        ]
        original = cli(
            *args,
            "--snapshot-file",
            baseline,
            "--result-file",
            directory / "baseline-report.json",
        )["data"]
        plan = candidate(cli, directory, baseline=baseline)
        receipt = directory / "apply.json"
        cli(
            "deploy",
            "apply",
            "--plan-file",
            plan,
            "--confirm",
            "--result-file",
            receipt,
        )
        rollout = directory / "rollout.json"
        cli(
            "models",
            "rollout",
            "plan",
            "--plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--save-to",
            rollout,
        )
        cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            rollout,
            "--confirm",
            "--allow-downtime",
        )
        verified = cli(
            "models",
            "runtime",
            "verify",
            "--plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--rollout-file",
            rollout,
        )
        assert verified["data"]["runtime_success"]
        changed = cli(
            *args,
            "--runtime-plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--rollout-file",
            rollout,
            "--result-file",
            directory / "candidate-report.json",
        )["data"]
        restore_plan = directory / "restore-plan.json"
        cli(
            "models",
            "restore-plan",
            "--snapshot-file",
            baseline,
            "--save-to",
            restore_plan,
        )
        restore_receipt = directory / "restore-apply.json"
        cli(
            "deploy",
            "apply",
            "--plan-file",
            restore_plan,
            "--confirm",
            "--result-file",
            restore_receipt,
        )
        restore_rollout = directory / "restore-rollout.json"
        cli(
            "models",
            "rollout",
            "plan",
            "--purpose",
            "recovery",
            "--snapshot-file",
            baseline,
            "--plan-file",
            restore_plan,
            "--apply-result-file",
            restore_receipt,
            "--save-to",
            restore_rollout,
        )
        cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            restore_rollout,
            "--confirm",
            "--allow-downtime",
        )
        restored = cli(
            "models",
            "restore-verify",
            "--plan-file",
            restore_plan,
            "--apply-result-file",
            restore_receipt,
            "--rollout-file",
            restore_rollout,
        )
        assert restored["data"]["restore_success"]
        final = directory / "final.json"
        cli("models", "snapshot", "create", "--route", "demo", "--save-to", final)
        assert (
            json.loads(final.read_text())["configuration"]
            == json.loads(baseline.read_text())["configuration"]
        )
        recovered = cli(
            *args,
            "--snapshot-file",
            baseline,
            "--result-file",
            directory / "restored-report.json",
        )["data"]
        assert recovered["configuration_revision"] == original["configuration_revision"]
        for report in (original, changed, recovered):
            assert complete_trial_evidence(report)
            assert report["comparison"]["status"] == "inconclusive"
            assert report["inference_requests"] == 6
        for name, report in (
            ("baseline", original),
            ("candidate", changed),
            ("restored", recovered),
        ):
            path = directory / f"{name}-report.json"
            assert json.loads(path.read_text()) == {
                k: v for k, v in report.items() if k != "result_file"
            }
            assert path.stat().st_mode & 0o777 == 0o600
        requests = [
            json.loads(r.content)
            for r in service.calls
            if r.url.path == "/v1/chat/completions"
        ]
        for prompt in prompts.read_text().splitlines():
            matches = [
                r
                for r in requests
                if r["messages"] == [{"role": "user", "content": prompt}]
            ]
            assert len(matches) == 6
            assert all(r["stream"] is True for r in matches)
        assert sum(r.method == "PUT" for r in service.calls) == 2
        assert sum(r.method == "DELETE" for r in service.calls) == 2
        assert not (directory / "session.json").exists()
        return original, changed


def test_standalone_cli_roundtrip_binds_each_report_to_its_actual_configuration(
    measured_reports,
):
    original, changed = measured_reports
    assert (
        original["configuration_revision"]["hash"]
        != changed["configuration_revision"]["hash"]
    )
    for report in measured_reports:
        assert complete_trial_evidence(report)
        for trial in report["trials"]:
            for side in ("runtime_before", "runtime_after"):
                proof = trial[side]
                assert proof["binding"]["identity"] == report["identity"]
                assert (
                    proof["binding"]["configuration_revision_hash"]
                    == report["configuration_revision"]["hash"]
                )


@pytest.mark.parametrize(
    "fault",
    [
        "other_configuration",
        "inner_transplant",
        "missing_check",
        "wrong_source",
        "missing_binding",
        "empty_trials",
        "generation",
        "sample_failure",
        "route",
        "workload",
        "count",
        "malformed_trial",
        "missing_report",
    ],
)
def test_saved_measurement_success_cannot_replace_complete_bound_evidence(
    measured_reports, fault
):
    original, candidate_report = measured_reports
    report = copy.deepcopy(candidate_report)
    trial = report["trials"][0]
    if fault in {
        "other_configuration",
        "inner_transplant",
        "missing_check",
        "wrong_source",
        "missing_binding",
    }:
        for item in report["trials"]:
            for side in ("runtime_before", "runtime_after"):
                proof = item[side]
                if fault == "other_configuration":
                    item[side] = copy.deepcopy(original["trials"][0][side])
                elif fault == "inner_transplant":
                    proof["instances"] = copy.deepcopy(
                        original["trials"][0][side]["instances"]
                    )
                elif fault == "missing_check":
                    proof["instances"][0]["checks"].pop()
                elif fault == "wrong_source":
                    proof["instances"][0]["checks"][0]["source"] = "model_record"
                else:
                    proof.pop("binding")
    elif fault == "empty_trials":
        report["trials"] = []
    elif fault == "generation":
        trial["runtime_after"]["instances"][0]["generation"]["restart_count"] += 1
    elif fault == "sample_failure":
        trial["benchmark"]["samples"][0]["success"] = False
    elif fault == "route":
        trial["benchmark"]["route"]["route_id"] = 999
    elif fault == "workload":
        trial["benchmark"]["load"]["concurrency"] = 9
    elif fault == "count":
        report["inference_requests"] = 0
    elif fault == "malformed_trial":
        report["trials"] = [None, None]
    else:
        report = None
    assert not complete_trial_evidence(report)


def test_interrupted_rollout_can_continue_observing_without_key_or_new_writes(tmp_path):
    with http_cli(tmp_path) as (service, cli, environment):
        plan = candidate(cli, tmp_path)
        receipt = save(
            tmp_path / "apply.json",
            cli("deploy", "apply", "--plan-file", plan, "--confirm"),
        )
        rollout = tmp_path / "rollout.json"
        cli(
            "models",
            "rollout",
            "plan",
            "--plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--save-to",
            rollout,
        )
        service.drop_delete_response = True
        cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            rollout,
            "--confirm",
            "--allow-downtime",
            expected=6,
        )
        environment.pop("GPUSTACK_INFERENCE_API_KEY")
        before = len(service.calls)
        cli("models", "rollout", "status", "--rollout-file", rollout)
        resumed = cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            rollout,
            "--observation-only",
            "--confirm",
            "--allow-downtime",
        )["data"]
        assert resumed["remote_write"] is False and resumed["inference_requests"] == 0
        assert all(r.method == "GET" for r in service.calls[before:])
        assert sum(r.method == "DELETE" for r in service.calls) == 1


@pytest.mark.parametrize(
    "kind", ["public", "symlink", "hardlink", "fifo", "invalid_json", "oversized"]
)
@pytest.mark.parametrize("command", ["benchmark", "runtime observe"])
def test_private_input_guards_survive_removing_session_storage(tmp_path, kind, command):
    service = prepare_baseline(tmp_path, TrialService())
    path = tmp_path / "baseline.json"
    if kind == "public":
        path.chmod(0o644)
    elif kind in {"symlink", "hardlink"}:
        source = tmp_path / "source.json"
        path.rename(source)
        if kind == "symlink":
            path.symlink_to(source)
        else:
            os.link(source, path)
    elif kind == "fifo":
        path.unlink()
        os.mkfifo(path, 0o600)
    elif kind == "invalid_json":
        path.write_text("[]")
    else:
        path.write_text(" " * 8_000_001)
    service.calls.clear()
    args = (
        trial_args(tmp_path)
        if command == "benchmark"
        else ["models", "runtime", "observe", "--snapshot-file", str(path)]
    )
    code, result, _ = invoke(service.client, args, key="scoped-test")
    assert code == 2 and not result["ok"]
    assert not service.calls


@pytest.mark.parametrize(
    "option,value",
    [
        ("--trials", "1"),
        ("--trials", "11"),
        ("--trial-seconds", "nan"),
        ("--max-duration", "inf"),
    ],
)
def test_trial_limits_remain_enforced_without_experiment_policy(
    tmp_path, option, value
):
    service = prepare_baseline(tmp_path, TrialService())
    args = trial_args(tmp_path)
    if option in args:
        args[args.index(option) + 1] = value
    else:
        args.extend([option, value])
    service.calls.clear()
    code, result, _ = invoke(service.client, args, key="scoped-test")
    assert code == 2 and not result["ok"] and not service.calls
