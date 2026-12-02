"""Failed command output is never input authority for another CLI operation."""

from __future__ import annotations

import copy
import json

import pytest

from tests.unit.cli_runtime_support import http_cli, save

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def restoration_inputs(tmp_path_factory):
    work = tmp_path_factory.mktemp("plan-envelopes")
    with http_cli(work) as (service, cli, _):
        baseline = work / "baseline.json"
        plan_file = work / "restore.json"
        receipt = work / "apply.json"
        cli("models", "snapshot", "create", "--route", "demo", "--save-to", baseline)
        cli(
            "models",
            "restore-plan",
            "--snapshot-file",
            baseline,
            "--save-to",
            plan_file,
        )
        cli(
            "deploy",
            "apply",
            "--plan-file",
            plan_file,
            "--confirm",
            "--result-file",
            receipt,
        )
        yield service, cli, json.loads(plan_file.read_text()), receipt


def consumer_args(command, plan_file, receipt, tmp_path):
    if command == "apply":
        return ["deploy", "apply", "--plan-file", plan_file, "--confirm"]
    if command == "benchmark":
        prompts = tmp_path / "prompts.txt"
        prompts.write_text("Reply OK.\n")
        return [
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
            plan_file,
            "--apply-result-file",
            receipt,
        ]
    args = [
        "models",
        *command.split(),
        "--plan-file",
        plan_file,
        "--apply-result-file",
        receipt,
    ]
    if command == "rollout plan":
        args += ["--save-to", tmp_path / "must-not-exist.json"]
    return args


@pytest.mark.parametrize(
    "command",
    ["apply", "restore-verify", "runtime verify", "rollout plan", "benchmark"],
)
@pytest.mark.parametrize("shape", ["direct", "nested"])
def test_failed_plan_envelope_stops_each_consumer_before_requests(
    restoration_inputs, tmp_path, command, shape
):
    service, cli, plan, receipt = restoration_inputs
    data = copy.deepcopy(plan) if shape == "direct" else {"plan": copy.deepcopy(plan)}
    path = save(
        tmp_path / "failed.json",
        {"ok": False, "data": data, "errors": [{"code": "prior_failure"}]},
    )
    before = len(service.wire_calls)
    result = cli(*consumer_args(command, path, receipt, tmp_path), expected=2)
    assert result["errors"][0]["code"] == "validation_error"
    assert result["errors"][0]["details"]["reason"] == "plan_result_not_successful"
    assert result["data"] == {}
    assert len(service.wire_calls) == before
    assert not (tmp_path / "must-not-exist.json").exists()


@pytest.mark.parametrize("status", [None, 0, 1, "false", "true"])
def test_invalid_envelope_success_marker_is_not_truthy_authority(
    restoration_inputs, tmp_path, status
):
    service, cli, plan, receipt = restoration_inputs
    path = save(tmp_path / "invalid.json", {"ok": status, "data": plan})
    before = len(service.wire_calls)
    result = cli(*consumer_args("restore-verify", path, receipt, tmp_path), expected=2)
    assert result["errors"][0]["details"]["reason"] == "plan_result_not_successful"
    assert len(service.wire_calls) == before


def test_top_level_plan_cannot_hide_explicit_failure(restoration_inputs, tmp_path):
    service, cli, plan, receipt = restoration_inputs
    path = save(tmp_path / "conflicting.json", {**plan, "ok": False})
    before = len(service.wire_calls)
    cli(*consumer_args("restore-verify", path, receipt, tmp_path), expected=2)
    assert len(service.wire_calls) == before


@pytest.mark.parametrize("shape", ["raw", "direct", "nested"])
def test_valid_native_and_success_envelope_plans_still_verify(
    restoration_inputs, tmp_path, shape
):
    service, cli, plan, receipt = restoration_inputs
    record = (
        plan
        if shape == "raw"
        else {"ok": True, "data": plan if shape == "direct" else {"plan": plan}}
    )
    path = save(tmp_path / "valid.json", record)
    before = len(service.wire_calls)
    result = cli(*consumer_args("restore-verify", path, receipt, tmp_path))
    assert result["data"]["restore_success"] is True
    calls = service.wire_calls[before:]
    assert sum(call.method == "POST" for call in calls) == 1
    assert not any(call.method in {"PUT", "DELETE"} for call in calls)
