"""Verification must derive command coverage from this run's actual receipts."""

from __future__ import annotations

import json
import subprocess

import pytest

from gpustack_ctl.cli import build_parser
from tests.live.fresh_case_catalog import CASES, GROUPS
from tests.live.fresh_cli_support import FreshRun, command_names
from tests.live.fresh_result_audit import verify_run, write_junit

pytestmark = pytest.mark.slow

# Production has no local write restrictions, so these tests supply their own.
SYNTHETIC_RESTRICTIONS = {"workers update": "synthetic_write_restriction"}


def test_every_public_command_has_exactly_one_case_contract():
    names = [name for group, *_ in GROUPS for name in group]
    assert len(names) == len(set(names))
    assert set(names) == set(command_names(build_parser()))


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".env").write_text(
        "GPUSTACK_URL=http://test.invalid\nGPUSTACK_API_KEY=test-secret\n"
    )
    directory = tmp_path / "run"
    directory.mkdir(mode=0o700)
    run = FreshRun(root, directory, tmp_path / "cli")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args, 0, json.dumps({"ok": True, "data": {"models": []}, "errors": []}), ""
        ),
    )
    run.case("models list", "fresh invocation", lambda: run.data("models", "list"))
    return run


def test_auditor_counts_only_executed_command_not_total_process_calls(run):
    report = verify_run(run.directory)
    assert report["counts"]["passed"] == 1
    assert report["counts"]["not_run"] == len(CASES) - 1
    assert report["actual_invocations"] == 1


def test_auditor_rejects_imported_history(run):
    run.state["history_reused"] = True
    run.persist()
    with pytest.raises(AssertionError, match="Historical"):
        verify_run(run.directory)


def test_auditor_rejects_pass_without_case(run):
    run.state["commands"]["models stop"]["status"] = "passed"
    run.persist()
    with pytest.raises(AssertionError, match="lacks"):
        verify_run(run.directory)


def test_auditor_rejects_changed_receipt(run):
    path = run.directory / "calls/001.json"
    raw = json.loads(path.read_text())
    raw["argv"] = ["models", "delete"]
    path.write_text(json.dumps(raw))
    with pytest.raises(AssertionError, match="changed"):
        verify_run(run.directory)


def test_auditor_rejects_cross_command_pass(run):
    run.state["commands"]["models stop"] = {"status": "passed", "cases": [1]}
    run.persist()
    with pytest.raises(AssertionError, match="own command"):
        verify_run(run.directory)


def test_blocked_and_partial_are_not_junit_passes(run):
    from xml.etree import ElementTree

    run.block("workers update", "no disposable worker")
    report = verify_run(run.directory)
    write_junit(run.directory, report)
    root = ElementTree.parse(run.directory / "fresh-command-results.xml").getroot()
    assert root.attrib["tests"] == str(len(CASES))
    assert len(root.findall("testcase/skipped")) == len(CASES) - 1


def record_refusal(run, monkeypatch, command, error, *, data=None):
    from tests.live.fresh_cli_support import CommandFailed

    args = [*command.split(), "--id", "3", "--maintenance", "enabled", "--yes"]
    monkeypatch.setattr(
        run, "mutation_guard", lambda argv, effect: argv == args or pytest.fail(argv)
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args,
            2,
            json.dumps({"ok": False, "data": data or {}, "errors": [error]}),
            "",
        ),
    )

    def refusal():
        with pytest.raises(CommandFailed):
            run.invoke(*args, effect="write")
        return {
            "reason": "synthetic_write_restriction",
            "request_outcome": "not_sent",
        }

    run.case(
        command,
        "native refusal classification",
        refusal,
        success_status="locally_blocked",
    )


def test_local_refusal_requires_native_failure_and_counts_as_skipped(run, monkeypatch):
    from xml.etree import ElementTree

    record_refusal(
        run,
        monkeypatch,
        "workers update",
        {
            "code": "validation_error",
            "details": {
                "id": 3,
                "reason": "synthetic_write_restriction",
                "phase": "preflight",
                "request_outcome": "not_sent",
            },
        },
    )
    report = verify_run(run.directory, SYNTHETIC_RESTRICTIONS)
    assert report["counts"]["passed"] == 1
    assert report["counts"]["locally_blocked"] == 1
    write_junit(run.directory, report)
    xml = ElementTree.parse(run.directory / "fresh-command-results.xml").getroot()
    assert int(xml.attrib["skipped"]) == len(xml.findall("testcase/skipped"))
    assert xml.find("testcase[@name='workers update']/skipped") is not None


def test_successful_invocation_cannot_be_reported_as_local_refusal(run):
    run.case(
        "models list",
        "invalid refusal claim",
        lambda: run.data("models", "list"),
        success_status="locally_blocked",
    )
    with pytest.raises(AssertionError, match="failed native invocation"):
        verify_run(run.directory, SYNTHETIC_RESTRICTIONS)


@pytest.mark.parametrize(
    "restrictions",
    [
        {"models update": "synthetic_write_restriction"},
        {},
    ],
    ids=["other-command-restricted", "production-default-empty"],
)
def test_unrestricted_command_cannot_be_claimed_as_local_refusal(
    run, monkeypatch, restrictions
):
    record_refusal(
        run,
        monkeypatch,
        "workers update",
        {
            "code": "validation_error",
            "details": {
                "id": 3,
                "reason": "synthetic_write_restriction",
                "request_outcome": "not_sent",
            },
        },
    )
    # Control: the same evidence is accepted when "workers update" is restricted,
    # so the failure below comes only from the restriction map.
    assert verify_run(run.directory, SYNTHETIC_RESTRICTIONS)["counts"] == {
        "passed": 1,
        "locally_blocked": 1,
        "not_run": len(CASES) - 2,
    }
    with pytest.raises(AssertionError, match="native local refusal"):
        if restrictions:
            verify_run(run.directory, restrictions)
        else:
            verify_run(run.directory)


@pytest.mark.parametrize(
    "error",
    [
        {
            "code": "remote_not_found",
            "details": {"status_code": 404, "request_outcome": "failed"},
        },
        {
            "code": "api_error",
            "details": {"status_code": 403, "request_outcome": "failed"},
        },
        {
            "code": "validation_error",
            "details": {
                "reason": "synthetic_write_restriction",
                "phase": "preflight",
                "request_outcome": "unknown",
            },
        },
        {
            "code": "validation_error",
            "details": {"reason": "synthetic_write_restriction"},
        },
        {
            "code": "validation_error",
            "details": {
                "reason": "other_restriction",
                "request_outcome": "not_sent",
            },
        },
        {
            "code": "validation_error",
            "details": {
                "reason": "synthetic_write_restriction",
                "phase": "preflight",
                "request_outcome": "not_sent",
                "status_code": 404,
            },
        },
        {
            "code": "validation_error",
            "details": {
                "id": 4,
                "reason": "synthetic_write_restriction",
                "request_outcome": "not_sent",
            },
        },
        {
            "code": "validation_error",
            "details": {
                "id": 0,
                "reason": "synthetic_write_restriction",
                "request_outcome": "not_sent",
            },
        },
        {
            "code": "validation_error",
            "details": {
                "id": True,
                "reason": "synthetic_write_restriction",
                "request_outcome": "not_sent",
            },
        },
    ],
)
def test_remote_or_unproven_error_cannot_be_claimed_as_local_refusal(
    run, monkeypatch, error
):
    record_refusal(run, monkeypatch, "workers update", error)
    with pytest.raises(AssertionError, match="native local refusal"):
        verify_run(run.directory, SYNTHETIC_RESTRICTIONS)


def test_payload_unknown_outcome_overrides_local_refusal_claim(run, monkeypatch):
    record_refusal(
        run,
        monkeypatch,
        "workers update",
        {
            "code": "validation_error",
            "details": {
                "id": 3,
                "reason": "synthetic_write_restriction",
                "request_outcome": "not_sent",
            },
        },
        data={"request_outcome": "unknown"},
    )
    with pytest.raises(AssertionError, match="native local refusal"):
        verify_run(run.directory, SYNTHETIC_RESTRICTIONS)


def test_local_refusal_cannot_hide_another_remote_failure(run, monkeypatch):
    from tests.live.fresh_cli_support import CommandFailed

    errors = iter(
        [
            {
                "code": "validation_error",
                "details": {
                    "id": 3,
                    "reason": "synthetic_write_restriction",
                    "phase": "preflight",
                    "request_outcome": "not_sent",
                },
            },
            {"code": "remote_not_found", "details": {"status_code": 404}},
        ]
    )
    args = ["workers", "update", "--id", "3", "--maintenance", "enabled", "--yes"]
    monkeypatch.setattr(
        run, "mutation_guard", lambda argv, effect: argv == args or pytest.fail(argv)
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args, 2, json.dumps({"ok": False, "errors": [next(errors)]}), ""
        ),
    )

    def refusal():
        for _ in range(2):
            with pytest.raises(CommandFailed):
                run.invoke(*args, effect="write")
        return {"reason": "synthetic_write_restriction"}

    run.case(
        "workers update",
        "mixed native errors",
        refusal,
        success_status="locally_blocked",
    )
    with pytest.raises(AssertionError, match="native local refusal"):
        verify_run(run.directory, SYNTHETIC_RESTRICTIONS)


def test_effect_cannot_be_omitted_to_bypass_write_guard(run):
    with pytest.raises(AssertionError, match="mislabeled"):
        run.data("workers", "update", "--id", "3", "--maintenance", "enabled", "--yes")


def test_neighboring_read_cannot_stand_in_for_its_write_case(run):
    assert not run.case(
        "models delete", "misleading", lambda: run.data("models", "list")
    )
    assert run.state["commands"]["models delete"]["status"] == "failed"


def test_later_success_cannot_erase_another_failed_scenario(run):
    def fails():
        run.data("models", "list")
        raise AssertionError("Wrong scope")

    run.case("models list", "different scenario fails", fails)
    run.case("models list", "later scenario passes", lambda: run.data("models", "list"))
    report = verify_run(run.directory)
    row = next(r for r in report["rows"] if r["command"] == "models list")
    assert row["status"] == "partial" and row["unresolved_failed_case_ids"] == [2]
    assert report["counts"].get("passed", 0) == 0


def test_fixture_correction_requires_a_fresh_matching_retest(run):
    def fails():
        run.data("models", "list")
        raise AssertionError("Fixture assertion wrong")

    run.case("models list", "fixture bug", fails)
    run.case(
        "models list",
        "fixed fixture fresh execution",
        lambda: run.data("models", "list"),
    )
    run.state["test_corrections"] = [
        {
            "command": "models list",
            "original_case": 2,
            "fresh_retest_case": 3,
            "reason": "Fixed fixture encoding, actual command re-executed",
        }
    ]
    run.persist()
    assert verify_run(run.directory)["counts"]["passed"] == 1
    run.state["test_corrections"][0]["fresh_retest_case"] = 1
    run.persist()
    with pytest.raises(AssertionError, match="correction"):
        verify_run(run.directory)


def test_unresolved_mutation_cannot_be_replayed(run):
    args = ["routes", "create", "--name", run.prefix + "-route", "--yes"]
    run.state["calls"].append({"id": 2, "argv": args, "status": "unknown"})
    with pytest.raises(AssertionError, match="unresolved"):
        run.data(*args, effect="write")
