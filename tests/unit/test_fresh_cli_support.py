"""The fresh live suite must not manufacture coverage or mutate shared fixtures."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.live.fresh_cli_cases import infrastructure_boundaries
from tests.live.fresh_cli_support import (
    INFERENCE_COMMANDS,
    RETAINED_WRITE_COMMANDS,
    Blocked,
    CommandFailed,
    FreshRun,
    command_names,
    dotenv_values,
    inferred_effect,
)

pytestmark = pytest.mark.slow


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".env").write_text(
        "GPUSTACK_URL=http://test.invalid\nGPUSTACK_API_KEY=unit-secret\n"
    )
    directory = tmp_path / "evidence"
    directory.mkdir(mode=0o700)
    return FreshRun(root, directory, tmp_path / "bin/gpustackctl")


def test_new_run_has_no_inherited_passes(run):
    assert run.state["history_reused"] is False
    assert len(run.state["commands"]) >= 60
    assert all(row["status"] == "not_run" for row in run.state["commands"].values())


def test_empty_case_cannot_claim_a_pass(run):
    assert run.case("models list", "empty", lambda: {"ok": True}) is False
    assert run.state["commands"]["models list"]["status"] == "failed"


def test_unavailable_fixture_is_blocked_not_successful(run):
    run.block("workers update", "no disposable worker")
    assert run.state["commands"]["workers update"]["status"] == "blocked"
    assert not run.state["calls"]


def test_infrastructure_update_acceptance_is_blocked_on_shared_fixtures(run):
    infrastructure_boundaries(run)
    assert run.state["commands"]["workers update"]["status"] == "blocked"
    assert not run.state["calls"]
    assert "disposable Worker" in json.dumps(run.state["cases"])


def test_cannot_register_preexisting_resource_as_owned(run):
    run.state["facts"]["baseline_ids"] = {"models": [1]}
    with pytest.raises(AssertionError, match="existed"):
        run.remember("models", "test", {"id": 1, "name": run.prefix + "-model"})


@pytest.mark.parametrize("group", ["workers", "clusters"])
def test_shared_infrastructure_write_never_starts_process(run, monkeypatch, group):
    def forbidden(*args, **kwargs):
        raise AssertionError("process should not start")

    monkeypatch.setattr(subprocess, "run", forbidden)
    with pytest.raises(AssertionError, match="Shared infrastructure"):
        run.data(group, "update", "--id", "1", "--yes", effect="write")
    assert not run.state["calls"]


def test_unowned_model_write_is_rejected(run):
    with pytest.raises(AssertionError, match="not created"):
        run.data("models", "stop", "--id", "1", "--yes", effect="write")


def test_inference_on_existing_route_is_rejected(run):
    with pytest.raises(AssertionError, match="run-owned"):
        run.data("models", "smoke", "--route", "existing", effect="inference")


def test_unknown_process_result_is_journaled_and_not_retried(run, monkeypatch):
    calls = []

    def timed_out(*args, **kwargs):
        calls.append(args)
        raise subprocess.TimeoutExpired("cli", 1)

    monkeypatch.setattr(subprocess, "run", timed_out)
    with pytest.raises(subprocess.TimeoutExpired):
        run.data("models", "list")
    assert len(calls) == 1
    assert run.state["calls"][0]["status"] == "unknown"


def test_nonzero_is_not_overruled_by_ok_and_raw_failure_is_retained(run, monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a, 1, json.dumps({"ok": True, "data": {}, "errors": []}), ""
        ),
    )
    with pytest.raises(CommandFailed):
        run.data("models", "list")
    saved = json.loads((run.directory / "calls/001.json").read_text())
    assert saved["exit_code"] == 1


def test_case_captures_its_fresh_calls_and_check_result(run, monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a, 0, json.dumps({"ok": True, "data": {"models": []}}), ""
        ),
    )
    assert run.case("models list", "actual call", lambda: run.data("models", "list"))
    assert run.state["cases"][0]["call_ids"] == [1]


def test_secret_redaction_and_private_evidence(run):
    run.save(
        "secret-check.json", {"value": "unit-secret", "nested": "prefix unit-secret"}
    )
    path = run.directory / "secret-check.json"
    assert "unit-secret" not in path.read_text()
    assert path.stat().st_mode & 0o077 == 0


def test_dotenv_does_not_execute_substitutions(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "GPUSTACK_URL=http://test.invalid\nGPUSTACK_API_KEY=$(echo danger)\n"
    )
    with pytest.raises(ValueError):
        dotenv_values(path)


def test_missing_owned_resource_has_explicit_blocker(run):
    with pytest.raises(Blocked):
        run.owned("models", "test")


def make_plain_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: str
) -> FreshRun:
    root = tmp_path / "project"
    root.mkdir()
    (root / ".env").write_text(
        "GPUSTACK_URL=http://server.invalid\nGPUSTACK_API_KEY=test-management-key\n"
    )
    cli = tmp_path / "fake-cli"
    cli.write_text(f"#!{sys.executable}\nprint({output!r})\n")
    cli.chmod(0o700)
    return FreshRun(root, tmp_path / "private-run", cli)


def test_plain_invocation_can_omit_json_globals(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    run = make_plain_run(tmp_path, monkeypatch, "list\nstatus")
    payload = run.invoke(
        "completion",
        "--shell",
        "words",
        "--",
        "models",
        "",
        plain=True,
        append_globals=False,
    )
    assert payload == {"ok": True, "stdout": "list\nstatus\n", "stderr": ""}
    assert run.state["calls"][0]["argv"] == [
        "completion",
        "--shell",
        "words",
        "--",
        "models",
        "",
    ]


def test_existing_model_write_requires_an_explicit_allowlist(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("GPUSTACK_LIVE_ALLOW_EXISTING_MODEL_IDS", "93")
    run = make_plain_run(tmp_path, monkeypatch, "{}")
    assert run.existing_model_write_ids == {93}
    run.mutation_guard(["models", "update", "--id", "93"], "write")
    with pytest.raises(AssertionError, match="not created by this run"):
        run.mutation_guard(["models", "update", "--id", "94"], "write")


def test_existing_route_inference_requires_an_explicit_allowlist(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("GPUSTACK_LIVE_ALLOW_EXISTING_ROUTE_NAMES", "alpha,beta")
    run = make_plain_run(tmp_path, monkeypatch, "{}")
    assert run.existing_inference_route_names == {"alpha", "beta"}
    run.mutation_guard(["models", "smoke", "--route", "alpha"], "inference")
    with pytest.raises(AssertionError, match="explicitly allowlisted route"):
        run.mutation_guard(["models", "smoke", "--route", "gamma"], "inference")


# Surface entries with kind "mixed" bundle reads and writes, so each command is
# resolved here explicitly.
MIXED_COMMAND_EFFECTS = {
    "deploy": "write",
    "deploy plan": "read",
    "access create": "write",
    "access show": "read",
    "workers list": "read",
    "workers get": "read",
    "workers update": "write",
    "models rollout apply": "write",
}


def surface_command_kinds() -> dict[str, str]:
    from gpustack_ctl.core.api_surface import (
        _expand_surface_entry_commands,
        public_api_surface,
    )

    return {
        command: entry["kind"]
        for entry in public_api_surface()["entries"]
        for command in _expand_surface_entry_commands(entry["command"])
    }


def test_write_and_inference_sets_match_public_surface_and_parser():
    from gpustack_ctl.cli import build_parser

    parser_commands = set(command_names(build_parser()))
    assert parser_commands >= RETAINED_WRITE_COMMANDS
    assert parser_commands >= INFERENCE_COMMANDS
    kinds = surface_command_kinds()
    assert set(MIXED_COMMAND_EFFECTS) == {
        command for command, kind in kinds.items() if kind == "mixed"
    }
    expected_writes = {
        command for command, kind in kinds.items() if kind == "write"
    } | {
        command
        for command, effect in MIXED_COMMAND_EFFECTS.items()
        if effect == "write"
    }
    assert expected_writes == RETAINED_WRITE_COMMANDS
    assert {
        command for command, kind in kinds.items() if kind == "inference"
    } == INFERENCE_COMMANDS


def test_every_parser_command_has_the_surface_effect():
    from gpustack_ctl.cli import build_parser

    kinds = surface_command_kinds()
    for command in command_names(build_parser()):
        kind = MIXED_COMMAND_EFFECTS.get(command, kinds.get(command, "read"))
        expected = kind if kind in {"write", "inference"} else "read"
        assert inferred_effect([*command.split(), "--id", "1"]) == expected, command


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["clusters", "access", "1"], "read"),
        (["clusters", "topology", "1"], "read"),
        (["deploy", "--model", "qwen"], "write"),
        (["deploy", "plan", "--model-id", "1"], "read"),
        (["deploy", "evaluate", "--body-file", "eval.json"], "read"),
        (["deploy", "apply", "--plan-file", "p.json"], "write"),
        (["clusters", "get", "--id", "1"], "read"),
        (["routes", "policy", "get", "--id", "1"], "read"),
        (["routes", "policy", "set", "--id", "1"], "write"),
        (["models", "file-reset", "--id", "7", "--yes"], "write"),
        (["models", "restart", "--id", "7", "--yes"], "write"),
        (["models", "file-get", "--id", "7"], "read"),
        (["models", "runtime", "verify", "--plan-file", "p"], "inference"),
        (["models", "runtime", "observe", "--id", "7"], "read"),
    ],
)
def test_inferred_effect_classifies_retained_commands(args, expected):
    assert inferred_effect(args) == expected


@pytest.mark.parametrize("subcommand", ["access", "topology"])
def test_cluster_reads_run_without_write_label(run, monkeypatch, subcommand):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a, 0, json.dumps({"ok": True, "data": {"id": 1}}), ""
        ),
    )
    assert run.data("clusters", subcommand, "1") == {"id": 1}
    assert run.state["calls"][0]["effect"] == "read"


@pytest.mark.parametrize("subcommand", ["file-reset", "restart"])
def test_model_writes_cannot_be_mislabeled_as_reads(run, monkeypatch, subcommand):
    def forbidden(*args, **kwargs):
        raise AssertionError("process should not start")

    monkeypatch.setattr(subprocess, "run", forbidden)
    with pytest.raises(AssertionError, match="mislabeled"):
        run.data("models", subcommand, "--id", "7", "--yes")
    assert not run.state["calls"]


def test_model_restart_requires_an_owned_model(run):
    run.state["owned"]["models"] = {"model": {"id": 5}}
    run.mutation_guard(["models", "restart", "--id", "5", "--yes"], "write")
    with pytest.raises(AssertionError, match="not created by this run"):
        run.mutation_guard(["models", "restart", "--id", "6", "--yes"], "write")
    with pytest.raises(AssertionError, match="Unreviewed mutation form"):
        run.mutation_guard(["models", "restart", "--name", "shared", "--yes"], "write")


def test_model_file_reset_requires_an_owned_model_file(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_LIVE_ALLOW_EXISTING_MODEL_IDS", "7")
    run = make_plain_run(tmp_path, monkeypatch, "{}")
    run.state["owned"]["models"] = {"model": {"id": 8}}
    run.state["owned"]["model_files"] = {
        "file": {"id": 11},
        "gone": {"id": 12, "deleted": True},
    }
    run.mutation_guard(["models", "file-reset", "--id", "11", "--yes"], "write")
    # Model-ID allowlists and owned models do not cover model-file IDs.
    for identifier in ("7", "8", "12"):
        with pytest.raises(AssertionError, match="Model file was not created"):
            run.mutation_guard(
                ["models", "file-reset", "--id", identifier, "--yes"], "write"
            )
    with pytest.raises(AssertionError, match="must name a run-owned file"):
        run.mutation_guard(["models", "file-reset", "11", "--yes"], "write")


@pytest.mark.parametrize(
    "args",
    [
        ["backends", "create", "--payload-file", "missing.json"],
        ["route-targets", "create", "--route-id", "1", "--model-id", "1"],
        ["backends", "update", "--id", "1"],
    ],
)
def test_pruned_mutation_forms_are_not_reviewed(run, args):
    run.state["owned"]["routes"] = {"route": {"id": 1}}
    run.state["owned"]["models"] = {"model": {"id": 1}}
    with pytest.raises(AssertionError, match="Unreviewed mutation form"):
        run.mutation_guard(args, "write")
