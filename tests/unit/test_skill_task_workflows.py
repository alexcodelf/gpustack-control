"""Task-routed Skill use through local CLI processes; not independent Agent QA."""

import json
import shutil
from pathlib import Path

import pytest

from tests.unit.cli_runtime_support import http_cli
from tests.unit.deployment_cli_support import AssessedDeploymentService

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]


def _installed_guides(tmp_path):
    copied = tmp_path / ".agents/skills/gpustack-model-ops"
    shutil.copytree(ROOT / "skills/gpustack-model-ops", copied)
    entry = (copied / "SKILL.md").read_text()
    assert "[deployment.md](references/deployment.md)" in entry
    assert "[models-and-logs.md](references/models-and-logs.md)" in entry
    deploy = (copied / "references/deployment.md").read_text()
    assert "data.blockers" in deploy
    assert "Never automatically retry `deploy apply`." in deploy
    return copied


def _plan(cli):
    return cli(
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
        "--no-input",
    )


def test_copied_skill_plan_apply_access_and_receipt(tmp_path, monkeypatch):
    _installed_guides(tmp_path)
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        plan = _plan(cli)
        assert plan["data"]["status"] == "ready" and not plan["data"]["blockers"]
        applied = cli(
            "deploy",
            "apply",
            "-f",
            plan["meta"]["plan_file"],
            "--confirm",
            "--wait",
            "--wait-timeout",
            "1",
            "--wait-interval",
            "0.01",
            "--no-input",
        )
        view = applied["meta"]["follow_up"]
        assert view["target"]["model_id"] == 101
        assert view["target"]["route_id"] == 201
        assert view["request_outcome"] == "succeeded"
        access = cli("access", "show", applied["data"]["route"]["name"], "--no-input")
        assert access["data"]["route"]["identity_verified"] is True
        receipt = Path(applied["meta"]["result_file"])
        assert (
            json.loads(receipt.read_text())["meta"]["follow_up"]["target"]
            == view["target"]
        )
        assert (
            len(
                [
                    r
                    for r in service.wire_calls
                    if r.method == "POST" and r.url.path == "/v2/models"
                ]
            )
            == 1
        )
        assert not any(r.url.path.startswith("/v1") for r in service.wire_calls)


def test_copied_skill_rejects_blocked_plan_without_creation(tmp_path, monkeypatch):
    _installed_guides(tmp_path)
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path, AssessedDeploymentService(compatible=False)) as (
        service,
        cli,
        _,
    ):
        plan = _plan(cli)
        assert plan["ok"] is True and plan["data"]["status"] == "blocked"
        assert plan["meta"]["follow_up"]["reason"] == "server_evaluation_incompatible"
        assert plan["meta"]["follow_up"]["actions"] == []
        denied = cli(
            "deploy", "apply", "-f", plan["meta"]["plan_file"], "--confirm", expected=6
        )
        assert denied["ok"] is False
        assert not any(
            r.method == "POST" and r.url.path == "/v2/models"
            for r in service.wire_calls
        )


def test_copied_skill_unknown_creation_keeps_read_only_handoff(tmp_path, monkeypatch):
    copied = _installed_guides(tmp_path)
    assert (
        "never replay the uncertain mutation"
        in (copied / "SKILL.md").read_text().lower()
    )
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    service = AssessedDeploymentService()
    service.lose_creation = True
    with http_cli(tmp_path, service) as (_, cli, _):
        plan = _plan(cli)
        unknown = cli(
            "deploy", "apply", "-f", plan["meta"]["plan_file"], "--confirm", expected=4
        )
        view = unknown["meta"]["follow_up"]
        assert view["request_outcome"] == "unknown"
        assert view["actions"] and all(
            action["effect"] == "read" for action in view["actions"]
        )
        assert view["artifacts"]
        assert (
            len(
                [
                    r
                    for r in service.wire_calls
                    if r.method == "POST" and r.url.path == "/v2/models"
                ]
            )
            == 1
        )
        assert not any(r.method in {"PUT", "DELETE"} for r in service.wire_calls)


def test_hardware_agnostic_deployment_skill_runs_from_a_copy(tmp_path):
    import subprocess
    import sys

    copied = tmp_path / ".agents/skills/gpustack-model-ops"
    shutil.copytree(ROOT / "skills/gpustack-model-ops", copied)
    check = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/verify_skills.py"),
            "--directory",
            str(copied),
        ],
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    manifest = json.loads(check.stdout)["skills"][0]
    assert manifest["entry_characters"] < 9000
    assert manifest["max_hop_depth"] == 1
    assert set(manifest["files"]) == {
        "SKILL.md",
        "assets/candidate-record.md",
        "assets/deployment-record.md",
        "assets/handoff-record.md",
        "references/access.md",
        "references/api-boundary.md",
        "references/cli-commands.md",
        "references/deployment.md",
        "references/engines.md",
        "references/execution.md",
        "references/hardware-and-network.md",
        "references/installation.md",
        "references/live-validation.md",
        "references/maintenance.md",
        "references/models-and-logs.md",
        "references/tuning.md",
    }
    text = (copied / "references/models-and-logs.md").read_text()
    for reason in (
        "model_files_downloading",
        "runner_image_pull_failed",
        "runtime_bind_address_unavailable",
        "distributed_store_unreachable",
        "runtime_readiness_not_reported",
        "scheduler_no_suitable_workers",
    ):
        assert reason in text
    assert (
        "Do not start from a copied parameter set."
        in (copied / "references/hardware-and-network.md").read_text()
    )
