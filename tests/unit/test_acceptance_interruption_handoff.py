"""Killed acceptance parents retain private stage facts, never automatic replay."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

from tests.live import deployment_acceptance as acceptance
from tests.unit import test_tuning_release_gate as gate_support
from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.deployment_cli_support import DeploymentService

pytestmark = pytest.mark.slow

gate = gate_support.gate
native_case = gate_support.native_case


@pytest.mark.parametrize("stop_before", ["models status", "models smoke"])
def test_killed_parent_preserves_received_identity_before_next_effect(
    tmp_path, stop_before
):
    with http_cli(tmp_path, DeploymentService()) as (service, cli, environment):
        plan = cli(
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--backend",
            "vllm",
            "--cluster-id",
            "1",
        )["data"]
        plan_file = save(tmp_path / "plan.json", plan)
        evidence = tmp_path / "acceptance.json"
        marker = tmp_path / "paused"
        driver = tmp_path / "driver.py"
        driver.write_text("""import json, os, signal, subprocess, sys
from pathlib import Path
from tests.live.deployment_acceptance import current_build, run_acceptance

plan_file, evidence, marker, stop_before = sys.argv[1:]
def invoke(*args, stdin_text=None):
    if " ".join(map(str, args[:2])) == stop_before:
        Path(marker).write_text("paused before next command")
        signal.pause()
    process = subprocess.run([sys.executable, "-B", "-m", "gpustack_ctl", *map(str,args), "--output", "json"], input=stdin_text, text=True, capture_output=True, timeout=30)
    return process.returncode, json.loads(process.stdout)
run_acceptance(invoke, json.loads(Path(plan_file).read_text()), source="local_path", environment={"server_url":os.environ["GPUSTACK_URL"],"organization_id":None}, observe_build=current_build, wait_timeout=2, wait_interval=0.01, evidence_path=Path(evidence))
""")
        root = Path(__file__).resolve().parents[2]
        env = {
            **environment,
            "PYTHONPATH": str(root) + os.pathsep + str(root / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        process = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(driver),
                plan_file,
                str(evidence),
                str(marker),
                stop_before,
            ],
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            # The smoke boundary requires several independent CLI interpreter starts.
            deadline = time.monotonic() + 120
            while (
                not marker.exists()
                and process.poll() is None
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            reached_pause = marker.exists()
        finally:
            # A timed-out driver may still have a CLI child holding its pipes open.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate(timeout=5)
        assert reached_pause, (stop_before, process.returncode, stdout, stderr)
        report = json.loads(evidence.read_text())
        assert report["passed"] is False
        assert report["handoff_required"] is True
        assert report["owned_resources"]["model_id"] == 101
        assert report["owned_resources"]["route_id"] == 201
        assert report["owned_resources"]["key_id"] == (
            401 if stop_before == "models smoke" else None
        )
        assert "private-created-inference-key" not in evidence.read_text()
        receipt = Path(report["apply_result_file"])
        assert json.loads(receipt.read_text())["data"]["model"]["id"] == 101
        assert receipt.stat().st_mode & 0o077 == evidence.stat().st_mode & 0o077 == 0
        assert len(service.models) == 1
        assert not any(r.method == "DELETE" for r in service.wire_calls)


def test_release_script_keeps_stage_evidence_outside_temporary_cleanup(gate, tmp_path):
    run, evidence = gate
    code, report, _ = run("--live")
    assert code == 0
    stage_file = Path(str(evidence) + ".stages.json")
    assert stage_file.exists()
    assert (
        json.loads(stage_file.read_text())["run_id"]
        == report["deployment_acceptance"]["run_id"]
    )


@pytest.mark.parametrize("when", ["before_create", "after_create"])
def test_failed_evidence_save_blocks_next_side_effect(tmp_path, monkeypatch, when):
    with http_cli(tmp_path, DeploymentService()) as (service, cli, environment):
        plan = cli(
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--backend",
            "vllm",
            "--cluster-id",
            "1",
        )["data"]
        evidence = tmp_path / "evidence.json"
        original = acceptance.save_evidence
        failing = False

        def save_evidence(path, report, **kwargs):
            nonlocal failing
            entries = report.get("operations") or [{}]
            entry = entries[-1]
            if entry.get("stage") == "apply" and entry.get("status") == (
                "intent" if when == "before_create" else "returned"
            ):
                failing = True
            if failing:
                raise OSError("simulated disk full")
            return original(path, report, **kwargs)

        def invoke_cli(*args, stdin_text=None):
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "gpustack_ctl",
                    *map(str, args),
                    "--output",
                    "json",
                ],
                env=environment,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return result.returncode, json.loads(result.stdout)

        monkeypatch.setattr(acceptance, "save_evidence", save_evidence)
        with pytest.raises(
            acceptance.AcceptanceFailure, match="evidence_persistence_failed"
        ):
            acceptance.run_acceptance(
                invoke_cli,
                plan,
                source="local_path",
                environment={
                    "server_url": environment["GPUSTACK_URL"],
                    "organization_id": None,
                },
                observe_build=acceptance.current_build,
                wait_timeout=2,
                wait_interval=0.01,
                evidence_path=evidence,
            )
        assert sum(
            r.method == "POST" and r.url.path == "/v2/models"
            for r in service.wire_calls
        ) == (0 if when == "before_create" else 1)
        assert sum(
            r.method == "POST" and r.url.path == "/v2/model-evaluations"
            for r in service.wire_calls
        ) == (1 if when == "before_create" else 2)
        assert not any(
            r.method == "POST"
            and r.url.path not in {"/v2/models", "/v2/model-evaluations"}
            for r in service.wire_calls
        )
        assert not any(r.method == "DELETE" for r in service.wire_calls)
        assert json.loads(evidence.read_text())["passed"] is False
        if when == "after_create":
            assert (
                json.loads(Path(str(evidence) + ".apply-result.json").read_text())[
                    "data"
                ]["model"]["id"]
                == 101
            )


def test_existing_stage_evidence_cannot_be_reused(gate):
    run, evidence = gate
    stage = Path(str(evidence) + ".stages.json")
    stage.write_text("preserve original")
    code, report, calls = run("--live")
    assert code == 2 and report is None and not calls
    assert stage.read_text() == "preserve original"
