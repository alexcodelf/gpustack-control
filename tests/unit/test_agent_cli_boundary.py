"""Agent choices stay explicit; the CLI returns deterministic plans and evidence."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.cli_runtime_support import http_cli
from tests.unit.test_cli_contracts import (
    IntegratedFakeClient,
    _build_model_metadata,
    invoke_cli,
)

pytestmark = pytest.mark.slow


def test_tuning_accounting_is_not_a_cli_command(tmp_path):
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GPUSTACK_")}
    environment["XDG_CONFIG_HOME"] = str(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "gpustack_ctl",
            "models",
            "tuning-session",
            "--help",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("backend", [None, "vllm", "sglang"])
def test_server_assessment_never_invents_an_unspecified_backend(backend):
    client = IntegratedFakeClient()
    metadata = _build_model_metadata()
    metadata.backend_candidates = ["vllm", "sglang"]
    args = [
        "deploy",
        "plan",
        "--source",
        "huggingface",
        "--model",
        "Qwen/Qwen3-8B",
        "--cluster-id",
        "1",
    ]
    if backend is not None:
        args.extend(["--backend", backend])
    code, result = invoke_cli(args, client=client, metadata=metadata)
    assert code == 0, result
    expected_backend = {"vllm": "vLLM", "sglang": "SGLang"}.get(backend)
    assert result["data"]["reviewed_spec"].get("backend") == expected_backend
    assert result["data"]["status"] == ("ready" if backend else "blocked")
    assert result["data"]["evaluation"]["status"] == "compatible"
    assert "planning_preference" not in result["data"]
    assert not client.created_models and not client.api_keys_data


@pytest.mark.parametrize(
    "action", ["init", "show", "run", "reconcile", "resume", "compare"]
)
def test_removed_experiment_command_rejects_without_touching_saved_records(
    tmp_path, action
):
    record = tmp_path / "record.json"
    record.write_text('{"historical":true}\n')
    original = record.read_bytes()
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GPUSTACK_")}
    environment["XDG_CONFIG_HOME"] = str(tmp_path)
    root = Path(__file__).resolve().parents[2]
    environment["PYTHONPATH"] = str(root / "src")
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "gpustack_ctl",
            "models",
            "experiment",
            action,
            "--session-file",
            str(record),
            "--output",
            "json",
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )
    payload = json.loads(result.stdout)
    assert result.returncode == 2 and payload["ok"] is False
    assert payload["errors"][0]["code"] == "argument_error"
    assert record.read_bytes() == original
    assert not Path(str(record) + ".lock").exists()


def test_capability_manifest_no_longer_advertises_experiment():
    client = IntegratedFakeClient()
    code, result = invoke_cli(["capabilities"], client=client)
    assert code == 0, result
    assert "models experiment" not in json.dumps(result)
    assert "models runtime observe" in json.dumps(result)
    assert "models restore-verify" in json.dumps(result)


def test_standalone_measurement_uses_cli_without_an_experiment_session(tmp_path):
    with http_cli(tmp_path) as (service, cli, _):
        status = cli("models", "status", "--id", 10)
        assert status["data"]["model"]["id"] == 10
        snapshot = tmp_path / "baseline.json"
        cli("models", "snapshot", "create", "--route", "demo", "--save-to", snapshot)
        smoke = cli(
            "models", "smoke", "--route", "demo", "--max-tokens", 16, "--timeout", 5
        )
        assert smoke["data"]["smoke_success"] is True
        prompts = tmp_path / "prompts.txt"
        prompts.write_text("Reply OK.\n", encoding="utf-8")
        measured = cli(
            "models",
            "benchmark",
            "--route",
            "demo",
            "--prompts-file",
            prompts,
            "--iterations",
            1,
            "--concurrency",
            1,
            "--warmup",
            0,
            "--max-tokens",
            16,
            "--max-duration",
            10,
            "--timeout",
            5,
        )
        assert measured["data"]["counts"]["sent"] == 1
        assert measured["data"]["counts"]["succeeded"] == 1
        assert sum(r.method == "POST" for r in service.calls) == 2
        assert not any(r.method in {"PUT", "DELETE"} for r in service.calls)
        assert not (tmp_path / "session.json").exists()
