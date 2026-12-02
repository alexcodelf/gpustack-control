"""Exercise live-test admission without credentials, network or real mutations."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.live import test_cli_live_smoke as live

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
KEY_FLAG = "GPUSTACK_LIVE_RUN_SCOPED_KEY"


@pytest.fixture
def shell_probe(tmp_path):
    record = tmp_path / "runner.json"
    runner = tmp_path / "fake-python"
    runner.write_text(
        f"#!{sys.executable}\n"
        "import json,os,sys\n"
        f"open({str(record)!r},'w').write(json.dumps({{'args':sys.argv[1:],'apply':os.environ.get('GPUSTACK_LIVE_RUN_DEPLOY_APPLY'),'key':os.environ.get('{KEY_FLAG}'),'route_key':os.environ.get('GPUSTACK_LIVE_RUN_ROUTE_KEY'),'readonly':os.environ.get('GPUSTACK_LIVE_READONLY')}}))\n"
    )
    runner.chmod(0o700)
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GPUSTACK_URL": "http://server.invalid",
        "GPUSTACK_API_KEY": "test-not-a-secret",
        "GPUSTACK_LIVE_PYTHON": str(runner),
        # A wrapper's default must not inherit earlier write admission.
        "GPUSTACK_LIVE_RUN_DEPLOY_APPLY": "1",
        KEY_FLAG: "1",
        "GPUSTACK_LIVE_RUN_ROUTE_KEY": "1",
    }

    def run(*args):
        result = subprocess.run(
            ["sh", str(ROOT / "scripts/run_live_smoke.sh"), *args],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result, json.loads(record.read_text()) if record.exists() else None

    return run


@pytest.mark.parametrize("flags", [[], ["--readonly"], ["--strict", "--readonly"]])
def test_default_selects_only_observations_and_clears_inherited_write_flags(
    shell_probe, flags
):
    result, record = shell_probe(*flags)
    assert result.returncode == 0, result.stderr
    assert record["apply"] is None and record["key"] is None
    names = [arg.rsplit(".", 1)[-1] for arg in record["args"] if ".test_" in arg]
    assert set(names) == {
        "test_access_show",
        "test_models_status",
        "test_models_logs",
        "test_readiness_environment_has_ready_route",
    }
    assert "tests.live.test_cli_live_smoke" not in record["args"]
    assert record["route_key"] is None and record["readonly"] == "1"


@pytest.mark.parametrize(
    "preset",
    [
        "--scoped-key",
        "--apply",
        "--hf-apply",
        "--modelscope-apply",
        "--local-path-apply",
        "--server-recheck-apply",
        "--isolated-writes",
        "--assess",
    ],
)
@pytest.mark.parametrize("readonly_first", [False, True])
def test_readonly_conflicts_with_mutation_modes_before_runner(
    shell_probe, preset, readonly_first
):
    flags = ["--readonly", preset] if readonly_first else [preset, "--readonly"]
    result, record = shell_probe(*flags)
    assert result.returncode != 0 and record is None
    assert "readonly" in result.stderr.lower()


@pytest.mark.parametrize(
    "flags",
    [
        ["--capability-check", "--scoped-key"],
        ["--scoped-key", "--readiness-check"],
        ["--readonly", "--capability-check"],
        ["--catalog-capability", "--readonly"],
    ],
)
def test_ambiguous_or_active_readonly_presets_fail_before_runner(shell_probe, flags):
    result, record = shell_probe(*flags)
    assert result.returncode != 0 and record is None


@pytest.mark.parametrize(
    "command",
    [
        ("deploy", "plan"),
        ("deploy", "evaluate"),
        ("access", "create"),
        ("models", "smoke"),
        ("routes", "delete"),
    ],
)
def test_readonly_harness_rejects_active_commands_before_subprocess(
    monkeypatch, command
):
    monkeypatch.setenv("GPUSTACK_LIVE_READONLY", "1")
    monkeypatch.setenv("GPUSTACK_LIVE_STRICT", "1")
    process = Mock(side_effect=AssertionError("unexpected subprocess"))
    monkeypatch.setattr(live.subprocess, "run", process)
    case = live.LiveCLISmokeTests("runTest")
    with pytest.raises(AssertionError, match="Readonly"):
        case._invoke_cli(*command)
    process.assert_not_called()


def test_assessment_mode_accepts_custom_plans_without_deployment(shell_probe):
    target = (
        "tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_deploy_plan_local_path"
    )
    result, record = shell_probe("--assess", "--", target)
    assert result.returncode == 0 and target in record["args"]
    assert record["apply"] is None and record["key"] is None


def test_apply_defaults_do_not_select_separately_gated_key_tests(shell_probe):
    result, record = shell_probe("--apply")
    assert result.returncode == 0 and record["apply"] == "1"
    names = [arg for arg in record["args"] if ".test_" in arg]
    assert len(names) == 4 and all(".test_deploy_apply_" in name for name in names)


def test_isolated_route_key_test_requires_opt_in_before_any_cli_call(monkeypatch):
    monkeypatch.delenv("GPUSTACK_LIVE_RUN_ROUTE_KEY", raising=False)
    monkeypatch.setenv("GPUSTACK_LIVE_STRICT", "1")
    case = live.LiveCLISmokeTests("runTest")
    case._invoke_cli = Mock(side_effect=AssertionError("unexpected CLI"))
    with pytest.raises(AssertionError, match="GPUSTACK_LIVE_RUN_ROUTE_KEY"):
        case.test_isolated_route_key_lifecycle()
    case._invoke_cli.assert_not_called()


def test_isolated_preset_admits_only_the_route_key_case(shell_probe):
    result, record = shell_probe("--isolated-writes")
    assert result.returncode == 0
    assert record["route_key"] == "1" and record["readonly"] is None
    assert record["apply"] is None and record["key"] is None
    assert any(
        arg.endswith("test_isolated_route_key_lifecycle") for arg in record["args"]
    )


@pytest.mark.parametrize("flags", [["--assess", "--apply"], ["--apply", "--assess"]])
def test_assessment_and_deployment_modes_do_not_override_each_other(shell_probe, flags):
    result, record = shell_probe(*flags)
    assert result.returncode != 0 and record is None


def test_capability_preset_does_not_create_keys(shell_probe):
    result, record = shell_probe("--capability-check")
    assert result.returncode == 0, result.stderr
    assert record["apply"] is None and record["key"] is None
    assert not any("test_access_create" in arg for arg in record["args"])
    assert any(
        "test_catalog_cluster_scoped_specs_capability" in arg for arg in record["args"]
    )


def test_explicit_key_preset_admits_keys_but_not_deployment(shell_probe):
    result, record = shell_probe("--scoped-key")
    assert result.returncode == 0, result.stderr
    assert record["key"] == "1" and record["apply"] is None


def test_custom_module_still_clears_inherited_key_permission(shell_probe):
    result, record = shell_probe("--readonly", "--", "tests.live.test_cli_live_smoke")
    assert result.returncode == 0, result.stderr
    assert record["apply"] is None and record["key"] is None


@pytest.mark.parametrize("strict", [False, True])
def test_direct_key_test_without_admission_stops_before_any_observation(
    monkeypatch, strict
):
    monkeypatch.delenv(KEY_FLAG, raising=False)
    monkeypatch.setenv("GPUSTACK_LIVE_STRICT", "1" if strict else "0")
    case = live.LiveCLISmokeTests("runTest")
    case._require_live_route = Mock(
        side_effect=AssertionError("unexpected observation")
    )
    with pytest.raises(AssertionError if strict else unittest.SkipTest, match=KEY_FLAG):
        case.test_access_create_scoped_key_and_cleanup()
    case._require_live_route.assert_not_called()


def test_direct_key_test_with_explicit_admission_reaches_target_check(monkeypatch):
    monkeypatch.setenv(KEY_FLAG, "1")
    case = live.LiveCLISmokeTests("runTest")
    case._require_live_route = Mock(side_effect=RuntimeError("target admission"))
    with pytest.raises(RuntimeError, match="target admission"):
        case.test_access_create_scoped_key_and_cleanup()
