"""The source gate must select the same CLI that its build probe fingerprints."""

from __future__ import annotations

import json

import pytest

from tests.live import test_cli_live_smoke as live_smoke


@pytest.mark.parametrize("mode", ["release", "source_apply"])
def test_source_acceptance_pins_python_even_when_path_has_another_cli(
    monkeypatch, mode
):
    case = live_smoke.LiveCLISmokeTests
    monkeypatch.setattr(case, "python", "/reviewed/python", raising=False)
    monkeypatch.delenv("GPUSTACK_LIVE_CLI_BIN", raising=False)
    monkeypatch.delenv("GPUSTACK_ACCEPTANCE_BUILD", raising=False)
    monkeypatch.delenv("GPUSTACK_LIVE_RUN_DEPLOY_APPLY", raising=False)
    if mode == "release":
        monkeypatch.setenv(
            "GPUSTACK_ACCEPTANCE_BUILD", json.dumps({"source_digest": "a" * 64})
        )
    else:
        monkeypatch.setenv("GPUSTACK_LIVE_RUN_DEPLOY_APPLY", "1")
    monkeypatch.setattr(
        "tests.live.test_cli_live_smoke.shutil.which", lambda name: "/other/gpustackctl"
    )
    monkeypatch.setattr(
        "tests.live.test_cli_live_smoke.os.path.isfile", lambda path: True
    )
    monkeypatch.setattr("tests.live.test_cli_live_smoke.os.access", lambda *args: True)
    assert case._resolve_cli_command() == ["/reviewed/python", "-m", "gpustack_ctl"]


def test_release_rejects_custom_binary_instead_of_mislabeling_its_build(monkeypatch):
    case = live_smoke.LiveCLISmokeTests
    monkeypatch.setattr(case, "python", "/reviewed/python", raising=False)
    monkeypatch.setenv("GPUSTACK_ACCEPTANCE_BUILD", "{}")
    monkeypatch.setenv("GPUSTACK_LIVE_CLI_BIN", "/custom/gpustackctl")
    monkeypatch.setattr(
        "tests.live.test_cli_live_smoke.os.path.isfile", lambda path: True
    )
    monkeypatch.setattr("tests.live.test_cli_live_smoke.os.access", lambda *args: True)
    with pytest.raises(AssertionError, match="GPUSTACK_LIVE_CLI_BIN"):
        case._resolve_cli_command()


def test_read_only_checks_keep_explicit_custom_binary(monkeypatch, tmp_path):
    case = live_smoke.LiveCLISmokeTests
    monkeypatch.setattr(case, "python", "/reviewed/python", raising=False)
    monkeypatch.delenv("GPUSTACK_ACCEPTANCE_BUILD", raising=False)
    monkeypatch.delenv("GPUSTACK_LIVE_RUN_DEPLOY_APPLY", raising=False)
    binary = tmp_path / "gpustackctl"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o700)
    monkeypatch.setenv("GPUSTACK_LIVE_CLI_BIN", str(binary))
    assert case._resolve_cli_command() == [str(binary)]
