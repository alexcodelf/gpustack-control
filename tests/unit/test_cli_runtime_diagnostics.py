"""Empty child output must still identify an abnormal CLI termination."""

from __future__ import annotations

import platform
import signal
import subprocess
from types import SimpleNamespace

import pytest

from tests.unit import cli_runtime_support


def test_missing_installed_entry_does_not_fall_back_to_source(tmp_path, monkeypatch):
    missing = tmp_path / "absent-installed-gpustackctl"
    monkeypatch.setenv("GPUSTACK_TEST_CLI_BIN", str(missing))
    with cli_runtime_support.http_cli(tmp_path) as (service, cli, environment):
        assert "PYTHONPATH" not in environment
        assert "PYTHONHOME" not in environment
        with pytest.raises(FileNotFoundError) as failure:
            cli("models", "wait", "--id", "61", "--wait-timeout", "0")
    assert failure.value.filename == str(missing)
    assert service.wire_calls == []


@pytest.mark.parametrize(
    ("returncode", "termination"),
    [(-signal.SIGALRM, "SIGALRM"), (1, "no signal")],
)
def test_empty_output_failure_keeps_termination_evidence(
    tmp_path, monkeypatch, returncode, termination
):
    calls = []

    def run(command, **kwargs):
        calls.append(kwargs)
        return subprocess.CompletedProcess(command, returncode, "", "")

    monkeypatch.setattr(cli_runtime_support, "subprocess", SimpleNamespace(run=run))
    with cli_runtime_support.http_cli(tmp_path) as (_, cli, _):
        with pytest.raises(AssertionError) as failure:
            cli("deploy", "evaluate", expected=4)

    message = str(failure.value)
    assert f"expected 4, got {returncode}" in message
    assert termination in message
    assert f"runner_python={platform.python_version()}" in message
    assert f"platform={platform.platform()}" in message
    assert "entry=" in message
    assert "stdout=''; stderr=''" in message
    assert "management-test" not in message
    assert "scoped-test" not in message
    assert len(calls) == 1
    assert calls[0]["env"]["PYTHONFAULTHANDLER"] == "1"
