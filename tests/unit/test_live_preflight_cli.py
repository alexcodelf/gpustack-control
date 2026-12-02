"""The live runner observes Server through the selected public CLI, not raw HTTP."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from tests.live import test_cli_live_smoke as live_smoke
from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.test_tls_trust_cli import certificates as certificates
from tests.unit.test_tls_trust_cli import tls_cli

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]


class PreflightService(RuntimeService):
    def __init__(self, *, denied=False):
        super().__init__()
        self.denied = denied

    def handler(self, request):
        if request.url.path == "/v2/clusters":
            if self.denied:
                return httpx.Response(403, json={"message": "not allowed"})
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "test"}],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
            )
        return super().handler(request)


def live_runner(tmp_path, environment, *, binary=None, relative_binary=False):
    calls = tmp_path / "cli-calls.jsonl"
    if binary is None:
        binary = tmp_path / "selected-gpustackctl"
        binary.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            f"with open({str(calls)!r}, 'a') as stream:\n"
            "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "os.execv(sys.executable, [sys.executable, '-B', '-m', 'gpustack_ctl', *sys.argv[1:]])\n"
        )
        binary.chmod(0o700)
    env = {
        k: v
        for k, v in environment.items()
        if not k.startswith(("GPUSTACK_LIVE_", "GPUSTACK_ACCEPTANCE_"))
    }
    env.update(
        GPUSTACK_LIVE_CLI_BIN=("./" + os.path.relpath(binary, tmp_path))
        if relative_binary
        else str(binary),
        GPUSTACK_LIVE_PYTHON=sys.executable,
        GPUSTACK_LIVE_ROUTE="demo",
        RUN_GPUSTACK_LIVE="1",
    )
    # A separate cwd ensures no developer .env is read by the real shell script.
    result = subprocess.run(
        [
            "sh",
            str(ROOT / "scripts/run_live_smoke.sh"),
            "--strict",
            "--",
            "tests.live.test_cli_live_smoke.LiveCLISmokeTests.test_models_status",
            "-v",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    commands = (
        [json.loads(line) for line in calls.read_text().splitlines()]
        if calls.exists()
        else []
    )
    assert "management-test" not in result.stdout + result.stderr
    return result, commands


def test_live_preflight_and_status_use_the_same_selected_cli(tmp_path):
    with http_cli(tmp_path, PreflightService(), base_path="/gpu") as (
        service,
        _,
        environment,
    ):
        environment["PYTHONPATH"] = str(ROOT) + ":" + environment["PYTHONPATH"]
        result, commands = live_runner(tmp_path, environment)
        assert result.returncode == 0, result.stdout + result.stderr
        assert [command[:2] for command in commands] == [
            ["clusters", "list"],
            ["models", "status"],
            ["routes", "list"],
        ]
        assert commands[-1][2:4] == ["--search", "demo"]
        assert commands[0][-2:] == ["--output", "json"]
        assert all(request.method == "GET" for request in service.wire_calls)
        assert all(
            "python-httpx" in request.headers.get("user-agent", "")
            for request in service.wire_calls
        )


def test_relative_selected_binary_stays_bound_when_the_cli_working_directory_changes(
    tmp_path,
):
    with http_cli(tmp_path, PreflightService()) as (service, _, environment):
        environment["PYTHONPATH"] = str(ROOT) + ":" + environment["PYTHONPATH"]
        result, commands = live_runner(tmp_path, environment, relative_binary=True)
        assert result.returncode == 0, result.stdout + result.stderr
        assert [command[:2] for command in commands] == [
            ["clusters", "list"],
            ["models", "status"],
            ["routes", "list"],
        ]
        assert commands[-1][2:4] == ["--search", "demo"]
        assert all(request.method == "GET" for request in service.wire_calls)


def test_denied_preflight_does_not_switch_transport_or_run_the_test(tmp_path):
    with http_cli(tmp_path, PreflightService(denied=True)) as (service, _, environment):
        environment["PYTHONPATH"] = str(ROOT) + ":" + environment["PYTHONPATH"]
        result, commands = live_runner(tmp_path, environment)
        assert result.returncode != 0
        assert [command[:2] for command in commands] == [["clusters", "list"]]
        assert len(service.wire_calls) == 1
        assert "remote_access_denied" in result.stdout + result.stderr


def test_missing_explicit_cli_is_not_replaced_by_another_installation(tmp_path):
    with http_cli(tmp_path, PreflightService()) as (service, _, environment):
        environment["PYTHONPATH"] = str(ROOT) + ":" + environment["PYTHONPATH"]
        result, commands = live_runner(
            tmp_path, environment, binary=tmp_path / "missing-gpustackctl"
        )
        assert result.returncode != 0
        assert "GPUSTACK_LIVE_CLI_BIN" in result.stdout + result.stderr
        assert commands == []
        assert service.wire_calls == []


@pytest.mark.parametrize("trust", [True, False])
def test_live_runner_uses_cli_ca_policy_for_preflight(tmp_path, certificates, trust):
    with tls_cli(tmp_path, certificates, trust=trust, service=PreflightService()) as (
        service,
        _,
        environment,
    ):
        environment["PYTHONPATH"] = str(ROOT) + ":" + environment["PYTHONPATH"]
        result, commands = live_runner(tmp_path, environment)
        assert (result.returncode == 0) is trust, result.stdout + result.stderr
        assert commands[0][:2] == ["clusters", "list"]
        if not trust:
            assert len(commands) == 1
            assert service.wire_calls == []


def test_selected_installation_does_not_inherit_development_import_overrides():
    class Installed(live_smoke.LiveCLISmokeTests):
        gpustack_url = "https://server.invalid"
        gpustack_api_key = "not-a-real-key"
        organization_id = None

    with patch.dict(
        os.environ,
        {
            "GPUSTACK_LIVE_CLI_BIN": "/candidate/bin/gpustackctl",
            "PYTHONPATH": "/development/src",
            "PYTHONHOME": "/development/python",
        },
    ):
        environment = Installed._cli_env()
    assert "PYTHONPATH" not in environment
    assert "PYTHONHOME" not in environment
