"""Output regressions through the source or explicitly selected installed CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from tests.unit.cli_runtime_support import http_cli
from tests.unit.deployment_cli_support import AssessedDeploymentService
from tests.unit.test_approved_release_contract import terminal_call

pytestmark = pytest.mark.slow


@pytest.fixture
def console(tmp_path):
    service = AssessedDeploymentService()
    service.routes[201] = {
        "id": 201,
        "name": "review-route",
        "effective_name": "review-route",
        "description": "Route details must remain visible",
        "categories": ["llm"],
        "models": [],
        "targets": 0,
        "ready_targets": 0,
        "generic_proxy": False,
        "access_policy": "public",
        "created_at": "2026-09-20T00:00:00Z",
        "updated_at": "2026-09-20T00:00:00Z",
        "meta": {"opaque": "not-a-pretty-field"},
        "api_key": "must-not-leak",
    }
    with http_cli(tmp_path, service) as (_, _, environment):
        # The server fixture stays in the test host; installed CLI children must
        # never inherit the source imports needed by that host.
        installed = os.environ.get("GPUSTACK_TEST_CLI_BIN")
        entry = (
            [installed] if installed else [sys.executable, "-B", "-m", "gpustack_ctl"]
        )
        env = {
            key: environment[key]
            for key in (
                "GPUSTACK_URL",
                "GPUSTACK_API_KEY",
                "XDG_CONFIG_HOME",
                "NO_PROXY",
            )
        }
        env.update(HOME=str(tmp_path), PATH="/usr/bin:/bin", LANG="en_US.UTF-8")
        if not installed:
            env["PYTHONPATH"] = environment["PYTHONPATH"]
        calls = []

        def run(*arguments, tty=False):
            before = len(service.wire_calls)
            if tty:
                code, output, errors = terminal_call(
                    tmp_path,
                    arguments,
                    stdin_tty=True,
                    stdout_tty=True,
                    environment=env,
                )
                completed = subprocess.CompletedProcess(
                    [*entry, *arguments], code, output, errors
                )
            else:
                completed = subprocess.run(
                    [*entry, *arguments],
                    cwd=tmp_path,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            assert "management-test" not in completed.stdout + completed.stderr
            assert "must-not-leak" not in completed.stdout + completed.stderr
            calls.append(
                {
                    "argv": [*entry, *arguments],
                    "cwd": str(tmp_path),
                    "tty_stdin": tty,
                    "tty_stdout": tty,
                    "exit_code": completed.returncode,
                    "stdout": completed.stdout,
                    "stderr": completed.stderr,
                    "requests": [
                        {"method": r.method, "path": r.url.path}
                        for r in service.wire_calls[before:]
                    ],
                }
            )
            trace = tmp_path / "cli-calls.json"
            trace.write_text(json.dumps(calls, indent=2) + "\n", encoding="utf-8")
            trace.chmod(0o600)
            return completed

        yield service, run
        assert all(request.method == "GET" for request in service.wire_calls)


@pytest.mark.parametrize(
    "output",
    [
        ["--output", "json"],
        ["--output=json"],
    ],
)
@pytest.mark.parametrize("position", ["root", "group", "leaf"])
def test_tty_parse_error_preserves_explicit_json(console, output, position):
    service, run = console
    if position == "root":
        arguments = [*output, "config", "get", "--unknown-flag"]
    elif position == "group":
        arguments = ["config", *output, "get", "--unknown-flag"]
    else:
        arguments = ["config", "get", "--unknown-flag", *output]
    result = run(*arguments, tty=True)
    assert result.returncode == 2
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert payload["meta"]["output"] == "json"
    assert payload["errors"][0]["code"] == "argument_error"
    assert result.stderr == ""
    assert service.wire_calls == []


@pytest.mark.parametrize(
    "arguments",
    [
        ["--output=json", "unknown-command"],
        ["routes", "get", "--id", "bad", "--output=json"],
        ["routes", "get", "--output=json"],
        ["routes", "--output=json"],
        ["--organization-id", "bad", "config", "get", "--output=json"],
        ["config", "get", "--output", "pretty", "--output=json", "--bad"],
        ["--output", "pretty", "config", "get", "--output=json", "--bad"],
        ["config", "get", "--output=json", "--", "--output=pretty"],
        ["config", "get", "--output=json", "--out=pretty", "--bad"],
    ],
)
def test_other_argument_errors_keep_json_and_make_no_requests(console, arguments):
    service, run = console
    result = run(*arguments, tty=True)
    assert result.returncode == 2
    assert json.loads(result.stdout)["errors"][0]["code"] == "argument_error"
    assert result.stderr == ""
    assert service.wire_calls == []


@pytest.mark.parametrize(
    "arguments",
    [
        ["config", "get", "--", "--output=json"],
        ["config", "get", "--", "--out=json"],
        ["config", "get", "--o=json"],
        ["config", "get", "--outputting=json"],
        ["config", "get", "--profile=--out=json", "--bad"],
        ["config", "get", "--out=json", "--bad"],
        ["config", "get", "--ou=json", "--bad"],
        ["config", "get", "--outp=json", "--bad"],
        ["config", "get", "--outpu=json", "--bad"],
    ],
)
def test_tty_does_not_treat_non_output_arguments_as_json(console, arguments):
    service, run = console
    result = run(*arguments, tty=True)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "usage:" in result.stderr
    assert service.wire_calls == []


def test_non_tty_argument_error_remains_structured_by_default(console):
    service, run = console
    result = run("config", "get", "--bad")
    assert result.returncode == 2
    assert json.loads(result.stdout)["ok"] is False
    assert result.stderr == ""
    assert service.wire_calls == []


@pytest.mark.parametrize("output", [["--pretty"], ["--output", "pretty"]])
def test_route_details_are_visible_without_dumping_extra_fields(console, output):
    service, run = console
    result = run("routes", "get", "--id", "201", *output)
    assert result.returncode == 0, result.stdout + result.stderr
    for text in (
        "Route:",
        "id: 201",
        "name: review-route",
        "description: Route details must remain visible",
        "categories:",
        "llm",
        "targets: 0",
        "ready_targets: 0",
        "generic_proxy: false",
    ):
        assert text in result.stdout
    assert "not-a-pretty-field" not in result.stdout
    assert len(service.wire_calls) == 1


def test_route_json_keeps_its_existing_redacted_resource_shape(console):
    _, run = console
    result = run("routes", "get", "--id", "201", "--output", "json")
    assert result.returncode == 0
    resource = json.loads(result.stdout)["data"]["resource"]
    assert resource["id"] == 201
    assert resource["meta"] == {"opaque": "not-a-pretty-field"}
    assert resource["ready_targets"] == 0
    assert "api_key" not in resource


def test_route_missing_optional_fields_does_not_invent_readiness(console):
    service, run = console
    service.routes[201] = {"id": 201, "name": "review-route"}
    result = run("routes", "get", "--id", "201", "--pretty")
    assert result.returncode == 0
    assert "id: 201" in result.stdout and "name: review-route" in result.stdout
    assert "ready_targets:" not in result.stdout
    assert "generic_proxy:" not in result.stdout


@pytest.mark.parametrize("command", [["access", "show"]])
def test_neighboring_access_views_show_snippets_and_missing_key_warning(
    console, command
):
    _, run = console
    result = run(*command, "--route", "review-route", "--pretty")
    assert result.returncode == 0, result.stdout + result.stderr
    for text in (
        "Route:",
        "Access:",
        "Snippets:",
        "review-route",
        "api_key: not included",
        "api_key_value_unavailable",
    ):
        assert text in result.stdout


@pytest.mark.parametrize("output", [["--pretty"], ["--output=json"]])
def test_route_lookup_failure_stays_a_failure(console, output):
    service, run = console
    result = run("routes", "get", "--id", "999", *output)
    assert result.returncode != 0
    assert "Retrieved route" not in result.stdout
    if output == ["--output=json"]:
        assert json.loads(result.stdout)["ok"] is False
    else:
        assert result.stdout == ""
        assert "error:" in result.stderr
    assert len(service.wire_calls) == 1
