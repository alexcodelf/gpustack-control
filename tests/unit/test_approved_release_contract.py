"""Approved release decisions, including real stdout terminals and lost writes."""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import httpx
import pytest

from gpustack_ctl.resources.capability_management import (
    _project_cluster_scope,
    discover_capabilities,
)
from tests.unit.cli_runtime_support import http_cli
from tests.unit.test_capabilities import CapabilityClient, _openapi

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "cluster_status,worker_status,expected",
    [
        ("forbidden", "supported", "forbidden"),
        ("supported", "forbidden", "forbidden"),
        ("unknown", "supported", "unknown"),
        ("supported", "unknown", "unknown"),
        ("unsupported", "supported", "unsupported"),
        ("supported", "supported", "supported"),
    ],
)
@pytest.mark.parametrize("selector", [None, 1])
def test_partial_cluster_observation_retains_each_status(
    cluster_status, worker_status, expected, selector
):
    clusters = {
        "status": cluster_status,
        "items": [{"id": 1, "name": "demo"}],
        "evidence": [],
    }
    workers = {"status": worker_status, "items": [], "evidence": []}
    result = _project_cluster_scope(clusters, workers, selector=selector)
    assert result["status"] == expected
    assert result["complete"] is (expected == "supported")
    assert result["observations"]["clusters"]["status"] == cluster_status
    assert result["observations"]["workers"]["status"] == worker_status
    if cluster_status != "supported":
        assert result["observations"]["clusters"]["count"] is None
    if worker_status != "supported":
        assert result["observations"]["workers"]["count"] is None


def test_invisible_selection_is_not_an_unsupported_server_contract():
    empty = {"status": "supported", "items": [], "evidence": []}
    result = _project_cluster_scope(empty, empty, selector=7)
    assert result["status"] == "unknown"
    assert result["complete"] is False
    assert any(e["code"] == "cluster_not_visible" for e in result["evidence"])


def key_document():
    document = _openapi()
    document["paths"]["/v2/api-keys"]["post"] = {
        "requestBody": {
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/APIKeyCreate"}
                }
            }
        }
    }
    return document


@pytest.mark.parametrize(
    "variant,expected",
    [
        ("valid", "supported"),
        ("get_only", "unsupported"),
        ("response_only", "unknown"),
        ("unbound", "unknown"),
        ("dangling", "unknown"),
        ("cycle", "unknown"),
        ("external", "unknown"),
        ("union", "unknown"),
        ("read_only", "unknown"),
        ("all_of", "supported"),
    ],
)
def test_key_capability_uses_the_create_request_schema(variant, expected):
    document = key_document()
    operation = document["paths"]["/v2/api-keys"]["post"]
    schema = operation["requestBody"]["content"]["application/json"]["schema"]
    if variant == "get_only":
        document["paths"]["/v2/api-keys"].pop("post")
    elif variant == "response_only":
        operation.clear()
        operation["responses"] = {
            "200": {"content": {"application/json": {"schema": schema}}}
        }
    elif variant == "unbound":
        operation.clear()
    elif variant == "dangling":
        schema["$ref"] = "#/components/schemas/Missing"
    elif variant == "cycle":
        document["components"]["schemas"]["APIKeyCreate"] = schema.copy()
    elif variant == "external":
        schema["$ref"] = "https://untrusted.invalid/schema.json"
    elif variant == "union":
        operation["requestBody"]["content"]["application/json"]["schema"] = {
            "oneOf": [schema.copy(), {"type": "object"}]
        }
    elif variant == "read_only":
        document["components"]["schemas"]["APIKeyCreate"]["properties"]["scope"] = {
            "readOnly": True
        }
    elif variant == "all_of":
        operation["requestBody"]["content"]["application/json"]["schema"] = {
            "allOf": [schema.copy()]
        }
    result = discover_capabilities(CapabilityClient(openapi=document))
    assert (
        result["environment"]["capabilities"]["server"]["scoped_key"]["status"]
        == expected
    )
    assert (
        result["environment"]["capabilities"]["permissions"]["create_scoped_key"][
            "status"
        ]
        == "unknown"
    )
    assert result["write_probe"]["performed"] is False


class TargetService:
    def __init__(self, mode="normal"):
        self.mode = mode
        self.target = {
            "id": 9,
            "route_id": 7,
            "model_id": 11,
            "provider_id": None,
            "overridden_model_name": None,
            "weight": 1,
            "fallback_status_codes": None,
        }
        self.writes = 0

    def handler(self, request):
        if request.method == "GET" and request.url.path == "/v2/model-route-targets":
            if self.writes and self.mode == "read_denied":
                return httpx.Response(403)
            return httpx.Response(
                200,
                json={
                    "items": [deepcopy(self.target)],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if request.method == "PUT" and request.url.path == "/v2/model-route-targets/9":
            self.writes += 1
            if self.mode == "rejected":
                return httpx.Response(403)
            if self.mode != "ignored":
                self.target.update(json.loads(request.content))
            if self.mode == "lost":
                return httpx.Response(200, extensions={"drop_connection": True})
            if self.mode == "wrong_route":
                self.target["route_id"] = 8
            return httpx.Response(200, json=deepcopy(self.target))
        return httpx.Response(404)


@pytest.fixture
def target_cli(tmp_path):
    service = TargetService()
    with http_cli(tmp_path, service) as (_, _, env):
        entry = [sys.executable, "-B", "-m", "gpustack_ctl"]
        installed = os.environ.get("GPUSTACK_TEST_CLI_BIN")
        if installed:
            entry = [installed]
            env.pop("PYTHONPATH", None)
            env.pop("PYTHONHOME", None)

        def run(*args):
            result = subprocess.run(
                [
                    *entry,
                    "route-targets",
                    "update",
                    "--id",
                    "9",
                    "--yes",
                    "--output",
                    "json",
                    *args,
                ],
                cwd=tmp_path,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return result.returncode, json.loads(result.stdout)

        yield service, run


@pytest.mark.parametrize("flags", [[], ["--route-id", "7"]])
def test_public_target_update_requires_a_change_before_remote_reads(target_cli, flags):
    service, run = target_cli
    code, result = run(*flags)
    assert code != 0 and result["ok"] is False
    assert service.wire_calls == []


def test_public_target_update_same_value_does_not_write(target_cli):
    service, run = target_cli
    code, result = run("--weight", "1")
    assert code == 0
    assert service.writes == 0
    assert result["data"]["phase"] == "no_changes"
    assert result["data"]["request_outcome"] == "not_sent"
    assert result["data"]["resource"]["weight"] == 1


@pytest.mark.parametrize(
    "mode,outcome",
    [
        ("ignored", "succeeded"),
        ("wrong_route", "succeeded"),
        ("read_denied", "succeeded"),
        ("lost", "unknown"),
        ("rejected", "failed"),
    ],
)
def test_public_target_update_never_reports_false_success_or_replays(
    target_cli, mode, outcome
):
    service, run = target_cli
    service.mode = mode
    code, result = run("--weight", "50")
    assert code != 0 and result["ok"] is False
    assert result["data"]["request_outcome"] == outcome
    assert service.writes == 1
    if outcome == "unknown":
        assert service.wire_calls[-1].method == "PUT"
        assert "route-targets get" in result["data"]["recovery_command"]


def test_public_target_update_verifies_configuration_without_runtime_claims(target_cli):
    service, run = target_cli
    code, result = run("--weight", "50", "--route-id", "7")
    assert code == 0, result
    assert service.writes == 1
    assert service.wire_calls[-1].method == "GET"
    assert result["data"]["resource"]["weight"] == 50
    assert result["data"]["verification"] == {
        "configuration": "matched",
        "runtime": "not_checked",
    }


def test_public_target_update_preserves_max_running_requests(target_cli):
    service, run = target_cli
    service.target["max_running_requests"] = 5
    code, result = run("--weight", "50")
    assert code == 0, result
    assert service.writes == 1
    assert service.target["max_running_requests"] == 5
    assert result["data"]["resource"]["max_running_requests"] == 5
    assert result["data"]["verification"] == {
        "configuration": "matched",
        "runtime": "not_checked",
    }


@pytest.mark.parametrize("change", [{"name": "renamed"}, {"targets": []}])
def test_route_replacement_preserves_target_concurrency_or_clears_explicitly(change):
    from types import SimpleNamespace

    from gpustack_ctl.resources.route_management import update_route

    calls = []
    puts = []
    route = {"id": 7, "name": "demo"}
    targets = [
        {
            "id": 9,
            "route_id": 7,
            "model_id": 11,
            "weight": 1,
            "max_running_requests": 5,
        }
    ]

    def handler(request):
        calls.append(request)
        if request.url.path == "/v2/model-routes/7":
            if request.method == "PUT":
                body = json.loads(request.content)
                puts.append(body)
                route["name"] = body["name"]
                if "targets" in body:
                    targets[:] = [{"route_id": 7, **item} for item in body["targets"]]
                return httpx.Response(200, json=dict(route))
            return httpx.Response(200, json=dict(route))
        if request.url.path == "/v2/models/11":
            return httpx.Response(200, json={"id": 11, "name": "demo-model"})
        return httpx.Response(
            200,
            json={
                "items": deepcopy(targets),
                "pagination": {"totalPage": 1, "total": len(targets)},
            },
        )

    with httpx.Client(
        base_url="http://unit.invalid", transport=httpx.MockTransport(handler)
    ) as transport:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: transport)
        )
        result = update_route(client, route_id=7, yes=True, **change)
    assert result["observation"]["status"] == "verified"
    assert len(puts) == 1
    if "name" in change:
        assert puts[0]["targets"][0]["max_running_requests"] == 5
        assert result["resource"]["target_items"][0]["max_running_requests"] == 5
    else:
        assert puts[0]["targets"] == []
        assert result["resource"]["target_items"] == []


def test_target_readback_deadline_preserves_accepted_write(monkeypatch):
    from gpustack_ctl.core.errors import APIError
    from gpustack_ctl.core.read_deadline import ReadDeadlineExpired
    from gpustack_ctl.resources.route_target_management import update_target
    from tests.unit.test_route_target_management import _HTTP, _Client

    http = _HTTP()

    def timed_read(seconds, operation):
        assert seconds == 10
        if any(method == "PUT" for method, _, _ in http.calls):
            raise ReadDeadlineExpired()
        return operation()

    monkeypatch.setattr(
        "gpustack_ctl.resources.route_target_management.bounded_read", timed_read
    )
    with pytest.raises(APIError) as error:
        update_target(_Client(http), 9, {"weight": 50}, yes=True)
    assert error.value.data["request_outcome"] == "succeeded"
    assert error.value.data["verification"]["configuration"] == "unknown"
    assert sum(method == "PUT" for method, _, _ in http.calls) == 1


def terminal_call(tmp_path, args, *, stdin_tty, stdout_tty, environment=None):
    """Keep the slave open while draining stdout; never mistake a pipe for a TTY."""
    import pty

    master, slave = pty.openpty()
    child = None
    env = {
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path),
        "PATH": "/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if environment is not None:
        env.update(environment)
    installed = os.environ.get("GPUSTACK_TEST_CLI_BIN")
    entry = [installed] if installed else [sys.executable, "-B", "-m", "gpustack_ctl"]
    if installed:
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
    else:
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    try:
        with tempfile.TemporaryFile() as stderr, tempfile.TemporaryFile() as output:
            in_fd = slave if stdin_tty else subprocess.DEVNULL
            out_fd = slave if stdout_tty else output
            # Verify both descriptor states using the same wiring as the CLI.
            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import os;print(int(os.isatty(0)),int(os.isatty(1)))",
                ],
                stdin=in_fd,
                stdout=out_fd,
                stderr=stderr,
                env=env,
                timeout=5,
            )
            assert probe.returncode == 0
            if stdout_tty:
                assert select.select([master], [], [], 5)[0]
                observed = os.read(master, 1024).decode().strip()
            else:
                output.seek(0)
                observed = output.read().decode().strip()
                output.seek(0)
                output.truncate()
            assert observed == f"{int(stdin_tty)} {int(stdout_tty)}"
            child = subprocess.Popen(
                [*entry, *args],
                stdin=in_fd,
                stdout=out_fd,
                stderr=stderr,
                env=env,
                cwd=tmp_path,
            )
            data = bytearray()
            deadline = time.monotonic() + 20
            while True:
                if stdout_tty and select.select([master], [], [], 0.05)[0]:
                    data.extend(os.read(master, 65536))
                elif child.poll() is not None:
                    break
                if not stdout_tty:
                    time.sleep(0.01)
                if time.monotonic() > deadline:
                    raise subprocess.TimeoutExpired(args, 20)
            child.wait(timeout=2)
            if not stdout_tty:
                output.seek(0)
                data.extend(output.read())
            stderr.seek(0)
            return child.returncode, data.decode(), stderr.read().decode()
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        os.close(slave)
        os.close(master)


@pytest.mark.parametrize("stdin_tty", [False, True])
@pytest.mark.parametrize("stdout_tty", [False, True])
@pytest.mark.parametrize("format_flags", [[], ["--output", "json"], ["--pretty"]])
def test_terminal_output_uses_stdout_and_honors_explicit_format(
    tmp_path, stdin_tty, stdout_tty, format_flags
):
    code, output, errors = terminal_call(
        tmp_path,
        ["config", "list", "--no-input", *format_flags],
        stdin_tty=stdin_tty,
        stdout_tty=stdout_tty,
    )
    assert code == 0 and not errors
    pretty = format_flags == ["--pretty"] or (not format_flags and stdout_tty)
    if pretty:
        assert output.splitlines()[0].split() == [
            "NAME",
            "DEFAULT",
            "URL",
            "API_KEY",
            "ORGANIZATION_ID",
        ]
        assert "No configured profiles" in output
        with pytest.raises(ValueError):
            json.loads(output)
    else:
        assert json.loads(output)["meta"]["output"] == "json"


@pytest.mark.parametrize(
    "flags,machine",
    [
        ([], False),
        (["--output", "json"], True),
        (["--no-input"], True),
        (["--pretty"], False),
    ],
)
def test_terminal_syntax_error_streams(tmp_path, flags, machine):
    code, output, errors = terminal_call(
        tmp_path, ["config", "list", "--bad", *flags], stdin_tty=True, stdout_tty=True
    )
    assert code != 0
    if machine:
        assert json.loads(output)["errors"][0]["code"] == "argument_error"
    else:
        assert not output and "error:" in errors
