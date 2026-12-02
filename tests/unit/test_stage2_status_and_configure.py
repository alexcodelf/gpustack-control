"""Unit tests for Stage 2 cli.py dry-run gate, configure --check, and status."""

from __future__ import annotations

import ast
import json
import os
import time
from argparse import Namespace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import _require_explicit_write, build_parser, main
from gpustack_ctl.commands.completion import iter_parsers
from gpustack_ctl.core.cli_schema import build_local_command_entries
from gpustack_ctl.core.errors import APIError, UserActionRequiredError, ValidationError
from gpustack_ctl.core.exit_codes import ExitCode
from gpustack_ctl.resources.fleet_status import collect_fleet_status


def _mock_client(
    handler,
    *,
    base_url: str = "https://gpustack.example.com",
    organization_id: str | None = None,
) -> SimpleNamespace:
    headers = {"Authorization": "Bearer gsk-management-secret"}
    if organization_id is not None:
        headers["X-Organization-Id"] = organization_id
    http = httpx.Client(
        base_url=f"{base_url.rstrip('/')}/v2",
        headers=headers,
        transport=httpx.MockTransport(handler),
    )
    return SimpleNamespace(
        base_url=base_url.rstrip("/"),
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        close=http.close,
    )


def _run_cli(
    argv: list[str],
    *,
    env: dict[str, str],
    client: object | None = None,
) -> tuple[int, str, str]:
    stdout = StringIO()
    stderr = StringIO()
    client_patch = (
        patch("gpustack_ctl.core.context.build_client", return_value=client)
        if client is not None
        else patch(
            "gpustack_ctl.core.context.build_client",
            side_effect=AssertionError("unexpected client construction"),
        )
    )
    with (
        patch.dict(os.environ, env, clear=True),
        patch("sys.stdin", StringIO()),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
        client_patch,
    ):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _page(items: list[dict]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "items": items,
            "pagination": {
                "page": 1,
                "perPage": 200,
                "total": len(items),
                "totalPage": 1,
            },
        },
    )


def test_require_explicit_write_honors_dry_run_and_selector_targets() -> None:
    context = SimpleNamespace(settings=None, pretty=False)
    dry_run_args = Namespace(
        command_path=("routes", "update"),
        confirmation="yes",
        yes=False,
        dry_run=True,
        resource_selector="my-route",
    )
    _require_explicit_write(dry_run_args, context)

    blocked_args = Namespace(
        command_path=("workers", "update"),
        confirmation="yes",
        yes=False,
        dry_run=False,
        selector_name="gpu-node-01",
    )
    with pytest.raises(UserActionRequiredError) as exc_info:
        _require_explicit_write(blocked_args, context)
    assert exc_info.value.details["target"] == {"selector_name": "gpu-node-01"}

    positional_args = Namespace(
        command_path=("api-keys", "update"),
        confirmation="yes",
        yes=False,
        resource_selector="ci-key",
    )
    with pytest.raises(UserActionRequiredError) as pos_exc:
        _require_explicit_write(positional_args, context)
    assert pos_exc.value.details["target"] == {"resource_selector": "ci-key"}


def test_schema_metadata_for_configure_and_status() -> None:
    entries, _, _ = build_local_command_entries(
        build_parser(),
        iter_parsers_fn=iter_parsers,
        include_schema=True,
    )
    by_command = {entry["command"]: entry for entry in entries}

    assert by_command["configure"]["side_effect"] == {
        "effect": "local_write",
        "confirmation": "none",
        "requires_settings": False,
    }
    config_props = by_command["configure"]["arguments_schema"]["properties"]
    assert config_props["check"]["type"] == "boolean"
    assert config_props["check_tenant"]["type"] == "boolean"
    assert config_props["read_timeout"]["type"] == "number"

    assert by_command["status"]["side_effect"] == {
        "effect": "read",
        "confirmation": "none",
        "requires_settings": True,
    }
    status_props = by_command["status"]["arguments_schema"]["properties"]
    assert status_props["cluster_id"] == {
        "type": "integer",
        "minimum": 1,
        "description": "Filter clusters, workers, GPUs, and models by one positive cluster ID.",
    }
    assert status_props["read_timeout"]["type"] == "number"


def test_configure_without_check_remains_offline_and_identical(tmp_path: Path) -> None:
    env = {"XDG_CONFIG_HOME": str(tmp_path)}
    code, out, err = _run_cli(
        [
            "configure",
            "--profile",
            "dev",
            "--url",
            "https://gpustack.example.com",
            "--api-key",
            "gsk-offline-secret",
            "--no-input",
            "--output",
            "json",
        ],
        env=env,
        client=None,
    )
    assert code == int(ExitCode.OK), err
    assert err == ""
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["summary"] == "Saved gpustackctl profile dev."
    assert set(payload["data"]) == {
        "config_file",
        "profile",
        "default_profile",
        "values",
    }
    assert "check" not in payload["data"]
    assert payload["warnings"] == []
    assert "gsk-offline-secret" not in out

    code, pretty_out, pretty_err = _run_cli(
        [
            "configure",
            "--profile",
            "dev",
            "--url",
            "https://gpustack.example.com",
            "--api-key",
            "gsk-offline-secret",
            "--no-input",
            "--pretty",
        ],
        env=env,
        client=None,
    )
    assert code == int(ExitCode.OK), pretty_err
    assert "Saved gpustackctl profile dev." in pretty_out
    assert "Saved profile:" in pretty_out
    assert "Checks:" not in pretty_out
    assert "gsk-offline-secret" not in pretty_out + pretty_err


def test_configure_check_and_check_tenant_success_json_and_pretty(
    tmp_path: Path,
) -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        if request.url.path == "/v2/clusters":
            return _page([{"id": 1, "name": "prod", "state": "ready"}])
        if request.url.path == "/v2/users/me":
            return httpx.Response(
                200, json={"id": 7, "username": "alice", "is_admin": False}
            )
        if request.url.path == "/v2/users/me/organizations":
            return httpx.Response(
                200,
                json=[
                    {"organization": {"id": 42, "name": "ml-team"}, "role": "Owner"},
                ],
            )
        if request.url.path == "/v2/api-keys":
            return _page([])
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    env = {"XDG_CONFIG_HOME": str(tmp_path)}
    code, out, err = _run_cli(
        [
            "configure",
            "--profile",
            "dev",
            "--url",
            "https://gpustack.example.com",
            "--api-key",
            "gsk-check-secret",
            "--organization-id",
            "42",
            "--check",
            "--no-input",
            "--output",
            "json",
        ],
        env=env,
        client=_mock_client(handler, organization_id="42"),
    )
    assert code == int(ExitCode.OK), err
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["summary"] == "Saved and verified gpustackctl profile dev."
    assert payload["data"]["profile"] == "dev"
    assert payload["data"]["values"] == {
        "url": "https://gpustack.example.com",
        "api_key_set": True,
        "organization_id": "42",
    }
    check = payload["data"]["check"]
    assert check["healthy"] is True
    assert check["read_only"] is True
    assert check["inference_request_count"] == 0
    assert [c["name"] for c in check["checks"]] == [
        "config_file",
        "tls_and_proxy",
        "server_openapi",
        "management_auth",
    ]
    assert requests == [("GET", "/openapi.json"), ("GET", "/v2/clusters")]
    assert "gsk-check-secret" not in out + err

    requests.clear()
    code, pretty_out, pretty_err = _run_cli(
        [
            "configure",
            "--profile",
            "tenant-prof",
            "--url",
            "https://gpustack.example.com",
            "--api-key",
            "gsk-tenant-secret",
            "--organization-id",
            "42",
            "--check-tenant",
            "--no-input",
            "--pretty",
        ],
        env=env,
        client=_mock_client(handler, organization_id="42"),
    )
    assert code == int(ExitCode.OK), pretty_err
    assert "Saved and verified gpustackctl profile tenant-prof." in pretty_out
    assert "Saved profile:" in pretty_out
    assert "Profile:" in pretty_out
    assert "Checks:" in pretty_out
    assert "Tenant scope:" in pretty_out
    assert "alice (id=7)" in pretty_out
    assert "42:ml-team (Owner)" in pretty_out
    assert "gsk-tenant-secret" not in pretty_out + pretty_err
    assert requests == [
        ("GET", "/openapi.json"),
        ("GET", "/v2/clusters"),
        ("GET", "/v2/users/me"),
        ("GET", "/v2/users/me/organizations"),
        ("GET", "/v2/api-keys"),
    ]


def test_configure_check_failure_preserves_saved_profile_and_checks(
    tmp_path: Path,
) -> None:
    def unauthorized(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        return httpx.Response(401, json={"detail": "Invalid API key"})

    env = {"XDG_CONFIG_HOME": str(tmp_path)}
    code, out, err = _run_cli(
        [
            "configure",
            "--profile",
            "broken",
            "--url",
            "https://gpustack.example.com",
            "--api-key",
            "gsk-bad-secret",
            "--check-tenant",
            "--no-input",
            "--output",
            "json",
        ],
        env=env,
        client=_mock_client(unauthorized),
    )
    assert code == int(ExitCode.API_ERROR), err
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["errors"][0]["code"] == "remote_access_denied"
    assert payload["data"]["healthy"] is False
    assert payload["data"]["saved_profile"] == {
        "config_file": str(tmp_path / "gpustackctl" / "config.toml"),
        "profile": "broken",
        "default_profile": "broken",
        "values": {
            "url": "https://gpustack.example.com",
            "api_key_set": True,
            "organization_id": None,
        },
    }
    checks = {c["name"]: c for c in payload["data"]["checks"]}
    assert checks["server_openapi"]["status"] == "ok"
    assert checks["management_auth"]["status"] == "failed"
    assert checks["tenant_scope"]["status"] == "skipped"
    assert "gsk-bad-secret" not in out + err
    assert (tmp_path / "gpustackctl" / "config.toml").is_file()


def test_status_healthy_fleet_and_gpu_aggregation(tmp_path: Path) -> None:
    calls: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path, dict(request.url.params)))
        assert request.method == "GET"
        if request.url.path == "/v2/clusters":
            return _page(
                [
                    {
                        "id": 1,
                        "name": "prod-a",
                        "state": "ready",
                        "provider": "Kubernetes",
                        "is_default": True,
                    }
                ]
            )
        if request.url.path == "/v2/workers":
            return _page(
                [
                    {
                        "id": 11,
                        "name": "worker-1",
                        "cluster_id": 1,
                        "state": "ready",
                        "maintenance": {"enabled": False, "message": None},
                    }
                ]
            )
        if request.url.path == "/v2/gpu-devices":
            return _page(
                [
                    {
                        "id": "11-0",
                        "cluster_id": 1,
                        "vendor": "NVIDIA",
                        "memory": {
                            "total": 40 * 1024**3,
                            "used": 10 * 1024**3,
                            "allocated": 20 * 1024**3,
                        },
                        "core": {"utilization_rate": 50.0},
                    },
                    {
                        "id": "11-1",
                        "cluster_id": 1,
                        "vendor": "nvidia",
                        "memory": {
                            "total": 40 * 1024**3,
                            "used": 30 * 1024**3,
                            "allocated": 20 * 1024**3,
                        },
                        "core": {"utilization_rate": 70.0},
                    },
                    {
                        "id": "11-2",
                        "cluster_id": 1,
                        "vendor": "AMD",
                        "memory": {"total": 20 * 1024**3, "used": 0, "allocated": 0},
                        "core": {"utilization_rate": True},
                    },
                ]
            )
        if request.url.path == "/v2/models":
            return _page(
                [
                    {
                        "id": 101,
                        "name": "qwen3-8b",
                        "cluster_id": 1,
                        "state": "running",
                        "replicas": 1,
                        "ready_replicas": 1,
                    },
                    {
                        "id": 102,
                        "name": "paused-emb",
                        "cluster_id": 1,
                        "replicas": 0,
                        "ready_replicas": 0,
                    },
                ]
            )
        if request.url.path == "/v2/model-routes":
            return _page(
                [
                    {
                        "id": 201,
                        "name": "qwen3-8b",
                        "effective_name": "qwen3-8b",
                        "targets": 2,
                        "ready_targets": 2,
                    }
                ]
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-status-secret",
        "GPUSTACK_ORGANIZATION_ID": "42",
    }
    code, out, err = _run_cli(
        ["status", "--output", "json"],
        env=env,
        client=_mock_client(handler, organization_id="42"),
    )
    assert code == int(ExitCode.OK), err
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["warnings"] == []
    assert payload["meta"]["command"] == "gpustackctl status"
    data = payload["data"]
    assert data["healthy"] is True
    assert data["degraded_sections"] == []
    assert data["attention"] == []
    assert data["identity"] == {
        "server_url": "https://gpustack.example.com",
        "organization_id": "42",
    }
    assert data["clusters"]["count"] == 1
    assert data["clusters"]["items"][0]["workers"] == 1
    assert data["clusters"]["items"][0]["gpus"] == 3
    assert data["clusters"]["items"][0]["models"] == 2
    assert data["workers"]["ready"] == 1
    assert data["gpus"] == {
        "observed": True,
        "count": 3,
        "memory_total_bytes": 100 * 1024**3,
        "memory_used_bytes": 40 * 1024**3,
        "memory_allocated_bytes": 40 * 1024**3,
        "memory_used_ratio": 0.4,
        "memory_allocated_ratio": 0.4,
        "avg_utilization_rate": 60.0,
        "vendors": {"amd": 1, "nvidia": 2},
    }
    assert data["models"] == {
        "observed": True,
        "count": 2,
        "ready": 1,
        "not_ready": 0,
        "stopped": 1,
        "error": 0,
        "states": {"running": 1, "stopped": 1},
    }
    assert data["routes"]["ready"] == 1
    assert data["routes"]["not_ready"] == 0
    assert "gsk-status-secret" not in out + err
    assert len(calls) == 5

    code, pretty_out, pretty_err = _run_cli(
        ["status", "--pretty"],
        env=env,
        client=_mock_client(handler, organization_id="42"),
    )
    assert code == int(ExitCode.OK), pretty_err
    assert "✓ Fleet healthy (https://gpustack.example.com, org=42)" in pretty_out
    assert "\n\nOverview:\n" in pretty_out
    assert "\n  health: healthy\n" in pretty_out
    assert "\n- health:" not in pretty_out
    assert " · VRAM 40.0/100.0 GiB (40.0%), 40.0 GiB allocated" in pretty_out
    assert "\n\nClusters:\n" in pretty_out
    assert "prod-a" in pretty_out


def test_status_unhealthy_attention_redaction_and_pretty_cap(tmp_path: Path) -> None:
    extra_workers = [
        {
            "id": 20 + idx,
            "name": f"bad-worker-{idx}",
            "cluster_id": 1,
            "state": "not_ready",
            "state_message": f"Heartbeat lost at https://admin:top-secret-pw@10.0.0.{idx}:10150/healthz",
        }
        for idx in range(1, 10)
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/clusters":
            return _page([{"id": 1, "name": "prod", "state": "ready"}])
        if request.url.path == "/v2/workers":
            return _page(
                [
                    {
                        "id": 11,
                        "name": "maint-worker",
                        "cluster_id": 1,
                        "state": "ready",
                        "maintenance": {
                            "enabled": True,
                            "message": "Driver upgrade Bearer secret-maint-token",
                        },
                        "api_key": "leaked-worker-key",
                    },
                    {
                        "id": 12,
                        "name": "unreachable-worker",
                        "cluster_id": 1,
                        "state": "unreachable",
                        "state_message": "Cannot dial http://ops:pw123@10.0.0.12:10150/healthz",
                    },
                    *extra_workers,
                ]
            )
        if request.url.path == "/v2/gpu-devices":
            return _page([])
        if request.url.path == "/v2/models":
            return _page(
                [
                    {
                        "id": 101,
                        "name": "oom-model",
                        "cluster_id": 1,
                        "state": "error",
                        "replicas": 1,
                        "ready_replicas": 0,
                        "state_message": "CUDA OOM",
                    },
                    {
                        "id": 102,
                        "name": "partial-ratio",
                        "cluster_id": 1,
                        "state": "running",
                        "replicas": 2,
                        "ready_replicas": 1,
                    },
                ]
            )
        if request.url.path == "/v2/model-routes":
            return _page(
                [
                    {
                        "id": 201,
                        "name": "oom-route",
                        "targets": 1,
                        "ready_targets": 0,
                    }
                ]
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-status-secret",
    }
    code, out, err = _run_cli(
        ["status", "--output", "json"],
        env=env,
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.OK), err
    payload = json.loads(out)
    data = payload["data"]
    assert data["healthy"] is False
    assert data["workers"]["maintenance"] == 1
    assert data["workers"]["unreachable"] == 1
    assert data["workers"]["not_ready"] == 9
    assert data["workers"]["unhealthy"] == 10
    assert data["models"]["not_ready"] == 2
    assert data["routes"]["not_ready"] == 1
    assert len(data["attention"]) == 14
    for secret in (
        "top-secret-pw",
        "secret-maint-token",
        "leaked-worker-key",
        "pw123",
    ):
        assert secret not in out + err
    assert "[REDACTED_CREDENTIAL]" in out

    code, pretty_out, _ = _run_cli(
        ["status", "--pretty"],
        env=env,
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.OK)
    assert "Attention needed:" in pretty_out
    assert "... and 6 more; run 'gpustackctl status --output json'" in pretty_out
    for secret in (
        "top-secret-pw",
        "secret-maint-token",
        "leaked-worker-key",
        "pw123",
    ):
        assert secret not in pretty_out


def test_status_cluster_id_filter_and_missing_cluster_error(tmp_path: Path) -> None:
    seen_params: dict[str, dict[str, str]] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params[request.url.path] = dict(request.url.params)
        if request.url.path == "/v2/clusters":
            return _page(
                [
                    {"id": 1, "name": "cluster-1", "state": "ready"},
                    {"id": 2, "name": "cluster-2", "state": "ready"},
                ]
            )
        if request.url.path == "/v2/workers":
            return _page(
                [
                    {"id": 11, "name": "w1", "cluster_id": 1, "state": "ready"},
                    {"id": 22, "name": "w2", "cluster_id": 2, "state": "error"},
                ]
            )
        if request.url.path == "/v2/gpu-devices":
            return _page(
                [
                    {"id": "11-0", "cluster_id": 1, "vendor": "nvidia"},
                    {"id": "22-0", "cluster_id": 2, "vendor": "amd"},
                ]
            )
        if request.url.path == "/v2/models":
            return _page(
                [
                    {
                        "id": 101,
                        "name": "m1",
                        "cluster_id": 1,
                        "state": "running",
                        "replicas": 1,
                        "ready_replicas": 1,
                    },
                    {
                        "id": 102,
                        "name": "m2",
                        "cluster_id": 2,
                        "state": "error",
                        "replicas": 1,
                        "ready_replicas": 0,
                    },
                ]
            )
        if request.url.path == "/v2/model-routes":
            return _page([{"id": 201, "name": "r1", "targets": 1, "ready_targets": 1}])
        raise AssertionError(f"Unexpected path: {request.url.path}")

    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-status-secret",
    }
    code, out, err = _run_cli(
        ["status", "--cluster-id", "1", "--output", "json"],
        env=env,
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.OK), err
    payload = json.loads(out)
    data = payload["data"]
    assert data["healthy"] is True
    assert data["filters"] == {"cluster_id": 1}
    assert [c["id"] for c in data["clusters"]["items"]] == [1]
    assert data["workers"]["count"] == 1
    assert data["gpus"]["count"] == 1
    assert data["models"]["count"] == 1
    assert data["routes"]["scope"] == "tenant"
    assert "cluster_id" not in seen_params["/v2/clusters"]
    assert "cluster_id" not in seen_params["/v2/model-routes"]
    assert seen_params["/v2/workers"]["cluster_id"] == "1"
    assert seen_params["/v2/gpu-devices"]["cluster_id"] == "1"
    assert seen_params["/v2/models"]["cluster_id"] == "1"

    code, err_out, _ = _run_cli(
        ["status", "--cluster-id", "999", "--output", "json"],
        env=env,
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.ARGUMENT_ERROR)
    err_payload = json.loads(err_out)
    assert err_payload["errors"][0]["code"] == "validation_error"
    assert err_payload["errors"][0]["details"]["reason"] == "cluster_not_found"

    code, bad_arg_out, _ = _run_cli(
        ["status", "--cluster-id", "0", "--output", "json"],
        env=env,
        client=None,
    )
    assert code == int(ExitCode.ARGUMENT_ERROR)
    assert json.loads(bad_arg_out)["errors"][0]["code"] == "argument_error"


@pytest.mark.parametrize("status_code", [403, 404])
def test_status_partial_degradation_on_403_or_404(
    tmp_path: Path, status_code: int
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/clusters":
            return _page([{"id": 1, "name": "prod", "state": "ready"}])
        if request.url.path == "/v2/workers":
            return _page([{"id": 11, "name": "w1", "cluster_id": 1, "state": "ready"}])
        if request.url.path == "/v2/gpu-devices":
            return httpx.Response(status_code, json={"detail": "Unavailable"})
        if request.url.path == "/v2/models":
            return _page([])
        if request.url.path == "/v2/model-routes":
            return _page([])
        raise AssertionError(f"Unexpected path: {request.url.path}")

    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-status-secret",
    }
    code, out, err = _run_cli(
        ["status", "--output", "json"],
        env=env,
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.OK), err
    payload = json.loads(out)
    data = payload["data"]
    assert data["healthy"] is False
    assert data["degraded_sections"] == ["gpus"]
    assert data["gpus"]["observed"] is False
    assert data["clusters"]["observed"] is True
    assert any(
        w["code"] == "status_section_unavailable" and w["details"]["section"] == "gpus"
        for w in payload["warnings"]
    )

    code, pretty_out, _ = _run_cli(
        ["status", "--pretty"],
        env=env,
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.OK)
    assert "gpus: unavailable" in pretty_out
    assert "[status_section_unavailable]" in pretty_out


def test_status_fatal_errors_401_transport_all_fail_and_timeout(
    tmp_path: Path,
) -> None:
    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-status-secret",
    }

    def auth_401(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/clusters":
            return _page([{"id": 1, "name": "prod", "state": "ready"}])
        return httpx.Response(401, json={"detail": "Unauthorized"})

    code, out, _ = _run_cli(
        ["status", "--output", "json"], env=env, client=_mock_client(auth_401)
    )
    assert code == int(ExitCode.API_ERROR)
    assert json.loads(out)["errors"][0]["code"] == "remote_access_denied"

    def all_403(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"detail": "Forbidden"})

    code, out, _ = _run_cli(
        ["status", "--output", "json"], env=env, client=_mock_client(all_403)
    )
    assert code == int(ExitCode.API_ERROR)
    assert json.loads(out)["errors"][0]["code"] == "remote_access_denied"

    def connect_err(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    code, out, _ = _run_cli(
        ["status", "--output", "json"], env=env, client=_mock_client(connect_err)
    )
    assert code == int(ExitCode.API_ERROR)
    assert json.loads(out)["errors"][0]["code"] == "remote_unavailable"

    def slow_handler(request: httpx.Request) -> httpx.Response:
        time.sleep(0.1)
        return _page([])

    code, out, _ = _run_cli(
        ["status", "--read-timeout", "0.02", "--output", "json"],
        env=env,
        client=_mock_client(slow_handler),
    )
    assert code == int(ExitCode.API_ERROR)
    assert json.loads(out)["errors"][0]["code"] == "read_timeout"


def test_configure_check_propagates_warnings_and_handles_connect_and_timeout_errors(
    tmp_path: Path,
) -> None:
    def ok_http(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        return _page([{"id": 1, "name": "prod", "state": "ready"}])

    env = {"XDG_CONFIG_HOME": str(tmp_path)}
    code, pretty_out, pretty_err = _run_cli(
        [
            "configure",
            "--profile",
            "http-dev",
            "--url",
            "http://gpustack.example.com",
            "--api-key",
            "gsk-http-secret",
            "--check",
            "--no-input",
            "--pretty",
        ],
        env=env,
        client=_mock_client(ok_http, base_url="http://gpustack.example.com"),
    )
    assert code == int(ExitCode.OK), pretty_err
    assert "Saved and verified gpustackctl profile http-dev." in pretty_out
    assert "Warnings:" in pretty_out
    assert "[cleartext_http_url]" in pretty_out
    assert "gsk-http-secret" not in pretty_out + pretty_err

    def connect_err(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    code, conn_out, _ = _run_cli(
        [
            "configure",
            "--profile",
            "unreachable-dev",
            "--url",
            "https://gpustack.example.com",
            "--api-key",
            "gsk-conn-secret",
            "--check",
            "--no-input",
            "--output",
            "json",
        ],
        env=env,
        client=_mock_client(connect_err),
    )
    assert code == int(ExitCode.API_ERROR)
    conn_payload = json.loads(conn_out)
    assert conn_payload["errors"][0]["code"] == "remote_unavailable"
    assert conn_payload["data"]["saved_profile"]["profile"] == "unreachable-dev"
    assert "gsk-conn-secret" not in conn_out

    def slow_handler(request: httpx.Request) -> httpx.Response:
        time.sleep(0.1)
        return httpx.Response(200, json={"info": {"version": "2.3.1"}})

    code, timeout_out, _ = _run_cli(
        [
            "configure",
            "--profile",
            "slow-dev",
            "--url",
            "https://gpustack.example.com",
            "--api-key",
            "gsk-slow-secret",
            "--check",
            "--read-timeout",
            "0.02",
            "--no-input",
            "--output",
            "json",
        ],
        env=env,
        client=_mock_client(slow_handler),
    )
    assert code == int(ExitCode.API_ERROR)
    assert json.loads(timeout_out)["errors"][0]["code"] == "read_timeout"


def test_status_maintenance_only_clusters_degraded_and_empty_gpus(
    tmp_path: Path,
) -> None:
    def maintenance_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/clusters":
            return httpx.Response(403, json={"detail": "Forbidden"})
        if request.url.path == "/v2/workers":
            return _page(
                [
                    {
                        "id": 11,
                        "name": "w-maint",
                        "cluster_id": 1,
                        "state": "maintenance",
                        "maintenance": {"enabled": True, "message": "Planned reboot"},
                    }
                ]
            )
        if request.url.path == "/v2/gpu-devices":
            return _page([])
        if request.url.path == "/v2/models":
            return _page([])
        if request.url.path == "/v2/model-routes":
            return _page([])
        raise AssertionError(f"Unexpected path: {request.url.path}")

    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-status-secret",
    }
    code, out, err = _run_cli(
        ["status", "--output", "json"],
        env=env,
        client=_mock_client(maintenance_handler),
    )
    assert code == int(ExitCode.OK), err
    payload = json.loads(out)
    data = payload["data"]
    assert data["clusters"]["observed"] is False
    assert data["degraded_sections"] == ["clusters"]
    assert data["healthy"] is False
    assert data["workers"]["maintenance"] == 1
    assert data["workers"]["unhealthy"] == 0
    assert data["gpus"]["memory_used_ratio"] is None
    assert data["gpus"]["avg_utilization_rate"] is None
    assert data["attention"] == [
        {
            "kind": "worker",
            "id": 11,
            "name": "w-maint",
            "cluster_id": 1,
            "state": "maintenance",
            "maintenance_enabled": True,
            "state_message": "Planned reboot",
        }
    ]

    # Maintenance worker with all sections observed keeps healthy=True.
    def healthy_with_maint(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/clusters":
            return _page([{"id": 1, "name": "prod", "state": "ready"}])
        return maintenance_handler(request)

    code, maint_out, _ = _run_cli(
        ["status", "--output", "json"],
        env=env,
        client=_mock_client(healthy_with_maint),
    )
    assert code == int(ExitCode.OK)
    maint_data = json.loads(maint_out)["data"]
    assert maint_data["healthy"] is True
    assert maint_data["workers"]["maintenance"] == 1
    assert maint_data["workers"]["unhealthy"] == 0
    assert len(maint_data["attention"]) == 1


def test_status_marks_fleet_unhealthy_when_any_cluster_is_not_ready(
    tmp_path: Path,
) -> None:
    def pending_cluster_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/clusters":
            return _page(
                [
                    {
                        "id": 1,
                        "name": "pending-cluster",
                        "state": "pending",
                        "state_message": "Provisioning control plane",
                    }
                ]
            )
        if request.url.path in {
            "/v2/workers",
            "/v2/gpu-devices",
            "/v2/models",
            "/v2/model-routes",
        }:
            return _page([])
        raise AssertionError(f"Unexpected path: {request.url.path}")

    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-status-secret",
    }
    code, out, err = _run_cli(
        ["status", "--output", "json"],
        env=env,
        client=_mock_client(pending_cluster_handler),
    )
    assert code == int(ExitCode.OK), err
    data = json.loads(out)["data"]
    assert data["clusters"]["not_ready"] == 1
    assert data["healthy"] is False
    assert [item["kind"] for item in data["attention"]] == ["cluster"]


def test_status_classifies_zero_target_routes_as_stopped_and_keeps_invalid_unhealthy(
    tmp_path: Path,
) -> None:
    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-status-secret",
    }

    def stopped_route_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/clusters":
            return _page([{"id": 1, "name": "prod", "state": "ready"}])
        if request.url.path in {"/v2/workers", "/v2/gpu-devices", "/v2/models"}:
            return _page([])
        if request.url.path == "/v2/model-routes":
            return _page(
                [
                    {
                        "id": 31,
                        "name": "stopped-route",
                        "effective_name": "team/stopped-route",
                        "targets": 0,
                        "ready_targets": 0,
                    }
                ]
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    code, out, err = _run_cli(
        ["status", "--output", "json"],
        env=env,
        client=_mock_client(stopped_route_handler),
    )
    assert code == int(ExitCode.OK), err
    data = json.loads(out)["data"]
    assert data["healthy"] is True
    assert data["routes"]["count"] == 1
    assert data["routes"]["ready"] == 0
    assert data["routes"]["not_ready"] == 0
    assert data["routes"]["stopped"] == 1
    assert data["attention"] == []

    code, pretty_out, pretty_err = _run_cli(
        ["status", "--pretty"],
        env=env,
        client=_mock_client(stopped_route_handler),
    )
    assert code == int(ExitCode.OK), pretty_err
    assert "routes: 0/1 ready (1 stopped, tenant scope)" in pretty_out

    def invalid_zero_target_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/model-routes":
            return _page(
                [
                    {
                        "id": 32,
                        "name": "invalid-route",
                        "effective_name": "team/invalid-route",
                        "targets": 0,
                        "ready_targets": 0,
                        "lb_mode": "invalid",
                    }
                ]
            )
        return stopped_route_handler(request)

    code, invalid_out, invalid_err = _run_cli(
        ["status", "--output", "json"],
        env=env,
        client=_mock_client(invalid_zero_target_handler),
    )
    assert code == int(ExitCode.OK), invalid_err
    invalid_data = json.loads(invalid_out)["data"]
    assert invalid_data["healthy"] is False
    assert invalid_data["routes"]["stopped"] == 0
    assert invalid_data["routes"]["not_ready"] == 1
    assert invalid_data["attention"][0]["state"] == "invalid"

    def unobserved_routes_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/model-routes":
            return httpx.Response(403, json={"detail": "Forbidden"})
        return stopped_route_handler(request)

    code, unobserved_out, unobserved_err = _run_cli(
        ["status", "--output", "json"],
        env=env,
        client=_mock_client(unobserved_routes_handler),
    )
    assert code == int(ExitCode.OK), unobserved_err
    unobserved_data = json.loads(unobserved_out)["data"]
    assert unobserved_data["routes"]["observed"] is False
    assert unobserved_data["routes"]["stopped"] == 0
    assert unobserved_data["healthy"] is False


def test_status_cluster_id_ignores_unfiltered_unready_routes_and_accounts_null_route_counters(
    tmp_path: Path,
) -> None:
    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-status-secret",
    }

    def cluster_filter_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/clusters":
            return _page(
                [
                    {"id": 1, "name": "cluster-1", "state": "ready"},
                    {"id": 2, "name": "cluster-2", "state": "ready"},
                ]
            )
        if request.url.path == "/v2/workers":
            return _page([{"id": 11, "name": "w1", "cluster_id": 1, "state": "ready"}])
        if request.url.path == "/v2/gpu-devices":
            return _page([{"id": "11-0", "cluster_id": 1, "vendor": "nvidia"}])
        if request.url.path == "/v2/models":
            return _page(
                [
                    {
                        "id": 101,
                        "name": "m1",
                        "cluster_id": 1,
                        "state": "running",
                        "replicas": 1,
                        "ready_replicas": 1,
                    }
                ]
            )
        if request.url.path == "/v2/model-routes":
            return _page(
                [
                    {
                        "id": 201,
                        "name": "other-cluster-route",
                        "effective_name": "team/other-cluster-route",
                        "targets": 1,
                        "ready_targets": 0,
                    }
                ]
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    code, out, err = _run_cli(
        ["status", "--cluster-id", "1", "--output", "json"],
        env=env,
        client=_mock_client(cluster_filter_handler),
    )
    assert code == int(ExitCode.OK), err
    data = json.loads(out)["data"]
    assert data["healthy"] is True
    assert data["routes"]["filtered_by_cluster"] is False
    assert data["routes"]["not_ready"] == 1
    assert data["attention"] == []

    def null_counter_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/clusters":
            return _page([{"id": 1, "name": "prod", "state": "ready"}])
        if request.url.path in {"/v2/workers", "/v2/gpu-devices", "/v2/models"}:
            return _page([])
        if request.url.path == "/v2/model-routes":
            return _page(
                [
                    {
                        "id": 41,
                        "name": "null-both",
                        "targets": None,
                        "ready_targets": None,
                    },
                    {
                        "id": 42,
                        "name": "null-targets",
                        "targets": None,
                        "ready_targets": 1,
                    },
                ]
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    code, null_out, null_err = _run_cli(
        ["status", "--output", "json"],
        env=env,
        client=_mock_client(null_counter_handler),
    )
    assert code == int(ExitCode.OK), null_err
    null_data = json.loads(null_out)["data"]
    routes = null_data["routes"]
    assert routes["count"] == routes["ready"] + routes["not_ready"] + routes["stopped"]
    assert routes["ready"] == 0
    assert routes["stopped"] == 0
    assert routes["not_ready"] == 2
    assert null_data["healthy"] is False
    assert len(null_data["attention"]) == 2
    assert all(
        item["kind"] == "route" and item["state"] == "not_ready"
        for item in null_data["attention"]
    )


def test_collect_fleet_status_rejects_invalid_cluster_id_and_preserves_pure_python() -> (
    None
):
    client = _mock_client(lambda request: _page([]))
    with pytest.raises(ValidationError):
        collect_fleet_status(client, cluster_id=0)

    with pytest.raises(APIError):
        collect_fleet_status(_mock_client(lambda request: httpx.Response(404, json={})))

    root = Path(__file__).resolve().parents[2]
    owned_runtime_files = [
        root / "src/gpustack_ctl/cli.py",
        root / "src/gpustack_ctl/commands/configuration.py",
        root / "src/gpustack_ctl/commands/status.py",
        root / "src/gpustack_ctl/resources/fleet_status.py",
        root / "src/gpustack_ctl/output/pretty_config.py",
    ]
    for file_path in owned_runtime_files:
        tree = ast.parse(file_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("gpustack", "pydantic")), (
                        file_path,
                        alias.name,
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("gpustack", "pydantic")), (
                    file_path,
                    node.module,
                )
