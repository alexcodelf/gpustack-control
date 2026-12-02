"""Unit tests for the read-only `gpustackctl config check` command."""

from __future__ import annotations

import json
import os
import time
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.core.api_surface import public_api_surface
from gpustack_ctl.core.config import Settings, save_config_profile
from gpustack_ctl.core.exit_codes import ExitCode
from tests.unit.test_cli_contracts import IntegratedFakeClient


def _mock_client(
    handler, *, base_url: str = "https://gpustack.example.com"
) -> SimpleNamespace:
    http = httpx.Client(
        base_url=f"{base_url.rstrip('/')}/v2",
        transport=httpx.MockTransport(handler),
    )
    return SimpleNamespace(
        base_url=base_url.rstrip("/"),
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        close=http.close,
    )


def _run_check(
    argv: list[str],
    *,
    env: dict[str, str],
    client: object | None = None,
) -> tuple[int, str, str]:
    stdout = StringIO()
    stderr = StringIO()
    patches = [
        patch.dict(os.environ, env, clear=True),
        patch("sys.stdin", StringIO()),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ]
    if client is not None:
        patches.append(
            patch("gpustack_ctl.core.context.build_client", return_value=client)
        )
    else:
        patches.append(
            patch(
                "gpustack_ctl.core.context.build_client",
                side_effect=AssertionError("unexpected client construction"),
            )
        )
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def test_configure_and_config_get_remain_strictly_offline(tmp_path: Path) -> None:
    env = {"XDG_CONFIG_HOME": str(tmp_path)}
    code, out, err = _run_check(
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
    assert "gsk-offline-secret" not in out + err

    code, out, err = _run_check(
        ["--profile", "dev", "config", "get", "--output", "json"],
        env=env,
        client=None,
    )
    assert code == int(ExitCode.OK), err
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["data"]["values"]["api_key_set"] is True
    assert "gsk-offline-secret" not in out + err


def test_config_check_healthy_pass_and_contract_shape(tmp_path: Path) -> None:
    config_path = tmp_path / "gpustackctl" / "config.toml"
    save_config_profile(
        profile="dev",
        settings=Settings(
            gpustack_url="https://gpustack.example.com",
            gpustack_api_key="gsk-super-secret",
            gpustack_organization_id="42",
        ),
        path=config_path,
    )
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        assert request.method == "GET"
        assert not request.url.path.startswith("/v1")
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"id": 1, "name": "cluster-a"},
                        {"id": 2, "name": "cluster-b"},
                    ],
                    "pagination": {"totalPage": 1, "total": 2},
                },
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    code, out, err = _run_check(
        ["--profile", "dev", "config", "check", "--output", "json"],
        env={"XDG_CONFIG_HOME": str(tmp_path)},
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.OK), err
    assert err == ""
    assert "gsk-super-secret" not in out

    payload = json.loads(out)
    assert payload["ok"] is True
    assert (
        payload["summary"]
        == "Configuration and GPUStack management connectivity verified."
    )
    assert payload["meta"]["command"] == "gpustackctl config check"
    assert payload["warnings"] == []

    data = payload["data"]
    assert data["healthy"] is True
    assert data["read_only"] is True
    assert data["inference_request_count"] == 0
    assert data["profile"] == {
        "selected": "dev",
        "url": "https://gpustack.example.com",
        "organization_id": "42",
        "api_key_configured": True,
        "sources": {
            "profile": "argument:--profile",
            "url": "profile:dev",
            "api_key": "profile:dev",
            "organization_id": "profile:dev",
        },
    }

    checks = data["checks"]
    assert [item["name"] for item in checks] == [
        "config_file",
        "tls_and_proxy",
        "server_openapi",
        "management_auth",
    ]
    assert [item["status"] for item in checks] == ["ok", "ok", "ok", "ok"]
    assert checks[2]["server_version"] == "2.3.1"
    assert isinstance(checks[2]["latency_ms"], float)
    assert checks[2]["latency_ms"] >= 0.0
    assert checks[3]["visible_clusters"] == 2
    assert requests == [("GET", "/openapi.json"), ("GET", "/v2/clusters")]


def test_config_check_works_with_integrated_fake_client(tmp_path: Path) -> None:
    fake_client = IntegratedFakeClient()
    fake_client.openapi_document["info"] = {"version": "2.3.1"}
    code, out, err = _run_check(
        ["config", "check", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-fake-secret",
        },
        client=fake_client,
    )
    assert code == int(ExitCode.OK), err
    payload = json.loads(out)
    assert payload["data"]["healthy"] is True
    checks = {item["name"]: item for item in payload["data"]["checks"]}
    assert checks["server_openapi"]["server_version"] == "2.3.1"
    assert checks["management_auth"]["visible_clusters"] == 1
    assert "gsk-fake-secret" not in out + err


@pytest.mark.parametrize("include_file_key", [True, False])
def test_config_check_rejects_0644_insecure_permissions(
    tmp_path: Path, include_file_key: bool
) -> None:
    config_dir = tmp_path / "gpustackctl"
    config_dir.mkdir(mode=0o700)
    config_path = config_dir / "config.toml"
    lines = [
        'default_profile = "dev"',
        "",
        '[profiles."dev"]',
        'url = "https://gpustack.example.com"',
    ]
    if include_file_key:
        lines.append('api_key = "gsk-file-secret"')
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config_path.chmod(0o644)

    env = {"XDG_CONFIG_HOME": str(tmp_path)}
    if not include_file_key:
        env["GPUSTACK_API_KEY"] = "gsk-env-secret"

    code, out, err = _run_check(
        ["config", "check", "--output", "json"],
        env=env,
        client=None,
    )
    assert code == int(ExitCode.CONFIG_ERROR)
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["errors"][0]["code"] == "config_error"
    assert payload["errors"][0]["details"]["reason"] == "config_credentials_not_private"
    assert payload["errors"][0]["details"]["mode"] == "0644"
    assert payload["errors"][0]["details"]["path"] == str(config_path)
    assert (
        f"Run 'chmod 600 {config_path}' before retrying."
        in payload["errors"][0]["message"]
    )
    assert payload["errors"][0]["details"]["suggested_commands"] == [
        f"chmod 600 {config_path}",
        "gpustackctl configure",
    ]
    assert payload["data"]["healthy"] is False
    assert [c["status"] for c in payload["data"]["checks"]] == [
        "failed",
        "skipped",
        "skipped",
        "skipped",
    ]
    assert "gsk-file-secret" not in out + err
    assert "gsk-env-secret" not in out + err


def test_config_check_rejects_malformed_toml(tmp_path: Path) -> None:
    config_dir = tmp_path / "gpustackctl"
    config_dir.mkdir(mode=0o700)
    config_path = config_dir / "config.toml"
    config_path.write_text('[profiles."dev"\nurl = "unterminated\n', encoding="utf-8")
    config_path.chmod(0o600)

    code, out, _ = _run_check(
        ["config", "check", "--output", "json"],
        env={"XDG_CONFIG_HOME": str(tmp_path)},
        client=None,
    )
    assert code == int(ExitCode.CONFIG_ERROR)
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["errors"][0]["code"] == "config_error"
    assert payload["errors"][0]["details"]["reason"] == "config_input_invalid"
    assert payload["data"]["healthy"] is False
    assert payload["data"]["checks"][0]["name"] == "config_file"
    assert payload["data"]["checks"][0]["status"] == "failed"
    assert all(c["status"] == "skipped" for c in payload["data"]["checks"][1:])


def test_config_check_reports_missing_and_invalid_urls_without_secret_leakage(
    tmp_path: Path,
) -> None:
    code, out, _ = _run_check(
        ["config", "check", "--output", "json"],
        env={"XDG_CONFIG_HOME": str(tmp_path)},
        client=None,
    )
    assert code == int(ExitCode.CONFIG_ERROR)
    missing_payload = json.loads(out)
    assert missing_payload["errors"][0]["details"]["missing"] == "GPUSTACK_URL"
    assert [c["status"] for c in missing_payload["data"]["checks"]] == [
        "ok",
        "failed",
        "skipped",
        "skipped",
    ]

    code, out, err = _run_check(
        ["config", "check", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://admin:embedded-url-secret@gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-key-secret",
        },
        client=None,
    )
    assert code == int(ExitCode.CONFIG_ERROR)
    bad_url_payload = json.loads(out)
    assert bad_url_payload["errors"][0]["details"]["reason"] == "server_url_invalid"
    assert bad_url_payload["data"]["profile"]["url"] == "https://gpustack.example.com"
    assert "embedded-url-secret" not in out + err
    assert "gsk-key-secret" not in out + err


def test_config_check_reports_missing_api_key_without_connecting(
    tmp_path: Path,
) -> None:
    code, out, err = _run_check(
        ["config", "check", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://gpustack.example.com",
        },
        client=None,
    )
    assert code == int(ExitCode.CONFIG_ERROR)
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["errors"][0]["code"] == "config_error"
    assert payload["errors"][0]["details"]["missing"] == "GPUSTACK_API_KEY"
    assert payload["data"]["profile"]["api_key_configured"] is False
    assert [c["status"] for c in payload["data"]["checks"]] == [
        "ok",
        "ok",
        "skipped",
        "failed",
    ]
    assert err == ""


def test_config_check_rejects_missing_ssl_cert_file_and_invalid_state_dir(
    tmp_path: Path,
) -> None:
    missing_ca = tmp_path / "missing-ca.pem"
    code, out, _ = _run_check(
        ["config", "check", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-secret",
            "SSL_CERT_FILE": str(missing_ca),
        },
        client=None,
    )
    assert code == int(ExitCode.CONFIG_ERROR)
    ca_payload = json.loads(out)
    assert ca_payload["errors"][0]["details"]["reason"] == "tls_ca_invalid"
    assert [c["status"] for c in ca_payload["data"]["checks"]] == [
        "ok",
        "failed",
        "skipped",
        "skipped",
    ]

    occupied_file = tmp_path / "not-a-dir"
    occupied_file.write_text("occupied", encoding="utf-8")
    code, out, _ = _run_check(
        ["config", "check", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-secret",
            "GPUSTACKCTL_STATE_DIR": str(occupied_file),
        },
        client=None,
    )
    assert code == int(ExitCode.CONFIG_ERROR)
    state_payload = json.loads(out)
    assert (
        state_payload["errors"][0]["details"]["reason"] == "state_directory_unavailable"
    )
    assert state_payload["data"]["checks"][0]["status"] == "failed"


@pytest.mark.parametrize("status_code", [401, 403])
def test_config_check_maps_http_401_and_403_to_remote_access_denied(
    tmp_path: Path, status_code: int
) -> None:
    def clusters_denied(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}})
        return httpx.Response(status_code, json={"detail": "Invalid API key"})

    code, out, err = _run_check(
        ["config", "check", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-rejected-secret",
        },
        client=_mock_client(clusters_denied),
    )
    assert code == int(ExitCode.API_ERROR)
    payload = json.loads(out)
    assert payload["ok"] is False
    assert payload["errors"][0]["code"] == "remote_access_denied"
    assert payload["errors"][0]["details"]["status_code"] == status_code
    assert payload["data"]["healthy"] is False
    checks = {c["name"]: c for c in payload["data"]["checks"]}
    assert checks["server_openapi"]["status"] == "ok"
    assert checks["server_openapi"]["server_version"] == "2.3.1"
    assert checks["management_auth"]["status"] == "failed"
    assert str(status_code) in checks["management_auth"]["detail"]
    assert "gsk-rejected-secret" not in out + err


def test_config_check_still_probes_clusters_when_openapi_requires_auth(
    tmp_path: Path,
) -> None:
    visited: list[str] = []

    def both_auth_gated(request: httpx.Request) -> httpx.Response:
        visited.append(request.url.path)
        return httpx.Response(401, json={"detail": "Unauthorized"})

    code, out, _ = _run_check(
        ["config", "check", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-expired-secret",
        },
        client=_mock_client(both_auth_gated),
    )
    assert code == int(ExitCode.API_ERROR)
    payload = json.loads(out)
    assert visited == ["/openapi.json", "/v2/clusters"]
    assert payload["errors"][0]["code"] == "remote_access_denied"
    checks = {c["name"]: c for c in payload["data"]["checks"]}
    assert checks["server_openapi"]["status"] == "failed"
    assert checks["management_auth"]["status"] == "failed"


def test_config_check_handles_unreachable_server_and_read_timeout(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def unreachable(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        raise httpx.ConnectError("Connection refused", request=request)

    code, out, _ = _run_check(
        ["config", "check", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-secret",
        },
        client=_mock_client(unreachable),
    )
    assert code == int(ExitCode.API_ERROR)
    payload = json.loads(out)
    assert payload["errors"][0]["code"] == "remote_unavailable"
    assert calls == ["/openapi.json"]
    checks = {c["name"]: c for c in payload["data"]["checks"]}
    assert checks["server_openapi"]["status"] == "failed"
    assert checks["management_auth"]["status"] == "skipped"

    def slow_handler(request: httpx.Request) -> httpx.Response:
        time.sleep(0.1)
        return httpx.Response(200, json={"info": {"version": "2.3.1"}})

    code, out, _ = _run_check(
        ["config", "check", "--read-timeout", "0.02", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-secret",
        },
        client=_mock_client(slow_handler),
    )
    assert code == int(ExitCode.API_ERROR)
    assert json.loads(out)["errors"][0]["code"] == "read_timeout"


def test_config_check_env_overrides_proxy_bypass_and_secret_nondisclosure(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "gpustackctl" / "config.toml"
    save_config_profile(
        profile="dev",
        settings=Settings(
            gpustack_url="https://stored.example.com",
            gpustack_api_key="gsk-stored-secret",
            gpustack_organization_id="10",
        ),
        path=config_path,
    )

    def loopback_ok(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.0"}})
        return httpx.Response(
            200,
            json={
                "items": [{"id": 1, "name": "local"}],
                "pagination": {"totalPage": 1, "total": 1},
            },
        )

    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "http://127.0.0.1:8080",
        "GPUSTACK_API_KEY": "gsk-override-secret",
        "GPUSTACK_ORGANIZATION_ID": "99",
        "HTTPS_PROXY": "http://proxyuser:proxypass@proxy.example.com:8080",
        "NO_PROXY": "localhost",
    }

    for output_mode in ("json", "pretty"):
        code, out, err = _run_check(
            ["config", "check", "--output", output_mode],
            env=env,
            client=_mock_client(loopback_ok, base_url="http://127.0.0.1:8080"),
        )
        assert code == int(ExitCode.OK), err
        combined = out + err
        for secret in (
            "gsk-stored-secret",
            "gsk-override-secret",
            "proxyuser",
            "proxypass",
        ):
            assert secret not in combined

        if output_mode == "json":
            payload = json.loads(out)
            assert payload["data"]["healthy"] is True
            assert payload["data"]["profile"] == {
                "selected": "dev",
                "url": "http://127.0.0.1:8080",
                "organization_id": "99",
                "api_key_configured": True,
                "sources": {
                    "profile": "config:default_profile",
                    "url": "environment:GPUSTACK_URL",
                    "api_key": "environment:GPUSTACK_API_KEY",
                    "organization_id": "environment:GPUSTACK_ORGANIZATION_ID",
                },
            }
            checks = {c["name"]: c for c in payload["data"]["checks"]}
            assert checks["config_file"]["status"] == "warning"
            assert checks["tls_and_proxy"]["status"] == "ok"
            assert "bypassed for literal IP host" in checks["tls_and_proxy"]["detail"]
            assert any(
                w["code"] == "environment_overrides_active" for w in payload["warnings"]
            )


def test_config_check_warns_on_non_loopback_cleartext_http_and_registers_api_surface(
    tmp_path: Path,
) -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}})
        return httpx.Response(
            200, json={"items": [], "pagination": {"totalPage": 0, "total": 0}}
        )

    code, out, _ = _run_check(
        ["config", "check", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "http://gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-http-secret",
        },
        client=_mock_client(ok_handler, base_url="http://gpustack.example.com"),
    )
    assert code == int(ExitCode.OK)
    payload = json.loads(out)
    assert payload["data"]["healthy"] is True
    checks = {c["name"]: c for c in payload["data"]["checks"]}
    assert checks["tls_and_proxy"]["status"] == "warning"
    assert any(w["code"] == "cleartext_http_url" for w in payload["warnings"])
    assert "gsk-http-secret" not in out

    parser = build_parser()
    parsed = parser.parse_args(["config", "check"])
    assert parsed.read_timeout == 30.0
    assert not hasattr(parsed, "yes")

    surface = public_api_surface()
    entry = next(
        item for item in surface["entries"] if item["command"] == "config check"
    )
    assert entry == {
        "command": "config check",
        "kind": "read",
        "resources": ["openapi", "clusters", "users", "organizations", "api_keys"],
    }


def test_config_check_blocks_credential_server_mismatch_and_bad_inputs(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "gpustackctl" / "config.toml"
    save_config_profile(
        profile="dev",
        settings=Settings(
            gpustack_url="https://dev.example.com",
            gpustack_api_key="gsk-dev-secret",
        ),
        path=config_path,
    )

    # Setting GPUSTACK_URL to another server without GPUSTACK_API_KEY fails closed.
    code, out, err = _run_check(
        ["config", "check", "--pretty"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://other.example.com",
        },
        client=None,
    )
    assert code == int(ExitCode.CONFIG_ERROR)
    assert out == ""
    assert "gsk-dev-secret" not in err

    # Non-numeric or non-positive GPUSTACK_ORGANIZATION_ID fails with ConfigError before building a client.
    for bad_org in ("not-numeric", "0", "000"):
        code, out, _ = _run_check(
            ["config", "check", "--output", "json"],
            env={
                "XDG_CONFIG_HOME": str(tmp_path),
                "GPUSTACK_ORGANIZATION_ID": bad_org,
            },
            client=None,
        )
        assert code == int(ExitCode.CONFIG_ERROR)
        assert (
            json.loads(out)["errors"][0]["details"]["reason"]
            == "organization_id_invalid"
        )

    # Zero organization_id in config_check Namespace fails too.
    from gpustack_ctl.core.errors import ConfigError
    from gpustack_ctl.resources.config_check import run_config_check

    with pytest.raises(ConfigError) as zero_exc:
        run_config_check(
            SimpleNamespace(profile=None, organization_id=0, check_tenant=False),
            SimpleNamespace(),
            env={"XDG_CONFIG_HOME": str(tmp_path)},
        )
    assert zero_exc.value.details["reason"] == "organization_id_invalid"

    # Non-positive --read-timeout fails at parse time with exit code 2.
    code, out, _ = _run_check(
        ["config", "check", "--read-timeout", "0", "--output", "json"],
        env={"XDG_CONFIG_HOME": str(tmp_path)},
        client=None,
    )
    assert code == int(ExitCode.ARGUMENT_ERROR)
    assert json.loads(out)["errors"][0]["code"] == "argument_error"


@pytest.mark.slow
def test_config_check_end_to_end_over_loopback_http(tmp_path: Path) -> None:
    from tests.unit.cli_runtime_support import http_cli

    def loopback_service(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "loopback-cluster"}],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    with http_cli(tmp_path, SimpleNamespace(handler=loopback_service)) as (
        service,
        cli,
        _,
    ):
        result = cli("config", "check")
        assert result["ok"] is True
        assert result["data"]["healthy"] is True
        assert result["data"]["read_only"] is True
        assert result["data"]["inference_request_count"] == 0
        checks = {item["name"]: item for item in result["data"]["checks"]}
        assert checks["server_openapi"]["status"] == "ok"
        assert checks["server_openapi"]["server_version"] == "2.3.1"
        assert checks["management_auth"]["status"] == "ok"
        assert checks["management_auth"]["visible_clusters"] == 1
        assert [(r.method, r.url.path) for r in service.wire_calls] == [
            ("GET", "/openapi.json"),
            ("GET", "/v2/clusters"),
        ]


def test_config_check_tenant_scope_paginates_past_first_page_for_pinned_keys(
    tmp_path: Path,
) -> None:
    api_key_pages: list[tuple[int, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        if path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "default"}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if path == "/v2/users/me":
            return httpx.Response(
                200, json={"id": 5, "username": "alice", "is_admin": False}
            )
        if path == "/v2/users/me/organizations":
            return httpx.Response(
                200,
                json=[
                    {
                        "role": "MEMBER",
                        "organization": {
                            "id": 42,
                            "name": "team-42",
                            "is_personal": False,
                        },
                    }
                ],
            )
        if path == "/v2/api-keys":
            page = int(request.url.params.get("page", "1"))
            per_page = int(request.url.params.get("perPage", "100"))
            api_key_pages.append((page, per_page))
            if page == 1:
                items = [
                    {
                        "id": idx,
                        "name": f"key-{idx}",
                        "owner_principal_id": 42,
                        "scope": ["inference"],
                    }
                    for idx in range(1, per_page + 1)
                ]
            else:
                items = [
                    {
                        "id": per_page + 1,
                        "name": "late-pinned-key",
                        "owner_principal_id": 77,
                        "scope": ["inference"],
                    }
                ]
            return httpx.Response(
                200,
                json={
                    "items": items,
                    "pagination": {
                        "page": page,
                        "perPage": per_page,
                        "totalPage": 2,
                        "total": per_page + 1,
                    },
                },
            )
        raise AssertionError(f"Unexpected path: {path}")

    code, out, err = _run_check(
        ["config", "check", "--check-tenant", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-secret",
            "GPUSTACK_ORGANIZATION_ID": "42",
        },
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.OK), err
    assert api_key_pages == [(1, 100), (2, 100)]
    payload = json.loads(out)
    assert [w["code"] for w in payload["warnings"]] == [
        "organization_header_ignored_by_pinned_key"
    ]
    assert payload["warnings"][0]["details"]["observed_owner_principal_id"] == 77


def test_config_check_tenant_scope_caps_api_key_scan_at_10_pages(
    tmp_path: Path,
) -> None:
    api_key_pages: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        if path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "default"}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if path == "/v2/users/me":
            return httpx.Response(
                200, json={"id": 5, "username": "alice", "is_admin": False}
            )
        if path == "/v2/users/me/organizations":
            return httpx.Response(
                200,
                json=[
                    {
                        "role": "MEMBER",
                        "organization": {
                            "id": 42,
                            "name": "team-42",
                            "is_personal": False,
                        },
                    }
                ],
            )
        if path == "/v2/api-keys":
            page = int(request.url.params.get("page", "1"))
            per_page = int(request.url.params.get("perPage", "100"))
            api_key_pages.append(page)
            start = (page - 1) * per_page + 1
            items = [
                {
                    "id": idx,
                    "name": f"key-{idx}",
                    "owner_principal_id": 42,
                    "scope": ["inference"],
                }
                for idx in range(start, start + per_page)
            ]
            return httpx.Response(
                200,
                json={
                    "items": items,
                    "pagination": {
                        "page": page,
                        "perPage": per_page,
                        "totalPage": 15,
                        "total": 1500,
                    },
                },
            )
        raise AssertionError(f"Unexpected path: {path}")

    code, out, err = _run_check(
        ["config", "check", "--check-tenant", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-secret",
            "GPUSTACK_ORGANIZATION_ID": "42",
        },
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.OK), err
    assert api_key_pages == list(range(1, 11))
    payload = json.loads(out)
    assert [w["code"] for w in payload["warnings"]] == ["tenant_scope_probe_truncated"]
    assert payload["warnings"][0]["details"]["scanned_keys"] == 1000


def test_config_whoami_json_pretty_warnings_and_error_handling(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/users/me":
            return httpx.Response(
                200, json={"id": 5, "username": "alice", "is_admin": False}
            )
        if path == "/v2/users/me/organizations":
            return httpx.Response(
                200,
                json=[
                    {
                        "role": "MEMBER",
                        "organization": {
                            "id": 42,
                            "name": "team-42",
                            "is_personal": False,
                        },
                    }
                ],
            )
        if path == "/v2/api-keys":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 9,
                            "name": "pinned",
                            "owner_principal_id": 77,
                            "scope": ["inference"],
                        }
                    ],
                    "pagination": {"page": 1, "perPage": 100, "totalPage": 1},
                },
            )
        raise AssertionError(f"Unexpected path: {path}")

    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-secret",
        "GPUSTACK_ORGANIZATION_ID": "99",
    }
    code, out, err = _run_check(
        ["config", "whoami", "--output", "json"],
        env=env,
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.OK), err
    payload = json.loads(out)
    assert payload["meta"]["command"] == "gpustackctl config whoami"
    assert payload["data"]["read_only"] is True
    assert payload["data"]["inference_request_count"] == 0
    assert payload["data"]["principal"] == {
        "id": 5,
        "username": "alice",
        "is_admin": False,
    }
    assert payload["data"]["organization_count"] == 1
    assert payload["data"]["organizations"] == [
        {"id": 42, "name": "team-42", "is_personal": False, "role": "MEMBER"}
    ]
    assert [w["code"] for w in payload["warnings"]] == [
        "organization_scope_not_in_memberships",
        "organization_header_ignored_by_pinned_key",
    ]
    assert "gsk-secret" not in out

    # Pretty output renders identity fields and organizations table without secrets.
    code, out, err = _run_check(
        ["config", "whoami", "--pretty"],
        env={**env, "GPUSTACK_ORGANIZATION_ID": "42"},
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.OK), err
    assert "alice" in out
    assert "team-42" in out
    assert "MEMBER" in out
    assert "gsk-secret" not in out

    # Partial probe succeeds with warning when /v2/users/me fails but organizations succeed.
    def partial_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/users/me":
            return httpx.Response(403, json={"detail": "forbidden"})
        if request.url.path == "/v2/users/me/organizations":
            return httpx.Response(
                200,
                json=[
                    {"id": 42, "name": "team-42", "is_personal": False, "role": "ADMIN"}
                ],
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    code, out, err = _run_check(
        ["config", "whoami", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-secret",
        },
        client=_mock_client(partial_handler),
    )
    assert code == int(ExitCode.OK), err
    partial_payload = json.loads(out)
    assert partial_payload["data"]["principal"] is None
    assert partial_payload["data"]["organization_count"] == 1
    assert [w["code"] for w in partial_payload["warnings"]] == [
        "tenant_scope_probe_incomplete"
    ]

    # When both endpoints fail, config whoami exits 4 with remote_access_denied.
    def denied_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "unauthorized"})

    code, out, _ = _run_check(
        ["config", "whoami", "--output", "json"],
        env={
            "XDG_CONFIG_HOME": str(tmp_path),
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "gsk-secret",
        },
        client=_mock_client(denied_handler),
    )
    assert code == int(ExitCode.API_ERROR)
    assert json.loads(out)["errors"][0]["code"] == "remote_access_denied"


def test_config_check_probes_healthy_json_and_pretty(tmp_path: Path) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "default"}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if request.url.path == "/healthz":
            return httpx.Response(200, json="ok")
        if request.url.path == "/readyz":
            return httpx.Response(200, text="ok")
        if request.url.path == "/version":
            return httpx.Response(
                200, json={"version": "2.3.1", "git_commit": "abc1234"}
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-probes-secret",
    }
    code, out, err = _run_check(
        ["config", "check", "--probes", "--output", "json"],
        env=env,
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.OK), err
    assert seen == ["/openapi.json", "/v2/clusters", "/healthz", "/readyz", "/version"]
    payload = json.loads(out)
    assert payload["data"]["healthy"] is True
    assert payload["warnings"] == []
    checks = {item["name"]: item for item in payload["data"]["checks"]}
    assert checks["server_probes"]["status"] == "ok"
    assert checks["server_probes"]["healthz"] == "ok"
    assert checks["server_probes"]["readyz"] == "ok"
    assert checks["server_probes"]["version"] == "2.3.1"
    assert checks["server_probes"]["git_commit"] == "abc1234"
    assert "gsk-probes-secret" not in out + err

    seen.clear()
    code, pretty_out, pretty_err = _run_check(
        ["config", "check", "--probes", "--pretty"],
        env=env,
        client=_mock_client(handler),
    )
    assert code == int(ExitCode.OK), pretty_err
    assert "server_probes" in pretty_out
    assert "Server probes:" in pretty_out
    assert "- healthz: ok" in pretty_out
    assert "- readyz: ok" in pretty_out
    assert "- version: 2.3.1" in pretty_out
    assert "- git_commit: abc1234" in pretty_out
    assert "gsk-probes-secret" not in pretty_out + pretty_err

    parser = build_parser()
    assert parser.parse_args(["config", "check"]).probes is False
    assert parser.parse_args(["config", "check", "--probes"]).probes is True


def test_config_check_probes_treats_404_as_not_exposed_and_5xx_as_degraded(
    tmp_path: Path,
) -> None:
    def not_exposed_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={"items": [], "pagination": {"totalPage": 1, "total": 0}},
            )
        if request.url.path in {"/healthz", "/readyz", "/version"}:
            return httpx.Response(404, json={"detail": "Not Found"})
        raise AssertionError(f"Unexpected path: {request.url.path}")

    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-secret",
    }
    code, out, err = _run_check(
        ["config", "check", "--probes", "--output", "json"],
        env=env,
        client=_mock_client(not_exposed_handler),
    )
    assert code == int(ExitCode.OK), err
    payload = json.loads(out)
    assert payload["data"]["healthy"] is True
    assert payload["warnings"] == []
    checks = {item["name"]: item for item in payload["data"]["checks"]}
    assert checks["server_probes"]["status"] == "not_exposed"
    assert checks["server_probes"]["healthz"] == "not_exposed"
    assert checks["server_probes"]["readyz"] == "not_exposed"
    assert checks["server_probes"]["version"] is None
    assert checks["server_probes"]["git_commit"] is None

    def degraded_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={"items": [], "pagination": {"totalPage": 1, "total": 0}},
            )
        if request.url.path == "/healthz":
            return httpx.Response(200, text="ok")
        if request.url.path == "/readyz":
            return httpx.Response(503, text="not ready")
        if request.url.path == "/version":
            return httpx.Response(500, text="internal error")
        raise AssertionError(f"Unexpected path: {request.url.path}")

    code, out, err = _run_check(
        ["config", "check", "--probes", "--output", "json"],
        env=env,
        client=_mock_client(degraded_handler),
    )
    assert code == int(ExitCode.OK), err
    degraded_payload = json.loads(out)
    assert degraded_payload["data"]["healthy"] is True
    checks = {item["name"]: item for item in degraded_payload["data"]["checks"]}
    assert checks["server_probes"]["status"] == "degraded"
    assert checks["server_probes"]["healthz"] == "ok"
    assert checks["server_probes"]["readyz"] == "http_503"
    assert checks["server_probes"]["version"] is None
    assert [w["code"] for w in degraded_payload["warnings"]] == [
        "server_probes_degraded"
    ]
    assert degraded_payload["warnings"][0]["details"]["failed_probes"] == [
        "/readyz (http_503)",
        "/version (http_500)",
    ]

    # Auth failure skips server_probes when --probes is enabled.
    def auth_fail_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        return httpx.Response(401, json={"detail": "unauthorized"})

    code, out, _ = _run_check(
        ["config", "check", "--probes", "--output", "json"],
        env=env,
        client=_mock_client(auth_fail_handler),
    )
    assert code == int(ExitCode.API_ERROR)
    failed_checks = {item["name"]: item for item in json.loads(out)["data"]["checks"]}
    assert failed_checks["server_probes"]["status"] == "skipped"

    # Slow /healthz honors --read-timeout.
    def slow_probe_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={"items": [], "pagination": {"totalPage": 1, "total": 0}},
            )
        time.sleep(0.1)
        return httpx.Response(200, text="ok")

    code, out, _ = _run_check(
        ["config", "check", "--probes", "--read-timeout", "0.02", "--output", "json"],
        env=env,
        client=_mock_client(slow_probe_handler),
    )
    assert code == int(ExitCode.API_ERROR)
    assert json.loads(out)["errors"][0]["code"] == "read_timeout"
