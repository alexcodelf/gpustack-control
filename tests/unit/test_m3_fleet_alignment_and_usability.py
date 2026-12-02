"""Targeted unit tests for Milestone M3 fleet, backend, route, and API-key alignment."""

from __future__ import annotations

import io
import json
from typing import Any

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.errors import ExitCode
from gpustack_ctl.output.envelope import print_pretty


def _render_pretty(command: str, payload: dict[str, Any]) -> str:
    buf = io.StringIO()
    enriched = {
        "ok": True,
        **payload,
        "meta": {**payload.get("meta", {}), "command": f"gpustackctl {command}"},
    }
    print_pretty(enriched, stream=buf)
    return buf.getvalue()


class _M3MockServer:
    """Minimal stateful httpx mock covering retained M3 endpoints."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, str], Any]] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        method = request.method.upper()
        path = request.url.path
        query = dict(request.url.params)
        body: Any = None
        if request.content:
            try:
                body = json.loads(request.content.decode("utf-8"))
            except Exception:
                body = request.content.decode("utf-8", errors="replace")
        self.requests.append((method, path, query, body))

        if path == "/v2/clusters" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 1,
                            "name": "prod",
                            "provider": "Docker",
                            "state": "ready",
                            "gpu_instance_enabled": True,
                        }
                    ],
                    "pagination": {"page": 1, "perPage": 100, "totalPage": 1},
                },
            )

        if path == "/v2/workers" and method == "GET":
            if query.get("watch") == "true":
                evt = {
                    "type": "ADDED",
                    "data": {"id": 1, "name": "worker-1", "state": "ready"},
                }
                return httpx.Response(
                    200,
                    content=(json.dumps(evt) + "\n").encode("utf-8"),
                )
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"id": 1, "name": "worker-1", "state": "ready", "labels": {}}
                    ],
                    "pagination": {"page": 1, "perPage": 100, "totalPage": 1},
                },
            )
        if path == "/v2/workers/1" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "id": 1,
                    "name": "worker-1",
                    "state": "ready",
                    "labels": {"zone": "az1"},
                    "maintenance": {"enabled": False, "message": None},
                },
            )

        if path == "/v2/gpu-devices" and method == "GET":
            if query.get("watch") == "true":
                evt = {
                    "type": "ADDED",
                    "data": {"id": "w1:0", "name": "H100", "index": 0},
                }
                return httpx.Response(
                    200,
                    content=(json.dumps(evt) + "\n").encode("utf-8"),
                )
            return httpx.Response(
                200,
                json={
                    "items": [{"id": "w1:0", "name": "H100", "temperature": 42}],
                    "pagination": {"page": 1, "perPage": 100, "totalPage": 1},
                },
            )

        if path == "/v2/inference-backends/list" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 1,
                            "backend_name": "vllm",
                            "backend_source": "built_in",
                            "default_backend_param": ["--tensor-parallel-size"],
                            "common_parameters": ["--port"],
                        }
                    ]
                },
            )
        if path == "/v2/inference-backends" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 7,
                            "backend_name": "custom-vllm",
                            "backend_source": "custom",
                        }
                    ],
                    "pagination": {"page": 1, "perPage": 100, "totalPage": 1},
                },
            )

        if path == "/v2/model-routes" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 7, "name": "demo", "categories": ["llm"]}],
                    "pagination": {"page": 1, "perPage": 100, "totalPage": 1},
                },
            )
        if path == "/v2/model-routes/7" and method == "GET":
            return httpx.Response(
                200,
                json={"id": 7, "name": "demo", "access_policy": "authed"},
            )

        if path == "/v2/model-route-targets" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 8, "name": "t1", "route_id": 7, "weight": 100}],
                    "pagination": {"page": 1, "perPage": 100, "totalPage": 1},
                },
            )
        if path == "/v2/model-route-targets/8" and method == "GET":
            return httpx.Response(
                200, json={"id": 8, "name": "t1", "route_id": 7, "weight": 100}
            )

        if path == "/v2/api-keys" and method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 4, "name": "k1"}],
                    "pagination": {"page": 1, "perPage": 100, "totalPage": 1},
                },
            )

        return httpx.Response(404, json={"message": f"Not mocked: {method} {path}"})


def _make_client(srv: _M3MockServer) -> Any:
    http = httpx.Client(
        base_url="http://mock-gpustack/v2",
        transport=srv.transport(),
    )

    class _AdapterWrapper:
        def __init__(self, inner: httpx.Client) -> None:
            self._inner = inner
            self.base_url = "http://mock-gpustack"
            self.versioned_url = "http://mock-gpustack/v2"

        def get_httpx_client(self) -> httpx.Client:
            return self._inner

        def with_headers(self, _headers: dict[str, str]) -> _AdapterWrapper:
            return self

        def close(self) -> None:
            self._inner.close()

    return type(
        "MockClient",
        (),
        {"http_client": _AdapterWrapper(http), "close": http.close},
    )()


def _invoke(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    srv: _M3MockServer,
    argv: list[str],
) -> tuple[int, str, Any]:
    monkeypatch.setenv("GPUSTACK_URL", "http://mock-gpustack")
    monkeypatch.setenv("GPUSTACK_API_KEY", "test-mgmt-token")
    monkeypatch.delenv("GPUSTACK_ORGANIZATION_ID", raising=False)
    client = _make_client(srv)
    monkeypatch.setattr(
        "gpustack_ctl.core.context.build_client", lambda _s, c=client: c
    )
    try:
        code = main([*argv, "--no-input", "--output", "json"])
    finally:
        client.close()
    out = capsys.readouterr().out
    try:
        payload = json.loads(out)
    except json.JSONDecodeError:
        payload = None
    return code, out, payload


def test_clusters_list_gpu_instance_enabled_filter(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    srv = _M3MockServer()
    code, _, _ = _invoke(
        monkeypatch,
        capsys,
        srv,
        ["clusters", "list", "--gpu-instance-enabled", "true"],
    )
    assert code == 0
    assert srv.requests[-1][2]["gpu_instance_enabled"] == "true"


def test_backends_catalog_and_pruned_sort_by_rejection(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    srv = _M3MockServer()
    code, _, payload = _invoke(
        monkeypatch,
        capsys,
        srv,
        ["backends", "catalog", "--cluster-id", "1"],
    )
    assert code == 0
    assert payload["data"]["items"][0]["default_backend_param"] == [
        "--tensor-parallel-size"
    ]

    # --sort-by was removed from backends list (uses_order_by=False upstream)
    before = len(srv.requests)
    code, _, payload = _invoke(
        monkeypatch,
        capsys,
        srv,
        ["backends", "list", "--sort-by", "id"],
    )
    assert code == int(ExitCode.ARGUMENT_ERROR)
    assert payload["errors"][0]["code"] == "argument_error"
    assert "unrecognized argument" in payload["errors"][0]["message"]
    assert "--sort-by" in payload["errors"][0]["message"]
    assert srv.requests[before:] == []


def test_watch_jsonl_retained_and_pruned_list_commands(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    srv = _M3MockServer()
    for cmd, resource, expected_item in (
        (
            ["workers", "list"],
            "worker",
            {"id": 1, "name": "worker-1", "state": "ready"},
        ),
        (
            ["gpu-devices", "list"],
            "gpu_device",
            {"id": "w1:0", "name": "H100", "index": 0},
        ),
    ):
        monkeypatch.setenv("GPUSTACK_URL", "http://mock-gpustack")
        monkeypatch.setenv("GPUSTACK_API_KEY", "test-mgmt-token")
        client = _make_client(srv)
        monkeypatch.setattr(
            "gpustack_ctl.core.context.build_client",
            lambda _s, c=client: c,
        )
        try:
            code = main(
                [
                    *cmd,
                    "--watch",
                    "--max-events",
                    "1",
                    "--no-input",
                    "--output",
                    "jsonl",
                ]
            )
        finally:
            client.close()
        out = capsys.readouterr().out
        assert code == 0, (cmd, out)
        frames = [json.loads(line) for line in out.splitlines() if line.strip()]
        created = [frame for frame in frames if frame["type"] == "created"]
        assert len(created) == 1, (cmd, frames)
        assert created[0]["data"]["event_type"] == "created"
        assert created[0]["data"]["item"] == expected_item
        end_frames = [frame for frame in frames if frame["type"] == "end"]
        assert len(end_frames) == 1, (cmd, frames)
        assert end_frames[0]["data"]["event_count"] == 1
        assert end_frames[0]["data"]["reason"] == "max_events"
        assert frames[0]["type"] == "start"
        assert frames[0]["data"]["resource"] == resource

    # Non-watchable list commands reject --watch locally without HTTP calls.
    for cmd in (
        ["clusters", "list"],
        ["routes", "list"],
        ["route-targets", "list"],
        ["api-keys", "list"],
        ["model-providers", "list"],
        ["backends", "list"],
    ):
        before = len(srv.requests)
        code, _, payload = _invoke(monkeypatch, capsys, srv, [*cmd, "--watch"])
        assert code == int(ExitCode.ARGUMENT_ERROR), cmd
        error = payload["errors"][0]
        assert error["code"] == "argument_error", cmd
        assert "unrecognized argument" in error["message"], cmd
        assert "--watch" in error["message"], cmd
        assert srv.requests[before:] == []


def test_dry_run_across_retained_m3_writes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    srv = _M3MockServer()
    for cmd in (
        ["routes", "create", "--name", "r-new", "--dry-run"],
        ["routes", "delete", "7", "--dry-run"],
        ["routes", "policy", "set", "7", "--policy", "public", "--dry-run"],
        ["route-targets", "delete", "8", "--dry-run"],
        ["route-targets", "set-fallback", "8", "--status-code", "5xx", "--dry-run"],
        ["api-keys", "create", "--name", "k-new", "--scope", "inference", "--dry-run"],
        ["api-keys", "delete", "4", "--dry-run"],
        ["workers", "update", "1", "--maintenance", "enabled", "--dry-run"],
    ):
        before = len(srv.requests)
        code, _, payload = _invoke(monkeypatch, capsys, srv, cmd)
        assert code == 0, (cmd, payload)
        assert payload["data"]["dry_run"] is True
        assert payload["data"]["request_outcome"] == "not_sent"
        assert all(m == "GET" for m, _, _, _ in srv.requests[before:])


def test_pretty_renderers_for_m3_dry_run_commands(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    srv = _M3MockServer()
    dry_run_cases: list[tuple[str, list[str], tuple[str, ...], tuple[str, ...]]] = [
        (
            "routes policy set",
            ["routes", "policy", "set", "7", "--policy", "public", "--dry-run"],
            (
                "route_id: 7",
                "method: POST",
                "path: /v2/model-routes/7/access",
                "access_policy: public",
            ),
            ("unknown",),
        ),
        (
            "api-keys create",
            ["api-keys", "create", "--name", "k1", "--scope", "inference", "--dry-run"],
            ("method: POST", "path: /v2/api-keys", "name: k1"),
            ("Store this secret securely",),
        ),
    ]
    for cmd_name, argv, must_contain, must_not_contain in dry_run_cases:
        code, _, payload = _invoke(monkeypatch, capsys, srv, argv)
        assert code == 0, (cmd_name, payload)
        rendered = _render_pretty(cmd_name, payload)
        for token in must_contain:
            assert token in rendered, (cmd_name, token, rendered)
        for bad in must_not_contain:
            assert bad not in rendered, (cmd_name, bad, rendered)
