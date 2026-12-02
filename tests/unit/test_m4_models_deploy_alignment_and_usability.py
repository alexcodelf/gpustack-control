"""Comprehensive M4 tests for models/deploy alignment, dry-run, selectors, watch, sort, and headless flows."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.cli_help import _NOTES
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.exit_codes import ExitCode
from gpustack_ctl.models.model_update_payload import ModelUpdateRequest
from gpustack_ctl.models.reviewed_compatibility import NEUTRAL_FIELDS


def _env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, configured: bool = True
) -> None:
    for key in list(os.environ):
        if key.startswith(("GPUSTACK_", "GPUSTACKCTL_")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    if configured:
        monkeypatch.setenv("GPUSTACK_URL", "http://mock-gpustack.local")
        monkeypatch.setenv("GPUSTACK_API_KEY", "test-secret-key")


class _MockTransportClient:
    def __init__(self, handler: Any) -> None:
        self.calls: list[tuple[str, str, dict[str, str], Any]] = []

        def _dispatch(request: httpx.Request) -> httpx.Response:
            body: Any = None
            if request.content:
                try:
                    body = json.loads(request.content.decode("utf-8"))
                except Exception:
                    body = request.content.decode("utf-8", errors="replace")
            params = dict(request.url.params)
            self.calls.append((request.method, request.url.path, params, body))
            return handler(request.method, request.url.path, params, body)

        self._client = httpx.Client(
            base_url="http://mock-gpustack.local",
            transport=httpx.MockTransport(_dispatch),
        )
        self.http_client = SimpleNamespace(
            _client=self._client,
            get_httpx_client=lambda: self._client,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def _run_with_mock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    argv: list[str],
    handler: Any,
    *,
    stdin_text: str | None = None,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, str, list[tuple[str, str, dict[str, str], Any]]]:
    _env(monkeypatch, tmp_path, configured=True)
    mock = _MockTransportClient(handler)
    monkeypatch.setattr("gpustack_ctl.core.context.build_client", lambda settings: mock)
    if stdin_text is not None:
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin_text))
    else:
        monkeypatch.setattr("sys.stdin", io.StringIO(""))
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err, mock.calls


def _base_model(mid: int = 10, name: str = "demo-qwen") -> dict[str, Any]:
    return {
        "id": mid,
        "name": name,
        "source": "local_path",
        "local_path": "/models/demo",
        "cluster_id": 1,
        "backend": "vLLM",
        "backend_version": "0.8.0",
        "backend_parameters": ["--max-model-len=4096"],
        "replicas": 1,
        "ready_replicas": 1,
        "categories": ["llm"],
        "native_anthropic_api": False,
        "generic_proxy": False,
        "restart_on_error": True,
        "distributable": True,
        "placement_strategy": "spread",
        "cpu_offloading": False,
        "distributed_inference_across_workers": False,
        "env": {},
        "meta": {},
    }


def _base_model_file(fid: int = 5, *, state: str = "ready") -> dict[str, Any]:
    return {
        "id": fid,
        "source": "local_path",
        "local_path": "/models/demo",
        "local_dir": "/models",
        "worker_id": 1,
        "cleanup_on_delete": False,
        "is_lora": False,
        "base_model": None,
        "state": state,
        "ready": state == "ready",
        "resolved_paths": ["/models/demo"],
        "created_at": "2026-10-01T00:00:00Z",
        "updated_at": "2026-10-01T00:00:00Z",
    }


def _paginated(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "items": items,
        "pagination": {
            "page": 1,
            "perPage": 200,
            "total": len(items),
            "totalPage": 1,
        },
    }


# --- F8, F9, F10: watch, sort-by, filters ---


@pytest.mark.parametrize(
    "subcmd,extra_args,endpoint,sortable",
    [
        ("files", [], "/v2/model-files", "source,-created_at"),
        ("my-models", [], "/v2/my-models", "name,-ready_targets"),
    ],
)
def test_f8_f9_models_watch_and_sort_by_parity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    subcmd: str,
    extra_args: list[str],
    endpoint: str,
    sortable: str,
) -> None:
    def handler(
        method: str, path: str, params: dict[str, str], body: Any
    ) -> httpx.Response:
        if path == "/v2/models/10":
            return httpx.Response(200, json=_base_model(10))
        if path == "/v2/models":
            return httpx.Response(200, json=_paginated([_base_model(10)]))
        if path == endpoint:
            if params.get("watch") == "true":
                return httpx.Response(
                    200,
                    text='data: {"type": 1, "data": {"id": 1, "name": "item-1", "state": "ready"}}\n\n',
                    headers={"Content-Type": "text/event-stream"},
                )
            return httpx.Response(200, json=_paginated([]))
        return httpx.Response(404, json={"message": "not found"})

    # 1. Watch mode (SSE stream)
    code, out, _, calls = _run_with_mock(
        monkeypatch,
        tmp_path,
        ["models", subcmd, *extra_args, "--watch", "--max-events", "1", "-o", "jsonl"],
        handler,
        capsys=capsys,
    )
    assert code == 0, out
    events = [json.loads(line) for line in out.strip().splitlines()]
    assert any(ev.get("type") in {"created", "snapshot"} for ev in events)
    assert any(c[1] == endpoint and c[2].get("watch") == "true" for c in calls)

    # 2. Sort-by forwarding (uses_order_by=True -> no server_sort_by_ignored warning)
    code, out, _, calls = _run_with_mock(
        monkeypatch,
        tmp_path,
        ["models", subcmd, *extra_args, "--sort-by", sortable, "-o", "json"],
        handler,
        capsys=capsys,
    )
    assert code == 0, out
    payload = json.loads(out)
    assert any(c[1] == endpoint and c[2].get("sort_by") == sortable for c in calls)
    warning_codes = [w.get("code") for w in payload.get("warnings", [])]
    assert "server_sort_by_ignored" not in warning_codes


def test_f9_f10_invalid_sort_fields_categories_and_selector_conflicts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def handler(
        method: str, path: str, params: dict[str, str], body: Any
    ) -> httpx.Response:
        raise AssertionError(f"Unexpected HTTP call: {method} {path}")

    # Invalid sort fields and categories are validation errors from retained flags.
    for cmd, reason in (
        (["models", "files", "--sort-by", "nonexistent_field"], "invalid_sort_by"),
        (["models", "my-models", "--sort-by", "bad_field"], "invalid_sort_by"),
        (["models", "catalog", "--categories", "not_a_category"], None),
        (["models", "my-models", "--categories", "not_a_category"], None),
    ):
        code, out, _, calls = _run_with_mock(
            monkeypatch, tmp_path, [*cmd, "-o", "json"], handler, capsys=capsys
        )
        assert code == int(ExitCode.ARGUMENT_ERROR), (cmd, out)
        error = json.loads(out)["errors"][0]
        assert error["code"] == "validation_error", (cmd, error)
        if reason is None:
            assert error["details"]["categories"] == ["not_a_category"], cmd
            assert "llm" in error["details"]["allowed_categories"], cmd
        else:
            assert error["details"]["reason"] == reason, cmd
            assert error["details"]["request_outcome"] == "not_sent", cmd
        assert calls == []

    # --id conflicts with list-only flags on my-models.
    code, out, _, calls = _run_with_mock(
        monkeypatch,
        tmp_path,
        ["models", "my-models", "--id", "1", "--sort-by", "name", "-o", "json"],
        handler,
        capsys=capsys,
    )
    assert code == int(ExitCode.ARGUMENT_ERROR), out
    error = json.loads(out)["errors"][0]
    assert error["code"] == "argument_error"
    assert error["details"]["reason"] == "my_models_selector_conflict"
    assert calls == []

    # With --watch the conflict is reported as a JSONL error frame.
    code, out, _, calls = _run_with_mock(
        monkeypatch,
        tmp_path,
        ["models", "my-models", "--id", "1", "--watch", "-o", "json"],
        handler,
        capsys=capsys,
    )
    assert code == int(ExitCode.ARGUMENT_ERROR), out
    frames = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert frames[0]["type"] == "error"
    assert frames[0]["data"]["code"] == "argument_error"
    assert frames[0]["data"]["details"]["reason"] == "my_models_selector_conflict"
    assert calls == []

    # Pruned flags are unknown to the parser.
    for cmd, flag in (
        (["models", "catalog", "--watch"], "--watch"),
        (["models", "catalog", "--sort-by", "name"], "--sort-by"),
        (["models", "pd-modes", "--watch"], "--watch"),
        (["models", "pd-modes", "--sort-by", "name"], "--sort-by"),
        (["models", "draft-models", "--watch"], "--watch"),
        (["models", "draft-models", "--sort-by", "name"], "--sort-by"),
        (["instances", "list", "--sort-by", "name"], "--sort-by"),
    ):
        code, out, _, calls = _run_with_mock(
            monkeypatch, tmp_path, [*cmd, "-o", "json"], handler, capsys=capsys
        )
        assert code == int(ExitCode.ARGUMENT_ERROR), (cmd, out)
        error = json.loads(out)["errors"][0]
        assert error["code"] == "argument_error", (cmd, error)
        assert "unrecognized argument" in error["message"], (cmd, error)
        assert flag in error["message"], (cmd, error)
        assert calls == []


# --- F11: models logs --download-to preflight & aliases ---


def test_f11_models_logs_worker_download_requires_source_and_aliases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def handler(
        method: str, path: str, params: dict[str, str], body: Any
    ) -> httpx.Response:
        if path == "/v2/models/10":
            return httpx.Response(200, json=_base_model(10))
        if path == "/v2/model-routes":
            return httpx.Response(
                200, json=_paginated([{"id": 1, "name": "demo-qwen", "targets": []}])
            )
        if path in {"/v2/models/10/instances", "/v2/model-instances"}:
            return httpx.Response(
                200,
                json=_paginated(
                    [
                        {
                            "id": 20,
                            "name": "inst-20",
                            "model_id": 10,
                            "worker_id": 1,
                            "state": "running",
                        }
                    ]
                ),
            )
        if path == "/v2/model-instances/20/log-options":
            return httpx.Response(
                200,
                json={
                    "main_worker_id": 1,
                    "workers": [{"worker_id": 1, "sources": ["s1"]}],
                },
            )
        if path == "/v2/model-instances/20/logs/download":
            return httpx.Response(200, content=b"ready\n")
        return httpx.Response(404)

    target = tmp_path / "out.log"
    code, out, _, calls = _run_with_mock(
        monkeypatch,
        tmp_path,
        [
            "models",
            "logs",
            "10",
            "--worker-id",
            "1",
            "--download-to",
            str(target),
            "-o",
            "json",
        ],
        handler,
        capsys=capsys,
    )
    assert code == int(ExitCode.ARGUMENT_ERROR)
    assert calls == []
    assert (
        json.loads(out)["errors"][0]["details"]["reason"]
        == "source_required_for_worker_download"
    )

    for alias in ("--output-file", "--save-to"):
        dest = tmp_path / f"alias-{alias.strip('-')}.log"
        code, out, _, _ = _run_with_mock(
            monkeypatch,
            tmp_path,
            ["models", "logs", "10", alias, str(dest), "-o", "json"],
            handler,
            capsys=capsys,
        )
        assert code == 0, out
        assert dest.read_bytes() == b"ready\n"


# --- F12: native_anthropic_api boolean ---


def test_f12_native_anthropic_api_update_and_schema(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "native_anthropic_api" not in NEUTRAL_FIELDS
    assert ModelUpdateRequest({"native_anthropic_api": True}).all_values() == {
        "native_anthropic_api": True
    }

    def handler(
        method: str, path: str, params: dict[str, str], body: Any
    ) -> httpx.Response:
        if path == "/openapi.json":
            return httpx.Response(200, json={"paths": {"/v2/models/{id}": {"put": {}}}})
        if path == "/v2/models/10":
            return httpx.Response(200, json=_base_model(10))
        if path == "/v2/model-routes":
            return httpx.Response(
                200, json=_paginated([{"id": 1, "name": "demo-qwen", "targets": []}])
            )
        return httpx.Response(404)

    code, out, _, _ = _run_with_mock(
        monkeypatch,
        tmp_path,
        [
            "models",
            "update",
            "10",
            "--native-anthropic-api",
            "true",
            "--dry-run",
            "-o",
            "json",
        ],
        handler,
        capsys=capsys,
    )
    assert code == 0, out
    payload = json.loads(out)
    assert payload["data"]["dry_run"] is True
    assert payload["data"]["model_after"]["native_anthropic_api"] is True


# --- F14: --dry-run across M4 write commands & pretty output ---


@pytest.mark.parametrize(
    "cmd,expected_pretty_fragment",
    [
        (["models", "scale", "10", "--replicas", "3", "--dry-run"], "Scale:"),
        (["models", "stop", "10", "--dry-run"], "Stop:"),
        (["models", "restart", "10", "--dry-run"], "Restart:"),
        (["models", "delete", "10", "--dry-run"], "Model deletion:"),
        (["models", "file-reset", "5", "--dry-run"], "Model file:"),
    ],
)
def test_f14_models_write_commands_dry_run_json_and_pretty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    cmd: list[str],
    expected_pretty_fragment: str,
) -> None:
    def handler(
        method: str, path: str, params: dict[str, str], body: Any
    ) -> httpx.Response:
        if path == "/openapi.json":
            return httpx.Response(
                200,
                json={
                    "paths": {
                        "/v2/models/{id}/restart": {"post": {}},
                        "/v2/models/{id}": {"put": {}},
                    }
                },
            )
        if path == "/v2/models/10":
            return httpx.Response(200, json=_base_model(10))
        if path == "/v2/models/10/instances":
            return httpx.Response(200, json=_paginated([]))
        if path == "/v2/model-routes":
            return httpx.Response(
                200, json=_paginated([{"id": 1, "name": "demo-qwen", "targets": []}])
            )
        if path == "/v2/model-route-targets":
            return httpx.Response(200, json=_paginated([]))
        if path == "/v2/model-files/5":
            return httpx.Response(200, json=_base_model_file(5, state="error"))
        if path == "/v2/model-instances":
            return httpx.Response(200, json=_paginated([]))
        if path == "/v2/workers/1":
            return httpx.Response(200, json={"id": 1, "name": "worker-1"})
        return httpx.Response(404)

    code, out, _, calls = _run_with_mock(
        monkeypatch, tmp_path, [*cmd, "-o", "json"], handler, capsys=capsys
    )
    assert code == 0, out
    assert all(m == "GET" for m, _, _, _ in calls)
    data = json.loads(out)["data"]
    assert data["dry_run"] is True
    assert data["remote_write"] is False

    code, pretty_out, _, calls = _run_with_mock(
        monkeypatch, tmp_path, [*cmd, "--pretty"], handler, capsys=capsys
    )
    assert code == 0, pretty_out
    assert all(m == "GET" for m, _, _, _ in calls)
    assert "[DRY RUN] No changes written to Server." in pretty_out
    assert expected_pretty_fragment in pretty_out


def test_f14_deploy_dry_run_and_misplaced_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "name: dry-demo\nsource: local_path\nlocal_path: /models/demo\nbackend: vLLM\nreplicas: 1\ncluster_id: 1\n",
        encoding="utf-8",
    )

    def handler(
        method: str, path: str, params: dict[str, str], body: Any
    ) -> httpx.Response:
        if path == "/v2/clusters":
            return httpx.Response(200, json=_paginated([{"id": 1, "name": "c1"}]))
        if path == "/v2/model-evaluations":
            specs = body.get("model_specs", [])
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "compatible": True,
                            "default_spec": dict(s),
                            "compatibility_messages": [],
                            "scheduling_messages": [],
                            "resource_claim": {"ram": 1, "vram": 2},
                            "resource_claim_by_cluster_id": {
                                "1": {"ram": 1, "vram": 2}
                            },
                            "error": None,
                            "error_message": None,
                        }
                        for s in specs
                    ]
                },
            )
        if path == "/v2/inference-backends":
            return httpx.Response(
                200, json=_paginated([{"backend_name": "vLLM", "enabled": True}])
            )
        return httpx.Response(404)

    code, out, _, calls = _run_with_mock(
        monkeypatch,
        tmp_path,
        ["deploy", "--spec-file", str(spec), "--no-input", "--dry-run", "--pretty"],
        handler,
        capsys=capsys,
    )
    assert code == 0, out
    assert "[DRY RUN] No changes written to Server." in out
    assert not any(m == "POST" and p == "/v2/models" for m, p, _, _ in calls)

    # Misplaced --dry-run before staged subcommand is rejected
    code, out, _, calls = _run_with_mock(
        monkeypatch,
        tmp_path,
        [
            "deploy",
            "--dry-run",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--cluster-id",
            "1",
            "-o",
            "json",
        ],
        handler,
        capsys=capsys,
    )
    assert code == int(ExitCode.ARGUMENT_ERROR)
    assert json.loads(out)["errors"][0]["details"]["reason"] == "deployment_input_mixed"


# --- F15: Numeric positional selector ---


def test_f15_numeric_positional_selectors_and_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    ns = parser.parse_args(["models", "status", "10"])
    assert ns.model_id == 10 and ns.name is None

    ns_name = parser.parse_args(["models", "status", "--name", "10"])
    assert ns_name.name == "10" and ns_name.model_id is None

    _env(monkeypatch, tmp_path, configured=False)
    for bad in ("0", "-1"):
        assert main(["models", "status", bad, "-o", "json"]) == int(
            ExitCode.ARGUMENT_ERROR
        )
        capsys.readouterr()

    assert main(["models", "status", "10", "--id", "10", "-o", "json"]) == int(
        ExitCode.ARGUMENT_ERROR
    )
    capsys.readouterr()


# --- F17: Headless deploy + bare models non-TTY fallback ---


def test_f17_headless_deploy_and_bare_models_unconfigured_and_configured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Unconfigured bare models --no-input -> config_error (exit 3)
    _env(monkeypatch, tmp_path, configured=False)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    with patch(
        "gpustack_ctl.core.context.load_settings",
        return_value=Settings(gpustack_url=None, gpustack_api_key=None),
    ):
        code = main(["models", "--no-input", "-o", "json"])
    out = capsys.readouterr().out
    assert code == int(ExitCode.CONFIG_ERROR)
    assert json.loads(out)["errors"][0]["code"] == "config_error"

    # Configured bare models --no-input --pretty -> falls back to models list table
    def handler(
        method: str, path: str, params: dict[str, str], body: Any
    ) -> httpx.Response:
        if path == "/v2/models":
            return httpx.Response(
                200, json=_paginated([_base_model(10, "fallback-model")])
            )
        return httpx.Response(404)

    code, out, _, calls = _run_with_mock(
        monkeypatch,
        tmp_path,
        ["models", "--no-input", "--pretty"],
        handler,
        capsys=capsys,
    )
    assert code == 0, out
    assert "fallback-model" in out
    assert [(c[0], c[1]) for c in calls] == [("GET", "/v2/models")]

    # Bare deploy --no-input (no --spec-file / --model) -> exit 6 before config
    _env(monkeypatch, tmp_path, configured=False)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    code = main(["deploy", "--no-input", "-o", "json"])
    out = capsys.readouterr().out
    assert code == int(ExitCode.USER_ACTION_REQUIRED)
    assert json.loads(out)["errors"][0]["code"] == "user_action_required"


# --- F19: models benchmark help clarity ---


def test_f19_models_benchmark_help_clarity() -> None:
    parser = build_parser()
    models_action = next(
        a for a in parser._actions if getattr(a, "dest", None) == "command"
    ).choices["models"]
    bench_parser = next(
        a
        for a in models_action._actions
        if hasattr(a, "choices")
        and isinstance(a.choices, dict)
        and "benchmark" in a.choices
    ).choices["benchmark"]
    help_text = bench_parser.format_help()
    assert "/v1/chat/completions" in help_text
    assert "client-side" in help_text
    notes = _NOTES["models benchmark"]
    assert "/v1/chat/completions" in notes
    assert "client-side" in notes


# --- Iteration 2 remediation regressions ---


def test_m4_remediation_rollout_apply_dry_run_pretty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.unit.rollout_support import Service as RolloutService

    _env(monkeypatch, tmp_path, configured=False)
    _, _, rollout_path = RolloutService().prepare(tmp_path)
    code = main(
        [
            "models",
            "rollout",
            "apply",
            "-f",
            str(rollout_path),
            "--dry-run",
            "--pretty",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "[DRY RUN] No changes written to Server." in out
    assert "- phase: dry_run" in out
    assert "phase: None" not in out
    assert "- request_outcome: not_sent" in out
    assert "Planned request:" in out
    assert "- method: DELETE" in out
    assert "- path: /v2/model-instances/{id}" in out
    assert "- planned_deletions:" in out
    assert "Service interruption is possible" not in out
    assert "On uncertainty, inspect or resume" not in out
    assert "A completed replacement still requires" not in out


def test_m4_remediation_deploy_apply_dry_run_pretty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.unit.test_deploy_apply import _build_plan

    _env(monkeypatch, tmp_path, configured=False)
    plan = _build_plan()
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    plan_path.chmod(0o600)
    monkeypatch.setenv("GPUSTACK_URL", plan["environment"]["url"])
    monkeypatch.setenv("GPUSTACK_API_KEY", "test-secret-key")
    monkeypatch.delenv("GPUSTACK_ORGANIZATION_ID", raising=False)

    code = main(
        [
            "deploy",
            "apply",
            "-f",
            str(plan_path),
            "--dry-run",
            "--pretty",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "[DRY RUN] No changes written to Server." in out
    assert f"- plan_id: {plan['plan_id']}" in out
    assert "- phase: dry_run" in out
    assert "- request_outcome: not_sent" in out
    assert "Planned request:" in out
    assert "- method: POST" in out
    assert "- path: /v2/models" in out
    assert "- plan_kind: deployment" in out
    assert "- body:" in out


def test_m4_remediation_instances_list_model_watch_forwards_server_filters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sse_body = (
        'data: {"type": 1, "data": {"id": 21, "model_id": 10, "worker_id": 2, "state": "error"}}\n\n'
        'data: {"type": 2, "data": {"id": 22, "model_id": 10, "worker_id": 2, "state": "error"}}\n\n'
    )

    def handler(
        method: str, path: str, params: dict[str, str], body: Any
    ) -> httpx.Response:
        if path == "/v2/model-instances":
            return httpx.Response(
                200,
                text=sse_body,
                headers={"Content-Type": "text/event-stream"},
            )
        return httpx.Response(404)

    code, out, _, calls = _run_with_mock(
        monkeypatch,
        tmp_path,
        [
            "instances",
            "list",
            "--model",
            "10",
            "--watch",
            "--state",
            "error",
            "--worker-id",
            "2",
            "--max-events",
            "2",
            "-o",
            "jsonl",
        ],
        handler,
        capsys=capsys,
    )
    assert code == 0, out
    inst_calls = [c for c in calls if c[1] == "/v2/model-instances"]
    assert len(inst_calls) == 1
    assert inst_calls[0][2].get("watch") == "true"
    assert inst_calls[0][2].get("model_id") == "10"
    assert inst_calls[0][2].get("state") == "error"
    assert inst_calls[0][2].get("worker_id") == "2"

    events = [json.loads(line) for line in out.strip().splitlines()]
    item_ids = [
        ev["data"]["id"] for ev in events if ev.get("type") in {"created", "updated"}
    ]
    assert item_ids == [21, 22]
    end_ev = [ev for ev in events if ev.get("type") == "end"][-1]
    assert end_ev["data"]["event_count"] == 2

    code, out, _, _ = _run_with_mock(
        monkeypatch,
        tmp_path,
        [
            "instances",
            "list",
            "--model",
            "10",
            "--watch",
            "--state",
            "error",
            "--worker-id",
            "2",
            "--max-events",
            "1",
            "-o",
            "jsonl",
        ],
        handler,
        capsys=capsys,
    )
    assert code == 0, out
    events = [json.loads(line) for line in out.strip().splitlines()]
    start_ev = next(ev for ev in events if ev.get("type") == "start")
    assert start_ev["data"]["max_events"] == 1
    assert [
        ev["data"]["id"] for ev in events if ev.get("type") in {"created", "updated"}
    ] == [21]
    end_ev = [ev for ev in events if ev.get("type") == "end"][-1]
    assert end_ev["data"]["reason"] == "max_events"
    assert end_ev["data"]["event_count"] == 1


def test_m4_remediation_models_files_watch_client_filter_warnings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def handler(
        method: str, path: str, params: dict[str, str], body: Any
    ) -> httpx.Response:
        if path == "/v2/model-files":
            return httpx.Response(
                200,
                text='data: {"type": 1, "data": {"id": 5, "state": "error"}}\n\n',
                headers={"Content-Type": "text/event-stream"},
            )
        return httpx.Response(404)

    code, out, _, _ = _run_with_mock(
        monkeypatch,
        tmp_path,
        [
            "models",
            "files",
            "--watch",
            "--ready-only",
            "--limit",
            "5",
            "--max-events",
            "1",
            "-o",
            "jsonl",
        ],
        handler,
        capsys=capsys,
    )
    assert code == 0, out
    events = [json.loads(line) for line in out.strip().splitlines()]
    warnings = [ev for ev in events if ev.get("type") == "warning"]
    assert any(
        w["data"].get("code") == "watch_client_filter_ignored"
        and w["data"].get("details", {}).get("client_side_filters")
        == ["ready_only", "limit"]
        for w in warnings
    )

    # Without --ready-only or --limit, no watch_client_filter_ignored warning is emitted.
    code, out, _, _ = _run_with_mock(
        monkeypatch,
        tmp_path,
        ["models", "files", "--watch", "--max-events", "1", "-o", "jsonl"],
        handler,
        capsys=capsys,
    )
    assert code == 0, out
    events = [json.loads(line) for line in out.strip().splitlines()]
    assert not any(
        ev.get("type") == "warning"
        and ev["data"].get("code") == "watch_client_filter_ignored"
        for ev in events
    )


def test_m4_remediation_cluster_id_bool_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    spec = tmp_path / "bool_cluster_spec.json"
    spec.write_text(
        json.dumps(
            {
                "name": "bool-cluster",
                "source": "local_path",
                "local_path": "/models/demo",
                "cluster_id": True,
            }
        ),
        encoding="utf-8",
    )
    spec.chmod(0o600)

    def handler(
        method: str, path: str, params: dict[str, str], body: Any
    ) -> httpx.Response:
        raise AssertionError(f"Unexpected HTTP call: {method} {path}")

    for cmd in (
        [
            "deploy",
            "--spec-file",
            str(spec),
            "--cluster-id",
            "1",
            "--no-input",
            "--yes",
            "-o",
            "json",
        ],
        [
            "deploy",
            "plan",
            "-f",
            str(spec),
            "--cluster-id",
            "1",
            "-o",
            "json",
        ],
    ):
        code, out, _, calls = _run_with_mock(
            monkeypatch, tmp_path, cmd, handler, capsys=capsys
        )
        assert code == int(ExitCode.ARGUMENT_ERROR), (cmd, out)
        assert calls == []
        assert json.loads(out)["errors"][0]["details"]["reason"] == "cluster_id_invalid"
