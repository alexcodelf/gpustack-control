from __future__ import annotations

import asyncio
import json
import threading
import time
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import UserActionRequiredError, ValidationError
from gpustack_ctl.inference.benchmark import (
    load_prompts_file,
    run_benchmark,
    save_benchmark_result,
)

pytestmark = pytest.mark.slow


def _client(handler, *, async_handler=None):
    transport = httpx.MockTransport(handler)
    http = httpx.Client(base_url="http://gpu.example", transport=transport)
    return SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        inference_client_factory=lambda: httpx.AsyncClient(
            base_url="http://gpu.example",
            transport=httpx.MockTransport(async_handler or handler),
            trust_env=False,
        ),
    )


def _route_response(request, *, ready=1):
    return httpx.Response(
        200,
        json={
            "items": [
                {
                    "id": 3,
                    "name": "qwen",
                    "effective_name": "team/qwen",
                    "ready_targets": ready,
                    "targets": 1,
                }
            ],
            "pagination": {"totalPage": 1, "total": 1},
        },
        request=request,
    )


def _sse_response(request, *, usage=True):
    lines = [
        'data: {"choices":[{"delta":{"role":"assistant"}}]}',
        'data: {"choices":[{"delta":{"content":"OK"}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
    ]
    if usage:
        lines.append('data: {"choices":[],"usage":{"completion_tokens":2}}')
    lines.append("data: [DONE]")
    return httpx.Response(
        200, content=("\n".join(lines) + "\n").encode(), request=request
    )


def test_benchmark_reports_bounded_counts_and_stream_metrics():
    calls = []

    def handler(request):
        calls.append(request)
        if request.method == "GET":
            return _route_response(request)
        return _sse_response(request)

    result, warnings = run_benchmark(
        _client(handler),
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="restricted-secret",
        prompts=["one", "two"],
        iterations=2,
        concurrency=2,
        warmup=1,
        max_tokens=8,
        max_duration_seconds=10,
    )

    assert warnings == []
    assert result["counts"] == {
        "planned": 4,
        "sent": 4,
        "succeeded": 4,
        "failed": 0,
        "cancelled": 0,
        "warmup_sent": 1,
        "truncated": 0,
    }
    assert result["metrics"]["success_rate"] == 1.0
    assert result["metrics"]["ttft_seconds"]["count"] == 4
    assert result["metrics"]["overall_output_tokens_per_second"] is not None
    assert len([request for request in calls if request.method == "POST"]) == 5
    assert all(
        request.headers["authorization"] == "Bearer restricted-secret"
        for request in calls
        if request.method == "POST"
    )


def test_benchmark_does_not_invent_token_metrics_when_usage_is_missing():
    def handler(request):
        if request.method == "GET":
            return _route_response(request)
        return _sse_response(request, usage=False)

    result, _ = run_benchmark(
        _client(handler),
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="key",
        prompts=["one"],
        max_duration_seconds=10,
    )

    assert result["counts"]["succeeded"] == 1
    assert result["metrics"]["overall_output_tokens_per_second"] is None
    assert result["metrics"]["output_tokens_per_request"] is None


def test_benchmark_refuses_route_without_ready_target():
    calls = []

    def handler(request):
        calls.append(request)
        return _route_response(request, ready=0)

    with pytest.raises(UserActionRequiredError) as caught:
        run_benchmark(
            _client(handler),
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="key",
            prompts=["one"],
        )

    assert caught.value.details["reason"] == "route_not_ready"
    assert all(request.method == "GET" for request in calls)


def test_benchmark_max_duration_does_not_wait_for_slow_inflight_transport():
    requests = []

    async def handler(request):
        requests.append(request)
        await asyncio.sleep(5)
        return _sse_response(request)

    started = time.perf_counter()
    result, _ = run_benchmark(
        _client(_route_response, async_handler=handler),
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="key",
        prompts=["one"],
        max_duration_seconds=0.5,
        timeout_seconds=2,
    )
    elapsed = time.perf_counter() - started
    # Exercise an in-flight cancellation, not a 20 ms preflight scheduling race.
    assert len(requests) == 1
    assert elapsed < 2
    assert result["remote_consumption_unknown"] is True
    assert result["counts"]["sent"] == 1


def test_benchmark_results_are_private_and_never_overwritten(tmp_path: Path):
    result = {"result_version": "v1", "benchmark_id": "x", "secret": "not-present"}
    path = tmp_path / "results" / "run.json"
    saved = save_benchmark_result(result, str(path))

    assert saved == str(path)
    assert path.stat().st_mode & 0o077 == 0
    assert json.loads(path.read_text()) == result
    with pytest.raises(ValidationError):
        save_benchmark_result(result, str(path))


def test_prompt_file_uses_non_empty_lines_and_stable_digest(tmp_path: Path):
    path = tmp_path / "prompts.txt"
    path.write_text(" first \n\nsecond\n", encoding="utf-8")

    prompts, digest = load_prompts_file(str(path))

    assert prompts == ["first", "second"]
    assert len(digest) == 64


@pytest.mark.parametrize("warmup", [0, 2])
def test_stop_during_inference_prevents_new_requests_and_accounts_for_inflight(warmup):
    stopped = threading.Event()
    posts = []

    def handler(request):
        if request.method == "GET":
            return _route_response(request)
        posts.append(request)
        stopped.set()
        return _sse_response(request)

    result, _ = run_benchmark(
        _client(handler),
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="key",
        prompts=["one"],
        iterations=5,
        concurrency=1,
        warmup=warmup,
        stop_event=stopped,
    )
    assert len(posts) == 1
    counts = result["counts"]
    assert counts["sent"] + counts["cancelled"] == counts["planned"]
    assert counts["succeeded"] + counts["failed"] == counts["sent"]
    assert counts["sent"] == (0 if warmup else 1)
    assert result["interrupted"] is True
    assert result["remote_consumption_unknown"] is True


def test_keyboard_interrupt_during_warmup_stops_measurement():
    posts = []

    def handler(request):
        if request.method == "GET":
            return _route_response(request)
        posts.append(request)
        raise KeyboardInterrupt

    result, _ = run_benchmark(
        _client(handler),
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="key",
        prompts=["one"],
        warmup=2,
    )
    assert len(posts) == 1
    assert result["counts"]["sent"] == 0
    assert result["warmup_samples"][0]["error"]["reason"] == "interrupted"


@pytest.mark.parametrize(
    "options",
    [
        {"iterations": 1000, "warmup": 1},
        {"concurrency": 33},
        {"max_duration_seconds": float("inf")},
        {"timeout_seconds": float("nan")},
    ],
)
def test_invalid_limits_make_zero_requests(options):
    def handler(request):
        pytest.fail("Invalid limits must be rejected before any HTTP request")

    with pytest.raises(ValidationError):
        run_benchmark(
            _client(handler),
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="key",
            prompts=["one"],
            **options,
        )


def test_benchmark_cli_saves_measurements_and_refuses_existing_result_before_load(
    tmp_path,
):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("one\ntwo\n", encoding="utf-8")
    result_path = tmp_path / "run.json"
    posts = []

    def handler(request):
        if request.method == "GET":
            return _route_response(request)
        posts.append(request)
        assert request.headers["authorization"] == "Bearer scoped-key"
        return _sse_response(request)

    args = [
        "models",
        "benchmark",
        "--route",
        "qwen",
        "--prompts-file",
        str(prompts),
        "--result-file",
        str(result_path),
        "--api-key-stdin",
        "--output",
        "json",
    ]
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("http://gpu.example", "admin-key"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=_client(handler)),
        patch("sys.stdin", StringIO("scoped-key")),
        patch("sys.stdout", new_callable=StringIO) as stdout,
    ):
        assert main(args) == 0
    payload = json.loads(stdout.getvalue())
    saved = json.loads(result_path.read_text())
    assert payload["meta"]["command"] == "gpustackctl models benchmark"
    assert saved["counts"]["sent"] == 2
    assert len(saved["samples"]) == 2
    assert saved["environment"]["server_url"] == "http://gpu.example"
    assert "scoped-key" not in result_path.read_text()
    assert "admin-key" not in stdout.getvalue()
    assert result_path.stat().st_mode & 0o777 == 0o600
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("http://gpu.example", "admin-key"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=_client(handler)),
        patch("sys.stdout", new_callable=StringIO) as stdout,
    ):
        assert main(args) != 0
    assert len(posts) == 2
    assert (
        json.loads(stdout.getvalue())["errors"][0]["details"]["reason"]
        == "result_exists"
    )


def test_configuration_drift_is_recorded_without_changing_route():
    measured = False

    def handler(request):
        nonlocal measured
        if request.method == "POST":
            measured = True
            return _sse_response(request)
        assert request.method == "GET"
        if request.url.path == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 8, "route_id": 3, "model_id": 10, "weight": 100}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if request.url.path == "/v2/models/10":
            return httpx.Response(
                200,
                json={
                    "id": 10,
                    "name": "qwen",
                    "replicas": 2 if measured else 1,
                    "backend": "vllm",
                    "cluster_id": 4,
                },
            )
        return _route_response(request)

    result, _ = run_benchmark(
        _client(handler),
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="key",
        prompts=["one"],
    )
    assert result["deployments"]["before"]["models"][0]["model_id"] == 10
    assert result["comparison"]["configuration_unchanged"] is False
    assert result["comparison"]["comparable"] is False
    assert result["comparison"]["attribution"] == "route_only"


def test_load_prompts_file_supports_stdin_and_rejects_tty_or_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import sys

    path = tmp_path / "prompts.txt"
    path.write_text("first\n\nsecond\n", encoding="utf-8")
    _, file_digest = load_prompts_file(str(path))

    monkeypatch.setattr(
        sys, "stdin", io.TextIOWrapper(io.BytesIO(b" first \n\nsecond\n"))
    )
    prompts, stdin_digest = load_prompts_file("-")
    assert prompts == ["first", "second"]
    assert stdin_digest == file_digest

    class _TTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdin", _TTY("hello\n"))
    with pytest.raises(ValidationError) as tty_err:
        load_prompts_file("-")
    assert tty_err.value.details["reason"] == "prompts_input_invalid"

    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"  \n\n")))
    with pytest.raises(ValidationError):
        load_prompts_file("-")


def test_run_benchmark_emits_on_progress_and_ignores_callback_errors() -> None:
    def handler(request):
        if request.method == "GET":
            return _route_response(request)
        return _sse_response(request)

    events: list[str] = []
    baseline_result, _ = run_benchmark(
        _client(handler),
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="key",
        prompts=["one"],
        iterations=2,
        warmup=2,
    )
    progress_result, _ = run_benchmark(
        _client(handler),
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="key",
        prompts=["one"],
        iterations=2,
        warmup=2,
        on_progress=events.append,
    )
    assert any("Warmup 2 samples" in msg for msg in events)
    assert any("Benchmarking 2 iterations" in msg for msg in events)
    assert progress_result["counts"] == baseline_result["counts"]
    assert progress_result["run_status"] == baseline_result["run_status"]

    def broken_callback(_msg: str) -> None:
        raise RuntimeError("progress failed")

    resilient_result, _ = run_benchmark(
        _client(handler),
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="key",
        prompts=["one"],
        iterations=1,
        warmup=1,
        on_progress=broken_callback,
    )
    assert resilient_result["benchmark_success"] is True
