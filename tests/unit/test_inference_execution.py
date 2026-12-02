"""Exercise the inference execution interface, including cancellation and cleanup."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.core.errors import APIError
from gpustack_ctl.inference.benchmark import run_benchmark
from gpustack_ctl.inference.inference_smoke import run_inference_smoke
from tests.unit.test_benchmark import _route_response, _sse_response


class AsyncChunks(httpx.AsyncByteStream):
    def __init__(self, chunks, delay=0):
        self.chunks = chunks
        self.delay = delay
        self.closed = False
        self.consumed = 0

    async def __aiter__(self):
        for chunk in self.chunks:
            if self.delay:
                await asyncio.sleep(self.delay)
            self.consumed += len(chunk)
            yield chunk

    async def aclose(self):
        self.closed = True


def make_client(handler):
    sync = httpx.Client(
        base_url="http://gpu.example", transport=httpx.MockTransport(_route_response)
    )
    clients = []

    def factory():
        client = httpx.AsyncClient(
            base_url="http://gpu.example",
            transport=httpx.MockTransport(handler),
            trust_env=False,
        )
        clients.append(client)
        return client

    return SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: sync),
        inference_client_factory=factory,
    ), clients


def test_smoke_trickling_json_obeys_total_deadline_and_closes_response():
    chunks = AsyncChunks([b" "] * 100, delay=0.01)
    client, clients = make_client(lambda request: httpx.Response(200, stream=chunks))
    started = time.monotonic()
    with pytest.raises(APIError) as caught:
        run_inference_smoke(
            client,
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="scoped",
            timeout_seconds=0.06,
        )
    assert caught.value.code == "inference_smoke_failed"
    assert time.monotonic() - started < 0.4
    assert chunks.closed
    assert all(item.is_closed for item in clients)


def test_one_request_timeout_does_not_cancel_remaining_benchmark_samples():
    posts = []

    async def handler(request):
        posts.append(request)
        if len(posts) == 1:
            await asyncio.sleep(1)
        return _sse_response(request)

    client, clients = make_client(handler)
    result, _ = run_benchmark(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="scoped",
        prompts=["one"],
        iterations=3,
        concurrency=1,
        timeout_seconds=0.03,
        max_duration_seconds=1,
    )
    assert len(posts) == 3
    assert result["counts"] == {
        "planned": 3,
        "sent": 3,
        "succeeded": 2,
        "failed": 1,
        "cancelled": 0,
        "warmup_sent": 0,
        "truncated": 0,
    }
    assert result["interrupted"] is False
    assert all(item.is_closed for item in clients)
    assert not any(
        t.name.startswith(("gpustack-bench", "gpustack-inference"))
        for t in threading.enumerate()
    )


def test_byte_limit_is_enforced_before_newline_buffering():
    chunks = AsyncChunks([b"x" * 16384] * 400)
    client, _ = make_client(lambda request: httpx.Response(200, stream=chunks))
    with pytest.raises(APIError):
        run_inference_smoke(
            client,
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="scoped",
            stream=True,
        )
    assert chunks.consumed <= 2_000_000 + 16384
    assert chunks.closed


def test_cancellation_interrupts_a_silent_response_and_stops_new_requests():
    stopped = threading.Event()
    chunks = AsyncChunks([b"data: [DONE]\n"], delay=10)

    async def handler(request):
        asyncio.get_running_loop().call_later(0.03, stopped.set)
        return httpx.Response(200, stream=chunks)

    client, clients = make_client(handler)
    started = time.monotonic()
    result, _ = run_benchmark(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="scoped",
        prompts=["one"],
        iterations=3,
        stop_event=stopped,
        max_duration_seconds=2,
    )
    assert time.monotonic() - started < 0.4
    assert result["counts"]["sent"] == 1
    assert result["counts"]["cancelled"] == 2
    assert result["interrupted"]
    assert chunks.closed and all(item.is_closed for item in clients)


def test_auth_failure_stops_run_without_retrying_or_starting_other_samples():
    posts = []

    def handler(request):
        posts.append(request)
        return httpx.Response(403)

    client, clients = make_client(handler)
    result, _ = run_benchmark(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="scoped",
        prompts=["one"],
        iterations=3,
    )
    assert len(posts) == 1
    assert result["termination_reason"] == "authentication_failed"
    assert result["counts"]["cancelled"] == 2
    assert result["interrupted"] is False
    assert all(item.is_closed for item in clients)


def test_preflight_timeout_sends_no_inference_request():
    from unittest.mock import patch

    client, clients = make_client(
        lambda request: pytest.fail("must not submit inference")
    )
    with patch(
        "gpustack_ctl.inference.inference_smoke.resolve_route_identity",
        side_effect=lambda *args: time.sleep(1),
    ):
        with pytest.raises(APIError) as caught:
            run_inference_smoke(
                client,
                management_base_url="http://gpu.example",
                route_name="qwen",
                api_key="scoped",
                timeout_seconds=0.03,
            )
    assert caught.value.details["request_count"] == 0
    assert clients == []


def test_slow_response_cleanup_is_bounded_and_not_called_success():
    class SlowClose(AsyncChunks):
        async def aclose(self):
            try:
                await asyncio.sleep(10)
            finally:
                self.closed = True

    chunks = SlowClose(
        [
            b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\ndata: [DONE]\n'
        ]
    )
    client, clients = make_client(lambda request: httpx.Response(200, stream=chunks))
    started = time.monotonic()
    with pytest.raises(APIError) as caught:
        run_inference_smoke(
            client,
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="scoped",
            stream=True,
            timeout_seconds=1,
        )
    assert time.monotonic() - started < 0.5
    assert caught.value.details["remote_error"]["code"] == "inference_cleanup_failed"
    assert chunks.closed and all(item.is_closed for item in clients)


def test_compressed_body_is_rejected_before_decompression():
    chunks = AsyncChunks([b"not even a valid compressed stream"])
    client, _ = make_client(
        lambda request: httpx.Response(
            200, stream=chunks, headers={"Content-Encoding": "gzip"}
        )
    )
    with pytest.raises(APIError) as caught:
        run_inference_smoke(
            client,
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="scoped",
        )
    assert (
        caught.value.details["remote_error"]["code"]
        == "inference_content_encoding_unsupported"
    )
    assert chunks.consumed == 0 and chunks.closed


def test_sse_handles_split_utf8_crlf_and_retains_usage():
    encoded = (
        "data: "
        + json.dumps(
            {"choices": [{"delta": {"content": "世界"}, "finish_reason": "stop"}]},
            ensure_ascii=False,
        )
        + "\r\n"
        + 'data: {"usage":{"completion_tokens":2}}\r\ndata: [DONE]\r\n'
    ).encode()
    chunks = AsyncChunks([encoded[i : i + 1] for i in range(len(encoded))])
    client, _ = make_client(lambda request: httpx.Response(200, stream=chunks))
    result, _ = run_inference_smoke(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="scoped",
        stream=True,
    )
    assert result["response_excerpt"] == "世界"
    assert result["usage"]["completion_tokens"] == 2
    assert chunks.closed


def test_smoke_json_and_sse_share_limits_and_keep_scoped_credentials():
    body = {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}
    calls = []

    def handler(request):
        calls.append(request)
        assert request.headers["authorization"] == "Bearer scoped"
        assert request.headers["accept-encoding"] == "identity"
        return httpx.Response(200, json=body)

    client, clients = make_client(handler)
    for _ in range(2):
        result, _ = run_inference_smoke(
            client,
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="scoped",
        )
        assert result["smoke_success"]
        assert "scoped" not in json.dumps(result)
    assert len(calls) == 2
    assert len(clients) == 2 and all(item.is_closed for item in clients)
