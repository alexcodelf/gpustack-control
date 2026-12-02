from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from gpustack_ctl.core.errors import APIError
from gpustack_ctl.inference.benchmark import run_benchmark
from gpustack_ctl.inference.inference_smoke import run_inference_smoke
from tests.unit.test_inference_execution import AsyncChunks, make_client

SSE_RESULT = (
    b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\n'
)
JSON_RESULT = json.dumps(
    {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}
).encode()
OPTIONS = {
    "management_base_url": "http://gpu.example",
    "route_name": "qwen",
    "api_key": "scoped",
}


@pytest.mark.parametrize("operation", ["smoke", "benchmark"])
@pytest.mark.parametrize(
    "case,complete,rejected,unknown",
    [
        ("done", True, False, False),
        ("eof", True, False, False),
        ("empty_eof", True, False, False),
        ("json_invalid", True, False, False),
        ("invalid_event", False, False, True),
        ("byte_limit", False, False, True),
        ("line_limit", False, False, True),
        ("encoding", False, False, True),
        ("transport", False, False, True),
        ("rejected", False, True, False),
        ("server_error", False, False, True),
    ],
)
def test_execution_facts_distinguish_complete_invalid_and_unread_responses(
    operation, case, complete, rejected, unknown
):
    parts = [SSE_RESULT, b"data: [DONE]\n\n"]
    status = 200
    headers = {}
    options = dict(OPTIONS)
    if case == "eof":
        parts = [SSE_RESULT]
    elif case == "empty_eof":
        parts = []
    elif case == "json_invalid":
        parts = [b"data: invalid-json\n\n", b"unread"]
    elif case == "invalid_event":
        parts = [b'data: {"error":{"message":"private-response"}}\n\n', b"unread"]
    elif case == "byte_limit":
        parts = [b" " * 101, b"unread"]
        options["max_response_bytes"] = 100
    elif case == "line_limit":
        parts = [b" " * 262_145, b"unread"]
    elif case == "encoding":
        headers["Content-Encoding"] = "gzip"
    elif case == "rejected":
        status = 403
    elif case == "server_error":
        status = 503
    stream = AsyncChunks(parts)

    def handler(request):
        if case == "transport":
            raise httpx.ReadError("private-transport-error", request=request)
        return httpx.Response(status, stream=stream, headers=headers)

    client, clients = make_client(handler)
    if operation == "benchmark":
        report, _ = run_benchmark(client, prompts=["one"], **options)
        facts = report["samples"][0]["execution"]
    else:
        # A JSON parse failure follows EOF; an SSE parse failure stops the read.
        if case == "json_invalid":
            stream.chunks = [b"invalid-json"]
        if case in {"done", "eof"}:
            report, _ = run_inference_smoke(client, stream=True, **options)
        else:
            with pytest.raises(APIError) as caught:
                run_inference_smoke(client, stream=case != "json_invalid", **options)
            report = caught.value.details
        facts = report["execution"]
    if case == "json_invalid" and operation == "benchmark":
        complete, unknown = False, True
    assert facts["request_sent"] is True
    assert facts["response_complete"] is complete
    assert facts["request_rejected"] is rejected
    assert facts["remote_consumption_unknown"] is unknown
    assert report["remote_consumption_unknown"] is unknown
    assert facts["response_cleanup"] == (
        "not_required" if case == "transport" else "completed"
    )
    assert facts["client_cleanup"] == "completed"
    assert "private-response" not in json.dumps(report)
    assert "private-transport-error" not in json.dumps(report)
    assert all(client.is_closed for client in clients)


@pytest.mark.parametrize("operation", ["smoke", "benchmark"])
@pytest.mark.parametrize("cleanup", ["response", "client"])
@pytest.mark.parametrize("failure", ["timeout", "exception"])
@pytest.mark.parametrize("primary_failure", [False, True])
def test_cleanup_failure_preserves_original_error_facts_and_stops_dispatch(
    operation, cleanup, failure, primary_failure
):
    class FailingClose(AsyncChunks):
        async def aclose(self):
            self.closed = True
            if cleanup == "response":
                if failure == "timeout":
                    await asyncio.sleep(10)
                raise RuntimeError("private-cleanup-error")

    stream = FailingClose(
        [b" " * 101, b"unread"]
        if primary_failure
        else [SSE_RESULT, b"data: [DONE]\n\n"]
    )
    posts = []

    def handler(request):
        posts.append(request)
        return httpx.Response(200, stream=stream)

    client, clients = make_client(handler)
    if cleanup == "client":
        factory = client.inference_client_factory

        class FailingTransport(httpx.MockTransport):
            async def aclose(self):
                if failure == "timeout":
                    await asyncio.sleep(10)
                raise RuntimeError("private-cleanup-error")

        def failing_factory():
            result = factory()
            result._transport = FailingTransport(handler)
            return result

        client.inference_client_factory = failing_factory
    options = {**OPTIONS, "max_duration_seconds": 0.1}
    if primary_failure:
        options["max_response_bytes"] = 100
    if operation == "benchmark":
        report, _ = run_benchmark(client, prompts=["one"], iterations=3, **options)
        error = report["samples"][0].get("error")
        facts = report["samples"][0]["execution"]
        assert report["benchmark_success"] is False
        assert report["termination_reason"] == "cleanup_failed"
        if cleanup == "response":
            assert len(posts) == 1
            assert all(
                not sample["execution"]["request_sent"]
                and not sample["execution"]["remote_consumption_unknown"]
                for sample in report["samples"][1:]
            )
    else:
        options["timeout_seconds"] = options.pop("max_duration_seconds")
        with pytest.raises(APIError) as caught:
            run_inference_smoke(client, stream=True, **options)
        report = caught.value.details
        error = report["remote_error"]
        facts = report["execution"]
        assert len(posts) == 1
    assert facts[f"{cleanup}_cleanup"] == "failed"
    assert facts["response_complete"] is not primary_failure
    assert facts["remote_consumption_unknown"] is primary_failure
    assert report["remote_consumption_unknown"] is primary_failure
    if primary_failure:
        assert error["code"] == "inference_response_too_large"
        assert error["limit_kind"] == "response_bytes"
        assert error["max_bytes"] == 100
    elif operation == "smoke" or cleanup == "response":
        assert error["code"] == "inference_cleanup_failed"
    assert "private-cleanup-error" not in json.dumps(report)
    assert stream.closed and all(client.is_closed for client in clients)


def test_completed_json_remains_known_when_response_close_fails():
    class FailingClose(AsyncChunks):
        async def aclose(self):
            self.closed = True
            raise RuntimeError("private-cleanup-error")

    stream = FailingClose([JSON_RESULT])
    client, _ = make_client(lambda request: httpx.Response(200, stream=stream))
    with pytest.raises(APIError) as caught:
        run_inference_smoke(client, **OPTIONS)
    details = caught.value.details
    assert details["remote_error"]["code"] == "inference_cleanup_failed"
    assert details["execution"]["response_complete"] is True
    assert details["execution"]["response_cleanup"] == "failed"
    assert details["remote_consumption_unknown"] is False
