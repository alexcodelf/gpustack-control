from __future__ import annotations

import json
import time
from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.core.errors import APIError, UserActionRequiredError
from gpustack_ctl.inference.inference_protocol import parse_stream_response
from gpustack_ctl.inference.inference_smoke import (
    _parse_stream_response,
    load_inference_key,
    run_inference_smoke,
)


def _client(handler):
    transport = httpx.MockTransport(handler)
    http = httpx.Client(base_url="http://gpu.example", transport=transport)
    return SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        inference_client_factory=lambda: httpx.AsyncClient(
            base_url="http://gpu.example",
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ),
    )


def test_smoke_sends_one_request_with_route_visible_model_and_no_secret_in_result():
    calls = []

    def handler(request):
        calls.append(request)
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 3,
                            "name": "qwen",
                            "effective_name": "team/qwen",
                            "ready_targets": 1,
                            "targets": 1,
                        }
                    ],
                    "pagination": {"totalPage": 1},
                },
                request=request,
            )
        assert request.method == "POST"
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer restricted-secret"
        body = json.loads(request.content)
        assert body["model"] == "team/qwen"
        assert body["max_tokens"] == 16
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": 1},
            },
            request=request,
        )

    result, warnings = run_inference_smoke(
        _client(handler),
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="restricted-secret",
        max_tokens=16,
    )

    assert result["smoke_success"] is True
    assert result["request_count"] == 1
    assert result["model"] == "team/qwen"
    assert "restricted-secret" not in json.dumps(result)
    assert len([item for item in calls if item.method == "POST"]) == 1
    assert warnings == []


def test_smoke_does_not_send_when_route_has_no_ready_target():
    calls = []

    def handler(request):
        calls.append(request)
        if request.url.path == "/v2/my-models/3":
            return httpx.Response(200, json={"id": 3, "name": "qwen"})
        return httpx.Response(
            200,
            json={
                "items": [{"id": 3, "name": "qwen", "ready_targets": 0, "targets": 1}],
                "pagination": {"totalPage": 1},
            },
            request=request,
        )

    with pytest.raises(UserActionRequiredError) as caught:
        run_inference_smoke(
            _client(handler),
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="restricted-secret",
        )

    assert caught.value.details["reason"] == "route_not_ready"
    assert caught.value.details["request_count"] == 0
    assert all(request.method == "GET" for request in calls)


def test_smoke_rejects_auth_failure_and_incomplete_response():
    def auth_handler(request):
        if request.url.path == "/v2/my-models/3":
            return httpx.Response(200, json={"id": 3, "name": "qwen"})
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 3, "name": "qwen", "ready_targets": 1}],
                    "pagination": {"totalPage": 1},
                },
                request=request,
            )
        return httpx.Response(401, json={"detail": "denied"}, request=request)

    with pytest.raises(APIError) as auth_error:
        run_inference_smoke(
            _client(auth_handler),
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="restricted-secret",
        )
    assert auth_error.value.code == "inference_smoke_failed"
    assert auth_error.value.details["reason"] == "authentication_failed"

    def incomplete_handler(request):
        if request.url.path == "/v2/my-models/3":
            return httpx.Response(200, json={"id": 3, "name": "qwen"})
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 3, "name": "qwen", "ready_targets": 1}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                request=request,
            )
        return httpx.Response(
            200, json={"error": {"message": "runner failed"}}, request=request
        )

    with pytest.raises(APIError) as incomplete_error:
        run_inference_smoke(
            _client(incomplete_handler),
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="restricted-secret",
        )
    assert incomplete_error.value.code == "inference_smoke_failed"
    assert incomplete_error.value.details["reason"] == "inference_request_failed"


@pytest.mark.parametrize(
    "response_kwargs, stream, validation_reason, finish_reason",
    [
        ({"content": b"restricted-secret"}, False, "invalid_json", None),
        ({"json": ["restricted-secret"]}, False, "invalid_response_object", None),
        ({"json": {"restricted-secret": "hidden"}}, False, "missing_choices", None),
        ({"json": {"choices": [{}]}}, False, "missing_text", None),
        (
            {
                "json": {
                    "choices": [{"message": {"content": []}, "finish_reason": "stop"}]
                }
            },
            False,
            "invalid_text_type",
            "stop",
        ),
        (
            {
                "json": {
                    "choices": [
                        {"message": {"content": " "}, "finish_reason": "length"}
                    ]
                }
            },
            False,
            "empty_text",
            "length",
        ),
        (
            {
                "json": {
                    "choices": [
                        {
                            "message": {"content": ""},
                            "finish_reason": "restricted-secret",
                        }
                    ]
                }
            },
            False,
            "empty_text",
            "unknown",
        ),
        (
            {"json": {"choices": [{"message": {"content": "restricted-secret"}}]}},
            False,
            "missing_finish_reason",
            None,
        ),
        (
            {
                "json": {
                    "choices": [
                        {
                            "message": {"content": "OK"},
                            "finish_reason": {"restricted-secret": "hidden"},
                        }
                    ]
                }
            },
            False,
            "invalid_finish_reason",
            "unknown",
        ),
        ({"content": b"data: restricted-secret\n\n"}, True, "invalid_json", None),
        (
            {"content": b'data: {"error": {"message": "restricted-secret"}}\n\n'},
            True,
            "invalid_stream_event",
            None,
        ),
        (
            {"content": b'data: ["restricted-secret"]\n\n'},
            True,
            "invalid_stream_event",
            None,
        ),
        (
            {
                "content": b'data: {"choices":[{"delta":{"content":""},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n'
            },
            True,
            "empty_text",
            "length",
        ),
    ],
)
def test_smoke_preserves_safe_response_diagnostics_without_repeating_requests(
    response_kwargs, stream, validation_reason, finish_reason
):
    calls = []

    def handler(request):
        calls.append(request)
        if request.url.path == "/v2/my-models/3":
            return httpx.Response(200, json={"id": 3, "name": "qwen"})
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 3, "name": "qwen", "ready_targets": 1}],
                    "pagination": {"totalPage": 1},
                },
                request=request,
            )
        return httpx.Response(200, request=request, **response_kwargs)

    with pytest.raises(APIError) as caught:
        run_inference_smoke(
            _client(handler),
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="restricted-secret",
            max_tokens=16,
            stream=stream,
        )

    error = caught.value
    assert error.code == "inference_smoke_failed"
    assert error.details["reason"] == "inference_request_failed"
    assert error.details["request_count"] == 1
    unknown_consumption = stream and validation_reason in {
        "invalid_json",
        "invalid_stream_event",
    }
    assert error.details["remote_consumption_unknown"] is unknown_consumption
    remote = error.details["remote_error"]
    assert remote["status_code"] == (
        None if validation_reason == "invalid_stream_event" else 200
    )
    assert remote["validation_reason"] == validation_reason
    assert remote.get("finish_reason") == finish_reason
    assert "restricted-secret" not in json.dumps(error.details)
    assert "response_shape" not in remote
    assert len([call for call in calls if call.method == "POST"]) == 1


def test_load_inference_key_prioritizes_explicit_protected_input(monkeypatch):
    from io import StringIO

    monkeypatch.setattr("sys.stdin", StringIO(" stdin-key \n"))
    key, source = load_inference_key(
        use_stdin=True,
        env={"GPUSTACK_INFERENCE_API_KEY": "env-key"},
    )
    assert key == "stdin-key"
    assert source == "stdin"


def test_stream_smoke_requires_content_and_done_reason():
    response = SimpleNamespace(
        status_code=200,
        iter_lines=lambda: iter(
            [
                'data: {"choices":[{"delta":{"role":"assistant"}}]}',
                'data: {"choices":[{"delta":{"content":"O"}}]}',
                'data: {"choices":[{"delta":{"content":"K"},"finish_reason":"stop"}]}',
                "data: [DONE]",
            ]
        ),
    )

    result = _parse_stream_response(response, status=200)

    assert result["content"] == "OK"
    assert result["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "lines, expected_reason",
    [
        (["data: [DONE]"], "content_present"),
        (
            ['data: {"choices":[{"delta":{"content":"OK"}}]}', "data: [DONE]"],
            "finish_reason",
        ),
    ],
)
def test_stream_smoke_rejects_empty_or_incomplete_stream(lines, expected_reason):
    response = SimpleNamespace(status_code=200, iter_lines=lambda: iter(lines))

    with pytest.raises(APIError) as caught:
        _parse_stream_response(response, status=200)

    assert expected_reason in caught.value.details


def test_stream_smoke_preserves_interrupted_client_action():
    def interrupted_lines():
        yield 'data: {"choices":[{"delta":{"content":"O"}}]}'
        raise KeyboardInterrupt

    response = SimpleNamespace(status_code=200, iter_lines=interrupted_lines)

    with pytest.raises(UserActionRequiredError) as caught:
        _parse_stream_response(response, status=200)

    assert caught.value.details["reason"] == "stream_interrupted"


def test_stream_smoke_enforces_total_deadline_when_response_is_silent():
    from tests.unit.test_inference_execution import AsyncChunks, make_client

    chunks = AsyncChunks(
        [b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n'],
        delay=0.15,
    )
    client, _ = make_client(lambda request: httpx.Response(200, stream=chunks))
    started = time.perf_counter()
    with pytest.raises(APIError) as caught:
        run_inference_smoke(
            client,
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="scoped",
            stream=True,
            timeout_seconds=0.02,
        )
    assert caught.value.code == "inference_smoke_failed"
    assert time.perf_counter() - started < 0.12
    assert chunks.closed


def test_stream_parser_rejects_oversized_response():
    response = SimpleNamespace(
        status_code=200,
        iter_lines=lambda: iter(["data: " + ("x" * 100)]),
    )
    with pytest.raises(APIError) as caught:
        parse_stream_response(response, status=200, max_bytes=32)
    assert caught.value.code == "inference_response_too_large"
