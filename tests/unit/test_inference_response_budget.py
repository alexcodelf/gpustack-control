from __future__ import annotations

import json

import httpx
import pytest

from gpustack_ctl.core.errors import APIError, ValidationError
from gpustack_ctl.inference.benchmark import run_benchmark
from gpustack_ctl.inference.inference_execution import (
    MAX_LINE_BYTES,
    MAX_RESPONSE_BYTES,
)
from gpustack_ctl.inference.inference_protocol import response_validation_details
from gpustack_ctl.inference.inference_smoke import run_inference_smoke
from tests.unit.cli_runtime_support import RuntimeService, http_cli, prepare_baseline
from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_inference_execution import AsyncChunks, make_client


def stream_parts(text):
    return [
        (
            "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\n"
        ).encode(),
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
        b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n',
        b"data: [DONE]\n\n",
    ]


@pytest.mark.parametrize("operation", ["benchmark", "smoke-json", "smoke-sse"])
@pytest.mark.parametrize("selected_budget", [None, 4_000_000])
def test_response_budget_applies_to_json_and_sse_and_closes_transports(
    operation, selected_budget
):
    text = "x" * (MAX_RESPONSE_BYTES + 1)
    parts = (
        [
            json.dumps(
                {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
            ).encode()
        ]
        if operation == "smoke-json"
        else stream_parts(text)
    )
    stream = AsyncChunks(parts)
    client, clients = make_client(lambda request: httpx.Response(200, stream=stream))
    options = {
        "management_base_url": "http://gpu.example",
        "route_name": "qwen",
        "api_key": "scoped-test",
        "max_response_bytes": selected_budget,
    }
    if operation == "benchmark":
        report, _ = run_benchmark(client, prompts=["one"], **options)
        assert report["benchmark_success"] is (selected_budget is not None)
        if selected_budget is None:
            error = report["samples"][0]["error"]
    elif selected_budget is None:
        with pytest.raises(APIError) as caught:
            run_inference_smoke(client, stream=operation == "smoke-sse", **options)
        error = caught.value.details["remote_error"]
    else:
        report, _ = run_inference_smoke(
            client, stream=operation == "smoke-sse", **options
        )
        assert report["smoke_success"] is True
    if selected_budget is None:
        assert error["code"] == "inference_response_too_large"
        assert error["limit_kind"] == "response_bytes"
        assert error["max_bytes"] == MAX_RESPONSE_BYTES
        assert error["max_line_bytes"] == MAX_LINE_BYTES
    else:
        limits = (
            report["load"] if operation == "benchmark" else report["request_limits"]
        )
        assert limits["max_response_bytes"] == selected_budget
        assert limits["max_line_bytes"] == selected_budget
    assert stream.closed
    assert all(c.is_closed for c in clients)


@pytest.mark.parametrize("selected_budget", [None, 1_000_000])
def test_raising_response_budget_also_allows_a_larger_sse_line(selected_budget):
    stream = AsyncChunks(stream_parts("x" * (MAX_LINE_BYTES + 1)))
    client, clients = make_client(lambda request: httpx.Response(200, stream=stream))
    report, _ = run_benchmark(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="scoped-test",
        prompts=["one"],
        max_response_bytes=selected_budget,
    )
    assert report["benchmark_success"] is (selected_budget is not None)
    if selected_budget is None:
        error = report["samples"][0]["error"]
        assert error["limit_kind"] == "sse_line_bytes"
        assert error["max_line_bytes"] == MAX_LINE_BYTES
        assert report["load"]["max_response_bytes"] == MAX_RESPONSE_BYTES
        assert report["load"]["max_line_bytes"] == MAX_LINE_BYTES
    assert stream.closed and all(c.is_closed for c in clients)


@pytest.mark.parametrize("operation", ["smoke", "benchmark"])
@pytest.mark.parametrize("invalid", [0, -1, True, False, 1.5, "4000000"])
def test_invalid_byte_budget_is_rejected_before_any_request(operation, invalid):
    def handler(request):
        pytest.fail("Invalid response limits must not send requests")

    client, clients = make_client(handler)
    options = {
        "management_base_url": "http://gpu.example",
        "route_name": "qwen",
        "api_key": "scoped-test",
        "max_response_bytes": invalid,
    }
    with pytest.raises(ValidationError, match="positive integer"):
        if operation == "smoke":
            run_inference_smoke(client, **options)
        else:
            run_benchmark(client, prompts=["one"], **options)
    assert clients == []


@pytest.mark.parametrize("mode", ["smoke", "benchmark"])
@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
def test_cli_byte_budget_error_describes_the_value_without_loading_settings(
    mode, value
):
    def handler(request):
        pytest.fail("Invalid CLI byte budgets must not connect")

    client, clients = make_client(handler)
    code, result, _ = invoke(
        client, ["models", mode, "--route", "demo", "--max-response-bytes", value]
    )
    assert code == 2
    assert result["errors"][0]["code"] == "argument_error"
    assert "value must be a positive integer" in result["summary"]
    assert "id must" not in result["summary"]
    assert clients == []


def test_small_selected_budget_stops_reading_and_reports_only_safe_details():
    stream = AsyncChunks([b" " * 101, b"not consumed"])
    client, clients = make_client(lambda request: httpx.Response(200, stream=stream))
    report, _ = run_benchmark(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="scoped-test",
        prompts=["one"],
        max_response_bytes=100,
    )
    error = report["samples"][0]["error"]
    assert error["limit_kind"] == "response_bytes"
    assert error["max_bytes"] == error["max_line_bytes"] == 100
    assert stream.consumed == 101 and stream.closed
    assert all(c.is_closed for c in clients)
    assert response_validation_details(
        {
            "limit_kind": "response_bytes",
            "max_bytes": 100,
            "max_line_bytes": "scoped-test",
            "secret": "scoped-test",
        }
    ) == {"limit_kind": "response_bytes", "max_bytes": 100}


class ResponseBudgetService(RuntimeService):
    def handler(self, request):
        if request.url.path == "/v1/chat/completions":
            self.calls.append(request)
            assert "max_response_bytes" not in json.loads(request.content)
            return httpx.Response(200, content=b"".join(stream_parts("x" * 300_000)))
        return super().handler(request)


@pytest.mark.parametrize("mode", ["smoke", "benchmark", "trials"])
def test_cli_response_budget_reaches_smoke_benchmark_and_trials(tmp_path, mode):
    service = prepare_baseline(tmp_path, ResponseBudgetService())
    args = ["models", "smoke" if mode == "smoke" else "benchmark", "demo"]
    if mode == "smoke":
        args.append("--stream")
    else:
        args.extend(["-f", str(tmp_path / "prompts.txt")])
    if mode == "trials":
        args.extend(
            ["--snapshot-file", str(tmp_path / "baseline.json"), "--trials", "2"]
        )
    args.extend(["--max-response-bytes", "1000000", "--api-key-stdin"])
    code, result, stderr = invoke(service.client, args, key="scoped-test")
    assert code == 0, (result, stderr)
    data = result["data"]
    limits = (
        [data["request_limits"]]
        if mode == "smoke"
        else [trial["benchmark"]["load"] for trial in data["trials"]]
        if mode == "trials"
        else [data["load"]]
    )
    assert all(
        v["max_response_bytes"] == v["max_line_bytes"] == 1_000_000 for v in limits
    )
    if mode == "trials":
        assert data["response_limits"] == {
            "max_response_bytes": 1_000_000,
            "max_line_bytes": 1_000_000,
        }


@pytest.mark.slow
def test_selected_budget_crosses_cli_subprocess_and_http(tmp_path):
    service = ResponseBudgetService()
    with http_cli(tmp_path, service) as (_, cli, _):
        prompts = tmp_path / "prompts.txt"
        prompts.write_text("one\n")
        result = cli(
            "models",
            "benchmark",
            "demo",
            "-f",
            prompts,
            "--max-response-bytes",
            "1000000",
            "--require-success",
        )
    assert result["data"]["benchmark_success"] is True
    assert result["data"]["load"]["max_line_bytes"] == 1_000_000
