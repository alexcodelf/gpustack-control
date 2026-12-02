from __future__ import annotations

import json
from io import StringIO
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import APIError
from gpustack_ctl.inference.benchmark import run_benchmark
from gpustack_ctl.inference.inference_smoke import run_inference_smoke
from tests.unit.test_benchmark import _client, _route_response
from tests.unit.test_inference_execution import AsyncChunks, make_client


def _reasoning_events(
    *,
    field="reasoning",
    reasoning="private-thinking",
    content=None,
    finish="length",
    usage=8,
    done=True,
):
    events = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {field: reasoning}}]},
    ]
    if content is not None:
        events.append({"choices": [{"delta": {"content": content}}]})
    events.append({"choices": [{"delta": {}, "finish_reason": finish}]})
    if usage is not None:
        events.append({"choices": [], "usage": {"completion_tokens": usage}})
    chunks = [("data: " + json.dumps(event) + "\n\n").encode() for event in events]
    if done:
        chunks.append(b"data: [DONE]\n\n")
    return chunks


def _run(chunks, *, warmup=0, delay=0):
    streams = []

    def handler(request):
        stream = AsyncChunks(chunks, delay=delay)
        streams.append(stream)
        return httpx.Response(200, stream=stream)

    client, clients = make_client(handler)
    report, _ = run_benchmark(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="restricted-secret",
        prompts=["one"],
        warmup=warmup,
        max_duration_seconds=5,
    )
    assert all(stream.closed for stream in streams)
    assert all(client.is_closed for client in clients)
    return report


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_benchmark_measures_completed_reasoning_only_length_stream(field):
    report = _run(_reasoning_events(field=field), warmup=1)
    assert report["benchmark_success"] is True
    assert report["counts"]["succeeded"] == 1
    assert report["counts"]["warmup_sent"] == 1
    for sample in [*report["samples"], *report["warmup_samples"]]:
        assert sample["success"] is True
        assert sample["final_text_present"] is False
        assert sample["reasoning_present"] is True
        assert sample["output_tokens"] == 8
        assert sample["finish_reason"] == "length"
        assert sample["ttft_seconds"] is None
        assert sample["generation_ttft_seconds"] is not None
    assert report["metrics"]["ttft_seconds"] is None
    assert report["metrics"]["generation_ttft_seconds"]["count"] == 1
    assert report["metrics"]["overall_output_tokens_per_second"] > 0
    assert "private-thinking" not in json.dumps(report)
    assert "restricted-secret" not in json.dumps(report)


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({"done": False}, "incomplete_stream"),
        ({"usage": None}, "invalid_completion_usage"),
        ({"usage": 0}, "invalid_completion_usage"),
        ({"usage": True}, "invalid_completion_usage"),
        ({"usage": -1}, "invalid_completion_usage"),
        ({"usage": "8"}, "invalid_completion_usage"),
        ({"usage": 8.0}, "invalid_completion_usage"),
        (
            {"usage": {"private-thinking": "restricted-secret"}},
            "invalid_completion_usage",
        ),
        ({"finish": "stop"}, "empty_text"),
        ({"finish": None}, "empty_text"),
        ({"reasoning": ""}, "empty_text"),
        ({"reasoning": " "}, "empty_text"),
        ({"reasoning": {"private-thinking": "restricted-secret"}}, "empty_text"),
    ],
)
def test_benchmark_rejects_incomplete_or_unaccounted_reasoning(overrides, reason):
    report = _run(_reasoning_events(**overrides))

    assert report["benchmark_success"] is False
    sample = report["samples"][0]
    assert sample["success"] is False
    assert sample["output_tokens"] is None
    assert sample["error"]["validation_reason"] == reason
    assert report["metrics"]["overall_output_tokens_per_second"] is None
    assert "private-thinking" not in json.dumps(report)
    assert "restricted-secret" not in json.dumps(report)


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_stream_smoke_still_requires_final_text(field):
    chunks = AsyncChunks(_reasoning_events(field=field))
    client, clients = make_client(lambda request: httpx.Response(200, stream=chunks))

    with pytest.raises(APIError) as caught:
        run_inference_smoke(
            client,
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="restricted-secret",
            stream=True,
        )

    assert caught.value.details["remote_error"]["validation_reason"] == "empty_text"
    assert chunks.closed
    assert all(client.is_closed for client in clients)
    assert "private-thinking" not in json.dumps(caught.value.details)


def test_benchmark_keeps_visible_and_generation_timing_separate():
    report = _run(_reasoning_events(content="OK", finish="stop", usage=10), delay=0.005)

    sample = report["samples"][0]
    assert sample["success"] is True
    assert sample["final_text_present"] is True
    assert sample["reasoning_present"] is True
    assert 0 < sample["generation_ttft_seconds"] < sample["ttft_seconds"]
    assert sample["output_tokens"] == 10
    assert "private-thinking" not in json.dumps(report)
    assert '"OK"' not in json.dumps(report)


def test_benchmark_preserves_safe_failure_details_without_remote_text():
    report = _run(_reasoning_events(finish="restricted-secret"))

    assert report["samples"][0]["error"]["validation_reason"] == "empty_text"
    assert report["samples"][0]["error"]["finish_reason"] == "unknown"
    assert "restricted-secret" not in json.dumps(report)


def test_reasoning_with_whitespace_content_has_no_visible_text_timing():
    report = _run(_reasoning_events(content=" \n"))

    sample = report["samples"][0]
    assert sample["success"] is True
    assert sample["final_text_present"] is False
    assert sample["ttft_seconds"] is None
    assert report["metrics"]["ttft_seconds"] is None


def test_benchmark_rejects_reasoning_followed_by_invalid_stream_event():
    chunks = _reasoning_events(done=False)
    chunks.extend([b'data: {"error":"restricted-secret"}\n\n', b"data: [DONE]\n\n"])
    report = _run(chunks)

    assert report["benchmark_success"] is False
    assert report["samples"][0]["error"]["validation_reason"] == "invalid_stream_event"
    assert report["samples"][0]["output_tokens"] is None
    assert "restricted-secret" not in json.dumps(report)


def test_reasoning_stream_timeout_closes_response_and_keeps_consumption_unknown():
    stream = AsyncChunks(_reasoning_events(), delay=0.02)
    client, clients = make_client(lambda request: httpx.Response(200, stream=stream))
    report, _ = run_benchmark(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="restricted-secret",
        prompts=["one"],
        timeout_seconds=0.05,
        max_duration_seconds=2,
    )

    assert report["counts"]["sent"] == 1
    assert report["counts"]["failed"] == 1
    assert report["remote_consumption_unknown"] is True
    assert report["samples"][0]["output_tokens"] is None
    assert stream.closed
    assert all(client.is_closed for client in clients)


def test_cli_saves_reasoning_measurement_without_thinking_text(tmp_path):
    chunks = b"".join(_reasoning_events())

    def handler(request):
        if request.method == "GET":
            return _route_response(request)
        return httpx.Response(200, content=chunks)

    prompts = tmp_path / "prompts.txt"
    report_path = tmp_path / "report.json"
    prompts.write_text("one\n")
    output = StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("http://gpu.example", "admin"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=_client(handler)),
        patch("sys.stdout", output),
        patch("sys.stdin", StringIO("restricted-secret")),
    ):
        code = main(
            [
                "models",
                "benchmark",
                "--route",
                "qwen",
                "--prompts-file",
                str(prompts),
                "--result-file",
                str(report_path),
                "--api-key-stdin",
                "--require-success",
            ]
        )

    assert code == 0
    envelope = json.loads(output.getvalue())
    saved = json.loads(report_path.read_text())
    assert envelope["data"]["samples"] == saved["samples"]
    assert saved["samples"][0]["final_text_present"] is False
    assert saved["benchmark_success"] is True
    assert saved["counts"]["truncated"] == 1
    assert saved["metrics"]["truncation_rate"] == 1.0
    assert "benchmark_samples_truncated" in {
        warning["code"] for warning in envelope["warnings"]
    }
    assert "without a final answer" not in output.getvalue()
    assert "private-thinking" not in output.getvalue() + report_path.read_text()
    assert "restricted-secret" not in output.getvalue() + report_path.read_text()
    assert report_path.stat().st_mode & 0o777 == 0o600
