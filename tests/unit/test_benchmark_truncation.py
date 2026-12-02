"""Truncated samples stay visible instead of hiding inside the success rate."""

import json

import pytest

from gpustack_ctl.core.errors import ValidationError
from gpustack_ctl.inference.benchmark import _build_result, run_benchmark
from tests.unit.test_benchmark import _client, _route_response, _sse_response


def _sample(*, ordinal: int, finish_reason: str, tokens: int = 2048) -> dict:
    return {
        "ordinal": ordinal,
        "phase": "measurement",
        "sent": True,
        "success": True,
        "latency_seconds": 10.0,
        "ttft_seconds": None,
        "generation_ttft_seconds": 0.5,
        "final_text_present": finish_reason != "length",
        "reasoning_present": True,
        "output_tokens": tokens,
        "output_rate_tokens_per_second": tokens / 10.0,
        "http_status": 200,
        "finish_reason": finish_reason,
    }


def _result(samples: list[dict]) -> dict:
    return _build_result(
        route_identity={"route_name": "demo"},
        endpoint="https://gpu.example/v1/chat/completions",
        prompts=["prompt"],
        dataset_digest=None,
        iterations=len(samples),
        concurrency=1,
        warmup=0,
        max_tokens=65536,
        timeout_seconds=120.0,
        planned=len(samples),
        sent=len(samples),
        cancelled=0,
        elapsed_seconds=10.0,
        samples=samples,
        warmup_results=[],
        interrupted=False,
    )


def test_truncated_samples_are_counted_separately_from_success():
    result = _result(
        [
            _sample(ordinal=0, finish_reason="length"),
            _sample(ordinal=1, finish_reason="stop", tokens=200),
        ]
    )

    # The request completed, so the success rate keeps both samples.
    assert result["metrics"]["success_rate"] == 1.0
    # Truncation is reported next to it rather than replacing it.
    assert result["counts"]["truncated"] == 1
    assert result["metrics"]["truncation_rate"] == 0.5


def test_completed_samples_report_no_truncation():
    result = _result([_sample(ordinal=0, finish_reason="stop", tokens=200)])

    assert result["counts"]["truncated"] == 0
    assert result["metrics"]["truncation_rate"] == 0.0


@pytest.mark.parametrize("max_tokens", [8193, 65536, 1_048_576])
def test_benchmark_sends_large_output_limits_unchanged(max_tokens):
    requests = []

    def handler(request):
        if request.method == "GET":
            return _route_response(request)
        requests.append(json.loads(request.content))
        return _sse_response(request)

    result, _ = run_benchmark(
        _client(handler),
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="restricted-key",
        prompts=["prompt"],
        max_tokens=max_tokens,
    )
    assert result["benchmark_success"] is True
    assert result["load"]["max_tokens"] == max_tokens
    assert len(requests) == 1
    assert requests[0]["max_tokens"] == max_tokens


@pytest.mark.parametrize("max_tokens", [0, -1, True, False, 1.5, "8192", None])
def test_invalid_output_limit_is_rejected_before_requests(max_tokens):
    def handler(request):
        pytest.fail("Invalid output limits must not send a request")

    with pytest.raises(ValidationError, match="positive integer"):
        run_benchmark(
            _client(handler),
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="restricted-key",
            prompts=["prompt"],
            max_tokens=max_tokens,
        )


@pytest.mark.parametrize("attributed", [False, True])
def test_cli_routes_and_trials_preserve_large_limits_and_report_truncation(
    tmp_path, attributed
):
    import httpx

    from tests.unit.cli_runtime_support import TrialService, prepare_baseline
    from tests.unit.recovery_workflow_support import invoke
    from tests.unit.test_reasoning_benchmark import _reasoning_events

    requests = []

    class LengthLimitedService(TrialService):
        def handler(self, request):
            if request.url.path == "/v1/chat/completions":
                self.calls.append(request)
                requests.append(json.loads(request.content))
                return httpx.Response(
                    200,
                    content=b"".join(_reasoning_events(content="Partial answer")),
                )
            return super().handler(request)

    service = prepare_baseline(tmp_path, LengthLimitedService())
    args = [
        "models",
        "benchmark",
        "demo",
        "-f",
        str(tmp_path / "prompts.txt"),
        "--max-tokens",
        "65536",
        "--api-key-stdin",
        "--require-success",
    ]
    if attributed:
        args.extend(
            ["--snapshot-file", str(tmp_path / "baseline.json"), "--trials", "2"]
        )
    code, result, stderr = invoke(service.client, args, key="scoped-test")

    assert code == 0, (result, stderr)
    assert len(requests) == (2 if attributed else 1)
    assert all(request["max_tokens"] == 65536 for request in requests)
    reports = (
        [trial["benchmark"] for trial in result["data"]["trials"]]
        if attributed
        else [result["data"]]
    )
    for report in reports:
        assert report["counts"]["truncated"] == 1
        assert report["metrics"]["truncation_rate"] == 1.0
        assert report["samples"][0]["final_text_present"] is True
    warnings = [
        w for w in result["warnings"] if w["code"] == "benchmark_samples_truncated"
    ]
    assert warnings
    assert all("without a final answer" not in w["message"] for w in warnings)
