"""Report persistence and process outcomes must describe different facts."""

import json
from io import StringIO
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings
from tests.unit.test_benchmark import _client, _route_response, _sse_response


def test_client_cleanup_failure_retains_measured_report():
    from gpustack_ctl.core.errors import APIError
    from gpustack_ctl.inference.benchmark import run_benchmark
    from gpustack_ctl.inference.inference_execution import InferenceRun

    async def close_then_fail(run, *args):
        await run.http.aclose()
        raise APIError("cleanup failed", code="inference_cleanup_failed")

    client = _client(
        lambda request: (
            _route_response(request)
            if request.method == "GET"
            else _sse_response(request)
        )
    )
    with patch.object(InferenceRun, "__aexit__", close_then_fail):
        report, _ = run_benchmark(
            client,
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="scoped",
            prompts=["one"],
        )
    assert report["counts"]["succeeded"] == 1
    assert not report["benchmark_success"]
    assert report["termination_reason"] == "cleanup_failed"


@pytest.mark.parametrize(
    "case,strict,expected",
    [
        ("auth", False, 4),
        ("all_failed", False, 4),
        ("partial", False, 0),
        ("partial", True, 4),
        ("success", True, 0),
    ],
)
def test_cli_keeps_report_when_outcome_is_nonzero(tmp_path, case, strict, expected):
    count = 0

    def handler(request):
        nonlocal count
        if request.method == "GET":
            return _route_response(request)
        count += 1
        if case == "auth":
            return httpx.Response(401)
        if case == "all_failed" or (case == "partial" and count == 1):
            return httpx.Response(503)
        return _sse_response(request)

    prompts, report = tmp_path / "prompts.txt", tmp_path / "report.json"
    prompts.write_text("one\ntwo\n")
    out = StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("http://gpu.example", "admin"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=_client(handler)),
        patch("sys.stdout", out),
        patch("sys.stdin", StringIO("scoped-test")),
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
                str(report),
                "--api-key-stdin",
                *(["--require-success"] if strict else []),
            ]
        )
    envelope = json.loads(out.getvalue())
    saved = json.loads(report.read_text())
    assert code == expected
    assert envelope["ok"] == (expected == 0)
    assert envelope["data"]["counts"] == saved["counts"]
    assert envelope["data"]["benchmark_success"] == (case == "success")
    assert "scoped-test" not in out.getvalue() + report.read_text()
    if case == "auth":
        assert count == 1 and saved["counts"]["cancelled"] == 1
        assert saved["termination_reason"] == "authentication_failed"
    if expected != 0:
        assert envelope["errors"][0]["details"]["report_available"]
    assert report.stat().st_mode & 0o777 == 0o600
