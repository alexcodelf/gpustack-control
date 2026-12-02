"""Evaluation uncertainty, private handoff and transport limits at the CLI seam."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from copy import deepcopy

import httpx
import pytest

from tests.unit.cli_runtime_support import http_cli
from tests.unit.test_model_evaluations_cli import (
    RESULT,
    SPEC,
    EvaluationService,
    evaluate,
)

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("status", [401, 403, 404, 422, 429, 503])
def test_denied_evaluation_is_one_request_without_version_fallback(tmp_path, status):
    with http_cli(
        tmp_path,
        EvaluationService({"detail": "private-server-error-body"}, status=status),
    ) as (service, cli, _):
        result = evaluate(cli, tmp_path, expected=4)
        assert len(service.wire_calls) == 1
        assert service.wire_calls[0].url.path == "/v2/model-evaluations"
        assert result["errors"][0]["details"]["status_code"] == status
        assert result["data"]["status"] == "unknown"
        assert "private-server-error-body" not in json.dumps(result)


def test_lost_response_keeps_unknown_server_computation_and_private_result(tmp_path):
    output = tmp_path / "result.json"
    with http_cli(tmp_path, EvaluationService(lost=True)) as (service, cli, _):
        result = evaluate(cli, tmp_path, expected=4, extra=("--result-file", output))
        assert result["data"]["request_outcome"] == "unknown"
        assert result["data"]["remote_execution_unknown"] is True
        assert result["data"]["evaluation_requests"] == 1
        assert len(service.wire_calls) == 1
        saved = json.loads(output.read_text())
        assert saved["ok"] is False
        assert saved["data"] == result["data"]
        assert output.stat().st_mode & 0o077 == 0


def test_server_assessment_error_preserves_received_facts(tmp_path):
    response = {
        **RESULT,
        "compatible": False,
        "error": True,
        "error_message": "Server evaluation failed",
        "resource_claim": None,
        "resource_claim_by_cluster_id": None,
    }
    with http_cli(tmp_path, EvaluationService({"results": [response]})) as (
        service,
        cli,
        _,
    ):
        payload = evaluate(cli, tmp_path, expected=4)
        assert payload["errors"][0]["code"] == "evaluation_failed"
        assert payload["data"]["status"] == "failed"
        assert payload["data"]["request_outcome"] == "succeeded"
        assert payload["data"]["result"] == response
        assert len(service.wire_calls) == 1


@pytest.mark.parametrize(
    "raw",
    [
        '{"cluster_id":1,"cluster_id":2,"model_specs":[' + json.dumps(SPEC) + "]}",
        '{"cluster_id":1,"model_specs":[{"source":"local_path","source":"huggingface","local_path":"/models/demo"}]}',
        '{"cluster_id":1,"model_specs":['
        + json.dumps({**SPEC, "meta": {"number": 1}}).replace(
            '"number": 1', '"number": NaN'
        )
        + "]}",
    ],
)
def test_ambiguous_json_input_is_rejected_before_server_contact(tmp_path, raw):
    path = tmp_path / "body.json"
    path.write_text(raw)
    path.chmod(0o600)
    with http_cli(tmp_path, EvaluationService()) as (service, cli, _):
        cli("deploy", "evaluate", "--body-file", path, expected=2)
        assert service.wire_calls == []


def test_server_proposal_does_not_expose_opaque_environment_or_secret_arguments(
    tmp_path,
):
    response = deepcopy(RESULT)
    response["default_spec"].update(
        env={"HF_TOKEN": "private-proposal-value"},
        backend_parameters=["--api-key=private-parameter-value"],
    )
    with http_cli(tmp_path, EvaluationService({"results": [response]})) as (
        service,
        cli,
        _,
    ):
        payload = evaluate(cli, tmp_path)
        assert payload["data"]["status"] == "compatible"
        assert payload["data"]["result_redacted"] is True
        assert "private-proposal-value" not in json.dumps(payload)
        assert "private-parameter-value" not in json.dumps(payload)
        assert json.loads(service.wire_calls[0].content)["model_specs"][0] == SPEC


class SlowEvaluation(EvaluationService):
    def handler(self, request):
        time.sleep(0.35)
        return super().handler(request)


def test_timeout_stops_waiting_without_retry_or_claiming_server_cancellation(tmp_path):
    with http_cli(tmp_path, SlowEvaluation()) as (service, cli, _):
        payload = evaluate(cli, tmp_path, expected=4, extra=("--timeout", "0.05"))
        assert payload["errors"][0]["code"] == "evaluation_timeout"
        assert payload["data"]["remote_execution_unknown"] is True
        assert payload["data"]["status"] == "unknown"
        assert len(service.wire_calls) == 1


def test_oversized_response_is_not_parsed_or_retried(tmp_path):
    response = deepcopy(RESULT)
    response["scheduling_messages"] = ["x" * 2_000_001]
    with http_cli(tmp_path, EvaluationService({"results": [response]})) as (
        service,
        cli,
        _,
    ):
        payload = evaluate(cli, tmp_path, expected=4)
        assert payload["errors"][0]["code"] == "evaluation_response_too_large"
        assert payload["data"]["status"] == "unknown"
        assert len(service.wire_calls) == 1


class RawEvaluation(EvaluationService):
    def __init__(self, content):
        super().__init__()
        self.content = content

    def handler(self, request):
        self.calls.append(request)
        return httpx.Response(200, content=self.content)


@pytest.mark.parametrize(
    "raw",
    [
        b"<html>gateway error</html>",
        b'{"results":',
        b"[]",
        b'{"results":[],"results":[]}',
        b'{"results":[{"compatible":true,"resource_claim":{"ram":NaN,"vram":1}}]}',
        b'{"results":[{"compatible":true,"resource_claim":{"ram":1e999,"vram":1}}]}',
    ],
)
def test_invalid_wire_json_never_yields_a_server_verdict(tmp_path, raw):
    with http_cli(tmp_path, RawEvaluation(raw)) as (service, cli, _):
        payload = evaluate(cli, tmp_path, expected=4)
        assert payload["errors"][0]["code"] == "evaluation_response_invalid"
        assert payload["data"]["status"] == "unknown"
        assert payload["data"]["request_outcome"] == "succeeded"
        assert len(service.wire_calls) == 1


@pytest.mark.parametrize(
    "case", ["secret_public_input", "existing_result", "oversized_input"]
)
def test_file_handoff_rejects_before_any_request(tmp_path, case):
    path = tmp_path / "input.json"
    spec = (
        {**SPEC, "env": {"HF_TOKEN": "hf_secret"}}
        if case == "secret_public_input"
        else SPEC
    )
    path.write_text(json.dumps({"cluster_id": 1, "model_specs": [spec]}))
    path.chmod(0o644 if case == "secret_public_input" else 0o600)
    output = tmp_path / "out.json"
    if case == "existing_result":
        output.write_text("existing evidence")
    if case == "oversized_input":
        path.write_text(" " * 1_000_001)
    with http_cli(tmp_path, EvaluationService()) as (service, cli, _):
        cli(
            "deploy",
            "evaluate",
            "--body-file",
            path,
            "--result-file",
            output,
            expected=2,
        )
        assert service.wire_calls == []
    if case == "existing_result":
        assert output.read_text() == "existing evidence"


def test_positive_and_negative_results_are_private_non_executable_handoffs(tmp_path):
    with http_cli(tmp_path, EvaluationService()) as (service, cli, _):
        output = tmp_path / "result.json"
        payload = evaluate(cli, tmp_path, extra=("--result-file", output))
        assert json.loads(output.read_text())["data"] == payload["data"]
        assert output.stat().st_mode & 0o077 == 0
        before = len(service.wire_calls)
        cli("deploy", "apply", "--plan-file", output, "--confirm", expected=2)
        assert len(service.wire_calls) == before


@pytest.mark.parametrize("timeout", ["0", "-1", "nan", "inf", "3601"])
def test_invalid_time_budget_sends_no_request(tmp_path, timeout):
    with http_cli(tmp_path, EvaluationService()) as (service, cli, _):
        evaluate(cli, tmp_path, expected=2, extra=("--timeout", timeout))
        assert service.wire_calls == []


@pytest.mark.parametrize(
    "url",
    [
        "https://user:private-url-value@example.invalid/model",
        "https://example.invalid/model?signature=private-url-value",
    ],
)
def test_sensitive_urls_are_rejected_on_input_and_redacted_in_server_messages(
    tmp_path, url
):
    with http_cli(tmp_path, EvaluationService()) as (service, cli, _):
        evaluate(
            cli,
            tmp_path,
            body={
                "cluster_id": 1,
                "model_specs": [{**SPEC, "meta": {"location": url}}],
            },
            expected=2,
        )
        assert service.wire_calls == []
    response = {**RESULT, "scheduling_messages": ["Worker checked " + url]}
    with http_cli(tmp_path, EvaluationService({"results": [response]})) as (
        service,
        cli,
        _,
    ):
        payload = evaluate(cli, tmp_path)
        assert "private-url-value" not in json.dumps(payload)
        assert payload["data"]["result_redacted"] is True
        assert len(service.wire_calls) == 1


@pytest.mark.parametrize("case", ["compatible", "incompatible", "denied"])
def test_pretty_output_keeps_server_verdict_and_operation_facts(tmp_path, case):
    response = {"results": [{**RESULT, "compatible": case == "compatible"}]}
    path = tmp_path / "pretty-input.json"
    path.write_text(json.dumps({"cluster_id": 1, "model_specs": [SPEC]}))
    path.chmod(0o600)
    with http_cli(
        tmp_path, EvaluationService(response, status=403 if case == "denied" else 200)
    ) as (service, _, environment):
        process = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "gpustack_ctl",
                "deploy",
                "evaluate",
                "--body-file",
                str(path),
                "--pretty",
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert process.returncode == (4 if case == "denied" else 0), (
            process.stdout + process.stderr
        )
        output = process.stderr if case == "denied" else process.stdout
        assert "evaluation_requests: 1" in output
        assert "deployment_mutation: false" in output
        if case == "denied":
            assert process.stdout == ""
            assert "status: unknown" in output
            assert "remote_access_denied" in output
        else:
            assert "Server scheduling observation" in output
            assert "resource_claim" in output
            assert "default_spec" in output
        assert "not a deployment approval" in output
        assert len(service.wire_calls) == 1
        assert "management-test" not in process.stdout + process.stderr
