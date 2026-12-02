"""Source metadata helps selection; Server alone assesses a deployment."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy

import httpx
import pytest

from tests.unit.cli_runtime_support import http_cli
from tests.unit.deployment_cli_support import AssessedDeploymentService

pytestmark = pytest.mark.slow

HF_INFO = {
    "id": "example/text-model",
    "sha": "a" * 40,
    "private": False,
    "gated": "manual",
    "tags": ["vllm", "gguf"],
    "pipeline_tag": "text-generation",
    "config": {
        "architectures": ["VisionLanguageModel"],
        "model_type": "vision_language",
        "vision_config": {"max_position_embeddings": 1024},
        "text_config": {"max_position_embeddings": 131072},
    },
    "siblings": [
        {"rfilename": "model-q4.gguf", "size": 100},
        {"rfilename": "model-q8.gguf", "size": 200},
    ],
}

MS_INFO = {
    "Code": 200,
    "Data": {
        "Revision": "master",
        "Architectures": ["ExampleModel"],
        "ModelType": ["example"],
        "BackendSupport": {
            "model_id": "example/text-model",
            "backend_info": {"vllm": {"text": "source-version"}},
        },
        "max_position_embeddings": 32768,
        "ReadMeContent": "Our model has unlimited context and always fits in memory.",
    },
}

# Only the external source transport is replaced. Parsing, model normalization,
# CLI dispatch and formatting execute in the real child process.
SOURCE_TRANSPORT = """
import os, sys
from urllib import parse
from unittest.mock import patch
import httpx
from gpustack_ctl.cli import main

original_send = httpx.Client.send
gpu_parts = parse.urlsplit(os.environ["GPUSTACK_URL"])
gpu_port = gpu_parts.port or (443 if gpu_parts.scheme == "https" else 80)

def source_send(self, request, **kwargs):
    url_parts = parse.urlsplit(str(request.url))
    req_port = url_parts.port or (443 if url_parts.scheme == "https" else 80)
    if (
        url_parts.scheme == gpu_parts.scheme
        and url_parts.hostname == gpu_parts.hostname
        and req_port == gpu_port
    ):
        return original_send(self, request, **kwargs)
    if url_parts.hostname not in {"huggingface.co", "www.modelscope.cn"}:
        raise AssertionError("Unexpected external source")
    if os.environ.get("TEST_SOURCE_OFFLINE") == "1":
        raise httpx.ConnectError(
            "source metadata is unavailable from this client",
            request=request,
        )
    target = os.environ["GPUSTACK_URL"].rstrip("/") + url_parts.path
    if url_parts.query:
        target += "?" + url_parts.query
    headers = {"X-Test-Source": url_parts.hostname}
    if "accept" in request.headers:
        headers["Accept"] = request.headers["accept"]
    body = request.read() if request.method not in {"GET", "HEAD"} else None
    local = self.build_request(
        request.method,
        target,
        content=body,
        headers=headers,
    )
    return original_send(self, local, **kwargs)

with patch("httpx.Client.send", autospec=True, side_effect=source_send):
    raise SystemExit(main(sys.argv[1:]))
"""


class SourceService(AssessedDeploymentService):
    def __init__(self, *, info=None, raw_response=None):
        super().__init__()
        self.info = deepcopy(HF_INFO if info is None else info)
        self.raw_response = raw_response
        self.source_requests = []

    def handler(self, request):
        if request.headers.get("X-Test-Source") == "huggingface.co":
            self.source_requests.append(request)
            if self.raw_response is not None:
                return httpx.Response(200, content=self.raw_response)
            return httpx.Response(200, json=self.info)
        if request.headers.get("X-Test-Source") == "www.modelscope.cn":
            self.source_requests.append(request)
            return httpx.Response(200, json=MS_INFO)
        return super().handler(request)


def invoke_source_cli(environment, *args, expected=0, offline=False, pretty=False):
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            SOURCE_TRANSPORT,
            *map(str, args),
            *(["--pretty"] if pretty else ["--output", "json"]),
        ],
        env={**environment, "TEST_SOURCE_OFFLINE": "1" if offline else "0"},
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert result.returncode == expected, result.stdout + result.stderr
    assert "management-test" not in result.stdout + result.stderr
    return result.stdout if pretty else json.loads(result.stdout)


@pytest.mark.parametrize("gated", ["auto", "manual"])
def test_inspection_preserves_source_facts_without_certifying_a_deployment(
    tmp_path, gated
):
    info = deepcopy(HF_INFO)
    info["gated"] = gated
    with http_cli(tmp_path, SourceService(info=info)) as (service, _, environment):
        result = invoke_source_cli(
            environment,
            "models",
            "inspect",
            "--candidate-id",
            "huggingface:example/text-model",
        )
        data = result["data"]
        assert data["gated"] is True
        assert data["context_window"] == 131072
        assert data["weight_bytes"] == 300
        evidence = data["inspection"]
        assert evidence["basis"] == "source_metadata"
        assert evidence["deployment_evaluated"] is False
        assert evidence["runtime_verified"] is False
        assert (
            evidence["field_semantics"]["weight_bytes"]
            == "listed_weight_file_sizes_not_runtime_memory"
        )
        assert (
            evidence["field_semantics"]["backend_candidates"]
            == "source_hints_not_server_compatibility"
        )
        assert (
            evidence["field_semantics"]["revision"]
            == "source_reported_not_deployment_pin"
        )
        assert evidence["observed_at"]
        assert len(service.source_requests) == 1
        assert service.evaluations == []
        assert not service.models


def test_conflicting_declared_context_limits_remain_unknown(tmp_path):
    info = deepcopy(HF_INFO)
    info["config"]["max_position_embeddings"] = 32768
    with http_cli(tmp_path, SourceService(info=info)) as (_, _, environment):
        result = invoke_source_cli(
            environment,
            "models",
            "inspect",
            "--candidate-id",
            "huggingface:example/text-model",
        )
        assert result["data"]["context_window"] is None
        assert "context_window" in result["data"]["missing_evidence"]


def test_modelscope_inspection_reports_source_claims_without_accepting_readme_assertions(
    tmp_path,
):
    with http_cli(tmp_path, SourceService()) as (service, _, environment):
        result = invoke_source_cli(
            environment,
            "models",
            "inspect",
            "--candidate-id",
            "modelscope:example/text-model",
        )
        data = result["data"]
        assert data["revision"] == "master"
        assert data["context_window"] == 32768
        assert data["backend_candidates"] == ["vllm"]
        assert data["inspection"]["basis"] == "source_metadata"
        assert data["inspection"]["deployment_evaluated"] is False
        assert service.evaluations == []
        assert not service.models


def test_pretty_inspection_explains_evidence_scope(tmp_path):
    with http_cli(tmp_path, SourceService()) as (_, _, environment):
        result = invoke_source_cli(
            environment,
            "models",
            "inspect",
            "--candidate-id",
            "huggingface:example/text-model",
            pretty=True,
        )
        assert "Source inspection" in result
        assert "deployment_evaluated: false" in result
        assert "runtime_verified: false" in result
        assert "not a deployment requirement" in result


@pytest.mark.parametrize(
    "case", ["duplicate_keys", "nonfinite_number", "oversized_response", "invalid_utf8"]
)
def test_untrusted_source_response_is_bounded_and_cannot_supply_ambiguous_json(
    tmp_path, case
):
    encoded = json.dumps(HF_INFO)
    responses = {
        "duplicate_keys": '{"gated": false,' + encoded[1:],
        "nonfinite_number": '{"extra": NaN,' + encoded[1:],
        "oversized_response": " " * 8_000_001 + encoded,
        "invalid_utf8": b"\\xff",
    }
    with http_cli(tmp_path, SourceService(raw_response=responses[case])) as (
        service,
        _,
        environment,
    ):
        failure = invoke_source_cli(
            environment,
            "models",
            "inspect",
            "--candidate-id",
            "huggingface:example/text-model",
            expected=4,
        )
        assert failure["ok"] is False
        assert failure["data"] == {}
        assert len(service.source_requests) == 1
        assert service.evaluations == []
        assert not service.models


@pytest.mark.parametrize("source", ["huggingface", "modelscope"])
def test_exact_deployment_does_not_require_client_hub_access(tmp_path, source):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, _, environment):
        path = tmp_path / "plan.json"
        planned = invoke_source_cli(
            environment,
            "deploy",
            "plan",
            "--candidate-id",
            f"{source}:example/private-model",
            "--cluster-id",
            "1",
            "--backend",
            "vllm",
            "--save-to",
            path,
            offline=True,
        )
        assert planned["data"]["plan_version"] == 1
        assert planned["data"]["evaluation"]["status"] == "compatible"
        receipt = invoke_source_cli(
            environment,
            "deploy",
            "apply",
            "--plan-file",
            path,
            "--confirm",
            offline=True,
        )
        assert receipt["data"]["model"]["id"] == 101
        assert len(service.evaluations) == 2
        assert all(
            "huggingface.co" not in str(r.url) and "modelscope.cn" not in str(r.url)
            for r in service.wire_calls
        )
        assert (
            len(
                [
                    r
                    for r in service.wire_calls
                    if r.method == "POST" and r.url.path == "/v2/models"
                ]
            )
            == 1
        )
