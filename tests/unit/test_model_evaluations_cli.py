"""Server evaluations cross the public CLI without creating deployments."""

from __future__ import annotations

import json
from copy import deepcopy

import httpx
import pytest

from tests.unit.cli_runtime_support import RuntimeService, http_cli, save

pytestmark = pytest.mark.slow

SPEC = {
    "source": "local_path",
    "local_path": "/models/demo",
    "backend": "vLLM",
    "replicas": 1,
    "gpu_selector": {"gpus_per_replica": 1},
    "backend_parameters": ["--max-model-len=4096"],
    "speculative_config": {"enabled": True, "algorithm": "mtp", "num_draft_tokens": 2},
}
RESULT = {
    "compatible": True,
    "compatibility_messages": [],
    "scheduling_messages": ["Server scheduling observation"],
    "default_spec": {**SPEC, "backend_version": "server-selected-version"},
    "resource_claim": {"ram": 1024, "vram": 2048},
    "resource_claim_by_cluster_id": {"1": {"ram": 1024, "vram": 2048}},
    "error": None,
    "error_message": None,
}


class EvaluationService(RuntimeService):
    def __init__(self, response=None, *, status=200, lost=False):
        super().__init__()
        self.response = (
            {"results": [deepcopy(RESULT)]} if response is None else response
        )
        self.status = status
        self.lost = lost

    def handler(self, request):
        self.calls.append(request)
        if request.method == "POST" and request.url.path == "/v2/model-evaluations":
            return httpx.Response(
                self.status,
                json=self.response,
                extensions={"drop_connection": self.lost},
            )
        return httpx.Response(404)


def evaluate(cli, tmp_path, *, body=None, expected=0, extra=()):
    path = save(
        tmp_path / "evaluation-input.json",
        {"cluster_id": 1, "model_specs": [deepcopy(SPEC)]} if body is None else body,
    )
    return cli("deploy", "evaluate", "--body-file", path, *extra, expected=expected)


@pytest.mark.parametrize("compatible", [True, False])
def test_server_assessment_is_returned_without_local_prediction(tmp_path, compatible):
    result = deepcopy(RESULT)
    result["compatible"] = compatible
    if not compatible:
        result.update(
            compatibility_messages=["Server rejected this model"],
            resource_claim=None,
            resource_claim_by_cluster_id={},
        )
    with http_cli(
        tmp_path, EvaluationService({"results": [result]}), base_path="/gpu"
    ) as (service, cli, _):
        payload = evaluate(cli, tmp_path)
        data = payload["data"]
        assert data["result"] == result
        assert data["status"] == ("compatible" if compatible else "incompatible")
        assert data["request_outcome"] == "succeeded"
        assert data["deployment_mutation"] is False
        assert data["inference_requests"] == 0
        assert data["freshness"]["server_computed_at"] is None
        assert data["freshness"]["cache_age_seconds"] is None
        assert [(r.method, r.url.path) for r in service.wire_calls] == [
            ("POST", "/gpu/v2/model-evaluations")
        ]
        assert json.loads(service.wire_calls[0].content) == {
            "cluster_id": 1,
            "model_specs": [SPEC],
        }
        assert data["request"] == {"cluster_id": 1, "model_specs": [SPEC]}
        assert "plan_version" not in data


@pytest.mark.parametrize(
    "changes",
    [
        {"owner_principal_id": 99},
        {"ready_replicas": 1},
        {"cluster_id": 99},
        {"source": "catalog"},
        {"local_path": ""},
        {"gpu_selector": {"gpus_per_replica": True}},
        {"speculative_config": {"enabled": "true"}},
        {"env": {"HF_TOKEN": "private-fixture-secret"}},
        {"backend_parameters": ["--api-key=private-fixture-secret"]},
    ],
)
def test_invalid_or_unrepresentable_spec_is_rejected_before_requests(tmp_path, changes):
    with http_cli(tmp_path, EvaluationService()) as (service, cli, _):
        evaluate(
            cli,
            tmp_path,
            body={"cluster_id": 1, "model_specs": [{**SPEC, **changes}]},
            expected=2,
        )
        assert service.wire_calls == []


@pytest.mark.parametrize(
    "changes",
    [
        {"compatible": "true"},
        {"error": "false"},
        {"compatibility_messages": "not a list"},
        {"resource_claim": {"ram": True, "vram": 2048}},
        {"resource_claim_by_cluster_id": {"2": {"ram": 1, "vram": 2}}},
    ],
)
def test_unreliable_response_cannot_become_a_compatibility_verdict(tmp_path, changes):
    with http_cli(
        tmp_path, EvaluationService({"results": [{**RESULT, **changes}]})
    ) as (service, cli, _):
        result = evaluate(cli, tmp_path, expected=4)
        assert result["errors"][0]["code"] == "evaluation_response_invalid"
        assert result["data"]["status"] == "unknown"
        assert result["data"]["request_outcome"] == "succeeded"
        assert len(service.wire_calls) == 1


@pytest.mark.parametrize(
    "source,reference",
    [
        ("huggingface", "huggingface_repo_id"),
        ("model_scope", "model_scope_model_id"),
        ("local_path", "local_path"),
    ],
)
def test_native_spec_is_sent_unchanged_without_default_or_brand_inference(
    tmp_path, source, reference
):
    spec = {
        "source": source,
        reference: "/models/demo" if source == "local_path" else "example/model",
        "backend": "ServerKnownBackend",
        "backend_parameters": ["--new-server-option=42"],
        "worker_selector": {},
        "gpu_selector": {"gpu_ids": None, "gpus_per_replica": 1},
        "distributed_inference_across_workers": None,
        "name": None,
        "gpu_filters": {"vendor": "server-vendor", "compute_capability": ">=7.0"},
        "quantization": "server-quantization",
        "mode": "standard",
    }
    result = {**RESULT, "default_spec": None}
    with http_cli(tmp_path, EvaluationService({"results": [result]})) as (
        service,
        cli,
        _,
    ):
        payload = evaluate(cli, tmp_path, body={"cluster_id": 1, "model_specs": [spec]})
        assert payload["data"]["status"] == "compatible"
        assert json.loads(service.wire_calls[0].content)["model_specs"] == [spec]


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"results": []},
        {"results": [RESULT, RESULT]},
        {"results": [{"compatible": True}]},
        {"results": [{**RESULT, "default_spec": {}}]},
    ],
)
def test_empty_partial_or_uncorrelated_evaluation_is_unknown(tmp_path, result):
    with http_cli(tmp_path, EvaluationService(result)) as (service, cli, _):
        payload = evaluate(cli, tmp_path, expected=4)
        assert payload["errors"][0]["code"] == "evaluation_response_invalid"
        assert payload["data"]["status"] == "unknown"
        assert len(service.wire_calls) == 1


@pytest.mark.parametrize(
    "body",
    [
        {"model_specs": [SPEC]},
        {"cluster_id": None, "model_specs": [SPEC]},
        {"cluster_id": True, "model_specs": [SPEC]},
        {"cluster_id": 0, "model_specs": [SPEC]},
        {"cluster_id": 1, "model_specs": []},
        {"cluster_id": 1, "model_specs": [SPEC] * 21},
        {"cluster_id": 1, "model_specs": [{}]},
    ],
)
def test_scope_and_single_spec_are_explicit_before_network(tmp_path, body):
    with http_cli(tmp_path, EvaluationService()) as (service, cli, _):
        evaluate(cli, tmp_path, body=body, expected=2)
        assert service.wire_calls == []
