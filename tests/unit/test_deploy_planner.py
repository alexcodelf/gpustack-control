"""The planner binds explicit intent and Server evidence, never local predictions."""

import json
from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.core.errors import PlanInvalidError
from gpustack_ctl.deploy.planner.deploy import (
    build_deployment_plan,
    review_server_defaults,
    validate_assessed_plan,
)
from tests.unit.server_assessment_support import evaluation_response
from tests.unit.test_deploy_apply import _build_plan


@pytest.mark.parametrize(
    "backend", ["vLLM", "SGLang", "MindIE", "unknown-custom-backend"]
)
@pytest.mark.parametrize("compatible", [True, False])
def test_no_backend_brand_can_override_the_server_result(backend, compatible):
    calls = []

    def handler(request):
        calls.append(request)
        if request.method == "GET" and request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "prod"}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if request.method == "GET" and request.url.path == "/v2/inference-backends":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "backend_name": backend, "enabled": True}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        assert request.method == "POST" and request.url.path == "/v2/model-evaluations"
        return httpx.Response(200, json=evaluation_response(compatible=compatible))

    with httpx.Client(
        base_url="https://gpu.example/v2/", transport=httpx.MockTransport(handler)
    ) as transport:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: transport)
        )
        plan, _ = build_deployment_plan(
            client,
            spec={
                "source": "local_path",
                "local_path": "/models/demo",
                "name": "demo",
                "backend": backend,
                "replicas": 8,
            },
            cluster_id=1,
            requested={
                "source": "local_path",
                "model": "/models/demo",
                "cluster": 1,
                "replicas": 8,
            },
            server_url="https://gpu.example",
        )
    assert plan.status == ("ready" if compatible else "blocked")
    assert "fallback" not in plan.to_dict()
    assert plan.reviewed_spec["backend"] == backend
    assert len(calls) == (3 if compatible else 2)
    assert json.loads(calls[1].content)["model_specs"][0]["replicas"] == 8


@pytest.mark.parametrize(
    "field,value",
    [
        ("replicas", 2),
        ("backend", "Other"),
        ("placement_strategy", "spread"),
        ("gpu_selector", {"gpus_per_replica": 2}),
    ],
)
def test_server_suggestions_cannot_change_explicit_values(field, value):
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "name": "demo",
        "backend": "vLLM",
        "replicas": 1,
        "placement_strategy": "binpack",
        "gpu_selector": {"gpus_per_replica": 1},
    }
    proposal = {**spec, field: value}
    report = {
        "request": {"cluster_id": 1},
        "result": evaluation_response(default_spec=proposal)["results"][0],
        "result_redacted": False,
    }
    reviewed, changes, blockers = review_server_defaults(spec, report)
    assert reviewed == spec
    assert any(item["kind"] == "conflict" for item in changes)
    assert any(item["code"] == "server_defaults_conflict" for item in blockers)


def test_proposal_changes_are_stable_after_private_json_serialization():
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "name": "demo",
        "backend": "vLLM",
        "replicas": 1,
    }
    proposal = {
        **spec,
        "gpu_selector": {"gpus_per_replica": 2},
        "backend_parameters": ["--max-model-len=4096"],
    }
    report = {
        "request": {"cluster_id": 1},
        "result": evaluation_response(default_spec=proposal)["results"][0],
        "result_redacted": False,
    }
    assert review_server_defaults(spec, report) == review_server_defaults(
        spec, json.loads(json.dumps(report, sort_keys=True))
    )


@pytest.mark.parametrize(
    "path,value",
    [
        (("requested", "model"), "different-model"),
        (("cluster", "id"), 2),
        (("blockers",), [{"code": "blocked", "message": "blocked"}]),
        (("requested", "revision"), "pretend-pin"),
        (("reviewed_spec", "backend"), "other"),
        (("reviewed_spec", "name"), "other-name"),
        (("status",), "blocked"),
        (("reviewed_spec", "replicas"), 2),
        (("evaluation", "status"), "incompatible"),
        (("evaluation", "request_outcome"), "unknown"),
        (("evaluation", "result", "compatible"), False),
        (("evaluation", "result_redacted"), True),
        (("evaluation", "context", "server_url"), "https://other.example"),
        (("plan_kind",), "unknown"),
    ],
)
def test_altered_display_or_execution_fields_cannot_detach_from_assessment(path, value):
    plan = _build_plan()
    target = plan
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(PlanInvalidError):
        validate_assessed_plan(plan)


def test_saved_plan_does_not_accept_a_second_metadata_authority():
    plan = _build_plan()
    validate_assessed_plan(plan)
    plan["model_metadata"] = {"weight_bytes": 10**30}
    with pytest.raises(PlanInvalidError):
        validate_assessed_plan(plan)
