from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.core.errors import CLIError
from gpustack_ctl.inference.benchmark import run_benchmark
from gpustack_ctl.inference.inference_smoke import run_inference_smoke
from gpustack_ctl.resources.access_management import (
    AccessShowOptions,
    create_route_access,
    show_route_access,
)


@pytest.fixture
def server():
    calls = []
    state = {
        "route": {
            "id": 3,
            "name": "qwen",
            "owner_principal_id": 7,
            "ready_targets": 1,
            "targets": 1,
        },
        "visible": {"id": 3, "name": "team/qwen", "owner_principal_id": 7},
        "status": 200,
        "organization": None,
        "organization_status": 200,
        "my_organizations": None,
        "user": None,
    }

    def handler(request):
        calls.append(request)
        path = request.url.path
        if path == "/v2/model-routes":
            items = [state["route"]] if request.url.params.get("name") == "qwen" else []
            return httpx.Response(
                200,
                json={
                    "items": items,
                    "pagination": {"totalPage": 1, "total": len(items)},
                },
            )
        if path == "/v2/my-models/3":
            return httpx.Response(state["status"], json=state["visible"])
        if path == "/v2/model-route-targets":
            return httpx.Response(
                200, json={"items": [], "pagination": {"totalPage": 1, "total": 0}}
            )
        if path == "/v2/model-routes/3/access":
            return httpx.Response(200, json={"items": []})
        if path == "/openapi.json":
            return httpx.Response(200, json={"openapi": "3.0.0", "paths": {}})
        if path == "/v2/users/me/organizations":
            orgs = state["my_organizations"]
            return httpx.Response(
                200 if orgs is not None else 404,
                json=orgs if orgs is not None else {"detail": "Not Found"},
            )
        if path == "/v2/organizations/7":
            if state["organization_status"] != 200:
                return httpx.Response(
                    state["organization_status"], json={"detail": "Forbidden"}
                )
            owner = state["organization"]
            return httpx.Response(
                200 if owner is not None else 404,
                json=owner if owner is not None else {"detail": "Not Found"},
            )
        if path == "/v2/users/7":
            owner = state["user"]
            return httpx.Response(
                200 if owner is not None else 404,
                json=owner if owner is not None else {"detail": "Not Found"},
            )
        if path == "/v2/api-keys" and request.method == "POST":
            return httpx.Response(
                200,
                json={**json.loads(request.content), "id": 9, "value": "test-key"},
            )
        if path == "/v1/chat/completions":
            body = json.loads(request.content)
            assert body["model"] == state["visible"]["name"]
            if body["stream"]:
                return httpx.Response(
                    200,
                    text='data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]
                },
            )
        raise AssertionError((request.method, path))

    with httpx.Client(
        base_url="http://mock.invalid", transport=httpx.MockTransport(handler)
    ) as http:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: http),
            inference_client_factory=lambda: httpx.AsyncClient(
                transport=httpx.MockTransport(handler), trust_env=False
            ),
        )
        yield client, state, calls


def invoke(client, operation, selector):
    common = {"management_base_url": "http://mock.invalid"}
    if operation == "access":
        return show_route_access(
            client, **common, options=AccessShowOptions(route_name=selector)
        )
    if operation == "access-create":
        return create_route_access(client, **common, route_name=selector)
    common.update(route_name=selector, api_key="test-inference-key")
    if operation == "smoke":
        return run_inference_smoke(client, **common)
    return run_benchmark(
        client,
        **common,
        prompts=["OK"],
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=8,
        max_duration_seconds=5,
    )


@pytest.mark.parametrize("operation", ["access", "access-create", "smoke", "benchmark"])
@pytest.mark.parametrize("selector", ["qwen", "team/qwen"])
def test_consumers_use_server_effective_name(server, operation, selector):
    client, _, calls = server
    result, _ = invoke(client, operation, selector)
    if operation in {"access", "access-create"}:
        assert result["access"]["model"] == "team/qwen"
        assert result["access"]["allowed_model_names"] == ["team/qwen"]
    assert sum(r.url.path == "/v2/my-models/3" for r in calls) == 1


@pytest.mark.parametrize("operation", ["access-create", "smoke", "benchmark"])
@pytest.mark.parametrize("status", [403, 404, 500])
def test_missing_name_evidence_stops_inference(server, operation, status):
    client, state, calls = server
    state["status"] = status
    with pytest.raises(CLIError):
        invoke(client, operation, "qwen")
    assert all(r.method == "GET" for r in calls)


@pytest.mark.parametrize(
    "visible",
    [
        {"id": 4, "name": "team/qwen", "owner_principal_id": 7},
        {"id": 3, "name": "team/qwen", "owner_principal_id": 8},
        {"id": 3, "name": "team/qwen"},
        {"id": 3, "name": "team/other", "owner_principal_id": 7},
    ],
)
@pytest.mark.parametrize("operation", ["access-create", "smoke", "benchmark"])
def test_mismatched_consumption_identity_stops_fallback(server, visible, operation):
    client, state, calls = server
    state["visible"] = visible
    state["organization"] = {"id": 7, "name": "team"}
    state["user"] = {"id": 7, "username": "team"}
    with pytest.raises(CLIError) as error:
        invoke(client, operation, "qwen")
    assert error.value.details["reason"] == "consumption_identity_mismatch"
    assert all(r.method == "GET" for r in calls)
    assert not any(
        "/organizations/" in r.url.path or "/users/" in r.url.path for r in calls
    )


def test_consumption_mismatch_cannot_use_ownerless_raw_name(server):
    client, state, calls = server
    state["route"].pop("owner_principal_id")
    state["visible"]["id"] = 4
    with pytest.raises(CLIError) as error:
        invoke(client, "smoke", "qwen")
    assert error.value.details["reason"] == "consumption_identity_mismatch"
    assert all(r.method == "GET" for r in calls)


@pytest.mark.parametrize("owner_id", [999, None, True, "7"])
def test_owner_response_must_match_requested_principal(server, owner_id):
    client, state, calls = server
    state["status"] = 404
    state["organization"] = {"id": owner_id, "name": "team"}
    state["user"] = {"id": 7, "username": "team"}
    with pytest.raises(CLIError) as error:
        invoke(client, "access-create", "qwen")
    assert error.value.details["reason"] == "owner_principal_identity_mismatch"
    assert all(r.method == "GET" for r in calls)
    assert not any(r.url.path == "/v2/users/7" for r in calls)


@pytest.mark.parametrize(
    ("source", "owner_name", "effective_name"),
    [
        ("organizations_endpoint", "team", "team/qwen"),
        ("organizations_endpoint", "default", "qwen"),
        ("me_organizations", "team", "team/qwen"),
        ("me_organizations_personal", "alice", "qwen"),
    ],
)
@pytest.mark.parametrize("operation", ["access-create", "smoke", "benchmark"])
def test_unavailable_consumption_view_allows_matching_owner_fallback(
    server, source, owner_name, effective_name, operation
):
    client, state, calls = server
    state["status"] = 404
    if source == "organizations_endpoint":
        state["organization"] = {"id": 7, "name": owner_name}
    elif source == "me_organizations":
        state["organization_status"] = 403
        state["my_organizations"] = [
            {
                "organization": {
                    "id": 7,
                    "name": owner_name,
                    "is_personal": False,
                    "is_platform": False,
                },
                "role": "owner",
            }
        ]
    else:
        state["organization_status"] = 403
        state["my_organizations"] = [
            {
                "organization": {
                    "id": 7,
                    "name": owner_name,
                    "is_personal": True,
                    "is_platform": False,
                },
                "role": "owner",
            }
        ]
    state["visible"]["name"] = effective_name
    result, _ = invoke(client, operation, "qwen")
    if operation == "access-create":
        assert result["access"]["allowed_model_names"] == [effective_name]
    elif operation == "benchmark":
        assert result["route"]["effective_model_name"] == effective_name
    else:
        assert result["model"] == effective_name
    assert any(r.method == "POST" for r in calls)
    assert not any(r.url.path == "/v2/users/7" for r in calls)


@pytest.mark.parametrize("operation", ["access-create", "smoke", "benchmark"])
def test_user_endpoint_is_never_queried_to_fabricate_prefix(server, operation):
    client, state, calls = server
    state["status"] = 404
    state["user"] = {"id": 7, "username": "alice"}
    with pytest.raises(CLIError):
        invoke(client, operation, "qwen")
    assert all(r.method == "GET" for r in calls)
    assert not any(r.url.path == "/v2/users/7" for r in calls)


def test_platform_route_name_is_observed_not_inferred(server):
    client, state, _ = server
    state["visible"]["name"] = "qwen"
    result, _ = invoke(client, "smoke", "qwen")
    assert result["model"] == "qwen"
