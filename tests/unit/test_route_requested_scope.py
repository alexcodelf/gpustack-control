import json
from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter
from gpustack_ctl.commands.routes import handle_policy_set
from gpustack_ctl.core.context import CLIContext
from gpustack_ctl.core.errors import APIError, CLIError, ValidationError
from gpustack_ctl.resources.route_management import (
    create_route,
    delete_route,
    update_route,
)
from gpustack_ctl.resources.route_target_management import (
    delete_target,
    set_fallback,
    update_target,
)

ACTIONS = (
    "route-update",
    "route-delete",
    "target-update",
    "target-delete",
    "fallback",
    "policy-set",
)


def _policy_set(adapter, *, policy="public", principals_json=None):
    args = SimpleNamespace(
        route_id=7,
        policy=policy,
        principals_json=principals_json,
        yes=True,
    )
    context = CLIContext(
        settings=SimpleNamespace(gpustack_url="https://gpu.example"),
        output="json",
        pretty=False,
        debug=False,
        command="gpustackctl routes policy set",
        version="0.1.0",
        client_builder=lambda _settings: adapter,
    )
    return handle_policy_set(args, context)


def _write(adapter, action):
    if action == "route-update":
        return update_route(adapter, route_id=7, description="new", yes=True)
    if action == "route-delete":
        return delete_route(adapter, route_id=7, yes=True)
    if action == "target-update":
        return update_target(adapter, 9, {"weight": 2}, True)
    if action == "target-delete":
        return delete_target(adapter, 9, True)
    if action == "policy-set":
        return _policy_set(adapter)
    return set_fallback(adapter, 9, ["5xx"], True)


@pytest.fixture
def server():
    calls = []
    state = {
        "owner": 1,
        "next_owner": 1,
        "route_reads": 0,
        "route_id": 7,
        "route_status": 200,
        "deleted_route": False,
        "deleted_target": False,
        "description": "old",
        "policy": {"access_policy": "authed", "principals": []},
        "target": {
            "id": 9,
            "route_id": 7,
            "model_id": 11,
            "provider_id": None,
            "overridden_model_name": None,
            "weight": 1,
            "fallback_status_codes": None,
        },
    }

    def handler(request):
        calls.append(request)
        path = request.url.path
        if path == "/v2/model-routes/7":
            if request.method == "GET":
                state["route_reads"] += 1
                owner = (
                    state["owner"] if state["route_reads"] == 1 else state["next_owner"]
                )
                status = 404 if state["deleted_route"] else state["route_status"]
                return httpx.Response(
                    status,
                    json={
                        "id": state["route_id"],
                        "name": "chat",
                        "description": state["description"],
                        "owner_principal_id": owner,
                        "organization_id": 1,
                    },
                )
            if request.method == "PUT":
                state["description"] = json.loads(request.content)["description"]
                return httpx.Response(200, json={"id": 7})
            if request.method == "DELETE":
                state["deleted_route"] = True
                return httpx.Response(204)
        if path == "/v2/model-routes/7/access":
            if request.method == "POST":
                body = json.loads(request.content)
                state["policy"]["access_policy"] = body["access_policy"]
                if "principals" in body:
                    deduped = list(
                        {
                            (p["principal_type"], p["principal_id"]): p
                            for p in body["principals"]
                        }.values()
                    )
                    state["policy"]["principals"] = [
                        {**p, "principal_name": f"p-{p['principal_id']}"}
                        for p in deduped
                    ]
                return httpx.Response(200, json=state["policy"])
            if request.method == "GET":
                return httpx.Response(200, json=state["policy"])
        if path == "/v2/model-route-targets" and request.method == "GET":
            items = [] if state["deleted_target"] else [state["target"]]
            return httpx.Response(
                200,
                json={
                    "items": items,
                    "pagination": {"totalPage": 1, "total": len(items)},
                },
            )
        if path == "/v2/model-route-targets/9" and request.method == "PUT":
            state["target"].update(json.loads(request.content))
            return httpx.Response(200, json=state["target"])
        if path == "/v2/model-route-targets/9" and request.method == "DELETE":
            state["deleted_target"] = True
            return httpx.Response(204)
        if (
            path == "/v2/model-route-targets/9/set-fallback"
            and request.method == "POST"
        ):
            state["target"]["fallback_status_codes"] = json.loads(request.content)[
                "fallback_status_codes"
            ]
            return httpx.Response(200, json={})
        raise AssertionError((request.method, path))

    with httpx.Client(
        base_url="https://gpu.example",
        headers={"X-Organization-Id": "1"},
        transport=httpx.MockTransport(handler),
    ) as transport:
        adapter = GPUStackAdapter(
            SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport)
            )
        )
        yield adapter, transport, state, calls


@pytest.mark.parametrize("action", ACTIONS)
@pytest.mark.parametrize("owner", [2, None, True, "1"])
def test_explicit_scope_requires_observed_route_owner(server, action, owner):
    adapter, _, state, calls = server
    state["owner"] = state["next_owner"] = owner
    with pytest.raises(CLIError) as caught:
        _write(adapter, action)
    assert caught.value.details["reason"] in {
        "organization_mismatch",
        "organization_scope_unverified",
    }
    assert all(call.method == "GET" for call in calls)


@pytest.mark.parametrize("action", ACTIONS)
def test_requested_scope_matching_route_owner_allows_write(server, action):
    adapter, _, _, calls = server
    _write(adapter, action)
    assert sum(call.method != "GET" for call in calls) == 1


@pytest.mark.parametrize("action", ["target-update", "target-delete", "fallback"])
def test_parent_owner_drift_before_target_write_stops_it(server, action):
    adapter, _, state, calls = server
    state["next_owner"] = 2
    with pytest.raises(CLIError) as caught:
        _write(adapter, action)
    assert caught.value.code != "write_outcome_unknown"
    assert caught.value.details["reason"] == "organization_mismatch"
    assert caught.value.details["request_outcome"] == "not_sent"
    assert state["route_reads"] == 2
    assert all(call.method == "GET" for call in calls)


@pytest.mark.parametrize("action", ["target-update", "target-delete", "fallback"])
@pytest.mark.parametrize("fault", ["id", "unavailable"])
def test_target_parent_identity_must_be_available_and_match(server, action, fault):
    adapter, _, state, calls = server
    if fault == "id":
        state["route_id"] = 8
    else:
        state["route_status"] = 404
    with pytest.raises(CLIError):
        _write(adapter, action)
    assert all(call.method == "GET" for call in calls)


@pytest.mark.parametrize("action", ACTIONS)
def test_absent_requested_scope_preserves_existing_write_flow(server, action):
    adapter, transport, state, calls = server
    transport.headers.pop("X-Organization-Id")
    state["owner"] = state["next_owner"] = None
    _write(adapter, action)
    assert sum(call.method != "GET" for call in calls) == 1
    if action in {"target-update", "target-delete", "fallback", "policy-set"}:
        assert state["route_reads"] == 0


@pytest.mark.parametrize("bad_type", ["USER", "ORG", "GROUP", "system", "unknown", ""])
def test_policy_set_rejects_unsupported_principal_types_before_network(
    server, bad_type
):
    adapter, _, _, calls = server
    grants = json.dumps([{"principal_type": bad_type, "principal_id": 7}])
    with pytest.raises(ValidationError):
        _policy_set(adapter, policy="allowed_principals", principals_json=grants)
    assert calls == []


def test_policy_set_accepts_lowercase_principals_and_deduplicates_readback(server):
    adapter, _, state, calls = server
    grants = json.dumps(
        [
            {"principal_type": "user", "principal_id": 7},
            {"principal_type": "user", "principal_id": 7},
            {"principal_type": "org", "principal_id": 1},
            {"principal_type": "group", "principal_id": 9},
        ]
    )
    result = _policy_set(adapter, policy="allowed_principals", principals_json=grants)
    assert result["data"]["observation"]["status"] == "verified"
    assert len(state["policy"]["principals"]) == 3
    assert sum(call.method == "POST" for call in calls) == 1


@pytest.mark.parametrize("observed_owner", [5, None, True, "9", "OMIT"])
def test_create_route_rejects_mismatched_or_missing_owner_under_requested_scope(
    observed_owner,
):
    def handler(request: httpx.Request) -> httpx.Response:
        route = {"id": 12, "name": "chat"}
        if observed_owner != "OMIT":
            route["owner_principal_id"] = observed_owner
        if request.method == "POST" and request.url.path == "/v2/model-routes":
            return httpx.Response(200, json=route)
        if request.method == "GET" and request.url.path == "/v2/model-routes/12":
            return httpx.Response(200, json=route)
        return httpx.Response(404)

    with httpx.Client(
        base_url="https://gpu.example",
        headers={"X-Organization-Id": "9"},
        transport=httpx.MockTransport(handler),
    ) as transport:
        adapter = GPUStackAdapter(
            SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport)
            )
        )
        with pytest.raises(APIError) as caught:
            create_route(adapter, name="chat", yes=True)
    assert caught.value.code == "write_observation_failed"
    assert caught.value.data["request_outcome"] == "succeeded"


def test_create_route_verifies_when_owner_matches_requested_scope():
    def handler(request: httpx.Request) -> httpx.Response:
        route = {"id": 12, "name": "chat", "owner_principal_id": 9}
        if request.method == "POST" and request.url.path == "/v2/model-routes":
            return httpx.Response(200, json=route)
        if request.method == "GET" and request.url.path == "/v2/model-routes/12":
            return httpx.Response(200, json=route)
        return httpx.Response(404)

    with httpx.Client(
        base_url="https://gpu.example",
        headers={"X-Organization-Id": "9"},
        transport=httpx.MockTransport(handler),
    ) as transport:
        adapter = GPUStackAdapter(
            SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport)
            )
        )
        result = create_route(adapter, name="chat", yes=True)
    assert result["observation"]["status"] == "verified"
    assert result["id"] == 12
