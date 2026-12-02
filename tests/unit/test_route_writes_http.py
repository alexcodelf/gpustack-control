import json

import httpx
import pytest

from tests.unit.control_http_support import invoke


@pytest.mark.parametrize("action", ["metadata", "rename", "clear", "replace"])
@pytest.mark.parametrize("fault", [None, "changed", "mismatch", "timeout", "observe"])
def test_route_update_preserves_or_replaces_targets(action, fault):
    route = {
        "id": 7,
        "name": "chat",
        "description": "old",
        "categories": ["llm"],
        "meta": {"token": "keep"},
        "generic_proxy": False,
        "owner_principal_id": 1,
        "targets": 1,
        "lb_mode": "weighted",
        "plugins": {"lb": {"mode": "weighted"}},
    }
    target = {
        "id": 9,
        "route_id": 7,
        "model_id": 11,
        "provider_id": None,
        "weight": 1,
        "overridden_model_name": None,
        "fallback_status_codes": None,
    }
    targets = [target]
    replacement = [{"provider_id": 12, "overridden_model_name": "remote", "weight": 2}]
    flags = {
        "metadata": ["--description", "new"],
        "rename": ["--name", "renamed"],
        "clear": ["--targets-json", "[]"],
        "replace": ["--targets-json", json.dumps(replacement)],
    }[action]
    bodies, reads = [], []

    def handler(request):
        nonlocal targets
        path = request.url.path
        if request.method == "PUT":
            body = json.loads(request.content)
            bodies.append(body)
            if fault == "timeout":
                raise httpx.ReadTimeout("private", request=request)
            route.update({k: v for k, v in body.items() if k != "targets"})
            if "targets" in body:
                targets = [
                    {"route_id": 7, "id": t.get("id", 10), **t} for t in body["targets"]
                ]
                if targets and all((t.get("weight") or 0) > 0 for t in targets):
                    route["lb_mode"] = "weighted"
                    route["plugins"] = {"lb": {"mode": "weighted"}}
                else:
                    route.pop("lb_mode", None)
                    route.pop("plugins", None)
            if fault == "mismatch":
                targets.append({**target, "id": 99})
            return httpx.Response(200, json=route)
        assert request.method == "GET"
        reads.append(path)
        if path == "/v2/model-routes/7":
            if bodies and fault == "observe":
                return httpx.Response(503, text="private")
            if fault == "changed" and reads.count(path) == 2:
                route["description"] = "concurrent"
            return httpx.Response(200, json=route)
        if path == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": targets,
                    "pagination": {"totalPage": 1, "total": len(targets)},
                },
            )
        if path == "/v2/models/11":
            return httpx.Response(200, json={"id": 11, "owner_principal_id": 1})
        if path == "/v2/model-providers/12":
            return httpx.Response(
                200,
                json={
                    "id": 12,
                    "owner_principal_id": 1,
                    "models": [{"name": "remote"}],
                },
            )
        return httpx.Response(404)

    code, result = invoke(["routes", "update", "--id", "7", *flags, "--yes"], handler)
    assert len(bodies) == (0 if fault == "changed" else 1)
    if bodies:
        assert bodies[0]["name"] == ("renamed" if action == "rename" else "chat")
        if action == "metadata":
            assert "targets" not in bodies[0]
        elif action == "clear":
            assert bodies[0]["targets"] == []
        elif action == "rename":
            assert bodies[0]["targets"][0]["id"] == 9
        else:
            assert bodies[0]["targets"][0]["provider_id"] == 12
    assert (code != 0) if fault else (code == 0)
    if fault in {"observe", "mismatch"}:
        assert result["errors"][0]["details"]["request_outcome"] == "succeeded"
    if not fault:
        assert result["data"]["observation"]["status"] == "verified"
    assert "keep" not in json.dumps(result)


@pytest.mark.parametrize(
    "body",
    [
        None,
        {},
        [1],
        [{"model_id": True}],
        [{"model_id": 1, "weight": -1}],
        [{"provider_id": 1}],
        [{"model_id": 1, "provider_id": 2}],
        [{"model_id": 1, "status": "ready"}],
        [{"model_id": 1, "fallback_status_codes": ["503"]}],
    ],
)
def test_invalid_target_replacement_never_contacts_server(body):
    calls = []
    code, _ = invoke(
        ["routes", "update", "--id", "7", "--targets-json", json.dumps(body), "--yes"],
        lambda r: calls.append(r),
    )
    assert code != 0
    assert calls == []


@pytest.mark.parametrize(
    "fault", ["cross_route", "owner", "provider_model", "missing_resource"]
)
def test_replacement_rejects_invalid_relationships_without_put(fault):
    calls = []
    target = {"provider_id": 12, "overridden_model_name": "remote"}
    if fault == "cross_route":
        target["id"] = 99

    def handler(request):
        calls.append(request.method)
        path = request.url.path
        if path == "/v2/model-routes/7":
            return httpx.Response(
                200, json={"id": 7, "name": "chat", "owner_principal_id": 1}
            )
        if path == "/v2/model-route-targets":
            return httpx.Response(
                200, json={"items": [], "pagination": {"totalPage": 0, "total": 0}}
            )
        if "model-providers" in path:
            if fault == "missing_resource":
                return httpx.Response(404)
            return httpx.Response(
                200,
                json={
                    "id": 12,
                    "owner_principal_id": 2 if fault == "owner" else 1,
                    "models": [] if fault == "provider_model" else [{"name": "remote"}],
                },
            )
        return httpx.Response(404)

    code, _ = invoke(
        [
            "routes",
            "update",
            "--id",
            "7",
            "--targets-json",
            json.dumps([target]),
            "--yes",
        ],
        handler,
    )
    assert code != 0
    assert "PUT" not in calls


def test_invalid_boolean_never_silently_disables_generic_proxy():
    calls = []
    code, _ = invoke(
        ["routes", "update", "--id", "7", "--generic-proxy", "garbage", "--yes"],
        lambda r: calls.append(r),
    )
    assert code != 0
    assert calls == []
