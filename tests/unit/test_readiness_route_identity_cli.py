"""Route identity acceptance through the source or installed CLI entry."""

from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.core.exit_codes import ExitCode
from tests.unit.cli_runtime_support import http_cli

pytestmark = pytest.mark.slow

TARGET_METADATA = {
    "name": "target",
    "created_at": "2026-09-20T00:00:00Z",
    "updated_at": "2026-09-20T00:00:00Z",
}


@pytest.mark.parametrize("selector", [["--id", "61"], ["--route", "team-a/expected"]])
@pytest.mark.parametrize("ready", [False, True])
@pytest.mark.parametrize("same_name", [False, True])
def test_models_wait_cli_keeps_route_identity(tmp_path, selector, ready, same_name):
    model = {"id": 61, "name": "expected", "replicas": 1, "ready_replicas": 1}
    other_name = "expected" if same_name else "unrelated"
    routes = [
        {"id": 93, "name": "expected", "effective_name": "team-a/expected"},
        {"id": 94, "name": other_name, "effective_name": f"team-b/{other_name}"},
    ]
    expected = {
        **TARGET_METADATA,
        "id": 154,
        "route_id": 93,
        "route_name": "expected",
        "model_id": 61,
        "state": "active" if ready else "unavailable",
    }
    targets = [
        {
            **expected,
            "id": 155,
            "route_id": 94,
            "route_name": other_name,
            "state": "active",
        },
        expected,
    ]
    if selector[0] == "--id":
        targets.append({**expected, "id": 192, "model_id": 99, "state": "active"})

    def handler(request):
        assert request.method == "GET"
        path = request.url.path
        if path == "/v2/models/61":
            return httpx.Response(200, json=model)
        if path == "/v2/model-routes":
            items = routes
        elif path == "/v2/model-route-targets":
            items = targets
        elif path == "/v2/model-instances":
            items = []
        else:
            return httpx.Response(404, json={"detail": "Not Found"})
        return httpx.Response(
            200,
            json={
                "items": items,
                "pagination": {
                    "page": 1,
                    "perPage": 100,
                    "totalPage": 1,
                    "total": len(items),
                },
            },
        )

    ambiguous = same_name and selector[0] == "--id"
    with http_cli(tmp_path, SimpleNamespace(handler=handler)) as (service, cli, _):
        result = cli(
            "models",
            "wait",
            *selector,
            "--wait-timeout",
            "0",
            expected=ExitCode.OK
            if ready and not ambiguous
            else ExitCode.USER_ACTION_REQUIRED,
        )
    if ambiguous:
        assert result["errors"][0]["code"] == "user_action_required"
        assert (
            result["errors"][0]["details"]["reason"]
            == "route_target_identity_ambiguous"
        )
    elif ready:
        assert result["data"]["route"]["route_id"] == 93
        assert result["data"]["route"]["target_count"] == 1
    else:
        assert result["errors"][0]["code"] == "wait_timeout"
        assert result["errors"][0]["details"]["wait"]["route_ready"] is False
    assert service.wire_calls and all(r.method == "GET" for r in service.wire_calls)


def test_models_wait_cli_discovers_owned_alias_without_other_model_name_pollution(
    tmp_path,
):
    def handler(request):
        assert request.method == "GET"
        if request.url.path == "/v2/models/61":
            return httpx.Response(
                200,
                json={
                    "id": 61,
                    "name": "expected",
                    "replicas": 1,
                    "ready_replicas": 1,
                },
            )
        items = (
            [
                {
                    **TARGET_METADATA,
                    "id": 155,
                    "route_id": 94,
                    "route_name": "unrelated",
                    "model_id": 61,
                    "state": "active",
                },
                {
                    **TARGET_METADATA,
                    "id": 192,
                    "route_id": 93,
                    "route_name": "expected",
                    "model_id": 99,
                    "state": "active",
                },
            ]
            if request.url.path == "/v2/model-route-targets"
            else []
        )
        return httpx.Response(
            200,
            json={
                "items": items,
                "pagination": {
                    "page": 1,
                    "perPage": 100,
                    "totalPage": 1,
                    "total": len(items),
                },
            },
        )

    with http_cli(tmp_path, SimpleNamespace(handler=handler)) as (service, cli, _):
        result = cli(
            "models",
            "wait",
            "--id",
            "61",
            "--wait-timeout",
            "0",
        )
    assert result["data"]["route"]["route_id"] == 94
    assert result["data"]["route"]["target_count"] == 1
    assert result["data"]["route"]["targets"][0]["model_id"] == 61
    assert service.wire_calls and all(r.method == "GET" for r in service.wire_calls)


@pytest.mark.parametrize(
    "command", ["access create", "models smoke", "models benchmark"]
)
@pytest.mark.parametrize("mismatch", ["route", "owner"])
def test_effective_name_identity_conflict_stops_cli_side_effects(
    tmp_path, command, mismatch
):
    def handler(request):
        path = request.url.path
        if path == "/v2/model-routes":
            items = [
                {
                    "id": 3,
                    "name": "qwen",
                    "owner_principal_id": 7,
                    "ready_targets": 1,
                    "targets": 1,
                }
            ]
            return httpx.Response(
                200, json={"items": items, "pagination": {"totalPage": 1, "total": 1}}
            )
        if path == "/v2/my-models/3":
            return httpx.Response(
                404 if mismatch == "owner" else 200,
                json={"id": 4, "name": "team/qwen", "owner_principal_id": 7},
            )
        if path == "/v2/organizations/7":
            return httpx.Response(
                200, json={"id": 999 if mismatch == "owner" else 7, "name": "team"}
            )
        if path == "/openapi.json":
            return httpx.Response(200, json={"openapi": "3.0.0", "paths": {}})
        return httpx.Response(500, json={"detail": "Unexpected request"})

    args = [*command.split(), "--route", "qwen"]
    if command == "access create":
        args.append("--yes")
    elif command == "models benchmark":
        prompts = tmp_path / "prompts.txt"
        prompts.write_text("OK\n")
        args.extend(["--prompts-file", str(prompts), "--warmup", "0"])
    with http_cli(tmp_path, SimpleNamespace(handler=handler)) as (service, cli, _):
        result = cli(*args, expected=ExitCode.ARGUMENT_ERROR)
    error = result["errors"][0]
    assert error["code"] == "validation_error"
    assert error["details"]["reason"] == (
        "consumption_identity_mismatch"
        if mismatch == "route"
        else "owner_principal_identity_mismatch"
    )
    assert service.wire_calls and all(r.method == "GET" for r in service.wire_calls)
    assert not any(r.url.path == "/v2/users/7" for r in service.wire_calls)
    if mismatch == "route":
        assert not any(r.url.path == "/v2/organizations/7" for r in service.wire_calls)


def test_access_show_reads_provider_target_without_sdk_schema_failure(tmp_path):
    def handler(request):
        path = request.url.path
        if path == "/v2/model-routes":
            items = [{"id": 3, "name": "qwen", "owner_principal_id": 7}]
        elif path == "/v2/model-route-targets":
            items = [
                {
                    **TARGET_METADATA,
                    "id": 154,
                    "route_id": 3,
                    "provider_id": 101,
                    "overridden_model_name": "qwen",
                    "state": "active",
                }
            ]
        elif path == "/v2/my-models/3":
            return httpx.Response(
                200, json={"id": 3, "name": "team/qwen", "owner_principal_id": 7}
            )
        elif path == "/v2/model-routes/3/access":
            return httpx.Response(200, json={"items": []})
        else:
            return httpx.Response(404, json={"detail": "Not Found"})
        return httpx.Response(
            200,
            json={"items": items, "pagination": {"totalPage": 1, "total": len(items)}},
        )

    with http_cli(tmp_path, SimpleNamespace(handler=handler)) as (service, cli, _):
        result = cli("access", "show", "--route", "qwen")
    assert result["data"]["route"]["id"] == 3
    assert result["data"]["access"]["model"] == "team/qwen"
    assert result["data"]["route"]["bound_models"] == []
    assert service.wire_calls and all(r.method == "GET" for r in service.wire_calls)
