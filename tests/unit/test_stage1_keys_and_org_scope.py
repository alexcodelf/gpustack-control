"""Unit tests for api-keys update --clear and normalized positive-int org scope checks."""

from __future__ import annotations

import json
import os
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter
from gpustack_ctl.clients.gpustack_client import build_client
from gpustack_ctl.core.config import Settings, load_settings, validate_settings
from gpustack_ctl.core.errors import APIError, PlanInvalidError, ValidationError
from gpustack_ctl.core.exit_codes import ExitCode
from gpustack_ctl.deploy.deployment_identity import require_requested_model_scope
from gpustack_ctl.models.model_management import ModelSelector, delete_model, stop_model
from gpustack_ctl.resources.api_key_management import update_key
from gpustack_ctl.resources.route_identity import require_route_write_scope
from gpustack_ctl.resources.route_management import (
    create_route,
    delete_route,
    update_route,
)


def _client(
    handler,
    *,
    organization_id: str | None = None,
    base_url: str = "http://test-server",
) -> tuple[httpx.Client, SimpleNamespace]:
    headers = {"Authorization": "Bearer mgmt-secret"}
    if organization_id is not None:
        headers["X-Organization-Id"] = organization_id
    http = httpx.Client(
        base_url=base_url,
        headers=headers,
        transport=httpx.MockTransport(handler),
    )
    client = SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
    return http, client


def _invoke_cli(
    argv: list[str],
    handler,
    *,
    organization_id: str | None = None,
) -> tuple[int, dict]:
    http, client = _client(handler, organization_id=organization_id)
    stdout, stderr = StringIO(), StringIO()
    settings = Settings(
        "http://test-server",
        "test-key",
        gpustack_organization_id=organization_id,
    )
    try:
        with (
            patch("gpustack_ctl.core.context.load_settings", return_value=settings),
            patch("gpustack_ctl.core.context.build_client", return_value=client),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main([*argv, "--output", "json"])
    finally:
        http.close()
    return code, json.loads(stdout.getvalue())


class _KeyStore:
    def __init__(
        self,
        *,
        owner_principal_id: int | str | None = 12,
        readback_overrides: dict | None = None,
        ignore_put: bool = False,
        omit_cleared_keys: bool = False,
    ) -> None:
        self.owner_principal_id = owner_principal_id
        self.readback_overrides = readback_overrides or {}
        self.ignore_put = ignore_put
        self.omit_cleared_keys = omit_cleared_keys
        self.put_bodies: list[dict] = []
        self.requests: list[tuple[str, str]] = []
        self.record: dict = {
            "id": 501,
            "name": "team-key",
            "description": "old description",
            "scope": ["inference"],
            "allowed_model_names": ["team/demo"],
            "owner_principal_id": owner_principal_id,
        }

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path == "/v2/api-keys":
            item = dict(self.record)
            if self.put_bodies:
                item.update(self.readback_overrides)
                if self.omit_cleared_keys:
                    for key in ("description", "allowed_model_names"):
                        if item.get(key) is None:
                            item.pop(key, None)
            return httpx.Response(
                200,
                json={
                    "items": [item],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
                request=request,
            )
        if request.method == "PUT" and request.url.path == "/v2/api-keys/501":
            body = json.loads(request.content)
            self.put_bodies.append(body)
            if not self.ignore_put:
                self.record.update(body)
            return httpx.Response(200, json=dict(self.record), request=request)
        return httpx.Response(404, request=request)


def test_api_keys_update_clear_single_and_repeatable_fields() -> None:
    store = _KeyStore()
    code, result = _invoke_cli(
        ["api-keys", "update", "501", "--clear", "description", "--yes"],
        store.handler,
    )
    assert code == 0, result
    assert store.put_bodies == [{"description": None}]
    assert result["data"]["resource"]["description"] is None
    assert result["data"]["resource"]["allowed_model_names"] == ["team/demo"]

    store = _KeyStore()
    code, result = _invoke_cli(
        [
            "api-keys",
            "update",
            "--id",
            "501",
            "--clear",
            "allowed_model_names",
            "--yes",
        ],
        store.handler,
    )
    assert code == 0, result
    assert store.put_bodies == [{"allowed_model_names": None}]
    assert result["data"]["resource"]["allowed_model_names"] is None
    assert result["data"]["resource"]["description"] == "old description"

    store = _KeyStore()
    code, result = _invoke_cli(
        [
            "api-keys",
            "update",
            "501",
            "--clear",
            "description",
            "--clear",
            "allowed_model_names",
            "--clear",
            "description",
            "--yes",
        ],
        store.handler,
    )
    assert code == 0, result
    assert store.put_bodies == [{"description": None, "allowed_model_names": None}]
    assert result["data"]["resource"]["description"] is None
    assert result["data"]["resource"]["allowed_model_names"] is None


def test_api_keys_update_combines_set_and_clear_on_different_fields() -> None:
    store = _KeyStore()
    code, result = _invoke_cli(
        [
            "api-keys",
            "update",
            "501",
            "--description",
            "new description",
            "--clear",
            "allowed_model_names",
            "--yes",
        ],
        store.handler,
    )
    assert code == 0, result
    assert store.put_bodies == [
        {"description": "new description", "allowed_model_names": None}
    ]
    assert result["data"]["resource"]["description"] == "new description"
    assert result["data"]["resource"]["allowed_model_names"] is None

    store2 = _KeyStore()
    code, result = _invoke_cli(
        [
            "api-keys",
            "update",
            "501",
            "--clear",
            "description",
            "--scope",
            "management",
            "--allowed-model-name",
            "team/other",
            "--yes",
        ],
        store2.handler,
    )
    assert code == 0, result
    assert store2.put_bodies == [
        {
            "description": None,
            "scope": ["management"],
            "allowed_model_names": ["team/other"],
        }
    ]


@pytest.mark.parametrize(
    ("argv", "expected_fields"),
    [
        (
            [
                "api-keys",
                "update",
                "501",
                "--description",
                "new",
                "--clear",
                "description",
                "--yes",
            ],
            ["description"],
        ),
        (
            [
                "api-keys",
                "update",
                "501",
                "--description",
                "",
                "--clear",
                "description",
                "--yes",
            ],
            ["description"],
        ),
        (
            [
                "api-keys",
                "update",
                "501",
                "--allowed-model-name",
                "demo",
                "--clear",
                "allowed_model_names",
                "--yes",
            ],
            ["allowed_model_names"],
        ),
        (
            [
                "api-keys",
                "update",
                "501",
                "--description",
                "new",
                "--clear",
                "description",
                "--allowed-model-name",
                "demo",
                "--clear",
                "allowed_model_names",
                "--yes",
            ],
            ["description", "allowed_model_names"],
        ),
    ],
)
def test_api_keys_update_clear_conflict_sends_zero_http_requests(
    argv: list[str], expected_fields: list[str]
) -> None:
    store = _KeyStore()
    code, result = _invoke_cli(argv, store.handler)
    assert code == int(ExitCode.ARGUMENT_ERROR), result
    error = result["errors"][0]
    assert error["code"] == "validation_error"
    assert error["details"]["reason"] == "conflicting_clear_fields"
    assert error["details"]["fields"] == expected_fields
    assert error["details"]["request_outcome"] == "not_sent"
    assert store.requests == []


def test_api_keys_update_clear_rejects_invalid_choice_without_network() -> None:
    store = _KeyStore()
    code, result = _invoke_cli(
        ["api-keys", "update", "501", "--clear", "scope", "--yes"],
        store.handler,
    )
    assert code == int(ExitCode.ARGUMENT_ERROR), result
    assert result["errors"][0]["code"] == "argument_error"
    assert store.requests == []


@pytest.mark.parametrize(
    ("clear_field", "server_value", "omit_cleared_keys"),
    [
        ("description", None, False),
        ("description", "", False),
        ("description", None, True),
        ("allowed_model_names", None, False),
        ("allowed_model_names", [], False),
        ("allowed_model_names", None, True),
    ],
)
def test_api_keys_update_clear_readback_accepts_null_empty_or_omitted(
    clear_field: str, server_value: object, omit_cleared_keys: bool
) -> None:
    store = _KeyStore(
        readback_overrides={clear_field: server_value},
        omit_cleared_keys=omit_cleared_keys,
    )
    code, result = _invoke_cli(
        ["api-keys", "update", "501", "--clear", clear_field, "--yes"],
        store.handler,
    )
    assert code == 0, result
    assert store.put_bodies == [{clear_field: None}]
    expected = None if omit_cleared_keys else server_value
    assert result["data"]["resource"].get(clear_field) == expected


def test_api_keys_update_clear_fails_verification_when_server_retains_value() -> None:
    store = _KeyStore(ignore_put=True)
    code, result = _invoke_cli(
        ["api-keys", "update", "501", "--clear", "description", "--yes"],
        store.handler,
    )
    assert code == int(ExitCode.API_ERROR), result
    assert result["errors"][0]["code"] == "write_observation_failed"
    assert result["data"]["request_outcome"] == "succeeded"
    assert sum(method == "PUT" for method, _ in store.requests) == 1


def test_zero_padded_org_env_preserves_header_and_matches_route_scope(
    tmp_path,
) -> None:
    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "mgmt-secret",
        "GPUSTACK_ORGANIZATION_ID": "0012",
    }
    settings = load_settings(env=env)
    validate_settings(settings)
    client = build_client(settings)
    try:
        http_client = client.http_client.get_httpx_client()
        assert http_client.headers.get("X-Organization-Id") == "0012"
        adapter = GPUStackAdapter(client)
        assert adapter.requested_organization_id() == "0012"
        require_route_write_scope(
            adapter, {"id": 7, "owner_principal_id": 12}, route_id=7
        )
    finally:
        client.close()


def test_require_route_write_scope_normalizes_requested_and_keeps_fail_closed_owner() -> (
    None
):
    http, client = _client(lambda _r: httpx.Response(200), organization_id="0012")
    try:
        adapter = GPUStackAdapter(client)
        require_route_write_scope(
            adapter, {"id": 7, "owner_principal_id": 12}, route_id=7
        )

        with pytest.raises(ValidationError) as mismatch:
            require_route_write_scope(
                adapter, {"id": 7, "owner_principal_id": 13}, route_id=7
            )
        assert mismatch.value.details["reason"] == "organization_mismatch"
        assert mismatch.value.details["request_outcome"] == "not_sent"

        for bad_owner in ("12", True, None, 0, -1):
            with pytest.raises(ValidationError) as unverified:
                require_route_write_scope(
                    adapter, {"id": 7, "owner_principal_id": bad_owner}, route_id=7
                )
            assert unverified.value.details["reason"] == "organization_scope_unverified"
            assert unverified.value.details["request_outcome"] == "not_sent"
    finally:
        http.close()


@pytest.mark.parametrize("action", ["create", "update", "delete"])
def test_routes_mutations_accept_zero_padded_org_matching_owner(action: str) -> None:
    route = {
        "id": 7,
        "name": "chat",
        "description": "old",
        "owner_principal_id": 12,
    }
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/v2/model-routes":
            return httpx.Response(200, json={**route, "id": 19}, request=request)
        if request.method == "GET" and request.url.path == "/v2/model-routes/19":
            return httpx.Response(200, json={**route, "id": 19}, request=request)
        if request.method == "GET" and request.url.path == "/v2/model-routes/7":
            if any(m == "DELETE" for m, _ in calls):
                return httpx.Response(404, request=request)
            return httpx.Response(200, json=dict(route), request=request)
        if request.method == "PUT" and request.url.path == "/v2/model-routes/7":
            body = json.loads(request.content)
            route["description"] = body["description"]
            return httpx.Response(200, json=dict(route), request=request)
        if request.method == "DELETE" and request.url.path == "/v2/model-routes/7":
            return httpx.Response(204, request=request)
        if request.method == "GET" and request.url.path == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={"items": [], "pagination": {"totalPage": 1, "total": 0}},
                request=request,
            )
        return httpx.Response(404, request=request)

    http, client = _client(handler, organization_id="0012")
    try:
        if action == "create":
            result = create_route(client, name="chat", yes=True)
            assert result["id"] == 19
            assert result["observation"]["status"] == "verified"
        elif action == "update":
            result = update_route(client, route_id=7, description="new", yes=True)
            assert result["observation"]["status"] == "verified"
            assert result["resource"]["description"] == "new"
        else:
            result = delete_route(client, route_id=7, yes=True)
            assert result["deleted"] is True
        assert any(method != "GET" for method, _ in calls)
    finally:
        http.close()


@pytest.mark.parametrize("action", ["create", "update", "delete"])
def test_routes_mutations_reject_mismatched_zero_padded_org(action: str) -> None:
    route = {
        "id": 7,
        "name": "chat",
        "description": "old",
        "owner_principal_id": 12,
    }
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/v2/model-routes":
            return httpx.Response(200, json={**route, "id": 19}, request=request)
        if request.method == "GET" and request.url.path == "/v2/model-routes/19":
            return httpx.Response(200, json={**route, "id": 19}, request=request)
        if request.method == "GET" and request.url.path == "/v2/model-routes/7":
            return httpx.Response(200, json=dict(route), request=request)
        return httpx.Response(404, request=request)

    http, client = _client(handler, organization_id="0013")
    try:
        if action == "create":
            with pytest.raises(APIError) as caught:
                create_route(client, name="chat", yes=True)
            assert caught.value.code == "write_observation_failed"
            assert caught.value.data["request_outcome"] == "succeeded"
        elif action == "update":
            with pytest.raises(ValidationError) as caught_val:
                update_route(client, route_id=7, description="new", yes=True)
            assert caught_val.value.details["reason"] == "organization_mismatch"
            assert caught_val.value.details["request_outcome"] == "not_sent"
            assert all(method == "GET" for method, _ in calls)
        else:
            with pytest.raises(ValidationError) as caught_val:
                delete_route(client, route_id=7, yes=True)
            assert caught_val.value.details["reason"] == "organization_mismatch"
            assert caught_val.value.details["request_outcome"] == "not_sent"
            assert all(method == "GET" for method, _ in calls)
    finally:
        http.close()


def test_api_keys_update_matches_zero_padded_org_and_rejects_mismatch() -> None:
    store = _KeyStore(owner_principal_id=12)
    http, client = _client(store.handler, organization_id="0012")
    try:
        updated = update_key(client, 501, {"description": "scoped"}, True)
        assert updated["description"] == "scoped"
        assert store.put_bodies == [{"description": "scoped"}]
    finally:
        http.close()

    mismatch_store = _KeyStore(owner_principal_id=12)
    http, client = _client(mismatch_store.handler, organization_id="0013")
    try:
        with pytest.raises(ValidationError) as caught:
            update_key(client, 501, {"description": "scoped"}, True)
        assert caught.value.details["reason"] == "organization_mismatch"
        assert caught.value.details["request_outcome"] == "not_sent"
        assert mismatch_store.put_bodies == []
    finally:
        http.close()


def test_api_keys_update_readback_rejects_drifted_or_string_owner_under_zero_padded_org() -> (
    None
):
    for bad_readback_owner in (13, "12", None):
        store = _KeyStore(
            owner_principal_id=12,
            readback_overrides={"owner_principal_id": bad_readback_owner},
        )
        http, client = _client(store.handler, organization_id="0012")
        try:
            with pytest.raises(APIError) as caught:
                update_key(client, 501, {"description": "scoped"}, True)
            assert caught.value.code == "write_observation_failed"
            assert caught.value.data["request_outcome"] == "succeeded"
        finally:
            http.close()


def test_require_requested_model_scope_normalizes_positive_ints_and_keeps_fallback() -> (
    None
):
    require_requested_model_scope({"id": 10, "owner_principal_id": 12}, "0012")
    require_requested_model_scope({"id": 10, "organization_id": 12}, "0012")
    require_requested_model_scope({"id": 10, "organization_id": "12"}, "0012")
    require_requested_model_scope({"id": 10, "organization_id": "team-a"}, "team-a")

    with pytest.raises(PlanInvalidError) as mismatch:
        require_requested_model_scope({"id": 10, "owner_principal_id": 12}, "0013")
    assert mismatch.value.details["reason"] == "organization_mismatch"
    assert mismatch.value.details["observed_model_scope"] == 12
    assert mismatch.value.details["requested_organization_id"] == "0013"

    with pytest.raises(PlanInvalidError) as non_numeric_mismatch:
        require_requested_model_scope({"id": 10, "organization_id": "team-a"}, "team-b")
    assert non_numeric_mismatch.value.details["reason"] == "organization_mismatch"

    with pytest.raises(PlanInvalidError) as unverified:
        require_requested_model_scope({"id": 10}, "0012")
    assert unverified.value.details["reason"] == "organization_scope_unverified"


def test_model_write_preflight_honors_zero_padded_org_via_cli_and_management(
    tmp_path,
) -> None:
    model = {
        "id": 10,
        "name": "qwen-main",
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-8B",
        "distributed_inference_across_workers": False,
        "replicas": 1,
        "ready_replicas": 1,
        "cluster_id": 1,
        "owner_principal_id": 12,
    }
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path == "/v2/models/10":
            return httpx.Response(200, json=dict(model), request=request)
        if request.method == "PUT" and request.url.path == "/v2/models/10":
            body = json.loads(request.content)
            model.update(body)
            return httpx.Response(200, json=dict(model), request=request)
        if request.method == "GET" and request.url.path == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={"items": [], "pagination": {"totalPage": 1, "total": 0}},
                request=request,
            )
        if request.method == "DELETE" and request.url.path == "/v2/models/10":
            return httpx.Response(204, request=request)
        return httpx.Response(404, request=request)

    http, client = _client(handler, organization_id="0012")
    try:
        result, _ = stop_model(client, selector=ModelSelector(model_id=10))
        assert result["model_after"]["replicas"] == 0
        assert any(method == "PUT" for method, _ in calls)
    finally:
        http.close()

    calls.clear()
    http, client = _client(handler, organization_id="0013")
    try:
        with pytest.raises(PlanInvalidError) as caught:
            delete_model(client, selector=ModelSelector(model_id=10))
        assert caught.value.details["reason"] == "organization_mismatch"
        assert all(method == "GET" for method, _ in calls)
    finally:
        http.close()

    # Also test GPUSTACK_ORGANIZATION_ID="0012" through CLI main() env loading.
    calls.clear()
    stdout, stderr = StringIO(), StringIO()
    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "http://test-server",
        "GPUSTACK_API_KEY": "mgmt-secret",
        "GPUSTACK_ORGANIZATION_ID": "0012",
    }
    mock_http, mock_client = _client(handler, organization_id="0012")
    try:
        with (
            patch.dict(os.environ, env, clear=True),
            patch("gpustack_ctl.core.context.build_client", return_value=mock_client),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(["models", "stop", "--id", "10", "--yes", "--output", "json"])
        assert code == 0, stderr.getvalue()
        payload = json.loads(stdout.getvalue())
        assert payload["ok"] is True
        assert any(method == "PUT" for method, _ in calls)
    finally:
        mock_http.close()
