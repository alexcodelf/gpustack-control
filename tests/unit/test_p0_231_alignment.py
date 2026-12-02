"""Regression tests for GPUStack v2.3.1 P0 CLI alignment fixes."""

from __future__ import annotations

import json
import os
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.clients.gpustack_adapter import _HTTP_COLLECTIONS, adapt_client
from gpustack_ctl.core.api_surface import public_api_surface
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.exit_codes import ExitCode
from gpustack_ctl.core.issues import pinned_key_organization_mismatch_warning
from gpustack_ctl.core.read_deadline import ReadDeadlineExpired
from gpustack_ctl.inference.benchmark import run_benchmark
from gpustack_ctl.inference.inference_smoke import run_inference_smoke
from gpustack_ctl.models.model_evaluation import evaluate_model
from gpustack_ctl.resources.access_management import (
    AccessShowOptions,
    create_route_access,
    show_route_access,
)
from gpustack_ctl.resources.route_identity import (
    ensure_chat_completions_route_category,
    resolve_route_identity,
)
from tests.unit.control_http_support import invoke


def _http_client(
    handler,
    *,
    organization_id: str | None = None,
    base_url: str = "http://test-server",
):
    headers = {"Authorization": "Bearer mgmt-secret"}
    if organization_id is not None:
        headers["X-Organization-Id"] = organization_id
    http = httpx.Client(
        base_url=base_url,
        headers=headers,
        transport=httpx.MockTransport(handler),
    )
    return SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        inference_client_factory=lambda: httpx.AsyncClient(
            base_url=base_url,
            transport=httpx.MockTransport(handler),
            trust_env=False,
        ),
        close=http.close,
    )


def test_p0_1_metadata_http_collections_and_api_surface() -> None:
    assert "model_providers" in _HTTP_COLLECTIONS
    entries = {entry["command"]: entry for entry in public_api_surface()["entries"]}
    assert "models resolve/inspect" in entries
    assert "models" not in entries["models resolve/inspect"]["resources"]
    assert "model_sets" in entries["deploy plan"]["resources"]
    assert "inference_backends" in entries["deploy plan"]["resources"]
    assert "inference_backends" in entries["deploy apply"]["resources"]
    assert "model_providers" in entries["routes create/update/delete"]["resources"]
    assert "model_providers" in entries["access create/show"]["resources"]
    assert "models" in entries["access create/show"]["resources"]
    assert {"openapi", "clusters", "users", "organizations", "api_keys"} <= set(
        entries["config check"]["resources"]
    )

    def provider_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET" and request.url.path == "/v2/model-providers/9"
        return httpx.Response(
            200,
            json={"id": 9, "name": "ext-openai", "type": "openai"},
            request=request,
        )

    adapter = adapt_client(_http_client(provider_handler))
    provider = adapter.get_item_json(
        "model_providers", 9, resource_name="model provider"
    )
    assert provider["name"] == "ext-openai"

    def eval_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and request.url.path == "/v2/model-evaluations"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "compatible": True,
                        "compatibility_messages": [],
                        "scheduling_messages": [],
                        "default_spec": None,
                        "resource_claim": {"ram": 1024, "vram": 2048},
                        "resource_claim_by_cluster_id": {
                            "1": {"ram": 1024, "vram": 2048}
                        },
                        "error": False,
                        "error_message": None,
                    }
                ]
            },
            request=request,
        )

    report = evaluate_model(
        _http_client(eval_handler),
        request={
            "cluster_id": 1,
            "model_specs": [
                {"source": "local_path", "local_path": "/models/demo", "replicas": 1}
            ],
        },
        server_url="http://test-server",
    )
    assert report["schema_baseline"] == "GPUStack v2.3.1"


def test_p0_2_models_and_routes_list_categories_filter_and_validation() -> None:
    seen_params: list[tuple[str, list[str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/models":
            seen_params.append(("models", request.url.params.get_list("categories")))
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 1,
                            "name": "router-decision",
                            "categories": ["decision"],
                            "replicas": 1,
                            "ready_replicas": 1,
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
                request=request,
            )
        if request.url.path == "/v2/model-routes":
            seen_params.append(("routes", request.url.params.get_list("categories")))
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 3,
                            "name": "emb-route",
                            "categories": ["embedding"],
                            "targets": 1,
                            "ready_targets": 1,
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
                request=request,
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    code, result = invoke(
        ["models", "list", "--categories", "decision", "--categories", "llm"], handler
    )
    assert code == 0, result
    assert result["data"]["filters"]["categories"] == ["decision", "llm"]
    assert ("models", ["decision", "llm"]) in seen_params

    code, result = invoke(["routes", "list", "--categories", "embedding"], handler)
    assert code == 0, result
    assert ("routes", ["embedding"]) in seen_params

    # Invalid categories are rejected before contacting the Server.
    called = False

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(500)

    for cmd in (
        ["models", "list", "--categories", "not_a_category"],
        ["routes", "list", "--categories", "not_a_category"],
    ):
        code, result = invoke(cmd, fail_if_called)
        assert code == int(ExitCode.ARGUMENT_ERROR), result
        assert result["ok"] is False
        assert result["errors"][0]["code"] == "validation_error"
    assert called is False


@pytest.mark.parametrize(
    "smoke_category, benchmark_category",
    [
        ("image", "decision"),
        ("speech_to_text", "embedding"),
        ("text_to_speech", "reranker"),
    ],
)
def test_p0_2_smoke_and_benchmark_block_non_llm_categories_before_inference(
    smoke_category: str,
    benchmark_category: str,
) -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/v2/model-routes":
            requested_name = request.url.params.get("name")
            if requested_name == "unsupported-smoke-route":
                item = {
                    "id": 12,
                    "name": "unsupported-smoke-route",
                    "effective_name": "unsupported-smoke-route",
                    "categories": [smoke_category],
                    "ready_targets": 1,
                    "targets": 1,
                }
            else:
                item = {
                    "id": 11,
                    "name": "non-llm-route",
                    "effective_name": "non-llm-route",
                    "categories": [benchmark_category],
                    "ready_targets": 1,
                    "targets": 1,
                }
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
        raise AssertionError(f"Unexpected call: {request.method} {request.url.path}")

    client = _http_client(handler)
    try:
        with pytest.raises(Exception) as smoke_exc:
            run_inference_smoke(
                client,
                management_base_url="http://test-server",
                route_name="unsupported-smoke-route",
                api_key="restricted-inference-key",
            )
        assert smoke_exc.value.details["reason"] == "unsupported_route_category"
        assert smoke_exc.value.details["request_count"] == 0
        assert smoke_exc.value.details["categories"] == [smoke_category]

        with pytest.raises(Exception) as bench_exc:
            run_benchmark(
                client,
                management_base_url="http://test-server",
                route_name="non-llm-route",
                api_key="restricted-inference-key",
                prompts=["hello"],
            )
        assert bench_exc.value.details["reason"] == "unsupported_route_category"
        assert bench_exc.value.details["request_count"] == 0
        assert bench_exc.value.details["categories"] == [benchmark_category]
        assert all(path != "/v1/chat/completions" for _, path in calls)
    finally:
        client.close()


def test_p0_3_config_check_tenant_scope_and_capabilities_mismatch_warnings(
    tmp_path: Path,
) -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "default"}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if request.url.path == "/v2/users/me":
            return httpx.Response(
                200, json={"id": 5, "username": "alice", "is_admin": False}
            )
        if request.url.path == "/v2/users/me/organizations":
            return httpx.Response(
                200,
                json=[
                    {
                        "role": "OWNER",
                        "organization": {"id": 5, "name": "alice", "is_personal": True},
                    },
                    {
                        "role": "MEMBER",
                        "organization": {
                            "id": 12,
                            "name": "team-a",
                            "is_personal": False,
                        },
                    },
                ],
            )
        if request.url.path == "/v2/api-keys":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 99,
                            "name": "pinned-team-a",
                            "owner_principal_id": 12,
                            "scope": ["inference"],
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        return httpx.Response(
            200,
            json={"items": [], "pagination": {"totalPage": 1, "total": 0}},
        )

    client = _http_client(
        handler, organization_id="42", base_url="https://gpustack.example.com"
    )
    stdout, stderr = StringIO(), StringIO()
    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "mgmt-secret",
        "GPUSTACK_ORGANIZATION_ID": "42",
    }
    try:
        with (
            patch.dict(os.environ, env, clear=True),
            patch("gpustack_ctl.core.context.build_client", return_value=client),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(["config", "check", "--check-tenant", "--output", "json"])
        assert code == 0, stderr.getvalue()
        payload = json.loads(stdout.getvalue())
        assert payload["data"]["healthy"] is True
        checks = {item["name"]: item for item in payload["data"]["checks"]}
        assert checks["tenant_scope"]["status"] == "warning"
        assert checks["tenant_scope"]["principal"]["username"] == "alice"
        assert len(checks["tenant_scope"]["organizations"]) == 2
        codes = {w["code"] for w in payload["warnings"]}
        assert codes == {
            "organization_scope_not_in_memberships",
            "organization_header_ignored_by_pinned_key",
        }

        # capabilities detects pinned-key mismatch without extra tenant requests.
        cap_client = _http_client(
            handler, organization_id="42", base_url="https://gpustack.example.com"
        )
        cap_out, cap_err = StringIO(), StringIO()
        requests.clear()
        try:
            with (
                patch(
                    "gpustack_ctl.core.context.load_settings",
                    return_value=Settings(
                        "https://gpustack.example.com",
                        "mgmt-secret",
                        gpustack_organization_id="42",
                    ),
                ),
                patch(
                    "gpustack_ctl.core.context.build_client", return_value=cap_client
                ),
                patch("sys.stdin", StringIO()),
                patch("sys.stdout", cap_out),
                patch("sys.stderr", cap_err),
            ):
                cap_code = main(["capabilities", "--output", "json"])
        finally:
            cap_client.close()
        assert cap_code == 0, cap_err.getvalue()
        cap_payload = json.loads(cap_out.getvalue())
        assert cap_payload["data"]["collections"]["api_keys"]["status"] == "supported"
        assert cap_payload["data"]["scope"]["requested_organization_id"] == "42"
        assert [w["code"] for w in cap_payload["warnings"]] == [
            "organization_header_ignored_by_pinned_key"
        ]
        assert all(
            path not in {"/v2/users/me", "/v2/users/me/organizations"}
            for _, path in requests
        )
    finally:
        client.close()


def test_p0_3_config_check_tenant_graceful_fallback_on_403(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={"items": [], "pagination": {"totalPage": 1, "total": 0}},
            )
        if request.url.path in {"/v2/users/me", "/v2/users/me/organizations"}:
            return httpx.Response(403, json={"detail": "forbidden"})
        raise AssertionError(f"Unexpected path: {request.url.path}")

    client = _http_client(handler, base_url="https://gpustack.example.com")
    stdout, stderr = StringIO(), StringIO()
    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "mgmt-secret",
    }
    try:
        with (
            patch.dict(os.environ, env, clear=True),
            patch("gpustack_ctl.core.context.build_client", return_value=client),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(["config", "check", "--check-tenant", "--output", "json"])
        assert code == 0, stderr.getvalue()
        payload = json.loads(stdout.getvalue())
        assert payload["data"]["healthy"] is True
        checks = {item["name"]: item for item in payload["data"]["checks"]}
        assert checks["tenant_scope"]["status"] == "warning"
        assert checks["tenant_scope"]["principal"] is None
        assert checks["tenant_scope"]["organizations"] is None
    finally:
        client.close()


def test_p0_4_access_bound_providers_and_api_keys_list_filters() -> None:
    captured_key_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/model-routes":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 15,
                            "name": "ext-claude",
                            "effective_name": "ext-claude",
                            "access_policy": "authed",
                            "ready_targets": 1,
                            "targets": 1,
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
                request=request,
            )
        if path == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 31,
                            "route_id": 15,
                            "model_id": None,
                            "provider_id": 9,
                            "overridden_model_name": "claude-sonnet-4",
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
                request=request,
            )
        if path == "/v2/model-providers/9":
            return httpx.Response(
                200, json={"id": 9, "name": "anthropic-prod"}, request=request
            )
        if path == "/v2/model-routes/15/access":
            return httpx.Response(
                200,
                json={"access_policy": "authed", "principals": []},
                request=request,
            )
        if path == "/v2/api-keys" and request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "id": 77,
                    "name": "gpustack-route-ext-claude",
                    "scope": ["inference"],
                    "allowed_model_names": ["ext-claude"],
                    "value": "gsk-one-time-provider-key",
                },
                request=request,
            )
        if path == "/v2/api-keys" and request.method == "GET":
            captured_key_params.append(dict(request.url.params))
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 77,
                            "name": "demo-key",
                            "owner_principal_id": 12,
                            "scope": ["inference"],
                            "value": "must-not-leak",
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
                request=request,
            )
        raise AssertionError(f"Unexpected call: {request.method} {path}")

    client = _http_client(handler)
    try:
        shown, _ = show_route_access(
            client,
            management_base_url="http://test-server",
            options=AccessShowOptions(route_name="ext-claude"),
        )
        assert shown["route"]["bound_models"] == []
        assert shown["route"]["bound_providers"] == [
            {
                "provider_id": 9,
                "provider_name": "anthropic-prod",
                "overridden_model_name": "claude-sonnet-4",
            }
        ]

        created, _ = create_route_access(
            client,
            management_base_url="http://test-server",
            route_name="ext-claude",
        )
        assert created["route"]["bound_providers"] == [
            {
                "provider_id": 9,
                "provider_name": "anthropic-prod",
                "overridden_model_name": "claude-sonnet-4",
            }
        ]
    finally:
        client.close()

    code, result = invoke(
        ["api-keys", "list", "--user-id", "*", "--search", "demo"], handler
    )
    assert code == 0, result
    assert captured_key_params[0]["user_id"] == "*"
    assert captured_key_params[0]["search"] == "demo"
    assert "must-not-leak" not in json.dumps(result)

    code, result = invoke(["api-keys", "list", "--user-id", "bad"], handler)
    assert code == int(ExitCode.ARGUMENT_ERROR), result
    assert result["errors"][0]["code"] == "validation_error"


def test_p0_tenant_scope_partial_failures_skipped_and_deadline_propagation(
    tmp_path: Path,
) -> None:
    def make_client(
        *,
        orgs_status: int = 200,
        keys_status: int = 200,
        clusters_status: int = 200,
        raise_deadline_on_me: bool = False,
    ):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/openapi.json":
                return httpx.Response(
                    200, json={"info": {"version": "2.3.1"}, "paths": {}}
                )
            if path == "/v2/clusters":
                return httpx.Response(
                    clusters_status,
                    json=(
                        {
                            "items": [{"id": 1, "name": "default"}],
                            "pagination": {"totalPage": 1, "total": 1},
                        }
                        if clusters_status == 200
                        else {"detail": "denied"}
                    ),
                )
            if path == "/v2/users/me":
                if raise_deadline_on_me:
                    raise ReadDeadlineExpired("read deadline expired")
                return httpx.Response(
                    200, json={"id": 5, "username": "alice", "is_admin": False}
                )
            if path == "/v2/users/me/organizations":
                if orgs_status != 200:
                    return httpx.Response(orgs_status, json={"detail": "forbidden"})
                return httpx.Response(
                    200,
                    json=[
                        {
                            "role": "OWNER",
                            "organization": {
                                "id": 5,
                                "name": "alice",
                                "is_personal": True,
                            },
                        },
                        {
                            "role": "MEMBER",
                            "organization": {
                                "id": 12,
                                "name": "team-a",
                                "is_personal": False,
                            },
                        },
                    ],
                )
            if path == "/v2/api-keys":
                if keys_status != 200:
                    return httpx.Response(keys_status, json={"detail": "forbidden"})
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 99,
                                "name": "team-key",
                                "owner_principal_id": 12,
                                "scope": ["inference"],
                            }
                        ],
                        "pagination": {"totalPage": 1, "total": 1},
                    },
                )
            raise AssertionError(f"Unexpected path: {path}")

        return _http_client(
            handler, organization_id="12", base_url="https://gpustack.example.com"
        )

    base_env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "mgmt-secret",
        "GPUSTACK_ORGANIZATION_ID": "12",
    }

    # Partial failure: /v2/users/me 200 + /v2/users/me/organizations 403 -> warning, never "ok".
    for client_kwargs, expected_failed in (
        ({"orgs_status": 403, "keys_status": 200}, ["/v2/users/me/organizations"]),
        ({"orgs_status": 200, "keys_status": 403}, ["/v2/api-keys"]),
    ):
        client = make_client(**client_kwargs)
        stdout, stderr = StringIO(), StringIO()
        try:
            with (
                patch.dict(os.environ, base_env, clear=True),
                patch("gpustack_ctl.core.context.build_client", return_value=client),
                patch("sys.stdin", StringIO()),
                patch("sys.stdout", stdout),
                patch("sys.stderr", stderr),
            ):
                code = main(["config", "check", "--check-tenant", "--output", "json"])
            assert code == 0, stderr.getvalue()
            payload = json.loads(stdout.getvalue())
            checks = {item["name"]: item for item in payload["data"]["checks"]}
            assert checks["tenant_scope"]["status"] == "warning"
            incomplete = [
                w
                for w in payload["warnings"]
                if w["code"] == "tenant_scope_probe_incomplete"
            ]
            assert (
                incomplete
                and incomplete[0]["details"]["failed_probes"] == expected_failed
            )
        finally:
            client.close()

    # Auth failure skips tenant_scope cleanly.
    auth_fail_client = make_client(clusters_status=401)
    stdout, stderr = StringIO(), StringIO()
    try:
        with (
            patch.dict(os.environ, base_env, clear=True),
            patch(
                "gpustack_ctl.core.context.build_client", return_value=auth_fail_client
            ),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(["config", "check", "--check-tenant", "--output", "json"])
        assert code == int(ExitCode.API_ERROR)
        payload = json.loads(stdout.getvalue())
        checks = {item["name"]: item for item in payload["data"]["checks"]}
        assert checks["tenant_scope"]["status"] == "skipped"
    finally:
        auth_fail_client.close()

    # ReadDeadlineExpired propagates out of _probe_tenant_scope without being swallowed.
    timeout_client = make_client(raise_deadline_on_me=True)
    stdout, stderr = StringIO(), StringIO()
    try:
        with (
            patch.dict(os.environ, base_env, clear=True),
            patch(
                "gpustack_ctl.core.context.build_client", return_value=timeout_client
            ),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(["config", "check", "--check-tenant", "--output", "json"])
        assert code == int(ExitCode.API_ERROR)
        payload = json.loads(stdout.getvalue())
        assert payload["errors"][0]["code"] == "read_timeout"
    finally:
        timeout_client.close()


def test_p0_org_id_normalization_header_casing_and_pretty_outputs(
    tmp_path: Path,
) -> None:
    def make_handler(key_owner_id: int):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/openapi.json":
                return httpx.Response(
                    200, json={"info": {"version": "2.3.1"}, "paths": {}}
                )
            if path == "/v2/clusters":
                return httpx.Response(
                    200,
                    json={
                        "items": [{"id": 1, "name": "default"}],
                        "pagination": {"totalPage": 1, "total": 1},
                    },
                )
            if path == "/v2/users/me":
                return httpx.Response(
                    200, json={"id": 5, "username": "alice", "is_admin": False}
                )
            if path == "/v2/users/me/organizations":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "role": "OWNER",
                            "organization": {
                                "id": 5,
                                "name": "alice",
                                "is_personal": True,
                            },
                        },
                        {
                            "role": "MEMBER",
                            "organization": {
                                "id": 12,
                                "name": "team-a",
                                "is_personal": False,
                            },
                        },
                    ],
                )
            if path == "/v2/api-keys":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 99,
                                "name": "team-key",
                                "owner_principal_id": key_owner_id,
                                "scope": ["inference"],
                            }
                        ],
                        "pagination": {"totalPage": 1, "total": 1},
                    },
                )
            return httpx.Response(
                200, json={"items": [], "pagination": {"totalPage": 1, "total": 0}}
            )

        return handler

    # Zero-padded "0012" matching org 12 (and matching personal org 5) yields tenant_scope ok and zero false warnings.
    env = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "mgmt-secret",
    }
    for org_arg, owner_id in (("0012", 12), ("5", 5)):
        client = _http_client(
            make_handler(owner_id),
            organization_id=org_arg,
            base_url="https://gpustack.example.com",
        )
        stdout, stderr = StringIO(), StringIO()
        try:
            with (
                patch.dict(os.environ, env, clear=True),
                patch("gpustack_ctl.core.context.build_client", return_value=client),
                patch("sys.stdin", StringIO()),
                patch("sys.stdout", stdout),
                patch("sys.stderr", stderr),
            ):
                code = main(
                    [
                        "--organization-id",
                        org_arg,
                        "config",
                        "check",
                        "--check-tenant",
                        "--output",
                        "json",
                    ]
                )
            assert code == 0, stderr.getvalue()
            payload = json.loads(stdout.getvalue())
            checks = {item["name"]: item for item in payload["data"]["checks"]}
            assert checks["tenant_scope"]["status"] == "ok"
            assert payload["warnings"] == []
        finally:
            client.close()

    # Capabilities with zero-padded "0012" also avoids false pinned-key mismatch.
    cap_client = _http_client(
        make_handler(12),
        organization_id="0012",
        base_url="https://gpustack.example.com",
    )
    stdout, stderr = StringIO(), StringIO()
    try:
        with (
            patch(
                "gpustack_ctl.core.context.load_settings",
                return_value=Settings(
                    "https://gpustack.example.com",
                    "mgmt-secret",
                    gpustack_organization_id="0012",
                ),
            ),
            patch("gpustack_ctl.core.context.build_client", return_value=cap_client),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(["capabilities", "--output", "json"])
        assert code == 0, stderr.getvalue()
        cap_payload = json.loads(stdout.getvalue())
        assert cap_payload["warnings"] == []
    finally:
        cap_client.close()

    # Pretty output for config check --check-tenant renders Tenant scope details.
    pretty_client = _http_client(
        make_handler(12), organization_id="12", base_url="https://gpustack.example.com"
    )
    stdout, stderr = StringIO(), StringIO()
    try:
        with (
            patch.dict(os.environ, env, clear=True),
            patch("gpustack_ctl.core.context.build_client", return_value=pretty_client),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(
                [
                    "--organization-id",
                    "12",
                    "config",
                    "check",
                    "--check-tenant",
                    "--pretty",
                ]
            )
        assert code == 0, stderr.getvalue()
        out = stdout.getvalue()
        assert "Tenant scope:" in out
        assert "principal: alice (id=5)" in out
        assert "organizations: 5:alice (OWNER), 12:team-a (MEMBER)" in out
    finally:
        pretty_client.close()

    # Invalid owner_principal_id types are ignored; mixed-case/blank headers normalized.
    for bad_owner in ("", {}, 0, -5, False, None):
        assert (
            pinned_key_organization_mismatch_warning(
                [{"id": 1, "owner_principal_id": bad_owner}],
                requested_organization_id="12",
            )
            is None
        )
    mixed_adapter = adapt_client(SimpleNamespace(headers={"x-OrGaNiZaTiOn-Id": " 12 "}))
    assert mixed_adapter.requested_organization_id() == "12"
    blank_adapter = adapt_client(SimpleNamespace(headers={"X-Organization-Id": "   "}))
    assert blank_adapter.requested_organization_id() is None


def test_p0_access_multi_provider_degradation_and_pretty_rendering() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/model-routes":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 21,
                            "name": "multi-prov",
                            "effective_name": "team-a/multi-prov",
                            "access_policy": "authed",
                            "targets": 2,
                            "ready_targets": 2,
                        },
                        {
                            "id": 22,
                            "name": "unresolved-prov",
                            "owner_principal_id": 9,
                            "access_policy": "authed",
                            "targets": 2,
                            "ready_targets": 2,
                        },
                        {
                            "id": 23,
                            "name": "hybrid-route",
                            "effective_name": "hybrid-route",
                            "access_policy": "authed",
                            "targets": 2,
                            "ready_targets": 2,
                        },
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 3,
                    },
                },
                request=request,
            )
        if path == "/v2/model-route-targets":
            route_id = request.url.params.get("route_id")
            if route_id in {"21", "22"}:
                items = [
                    {
                        "id": 1,
                        "route_id": int(route_id),
                        "provider_id": 9,
                        "overridden_model_name": "claude-a",
                    },
                    {
                        "id": 2,
                        "route_id": int(route_id),
                        "provider_id": 10,
                        "overridden_model_name": "claude-b",
                    },
                ]
            else:
                items = [
                    {"id": 3, "route_id": 23, "model_id": 501},
                    {
                        "id": 4,
                        "route_id": 23,
                        "provider_id": 9,
                        "overridden_model_name": "claude-a",
                    },
                ]
            return httpx.Response(
                200,
                json={
                    "items": items,
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": len(items),
                    },
                },
                request=request,
            )
        if path == "/v2/model-providers/9":
            return httpx.Response(
                200, json={"id": 9, "name": "anthropic-prod"}, request=request
            )
        if path == "/v2/model-providers/10":
            return httpx.Response(403, json={"detail": "owner only"}, request=request)
        if path == "/v2/models/501":
            return httpx.Response(
                200, json={"id": 501, "name": "qwen-local"}, request=request
            )
        if path in {
            "/v2/model-routes/21/access",
            "/v2/model-routes/22/access",
            "/v2/model-routes/23/access",
        }:
            return httpx.Response(
                200, json={"access_policy": "authed", "principals": []}, request=request
            )
        if path in {
            "/v2/my-models/22",
            "/v2/users/me/organizations",
            "/v2/organizations/9",
        }:
            return httpx.Response(404, json={"detail": "not found"}, request=request)
        raise AssertionError(f"Unexpected path: {path}")

    client = _http_client(handler)
    try:
        shown, warnings = show_route_access(
            client,
            management_base_url="http://test-server",
            options=AccessShowOptions(route_name="multi-prov"),
        )
        assert [
            w["code"] for w in warnings if w["code"] == "effective_model_name_ambiguous"
        ] == []
        assert shown["route"]["bound_providers"] == [
            {
                "provider_id": 9,
                "provider_name": "anthropic-prod",
                "overridden_model_name": "claude-a",
            },
            {
                "provider_id": 10,
                "provider_name": None,
                "overridden_model_name": "claude-b",
            },
        ]

        _, unresolved_warnings = show_route_access(
            client,
            management_base_url="http://test-server",
            options=AccessShowOptions(route_name="unresolved-prov"),
        )
        assert any(
            w["code"] == "effective_model_name_unresolved" for w in unresolved_warnings
        )

        hybrid, _ = show_route_access(
            client,
            management_base_url="http://test-server",
            options=AccessShowOptions(route_name="hybrid-route"),
        )
        assert hybrid["route"]["bound_models"] == [{"id": 501, "name": "qwen-local"}]
        assert len(hybrid["route"]["bound_providers"]) == 1

        stdout, stderr = StringIO(), StringIO()
        with (
            patch(
                "gpustack_ctl.core.context.load_settings",
                return_value=Settings("http://test-server", "test-key"),
            ),
            patch("gpustack_ctl.core.context.build_client", return_value=client),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(["access", "show", "--route", "hybrid-route", "--pretty"])
        assert code == 0, stderr.getvalue()
        pretty_out = stdout.getvalue()
        assert "bound_models: qwen-local (id=501)" in pretty_out
        assert "bound_providers: anthropic-prod (id=9)->claude-a" in pretty_out
    finally:
        client.close()


def test_p0_categories_hardening_cli_preflight_api_keys_and_pretty_tables(
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, str, list[str], dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(
            (
                request.method,
                request.url.path,
                request.url.params.get_list("categories"),
                dict(request.url.params),
            )
        )
        if request.url.path == "/v2/models":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 1,
                            "name": "m1",
                            "cluster_id": 1,
                            "replicas": 1,
                            "ready_replicas": 1,
                            "backend": "vllm",
                            "categories": ["decision"],
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
                request=request,
            )
        if request.url.path == "/v2/model-routes":
            if request.url.params.get("name") == "image-route":
                route_items = [
                    {
                        "id": 12,
                        "name": "image-route",
                        "effective_name": "image-route",
                        "categories": ["image"],
                        "targets": 1,
                        "ready_targets": 1,
                    }
                ]
            else:
                route_items = [
                    {
                        "id": 11,
                        "name": "non-llm-route",
                        "effective_name": "non-llm-route",
                        "categories": ["decision", "embedding"],
                        "targets": 1,
                        "ready_targets": 1,
                    }
                ]
            return httpx.Response(
                200,
                json={
                    "items": route_items,
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
                request=request,
            )
        if request.url.path == "/v2/api-keys":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 1,
                            "name": "k1",
                            "scope": ["inference"],
                            "owner_principal_id": 5,
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
                request=request,
            )
        raise AssertionError(f"Unexpected call: {request.method} {request.url.path}")

    # Scalar/non-list route categories never split strings or raise TypeError.
    for bad_route_cats in ("llm", 123, None):
        client = _http_client(
            lambda request, cats=bad_route_cats: httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 2,
                            "name": "ok-route",
                            "effective_name": "ok-route",
                            "categories": cats,
                        }
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
                request=request,
            )
        )
        try:
            identity, _ = resolve_route_identity(client, "ok-route")
            assert identity["categories"] == []
            ensure_chat_completions_route_category(identity, identity, operation="test")
        finally:
            client.close()

    # Mixed/case-folded categories.
    ensure_chat_completions_route_category(
        {"categories": [" LLM "]}, {"name": "r"}, operation="smoke"
    )
    ensure_chat_completions_route_category(
        {"categories": ["decision", "llm"]}, {"name": "r"}, operation="smoke"
    )
    with pytest.raises(Exception) as exc_info:
        ensure_chat_completions_route_category(
            {"categories": ["decision", "embedding"]}, {"name": "r"}, operation="smoke"
        )
    assert exc_info.value.details["reason"] == "unsupported_route_category"

    # Duplicate --categories flags deduplicate across routes list and models list.
    calls.clear()
    code, result = invoke(
        ["routes", "list", "--categories", "llm", "--categories", "llm"], handler
    )
    assert code == 0, result
    assert calls[0][2] == ["llm"]

    calls.clear()
    code, result = invoke(
        ["models", "list", "--categories", "llm", "--categories", "llm"], handler
    )
    assert code == 0, result
    assert result["data"]["filters"]["categories"] == ["llm"]
    assert calls[0][2] == ["llm"]

    # CLI models smoke rejects unsupported media routes and models benchmark rejects non-LLM routes before inference.
    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("hello\n", encoding="utf-8")
    for cmd in (
        ["models", "smoke", "image-route", "--output", "json"],
        [
            "models",
            "benchmark",
            "non-llm-route",
            "--prompts-file",
            str(prompts_file),
            "--output",
            "json",
        ],
    ):
        client = _http_client(handler)
        stdout, stderr = StringIO(), StringIO()
        calls.clear()
        try:
            with (
                patch.dict(
                    os.environ,
                    {"GPUSTACK_INFERENCE_API_KEY": "inf-secret"},
                    clear=False,
                ),
                patch(
                    "gpustack_ctl.core.context.load_settings",
                    return_value=Settings("http://test-server", "test-key"),
                ),
                patch("gpustack_ctl.core.context.build_client", return_value=client),
                patch("sys.stdin", StringIO()),
                patch("sys.stdout", stdout),
                patch("sys.stderr", stderr),
            ):
                code = main(cmd)
            assert code == int(ExitCode.ARGUMENT_ERROR), (
                stdout.getvalue() or stderr.getvalue()
            )
            payload = json.loads(stdout.getvalue())
            assert (
                payload["errors"][0]["details"]["reason"]
                == "unsupported_route_category"
            )
            assert payload["errors"][0]["details"]["request_count"] == 0
            assert all(not path.startswith("/v1/") for _, path, _, _ in calls)
        finally:
            client.close()

    # Pretty tables include CATEGORIES when rows declare categories.
    for cmd in (["routes", "list", "--pretty"], ["models", "list", "--pretty"]):
        client = _http_client(handler)
        stdout, stderr = StringIO(), StringIO()
        try:
            with (
                patch(
                    "gpustack_ctl.core.context.load_settings",
                    return_value=Settings("http://test-server", "test-key"),
                ),
                patch("gpustack_ctl.core.context.build_client", return_value=client),
                patch("sys.stdin", StringIO()),
                patch("sys.stdout", stdout),
                patch("sys.stderr", stderr),
            ):
                code = main(cmd)
            assert code == 0, stderr.getvalue()
            assert "CATEGORIES" in stdout.getvalue()
        finally:
            client.close()

    # api-keys list edge cases: invalid --user-id and blank --search.
    for bad_uid in ("0", "-1", ""):
        code, result = invoke(["api-keys", "list", "--user-id", bad_uid], handler)
        assert code == int(ExitCode.ARGUMENT_ERROR)
        assert result["errors"][0]["code"] == "validation_error"
    calls.clear()
    code, result = invoke(["api-keys", "list", "--search", "   "], handler)
    assert code == 0, result
    assert "search" not in calls[0][3]
