"""Unit tests for Wave 2 native HTTP client, adapter HTTP CRUD, pure-Python
backend version resolution, and CLIContext lifecycle/command scoping."""

from __future__ import annotations

import asyncio
import json
import ssl
from argparse import Namespace
from types import SimpleNamespace

import httpx
import pytest
from gpustack.schemas.inference_backend import InferenceBackendBase

from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter
from gpustack_ctl.clients.gpustack_client import (
    GPUStackClient,
    NativeHTTPClient,
    build_client,
    use_proxy_env_for_url,
)
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.context import CLIContext, _scope_command, create_context
from gpustack_ctl.core.errors import APIError, DependencyError, UserActionRequiredError
from gpustack_ctl.resources.backend_dependency import (
    _compare_versions,
    observe_backend_dependency,
    resolve_target_version,
)
from gpustack_ctl.resources.capability_management import discover_capabilities
from gpustack_ctl.resources.write_workflow import write_outcome

pytestmark = pytest.mark.slow


def _native_client_with_transport(
    handler,
    *,
    base_url: str = "https://gpustack.example.com",
    api_key: str = "gsk-secret",
    organization_id: str | None = None,
) -> GPUStackClient:
    settings = Settings(
        gpustack_url=base_url,
        gpustack_api_key=api_key,
        gpustack_organization_id=organization_id,
    )
    client = build_client(settings)
    client.http_client._client = httpx.Client(
        base_url=client.http_client.versioned_url,
        headers=dict(client.headers),
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
    )
    return client


# ---------------------------------------------------------------------------
# Task 1: NativeHTTPClient & GPUStackClient
# ---------------------------------------------------------------------------


def test_native_http_client_with_headers_clones_without_mutating_or_sharing_clients():
    ctx = ssl.create_default_context()
    original = NativeHTTPClient(
        base_url="https://gpustack.example.com/proxy/",
        headers={"Authorization": "Bearer mgmt", "X-Base": "1"},
        cookies={"session": "abc"},
        timeout=15.0,
        verify_ssl=ctx,
        trust_env=False,
    )
    sync_original = original.get_httpx_client()
    clone = original.with_headers({"X-Extra": "2", "Authorization": "Bearer scoped"})

    assert original.versioned_url == "https://gpustack.example.com/proxy/v2"
    assert clone.versioned_url == "https://gpustack.example.com/proxy/v2"
    assert original._headers == {"Authorization": "Bearer mgmt", "X-Base": "1"}
    assert clone._headers == {
        "Authorization": "Bearer scoped",
        "X-Base": "1",
        "X-Extra": "2",
    }
    assert clone._cookies == {"session": "abc"}
    assert clone._verify_ssl is ctx
    assert clone._trust_env is False
    assert clone._timeout == original._timeout
    assert clone._client is None
    assert clone._async_client is None

    sync_clone = clone.get_httpx_client()
    assert sync_clone is not sync_original
    assert sync_original.headers["Authorization"] == "Bearer mgmt"
    assert sync_clone.headers["Authorization"] == "Bearer scoped"
    assert sync_clone.headers["X-Extra"] == "2"

    original.close()
    assert sync_original.is_closed
    assert not sync_clone.is_closed
    clone.close()
    assert sync_clone.is_closed


def test_native_client_close_does_not_create_unused_pool_and_is_idempotent():
    client = build_client(
        Settings(
            gpustack_url="https://gpustack.example.com",
            gpustack_api_key="gsk-secret",
        )
    )
    assert client.http_client._client is None
    client.close()
    assert client.http_client._client is None

    pool = client.http_client.get_httpx_client()
    assert not pool.is_closed
    client.close()
    assert pool.is_closed
    client.close()
    assert pool.is_closed


def test_adapter_new_inference_http_client_creates_isolated_async_client():
    with build_client(
        Settings(
            gpustack_url="https://gpustack.example.com/gateway",
            gpustack_api_key="gsk-secret",
            gpustack_organization_id="9",
        )
    ) as client:
        sync_pool = client.http_client.get_httpx_client()
        adapter = GPUStackAdapter(client)

        async def exercise():
            async_client = adapter.new_inference_http_client()
            assert isinstance(async_client, httpx.AsyncClient)
            assert not async_client.is_closed
            assert (
                str(async_client.base_url).rstrip("/")
                == "https://gpustack.example.com/gateway/v2"
            )
            assert async_client.headers["Authorization"] == "Bearer gsk-secret"
            assert async_client.headers["X-Organization-Id"] == "9"
            assert client.http_client._async_client is None
            await async_client.aclose()
            assert async_client.is_closed

        asyncio.run(exercise())
        assert not sync_pool.is_closed
    assert sync_pool.is_closed


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://10.1.2.3:8080", False),
        ("http://[2001:db8::42]:8080", False),
        ("http://172.22.0.5", False),
        ("https://gpustack.example.com", True),
        ("https://gpustack.example.com/gateway", True),
    ],
)
def test_use_proxy_env_for_url_handles_ipv4_ipv6_and_hostnames(url, expected):
    assert use_proxy_env_for_url(url) is expected


def test_native_http_client_normalizes_versioned_base_url_and_case_insensitive_headers():
    direct_v2 = NativeHTTPClient(base_url="https://gpustack.example.com/v2")
    assert direct_v2.versioned_url == "https://gpustack.example.com/v2"

    direct_gateway_v2 = NativeHTTPClient(
        base_url="https://gpustack.example.com/gateway/v2/"
    )
    assert direct_gateway_v2.versioned_url == "https://gpustack.example.com/gateway/v2"

    non_v2_suffix = NativeHTTPClient(base_url="https://gpustack.example.com/my-v2")
    assert non_v2_suffix.versioned_url == "https://gpustack.example.com/my-v2/v2"

    original = NativeHTTPClient(
        base_url="https://gpustack.example.com",
        headers={"Authorization": "Bearer mgmt", "X-Org": "1"},
    )
    clone = original.with_headers({"authorization": "Bearer scoped", "x-org": "2"})
    assert original._headers == {"Authorization": "Bearer mgmt", "X-Org": "1"}
    sync_client = clone.get_httpx_client()
    async_client = clone.get_async_httpx_client()
    try:
        assert sync_client.headers.get_list("authorization") == ["Bearer scoped"]
        assert sync_client.headers.get_list("x-org") == ["2"]
        assert async_client.headers.get_list("authorization") == ["Bearer scoped"]
        assert async_client.headers.get_list("x-org") == ["2"]
    finally:
        clone.close()
        asyncio.run(async_client.aclose())


# ---------------------------------------------------------------------------
# Task 2: GPUStackAdapter native HTTP CRUD & write outcomes
# ---------------------------------------------------------------------------


def test_adapter_native_http_crud_lifecycle_without_sdk_collections():
    seen: list[tuple[str, str, dict[str, str], object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, request.url.path, dict(request.url.params), body))
        if request.method == "GET" and request.url.path == "/v2/models":
            page = int(request.url.params.get("page", "1"))
            if page == 1:
                return httpx.Response(
                    200,
                    json={
                        "items": [{"id": 1, "name": "m1"}],
                        "pagination": {"totalPage": 2, "total": 2},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 2, "name": "m2"}],
                    "pagination": {"totalPage": 2, "total": 2},
                },
            )
        if request.method == "GET" and request.url.path == "/v2/models/1":
            return httpx.Response(200, json={"id": 1, "name": "m1", "replicas": 1})
        if request.method == "POST" and request.url.path == "/v2/models":
            return httpx.Response(201, json={"id": 3, **(body or {})})
        if request.method == "PUT" and request.url.path == "/v2/models/3":
            return httpx.Response(200, json={"id": 3, **(body or {})})
        if request.method == "DELETE" and request.url.path == "/v2/models/3":
            return httpx.Response(204)
        return httpx.Response(404)

    with _native_client_with_transport(handler) as client:
        assert not hasattr(client, "models")
        adapter = GPUStackAdapter(client)

        listed = adapter.list_items(
            "models", params={"perPage": 1}, resource_name="model", paginate=True
        )
        assert [item["id"] for item in listed] == [1, 2]

        fetched = adapter.get_item("models", 1, resource_name="model")
        assert fetched["name"] == "m1"

        created = adapter.create_item("models", {"name": "m3"}, resource_name="model")
        assert created == {"id": 3, "name": "m3"}

        updated = adapter.update_item(
            "models", 3, {"name": "m3", "replicas": 2}, resource_name="model"
        )
        assert updated == {"id": 3, "name": "m3", "replicas": 2}

        deleted = adapter.delete_item("models", 3, resource_name="model")
        assert deleted is None

    assert [(method, path) for method, path, _, _ in seen] == [
        ("GET", "/v2/models"),
        ("GET", "/v2/models"),
        ("GET", "/v2/models/1"),
        ("POST", "/v2/models"),
        ("PUT", "/v2/models/3"),
        ("DELETE", "/v2/models/3"),
    ]


@pytest.mark.parametrize("method", ["create", "update", "delete"])
def test_adapter_native_http_write_rejection_maps_to_failed_outcome(method):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"detail": "conflict"})

    with _native_client_with_transport(handler) as client:
        adapter = GPUStackAdapter(client)
        with pytest.raises(APIError) as caught:
            if method == "create":
                adapter.create_item("models", {"name": "m1"}, resource_name="model")
            elif method == "update":
                adapter.update_item("models", 1, {"replicas": 0}, resource_name="model")
            else:
                adapter.delete_item("models", 1, resource_name="model")
        assert caught.value.code == "remote_conflict"
        assert write_outcome(caught.value) == "failed"


@pytest.mark.parametrize("method", ["create", "update"])
def test_adapter_native_http_invalid_json_after_200_maps_to_unknown_outcome(method):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json")

    with _native_client_with_transport(handler) as client:
        adapter = GPUStackAdapter(client)
        with pytest.raises(APIError) as caught:
            if method == "create":
                adapter.create_item("models", {"name": "m1"}, resource_name="model")
            else:
                adapter.update_item("models", 1, {"replicas": 0}, resource_name="model")
        assert write_outcome(caught.value) == "unknown"


def test_adapter_native_http_rejects_unknown_collection_before_network():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json={"items": []})

    with _native_client_with_transport(handler) as client:
        adapter = GPUStackAdapter(client)
        with pytest.raises(DependencyError) as caught:
            adapter.list_items("unknowns", resource_name="unknown")
        assert caught.value.details["missing_attribute"] == "unknowns"

        with pytest.raises(DependencyError) as write_caught:
            adapter.create_item("unknowns", {"name": "x"}, resource_name="unknown")
        assert write_outcome(write_caught.value) == "not_sent"
    assert calls == []


def test_adapter_native_http_unserializable_payload_is_not_sent():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json={})

    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic

    with _native_client_with_transport(handler) as client:
        adapter = GPUStackAdapter(client)
        with pytest.raises((RecursionError, TypeError, ValueError)) as caught:
            adapter.update_item("models", 1, cyclic, resource_name="model")
        assert write_outcome(caught.value) == "not_sent"
    assert calls == []


@pytest.mark.parametrize(
    ("collection_name", "expected_path"),
    [
        ("inference_backends", "/v2/inference-backends"),
        ("model_files", "/v2/model-files"),
        ("model_route_targets", "/v2/model-route-targets"),
    ],
)
def test_adapter_native_client_preserves_404_api_error_on_fallback_collections(
    collection_name, expected_path
):
    seen_paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        return httpx.Response(404, json={"detail": "Not Found"})

    with _native_client_with_transport(handler) as client:
        adapter = GPUStackAdapter(client)
        with pytest.raises(APIError) as caught:
            adapter.list_items(collection_name, resource_name=collection_name)
        assert caught.value.code == "remote_not_found"
        assert caught.value.details["status_code"] == 404
        assert caught.value.details["path"] == expected_path
    assert seen_paths == [expected_path]


def test_capabilities_with_native_client_reports_404_backends_and_model_files_as_unsupported():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"openapi": "3.1.0", "paths": {}})
        if request.url.path in {"/v2/inference-backends", "/v2/model-files"}:
            return httpx.Response(404, json={"detail": "Not Found"})
        if request.url.path in {"/v2/clusters", "/v2/workers", "/v2/models"}:
            return httpx.Response(
                200, json={"items": [], "pagination": {"totalPage": 1, "total": 0}}
            )
        return httpx.Response(404, json={"detail": "Not Found"})

    with _native_client_with_transport(handler) as client:
        result = discover_capabilities(client)

    collections = result["collections"]
    for key in ("inference_backends", "model_files"):
        assert collections[key]["status"] == "unsupported", (key, collections[key])
        assert collections[key]["evidence"][0]["source"] == "server"
        assert collections[key]["evidence"][0]["code"] == "remote_not_found"
    assert result["backends"]["status"] == "unsupported"


def test_adapter_still_prefers_sdk_collection_when_present():
    sdk_calls = []

    class FakeModels:
        def get(self, item_id, use_cache=True):
            sdk_calls.append(("get", item_id, use_cache))
            return {"id": item_id, "source": "sdk"}

        def update(self, item_id, payload):
            dumped = payload.model_dump() if hasattr(payload, "model_dump") else payload
            sdk_calls.append(("update", item_id, dumped))
            return {"id": item_id, **dumped, "source": "sdk"}

    http_calls = []
    http = httpx.Client(
        base_url="https://gpustack.example.com/v2",
        transport=httpx.MockTransport(
            lambda r: (http_calls.append(r.url.path), httpx.Response(500))[1]
        ),
    )
    try:
        client = SimpleNamespace(
            models=FakeModels(),
            http_client=SimpleNamespace(get_httpx_client=lambda: http),
        )
        adapter = GPUStackAdapter(client)
        assert adapter.get_item("models", 5, resource_name="model")["source"] == "sdk"
        assert (
            adapter.update_item("models", 5, {"replicas": 2}, resource_name="model")[
                "source"
            ]
            == "sdk"
        )
        assert http_calls == []
        assert len(sdk_calls) == 2
    finally:
        http.close()


# ---------------------------------------------------------------------------
# Task 3: Pure-Python resolve_target_version parity with GPUStack 2.3.0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "backend_data,requested",
    [
        # Explicit version on built-in and non-built-in backends
        (
            {
                "backend_name": "vLLM",
                "is_built_in": True,
                "default_version": "0.10.0",
                "version_configs": {"0.10.0": {}, "0.11.0": {}},
            },
            "0.11.0",
        ),
        (
            {
                "backend_name": "custom-engine",
                "is_built_in": False,
                "default_version": "1.0.0",
                "version_configs": {"1.0.0": {}, "2.0.0": {}},
            },
            "2.0.0",
        ),
        # Default version used when requested is None
        (
            {
                "backend_name": "vLLM",
                "is_built_in": True,
                "default_version": "0.10.2",
                "version_configs": {"0.10.2": {}, "0.11.0": {}},
            },
            None,
        ),
        # Highest version chosen when no default_version on non-built-in backend
        (
            {
                "backend_name": "custom-vllm",
                "is_built_in": False,
                "default_version": None,
                "version_configs": {
                    "v0.9.1": {},
                    "0.10.0-alpha1": {},
                    "0.10.0-beta1": {},
                    "0.10.0-rc1": {},
                    "0.10.0": {},
                    "v0.10.0-cu124": {},
                },
            },
            None,
        ),
        # Built-in backend without default_version returns None
        (
            {
                "backend_name": "vLLM",
                "is_built_in": True,
                "default_version": None,
                "version_configs": {"0.10.0": {}, "0.11.0": {}},
            },
            None,
        ),
        # Prerelease ordering when no stable version exists on non-built-in backend
        (
            {
                "backend_name": "custom-vllm",
                "is_built_in": False,
                "default_version": None,
                "version_configs": {
                    "0.12.0-alpha2": {},
                    "0.12.0-rc1": {},
                    "0.12.0-beta3": {},
                },
            },
            None,
        ),
        # Non-built-in with empty version_configs
        (
            {
                "backend_name": "custom-engine",
                "is_built_in": False,
                "default_version": None,
                "version_configs": {},
            },
            None,
        ),
        # Missing requested version on built-in vs non-built-in
        (
            {
                "backend_name": "vLLM",
                "is_built_in": True,
                "default_version": "0.10.0",
                "version_configs": {"0.10.0": {}},
            },
            "9.9.9",
        ),
        (
            {
                "backend_name": "custom-engine",
                "is_built_in": False,
                "default_version": "1.0.0",
                "version_configs": {"1.0.0": {}, "2.0.0": {}},
            },
            "9.9.9",
        ),
        # Custom suffix on non-built-in backend
        (
            {
                "backend_name": "my-backend",
                "is_built_in": False,
                "default_version": None,
                "version_configs": {"v1.2.3": {}, "v1.10.0": {}},
            },
            None,
        ),
    ],
)
def test_resolve_target_version_matches_gpustack_2_3_0(backend_data, requested):
    upstream_backend = InferenceBackendBase(**backend_data)
    upstream_result = upstream_backend.resolve_target_version(requested)
    actual = resolve_target_version(
        version_configs=backend_data["version_configs"],
        default_version=backend_data["default_version"],
        is_built_in=backend_data["is_built_in"],
        version=requested,
    )
    assert actual == upstream_result


def test_compare_versions_ordering_and_observe_backend_invalid_metadata():
    assert _compare_versions("0.10.0-alpha1", "0.10.0-beta1") < 0
    assert _compare_versions("0.10.0-beta1", "0.10.0-rc1") < 0
    assert _compare_versions("0.10.0-rc1", "0.10.0") < 0
    assert _compare_versions("v0.9.10", "0.10.0") < 0
    assert _compare_versions("0.10.0", "0.10.0") == 0

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": 1,
                        "backend_name": "vLLM",
                        "is_built_in": "not-a-bool",
                        "version_configs": {"0.11.0": {}},
                    }
                ],
                "pagination": {"totalPage": 1, "total": 1},
            },
        )

    with _native_client_with_transport(handler) as client:
        with pytest.raises(UserActionRequiredError) as caught:
            observe_backend_dependency(client, {"backend": "vLLM"})
        assert caught.value.details["reason"] == "backend_dependency_unverified"


# ---------------------------------------------------------------------------
# Task 5: CLIContext lifecycle & _scope_command deduplication
# ---------------------------------------------------------------------------


def test_cli_context_closes_tracked_native_clients_and_skips_plain_stubs():
    args = Namespace(
        output="json",
        pretty=False,
        debug=False,
        profile=None,
        organization_id=None,
    )
    settings = Settings(
        gpustack_url="https://gpustack.example.com",
        gpustack_api_key="gsk-test",
    )

    with create_context(args, command="models.list", version="0.1.0") as context:
        client = context.client_builder(settings)
        pool = client.http_client.get_httpx_client()
        assert not pool.is_closed
    assert pool.is_closed

    stub_closed = []
    stub_without_close = SimpleNamespace(
        http_client=SimpleNamespace(close=lambda: stub_closed.append("should-not-run"))
    )
    failing_client = SimpleNamespace(
        close=lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    normal_closed = []
    normal_client = SimpleNamespace(close=lambda: normal_closed.append("closed"))

    ctx = CLIContext(
        settings=settings,
        output="json",
        pretty=False,
        debug=False,
        command="models.list",
        version="0.1.0",
        client_builder=build_client,
    )
    ctx.track_client(stub_without_close)
    ctx.track_client(normal_client)
    ctx.track_client(failing_client)
    ctx.close()
    assert stub_closed == []
    assert normal_closed == ["closed"]
    # Second close is a no-op because tracked clients are cleared.
    ctx.close()
    assert normal_closed == ["closed"]


@pytest.mark.parametrize(
    "command,prefix,expected",
    [
        (
            "gpustackctl models list",
            (
                "gpustackctl",
                "--no-input",
                "--profile",
                "prod",
                "--organization-id",
                "7",
            ),
            "gpustackctl --no-input --profile prod --organization-id 7 models list",
        ),
        (
            "gpustackctl --profile prod models list",
            (
                "gpustackctl",
                "--no-input",
                "--profile",
                "prod",
                "--organization-id",
                "7",
            ),
            "gpustackctl --no-input --organization-id 7 --profile prod models list",
        ),
        (
            "gpustackctl --profile=prod --organization-id=7 --no-input models list",
            (
                "gpustackctl",
                "--no-input",
                "--profile",
                "prod",
                "--organization-id",
                "7",
            ),
            "gpustackctl --profile=prod --organization-id=7 --no-input models list",
        ),
        (
            "GPUSTACK_URL=https://gpu.example gpustackctl models list --organization-id 7",
            ("gpustackctl", "--profile", "prod", "--organization-id", "7"),
            "GPUSTACK_URL=https://gpu.example gpustackctl --profile prod models list --organization-id 7",
        ),
        (
            "not-gpustackctl models list",
            ("gpustackctl", "--profile", "prod"),
            "not-gpustackctl models list",
        ),
    ],
)
def test_scope_command_deduplicates_options(command, prefix, expected):
    assert _scope_command(command, prefix) == expected
