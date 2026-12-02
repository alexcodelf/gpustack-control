"""Wire-level integration through the real SDK, including proxy base paths."""

from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.clients.gpustack_adapter import adapt_client
from gpustack_ctl.core.errors import APIError
from tests.unit.cli_runtime_support import RuntimeService, http_cli

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("prefix", ["", "/gpu"])
def test_cli_reads_each_correct_endpoint_once(tmp_path, prefix):
    service = RuntimeService()
    service.duplicate_prefix_status = 403
    with http_cli(tmp_path, service, base_path=prefix) as (service, cli, _):
        result = cli("models", "status", "--id", 10)
        assert result["data"]["model"]["id"] == 10
        assert [r.url.path for r in service.wire_calls] == [
            prefix + "/v2/models/10",
            prefix + "/v2/model-instances",
            prefix + "/v2/model-route-targets",
        ]


@pytest.mark.parametrize("status", [404, 403, 409, 503])
def test_cli_model_write_failure_never_probes_another_mutation_path(tmp_path, status):
    class Rejected(RuntimeService):
        def handler(self, request):
            if request.method == "PUT":
                self.calls.append(request)
                return httpx.Response(status, json={"detail": "unavailable resource"})
            return super().handler(request)

    with http_cli(tmp_path, Rejected()) as (service, cli, _):
        cli("models", "stop", "--yes", "--id", 10, expected=4)
        writes = [r.url.path for r in service.wire_calls if r.method == "PUT"]
        assert writes == ["/v2/models/10"]
        assert service.model["replicas"] == 1


@pytest.mark.parametrize("method", ["GET", "PUT", "POST", "DELETE"])
def test_openapi_selects_legacy_path_before_any_resource_request(method):
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.url.path == "/gpu/openapi.json":
            return httpx.Response(
                200, json={"paths": {"/models/{id}": {method.lower(): {}}}}
            )
        return httpx.Response(404)

    with httpx.Client(
        base_url="https://gpu.example/gpu/v2/", transport=httpx.MockTransport(handler)
    ) as http:
        adapter = adapt_client(
            SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
        )
        adapter.get_openapi_json()
        with pytest.raises(APIError):
            adapter.request(method, "/v2/models/10")
    assert calls == [("GET", "/gpu/openapi.json"), (method, "/gpu/models/10")]


def test_resource_404_is_not_api_version_negotiation():
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(404)

    with httpx.Client(
        base_url="https://gpu.example/v2/", transport=httpx.MockTransport(handler)
    ) as http:
        adapter = adapt_client(
            SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
        )
        with pytest.raises(APIError):
            adapter.update_item_json(
                "models", 10, {"replicas": 0}, resource_name="model"
            )
    assert calls == ["/v2/models/10"]


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/model-sets", "/gpu/v2/model-sets"),
        ("/model-instances/20/logs", "/gpu/v2/model-instances/20/logs"),
        ("/clusters", "/gpu/v2/clusters"),
        ("/openapi.json", "/gpu/openapi.json"),
    ],
)
def test_sdk_relative_paths_keep_exactly_one_version_prefix(path, expected):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={})

    with httpx.Client(
        base_url="https://gpu.example/gpu/v2/", transport=httpx.MockTransport(handler)
    ) as http:
        adapter = adapt_client(
            SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
        )
        adapter.get_json(path)
    assert calls == [expected]
