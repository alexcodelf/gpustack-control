from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import APIError
from gpustack_ctl.resources.capability_management import (
    discover_capabilities,
    local_capabilities,
)


class Collection:
    def __init__(self, items: list[dict], error: Exception | None = None) -> None:
        self.items = items
        self.error = error

    def list(self, params=None, use_cache=False):
        if self.error is not None:
            raise self.error
        return {
            "items": list(self.items),
            "pagination": {"totalPage": 1, "total": len(self.items)},
        }


class CapabilityClient:
    def __init__(self, *, workers=None, backends=None, models=None, openapi=None):
        self.workers = Collection(workers or [])
        self.inference_backends = Collection(backends or [])
        self.models = Collection(models or [])
        self.http_client = SimpleNamespace(
            get_httpx_client=lambda: httpx.Client(
                base_url="http://gpu.example",
                transport=httpx.MockTransport(self._handler(openapi or {})),
            )
        )

    def _handler(self, openapi):
        def handler(request):
            if request.method != "GET":
                raise AssertionError(
                    f"unexpected write: {request.method} {request.url.path}"
                )
            if request.url.path == "/openapi.json":
                return httpx.Response(200, json=openapi, request=request)
            payloads = {
                "/v2/clusters": {
                    "items": [{"id": 1, "name": "prod", "state": "ready"}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                "/v2/model-routes": {
                    "items": [{"id": 3, "name": "qwen"}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                "/v2/api-keys": {
                    "items": [],
                    "pagination": {"totalPage": 0, "total": 0},
                },
            }
            return httpx.Response(
                200,
                json=payloads.get(
                    request.url.path,
                    {"items": [], "pagination": {"totalPage": 0, "total": 0}},
                ),
                request=request,
            )

        return handler


def _openapi() -> dict:
    return {
        "info": {"version": "0.9.0"},
        "paths": {
            "/v2/model-routes": {"get": {}, "put": {}},
            "/v2/models/{id}": {"get": {}, "put": {}},
            "/v2/api-keys": {
                "get": {},
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/APIKeyCreate"}
                            }
                        }
                    }
                },
            },
        },
        "components": {
            "schemas": {
                "ModelUpdate": {
                    "properties": {"replicas": {}, "backend_parameters": {}}
                },
                "APIKeyCreate": {
                    "properties": {"scope": {}, "allowed_model_names": {}}
                },
            }
        },
    }


def test_capability_discovery_reports_scoped_evidence_without_writes():
    client = CapabilityClient(
        workers=[
            {
                "id": 11,
                "name": "worker-a",
                "cluster_id": 1,
                "state": "ready",
                "status": {
                    "gpu_devices": [
                        {
                            "name": "A100",
                            "vendor": "NVIDIA",
                            "type": "cuda",
                            "memory": {"total": 80, "used": 10},
                        }
                    ]
                },
            }
        ],
        backends=[
            {
                "id": 7,
                "backend_name": "vllm",
                "enabled": True,
                "default_version": "0.8.5",
                "default_backend_param": ["--max-model-len"],
            }
        ],
        openapi=_openapi(),
    )

    result = discover_capabilities(
        client,
        model="Qwen/Qwen3-8B",
        source="huggingface",
        cluster_name="prod",
        observed_at="2026-09-17T00:00:00Z",
    )

    assert result["observed_at"] == "2026-09-17T00:00:00Z"
    assert result["cluster"]["status"] == "supported"
    assert result["cluster"]["gpus"][0]["vendor"] == "NVIDIA"
    assert result["backends"]["items"][0]["parameter_support"]["status"] == "supported"
    assert (
        result["environment"]["capabilities"]["server"]["scale"]["status"]
        == "supported"
    )
    assert (
        result["environment"]["capabilities"]["server"]["scoped_key"]["status"]
        == "supported"
    )
    api_surface = result["environment"]["capabilities"]["cli"]["api_surface"]
    assert api_surface["management_prefix"] == "/v2"
    assert api_surface["execution_restrictions"] == {}
    assert api_surface["release_certification"] == {
        "status": "unknown",
        "reason": "not_assessed_by_capabilities",
    }
    assert any(
        entry["command"] == "routes policy set" for entry in api_surface["entries"]
    )
    assert result["write_probe"]["performed"] is False
    assert result["collections"]["model_files"]["status"] == "supported"
    assert (
        result["environment"]["capabilities"]["permissions"]["read_model_files"][
            "status"
        ]
        == "supported"
    )


def test_capability_discovery_preserves_forbidden_inventory_as_forbidden():
    client = CapabilityClient(openapi={})
    client.workers = Collection([], APIError("denied", details={"status_code": 403}))

    result = discover_capabilities(client)

    assert result["collections"]["workers"]["status"] == "forbidden"
    assert (
        result["environment"]["capabilities"]["permissions"]["read_workers"]["status"]
        == "forbidden"
    )
    assert result["cluster"]["status"] == "forbidden"
    assert result["cluster"]["complete"] is False
    assert any(item["source"] == "server" for item in result["cluster"]["evidence"])


def test_capabilities_cli_returns_machine_readable_result():
    client = CapabilityClient(openapi={})
    stdout = StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("http://gpu.example", "key"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=client),
        patch("sys.stdin", StringIO()),
        patch("sys.stdout", stdout),
        patch("sys.stderr", StringIO()),
    ):
        code = main(
            [
                "capabilities",
                "--model",
                "/models/qwen",
                "--source",
                "local_path",
                "--output",
                "json",
            ]
        )

    payload = json.loads(stdout.getvalue())
    assert code == 0
    assert payload["ok"] is True
    assert payload["meta"]["command"] == "gpustackctl capabilities"
    assert payload["data"]["write_probe"]["performed"] is False
    surface = payload["data"]["environment"]["capabilities"]["cli"]["api_surface"]
    assert surface["execution_restrictions"] == {}
    assert surface["release_certification"]["status"] == "unknown"


def test_capability_discovery_probes_v23_resources_and_extended_openapi_docs():
    seen_requests: list[tuple[str, str]] = []
    document = _openapi()
    document["info"] = {"version": "2.3.1"}
    document["paths"]["/v2/model-evaluations"] = {"post": {}}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, request.url.path))
        if request.method != "GET":
            raise AssertionError(
                f"unexpected write: {request.method} {request.url.path}"
            )
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json=document, request=request)
        if request.url.path == "/v2/benchmark-profiles/default-config":
            return httpx.Response(
                200,
                json={"profiles": [{"name": "latency"}, {"name": "throughput"}]},
                request=request,
            )
        if request.url.path == "/v2/model-providers":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "openai"}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                request=request,
            )
        return httpx.Response(
            200,
            json={"items": [], "pagination": {"totalPage": 0, "total": 0}},
            request=request,
        )

    http = httpx.Client(
        base_url="https://gpu.example/v2",
        transport=httpx.MockTransport(handler),
    )
    try:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: http)
        )
        result = discover_capabilities(client)
    finally:
        http.close()

    assert result["write_probe"]["performed"] is False
    assert result["environment"]["status"] == "supported"
    expected_v23 = (
        "model_providers",
        "benchmarks",
        "benchmark_profiles",
        "cache_services",
        "cache_providers",
        "cache_service_instances",
        "gpu_devices",
        "model_evaluations",
        "pd_modes",
        "draft_models",
        "model_sets",
    )
    for key in expected_v23:
        assert key in result["collections"]
        assert result["collections"][key]["status"] == "supported", key
    assert result["collections"]["benchmark_profiles"]["count"] == 2
    assert result["collections"]["model_providers"]["count"] == 1
    assert result["collections"]["model_evaluations"]["count"] is None
    assert all(method == "GET" for method, _ in seen_requests)
    assert not any(path == "/v2/model-evaluations" for _, path in seen_requests)

    server_caps = result["environment"]["capabilities"]["server"]
    assert server_caps["model_evaluations"]["status"] == "supported"
    assert server_caps["v2_3_resources"]["status"] == "supported"
    ext = server_caps["extended_api_docs"]
    assert ext["status"] == "unknown"
    assert ext["reason"] == "extended_api_docs_omitted"
    assert ext["extended_api_docs_enabled"] is False
    assert ext["missing_openapi_paths"] == [
        "/v2/users/me/organizations",
        "/v2/clusters/{id}/access",
    ]
    assert "GPUSTACK_EXTENDED_API_DOCS=false" in ext["note"]


def test_capability_discovery_v23_handles_404_and_extended_docs_present():
    document = _openapi()
    document["paths"]["/v2/users/me/organizations"] = {"get": {}}
    document["paths"]["/v2/clusters/{cluster_id}/access"] = {"get": {}}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json=document, request=request)
        if request.url.path in {
            "/v2/clusters",
            "/v2/workers",
            "/v2/inference-backends",
            "/v2/models",
            "/v2/model-files",
            "/v2/model-routes",
            "/v2/api-keys",
        }:
            return httpx.Response(
                200,
                json={"items": [], "pagination": {"totalPage": 0, "total": 0}},
                request=request,
            )
        if request.url.path == "/v2/cache-services":
            return httpx.Response(403, json={"detail": "denied"}, request=request)
        return httpx.Response(404, json={"detail": "not found"}, request=request)

    http = httpx.Client(
        base_url="https://gpu.example/v2",
        transport=httpx.MockTransport(handler),
    )
    try:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: http)
        )
        result = discover_capabilities(client)
    finally:
        http.close()

    assert result["environment"]["status"] == "supported"
    assert result["collections"]["cache_services"]["status"] == "forbidden"
    assert result["collections"]["benchmarks"]["status"] == "unsupported"
    assert result["collections"]["benchmark_profiles"]["status"] == "unsupported"
    assert result["collections"]["model_evaluations"]["status"] == "unsupported"
    ext = result["environment"]["capabilities"]["server"]["extended_api_docs"]
    assert ext["status"] == "supported"
    assert ext["extended_api_docs_enabled"] is True
    assert ext["missing_openapi_paths"] == []
    assert ext["note"] is None


def test_local_capabilities_exit_code_5_label_is_plan_invalid():
    result = local_capabilities()
    exit_codes = result["environment"]["capabilities"]["cli"]["exit_codes"]
    assert exit_codes["5"] == "plan_invalid"


def test_capability_discovery_redacts_unexpected_probe_exceptions():
    secret_url = "https://user:supersecret@gpu.example/v2"
    secret_token = "sk-leak-123"
    leak_msg = f"GET {secret_url} failed Authorization: Bearer {secret_token}"

    class _ExplodingClient:
        def __init__(self) -> None:
            self.workers = Collection([], RuntimeError(leak_msg))
            self.inference_backends = Collection([])
            self.models = Collection([])
            self.http_client = SimpleNamespace(
                get_httpx_client=lambda: httpx.Client(
                    base_url="http://gpu.example",
                    transport=httpx.MockTransport(self._handler),
                )
            )

        def _handler(self, request: httpx.Request) -> httpx.Response:
            if request.url.path in {
                "/openapi.json",
                "/v2/benchmark-profiles/default-config",
            }:
                raise RuntimeError(leak_msg)
            return httpx.Response(
                200,
                json={"items": [], "pagination": {"totalPage": 0, "total": 0}},
                request=request,
            )

    stdout = StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("http://gpu.example", "key"),
        ),
        patch(
            "gpustack_ctl.core.context.build_client",
            return_value=_ExplodingClient(),
        ),
        patch("sys.stdin", StringIO()),
        patch("sys.stdout", stdout),
        patch("sys.stderr", StringIO()),
    ):
        code = main(["capabilities", "--output", "json"])

    raw = stdout.getvalue()
    payload = json.loads(raw)
    assert code == 0
    assert payload["ok"] is True
    assert "supersecret" not in raw
    assert secret_token not in raw

    collections = payload["data"]["collections"]
    assert collections["workers"]["status"] == "unknown"
    assert collections["workers"]["evidence"][0]["details"] == {
        "reason": "RuntimeError"
    }
    assert collections["benchmark_profiles"]["status"] == "unknown"
    assert collections["benchmark_profiles"]["evidence"][0]["details"] == {
        "reason": "RuntimeError"
    }
    assert collections["model_evaluations"]["status"] == "unknown"
    assert collections["model_evaluations"]["evidence"][0]["details"] == {
        "reason": "RuntimeError"
    }
    server_evidence = payload["data"]["versions"]["server_evidence"]
    assert server_evidence[0]["code"] == "openapi_query_failed"
    assert server_evidence[0]["details"] == {"reason": "RuntimeError"}


def test_capability_discovery_omits_credential_bearing_default_backend_param():
    secret_val = "gsk-backend-split-secret-42"
    client = CapabilityClient(
        backends=[
            {
                "id": 1,
                "backend_name": "vllm-custom",
                "enabled": True,
                "default_version": "0.8.5",
                "default_backend_param": [
                    "--api-key",
                    secret_val,
                    "--max-model-len",
                    "8192",
                ],
            },
            {
                "id": 2,
                "backend_name": "vllm-clean",
                "enabled": True,
                "default_version": "0.8.5",
                "default_backend_param": ["--max-model-len", "4096"],
            },
        ],
        openapi=_openapi(),
    )

    stdout = StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("http://gpu.example", "key"),
        ),
        patch(
            "gpustack_ctl.core.context.build_client",
            return_value=client,
        ),
        patch("sys.stdin", StringIO()),
        patch("sys.stdout", stdout),
        patch("sys.stderr", StringIO()),
    ):
        code = main(["capabilities", "--output", "json"])

    raw = stdout.getvalue()
    payload = json.loads(raw)
    assert code == 0
    assert payload["ok"] is True
    assert secret_val not in raw

    backends = {item["name"]: item for item in payload["data"]["backends"]["items"]}
    assert backends["vllm-custom"]["enabled"] is True
    assert backends["vllm-custom"]["version"] == "0.8.5"
    assert backends["vllm-custom"]["parameters"] == []
    assert backends["vllm-custom"]["parameter_support"]["status"] == "unknown"
    assert backends["vllm-clean"]["parameters"] == ["--max-model-len", "4096"]
    assert backends["vllm-clean"]["parameter_support"]["status"] == "supported"


def test_capability_discovery_redacts_slash_qualified_worker_labels():
    secret_a = "worker-slash-api-key-111"
    secret_b = "worker-acme-token-222"
    client = CapabilityClient(
        workers=[
            {
                "id": 11,
                "cluster_id": 1,
                "name": "worker-11",
                "labels": {
                    "credentials/api-key": secret_a,
                    "acme.io/token": secret_b,
                    "zone": "us-west",
                },
            }
        ],
        openapi=_openapi(),
    )

    stdout = StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("http://gpu.example", "key"),
        ),
        patch(
            "gpustack_ctl.core.context.build_client",
            return_value=client,
        ),
        patch("sys.stdin", StringIO()),
        patch("sys.stdout", stdout),
        patch("sys.stderr", StringIO()),
    ):
        code = main(["capabilities", "--output", "json"])

    raw = stdout.getvalue()
    payload = json.loads(raw)
    assert code == 0
    assert payload["ok"] is True
    assert secret_a not in raw
    assert secret_b not in raw
    assert payload["data"]["cluster"]["workers"][0]["labels"] == {
        "credentials/api-key": "[REDACTED]",
        "acme.io/token": "[REDACTED]",
        "zone": "us-west",
    }


def test_capability_discovery_preserves_plain_url_with_path_backend_params():
    userinfo_secret = "url-pass-333"
    query_secret = "query-tok-444"
    fragment_secret = "frag-sec-555"
    bearer_secret = "bearer-tok-666"
    client = CapabilityClient(
        backends=[
            {
                "id": 1,
                "backend_name": "vllm-endpoints",
                "enabled": True,
                "default_version": "0.8.5",
                "default_backend_param": [
                    "--http-endpoint=http://localhost:8000/v1",
                    "--otlp-traces-endpoint=http://collector:4318/v1/traces",
                ],
            },
            {
                "id": 2,
                "backend_name": "vllm-userinfo",
                "enabled": True,
                "default_backend_param": [
                    f"--http-endpoint=http://user:{userinfo_secret}@localhost:8000/v1"
                ],
            },
            {
                "id": 3,
                "backend_name": "vllm-query",
                "enabled": True,
                "default_backend_param": [
                    f"--http-endpoint=http://localhost:8000/v1?token={query_secret}"
                ],
            },
            {
                "id": 4,
                "backend_name": "vllm-fragment",
                "enabled": True,
                "default_backend_param": [
                    f"--http-endpoint=http://localhost:8000/v1#{fragment_secret}"
                ],
            },
            {
                "id": 5,
                "backend_name": "vllm-auth-header",
                "enabled": True,
                "default_backend_param": [
                    f"--header=Authorization: Bearer {bearer_secret}"
                ],
            },
        ],
        openapi=_openapi(),
    )

    stdout = StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("http://gpu.example", "key"),
        ),
        patch(
            "gpustack_ctl.core.context.build_client",
            return_value=client,
        ),
        patch("sys.stdin", StringIO()),
        patch("sys.stdout", stdout),
        patch("sys.stderr", StringIO()),
    ):
        code = main(["capabilities", "--output", "json"])

    raw = stdout.getvalue()
    payload = json.loads(raw)
    assert code == 0
    assert payload["ok"] is True
    for secret in (userinfo_secret, query_secret, fragment_secret, bearer_secret):
        assert secret not in raw

    backends = {item["name"]: item for item in payload["data"]["backends"]["items"]}
    assert backends["vllm-endpoints"]["parameters"] == [
        "--http-endpoint=http://localhost:8000/v1",
        "--otlp-traces-endpoint=http://collector:4318/v1/traces",
    ]
    assert backends["vllm-endpoints"]["parameter_support"]["status"] == "supported"
    for blocked in ("vllm-userinfo", "vllm-query", "vllm-fragment", "vllm-auth-header"):
        assert backends[blocked]["parameters"] == []
        assert backends[blocked]["parameter_support"]["status"] == "unknown"
