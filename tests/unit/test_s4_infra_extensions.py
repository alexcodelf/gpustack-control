"""Tests for Stage 4 infrastructure extensions: backends, cluster topology/access, and list filters."""

from __future__ import annotations

import ast
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.resources.inference_backend_management import (
    _public_backend,
    list_backends,
)
from gpustack_ctl.resources.inventory_management import list_inventory
from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_inference_backend_cli import CUSTOM_ROW

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[2]
TOUCHED_SRC_FILES = (
    "src/gpustack_ctl/resources/inference_backend_management.py",
    "src/gpustack_ctl/commands/backends.py",
    "src/gpustack_ctl/resources/cluster_management.py",
    "src/gpustack_ctl/commands/clusters.py",
    "src/gpustack_ctl/resources/worker_management.py",
    "src/gpustack_ctl/resources/inventory_management.py",
    "src/gpustack_ctl/commands/inventory.py",
    "src/gpustack_ctl/resources/route_management.py",
    "src/gpustack_ctl/commands/routes.py",
    "src/gpustack_ctl/resources/route_target_management.py",
    "src/gpustack_ctl/commands/route_targets.py",
    "src/gpustack_ctl/output/pretty_inventory.py",
)


def _http_client(handler, *, organization_id: str | None = None):
    headers = {"Authorization": "Bearer management-test"}
    if organization_id is not None:
        headers["X-Organization-Id"] = organization_id
    http = httpx.Client(
        base_url="https://gpu.example",
        headers=headers,
        transport=httpx.MockTransport(handler),
    )
    return SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))


def test_touched_src_files_have_zero_gpustack_or_pydantic_imports():
    forbidden = {"gpustack", "pydantic"}
    for rel_path in TOUCHED_SRC_FILES:
        source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, (
                        f"{rel_path} imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, (
                    f"{rel_path} imports from {node.module}"
                )


def test_backends_list_forwards_filters_and_rejects_invalid_source():
    seen_queries: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_queries.append(dict(request.url.params.multi_items()))
        return httpx.Response(
            200,
            json={
                "items": [{**CUSTOM_ROW, "backend_source": "community"}],
                "pagination": {"page": 1, "totalPage": 1},
            },
        )

    client = _http_client(handler)
    code, output, _ = invoke(
        client,
        [
            "backends",
            "list",
            "--search",
            "vllm",
            "--backend-source",
            "community",
            "--community",
            "true",
            "--include-deprecated",
        ],
    )
    assert code == 0, output
    assert len(seen_queries) == 1
    assert seen_queries[0]["search"] == "vllm"
    assert seen_queries[0]["backend_source"] == "community"
    assert seen_queries[0]["community"] == "true"
    assert seen_queries[0]["include_deprecated"] == "true"

    with pytest.raises(Exception, match="backend_source"):
        list_backends(client, backend_source="invalid-source")

    code, _, _ = invoke(client, ["backends", "list", "--backend-source", "bogus"])
    assert code == 2
    assert len(seen_queries) == 1


def test_public_backend_exposes_clean_param_lists_and_drops_dirty_ones():
    clean_row = {
        **CUSTOM_ROW,
        "default_backend_param": ["--tensor-parallel-size", "2", "--port=8080"],
        "common_parameters": ["--trust-remote-code"],
        "default_env": {"SECRET_ENV": "hidden"},
        "default_run_command": "serve --token hidden",
        "default_entrypoint": "bash -c hidden",
    }
    pub_clean = _public_backend(clean_row)
    assert pub_clean["default_backend_param"] == [
        "--tensor-parallel-size",
        "2",
        "--port=8080",
    ]
    assert pub_clean["common_parameters"] == ["--trust-remote-code"]
    for opaque in ("default_env", "default_run_command", "default_entrypoint"):
        assert opaque not in pub_clean

    dirty_cases = [
        ["--api-key", "secret-val"],
        ["--token=secret-val"],
        ["https://user:pass@model.example/repo"],
        ["--model-url=https://user:pass@model.example/repo"],
        ["--http-endpoint=http://localhost:8000/v1?token=secret"],
        ["--http-endpoint=http://localhost:8000/v1#frag"],
        ["Bearer super-secret"],
    ]
    pub_endpoint = _public_backend(
        {
            **CUSTOM_ROW,
            "default_backend_param": [
                "--http-endpoint=http://localhost:8000/v1",
                "--otlp-traces-endpoint=http://collector:4318/v1/traces",
            ],
        }
    )
    assert pub_endpoint["default_backend_param"] == [
        "--http-endpoint=http://localhost:8000",
        "--otlp-traces-endpoint=http://collector:4318",
    ]
    for dirty in dirty_cases:
        pub_dirty = _public_backend(
            {
                **CUSTOM_ROW,
                "default_backend_param": dirty,
                "common_parameters": ["--safe-arg"],
            }
        )
        assert "default_backend_param" not in pub_dirty
        assert pub_dirty["common_parameters"] == ["--safe-arg"]

        pub_dirty_common = _public_backend(
            {
                **CUSTOM_ROW,
                "default_backend_param": ["--safe-arg"],
                "common_parameters": dirty,
            }
        )
        assert pub_dirty_common["default_backend_param"] == ["--safe-arg"]
        assert "common_parameters" not in pub_dirty_common


def test_clusters_topology_redacts_secrets_and_renders_pretty():
    topology_payload = {
        "vocabulary": {
            "fields": [
                {"id": "builtin-000001", "name": "zone"},
                {"id": "builtin-000003", "name": "rack"},
            ],
            "known_keys": [],
        },
        "layers": [
            {
                "id": "builtin-000001",
                "name": "zone",
                "display_name": "AZ",
                "builtin": True,
                "active": True,
                "disabled": False,
                "label_keys": ["topology.gpustack.ai/zone"],
                "primary_key": "topology.gpustack.ai/zone",
                "domains": 1,
                "classified": 2,
                "unclassified": 0,
                "referenced_by_models": [],
            }
        ],
        "workers": [
            {
                "id": 11,
                "name": "node-1",
                "state": "ready",
                "gpus": 8,
                "free_gpus": 4,
                "location": {
                    "builtin-000001": {
                        "value": "az-1",
                        "source": "user",
                        "key": "topology.gpustack.ai/zone",
                        "discovered_value": None,
                    },
                    "custom-sec": {
                        "value": "raw-loc-secret",
                        "source": "user",
                        "key": "auth.example.com/token",
                        "discovered_value": "raw-disc-secret",
                    },
                },
                "labels": {
                    "topology.gpustack.ai/zone": "az-1",
                    "api_token": "leak-top",
                    "auth.example.com/token": "leak-slash",
                    "mirror_url": "https://user:urlpass@mirror.local/v2",
                    "safe_url": "https://mirror.local/v2",
                },
            },
            {
                "id": 12,
                "name": "node-2",
                "state": "ready",
                "gpus": 8,
                "free_gpus": 8,
                "location": {},
                "labels": {"password": "only-sensitive-label"},
            },
        ],
        "tree": {
            "layer": "ClusterTopologyLayer",
            "name": "default",
            "workers": 2,
            "gpus": 16,
            "free_gpus": 12,
            "worker_ids": [],
            "children": [],
        },
        "total_workers": 2,
        "unclassified_workers": 0,
        "suggestions": [
            {
                "key": "topology.kubernetes.io/zone",
                "workers": 2,
                "distinct_values": 1,
                "looks_like": "zone",
            },
            {
                "key": "auth.example.com/secret",
                "workers": 1,
                "distinct_values": 1,
                "looks_like": None,
            },
        ],
    }

    clusters = [{"id": 1, "name": "default"}]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={"items": clusters, "pagination": {"page": 1, "totalPage": 1}},
            )
        if request.method == "GET" and request.url.path == "/v2/clusters/1/topology":
            return httpx.Response(200, json=deepcopy(topology_payload))
        raise AssertionError(f"unexpected {request.method} {request.url}")

    client = _http_client(handler)
    code, output, _ = invoke(client, ["clusters", "topology", "--name", "default"])
    assert code == 0, output
    serialized = json.dumps(output)
    for leaked in (
        "leak-top",
        "leak-slash",
        "urlpass",
        "only-sensitive-label",
        "raw-loc-secret",
        "raw-disc-secret",
    ):
        assert leaked not in serialized
    assert output["data"]["workers"][0]["labels"]["topology.gpustack.ai/zone"] == "az-1"
    assert (
        output["data"]["workers"][0]["labels"]["safe_url"] == "https://mirror.local/v2"
    )
    assert output["data"]["workers"][0]["labels"]["mirror_url"] == "[REDACTED_URL]"
    assert output["data"]["workers"][1]["labels"] == {}
    assert [s["key"] for s in output["data"]["suggestions"]] == [
        "topology.kubernetes.io/zone"
    ]

    code, pretty_text, err = invoke(client, ["clusters", "topology", "1"], pretty=True)
    assert code == 0, err
    assert "Overview:" in pretty_text
    assert "Layers:" in pretty_text
    assert "Workers:" in pretty_text
    assert "Tree:" in pretty_text
    assert "leak-top" not in pretty_text


def test_workers_list_label_filters_and_validation():
    seen_params: list[list[tuple[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params.append(list(request.url.params.multi_items()))
        return httpx.Response(
            200,
            json={
                "items": [{"id": 1, "name": "w1", "labels": {"region": "az1"}}],
                "pagination": {"page": 1, "totalPage": 1},
            },
        )

    client = _http_client(handler)
    code, output, _ = invoke(
        client,
        [
            "workers",
            "list",
            "--label",
            "region=az1",
            "--label",
            "empty=",
            "--label",
            "expr=a=b",
        ],
    )
    assert code == 0, output
    label_params = [v for k, v in seen_params[0] if k == "label"]
    assert label_params == ["region=az1", "empty=", "expr=a=b"]

    for bad in ("no-equals", "=empty-key", ""):
        seen_params.clear()
        code, _, _ = invoke(client, ["workers", "list", "--label", bad])
        assert code == 2
        assert seen_params == []

    with pytest.raises(Exception, match="workers"):
        list_inventory(client, "gpu_devices", "GPU devices", labels=["a=b"])


def test_clusters_access_schema_visibility_redaction_and_readonly():
    from datetime import UTC, datetime

    from gpustack.schemas.cluster_access import ClusterAccessPublic

    from gpustack_ctl.cli import build_parser
    from gpustack_ctl.core.cli_schema import classify_side_effect

    root = build_parser()
    subparsers = next(
        a for a in root._actions if a.__class__.__name__ == "_SubParsersAction"
    )
    clusters_parser = subparsers.choices["clusters"]
    clusters_subs = next(
        a
        for a in clusters_parser._actions
        if a.__class__.__name__ == "_SubParsersAction"
    )
    access_leaf = clusters_subs.choices["access"]
    assert classify_side_effect("clusters access", access_leaf) == {
        "effect": "read",
        "confirmation": "none",
        "requires_settings": True,
    }
    assert "--yes" not in access_leaf._option_string_actions

    grant = ClusterAccessPublic(
        cluster_id=1,
        principal_id=22,
        principal_type="org",
        principal_name="acme",
        principal_display_name="Acme Org",
        principal_parent_id=22,
        granted_by=1,
        created_at=datetime.now(UTC),
    ).model_dump(mode="json")
    grant["api_token"] = "secret-grant-token"
    grant["callback_url"] = "https://user:pass@acme.example/hook"

    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "prod"}],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        if request.url.path == "/v2/clusters/1":
            return httpx.Response(200, json={"id": 1, "name": "prod"})
        if request.url.path == "/v2/clusters/1/access":
            return httpx.Response(200, json=[grant])
        if request.url.path == "/v2/clusters/99":
            return httpx.Response(404, json={"message": "cluster 99 not found"})
        raise AssertionError(f"unexpected {request.method} {request.url.path}")

    client = _http_client(handler)
    code, out, _ = invoke(client, ["clusters", "access", "--name", "prod"])
    assert code == 0, out
    assert calls == [
        ("GET", "/v2/clusters"),
        ("GET", "/v2/clusters/1"),
        ("GET", "/v2/clusters/1/access"),
    ]
    assert out["data"]["cluster_id"] == 1
    assert out["data"]["count"] == 1
    assert out["data"]["items"][0]["principal_name"] == "acme"
    assert "api_token" not in out["data"]["items"][0]
    assert out["data"]["items"][0]["callback_url"] == "[REDACTED_URL]"
    assert "secret-grant-token" not in json.dumps(out)

    # Cluster visibility check failure prevents /access call.
    calls.clear()
    code_404, _, _ = invoke(client, ["clusters", "access", "99"])
    assert code_404 == 4
    assert calls == [("GET", "/v2/clusters/99")]


def test_list_filters_and_sort_by_parity_across_clusters_workers_routes_targets():
    from gpustack.schemas.clusters import ClusterListParams
    from gpustack.schemas.model_routes import ModelRouteListParams
    from gpustack.schemas.workers import WorkerListParams

    from gpustack_ctl.resources.cluster_management import CLUSTER_SORTABLE_FIELDS
    from gpustack_ctl.resources.route_management import ROUTE_SORTABLE_FIELDS
    from gpustack_ctl.resources.worker_management import WORKER_SORTABLE_FIELDS

    assert tuple(ClusterListParams.sortable_fields) == CLUSTER_SORTABLE_FIELDS
    assert tuple(WorkerListParams.sortable_fields) == WORKER_SORTABLE_FIELDS
    assert tuple(ModelRouteListParams.sortable_fields) == ROUTE_SORTABLE_FIELDS

    seen: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, dict(request.url.params.multi_items())))
        item = {"id": 1, "name": "item-1"}
        if request.url.path == "/v2/workers":
            item["labels"] = {"zone": "az1", "api_token": "worker-secret"}
        return httpx.Response(
            200,
            json={
                "items": [item],
                "pagination": {"page": 1, "perPage": 200, "total": 1, "totalPage": 1},
            },
        )

    client = _http_client(handler)

    # clusters list: --name, --mine, --sort-by
    code, out, _ = invoke(
        client,
        [
            "clusters",
            "list",
            "--name",
            "prod",
            "--mine",
            "--sort-by",
            "name,-created_at",
        ],
    )
    assert code == 0, out
    assert seen[-1] == (
        "/v2/clusters",
        {
            "name": "prod",
            "mine": "true",
            "sort_by": "name,-created_at",
            "page": "1",
            "perPage": "200",
        },
    )

    # workers list: --name, --uuid, --me, --sort-by + label redaction
    code, out, _ = invoke(
        client,
        [
            "workers",
            "list",
            "--name",
            "w1",
            "--uuid",
            "uuid-123",
            "--me",
            "--sort-by=-gpus,name",
        ],
    )
    assert code == 0, out
    assert seen[-1] == (
        "/v2/workers",
        {
            "name": "w1",
            "uuid": "uuid-123",
            "me": "true",
            "sort_by": "-gpus,name",
            "page": "1",
            "perPage": "200",
        },
    )
    assert out["data"]["items"][0]["labels"] == {
        "zone": "az1",
        "api_token": "[REDACTED]",
    }
    assert "worker-secret" not in json.dumps(out)

    # route-targets list: --name, --search
    code, out, _ = invoke(
        client,
        ["route-targets", "list", "--route-id", "5", "--name", "t1", "--search", "t"],
    )
    assert code == 0, out
    assert seen[-1] == (
        "/v2/model-route-targets",
        {
            "route_id": "5",
            "name": "t1",
            "search": "t",
            "page": "1",
            "perPage": "200",
        },
    )

    # routes list: --sort-by
    code, out, _ = invoke(
        client,
        ["routes", "list", "--sort-by", "name,-targets"],
    )
    assert code == 0, out
    assert seen[-1] == (
        "/v2/model-routes",
        {"sort_by": "name,-targets", "page": "1", "perPage": "200"},
    )

    # Invalid --sort-by values fail before HTTP.
    count_before = len(seen)
    for bad_argv in (
        ["clusters", "list", "--sort-by", "bogus"],
        ["workers", "list", "--sort-by", "bogus"],
        ["routes", "list", "--sort-by", "bogus"],
        ["clusters", "list", "--sort-by", ""],
    ):
        code_bad, out_bad, _ = invoke(client, bad_argv)
        assert code_bad == 2
        assert out_bad["errors"][0]["details"]["reason"] == "invalid_sort_by"
    assert len(seen) == count_before
