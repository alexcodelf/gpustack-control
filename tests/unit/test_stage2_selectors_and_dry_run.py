"""Unit tests for Stage 2 name-based selectors and resource update --dry-run."""

from __future__ import annotations

import ast
import json
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.commands.routes import handle_policy_set
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.context import CLIContext
from gpustack_ctl.core.errors import (
    ArgumentError,
    UserActionRequiredError,
    ValidationError,
)
from gpustack_ctl.resources.resource_selector import resolve_resource_id

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
OWNED_RUNTIME_FILES = (
    ROOT / "src/gpustack_ctl/core/control_input.py",
    ROOT / "src/gpustack_ctl/resources/resource_selector.py",
    ROOT / "src/gpustack_ctl/commands/routes.py",
    ROOT / "src/gpustack_ctl/commands/route_targets.py",
    ROOT / "src/gpustack_ctl/commands/clusters.py",
    ROOT / "src/gpustack_ctl/commands/inventory.py",
    ROOT / "src/gpustack_ctl/commands/backends.py",
    ROOT / "src/gpustack_ctl/commands/api_keys.py",
    ROOT / "src/gpustack_ctl/resources/route_management.py",
    ROOT / "src/gpustack_ctl/resources/route_target_management.py",
    ROOT / "src/gpustack_ctl/resources/cluster_management.py",
    ROOT / "src/gpustack_ctl/resources/worker_management.py",
    ROOT / "src/gpustack_ctl/resources/inference_backend_management.py",
    ROOT / "src/gpustack_ctl/resources/api_key_management.py",
    ROOT / "src/gpustack_ctl/output/pretty_inventory.py",
)


def _run_cli(
    argv: list[str],
    handler,
    *,
    organization_id: str | None = None,
    pretty: bool = False,
) -> tuple[int, Any, str]:
    headers = {"Authorization": "Bearer mgmt-secret"}
    if organization_id is not None:
        headers["X-Organization-Id"] = organization_id
    stdout, stderr = StringIO(), StringIO()
    settings = Settings(
        "http://test-server",
        "test-key",
        gpustack_organization_id=organization_id,
    )
    with httpx.Client(
        base_url="http://test-server",
        headers=headers,
        transport=httpx.MockTransport(handler),
    ) as http:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: http)
        )
        with (
            patch("gpustack_ctl.core.context.load_settings", return_value=settings),
            patch("gpustack_ctl.core.context.build_client", return_value=client),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main([*argv, *(["--pretty"] if pretty else ["--output", "json"])])
    out = stdout.getvalue()
    return code, (out if pretty else json.loads(out)), stderr.getvalue()


class _SelectorService:
    """Mock GPUStack management service for selectors and update dry-run tests."""

    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []
        self.routes = [
            {
                "id": 201,
                "name": "chat",
                "effective_name": "team-a/chat",
                "description": "old route",
                "categories": ["llm"],
                "meta": {"token": "route-secret-value", "env": "staging"},
                "generic_proxy": False,
                "owner_principal_id": 12,
                "targets": 1,
            },
            {
                "id": 202,
                "name": "chat-extra",
                "effective_name": "team-a/chat-extra",
                "description": "other",
                "categories": ["llm"],
                "generic_proxy": False,
                "owner_principal_id": 12,
                "targets": 0,
            },
            {
                "id": 203,
                "name": "chat",
                "effective_name": "team-b/chat",
                "description": "other org route",
                "categories": ["llm"],
                "generic_proxy": False,
                "owner_principal_id": 99,
                "targets": 0,
            },
        ]
        self.route_targets = [
            {
                "id": 301,
                "route_id": 201,
                "model_id": 11,
                "provider_id": None,
                "overridden_model_name": None,
                "weight": 1,
                "fallback_status_codes": None,
            }
        ]
        self.route_policies = {
            201: {"access_policy": "authed", "principals": []},
        }
        self.clusters = [
            {
                "id": 1,
                "name": "prod-cluster",
                "description": "old cluster",
                "server_url": "http://server",
                "gateway_endpoint": None,
                "system_default_container_registry": "registry.local",
                "worker_config": {
                    "token": "cluster-secret-token",
                    "huggingface_token": "hf-secret-value",
                    "tools_download_base_url": "https://probe:urlpass@mirror.invalid/tools",
                    "cache_dir": "/srv/cache",
                },
                "k8s_options": {
                    "nodeSelector": {"rack": "a"},
                    "image_credentials": [
                        {
                            "registry": "registry.local",
                            "username": "robot",
                            "password": "registry-secret-password",
                        }
                    ],
                },
            }
        ]
        self.workers = [
            {
                "id": 11,
                "name": "gpu-node-01",
                "labels": {"token": "worker-label-secret", "zone": "az1"},
                "maintenance": {"enabled": False, "message": None},
            }
        ]
        self.backends = [
            {
                "id": 7,
                "owner_principal_id": 42,
                "backend_name": "xLLM-custom",
                "backend_source": "custom",
                "is_built_in": False,
                "enabled": True,
                "default_version": "v1",
                "default_backend_param": ["--opaque-flag", "opaque-arg"],
                "default_run_command": "serve --port={{port}}",
                "default_entrypoint": "/opt/entry",
                "health_check_path": "/health",
                "description": "old backend",
                "default_env": {"OMP_NUM_THREADS": "1"},
                "parameter_format": "space",
                "common_parameters": ["--common-opaque"],
                "version_configs": {
                    "v1": {
                        "image_name": "registry.local/xllm:v1",
                        "run_command": "run --port={{port}}",
                        "entrypoint": "xllm",
                        "custom_framework": "cann",
                        "env": {"TORCH_NUM_THREADS": "2"},
                        "built_in_frameworks": None,
                    }
                },
            }
        ]
        self.api_keys = [
            {
                "id": 501,
                "name": "ci-key",
                "description": "old key",
                "scope": ["inference"],
                "allowed_model_names": ["team-a/chat"],
                "owner_principal_id": 12,
                "value": "gsk-top-secret-key-value",
            }
        ]

    @staticmethod
    def _page(items: list[dict[str, Any]]) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "items": deepcopy(items),
                "pagination": {
                    "page": 1,
                    "perPage": 200,
                    "totalPage": 1,
                    "total": len(items),
                },
            },
        )

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        path = request.url.path
        method = request.method
        search = request.url.params.get("search")

        if method == "GET" and path == "/v2/model-routes":
            items = [
                r for r in self.routes if not search or search in r.get("name", "")
            ]
            return self._page(items)
        if path.startswith("/v2/model-routes/") and path.endswith("/access"):
            route_id = int(path.split("/")[3])
            if method == "GET":
                return httpx.Response(200, json=self.route_policies[route_id])
            if method == "POST":
                self.route_policies[route_id].update(json.loads(request.content))
                return httpx.Response(200, json=self.route_policies[route_id])
        if path.startswith("/v2/model-routes/"):
            route_id = int(path.rsplit("/", 1)[-1])
            route = next((r for r in self.routes if r["id"] == route_id), None)
            if route is None:
                return httpx.Response(404)
            if method == "GET":
                return httpx.Response(200, json=deepcopy(route))
            if method == "DELETE":
                self.routes = [r for r in self.routes if r["id"] != route_id]
                return httpx.Response(204)
            if method == "PUT":
                route.update(
                    {
                        k: v
                        for k, v in json.loads(request.content).items()
                        if k != "targets"
                    }
                )
                return httpx.Response(200, json=deepcopy(route))

        if method == "GET" and path == "/v2/model-route-targets":
            route_id_param = request.url.params.get("route_id")
            items = [
                t
                for t in self.route_targets
                if route_id_param is None or t["route_id"] == int(route_id_param)
            ]
            return self._page(items)
        if path == "/v2/models/11" and method == "GET":
            return httpx.Response(200, json={"id": 11, "owner_principal_id": 12})

        if method == "GET" and path == "/v2/clusters":
            items = [
                c for c in self.clusters if not search or search in c.get("name", "")
            ]
            return self._page(items)
        if path.startswith("/v2/clusters/"):
            cluster_id = int(path.rsplit("/", 1)[-1])
            cluster = next((c for c in self.clusters if c["id"] == cluster_id), None)
            if cluster is None:
                return httpx.Response(404)
            if method == "GET":
                return httpx.Response(200, json=deepcopy(cluster))

        if method == "GET" and path == "/v2/workers":
            items = [
                w for w in self.workers if not search or search in w.get("name", "")
            ]
            return self._page(items)
        if path.startswith("/v2/workers/"):
            worker_id = int(path.rsplit("/", 1)[-1])
            worker = next((w for w in self.workers if w["id"] == worker_id), None)
            if worker is None:
                return httpx.Response(404)
            if method == "GET":
                return httpx.Response(200, json=deepcopy(worker))

        if method == "GET" and path == "/v2/model-instances":
            return self._page([])
        if method == "GET" and path == "/v2/model-pools":
            return self._page([])
        if method == "GET" and path == "/v2/worker-pools":
            return self._page([])
        if method == "GET" and path == "/v2/models":
            return self._page([])

        if method == "GET" and path == "/v2/inference-backends":
            items = [
                b
                for b in self.backends
                if not search or search in b.get("backend_name", "")
            ]
            return self._page(items)
        if path.startswith("/v2/inference-backends/"):
            backend_id = int(path.rsplit("/", 1)[-1])
            backend = next((b for b in self.backends if b["id"] == backend_id), None)
            if backend is None:
                return httpx.Response(404)
            if method == "GET":
                return httpx.Response(200, json=deepcopy(backend))

        if method == "GET" and path == "/v2/api-keys":
            assert request.url.params.get("user_id") == "*"
            items = [
                k for k in self.api_keys if not search or search in k.get("name", "")
            ]
            return self._page(items)

        if path.startswith("/v2/gpu-devices/") and method == "GET":
            device_id = path.rsplit("/", 1)[-1]
            return httpx.Response(200, json={"id": device_id, "name": "GPU 0"})

        return httpx.Response(404)


def test_owned_runtime_modules_have_zero_gpustack_or_pydantic_imports() -> None:
    forbidden = ("gpustack", "pydantic")
    for file_path in OWNED_RUNTIME_FILES:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root not in forbidden, (file_path, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                assert root not in forbidden, (file_path, node.module)


def test_parser_selector_and_dry_run_registrations() -> None:
    root = build_parser()
    # routes update uses --name for renaming (allow_name_flag=False).
    parsed = root.parse_args(
        ["routes", "update", "my-res", "--name", "renamed", "--dry-run"]
    )
    assert parsed.resource_selector == "my-res"
    assert parsed.name == "renamed"
    assert parsed.dry_run is True

    parsed_key = root.parse_args(
        ["api-keys", "update", "ci-key", "--description", "x", "--dry-run"]
    )
    assert parsed_key.resource_selector == "ci-key"
    assert parsed_key.dry_run is True

    # Commands with allow_name_flag=True accept --name as selector_name.
    for cmd_path in (
        ["routes", "get"],
        ["routes", "delete"],
        ["routes", "policy", "get"],
        ["routes", "policy", "set", "--policy", "public"],
        ["clusters", "get"],
        ["workers", "get"],
        ["workers", "update", "--maintenance", "enabled"],
        ["backends", "get"],
        ["api-keys", "get"],
        ["api-keys", "delete"],
    ):
        parsed = root.parse_args([*cmd_path, "--name", "exact-name"])
        assert parsed.selector_name == "exact-name"

    # Numeric positional IDs populate id_dest without keeping resource_selector.
    pos_route = root.parse_args(["routes", "get", "26"])
    flag_route = root.parse_args(["routes", "get", "--id", "26"])
    assert pos_route.route_id == 26
    assert not hasattr(pos_route, "resource_selector")
    assert vars(pos_route) == vars(flag_route)

    pos_worker = root.parse_args(["workers", "get", "26"])
    assert pos_worker.id == 26
    assert not hasattr(pos_worker, "resource_selector")

    # Non-positive numeric positional selectors fail at parse time before dispatch.
    for bad_num in ("0", "-5"):
        with pytest.raises(ArgumentError):
            root.parse_args(["workers", "get", bad_num])

    # Explicit conflicts and unknown --name on api-keys update reject at parse time.
    for bad in (
        ["routes", "get", "chat", "--id", "201"],
        ["routes", "get", "chat", "--name", "chat"],
        ["routes", "get", "--id", "201", "--name", "chat"],
        ["api-keys", "get", "--id", "501", "--name", "ci-key"],
        [
            "workers",
            "update",
            "--id",
            "11",
            "--name",
            "gpu-node-01",
            "--maintenance",
            "enabled",
        ],
        ["api-keys", "update", "--id", "501", "--name", "renamed", "--yes"],
        ["api-keys", "update", "501", "--name", "renamed", "--yes"],
    ):
        with pytest.raises(ArgumentError):
            root.parse_args(bad)

    # register_resource_id remains unchanged on gpu-devices, route-targets, access revoke.
    assert root.parse_args(["gpu-devices", "get", "worker:0"]).id == "worker:0"
    assert (
        root.parse_args(
            ["route-targets", "update", "301", "--weight", "5", "--dry-run"]
        ).dry_run
        is True
    )
    with pytest.raises(ArgumentError):
        root.parse_args(["access", "revoke", "--name", "ci-key"])


def test_resolve_resource_id_numeric_zero_http_and_name_edge_cases() -> None:
    svc = _SelectorService()
    with httpx.Client(
        base_url="http://test-server", transport=httpx.MockTransport(svc.handler)
    ) as http:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: http)
        )

        # 1. Explicit numeric ID and positional integers make zero HTTP calls.
        assert (
            resolve_resource_id(
                client,
                SimpleNamespace(id=201),
                collection="clusters",
                resource_label="cluster",
                resource_slug="cluster",
            )
            == 201
        )
        assert (
            resolve_resource_id(
                client,
                SimpleNamespace(resource_selector=" 11 "),
                collection="workers",
                resource_label="worker",
                resource_slug="worker",
            )
            == 11
        )
        assert (
            resolve_resource_id(
                client,
                SimpleNamespace(resource_selector="+7"),
                collection="inference_backends",
                resource_label="inference backend",
                resource_slug="backend",
                name_field="backend_name",
            )
            == 7
        )
        assert svc.calls == []

        # 2. Non-positive positional numbers fail locally with zero HTTP calls.
        for bad_num in ("0", "-5"):
            with pytest.raises(ValidationError) as exc:
                resolve_resource_id(
                    client,
                    SimpleNamespace(resource_selector=bad_num),
                    collection="workers",
                    resource_label="worker",
                    resource_slug="worker",
                )
            assert exc.value.details["request_outcome"] == "not_sent"
        assert svc.calls == []

        # 3. Empty --name or empty positional selector fails locally with zero HTTP calls.
        with pytest.raises(ValidationError) as empty_name:
            resolve_resource_id(
                client,
                SimpleNamespace(selector_name="   "),
                collection="clusters",
                resource_label="cluster",
                resource_slug="cluster",
            )
        assert empty_name.value.details["reason"] == "cluster_name_empty"
        assert empty_name.value.details["request_outcome"] == "not_sent"

        with pytest.raises(ValidationError) as empty_pos:
            resolve_resource_id(
                client,
                SimpleNamespace(resource_selector="   "),
                collection="clusters",
                resource_label="cluster",
                resource_slug="cluster",
            )
        assert empty_pos.value.details["request_outcome"] == "not_sent"
        assert svc.calls == []

        # 4. --name with all digits forces name lookup rather than treating digits as ID.
        svc.clusters.append({"id": 99, "name": "123"})
        resolved = resolve_resource_id(
            client,
            SimpleNamespace(selector_name="123"),
            collection="clusters",
            resource_label="cluster",
            resource_slug="cluster",
        )
        assert resolved == 99
        assert svc.calls[-1].url.path == "/v2/clusters"
        assert svc.calls[-1].url.params.get("search") == "123"

        # 5. Missing name -> ValidationError with <slug>_not_found.
        with pytest.raises(ValidationError) as missing:
            resolve_resource_id(
                client,
                SimpleNamespace(resource_selector="missing-cluster"),
                collection="clusters",
                resource_label="cluster",
                resource_slug="cluster",
            )
        assert missing.value.details["reason"] == "cluster_not_found"
        assert missing.value.details["name"] == "missing-cluster"
        assert missing.value.details["request_outcome"] == "not_sent"

        # 6. Ambiguous exact name -> UserActionRequiredError with sorted candidate_ids.
        with pytest.raises(UserActionRequiredError) as ambig:
            resolve_resource_id(
                client,
                SimpleNamespace(resource_selector="chat"),
                collection="model_routes",
                resource_label="model route",
                resource_slug="route",
                id_dest="route_id",
            )
        assert ambig.value.details["reason"] == "route_name_ambiguous"
        assert ambig.value.details["candidate_ids"] == [201, 203]
        assert len(ambig.value.details["candidates"]) == 2
        assert ambig.value.details["request_outcome"] == "not_sent"

        # 7. Qualified route name (org/route) falls back to suffix search + effective_name.
        assert (
            resolve_resource_id(
                client,
                SimpleNamespace(resource_selector="team-b/chat"),
                collection="model_routes",
                resource_label="model route",
                resource_slug="route",
                id_dest="route_id",
            )
            == 203
        )

        # 8. Exact match ignores substring matches (chat-extra vs chat).
        svc.routes = [r for r in svc.routes if r["id"] != 203]
        assert (
            resolve_resource_id(
                client,
                SimpleNamespace(resource_selector="chat"),
                collection="model_routes",
                resource_label="model route",
                resource_slug="route",
                id_dest="route_id",
            )
            == 201
        )


def test_cli_name_selectors_across_routes_clusters_workers_backends_keys() -> None:
    svc = _SelectorService()

    # Routes: qualified effective_name across get, policy get, policy set, delete.
    code, res, _ = _run_cli(["routes", "get", "--name", "team-a/chat"], svc.handler)
    assert code == 0, res
    assert res["data"]["resource"]["id"] == 201

    code, res, _ = _run_cli(["routes", "policy", "get", "team-b/chat"], svc.handler)
    # 203 has no entry in route_policies -> 404, verify it targeted 203 not 201!
    assert svc.calls[-1].url.path == "/v2/model-routes/203/access"

    code, res, _ = _run_cli(
        ["routes", "policy", "set", "team-a/chat", "--policy", "public", "--yes"],
        svc.handler,
    )
    assert code == 0, res
    assert "201" in res["summary"]

    # Ambiguous route name surfaces candidate_ids cleanly.
    code, res, _ = _run_cli(["routes", "get", "chat"], svc.handler)
    assert code == 6
    assert res["errors"][0]["details"]["reason"] == "route_name_ambiguous"
    assert res["errors"][0]["details"]["candidate_ids"] == [201, 203]

    # Clusters: get by name.
    code, res, _ = _run_cli(["clusters", "get", "--name", "prod-cluster"], svc.handler)
    assert code == 0, res
    assert res["data"]["resource"]["id"] == 1

    # Workers: get by name.
    code, res, _ = _run_cli(["workers", "get", "--name", "gpu-node-01"], svc.handler)
    assert code == 0, res
    assert res["data"]["resource"]["id"] == 11

    # Backends: get by backend_name.
    code, res, _ = _run_cli(["backends", "get", "--name", "xLLM-custom"], svc.handler)
    assert code == 0, res
    assert res["data"]["resource"]["id"] == 7

    # API keys: get by name passes user_id=*.
    code, res, _ = _run_cli(["api-keys", "get", "ci-key"], svc.handler)
    assert code == 0, res
    assert res["data"]["resource"]["id"] == 501
    assert "gsk-top-secret-key-value" not in json.dumps(res)

    # Numeric positional ID skips list lookup completely.
    svc.calls.clear()
    code, res, _ = _run_cli(["workers", "get", "11"], svc.handler)
    assert code == 0, res
    assert [(r.method, r.url.path) for r in svc.calls] == [("GET", "/v2/workers/11")]


def test_local_validation_and_confirmation_run_before_name_resolution() -> None:
    svc = _SelectorService()
    bad_commands = [
        # Missing --yes without --dry-run (blocked before any HTTP).
        (["routes", "update", "team-a/chat", "--description", "x"], 6),
        (["routes", "delete", "team-a/chat"], 6),
        (["routes", "policy", "set", "team-a/chat", "--policy", "public"], 6),
        (["workers", "update", "gpu-node-01", "--maintenance", "enabled"], 6),
        (["api-keys", "update", "ci-key", "--description", "x"], 6),
        (["api-keys", "delete", "ci-key"], 6),
        # Empty changes / invalid JSON / clear conflicts with --yes or --dry-run.
        (["routes", "update", "team-a/chat", "--yes"], 2),
        (["routes", "update", "team-a/chat", "--targets-json", "{}", "--dry-run"], 2),
        (["routes", "policy", "set", "team-a/chat", "--policy", "bad", "--yes"], 2),
        (["workers", "update", "gpu-node-01", "--dry-run"], 2),
        (
            [
                "workers",
                "update",
                "gpu-node-01",
                "--maintenance-message",
                "   ",
                "--yes",
            ],
            2,
        ),
        (["api-keys", "update", "ci-key", "--dry-run"], 2),
        (
            [
                "api-keys",
                "update",
                "ci-key",
                "--description",
                "x",
                "--clear",
                "description",
                "--dry-run",
            ],
            2,
        ),
    ]
    for argv, expected_code in bad_commands:
        svc.calls.clear()
        code, res, _ = _run_cli(argv, svc.handler)
        assert code == expected_code, (argv, res)
        assert svc.calls == [], (argv, svc.calls)


def test_direct_handle_policy_set_works_without_resource_selector_attr() -> None:
    svc = _SelectorService()
    with httpx.Client(
        base_url="http://test-server", transport=httpx.MockTransport(svc.handler)
    ) as http:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: http)
        )
        context = CLIContext(
            settings=Settings("http://test-server", "test-key"),
            output="json",
            pretty=False,
            debug=False,
            command="gpustackctl routes policy set",
            version="0.1.0",
            client_builder=lambda _s: client,
        )
        args = SimpleNamespace(
            route_id=201,
            policy="public",
            principals_json=None,
            yes=True,
        )
        res = handle_policy_set(args, context)
    assert res["ok"] is True
    assert res["data"]["resource"]["access_policy"] == "public"


@pytest.mark.parametrize(
    ("argv", "expected_op", "expected_id", "expected_fields"),
    [
        (
            [
                "routes",
                "update",
                "team-a/chat",
                "--name",
                "chat-v2",
                "--description",
                "new route",
                "--dry-run",
            ],
            "routes update",
            201,
            ["name", "description"],
        ),
        (
            ["route-targets", "update", "301", "--weight", "5", "--dry-run"],
            "route-targets update",
            301,
            ["weight"],
        ),
        (
            [
                "workers",
                "update",
                "--name",
                "gpu-node-01",
                "--maintenance",
                "enabled",
                "--maintenance-message",
                "drain",
                "--dry-run",
            ],
            "workers update",
            11,
            ["maintenance"],
        ),
        (
            [
                "api-keys",
                "update",
                "ci-key",
                "--description",
                "new key",
                "--clear",
                "allowed_model_names",
                "--dry-run",
            ],
            "api-keys update",
            501,
            ["allowed_model_names", "description"],
        ),
    ],
)
def test_dry_run_all_four_resources_without_yes_and_zero_puts(
    argv: list[str],
    expected_op: str,
    expected_id: int,
    expected_fields: list[str],
) -> None:
    svc = _SelectorService()
    code, res, _ = _run_cli(argv, svc.handler)
    assert code == 0, res
    data = res["data"]
    assert data["operation"] == expected_op
    assert data["id"] == expected_id
    assert data["dry_run"] is True
    assert data["remote_write"] is False
    assert data["phase"] == "dry_run"
    assert data["request_outcome"] == "not_sent"
    assert data["has_changes"] is True
    assert sorted(data["changed_fields"]) == sorted(expected_fields)
    assert len(data["diff"]) == len(expected_fields)
    assert isinstance(data["before"], dict)
    assert isinstance(data["after"], dict)
    assert all(req.method == "GET" for req in svc.calls)
    serialized = json.dumps(res)
    for secret in (
        "route-secret-value",
        "cluster-secret-token",
        "hf-secret-value",
        "urlpass",
        "registry-secret-password",
        "worker-label-secret",
        "serve --port={{port}}",
        "OMP_NUM_THREADS",
        "run --port={{port}}",
        "TORCH_NUM_THREADS",
        "gsk-top-secret-key-value",
    ):
        assert secret not in serialized


def test_dry_run_no_changes_reports_has_changes_false() -> None:
    svc = _SelectorService()
    code, res, _ = _run_cli(
        ["route-targets", "update", "301", "--weight", "1", "--dry-run"],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["has_changes"] is False
    assert res["data"]["changed_fields"] == []
    assert res["data"]["diff"] == []
    assert all(req.method == "GET" for req in svc.calls)


def test_dry_run_preserves_scope_and_preflight_checks() -> None:
    svc = _SelectorService()

    # 1. Org scope mismatch on routes update --dry-run.
    code, res, _ = _run_cli(
        ["routes", "update", "201", "--description", "x", "--dry-run"],
        svc.handler,
        organization_id="99",
    )
    assert code == 2
    assert res["errors"][0]["details"]["reason"] == "organization_mismatch"
    assert all(req.method == "GET" for req in svc.calls)

    # 2. Org scope mismatch on api-keys update --dry-run.
    svc.calls.clear()
    code, res, _ = _run_cli(
        ["api-keys", "update", "501", "--description", "x", "--dry-run"],
        svc.handler,
        organization_id="99",
    )
    assert code == 2
    assert res["errors"][0]["details"]["reason"] == "organization_mismatch"
    assert all(req.method == "GET" for req in svc.calls)

    # 3. max_running_requests preservation on route-targets and routes --dry-run.
    svc.route_targets[0]["max_running_requests"] = 4
    code, res, _ = _run_cli(
        ["route-targets", "update", "301", "--weight", "5", "--dry-run"],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["changed_fields"] == ["weight"]
    assert res["data"]["after"]["max_running_requests"] == 4

    code, res, _ = _run_cli(
        ["routes", "update", "201", "--name", "renamed", "--dry-run"],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["changed_fields"] == ["name"]
    assert res["data"]["after"]["target_items"][0]["max_running_requests"] == 4
    assert all(req.method == "GET" for req in svc.calls)


def test_dry_run_pretty_rendering_shows_diff_without_secrets() -> None:
    svc = _SelectorService()
    code, text, err = _run_cli(
        [
            "routes",
            "update",
            "team-a/chat",
            "--description",
            "updated route",
            "--dry-run",
        ],
        svc.handler,
        pretty=True,
    )
    assert code == 0, err
    assert "[DRY RUN] No changes written to Server." in text
    assert "Preview:" in text
    assert "Changes:" in text
    assert "description: old route -> updated route" in text
    assert "route-secret-value" not in text

    code, worker_text, err = _run_cli(
        [
            "workers",
            "update",
            "--name",
            "gpu-node-01",
            "--maintenance",
            "enabled",
            "--maintenance-message",
            "firmware upgrade",
            "--dry-run",
        ],
        svc.handler,
        pretty=True,
    )
    assert code == 0, err
    assert "[DRY RUN] No changes written to Server." in worker_text
    assert "Preview:" in worker_text
    assert "Changes:" in worker_text
    assert "worker-label-secret" not in worker_text

    # No-op pretty rendering.
    code, noop_text, err = _run_cli(
        ["route-targets", "update", "301", "--weight", "1", "--dry-run"],
        svc.handler,
        pretty=True,
    )
    assert code == 0, err
    assert "[DRY RUN] No changes written to Server." in noop_text
    assert "No field values would change." in noop_text


def test_dry_run_redacts_new_secrets_in_diff_and_checks_schema_and_policy_recovery() -> (
    None
):
    svc = _SelectorService()

    # Routes --meta-json and --targets-json [] dry-run.
    code, res, _ = _run_cli(
        [
            "routes",
            "update",
            "team-a/chat",
            "--meta-json",
            '{"token": "new-meta-secret", "env": "prod"}',
            "--targets-json",
            "[]",
            "--dry-run",
        ],
        svc.handler,
    )
    assert code == 0, res
    assert sorted(res["data"]["changed_fields"]) == ["meta", "targets"]
    assert "new-meta-secret" not in json.dumps(res)
    assert "route-secret-value" not in json.dumps(res)

    # Routes --description with a newly supplied inline secret is redacted in
    # the update diff and the after-preview, and no write is sent.
    inline_secret = "hf_new_inline_secret_456"
    calls_before = len(svc.calls)
    code, res, err = _run_cli(
        [
            "routes",
            "update",
            "team-a/chat",
            "--description",
            f"API_KEY={inline_secret}",
            "--dry-run",
        ],
        svc.handler,
    )
    assert code == 0, res
    data = res["data"]
    assert data["dry_run"] is True
    assert data["request_outcome"] == "not_sent"
    assert data["changed_fields"] == ["description"]
    description_diff = [d for d in data["diff"] if d["field"] == "description"]
    assert len(description_diff) == 1
    assert description_diff[0]["before"] == "old route"
    assert description_diff[0]["after"] == "API_KEY=[REDACTED]"
    assert data["after"]["description"] == "API_KEY=[REDACTED]"
    assert inline_secret not in json.dumps(res) + err
    assert [
        call
        for call in svc.calls[calls_before:]
        if call.method in {"POST", "PUT", "PATCH", "DELETE"}
    ] == []

    # Workers dry-run redacts existing label secrets in preview.
    code, res, _ = _run_cli(
        [
            "workers",
            "update",
            "gpu-node-01",
            "--maintenance",
            "enabled",
            "--dry-run",
        ],
        svc.handler,
    )
    assert code == 0, res
    assert "worker-label-secret" not in json.dumps(res)

    # routes policy set failure via name uses resolved int ID in recovery_command.
    class _PolicyFailService(_SelectorService):
        def handler(self, request: httpx.Request) -> httpx.Response:
            if (
                request.method == "POST"
                and request.url.path == "/v2/model-routes/201/access"
            ):
                return httpx.Response(503)
            return super().handler(request)

    fail_svc = _PolicyFailService()
    code, res, _ = _run_cli(
        [
            "routes",
            "policy",
            "set",
            "--name",
            "team-a/chat",
            "--policy",
            "public",
            "--yes",
        ],
        fail_svc.handler,
    )
    assert code == 4
    assert "routes policy get --id 201 --output json" in res["data"]["recovery_command"]

    # JSON schema introspection succeeds for every modified parser.
    import jsonschema

    from gpustack_ctl.core.cli_schema import build_local_command_entries

    def _iter(p, path=()):
        yield p, path
        for action in p._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict):
                for name, child in action.choices.items():
                    yield from _iter(child, (*path, name))

    entries, _, _ = build_local_command_entries(
        build_parser(), iter_parsers_fn=_iter, include_schema=True
    )
    by_cmd = {entry["command"]: entry for entry in entries}
    for cmd in (
        "routes get",
        "routes update",
        "routes policy set",
        "route-targets update",
        "workers update",
        "api-keys update",
    ):
        assert cmd in by_cmd
        jsonschema.Draft202012Validator.check_schema(by_cmd[cmd]["arguments_schema"])
        assert "UNSET" not in json.dumps(by_cmd[cmd])
