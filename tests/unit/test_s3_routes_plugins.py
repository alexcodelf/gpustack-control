"""Unit tests for Issue #51 (v2.3.1 route plugins, max_running_requests, target switching)."""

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
from gpustack.routes.plugins.decision_service.config import DecisionServiceRouteConfig
from gpustack.routes.plugins.lb.config import LBPolicyConfig
from gpustack.routes.plugins.least_load.config import LeastLoadConfig
from gpustack.routes.plugins.session_affinity.config import SessionAffinityConfig
from gpustack.schemas.model_routes import (
    ModelRouteCreate,
    ModelRouteTargetUpdate,
    ModelRouteTargetUpdateWithPlugins,
    ModelRouteUpdate,
)

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import ValidationError
from gpustack_ctl.output import emit
from gpustack_ctl.resources.route_management import (
    RESERVED_ROUTE_PLUGIN_META_KEYS,
    SUPPORTED_ROUTE_PLUGINS,
    _derive_expected_lb_mode,
    create_route,
    update_route,
    validate_route_plugins,
)
from gpustack_ctl.resources.route_target_management import (
    TARGET_FIELDS,
    update_target,
    validate_target,
)

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
OWNED_SOURCE_FILES = (
    ROOT / "src/gpustack_ctl/commands/routes.py",
    ROOT / "src/gpustack_ctl/resources/route_management.py",
    ROOT / "src/gpustack_ctl/commands/route_targets.py",
    ROOT / "src/gpustack_ctl/resources/route_target_management.py",
    ROOT / "src/gpustack_ctl/output/pretty_inventory.py",
)


def _run_cli(
    argv: list[str],
    handler: Any,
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


def test_runtime_files_have_zero_gpustack_or_pydantic_imports() -> None:
    for path in OWNED_SOURCE_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            else:
                continue
            assert "gpustack" not in names, f"{path} imports gpustack"
            assert "pydantic" not in names, f"{path} imports pydantic"


class _RoutePluginService:
    """In-memory mock matching gpustack==2.3.1 route, target, model, and provider semantics."""

    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []
        self.drop_max_running_requests = False
        self.drop_plugins_on_write = False
        self.drift_plugins_on_second_read = False
        self.route_reads = 0
        self.routes: dict[int, dict[str, Any]] = {
            7: {
                "id": 7,
                "name": "chat",
                "effective_name": "chat",
                "description": "route",
                "categories": ["llm"],
                "meta": {},
                "generic_proxy": False,
                "owner_principal_id": 1,
                "targets": 1,
                "ready_targets": 1,
            }
        }
        self.targets: dict[int, dict[str, Any]] = {
            9: {
                "id": 9,
                "route_id": 7,
                "route_name": "chat",
                "name": "chat-abc",
                "model_id": 11,
                "provider_id": None,
                "overridden_model_name": None,
                "weight": 0,
                "max_running_requests": 4,
                "fallback_status_codes": None,
                "state": "active",
            }
        }
        self.models: dict[int, dict[str, Any]] = {
            11: {"id": 11, "name": "qwen-local", "owner_principal_id": 1},
            12: {"id": 12, "name": "qwen-v2", "owner_principal_id": 1},
        }
        self.providers: dict[int, dict[str, Any]] = {
            21: {
                "id": 21,
                "name": "openai-prod",
                "owner_principal_id": 1,
                "config": {"type": "openai"},
                "models": [{"name": "gpt-4o"}, {"name": "gpt-4o-mini"}],
            },
            22: {
                "id": 22,
                "name": "decision-svc",
                "owner_principal_id": 1,
                "config": {"type": "gpustack-lb-typesafe"},
                "models": [{"name": "jev-latest"}],
            },
        }
        self.next_route_id = 100
        self.next_target_id = 200

    def _enrich_route(self, route: dict[str, Any]) -> dict[str, Any]:
        rid = route["id"]
        route_targets = [t for t in self.targets.values() if t["route_id"] == rid]
        stored_plugins = deepcopy(route.get("_stored_plugins") or {})
        stored_lb = stored_plugins.pop("lb", None)
        mode = _derive_expected_lb_mode(route_targets, stored_plugins)
        enriched_plugins: dict[str, Any] = {}
        for name, section in stored_plugins.items():
            dumped = dict(section)
            if "weight" in dumped and dumped["weight"] is not None:
                dumped["weight"] = float(dumped["weight"])
            if name == "session-affinity":
                dumped["sessionKeys"] = [
                    {
                        "header": item.get("header"),
                        "bodyKey": item.get("bodyKey"),
                    }
                    for item in dumped["sessionKeys"]
                ]
            enriched_plugins[name] = dumped
        if mode is not None:
            lb_sec: dict[str, Any] = {"mode": mode}
            if stored_lb is not None:
                lb_sec["config"] = stored_lb
            enriched_plugins["lb"] = lb_sec
        result = {k: deepcopy(v) for k, v in route.items() if not k.startswith("_")}
        if mode is not None:
            result["lb_mode"] = mode
        if enriched_plugins:
            result["plugins"] = enriched_plugins
        return result

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        path = request.url.path
        method = request.method

        if path == "/v2/model-routes":
            if method == "GET":
                items = [self._enrich_route(r) for r in self.routes.values()]
                return httpx.Response(
                    200, json={"items": items, "pagination": {"totalPage": 1}}
                )
            if method == "POST":
                body = json.loads(request.content)
                ModelRouteCreate.model_validate(body)
                rid = self.next_route_id
                self.next_route_id += 1
                stored = {
                    "id": rid,
                    "name": body["name"],
                    "effective_name": body["name"],
                    "description": body.get("description"),
                    "categories": body.get("categories", []),
                    "meta": body.get("meta") or {},
                    "generic_proxy": bool(body.get("generic_proxy", False)),
                    "owner_principal_id": 1,
                    "targets": 0,
                    "ready_targets": 0,
                    "_stored_plugins": (
                        {} if self.drop_plugins_on_write else body.get("plugins") or {}
                    ),
                }
                self.routes[rid] = stored
                return httpx.Response(200, json=self._enrich_route(stored))

        if path.startswith("/v2/model-routes/"):
            rid = int(path.rsplit("/", 1)[-1])
            route = self.routes.get(rid)
            if route is None:
                return httpx.Response(404)
            if method == "GET":
                self.route_reads += 1
                if self.drift_plugins_on_second_read and self.route_reads == 2:
                    drifted = deepcopy(route)
                    drifted.setdefault("_stored_plugins", {})["least-load"] = {
                        "enabled": False
                    }
                    return httpx.Response(200, json=self._enrich_route(drifted))
                return httpx.Response(200, json=self._enrich_route(route))
            if method == "PUT":
                body = json.loads(request.content)
                ModelRouteUpdate.model_validate(body)
                for key in (
                    "name",
                    "description",
                    "categories",
                    "meta",
                    "generic_proxy",
                ):
                    if key in body:
                        route[key] = body[key]
                if "targets" in body and body["targets"] is not None:
                    new_targets: dict[int, dict[str, Any]] = {}
                    for item in body["targets"]:
                        tid = item.get("id") or self.next_target_id
                        if item.get("id") is None:
                            self.next_target_id += 1
                        new_targets[tid] = {
                            "id": tid,
                            "route_id": rid,
                            "route_name": route["name"],
                            "name": f"{route['name']}-{tid}",
                            **item,
                        }
                    self.targets = {
                        **{
                            k: v
                            for k, v in self.targets.items()
                            if v["route_id"] != rid
                        },
                        **new_targets,
                    }
                if "plugins" in body and not self.drop_plugins_on_write:
                    stored = dict(route.get("_stored_plugins") or {})
                    for plugin_name, section in (body["plugins"] or {}).items():
                        if section is None:
                            stored.pop(plugin_name, None)
                        else:
                            stored[plugin_name] = section
                    route["_stored_plugins"] = stored
                return httpx.Response(200, json=self._enrich_route(route))

        if path == "/v2/model-route-targets" and method == "GET":
            rid_param = request.url.params.get("route_id")
            items = [
                {k: v for k, v in deepcopy(t).items() if v is not None}
                for t in self.targets.values()
                if rid_param is None or t["route_id"] == int(rid_param)
            ]
            return httpx.Response(
                200, json={"items": items, "pagination": {"totalPage": 1}}
            )

        if path.startswith("/v2/model-route-targets/") and method == "PUT":
            tid = int(path.rsplit("/", 1)[-1])
            target = self.targets.get(tid)
            if target is None:
                return httpx.Response(404)
            body = json.loads(request.content)
            ModelRouteTargetUpdateWithPlugins.model_validate(body)
            target.update(body)
            if self.drop_max_running_requests:
                target["max_running_requests"] = None
            return httpx.Response(
                200, json={k: v for k, v in target.items() if v is not None}
            )

        if path.startswith("/v2/models/") and method == "GET":
            mid = int(path.rsplit("/", 1)[-1])
            model = self.models.get(mid)
            return httpx.Response(200, json=model) if model else httpx.Response(404)

        if path.startswith("/v2/model-providers/") and method == "GET":
            pid = int(path.rsplit("/", 1)[-1])
            prov = self.providers.get(pid)
            return httpx.Response(200, json=prov) if prov else httpx.Response(404)

        return httpx.Response(404)


def test_target_max_running_requests_validation_and_contract_alignment() -> None:
    assert "max_running_requests" in TARGET_FIELDS
    for valid in (None, 0, 8):
        normalized = validate_target({"model_id": 11, "max_running_requests": valid})
        assert normalized["max_running_requests"] == valid
        ModelRouteTargetUpdate.model_validate(normalized)
    for bad in (-1, True, False, 1.5, "5"):
        with pytest.raises(ValidationError):
            validate_target({"model_id": 11, "max_running_requests": bad})


def test_route_targets_update_cli_supports_max_running_requests_and_rejects_conflicts() -> (
    None
):
    svc = _RoutePluginService()
    for bad_args in (
        ["--model-id", "11", "--provider-id", "21"],
        ["--overridden-model-name", "gpt-4o", "--clear-overridden-model-name"],
        ["--max-running-requests", "5", "--clear-max-running-requests"],
        ["--plugins-json", "{}"],
    ):
        code, res, _ = _run_cli(
            ["route-targets", "update", "9", *bad_args, "--yes"], svc.handler
        )
        assert code == 2
        assert svc.calls == []

    # Invalid negative max_running_requests fails before network calls.
    code, res, _ = _run_cli(
        ["route-targets", "update", "9", "--max-running-requests", "-1", "--yes"],
        svc.handler,
    )
    assert code == 2
    assert svc.calls == []

    # Update max_running_requests to 12.
    code, res, _ = _run_cli(
        ["route-targets", "update", "9", "--max-running-requests", "12", "--yes"],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["resource"]["max_running_requests"] == 12
    assert res["data"]["verification"]["configuration"] == "matched"

    # Set max_running_requests to 0.
    code, res, _ = _run_cli(
        ["route-targets", "update", "9", "--max-running-requests", "0", "--yes"],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["resource"]["max_running_requests"] == 0

    # Clear max_running_requests.
    code, res, _ = _run_cli(
        ["route-targets", "update", "9", "--clear-max-running-requests", "--yes"],
        svc.handler,
    )
    assert code == 0, res
    assert "max_running_requests" not in res["data"]["resource"]


def test_route_target_update_fails_readback_if_server_drops_max_running_requests() -> (
    None
):
    svc = _RoutePluginService()
    svc.drop_max_running_requests = True
    code, res, _ = _run_cli(
        ["route-targets", "update", "9", "--max-running-requests", "8", "--yes"],
        svc.handler,
    )
    assert code != 0
    assert res["errors"][0]["code"] == "write_observation_failed"


def test_route_target_switching_model_and_provider_and_rejecting_decision_provider() -> (
    None
):
    svc = _RoutePluginService()
    svc.targets[9]["overridden_model_name"] = "qwen-local:lora1"

    # Switching model_id -> provider_id without --overridden-model-name clears stale LoRA and rejects.
    code, res, _ = _run_cli(
        ["route-targets", "update", "9", "--provider-id", "21", "--yes"],
        svc.handler,
    )
    assert code == 2
    assert "overridden_model_name" in res["summary"]
    assert all(req.method == "GET" for req in svc.calls)

    # Reject decision-service provider before PUT.
    svc.calls.clear()
    code, res, _ = _run_cli(
        [
            "route-targets",
            "update",
            "9",
            "--provider-id",
            "22",
            "--overridden-model-name",
            "jev-latest",
            "--yes",
        ],
        svc.handler,
    )
    assert code == 2
    assert (
        res["errors"][0]["details"]["reason"] == "provider_decision_service_unsupported"
    )
    assert all(req.method == "GET" for req in svc.calls)

    # Dry-run switch model_id -> provider_id shows model_id, provider_id, overridden_model_name.
    svc.calls.clear()
    code, res, _ = _run_cli(
        [
            "route-targets",
            "update",
            "9",
            "--provider-id",
            "21",
            "--overridden-model-name",
            "gpt-4o",
            "--dry-run",
        ],
        svc.handler,
    )
    assert code == 0, res
    assert sorted(res["data"]["changed_fields"]) == [
        "model_id",
        "overridden_model_name",
        "provider_id",
    ]
    assert all(req.method == "GET" for req in svc.calls)
    # Single parent route GET even with org header.
    svc.calls.clear()
    code, res, _ = _run_cli(
        [
            "route-targets",
            "update",
            "9",
            "--provider-id",
            "21",
            "--overridden-model-name",
            "gpt-4o",
            "--yes",
        ],
        svc.handler,
        organization_id="1",
    )
    assert code == 0, res
    # Preflight reads /v2/model-routes/7 once, recheck reads /v2/model-routes/7 once.
    route_gets = [
        req
        for req in svc.calls
        if req.method == "GET" and req.url.path == "/v2/model-routes/7"
    ]
    assert len(route_gets) == 2
    assert res["data"]["resource"]["provider_id"] == 21
    assert "model_id" not in res["data"]["resource"]
    assert res["data"]["resource"]["overridden_model_name"] == "gpt-4o"

    # Switch provider_id -> model_id clears stale provider overridden_model_name cleanly.
    svc.calls.clear()
    code, res, _ = _run_cli(
        ["route-targets", "update", "9", "--model-id", "12", "--dry-run"],
        svc.handler,
    )
    assert code == 0, res
    assert sorted(res["data"]["changed_fields"]) == [
        "model_id",
        "overridden_model_name",
        "provider_id",
    ]

    code, res, _ = _run_cli(
        ["route-targets", "update", "9", "--model-id", "12", "--yes"],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["resource"]["model_id"] == 12
    assert "provider_id" not in res["data"]["resource"]
    assert "overridden_model_name" not in res["data"]["resource"]


def test_reserved_meta_keys_and_unsupported_plugins_rejected_before_network() -> None:
    svc = _RoutePluginService()
    for key in sorted(RESERVED_ROUTE_PLUGIN_META_KEYS):
        code, res, _ = _run_cli(
            [
                "routes",
                "create",
                "--name",
                "r1",
                "--meta-json",
                json.dumps({key: {}}),
                "--yes",
            ],
            svc.handler,
        )
        assert code == 2
        assert (
            res["errors"][0]["details"]["reason"] == "route_meta_reserved_plugin_keys"
        )
        assert key in res["errors"][0]["details"]["fields"]

        code, res, _ = _run_cli(
            ["routes", "update", "7", "--meta-json", json.dumps({key: "x"}), "--yes"],
            svc.handler,
        )
        assert code == 2
        assert (
            res["errors"][0]["details"]["reason"] == "route_meta_reserved_plugin_keys"
        )

    for bad_plugin in ("fallback", "unknown-plugin"):
        code, res, _ = _run_cli(
            [
                "routes",
                "update",
                "7",
                "--plugins-json",
                json.dumps({bad_plugin: {}}),
                "--yes",
            ],
            svc.handler,
        )
        assert code == 2
        assert res["errors"][0]["details"]["reason"] == "route_plugin_unsupported"

    # Null plugin rejected on create.
    code, res, _ = _run_cli(
        [
            "routes",
            "create",
            "--name",
            "r1",
            "--plugins-json",
            '{"least-load": null}',
            "--yes",
        ],
        svc.handler,
    )
    assert code == 2
    assert res["errors"][0]["details"]["reason"] == "route_plugin_null_on_create"
    assert svc.calls == []


def test_plugin_normalization_matches_upstream_231_schemas_and_rejects_bad_fields() -> (
    None
):
    assert SUPPORTED_ROUTE_PLUGINS == (
        "lb",
        "least-load",
        "session-affinity",
        "decision-service",
    )

    normalized = validate_route_plugins(
        {
            "lb": {"health": {"unhealthy_threshold": 3}},
            "least-load": {"weight": 0.5},
            "session-affinity": {
                "sessionKeys": [
                    {"header": "x-session"},
                    {"bodyKey": "prompt_cache_key"},
                ],
                "weight": 2,
            },
            "decision-service": {
                "providerId": 22,
                "decisionModel": " jev-latest ",
                "modelSelection": {
                    "instructions": None,
                    "criteria": {"m1": "reasoning"},
                },
                "weight": 1.5,
            },
        },
        allow_null=False,
    )

    assert (
        normalized["lb"] == LBPolicyConfig.model_validate(normalized["lb"]).model_dump()
    )
    assert normalized["least-load"] == {
        **LeastLoadConfig.model_validate(normalized["least-load"]).model_dump(
            exclude={"weight"}
        ),
        "weight": 0.5,
    }
    sa_dump = SessionAffinityConfig.model_validate(
        normalized["session-affinity"]
    ).model_dump(exclude={"weight"})
    assert normalized["session-affinity"]["enableOnPathSuffix"] is None
    assert sa_dump["enableOnPathSuffix"] is None
    assert normalized["decision-service"] == {
        **DecisionServiceRouteConfig.model_validate(
            normalized["decision-service"]
        ).model_dump(exclude={"weight"}, exclude_none=True),
        "weight": 1.5,
    }

    bad_payloads = [
        {"lb": {"extra": 1}},
        {"lb": {"health": {"extra": 1}}},
        {"lb": {"health": {"unhealthy_threshold": 0}}},
        {"lb": {"health": {"fail_open": "yes"}}},
        {"lb": {"reject": {"status": 399}}},
        {"lb": {"reject": {"status": True}}},
        {"lb": {"reject": {"message": "x" * 256}}},
        {"lb": {"max_body_bytes": 0}},
        {"least-load": {"weight": 0}},
        {"least-load": {"weight": True}},
        {"least-load": {"unknown": 1}},
        {"session-affinity": {"sessionKeys": []}},
        {"session-affinity": {"sessionKeys": [{"header": "a", "bodyKey": "b"}]}},
        {"session-affinity": {"sessionKeys": [{"header": "   "}]}},
        {
            "session-affinity": {
                "sessionKeys": [{"header": "a"}],
                "enableOnPathSuffix": [""],
            }
        },
        {"decision-service": {"decisionModel": "m"}},
        {"decision-service": {"providerId": 1, "modelId": 2, "decisionModel": "m"}},
        {"decision-service": {"providerId": 1, "decisionModel": "   "}},
        {
            "decision-service": {
                "providerId": 1,
                "decisionModel": "m",
                "modelSelection": {"criteria": {}},
            }
        },
        {
            "decision-service": {
                "providerId": 1,
                "decisionModel": "m",
                "modelSelection": {"criteria": {"m1": "  "}},
            }
        },
    ]
    for bad in bad_payloads:
        with pytest.raises(ValidationError):
            validate_route_plugins(bad, allow_null=True)


def test_derive_expected_lb_mode_cases() -> None:
    assert _derive_expected_lb_mode([], {"least-load": {"enabled": True}}) is None
    assert (
        _derive_expected_lb_mode(
            [{"weight": 1, "fallback_status_codes": ["5xx"]}],
            {"least-load": {"enabled": True}},
        )
        is None
    )
    assert _derive_expected_lb_mode([{"weight": 0}], {}) is None
    assert (
        _derive_expected_lb_mode([{"weight": 0}], {"least-load": {"enabled": False}})
        is None
    )
    assert (
        _derive_expected_lb_mode(
            [{"weight": 0}],
            {
                "decision-service": {
                    "enabled": True,
                    "providerId": 1,
                    "decisionModel": "m",
                }
            },
        )
        is None
    )
    assert (
        _derive_expected_lb_mode(
            [{"weight": 0}],
            {
                "decision-service": {
                    "enabled": True,
                    "providerId": 1,
                    "decisionModel": "m",
                    "modelSelection": {"criteria": {"a": "b"}},
                }
            },
        )
        == "scoring"
    )
    assert (
        _derive_expected_lb_mode(
            [{"weight": 0}], {"session-affinity": {"enabled": True}}
        )
        == "scoring"
    )
    assert _derive_expected_lb_mode([{"weight": 1}, {"weight": 2}], {}) == "weighted"
    assert _derive_expected_lb_mode([{"weight": 1}, {"weight": 0}], {}) == "invalid"


def test_routes_create_and_update_plugins_and_lb_readback_guard(tmp_path: Path) -> None:
    svc = _RoutePluginService()

    # 1. Creating a route with lb plugin fails preflight because new routes have 0 targets.
    code, res, _ = _run_cli(
        [
            "routes",
            "create",
            "--name",
            "lb-first",
            "--plugins-json",
            '{"lb": {}}',
            "--yes",
        ],
        svc.handler,
    )
    assert code == 2
    assert (
        res["errors"][0]["details"]["reason"] == "route_lb_plugin_readback_unavailable"
    )
    assert svc.calls == []

    # 2. Creating a route with least-load + decision-service succeeds and writes receipt.
    receipt = tmp_path / "route-create.json"
    code, res, _ = _run_cli(
        [
            "routes",
            "create",
            "--name",
            "smart-route",
            "--plugins-json",
            json.dumps(
                {
                    "least-load": {"weight": 1},
                    "decision-service": {
                        "providerId": 22,
                        "decisionModel": "jev-latest",
                        "modelSelection": {"criteria": {"m1": "best"}},
                    },
                }
            ),
            "--result-file",
            str(receipt),
            "--yes",
        ],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["observation"]["status"] == "verified"
    assert res["data"]["resource"]["plugins"]["least-load"] == {
        "enabled": True,
        "weight": 1.0,
    }
    assert receipt.is_file()

    # 3. Updating route 7 (unweighted target) with ONLY lb fails preflight.
    svc.calls.clear()
    code, res, _ = _run_cli(
        [
            "routes",
            "update",
            "7",
            "--plugins-json",
            '{"lb": {"enabled": true}}',
            "--yes",
        ],
        svc.handler,
    )
    assert code == 2
    assert (
        res["errors"][0]["details"]["reason"] == "route_lb_plugin_readback_unavailable"
    )
    assert all(req.method == "GET" for req in svc.calls)

    # 4. Dry-run and write updating route 7 with lb + least-load derives lb_mode=scoring.
    plugins_patch = {
        "lb": {"health": {"unhealthy_threshold": 2}},
        "least-load": {"weight": 2},
    }
    code, res, _ = _run_cli(
        [
            "routes",
            "update",
            "7",
            "--plugins-json",
            json.dumps(plugins_patch),
            "--dry-run",
        ],
        svc.handler,
    )
    assert code == 0, res
    assert sorted(res["data"]["changed_fields"]) == ["lb_mode", "plugins"]
    assert res["data"]["after"]["lb_mode"] == "scoring"
    assert res["data"]["after"]["plugins"]["lb"]["mode"] == "scoring"

    code, res, _ = _run_cli(
        ["routes", "update", "7", "--plugins-json", json.dumps(plugins_patch), "--yes"],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["observation"]["status"] == "verified"
    assert res["data"]["resource"]["lb_mode"] == "scoring"
    assert res["data"]["resource"]["plugins"]["lb"]["mode"] == "scoring"

    # 5. Re-applying normalized equivalent lb config shows no diff in --dry-run.
    code, res, _ = _run_cli(
        [
            "routes",
            "update",
            "7",
            "--plugins-json",
            '{"lb": {"health": {"unhealthy_threshold": 2}}}',
            "--dry-run",
        ],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["has_changes"] is False

    # 6. Clearing least-load drops scoring -> lb_mode becomes None and lb section is omitted.
    code, res, _ = _run_cli(
        ["routes", "update", "7", "--plugins-json", '{"least-load": null}', "--yes"],
        svc.handler,
    )
    assert code == 0, res
    assert "lb_mode" not in res["data"]["resource"]
    assert "plugins" not in res["data"]["resource"]

    # 7. Recheck detects plugin drift between preflight and recheck.
    svc.route_reads = 0
    svc.drift_plugins_on_second_read = True
    code, res, _ = _run_cli(
        [
            "routes",
            "update",
            "7",
            "--plugins-json",
            '{"least-load": {"enabled": true}}',
            "--yes",
        ],
        svc.handler,
    )
    assert code != 0
    assert all(req.method == "GET" for req in svc.calls[-2:])

    # 8. Observation failure when server drops plugins on PUT.
    svc.drift_plugins_on_second_read = False
    svc.drop_plugins_on_write = True
    code, res, _ = _run_cli(
        [
            "routes",
            "update",
            "7",
            "--plugins-json",
            '{"least-load": {"enabled": true}}',
            "--yes",
        ],
        svc.handler,
    )
    assert code != 0
    assert res["errors"][0]["code"] == "write_observation_failed"


def test_session_affinity_plugin_lifecycle_and_dry_run() -> None:
    svc = _RoutePluginService()
    payload = {
        "session-affinity": {
            "sessionKeys": [{"header": "session-id"}, {"bodyKey": "prompt_cache_key"}],
            "enableOnPathSuffix": ["/responses"],
            "weight": 1,
        }
    }
    code, res, _ = _run_cli(
        ["routes", "update", "7", "--plugins-json", json.dumps(payload), "--dry-run"],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["after"]["plugins"]["session-affinity"]["sessionKeys"] == [
        {"header": "session-id"},
        {"bodyKey": "prompt_cache_key"},
    ]

    code, res, _ = _run_cli(
        ["routes", "update", "7", "--plugins-json", json.dumps(payload), "--yes"],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["observation"]["status"] == "verified"
    assert (
        res["data"]["resource"]["plugins"]["session-affinity"]["sessionKeys"][0][
            "header"
        ]
        == "session-id"
    )

    code, res, _ = _run_cli(["routes", "get", "7"], svc.handler)
    assert code == 0, res
    assert "session-affinity" in res["data"]["resource"]["plugins"]


def test_session_affinity_create_route_readback() -> None:
    svc = _RoutePluginService()
    created = create_route(
        SimpleNamespace(
            http_client=SimpleNamespace(
                get_httpx_client=lambda: httpx.Client(
                    base_url="http://test-server",
                    transport=httpx.MockTransport(svc.handler),
                )
            )
        ),
        name="sa-route",
        plugins={"session-affinity": {"sessionKeys": [{"header": "x-sess"}]}},
        yes=True,
    )
    assert created["observation"]["status"] == "verified"
    assert (
        created["resource"]["plugins"]["session-affinity"]["sessionKeys"][0]["header"]
        == "x-sess"
    )


def test_pretty_inventory_renders_lb_mode_plugins_and_max_running_requests() -> None:
    # routes get with lb_mode and plugins
    get_out = StringIO()
    emit(
        {
            "ok": True,
            "summary": "Retrieved route 7.",
            "data": {
                "resource": {
                    "id": 7,
                    "name": "chat",
                    "lb_mode": "scoring",
                    "plugins": {
                        "lb": {"mode": "scoring"},
                        "least-load": {"enabled": True},
                    },
                }
            },
            "warnings": [],
            "errors": [],
            "meta": {"command": "gpustackctl routes get"},
        },
        pretty=True,
        stream=get_out,
    )
    assert "lb_mode: scoring" in get_out.getvalue()
    assert "plugins:" in get_out.getvalue()
    assert "least-load" in get_out.getvalue()

    # routes list includes LB_MODE only when non-empty
    list_with_mode = StringIO()
    emit(
        {
            "ok": True,
            "summary": "Listed 1 route(s).",
            "data": {
                "items": [
                    {
                        "id": 7,
                        "name": "chat",
                        "effective_name": "chat",
                        "targets": 1,
                        "ready_targets": 1,
                        "lb_mode": "scoring",
                    }
                ]
            },
            "warnings": [],
            "errors": [],
            "meta": {"command": "gpustackctl routes list"},
        },
        pretty=True,
        stream=list_with_mode,
    )
    assert "LB_MODE" in list_with_mode.getvalue()
    assert "scoring" in list_with_mode.getvalue()

    list_without_mode = StringIO()
    emit(
        {
            "ok": True,
            "summary": "Listed 1 route(s).",
            "data": {
                "items": [
                    {
                        "id": 7,
                        "name": "chat",
                        "effective_name": "chat",
                        "targets": 1,
                        "ready_targets": 1,
                    }
                ]
            },
            "warnings": [],
            "errors": [],
            "meta": {"command": "gpustackctl routes list"},
        },
        pretty=True,
        stream=list_without_mode,
    )
    assert "LB_MODE" not in list_without_mode.getvalue()

    # route-targets list includes MAX_RUNNING_REQUESTS when present
    targets_with_cap = StringIO()
    emit(
        {
            "ok": True,
            "summary": "Listed route targets.",
            "data": {
                "items": [
                    {
                        "id": 9,
                        "name": "chat-abc",
                        "state": "active",
                        "route_id": 7,
                        "weight": 0,
                        "max_running_requests": 8,
                    }
                ]
            },
            "warnings": [],
            "errors": [],
            "meta": {"command": "gpustackctl route-targets list"},
        },
        pretty=True,
        stream=targets_with_cap,
    )
    assert "MAX_RUNNING_REQUESTS" in targets_with_cap.getvalue()
    assert "8" in targets_with_cap.getvalue()

    targets_without_cap = StringIO()
    emit(
        {
            "ok": True,
            "summary": "Listed route targets.",
            "data": {
                "items": [
                    {
                        "id": 9,
                        "name": "chat-abc",
                        "state": "active",
                        "route_id": 7,
                        "weight": 0,
                    }
                ]
            },
            "warnings": [],
            "errors": [],
            "meta": {"command": "gpustackctl route-targets list"},
        },
        pretty=True,
        stream=targets_without_cap,
    )
    assert "MAX_RUNNING_REQUESTS" not in targets_without_cap.getvalue()


def test_clearing_lb_plugin_keeps_lb_mode_on_weighted_route() -> None:
    svc = _RoutePluginService()
    svc.targets[9]["weight"] = 10
    svc.routes[7]["_stored_plugins"] = {
        "lb": {
            "enabled": True,
            "health": {
                "fail_open": None,
                "unhealthy_threshold": 2,
                "cooldown_ms": None,
                "ramp_ms": None,
            },
            "reject": {
                "status": 503,
                "message": "no healthy model instance available",
            },
            "max_body_bytes": None,
        }
    }
    code, res, _ = _run_cli(
        ["routes", "update", "7", "--plugins-json", '{"lb": null}', "--yes"],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["observation"]["status"] == "verified"
    assert res["data"]["resource"]["lb_mode"] == "weighted"
    assert res["data"]["resource"]["plugins"] == {"lb": {"mode": "weighted"}}


def test_update_route_rejects_unowned_or_broken_target_and_checks_schema() -> None:
    svc = _RoutePluginService()
    code, res, _ = _run_cli(
        [
            "routes",
            "update",
            "7",
            "--targets-json",
            '[{"model_id": 11, "max_running_requests": 5}]',
            "--yes",
        ],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["resource"]["target_items"][0]["max_running_requests"] == 5

    # Updating weight=10 on targets changes lb_mode to weighted without touching plugins.
    code, res, _ = _run_cli(
        [
            "routes",
            "update",
            "7",
            "--targets-json",
            '[{"model_id": 11, "weight": 10, "max_running_requests": 3}]',
            "--yes",
        ],
        svc.handler,
    )
    assert code == 0, res
    assert res["data"]["resource"]["lb_mode"] == "weighted"
    assert res["data"]["resource"]["plugins"] == {"lb": {"mode": "weighted"}}

    # Reject target ID not owned by route 7 before PUT.
    svc.calls.clear()
    code, res, _ = _run_cli(
        [
            "routes",
            "update",
            "7",
            "--targets-json",
            '[{"id": 999, "model_id": 11, "weight": 1}]',
            "--yes",
        ],
        svc.handler,
    )
    assert code == 2
    assert all(req.method == "GET" for req in svc.calls)
    assert update_route is not None
    assert update_target is not None


def test_clear_overridden_model_name_and_decision_model_id_and_pretty_create() -> None:
    svc = _RoutePluginService()
    svc.targets[9]["overridden_model_name"] = "qwen-local:lora1"

    # Clear LoRA overridden_model_name on local model target.
    code, res, _ = _run_cli(
        ["route-targets", "update", "9", "--clear-overridden-model-name", "--yes"],
        svc.handler,
    )
    assert code == 0, res
    assert "overridden_model_name" not in res["data"]["resource"]

    # Switch to provider 21 and then verify --clear-overridden-model-name is rejected.
    code, res, _ = _run_cli(
        [
            "route-targets",
            "update",
            "9",
            "--provider-id",
            "21",
            "--overridden-model-name",
            "gpt-4o",
            "--yes",
        ],
        svc.handler,
    )
    assert code == 0, res
    svc.calls.clear()
    code, res, _ = _run_cli(
        ["route-targets", "update", "9", "--clear-overridden-model-name", "--yes"],
        svc.handler,
    )
    assert code == 2
    assert "overridden_model_name" in res["summary"]
    assert all(req.method == "GET" for req in svc.calls)

    # Reject unknown provider model before PUT.
    svc.calls.clear()
    code, res, _ = _run_cli(
        [
            "route-targets",
            "update",
            "9",
            "--overridden-model-name",
            "nonexistent-model",
            "--yes",
        ],
        svc.handler,
    )
    assert code == 2
    assert all(req.method == "GET" for req in svc.calls)

    # Create route with decision-service using local modelId and render --pretty.
    code, text, err = _run_cli(
        [
            "routes",
            "create",
            "--name",
            "decision-local",
            "--plugins-json",
            json.dumps(
                {
                    "decision-service": {
                        "modelId": 12,
                        "decisionModel": "qwen-v2",
                        "modelSelection": {
                            "instructions": "Route coding prompts to specialist.",
                            "criteria": {"qwen-local": "general"},
                        },
                    }
                }
            ),
            "--yes",
        ],
        svc.handler,
        pretty=True,
    )
    assert code == 0, err
    assert "Created and verified route decision-local." in text
    assert "plugins:" in text
    assert "decision-service" in text
