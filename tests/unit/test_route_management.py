from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import httpx

from gpustack_ctl.core.errors import APIError, ValidationError
from gpustack_ctl.output import emit
from gpustack_ctl.resources.route_management import (
    _validate_fields,
    create_route,
    get_route,
    list_routes,
    update_route,
)


class _HTTP:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def get(self, path: str, **kwargs: object) -> SimpleNamespace:
        self.calls.append((path, kwargs))
        params = kwargs.get("params") or {}
        page = params.get("page", 1)
        if path == "/v2/model-routes" and page == 1:
            payload = {
                "items": [
                    {
                        "id": 1,
                        "name": "chat",
                        "effective_name": "team/chat",
                        "targets": 2,
                        "ready_targets": 1,
                    }
                ],
                "pagination": {"totalPage": 2},
            }
        elif path == "/v2/model-routes" and page == 2:
            payload = {
                "items": [{"id": 2, "name": "batch", "targets": 0, "ready_targets": 0}],
                "pagination": {"totalPage": 2},
            }
        elif path == "/v2/model-routes/1":
            payload = {"id": 1, "name": "chat"}
        else:
            return SimpleNamespace(status_code=404, text="not found", json=lambda: {})
        return SimpleNamespace(
            status_code=200, text=json.dumps(payload), json=lambda: payload
        )


class _Client:
    def __init__(self) -> None:
        self.http_client = SimpleNamespace(get_httpx_client=lambda: _HTTP())


class RouteManagementTests(unittest.TestCase):
    def test_route_name_matches_upstream_boundary(self) -> None:
        for name in ("chat", "team.chat", "team:chat", "team-chat_2"):
            _validate_fields({"name": name})

        for name in ("a.", "a:", "a-", "a_", "a/b"):
            with self.subTest(name=name), self.assertRaises(ValidationError):
                _validate_fields({"name": name})

    def test_list_routes_reads_all_pages_and_projects_summary(self) -> None:
        client = _Client()
        result = list_routes(client)
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["items"][0]["effective_name"], "team/chat")

    def test_get_route_uses_explicit_id(self) -> None:
        client = _Client()
        route = get_route(client, route_id=1)
        self.assertEqual(route["id"], 1)

    def test_get_route_rejects_non_positive_id(self) -> None:
        with self.assertRaises(ValueError):
            get_route(_Client(), route_id=0)

    def test_route_table_has_stable_columns_and_json_keeps_values(self) -> None:
        payload = {
            "ok": True,
            "summary": "Listed 1 route(s).",
            "data": {
                "items": [
                    {
                        "id": 1,
                        "name": "chat",
                        "effective_name": "team/chat",
                        "targets": 2,
                        "ready_targets": 1,
                    }
                ]
            },
            "warnings": [],
            "errors": [],
            "meta": {"command": "gpustackctl routes list"},
        }
        table = io.StringIO()
        emit(payload, pretty=True, stream=table)
        self.assertIn("ID", table.getvalue())
        self.assertIn("EFFECTIVE_NAME", table.getvalue())
        self.assertIn("team/chat", table.getvalue())
        output = io.StringIO()
        emit(payload, stream=output)
        self.assertEqual(
            json.loads(output.getvalue())["data"]["items"][0]["effective_name"],
            "team/chat",
        )

    def test_create_route_handles_omitted_empty_meta_from_server(self) -> None:
        stored: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path == "/v2/model-routes":
                body = json.loads(request.content)
                # GPUStack 2.3.0 converts empty meta to None and omits None fields.
                stored.clear()
                stored.update({"id": 7, "name": body["name"], "owner_principal_id": 1})
                if body.get("meta"):
                    stored["meta"] = body["meta"]
                return httpx.Response(200, json=dict(stored))
            if request.method == "GET" and request.url.path == "/v2/model-routes/7":
                return httpx.Response(200, json=dict(stored))
            return httpx.Response(404)

        with httpx.Client(
            base_url="https://gpu.example", transport=httpx.MockTransport(handler)
        ) as transport:
            client = SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport)
            )
            result = create_route(client, name="chat", meta={}, yes=True)
        self.assertEqual(result["phase"], "complete")
        self.assertEqual(result["observation"]["status"], "verified")

        def broken_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(
                    200, json={"id": 8, "name": "chat", "owner_principal_id": 1}
                )
            return httpx.Response(
                200, json={"id": 8, "name": "chat", "owner_principal_id": 1}
            )

        with httpx.Client(
            base_url="https://gpu.example",
            transport=httpx.MockTransport(broken_handler),
        ) as transport:
            client = SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport)
            )
            with self.assertRaises(APIError) as caught:
                create_route(client, name="chat", meta={"env": "prod"}, yes=True)
        self.assertEqual(caught.exception.code, "write_observation_failed")

    def test_update_route_compares_fallback_status_codes_order_insensitively(
        self,
    ) -> None:
        route = {"id": 7, "name": "chat", "description": "old", "owner_principal_id": 1}
        targets = [
            {
                "id": 9,
                "route_id": 7,
                "model_id": 11,
                "provider_id": None,
                "overridden_model_name": None,
                "weight": 1,
                "fallback_status_codes": ["5xx", "4xx"],
            }
        ]
        target_reads = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal target_reads
            path = request.url.path
            if path == "/v2/model-routes/7":
                if request.method == "PUT":
                    body = json.loads(request.content)
                    route["description"] = body.get("description", route["description"])
                    if "targets" in body:
                        # Server serializes list(set(v)) in arbitrary hash order.
                        targets[0]["fallback_status_codes"] = ["5xx", "4xx"]
                    return httpx.Response(200, json=route)
                return httpx.Response(200, json=route)
            if path == "/v2/model-route-targets":
                target_reads += 1
                items = [
                    {
                        **targets[0],
                        "fallback_status_codes": (
                            ["4xx", "5xx"] if target_reads == 2 else ["5xx", "4xx"]
                        ),
                    }
                ]
                return httpx.Response(
                    200,
                    json={
                        "items": items,
                        "pagination": {"totalPage": 1, "total": len(items)},
                    },
                )
            if path == "/v2/models/11":
                return httpx.Response(200, json={"id": 11, "owner_principal_id": 1})
            return httpx.Response(404)

        with httpx.Client(
            base_url="https://gpu.example", transport=httpx.MockTransport(handler)
        ) as transport:
            client = SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport)
            )
            result = update_route(
                client,
                route_id=7,
                targets=[
                    {
                        "id": 9,
                        "model_id": 11,
                        "weight": 1,
                        "fallback_status_codes": ["4xx", "5xx"],
                    }
                ],
                yes=True,
            )
        self.assertEqual(result["observation"]["status"], "verified")
