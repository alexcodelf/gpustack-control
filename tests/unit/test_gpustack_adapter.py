from __future__ import annotations

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter, adapt_client
from gpustack_ctl.core.errors import APIError, DependencyError, ValidationError


class GPUStackAdapterTests(unittest.TestCase):
    def test_sdk_object_pagination_and_later_page_failure(self) -> None:
        pages = [
            SimpleNamespace(items=[{"id": 1}], pagination=SimpleNamespace(totalPage=2)),
            SimpleNamespace(items=[{"id": 2}], pagination=SimpleNamespace(totalPage=2)),
        ]
        collection = SimpleNamespace(list=Mock(side_effect=pages))
        adapter = adapt_client(SimpleNamespace(models=collection))
        self.assertEqual(
            adapter.list_items("models", resource_name="models", paginate=True),
            [{"id": 1}, {"id": 2}],
        )
        collection.list = Mock(
            side_effect=[pages[0], ConnectionResetError("connection reset")]
        )
        with self.assertRaises(APIError):
            adapter.list_items("models", resource_name="models", paginate=True)

    def test_write_errors_do_not_retry_another_path(self) -> None:
        for method in ("POST", "PUT", "DELETE"):
            for status in (404, 409, 503):
                with self.subTest(method=method, status=status):
                    transport = SimpleNamespace(
                        request=Mock(
                            return_value=FakeHTTPResponse(
                                payload={}, status_code=status
                            )
                        )
                    )
                    adapter = adapt_client(
                        SimpleNamespace(http_client=MethodOnlyHTTPClient(transport))
                    )
                    with self.assertRaises(APIError):
                        adapter.request(method, "/v2/routes/9")
                    transport.request.assert_called_once_with(method, "/v2/routes/9")

    def test_sdk_internal_type_error_is_not_retried(self) -> None:
        collection = SimpleNamespace(list=Mock(side_effect=TypeError("internal bug")))
        with self.assertRaises(TypeError):
            adapt_client(SimpleNamespace(models=collection)).list_items(
                "models", resource_name="models"
            )
        self.assertEqual(collection.list.call_count, 1)

    def test_adapt_client_is_idempotent(self) -> None:
        adapter = GPUStackAdapter(object())

        self.assertIs(adapt_client(adapter), adapter)

    def test_list_items_paginates_collection_payloads(self) -> None:
        client = type("FakeClient", (), {})()
        client.models = PaginatedCollection(
            pages={
                1: {
                    "items": [{"id": 1, "name": "one"}],
                    "pagination": {"page": 1, "perPage": 1, "total": 2, "totalPage": 2},
                },
                2: {
                    "items": [{"id": 2, "name": "two"}],
                    "pagination": {"page": 2, "perPage": 1, "total": 2, "totalPage": 2},
                },
            }
        )

        items = adapt_client(client).list_items(
            "models", resource_name="models", paginate=True
        )

        self.assertEqual([item["id"] for item in items], [1, 2])

    def test_list_items_json_reads_raw_paginated_response(self) -> None:
        client = type("FakeClient", (), {})()
        httpx = FallbackHTTPXClient(
            responses={
                (
                    "/v2/models",
                    (("page", 1), ("perPage", 200), ("search", "qwen")),
                ): {
                    "items": [{"id": 1, "new_server_field": True}],
                    "pagination": {"page": 1, "totalPage": 2},
                },
                (
                    "/v2/models",
                    (("page", 2), ("perPage", 200), ("search", "qwen")),
                ): {
                    "items": [{"id": 2, "new_server_field": False}],
                    "pagination": {"page": 2, "totalPage": 2},
                },
            }
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        items = adapt_client(client).list_items_json(
            "models",
            resource_name="models",
            params={"search": "qwen"},
            paginate=True,
        )

        self.assertEqual(
            items,
            [
                {"id": 1, "new_server_field": True},
                {"id": 2, "new_server_field": False},
            ],
        )

    def test_list_items_json_falls_back_to_sdk_when_http_is_unavailable(self) -> None:
        client = type("FakeClient", (), {})()
        client.models = PaginatedCollection(
            pages={1: {"items": [{"id": 1, "name": "qwen"}]}}
        )

        items = adapt_client(client).list_items_json("models", resource_name="models")

        self.assertEqual(items, [{"id": 1, "name": "qwen"}])

    def test_list_items_preserves_filters_when_use_cache_kwarg_is_unsupported(
        self,
    ) -> None:
        client = type("FakeClient", (), {})()
        client.models = ParamsOnlyCollection()

        items = adapt_client(client).list_items(
            "models",
            resource_name="models",
            params={"route_id": 401},
        )

        self.assertEqual(items, [{"id": 1, "route_id": 401}])
        self.assertEqual(client.models.calls, [{"route_id": 401}])

    def test_list_items_does_not_retry_unfiltered_when_filtered_list_is_unsupported(
        self,
    ) -> None:
        client = type("FakeClient", (), {})()
        client.models = UnfilteredOnlyCollection()

        with self.assertRaises(DependencyError) as ctx:
            adapt_client(client).list_items(
                "models",
                resource_name="models",
                params={"route_id": 401},
            )

        self.assertEqual(ctx.exception.details["params"], {"route_id": 401})
        self.assertEqual(client.models.unfiltered_calls, 0)

    def test_list_items_falls_back_to_known_http_endpoint_when_collection_missing(
        self,
    ) -> None:
        client = type("FakeClient", (), {})()
        httpx = FallbackHTTPXClient(
            responses={
                ("/v2/model-route-targets", (("route_id", 401),)): {
                    "items": [{"id": 601, "route_id": 401}]
                }
            }
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        items = adapt_client(client).list_items(
            "model_route_targets",
            resource_name="model route targets",
            params={"route_id": 401},
        )

        self.assertEqual(items, [{"id": 601, "route_id": 401}])
        self.assertEqual(httpx.calls, [("/v2/model-route-targets", {"route_id": 401})])

    def test_list_items_paginates_known_http_endpoint_fallback(self) -> None:
        client = type("FakeClient", (), {})()
        httpx = FallbackHTTPXClient(
            responses={
                ("/v2/inference-backends", (("page", 1), ("perPage", 200))): {
                    "items": [{"name": "vllm"}],
                    "pagination": {"page": 1, "perPage": 200, "totalPage": 2},
                },
                ("/v2/inference-backends", (("page", 2), ("perPage", 200))): {
                    "items": [{"name": "llama-box"}],
                    "pagination": {"page": 2, "perPage": 200, "totalPage": 2},
                },
            }
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        items = adapt_client(client).list_items(
            "inference_backends",
            resource_name="inference_backends",
            paginate=True,
        )

        self.assertEqual([item["name"] for item in items], ["vllm", "llama-box"])
        self.assertEqual(
            httpx.calls,
            [
                ("/v2/inference-backends", {"page": 1, "perPage": 200}),
                ("/v2/inference-backends", {"page": 2, "perPage": 200}),
            ],
        )

    def test_list_items_preserves_unknown_missing_collection_error(self) -> None:
        client = type("FakeClient", (), {})()
        httpx = FallbackHTTPXClient(responses={})
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(DependencyError) as ctx:
            adapt_client(client).list_items("unknowns", resource_name="unknowns")

        self.assertEqual(ctx.exception.details["missing_attribute"], "unknowns")
        self.assertEqual(httpx.calls, [])

    def test_list_items_maps_missing_known_http_endpoint_to_dependency_error(
        self,
    ) -> None:
        client = type("FakeClient", (), {})()
        httpx = FallbackHTTPXClient(responses={})
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(DependencyError) as ctx:
            adapt_client(client).list_items(
                "model_route_targets",
                resource_name="model route targets",
                params={"route_id": 401},
            )

        self.assertEqual(
            ctx.exception.details["fallback_path"], "/v2/model-route-targets"
        )
        self.assertEqual(
            ctx.exception.details["missing_attribute"], "model_route_targets"
        )

    def test_crud_on_non_http_stub_preserves_missing_collection_details(self) -> None:
        from gpustack_ctl.resources.write_workflow import write_outcome

        bare_adapter = adapt_client(SimpleNamespace())
        with self.assertRaises(DependencyError) as get_ctx:
            bare_adapter.get_item("models", 1, resource_name="model")
        self.assertEqual(get_ctx.exception.details["missing_attribute"], "models")

        for call in (
            lambda: bare_adapter.create_item(
                "models", {"name": "a"}, resource_name="model"
            ),
            lambda: bare_adapter.update_item(
                "models", 1, {"name": "a"}, resource_name="model"
            ),
            lambda: bare_adapter.delete_item("models", 1, resource_name="model"),
        ):
            with self.assertRaises(DependencyError) as write_ctx:
                call()
            self.assertEqual(write_ctx.exception.details["missing_attribute"], "models")
            self.assertEqual(write_outcome(write_ctx.exception), "not_sent")

        partial_adapter = adapt_client(SimpleNamespace(models=SimpleNamespace()))
        for op, call in (
            (
                "get",
                lambda: partial_adapter.get_item("models", 1, resource_name="model"),
            ),
            (
                "create",
                lambda: partial_adapter.create_item(
                    "models", {"name": "a"}, resource_name="model"
                ),
            ),
            (
                "update",
                lambda: partial_adapter.update_item(
                    "models", 1, {"name": "a"}, resource_name="model"
                ),
            ),
            (
                "delete",
                lambda: partial_adapter.delete_item("models", 1, resource_name="model"),
            ),
        ):
            with self.assertRaises(DependencyError) as method_ctx:
                call()
            self.assertEqual(
                method_ctx.exception.details["missing_method"], f"models.{op}"
            )

    def test_update_item_json_does_not_call_request_twice_without_http_transport(
        self,
    ) -> None:
        client = SimpleNamespace(http_client=MethodOnlyHTTPClient(object()))
        adapter = adapt_client(client)
        real_request = adapter.request
        request_calls = 0

        def counting_request(*args, **kwargs):
            nonlocal request_calls
            request_calls += 1
            return real_request(*args, **kwargs)

        adapter.request = counting_request
        with self.assertRaises(DependencyError) as ctx:
            adapter.update_item_json(
                "models", 9, {"name": "qwen"}, resource_name="model"
            )
        self.assertEqual(request_calls, 1)
        self.assertEqual(ctx.exception.details["missing_attribute"], "models")

    def test_get_json_falls_back_to_http_method_specific_call(self) -> None:
        client = type("FakeClient", (), {})()
        httpx = MethodOnlyHTTPXClient(payload={"items": [{"id": 1}]})
        client.http_client = MethodOnlyHTTPClient(httpx)

        payload = adapt_client(client).get_json("/clusters", params={"page": 1})

        self.assertEqual(payload["items"][0]["id"], 1)
        self.assertEqual(httpx.last_path, "/clusters")
        self.assertEqual(httpx.last_params, {"page": 1})

    def test_get_openapi_json_reads_and_caches_server_schema(self) -> None:
        client = type("FakeClient", (), {})()
        httpx = CountingHTTPXClient(payload={"openapi": "3.1.0", "paths": {}})
        client.http_client = MethodOnlyHTTPClient(httpx)
        adapter = adapt_client(client)

        self.assertEqual(adapter.get_openapi_json()["openapi"], "3.1.0")
        self.assertEqual(adapter.get_openapi_json()["openapi"], "3.1.0")
        self.assertEqual(httpx.calls, ["/openapi.json"])

    def test_get_openapi_json_uses_public_absolute_url_for_versioned_http_client(
        self,
    ) -> None:
        client = type("FakeClient", (), {})()
        client.base_url = "https://gpustack.example.com/v2/"
        httpx = CountingHTTPXClient(payload={"openapi": "3.1.0", "paths": {}})
        client.http_client = MethodOnlyHTTPClient(httpx)

        payload = adapt_client(client).get_openapi_json()

        self.assertEqual(payload["openapi"], "3.1.0")
        self.assertEqual(httpx.calls, ["https://gpustack.example.com/openapi.json"])

    def test_create_and_update_wrap_payload_for_upstream_client(self) -> None:
        client = type("FakeClient", (), {})()
        client.models = MutationCollection()
        adapter = adapt_client(client)

        created = adapter.create_item(
            "models", {"name": "qwen", "replicas": 1}, resource_name="model"
        )
        updated = adapter.update_item(
            "models",
            9,
            {"name": "qwen", "replicas": 2},
            resource_name="model",
        )

        self.assertEqual(created["replicas"], 1)
        self.assertEqual(updated["replicas"], 2)
        self.assertEqual(client.models.created_payloads[0]["name"], "qwen")
        self.assertEqual(client.models.updated_payloads[0]["replicas"], 2)

    def test_get_item_json_prefers_raw_v2_response(self) -> None:
        client = type("FakeClient", (), {})()
        response = FakeHTTPResponse(
            payload={"id": 9, "name": "qwen", "scaling_schedule": {"enabled": True}}
        )
        httpx = RecordingHTTPXClient(response=response)
        client.http_client = MethodOnlyHTTPClient(httpx)

        payload = adapt_client(client).get_item_json("models", 9, resource_name="model")

        self.assertEqual(payload["scaling_schedule"], {"enabled": True})
        self.assertEqual(httpx.last_method, "GET")
        self.assertEqual(httpx.last_path, "/v2/models/9")

    def test_update_item_json_prefers_raw_v2_response(self) -> None:
        client = type("FakeClient", (), {})()
        client.models = MutationCollection()
        response = FakeHTTPResponse(payload={"id": 9, "name": "qwen"})
        httpx = RecordingHTTPXClient(response=response)
        client.http_client = MethodOnlyHTTPClient(httpx)

        payload = adapt_client(client).update_item_json(
            "models", 9, {"name": "qwen"}, resource_name="model"
        )

        self.assertEqual(payload["name"], "qwen")
        self.assertEqual(httpx.last_method, "PUT")
        self.assertEqual(httpx.last_path, "/v2/models/9")
        self.assertEqual(httpx.last_content, '{"name": "qwen"}')
        self.assertEqual(client.models.updated_payloads, [])

    def test_update_item_json_falls_back_to_legacy_path_after_v2_not_found(
        self,
    ) -> None:
        client = type("FakeClient", (), {})()
        client.models = MutationCollection()
        httpx = SequencedHTTPXClient(
            responses=[
                FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404),
                FakeHTTPResponse(payload={"id": 9, "name": "qwen"}),
            ]
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(APIError):
            adapt_client(client).update_item_json(
                "models", 9, {"name": "qwen"}, resource_name="model"
            )
        self.assertEqual(
            [(method, path) for method, path, _ in httpx.calls],
            [("PUT", "/v2/models/9")],
        )
        self.assertEqual(client.models.updated_payloads, [])

    def test_non_model_update_does_not_fallback_after_v2_not_found(self) -> None:
        client = type("FakeClient", (), {})()
        client.routes = MutationCollection()
        httpx = SequencedHTTPXClient(
            responses=[
                FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404)
            ]
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(APIError) as ctx:
            adapt_client(client).update_item_json(
                "routes", 9, {"name": "chat"}, resource_name="route"
            )

        self.assertEqual(ctx.exception.code, "remote_not_found")
        self.assertEqual(
            [(method, path) for method, path, _ in httpx.calls],
            [("PUT", "/v2/routes/9")],
        )

    def test_api_key_post_falls_back_to_legacy_path_after_v2_not_found(self) -> None:
        client = type("FakeClient", (), {})()
        httpx = SequencedHTTPXClient(
            responses=[
                FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404),
                FakeHTTPResponse(payload={"id": 48, "value": "secret"}),
            ]
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(APIError):
            adapt_client(client).post_json("/v2/api-keys", {"name": "probe"})
        self.assertEqual(
            [(method, path) for method, path, _ in httpx.calls],
            [("POST", "/v2/api-keys")],
        )

    def test_api_key_delete_falls_back_to_legacy_path_after_v2_not_found(self) -> None:
        client = type("FakeClient", (), {})()
        httpx = SequencedHTTPXClient(
            responses=[
                FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404),
                FakeHTTPResponse(payload=None, status_code=204),
            ]
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(APIError):
            adapt_client(client).request("DELETE", "/v2/api-keys/48")
        self.assertEqual(
            [(method, path) for method, path, _ in httpx.calls],
            [("DELETE", "/v2/api-keys/48")],
        )

    def test_model_route_post_falls_back_to_legacy_path_after_v2_not_found(
        self,
    ) -> None:
        client = type("FakeClient", (), {})()
        httpx = SequencedHTTPXClient(
            responses=[
                FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404),
                FakeHTTPResponse(payload={"id": 39, "name": "chat"}),
            ]
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(APIError):
            adapt_client(client).post_json("/v2/model-routes", {"name": "chat"})
        self.assertEqual(
            [(method, path) for method, path, _ in httpx.calls],
            [("POST", "/v2/model-routes")],
        )

    def test_model_route_target_post_falls_back_to_legacy_path_after_v2_not_found(
        self,
    ) -> None:
        client = type("FakeClient", (), {})()
        httpx = SequencedHTTPXClient(
            responses=[
                FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404),
                FakeHTTPResponse(payload=[{"id": 601, "route_id": 39}]),
            ]
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(APIError):
            adapt_client(client).post_json(
                "/v2/model-routes/39/add-targets", [{"model_id": 30}]
            )
        self.assertEqual(
            [(method, path) for method, path, _ in httpx.calls],
            [
                ("POST", "/v2/model-routes/39/add-targets"),
            ],
        )

    def test_model_route_delete_falls_back_to_http_when_sdk_collection_is_missing(
        self,
    ) -> None:
        client = type("FakeClient", (), {})()
        httpx = SequencedHTTPXClient(
            responses=[
                FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404),
                FakeHTTPResponse(payload=None, status_code=204),
            ]
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(APIError):
            adapt_client(client).delete_item(
                "model_routes", 39, resource_name="model route"
            )

        self.assertEqual(
            [(method, path) for method, path, _ in httpx.calls],
            [("DELETE", "/v2/model-routes/39")],
        )

    def test_model_route_target_delete_falls_back_after_sdk_not_found(self) -> None:
        client = type("FakeClient", (), {})()
        client.model_route_targets = DeleteNotFoundCollection()
        httpx = SequencedHTTPXClient(
            responses=[
                FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404),
                FakeHTTPResponse(payload=None, status_code=204),
            ]
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(APIError):
            adapt_client(client).delete_item(
                "model_route_targets", 39, resource_name="model route target"
            )
        self.assertEqual(httpx.calls, [])

    def test_cluster_write_falls_back_to_legacy_path_after_v2_not_found(self) -> None:
        client = type("FakeClient", (), {})()
        httpx = SequencedHTTPXClient(
            responses=[
                FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404),
                FakeHTTPResponse(payload=None, status_code=204),
            ]
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(APIError):
            adapt_client(client).request("POST", "/v2/clusters/1/set-default")
        self.assertEqual(
            [(method, path) for method, path, _ in httpx.calls],
            [
                ("POST", "/v2/clusters/1/set-default"),
            ],
        )

    def test_get_item_json_falls_back_when_http_capability_is_missing(self) -> None:
        client = type("FakeClient", (), {})()
        client.models = GetCollection()
        client.http_client = MethodOnlyHTTPClient(object())

        payload = adapt_client(client).get_item_json("models", 9, resource_name="model")

        self.assertEqual(payload, {"id": 9, "name": "qwen"})

    def test_json_model_operations_fall_back_when_http_capability_is_missing(
        self,
    ) -> None:
        client = type("FakeClient", (), {})()
        client.models = MutationCollection()
        client.http_client = MethodOnlyHTTPClient(object())

        payload = adapt_client(client).update_item_json(
            "models", 9, {"name": "qwen"}, resource_name="model"
        )

        self.assertEqual(payload["name"], "qwen")
        self.assertEqual(client.models.updated_payloads[0]["name"], "qwen")

    def test_get_item_json_does_not_fall_back_after_remote_failure(self) -> None:
        client = type("FakeClient", (), {})()
        client.models = GetCollection()
        client.http_client = MethodOnlyHTTPClient(
            RequestHTTPXClient(
                response=FakeHTTPResponse(payload={"detail": "boom"}, status_code=503)
            )
        )

        with self.assertRaises(APIError) as ctx:
            adapt_client(client).get_item_json("models", 9, resource_name="model")

        self.assertEqual(ctx.exception.code, "remote_unavailable")

    def test_update_item_json_does_not_fall_back_after_remote_failure(self) -> None:
        client = type("FakeClient", (), {})()
        client.models = MutationCollection()
        client.http_client = MethodOnlyHTTPClient(
            RecordingHTTPXClient(
                response=FakeHTTPResponse(payload={"detail": "boom"}, status_code=503)
            )
        )

        with self.assertRaises(APIError) as ctx:
            adapt_client(client).update_item_json(
                "models", 9, {"name": "qwen"}, resource_name="model"
            )

        self.assertEqual(ctx.exception.code, "remote_unavailable")
        self.assertEqual(client.models.updated_payloads, [])

    def test_request_raises_api_error_for_non_success_status(self) -> None:
        client = type("FakeClient", (), {})()
        httpx = RequestHTTPXClient(
            response=FakeHTTPResponse(payload={"detail": "boom"}, status_code=503)
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(APIError) as ctx:
            adapt_client(client).get_json("/clusters")

        self.assertEqual(ctx.exception.code, "remote_unavailable")
        self.assertEqual(ctx.exception.details["status_code"], 503)
        self.assertEqual(ctx.exception.details["path"], "/clusters")

    def test_request_maps_not_found_status_to_specific_error_code(self) -> None:
        client = type("FakeClient", (), {})()
        httpx = RequestHTTPXClient(
            response=FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404)
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        with self.assertRaises(APIError) as ctx:
            adapt_client(client).get_json("/clusters/99")

        self.assertEqual(ctx.exception.code, "remote_not_found")
        self.assertEqual(ctx.exception.details["status_code"], 404)

    def test_request_sets_json_content_type_for_json_payloads(self) -> None:
        client = type("FakeClient", (), {})()
        httpx = RecordingHTTPXClient(response=FakeHTTPResponse(payload={"ok": True}))
        client.http_client = MethodOnlyHTTPClient(httpx)

        response = adapt_client(client).request(
            "PUT",
            "/v2/model-routes/1",
            json_payload={"name": "qwen"},
            headers={"X-Test": "1"},
        )

        self.assertEqual(response.json(), {"ok": True})
        self.assertEqual(httpx.last_method, "PUT")
        self.assertEqual(httpx.last_path, "/v2/model-routes/1")
        self.assertEqual(httpx.last_content, '{"name": "qwen"}')
        self.assertEqual(httpx.last_headers["Content-Type"], "application/json")
        self.assertEqual(httpx.last_headers["X-Test"], "1")

    def test_request_preserves_explicit_json_content_type_header(self) -> None:
        client = type("FakeClient", (), {})()
        httpx = RecordingHTTPXClient(response=FakeHTTPResponse(payload={"ok": True}))
        client.http_client = MethodOnlyHTTPClient(httpx)

        adapt_client(client).request(
            "POST",
            "/v2/api-keys",
            json_payload={"name": "key"},
            headers={"content-type": "application/custom+json"},
        )

        self.assertEqual(httpx.last_headers["content-type"], "application/custom+json")
        self.assertNotIn("Content-Type", httpx.last_headers)

    def test_get_item_maps_transport_errors_to_remote_unavailable(self) -> None:
        client = type("FakeClient", (), {})()
        client.models = FailingGetCollection()

        with self.assertRaises(APIError) as ctx:
            adapt_client(client).get_item("models", 9, resource_name="model")

        self.assertEqual(ctx.exception.code, "remote_unavailable")
        self.assertEqual(ctx.exception.details["collection"], "models")
        self.assertEqual(ctx.exception.details["item_id"], 9)

    def test_list_maps_sdk_validation_failure_to_unsupported_response(self) -> None:
        sdk_validation_error = type(
            "ValidationError",
            (Exception,),
            {"__module__": "pydantic_core._pydantic_core"},
        )
        collection = SimpleNamespace(
            list=Mock(side_effect=sdk_validation_error("2 validation errors"))
        )

        with self.assertRaises(APIError) as ctx:
            adapt_client(SimpleNamespace(models=collection)).list_items(
                "models", resource_name="models", paginate=True
            )

        self.assertEqual(ctx.exception.code, "unsupported_response")
        self.assertEqual(ctx.exception.details["reason"], "sdk_validation_failed")
        self.assertEqual(ctx.exception.details["exception_type"], "ValidationError")

    def test_sdk_validation_input_cannot_be_mapped_as_a_transport_failure(self) -> None:
        from pydantic import BaseModel, ValidationError

        class Record(BaseModel):
            id: int

        for value in ("not-an-integer", "timed out", "connection refused"):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError) as invalid:
                    Record.model_validate({"id": value})
                collection = SimpleNamespace(list=Mock(side_effect=invalid.exception))
                with self.assertRaises(APIError) as caught:
                    adapt_client(SimpleNamespace(models=collection)).list_items(
                        "models", resource_name="models", paginate=True
                    )

                self.assertEqual(caught.exception.code, "unsupported_response")
                self.assertEqual(
                    caught.exception.details["reason"], "sdk_validation_failed"
                )
                self.assertNotIn(value, json.dumps(caught.exception.details))
                collection.list.assert_called_once()

    def test_stream_bounded_bytes_enforces_identity_no_redirect_and_limits(
        self,
    ) -> None:
        import httpx

        recorded_calls: list[dict[str, object]] = []
        stream_state = {"yielded": 0, "closed": False}

        class TrackingStream(httpx.SyncByteStream):
            def __init__(self, chunks: list[bytes]) -> None:
                self._chunks = chunks

            def __iter__(self):
                for chunk in self._chunks:
                    stream_state["yielded"] += 1
                    yield chunk

            def close(self) -> None:
                stream_state["closed"] = True

        def handler(request: httpx.Request) -> httpx.Response:
            recorded_calls.append(
                {
                    "method": request.method,
                    "path": request.url.path,
                    "params": dict(request.url.params),
                    "accept_encoding": request.headers.get("Accept-Encoding"),
                }
            )
            mode = request.url.params.get("mode")
            if mode == "ok":
                return httpx.Response(
                    200,
                    content=b"hello world",
                    headers={"X-Log-Offset": "5", "Content-Encoding": "identity"},
                )
            if mode == "redirect":
                return httpx.Response(
                    302,
                    headers={"Location": "https://other.example/evil"},
                    content=b"redirect-secret",
                )
            if mode == "gzip":
                import gzip

                return httpx.Response(
                    200,
                    content=gzip.compress(b"compressed"),
                    headers={"Content-Encoding": "gzip"},
                )
            if mode == "content_length":
                return httpx.Response(
                    200,
                    stream=TrackingStream([b"unused"]),
                    headers={"Content-Length": "100"},
                )
            if mode == "overflow":
                return httpx.Response(
                    200,
                    stream=TrackingStream([b"1234", b"5678", b"90", b"extra"]),
                )
            raise AssertionError(mode)

        http = httpx.Client(
            base_url="https://gpustack.example/v2",
            transport=httpx.MockTransport(handler),
        )
        client = SimpleNamespace(
            base_url="https://gpustack.example",
            http_client=SimpleNamespace(get_httpx_client=lambda: http),
        )
        adapter = adapt_client(client)

        try:
            body, headers = adapter.stream_bounded_bytes(
                "/v2/model-instances/7/logs",
                params={"mode": "ok"},
                max_bytes=64,
            )
            self.assertEqual(body, b"hello world")
            self.assertEqual(headers["x-log-offset"], "5")
            self.assertEqual(recorded_calls[-1]["accept_encoding"], "identity")

            # Verify follow_redirects=False is passed explicitly to client.stream.
            real_stream = http.stream
            stream_kwargs_seen: list[dict[str, object]] = []

            def spy_stream(method, target, **kwargs):
                stream_kwargs_seen.append(dict(kwargs))
                return real_stream(method, target, **kwargs)

            http.stream = spy_stream
            try:
                with self.assertRaises(APIError) as redir_err:
                    adapter.stream_bounded_bytes(
                        "/v2/model-instances/7/logs",
                        params={"mode": "redirect"},
                        max_bytes=64,
                    )
                self.assertEqual(redir_err.exception.details["status_code"], 302)
                self.assertTrue(redir_err.exception.details["response_body_omitted"])
                self.assertFalse(stream_kwargs_seen[-1]["follow_redirects"])
            finally:
                http.stream = real_stream

            with self.assertRaises(APIError) as enc_err:
                adapter.stream_bounded_bytes(
                    "/v2/model-instances/7/logs",
                    params={"mode": "gzip"},
                    max_bytes=64,
                    encoding_error_code="log_encoding_unsupported",
                )
            self.assertEqual(enc_err.exception.code, "log_encoding_unsupported")
            self.assertEqual(enc_err.exception.details["content_encoding"], "gzip")

            with self.assertRaises(APIError) as cl_err:
                adapter.stream_bounded_bytes(
                    "/v2/model-instances/7/logs",
                    params={"mode": "content_length"},
                    max_bytes=16,
                )
            self.assertEqual(cl_err.exception.code, "log_response_too_large")
            self.assertEqual(cl_err.exception.details["content_length"], 100)
            self.assertEqual(stream_state["yielded"], 0)
            self.assertTrue(stream_state["closed"])

            stream_state["yielded"] = 0
            stream_state["closed"] = False
            with self.assertRaises(APIError) as ov_err:
                adapter.stream_bounded_bytes(
                    "/v2/model-instances/7/logs",
                    params={"mode": "overflow"},
                    max_bytes=10,
                )
            self.assertEqual(ov_err.exception.code, "log_response_too_large")
            self.assertEqual(ov_err.exception.details["bytes_read"], 10)
            self.assertEqual(stream_state["yielded"], 4)
            self.assertTrue(stream_state["closed"])

            with self.assertRaises(ValidationError):
                adapter.stream_bounded_bytes("/v2/logs", max_bytes=0)
        finally:
            http.close()

    def test_stream_bounded_bytes_maps_httpx_errors_and_supports_non_stream_fallback(
        self,
    ) -> None:
        import httpx

        def failing_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        http = httpx.Client(
            base_url="https://gpustack.example/v2",
            transport=httpx.MockTransport(failing_handler),
        )
        adapter = adapt_client(
            SimpleNamespace(
                base_url="https://gpustack.example",
                http_client=SimpleNamespace(get_httpx_client=lambda: http),
            )
        )
        try:
            with self.assertRaises(APIError) as err:
                adapter.stream_bounded_bytes("/v2/benchmarks/5/logs", max_bytes=1024)
            self.assertEqual(err.exception.code, "remote_unavailable")
        finally:
            http.close()

        class PlainGetClient:
            def get(self, path: str, *, params: dict | None = None):
                return SimpleNamespace(
                    status_code=200,
                    headers={"Content-Encoding": "br"},
                    content=b"payload",
                    text="payload",
                )

        plain_adapter = adapt_client(
            SimpleNamespace(http_client=MethodOnlyHTTPClient(PlainGetClient()))
        )
        with self.assertRaises(APIError) as enc_err:
            plain_adapter.stream_bounded_bytes("/v2/logs", max_bytes=100)
        self.assertEqual(enc_err.exception.code, "log_download_encoding_unsupported")

    def test_fetch_logs_uses_stream_bounded_bytes_guards(self) -> None:
        import gzip

        import httpx

        from gpustack_ctl.models.model_logs import fetch_logs

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.params.get("container_name") == "redir":
                return httpx.Response(
                    302, headers={"Location": "https://other.example/log"}
                )
            if request.url.params.get("container_name") == "gzip":
                return httpx.Response(
                    200,
                    content=gzip.compress(b"line1\n"),
                    headers={"Content-Encoding": "gzip"},
                )
            return httpx.Response(200, content=b"line1\n")

        http = httpx.Client(
            base_url="https://gpustack.example/v2",
            transport=httpx.MockTransport(handler),
        )
        client = SimpleNamespace(
            base_url="https://gpustack.example",
            http_client=SimpleNamespace(get_httpx_client=lambda: http),
        )
        try:
            self.assertEqual(
                fetch_logs(client, instance_id=7, worker_id=None, container_name="ok"),
                "line1\n",
            )
            with self.assertRaises(APIError) as redir_err:
                fetch_logs(
                    client, instance_id=7, worker_id=None, container_name="redir"
                )
            self.assertEqual(redir_err.exception.details["status_code"], 302)
            with self.assertRaises(APIError) as enc_err:
                fetch_logs(client, instance_id=7, worker_id=None, container_name="gzip")
            self.assertEqual(
                enc_err.exception.code, "log_download_encoding_unsupported"
            )
        finally:
            http.close()

    def test_stream_logs_resolves_custom_base_url_through_request_target(self) -> None:
        import httpx

        seen_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_urls.append(str(request.url))
            return httpx.Response(200, content=b"line1\n")

        for base_url, expected_url in (
            (
                "https://gpustack.example/custom",
                "https://gpustack.example/custom/v2/model-instances/9/logs?tail=10&follow=true",
            ),
            (
                "https://gpustack.example/proxy/v2",
                "https://gpustack.example/proxy/v2/model-instances/9/logs?tail=10&follow=true",
            ),
        ):
            http = httpx.Client(
                base_url=base_url,
                transport=httpx.MockTransport(handler),
            )
            try:
                adapter = adapt_client(
                    SimpleNamespace(
                        http_client=SimpleNamespace(get_httpx_client=lambda h=http: h)
                    )
                )
                with adapter.stream_logs(9, params={"tail": 10}) as response:
                    self.assertEqual(response.read(), b"line1\n")
            finally:
                http.close()

            self.assertEqual(seen_urls[-1], expected_url)

    def test_list_items_json_uses_management_policy_list_fallback_on_404(self) -> None:
        from unittest.mock import patch

        from gpustack_ctl.clients.transport_policy import MANAGEMENT_TRANSPORT_POLICY

        client = type("FakeClient", (), {})()
        httpx = FallbackHTTPXClient(
            responses={
                ("/legacy-custom-items", ()): {"items": [{"id": 7, "name": "ok"}]}
            }
        )
        client.http_client = MethodOnlyHTTPClient(httpx)

        with patch.dict(
            MANAGEMENT_TRANSPORT_POLICY.list_fallback_paths,
            {"custom_items": "/legacy-custom-items"},
        ):
            items = adapt_client(client).list_items_json(
                "custom_items", resource_name="custom items"
            )

        self.assertEqual(items, [{"id": 7, "name": "ok"}])
        self.assertEqual(
            httpx.calls,
            [("/v2/custom-items", {}), ("/legacy-custom-items", {})],
        )

    def test_native_http_client_close_closes_async_client_safely(self) -> None:
        import asyncio

        from gpustack_ctl.clients.gpustack_client import NativeHTTPClient

        # Without a running event loop, close() closes both sync and async clients.
        client_sync = NativeHTTPClient(base_url="https://gpustack.example.com")
        sync_pool = client_sync.get_httpx_client()
        async_pool = client_sync.get_async_httpx_client()
        self.assertFalse(sync_pool.is_closed)
        self.assertFalse(async_pool.is_closed)
        client_sync.close()
        self.assertTrue(sync_pool.is_closed)
        self.assertTrue(async_pool.is_closed)
        client_sync.close()
        self.assertTrue(async_pool.is_closed)

        # Inside a running event loop, close() schedules async close without raising.
        async def exercise_running_loop() -> None:
            client_async = NativeHTTPClient(base_url="https://gpustack.example.com")
            pool = client_async.get_async_httpx_client()
            self.assertFalse(pool.is_closed)
            client_async.close()
            await asyncio.sleep(0)
            self.assertTrue(pool.is_closed)

        asyncio.run(exercise_running_loop())


class PaginatedCollection:
    def __init__(self, *, pages: dict[int, dict]) -> None:
        self.pages = deepcopy(pages)

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        page = int((params or {}).get("page", 1))
        return deepcopy(self.pages[page])


class ParamsOnlyCollection:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def list(self, params: dict | None = None) -> dict:
        self.calls.append(deepcopy(params or {}))
        route_id = (params or {}).get("route_id")
        return {"items": [{"id": 1, "route_id": route_id}]}


class UnfilteredOnlyCollection:
    def __init__(self) -> None:
        self.unfiltered_calls = 0

    def list(self) -> dict:
        self.unfiltered_calls += 1
        return {"items": [{"id": 999}]}


class MutationCollection:
    def __init__(self) -> None:
        self.created_payloads: list[dict] = []
        self.updated_payloads: list[dict] = []

    def create(self, payload: object) -> dict:
        content = json.loads(payload.model_dump_json())
        self.created_payloads.append(content)
        return deepcopy(content)

    def update(self, item_id: int, payload: object) -> dict:
        content = json.loads(payload.model_dump_json())
        content["id"] = item_id
        self.updated_payloads.append(content)
        return deepcopy(content)


class DeleteNotFoundCollection:
    def delete(self, item_id: int) -> None:
        error = RuntimeError("not found")
        error.status_code = 404
        raise error


class GetCollection:
    def get(self, item_id: int, use_cache: bool = False) -> dict:
        return {"id": item_id, "name": "qwen"}


class FailingGetCollection:
    def get(self, item_id: int, use_cache: bool = False) -> dict:
        raise ConnectionResetError("Connection reset by peer")


class MethodOnlyHTTPClient:
    def __init__(self, httpx_client: object) -> None:
        self._httpx_client = httpx_client

    def get_httpx_client(self) -> object:
        return self._httpx_client


class MethodOnlyHTTPXClient:
    def __init__(self, *, payload: dict) -> None:
        self.payload = deepcopy(payload)
        self.last_path: str | None = None
        self.last_params: dict | None = None

    def get(self, path: str, params: dict | None = None) -> FakeHTTPResponse:
        self.last_path = path
        self.last_params = deepcopy(params or {})
        return FakeHTTPResponse(payload=self.payload)


class CountingHTTPXClient(MethodOnlyHTTPXClient):
    def __init__(self, *, payload: dict) -> None:
        super().__init__(payload=payload)
        self.calls: list[str] = []

    def get(self, path: str, params: dict | None = None) -> FakeHTTPResponse:
        self.calls.append(path)
        return super().get(path, params=params)


class RequestHTTPXClient:
    def __init__(self, *, response: FakeHTTPResponse) -> None:
        self.response = response

    def get(self, path: str, params: dict | None = None) -> FakeHTTPResponse:
        return self.response


class RecordingHTTPXClient:
    def __init__(self, *, response: FakeHTTPResponse) -> None:
        self.response = response
        self.last_method: str | None = None
        self.last_path: str | None = None
        self.last_content: str | None = None
        self.last_headers: dict[str, str] = {}

    def request(self, method: str, path: str, **kwargs: object) -> FakeHTTPResponse:
        self.last_method = method
        self.last_path = path
        content = kwargs.get("content")
        self.last_content = content if isinstance(content, str) else None
        headers = kwargs.get("headers")
        self.last_headers = dict(headers) if isinstance(headers, dict) else {}
        return self.response


class SequencedHTTPXClient:
    def __init__(self, *, responses: list[FakeHTTPResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str, dict[str, object]]] = []

    def request(self, method: str, path: str, **kwargs: object) -> FakeHTTPResponse:
        self.calls.append((method, path, dict(kwargs)))
        return self.responses.pop(0)


class FallbackHTTPXClient:
    def __init__(
        self,
        *,
        responses: dict[tuple[str, tuple[tuple[str, object], ...]], dict],
    ) -> None:
        self.responses = deepcopy(responses)
        self.calls: list[tuple[str, dict]] = []

    def get(self, path: str, params: dict | None = None) -> FakeHTTPResponse:
        request_params = deepcopy(params or {})
        self.calls.append((path, request_params))
        key = (path, tuple(sorted(request_params.items())))
        payload = self.responses.get(key)
        if payload is None:
            return FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404)
        return FakeHTTPResponse(payload=payload)


class FakeHTTPResponse:
    def __init__(self, *, payload: dict | None = None, status_code: int = 200) -> None:
        self.status_code = status_code
        self._payload = deepcopy(payload)
        text = json.dumps(payload) if payload is not None else ""
        self.text = text
        self.content = text.encode("utf-8")

    def json(self) -> dict:
        if self._payload is None:
            raise ValueError("missing payload")
        return deepcopy(self._payload)


if __name__ == "__main__":
    unittest.main()
