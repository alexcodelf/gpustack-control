from __future__ import annotations

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.core.errors import (
    DependencyError,
    UserActionRequiredError,
    ValidationError,
)
from gpustack_ctl.deploy.deployment_readiness import wait_for_existing_model_readiness
from gpustack_ctl.models.model_logs import get_model_logs
from gpustack_ctl.models.model_management import (
    ModelSelector,
    delete_model,
    get_model_status,
    list_deployed_models,
    resolve_model_selector,
    scale_model,
    stop_model,
    update_model,
    update_model_runtime,
)
from gpustack_ctl.models.model_observation import ModelObservation, observe_model
from gpustack_ctl.models.model_update_payload import ModelUpdateRequest


class ModelManagementTests(unittest.TestCase):
    def test_delete_rejects_ambiguous_name_without_writing(self) -> None:
        client = FakeClient(models=[_model(id=1), _model(id=2)])
        with patch("gpustack_ctl.models.model_management._delete_model") as delete:
            with self.assertRaises(ValidationError):
                delete_model(client, selector=ModelSelector(name="qwen-main"))
            delete.assert_not_called()

    def test_writes_reject_unverified_route_suffix(self) -> None:
        client = FakeClient(
            route_targets=[
                _route_target(id=301, route_name="qwen-main", route_id=401, model_id=1)
            ],
            route_summaries=[
                _route_summary(id=401, name="qwen-main", effective_name=None)
            ],
        )
        with (
            patch("gpustack_ctl.models.model_management._delete_model") as delete,
            patch("gpustack_ctl.models.model_management._update_model") as update,
        ):
            for operation in (delete_model, stop_model):
                with (
                    self.subTest(operation=operation.__name__),
                    self.assertRaises(ValidationError),
                ):
                    operation(
                        client, selector=ModelSelector(route="wrong-owner/qwen-main")
                    )
            delete.assert_not_called()
            update.assert_not_called()

    def test_update_model_validates_unknown_patch_against_openapi_before_lookup(
        self,
    ) -> None:
        client = FakeClient(models=[_model()])
        schema = {
            "paths": {
                "/v2/models/{id}": {
                    "put": {
                        "requestBody": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "properties": {
                                            "future_setting": {"type": "boolean"}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        with patch(
            "gpustack_ctl.clients.gpustack_adapter.GPUStackAdapter.get_openapi_json",
            return_value=schema,
        ):
            result, warnings = update_model(
                client,
                selector=ModelSelector(name="qwen-main"),
                request=ModelUpdateRequest(patch={"future_setting": True}),
            )

        self.assertEqual(warnings, [])
        self.assertTrue(result["model_after"]["future_setting"])
        self.assertTrue(client.models.last_update_payload["future_setting"])
        summary = result["change_summary"]
        self.assertEqual(
            [entry["field"] for entry in summary["fields"]], ["future_setting"]
        )
        self.assertEqual(
            set(client.models.last_update_payload),
            {
                "name",
                "source",
                "huggingface_repo_id",
                "distributed_inference_across_workers",
                "future_setting",
            },
        )

    def test_update_model_rejects_unknown_patch_when_openapi_is_unavailable(
        self,
    ) -> None:
        client = FakeClient(models=[_model()])
        with patch(
            "gpustack_ctl.clients.gpustack_adapter.GPUStackAdapter.get_openapi_json",
            side_effect=DependencyError("missing", details={"missing_method": "get"}),
        ):
            with self.assertRaises(DependencyError) as ctx:
                update_model(
                    client,
                    selector=ModelSelector(name="qwen-main"),
                    request=ModelUpdateRequest(patch={"future_setting": True}),
                )

        self.assertEqual(ctx.exception.details["reason"], "schema_unavailable")
        self.assertIsNone(client.models.last_update_payload)

    def test_update_model_rejects_patch_field_missing_from_openapi_before_lookup(
        self,
    ) -> None:
        client = FakeClient(models=[_model()])
        with (
            patch(
                "gpustack_ctl.clients.gpustack_adapter.GPUStackAdapter.get_openapi_json",
                return_value={
                    "paths": {
                        "/v2/models/{id}": {
                            "put": {
                                "requestBody": {
                                    "content": {
                                        "application/json": {
                                            "schema": {"properties": {}}
                                        }
                                    }
                                }
                            }
                        }
                    }
                },
            ),
            patch(
                "gpustack_ctl.models.model_management.resolve_model_selector"
            ) as resolve,
        ):
            with self.assertRaises(ValidationError) as ctx:
                update_model(
                    client,
                    selector=ModelSelector(name="qwen-main"),
                    request=ModelUpdateRequest(patch={"future_setting": True}),
                )

        self.assertEqual(ctx.exception.details["fields"], ["future_setting"])
        resolve.assert_not_called()
        self.assertIsNone(client.models.last_update_payload)

    def test_update_model_rejects_version_gated_field_missing_from_openapi(
        self,
    ) -> None:
        client = FakeClient(models=[_model()])
        with (
            patch(
                "gpustack_ctl.clients.gpustack_adapter.GPUStackAdapter.get_openapi_json",
                return_value={
                    "paths": {
                        "/v2/models/{id}": {
                            "put": {
                                "requestBody": {
                                    "content": {
                                        "application/json": {
                                            "schema": {"properties": {}}
                                        }
                                    }
                                }
                            }
                        }
                    }
                },
            ),
            patch(
                "gpustack_ctl.models.model_management.resolve_model_selector"
            ) as resolve,
        ):
            with self.assertRaises(DependencyError) as ctx:
                update_model(
                    client,
                    selector=ModelSelector(name="qwen-main"),
                    request=ModelUpdateRequest(
                        {"scaling_schedule": {"enabled": False, "rules": []}}
                    ),
                )

        self.assertEqual(
            ctx.exception.details["reason"], "model_update_fields_unsupported"
        )
        self.assertEqual(ctx.exception.details["fields"], ["scaling_schedule"])
        resolve.assert_not_called()
        self.assertIsNone(client.models.last_update_payload)

    def test_update_model_rejects_version_gated_field_not_persisted_after_write(
        self,
    ) -> None:
        client = FakeClient(models=[_model()])
        schema = {
            "paths": {
                "/v2/models/{id}": {
                    "put": {
                        "requestBody": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "properties": {
                                            "scaling_schedule": {"type": "object"}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        with (
            patch(
                "gpustack_ctl.clients.gpustack_adapter.GPUStackAdapter.get_openapi_json",
                return_value=schema,
            ),
            patch.object(
                client.http,
                "put",
                return_value=FakeHTTPResponse(payload=_model()),
            ),
        ):
            with self.assertRaises(DependencyError) as ctx:
                update_model(
                    client,
                    selector=ModelSelector(name="qwen-main"),
                    request=ModelUpdateRequest(
                        {"scaling_schedule": {"enabled": False, "rules": []}}
                    ),
                )

        self.assertEqual(ctx.exception.details["reason"], "fields_not_persisted")
        self.assertEqual(ctx.exception.details["fields"], ["scaling_schedule"])

    def test_update_model_uses_post_write_snapshot_for_model_after(self) -> None:
        client = FakeClient(models=[_model()])
        with patch.object(
            client.http,
            "put",
            return_value=FakeHTTPResponse(payload=_model()),
        ):
            with self.assertRaises(DependencyError) as caught:
                update_model(
                    client,
                    selector=ModelSelector(name="qwen-main"),
                    request=ModelUpdateRequest({"description": "ignored"}),
                )

        self.assertEqual(caught.exception.details["reason"], "fields_not_persisted")
        self.assertEqual(caught.exception.details["fields"], ["description"])
        self.assertEqual(caught.exception.data["request_outcome"], "succeeded")
        self.assertEqual(caught.exception.data["phase"], "post_write_observation")

    def test_update_model_accepts_route_selector_for_single_target(self) -> None:
        client = FakeClient(models=[_model()])

        result, warnings = update_model(
            client,
            selector=ModelSelector(route="qwen-main"),
            request=ModelUpdateRequest({"description": "updated-by-route"}),
        )

        self.assertFalse(warnings)
        self.assertEqual(result["model_after"]["description"], "updated-by-route")
        self.assertEqual(
            client.models.last_update_payload["description"], "updated-by-route"
        )

    def test_list_deployed_models_applies_filters_and_returns_compact_items(
        self,
    ) -> None:
        client = FakeClient(
            models=[
                _model(name="qwen-main", state="running"),
                _model(
                    id=2,
                    name="qwen-stopped",
                    state="stopped",
                    cluster_id=2,
                ),
            ]
        )

        result, warnings = list_deployed_models(
            client,
            search="qwen",
            state="running",
            cluster_id=1,
            backend="vllm",
            limit=1,
        )

        self.assertFalse(warnings)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["models"][0]["name"], "qwen-main")
        self.assertEqual(result["filters"]["state"], "running")
        self.assertEqual(result["filters"]["backend"], "vllm")
        self.assertEqual(client.http.last_params["state"], "running")
        self.assertEqual(client.http.last_params["cluster_id"], 1)
        self.assertEqual(client.http.last_params["backend"], "vLLM")
        self.assertIsNone(client.models.last_update_payload)

    def test_list_deployed_models_preserves_api_fields_and_redacts_secrets(
        self,
    ) -> None:
        model = _model()
        model.update(
            {
                "state": None,
                "state_message": "warming up",
                "owner_principal_id": 42,
                "new_server_field": {"enabled": True, "limit": 7},
                "api_key": "must-not-leak",
                "env": {"SECRET_TOKEN": "must-not-leak"},
            }
        )
        client = FakeClient(models=[model])

        result, warnings = list_deployed_models(client)

        self.assertFalse(warnings)
        item = result["models"][0]
        self.assertEqual(item["state"], "degraded")
        self.assertEqual(item["state_message"], "warming up")
        self.assertEqual(item["owner_principal_id"], 42)
        self.assertEqual(item["new_server_field"], {"enabled": True, "limit": 7})
        self.assertNotIn("api_key", item)
        self.assertNotIn("env", item)

    def test_wait_for_existing_model_returns_when_model_and_route_are_ready(
        self,
    ) -> None:
        client = FakeClient(
            models=[
                _model(
                    replicas=1,
                    ready_replicas=1,
                    state="running",
                )
            ]
        )

        model, selector_warnings = resolve_model_selector(
            client, ModelSelector(name="qwen-main")
        )
        result, wait_warnings = wait_for_existing_model_readiness(
            client,
            initial_model=model,
            default_route_name=None,
            timeout_seconds=0,
            interval_seconds=0.001,
        )

        self.assertFalse([*selector_warnings, *wait_warnings])
        self.assertTrue(result["wait"]["completed"])
        self.assertTrue(result["wait"]["model_ready"])
        self.assertTrue(result["wait"]["route_ready"])

    def test_status_aggregates_instances_and_routes(self) -> None:
        client = FakeClient()

        result, warnings = get_model_status(
            client, selector=ModelSelector(name="qwen-main")
        )

        self.assertFalse(warnings)
        self.assertEqual(result["model"]["name"], "qwen-main")
        self.assertEqual(result["lifecycle_state"], "error")
        self.assertEqual(result["instance_summary"]["count"], 2)
        self.assertEqual(result["instance_summary"]["state_counts"]["running"], 1)
        self.assertEqual(result["instance_summary"]["state_counts"]["error"], 1)
        self.assertEqual(result["routes"][0]["route_name"], "qwen-main")
        self.assertEqual(result["routes"][0]["target_count"], 1)
        self.assertEqual(result["recent_issues"][0]["instance_id"], 102)

    def test_status_exposes_agent_observation_contract_and_identity(self) -> None:
        client = FakeClient()

        result, warnings = get_model_status(
            client, selector=ModelSelector(name="qwen-main")
        )

        self.assertFalse(warnings)
        self.assertEqual(result["state"], "error")
        self.assertEqual(result["phase"], "runtime_failed")
        self.assertEqual(result["reason"], "model_instance_error")
        self.assertEqual(result["identity"]["model_id"], 1)
        self.assertEqual(result["identity"]["model_name"], "qwen-main")
        self.assertEqual(result["identity"]["cluster_id"], 1)
        self.assertEqual(result["identity"]["route_ids"], [401])
        self.assertEqual(result["identity"]["instance_ids"], [101, 102])
        self.assertEqual(len(result["identity"]["configuration_hash"]), 64)
        self.assertEqual(result["evidence"][1]["source"], "instances")
        self.assertEqual(result["evidence"][2]["active_target_count"], 1)
        self.assertEqual(result["next_actions"][0]["kind"], "observe")
        self.assertFalse(result["next_actions"][0]["requires_confirmation"])

    def test_observation_unknown_route_lookup_is_not_a_missing_target(self) -> None:
        model = _model()
        model["replicas"] = model["ready_replicas"] = 1
        result = ModelObservation(
            model, [], [], route_targets_observed=False
        ).to_status()
        self.assertEqual(result["state"], "ready")
        self.assertEqual(result["phase"], "route_readiness")
        self.assertEqual(result["reason"], "route_observation_unknown")
        self.assertIsNone(result["evidence"][2]["target_count"])
        self.assertFalse(result["evidence"][2]["observed"])

    def test_observation_missing_replica_evidence_remains_unknown(self) -> None:
        result = ModelObservation({"id": 1, "name": "unknown"}, [], []).to_status()
        self.assertEqual(result["state"], "unknown")
        self.assertEqual(result["reason"], "model_observation_incomplete")
        self.assertIsNone(result["evidence"][0]["replicas"])

    def test_observation_actions_only_offer_existing_read_commands(self) -> None:
        for replicas, ready in ((0, 0), (1, 0), (1, 1)):
            with self.subTest(replicas=replicas, ready=ready):
                model = _model()
                model.update(replicas=replicas, ready_replicas=ready)
                result = ModelObservation(model, [], []).to_status()
                for action in result["next_actions"]:
                    self.assertIn(action["kind"], {"observe", "logs"})
                    self.assertFalse(action["requires_confirmation"])
                    self.assertNotIn("<", action["command"])
                    self.assertIn("--id 1", action["command"])

    def test_status_preserves_new_fields_on_model_instance_and_route_target(
        self,
    ) -> None:
        model = _model()
        model.update(
            {
                "new_model_field": {"mode": "future"},
                "owner_principal_id": 42,
                "state": "ready",
                "state_message": "healthy",
            }
        )
        instance = _instance(
            id=101,
            state="running",
            updated_at="2026-05-17T10:00:00Z",
        )
        instance["new_instance_field"] = {"phase": 2}
        instance["token_count"] = 262_144
        instance["env"] = {"RUNTIME_TOKEN": "not-for-output"}
        instance["diagnostics"] = {
            "api_key": "not-for-output",
            "Authorization": "Bearer not-for-output",
            "phase": 2,
        }
        target = _route_target()
        target["new_target_field"] = ["future"]
        target["api_key"] = "not-for-output"
        client = FakeClient(
            models=[model], instances=[instance], route_targets=[target]
        )

        result, warnings = get_model_status(
            client, selector=ModelSelector(name="qwen-main")
        )

        self.assertFalse(warnings)
        self.assertEqual(result["model"]["new_model_field"], {"mode": "future"})
        self.assertEqual(result["model"]["owner_principal_id"], 42)
        self.assertEqual(result["model"]["state"], "ready")
        self.assertEqual(result["model"]["state_message"], "healthy")
        self.assertEqual(result["instances"][0]["new_instance_field"], {"phase": 2})
        self.assertEqual(result["instances"][0]["token_count"], 262_144)
        self.assertEqual(
            result["routes"][0]["targets"][0]["new_target_field"], ["future"]
        )
        self.assertNotIn("env", result["instances"][0])
        self.assertNotIn("api_key", result["instances"][0]["diagnostics"])
        self.assertNotIn("Authorization", result["instances"][0]["diagnostics"])
        self.assertNotIn("api_key", result["routes"][0]["targets"][0])

    def test_status_by_name_refetches_the_complete_model_record(self) -> None:
        model = _model()
        model["server_only_field"] = {"mode": "future"}
        sdk_record = {
            key: value for key, value in model.items() if key != "server_only_field"
        }
        client = FakeClient(models=[model], sdk_models=[sdk_record])

        result, warnings = get_model_status(
            client, selector=ModelSelector(name="qwen-main")
        )

        self.assertFalse(warnings)
        self.assertEqual(result["model"]["server_only_field"], {"mode": "future"})

    def test_observation_captures_shared_model_instance_and_route_snapshot(
        self,
    ) -> None:
        client = FakeClient()

        observation, warnings = observe_model(
            client,
            selector=ModelSelector(name="qwen-main"),
        )

        self.assertIsInstance(observation, ModelObservation)
        self.assertFalse(warnings)
        self.assertEqual(observation.model_id, 1)
        self.assertEqual(len(observation.instances), 2)
        self.assertEqual(observation.route_targets[0]["route_name"], "qwen-main")
        self.assertEqual(observation.to_status()["lifecycle_state"], "error")

    def test_scale_updates_model_with_preserved_required_fields(self) -> None:
        client = FakeClient()

        result, warnings = scale_model(
            client, selector=ModelSelector(name="qwen-main"), replicas=3
        )

        self.assertFalse(warnings)
        self.assertEqual(result["model_after"]["replicas"], 3)
        self.assertFalse(result["restart_required"])
        self.assertEqual(result["verification"]["replica_convergence"], "not_checked")
        self.assertEqual(result["next_actions"][0]["kind"], "observe")
        self.assertFalse(result["next_actions"][0]["requires_confirmation"])
        self.assertIn("models status --id 1", result["next_actions"][0]["command"])
        self.assertEqual(client.models.last_update_payload["name"], "qwen-main")
        self.assertEqual(client.models.last_update_payload["source"], "huggingface")
        self.assertEqual(
            client.models.last_update_payload["huggingface_repo_id"],
            "Qwen/Qwen3-8B",
        )
        self.assertEqual(
            client.models.last_update_payload["distributed_inference_across_workers"],
            False,
        )
        self.assertNotIn("backend", client.models.last_update_payload)
        self.assertNotIn("categories", client.models.last_update_payload)
        self.assertNotIn("meta", client.models.last_update_payload)
        self.assertNotIn("ready_replicas", client.models.last_update_payload)

    def test_stop_sets_replicas_to_zero(self) -> None:
        client = FakeClient()

        result, _warnings = stop_model(client, selector=ModelSelector(name="qwen-main"))

        self.assertEqual(result["model_after"]["replicas"], 0)
        self.assertFalse(result["restart_required"])
        self.assertEqual(result["verification"]["runtime"], "not_checked")

    def test_scale_preserves_required_modelscope_identity(self) -> None:
        client = FakeClient(
            models=[
                _model(
                    source="model_scope",
                    model_scope_model_id="Qwen/Qwen3-8B-Instruct",
                    model_scope_file_path="Qwen3-8B-Instruct",
                )
            ]
        )

        result, warnings = scale_model(
            client, selector=ModelSelector(name="qwen-main"), replicas=3
        )

        self.assertFalse(warnings)
        self.assertEqual(result["model_after"]["replicas"], 3)
        self.assertEqual(
            client.models.last_update_payload["model_scope_model_id"],
            "Qwen/Qwen3-8B-Instruct",
        )
        self.assertNotIn("model_scope_file_path", client.models.last_update_payload)
        self.assertNotIn("huggingface_repo_id", client.models.last_update_payload)

    def test_stop_preserves_local_path_identity_field(self) -> None:
        client = FakeClient(
            models=[
                _model(
                    source="local_path",
                    local_path="/models/qwen-main.gguf",
                )
            ]
        )

        result, warnings = stop_model(client, selector=ModelSelector(name="qwen-main"))

        self.assertFalse(warnings)
        self.assertEqual(result["model_after"]["replicas"], 0)
        self.assertEqual(
            client.models.last_update_payload["local_path"],
            "/models/qwen-main.gguf",
        )
        self.assertNotIn("huggingface_repo_id", client.models.last_update_payload)

    def test_delete_reports_route_cleanup(self) -> None:
        client = FakeClient()

        result, warnings = delete_model(
            client, selector=ModelSelector(name="qwen-main")
        )

        self.assertFalse(warnings)
        self.assertTrue(result["deleted"])
        self.assertEqual(result["model"]["name"], "qwen-main")
        self.assertEqual(result["route_cleanup"]["removed_target_count"], 1)
        self.assertEqual(result["route_cleanup"]["status"], "observed_empty")
        self.assertFalse(client.route_targets_data)

    def test_delete_distinguishes_pending_and_failed_cleanup_observation(self) -> None:
        for after, warnings, expected in [
            ([_route_target()], [], "pending"),
            ([], [{"code": "route_target_lookup_failed"}], "unobserved"),
        ]:
            with self.subTest(expected=expected):
                client = FakeClient()
                with patch(
                    "gpustack_ctl.models.model_management.list_model_route_targets",
                    side_effect=[([_route_target()], []), (after, warnings)],
                ):
                    result, _ = delete_model(client, selector=ModelSelector(model_id=1))
                self.assertTrue(result["deleted"])
                self.assertEqual(result["route_cleanup"]["status"], expected)
                if expected == "unobserved":
                    self.assertIsNone(result["route_cleanup"]["routes_after"])
                    self.assertIsNone(result["route_cleanup"]["removed_target_count"])

    def test_logs_select_failed_instance_and_fetches_text(self) -> None:
        failed_instance = _instance(
            id=102,
            state="error",
            state_message="OOM during startup",
            worker_id=12,
            worker_name="worker-b",
            updated_at="2026-05-17T10:10:00Z",
        )
        failed_instance["server_only_field"] = {"mode": "future"}
        client = FakeClient(
            instances=[
                _instance(id=101, state="running", updated_at="2026-05-17T10:00:00Z"),
                failed_instance,
            ]
        )

        result, warnings = get_model_logs(
            client,
            selector=ModelSelector(name="qwen-main"),
            tail=50,
        )

        self.assertFalse(warnings)
        self.assertEqual(result["selected_instance"]["id"], 102)
        self.assertEqual(result["selection"]["reason"], "failed_instance")
        self.assertEqual(
            result["selection"]["reason_detail"],
            "Selected the highest-priority failed instance.",
        )
        self.assertEqual(result["selection"]["basis"]["state"], "error")
        self.assertEqual(result["logs"]["text"], "boom\ntraceback")
        self.assertEqual(result["analysis"]["status"], "matched")
        self.assertNotIn("server_only_field", result["selected_instance"])
        self.assertEqual(
            result["analysis"]["probable_causes"][0]["code"], "memory_pressure_unknown"
        )
        self.assertEqual(
            result["analysis"]["probable_causes"][0]["evidence"][0]["source"],
            "state_message",
        )
        self.assertEqual(client.http.last_path, "/model-instances/102/logs")
        self.assertEqual(client.http.last_params["tail"], 50)
        self.assertEqual(client.http.last_params["previous"], "false")

    def test_logs_select_abnormal_instance_when_no_failed_instance_exists(self) -> None:
        client = FakeClient(
            instances=[
                _instance(id=201, state="running", updated_at="2026-05-17T10:00:00Z"),
                _instance(
                    id=202,
                    state="starting",
                    state_message="Loading weights",
                    updated_at="2026-05-17T10:10:00Z",
                ),
            ],
            log_texts={202: "starting"},
        )

        result, warnings = get_model_logs(
            client, selector=ModelSelector(name="qwen-main")
        )

        self.assertFalse(warnings)
        self.assertEqual(result["selected_instance"]["id"], 202)
        self.assertEqual(result["selection"]["reason"], "abnormal_instance")
        self.assertEqual(
            result["selection"]["reason_detail"],
            "Selected the highest-priority abnormal non-running instance.",
        )

    def test_logs_require_instance_choice_for_multiple_running_instances(self) -> None:
        client = FakeClient(
            instances=[
                _instance(id=201, state="running", updated_at="2026-05-17T10:00:00Z"),
                _instance(id=202, state="running", updated_at="2026-05-17T10:00:00Z"),
            ]
        )

        with self.assertRaises(UserActionRequiredError) as ctx:
            get_model_logs(client, selector=ModelSelector(name="qwen-main"))

        self.assertEqual(
            ctx.exception.details["selection_reason"],
            "running_instances_are_equally_healthy",
        )
        self.assertEqual(ctx.exception.details["instances"][0]["id"], 201)
        self.assertIn("selection_basis", ctx.exception.details["instances"][0])

    def test_logs_degrade_when_log_options_endpoint_missing(self) -> None:
        client = FakeClient(
            log_options_status_code=404, log_options_text='{"detail":"Not Found"}'
        )

        result, warnings = get_model_logs(
            client,
            selector=ModelSelector(name="qwen-main"),
            tail=20,
        )

        self.assertEqual(result["selected_instance"]["id"], 102)
        self.assertIsNone(result["log_options"])
        self.assertEqual(result["logs"]["text"], "boom\ntraceback")
        self.assertEqual(warnings[0]["code"], "log_options_endpoint_unavailable")
        self.assertEqual(warnings[0]["details"]["status_code"], 404)

    def test_logs_analysis_detects_model_source_auth_failure(self) -> None:
        client = FakeClient(
            instances=[
                _instance(
                    id=102,
                    state="error",
                    state_message=None,
                    worker_id=12,
                    worker_name="worker-b",
                    updated_at="2026-05-17T10:10:00Z",
                )
            ],
            log_texts={102: "403 Forbidden: gated repo requires token"},
        )

        result, warnings = get_model_logs(
            client, selector=ModelSelector(name="qwen-main")
        )

        self.assertFalse(warnings)
        self.assertEqual(result["analysis"]["status"], "matched")
        self.assertEqual(
            result["analysis"]["probable_causes"][0]["code"], "model_source_auth_failed"
        )
        self.assertEqual(result["analysis"]["probable_causes"][0]["confidence"], "high")
        self.assertEqual(
            result["analysis"]["probable_causes"][0]["evidence"][0]["source"], "logs"
        )

    def test_logs_analysis_reports_insufficient_evidence(self) -> None:
        client = FakeClient(
            instances=[
                _instance(
                    id=102,
                    state="error",
                    state_message="startup failed",
                    updated_at="2026-05-17T10:10:00Z",
                )
            ],
            log_texts={102: "process exited with status 1"},
        )

        result, warnings = get_model_logs(
            client, selector=ModelSelector(name="qwen-main")
        )

        self.assertFalse(warnings)
        self.assertEqual(result["analysis"]["status"], "insufficient_evidence")
        self.assertEqual(result["analysis"]["probable_causes"], [])
        self.assertTrue(result["analysis"]["suggested_actions"])

    def test_logs_analysis_detects_worker_unreachable_from_state(self) -> None:
        client = FakeClient(
            instances=[
                _instance(
                    id=102,
                    state="unreachable",
                    state_message=None,
                    updated_at="2026-05-17T10:10:00Z",
                )
            ],
            log_texts={102: "waiting for worker"},
        )

        result, warnings = get_model_logs(
            client, selector=ModelSelector(name="qwen-main")
        )

        self.assertFalse(warnings)
        self.assertEqual(result["analysis"]["status"], "matched")
        self.assertEqual(
            result["analysis"]["probable_causes"][0]["code"], "worker_unreachable"
        )
        self.assertEqual(
            result["analysis"]["probable_causes"][0]["evidence"][0]["source"],
            "instance_state",
        )

    def test_logs_analysis_detects_runtime_bind_address_failure(self) -> None:
        client = FakeClient(
            instances=[
                _instance(
                    id=102,
                    state="starting",
                    state_message=None,
                    download_progress=100.0,
                    updated_at="2026-05-17T10:10:00Z",
                )
            ],
            log_texts={102: "OSError: [Errno 99] Cannot assign requested address"},
        )

        result, warnings = get_model_logs(
            client, selector=ModelSelector(name="qwen-main")
        )

        self.assertFalse(warnings)
        self.assertEqual(result["analysis"]["status"], "matched")
        self.assertEqual(
            result["analysis"]["probable_causes"][0]["code"],
            "runtime_bind_address_unavailable",
        )

    def test_route_selector_rejects_multi_model_route(self) -> None:
        client = FakeClient(
            models=[
                _model(id=1, name="qwen-main"),
                _model(id=2, name="qwen-canary"),
            ],
            route_targets=[
                _route_target(id=301, route_name="shared-route", model_id=1),
                _route_target(id=302, route_name="shared-route", model_id=2),
            ],
        )

        with self.assertRaises(UserActionRequiredError):
            get_model_status(client, selector=ModelSelector(route="shared-route"))

    def test_route_selector_accepts_prefixed_effective_route_and_uses_route_id(
        self,
    ) -> None:
        client = FakeClient(
            models=[
                _model(id=1, name="qwen-main"),
                _model(id=2, name="qwen-canary"),
            ],
            route_targets=[
                _route_target(id=301, route_name="qwen-main", route_id=401, model_id=1),
                _route_target(id=302, route_name="qwen-main", route_id=402, model_id=2),
            ],
            route_summaries=[
                _route_summary(
                    id=401, name="qwen-main", effective_name="team-a/qwen-main"
                ),
                _route_summary(
                    id=402, name="qwen-main", effective_name="team-b/qwen-main"
                ),
            ],
        )

        result, warnings = get_model_status(
            client,
            selector=ModelSelector(route="team-a/qwen-main"),
        )

        self.assertFalse(warnings)
        self.assertEqual(result["model"]["name"], "qwen-main")
        self.assertTrue(
            any(
                call.get("route_id") == 401 for call in client.model_route_targets.calls
            )
        )
        self.assertFalse(
            any(
                call.get("route_name") == "qwen-main"
                for call in client.model_route_targets.calls
            )
        )

    def test_route_selector_rejects_unverified_prefixed_route_suffix(self) -> None:
        client = FakeClient(
            route_targets=[
                _route_target(id=301, route_name="qwen-main", route_id=401, model_id=1),
            ],
            route_summaries=[
                _route_summary(id=401, name="qwen-main", effective_name=None),
            ],
        )

        with self.assertRaises(ValidationError) as caught:
            get_model_status(
                client,
                selector=ModelSelector(route="team-a/qwen-main"),
            )

        self.assertEqual(caught.exception.details["route_ids"], [401])
        self.assertEqual(
            caught.exception.details["candidate_routes"],
            [{"route_id": 401, "effective_name": None}],
        )
        self.assertFalse(
            any(
                call.get("route_id") == 401 for call in client.model_route_targets.calls
            )
        )

    def test_route_selector_rejects_prefixed_route_when_suffix_is_ambiguous(
        self,
    ) -> None:
        client = FakeClient(
            route_targets=[
                _route_target(
                    id=301, route_name="shared-route", route_id=401, model_id=1
                ),
                _route_target(
                    id=302, route_name="shared-route", route_id=402, model_id=1
                ),
            ],
            route_summaries=[
                _route_summary(id=401, name="shared-route", effective_name=None),
                _route_summary(id=402, name="shared-route", effective_name=None),
            ],
        )

        with self.assertRaises(ValidationError):
            get_model_status(
                client, selector=ModelSelector(route="team-a/shared-route")
            )

    def test_route_selector_rejects_partially_unverified_prefixed_route_suffix(
        self,
    ) -> None:
        client = FakeClient(
            route_targets=[
                _route_target(
                    id=301, route_name="shared-route", route_id=401, model_id=1
                ),
                _route_target(
                    id=302, route_name="shared-route", route_id=402, model_id=1
                ),
            ],
            route_summaries=[
                _route_summary(
                    id=401, name="shared-route", effective_name="team-b/shared-route"
                ),
                _route_summary(id=402, name="shared-route", effective_name=None),
            ],
        )

        with self.assertRaises(ValidationError):
            get_model_status(
                client, selector=ModelSelector(route="team-a/shared-route")
            )

    def test_scale_sends_only_required_context_and_replicas(self) -> None:
        client = FakeClient(
            models=[
                {
                    "id": 1,
                    "name": "qwen-main",
                    "source": "model_scope",
                    "model_scope_model_id": "Qwen/Qwen3-8B",
                    "replicas": 2,
                    "ready_replicas": 1,
                    "backend": "vLLM",
                    "cluster_id": 1,
                    "placement_strategy": "binpack",
                    "distributed_inference_across_workers": False,
                    "categories": ["llm"],
                    "meta": {"owner": "tests"},
                    "backend_parameters": ["--tensor-parallel-size", "2"],
                    "env": {"MS_TOKEN": "secret"},
                    "worker_selector": {"region": "cn-sh"},
                    "access_policy": "org",
                    "created_at": "2026-05-17T09:00:00Z",
                    "updated_at": "2026-05-17T10:00:00Z",
                }
            ]
        )

        result, warnings = scale_model(
            client, selector=ModelSelector(name="qwen-main"), replicas=4
        )

        self.assertFalse(warnings)
        self.assertEqual(result["model_after"]["replicas"], 4)
        self.assertEqual(client.models.last_update_payload["source"], "model_scope")
        self.assertEqual(
            client.models.last_update_payload["model_scope_model_id"],
            "Qwen/Qwen3-8B",
        )
        self.assertEqual(
            client.models.last_update_payload["distributed_inference_across_workers"],
            False,
        )
        self.assertEqual(
            set(client.models.last_update_payload),
            {
                "name",
                "source",
                "model_scope_model_id",
                "replicas",
                "distributed_inference_across_workers",
            },
        )
        self.assertNotIn("env", result["model_before"])
        self.assertNotIn("env", result["model_after"])
        self.assertNotIn("secret", repr(result))

    def test_scale_rejects_model_scope_model_missing_source_identity(self) -> None:
        client = FakeClient(
            models=[
                {
                    "id": 1,
                    "name": "qwen-main",
                    "source": "model_scope",
                    "replicas": 2,
                    "ready_replicas": 1,
                    "backend": "vLLM",
                    "cluster_id": 1,
                    "placement_strategy": "binpack",
                    "distributed_inference_across_workers": False,
                    "categories": ["llm"],
                    "meta": {"owner": "tests"},
                    "created_at": "2026-05-17T09:00:00Z",
                    "updated_at": "2026-05-17T10:00:00Z",
                }
            ]
        )

        with self.assertRaises(ValidationError) as ctx:
            scale_model(client, selector=ModelSelector(name="qwen-main"), replicas=0)

        self.assertEqual(ctx.exception.details["field"], "model_scope_model_id")

    def test_update_runtime_replaces_backend_parameters_and_speculative_config(
        self,
    ) -> None:
        client = FakeClient(
            models=[
                _model(
                    backend_parameters=["--max-model-len=8192"],
                    speculative_config={"enabled": False},
                )
            ]
        )

        result, warnings = update_model_runtime(
            client,
            selector=ModelSelector(name="qwen-main"),
            backend_parameters=[
                "--reasoning-parser=qwen3",
                "--enable-auto-tool-choice",
            ],
            speculative_config={
                "enabled": True,
                "algorithm": "mtp",
                "num_draft_tokens": 3,
            },
        )

        self.assertFalse(warnings)
        self.assertTrue(result["restart_required"])
        self.assertEqual(
            result["changed_fields"], ["backend_parameters", "speculative_config"]
        )
        self.assertEqual(
            result["model_after"]["backend_parameters"],
            ["--reasoning-parser=qwen3", "--enable-auto-tool-choice"],
        )
        self.assertEqual(
            result["model_after"]["speculative_config"]["algorithm"], "mtp"
        )
        self.assertEqual(
            client.models.last_update_payload["backend_parameters"],
            ["--reasoning-parser=qwen3", "--enable-auto-tool-choice"],
        )

    def test_update_runtime_requires_an_explicit_setting(self) -> None:
        client = FakeClient()

        with self.assertRaises(ValidationError) as ctx:
            update_model_runtime(client, selector=ModelSelector(name="qwen-main"))

        self.assertIn("options", ctx.exception.details)

    def test_update_runtime_rejects_invalid_speculative_config(self) -> None:
        client = FakeClient()

        with self.assertRaises(ValidationError) as ctx:
            update_model_runtime(
                client,
                selector=ModelSelector(name="qwen-main"),
                speculative_config={"unsupported": True},
            )

        self.assertEqual(ctx.exception.details["field"], "speculative_config")


class FakeClient:
    def __init__(
        self,
        *,
        models: list[dict] | None = None,
        sdk_models: list[dict] | None = None,
        instances: list[dict] | None = None,
        route_targets: list[dict] | None = None,
        route_summaries: list[dict] | None = None,
        log_options: dict | None = None,
        log_texts: dict[int, str] | None = None,
        log_options_status_code: int = 200,
        log_options_text: str | None = None,
    ) -> None:
        self.models_data = deepcopy(models or [_model()])
        self.sdk_models_data = deepcopy(sdk_models) if sdk_models is not None else None
        self.instances_data = deepcopy(
            instances
            or [
                _instance(id=101, state="running", updated_at="2026-05-17T10:00:00Z"),
                _instance(
                    id=102,
                    state="error",
                    state_message="OOM during startup",
                    worker_id=12,
                    worker_name="worker-b",
                    updated_at="2026-05-17T10:10:00Z",
                ),
            ]
        )
        self.route_targets_data = deepcopy(route_targets or [_route_target()])
        self.route_summaries_data = deepcopy(
            route_summaries
            if route_summaries is not None
            else _route_summaries_from_targets(self.route_targets_data)
        )
        self.log_options_data = deepcopy(
            log_options
            or {
                "main_worker_id": 12,
                "workers": [
                    {
                        "worker_id": 12,
                        "name": "worker-b",
                        "restarts": [{"previous": False, "containers": ["default"]}],
                    }
                ],
            }
        )
        default_log_texts = {102: "boom\ntraceback", 101: "healthy"}
        self.log_texts = {**default_log_texts, **(log_texts or {})}
        self.log_options_status_code = log_options_status_code
        self.log_options_text = log_options_text

        self.models = FakeModelsClient(self)
        self.model_instances = FakeModelInstancesClient(self)
        self.model_route_targets = FakeModelRouteTargetsClient(self)
        self.http = FakeHTTPXClient(self)
        self.http_client = FakeHTTPClient(self.http)


class FakeModelsClient:
    def __init__(self, owner: FakeClient) -> None:
        self.owner = owner
        self.last_update_payload: dict | None = None
        self.last_list_params: dict | None = None

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        self.last_list_params = deepcopy(params or {})
        items = list(
            self.owner.sdk_models_data
            if self.owner.sdk_models_data is not None
            else self.owner.models_data
        )
        search = (params or {}).get("search")
        if search:
            items = [item for item in items if search.lower() in item["name"].lower()]
        state = (params or {}).get("state")
        if state:
            items = [item for item in items if item.get("state") == state]
        cluster_id = (params or {}).get("cluster_id")
        if cluster_id is not None:
            items = [item for item in items if item.get("cluster_id") == cluster_id]
        backend = (params or {}).get("backend")
        if backend:
            items = [item for item in items if item.get("backend") == backend]
        return _paginated(items)

    def get(self, model_id: int, use_cache: bool = False) -> dict:
        for item in self.owner.models_data:
            if item["id"] == model_id:
                return deepcopy(item)
        raise ValueError(f"model {model_id} not found")

    def update(self, model_id: int, payload: object) -> dict:
        content = json.loads(payload.model_dump_json())
        self.last_update_payload = content
        for index, item in enumerate(self.owner.models_data):
            if item["id"] != model_id:
                continue
            updated = deepcopy(item)
            updated.update(content)
            self.owner.models_data[index] = updated
            return deepcopy(updated)
        raise ValueError(f"model {model_id} not found")

    def delete(self, model_id: int) -> None:
        self.owner.models_data = [
            item for item in self.owner.models_data if item["id"] != model_id
        ]
        self.owner.instances_data = [
            item for item in self.owner.instances_data if item["model_id"] != model_id
        ]
        self.owner.route_targets_data = [
            item
            for item in self.owner.route_targets_data
            if item["model_id"] != model_id
        ]


class FakeModelInstancesClient:
    def __init__(self, owner: FakeClient) -> None:
        self.owner = owner

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        items = list(self.owner.instances_data)
        model_id = (params or {}).get("model_id")
        if model_id is not None:
            items = [item for item in items if item["model_id"] == int(model_id)]
        return _paginated(items)


class FakeModelRouteTargetsClient:
    def __init__(self, owner: FakeClient) -> None:
        self.owner = owner
        self.calls: list[dict] = []

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        self.calls.append(deepcopy(params or {}))
        items = list(self.owner.route_targets_data)
        if (params or {}).get("model_id") is not None:
            model_id = int(params["model_id"])
            items = [item for item in items if item["model_id"] == model_id]
        if (params or {}).get("route_id") is not None:
            route_id = int(params["route_id"])
            items = [item for item in items if item["route_id"] == route_id]
        if (params or {}).get("route_name") is not None:
            route_name = params["route_name"]
            items = [item for item in items if item["route_name"] == route_name]
        return _paginated(items)


class FakeHTTPClient:
    def __init__(self, client: FakeHTTPXClient) -> None:
        self._client = client

    def get_httpx_client(self) -> FakeHTTPXClient:
        return self._client


class FakeHTTPXClient:
    def __init__(self, owner: FakeClient) -> None:
        self.owner = owner
        self.last_path: str | None = None
        self.last_params: dict | None = None

    def get(self, path: str, params: dict | None = None) -> FakeHTTPResponse:
        self.last_path = path
        self.last_params = deepcopy(params or {})
        if path == "/v2/models":
            items = list(self.owner.models_data)
            search = (params or {}).get("search")
            if search:
                items = [
                    item for item in items if search.lower() in item["name"].lower()
                ]
            state = (params or {}).get("state")
            if state:
                items = [item for item in items if item.get("state") == state]
            cluster_id = (params or {}).get("cluster_id")
            if cluster_id is not None:
                items = [item for item in items if item.get("cluster_id") == cluster_id]
            backend = (params or {}).get("backend")
            if backend:
                items = [item for item in items if item.get("backend") == backend]
            return FakeHTTPResponse(payload=_paginated(items))
        if path.startswith("/v2/models/"):
            model_id = int(path.rsplit("/", 1)[-1])
            for item in self.owner.models_data:
                if item["id"] == model_id:
                    return FakeHTTPResponse(payload=deepcopy(item))
            return FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404)
        if path.startswith("/v2/my-models/"):
            return FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404)
        if path == "/v2/model-instances":
            return FakeHTTPResponse(
                payload=self.owner.model_instances.list(params=params, use_cache=False)
            )
        if path == "/v2/model-route-targets":
            return FakeHTTPResponse(
                payload=self.owner.model_route_targets.list(
                    params=params, use_cache=False
                )
            )
        if path == "/v2/model-routes":
            route_name = (params or {}).get("name")
            items = [
                item
                for item in self.owner.route_summaries_data
                if item["name"] == route_name
            ]
            return FakeHTTPResponse(payload=_paginated(items))
        if path.endswith("/log-options"):
            return FakeHTTPResponse(
                payload=self.owner.log_options_data
                if self.owner.log_options_status_code < 400
                else None,
                text=self.owner.log_options_text,
                status_code=self.owner.log_options_status_code,
            )
        if path.endswith("/logs"):
            instance_id = int(path.split("/")[2])
            return FakeHTTPResponse(text=self.owner.log_texts[instance_id])
        raise AssertionError(path)

    def put(
        self,
        path: str,
        *,
        content: str,
        headers: dict[str, str] | None = None,
    ) -> FakeHTTPResponse:
        if not path.startswith("/v2/models/"):
            raise AssertionError(path)
        model_id = int(path.rsplit("/", 1)[-1])
        payload = json.loads(content)
        self.owner.models.last_update_payload = deepcopy(payload)
        for item in self.owner.models_data:
            if item["id"] == model_id:
                item.update(payload)
                return FakeHTTPResponse(payload=deepcopy(item))
        return FakeHTTPResponse(payload={"detail": "Not Found"}, status_code=404)


class FakeHTTPResponse:
    def __init__(
        self,
        *,
        payload: dict | None = None,
        text: str | None = None,
        status_code: int = 200,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        rendered_text = text
        if rendered_text is None and payload is not None:
            rendered_text = json.dumps(payload)
        self.text = rendered_text
        self.content = (
            rendered_text.encode("utf-8") if rendered_text is not None else b""
        )

    def json(self) -> dict:
        if self._payload is None:
            raise ValueError("no json payload")
        return deepcopy(self._payload)


def _paginated(items: list[dict]) -> dict:
    return {
        "items": deepcopy(items),
        "pagination": {
            "page": 1,
            "perPage": len(items) or 1,
            "total": len(items),
            "totalPage": 1,
        },
    }


def _model(
    *,
    id: int = 1,
    name: str = "qwen-main",
    source: str = "huggingface",
    huggingface_repo_id: str | None = "Qwen/Qwen3-8B",
    model_scope_model_id: str | None = None,
    model_scope_file_path: str | None = None,
    local_path: str | None = None,
    state: str | None = None,
    backend_parameters: list[str] | None = None,
    speculative_config: dict | None = None,
    cluster_id: int = 1,
    replicas: int = 2,
    ready_replicas: int = 1,
) -> dict:
    model = {
        "id": id,
        "name": name,
        "source": source,
        "replicas": replicas,
        "ready_replicas": ready_replicas,
        "backend": "vLLM",
        "backend_parameters": backend_parameters,
        "speculative_config": speculative_config,
        "cluster_id": cluster_id,
        "placement_strategy": "binpack",
        "distributed_inference_across_workers": False,
        "categories": ["llm"],
        "meta": {"owner": "tests"},
        "created_at": "2026-05-17T09:00:00Z",
        "updated_at": "2026-05-17T10:00:00Z",
    }
    if state is not None:
        model["state"] = state
    if huggingface_repo_id is not None:
        model["huggingface_repo_id"] = huggingface_repo_id
    if model_scope_model_id is not None:
        model["model_scope_model_id"] = model_scope_model_id
    if model_scope_file_path is not None:
        model["model_scope_file_path"] = model_scope_file_path
    if local_path is not None:
        model["local_path"] = local_path
    return model


def _instance(
    *,
    id: int,
    state: str,
    updated_at: str,
    state_message: str | None = None,
    download_progress: float | None = None,
    worker_id: int = 11,
    worker_name: str = "worker-a",
) -> dict:
    return {
        "id": id,
        "name": f"qwen-main-{id}",
        "state": state,
        "state_message": state_message,
        "download_progress": download_progress,
        "model_id": 1,
        "model_name": "qwen-main",
        "worker_id": worker_id,
        "worker_name": worker_name,
        "cluster_id": 1,
        "backend": "vLLM",
        "port": 8000 + (id % 10),
        "ports": [8000 + (id % 10)],
        "pid": 1000 + id,
        "restart_count": 0,
        "gpu_indexes": [0],
        "gpu_addresses": ["0000:00:01.0"],
        "created_at": "2026-05-17T09:30:00Z",
        "updated_at": updated_at,
    }


def _route_target(
    *,
    id: int = 301,
    route_name: str = "qwen-main",
    route_id: int = 401,
    model_id: int = 1,
) -> dict:
    return {
        "id": id,
        "name": f"{route_name}-deployment",
        "route_id": route_id,
        "route_name": route_name,
        "model_id": model_id,
        "weight": 100,
        "state": "active",
    }


def _route_summary(
    *,
    id: int,
    name: str,
    effective_name: str | None = None,
) -> dict:
    payload = {
        "id": id,
        "name": name,
        "targets": 1,
        "ready_targets": 1,
    }
    if effective_name is not None:
        payload["effective_name"] = effective_name
    return payload


def _route_summaries_from_targets(targets: list[dict]) -> list[dict]:
    summaries: dict[int, dict] = {}
    for target in targets:
        route_id = target["route_id"]
        route_name = target["route_name"]
        summary = summaries.setdefault(
            route_id,
            {
                "id": route_id,
                "name": route_name,
                "effective_name": f"team-a/{route_name}",
                "targets": 0,
                "ready_targets": 0,
            },
        )
        summary["targets"] += 1
        if target.get("state") == "active":
            summary["ready_targets"] += 1
    return list(summaries.values())


if __name__ == "__main__":
    unittest.main()
