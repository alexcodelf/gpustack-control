from __future__ import annotations

import json
import sys
import unittest
from enum import Enum
from io import StringIO
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import (
    APIError,
    ArgumentError,
    PlanExpiredError,
    PlanInvalidError,
    UserActionRequiredError,
    ValidationError,
    WaitTimeoutError,
)
from gpustack_ctl.core.value_utils import jsonable
from gpustack_ctl.deploy.deploy_executor import apply_deployment_plan, load_plan_payload
from gpustack_ctl.deploy.planner.contracts import compute_plan_hash
from gpustack_ctl.models.configuration_identity import configuration_digest
from tests.unit.server_assessment_support import evaluation_response, evaluation_stream


class DeployApplyTests(unittest.TestCase):
    def test_apply_unknown_outcome_through_cli_entrypoint(self) -> None:
        plan = _build_plan()
        client = FakeClient(
            model_create_error=ConnectionResetError("connection reset after create"),
            model_create_error_after_store=True,
        )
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
                    "deploy",
                    "apply",
                    "--plan-json",
                    json.dumps(plan),
                    "--confirm",
                    "--output",
                    "json",
                ]
            )

        payload = json.loads(stdout.getvalue())
        self.assertNotEqual(code, 0)
        self.assertEqual(payload["errors"][0]["code"], "write_outcome_unknown")
        self.assertEqual(payload["errors"][0]["details"]["request_outcome"], "unknown")
        self.assertEqual(client.models.create_calls, 1)

    def test_apply_rejects_nonfinite_wait_options_before_writes(self) -> None:
        for option in ("wait_timeout_seconds", "wait_interval_seconds"):
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(option=option, value=value):
                    client = FakeClient()
                    with self.assertRaises(ValidationError) as ctx:
                        apply_deployment_plan(
                            client,
                            raw_plan_payload=_build_plan(),
                            **{option: value},
                            confirmed=True,
                            expected_url="http://gpu.example",
                        )
                    self.assertEqual(client.models.created_items, [])
                    json.dumps(ctx.exception.details, allow_nan=False)

    def test_load_plan_payload_prefers_inline_json(self) -> None:
        payload = load_plan_payload(
            plan_file=None,
            plan_json='{"plan_id":"p","plan_hash":"h"}',
            stdin_text="",
        )
        self.assertEqual(payload["plan_id"], "p")

    def test_load_plan_payload_requires_explicit_source(self) -> None:
        with self.assertRaises(ValidationError) as ctx:
            load_plan_payload(
                plan_file=None, plan_json=None, stdin_text='{"plan_id":"p"}'
            )
        self.assertEqual(ctx.exception.code, "argument_error")

    def test_load_plan_payload_rejects_both_explicit_sources(self) -> None:
        with self.assertRaises(ValidationError) as ctx:
            load_plan_payload(
                plan_file="plan.json", plan_json='{"plan_id":"p"}', stdin_text=""
            )
        self.assertEqual(ctx.exception.code, "argument_error")

    def test_load_plan_payload_maps_missing_file_to_argument_error(self) -> None:
        with self.assertRaises(ArgumentError) as ctx:
            load_plan_payload(
                plan_file="/tmp/gpustackctl-missing-plan.json",
                plan_json=None,
                stdin_text="",
            )

        self.assertEqual(ctx.exception.details["source"], "--plan-file")
        self.assertEqual(
            ctx.exception.details["path"],
            "/tmp/gpustackctl-missing-plan.json",
        )

    def test_load_plan_payload_maps_invalid_json_to_plan_invalid(self) -> None:
        with self.assertRaises(PlanInvalidError) as ctx:
            load_plan_payload(
                plan_file=None,
                plan_json="{invalid",
                stdin_text="",
            )

        self.assertEqual(ctx.exception.details["source"], "--plan-json")

    def test_load_plan_payload_maps_empty_stdin_to_argument_error(self) -> None:
        with self.assertRaises(ArgumentError):
            load_plan_payload(plan_file="-", plan_json=None, stdin_text="  \n")

    def test_apply_rejects_zero_wait_interval_before_writes(self) -> None:
        client = FakeClient()

        with self.assertRaises(ValidationError) as ctx:
            apply_deployment_plan(
                client,
                raw_plan_payload=_build_plan(),
                wait_interval_seconds=0,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        self.assertEqual(ctx.exception.details["option"], "--wait-interval")
        self.assertEqual(client.models.created_items, [])

    def test_apply_creates_model_and_returns_route_info(self) -> None:
        plan = _build_plan()
        client = FakeClient()

        result, warnings = apply_deployment_plan(
            client,
            raw_plan_payload=plan,
            confirmed=True,
            expected_url="http://gpu.example",
        )

        self.assertEqual(result["model"]["name"], "qwen-qwen3-8b-deployment")
        self.assertEqual(result["route"]["name"], "qwen-qwen3-8b-deployment")
        self.assertNotIn("route_mutation", result)
        self.assertEqual(result["verification"]["configuration"], "matched")
        self.assertEqual(client.models.created_payloads[0]["backend"], "vLLM")
        self.assertEqual(
            client.models.created_payloads[0]["meta"][
                "gpustack_control_deployment_name"
            ],
            "qwen-qwen3-8b-deployment",
        )
        self.assertFalse(warnings)

    def test_apply_create_response_loss_reconciles_without_retry(self) -> None:
        plan = _build_plan()
        plan["environment"] = {"url": "http://gpu.example", "organization_id": "7"}
        plan["evaluation"]["context"]["requested_organization_id"] = "7"
        plan["plan_hash"] = compute_plan_hash(plan)
        plan["plan_id"] = "plan-" + plan["plan_hash"][:12]
        client = FakeClient(
            model_create_error=ConnectionResetError("connection reset after create"),
            model_create_error_after_store=True,
        )

        with self.assertRaises(APIError) as caught:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                expected_url="http://gpu.example",
                expected_organization_id="7",
                confirmed=True,
            )

        self.assertEqual(client.models.create_calls, 1)
        self.assertEqual(caught.exception.code, "write_outcome_unknown")
        details = caught.exception.details
        self.assertEqual(details["request_outcome"], "unknown")
        self.assertEqual(details["phase"], "create_model")
        self.assertEqual(details["reconciliation"]["status"], "found")
        self.assertEqual(details["reconciliation"]["ownership"], "plan_hash")
        self.assertTrue(details["partial_success"])
        self.assertEqual(details["identity"]["url"], "http://gpu.example")
        self.assertEqual(details["identity"]["server_url"], "http://gpu.example")
        self.assertEqual(details["identity"]["requested_organization_id"], "7")
        self.assertEqual(details["identity"]["tenant_context"]["status"], "unknown")
        self.assertIn("gpustackctl models status --id 100", details["recovery_command"])
        self.assertNotIn("models get", details["recovery_command"])

    def test_apply_create_client_rejection_is_failed_without_reconciliation(
        self,
    ) -> None:
        plan = _build_plan()
        client = FakeClient(model_create_error=FakeHTTPStatusError(409, "conflict"))

        with self.assertRaises(APIError) as caught:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        self.assertEqual(client.models.create_calls, 1)
        self.assertEqual(caught.exception.code, "api_error")
        self.assertEqual(caught.exception.details["request_outcome"], "failed")
        self.assertNotIn("reconciliation", caught.exception.details)

    def test_apply_missing_create_surface_reports_not_sent(self) -> None:
        plan = _build_plan()
        client = FakeClient()
        client.models.create = None

        with self.assertRaises(APIError) as caught:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        self.assertEqual(caught.exception.code, "write_not_sent")
        self.assertEqual(caught.exception.details["request_outcome"], "not_sent")

    def test_apply_wait_timeout_marks_create_succeeded_and_observation_pending(
        self,
    ) -> None:
        plan = _build_plan()
        client = FakeClient()

        with patch("gpustack_ctl.deploy.deployment_readiness.sleep"):
            with self.assertRaises(WaitTimeoutError) as caught:
                apply_deployment_plan(
                    client,
                    raw_plan_payload=plan,
                    wait=True,
                    wait_timeout_seconds=0,
                    confirmed=True,
                    expected_url="http://gpu.example",
                )

        details = caught.exception.details
        self.assertEqual(details["request_outcome"], "succeeded")
        self.assertEqual(details["phase"], "wait")
        self.assertTrue(details["partial_success"])
        self.assertEqual(details["model_id"], 100)
        self.assertTrue(
            any(
                command.endswith("gpustackctl models status --id 100")
                for command in details["recovery_commands"]
            )
        )

    def test_apply_rejects_blocked_status_before_writes(self) -> None:
        plan = _build_plan()
        plan["status"] = "blocked"
        plan["plan_hash"] = compute_plan_hash(plan)
        plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
        client = FakeClient()

        with self.assertRaises(UserActionRequiredError) as ctx:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        self.assertTrue(ctx.exception.details["replan_required"])
        self.assertEqual(client.models.created_items, [])

    def test_apply_rejects_explicit_blockers_before_writes(self) -> None:
        plan = _build_plan()
        plan["blockers"] = [{"code": "unsupported", "message": "unsupported"}]
        plan["plan_hash"] = compute_plan_hash(plan)
        plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
        client = FakeClient()

        with self.assertRaises(UserActionRequiredError) as ctx:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        self.assertEqual(ctx.exception.details["blockers"], plan["blockers"])
        self.assertEqual(client.models.created_items, [])

    def test_apply_rejects_expired_plan(self) -> None:
        plan = _build_plan(expires_at="2020-01-01T00:00:00Z")

        with self.assertRaises(PlanExpiredError):
            apply_deployment_plan(
                FakeClient(),
                raw_plan_payload=plan,
                confirmed=True,
                expected_url="http://gpu.example",
            )

    def test_apply_rejects_old_internal_v4_plan(self) -> None:
        plan = _build_plan()
        plan["plan_version"] = 4
        plan["plan_hash"] = compute_plan_hash(plan)
        plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"

        with self.assertRaises(PlanInvalidError) as ctx:
            apply_deployment_plan(
                FakeClient(),
                raw_plan_payload=plan,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        self.assertEqual(ctx.exception.details["reason"], "unsupported_plan_version")
        self.assertEqual(ctx.exception.details["provided_plan_version"], 4)
        self.assertEqual(ctx.exception.details["supported_plan_version"], 1)

    def test_apply_allows_non_semantic_resource_drift(self) -> None:
        plan = _build_plan()
        client = FakeClient(
            current_candidate={
                "cluster_id": 1,
                "cluster_name": "prod",
                "status": "deployable",
                "cluster_state": "ready",
                "ready_worker_count": 1,
                "ready_gpu_count": 2,
                "available_vram_bytes": 72,
                "enabled_backends": ["vllm", "sglang", "custom"],
            }
        )

        result, warnings = apply_deployment_plan(
            client,
            raw_plan_payload=plan,
            confirmed=True,
            expected_url="http://gpu.example",
        )

        self.assertEqual(result["model"]["name"], "qwen-qwen3-8b-deployment")
        self.assertEqual(
            result["resource_validation"]["validation_mode"], "server_assessment"
        )
        self.assertFalse(result["resource_validation"]["reservation"])
        self.assertFalse(warnings)

    def test_apply_leaves_route_creation_to_server_without_follow_up_writes(
        self,
    ) -> None:
        plan = _build_plan()
        client = FakeClient(route_put_status_code=409)
        result, _ = apply_deployment_plan(
            client,
            raw_plan_payload=plan,
            confirmed=True,
            expected_url="http://gpu.example",
        )
        self.assertEqual(result["verification"]["configuration"], "matched")
        self.assertEqual(client.http_client._client.put_calls, 0)
        self.assertEqual(client.models.deleted_ids, [])
        self.assertEqual(len(client.models.created_items), 1)

    def test_apply_rejects_revision_pinned_plan(self) -> None:
        plan = _build_plan()
        plan["requested"]["revision"] = "abc123"
        plan["plan_hash"] = compute_plan_hash(plan)
        plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"

        with self.assertRaises(PlanInvalidError):
            apply_deployment_plan(
                FakeClient(),
                raw_plan_payload=plan,
                confirmed=True,
                expected_url="http://gpu.example",
            )

    def test_apply_rejects_when_selected_cluster_is_no_longer_present(self) -> None:
        plan = _build_plan()
        client = FakeClient()
        client.http_client = FakeHTTPClient(
            {
                "items": [
                    {"id": 9, "name": "other", "state": "ready", "provider": "Docker"}
                ],
                "pagination": {"page": 1, "totalPage": 1, "total": 1},
            }
        )

        with self.assertRaises(PlanExpiredError):
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                confirmed=True,
                expected_url="http://gpu.example",
            )

    def test_apply_without_wait_reports_unobserved_route_without_deleting_model(
        self,
    ) -> None:
        plan = _build_plan()
        client = FakeClient(expose_route_targets=False, expose_route_summary=False)
        result, warnings = apply_deployment_plan(
            client,
            raw_plan_payload=plan,
            confirmed=True,
            expected_url="http://gpu.example",
        )
        self.assertIsNone(result["route"].get("route_id"))
        self.assertFalse(result["wait"]["completed"])
        self.assertEqual(result["verification"]["runtime"], "not_checked")
        self.assertTrue(warnings)
        self.assertEqual(client.models.deleted_ids, [])

    def test_apply_rejects_existing_deployment_name_collision(self) -> None:
        plan = _build_plan()
        client = FakeClient(
            existing_models=[{"id": 99, "name": "qwen-qwen3-8b-deployment"}]
        )

        with self.assertRaises(APIError) as ctx:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                confirmed=True,
                expected_url="http://gpu.example",
            )
        self.assertEqual(ctx.exception.details["status_code"], 409)
        self.assertEqual(ctx.exception.details["request_outcome"], "failed")
        self.assertEqual(client.models.create_calls, 1)

    def test_apply_warns_when_route_targets_are_not_immediately_observed(self) -> None:
        plan = _build_plan()
        client = FakeClient(route_targets=[])

        result, warnings = apply_deployment_plan(
            client,
            raw_plan_payload=plan,
            confirmed=True,
            expected_url="http://gpu.example",
        )

        self.assertEqual(result["route"]["name"], "qwen-qwen3-8b-deployment")
        self.assertEqual(result["route"]["target_count"], 0)
        self.assertEqual(warnings[0]["code"], "route_target_not_observed")

    def test_apply_degrades_when_route_target_collection_is_unavailable(self) -> None:
        plan = _build_plan()
        client = FakeClient(expose_route_targets=False)

        result, warnings = apply_deployment_plan(
            client,
            raw_plan_payload=plan,
            confirmed=True,
            expected_url="http://gpu.example",
        )

        self.assertEqual(result["route"]["name"], "qwen-qwen3-8b-deployment")
        self.assertEqual(result["route"]["route_id"], 301)
        self.assertEqual(result["route"]["target_count"], 1)
        self.assertEqual(result["route"]["ready_target_count"], 1)
        self.assertEqual(warnings[0]["code"], "route_target_lookup_unavailable")

    def test_apply_rejects_plan_missing_deployment_identity(self) -> None:
        plan = _build_plan()
        del plan["reviewed_spec"]["name"]
        plan["plan_hash"] = compute_plan_hash(plan)
        plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"

        with self.assertRaises(PlanInvalidError) as ctx:
            apply_deployment_plan(
                FakeClient(),
                raw_plan_payload=plan,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        self.assertEqual(ctx.exception.details["reason"], "assessed_plan_invalid")

    def test_apply_maps_local_path_payload(self) -> None:
        plan = _build_plan()
        plan["requested"]["source"] = "local_path"
        plan["requested"]["model"] = "/models/Qwen3-8B.gguf"
        plan["reviewed_spec"].pop("huggingface_repo_id")
        plan["reviewed_spec"].update(
            source="local_path",
            local_path="/models/Qwen3-8B.gguf",
            backend="Custom",
            name="local-qwen3-8b-deployment",
        )
        plan["evaluation"]["request"]["model_specs"] = [dict(plan["reviewed_spec"])]
        plan["backend_dependency"]["records"][0]["identity"].update(
            id=3, backend_name="custom"
        )
        plan["plan_hash"] = compute_plan_hash(plan)
        plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
        client = FakeClient(
            route_targets=[
                {
                    "id": 501,
                    "name": "local-qwen3-8b",
                    "route_id": 301,
                    "route_name": "local-qwen3-8b-deployment",
                    "model_id": 100,
                    "weight": 100,
                    "state": "active",
                }
            ]
        )

        result, warnings = apply_deployment_plan(
            client,
            raw_plan_payload=plan,
            confirmed=True,
            expected_url="http://gpu.example",
        )

        self.assertEqual(result["model"]["name"], "local-qwen3-8b-deployment")
        self.assertEqual(result["route"]["name"], "local-qwen3-8b-deployment")
        self.assertEqual(client.models.created_payloads[0]["source"], "local_path")
        self.assertEqual(
            client.models.created_payloads[0]["local_path"], "/models/Qwen3-8B.gguf"
        )
        self.assertFalse(warnings)

    def test_apply_rejects_catalog_snapshot_tampering_by_hash(self) -> None:
        plan = _build_catalog_plan()
        plan["evaluation"]["request"]["model_specs"][0]["huggingface_repo_id"] = (
            "Tampered/Model"
        )

        with self.assertRaises(PlanExpiredError) as ctx:
            apply_deployment_plan(
                FakeClient(),
                raw_plan_payload=plan,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        self.assertIn("expected_hash", ctx.exception.details)

    def test_apply_rejects_catalog_deployment_field_tampering_by_hash(self) -> None:
        plan = _build_catalog_plan()
        plan["reviewed_spec"]["backend_version"] = "9.9.9"

        with self.assertRaises(PlanExpiredError) as ctx:
            apply_deployment_plan(
                FakeClient(),
                raw_plan_payload=plan,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        self.assertIn("expected_hash", ctx.exception.details)

    def test_apply_waits_for_model_and_route_readiness(self) -> None:
        plan = _build_plan()
        client = FakeClient(
            ready_after_model_gets=1,
            route_targets=[],
            route_targets_ready_after_lists=2,
        )

        result, warnings = apply_deployment_plan(
            client,
            raw_plan_payload=plan,
            wait=True,
            wait_timeout_seconds=5,
            wait_interval_seconds=0.001,
            confirmed=True,
            expected_url="http://gpu.example",
        )

        self.assertEqual(result["model"]["ready_replicas"], 1)
        self.assertEqual(result["route"]["target_count"], 1)
        self.assertTrue(result["wait"]["requested"])
        self.assertTrue(result["wait"]["completed"])
        self.assertEqual(result["wait"]["attempts"], 2)
        self.assertTrue(result["wait"]["model_ready"])
        self.assertTrue(result["wait"]["route_ready"])
        self.assertTrue(result["wait"]["route_lookup_observed"])
        self.assertEqual(result["progress"][-1]["phase"], "ready")
        self.assertFalse(warnings)

    def test_apply_wait_sends_each_progress_snapshot_to_callback(self) -> None:
        plan = _build_plan()
        client = FakeClient(
            ready_after_model_gets=1,
            route_targets=[],
            route_targets_ready_after_lists=2,
        )
        snapshots: list[dict] = []

        result, _ = apply_deployment_plan(
            client,
            raw_plan_payload=plan,
            wait=True,
            wait_timeout_seconds=5,
            wait_interval_seconds=0.001,
            progress_callback=snapshots.append,
            confirmed=True,
            expected_url="http://gpu.example",
        )

        self.assertEqual([item["phase"] for item in snapshots], ["starting", "ready"])
        self.assertEqual(snapshots, result["progress"])

    def test_apply_wait_interrupt_returns_structured_follow_up(self) -> None:
        plan = _build_plan()
        client = FakeClient()

        with (
            patch(
                "gpustack_ctl.deploy.deploy_executor.wait_for_deployment_readiness",
                side_effect=KeyboardInterrupt,
            ),
            self.assertRaises(UserActionRequiredError) as ctx,
        ):
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                wait=True,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        self.assertEqual(ctx.exception.details["reason"], "wait_interrupted")
        self.assertEqual(ctx.exception.details["model"]["id"], 100)
        self.assertEqual(
            ctx.exception.details["model"]["name"],
            "qwen-qwen3-8b-deployment",
        )
        self.assertIn("models status", ctx.exception.details["suggested_commands"][0])
        self.assertEqual(len(client.models.created_items), 1)

    def test_apply_wait_times_out_when_model_never_becomes_ready(self) -> None:
        plan = _build_plan()

        with self.assertRaises(WaitTimeoutError) as ctx:
            apply_deployment_plan(
                FakeClient(),
                raw_plan_payload=plan,
                wait=True,
                wait_timeout_seconds=0.01,
                wait_interval_seconds=0.001,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        self.assertFalse(ctx.exception.details["wait"]["completed"])
        self.assertFalse(ctx.exception.details["wait"]["model_ready"])
        self.assertEqual(ctx.exception.details["model"]["ready_replicas"], 0)
        diagnostics = ctx.exception.details["diagnostics"]
        self.assertEqual(ctx.exception.details["progress"][-2]["phase"], "blocked")
        self.assertEqual(ctx.exception.details["progress"][-1]["phase"], "timeout")
        self.assertEqual(diagnostics["status"], "available")
        self.assertEqual(
            diagnostics["analysis"]["probable_causes"][0]["code"],
            "insufficient_vram",
        )
        self.assertIn("CUDA out of memory", diagnostics["logs"]["text"])
        self.assertLessEqual(len(diagnostics["logs"]["text"].encode("utf-8")), 65536)
        evidence = diagnostics["analysis"]["probable_causes"][0]["evidence"]
        self.assertTrue(any("CUDA out of memory" in item["text"] for item in evidence))

    def test_apply_wait_times_out_when_route_readiness_is_unobserved(self) -> None:
        plan = _build_plan()
        plan["plan_hash"] = compute_plan_hash(plan)
        plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
        client = FakeClient(
            expose_route_targets=False,
            expose_route_summary=False,
            ready_after_model_gets=0,
            model_instances=[
                {
                    "id": 905,
                    "name": "qwen-qwen3-8b-running",
                    "state": "running",
                    "state_message": None,
                    "model_id": 100,
                    "model_name": "qwen-qwen3-8b-deployment",
                    "worker_id": 12,
                    "worker_name": "worker-a",
                    "restart_count": 0,
                    "updated_at": "2026-05-17T00:00:02Z",
                }
            ],
            log_texts={905: "runtime is running"},
        )

        with self.assertRaises(WaitTimeoutError) as ctx:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                wait=True,
                wait_timeout_seconds=0,
                wait_interval_seconds=0.001,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        wait = ctx.exception.details["wait"]
        self.assertFalse(wait["completed"])
        self.assertTrue(wait["model_ready"])
        self.assertIsNone(wait["route_ready"])
        self.assertFalse(wait["route_lookup_observed"])
        self.assertEqual(
            ctx.exception.details["route"]["observation_source"],
            None,
        )
        self.assertEqual(
            ctx.exception.details["progress"][-2]["phase"],
            "runtime_readiness_not_reported",
        )
        self.assertEqual(ctx.exception.details["progress"][-1]["phase"], "timeout")

    def test_apply_wait_requires_explicit_route_readiness_evidence(self) -> None:
        plan = _build_plan()
        client = FakeClient(
            ready_after_model_gets=0,
            route_targets=[
                {
                    "id": 501,
                    "name": "qwen-qwen3-8b",
                    "route_id": 301,
                    "route_name": "qwen-qwen3-8b",
                    "model_id": 100,
                    "weight": 100,
                }
            ],
            model_instances=[
                {
                    "id": 906,
                    "name": "qwen-qwen3-8b-running",
                    "state": "running",
                    "state_message": None,
                    "model_id": 100,
                    "model_name": "qwen-qwen3-8b-deployment",
                    "worker_id": 12,
                    "worker_name": "worker-a",
                    "restart_count": 0,
                    "updated_at": "2026-05-17T00:00:02Z",
                }
            ],
            log_texts={906: "runtime is running"},
        )

        with self.assertRaises(WaitTimeoutError) as ctx:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                wait=True,
                wait_timeout_seconds=0,
                wait_interval_seconds=0.001,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        wait = ctx.exception.details["wait"]
        self.assertTrue(wait["model_ready"])
        self.assertFalse(wait["route_ready"])
        self.assertTrue(wait["route_lookup_observed"])
        self.assertEqual(ctx.exception.details["route"]["ready_target_count"], None)

    def test_apply_wait_timeout_diagnoses_incomplete_model_download(self) -> None:
        plan = _build_plan()
        client = FakeClient(
            model_instances=[
                {
                    "id": 902,
                    "name": "qwen-qwen3-8b-download",
                    "state": "downloading",
                    "state_message": None,
                    "model_id": 100,
                    "model_name": "qwen-qwen3-8b-deployment",
                    "worker_id": 12,
                    "worker_name": "worker-a",
                    "restart_count": 0,
                    "download_progress": 2.84,
                    "updated_at": "2026-05-17T00:00:02Z",
                }
            ],
            log_texts={
                902: "Preparing model files...\nmodel.safetensors: 2%| 16.8M/988M"
            },
        )

        with self.assertRaises(WaitTimeoutError) as ctx:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                wait=True,
                wait_timeout_seconds=0,
                wait_interval_seconds=0.001,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        diagnostics = ctx.exception.details["diagnostics"]
        self.assertEqual(ctx.exception.details["progress"][-2]["phase"], "downloading")
        self.assertEqual(ctx.exception.details["progress"][-1]["phase"], "timeout")
        analysis = diagnostics["analysis"]
        self.assertEqual(analysis["status"], "matched")
        self.assertEqual(
            analysis["probable_causes"][0]["code"],
            "model_files_downloading",
        )
        self.assertIn(
            {"source": "download_progress", "text": "download_progress=2.84"},
            analysis["probable_causes"][0]["evidence"],
        )
        self.assertIn(
            "Increase --wait-timeout for first-time deployments or pre-cache the model files.",
            analysis["suggested_actions"],
        )

    def test_apply_wait_stops_early_when_scheduler_has_no_suitable_workers(
        self,
    ) -> None:
        plan = _build_plan()
        client = FakeClient(
            route_targets=[],
            model_instances=[
                {
                    "id": 907,
                    "name": "qwen-qwen3-8b-pending",
                    "state": "pending",
                    "state_message": (
                        "No suitable workers.\n"
                        "The model requires approximately 24.38 GiB of VRAM.\n"
                        "The current available GPU only has 9.56 GiB allocatable VRAM."
                    ),
                    "model_id": 100,
                    "model_name": "qwen-qwen3-8b-deployment",
                    "worker_id": None,
                    "worker_name": None,
                    "restart_count": 0,
                    "updated_at": "2026-05-17T00:00:02Z",
                }
            ],
        )

        with (
            patch("gpustack_ctl.deploy.deployment_readiness.sleep") as mocked_sleep,
            self.assertRaises(UserActionRequiredError) as ctx,
        ):
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                wait=True,
                wait_timeout_seconds=30,
                wait_interval_seconds=1,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        details = ctx.exception.details
        self.assertEqual(details["reason"], "readiness_blocked")
        self.assertEqual(details["wait"]["attempts"], 1)
        self.assertEqual(details["progress"][-1]["phase"], "blocked")
        self.assertEqual(
            details["diagnostics"]["analysis"]["probable_causes"][0]["code"],
            "scheduler_no_suitable_workers",
        )
        self.assertEqual(mocked_sleep.call_count, 0)

    def test_apply_wait_timeout_diagnoses_unreported_runtime_readiness(self) -> None:
        plan = _build_plan()
        client = FakeClient(
            route_targets=[
                {
                    "id": 501,
                    "name": "qwen-qwen3-8b",
                    "route_id": 301,
                    "route_name": plan["reviewed_spec"]["name"],
                    "model_id": 100,
                    "weight": 100,
                    "state": _RouteTargetState.UNAVAILABLE,
                }
            ],
            model_instances=[
                {
                    "id": 904,
                    "name": "local-tiny-gpt2-starting",
                    "state": "starting",
                    "state_message": None,
                    "model_id": 100,
                    "model_name": "local-tiny-gpt2-deployment",
                    "worker_id": 12,
                    "worker_name": "worker-a",
                    "restart_count": 0,
                    "download_progress": 100.0,
                    "updated_at": "2026-05-17T00:00:02Z",
                }
            ],
            log_texts={
                904: "\n".join(
                    [
                        "Model files are ready.",
                        "Finished provisioning model instance local-tiny-gpt2-starting",
                        "Model loading took 0.0 GiB memory and 0.596699 seconds",
                        "Graph capturing finished in 2 secs, took 0.06 GiB",
                        "init engine (profile, create kv cache, warmup model) took 116.16 seconds",
                    ]
                )
            },
        )

        with self.assertRaises(WaitTimeoutError) as ctx:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                wait=True,
                wait_timeout_seconds=0,
                wait_interval_seconds=0.001,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        diagnostics = ctx.exception.details["diagnostics"]
        self.assertEqual(
            ctx.exception.details["progress"][-2]["phase"],
            "runtime_readiness_not_reported",
        )
        self.assertEqual(ctx.exception.details["progress"][-1]["phase"], "timeout")
        analysis = diagnostics["analysis"]
        self.assertEqual(analysis["status"], "matched")
        self.assertEqual(
            analysis["probable_causes"][0]["code"],
            "runtime_readiness_not_reported",
        )
        self.assertIn(
            {"source": "instance_state", "text": "state=starting"},
            analysis["probable_causes"][0]["evidence"],
        )
        self.assertIn(
            {"source": "download_progress", "text": "download_progress=100.0"},
            analysis["probable_causes"][0]["evidence"],
        )
        self.assertFalse(ctx.exception.details["wait"]["route_ready"])
        self.assertEqual(ctx.exception.details["route"]["ready_target_count"], 0)
        self.assertEqual(
            ctx.exception.details["route"]["targets"][0]["state"],
            "unavailable",
        )
        self.assertIn(
            "Inspect GPUStack server and worker logs for runtime health-check or readiness update failures.",
            analysis["suggested_actions"],
        )

    def test_apply_wait_timeout_uses_collected_started_port_log_as_runtime_signal(
        self,
    ) -> None:
        plan = _build_plan()
        client = FakeClient(
            route_targets=[
                {
                    "id": 501,
                    "name": "qwen-qwen3-8b",
                    "route_id": 301,
                    "route_name": plan["reviewed_spec"]["name"],
                    "model_id": 100,
                    "weight": 100,
                    "state": "unavailable",
                }
            ],
            model_instances=[
                {
                    "id": 905,
                    "name": "huggingfacetb-smollm2-135m-instruct-deployment-kLT43",
                    "state": "starting",
                    "state_message": None,
                    "model_id": 100,
                    "model_name": "smollm2-deployment",
                    "worker_id": 12,
                    "worker_name": "worker-a",
                    "restart_count": 0,
                    "download_progress": 100.0,
                    "updated_at": "2026-05-25T14:44:19Z",
                }
            ],
            log_texts={
                905: (
                    "Started model instance "
                    "huggingfacetb-smollm2-135m-instruct-deployment-kLT43 "
                    "on ports [40030]"
                )
            },
        )

        with self.assertRaises(WaitTimeoutError) as ctx:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                wait=True,
                wait_timeout_seconds=0,
                wait_interval_seconds=0.001,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        analysis = ctx.exception.details["diagnostics"]["analysis"]
        self.assertEqual(analysis["status"], "matched")
        self.assertEqual(
            analysis["probable_causes"][0]["code"],
            "runtime_readiness_not_reported",
        )
        self.assertIn(
            {
                "source": "logs",
                "text": (
                    "Started model instance "
                    "huggingfacetb-smollm2-135m-instruct-deployment-kLT43 "
                    "on ports [40030]"
                ),
            },
            analysis["probable_causes"][0]["evidence"],
        )
        self.assertFalse(ctx.exception.details["wait"]["route_ready"])
        self.assertEqual(ctx.exception.details["route"]["ready_target_count"], 0)

    def test_apply_wait_timeout_surfaces_runtime_bind_failure_as_blocked(self) -> None:
        plan = _build_plan()
        client = FakeClient(
            route_targets=[
                {
                    "id": 501,
                    "name": "qwen-qwen3-8b",
                    "route_id": 301,
                    "route_name": "qwen-qwen3-8b",
                    "model_id": 100,
                    "weight": 100,
                    "state": "unavailable",
                }
            ],
            model_instances=[
                {
                    "id": 907,
                    "name": "qwen-qwen3-8b-starting",
                    "state": "starting",
                    "state_message": None,
                    "model_id": 100,
                    "model_name": "qwen-qwen3-8b-deployment",
                    "worker_id": 12,
                    "worker_name": "worker-a",
                    "restart_count": 0,
                    "download_progress": 100.0,
                    "updated_at": "2026-05-17T00:00:02Z",
                }
            ],
            log_texts={907: "OSError: [Errno 99] Cannot assign requested address"},
        )

        with self.assertRaises(WaitTimeoutError) as ctx:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                wait=True,
                wait_timeout_seconds=0,
                wait_interval_seconds=0.001,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        diagnostics = ctx.exception.details["diagnostics"]
        self.assertEqual(
            diagnostics["analysis"]["probable_causes"][0]["code"],
            "runtime_bind_address_unavailable",
        )
        self.assertEqual(ctx.exception.details["progress"][-2]["phase"], "blocked")
        self.assertEqual(ctx.exception.details["progress"][-1]["phase"], "timeout")

    def test_apply_wait_timeout_preserves_diagnostics_unavailable_reason(self) -> None:
        plan = _build_plan()
        client = FakeClient(
            model_instances=[
                {
                    "id": 903,
                    "name": "unrelated-instance",
                    "state": "running",
                    "model_id": 999,
                    "model_name": "other-deployment",
                    "updated_at": "2026-05-17T00:00:02Z",
                }
            ]
        )

        with self.assertRaises(WaitTimeoutError) as ctx:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                wait=True,
                wait_timeout_seconds=0,
                wait_interval_seconds=0.001,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        diagnostics = ctx.exception.details["diagnostics"]
        self.assertEqual(diagnostics["status"], "unavailable")
        self.assertEqual(diagnostics["reason"]["code"], "validation_error")
        self.assertEqual(
            diagnostics["reason"]["details"]["model_id"],
            100,
        )

    def test_apply_wait_does_not_accept_route_summary_as_model_readiness(
        self,
    ) -> None:
        plan = _build_plan()
        client = FakeClient(
            expose_route_targets=False,
            ready_after_model_gets=1,
            route_summary_ready_after_calls=2,
        )

        with self.assertRaises(WaitTimeoutError) as ctx:
            apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                wait=True,
                wait_timeout_seconds=0.02,
                wait_interval_seconds=0.001,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        result = ctx.exception.details
        self.assertEqual(result["model"]["ready_replicas"], 1)
        self.assertEqual(result["route"]["route_id"], 301)
        self.assertEqual(result["route"]["ready_target_count"], 1)
        self.assertFalse(result["wait"]["completed"])
        self.assertFalse(result["wait"]["route_lookup_observed"])
        self.assertIsNone(result["wait"]["route_ready"])

    def test_apply_wait_tolerates_transient_model_poll_unavailability(self) -> None:
        plan = _build_plan()
        client = FakeClient(
            ready_after_model_gets=1,
            route_targets=[],
            route_targets_ready_after_lists=2,
            transient_model_get_failures=1,
        )

        with patch("gpustack_ctl.deploy.deployment_readiness.sleep") as mocked_sleep:
            result, warnings = apply_deployment_plan(
                client,
                raw_plan_payload=plan,
                wait=True,
                wait_timeout_seconds=5,
                wait_interval_seconds=1,
                confirmed=True,
                expected_url="http://gpu.example",
            )

        self.assertTrue(result["wait"]["completed"])
        warning_codes = {item["code"] for item in warnings}
        self.assertIn("model_readiness_poll_unavailable", warning_codes)
        self.assertEqual(mocked_sleep.call_count, 2)


class FakeModelsClient:
    def __init__(
        self,
        existing_items: list[dict] | None = None,
        *,
        ready_after_gets: int | None = None,
        transient_get_failures: int = 0,
        delete_status_code: int | None = None,
        create_error: BaseException | None = None,
        create_error_after_store: bool = False,
    ) -> None:
        self.existing_items = [dict(item) for item in (existing_items or [])]
        self.created_payloads: list[dict] = []
        self.created_items: list[dict] = []
        self.deleted_ids: list[int] = []
        self.ready_after_gets = ready_after_gets
        self.get_counts: dict[int, int] = {}
        self.transient_get_failures = transient_get_failures
        self.delete_status_code = delete_status_code
        self.create_error = create_error
        self.create_error_after_store = create_error_after_store
        self.create_calls = 0

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        items = [dict(item) for item in self.existing_items]
        items.extend(dict(item) for item in self.created_items)
        return {"items": items, "pagination": {"totalPage": 1, "total": len(items)}}

    def get(self, item_id: int, use_cache: bool = False) -> dict:
        if self.transient_get_failures > 0:
            self.transient_get_failures -= 1
            raise ConnectionResetError("Connection reset by peer")
        for item in self.created_items:
            if item["id"] != item_id:
                continue
            count = self.get_counts.get(item_id, 0) + 1
            self.get_counts[item_id] = count
            if self.ready_after_gets is not None and count >= self.ready_after_gets:
                item["ready_replicas"] = item["replicas"]
                item["updated_at"] = "2026-05-17T00:00:01Z"
            return dict(item)
        for item in self.existing_items:
            if item.get("id") == item_id:
                return dict(item)
        raise AssertionError(item_id)

    def create(self, payload: object) -> dict:
        self.create_calls += 1
        content = json.loads(payload.model_dump_json())
        self.created_payloads.append(content)
        if any(item.get("name") == content["name"] for item in self.existing_items):
            raise FakeHTTPStatusError(409, "same owner name conflict")
        ready_replicas = content["replicas"] if self.ready_after_gets == 0 else 0
        created = {
            **content,
            "id": 100,
            "name": content["name"],
            "source": content["source"],
            "cluster_id": content["cluster_id"],
            "replicas": content["replicas"],
            "ready_replicas": ready_replicas,
            "backend": content["backend"],
            "created_at": "2026-05-17T00:00:00Z",
            "updated_at": "2026-05-17T00:00:00Z",
            "meta": content.get("meta", {}),
        }
        self.created_items.append(created)
        if self.create_error is not None:
            if not self.create_error_after_store:
                self.created_items.pop()
            raise self.create_error
        return dict(created)

    def delete(self, item_id: int) -> None:
        self.deleted_ids.append(item_id)
        if self.delete_status_code is not None:
            raise FakeHTTPStatusError(self.delete_status_code, "delete failed")
        self.created_items = [
            item for item in self.created_items if item.get("id") != item_id
        ]


class FakeModelRouteTargetsClient:
    def __init__(
        self,
        items: list[dict] | None = None,
        *,
        ready_after_lists: int | None = None,
        eventual_items: list[dict] | None = None,
    ) -> None:
        self.items = [dict(item) for item in (items or [])]
        self.ready_after_lists = ready_after_lists
        self.eventual_items = (
            [dict(item) for item in eventual_items]
            if eventual_items is not None
            else [dict(item) for item in self.items]
        )
        self.list_calls = 0
        self.calls: list[dict] = []

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        self.list_calls += 1
        self.calls.append(dict(params or {}))
        items = self.items
        if (
            self.ready_after_lists is not None
            and self.list_calls >= self.ready_after_lists
        ):
            items = self.eventual_items
        if params and params.get("route_id") is not None:
            route_id = int(params["route_id"])
            items = [item for item in items if item.get("route_id") == route_id]
        if params and params.get("route_name") is not None:
            route_name = params["route_name"]
            items = [item for item in items if item.get("route_name") == route_name]
        if params and params.get("model_id") is not None:
            model_id = int(params["model_id"])
            items = [item for item in items if item.get("model_id") == model_id]
        return {
            "items": [dict(item) for item in items],
            "pagination": {"totalPage": 1, "total": len(items)},
        }

    def rename_route(self, route_id: int, route_name: str) -> None:
        for store in (self.items, self.eventual_items):
            for item in store:
                if item.get("route_id") == route_id:
                    item["route_name"] = route_name


class _RouteTargetState(Enum):
    UNAVAILABLE = "unavailable"


class FakeClient:
    def __init__(
        self,
        current_candidate: dict | None = None,
        *,
        existing_models: list[dict] | None = None,
        route_targets: list[dict] | None = None,
        route_targets_ready_after_lists: int | None = None,
        expose_route_targets: bool = True,
        expose_route_summary: bool = True,
        route_summaries: list[dict] | None = None,
        route_summary_ready_after_calls: int | None = None,
        ready_after_model_gets: int | None = None,
        transient_model_get_failures: int = 0,
        route_put_status_code: int | None = None,
        route_put_disconnect_after_apply: bool = False,
        model_delete_status_code: int | None = None,
        model_instances: list[dict] | None = None,
        log_texts: dict[int, str] | None = None,
        model_create_error: BaseException | None = None,
        model_create_error_after_store: bool = False,
    ) -> None:
        self.models = FakeModelsClient(
            existing_models,
            ready_after_gets=ready_after_model_gets,
            transient_get_failures=transient_model_get_failures,
            delete_status_code=model_delete_status_code,
            create_error=model_create_error,
            create_error_after_store=model_create_error_after_store,
        )
        self.model_instances = FakeModelInstancesClient(
            model_instances
            or [
                {
                    "id": 901,
                    "name": "qwen-qwen3-8b-instance",
                    "state": "error",
                    "state_message": "Worker reported CUDA out of memory.",
                    "model_id": 100,
                    "model_name": "qwen-qwen3-8b-deployment",
                    "worker_id": 12,
                    "worker_name": "worker-a",
                    "restart_count": 1,
                    "updated_at": "2026-05-17T00:00:02Z",
                }
            ]
        )
        self.log_texts = {
            901: "RuntimeError: CUDA out of memory while loading model",
            **(log_texts or {}),
        }
        default_route_targets = [
            {
                "id": 501,
                "name": "qwen-qwen3-8b",
                "route_id": 301,
                "route_name": "qwen-qwen3-8b-deployment",
                "model_id": 100,
                "weight": 100,
                "state": "active",
            }
        ]
        if expose_route_targets:
            self.model_route_targets = FakeModelRouteTargetsClient(
                route_targets if route_targets is not None else default_route_targets,
                ready_after_lists=route_targets_ready_after_lists,
                eventual_items=default_route_targets,
            )
        default_route_summaries = route_summaries or [
            {
                "id": 301,
                "name": "qwen-qwen3-8b-deployment",
                "targets": 1,
                "ready_targets": 1,
                "effective_name": "team-a/qwen-qwen3-8b-deployment",
            }
        ]
        candidate = current_candidate or {
            "cluster_id": 1,
            "cluster_name": "prod",
            "status": "deployable",
            "cluster_state": "ready",
            "ready_worker_count": 2,
            "ready_gpu_count": 4,
            "available_vram_bytes": 120,
            "enabled_backends": ["vllm", "sglang", "custom"],
        }
        self.workers = FakeListClient(_build_workers(candidate))
        self.inference_backends = FakeListClient(_build_backends(candidate))
        self.http_client = FakeHTTPClient(
            {
                "items": [
                    {
                        "id": candidate["cluster_id"],
                        "name": candidate["cluster_name"],
                        "state": candidate["cluster_state"],
                        "provider": "Docker",
                    }
                ],
                "pagination": {"totalPage": 1, "total": 1},
            },
            owner=self,
            route_summaries=default_route_summaries,
            route_summary_ready_after_calls=route_summary_ready_after_calls,
            expose_route_summary=expose_route_summary,
            route_put_status_code=route_put_status_code,
            route_put_disconnect_after_apply=route_put_disconnect_after_apply,
        )


class FakeListClient:
    def __init__(self, items: list[dict]) -> None:
        self._items = items

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        return {
            "items": list(self._items),
            "pagination": {"totalPage": 1, "total": len(self._items)},
        }


class FakeModelInstancesClient:
    def __init__(self, items: list[dict]) -> None:
        self.items = [dict(item) for item in items]

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        items = list(self.items)
        if params and params.get("model_id") is not None:
            model_id = int(params["model_id"])
            items = [item for item in items if item.get("model_id") == model_id]
        return {
            "items": [dict(item) for item in items],
            "pagination": {"totalPage": 1, "total": len(items)},
        }


class FakeHTTPXClient:
    def stream(self, method, url, **kwargs):
        if method == "GET":
            from contextlib import nullcontext

            return nullcontext(self.get(str(url), params=kwargs.get("params")))
        return evaluation_stream(method, url, **kwargs)

    def __init__(
        self,
        payload: dict,
        *,
        owner: object | None = None,
        route_summaries: list[dict] | None = None,
        route_summary_ready_after_calls: int | None = None,
        expose_route_summary: bool = True,
        route_put_status_code: int | None = None,
        route_put_disconnect_after_apply: bool = False,
    ) -> None:
        self._payload = payload
        self._owner = owner
        self._route_summaries = [dict(item) for item in (route_summaries or [])]
        self._route_summary_ready_after_calls = route_summary_ready_after_calls
        self._expose_route_summary = expose_route_summary
        self._route_put_status_code = route_put_status_code
        self._route_put_disconnect_after_apply = route_put_disconnect_after_apply
        self._route_summary_calls = 0
        self.put_calls = 0
        self.last_put_path: str | None = None
        self.last_put_content: dict | None = None

    def get(self, path: str, params: dict | None = None) -> object:
        if path in {"/clusters", "/v2/clusters"}:
            return FakeHTTPResponse(self._payload)
        if path == "/v2/inference-backends":
            return FakeHTTPResponse(
                self._owner.inference_backends.list(params=params, use_cache=False)
            )
        if path.startswith("/v2/models/"):
            model_id = int(path.rsplit("/", 1)[-1])
            # Snapshot readback is separate from the synthetic readiness polling clock.
            items = self._owner.models.created_items + self._owner.models.existing_items
            item = next((item for item in items if item.get("id") == model_id), None)
            return FakeHTTPResponse(
                dict(item) if item is not None else {},
                status_code=200 if item is not None else 404,
            )
        if path == "/v2/model-instances":
            model_instances = getattr(self._owner, "model_instances", None)
            if model_instances is None:
                return FakeHTTPResponse({"detail": "Not Found"}, status_code=404)
            return FakeHTTPResponse(
                jsonable(model_instances.list(params=params, use_cache=False))
            )
        if path in ("/v2/model-route-targets", "/model-route-targets"):
            route_targets = getattr(self._owner, "model_route_targets", None)
            if route_targets is None:
                return FakeHTTPResponse({"detail": "Not Found"}, status_code=404)
            return FakeHTTPResponse(
                jsonable(route_targets.list(params=params, use_cache=False))
            )
        if path == "/v2/model-routes":
            self._route_summary_calls += 1
            if not self._expose_route_summary:
                return FakeHTTPResponse(
                    {"items": [], "pagination": {"totalPage": 0, "total": 0}}
                )
            items = [dict(item) for item in self._route_summaries]
            if (
                self._route_summary_ready_after_calls is not None
                and self._route_summary_calls < self._route_summary_ready_after_calls
            ):
                items = [
                    {
                        **item,
                        "targets": 0,
                        "ready_targets": 0,
                    }
                    for item in items
                ]
            route_name = (params or {}).get("name")
            if isinstance(route_name, str) and route_name:
                items = [item for item in items if item.get("name") == route_name]
            return FakeHTTPResponse(
                {"items": items, "pagination": {"totalPage": 1, "total": len(items)}}
            )
        if path.endswith("/log-options"):
            return FakeHTTPResponse(
                {
                    "main_worker_id": 12,
                    "workers": [
                        {
                            "worker_id": 12,
                            "name": "worker-a",
                            "restarts": [
                                {"previous": False, "containers": ["default"]}
                            ],
                        }
                    ],
                }
            )
        if path.endswith("/logs"):
            instance_id = int(path.split("/")[2])
            return FakeHTTPResponse(text=self._owner.log_texts[instance_id])
        raise AssertionError(path)

    def put(
        self,
        path: str,
        content: str | None = None,
        params: dict | None = None,
        headers: dict | None = None,
    ) -> object:
        self.put_calls += 1
        self.last_put_path = path
        payload = json.loads(content or "{}")
        self.last_put_content = payload
        if not path.startswith("/v2/model-routes/"):
            raise AssertionError(path)
        if self._route_put_status_code is not None:
            return FakeHTTPResponse(
                {"message": "route update failed"},
                status_code=self._route_put_status_code,
            )
        route_id = int(path.rsplit("/", 1)[-1])
        route_name = payload["name"]
        for item in self._route_summaries:
            if item.get("id") == route_id:
                item["name"] = route_name
        route_targets = getattr(self._owner, "model_route_targets", None)
        rename_route = getattr(route_targets, "rename_route", None)
        if callable(rename_route):
            rename_route(route_id, route_name)
        if self._route_put_disconnect_after_apply:
            self._route_put_disconnect_after_apply = False
            raise ConnectionResetError("Connection reset by peer after route update")
        return FakeHTTPResponse({"id": route_id, "name": route_name})


class FakeHTTPClient:
    def __init__(
        self,
        payload: dict,
        *,
        owner: object | None = None,
        route_summaries: list[dict] | None = None,
        route_summary_ready_after_calls: int | None = None,
        expose_route_summary: bool = True,
        route_put_status_code: int | None = None,
        route_put_disconnect_after_apply: bool = False,
    ) -> None:
        self._client = FakeHTTPXClient(
            payload,
            owner=owner,
            route_summaries=route_summaries,
            route_summary_ready_after_calls=route_summary_ready_after_calls,
            expose_route_summary=expose_route_summary,
            route_put_status_code=route_put_status_code,
            route_put_disconnect_after_apply=route_put_disconnect_after_apply,
        )

    def get_httpx_client(self) -> FakeHTTPXClient:
        return self._client


class FakeHTTPResponse:
    def __init__(
        self,
        payload: dict | None = None,
        *,
        text: str | None = None,
        status_code: int = 200,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text if text is not None else json.dumps(payload)
        self.headers: dict[str, str] = {}
        self.content = self.text.encode("utf-8")

    def iter_bytes(self):
        return iter([self.content])

    def json(self) -> dict:
        if self._payload is None:
            raise ValueError("no json payload")
        return self._payload


class FakeHTTPStatusError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = message


def _build_plan(*, expires_at: str = "2099-01-01T00:00:00Z") -> dict:
    # Independent saved-plan fixture, not generated by the function under test.
    spec = {
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-8B",
        "name": "qwen-qwen3-8b-deployment",
        "backend": "vLLM",
        "replicas": 1,
        "categories": ["llm"],
        "placement_strategy": "binpack",
        "distributed_inference_across_workers": False,
    }
    cluster = {"id": 1, "name": "prod", "owner_principal_id": None, "created_at": None}
    evaluation = {
        "evaluation_version": 1,
        "status": "compatible",
        "request_outcome": "succeeded",
        "request": {"cluster_id": 1, "model_specs": [dict(spec)]},
        "result": evaluation_response()["results"][0],
        "result_redacted": False,
        "context": {
            "server_url": "http://gpu.example",
            "requested_organization_id": None,
            "effective_tenant": "unknown",
        },
    }
    plan = {
        "plan_version": 1,
        "plan_kind": "deployment",
        "status": "ready",
        "blockers": [],
        "created_at": "2026-05-17T00:00:00Z",
        "expires_at": expires_at,
        "environment": {"url": "http://gpu.example"},
        "requested": {"source": "huggingface", "model": "Qwen/Qwen3-8B"},
        "cluster": cluster,
        "evaluation": evaluation,
        "reviewed_spec": dict(spec),
        "default_changes": [],
        "backend_dependency": {
            "status": "bound",
            "records": [
                {
                    "target": "model",
                    "status": "bound",
                    "identity": {
                        "id": 1,
                        "backend_name": "vllm",
                        "owner_principal_id": None,
                        "created_at": None,
                        "scope_status": "unknown",
                    },
                    "resolved_version": None,
                    "configuration_hash": configuration_digest(
                        {
                            "enabled": True,
                            "is_built_in": True,
                            "default_version": None,
                            "version_config": None,
                            "built_in_version_config": None,
                        }
                    ),
                    "field_hashes": {
                        key: configuration_digest({key: value})
                        for key, value in {
                            "enabled": True,
                            "is_built_in": True,
                            "default_version": None,
                            "version_config": None,
                            "built_in_version_config": None,
                        }.items()
                    },
                    "image_identity": "digest_unknown",
                }
            ],
        },
    }
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
    return plan


def _build_catalog_plan() -> dict:
    plan = _build_plan()
    plan["requested"].update(
        source="catalog", model_set_id=8, model_set_name="Qwen3-8B"
    )
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
    return plan


def _build_workers(candidate: dict) -> list[dict]:
    worker_count = max(candidate["ready_worker_count"], 1)
    ready_worker_count = candidate["ready_worker_count"]
    ready_gpu_count = candidate["ready_gpu_count"]
    gpu_per_ready_worker = (
        max(ready_gpu_count // max(ready_worker_count, 1), 1)
        if ready_worker_count and ready_gpu_count
        else 0
    )
    gpu_remainder = (
        ready_gpu_count % max(ready_worker_count, 1) if ready_worker_count else 0
    )
    workers: list[dict] = []
    for index in range(worker_count):
        ready = index < candidate["ready_worker_count"]
        gpu_total = 40
        ready_gpu_slots = 0
        if ready:
            ready_gpu_slots = gpu_per_ready_worker + (1 if index < gpu_remainder else 0)
        gpu_available = (
            candidate["available_vram_bytes"] // max(ready_gpu_count, 1)
            if ready and ready_gpu_count
            else 0
        )
        workers.append(
            {
                "id": index + 1,
                "name": f"worker-{index + 1}",
                "cluster_id": candidate["cluster_id"],
                "state": "ready" if ready else "not_ready",
                "provider": "Docker",
                "ip": f"10.0.0.{index + 1}",
                "status": {
                    "gpu_devices": [
                        {
                            "index": gpu_index,
                            "name": "NVIDIA GPU",
                            "vendor": "nvidia",
                            "type": "cuda",
                            "memory": {
                                "total": gpu_total,
                                "used": gpu_total - gpu_available,
                                "allocated": gpu_total - gpu_available,
                                "is_unified_memory": False,
                            },
                        }
                        for gpu_index in range(ready_gpu_slots)
                    ]
                },
            }
        )
    return workers


def _build_backends(candidate: dict) -> list[dict]:
    return [
        {
            "id": index + 1,
            "backend_name": name,
            "enabled": True,
            "is_built_in": True,
            "default_version": None,
        }
        for index, name in enumerate(candidate["enabled_backends"])
    ]
