from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.core.errors import (
    UserActionRequiredError,
    ValidationError,
    WaitTimeoutError,
)
from gpustack_ctl.deploy.deployment_readiness import (
    ReadinessWaitResult,
    wait_for_existing_model_readiness,
)


class ExistingModelWaitTests(unittest.TestCase):
    def test_wait_reports_resource_remediation_for_scheduler_vram_block(self) -> None:
        model = {
            "id": 28,
            "name": "huihui-qwen",
            "source": "huggingface",
            "huggingface_repo_id": "shawnw3i/Huihui-Qwen3.8-27B-abliterated-AWQ-MTP",
            "cluster_id": 1,
            "replicas": 1,
            "ready_replicas": 0,
            "backend": "vLLM",
            "distributed_inference_across_workers": False,
            "placement_strategy": "binpack",
        }
        client = _BlockedWaitClient(model)

        with self.assertRaises(UserActionRequiredError) as ctx:
            wait_for_existing_model_readiness(
                client,
                initial_model=model,
                default_route_name="huihui-qwen",
                timeout_seconds=30,
                interval_seconds=2,
            )

        details = ctx.exception.details
        remediation = details["resource_remediation"]
        self.assertEqual(details["reason"], "readiness_blocked")
        self.assertEqual(remediation["target_cluster"]["id"], 1)
        self.assertEqual(remediation["stop_candidates"][0]["model_id"], 26)
        self.assertNotIn(
            "satisfies_floor_if_stopped", remediation["stop_candidates"][0]
        )
        self.assertEqual(remediation["capacity_decision"], "server_evaluation_required")
        self.assertEqual(
            remediation["stop_candidates"][0]["observed_vram_claim_bytes"],
            92 * 1024**3,
        )
        self.assertTrue(remediation["replan_required_after_action"])
        self.assertEqual(details["state"], "waiting")
        self.assertEqual(details["reason"], "readiness_blocked")
        self.assertEqual(
            remediation["stop_candidates"][0]["stop_command"],
            "gpustackctl models stop --id 26",
        )
        self.assertEqual(
            remediation["replan_command"],
            "gpustackctl deploy plan --source huggingface --model shawnw3i/Huihui-Qwen3.8-27B-abliterated-AWQ-MTP --cluster-id 1 --backend vLLM --replicas 1 --distributed-across-workers false --placement-strategy binpack",
        )
        self.assertFalse(remediation["automatic_stop"])

    def test_wait_reuses_deployment_readiness_for_resolved_model(self) -> None:
        model = {
            "id": 42,
            "name": "qwen-main",
            "source": "huggingface",
            "replicas": 1,
            "ready_replicas": 0,
            "backend": "vLLM",
            "cluster_id": 1,
        }
        observed = {
            **model,
            "ready_replicas": 1,
            "server_only_field": {"mode": "future"},
        }
        route = {
            "name": "qwen-main",
            "route_id": 7,
            "target_count": 1,
            "ready_target_count": 1,
            "targets": [],
            "observation_source": "model_route_targets",
        }
        wait = {
            "requested": True,
            "completed": True,
            "attempts": 2,
        }
        client = object()

        with patch(
            "gpustack_ctl.deploy.deployment_readiness.wait_for_deployment_readiness",
            return_value=ReadinessWaitResult(
                model=observed,
                route=route,
                warnings=[{"code": "route_warning"}],
                wait=wait,
                progress=[{"phase": "ready"}],
            ),
        ) as readiness:
            result, warnings = wait_for_existing_model_readiness(
                client,
                initial_model=model,
                default_route_name=None,
                timeout_seconds=30,
                interval_seconds=2,
            )

        self.assertEqual(result["model"]["id"], 42)
        self.assertNotIn("server_only_field", result["model"])
        self.assertEqual(result["route"], route)
        self.assertEqual(result["wait"], wait)
        self.assertEqual(result["progress"][-1]["phase"], "ready")
        self.assertEqual(warnings, [{"code": "route_warning"}])
        readiness.assert_called_once_with(
            client,
            initial_model=model,
            model_id=42,
            expected_replicas=1,
            default_route_name="qwen-main",
            timeout_seconds=30,
            interval_seconds=2,
            operation_name="models wait",
            expected_route_id=None,
            progress_callback=None,
            generation_check=None,
            start_time=None,
            discover_existing_route=True,
        )

    def test_wait_rejects_stopped_model_before_polling(self) -> None:
        model = {
            "id": 42,
            "name": "qwen-main",
            "replicas": 0,
            "ready_replicas": 0,
        }

        with (
            patch(
                "gpustack_ctl.deploy.deployment_readiness.wait_for_deployment_readiness"
            ) as readiness,
            self.assertRaises(ValidationError) as ctx,
        ):
            wait_for_existing_model_readiness(
                object(),
                initial_model=model,
                default_route_name=None,
                timeout_seconds=30,
                interval_seconds=2,
            )

        self.assertEqual(ctx.exception.details["model_id"], 42)
        self.assertEqual(ctx.exception.details["replicas"], 0)
        self.assertEqual(ctx.exception.details["reason"], "model_stopped")
        self.assertEqual(ctx.exception.details["request_outcome"], "not_sent")
        self.assertIn("models status --id 42", ctx.exception.details["next_action"])
        readiness.assert_not_called()

    def test_wait_preserves_route_selector_as_default_route_name(self) -> None:
        model = {
            "id": 42,
            "name": "qwen-main",
            "replicas": 1,
            "ready_replicas": 0,
        }
        route = {
            "name": "team-a/qwen",
            "route_id": 7,
            "target_count": 1,
            "ready_target_count": 1,
            "targets": [],
            "observation_source": "model_route_targets",
        }

        with patch(
            "gpustack_ctl.deploy.deployment_readiness.wait_for_deployment_readiness",
            return_value=ReadinessWaitResult(
                model={**model, "ready_replicas": 1},
                route=route,
                warnings=[],
                wait={"requested": True, "completed": True, "attempts": 1},
                progress=[{"phase": "ready"}],
            ),
        ) as readiness:
            result, warnings = wait_for_existing_model_readiness(
                object(),
                initial_model=model,
                default_route_name="team-a/qwen",
                timeout_seconds=30,
                interval_seconds=2,
            )

        self.assertEqual(result["route"]["name"], "team-a/qwen")
        self.assertEqual(warnings, [])
        self.assertEqual(
            readiness.call_args.kwargs["default_route_name"], "team-a/qwen"
        )
        self.assertEqual(result["state"], "ready")
        self.assertEqual(result["phase"], "ready")
        self.assertIsNone(result["reason"])
        self.assertEqual(result["identity"]["route_id"], 7)
        self.assertEqual(result["next_actions"][0]["kind"], "observe")

    def test_wait_with_roles_reports_read_timeout_as_structured_error(self) -> None:
        model = {
            "id": 7,
            "name": "grouped",
            "replicas": 2,
            "roles": [{"name": "prefill", "replicas": 1}],
        }

        class SlowAdapter:
            def get_item_json(self, *args, **kwargs):
                time.sleep(0.2)
                return model

        with (
            patch(
                "gpustack_ctl.deploy.deployment_readiness.adapt_client",
                return_value=SlowAdapter(),
            ),
            self.assertRaises(WaitTimeoutError) as ctx,
        ):
            wait_for_existing_model_readiness(
                object(),
                initial_model=model,
                default_route_name="grouped",
                timeout_seconds=0.05,
                interval_seconds=0.01,
            )

        self.assertEqual(ctx.exception.code, "wait_timeout")
        self.assertEqual(ctx.exception.details["reason"], "readiness_read_timeout")
        self.assertEqual(ctx.exception.details["model_id"], 7)
        self.assertFalse(ctx.exception.details["complete"])

    def test_role_preload_shares_the_polling_deadline(self) -> None:
        model = {
            "id": 7,
            "name": "grouped",
            "replicas": 1,
            "roles": [{"name": "prefill", "replicas": 1}],
        }
        for timeout, elapsed, remaining in ((0.1, 0.08, 0.02), (0, 2, 3)):
            with self.subTest(timeout=timeout):
                clock = [100.0]
                budgets = []

                class Adapter:
                    def get_item_json(
                        self, *args, clock=clock, elapsed=elapsed, **kwargs
                    ):
                        clock[0] += elapsed
                        return model

                def observe(seconds, operation, budgets=budgets):
                    budgets.append(seconds)
                    if len(budgets) == 1:
                        return operation()
                    raise WaitTimeoutError("Polling deadline probe.")

                with (
                    patch(
                        "gpustack_ctl.deploy.deployment_readiness.adapt_client",
                        return_value=Adapter(),
                    ),
                    patch(
                        "gpustack_ctl.deploy.deployment_readiness.monotonic",
                        side_effect=lambda clock=clock: clock[0],
                    ),
                    patch(
                        "gpustack_ctl.deploy.deployment_readiness.bounded_read",
                        side_effect=observe,
                    ),
                    self.assertRaises(WaitTimeoutError),
                ):
                    wait_for_existing_model_readiness(
                        object(),
                        initial_model=model,
                        default_route_name="grouped",
                        timeout_seconds=timeout,
                        interval_seconds=0.01,
                    )

                self.assertEqual(len(budgets), 2)
                self.assertAlmostEqual(budgets[0], timeout or 5)
                self.assertAlmostEqual(budgets[1], remaining)


class _BlockedWaitClient:
    def __init__(self, model: dict) -> None:
        self.models = _ItemsClient(
            [
                model,
                {
                    "id": 26,
                    "name": "qwen3.8",
                    "source": "huggingface",
                    "cluster_id": 1,
                    "replicas": 1,
                    "ready_replicas": 1,
                },
            ]
        )
        self.model_instances = _ItemsClient(
            [
                {
                    "id": 67,
                    "model_id": 28,
                    "state": "pending",
                    "state_message": (
                        "No suitable workers. The model requires approximately "
                        "24.38 GiB of VRAM. The current available GPU only has "
                        "9.56 GiB allocatable VRAM."
                    ),
                    "cluster_id": 1,
                },
                {
                    "id": 66,
                    "model_id": 26,
                    "state": "running",
                    "computed_resource_claim": {"vram": {"0": 92 * 1024**3}},
                    "cluster_id": 1,
                },
            ]
        )
        self.model_route_targets = _ItemsClient(
            [
                {
                    "id": 25,
                    "model_id": 28,
                    "route_id": 26,
                    "route_name": "huihui-qwen",
                    "state": "unavailable",
                }
            ]
        )


class _ItemsClient:
    def __init__(self, items: list[dict]) -> None:
        self.items = items

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        model_id = (params or {}).get("model_id")
        items = self.items
        if model_id is not None:
            items = [item for item in items if item.get("model_id") == model_id]
        return {
            "items": [dict(item) for item in items],
            "pagination": {"totalPage": 1, "total": len(items)},
        }

    def get(self, item_id: int, use_cache: bool = False) -> dict:
        for item in self.items:
            if item.get("id") == item_id:
                return dict(item)
        raise AssertionError(item_id)


if __name__ == "__main__":
    unittest.main()
