from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.deploy.resource_remediation import (
    build_replan_command,
    build_resource_remediation,
)

GIB = 1024**3


class FakeCollection:
    def __init__(self, items: list[dict]) -> None:
        self.items = items

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        items = self.items
        if params and params.get("model_id") is not None:
            items = [
                item for item in items if item.get("model_id") == params["model_id"]
            ]
        return {
            "items": list(items),
            "pagination": {"totalPage": 1, "total": len(items)},
        }


class FakeClient:
    def __init__(self) -> None:
        self.models = FakeCollection(
            [
                {
                    "id": 26,
                    "name": "qwen3.8",
                    "cluster_id": 1,
                    "replicas": 1,
                    "ready_replicas": 1,
                },
                {
                    "id": 27,
                    "name": "stopped",
                    "cluster_id": 1,
                    "replicas": 0,
                    "ready_replicas": 0,
                },
            ]
        )
        self.model_instances = FakeCollection(
            [
                {
                    "id": 66,
                    "model_id": 26,
                    "state": "running",
                    "computed_resource_claim": {"vram": {"0": 92 * GIB}},
                }
            ]
        )


class ResourceRemediationTests(unittest.TestCase):
    def test_builds_manual_stop_restore_candidates_from_running_claims(self) -> None:
        remediation = build_resource_remediation(
            FakeClient(),
            target_cluster={"id": 1, "name": "local-gpu"},
            available_vram_bytes=10 * GIB,
            required_vram_floor_bytes=24 * GIB,
            reason_codes={"known_model_weights_exceed_available_vram"},
        )

        self.assertEqual(remediation["status"], "action_required")
        self.assertNotIn("shortfall_vram_floor_bytes", remediation)
        self.assertEqual(remediation["capacity_decision"], "server_evaluation_required")
        self.assertEqual(len(remediation["stop_candidates"]), 1)
        candidate = remediation["stop_candidates"][0]
        self.assertEqual(candidate["model_id"], 26)
        self.assertEqual(candidate["observed_vram_claim_bytes"], 92 * GIB)
        self.assertNotIn("satisfies_floor_if_stopped", candidate)
        self.assertEqual(candidate["stop_command"], "gpustackctl models stop --id 26")
        self.assertEqual(
            candidate["restore_command"],
            "gpustackctl models scale --id 26 --replicas 1",
        )
        self.assertTrue(remediation["requires_confirmation"])
        self.assertTrue(remediation["replan_required_after_action"])
        self.assertEqual(
            remediation["suggested_commands"][0],
            "gpustackctl models list --state ready --cluster-id 1",
        )

    def test_build_replan_command_emits_canonical_placement_strategy_flag(self) -> None:
        import shlex

        from gpustack_ctl.cli import build_parser

        command = build_replan_command(
            {
                "source": "huggingface",
                "model": "Qwen/Qwen3-8B",
                "cluster": 1,
                "backend": "vLLM",
                "replicas": 2,
                "distributed_across_workers": "false",
                "scheduling_preference": "spread",
            }
        )
        self.assertIsNotNone(command)
        assert command is not None
        self.assertIn("--placement-strategy spread", command)
        self.assertNotIn("--scheduling-preference", command)
        parsed = build_parser().parse_args(shlex.split(command)[1:])
        self.assertEqual(parsed.scheduling_preference, "spread")
        self.assertEqual(parsed.replicas, 2)

    def test_build_replan_command_preserves_catalog_spec_index(self) -> None:
        import shlex

        from gpustack_ctl.cli import build_parser

        command = build_replan_command(
            {
                "source": "catalog",
                "model_set_id": 8,
                "model_set_name": "Qwen3-8B",
                "catalog_spec_index": 0,
                "cluster": 1,
                "replicas": 1,
            }
        )
        self.assertIsNotNone(command)
        assert command is not None
        self.assertIn("--catalog-spec-index 0", command)
        parsed = build_parser().parse_args(shlex.split(command)[1:])
        self.assertEqual(parsed.source, "catalog")
        self.assertEqual(parsed.model_set_id, "8")
        self.assertEqual(parsed.model_set_name, "Qwen3-8B")
        self.assertEqual(parsed.catalog_spec_index, 0)
        self.assertEqual(parsed.cluster, "1")

        remediation = build_resource_remediation(
            FakeClient(),
            target_cluster={"id": 1, "name": "local-gpu"},
            available_vram_bytes=10 * GIB,
            required_vram_floor_bytes=24 * GIB,
            reason_codes={"known_model_weights_exceed_available_vram"},
            replan_command=command,
        )
        self.assertEqual(remediation["replan_command"], command)
        self.assertIn(command, remediation["suggested_commands"])

        second_command = build_replan_command(
            {
                "source": "catalog",
                "model_set_id": 8,
                "model_set_name": "Qwen3-8B",
                "catalog_spec_index": 2,
            }
        )
        self.assertIsNotNone(second_command)
        assert second_command is not None
        self.assertIn("--catalog-spec-index 2", second_command)

        without_index = build_replan_command(
            {
                "source": "catalog",
                "model_set_id": 8,
                "model_set_name": "Qwen3-8B",
            }
        )
        self.assertIsNotNone(without_index)
        assert without_index is not None
        self.assertNotIn("--catalog-spec-index", without_index)


if __name__ == "__main__":
    unittest.main()
