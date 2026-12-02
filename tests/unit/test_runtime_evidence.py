from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.runtime.runtime_evidence import (
    analyze_runtime_evidence,
    phase_for_runtime_cause,
)


class RuntimeEvidenceTests(unittest.TestCase):
    def test_runtime_cause_owns_readiness_phase_mapping(self) -> None:
        self.assertEqual(phase_for_runtime_cause("runner_image_pull_failed"), "blocked")
        self.assertEqual(
            phase_for_runtime_cause("runtime_readiness_not_reported"),
            "runtime_readiness_not_reported",
        )
        self.assertIsNone(phase_for_runtime_cause("download_network_failed"))

    def test_no_suitable_workers_is_a_blocked_scheduler_result(self) -> None:
        analysis = analyze_runtime_evidence(
            log_text="",
            selected_instance={
                "state": "pending",
                "state_message": (
                    "No suitable workers.\n"
                    "The model requires approximately 24.38 GiB of VRAM.\n"
                    "The current available GPU only has 9.56 GiB allocatable VRAM."
                ),
            },
        )

        self.assertEqual(analysis["status"], "matched")
        self.assertEqual(
            [item["code"] for item in analysis["probable_causes"]],
            ["scheduler_no_suitable_workers", "insufficient_vram"],
        )
        self.assertEqual(
            phase_for_runtime_cause("scheduler_no_suitable_workers"), "blocked"
        )

    def test_traceback_line_number_is_not_an_authentication_status(self) -> None:
        analysis = analyze_runtime_evidence(
            log_text=(
                'File "/usr/lib/python3.11/concurrent/futures/_base.py", '
                "line 401, in __get_result\n"
                "ValueError: Invalid label value 'demo-instance'"
            ),
            selected_instance={"state": "error"},
        )

        codes = {item["code"] for item in analysis["probable_causes"]}
        self.assertNotIn("model_source_auth_failed", codes)
        self.assertIn("runtime_label_invalid", codes)

    def test_runtime_label_failure_has_specific_cause(self) -> None:
        analysis = analyze_runtime_evidence(
            log_text=(
                "ValueError: Invalid label value 'demo-instance'. "
                "It must contain no more than 63 characters."
            ),
            selected_instance={"state": "error"},
        )

        self.assertEqual(
            [item["code"] for item in analysis["probable_causes"]],
            ["runtime_label_invalid"],
        )

    def test_runtime_bind_failure_is_reported_as_specific_blocker(self) -> None:
        analysis = analyze_runtime_evidence(
            log_text="OSError: [Errno 99] Cannot assign requested address",
            selected_instance={"state": "starting", "download_progress": 100},
        )

        self.assertEqual(analysis["status"], "matched")
        self.assertEqual(
            [item["code"] for item in analysis["probable_causes"]],
            ["runtime_bind_address_unavailable"],
        )
        self.assertEqual(
            analysis["probable_causes"][0]["evidence"][0],
            {
                "source": "logs",
                "text": "OSError: [Errno 99] Cannot assign requested address",
            },
        )

    def test_distributed_store_failure_supersedes_generic_network_failure(
        self,
    ) -> None:
        analysis = analyze_runtime_evidence(
            log_text=(
                "TCPStore failed to connect to 172.17.0.3:29500: Connection refused"
            ),
            selected_instance={"state": "starting", "download_progress": 100},
        )

        self.assertEqual(
            [item["code"] for item in analysis["probable_causes"]],
            ["distributed_store_unreachable"],
        )
        self.assertNotIn(
            "download_network_failed",
            {item["code"] for item in analysis["probable_causes"]},
        )

    def test_runner_image_pull_failure_supersedes_generic_network_failure(
        self,
    ) -> None:
        analysis = analyze_runtime_evidence(
            log_text=(
                "Failed to pull runner image gpustack/runner:v1: connection refused"
            ),
            selected_instance={"state": "scheduled"},
        )

        self.assertEqual(
            [item["code"] for item in analysis["probable_causes"]],
            ["runner_image_pull_failed"],
        )

    def test_startup_evidence_reports_unpropagated_readiness(self) -> None:
        analysis = analyze_runtime_evidence(
            log_text="\n".join(
                [
                    "Model files are ready.",
                    "Started model instance demo on ports [40030]",
                ]
            ),
            selected_instance={
                "state": "starting",
                "download_progress": 100.0,
                "worker_name": "worker-a",
            },
        )

        self.assertEqual(
            [item["code"] for item in analysis["probable_causes"]],
            ["runtime_readiness_not_reported"],
        )
        self.assertIn(
            {"source": "download_progress", "text": "download_progress=100.0"},
            analysis["probable_causes"][0]["evidence"],
        )

    def test_downloading_state_reports_progress_evidence(self) -> None:
        analysis = analyze_runtime_evidence(
            log_text="Preparing model files",
            selected_instance={
                "state": "downloading",
                "download_progress": 2.84,
                "worker_name": "worker-a",
            },
        )

        self.assertEqual(
            [item["code"] for item in analysis["probable_causes"]],
            ["model_files_downloading"],
        )
        self.assertIn(
            {"source": "download_progress", "text": "download_progress=2.84"},
            analysis["probable_causes"][0]["evidence"],
        )

    def test_generic_model_source_network_failure_remains_supported(self) -> None:
        analysis = analyze_runtime_evidence(
            log_text="Model download failed: temporary failure in name resolution",
            selected_instance={"state": "error"},
        )

        self.assertEqual(
            [item["code"] for item in analysis["probable_causes"]],
            ["download_network_failed"],
        )


if __name__ == "__main__":
    unittest.main()
