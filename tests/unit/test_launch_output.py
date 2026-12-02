from __future__ import annotations

import sys
import unittest
from copy import deepcopy
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.deploy.launch_output import (
    write_launch_action_menu,
    write_launch_plan_review,
    write_launch_wait_progress,
)


class LaunchOutputTests(unittest.TestCase):
    def test_plan_review_shows_server_facts_without_backend_ranking(self) -> None:
        stream = StringIO()
        write_launch_plan_review(
            {
                "status": "ready",
                "reviewed_spec": {"backend": "vLLM", "replicas": 1},
                "evaluation": {"result": {"compatible": True}},
                "blockers": [],
            },
            stream=stream,
        )
        self.assertIn("Server result", stream.getvalue())
        self.assertIn("Exact reviewed specification", stream.getvalue())
        self.assertNotIn("backend alternatives", stream.getvalue())
        self.assertNotIn("Plan risk", stream.getvalue())
        self.assertNotIn("requires --confirm", stream.getvalue())
        self.assertIn("Choose action 1 to confirm", stream.getvalue())

    def test_plan_review_exposes_unknown_server_freshness_without_changing_data(
        self,
    ) -> None:
        for freshness in ({}, {"server_computed_at": None, "cache_age_seconds": None}):
            with self.subTest(freshness=freshness):
                plan = {
                    "status": "blocked",
                    "evaluation": {
                        "freshness": {
                            "requested_at": "2026-09-25T13:08:00+00:00",
                            "received_at": "2026-09-25T13:08:01+00:00",
                            **freshness,
                        },
                        "result": {"compatible": False},
                    },
                }
                original = deepcopy(plan)
                stream = StringIO()

                write_launch_plan_review(plan, stream=stream)

                self.assertIn("server_computed_at: unknown", stream.getvalue())
                self.assertIn("cache_age_seconds: unknown", stream.getvalue())
                self.assertIn("compatible: false", stream.getvalue())
                self.assertEqual(plan, original)

    def test_plan_review_preserves_known_server_freshness(self) -> None:
        stream = StringIO()
        write_launch_plan_review(
            {
                "evaluation": {
                    "freshness": {
                        "server_computed_at": "2026-09-25T13:08:00+00:00",
                        "cache_age_seconds": 0,
                    },
                },
            },
            stream=stream,
        )
        self.assertIn(
            "server_computed_at: 2026-09-25T13:08:00+00:00", stream.getvalue()
        )
        self.assertIn("cache_age_seconds: 0", stream.getvalue())
        self.assertNotIn("cache_age_seconds: unknown", stream.getvalue())

    def test_refresh_menu_does_not_promise_a_cache_bypass(self) -> None:
        stream = StringIO()
        write_launch_action_menu(
            {"status": "blocked"}, stream=stream, apply_available=False
        )
        self.assertIn("Server may use cached results", stream.getvalue())
        self.assertIn("Apply unavailable (blocked)", stream.getvalue())

    def test_wait_progress_shows_download_percentage_and_next_check(self) -> None:
        stream = StringIO()

        write_launch_wait_progress(
            {
                "phase": "downloading",
                "download_progress": 30.92,
                "message": "Model files are still downloading.",
                "next_check_seconds": 15,
            },
            stream=stream,
        )

        self.assertEqual(
            stream.getvalue(),
            "[deploy] downloading | 30.92% | Model files are still downloading. | next check 15s\n",
        )

    def test_wait_progress_omits_next_check_after_ready(self) -> None:
        stream = StringIO()

        write_launch_wait_progress(
            {
                "phase": "ready",
                "message": "Model and route readiness were verified.",
            },
            stream=stream,
        )

        self.assertEqual(
            stream.getvalue(),
            "[deploy] ready | Model and route readiness were verified.\n",
        )


if __name__ == "__main__":
    unittest.main()
