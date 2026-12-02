from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class LiveSmokeScriptTests(unittest.TestCase):
    def test_help_documents_live_capability_gates(self) -> None:
        result = subprocess.run(
            ["sh", "scripts/run_live_smoke.sh", "--help"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--capability-check", result.stdout)
        self.assertIn("--catalog-capability", result.stdout)
        self.assertIn("--readiness-check", result.stdout)
        self.assertIn("--scoped-key", result.stdout)
        self.assertIn("non-deployment environment gates", result.stdout)
        self.assertIn("read-only", result.stdout)
        self.assertIn('scope=["inference"]', result.stdout)
        self.assertIn("cluster-scoped Catalog", result.stdout)

    def test_shell_does_not_duplicate_the_cli_transport(self) -> None:
        script = (ROOT / "scripts" / "run_live_smoke.sh").read_text(encoding="utf-8")

        self.assertNotIn("urllib.request", script)
        self.assertNotIn("socket.create_connection", script)
        self.assertNotIn("Bearer", script)

    def test_default_runner_prefers_repo_venv_python(self) -> None:
        script = (ROOT / "scripts" / "run_live_smoke.sh").read_text(encoding="utf-8")

        self.assertIn('if [ -x ".venv/bin/python" ]; then', script)
        self.assertIn(
            'test_python="${GPUSTACK_LIVE_PYTHON:-$(default_live_python)}"', script
        )

    def test_capability_presets_include_catalog_cluster_scope_gate(self) -> None:
        script = (ROOT / "scripts" / "run_live_smoke.sh").read_text(encoding="utf-8")
        capability_branch = script.split("  capability_check)", 1)[1].split(
            "  catalog_capability)", 1
        )[0]
        catalog_branch = script.split("  catalog_capability)", 1)[1].split(
            "  readiness_check)", 1
        )[0]
        catalog_test = (
            "tests.live.test_cli_live_smoke.LiveCLISmokeTests."
            "test_catalog_cluster_scoped_specs_capability"
        )

        self.assertIn(catalog_test, capability_branch)
        self.assertIn(catalog_test, catalog_branch)

    def test_dotenv_does_not_override_preconfigured_environment(self) -> None:
        script = (ROOT / "scripts" / "run_live_smoke.sh").read_text(encoding="utf-8")

        self.assertIn('eval "existing=\\${$name+x}"', script)
        self.assertIn('if [ -n "$existing" ]; then', script)

    def test_strict_route_dependent_gates_fail_without_route(self) -> None:
        smoke = (ROOT / "tests" / "live" / "test_cli_live_smoke.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("def _require_live_route(self) -> str:", smoke)
        self.assertIn("_skip_or_fail(\n", smoke)
        self.assertNotIn(
            "raise unittest.SkipTest(\n"
            '            "No GPUStack model route with discoverable targets',
            smoke,
        )


if __name__ == "__main__":
    unittest.main()
