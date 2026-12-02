"""Shared fixture modules must not load test cases as dependencies."""

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
SUPPORT_MODULES = (
    "cli_runtime_support",
    "configuration_support",
    "deployment_cli_support",
    "recovery_workflow_support",
    "result_file_support",
    "rollout_support",
    "server_assessment_support",
)


@pytest.mark.parametrize("name", SUPPORT_MODULES)
def test_shared_fixtures_import_without_loading_test_modules(name):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib, sys; importlib.import_module(sys.argv[1]); "
            "print(*sorted(n for n in sys.modules if n.startswith('tests.unit.test_')), sep=chr(10))",
            f"tests.unit.{name}",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert not result.stdout.strip(), result.stdout
