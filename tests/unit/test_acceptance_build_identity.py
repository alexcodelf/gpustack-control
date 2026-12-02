"""Acceptance identity includes the code judging success, not only the product."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from tests.live import deployment_acceptance


def test_build_identity_changes_when_acceptance_implementation_changes(tmp_path):
    directory = tmp_path / "tests/live"
    directory.mkdir(parents=True)
    path = directory / "deployment_acceptance.py"
    original = Path(deployment_acceptance.__file__).read_text()
    path.write_text(original)
    spec = importlib.util.spec_from_file_location("isolated_acceptance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    before = module.current_build()
    path.write_text(original + "\n# A different acceptance implementation.\n")
    after = module.current_build()
    assert before["source_digest"] == after["source_digest"]
    assert before["acceptance_digest"] != after["acceptance_digest"]
