"""Test that real benchmark cases use the documented prompt-file format."""

from __future__ import annotations

import pytest

from gpustack_ctl.inference.benchmark import load_prompts_file
from tests.live.fresh_cli_support import FreshRun, require


def test_one_line_fixture_is_exactly_one_prompt(tmp_path):
    path = tmp_path / "prompts.txt"
    path.write_text("Reply with OK.\n", encoding="utf-8")
    prompts, digest = load_prompts_file(str(path))
    assert prompts == ["Reply with OK."]
    assert len(digest) == 64


def test_pretty_json_is_not_a_one_prompt_dataset(tmp_path):
    path = tmp_path / "prompts.json"
    path.write_text('[\n  "Reply with OK."\n]\n', encoding="utf-8")
    prompts, _ = load_prompts_file(str(path))
    assert len(prompts) == 3
    with pytest.raises(AssertionError):
        require(prompts == ["Reply with OK."], "Wrong input encoding")


def test_plan_identity_rejects_existing_shared_model_even_inside_run_directory(
    tmp_path,
):
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".env").write_text(
        "GPUSTACK_URL=http://example.invalid\nGPUSTACK_API_KEY=test-key\n"
    )
    directory = tmp_path / "run"
    directory.mkdir(mode=0o700)
    run = FreshRun(root, directory, tmp_path / "cli")
    run.remember("models", "own", {"id": 43, "name": run.prefix + "-model"})
    run.remember("routes", "own", {"id": 71, "name": run.prefix + "-model"})
    run.require_owned_identity({"model_id": 43, "route_id": 71})
    with pytest.raises(AssertionError, match="run-owned"):
        run.require_owned_identity({"model_id": 30, "route_id": 71})
