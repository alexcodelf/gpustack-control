"""Runtime acceptance can select a reviewed candidate without rewriting evidence."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.live.fresh_runtime_cases import runtime_change


@pytest.mark.parametrize("context_length", [256, 1024])
def test_candidate_context_updates_parameters_and_metadata(tmp_path, context_length):
    snapshot = {
        "restoration_complete": True,
        "configuration": {
            "backend_parameters": ["--max-model-len=512", "--enforce-eager"],
            "env": {"OMP_NUM_THREADS": "1"},
            "meta": {"max_model_len": 512},
        },
    }
    path = tmp_path / "baseline-snapshot.json"
    path.write_text(json.dumps(snapshot))
    run = SimpleNamespace(
        directory=tmp_path,
        state={"facts": {"inference_key_file": "private-key"}},
        owned=Mock(return_value={"id": 1}),
        data=Mock(side_effect=RuntimeError("Stop before network")),
        persist=Mock(),
        block=Mock(),
    )

    runtime_change(run, candidate_context_length=context_length)

    args = run.data.call_args.args
    changes = json.loads(args[args.index("--change-json") + 1])
    assert changes == {
        "backend_parameters": [f"--max-model-len={context_length}", "--enforce-eager"],
        "meta": {"max_model_len": context_length},
    }
    assert json.loads(path.read_text()) == snapshot


@pytest.mark.parametrize("context_length", [True, False, 0, -1, 512, 1.5, "1024"])
def test_invalid_or_unchanged_context_fails_before_io(context_length):
    with pytest.raises(AssertionError, match="positive integer different from 512"):
        runtime_change(SimpleNamespace(), candidate_context_length=context_length)
