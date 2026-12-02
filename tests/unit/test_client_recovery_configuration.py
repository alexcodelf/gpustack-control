"""The real test specification must survive observation, snapshot and restore.

These assertions test configuration persistence, not process thread counts.
"""

from __future__ import annotations

import copy
import json

import pytest

from gpustack_ctl.core.errors import CLIError
from gpustack_ctl.deploy.deployment_change import (
    apply_model_change_plan,
    build_model_change_plan,
    build_restore_plan,
)
from gpustack_ctl.models.configuration_identity import (
    compare_configuration_revisions,
    configuration_digest,
    configuration_revision,
)
from gpustack_ctl.models.configuration_policy import backend_parameters_issue
from gpustack_ctl.models.configuration_snapshot import load_snapshot
from gpustack_ctl.models.model_observation import ModelSelector
from gpustack_ctl.runtime.vllm_runtime import parse_startup
from tests.unit.configuration_support import legacy_model, schema_document
from tests.unit.recovery_workflow_support import service, snapshot_for

PARAMETERS = [
    "--gpu-memory-utilization=0.035",
    "--max-model-len=512",
    "--max-num-seqs=1",
    "--max-num-batched-tokens=512",
    "--enforce-eager",
]


def recovery_model():
    model = legacy_model()
    model.update(
        backend="vLLM",
        backend_parameters=list(PARAMETERS),
        env={"OMP_NUM_THREADS": "1"},
        meta={},
    )
    return model


@pytest.mark.parametrize(
    "parameters",
    [
        PARAMETERS,
        ["--enforce-eager"],
        ["--no-enforce-eager"],
        ["--enforce-eager=true"],
        ["--no-enforce-eager=false"],
        ["--enforce-eager", "false"],
    ],
)
def test_eager_boolean_flags_preserve_original_argv(parameters):
    original = copy.deepcopy(parameters)
    assert backend_parameters_issue(parameters, "vLLM") is None
    assert parameters == original


@pytest.mark.parametrize(
    "parameters",
    [
        ["--enforce-eager", "--no-enforce-eager"],
        ["--no-enforce-eager", "--enforce-eager"],
        ["--enforce-eager", "--enforce-eager"],
        ["--no-enforce-eager", "--no-enforce-eager"],
    ],
)
def test_invalid_or_conflicting_eager_flags_are_rejected(parameters):
    assert backend_parameters_issue(parameters, "vLLM") is not None


@pytest.mark.parametrize(
    "flag,observed,expected",
    [
        ("--enforce-eager", "True", "matched"),
        ("--enforce-eager", "False", "mismatched"),
        ("--no-enforce-eager", "False", "matched"),
        ("--no-enforce-eager", "True", "mismatched"),
        ("--enforce-eager", "1", "unknown"),
    ],
)
def test_eager_uses_actual_engine_boolean_not_requested_value(flag, observed, expected):
    config = {"backend": "vLLM", "backend_parameters": [flag]}
    log = f"(EngineCore_DP0 pid=2) INFO 09-25 00:00:00 [core.py:92] Initializing a V1 LLM engine (v0.28.0) with config: enforce_eager={observed}, max_seq_len=512\n"
    result = parse_startup(config, log)
    assert result["status"] == expected
    assert result["checks"] == [
        {
            "field": "enforce-eager",
            "status": expected,
            "source": "engine_initialization",
        }
    ]


def test_original_spec_is_restorable_without_dropping_env_or_eager(tmp_path):
    model = recovery_model()
    client, _, _ = service(model, schema_document())
    snapshot = load_snapshot(str(snapshot_for(client, tmp_path)))
    assert snapshot["snapshot_version"] == 3
    assert snapshot["restoration_complete"] is True
    assert snapshot["configuration"]["backend_parameters"] == PARAMETERS
    assert snapshot["configuration"]["env"] == {"OMP_NUM_THREADS": "1"}
    assert (
        compare_configuration_revisions(
            snapshot["configuration_revision"], snapshot["configuration_revision"]
        )["status"]
        == "matched"
    )


@pytest.mark.parametrize(
    "env",
    [
        None,
        {},
        {"OMP_NUM_THREADS": "1"},
        {"OMP_NUM_THREADS": "8"},
        {"OMP_NUM_THREADS": "0"},
        {"OMP_NUM_THREADS": "-1"},
        {"OMP_NUM_THREADS": "1; echo value"},
        {"OMP_NUM_THREADS": "${TOKEN}"},
        {"OMP_NUM_THREADS": "2147483648"},
        {"OMP_NUM_THREADS": "1,2"},
    ],
)
def test_environment_value_and_presence_are_preserved(tmp_path, env):
    model = recovery_model()
    model["env"] = env
    client, _, _ = service(model, schema_document())
    snapshot = load_snapshot(str(snapshot_for(client, tmp_path)))
    assert snapshot["restoration_complete"]
    assert "env" in snapshot["configuration"]
    assert snapshot["configuration"]["env"] == env
    assert "env" not in snapshot["empty_external_configuration_fields"]


@pytest.mark.parametrize(
    "env",
    [
        {"OMP_NUM_THREADS": 1},
        {"OMP_NUM_THREADS": True},
        {"OMP_NUM_THREADS": "1\n"},
        {"TOKEN": "private-value"},
        {"OMP_NUM_THREADS": "1", "TOKEN": "private-value"},
        {"HF_TOKEN": "private-value"},
    ],
)
def test_unreviewed_or_malformed_environment_does_not_become_replayable(env):
    model = recovery_model()
    model["env"] = env
    rev = configuration_revision(model)
    assert "env" in rev["missing_fields"]
    assert "env" not in rev["configuration"]
    assert "private-value" not in json.dumps(rev)
    assert compare_configuration_revisions(rev, rev)["status"] == "unknown"


def test_omitted_env_is_unknown_not_empty():
    model = recovery_model()
    del model["env"]
    rev = configuration_revision(model)
    assert rev["missing_field_reasons"]["env"] == "unavailable"
    assert "env" not in rev["configuration"]


@pytest.mark.parametrize(
    "original,current",
    [
        ({"OMP_NUM_THREADS": "1"}, {"OMP_NUM_THREADS": "2"}),
        (None, {"OMP_NUM_THREADS": "2"}),
        ({}, {"OMP_NUM_THREADS": "2"}),
    ],
)
def test_restore_environment_is_explicit_verified_and_not_a_tuning_allowance(
    tmp_path, original, current
):
    model = recovery_model()
    model["env"] = original
    client, _, calls = service(model, schema_document())
    path = snapshot_for(client, tmp_path)
    model["env"] = current
    plan, _ = build_restore_plan(
        client,
        snapshot_path=str(path),
        server_url="https://gpu.example",
        organization_id=None,
    )
    assert plan["changes"]["env"] == original
    assert plan["restart_required"] is True
    receipt, _ = apply_model_change_plan(client, plan=plan, confirmed=True)
    assert receipt["verification"]["configuration"] == "matched"
    assert model["env"] == original
    assert sum(r.method == "PUT" for r in calls) == 1
    with pytest.raises(CLIError):
        build_model_change_plan(
            client,
            selector=ModelSelector(model_id=10),
            changes={"env": {"OMP_NUM_THREADS": "3"}},
            server_url="https://gpu.example",
            organization_id=None,
        )


def test_env_drift_stops_a_previously_reviewed_restore(tmp_path):
    model = recovery_model()
    client, _, calls = service(model, schema_document())
    path = snapshot_for(client, tmp_path)
    model["backend_parameters"][1] = "--max-model-len=256"
    plan, _ = build_restore_plan(
        client,
        snapshot_path=str(path),
        server_url="https://gpu.example",
        organization_id=None,
    )
    model["env"] = {"OMP_NUM_THREADS": "2"}
    with pytest.raises(CLIError):
        apply_model_change_plan(client, plan=plan, confirmed=True)
    assert not any(r.method == "PUT" for r in calls)


@pytest.mark.parametrize("version", [True, False, 1.0, 2.0, 3.0, "3"])
def test_revision_version_is_not_coerced(version):
    revision = configuration_revision(recovery_model())
    revision["version"] = version
    assert compare_configuration_revisions(revision, revision)["status"] == "unknown"


@pytest.mark.parametrize("version", [True, 3.0, "3"])
def test_snapshot_rejects_untyped_revision_version(tmp_path, version):
    client, _, _ = service(recovery_model(), schema_document())
    path = snapshot_for(client, tmp_path)
    snapshot = json.loads(path.read_text())
    snapshot["configuration_revision"]["version"] = version
    snapshot["snapshot_hash"] = configuration_digest(
        {k: v for k, v in snapshot.items() if k != "snapshot_hash"}
    )
    path.write_text(json.dumps(snapshot))
    with pytest.raises(CLIError):
        load_snapshot(str(path))


def test_old_incomplete_snapshot_is_not_promoted_by_new_policy(tmp_path):
    model = recovery_model()
    client, _, _ = service(model, schema_document())
    path = snapshot_for(client, tmp_path)
    old = json.loads(path.read_text())
    old["snapshot_version"] = 2
    del old["configuration"]["env"]
    rev = old["configuration_revision"]
    rev["version"] = 2
    rev["configuration"] = copy.deepcopy(old["configuration"])
    rev["hash"] = old["configuration_hash"] = configuration_digest(old["configuration"])
    rev["missing_fields"].append("env")
    rev["missing_fields"].sort()
    rev["missing_field_reasons"]["env"] = "external_dependency"
    rev["complete"] = False
    old["missing_configuration_fields"] = ["env"]
    old["missing_field_reasons"] = {"env": "external_dependency"}
    old["restoration_complete"] = False
    old["snapshot_hash"] = configuration_digest(
        {k: v for k, v in old.items() if k != "snapshot_hash"}
    )
    path.write_text(json.dumps(old))
    original = path.read_bytes()
    assert load_snapshot(str(path))["restoration_complete"] is False
    assert path.read_bytes() == original
    with pytest.raises(CLIError):
        build_restore_plan(
            client,
            snapshot_path=str(path),
            server_url="https://gpu.example",
            organization_id=None,
        )
