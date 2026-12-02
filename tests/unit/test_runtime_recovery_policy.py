"""Native runtime fields retain exact values under serialization checks."""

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
from gpustack_ctl.deploy.planner.contracts import compute_plan_hash
from gpustack_ctl.models.configuration_identity import (
    compare_configuration_revisions,
    configuration_revision,
)
from gpustack_ctl.models.configuration_policy import (
    backend_parameters_replayable,
    metadata_replayable,
)
from gpustack_ctl.models.configuration_snapshot import create_snapshot, load_snapshot
from gpustack_ctl.models.model_observation import ModelSelector
from tests.unit.configuration_support import (
    RUNTIME_METADATA,
    RUNTIME_PARAMETERS,
    legacy_model,
    schema_document,
)
from tests.unit.recovery_workflow_support import service


@pytest.mark.parametrize(
    "parameters",
    [
        RUNTIME_PARAMETERS,
        ["--max-model-len", "262144", "--kv-cache-dtype", "fp8"],
        ["--max-model-len 262144", "--reasoning-parser qwen3"],
        ["--max-model-len=-1"],
        ["--max-model-len=auto"],
        ["--max-model-len=2147483648"],
        ["--gpu-memory-utilization=1.1"],
        ["--gpu-memory-utilization=nan"],
        ["--enable-auto-tool-choice=false"],
        ["--reasoning-parser="],
        [],
        None,
    ],
)
def test_reviewed_parameters_preserve_original_argv(parameters):
    original = copy.deepcopy(parameters)
    assert backend_parameters_replayable(parameters, "vLLM")
    assert parameters == original


@pytest.mark.parametrize(
    "parameters",
    [
        ["--api-key=private-key"],
        ["--tool-parser-plugin=/tmp/code.py"],
        ["--max-model-len=1024\n--api-key=private-key"],
        ["--kv-cache-dtype=fp8", "--kv-cache-dtype=auto"],
        ["--enable-auto-tool-choice", "--enable-auto-tool-choice"],
        ["--max-model-len", True],
        ["--max-model-len=1024"] * 129,
        "--max-model-len=1024",
    ],
)
def test_unsafe_or_ambiguous_argv_rejects_entire_field(parameters):
    assert not backend_parameters_replayable(parameters, "vLLM")


@pytest.mark.parametrize("backend", ["SGLang", "Custom", "vllm-a2-custom", None])
def test_serialization_does_not_infer_engine_support_from_option_names(backend):
    assert backend_parameters_replayable(RUNTIME_PARAMETERS, backend)


@pytest.mark.parametrize(
    "parameters",
    [
        ["--native-option", "value", "--max-model-len", "262144"],
        ["--native-option", "-0.25", "--enable-prefix-caching"],
        ["--native-option", "value with spaces"],
        ["--native-option=value"],
        ["--native-option value"],
    ],
)
def test_unreviewed_values_preserve_argv_without_rewriting(parameters):
    original = copy.deepcopy(parameters)
    assert backend_parameters_replayable(parameters, "vLLM")
    assert parameters == original


@pytest.mark.parametrize(
    "parameters,backend",
    [
        (["--native-option", "value\nnext"], "vLLM"),
        (["--native-option", "value\rnext"], "Custom"),
        (["--native-option", "value\x00next"], "Custom"),
        (["--native-option", "value", "orphan"], "vLLM"),
        (["--native-option", "value", "--api-key", "secret"], "Custom"),
        (
            ["--native-option", "value", "--tool-parser-plugin", "/tmp/code.py"],
            "Custom",
        ),
        (["--native-option", "one", "--native-option", "two"], "vLLM"),
        (["--native-option", "value", "unexpected-positional"], "vLLM"),
        (["--max-model-len", "262144"], {}),
    ],
)
def test_separated_values_keep_structure_and_security_checks(parameters, backend):
    assert not backend_parameters_replayable(parameters, backend)


@pytest.mark.parametrize(
    "metadata",
    [
        {**RUNTIME_METADATA, "token": "private-key"},
        {"max_model_len": True},
        {"max_model_len": 0},
        {"max_model_len": 2**31},
        {"max_model_len": "262144"},
        {"gpustack_control_selection": "force"},
        {"gpustack_control_plan_hash": "not-a-hash"},
        {"gpustack_control_route_name": "name\nvalue"},
        {"future_option": {"secret": "private-key"}},
        [],
    ],
)
def test_unreviewed_metadata_is_not_partially_saved(metadata):
    assert not metadata_replayable(metadata)
    model = legacy_model()
    model["meta"] = metadata
    revision = configuration_revision(model)
    assert "meta" not in revision["configuration"]
    assert revision["missing_field_reasons"].get("meta") == "external_dependency"
    assert "private-key" not in json.dumps(revision)


def runtime_case(tmp_path):
    model = legacy_model()
    model.update(
        backend="vLLM",
        backend_parameters=copy.deepcopy(RUNTIME_PARAMETERS),
        meta=copy.deepcopy(RUNTIME_METADATA),
    )
    client, _, calls = service(model, schema_document())
    path = tmp_path / "baseline.json"
    create_snapshot(
        client,
        route_name="demo",
        model_id=10,
        server_url="https://gpu.example",
        organization_id=None,
        path=str(path),
    )
    return model, client, calls, path


def test_runtime_snapshot_restores_parameters_and_metadata_exactly(tmp_path):
    model, client, calls, path = runtime_case(tmp_path)
    baseline = load_snapshot(str(path))
    assert baseline["restoration_complete"]
    assert baseline["configuration"]["backend_parameters"] == RUNTIME_PARAMETERS
    assert baseline["configuration"]["meta"] == RUNTIME_METADATA
    model["backend_parameters"][0] = "--max-model-len=131072"
    model["meta"]["max_model_len"] = 131072
    plan, _ = build_restore_plan(
        client,
        snapshot_path=str(path),
        server_url="https://gpu.example",
        organization_id=None,
    )
    assert set(plan["changes"]) == {"backend_parameters", "meta"}
    receipt, _ = apply_model_change_plan(client, plan=plan, confirmed=True)
    assert receipt["write_performed"]
    assert model["backend_parameters"] == RUNTIME_PARAMETERS
    assert model["meta"] == RUNTIME_METADATA
    assert (
        compare_configuration_revisions(
            baseline["configuration_revision"],
            receipt["verification"]["configuration_revision"],
        )["status"]
        == "matched"
    )
    assert sum(request.method == "PUT" for request in calls) == 1


@pytest.mark.parametrize("field", ["backend_parameters", "meta"])
def test_runtime_drift_stops_a_previously_reviewed_plan(tmp_path, field):
    model, client, calls, _ = runtime_case(tmp_path)
    plan, _ = build_model_change_plan(
        client,
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example",
        organization_id=None,
    )
    if field == "backend_parameters":
        model[field][0] = "--max-model-len=131072"
    else:
        model[field]["max_model_len"] = 131072
    with pytest.raises(CLIError):
        apply_model_change_plan(client, plan=plan, confirmed=True)
    assert not any(request.method == "PUT" for request in calls)


@pytest.mark.parametrize(
    "changes",
    [
        {"backend_parameters": ["--api-key=private-key"]},
        {"meta": {"secret": "private-key"}},
        {"backend": "SGLang"},
    ],
)
def test_rehashed_plan_cannot_bypass_runtime_policy(tmp_path, changes):
    _, client, calls, _ = runtime_case(tmp_path)
    plan, _ = build_model_change_plan(
        client,
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example",
        organization_id=None,
    )
    plan["changes"].update(changes)
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = "plan-" + plan["plan_hash"][:12]
    with pytest.raises(CLIError) as caught:
        apply_model_change_plan(client, plan=plan, confirmed=True)
    assert "private-key" not in str(caught.value.details)
    assert not any(request.method == "PUT" for request in calls)
