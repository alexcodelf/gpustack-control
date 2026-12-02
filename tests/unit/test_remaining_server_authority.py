from __future__ import annotations

import json

import pytest
from gpustack.schemas.model_evaluations import ModelEvaluationRequest

from gpustack_ctl.core.redaction import has_credential_arguments
from gpustack_ctl.models.configuration_policy import backend_parameters_issue
from gpustack_ctl.resources.backend_dependency import observe_backend_dependency
from gpustack_ctl.runtime.runtime_configuration import (
    parse_runtime_startup,
    unverified_runtime_fields,
)
from tests.unit.cli_runtime_support import RuntimeService, http_cli, save
from tests.unit.configuration_support import startup_logs
from tests.unit.recovery_workflow_support import invoke, snapshot_for
from tests.unit.test_a2_deployment_regressions import (
    SPEC,
    BackendDeploymentService,
    dependency_plan,
)
from tests.unit.test_model_evaluations_cli import (
    SPEC as EVALUATION_SPEC,
)
from tests.unit.test_model_evaluations_cli import EvaluationService


@pytest.mark.parametrize(
    "parameters",
    [
        ["--session-len", "4096"],
        ["--session-length=4096"],
        ["--session-timeout 60"],
        ["--max-session-count", "32"],
        ["--limits.session-len=4096"],
        ["--compilation-config.cudagraph_mode=FULL"],
        ["--compilation-config.cudagraph_mode", "FULL"],
        ["--compilation-config.cudagraph_mode FULL"],
        ["--compilation-config.future.plugin=false"],
        ["--future.plugin.path=ordinary-value"],
    ],
)
def test_native_parameters_survive_snapshot_and_one_restore_write(tmp_path, parameters):
    service = RuntimeService()
    service.model["backend_parameters"] = parameters
    path = snapshot_for(service.client, tmp_path)
    snapshot = json.loads(path.read_text())
    assert snapshot["restoration_complete"] is True
    assert snapshot["configuration"]["backend_parameters"] == parameters
    service.model["backend_parameters"] = []
    plan = tmp_path / "restore.json"
    code, output, _ = invoke(
        service.client,
        [
            "models",
            "restore-plan",
            "--snapshot-file",
            str(path),
            "--save-to",
            str(plan),
        ],
    )
    assert code == 0, output
    code, output, _ = invoke(
        service.client, ["deploy", "apply", "--plan-file", str(plan), "--confirm"]
    )
    assert code == 0, output
    writes = [call for call in service.calls if call.method == "PUT"]
    assert len(writes) == 1
    assert json.loads(writes[0].content)["backend_parameters"] == parameters


@pytest.mark.parametrize(
    "name",
    [
        "session-id",
        "session-key",
        "session-token",
        "session-id-length",
        "auth.session-id",
        "auth.api-key",
        "auth.token",
        "limits.token.count",
        "session-len.auth.token",
    ],
)
@pytest.mark.parametrize("style", ["attached", "separated", "combined"])
def test_credential_segments_still_exclude_the_entire_parameter_field(
    tmp_path, name, style
):
    marker = "synthetic-private-session"
    flag = "--" + name
    parameters = (
        [flag, marker]
        if style == "separated"
        else [flag + ("=" if style == "attached" else " ") + marker]
    )
    assert has_credential_arguments(parameters)
    assert backend_parameters_issue(parameters, "vLLM") == "redacted_secret"
    service = RuntimeService()
    service.model["backend_parameters"] = parameters
    path = snapshot_for(service.client, tmp_path)
    assert marker not in path.read_text()
    assert (
        json.loads(path.read_text())["missing_field_reasons"]["backend_parameters"]
        == "redacted_secret"
    )


@pytest.mark.parametrize(
    "option,value",
    [
        ("compilation-config.backend", "module.compiler"),
        ("compilation-config.backend", '"module.compiler"'),
        ("compilation-config.inductor_passes", '{"post_grad": "module.function"}'),
        ("compilation-config.inductor_passes.post_grad", "module.function"),
        ("tool-parser-plugin.module", "module.function"),
        ("worker-plugin.settings.path", "/worker/plugin.py"),
    ],
)
@pytest.mark.parametrize("style", ["attached", "separated", "combined"])
def test_dotted_options_do_not_bypass_code_loading_protection(option, value, style):
    flag = "--" + option
    parameters = (
        [flag, value]
        if style == "separated"
        else [flag + ("=" if style == "attached" else " ") + value]
    )
    assert backend_parameters_issue(parameters, "vLLM") == "unsafe_value"


@pytest.mark.parametrize(
    "value",
    ['{"mode":"FULL","mode":"NONE"}', '{"value":NaN}', "1e9999", '{"mode":'],
)
def test_dotted_json_does_not_bypass_unambiguous_finite_input_checks(value):
    assert (
        backend_parameters_issue(["--compilation-config.future=" + value], "vLLM")
        == "invalid_backend_parameters"
    )


def test_dotted_json_cannot_hide_nested_credentials():
    assert (
        backend_parameters_issue(
            ['--compilation-config.future={"api_key":"synthetic-secret"}'], "vLLM"
        )
        == "redacted_secret"
    )


def test_dotted_compilation_settings_report_the_runtime_evidence_gap():
    parameters = [
        "--max-model-len=8192",
        "--compilation-config.cudagraph_mode=FULL",
    ]
    configuration = {"backend": "vLLM", "backend_parameters": parameters}
    result = parse_runtime_startup(configuration, startup_logs(8192))
    assert result["status"] == "matched"
    assert [check["field"] for check in result["checks"]] == ["max-model-len"]
    assert unverified_runtime_fields(configuration) == [
        "backend_parameters.compilation-config.cudagraph_mode"
    ]


def test_dotted_override_does_not_claim_the_parent_json_was_verified():
    configuration = {
        "backend": "vLLM",
        "backend_parameters": [
            "--max-model-len=8192",
            '--compilation-config={"cudagraph_mode":"NONE"}',
            "--compilation-config.cudagraph_mode=FULL",
        ],
    }
    observed = parse_runtime_startup(configuration, startup_logs(8192))
    assert observed["status"] == "matched"
    assert [check["field"] for check in observed["checks"]] == ["max-model-len"]
    assert unverified_runtime_fields(configuration) == [
        "backend_parameters.compilation-config",
        "backend_parameters.compilation-config.cudagraph_mode",
    ]


@pytest.mark.parametrize(
    "extra",
    [
        {"gpu_type_selector": {"type": "gpu-pool"}},
        {"scaling_schedule": {"enabled": False}},
    ],
)
def test_evaluation_sends_declared_230_fields_unchanged(tmp_path, extra):
    body = {"cluster_id": 1, "model_specs": [{**EVALUATION_SPEC, **extra}]}
    retained = (
        ModelEvaluationRequest.model_validate(body)
        .model_specs[0]
        .model_dump(exclude_unset=True)
    )
    for field, settings in extra.items():
        assert {key: retained[field][key] for key in settings} == settings
    service = EvaluationService()
    code, output, _ = invoke(
        service.client,
        ["deploy", "evaluate", "--body-file", save(tmp_path / "body.json", body)],
    )
    assert code == 0, output
    assert len(service.calls) == 1
    assert json.loads(service.calls[0].content) == body


@pytest.mark.parametrize(
    "field,value",
    [
        ("gpu_type_selector", {"type": 7}),
        ("scaling_schedule", {"enabled": "false"}),
        ("revision_history_limit", 7),
    ],
)
def test_evaluation_keeps_structural_and_operation_field_checks(tmp_path, field, value):
    service = EvaluationService()
    code, output, _ = invoke(
        service.client,
        [
            "deploy",
            "evaluate",
            "--body-file",
            save(
                tmp_path / "body.json",
                {
                    "cluster_id": 1,
                    "model_specs": [{**EVALUATION_SPEC, field: value}],
                },
            ),
        ],
    )
    assert code == 2, output
    assert service.calls == []


@pytest.mark.parametrize("changed_default", [{"OMP_NUM_THREADS": "2"}, {}, None])
def test_explicit_environment_ignores_shadowed_defaults_before_one_model_post(
    tmp_path, changed_default
):
    service = BackendDeploymentService()
    spec = {**SPEC, "env": {"OMP_NUM_THREADS": "4"}}
    service.backend_row["default_env"] = {"OMP_NUM_THREADS": "1"}
    path = dependency_plan(service, tmp_path, spec=spec)
    service.backend_row["default_env"] = changed_default
    code, output, _ = invoke(
        service.client, ["deploy", "apply", "--plan-file", str(path), "--confirm"]
    )
    assert code == 0, output
    writes = [
        call
        for call in service.calls
        if call.method == "POST" and call.url.path == "/v2/models"
    ]
    assert len(writes) == 1
    assert json.loads(writes[0].content)["env"] == spec["env"]


def test_new_unshadowed_environment_dependency_still_stops_model_creation(tmp_path):
    service = BackendDeploymentService()
    spec = {**SPEC, "env": {"OMP_NUM_THREADS": "4"}}
    service.backend_row["default_env"] = {"OMP_NUM_THREADS": "1"}
    path = dependency_plan(service, tmp_path, spec=spec)
    service.backend_row["default_env"]["NEW_SETTING"] = "1"
    code, output, _ = invoke(
        service.client, ["deploy", "apply", "--plan-file", str(path), "--confirm"]
    )
    assert code == 5, output
    details = output["errors"][0]["details"]
    assert details["reason"] == "backend_dependency_changed"
    assert "model.default_env" in details["changed_fields"]
    assert not any(
        call.method == "POST" and call.url.path == "/v2/models"
        for call in service.calls
    )


def test_role_environment_replaces_or_inherits_the_parent_for_dependency_checks():
    service = BackendDeploymentService()
    spec = {
        **SPEC,
        "env": {"OMP_NUM_THREADS": "4"},
        "roles": [
            {"name": "prefill", "env": None},
            {"name": "decode", "env": {"ROLE_SETTING": "1"}},
        ],
    }
    before = observe_backend_dependency(service.client, spec)["records"]
    service.backend_row["default_env"]["OMP_NUM_THREADS"] = "2"
    after = observe_backend_dependency(service.client, spec)["records"]
    assert before[:2] == after[:2]
    assert before[2]["configuration_hash"] != after[2]["configuration_hash"]


@pytest.mark.slow
def test_new_evaluation_fields_cross_the_process_and_http_boundaries(tmp_path):
    spec = {
        **EVALUATION_SPEC,
        "gpu_type_selector": {"type": "gpu-pool"},
        "scaling_schedule": {"enabled": False},
        "backend_parameters": ["--session-len", "4096"],
    }
    body = {"cluster_id": 1, "model_specs": [spec]}
    with http_cli(tmp_path, EvaluationService(status=422)) as (service, cli, _):
        output = cli(
            "deploy",
            "evaluate",
            "--body-file",
            save(tmp_path / "body.json", body),
            expected=4,
        )
        assert output["data"]["request_outcome"] == "failed"
        assert len(service.wire_calls) == 1
        assert json.loads(service.wire_calls[0].content) == body
