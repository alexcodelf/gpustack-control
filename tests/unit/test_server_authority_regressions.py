from __future__ import annotations

import json
from copy import deepcopy

import httpx
import pytest

from gpustack_ctl.models.configuration_policy import (
    backend_parameters_issue,
    environment_issue,
)
from gpustack_ctl.models.model_evaluation import public_evaluation_result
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
from tests.unit.test_group_deployment_cli import SPEC as GROUP_SPEC
from tests.unit.test_group_deployment_cli import GroupService
from tests.unit.test_model_evaluations_cli import SPEC as EVALUATION_SPEC
from tests.unit.test_model_evaluations_cli import EvaluationService


@pytest.mark.parametrize(
    "backend", ["vLLM", "vllm-a2-custom", "SGLang", "other-engine"]
)
def test_process_settings_survive_snapshot_and_one_restore_write(tmp_path, backend):
    env = {
        "OMP_PROC_BIND": "spread,close",
        "OMP_NUM_THREADS": "4,2",
        "HCCL_BUFFSIZE": "0",
        "VLLM_USE_V2_MODEL_RUNNER": "future-value",
    }
    assert environment_issue(env) is None
    service = RuntimeService()
    service.model.update(backend=backend, env=dict(env))
    path = snapshot_for(service.client, tmp_path)
    assert json.loads(path.read_text())["configuration"]["env"] == env
    service.model["env"] = {"OMP_NUM_THREADS": "1"}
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
        service.client,
        ["deploy", "apply", "--plan-file", str(plan), "--confirm"],
    )
    assert code == 0, output
    assert service.model["env"] == env
    assert sum(request.method == "PUT" for request in service.calls) == 1


@pytest.mark.parametrize(
    "parameters",
    [
        ["--max-model-len", "-1"],
        ["--max-model-len=auto"],
        ["--max-model-len=2147483648"],
        ["--gpu-memory-utilization=1.1"],
        ["--enable-auto-tool-choice=false"],
        ["--trust-remote-code", "false"],
        ["--reasoning-parser="],
        ["--future_option", "value"],
    ],
)
def test_native_values_are_saved_without_cli_semantic_judgment(tmp_path, parameters):
    assert backend_parameters_issue(parameters, "vLLM") is None
    service = RuntimeService()
    service.model["backend_parameters"] = list(parameters)
    path = snapshot_for(service.client, tmp_path)
    snapshot = json.loads(path.read_text())
    assert snapshot["restoration_complete"] is True
    assert snapshot["configuration"]["backend_parameters"] == parameters


@pytest.mark.parametrize(
    "configuration",
    [
        {"cudagraph_mode": "FULL"},
        {"cudagraph_mode": "PIECEWISE"},
        {"cudagraph_mode": "FULL_AND_PIECEWISE"},
        {"cudagraph_mode": "FUTURE_MODE", "future_setting": {"enabled": True}},
        {"cudagraph_capture_sizes": [1, 4, 4096]},
        {"cudagraph_mode": "NONE", "backend": "new_registered_backend"},
    ],
)
def test_compilation_configuration_restores_without_claiming_runtime_support(
    tmp_path, configuration
):
    argv = ["--max-model-len=8192", "--compilation-config=" + json.dumps(configuration)]
    assert backend_parameters_issue(argv, "vLLM") is None
    service = RuntimeService()
    service.model["backend_parameters"] = argv
    path = snapshot_for(service.client, tmp_path)
    assert json.loads(path.read_text())["restoration_complete"] is True
    service.model["backend_parameters"] = ["--max-model-len=8192"]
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
    assert service.model["backend_parameters"] == argv
    assert sum(request.method == "PUT" for request in service.calls) == 1
    observed = parse_runtime_startup(
        {"backend": "vLLM", "backend_parameters": argv}, startup_logs(8192)
    )
    assert observed["status"] == "matched"
    assert [check["field"] for check in observed["checks"]] == ["max-model-len"]
    assert unverified_runtime_fields(
        {"backend": "vLLM", "backend_parameters": argv}
    ) == ["backend_parameters.compilation-config"]


@pytest.mark.parametrize("value", ["auto", "-1", "not-a-number"])
def test_unresolved_native_values_do_not_crash_or_claim_matching_checks(value):
    configuration = {
        "backend": "vLLM",
        "backend_parameters": ["--max-model-len", value],
    }
    observed = parse_runtime_startup(configuration, startup_logs(8192))
    assert observed["status"] == "unknown"
    assert observed["checks"] == []
    assert unverified_runtime_fields(configuration) == [
        "backend_parameters.max-model-len"
    ]


@pytest.mark.parametrize(
    "configuration",
    [
        {"inductor_passes": {"post_grad_custom_post_pass": "module.function"}},
        {"backend": "module.compiler"},
        {"api_key": "synthetic-secret"},
    ],
)
def test_compilation_credential_and_code_loading_checks_still_apply(configuration):
    parameters = ["--compilation-config=" + json.dumps(configuration)]
    assert backend_parameters_issue(parameters, "vLLM") in {
        "unsafe_value",
        "redacted_secret",
    }


@pytest.mark.parametrize(
    "configuration",
    [
        {"cudagraph_mode": "FUTURE", "cudagraph_capture_sizes": [0, 1, 1, 4096]},
        {"future_setting": {"threshold": 1.5}},
        {"future_setting": {"plugin_enabled": True, "backend": "ordinary.metadata"}},
        ["future", 3],
        None,
    ],
)
def test_unknown_compilation_shapes_remain_data_without_runtime_claims(configuration):
    parameters = ["--compilation-config=" + json.dumps(configuration)]
    assert backend_parameters_issue(parameters, "vLLM") is None
    settings = {"backend": "vLLM", "backend_parameters": parameters}
    observed = parse_runtime_startup(settings, startup_logs(8192))
    assert observed["status"] == "unknown"
    assert observed["checks"] == []
    assert unverified_runtime_fields(settings) == [
        "backend_parameters.compilation-config"
    ]


def test_native_false_boolean_value_is_compared_with_the_observed_value():
    configuration = {
        "backend": "vLLM",
        "backend_parameters": ["--enable-auto-tool-choice=false"],
    }
    assert (
        parse_runtime_startup(configuration, startup_logs(8192))["status"]
        == "mismatched"
    )
    logs = startup_logs(8192).replace(
        "'enable_auto_tool_choice': True", "'enable_auto_tool_choice': False"
    )
    assert parse_runtime_startup(configuration, logs)["status"] == "matched"


@pytest.mark.parametrize(
    "change", ["image_name", "default_run_command", "default_entrypoint"]
)
def test_shadowed_backend_values_do_not_invalidate_a_reviewed_plan(tmp_path, change):
    service = BackendDeploymentService()
    spec = {**SPEC, "image_name": "registry.example/operator:pinned"}
    path = dependency_plan(service, tmp_path, spec=spec)
    if change == "image_name":
        service.backend_row["version_configs"][SPEC["backend_version"]][change] = (
            "unused:image"
        )
    else:
        service.backend_row[change] = "unused changed default"
    code, output, _ = invoke(
        service.client, ["deploy", "apply", "--plan-file", str(path), "--confirm"]
    )
    assert code == 0, output
    writes = [
        request
        for request in service.calls
        if request.method == "POST" and request.url.path == "/v2/models"
    ]
    assert len(writes) == 1
    assert json.loads(writes[0].content)["image_name"] == spec["image_name"]


def test_role_environment_projection_keeps_plain_values_and_reports_omissions():
    result = {
        "default_spec": {
            "roles": [
                {
                    "name": "prefill",
                    "env": {"OMP_PROC_BIND": "close", "HF_TOKEN": "synthetic-secret"},
                },
                {"name": "decode", "env": {"HCCL_BUFFSIZE": "0"}},
            ]
        }
    }
    projected = public_evaluation_result(result)
    prefill, decode = projected["default_spec"]["roles"]
    assert prefill["env"] == {"OMP_PROC_BIND": "close"}
    assert prefill["env_omitted_fields"] == ["HF_TOKEN"]
    assert decode["env"] == {"HCCL_BUFFSIZE": "0"}
    assert "synthetic-secret" not in json.dumps(projected)


@pytest.mark.parametrize(
    "environment",
    [
        {"HF_TOKEN": "synthetic-secret"},
        {"CUSTOM": "value\nnext"},
        {"BAD=NAME": "value"},
    ],
)
def test_unsafe_role_environment_stops_before_requests(tmp_path, environment):
    spec = deepcopy(GROUP_SPEC)
    spec["roles"][0]["env"] = environment
    service = RuntimeService()
    code, output, stderr = invoke(
        service.client,
        [
            "deploy",
            "evaluate",
            "--body-file",
            save(tmp_path / "body.json", {"cluster_id": 1, "model_specs": [spec]}),
        ],
    )
    assert code == 2, output
    assert service.calls == []
    assert "synthetic-secret" not in json.dumps(output) + stderr


@pytest.mark.slow
def test_server_evaluation_rejection_keeps_original_native_values(tmp_path):
    service = EvaluationService(status=422)
    spec = {
        **EVALUATION_SPEC,
        "backend_parameters": ["--max-model-len", "-1"],
        "env": {"OMP_PROC_BIND": "close"},
    }
    with http_cli(tmp_path, service) as (service, cli, _):
        body = {"cluster_id": 1, "model_specs": [spec]}
        result = cli(
            "deploy",
            "evaluate",
            "--body-file",
            save(tmp_path / "evaluate.json", body),
            expected=4,
        )
        writes = [request for request in service.wire_calls if request.method == "POST"]
        assert len(writes) == 1
        assert writes[0].url.path == "/v2/model-evaluations"
        assert json.loads(writes[0].content) == body
        assert result["data"]["request_outcome"] == "failed"


@pytest.mark.slow
def test_group_environment_survives_assessment_plan_and_one_model_post(tmp_path):
    spec = deepcopy(GROUP_SPEC)
    spec["roles"][0]["env"] = {"OMP_PROC_BIND": "close", "OMP_NUM_THREADS": "4"}
    spec["roles"][1]["env"] = {"HCCL_BUFFSIZE": "0"}

    class RoleEnvironmentService(GroupService):
        def handler(self, request):
            response = super().handler(request)
            if request.url.path == "/openapi.json":
                document = response.json()
                for path in ("/v2/model-evaluations", "/v2/models"):
                    props = document["paths"][path]["post"]["requestBody"]["content"][
                        "application/json"
                    ]["schema"]["properties"]
                    spec_props = (
                        props["model_specs"]["items"]["properties"]
                        if "model_specs" in props
                        else props
                    )
                    spec_props["roles"]["items"]["properties"]["env"] = {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    }
                return httpx.Response(200, json=document)
            return response

    service = RoleEnvironmentService()
    service.default_spec = spec
    with http_cli(tmp_path, service) as (service, cli, _):
        plan_path = tmp_path / "plan.json"
        planned = cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            "1",
            "--save-to",
            plan_path,
        )
        assert planned["data"]["status"] == "ready"
        assert (
            json.loads(plan_path.read_text())["data"]["reviewed_spec"]["roles"]
            == spec["roles"]
        )
        applied = cli("deploy", "apply", "--plan-file", plan_path, "--confirm")
        assert applied["data"]["verification"]["configuration"] == "matched"
        for expected, observed in zip(
            spec["roles"], service.models[101]["roles"], strict=True
        ):
            assert {key: observed[key] for key in expected} == expected
        assert all(
            evaluation["model_specs"][0]["roles"] == spec["roles"]
            for evaluation in service.evaluations
        )
        assert (
            sum(
                request.method == "POST" and request.url.path == "/v2/models"
                for request in service.wire_calls
            )
            == 1
        )
