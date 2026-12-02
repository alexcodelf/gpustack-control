from __future__ import annotations

import json
from copy import deepcopy

import httpx
import pytest
from gpustack.client.generated_model_client import ModelClient

from gpustack_ctl.core.errors import UserActionRequiredError
from gpustack_ctl.core.redaction import redact_sensitive_fields
from gpustack_ctl.deploy.planner.contracts import (
    compute_plan_hash,
    extract_plan_document,
)
from gpustack_ctl.models.configuration_policy import (
    backend_parameters_issue,
    environment_issue,
)
from gpustack_ctl.resources.backend_dependency import observe_backend_dependency
from gpustack_ctl.runtime.runtime_configuration import parse_runtime_startup
from gpustack_ctl.runtime.runtime_evidence import analyze_runtime_evidence
from tests.unit.cli_runtime_support import RuntimeService, save
from tests.unit.configuration_support import startup_logs
from tests.unit.deployment_cli_support import AssessedDeploymentService
from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_credential_argument_contract import MARKER
from tests.unit.test_inference_backend_cli import CUSTOM_ROW

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("pretty", [False, True])
@pytest.mark.parametrize(
    "parameters",
    [
        [f"--hf-token={MARKER}"],
        ["--access-token", MARKER],
        [f"--openai-api-key {MARKER}"],
    ],
)
def test_injected_credentials_are_withheld_from_status_and_logs(pretty, parameters):
    class Logs(RuntimeService):
        def handler(self, request):
            if request.url.path.endswith("/log-options"):
                self.calls.append(request)
                return httpx.Response(
                    200,
                    json={
                        "main_worker_id": 1,
                        "workers": [
                            {
                                "worker_id": 1,
                                "restarts": [
                                    {"previous": False, "containers": ["default"]}
                                ],
                            }
                        ],
                    },
                )
            return super().handler(request)

    service = Logs()
    service.instances[0]["injected_backend_parameters"] = parameters
    for args in (["models", "status", "--id", "10"], ["models", "logs", "--id", "10"]):
        code, output, stderr = invoke(service.client, args, pretty=pretty)
        assert code == 0, output
        assert MARKER not in json.dumps(output) + stderr
    assert service.instances[0]["injected_backend_parameters"] == parameters


@pytest.mark.parametrize("pretty", [False, True])
def test_injected_credentials_are_withheld_from_error_evidence(monkeypatch, pretty):
    def fail(*args, **kwargs):
        error = UserActionRequiredError(
            "Synthetic observation failure.",
            details={
                "instance": {"injected_backend_parameters": [f"--api-key={MARKER}"]}
            },
        )
        error.data = {
            "instances": [error.details["instance"]],
            "credential_source": "environment",
        }
        raise error

    monkeypatch.setattr("gpustack_ctl.commands.models.get_model_status", fail)
    service = RuntimeService()
    code, output, stderr = invoke(
        service.client, ["models", "status", "--id", "10"], pretty=pretty
    )
    assert code == 6, output
    assert MARKER not in json.dumps(output) + stderr
    if not pretty:
        assert output["data"]["credential_source"] == "environment"
        assert output["meta"]["follow_up"]["authorization"] == "not_granted"


def test_public_records_keep_safe_injected_argv_exactly():
    record = {"injected_backend_parameters": ["--native-option", "original value"]}
    assert redact_sensitive_fields(record) == record
    assert redact_sensitive_fields(
        {"instances": [{**record, "backend_parameters": [f"--hf-token={MARKER}"]}]}
    ) == {"instances": [record]}


@pytest.mark.parametrize("backend", ["vLLM", "SGLang", "vllm-a2-custom"])
@pytest.mark.parametrize(
    "name", ["reasoning-parser", "tool-call-parser", "kv-cache-dtype"]
)
@pytest.mark.parametrize("style", ["attached", "separated", "combined"])
def test_new_native_enum_values_do_not_need_a_cli_release(backend, name, style):
    value = "new-engine-value"
    argv = (
        [f"--{name}", value]
        if style == "separated"
        else [f"--{name}{'=' if style == 'attached' else ' '}{value}"]
    )
    before = list(argv)
    assert backend_parameters_issue(argv, backend) is None
    assert argv == before


def test_new_parser_value_is_checked_against_startup_evidence():
    configuration = {
        "backend": "vLLM",
        "backend_parameters": ["--reasoning-parser", "new_engine_parser"],
    }
    logs = "\n".join(startup_logs(8192).splitlines()[1:])
    server = (
        "INFO 09-19 14:00:00 [api_server.py:15] "
        "non-default args: {'reasoning_parser': 'new_engine_parser'}\n"
    )
    result = parse_runtime_startup(configuration, server + logs)
    assert result["status"] == "matched"
    assert result["checks"] == [
        {
            "field": "reasoning-parser",
            "status": "matched",
            "source": "server_parsed_startup_arguments",
        }
    ]
    mismatch = parse_runtime_startup(
        configuration, (server + logs).replace("'new_engine_parser'", "'other'")
    )
    assert mismatch["status"] == "mismatched"


def test_new_allocator_value_survives_structure_checks():
    assert (
        environment_issue(
            {"PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:128"}
        )
        is None
    )
    assert environment_issue({"PYTORCH_NPU_ALLOC_CONF": "new-value\nnext"}) is not None


SPEC = {
    "source": "local_path",
    "local_path": "/models/demo",
    "name": "backend-binding",
    "backend": "vllm-a2-custom",
    "backend_version": "preview-custom",
    "replicas": 1,
}


class BackendDeploymentService(AssessedDeploymentService):
    def __init__(self):
        super().__init__(default_spec=SPEC)
        self.backend_row = deepcopy(CUSTOM_ROW)
        self.backend_row.update(
            backend_name=SPEC["backend"],
            default_version=SPEC["backend_version"],
            owner_principal_id=None,
        )
        self.backend_row["version_configs"] = {
            SPEC["backend_version"]: {
                "image_name": "registry.example/engine:preview",
                "run_command": "serve {{model_path}}",
                "entrypoint": "python",
                "env": {"DSPARK_CAPTURE_VALUE_FIX": "1"},
                "custom_framework": "cann",
            }
        }
        self.backend_status = 200
        self.client.models = ModelClient(self.client.http_client)
        self.client.models._url = "/v2/models"

    def handler(self, request):
        if request.method == "GET" and request.url.path == "/v2/inference-backends":
            self.calls.append(request)
            return httpx.Response(
                self.backend_status,
                json={
                    "items": [self.backend_row] if self.backend_row is not None else [],
                    "pagination": {
                        "totalPage": 1,
                        "total": int(self.backend_row is not None),
                    },
                },
            )
        return super().handler(request)


def dependency_plan(service, tmp_path, spec=SPEC):
    service.default_spec = spec
    path = tmp_path / "plan.json"
    code, output, _ = invoke(
        service.client,
        [
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            "1",
            "--save-to",
            str(path),
        ],
    )
    assert code == 0, output
    assert output["data"]["status"] == "ready"
    service.calls.clear()
    return path


@pytest.mark.parametrize(
    "change",
    [
        "image_name",
        "run_command",
        "entrypoint",
        "env",
        "default_env",
        "parameter_format",
        "future_runtime_field",
        "future_version_field",
        "owner_principal_id",
        "id",
    ],
)
def test_backend_changes_stop_before_model_creation(tmp_path, change):
    service = BackendDeploymentService()
    path = dependency_plan(service, tmp_path)
    config = service.backend_row["version_configs"][SPEC["backend_version"]]
    if change in {"image_name", "run_command", "entrypoint"}:
        config[change] = "changed-value"
    elif change == "future_version_field":
        config[change] = {"new_behavior": True}
    elif change == "env":
        config[change]["DSPARK_CAPTURE_VALUE_FIX"] = "0"
    else:
        service.backend_row[change] = (
            999
            if change in {"id", "owner_principal_id"}
            else {"NEW_SETTING": "1"}
            if change in {"default_env", "future_runtime_field"}
            else "equal"
        )
    code, output, _ = invoke(
        service.client, ["deploy", "apply", "--plan-file", str(path), "--confirm"]
    )
    assert code == 5, output
    assert output["errors"][0]["details"]["reason"] == "backend_dependency_changed"
    assert not any(
        call.method == "POST" and call.url.path == "/v2/models"
        for call in service.calls
    )


def test_unchanged_dependency_submits_once_without_publishing_opaque_values(tmp_path):
    service = BackendDeploymentService()
    service.backend_row["default_env"] = {"HF_TOKEN": MARKER}
    service.backend_row["backend_source"] = "new-server-source"
    service.backend_row["source_type"] = "new-source-type"
    path = dependency_plan(service, tmp_path)
    assert MARKER not in path.read_text()
    service.backend_row["description"] = "Display text changed"
    service.backend_row["updated_at"] = "2026-10-28T10:00:00Z"
    service.backend_row["version_configs"]["unused-version"] = {
        "image_name": "another:image"
    }
    service.backend_row["default_version"] = "unused-version"
    code, output, stderr = invoke(
        service.client, ["deploy", "apply", "--plan-file", str(path), "--confirm"]
    )
    assert code == 0, output
    record = output["data"]["backend_dependency"]["records"][0]
    assert record["image_identity"] == "digest_unknown"
    assert record["resolved_version"] == SPEC["backend_version"]
    assert MARKER not in json.dumps(output) + stderr
    assert (
        sum(
            call.method == "POST" and call.url.path == "/v2/models"
            for call in service.calls
        )
        == 1
    )


def test_backend_read_failure_stops_without_a_create(tmp_path):
    service = BackendDeploymentService()
    path = dependency_plan(service, tmp_path)
    service.backend_status = 503
    code, output, _ = invoke(
        service.client, ["deploy", "apply", "--plan-file", str(path), "--confirm"]
    )
    assert code == 6, output
    assert output["errors"][0]["details"]["reason"] == "backend_dependency_unverified"
    assert not service.models


def test_legacy_plan_needs_new_dependency_evidence(tmp_path):
    service = BackendDeploymentService()
    path = dependency_plan(service, tmp_path)
    plan = extract_plan_document(json.loads(path.read_text()))
    plan.pop("backend_dependency")
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = "plan-" + plan["plan_hash"][:12]
    path.write_text(json.dumps(plan))
    code, output, _ = invoke(
        service.client, ["deploy", "apply", "--plan-file", str(path), "--confirm"]
    )
    assert code == 5, output
    assert output["errors"][0]["details"]["reason"] == "backend_dependency_missing"
    assert not service.models
    assert service.calls == []


def test_implicit_backend_version_changes_require_a_new_plan(tmp_path):
    service = BackendDeploymentService()
    spec = {key: value for key, value in SPEC.items() if key != "backend_version"}
    path = dependency_plan(service, tmp_path, spec=spec)
    service.backend_row["version_configs"]["new-default"] = {"image_name": "new:image"}
    service.backend_row["default_version"] = "new-default"
    code, output, _ = invoke(
        service.client, ["deploy", "apply", "--plan-file", str(path), "--confirm"]
    )
    assert code == 5, output
    details = output["errors"][0]["details"]
    assert details["reason"] == "backend_dependency_changed"
    assert "model.resolved_version" in details["changed_fields"]
    assert not service.models


def test_selected_builtin_version_entry_is_bound_without_claiming_runner_identity(
    tmp_path,
):
    service = BackendDeploymentService()
    spec = {**SPEC, "backend": "vLLM", "backend_version": "0.30.0"}
    service.backend_row.update(
        backend_name=spec["backend"],
        is_built_in=True,
        version_configs={},
        built_in_version_configs={"0.30.0": {"built_in_frameworks": ["ascend"]}},
    )
    path = dependency_plan(service, tmp_path, spec=spec)
    service.backend_row["built_in_version_configs"]["0.30.0"][
        "future_runtime_field"
    ] = "changed"
    code, output, _ = invoke(
        service.client, ["deploy", "apply", "--plan-file", str(path), "--confirm"]
    )
    assert code == 5, output
    details = output["errors"][0]["details"]
    assert details["reason"] == "backend_dependency_changed"
    assert "model.built_in_version_config" in details["changed_fields"]
    assert not service.models


def test_role_null_backend_fields_inherit_the_parent_dependency():
    service = BackendDeploymentService()
    observed = observe_backend_dependency(
        service.client,
        {
            **SPEC,
            "roles": [{"name": "prefill", "backend": None, "backend_version": None}],
        },
    )
    root, role = observed["records"]
    assert role["identity"] == root["identity"]
    assert role["resolved_version"] == root["resolved_version"]
    assert role["configuration_hash"] == root["configuration_hash"]


def test_missing_backend_record_without_explicit_runtime_stops_planning(tmp_path):
    service = BackendDeploymentService()
    service.backend_row = None
    code, output, _ = invoke(
        service.client,
        [
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", SPEC),
            "--cluster-id",
            "1",
        ],
    )
    assert code == 6, output
    assert output["errors"][0]["details"]["reason"] == "backend_dependency_unverified"
    assert not service.models


@pytest.mark.parametrize(
    "text,code",
    [
        ("RuntimeError: DefaultCPUAllocator: not enough memory.", "host_ram_exhausted"),
        ("RuntimeError: CUDA out of memory.", "insufficient_vram"),
        ("RuntimeError: NPU out of memory.", "insufficient_vram"),
        ("OOM during startup", "memory_pressure_unknown"),
        ("out of memory", "memory_pressure_unknown"),
        (
            "RuntimeError: customize_dtype is not supported by the current soc version.",
            "runtime_hardware_incompatible",
        ),
        ("NameError: name 'self' is not defined", "runtime_startup_exception"),
    ],
)
def test_a2_failures_keep_the_specific_evidence(text, code):
    result = analyze_runtime_evidence(
        log_text=text, selected_instance={"id": 20, "state": "error"}
    )
    assert [cause["code"] for cause in result["probable_causes"]] == [code]
    cause = result["probable_causes"][0]
    assert cause["evidence"] == [{"source": "logs", "text": text}]
    if code == "memory_pressure_unknown":
        assert cause["confidence"] == "low"


def test_memory_fallback_keeps_separate_unattributed_evidence():
    result = analyze_runtime_evidence(
        log_text="DefaultCPUAllocator: not enough memory.\nOOM in a different process",
        selected_instance={"state": "error"},
    )
    causes = {cause["code"]: cause for cause in result["probable_causes"]}
    assert set(causes) == {"host_ram_exhausted", "memory_pressure_unknown"}
    assert causes["memory_pressure_unknown"]["evidence"] == [
        {"source": "logs", "text": "OOM in a different process"}
    ]
