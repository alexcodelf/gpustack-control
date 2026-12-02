from __future__ import annotations

import copy
import json

import httpx
import pytest

from gpustack_ctl.models.configuration_policy import backend_parameters_issue
from gpustack_ctl.models.configuration_snapshot import load_snapshot
from gpustack_ctl.runtime.runtime_configuration import runtime_evidence_matches
from gpustack_ctl.runtime.vllm_runtime import parse_startup
from tests.unit.cli_runtime_support import RuntimeService, http_cli, save
from tests.unit.recovery_workflow_support import invoke

pytestmark = pytest.mark.slow

PARAMETERS = [
    "--tensor-parallel-size=8",
    "--enable-expert-parallel",
    "--max-model-len=8192",
    "--max-num-seqs=1",
    "--max-num-batched-tokens=2048",
    "--gpu-memory-utilization=0.85",
    "--enforce-eager",
    "--disable-cascade-attn",
    "--reasoning-parser=glm45",
    "--enable-auto-tool-choice",
    "--tool-call-parser=glm47",
    "--trust-remote-code",
]
ENVIRONMENT = {
    "OMP_NUM_THREADS": "1",
    "HCCL_BUFFSIZE": "1024",
    "VLLM_USE_V2_MODEL_RUNNER": "0",
}
GRAPH = '--compilation-config={"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}'
GRAPH_PARAMETERS = [
    "--no-enforce-eager" if value == "--enforce-eager" else value
    for value in PARAMETERS
] + [GRAPH]
OVERRIDE = (
    "(APIServer pid=1) WARNING 10-15 23:38:39 [platform.py:750] "
    "GPU-specific parameter is not supported on Ascend. "
    "parameter=disable_cascade_attn, value=True, action: resetting to False."
)


def startup(*, graph=False, capture=True, override=True, eager=None):
    args = {
        "enable_expert_parallel": True,
        "max_num_seqs": 1,
        "max_num_batched_tokens": 2048,
        "gpu_memory_utilization": 0.85,
        "reasoning_parser": "glm45",
        "enable_auto_tool_choice": True,
        "tool_call_parser": "glm47",
    }
    mode = (
        "<CUDAGraphMode.FULL_DECODE_ONLY: (<CUDAGraphMode.FULL: 2>, <CUDAGraphMode.NONE: 0>)>"
        if graph
        else "<CUDAGraphMode.NONE: 0>"
    )
    sizes = "[1]" if graph else "[]"
    eager = not graph if eager is None else eager
    records = [
        OVERRIDE if override else "",
        "(APIServer pid=1) INFO 10-15 23:38:40 [api_utils.py:272] non-default args: "
        + repr(args),
        "(EngineCore_DP0 pid=2) INFO 10-15 23:38:41 [core.py:92] "
        "Initializing a V1 LLM engine (v0.30.0+empty) with config: "
        f"max_seq_len=8192, tensor_parallel_size=8, pipeline_parallel_size=1, "
        f"trust_remote_code=True, enforce_eager={eager}, speculative_config=None, "
        "compilation_config={'mode': <CompilationMode.NONE: 0>, "
        f"'cudagraph_mode': {mode}, 'cudagraph_capture_sizes': {sizes}, "
        "'cache_dir': 'opaque-private-value', "
        "'dynamic_shapes_config': {'type': <DynamicShapesType.BACKED: 'backed'>}}",
    ]
    if graph and capture:
        records.append(
            "(EngineCore_DP0 pid=2) INFO 10-15 23:39:00 [gpu_model_runner.py:6930] "
            "Graph capturing finished in 2 secs, took 0.10 GiB"
        )
    return "\n".join(records)


class AscendService(RuntimeService):
    def __init__(self):
        super().__init__()
        self.model.update(
            backend_parameters=list(PARAMETERS),
            env=dict(ENVIRONMENT),
            meta={"max_model_len": 8192},
        )
        self.runtime_parameters = {
            instance["id"]: list(PARAMETERS) for instance in self.instances
        }

    def handler(self, request):
        if request.url.path.endswith("/logs"):
            self.calls.append(request)
            identifier = int(request.url.path.split("/")[-2])
            return httpx.Response(
                200,
                text=startup(
                    graph=any(
                        value.startswith("--compilation-config=")
                        for value in self.runtime_parameters[identifier]
                    )
                ),
            )
        response = super().handler(request)
        if request.method == "DELETE" and response.status_code == 204:
            for instance in self.instances:
                self.runtime_parameters.setdefault(
                    instance["id"], list(self.model["backend_parameters"])
                )
        return response


def test_cli_preserves_ascend_baseline_and_creates_bound_graph_plan(tmp_path):
    service = AscendService()
    baseline = tmp_path / "baseline.json"
    code, result, _ = invoke(
        service.client,
        ["models", "snapshot", "create", "--route", "demo", "--save-to", str(baseline)],
    )
    assert code == 0, result
    snapshot = load_snapshot(str(baseline))
    assert snapshot["restoration_complete"], result
    assert snapshot["configuration"]["backend_parameters"] == PARAMETERS
    assert snapshot["configuration"]["env"] == ENVIRONMENT

    code, result, _ = invoke(
        service.client,
        [
            "deploy",
            "plan",
            "--model-id",
            "10",
            "--route-id",
            "7",
            "--change-json",
            json.dumps({"backend_parameters": GRAPH_PARAMETERS}),
            "--baseline-snapshot",
            str(baseline),
            "--save-to",
            str(tmp_path / "plan.json"),
        ],
    )
    assert code == 0, result
    plan = result["data"]
    assert plan["follow_up"]["candidate_verification"] == "preflight_observed"
    assert plan["changes"]["backend_parameters"] == GRAPH_PARAMETERS
    assert plan["configuration_before"]["env"] == ENVIRONMENT
    assert plan["follow_up"]["runtime_before"]["status"] == "matched"
    assert plan["follow_up"]["runtime_before"]["unverified_runtime_fields"] == [
        "env.HCCL_BUFFSIZE",
        "env.OMP_NUM_THREADS",
        "env.VLLM_USE_V2_MODEL_RUNNER",
    ]
    assert all(request.method == "GET" for request in service.calls)
    runtime = plan["follow_up"]["runtime_before"]
    assert runtime_evidence_matches(
        runtime,
        identity=plan["target_identity"],
        revision=plan["configuration_revision"],
    )
    tampered = copy.deepcopy(runtime)
    check = next(
        item
        for item in tampered["instances"][0]["checks"]
        if item["field"] == "disable-cascade-attn"
    )
    del check["effect"]
    assert not runtime_evidence_matches(
        tampered,
        identity=plan["target_identity"],
        revision=plan["configuration_revision"],
    )


def test_real_http_graph_rollout_and_baseline_restoration(tmp_path):
    with http_cli(tmp_path, service=AscendService()) as (service, cli, _):
        baseline = tmp_path / "baseline.json"
        plan = tmp_path / "graph-plan.json"
        cli("models", "snapshot", "create", "--route", "demo", "--save-to", baseline)
        cli(
            "deploy",
            "plan",
            "--model-id",
            10,
            "--route-id",
            7,
            "--change-json",
            json.dumps({"backend_parameters": GRAPH_PARAMETERS}),
            "--baseline-snapshot",
            baseline,
            "--save-to",
            plan,
        )
        receipt = save(
            tmp_path / "graph-apply.json",
            cli("deploy", "apply", "--plan-file", plan, "--confirm"),
        )
        assert service.runtime_parameters[20] == PARAMETERS
        rollout = tmp_path / "graph-rollout.json"
        cli(
            "models",
            "rollout",
            "plan",
            "--plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--save-to",
            rollout,
        )
        cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            rollout,
            "--confirm",
            "--allow-downtime",
            "--wait-timeout",
            10,
        )
        proof = cli(
            "models",
            "runtime",
            "verify",
            "--plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--rollout-file",
            rollout,
        )
        assert proof["data"]["runtime_success"]
        assert service.runtime_parameters[120] == GRAPH_PARAMETERS
        assert service.model["env"] == ENVIRONMENT

        restore = save(
            tmp_path / "restore.json",
            cli("models", "restore-plan", "--snapshot-file", baseline),
        )
        restored = save(
            tmp_path / "restore-apply.json",
            cli("deploy", "apply", "--plan-file", restore, "--confirm"),
        )
        recovery = tmp_path / "restore-rollout.json"
        cli(
            "models",
            "rollout",
            "plan",
            "--purpose",
            "recovery",
            "--snapshot-file",
            baseline,
            "--plan-file",
            restore,
            "--apply-result-file",
            restored,
            "--save-to",
            recovery,
        )
        cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            recovery,
            "--confirm",
            "--allow-downtime",
            "--wait-timeout",
            10,
        )
        proof = cli(
            "models",
            "restore-verify",
            "--plan-file",
            restore,
            "--apply-result-file",
            restored,
            "--rollout-file",
            recovery,
        )
        assert proof["data"]["restore_success"]
        assert service.runtime_parameters[220] == PARAMETERS
        assert service.model["backend_parameters"] == PARAMETERS
        assert service.model["env"] == ENVIRONMENT
        assert sum(request.method == "PUT" for request in service.calls) == 2
        assert sum(request.method == "DELETE" for request in service.calls) == 2


def test_ascend_override_is_reported_without_claiming_requested_effect():
    result = parse_startup(
        {
            "backend": "vLLM",
            "backend_parameters": PARAMETERS,
            "speculative_config": None,
        },
        startup(),
    )
    assert result["status"] == "matched", result
    check = next(
        item for item in result["checks"] if item["field"] == "disable-cascade-attn"
    )
    assert check["source"] == "ascend_platform_option_override"
    assert check["effective_value"] is False
    assert check["effect"] == "reset_by_backend"
    assert "opaque-private-value" not in json.dumps(result)


def test_ascend_override_requires_exact_runtime_diagnostic():
    result = parse_startup(
        {"backend": "vLLM", "backend_parameters": PARAMETERS},
        startup(override=False),
    )
    assert result["status"] == "unknown", result
    assert "disable-cascade-attn" in result["unknown_fields"]


@pytest.mark.parametrize(
    "changes,status",
    [
        ({}, "matched"),
        ({"capture": False}, "unknown"),
        ({"eager": True}, "mismatched"),
    ],
)
def test_graph_requires_engine_mode_and_capture_completion(changes, status):
    result = parse_startup(
        {"backend": "vLLM", "backend_parameters": GRAPH_PARAMETERS},
        startup(graph=True, **changes),
    )
    assert result["status"] == status, result
    assert "opaque-private-value" not in json.dumps(result)


@pytest.mark.parametrize(
    "replacement",
    [
        "'cudagraph_capture_sizes': [2]",
        "'cudagraph_capture_sizes': [True]",
        "'cudagraph_capture_sizes': __import__('os').environ",
        "'cudagraph_capture_sizes': [1], 'cudagraph_capture_sizes': [2]",
    ],
)
def test_graph_rejects_mismatched_or_ambiguous_runtime_sizes(replacement):
    text = startup(graph=True).replace("'cudagraph_capture_sizes': [1]", replacement)
    result = parse_startup(
        {"backend": "vLLM", "backend_parameters": GRAPH_PARAMETERS}, text
    )
    assert result["status"] in {"unknown", "mismatched"}, result
    assert "opaque-private-value" not in json.dumps(result)


def test_capture_before_engine_initialization_does_not_prove_current_graph():
    lines = startup(graph=True).splitlines()
    result = parse_startup(
        {"backend": "vLLM", "backend_parameters": GRAPH_PARAMETERS},
        "\n".join([lines[-1], *lines[:-1]]),
    )
    assert result["status"] == "unknown", result


def test_other_enum_cannot_impersonate_resolved_graph_mode():
    text = startup(graph=True).replace(
        "CUDAGraphMode.FULL_DECODE_ONLY:", "OtherMode.FULL_DECODE_ONLY:"
    )
    result = parse_startup(
        {"backend": "vLLM", "backend_parameters": GRAPH_PARAMETERS}, text
    )
    assert result["status"] in {"unknown", "mismatched"}


def test_untrusted_compilation_expression_is_never_executed(tmp_path):
    marker = tmp_path / "must-not-exist"
    text = startup(graph=True).replace(
        "compilation_config=",
        f"compilation_config=__import__('pathlib').Path({str(marker)!r}).touch(), ignored=",
    )
    result = parse_startup(
        {"backend": "vLLM", "backend_parameters": GRAPH_PARAMETERS}, text
    )
    assert result["status"] == "unknown", result
    assert not marker.exists()


@pytest.mark.parametrize(
    "env",
    [
        {**ENVIRONMENT, "VLLM_USE_V2_MODEL_RUNNER": 0},
        {**ENVIRONMENT, "HCCL_BUFFSIZE": "1024\n"},
        {**ENVIRONMENT, "TOKEN": "private-value"},
    ],
)
def test_ascend_environment_rejects_entire_unreviewed_mapping(tmp_path, env):
    service = AscendService()
    service.model["env"] = env
    code, result, _ = invoke(
        service.client,
        [
            "models",
            "snapshot",
            "create",
            "--route",
            "demo",
            "--save-to",
            str(tmp_path / "baseline.json"),
        ],
    )
    assert code == 0, result
    snapshot = result["data"]["snapshot"]
    assert not snapshot["restoration_complete"]
    assert "env" not in snapshot["configuration"]
    assert "private-value" not in json.dumps(result)


@pytest.mark.parametrize(
    "argument",
    [
        '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
        '{"cudagraph_mode":"NONE","cudagraph_capture_sizes":[]}',
        '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,4,8]}',
    ],
)
def test_compilation_json_preserves_all_supported_argv_forms(argument):
    for parameters in [
        ["--compilation-config=" + argument],
        ["--compilation-config", argument],
        ["--compilation-config " + argument],
    ]:
        original = copy.deepcopy(parameters)
        assert backend_parameters_issue(parameters, "vLLM") is None
        assert parameters == original
        assert backend_parameters_issue(parameters, "SGLang") is None


@pytest.mark.parametrize(
    "argument",
    [
        '{"cudagraph_mode":"FULL_DECODE_ONLY","api_key":"private-value"}',
        '{"cudagraph_mode":"FULL_DECODE_ONLY","backend":"/tmp/plugin.py"}',
        '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_mode":"NONE"}',
        '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[NaN]}',
        '{"cudagraph_mode":"FULL_DECODE_ONLY"}\n--api-key=private-value',
    ],
)
def test_compilation_json_never_admits_opaque_or_ambiguous_values(argument):
    parameters = ["--compilation-config=" + argument]
    assert backend_parameters_issue(parameters, "vLLM") is not None
