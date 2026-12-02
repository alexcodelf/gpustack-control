"""Explicit non-secret process settings survive assessment, review and creation."""

import json

import pytest

from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.deployment_cli_support import AssessedDeploymentService

pytestmark = pytest.mark.slow


def test_failed_recheck_marks_projected_output_and_preserves_private_plan(tmp_path):
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "name": "mirror",
        "backend": "vLLM",
        "replicas": 1,
        "env": {"HF_ENDPOINT": "https://mirror.example/private-path"},
    }
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        service,
        cli,
        _,
    ):
        plan = tmp_path / "plan.json"
        cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            1,
            "--save-to",
            plan,
        )
        original = plan.read_bytes()
        service.compatible = False
        failed = cli("deploy", "apply", "--plan-file", plan, "--confirm", expected=6)
        assert failed["meta"]["configuration_values_projected"] is True
        assert failed["errors"][0]["details"]["reason"] == "server_evaluation_changed"
        assert "private-path" not in json.dumps(failed)
        assert failed["data"]["deployment_mutation"] is False
        assert plan.read_bytes() == original
        assert not any(
            request.method == "POST" and request.url.path == "/v2/models"
            for request in service.wire_calls
        )


@pytest.mark.parametrize(
    "env",
    [
        {"OMP_NUM_THREADS": "1"},
        {"TOKENIZERS_PARALLELISM": "false"},
        {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "2"},
        {"VLLM_USE_V2_MODEL_RUNNER": "0"},
        {"VLLM_USE_V2_MODEL_RUNNER": "1"},
        {"HCCL_BUFFSIZE": "1024", "OMP_NUM_THREADS": "1"},
    ],
)
def test_supported_environment_reaches_server_and_is_verified(tmp_path, env):
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "name": "environment",
        "backend": "vLLM",
        "replicas": 1,
        "env": env,
    }
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        service,
        cli,
        _,
    ):
        planned = cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            1,
            "--save-to",
            tmp_path / "plan.json",
        )["data"]
        assert planned["status"] == "ready"
        assert planned["reviewed_spec"]["env"] == env
        assert planned["evaluation"]["result_redacted"] is False
        result = cli(
            "deploy", "apply", "--plan-file", tmp_path / "plan.json", "--confirm"
        )["data"]
        assert result["verification"]["configuration"] == "matched"
        assert service.models[101]["env"] == env
        assert all(e["model_specs"][0]["env"] == env for e in service.evaluations)


@pytest.mark.parametrize(
    "env",
    [
        {"OMP_NUM_THREADS": 1},
        {"VLLM_USE_V2_MODEL_RUNNER": False},
        {"HCCL_BUFFSIZE": "1024\n"},
        {"HCCL_BUFFSIZE": 1024},
        {"V41_ENGRAM_HOST_RESIDENT": "1\nprivate-value"},
        {"": "private-value"},
        {"BAD=NAME": "private-value"},
        {"BAD\x00NAME": "private-value"},
        {"CUSTOM": "private-value\x00"},
    ],
)
def test_malformed_environment_is_not_disclosed_or_sent(tmp_path, env):
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "backend": "vLLM",
        "env": env,
    }
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        failure = cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            1,
            expected=2,
        )
        assert "private-value" not in json.dumps(failure)
        assert service.wire_calls == []


@pytest.mark.parametrize(
    "env",
    [
        {"CUSTOM_SETTING": "custom-value"},
        {"MY_VENDOR_FLAG": "enabled"},
        {"CUSTOM": "custom-value"},
        {"V41_ENGRAM_HOST_RESIDENT": "1"},
        {"VLLM_PLE_CPU_OFFLOAD": "0"},
        {"HF_ENDPOINT": "https://mirror.example/mirror"},
    ],
)
def test_any_environment_name_reaches_server(tmp_path, env):
    """Deployment targets name their own variables, so names are not curtailed."""
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "name": "open-env",
        "backend": "vLLM",
        "replicas": 1,
        "env": env,
    }
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        service,
        cli,
        _,
    ):
        planned = cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            1,
            "--save-to",
            tmp_path / "plan.json",
        )
        if "HF_ENDPOINT" in env:
            assert planned["meta"]["configuration_values_projected"] is True
        planned = planned["data"]
        assert planned["status"] == "ready"
        public_env = {
            key: "https://mirror.example" if key == "HF_ENDPOINT" else value
            for key, value in env.items()
        }
        assert planned["reviewed_spec"]["env"] == public_env
        saved_plan = json.loads((tmp_path / "plan.json").read_text())["data"]
        assert saved_plan["reviewed_spec"]["env"] == env
        assert saved_plan["evaluation"]["result"]["default_spec"]["env"] == env
        if "HF_ENDPOINT" in env:
            before = len(service.wire_calls)
            cli(
                "deploy",
                "apply",
                "--plan-json",
                json.dumps(planned),
                "--confirm",
                expected=5,
            )
            assert len(service.wire_calls) == before
        result = cli(
            "deploy", "apply", "--plan-file", tmp_path / "plan.json", "--confirm"
        )["data"]
        assert result["verification"]["configuration"] == "matched"
        assert service.models[101]["env"] == env
        assert all(e["model_specs"][0]["env"] == env for e in service.evaluations)


@pytest.mark.parametrize("backend", [None, "SGLang", "ServerKnownBackend"])
@pytest.mark.parametrize(
    "env", [{"VLLM_USE_V2_MODEL_RUNNER": "0"}, {"HCCL_BUFFSIZE": "1024"}]
)
def test_environment_does_not_require_a_vllm_adapter(tmp_path, backend, env):
    """Process settings belong to the deployment target, not to one adapter."""
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "name": "backend-env",
        "backend": backend,
        "env": env,
    }
    service = AssessedDeploymentService(default_spec=spec)
    if backend == "ServerKnownBackend":
        service.backends.append(
            {"id": 4, "backend_name": backend, "is_built_in": False, "enabled": True}
        )
    with http_cli(tmp_path, service) as (
        service,
        cli,
        _,
    ):
        planned = cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            1,
            "--save-to",
            tmp_path / "plan.json",
        )["data"]
        # The environment reaches the Server regardless of backend naming; only
        # the Server's compatibility verdict may still block the plan.
        assert planned["reviewed_spec"]["env"] == env
        assert all(e["model_specs"][0]["env"] == env for e in service.evaluations)


# Ascend deployment guides publish these as plain strings next to
# OMP_NUM_THREADS. They are ordinary process values, so
# a plan must accept them in a single step instead of forcing deploy-then-update.
OFFICIAL_ASCEND_ENV = {
    "USE_MULTI_BLOCK_POOL": "1",
    "OMP_PROC_BIND": "false",
    "OMP_NUM_THREADS": "10",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "ACL_OP_INIT_MODE": "1",
    "TRITON_ALL_BLOCKS_PARALLEL": "1",
}


@pytest.mark.parametrize(
    "env",
    [
        OFFICIAL_ASCEND_ENV,
        {"OMP_PROC_BIND": "true"},
        {"OMP_PROC_BIND": "0"},
        {"OMP_PROC_BIND": "close"},
        {"OMP_PROC_BIND": "spread,close"},
        {"OMP_NUM_THREADS": "4,2"},
        {"HCCL_BUFFSIZE": "0"},
        {"USE_MULTI_BLOCK_POOL": "True"},
        {"PYTORCH_NPU_ALLOC_CONF": "expandable_segments:False"},
        {"PYTORCH_NPU_ALLOC_CONF": "expandable_segments:true,max_split_size_mb:128"},
        {"ACL_OP_INIT_MODE": "0"},
    ],
)
def test_vendor_recommended_ascend_environment_plans_in_one_step(tmp_path, env):
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "name": "ascend-env",
        "backend": "vLLM",
        "replicas": 1,
        "env": env,
    }
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        _service,
        cli,
        _,
    ):
        planned = cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            1,
        )["data"]
        assert planned["status"] == "ready"
        assert planned["reviewed_spec"]["env"] == env


@pytest.mark.parametrize(
    "env",
    [
        {"OMP_PROC_BIND": "close\nspread"},
        {"ACL_OP_INIT_MODE": 1},
        {"TRITON_ALL_BLOCKS_PARALLEL": "2\x00"},
    ],
)
def test_malformed_environment_value_still_refused_before_request(tmp_path, env):
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "name": "bad-env",
        "backend": "vLLM",
        "replicas": 1,
        "env": env,
    }
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        service,
        cli,
        _,
    ):
        failure = cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            1,
            expected=2,
        )
        assert failure["errors"][0]["details"]["reason"] == (
            "evaluation_environment_unsupported"
        )
        assert service.wire_calls == []
