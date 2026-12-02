"""Interactive deployment uses the same exact plans as staged execution."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from io import StringIO
from unittest.mock import patch

import pytest

from gpustack_ctl.cli import build_parser, main
from tests.live.fresh_cli_support import command_names
from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.deployment_cli_support import AssessedDeploymentService
from tests.unit.test_cli_contracts import (
    IntegratedFakeClient,
    TTYStringIO,
    _launch_catalog_resolution,
    invoke_cli,
)
from tests.unit.test_cli_help import run_cli

pytestmark = pytest.mark.slow


def run_interactive(environment, arguments, answers):
    stdout, stderr = StringIO(), StringIO()
    with (
        patch.dict(os.environ, environment, clear=True),
        patch("sys.stdin", TTYStringIO(answers)),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ):
        code = main([*map(str, arguments), "--output", "json"])
    return code, json.loads(stdout.getvalue()), stderr.getvalue()


def native_spec():
    return {
        "source": "local_path",
        "local_path": "/models/demo",
        "name": "interactive-native",
        "backend": "vLLM",
        "backend_version": "reviewed-build",
        "backend_parameters": ["--max-model-len=4096"],
        "replicas": 1,
        "env": {"OMP_NUM_THREADS": "1"},
        "worker_selector": {"pool": "selected"},
        "gpu_selector": {"gpu_ids": ["node:cuda:0"]},
    }


def test_command_inventory_includes_interactive_parent_and_retains_capabilities():
    commands = command_names(build_parser())
    assert "deploy" in commands
    assert "deploy launch" not in commands
    assert len(commands) == len(set(commands)) == 81
    assert {"deploy plan", "deploy apply", "deploy evaluate"} <= set(commands)


@pytest.mark.skipif(
    os.name != "posix", reason="A real terminal requires POSIX PTY support."
)
def test_bare_deploy_runs_in_a_real_terminal_against_loopback_only(tmp_path):
    import pty

    spec = native_spec()
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        service,
        _,
        environment,
    ):
        path = save(tmp_path / "native.json", spec)
        master, slave = pty.openpty()
        try:
            with subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "gpustack_ctl",
                    "deploy",
                    "--output",
                    "json",
                ],
                stdin=slave,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=environment,
                text=True,
            ) as process:
                os.write(master, f"@{path}\n1\n".encode())
                try:
                    stdout, stderr = process.communicate(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                    raise
        finally:
            os.close(slave)
            os.close(master)
        assert process.returncode == 0, stdout + stderr
        result = json.loads(stdout)
        assert result["meta"]["command"] == "gpustackctl deploy"
        assert result["data"]["wait"]["completed"] is True
        assert "Using the only visible cluster" in stderr
        assert "Select deployment cluster" not in stderr
        assert "management-test" not in stdout + stderr
        assert len(service.models) == 1
        assert len(service.evaluations) == 2
        assert not service.keys


def test_native_deployment_matches_staged_assessment_and_creates_once(tmp_path):
    spec = native_spec()
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        service,
        cli,
        environment,
    ):
        path = save(tmp_path / "native.json", spec)
        baseline = cli(
            "deploy",
            "plan",
            "--spec-file",
            path,
            "--cluster-id",
            "1",
            "--save-to",
            tmp_path / "plan.json",
        )["data"]
        code, result, transcript = run_interactive(
            environment,
            ["deploy", "--spec-file", path, "--cluster-id", "1"],
            "1\n",
        )
        assert code == 0, result
        assert result["meta"]["command"] == "gpustackctl deploy"
        assert result["data"]["verification"]["configuration"] == "matched"
        assert result["data"]["wait"]["completed"] is True
        assert service.evaluations == [baseline["evaluation"]["request"]] * 3
        for field, value in spec.items():
            assert service.models[101][field] == value
        assert (
            len(
                [
                    request
                    for request in service.wire_calls
                    if request.method == "POST" and request.url.path == "/v2/models"
                ]
            )
            == 1
        )
        assert not service.keys
        assert "Select model candidate" not in transcript
        assert "Exact reviewed specification" in transcript


@pytest.mark.parametrize("use_specification", [True, False])
def test_bare_deploy_needs_only_model_input_and_final_confirmation(
    tmp_path, use_specification
):
    spec = native_spec()
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        service,
        _,
        environment,
    ):
        if use_specification:
            path = save(tmp_path / "spec with spaces.json", spec)
            arguments = ["deploy"]
            answers = f"@{path}\n1\n"
        else:
            arguments = ["deploy", "--backend", "vllm"]
            answers = "/models/demo\n1\n"
            service.default_spec = None
        code, result, transcript = run_interactive(environment, arguments, answers)
        assert code == 0, result
        assert "Model reference or search query" in transcript
        assert "prod (cluster ID 1)" in transcript
        assert "Using the only visible cluster" in transcript
        assert "Select deployment cluster" not in transcript
        assert "Select model candidate" not in transcript
        assert result["data"]["identity"]["cluster_id"] == 1
        assert len(service.models) == 1
        assert any(request.url.path == "/v2/clusters" for request in service.wire_calls)
        assert not service.keys


@pytest.mark.parametrize("answers", ["q\n", "\nq\n"])
def test_bare_input_cancellation_never_connects(tmp_path, answers):
    with http_cli(tmp_path, AssessedDeploymentService()) as (
        service,
        _,
        environment,
    ):
        code, result, _ = run_interactive(environment, ["deploy"], answers)
        assert code == 6
        assert result["errors"][0]["details"]["reason"] == "cancelled"
        assert not service.wire_calls


def test_automatic_single_cluster_still_requires_final_confirmation(tmp_path):
    with http_cli(tmp_path, AssessedDeploymentService()) as (
        service,
        _,
        environment,
    ):
        code, result, transcript = run_interactive(
            environment, ["deploy", "--model", "/models/demo"], "\n"
        )
        assert code == 6
        assert result["errors"][0]["details"]["reason"] == "cancelled"
        assert "Using the only visible cluster" in transcript
        assert "Choose an action" in transcript
        assert len(service.evaluations) == 1
        assert not service.models


@pytest.mark.parametrize("compatible", [True, False])
def test_native_plan_cancellation_preserves_receipt_without_creation(
    tmp_path, compatible
):
    spec = native_spec()
    with http_cli(
        tmp_path, AssessedDeploymentService(default_spec=spec, compatible=compatible)
    ) as (service, _, environment):
        receipt = tmp_path / "receipt.json"
        code, result, _ = run_interactive(
            environment,
            [
                "deploy",
                "--spec-file",
                save(tmp_path / "native.json", spec),
                "--cluster-id",
                "1",
                "--result-file",
                receipt,
            ],
            "3\n" if compatible else "1\n3\n",
        )
        assert code == 6
        assert result["errors"][0]["details"]["reason"] == "cancelled"
        assert len(service.evaluations) == 1
        assert not service.models
        persisted_error = json.loads(receipt.read_text())["errors"][0]
        assert persisted_error["code"] == result["errors"][0]["code"]
        for field in ("reason", "plan_id", "plan_hash"):
            assert (
                persisted_error["details"][field]
                == result["errors"][0]["details"][field]
            )
        assert receipt.stat().st_mode & 0o077 == 0


def test_native_lost_creation_is_retained_without_replay(tmp_path):
    spec = native_spec()
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        service,
        _,
        environment,
    ):
        service.lose_creation = True
        receipt = tmp_path / "receipt.json"
        code, result, _ = run_interactive(
            environment,
            [
                "deploy",
                "--spec-file",
                save(tmp_path / "native.json", spec),
                "--cluster-id",
                "1",
                "--result-file",
                receipt,
            ],
            "1\n",
        )
        assert code == 4
        assert result["errors"][0]["code"] == "write_outcome_unknown"
        assert len(service.models) == 1
        assert (
            json.loads(receipt.read_text())["errors"][0]["code"]
            == "write_outcome_unknown"
        )
        assert (
            len(
                [
                    request
                    for request in service.wire_calls
                    if request.method == "POST" and request.url.path == "/v2/models"
                ]
            )
            == 1
        )


@pytest.mark.parametrize(
    "arguments",
    [
        ["deploy"],
        ["deploy", "--no-input"],
    ],
)
def test_noninteractive_entry_returns_guidance_before_configuration(arguments):
    result = run_cli(*arguments)
    assert result.returncode == 6
    payload = json.loads(result.stdout)
    assert payload["errors"][0]["code"] == "user_action_required"
    assert "GPUSTACK_URL" not in result.stdout + result.stderr
    commands = payload["errors"][0]["details"]["continuation_commands"]
    assert any("deploy plan" in command for command in commands)
    assert any("deploy apply" in command for command in commands)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--model", "ignored-model", "plan", "--source", "local_path"],
        ["--yes", "plan", "--source", "local_path"],
        ["--cluster-id", "1", "plan", "--cluster-id", "2"],
        ["--wait-timeout", "5", "apply", "--plan-file", "unused.json"],
        ["--progress", "plain", "evaluate", "-f", "unused.json"],
    ],
)
def test_interactive_options_cannot_be_silently_discarded_by_staged_commands(arguments):
    result = run_cli("deploy", *arguments)
    assert result.returncode == 2
    payload = json.loads(result.stdout)
    assert payload["errors"][0]["details"]["reason"] == "deployment_input_mixed"
    assert "GPUSTACK_URL" not in result.stdout + result.stderr


def test_catalog_choice_stays_inside_interactive_deployment():
    specs = [
        {"source": "local_path", "local_path": "/models/demo", "backend": backend}
        for backend in ("vLLM", "SGLang")
    ]
    client = IntegratedFakeClient(
        catalog_model_sets=[{"id": 8, "name": "Qwen3-8B"}],
        catalog_specs={(8, 1): specs},
    )
    stderr = StringIO()
    with (
        patch("sys.stdin", TTYStringIO("7\n1\n3\n")),
        patch("sys.stderr", stderr),
        patch(
            "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
            return_value=(_launch_catalog_resolution(), []),
        ),
    ):
        code, result = invoke_cli(
            ["deploy", "--model", "qwen3", "--sources", "catalog", "--cluster-id", "1"],
            client=client,
        )
    assert code == 6
    assert result["errors"][0]["details"]["reason"] == "cancelled"
    assert "Catalog specification 0:" in stderr.getvalue()
    assert "Choose a listed specification index" in stderr.getvalue()
    assert not client.created_models


def test_removed_launch_name_is_not_an_alias():
    result = run_cli("deploy", "launch", "qwen3")
    assert result.returncode == 2
    assert json.loads(result.stdout)["errors"][0]["code"] == "argument_error"
    assert "GPUSTACK_URL" not in result.stdout + result.stderr


@pytest.mark.parametrize(
    "extra",
    [
        {"env": {"HF_TOKEN": "private-test-value"}},
        {"env": {"OMP_NUM_THREADS": "private-test-value\n"}},
        {"run_command": "private-test-value"},
    ],
)
def test_native_input_preserves_shared_pre_request_rejections(tmp_path, extra):
    spec = {**native_spec(), **extra}
    with http_cli(tmp_path, AssessedDeploymentService()) as (
        service,
        _,
        environment,
    ):
        code, result, transcript = run_interactive(
            environment,
            [
                "deploy",
                "--spec-file",
                save(tmp_path / "private.json", spec),
                "--cluster-id",
                "1",
            ],
            "1\n",
        )
        assert code == 2
        assert "private-test-value" not in json.dumps(result) + transcript
        assert not service.wire_calls


def test_tty_deploy_yes_skips_action_menu_when_ready_and_prompts_when_blocked(tmp_path):
    spec = native_spec()
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=spec)) as (
        ready_service,
        _,
        ready_env,
    ):
        code, result, transcript = run_interactive(
            ready_env,
            [
                "deploy",
                "--spec-file",
                save(tmp_path / "ready.json", spec),
                "--cluster-id",
                "1",
                "--yes",
                "--wait-timeout",
                "1",
                "--wait-interval",
                "0.01",
            ],
            "",
        )
    assert code == 0, result
    assert "Choose an action" not in transcript
    assert (
        "Confirmed with --yes: GPUStack will deploy once the plan is ready."
        in transcript
    )
    assert (
        "No GPUStack resources will change until you choose an action" not in transcript
    )
    assert len(ready_service.models) == 1

    with http_cli(
        tmp_path, AssessedDeploymentService(compatible=False, default_spec=spec)
    ) as (
        blocked_service,
        _,
        blocked_env,
    ):
        code_blocked, result_blocked, transcript_blocked = run_interactive(
            blocked_env,
            [
                "deploy",
                "--spec-file",
                save(tmp_path / "blocked.json", spec),
                "--cluster-id",
                "1",
                "--yes",
            ],
            "3\n",
        )
    assert code_blocked == 6, result_blocked
    assert "Choose an action" in transcript_blocked
    assert (
        "Confirmed with --yes: GPUStack will deploy once the plan is ready."
        in transcript_blocked
    )
    assert (
        "No GPUStack resources will change until you choose an action"
        not in transcript_blocked
    )
    assert result_blocked["errors"][0]["details"]["reason"] == "cancelled"
    assert not blocked_service.models


def test_tty_native_spec_adopts_cluster_id_without_prompt_and_rejects_conflict(
    tmp_path,
):
    import httpx

    spec = {**native_spec(), "cluster_id": 2}

    class MultiClusterService(AssessedDeploymentService):
        def handler(self, request):
            if request.method == "GET" and request.url.path == "/v2/clusters":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {"id": 1, "name": "alpha", "state": "ready"},
                            {"id": 2, "name": "beta", "state": "ready"},
                        ],
                        "pagination": {
                            "page": 1,
                            "perPage": 100,
                            "totalPage": 1,
                            "total": 2,
                        },
                    },
                )
            if request.method == "GET" and request.url.path in {
                "/v2/workers",
                "/v2/model-files",
            }:
                response = super().handler(request)
                payload = response.json()
                for item in payload["items"]:
                    item["cluster_id"] = 2
                    if "cluster_name" in item:
                        item["cluster_name"] = "beta"
                return httpx.Response(200, json=payload)
            return super().handler(request)

    spec_path = save(tmp_path / "native-cluster.json", spec)
    with http_cli(tmp_path, MultiClusterService(default_spec=native_spec())) as (
        service,
        _,
        environment,
    ):
        code, result, transcript = run_interactive(
            environment,
            [
                "deploy",
                "--spec-file",
                spec_path,
                "--wait-timeout",
                "1",
                "--wait-interval",
                "0.01",
            ],
            "1\n",
        )
    assert code == 0, result
    assert "Select deployment cluster" not in transcript
    assert result["data"]["identity"]["cluster_id"] == 2
    assert service.evaluations[0]["cluster_id"] == 2
    assert len(service.models) == 1

    with http_cli(tmp_path, MultiClusterService(default_spec=spec)) as (
        conflict_service,
        _,
        conflict_env,
    ):
        code_conflict, result_conflict, _ = run_interactive(
            conflict_env,
            ["deploy", "--spec-file", spec_path, "--cluster-id", "1"],
            "1\n",
        )
    assert code_conflict == 2, result_conflict
    assert result_conflict["errors"][0]["details"]["reason"] == "cluster_id_conflict"
    assert not conflict_service.models


def test_deploy_yes_help_text_matches_ready_plan_behavior():
    result = run_cli("deploy", "--help")
    assert result.returncode == 0, result.stderr
    normalized = " ".join(result.stdout.split())
    assert "final action menu when the plan is ready" in normalized
    assert "without interactive prompts" not in normalized
