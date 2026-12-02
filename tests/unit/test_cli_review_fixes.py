"""User-visible regressions from the CLI architecture review (F01-F06)."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.runtime.operation_records import MAX_RECORD_BYTES
from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.deployment_cli_support import AssessedDeploymentService
from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_cli_contracts import TTYStringIO, _launch_resolution
from tests.unit.test_cli_help import run_cli
from tests.unit.test_ordinary_delete_evidence_cli import DeletionService

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "arguments",
    [
        ["config", "get", "--pretty", "--output", "json"],
        ["--output", "json", "config", "get", "--pretty"],
        ["config", "get", "--pretty", "--output=json"],
    ],
)
def test_explicit_json_conflicts_are_structured_argument_errors(arguments):
    result = run_cli(*arguments)
    assert result.returncode == 2
    payload = json.loads(result.stdout)
    assert payload["errors"][0]["code"] == "argument_error"
    assert payload["meta"]["output"] == "json"
    assert result.stderr == ""


def test_pretty_key_creation_delivers_the_one_time_secret():
    service = AssessedDeploymentService()
    code, output, _ = invoke(
        service.client,
        [
            "api-keys",
            "create",
            "--name",
            "review-key",
            "--scope",
            "inference",
            "--allowed-model-name",
            "demo",
            "--yes",
        ],
        pretty=True,
    )
    assert code == 0
    assert len(service.keys) == 1
    assert "private-created-inference-key" in output
    assert "401" in output
    assert "inference" in output
    assert "management-test" not in output
    code, result, _ = invoke(service.client, ["api-keys", "get", "--id", "401"])
    assert code == 0
    assert "value" not in result["data"]["resource"]
    assert sum(r.method == "POST" for r in service.calls) == 1


@pytest.mark.parametrize("command", ["get", "list"])
def test_pretty_configuration_shows_profiles_without_management_keys(tmp_path, command):
    config = tmp_path / "gpustackctl" / "config.toml"
    config.parent.mkdir()
    config.write_text(
        'default_profile = "review"\n[profiles.review]\n'
        'url = "https://review.example"\napi_key = "private-management-key"\n'
        'organization_id = "42"\n',
        encoding="utf-8",
    )
    config.chmod(0o600)
    with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(tmp_path)}, clear=True):
        code, output, _ = invoke(None, ["config", command], pretty=True)
    assert code == 0
    assert "review" in output
    assert "https://review.example" in output
    assert "42" in output
    assert "private-management-key" not in output


def test_pretty_apply_shows_identity_and_verification(tmp_path):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, environment):
        plan_path = tmp_path / "plan.json"
        cli(
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--cluster-id",
            "1",
            "--backend",
            "vllm",
            "--save-to",
            plan_path,
        )
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "gpustack_ctl",
                "deploy",
                "apply",
                "--plan-file",
                str(plan_path),
                "--confirm",
                "--wait",
                "--pretty",
            ],
            env=environment,
            text=True,
            capture_output=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "101" in result.stdout and "201" in result.stdout
        assert "configuration: matched" in result.stdout
        assert "runtime: not_checked" in result.stdout
        assert "completed: true" in result.stdout
        assert (
            sum(
                r.method == "POST" and r.url.path == "/v2/models"
                for r in service.wire_calls
            )
            == 1
        )
        assert "management-test" not in result.stdout + result.stderr


def test_non_tty_launch_preserves_explicit_selections():
    result = run_cli(
        "--profile",
        "review",
        "--organization-id",
        "42",
        "deploy",
        "--cluster-id",
        "7",
        "--backend",
        "sglang",
        "--replicas",
        "2",
        "--distributed-across-workers",
        "true",
        "--scheduling-preference",
        "spread",
        "--catalog-spec-index",
        "0",
        "--wait-timeout",
        "900",
        "--wait-interval",
        "3",
    )
    assert result.returncode == 6
    commands = json.loads(result.stdout)["errors"][0]["details"][
        "continuation_commands"
    ]
    parsed = [
        build_parser().parse_args(shlex.split(command)[1:]) for command in commands
    ]
    assert all(
        args.profile == "review" and args.organization_id == 42 for args in parsed
    )
    plan = next(
        args
        for args in parsed
        if args.command == "deploy" and args.subcommand == "plan"
    )
    assert plan.cluster == "7" and plan.backend == "sglang" and plan.replicas == 2
    assert plan.distributed_across_workers == "true"
    assert plan.scheduling_preference == "spread"
    assert plan.catalog_spec_index == 0
    apply = next(
        args
        for args in parsed
        if args.command == "deploy" and args.subcommand == "apply"
    )
    assert apply.wait_timeout == 900 and apply.wait_interval == 3


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("save_failure", [False, True])
def test_tty_launch_hints_keep_profile_and_organization(
    tmp_path, monkeypatch, cancel, save_failure
):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, _, environment):
        config = tmp_path / "gpustackctl" / "config.toml"
        config.parent.mkdir()
        config.write_text(
            'default_profile = "other"\n[profiles.other]\n'
            'url = "http://127.0.0.1:9"\napi_key = "wrong-context-key"\n'
            "[profiles.review]\nurl = "
            + json.dumps(environment["GPUSTACK_URL"])
            + '\napi_key = "management-test"\n',
            encoding="utf-8",
        )
        config.chmod(0o600)
        environment.pop("GPUSTACK_URL")
        environment.pop("GPUSTACK_API_KEY")
        stdout, stderr = StringIO(), StringIO()
        if save_failure:

            def fail_sync(_):
                raise OSError("synthetic disk failure")

            monkeypatch.setattr(
                "gpustack_ctl.runtime.operation_records.os.fsync", fail_sync
            )
        with (
            patch.dict(os.environ, environment, clear=True),
            patch("sys.stdin", TTYStringIO("1\n3\n" if cancel else "1\n1\n")),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_resolution(), []),
            ),
        ):
            code = main(
                [
                    "--profile",
                    "review",
                    "--organization-id",
                    "42",
                    "deploy",
                    "--model",
                    "qwen3",
                    "--sources",
                    "huggingface",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                    "--result-file",
                    str(tmp_path / "launch-result.json"),
                    "--output",
                    "json",
                ]
            )
        result = json.loads(stdout.getvalue())
        assert code == (6 if cancel else 1 if save_failure else 0), result
        if save_failure:
            error = result["errors"][0]
            if cancel:
                assert error["details"]["reason"] == "cancelled"
                assert (
                    error["details"]["result_file_error"]["reason"]
                    == "result_file_write_failed"
                )
            else:
                assert error["code"] == "result_file_write_failed"
                assert result["data"]["route"]["route_id"] in service.routes
        else:
            saved = json.loads((tmp_path / "launch-result.json").read_text())
            assert saved["ok"] == result["ok"]
            assert saved["data"] == result["data"]
            if cancel:
                assert saved["errors"][0]["details"]["reason"] == "cancelled"
        assert (tmp_path / "launch-result.json").stat().st_mode & 0o777 == 0o600
        assert service.keys == {}
        assert sum(
            call.method == "POST" and call.url.path == "/v2/models"
            for call in service.wire_calls
        ) == (0 if cancel else 1)
        if cancel:
            assert service.models == {}
            commands = result["errors"][0]["details"]["continuation_commands"]
            assert len(commands) == 2
        else:
            commands = [result["data"]["next_steps"]["access_create"]]
            assert commands[0] in stderr.getvalue()
        for command in commands:
            args = build_parser().parse_args(shlex.split(command)[1:])
            assert args.profile == "review" and args.organization_id == 42
        if not cancel and not save_failure:
            # Re-use the emitted command while the default profile points elsewhere.
            completed = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "gpustack_ctl",
                    *shlex.split(commands[0])[1:],
                ],
                env=environment,
                text=True,
                capture_output=True,
                timeout=30,
            )
            assert completed.returncode == 0, completed.stdout + completed.stderr
            assert len(service.keys) == 1
            assert service.wire_calls[-1].headers["X-Organization-Id"] == "42"
        assert "management-test" not in stdout.getvalue() + stderr.getvalue()


@pytest.mark.parametrize("entry", ["launch", "apply"])
@pytest.mark.parametrize("fault", ["ready_timeout", "create_lost"])
def test_deployment_failure_handoff_preserves_context_and_receipt(
    tmp_path, entry, fault
):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, environment):
        cli(
            "configure",
            "--profile",
            "review",
            "--url",
            environment["GPUSTACK_URL"],
            "--api-key",
            "management-test",
        )
        cli(
            "configure",
            "--profile",
            "other",
            "--url",
            "http://127.0.0.1:9",
            "--api-key",
            "wrong-context-key",
        )
        environment.pop("GPUSTACK_URL")
        environment.pop("GPUSTACK_API_KEY")
        selection = ["--profile", "review", "--organization-id", "42"]
        expected_code = 6 if fault == "ready_timeout" else 4
        if entry == "apply":
            cli(
                *selection,
                "deploy",
                "plan",
                "--source",
                "local_path",
                "--model",
                "/models/demo",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
                "--save-to",
                tmp_path / "plan.json",
            )
        service.fault = fault
        if entry == "apply":
            result = cli(
                *selection,
                "deploy",
                "apply",
                "--plan-file",
                tmp_path / "plan.json",
                "--confirm",
                "--wait",
                "--wait-timeout",
                "0.02",
                "--wait-interval",
                "0.01",
                "--result-file",
                tmp_path / "receipt.json",
                expected=expected_code,
            )
        else:
            stdout, stderr = StringIO(), StringIO()
            with (
                patch.dict(os.environ, environment, clear=True),
                patch("sys.stdin", TTYStringIO("1\n1\n")),
                patch("sys.stdout", stdout),
                patch("sys.stderr", stderr),
                patch(
                    "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                    return_value=(_launch_resolution(), []),
                ),
            ):
                code = main(
                    [
                        *selection,
                        "deploy",
                        "--model",
                        "qwen3",
                        "--sources",
                        "huggingface",
                        "--cluster-id",
                        "1",
                        "--backend",
                        "vllm",
                        "--wait-timeout",
                        "0.02",
                        "--wait-interval",
                        "0.01",
                        "--result-file",
                        str(tmp_path / "receipt.json"),
                        "--output",
                        "json",
                    ]
                )
            result = json.loads(stdout.getvalue())
            assert code == expected_code, result
        details = result["errors"][0]["details"]
        command_fields = ("suggested_commands", "recovery_commands")
        commands = [details["recovery_command"]]
        for field in command_fields:
            commands.extend(details.get(field, []))
        for action in details.get("next_actions", []):
            commands.extend(action["commands"])
        for command in commands:
            words = shlex.split(command)
            # Existing recovery hints may pin public environment assignments.
            start = words.index("gpustackctl")
            parsed = build_parser().parse_args(words[start + 1 :])
            assert parsed.profile == "review", command
            assert parsed.organization_id == 42, command
            assert parsed.command == "models" and parsed.subcommand in {
                "status",
                "logs",
                "wait",
            }
        assert details["request_outcome"] == (
            "succeeded" if fault == "ready_timeout" else "unknown"
        )
        assert len(service.models) == 1 and service.keys == {}
        assert (
            sum(
                r.method == "POST" and r.url.path == "/v2/models"
                for r in service.wire_calls
            )
            == 1
        )
        saved = json.loads((tmp_path / "receipt.json").read_text())
        assert saved["data"] == result["data"]
        for field in (*command_fields, "recovery_command", "next_actions"):
            assert saved["errors"][0]["details"].get(field) == details.get(field)
        assert "management-test" not in json.dumps(result)
        assert "wrong-context-key" not in json.dumps(result)


@pytest.mark.parametrize("confirmed", [False, True])
def test_api_keys_delete_confirmation_and_pruned_access_revoke(confirmed):
    service = DeletionService("api-keys", None)
    code, result, _ = invoke(
        service.client,
        ["api-keys", "delete", "--id", "501", *(["--yes"] if confirmed else [])],
    )
    assert code == (0 if confirmed else 6), result
    assert service.removed is confirmed
    assert sum(r.method == "DELETE" for r in service.calls) == int(confirmed)
    if not confirmed:
        assert service.calls == []
        assert "--yes" in result["summary"]

    pruned_code, pruned_result, _ = invoke(
        service.client, ["access", "revoke", "--id", "501"]
    )
    assert pruned_code == 2, pruned_result
    assert pruned_result["errors"][0]["code"] == "argument_error"


@pytest.mark.parametrize(
    "flags",
    [
        ["--replicas", "3"],
        ["--backend", "sglang"],
        ["--cluster-id", "99"],
        ["--model", "different"],
        ["--name", "different"],
        ["--model-set-id", "4"],
        ["--model-set-name", "different"],
        ["--catalog-spec-index", "0"],
        ["--distributed-across-workers", "auto"],
        ["--scheduling-preference", "auto"],
    ],
)
def test_existing_change_rejects_new_deployment_options_before_http(flags):
    service = RuntimeService()
    code, result, _ = invoke(
        service.client,
        [
            "deploy",
            "plan",
            "--model-id",
            "10",
            "--change-json",
            '{"replicas":2}',
            *flags,
        ],
    )
    assert code == 2, result
    assert flags[0] in result["errors"][0]["details"]["options"]
    assert service.calls == []


@pytest.mark.parametrize("file_input", [False, True])
@pytest.mark.parametrize(
    "content",
    [
        '{"replicas":2,"replicas":3}',
        '{"meta":{"value":NaN}}',
        '{"replicas":1e999}',
        "[]",
        "",
    ],
)
def test_change_json_rejects_ambiguous_or_invalid_input(tmp_path, file_input, content):
    service = RuntimeService()
    if file_input:
        path = tmp_path / "change.json"
        path.write_text(content, encoding="utf-8")
        flags = ["--change-file", str(path)]
    else:
        flags = ["--change-json", content]
    code, result, _ = invoke(
        service.client, ["deploy", "plan", "--model-id", "10", *flags]
    )
    assert code == 2, result
    assert service.calls == []


def test_ordinary_change_file_need_not_be_private(tmp_path):
    service = RuntimeService()
    path = tmp_path / "change.json"
    path.write_text('{"replicas":2}', encoding="utf-8")
    path.chmod(0o644)
    code, result, _ = invoke(
        service.client,
        ["deploy", "plan", "--model-id", "10", "--change-file", str(path)],
    )
    assert code == 0, result
    assert result["data"]["changes"] == {"replicas": 2}
    assert all(request.method == "GET" for request in service.calls)


@pytest.mark.parametrize("file_input", [False, True])
def test_change_input_size_limit_is_checked_before_http(tmp_path, file_input):
    service = RuntimeService()
    content = '{"replicas":2}' + " " * MAX_RECORD_BYTES
    if file_input:
        path = tmp_path / "large-change.json"
        path.write_text(content, encoding="utf-8")
        flags = ["--change-file", str(path)]
    else:
        flags = ["--change-json", content]
    code, result, _ = invoke(
        service.client, ["deploy", "plan", "--model-id", "10", *flags]
    )
    assert code == 2
    assert result["errors"][0]["details"]["reason"] == "change_input_invalid"
    assert service.calls == []


@pytest.mark.parametrize("kind", ["symlink", "directory", "invalid_utf8"])
def test_change_file_rejects_unsafe_or_unreadable_input(tmp_path, kind):
    service = RuntimeService()
    path = tmp_path / "change.json"
    if kind == "directory":
        path.mkdir()
    elif kind == "symlink":
        target = tmp_path / "target.json"
        target.write_text('{"replicas":2}', encoding="utf-8")
        path.symlink_to(target)
    else:
        path.write_bytes(b"\xff")
    code, result, _ = invoke(
        service.client,
        ["deploy", "plan", "--model-id", "10", "--change-file", str(path)],
    )
    assert code == 2, result
    assert service.calls == []


@pytest.mark.parametrize(
    "content",
    [
        '{"replicas":2}',
        '{"meta":{"x":1,"x":2}}',
        '{"meta":' + "[" * 1200 + "0" + "]" * 1200 + "}",
    ],
)
def test_change_inputs_remain_mutually_exclusive_and_nested_json_is_strict(
    tmp_path, content
):
    service = RuntimeService()
    path = tmp_path / "change.json"
    path.write_text(content, encoding="utf-8")
    flags = ["--change-json", content]
    if content == '{"replicas":2}':
        flags.extend(("--change-file", str(path)))
    code, result, _ = invoke(
        service.client, ["deploy", "plan", "--model-id", "10", *flags]
    )
    assert code == 2, result
    assert service.calls == []


@pytest.mark.skipif(os.name != "posix", reason="PTY coverage requires POSIX")
def test_interactive_configure_keeps_stdout_parseable(tmp_path):
    import pty

    root = Path(__file__).resolve().parents[2]
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("GPUSTACK_")
    }
    environment.update(
        PYTHONPATH=str(root / "src"),
        XDG_CONFIG_HOME=str(tmp_path),
        PYTHONDONTWRITEBYTECODE="1",
    )
    master, slave = pty.openpty()
    child = None
    try:
        child = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "gpustack_ctl",
                "configure",
                "--api-key",
                "dummy-config-key",
                "--output",
                "json",
            ],
            env=environment,
            stdin=slave,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        os.close(slave)
        slave = None
        os.write(master, b"review\n\nhttp://127.0.0.1:9\n")
        stdout, stderr = child.communicate(timeout=20)
        assert child.returncode == 0, stderr
        assert json.loads(stdout)["data"]["profile"] == "review"
        assert "Save as profile" in stderr and "Organization ID" in stderr
        assert "dummy-config-key" not in stdout + stderr
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.communicate()
        if slave is not None:
            os.close(slave)
        os.close(master)
