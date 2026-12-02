"""User-facing command contracts, exercised without a real GPUStack target."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tomllib

import pytest

from gpustack_ctl.cli import build_parser
from tests.unit.cli_runtime_support import http_cli
from tests.unit.deployment_cli_support import AssessedDeploymentService

pytestmark = pytest.mark.slow


@pytest.fixture
def public_cli(tmp_path):
    service = AssessedDeploymentService()
    service.model.update(organization_id=42, owner_principal_id=42)
    with http_cli(tmp_path, service) as (_, _, inherited):
        installed = os.environ.get("GPUSTACK_TEST_CLI_BIN")
        entry = (
            [installed] if installed else [sys.executable, "-B", "-m", "gpustack_ctl"]
        )
        env = {
            k: inherited[k]
            for k in ("GPUSTACK_URL", "GPUSTACK_API_KEY", "XDG_CONFIG_HOME", "NO_PROXY")
        }
        env.update(
            HOME=str(tmp_path), PATH="/usr/bin:/bin", PYTHONDONTWRITEBYTECODE="1"
        )
        if not installed:
            env["PYTHONPATH"] = inherited["PYTHONPATH"]
        calls = []

        def run(*args, tty=False, input_text=None, overrides=None):
            child_env = env.copy()
            for key, value in (overrides or {}).items():
                if value is None:
                    child_env.pop(key, None)
                else:
                    child_env[key] = value
            before = len(service.wire_calls)
            master = slave = None
            try:
                if tty:
                    import pty

                    master, slave = pty.openpty()
                result = subprocess.run(
                    [*entry, *map(str, args)],
                    cwd=tmp_path,
                    env=child_env,
                    stdin=slave
                    if tty
                    else (None if input_text is not None else subprocess.DEVNULL),
                    input=input_text,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            finally:
                if slave is not None:
                    os.close(slave)
                if master is not None:
                    os.close(master)
            assert "management-test" not in result.stdout + result.stderr
            calls.append(
                {
                    "args": list(map(str, args)),
                    "argv": [*entry, *map(str, args)],
                    "cwd": str(tmp_path),
                    "source_path_present": any(
                        key in child_env for key in ("PYTHONPATH", "PYTHONHOME")
                    ),
                    "exit_code": result.returncode,
                    "tty": tty,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "requests": [
                        {"method": r.method, "path": r.url.path}
                        for r in service.wire_calls[before:]
                    ],
                }
            )
            trace = tmp_path / "interaction-calls.json"
            trace.write_text(json.dumps(calls, indent=2))
            trace.chmod(0o600)
            return result

        yield service, run, env


def leaves(parser):
    children = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if parser.get_default("handler") is not None:
        yield parser
    for action in children:
        for child in dict.fromkeys(action.choices.values()):
            yield from leaves(child)


def test_local_capabilities_work_without_connection_settings(public_cli):
    service, run, _ = public_cli
    result = run(
        "capabilities",
        "--local",
        "--no-input",
        "--output",
        "json",
        overrides={"GPUSTACK_URL": None, "GPUSTACK_API_KEY": None},
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["data"]["scope"]["local"] is True
    assert service.wire_calls == []


def test_every_leaf_has_independent_description_and_examples():
    for parser in leaves(build_parser()):
        assert parser.description, parser.prog
        assert "Examples:" in parser.description, parser.prog
        text = parser.format_help()
        assert text.index("Examples:") < text.index("\noptions:"), parser.prog
        assert "--no-input" in parser.format_help(), parser.prog
        assert "structured syntax errors on a TTY" in parser.epilog, parser.prog
        assert "specify --output json" in parser.epilog, parser.prog


@pytest.mark.parametrize(
    "command, words",
    [
        (["models", "restore-plan"], ["plan", "no remote write", "deploy apply"]),
        (["models", "delete"], ["--yes", "delete", "models status"]),
        (["routes", "policy", "set"], ["--yes", "policy", "policy get"]),
        (["models", "smoke"], ["inference", "seconds", "32"]),
        (["deploy", "evaluate"], ["Server", "no deployment", "60"]),
        (["deploy", "plan"], ["Existing-model change", "--spec-file", "no deployment"]),
        (["deploy"], ["TTY", "--spec-file", "no inference"]),
        (["deploy", "apply"], ["Reviewed plan", "--confirm", "timeout does not undo"]),
    ],
)
def test_critical_leaf_help_is_self_contained(public_cli, command, words):
    service, run, _ = public_cli
    result = run(*command, "--help")
    assert result.returncode == 0
    text = " ".join(result.stdout.lower().split())
    for word in words:
        assert word.lower() in text
    assert "Examples:" in result.stdout
    assert not service.wire_calls


def test_deployment_replica_help_matches_rejection_before_remote_calls(public_cli):
    service, run, _ = public_cli
    helped = run("deploy", "plan", "--help")
    assert helped.returncode == 0
    assert "at least 1" in helped.stdout
    failed = run(
        "deploy",
        "plan",
        "--source",
        "local_path",
        "--model",
        "/models/demo",
        "--cluster-id",
        "1",
        "--replicas",
        "0",
    )
    assert failed.returncode == 2, failed.stdout + failed.stderr
    payload = json.loads(failed.stdout)
    assert payload["errors"][0]["code"] == "validation_error"
    assert "at least one" in payload["summary"]
    assert not service.wire_calls


@pytest.mark.parametrize(
    "command", [["models", "scale", "demo"], ["models", "rollout", "status"]]
)
def test_syntax_error_help_instruction_opens_the_matching_help(public_cli, command):
    service, run, _ = public_cli
    failed = run(*command, "--pretty")
    assert failed.returncode == 2
    assert failed.stdout == ""
    hint = next(line for line in failed.stderr.splitlines() if line.startswith("Run '"))
    help_command = hint.removeprefix("Run '").split("'", 1)[0]
    helped = run(*shlex.split(help_command)[1:])
    assert helped.returncode == 0
    assert "Examples:" in helped.stdout
    assert f"gpustackctl {' '.join(command[:2])}" in helped.stdout
    assert not service.wire_calls


def test_update_help_does_not_expose_internal_missing_value_markers():
    root = build_parser()
    leaf = next(
        parser for parser in leaves(root) if parser.prog.endswith("models update")
    )
    text = leaf.format_help()
    assert "UNSET" not in text and "object at 0x" not in text
    assert "omission preserves" in text.lower()
    assert "explicit null" in text.lower()


@pytest.mark.parametrize(
    "command,group",
    [
        ("deploy plan", "Plan input:"),
        ("deploy", "Interactive deployment:"),
        ("deploy apply", "Reviewed plan:"),
        ("models update", "Runtime settings:"),
        ("models benchmark", "Workload and limits:"),
    ],
)
def test_large_command_help_keeps_usage_short_and_full_options_visible(command, group):
    leaf = next(p for p in leaves(build_parser()) if p.prog == f"gpustackctl {command}")
    text = leaf.format_help()
    assert len(text.split("\n\n", 1)[0].splitlines()) <= 2
    assert "[OPTIONS]" in text
    assert group in text
    for action in leaf._actions:
        for flag in action.option_strings:
            assert flag in text, (command, flag)


def test_every_documented_help_example_uses_a_valid_command():
    root = build_parser()
    examples = []
    for leaf in leaves(root):
        for line in leaf.description.split("Examples:\n", 1)[1].splitlines():
            if line.strip().startswith("gpustackctl "):
                args = root.parse_args(shlex.split(line.strip())[1:])
                assert hasattr(args, "handler"), line
                examples.append(line)
    assert len(examples) >= 50


def help_examples(run, *command):
    """Use the installed or source CLI's printed examples, not a parallel recipe."""
    result = run(*command, "--help")
    assert result.returncode == 0, result.stdout + result.stderr
    examples = [
        shlex.split(line.strip())[1:]
        for line in result.stdout.splitlines()
        if line.strip().startswith("gpustackctl ")
    ]
    assert examples, result.stdout
    return examples


def test_configuration_help_workflow_preserves_profiles_and_never_connects(
    public_cli, tmp_path
):
    service, run, env = public_cli
    key = "help-example-private-key"
    key_file = tmp_path / "management.key"
    key_file.write_text(key, encoding="utf-8")
    key_file.chmod(0o600)
    configure = help_examples(run, "configure")[0]
    configure[configure.index("--url") + 1] = env["GPUSTACK_URL"]
    overrides = {"GPUSTACK_URL": None, "GPUSTACK_API_KEY": None}
    for profile in ("production", "dev"):
        arguments = list(configure)
        arguments[arguments.index("--profile") + 1] = profile
        result = run(*arguments, overrides=overrides)
        assert result.returncode == 0, result.stdout + result.stderr
        assert key not in result.stdout + result.stderr
    path = tmp_path / "gpustackctl" / "config.toml"
    before = tomllib.loads(path.read_text(encoding="utf-8"))
    assert before["default_profile"] == "dev"
    switch, inspect = help_examples(run, "config", "use")
    result = run(*switch, overrides=overrides)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["data"]["default_profile"] == "production"
    assert key not in result.stdout + result.stderr
    result = run(*inspect, overrides=overrides)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "production" in result.stdout
    assert key not in result.stdout + result.stderr
    after = tomllib.loads(path.read_text(encoding="utf-8"))
    assert after["default_profile"] == "production"
    assert after["profiles"] == before["profiles"]
    assert path.stat().st_mode & 0o077 == 0
    assert service.wire_calls == []


@pytest.mark.parametrize("compatible", [True, False])
def test_evaluation_help_example_saves_assessment_without_deploying(
    public_cli, tmp_path, compatible
):
    service, run, _ = public_cli
    service.compatible = compatible
    body = {
        "cluster_id": 1,
        "model_specs": [
            {
                "source": "local_path",
                "local_path": "/models/demo",
                "backend": "vLLM",
                "replicas": 1,
            }
        ],
    }
    source = tmp_path / "evaluation.json"
    source.write_text(json.dumps(body), encoding="utf-8")
    source.chmod(0o600)
    result = run(*help_examples(run, "deploy", "evaluate")[0])
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["meta"]["command"] == "gpustackctl deploy evaluate"
    assert payload["data"]["status"] == ("compatible" if compatible else "incompatible")
    assert payload["data"]["deployment_mutation"] is False
    assert payload["data"]["inference_requests"] == 0
    receipt = tmp_path / "assessment.json"
    assert json.loads(receipt.read_text(encoding="utf-8"))["data"] == payload["data"]
    assert receipt.stat().st_mode & 0o077 == 0
    assert [(request.method, request.url.path) for request in service.wire_calls] == [
        ("POST", "/v2/model-evaluations")
    ]
    assert json.loads(service.wire_calls[0].content) == body


def test_common_model_commands_precede_advanced_commands():
    parser = build_parser()
    models = next(
        a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
    ).choices["models"]
    help_text = models.format_help()
    assert help_text.index("list") < help_text.index("runtime")


@pytest.mark.parametrize(
    "command",
    [
        ["models", "delete", "--id", "10"],
        ["models", "stop", "--id", "10"],
        ["models", "scale", "--id", "10", "--replicas", "0"],
        ["models", "update", "--id", "10", "--replicas", "2"],
        ["models", "update", "--id", "10", "--backend-parameter=--max-model-len=4096"],
        ["access", "create", "--route", "demo"],
        ["api-keys", "create", "--name", "test", "--scope", "inference"],
        ["routes", "delete", "--id", "201"],
        ["routes", "policy", "set", "--id", "201", "--policy", "public"],
        ["workers", "update", "--id", "11", "--maintenance", "enabled"],
        ["models", "file-reset", "--id", "1"],
        ["route-targets", "delete", "--id", "1"],
    ],
)
@pytest.mark.parametrize("tty", [False, True])
def test_unconfirmed_mutation_stops_before_remote_calls(public_cli, command, tty):
    service, run, _ = public_cli
    result = run(*command, "--no-input", "--output", "json", tty=tty)
    assert result.returncode == 6, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["errors"][0]["code"] == "user_action_required"
    assert "--yes" in payload["summary"]
    assert not service.wire_calls


@pytest.mark.parametrize("tty", [False, True])
def test_no_input_launch_returns_a_safe_continuation(public_cli, tty):
    service, run, _ = public_cli
    result = run(
        "--no-input",
        "deploy",
        "--cluster-id",
        "1",
        "--output",
        "json",
        tty=tty,
    )
    assert result.returncode == 6
    details = json.loads(result.stdout)["errors"][0]["details"]
    assert details["reason"] in {"non_tty", "input_disabled"}
    assert any("deploy plan" in c for c in details["continuation_commands"])
    assert not service.wire_calls


@pytest.mark.parametrize("input_kind", ["stdin", "file"])
def test_configure_secure_input_does_not_prompt_or_leak(
    public_cli, tmp_path, input_kind
):
    service, run, env = public_cli
    secret = "fixture-secret-for-secure-config"
    key_file = tmp_path / "key.txt"
    key_file.write_text(secret + "\n")
    key_file.chmod(0o600)
    flags = (
        ["--api-key-stdin"] if input_kind == "stdin" else ["--api-key-file", key_file]
    )
    result = run(
        "configure",
        "--profile",
        "review",
        "--url",
        env["GPUSTACK_URL"],
        "--no-input",
        *flags,
        input_text=secret + "\n" if input_kind == "stdin" else None,
        tty=input_kind == "file",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["data"]["profile"] == "review"
    assert result.stderr == ""
    assert secret not in result.stdout
    config = tmp_path / "gpustackctl" / "config.toml"
    assert config.stat().st_mode & 0o077 == 0
    assert secret in config.read_text()
    assert not service.wire_calls


@pytest.mark.parametrize("content", ["", "a\nb", "x" * 8193, "a\x00b"])
def test_invalid_secure_input_never_writes_configuration(public_cli, tmp_path, content):
    service, run, env = public_cli
    result = run(
        "configure",
        "--url",
        env["GPUSTACK_URL"],
        "--api-key-stdin",
        "--no-input",
        input_text=content,
    )
    assert result.returncode == 2
    assert not (tmp_path / "gpustackctl/config.toml").exists()
    assert not service.wire_calls


@pytest.mark.parametrize("kind", ["public", "symlink", "hardlink", "directory"])
def test_unsafe_secret_files_are_rejected(public_cli, tmp_path, kind):
    _, run, env = public_cli
    target = tmp_path / "secret"
    target.write_text("safe-fixture-secret")
    target.chmod(0o600)
    selected = target
    if kind == "public":
        target.chmod(0o644)
    elif kind == "symlink":
        selected = tmp_path / "link"
        selected.symlink_to(target)
    elif kind == "hardlink":
        selected = tmp_path / "link"
        os.link(target, selected)
    else:
        selected = tmp_path
    result = run(
        "configure",
        "--url",
        env["GPUSTACK_URL"],
        "--api-key-file",
        selected,
        "--no-input",
    )
    assert result.returncode == 2
    assert "safe-fixture-secret" not in result.stdout + result.stderr
    assert not (tmp_path / "gpustackctl/config.toml").exists()


def test_complete_configure_on_tty_never_asks_optional_questions(public_cli):
    service, run, env = public_cli
    result = run(
        "configure",
        "--profile",
        "dev",
        "--url",
        env["GPUSTACK_URL"],
        "--api-key",
        "synthetic-key",
        tty=True,
    )
    assert result.returncode == 0
    assert result.stderr == ""
    assert not service.wire_calls


def test_effective_profile_and_environment_origins_are_visible(public_cli):
    service, run, env = public_cli
    assert (
        run(
            "configure",
            "--profile",
            "dev",
            "--url",
            "https://profile.example",
            "--api-key",
            "stored-key",
            "--no-input",
        ).returncode
        == 0
    )
    result = run("--profile", "dev", "config", "get", "--organization-id", "42")
    data = json.loads(result.stdout)["data"]
    assert data["values"]["url"] == env["GPUSTACK_URL"]
    assert data["sources"]["url"] == "environment:GPUSTACK_URL"
    assert data["sources"]["api_key"] == "environment:GPUSTACK_API_KEY"
    assert data["sources"]["organization_id"] == "argument:--organization-id"
    refusal = run("--profile", "dev", "models", "delete", "--id", "10", "--no-input")
    details = json.loads(refusal.stdout)["errors"][0]["details"]
    assert details["identity"]["server_url"] == env["GPUSTACK_URL"]
    assert details["identity"]["profile"] == "dev"
    assert details["target"]["model_id"] == 10
    assert not service.wire_calls


def test_old_ambiguous_commands_are_not_executed(public_cli):
    service, run, _ = public_cli
    for args in (
        ["models", "restore"],
        ["routes", "access-get"],
        ["routes", "access-set"],
    ):
        result = run(*args, "--no-input")
        assert result.returncode == 2
    assert not service.wire_calls


def test_default_json_when_stdout_is_piped_even_with_terminal_stdin(public_cli):
    _, run, _ = public_cli
    result = run("models", "list", tty=True)
    assert result.returncode == 0
    assert json.loads(result.stdout)["meta"]["output"] == "json"


def test_new_named_inputs_parse_consistently():
    parser = build_parser()
    plan = parser.parse_args(
        [
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--cluster-id",
            "1",
        ]
    )
    assert str(plan.cluster) == "1"
    restored = parser.parse_args(
        ["models", "restore-plan", "--snapshot-file", "baseline.json"]
    )
    assert restored.snapshot == "baseline.json"
