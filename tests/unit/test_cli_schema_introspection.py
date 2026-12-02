"""Schema introspection (--local --schema --command) and --compact JSON output."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import jsonschema
import pytest

from gpustack_ctl.cli import main

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]


def _cli_subprocess_command(tmp_path: Path) -> tuple[list[str], dict[str, str], Path]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("GPUSTACK_", "RUN_GPUSTACK_"))
    }
    env.update(
        HOME=str(tmp_path),
        XDG_CONFIG_HOME=str(tmp_path),
        NO_PROXY="127.0.0.1,localhost",
        PYTHONDONTWRITEBYTECODE="1",
    )
    installed = os.environ.get("GPUSTACK_TEST_CLI_BIN")
    if installed:
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        return [installed], env, tmp_path
    venv_cli = ROOT / ".venv/bin/gpustackctl"
    env["PYTHONPATH"] = str(ROOT / "src")
    if venv_cli.is_file() and Path(sys.executable).parent == venv_cli.parent:
        return [str(venv_cli)], env, ROOT
    return [sys.executable, "-B", "-m", "gpustack_ctl"], env, ROOT


def test_local_schema_generates_valid_draft_2020_12_for_all_81_commands(capsys):
    with (
        patch("gpustack_ctl.core.context.load_settings", side_effect=AssertionError),
        patch("gpustack_ctl.core.context.build_client", side_effect=AssertionError),
    ):
        assert main(["capabilities", "--local", "--schema", "--compact"]) == 0
    raw = capsys.readouterr().out
    assert raw.count("\n") == 1
    assert '": "' not in raw
    payload = json.loads(raw)
    assert payload["ok"] is True
    assert payload["data"]["scope"] == {
        "local": True,
        "environment": False,
        "schema": True,
    }
    cli = payload["data"]["environment"]["capabilities"]["cli"]
    global_schema = cli["global_options"]["arguments_schema"]
    jsonschema.Draft202012Validator.check_schema(global_schema)
    assert "compact" in global_schema["properties"]

    commands = cli["commands"]
    assert len(commands) == 81
    by_name = {entry["command"]: entry for entry in commands}
    for _name, entry in by_name.items():
        jsonschema.Draft202012Validator.check_schema(entry["arguments_schema"])
        assert "UNSET" not in json.dumps(entry)
        assert entry["side_effect"]["effect"] in {
            "local",
            "local_write",
            "read",
            "evaluation",
            "inference",
            "mixed",
            "write",
        }
        assert entry["side_effect"]["confirmation"] in {
            "none",
            "yes",
            "confirm",
        }

    assert by_name["deploy"]["side_effect"] == {
        "effect": "mixed",
        "confirmation": "yes",
        "requires_settings": "conditional",
    }

    assert by_name["deploy plan"]["side_effect"] == {
        "effect": "mixed",
        "confirmation": "none",
        "requires_settings": True,
    }
    assert by_name["models smoke"]["side_effect"]["effect"] == "inference"
    assert by_name["configure"]["side_effect"] == {
        "effect": "local_write",
        "confirmation": "none",
        "requires_settings": False,
    }
    assert by_name["config get"]["side_effect"]["effect"] == "local"
    assert by_name["models delete"]["side_effect"]["confirmation"] == "yes"
    for write_cmd in (
        "models file-reset",
        "workers update",
        "route-targets update",
        "route-targets set-fallback",
        "route-targets delete",
    ):
        assert by_name[write_cmd]["side_effect"] == {
            "effect": "write",
            "confirmation": "yes",
            "requires_settings": True,
        }
    for read_cmd in (
        "instances list",
        "instances get",
        "instances log-options",
        "models file-get",
        "models catalog",
        "models pd-modes",
        "models draft-models",
        "clusters topology",
        "clusters access",
        "backends catalog",
        "model-providers list",
    ):
        assert by_name[read_cmd]["side_effect"] == {
            "effect": "read",
            "confirmation": "none",
            "requires_settings": True,
        }
    assert by_name["deploy apply"]["side_effect"]["confirmation"] == "confirm"
    assert all(entry.get("execution_restriction") is None for entry in commands)


def test_local_schema_filters_one_command_and_renders_pretty_table(capsys):
    assert (
        main(
            [
                "capabilities",
                "--local",
                "--schema",
                "--command",
                "models   smoke",
                "--output",
                "json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["data"]["scope"] == {
        "local": True,
        "environment": False,
        "schema": True,
        "command": "models smoke",
    }
    commands = payload["data"]["environment"]["capabilities"]["cli"]["commands"]
    assert len(commands) == 1
    smoke = commands[0]
    assert smoke["command"] == "models smoke"
    props = smoke["arguments_schema"]["properties"]
    assert props["route"]["type"] == "string"
    assert "route" in smoke["arguments_schema"]["required"]
    assert props["max_response_bytes"]["type"] == "integer"
    assert props["max_response_bytes"]["minimum"] == 1
    assert props["timeout"]["type"] == "number"

    assert (
        main(
            [
                "capabilities",
                "--local",
                "--schema",
                "--command",
                "config check",
                "--output",
                "json",
            ]
        )
        == 0
    )
    check_schema = json.loads(capsys.readouterr().out)["data"]["environment"][
        "capabilities"
    ]["cli"]["commands"][0]["arguments_schema"]["properties"]
    assert check_schema["read_timeout"]["type"] == "number"
    assert check_schema["read_timeout"]["exclusiveMinimum"] == 0

    assert (
        main(
            [
                "capabilities",
                "--local",
                "--schema",
                "--command",
                "models smoke",
                "--pretty",
                "--wide",
            ]
        )
        == 0
    )
    pretty_text = capsys.readouterr().out
    assert "side_effect: effect=inference" in pretty_text
    assert "Arguments:" in pretty_text
    assert "--max-tokens" in pretty_text


def test_local_schema_rejects_unknown_command_and_invalid_combinations(capsys):
    assert (
        main(
            [
                "capabilities",
                "--local",
                "--schema",
                "--command",
                "deploy plans",
                "--output",
                "json",
            ]
        )
        == 2
    )
    err = json.loads(capsys.readouterr().out)["errors"][0]
    assert err["code"] == "validation_error"
    assert err["details"]["reason"] == "unknown_cli_command"
    assert any(
        "deploy plan" in cmd for cmd in err["details"].get("suggested_commands", [])
    )

    for flags in (
        ["--schema"],
        ["--command", "deploy plan"],
        ["--local", "--command", "   "],
    ):
        assert main(["capabilities", *flags, "--output", "json"]) == 2
        conflict = json.loads(capsys.readouterr().out)["errors"][0]
        assert conflict["code"] == "argument_error"
        assert conflict["details"]["reason"] == "capability_query_conflict"


@pytest.mark.parametrize(
    "flags",
    [
        ["--compact", "--pretty"],
        ["--compact", "--output", "pretty"],
        ["--compact", "--output", "jsonl"],
    ],
)
def test_compact_rejects_pretty_and_jsonl_combinations(flags, capsys):
    code = main([*flags, "capabilities", "--local"])
    assert code == 2
    out, err = capsys.readouterr()
    combined = out + err
    assert "--compact cannot be combined" in combined


def test_compact_forces_single_line_json_on_tty_and_errors(capsys):
    fake_tty = StringIO()
    fake_tty.isatty = lambda: True  # type: ignore[method-assign]
    with patch("sys.stdout", fake_tty):
        code = main(["capabilities", "--local", "--compact"])
    assert code == 0
    rendered = fake_tty.getvalue()
    assert rendered.count("\n") == 1
    assert json.loads(rendered)["ok"] is True

    code = main(["--compact", "capabilities", "--schema"])
    assert code == 2
    err_json = capsys.readouterr().out
    assert err_json.count("\n") == 1
    assert json.loads(err_json)["ok"] is False


def test_local_schema_subprocess_honors_installed_cli_binary(tmp_path):
    entry, env, cwd = _cli_subprocess_command(tmp_path)

    full = subprocess.run(
        [
            *entry,
            "capabilities",
            "--local",
            "--schema",
            "--no-input",
            "--output",
            "json",
            "--compact",
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert full.returncode == 0, full.stdout + full.stderr
    assert full.stdout.count("\n") == 1
    assert '": "' not in full.stdout
    full_payload = json.loads(full.stdout)
    assert full_payload["ok"] is True
    cli = full_payload["data"]["environment"]["capabilities"]["cli"]
    jsonschema.Draft202012Validator.check_schema(
        cli["global_options"]["arguments_schema"]
    )
    assert len(cli["commands"]) == 81
    for command_entry in cli["commands"]:
        jsonschema.Draft202012Validator.check_schema(command_entry["arguments_schema"])

    filtered = subprocess.run(
        [
            *entry,
            "capabilities",
            "--local",
            "--schema",
            "--command",
            "models update",
            "--no-input",
            "--output",
            "json",
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert filtered.returncode == 0, filtered.stdout + filtered.stderr
    filtered_payload = json.loads(filtered.stdout)
    commands = filtered_payload["data"]["environment"]["capabilities"]["cli"][
        "commands"
    ]
    assert len(commands) == 1
    assert commands[0]["command"] == "models update"
    props = commands[0]["arguments_schema"]["properties"]
    assert props["wait"]["type"] == "boolean"
    assert props["wait"]["default"] is False
    assert props["wait_timeout"]["type"] == "number"
    assert props["wait_timeout"]["default"] == 300.0
    assert props["wait_interval"]["type"] == "number"
    assert props["wait_interval"]["default"] == 2.0
    assert props["progress"]["enum"] == ["auto", "plain", "jsonl", "quiet"]

    unknown = subprocess.run(
        [
            *entry,
            "capabilities",
            "--local",
            "--schema",
            "--command",
            "unknown command",
            "--no-input",
            "--output",
            "json",
            "--compact",
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert unknown.returncode == 2
    assert unknown.stdout.count("\n") == 1
    err = json.loads(unknown.stdout)
    assert err["ok"] is False
    assert err["errors"][0]["code"] == "validation_error"
    assert err["errors"][0]["details"]["reason"] == "unknown_cli_command"


def test_local_schema_supports_command_prefix_filtering_end_to_end(capsys):
    assert (
        main(
            [
                "capabilities",
                "--local",
                "--schema",
                "--command",
                "instances",
                "--output",
                "json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["data"]["scope"]["command"] == "instances"
    names = [
        entry["command"]
        for entry in payload["data"]["environment"]["capabilities"]["cli"]["commands"]
    ]
    assert set(names) == {"instances list", "instances get", "instances log-options"}

    assert (
        main(
            [
                "capabilities",
                "--local",
                "--schema",
                "--command",
                "models   rollout",
                "--output",
                "json",
            ]
        )
        == 0
    )
    nested = json.loads(capsys.readouterr().out)
    nested_names = [
        entry["command"]
        for entry in nested["data"]["environment"]["capabilities"]["cli"]["commands"]
    ]
    assert set(nested_names) == {
        "models rollout plan",
        "models rollout apply",
        "models rollout status",
    }


def test_local_capabilities_command_filter_trims_api_surface(capsys):
    assert (
        main(
            [
                "capabilities",
                "--local",
                "--command",
                "deploy plan",
                "--output",
                "json",
            ]
        )
        == 0
    )
    deploy_plan_surface = json.loads(capsys.readouterr().out)["data"]["environment"][
        "capabilities"
    ]["cli"]["api_surface"]
    assert deploy_plan_surface["management_prefix"] == "/v2"
    assert deploy_plan_surface["inference_prefix"] == "/v1"
    assert deploy_plan_surface["release_certification"] == {
        "status": "unknown",
        "reason": "not_assessed_by_capabilities",
    }
    assert [e["command"] for e in deploy_plan_surface["entries"]] == ["deploy plan"]
    assert deploy_plan_surface["execution_restrictions"] == {}

    assert (
        main(
            [
                "capabilities",
                "--local",
                "--command",
                "route-targets update",
                "--output",
                "json",
            ]
        )
        == 0
    )
    target_surface = json.loads(capsys.readouterr().out)["data"]["environment"][
        "capabilities"
    ]["cli"]["api_surface"]
    assert target_surface["execution_restrictions"] == {}
    assert [e["command"] for e in target_surface["entries"]] == [
        "route-targets update/delete/set-fallback"
    ]

    assert (
        main(
            [
                "capabilities",
                "--local",
                "--command",
                "config get",
                "--output",
                "json",
            ]
        )
        == 0
    )
    local_surface = json.loads(capsys.readouterr().out)["data"]["environment"][
        "capabilities"
    ]["cli"]["api_surface"]
    assert local_surface["entries"] == []
    assert local_surface["execution_restrictions"] == {}

    assert main(["capabilities", "--local", "--output", "json"]) == 0
    full_surface = json.loads(capsys.readouterr().out)["data"]["environment"][
        "capabilities"
    ]["cli"]["api_surface"]
    assert full_surface["execution_restrictions"] == {}
    assert len(full_surface["entries"]) == 44
