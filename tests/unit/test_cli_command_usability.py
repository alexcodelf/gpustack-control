"""CLI spelling, discovery, local profile switching and strict input contracts."""

from __future__ import annotations

import argparse
import io
import json
import os
from unittest.mock import patch

import pytest

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.core.api_surface import CLI_WRITE_RESTRICTIONS
from gpustack_ctl.core.config import (
    Settings,
    load_config,
    save_config_profile,
    use_config_profile,
)
from gpustack_ctl.core.control_input import parse_json_argument
from gpustack_ctl.core.errors import ArgumentError, ConfigError, ValidationError

pytestmark = pytest.mark.slow


def parsers(root):
    yield root
    for action in root._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from parsers(child)


def test_all_parsers_require_full_long_option_names():
    for parser in parsers(build_parser()):
        assert parser.allow_abbrev is False, parser.prog


@pytest.mark.parametrize(
    "argv",
    [
        ["models", "delete", "--id", "10", "--y"],
        ["deploy", "apply", "--plan-file", "unused.json", "--conf"],
        [
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--cluster",
            "1",
        ],
        ["models", "restore-plan", "--snapshot", "unused.json"],
        ["--prof", "dev", "config", "get"],
        ["models", "--out=json", "list"],
        ["models", "list", "--out=json"],
    ],
)
def test_implicit_abbreviations_never_dispatch(argv, capsys):
    with patch("gpustack_ctl.cli.create_context") as create:
        assert main([*argv, "--no-input"]) == 2
        create.assert_not_called()
    assert json.loads(capsys.readouterr().out)["errors"][0]["code"] == "argument_error"


@pytest.mark.parametrize("tty", [False, True])
@pytest.mark.parametrize(
    "flags", [["--pretty"], ["--output", "pretty"], ["-o", "pretty"], ["-opretty"]]
)
def test_pretty_syntax_errors_go_to_stderr_even_without_a_tty(tty, flags, capsys):
    stream = io.StringIO()
    stream.isatty = lambda: tty
    with patch("sys.stdin", stream):
        assert main(["config", "get", "--bad", *flags]) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "error:" in output.err


def test_each_group_lists_specific_action_summaries():
    for parser in parsers(build_parser()):
        prefix = parser.prog.removeprefix("gpustackctl").strip()
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                summaries = {
                    choice.dest: choice.help for choice in action._choices_actions
                }
                for name, child in action.choices.items():
                    command = f"{prefix} {name}".strip()
                    if command in CLI_WRITE_RESTRICTIONS:
                        assert name not in summaries, command
                        assert child.description and "SUPPRESS" not in child.description
                    else:
                        assert summaries.get(name), (parser.prog, name)


def test_output_short_option_is_available_at_every_command_level():
    for parser in parsers(build_parser()):
        assert (
            parser._option_string_actions["-o"]
            is parser._option_string_actions["--output"]
        ), parser.prog


@pytest.mark.parametrize("position", range(4))
@pytest.mark.parametrize("output", [["-o", "json"], ["-o=json"], ["-ojson"]])
def test_short_output_keeps_nested_command_options(position, output):
    path = ["models", "rollout", "status"]
    parser = build_parser()
    short = parser.parse_args(
        [*path[:position], *output, *path[position:], "-f", "journal.json"]
    )
    long = parser.parse_args(
        [*path, "--output", "json", "--rollout-file", "journal.json"]
    )
    assert vars(short) == vars(long)


@pytest.mark.parametrize(
    "output", [["-o", "json"], ["-o=json"], ["-ojson"], ["-o", "jsonl"], ["-ojsonl"]]
)
def test_short_output_formats_syntax_errors_on_a_tty(output, monkeypatch, capsys):
    with patch("gpustack_ctl.cli.create_context") as create:
        monkeypatch.setattr("gpustack_ctl.cli._stream_is_tty", lambda stream: True)
        assert main(["config", "get", "--bad", *output]) == 2
        create.assert_not_called()
    result = capsys.readouterr()
    assert result.err == ""
    if "jsonl" in "".join(output):
        payloads = [json.loads(line) for line in result.out.splitlines()]
        assert [p["type"] for p in payloads] == ["error", "end"]
    else:
        assert json.loads(result.out)["errors"][0]["code"] == "argument_error"


@pytest.mark.parametrize("tty", [False, True])
@pytest.mark.parametrize(
    "flags", [["-fojsonl"], ["-fo=jsonl"], ["-fo", "jsonl"], ["-f", "-ojsonl"]]
)
@pytest.mark.parametrize("bad_first", [False, True])
def test_clustered_output_formats_log_syntax_errors(
    tty, flags, bad_first, monkeypatch, capsys
):
    parser = build_parser()
    args = parser.parse_args(["models", "logs", "demo", *flags])
    assert args.follow and args.output == "jsonl"
    suffix = ["--bad", *flags] if bad_first else [*flags, "--bad"]
    with patch("gpustack_ctl.cli.create_context") as create:
        monkeypatch.setattr("gpustack_ctl.cli._stream_is_tty", lambda stream: tty)
        assert main(["models", "logs", "demo", *suffix]) == 2
        create.assert_not_called()
    result = capsys.readouterr()
    assert result.err == ""
    events = [json.loads(line) for line in result.out.splitlines()]
    assert [event["type"] for event in events] == ["error", "end"]
    assert events[0]["data"]["code"] == "argument_error"
    assert events[1]["data"]["exit_code"] == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["deploy", "apply", "-fojsonl", "--bad"],
        ["deploy", "apply", "-f-ojsonl", "--bad"],
        ["deploy", "apply", "--plan-file=-ojsonl", "--bad"],
        ["models", "logs", "--name=-ojsonl", "--bad"],
        ["models", "logs", "demo", "--bad", "--", "-fojsonl"],
    ],
)
def test_output_spellings_in_values_or_after_marker_do_not_select_jsonl(
    argv, monkeypatch, capsys
):
    monkeypatch.setattr("gpustack_ctl.cli._stream_is_tty", lambda stream: True)
    with patch("gpustack_ctl.cli.create_context") as create:
        assert main(argv) == 2
        create.assert_not_called()
    result = capsys.readouterr()
    assert result.out == ""
    assert "error:" in result.err


@pytest.mark.parametrize(
    "suffix",
    [
        ["-fojsonl", "--profile"],
        ["--profile", "-fojsonl"],
        ["--output=jsonl", "--profile"],
        ["--pretty", "--tail"],
    ],
)
def test_incomplete_options_preserve_explicit_error_format(suffix, monkeypatch, capsys):
    monkeypatch.setattr("gpustack_ctl.cli._stream_is_tty", lambda stream: True)
    with patch("gpustack_ctl.cli.create_context") as create:
        assert main(["models", "logs", "demo", *suffix]) == 2
        create.assert_not_called()
    result = capsys.readouterr()
    if "--pretty" in suffix:
        assert result.out == ""
        assert "error:" in result.err
    else:
        events = [json.loads(line) for line in result.out.splitlines()]
        assert [event["type"] for event in events] == ["error", "end"]
        assert result.err == ""


@pytest.mark.parametrize(
    "suffix, expected",
    [
        (["-fojsonl", "--output", "json"], "json"),
        (["--output", "json", "-fojsonl"], "jsonl"),
        (["--pretty", "-fojsonl"], "jsonl"),
        (["-fojsonl", "--pretty"], "jsonl"),
        (["-fojsonl", "--help"], "jsonl"),
    ],
)
def test_clustered_error_output_preserves_precedence_and_never_runs_help(
    suffix, expected, monkeypatch, capsys
):
    monkeypatch.setattr("gpustack_ctl.cli._stream_is_tty", lambda stream: True)
    with patch("gpustack_ctl.cli.create_context") as create:
        assert main(["models", "logs", "demo", "--bad", *suffix]) == 2
        create.assert_not_called()
    result = capsys.readouterr()
    assert result.err == ""
    if expected == "jsonl":
        assert [json.loads(line)["type"] for line in result.out.splitlines()] == [
            "error",
            "end",
        ]
    else:
        assert json.loads(result.out)["errors"][0]["code"] == "argument_error"


def test_clustered_syntax_error_is_jsonl_in_a_subprocess():
    from tests.unit.test_cli_help import run_cli

    result = run_cli("models", "logs", "demo", "-fojsonl", "--bad")
    assert result.returncode == 2
    assert result.stderr == ""
    events = [json.loads(line) for line in result.stdout.splitlines()]
    assert [event["type"] for event in events] == ["error", "end"]
    assert events[0]["data"]["code"] == "argument_error"


@pytest.mark.parametrize(
    "command", ["status", "wait", "logs", "scale", "stop", "update", "delete"]
)
def test_positional_deployment_name_preserves_explicit_name_selector(command):
    parser = build_parser()
    suffix = ["--replicas", "2"] if command == "scale" else []
    short_id = parser.parse_args(["models", command, "26", *suffix])
    long_id = parser.parse_args(["models", command, "--id", "26", *suffix])
    assert vars(short_id) == vars(long_id)
    assert short_id.model_id == 26 and short_id.name is None

    short_name = parser.parse_args(["models", command, "demo", *suffix])
    long_name = parser.parse_args(["models", command, "--name", "demo", *suffix])
    assert vars(short_name) == vars(long_name)
    assert short_name.name == "demo" and short_name.model_id is None

    explicit_numeric_name = parser.parse_args(
        ["models", command, "--name", "26", *suffix]
    )
    assert explicit_numeric_name.name == "26" and explicit_numeric_name.model_id is None


@pytest.mark.parametrize(
    "command", ["access create", "access show", "models smoke", "models benchmark"]
)
def test_positional_route_preserves_explicit_route_selector(command):
    parser = build_parser()
    path = command.split()
    suffix = ["--prompts-file", "prompts.txt"] if path[-1] == "benchmark" else []
    assert vars(parser.parse_args([*path, "demo", *suffix])) == vars(
        parser.parse_args([*path, "--route", "demo", *suffix])
    )


@pytest.mark.parametrize(
    "path",
    [
        "routes get",
        "routes update",
        "routes delete",
        "routes policy get",
        "routes policy set",
        "route-targets get",
        "route-targets update",
        "route-targets delete",
        "route-targets set-fallback",
        "api-keys get",
        "api-keys update",
        "api-keys delete",
        "clusters get",
        "clusters access",
        "clusters topology",
        "workers get",
        "workers update",
        "gpu-devices get",
        "backends get",
        "model-providers get",
    ],
)
def test_positional_resource_id_preserves_explicit_id_selector(path):
    parser = build_parser()
    command = path.split()
    suffix = (
        ["--policy", "authed"]
        if path == "routes policy set"
        else ["--clear"]
        if path == "route-targets set-fallback"
        else []
    )
    assert vars(parser.parse_args([*command, "26", *suffix])) == vars(
        parser.parse_args([*command, "--id", "26", *suffix])
    )


@pytest.mark.parametrize(
    "argv",
    [
        ["models", "status", "demo", "--id", "1"],
        ["models", "stop", "demo", "--name", "other", "--yes"],
        ["access", "create", "demo", "--route", "other", "--yes"],
        ["routes", "delete", "26", "--id", "27", "--yes"],
        ["workers", "get", "0"],
    ],
)
def test_ambiguous_or_invalid_positional_targets_never_dispatch(argv, capsys):
    with patch("gpustack_ctl.cli.create_context") as create:
        assert main([*argv, "-o", "json"]) == 2
        create.assert_not_called()
    assert json.loads(capsys.readouterr().out)["errors"][0]["code"] == "argument_error"


@pytest.mark.parametrize(
    "argv,unknown",
    [
        (["api-keys", "update", "--id", "501", "--name", "renamed", "--yes"], "--name"),
        (["routes", "get", "--id", "201", "--unknown", "demo"], "--unknown"),
        (
            ["workers", "update", "--id", "11", "--unknown=private-value", "--yes"],
            "--unknown",
        ),
        (["models", "status", "--id", "10", "--unknown", "demo"], "--unknown"),
    ],
)
def test_unknown_options_are_reported_before_positional_target_errors(
    argv, unknown, capsys
):
    with patch("gpustack_ctl.cli.create_context") as create:
        assert main([*argv, "-o", "json"]) == 2
        create.assert_not_called()
    output = capsys.readouterr().out
    payload = json.loads(output)
    assert payload["errors"][0]["code"] == "argument_error"
    assert "unrecognized argument" in payload["summary"]
    assert unknown in payload["summary"]
    assert "private-value" not in output


@pytest.mark.parametrize(
    "argv,command",
    [
        (["models", "scale", "demo"], "gpustackctl models scale"),
        (["routes", "get"], "gpustackctl routes get"),
        (["models", "rollout", "status"], "gpustackctl models rollout status"),
        (["models", "rollout"], "gpustackctl models rollout"),
        (
            ["models", "status", "demo", "--unknown=private-value"],
            "gpustackctl models status",
        ),
    ],
)
@pytest.mark.parametrize("output", ["pretty", "json", "jsonl"])
def test_syntax_errors_point_to_the_failing_command(argv, command, output, capsys):
    with patch("gpustack_ctl.cli.create_context") as create:
        assert main([*argv, "-o", output]) == 2
        create.assert_not_called()
    result = capsys.readouterr()
    assert "private-value" not in result.out + result.err
    if output == "pretty":
        assert result.out == ""
        assert result.err.startswith(f"usage: {command} [")
        assert f"Run '{command} --help'" in result.err
    else:
        assert result.err == ""
        if output == "jsonl":
            events = [json.loads(line) for line in result.out.splitlines()]
            assert [event["type"] for event in events] == ["error", "end"]
            error = events[0]["data"]
        else:
            error = json.loads(result.out)["errors"][0]
        assert error["code"] == "argument_error"
        assert error["details"]["usage"].startswith(f"usage: {command} [")
        assert error["details"]["help_command"] == f"{command} --help"


def test_option_separator_allows_a_literal_route_name():
    args = build_parser().parse_args(["access", "show", "--", "--literal-route"])
    assert args.route == "--literal-route"


def test_snapshot_positional_route_preserves_model_pin_and_output_path():
    parser = build_parser()
    options = ["--model-id", "10", "--save-to", "baseline.json"]
    positional = parser.parse_args(["models", "snapshot", "create", "demo", *options])
    explicit = parser.parse_args(
        ["models", "snapshot", "create", "--route", "demo", *options]
    )
    assert vars(positional) == vars(explicit)


def test_snapshot_conflicting_routes_are_rejected_before_connecting(capsys):
    with patch("gpustack_ctl.cli.create_context") as create:
        assert (
            main(
                [
                    "models",
                    "snapshot",
                    "create",
                    "demo",
                    "--route",
                    "other",
                    "--save-to",
                    "baseline.json",
                    "-o",
                    "json",
                ]
            )
            == 2
        )
        create.assert_not_called()
    assert json.loads(capsys.readouterr().out)["errors"][0]["code"] == "argument_error"


@pytest.mark.parametrize(
    "path,flag",
    [
        ("deploy apply", "--plan-file"),
        ("deploy evaluate", "--body-file"),
        ("models update demo", "--patch-file"),
        ("models snapshot show", "--snapshot-file"),
        ("models restore-plan", "--snapshot-file"),
        ("models runtime observe", "--snapshot-file"),
        ("models rollout status", "--rollout-file"),
        ("models rollout apply", "--rollout-file"),
    ],
)
def test_file_short_option_preserves_input_contract(path, flag):
    parser = build_parser()
    assert vars(parser.parse_args([*path.split(), "-f", "input.json"])) == vars(
        parser.parse_args([*path.split(), flag, "input.json"])
    )


def test_follow_short_option_is_specific_to_logs():
    parser = build_parser()
    assert vars(parser.parse_args(["models", "logs", "demo", "-f"])) == vars(
        parser.parse_args(["models", "logs", "--name", "demo", "--follow"])
    )


@pytest.mark.parametrize(
    "flag", ["--distributed-across-workers", "--distributed-inference-across-workers"]
)
@pytest.mark.parametrize(
    "value,expected", [("true", True), ("false", False), ("null", None)]
)
def test_distributed_update_names_build_the_same_native_field(flag, value, expected):
    from gpustack_ctl.models.model_update_cli import build_model_update_request

    args = build_parser().parse_args(["models", "update", "demo", flag, value])
    assert build_model_update_request(args).values == {
        "distributed_inference_across_workers": expected
    }


def test_access_stdin_name_preserves_credential_exclusivity():
    parser = build_parser()
    assert vars(
        parser.parse_args(["access", "show", "demo", "--api-key-stdin"])
    ) == vars(
        parser.parse_args(
            ["access", "show", "--route", "demo", "--api-key-value-stdin"]
        )
    )
    with pytest.raises(ArgumentError):
        parser.parse_args(
            ["access", "show", "demo", "--api-key-stdin", "--api-key-file", "key"]
        )


@pytest.mark.parametrize("command", ["plan", "interactive"])
@pytest.mark.parametrize("strategy", ["auto", "binpack", "spread"])
def test_placement_names_preserve_new_deployment_input(command, strategy):
    parser = build_parser()
    args = ["deploy", "plan"] if command == "plan" else ["deploy", "--model", "demo"]
    short = parser.parse_args([*args, "--placement-strategy", strategy])
    long = parser.parse_args([*args, "--scheduling-preference", strategy])
    assert vars(short) == vars(long)
    assert (
        short.scheduling_preference
        if command == "plan"
        else short.deploy_placement_strategy
    ) == strategy


@pytest.mark.parametrize("strategy", ["binpack", "spread"])
def test_update_placement_name_writes_the_native_field(strategy):
    from gpustack_ctl.models.model_update_cli import build_model_update_request

    args = build_parser().parse_args(
        ["models", "update", "demo", "--placement-strategy", strategy]
    )
    assert build_model_update_request(args).values == {"placement_strategy": strategy}


def test_output_after_separator_remains_a_target(monkeypatch, capsys):
    monkeypatch.setattr("gpustack_ctl.cli._stream_is_tty", lambda stream: True)
    with patch("gpustack_ctl.cli.create_context") as create:
        assert main(["config", "get", "--bad", "--", "-ojson"]) == 2
        create.assert_not_called()
    result = capsys.readouterr()
    assert result.out == ""
    assert "error:" in result.err


def test_positional_model_workflow_keeps_write_confirmation_and_readback(tmp_path):
    import httpx

    from tests.unit.cli_runtime_support import RuntimeService, http_cli

    service = RuntimeService()
    native_handler = service.handler

    def handler(request):
        if request.method == "GET" and request.url.path == "/v2/models":
            return httpx.Response(
                200,
                json={
                    "items": [service.model],
                    "pagination": {
                        "page": 1,
                        "perPage": 100,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        return native_handler(request)

    service.handler = handler

    with http_cli(tmp_path, service) as (service, cli, _):
        name = service.model["name"]
        observed = cli("models", "status", name)
        assert observed["data"]["model"]["id"] == service.model["id"]
        snapshot_path = tmp_path / "baseline.json"
        snapshot = cli(
            "models", "snapshot", "create", "demo", "--save-to", snapshot_path
        )
        saved = json.loads(snapshot_path.read_text())
        assert saved["identity"]["model_id"] == service.model["id"]
        assert snapshot_path.stat().st_mode & 0o077 == 0
        assert snapshot["data"]["remote_write"] is False
        refused = cli("models", "scale", name, "--replicas", 2, expected=6)
        assert refused["errors"][0]["details"]["target"]["name"] == name
        assert all(request.method == "GET" for request in service.wire_calls)
        service.wire_calls.clear()
        applied = cli("models", "scale", name, "--replicas", 2, "--yes")
        assert (
            service.model["replicas"] == applied["data"]["model_after"]["replicas"] == 2
        )
        writes = [request for request in service.wire_calls if request.method != "GET"]
        assert len(writes) == 1 and writes[0].method == "PUT"


def test_config_use_help_distinguishes_local_profile_switch():
    root = build_parser()
    leaf = next(p for p in parsers(root) if p.prog.endswith("config use"))
    help_text = leaf.format_help()
    assert "local default" in help_text.lower()
    assert "Server" in help_text
    with pytest.raises(ArgumentError):
        root.parse_args(["clusters", "set-default", "--id", "1", "--yes"])


def test_immutable_key_name_is_not_an_advertised_update_option():
    leaf = next(
        p for p in parsers(build_parser()) if p.prog.endswith("api-keys update")
    )
    assert "--name" not in leaf._option_string_actions
    assert "immutable" in leaf.format_help()
    with pytest.raises(ArgumentError):
        leaf.parse_args(["--id", "1", "--name", "new", "--yes"])


def profiles(tmp_path):
    path = tmp_path / "gpustackctl" / "config.toml"
    save_config_profile(
        profile="dev",
        settings=Settings("https://dev.invalid", "dev-fixture-secret", "1"),
        path=path,
    )
    save_config_profile(
        profile="production",
        settings=Settings("https://prod.invalid", "prod-fixture-secret", "2"),
        path=path,
        make_default=False,
    )
    return path


def test_config_use_preserves_credentials_and_only_changes_local_default(
    tmp_path, monkeypatch, capsys
):
    path = profiles(tmp_path)
    before = load_config(path=path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("GPUSTACK_URL", "https://override.invalid")
    monkeypatch.setenv("GPUSTACK_API_KEY", "environment-fixture-secret")
    with patch(
        "gpustack_ctl.core.context.build_client",
        side_effect=AssertionError("no remote client allowed"),
    ):
        assert main(["config", "use", "production", "--no-input"]) == 0
    output = capsys.readouterr()
    payload = json.loads(output.out)
    assert payload["data"]["default_profile"] == "production"
    assert payload["data"]["remote_write"] is False
    assert "values" not in payload["data"]
    assert payload["data"]["profile_values"]["url"] == "https://prod.invalid"
    after = load_config(path=path)
    assert after.profiles == before.profiles
    assert after.default_profile == "production"
    assert path.stat().st_mode & 0o077 == 0
    for secret in (
        "dev-fixture-secret",
        "prod-fixture-secret",
        "environment-fixture-secret",
    ):
        assert secret not in output.out + output.err
    assert main(["config", "get"]) == 0
    effective = json.loads(capsys.readouterr().out)["data"]
    assert effective["values"]["url"] == "https://override.invalid"
    assert effective["profile_values"]["url"] == "https://prod.invalid"


@pytest.mark.parametrize(
    "operation,title", [("use", "Stored profile"), ("configure", "Saved profile")]
)
def test_profile_writes_do_not_label_saved_values_as_effective(
    operation, title, tmp_path, monkeypatch, capsys
):
    profiles(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("GPUSTACK_URL", "https://override.invalid")
    command = (
        ["config", "use", "production"]
        if operation == "use"
        else [
            "configure",
            "--profile",
            "production",
            "--url",
            "https://prod.invalid",
            "--api-key",
            "synthetic-key",
        ]
    )
    assert main([*command, "--pretty", "--no-input"]) == 0
    output = capsys.readouterr()
    assert title in output.out
    assert "Effective values" not in output.out
    assert "https://prod.invalid" in output.out
    assert "synthetic-key" not in output.out + output.err


def test_config_use_missing_profile_leaves_file_unchanged(tmp_path):
    path = profiles(tmp_path)
    before = path.read_bytes()
    with pytest.raises(ConfigError):
        use_config_profile("missing", path=path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "directory", "fifo"])
def test_config_use_rejects_unsafe_destination_before_reading(tmp_path, kind):
    original = profiles(tmp_path)
    destination = tmp_path / "unsafe"
    if kind == "symlink":
        destination.symlink_to(original)
    elif kind == "hardlink":
        os.link(original, destination)
    elif kind == "directory":
        destination.mkdir()
    else:
        os.mkfifo(destination, 0o600)
    with pytest.raises(ConfigError):
        use_config_profile("production", path=destination)


@pytest.mark.parametrize(
    "value", ['{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}', b"\xff"]
)
def test_json_options_reject_ambiguous_input_without_echoing_values(value):
    with pytest.raises(ValidationError) as error:
        parse_json_argument(value, option="--fixture-json")
    assert error.value.details == {"option": "--fixture-json"}


def test_model_patch_file_uses_bounded_regular_file_io(tmp_path):
    from gpustack_ctl.models.model_update_cli import build_model_update_request

    fifo = tmp_path / "patch-fifo"
    os.mkfifo(fifo, 0o600)
    args = build_parser().parse_args(
        ["models", "update", "--id", "1", "--patch-file", str(fifo), "--yes"]
    )
    with pytest.raises(ValidationError):
        build_model_update_request(args)
