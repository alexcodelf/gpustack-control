"""Full command paths, explicit actions and fail-closed migration boundaries."""

from __future__ import annotations

import argparse
import json
from unittest.mock import patch

import pytest

from gpustack_ctl.cli import _build_command_name, build_parser, main
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import ArgumentError
from gpustack_ctl.output import render_success


def nodes(parser):
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from nodes(child)


def test_every_path_is_derived_from_its_registration_and_confirmation_is_explicit():
    count = 0
    for parser in nodes(build_parser()):
        assert parser.get_default("command_path") == tuple(parser.prog.split()[1:])
        has_yes = "--yes" in parser._option_string_actions
        has_confirm = "--confirm" in parser._option_string_actions
        assert (
            parser.get_default("confirmation") == "yes" or has_confirm
        ) is has_yes, parser.prog
        assert has_yes is has_confirm, parser.prog
        count += has_yes
    assert count == 23


@pytest.mark.parametrize(
    "path,flags",
    [
        (
            ["models", "rollout", "plan"],
            [
                "--plan-file",
                "p.json",
                "--apply-result-file",
                "r.json",
                "--save-to",
                "j.json",
            ],
        ),
        (["models", "rollout", "apply"], ["--rollout-file", "j.json", "--confirm"]),
        (["models", "rollout", "status"], ["--rollout-file", "j.json"]),
        (["models", "runtime", "observe"], ["--snapshot-file", "s.json"]),
        (
            ["models", "runtime", "verify"],
            ["--plan-file", "p.json", "--apply-result-file", "r.json"],
        ),
        (["models", "snapshot", "create"], ["--route", "demo", "--save-to", "s.json"]),
        (["models", "snapshot", "show"], ["--snapshot-file", "s.json"]),
        (["routes", "policy", "get"], ["--id", "1"]),
        (["routes", "policy", "set"], ["--id", "1", "--policy", "authed", "--yes"]),
        (["models", "file-get"], ["--id", "1"]),
        (["instances", "get"], ["--id", "1"]),
        (["clusters", "topology"], ["--id", "1"]),
        (["deploy", "evaluate"], ["--body-file", "e.json"]),
    ],
)
def test_nested_paths_keep_global_options_at_every_level(path, flags):
    root = build_parser()
    for position in range(len(path) + 1):
        args = root.parse_args(
            [
                *path[:position],
                "--profile",
                "review",
                "--no-input",
                "--output",
                "json",
                *path[position:],
                *flags,
            ]
        )
        assert args.profile == "review"
        assert args.no_input and args.output == "json"
        assert args.command_path == tuple(path)
        assert _build_command_name(args) == "gpustackctl " + " ".join(path)


@pytest.mark.parametrize(
    "flags",
    [
        ["--confirm"],
        ["--yes"],
        ["--allow-downtime"],
        ["--api-key-stdin"],
        ["--api-key-file", "k"],
        ["--observation-only"],
    ],
)
def test_rollout_status_has_no_execution_or_credential_flags(flags, capsys):
    with patch("gpustack_ctl.cli.create_context") as create:
        assert (
            main(
                [
                    "models",
                    "rollout",
                    "status",
                    "--rollout-file",
                    "j.json",
                    "--no-input",
                    *flags,
                ]
            )
            == 2
        )
        create.assert_not_called()
    assert json.loads(capsys.readouterr().out)["errors"][0]["code"] == "argument_error"


@pytest.mark.parametrize(
    "argv",
    [
        ["models", "rollout-plan"],
        ["models", "rollout", "--rollout-file", "j.json", "--status"],
        ["models", "rollout", "--rollout-file", "j.json", "--confirm"],
        ["models", "runtime-observe"],
        ["models", "runtime-verify"],
        ["models", "snapshot", "--route", "demo", "--save-to", "s.json"],
        ["models", "snapshot", "--snapshot-file", "s.json"],
        ["routes", "policy-get", "--id", "1"],
        ["routes", "policy-set", "--id", "1", "--policy", "public", "--yes"],
        ["model-evaluations", "evaluate", "--body-file", "e.json"],
    ],
)
def test_unshipped_old_spellings_are_rejected_without_effect(argv, capsys):
    with patch("gpustack_ctl.cli.create_context") as create:
        assert main([*argv, "--no-input"]) == 2
        create.assert_not_called()
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_snapshot_show_cannot_be_used_to_create_or_modify_a_file():
    with pytest.raises(ArgumentError):
        build_parser().parse_args(
            [
                "models",
                "snapshot",
                "show",
                "--snapshot-file",
                "s.json",
                "--save-to",
                "other.json",
            ]
        )


def test_nested_command_metadata_survives_dispatch(capsys):
    with (
        patch(
            "gpustack_ctl.commands.rollouts.handle_status",
            return_value=render_success(data={"read_only": True}),
        ),
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("https://fixture.invalid", "fixture"),
        ),
        patch(
            "gpustack_ctl.core.context.build_client",
            side_effect=AssertionError("no network needed"),
        ),
    ):
        assert main(["models", "rollout", "status", "--rollout-file", "j.json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["meta"]["command"] == "gpustackctl models rollout status"
    assert result["data"] == {"read_only": True}


def test_new_policy_errors_keep_scoped_read_only_recovery_command(capsys):
    from gpustack_ctl.core.context import scoped_follow_up_errors
    from gpustack_ctl.core.errors import APIError

    error = APIError(
        "Unknown write",
        details={
            "recovery_command": "gpustackctl routes policy get --id 1 --output json"
        },
    )
    with pytest.raises(APIError) as caught:
        with scoped_follow_up_errors(("gpustackctl", "--profile", "review")):
            raise error
    command = caught.value.details["recovery_command"]
    import shlex

    args = build_parser().parse_args(shlex.split(command)[1:])
    assert args.command_path == ("routes", "policy", "get")
    assert args.profile == "review"
    assert not hasattr(args, "yes")


def test_stage4_cli_wiring_confirmation_targets_follow_conflicts_and_hints(capsys):
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("https://fixture.invalid", "fixture"),
        ),
        patch(
            "gpustack_ctl.core.context.build_client",
            side_effect=AssertionError("no network needed"),
        ),
    ):
        for flag_pair in (["--offset", "0"], ["--limit", "10"]):
            assert (
                main(
                    [
                        "models",
                        "logs",
                        "demo",
                        "--follow",
                        *flag_pair,
                        "--output",
                        "jsonl",
                    ]
                )
                == 2
            )
            events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
            assert events[0]["type"] == "error"
            assert (
                events[0]["data"]["details"]["reason"]
                == "conflicting_log_range_options"
            )

        assert (
            main(
                [
                    "workers",
                    "update",
                    "--id",
                    "7",
                    "--maintenance",
                    "enabled",
                    "--no-input",
                    "--output",
                    "json",
                ]
            )
            == 6
        )
        maint_err = json.loads(capsys.readouterr().out)["errors"][0]
        assert maint_err["details"]["target"]["maintenance"] == "enabled"

        assert (
            main(
                [
                    "models",
                    "file-reset",
                    "--id",
                    "7",
                    "--no-input",
                    "--output",
                    "json",
                ]
            )
            == 6
        )
        reset_err = json.loads(capsys.readouterr().out)["errors"][0]
        assert reset_err["details"]["target"]["id"] == 7

    assert main(["model-instances", "--no-input", "--output", "json"]) == 2
    hint_err = json.loads(capsys.readouterr().out)
    assert "instances" in hint_err["summary"]


def test_stage5_cli_wiring_confirmation_targets_and_hints(capsys):
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("https://fixture.invalid", "fixture"),
        ),
        patch(
            "gpustack_ctl.core.context.build_client",
            side_effect=AssertionError("no network needed"),
        ),
    ):
        assert (
            main(
                [
                    "routes",
                    "delete",
                    "--id",
                    "1",
                    "--no-input",
                    "--output",
                    "json",
                ]
            )
            == 6
        )
        del_err = json.loads(capsys.readouterr().out)["errors"][0]
        assert del_err["details"]["target"]["route_id"] == 1

    for noun, expected in (
        ("model-routes", "routes"),
        ("model-route-targets", "route-targets"),
        ("providers", "model-providers"),
    ):
        assert main([noun, "--no-input", "--output", "json"]) == 2
        hint_err = json.loads(capsys.readouterr().out)
        assert expected in hint_err["summary"]


@pytest.mark.parametrize("bad_org_id", ["0", "000", "-1", "abc"])
def test_non_positive_organization_id_is_rejected_at_parse_time(bad_org_id, capsys):
    with patch("gpustack_ctl.cli.create_context") as create:
        assert (
            main(
                [
                    "status",
                    "--organization-id",
                    bad_org_id,
                    "--no-input",
                    "--output",
                    "json",
                ]
            )
            == 2
        )
        create.assert_not_called()
    payload = json.loads(capsys.readouterr().out)
    assert payload["errors"][0]["code"] == "argument_error"


def test_parent_global_options_delegate_to_subcommands_while_leaf_errors_stay_scoped(
    capsys,
):
    parser = build_parser()
    args = parser.parse_args(["--output", "json", "models", "list"])
    assert args.command_path == ("models", "list")
    assert args.output == "json"

    with pytest.raises(SystemExit) as helped:
        parser.parse_args(["deploy", "--profile", "p", "plan", "--help"])
    assert helped.value.code == 0
    assert "usage: gpustackctl deploy plan [OPTIONS]" in capsys.readouterr().out

    assert main(["models", "list", "--bogus", "--output", "json"]) == 2
    leaf_err = json.loads(capsys.readouterr().out)["errors"][0]
    assert leaf_err["details"]["help_command"] == "gpustackctl models list --help"
    assert "unrecognized argument: --bogus" in leaf_err["message"]
