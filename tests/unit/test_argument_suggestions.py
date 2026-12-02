"""Tests for did-you-mean hints on parser errors.

The behaviour mirrors `git` and `kubectl`: name a short list of close
candidates, and stay silent rather than guess when nothing is close.
"""

import argparse
import json

import pytest

from gpustack_ctl.cli import _suggest_for_error, build_parser, main


def _leaf(*path: str) -> argparse.ArgumentParser:
    parser = build_parser()
    for name in path:
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                parser = action.choices[name]
                break
    return parser


def test_misspelled_subcommand_names_the_intended_one():
    found = _suggest_for_error(
        "argument subcommand: invalid choice: 'statu' (choose from list, status)",
        _leaf("models"),
    )
    assert found is not None
    matches, replace = found
    assert "status" in matches
    assert replace is True


def test_misspelled_option_names_the_intended_one():
    found = _suggest_for_error(
        "unrecognized argument: --jqq", _leaf("models", "status")
    )
    assert found == (["--jq"], False)


def test_unrelated_option_is_not_guessed():
    assert (
        _suggest_for_error(
            "unrecognized argument: --zzzzzzzz", _leaf("models", "status")
        )
        is None
    )


def test_misspelled_positional_value_is_not_guessed():
    assert _suggest_for_error("unrecognized argument: demo", _leaf("models")) is None


def test_unrelated_message_yields_no_hint():
    assert _suggest_for_error("something else broke", _leaf("models")) is None


@pytest.mark.parametrize(
    ("argv", "expected_help", "expected_fragments"),
    [
        (
            ["deploy", "--modl", "qwen"],
            "gpustackctl deploy --help",
            ["unrecognized argument: --modl", "did you mean --model?"],
        ),
        (
            ["deploy", "--model", "qwen", "--bogus"],
            "gpustackctl deploy --help",
            ["unrecognized argument: --bogus"],
        ),
        (
            ["models", "--bogus"],
            "gpustackctl models --help",
            ["unrecognized argument: --bogus"],
        ),
        (
            ["models", "--out=json", "list"],
            "gpustackctl models --help",
            ["unrecognized argument: --out", "did you mean --output"],
        ),
    ],
)
def test_parent_and_hybrid_unknown_options_report_against_target_parser(
    argv, expected_help, expected_fragments, capsys
):
    assert main([*argv, "--output", "json"]) == 2
    payload = json.loads(capsys.readouterr().out)
    error = payload["errors"][0]
    assert error["code"] == "argument_error"
    assert error["details"]["help_command"] == expected_help
    for fragment in expected_fragments:
        assert fragment in error["message"]
