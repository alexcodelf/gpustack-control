"""Regression tests for the `workers update` review fixes (follow-up, pretty, prompts)."""

from __future__ import annotations

import json
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.commands.completion import _FISH
from gpustack_ctl.core.config import Settings
from gpustack_ctl.output import print_pretty
from gpustack_ctl.output.follow_up import attach_follow_up
from tests.unit.control_http_support import invoke


def test_workers_update_follow_up_effect_is_write():
    payload = attach_follow_up(
        {
            "ok": True,
            "data": {
                "suggested_commands": [
                    "gpustackctl workers update 11 --maintenance enabled --yes"
                ]
            },
        },
        prefix=("gpustackctl",),
    )
    actions = payload["meta"]["follow_up"]["actions"]
    assert [action["effect"] for action in actions] == ["write"]


def test_workers_update_pretty_output_shows_state_and_maintenance():
    stream = StringIO()
    print_pretty(
        {
            "ok": True,
            "summary": "Updated worker 11.",
            "meta": {"command": "gpustackctl workers update"},
            "data": {
                "operation": "workers update",
                "observation": {"status": "verified"},
                "resource": {
                    "id": 11,
                    "name": "worker-1",
                    "state": "maintenance",
                    "maintenance": {"enabled": True, "message": "patching"},
                },
            },
        },
        stream=stream,
    )
    text = stream.getvalue()
    assert "Resource:" in text
    assert "- name: worker-1" in text
    assert "- state: maintenance" in text
    assert "- maintenance.enabled: true" in text.lower()
    assert "- maintenance.message: patching" in text


def test_resource_update_pretty_output_skips_absent_worker_fields():
    stream = StringIO()
    print_pretty(
        {
            "ok": True,
            "summary": "Updated route 3.",
            "meta": {"command": "gpustackctl routes update"},
            "data": {
                "operation": "routes update",
                "observation": {"status": "verified"},
                "resource": {"id": 3, "name": "demo"},
            },
        },
        stream=stream,
    )
    text = stream.getvalue()
    assert "- name: demo" in text
    assert "state" not in text
    assert "maintenance" not in text


@pytest.mark.parametrize(
    ("flags", "flag_in_message", "field"),
    [
        ([], "--maintenance", None),
        (
            ["--maintenance-message", "   "],
            "--maintenance-message",
            "maintenance_message",
        ),
    ],
)
def test_worker_update_validation_names_cli_flags_and_sends_nothing(
    flags, flag_in_message, field
):
    calls = []
    code, result = invoke(
        ["workers", "update", "--id", "7", *flags, "--yes"],
        lambda request: calls.append(request),
    )
    assert code == 2
    error = result["errors"][0]
    assert error["code"] == "validation_error"
    assert flag_in_message in error["message"]
    assert error["details"]["request_outcome"] == "not_sent"
    if field is not None:
        assert error["details"]["field"] == field
    assert result["meta"]["follow_up"]["request_outcome"] == "not_sent"
    assert calls == []


@pytest.mark.parametrize(
    ("message", "summary"),
    [("drain-for-private-reason", "<set>"), ("", "<clear>")],
)
def test_tty_confirmation_summarizes_maintenance_message_without_raw_text(
    monkeypatch, message, summary
):
    calls = []
    stdout, stderr = StringIO(), StringIO()
    monkeypatch.setattr("gpustack_ctl.cli._stream_is_tty", lambda _stream: True)
    with httpx.Client(
        base_url="http://test-server",
        transport=httpx.MockTransport(lambda request: calls.append(request)),
    ) as http:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: http)
        )
        with (
            patch(
                "gpustack_ctl.core.context.load_settings",
                return_value=Settings("http://test-server", "test-key"),
            ),
            patch("gpustack_ctl.core.context.build_client", return_value=client),
            patch("sys.stdin", StringIO("n\n")),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(
                [
                    "workers",
                    "update",
                    "11",
                    "--maintenance-message",
                    message,
                    "--output",
                    "json",
                ]
            )
    assert code == 6
    assert calls == []
    prompt = stderr.getvalue()
    assert "Confirmed target: gpustackctl workers update" in prompt
    assert f"maintenance_message={summary}" in prompt
    payload = json.loads(stdout.getvalue())
    details = payload["errors"][0]["details"]
    assert details["cancelled"] is True
    assert details["target"]["maintenance_message"] == summary
    if message:
        assert message not in prompt
        assert message not in stdout.getvalue()


def test_fish_completion_omits_pruned_file_flags():
    for pruned in ("--payload-file", "--sheets-file", "|payload|", "|sheets)"):
        assert pruned not in _FISH
    assert "--change-file --result-file --output-file --save-to" in _FISH
