"""Regression coverage for the CLI review's input and output boundaries."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from argparse import Namespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.commands.access import _api_key_value
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.credential_input import MAX_CREDENTIAL_BYTES, read_credential
from gpustack_ctl.core.errors import ArgumentError, ConfigError
from gpustack_ctl.inference.inference_smoke import load_inference_key
from gpustack_ctl.output.event_stream import EventStream
from tests.unit.test_capabilities import CapabilityClient

pytestmark = pytest.mark.slow


class NumericClusterClient(CapabilityClient):
    def _handler(self, openapi):
        fallback = super()._handler(openapi)

        def handler(request):
            if request.url.path == "/v2/clusters":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {"id": 1, "name": "prod"},
                            {"id": 2, "name": "1"},
                            {"id": 3, "name": "01"},
                        ],
                        "pagination": {"totalPage": 1, "total": 3},
                    },
                    request=request,
                )
            return fallback(request)

        return handler


@pytest.mark.parametrize(
    "option,value,expected",
    [("--cluster-id", "1", 1), ("--cluster-name", "1", 2), ("--cluster-name", "01", 3)],
)
def test_numeric_cluster_name_preserves_selector_kind(option, value, expected, capsys):
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("http://fixture.invalid", "fixture"),
        ),
        patch(
            "gpustack_ctl.core.context.build_client",
            return_value=NumericClusterClient(),
        ),
    ):
        assert main(["capabilities", option, value]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [item["id"] for item in payload["data"]["cluster"]["items"]] == [expected]


def credential_reader(kind, *, path=None, stdin=False, value=None):
    if kind == "configure":
        return read_credential(path=path, use_stdin=stdin, value=value)
    if kind == "inference":
        return load_inference_key(
            key_file=path,
            use_stdin=stdin,
            env={"GPUSTACK_INFERENCE_API_KEY": value} if value is not None else {},
        )[0]
    return _api_key_value(
        Namespace(api_key_file=path, api_key_value_stdin=stdin, api_key_value=value)
    )


@pytest.mark.parametrize("reader", ["configure", "inference", "access"])
@pytest.mark.parametrize(
    "kind",
    [
        "public",
        "symlink",
        "hardlink",
        "directory",
        "oversized",
        "multiline",
        "invalid_utf8",
        "empty",
        "control",
    ],
)
def test_all_credential_readers_reject_unsafe_input(reader, kind, tmp_path):
    path = tmp_path / "key"
    content = {
        "oversized": b"x" * (MAX_CREDENTIAL_BYTES + 1),
        "multiline": b"first\nsecond",
        "invalid_utf8": b"\xff",
        "empty": b"",
        "control": b"first\x00second",
    }.get(kind, b"synthetic-test-token")
    path.write_bytes(content)
    path.chmod(0o600)
    if kind == "public":
        path.chmod(0o644)
    elif kind == "symlink":
        link = tmp_path / "link"
        link.symlink_to(path)
        path = link
    elif kind == "hardlink":
        os.link(path, tmp_path / "link")
    elif kind == "directory":
        path = tmp_path
    with pytest.raises(ArgumentError) as caught:
        credential_reader(reader, path=str(path))
    assert caught.value.details["reason"] == "credential_input_invalid"
    assert "synthetic-test-token" not in str(caught.value)


@pytest.mark.parametrize("reader", ["configure", "inference", "access"])
@pytest.mark.parametrize("value", ["", "x" * 8193, "first\nsecond", "a\x00b"])
def test_all_credential_stdin_is_bounded_and_validated(reader, value, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(value))
    with pytest.raises(ArgumentError):
        credential_reader(reader, stdin=True)


@pytest.mark.parametrize("reader", ["configure", "inference", "access"])
def test_credential_stdin_rejects_tty_without_reading(reader, monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

        def read(self, *args):
            pytest.fail("terminal credentials must never be read as pipe input")

    monkeypatch.setattr(sys, "stdin", Terminal())
    with pytest.raises(ArgumentError):
        credential_reader(reader, stdin=True)


@pytest.mark.parametrize("reader", ["configure", "inference", "access"])
def test_credential_stdin_decodes_utf8_as_input_error(reader, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"\xff")))
    with pytest.raises(ArgumentError):
        credential_reader(reader, stdin=True)


@pytest.mark.parametrize("reader", ["configure", "inference", "access"])
def test_private_single_token_remains_usable(reader, tmp_path):
    path = tmp_path / "key"
    path.write_text("synthetic-test-token\n")
    path.chmod(0o600)
    assert credential_reader(reader, path=str(path)) == "synthetic-test-token"


@pytest.mark.parametrize("pretty", [False, True])
def test_error_stream_is_selected_by_output_contract(pretty, capsys):
    with patch(
        "gpustack_ctl.core.context.load_settings",
        side_effect=ConfigError("Fixture error."),
    ):
        code = main(
            ["models", "status", "--id", "10", *(["--pretty"] if pretty else [])]
        )
    captured = capsys.readouterr()
    assert code == 3
    if pretty:
        assert captured.out == ""
        assert "error: Fixture error." in captured.err
    else:
        assert json.loads(captured.out)["ok"] is False
        assert captured.err == ""


@pytest.mark.parametrize("jsonl", [False, True])
def test_follow_error_preserves_machine_events_but_separates_human_diagnostics(
    jsonl, capsys
):
    output = io.StringIO()
    stream = EventStream(output, jsonl=jsonl)
    stream.error(ConfigError("Fixture error."))
    captured = capsys.readouterr()
    if jsonl:
        assert [
            json.loads(line)["type"] for line in output.getvalue().splitlines()
        ] == ["error", "end"]
        assert captured.err == ""
    else:
        assert output.getvalue() == ""
        assert "Fixture error." in captured.err


@pytest.mark.parametrize(
    "command",
    [
        ["configure", "--url", "http://fixture.invalid"],
        ["models", "smoke", "--route", "demo"],
        ["access", "show", "--route", "demo"],
    ],
)
def test_fifo_key_fails_promptly_in_real_process(command, tmp_path):
    from pathlib import Path

    fifo = tmp_path / "key-pipe"
    os.mkfifo(fifo, 0o600)
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path),
        "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "GPUSTACK_URL": "http://127.0.0.1:1",
        "GPUSTACK_API_KEY": "synthetic-management-key",
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "gpustack_ctl",
            *command,
            "--api-key-file",
            str(fifo),
            "--no-input",
        ],
        env=env,
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["errors"][0]["code"] == "argument_error"
    assert "synthetic-management-key" not in completed.stdout + completed.stderr
