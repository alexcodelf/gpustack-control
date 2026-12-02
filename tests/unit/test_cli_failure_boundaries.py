"""Regressions for URL secrecy, bounded inputs, terminal text and JSONL startup errors."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import MAX_CONFIG_BYTES, load_config
from gpustack_ctl.core.errors import ConfigError, ValidationError
from gpustack_ctl.core.file_input import read_stdin_bytes
from gpustack_ctl.core.urls import public_config_url
from gpustack_ctl.output import print_json, print_pretty, render_error, render_success

pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True)
def isolated_cli(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("GPUSTACK_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("GPUSTACK_URL", "https://fixture.invalid")
    monkeypatch.setenv("GPUSTACK_API_KEY", "synthetic-management-key")
    client = Mock(
        side_effect=AssertionError("these failures must not create a remote client")
    )
    monkeypatch.setattr("gpustack_ctl.core.context.build_client", client)
    return client


URLS = [
    "https://user:url-secret@fixture.invalid/gpu/v2/?token=query-secret#fragment-secret",
    "https://fixture.invalid/gpu?token=query-secret",
    "https://fixture.invalid/gpu#fragment-secret",
    "https://user:url-secret@[invalid-host",
    "https://fixture.invalid:bad-port-url-secret/gpu",
    "ftp://user:url-secret@fixture.invalid/gpu",
]


def test_config_size_limit_cannot_replace_a_readable_profile(tmp_path):
    from gpustack_ctl.core.config import Settings, save_config_profile

    path = tmp_path / "config.toml"
    save_config_profile(
        profile="old",
        settings=Settings("https://fixture.invalid", "synthetic-key"),
        path=path,
    )
    before = path.read_bytes()
    with pytest.raises(ConfigError) as caught:
        save_config_profile(
            profile="large",
            settings=Settings(
                "https://fixture.invalid/" + "x" * MAX_CONFIG_BYTES, "synthetic-key"
            ),
            path=path,
        )
    assert caught.value.details["reason"] == "config_size_limit"
    assert path.read_bytes() == before
    assert set(load_config(path=path).profiles) == {"old"}


def assert_no_secrets(text):
    for secret in (
        "url-secret",
        "query-secret",
        "fragment-secret",
        "synthetic-management-key",
    ):
        assert secret not in text


@pytest.mark.parametrize("url", URLS)
@pytest.mark.parametrize("pretty", [False, True])
def test_configure_rejects_unsupported_url_without_saving_or_echoing(
    url, pretty, tmp_path, capsys
):
    code = main(
        [
            "configure",
            "--url",
            url,
            "--api-key",
            "synthetic-management-key",
            "--no-input",
            "--debug",
            *(["--pretty"] if pretty else []),
        ]
    )
    output = capsys.readouterr()
    assert code == 3
    assert_no_secrets(output.out + output.err)
    assert not (tmp_path / "gpustackctl/config.toml").exists()
    if pretty:
        assert not output.out and "GPUSTACK_URL" in output.err
    else:
        assert (
            json.loads(output.out)["errors"][0]["details"]["reason"]
            == "server_url_invalid"
        )


@pytest.mark.parametrize("url", URLS)
@pytest.mark.parametrize(
    "command", [["config", "get"], ["config", "list"], ["config", "use", "old"]]
)
@pytest.mark.parametrize("pretty", [False, True])
def test_existing_profiles_and_environment_urls_are_safe_to_inspect(
    url, command, pretty, tmp_path, monkeypatch, capsys
):
    path = tmp_path / "gpustackctl/config.toml"
    path.parent.mkdir()
    path.write_text(
        "[profiles.old]\nurl = "
        + json.dumps(url)
        + '\napi_key = "synthetic-management-key"\n'
    )
    path.chmod(0o600)
    monkeypatch.setenv("GPUSTACK_URL", url)
    assert (
        main([*command, "--no-input", "--debug", *(["--pretty"] if pretty else [])])
        == 0
    )
    captured = capsys.readouterr()
    assert_no_secrets(captured.out + captured.err)
    # Inspection/switching may sanitize display but never silently rewrite the connection.
    assert load_config(path=path).profiles["old"].url == url
    if not pretty:
        assert public_config_url(url) in captured.out


@pytest.mark.parametrize("url", URLS)
def test_bad_runtime_url_fails_without_connecting_or_echoing(
    url, monkeypatch, capsys, isolated_cli
):
    monkeypatch.setenv("GPUSTACK_URL", url)
    assert main(["models", "list", "--debug"]) == 3
    output = capsys.readouterr()
    assert_no_secrets(output.out + output.err)
    isolated_cli.assert_not_called()


@pytest.mark.parametrize(
    "url",
    [
        "https://fixture.invalid/gpu/v2/",
        "http://127.0.0.1:8080/root",
        "https://[::1]:8443/gpu",
    ],
)
def test_safe_config_url_preserves_path_port_and_trailing_slash(url):
    assert public_config_url(url) == url


@pytest.mark.parametrize(
    "kind", ["encoding", "oversized", "toml", "symlink", "fifo", "directory"]
)
def test_config_bad_file_is_a_config_error_without_input_content(kind, tmp_path):
    path = tmp_path / "config.toml"
    if kind == "encoding":
        path.write_bytes(b"\xff")
    elif kind == "oversized":
        path.write_bytes(b" " * (MAX_CONFIG_BYTES + 1))
    elif kind == "toml":
        path.write_text('api_key = "synthetic-management-key" = invalid')
    elif kind == "symlink":
        path.symlink_to(tmp_path / "missing")
    elif kind == "fifo":
        os.mkfifo(path, 0o600)
    else:
        path.mkdir()
    with pytest.raises(ConfigError) as caught:
        load_config(path=path)
    assert caught.value.details["reason"] == "config_input_invalid"
    assert_no_secrets(str(caught.value) + json.dumps(caught.value.details))


@pytest.mark.parametrize("kind", ["encoding", "oversized", "fifo"])
def test_benchmark_prompt_input_is_bounded(kind, tmp_path):
    from gpustack_ctl.inference.benchmark import MAX_PROMPTS_BYTES, load_prompts_file

    path = tmp_path / "prompts"
    if kind == "fifo":
        os.mkfifo(path, 0o600)
    else:
        path.write_bytes(
            b"\xff" if kind == "encoding" else b"a" * (MAX_PROMPTS_BYTES + 1)
        )
    with pytest.raises(ValidationError) as caught:
        load_prompts_file(str(path))
    assert caught.value.details["reason"] == "prompts_input_invalid"


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("file_option", ["--plan-file", "-f"])
def test_plan_stdin_failure_is_structured_before_configuration(
    terminal, file_option, monkeypatch, capsys, isolated_cli
):
    stream = io.StringIO("{}") if terminal else io.TextIOWrapper(io.BytesIO(b"\xff"))
    stream.isatty = lambda: terminal
    monkeypatch.setattr(sys, "stdin", stream)
    assert (
        main(["deploy", "apply", file_option, "-", "--confirm", "--output", "json"])
        == 2
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["errors"][0]["code"] == "argument_error"
    assert payload["errors"][0]["details"]["reason"] == "plan_input_invalid"
    isolated_cli.assert_not_called()


def test_stdin_limit_counts_bytes_not_unicode_characters(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("中" * 4))
    with pytest.raises(ValueError):
        read_stdin_bytes(max_bytes=10)


@pytest.mark.parametrize("case", ["config", "prompts"])
def test_special_files_fail_promptly_in_actual_process(case, tmp_path):
    if case == "config":
        path = tmp_path / "gpustackctl/config.toml"
        path.parent.mkdir()
        args = ["config", "list"]
    else:
        path = tmp_path / "prompts"
        args = [
            "models",
            "benchmark",
            "--route",
            "demo",
            "--prompts-file",
            str(path),
            "--timeout",
            "1",
            "--max-duration",
            "1",
        ]
    os.mkfifo(path, 0o600)
    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        [sys.executable, "-B", "-m", "gpustack_ctl", *args, "--no-input"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == (3 if case == "config" else 2), (
        result.stdout + result.stderr
    )
    assert json.loads(result.stdout)["ok"] is False


@pytest.mark.parametrize(
    "argv",
    [
        ["models", "logs", "--id", "bad", "--follow"],
        ["models", "logs", "--id", "10", "--follow", "--unknown"],
        ["models", "logs", "--follow"],
        ["models", "logs", "--id", "10", "--follow", "--previous"],
        ["models", "logs", "--id", "10", "--follow", "--pretty"],
        ["models", "logs", "--id", "10"],
        ["models", "list"],
        ["unknown-command"],
        [],
    ],
)
@pytest.mark.parametrize("placement", ["root", "end"])
def test_jsonl_failures_always_use_error_and_end_events(
    argv, placement, capsys, isolated_cli
):
    flags = ["--output=jsonl"]
    args = [*flags, *argv] if placement == "root" else [*argv, *flags]
    assert main(args) == 2
    output = capsys.readouterr()
    events = [json.loads(line) for line in output.out.splitlines()]
    assert [event["type"] for event in events] == ["error", "end"]
    assert [event["sequence"] for event in events] == [1, 2]
    assert all(event["schema_version"] == 1 for event in events)
    assert events[0]["data"]["code"] == "argument_error"
    assert events[1]["data"]["exit_code"] == 2
    assert output.err == ""
    isolated_cli.assert_not_called()


def test_jsonl_configuration_failure_does_not_fall_back_to_json(monkeypatch, capsys):
    monkeypatch.delenv("GPUSTACK_API_KEY")
    assert main(["models", "logs", "--id", "10", "--follow", "--output", "jsonl"]) == 3
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event["type"] for event in events] == ["error", "end"]
    assert events[0]["data"]["code"] == "config_error"


@pytest.mark.parametrize("kind", ["resource", "error", "log"])
def test_pretty_filters_control_sequences_but_json_preserves_original_text(kind):
    text = "before\x1b[2J\x1b]8;;https://fixture.invalid\x07link\x1b]8;;\x07after\x00"
    if kind == "resource":
        payload = render_success(
            data={"resource": {"id": 1, "description": text}},
            meta={"command": "gpustackctl routes get"},
        )
    elif kind == "error":
        payload = render_error(ValidationError(text, details={"message": text}))
    else:
        payload = render_success(
            data={"logs": {"text": text}}, meta={"command": "gpustackctl models logs"}
        )
    original = json.dumps(payload)
    pretty, machine = io.StringIO(), io.StringIO()
    print_pretty(payload, stream=pretty)
    print_json(payload, stream=machine)
    assert "\x1b" not in pretty.getvalue() and "\x00" not in pretty.getvalue()
    assert "beforelinkafter" in pretty.getvalue()
    assert json.loads(machine.getvalue()) == payload
    assert json.dumps(payload) == original
