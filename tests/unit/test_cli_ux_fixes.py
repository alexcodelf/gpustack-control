"""Regression tests for Wave 2 CLI entrypoint, flags, config, and completion UX fixes."""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock, patch

import pytest

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.core.config import Settings, load_config, save_config_profile
from gpustack_ctl.core.errors import ExitCode


def _make_tty_stream() -> io.StringIO:
    stream = io.StringIO()
    stream.isatty = lambda: True  # type: ignore[method-assign]
    return stream


def test_jq_works_on_tty_without_explicit_output_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("GPUSTACK_PROFILE", raising=False)
    save_config_profile(
        profile="dev",
        settings=Settings("https://dev.example", "dev-secret", "1"),
        path=tmp_path / "gpustackctl" / "config.toml",
    )
    monkeypatch.setattr("gpustack_ctl.cli._stream_is_tty", lambda _stream: True)

    code = main(["config", "get", "--jq", ".data.profile"])
    assert code == 0
    captured = capsys.readouterr()
    assert captured.out == "dev\n"
    assert captured.err == ""


@pytest.mark.parametrize(
    "extra_flags",
    [["--output", "pretty"], ["-o", "pretty"], ["--output", "jsonl"]],
)
def test_jq_still_rejects_explicit_non_json_output_modes(
    extra_flags, monkeypatch, capsys
):
    monkeypatch.setattr("gpustack_ctl.cli._stream_is_tty", lambda _stream: True)
    code = main(["config", "get", *extra_flags, "--jq", ".data.profile"])
    assert code == int(ExitCode.ARGUMENT_ERROR)
    captured = capsys.readouterr()
    if "jsonl" in extra_flags:
        events = [json.loads(line) for line in captured.out.splitlines()]
        assert [event["type"] for event in events] == ["error", "end"]
        assert captured.err == ""
    else:
        assert captured.out == ""
        assert "gpustackctl: error:" in captured.err
        assert "--jq" in captured.err


def test_emit_argument_error_uses_stderr_on_tty_and_json_when_explicit_or_piped(
    monkeypatch, capsys
):
    # TTY without --output json -> concise human error on stderr.
    monkeypatch.setattr("gpustack_ctl.cli._stream_is_tty", lambda _stream: True)
    code = main(["models", "logs", "demo", "--follow", "--jq", ".data"])
    assert code == int(ExitCode.ARGUMENT_ERROR)
    tty_out = capsys.readouterr()
    assert tty_out.out == ""
    assert "gpustackctl: error:" in tty_out.err
    assert "--jq cannot be combined with a log event stream." in tty_out.err

    # TTY WITH explicit --output json -> structured JSON on stdout.
    code = main(
        ["models", "logs", "demo", "--follow", "--jq", ".data", "--output", "json"]
    )
    assert code == int(ExitCode.ARGUMENT_ERROR)
    json_out = capsys.readouterr()
    assert json_out.err == ""
    payload = json.loads(json_out.out)
    assert payload["ok"] is False
    assert payload["errors"][0]["code"] == "argument_error"

    # Non-TTY pipe -> structured JSON on stdout.
    monkeypatch.setattr("gpustack_ctl.cli._stream_is_tty", lambda _stream: False)
    code = main(["models", "logs", "demo", "--follow", "--jq", ".data"])
    assert code == int(ExitCode.ARGUMENT_ERROR)
    pipe_out = capsys.readouterr()
    assert pipe_out.err == ""
    assert json.loads(pipe_out.out)["errors"][0]["code"] == "argument_error"

    # Piped stdout from an interactive shell (stdout non-TTY, stderr TTY) ->
    # structured JSON on stdout, matching _ParserArgumentError and auto-output.
    import sys

    monkeypatch.setattr(
        "gpustack_ctl.cli._stream_is_tty", lambda stream: stream is sys.stderr
    )
    code = main(["--jq", ".data.state", "models", "logs", "demo", "--follow"])
    assert code == int(ExitCode.ARGUMENT_ERROR)
    piped_stdout = capsys.readouterr()
    assert piped_stdout.err == ""
    piped_payload = json.loads(piped_stdout.out)
    assert piped_payload["ok"] is False
    assert piped_payload["errors"][0]["code"] == "argument_error"

    # Interactive stdout with redirected stderr -> concise human error on stderr.
    monkeypatch.setattr(
        "gpustack_ctl.cli._stream_is_tty", lambda stream: stream is sys.stdout
    )
    code = main(["--jq", ".data.state", "models", "logs", "demo", "--follow"])
    assert code == int(ExitCode.ARGUMENT_ERROR)
    tty_stdout = capsys.readouterr()
    assert tty_stdout.out == ""
    assert "gpustackctl: error:" in tty_stdout.err


def test_yes_pretty_stderr_line_is_human_readable_and_not_misleading_json(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    save_config_profile(
        profile="dev",
        settings=Settings("https://dev.example", "dev-secret", "1"),
        path=tmp_path / "gpustackctl" / "config.toml",
    )

    code = main(["config", "clear-key", "dev", "--yes", "--pretty"])
    assert code == 0
    captured = capsys.readouterr()
    assert "Confirmed target: gpustackctl config clear-key" in captured.err
    assert "profile=dev" in captured.err
    assert "confirmation_required_before_dispatch" not in captured.err
    assert '"remote_write": false' not in captured.err


@pytest.mark.parametrize("pretty", [False, True])
def test_unhandled_keyboard_interrupt_exits_130_without_traceback(
    pretty, monkeypatch, capsys
):
    def interrupt(_args, _context):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "gpustack_ctl.commands.configuration.handle_config_list", interrupt
    )
    args = ["config", "list", *(["--pretty"] if pretty else ["--output", "json"])]
    code = main(args)
    assert code == 130
    captured = capsys.readouterr()
    assert "Traceback" not in captured.out + captured.err
    if pretty:
        assert captured.out == ""
        assert "Interrupted." in captured.err
    else:
        payload = json.loads(captured.out)
        assert payload["ok"] is False
        assert payload["errors"][0]["code"] == "interrupted"


def test_keyboard_interrupt_in_log_event_stream_reports_exit_code_130(
    monkeypatch, capsys
):
    assert int(ExitCode.INTERRUPTED) == 130

    def interrupt(_args, _context):
        raise KeyboardInterrupt

    class _FakeContext:
        settings = None
        pretty = False

        def close(self) -> None:
            pass

    monkeypatch.setattr("gpustack_ctl.commands.models.handle_logs", interrupt)
    with patch("gpustack_ctl.cli.create_context", return_value=_FakeContext()):
        code = main(["models", "logs", "demo", "--follow", "--output", "jsonl"])
    assert code == int(ExitCode.INTERRUPTED) == 130
    captured = capsys.readouterr()
    assert captured.err == ""
    events = [json.loads(line) for line in captured.out.splitlines()]
    assert [event["type"] for event in events] == ["error", "end"]
    assert events[0]["data"]["code"] == "interrupted"
    assert events[1]["data"] == {"reason": "interrupted", "exit_code": 130}

    with patch("gpustack_ctl.cli.create_context", return_value=_FakeContext()):
        pretty_code = main(["models", "logs", "demo", "--follow", "--pretty"])
    assert pretty_code == 130
    pretty_captured = capsys.readouterr()
    assert pretty_captured.out == ""
    assert "[error] Operation interrupted by user." in pretty_captured.err
    assert "[end] interrupted" in pretty_captured.err


@pytest.mark.parametrize("fail", [False, True])
def test_main_closes_context_in_finally(fail, capsys):
    closed = []

    class FakeContext:
        settings = None
        output = "json"
        pretty = False
        debug = False
        command = "gpustackctl config list"
        version = "0.1.0"

        def close(self) -> None:
            closed.append(True)

    def handler(_args, _context):
        if fail:
            raise RuntimeError("boom")
        return {"ok": True, "summary": "ok", "data": {}, "warnings": [], "errors": []}

    with (
        patch("gpustack_ctl.cli.create_context", return_value=FakeContext()),
        patch(
            "gpustack_ctl.commands.configuration.handle_config_list",
            side_effect=handler,
        ),
    ):
        code = main(["config", "list", "--output", "json"])
    assert code == (int(ExitCode.UNKNOWN_ERROR) if fail else 0)
    assert closed == [True]
    capsys.readouterr()


@pytest.mark.parametrize(
    "argv",
    [
        ["deploy", "plan", "--spec-file", "-", "--cluster-id", "1"],
        ["models", "benchmark", "demo", "--prompts-file", "-"],
        ["models", "snapshot", "show", "--snapshot-file", "-"],
        ["models", "restore-plan", "--snapshot-file", "-"],
        ["deploy", "evaluate", "--body-file", "-"],
        ["models", "update", "--id", "1", "--patch-file", "-", "--yes"],
    ],
)
def test_no_input_rejects_dash_stdin_for_all_file_flags_on_tty(
    argv, monkeypatch, capsys
):
    monkeypatch.setattr("sys.stdin", _make_tty_stream())
    with patch("gpustack_ctl.cli.create_context") as create_ctx:
        code = main([*argv, "--no-input", "--output", "json"])
        create_ctx.assert_not_called()
    assert code == int(ExitCode.ARGUMENT_ERROR)
    payload = json.loads(capsys.readouterr().out)
    assert payload["errors"][0]["details"]["reason"] == "terminal_input_disabled"


def test_follow_up_is_not_redundantly_recomputed_after_ensure_payload_shape(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    save_config_profile(
        profile="dev",
        settings=Settings("https://dev.example", "dev-secret", "1"),
        path=tmp_path / "gpustackctl" / "config.toml",
    )
    from gpustack_ctl.output import follow_up

    spy = MagicMock(wraps=follow_up.attach_follow_up)
    with patch("gpustack_ctl.output.envelope.attach_follow_up", spy):
        code = main(["--profile", "dev", "config", "get", "--output", "json"])
    assert code == 0
    # 1x in render_success (handler) + 1x in ensure_payload_shape (cli.py), no 3rd call.
    assert spy.call_count == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["meta"]["follow_up"]["version"] == 1


def test_config_get_supports_gpustack_profile_env_var_and_reports_source(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "gpustackctl" / "config.toml"
    save_config_profile(
        profile="dev",
        settings=Settings("https://dev.example", "dev-secret", "1"),
        path=path,
        make_default=True,
    )
    save_config_profile(
        profile="prod",
        settings=Settings("https://prod.example", "prod-secret", "2"),
        path=path,
        make_default=False,
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("GPUSTACK_URL", raising=False)
    monkeypatch.delenv("GPUSTACK_API_KEY", raising=False)
    monkeypatch.delenv("GPUSTACK_ORGANIZATION_ID", raising=False)
    monkeypatch.setenv("GPUSTACK_PROFILE", "prod")

    assert main(["config", "get", "--output", "json"]) == 0
    env_data = json.loads(capsys.readouterr().out)["data"]
    assert env_data["profile"] == "prod"
    assert env_data["values"]["url"] == "https://prod.example"
    assert env_data["sources"]["profile"] == "environment:GPUSTACK_PROFILE"

    # Explicit --profile overrides GPUSTACK_PROFILE.
    assert main(["--profile", "dev", "config", "get", "--output", "json"]) == 0
    arg_data = json.loads(capsys.readouterr().out)["data"]
    assert arg_data["profile"] == "dev"
    assert arg_data["values"]["url"] == "https://dev.example"
    assert arg_data["sources"]["profile"] == "argument:--profile"


def test_config_delete_cli_requires_yes_and_updates_default_locally(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "gpustackctl" / "config.toml"
    save_config_profile(
        profile="dev",
        settings=Settings("https://dev.example", "dev-secret", "1"),
        path=path,
        make_default=True,
    )
    save_config_profile(
        profile="prod",
        settings=Settings("https://prod.example", "prod-secret", "2"),
        path=path,
        make_default=False,
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    with patch("gpustack_ctl.core.context.build_client") as build:
        # Without --yes -> user_action_required (exit 6).
        assert main(["config", "delete", "dev", "--output", "json"]) == 6
        capsys.readouterr()
        assert "dev" in load_config(path=path).profiles

        # Conflicting --profile -> argument_error (exit 2).
        assert (
            main(
                [
                    "--profile",
                    "prod",
                    "config",
                    "delete",
                    "dev",
                    "--yes",
                    "--output",
                    "json",
                ]
            )
            == 2
        )
        capsys.readouterr()

        # Explicit --yes deletes dev and promotes the sole remaining profile prod.
        assert (
            main(["config", "delete", "dev", "--yes", "--no-input", "--output", "json"])
            == 0
        )
        build.assert_not_called()

    payload = json.loads(capsys.readouterr().out)
    assert payload["data"]["deleted"] is True
    assert payload["data"]["profile"] == "dev"
    assert payload["data"]["default_profile"] == "prod"
    assert payload["data"]["remaining_profiles"] == ["prod"]
    assert payload["data"]["remote_write"] is False
    loaded = load_config(path=path)
    assert list(loaded.profiles) == ["prod"]
    assert loaded.default_profile == "prod"
    assert path.stat().st_mode & 0o077 == 0


def test_models_restart_progress_uses_shared_registration_and_json_defaults_quiet():
    parser = build_parser()
    parsed = parser.parse_args(["models", "restart", "demo", "--yes", "-o", "json"])
    assert parsed.progress is None

    restart_parser = next(
        a
        for a in parser._actions
        if hasattr(a, "choices") and "models" in (a.choices or {})
    ).choices["models"]
    restart_sub = next(
        a
        for a in restart_parser._actions
        if hasattr(a, "choices") and "restart" in (a.choices or {})
    ).choices["restart"]
    wait_sub = next(
        a
        for a in restart_parser._actions
        if hasattr(a, "choices") and "wait" in (a.choices or {})
    ).choices["wait"]
    assert (
        restart_sub._option_string_actions["--progress"].help
        == wait_sub._option_string_actions["--progress"].help
    )


def test_user_json_flags_support_stdin_dash_and_preserve_private_file_guard(
    tmp_path, monkeypatch
):
    from gpustack_ctl.commands.deploy import _load_changes, handle_plan
    from gpustack_ctl.commands.model_evaluations import handle_evaluate
    from gpustack_ctl.commands.models import handle_benchmark
    from gpustack_ctl.core.errors import ValidationError
    from gpustack_ctl.deploy import deployment_preparation
    from gpustack_ctl.models import model_evaluation

    parser = build_parser()
    fake_settings = Settings("https://demo.invalid", "secret", "1")
    fake_ctx = type(
        "_Ctx",
        (),
        {
            "settings": fake_settings,
            "pretty": False,
            "client_builder": staticmethod(lambda _s: object()),
        },
    )()

    # 1. Secret-bearing 0o644 files must fail with verification_record_not_private;
    # non-secret Tier 2 eval/spec files (0o644) are accepted.
    public_json = tmp_path / "public.json"
    public_json.write_text('{"name":"demo"}', encoding="utf-8")
    public_json.chmod(0o644)
    secret_json = tmp_path / "secret_spec.json"
    secret_json.write_text(
        '{"name":"demo","env":{"HF_TOKEN":"hf_secret"}}', encoding="utf-8"
    )
    secret_json.chmod(0o644)

    with pytest.raises(ValidationError) as exc_eval:
        handle_evaluate(
            parser.parse_args(["deploy", "evaluate", "--body-file", str(secret_json)]),
            fake_ctx,
        )
    assert exc_eval.value.details["reason"] == "verification_record_not_private"

    with pytest.raises(ValidationError) as exc_plan:
        handle_plan(
            parser.parse_args(["deploy", "plan", "--spec-file", str(secret_json)]),
            fake_ctx,
        )
    assert exc_plan.value.details["reason"] == "verification_record_not_private"

    # 2. Explicit "-" reads JSON / prompts from piped stdin cleanly.
    monkeypatch.setattr(
        "sys.stdin", io.StringIO('{"cluster_id": 1, "model_specs": []}')
    )
    with patch.object(
        model_evaluation,
        "evaluate_model",
        return_value={
            "status": "compatible",
            "spec_count": 1,
            "compatible_count": 1,
            "incompatible_count": 0,
            "error_count": 0,
        },
    ) as eval_fn:
        res = handle_evaluate(
            parser.parse_args(["deploy", "evaluate", "--body-file", "-"]),
            fake_ctx,
        )
    assert res["ok"] is True
    assert eval_fn.call_args.kwargs["request"] == {"cluster_id": 1, "model_specs": []}

    monkeypatch.setattr("sys.stdin", io.StringIO('{"name": "demo", "replicas": 2}'))
    plan_args = parser.parse_args(
        ["deploy", "plan", "--spec-file", "-", "--save-to", str(tmp_path / "plan.json")]
    )
    plan_obj = type(
        "_Plan",
        (),
        {
            "requested": {"model": "demo"},
            "to_dict": staticmethod(lambda: {"plan_id": "p1", "status": "ready"}),
        },
    )()
    with patch.object(
        deployment_preparation,
        "prepare_deployment",
        return_value=(plan_obj, []),
    ) as prep_fn:
        plan_res = handle_plan(plan_args, fake_ctx)
    assert plan_res["ok"] is True
    assert prep_fn.call_args.args[1].model_spec == {"name": "demo", "replicas": 2}

    monkeypatch.setattr("sys.stdin", io.StringIO('{"replicas": 3}'))
    change_args = parser.parse_args(
        ["deploy", "plan", "--model-id", "1", "--change-file", "-"]
    )
    assert _load_changes(change_args) == {"replicas": 3}

    monkeypatch.setattr("sys.stdin", io.StringIO("prompt one\nprompt two\n"))
    seen_prompts: list[list[str]] = []

    def fake_bench(client, *, prompts, **kwargs):
        seen_prompts.append(prompts)
        return (
            {
                "run_status": "succeeded",
                "counts": {"planned": 2, "succeeded": 2, "failed": 0, "cancelled": 0},
                "benchmark_success": True,
                "termination_reason": "completed",
            },
            [],
        )

    with (
        patch(
            "gpustack_ctl.commands.models.load_inference_key",
            return_value=("secret", "flag"),
        ),
        patch("gpustack_ctl.commands.models.run_benchmark", fake_bench),
        patch("gpustack_ctl.commands.models.WaitProgress"),
    ):
        bench_res = handle_benchmark(
            parser.parse_args(
                [
                    "models",
                    "benchmark",
                    "demo",
                    "--prompts-file",
                    "-",
                    "--api-key-file",
                    str(public_json),
                ]
            ),
            fake_ctx,
        )
    assert bench_res["ok"] is True
    assert seen_prompts == [["prompt one", "prompt two"]]
