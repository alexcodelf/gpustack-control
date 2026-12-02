"""Regression tests for Wave 2 UX rendering, tables, ANSI/NO_COLOR, progress, and help."""

from __future__ import annotations

import argparse
import json
from io import StringIO
from unittest.mock import patch

import pytest

from gpustack_ctl.cli import _suggest_for_error, build_parser, main
from gpustack_ctl.cli_help import HelpFormatter
from gpustack_ctl.core.errors import APIError, UserActionRequiredError
from gpustack_ctl.deploy.launch_deployment import (
    LaunchRequest,
    _continuation_commands,
    _format_catalog_spec,
    _select_catalog_spec,
)
from gpustack_ctl.models.observation_output import WaitProgress
from gpustack_ctl.output import emit, print_pretty, render_error
from gpustack_ctl.output.rendering import (
    display_width,
    truncate_cell,
    use_ansi_color,
    write_key_values,
    write_table,
)
from gpustack_ctl.runtime.runtime_configuration import instance_generation


class _FakeTTY(StringIO):
    def __init__(self, *, columns: int = 80) -> None:
        super().__init__()
        self.columns = columns

    def isatty(self) -> bool:
        return True


def _subparser(path: tuple[str, ...]) -> argparse.ArgumentParser:
    parser = build_parser()
    for part in path:
        for action in parser._actions:
            if (
                isinstance(action, argparse._SubParsersAction)
                and part in action.choices
            ):
                parser = action.choices[part]
                break
        else:
            raise AssertionError(f"Subcommand not found: {path}")
    return parser


def _all_parsers(root: argparse.ArgumentParser):
    yield root
    for action in root._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from _all_parsers(child)


# --- 1. Dedicated pretty renderers & dead branch removal ---


def test_runtime_observe_pretty_renderer():
    real_generation = instance_generation(
        {
            "id": 101,
            "model_id": 10,
            "created_at": "2026-10-01T00:00:00Z",
            "worker_id": 7,
            "restart_count": 2,
            "last_restart_time": None,
            "pid": 4321,
        }
    )
    payload = {
        "ok": True,
        "summary": "Current runtime observed; no inference or deployment mutation performed.",
        "data": {
            "identity": {
                "model_id": 10,
                "model_name": "qwen3-8b",
                "route_id": 20,
                "route_name": "qwen3-8b",
                "cluster_id": 1,
            },
            "runtime_configuration": {
                "status": "matched",
                "scope": "vllm",
                "instance_replacement": "not_required",
                "instances": [
                    {
                        "generation": real_generation,
                        "status": "matched",
                    },
                    {
                        "generation": {
                            "id": 102,
                            "name": "qwen3-8b-inst-2",
                            "worker_id": 8,
                            "restart_count": 0,
                        },
                        "status": "matched",
                    },
                    {
                        "generation": {"id": 103},
                        "status": "matched",
                    },
                ],
                "unverified_runtime_fields": ["gpu_memory_utilization"],
            },
            "remote_write": False,
            "inference_request_count": 0,
        },
        "meta": {
            "command": "gpustackctl models runtime observe",
            "result_file": "/tmp/obs.json",
        },
        "warnings": [{"code": "limited", "message": "Startup log only."}],
    }
    stream = StringIO()
    emit(payload, pretty=True, stream=stream)
    text = stream.getvalue()
    assert "Target:" in text
    assert "- model_id: 10" in text
    assert "Runtime observation:" in text
    assert "- status: matched" in text
    assert "- remote_write: false" in text
    assert "- inference_request_count: 0" in text
    assert "- result_file: /tmp/obs.json" in text
    assert "Observed instances:" in text
    assert "- instance 101 (worker_id=7, restarts=2): status=matched" in text
    assert "- qwen3-8b-inst-2 (id=102, worker_id=8, restarts=0): status=matched" in text
    assert "- instance 103: status=matched" in text
    assert "- unknown (" not in text
    assert "Warnings:" in text


@pytest.mark.parametrize(
    ("command", "success_field"),
    [
        ("gpustackctl models runtime verify", "runtime_success"),
        ("gpustackctl models runtime verify", "restore_success"),
        ("gpustackctl models restore-verify", "restore_success"),
    ],
)
def test_runtime_and_restore_verify_pretty_renderers(command, success_field):
    payload = {
        "ok": True,
        "summary": "Verification passed.",
        "data": {
            success_field: True,
            "verification_phase": "completed",
            "plan_id": "plan-7",
            "plan_hash": "sha256:abc",
            "snapshot_id": "snap-3",
            "remote_write": False,
            "inference_request_count": 1,
            "remote_consumption_unknown": False,
            "identity": {"model_id": 10, "model_name": "demo", "route_id": 20},
            "configuration": {"status": "matched"},
            "runtime_configuration": {
                "status": "matched",
                "scope": "vllm",
                "instances": [{"generation": {"id": 1}}],
            },
            "readiness": {"wait": {"completed": True, "attempts": 2}},
            "smoke": {
                "smoke_success": True,
                "model": "demo",
                "endpoint": "https://gs.example/v1/chat/completions",
                "http_status": 200,
                "finish_reason": "stop",
                "elapsed_seconds": 0.42,
            },
        },
        "meta": {"command": command, "result_file": "/tmp/verify.json"},
        "warnings": [],
    }
    stream = StringIO()
    emit(payload, pretty=True, stream=stream)
    text = stream.getvalue()
    assert "Verification:" in text
    assert f"- {success_field}: true" in text
    assert "- verification_phase: completed" in text
    assert "Target:" in text
    assert "Evidence:" in text
    assert "- instances_verified: 1" in text
    assert "Readiness:" in text
    assert "- completed: true" in text
    assert "Inference smoke:" in text
    assert "- elapsed_seconds: 0.42s" in text


def test_config_clear_key_and_delete_pretty_renderers():
    clear_stream = StringIO()
    emit(
        {
            "ok": True,
            "summary": "Cleared locally saved key for profile prod.",
            "data": {
                "config_file": "/tmp/config.toml",
                "profile": "prod",
                "changed": True,
                "api_key_set": False,
                "remote_write": False,
                "remote_revocation": "not_requested",
            },
            "meta": {"command": "gpustackctl config clear-key"},
            "warnings": [],
        },
        pretty=True,
        stream=clear_stream,
    )
    clear_text = clear_stream.getvalue()
    assert "Local credentials:" in clear_text
    assert "- profile: prod" in clear_text
    assert "- api_key_set: false" in clear_text
    assert "- remote_revocation: not_requested" in clear_text

    delete_stream = StringIO()
    emit(
        {
            "ok": True,
            "summary": "Deleted local profile staging.",
            "data": {
                "config_file": "/tmp/config.toml",
                "profile": "staging",
                "deleted": True,
                "default_profile": "prod",
                "remaining_profiles": ["dev", "prod"],
                "remote_write": False,
                "remote_revocation": "not_requested",
            },
            "meta": {"command": "gpustackctl config delete"},
            "warnings": [],
        },
        pretty=True,
        stream=delete_stream,
    )
    delete_text = delete_stream.getvalue()
    assert "Local profile:" in delete_text
    assert "- profile: staging" in delete_text
    assert "- deleted: true" in delete_text
    assert "- default_profile: prod" in delete_text
    assert "- remaining_profiles: dev, prod" in delete_text


def test_routes_create_pretty_renderer():
    route_stream = StringIO()
    emit(
        {
            "ok": True,
            "summary": "Created and verified route demo.",
            "data": {
                "phase": "complete",
                "request_outcome": "succeeded",
                "observation": {"status": "verified"},
                "resource": {
                    "id": 201,
                    "name": "demo",
                    "effective_name": "org1/demo",
                    "access_policy": "authed",
                    "categories": ["llm"],
                },
            },
            "meta": {"command": "gpustackctl routes create"},
            "warnings": [],
        },
        pretty=True,
        stream=route_stream,
    )
    route_text = route_stream.getvalue()
    assert "Operation:" in route_text
    assert "- observation: verified" in route_text
    assert "Route:" in route_text
    assert "- id: 201" in route_text
    assert "- effective_name: org1/demo" in route_text


def test_removed_inventory_list_command_uses_generic_fallback():
    stream = StringIO()
    emit(
        {
            "ok": True,
            "data": {"items": [{"id": 1, "name": "worker-1"}]},
            "meta": {"command": "gpustackctl inventory list"},
        },
        pretty=True,
        stream=stream,
    )
    assert stream.getvalue() == "Command completed.\n"


# --- 2. Unified table rendering, READY width bug fix, CJK width & TTY truncation ---


def test_models_list_measures_formatted_ready_column_width():
    payload = {
        "ok": True,
        "summary": "Listed 1 model(s).",
        "data": {
            "models": [
                {
                    "id": 1,
                    "name": "qwen",
                    "cluster_id": 1,
                    "state": "running",
                    "ready_replicas": 100,
                    "replicas": 100,
                    "backend": "vLLM",
                }
            ]
        },
        "meta": {"command": "gpustackctl models list"},
    }
    stream = StringIO()
    emit(payload, pretty=True, stream=stream)
    lines = stream.getvalue().splitlines()
    header, row = lines[1], lines[2]
    assert header.index("BACKEND") == row.index("vLLM")
    assert "100/100" in row


def test_unified_table_handles_cjk_display_width_and_never_truncates_non_tty():
    stream = StringIO()
    long_path = "/very/long/model/path/" + "segment/" * 15 + "weights.gguf"
    write_table(
        stream,
        headers=("ID", "NAME", "PATH"),
        rows=[
            ("1", "中文模型", long_path),
            ("2", "ascii", "/short"),
        ],
    )
    lines = stream.getvalue().splitlines()
    assert display_width("中文模型") == 8
    # Column 3 ("PATH") aligns visually in terminal cells for both CJK and ASCII rows.
    header_col = display_width(lines[0][: lines[0].index("PATH")])
    cjk_col = display_width(lines[1][: lines[1].index(long_path)])
    ascii_col = display_width(lines[2][: lines[2].index("/short")])
    assert header_col == cjk_col == ascii_col
    # Non-TTY output never truncates cells.
    assert long_path in lines[1]


def test_unified_table_truncates_gracefully_on_narrow_tty_and_keeps_plain_headers(
    monkeypatch,
):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    tty = _FakeTTY(columns=42)
    write_table(
        tty,
        headers=("ID", "NAME", "STATE", "BACKEND"),
        rows=[
            ("1", "super-long-production-model-name-v2", "running", "vLLM"),
        ],
    )
    lines = tty.getvalue().splitlines()
    assert "\x1b" not in lines[0]
    assert lines[0].split() == ["ID", "NAME", "STATE", "BACKEND"]
    assert display_width(lines[1]) <= 42
    assert "..." in lines[1]
    assert lines[1].endswith("vLLM")
    assert truncate_cell("中文模型名称", 7) == "中文..."


# --- 3. ANSI styling gated on TTY + NO_COLOR unset + TERM != dumb ---


def test_ansi_styling_respects_tty_no_color_and_term_dumb(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    # Color TTY enables restrained ANSI headings/labels and strips untrusted escapes.
    tty = _FakeTTY()
    assert use_ansi_color(tty) is True
    write_key_values(tty, "Plan", [("name", "safe\x1b[31m-name")])
    styled = tty.getvalue()
    assert "\x1b[1mPlan:\x1b[0m\n" in styled
    assert "\x1b[2m- name:\x1b[0m safe-name\n" in styled
    assert "\x1b[31m" not in styled

    # Error prefix is bold-red on color TTY while keeping "error:" contiguous.
    err_tty = _FakeTTY()
    print_pretty(
        {"ok": False, "errors": [{"code": "boom", "message": "Request failed."}]},
        stream=err_tty,
    )
    err_styled = err_tty.getvalue()
    assert err_styled == "\x1b[1;31merror:\x1b[0m Request failed.\n"
    assert "error:" in err_styled

    # Non-TTY never emits ANSI escapes.
    plain = StringIO()
    assert use_ansi_color(plain) is False
    write_key_values(plain, "Plan", [("name", "demo")])
    assert "\x1b" not in plain.getvalue()

    # NO_COLOR=1 and NO_COLOR="" disable ANSI even on a TTY.
    for val in ("1", ""):
        monkeypatch.setenv("NO_COLOR", val)
        no_color_tty = _FakeTTY()
        assert use_ansi_color(no_color_tty) is False
        write_key_values(no_color_tty, "Plan", [("name", "demo")])
        assert "\x1b" not in no_color_tty.getvalue()

    # TERM=dumb disables ANSI even on a TTY with NO_COLOR unset.
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    dumb_tty = _FakeTTY()
    assert use_ansi_color(dumb_tty) is False
    write_key_values(dumb_tty, "Plan", [("name", "demo")])
    assert "\x1b" not in dumb_tty.getvalue()


# --- 4. Error rendering: structured dicts/lists + meta.follow_up.actions ---


def test_pretty_error_formats_nested_details_without_python_repr_and_shows_follow_up():
    error = UserActionRequiredError(
        "deploy requires an interactive terminal without --no-input.",
        details={
            "reason": "non_tty",
            "identity": {"model_id": 10, "server_url": "https://gs.example"},
            "fields": ["replicas", "backend"],
            "blockers": [{"code": "insufficient_vram", "message": "Need 16 GiB"}],
            "result_file": "/tmp/err.json",
            "suggested_commands": ["gpustackctl models status --id 10"],
            "continuation_commands": [
                "gpustackctl models resolve qwen3",
                "gpustackctl deploy plan --candidate-id hf:1 --cluster-id 1 --save-to plan.json",
            ],
        },
    )
    payload = render_error(error, meta={"command": "gpustackctl deploy"})
    stream = StringIO()
    emit(payload, pretty=True, stream=stream)
    text = stream.getvalue()

    # Clean structured details, zero Python single-quoted dict/list reprs.
    assert "error: deploy requires an interactive terminal without --no-input." in text
    assert text.count("result_file: /tmp/err.json") == 1
    assert "  identity:\n    model_id: 10\n    server_url: https://gs.example" in text
    assert "  fields:\n    - replicas\n    - backend" in text
    assert "  blockers:\n    - code=insufficient_vram, message=Need 16 GiB" in text
    assert "{'" not in text
    assert "['" not in text

    # Normalized follow-up actions render once cleanly; fully covered lists are
    # omitted while uncaptured commands (such as models resolve) are retained.
    assert "Next actions:" in text
    assert "- [read] gpustackctl models status --id 10" in text
    assert (
        "- [mixed] gpustackctl deploy plan --candidate-id hf:1 --cluster-id 1 --save-to plan.json"
        in text
    )
    assert "suggested_commands:" not in text
    assert text.count("gpustackctl deploy plan") == 1
    assert "gpustackctl models resolve qwen3" in text


def test_pretty_error_does_not_duplicate_next_section_for_wait_timeout():
    payload = render_error(
        APIError(
            "Timed out waiting for model.",
            code="wait_timeout",
            details={
                "model": {"id": 10, "name": "demo", "replicas": 1, "ready_replicas": 0},
                "route": {"name": "demo", "target_count": 1, "ready_target_count": 0},
                "wait": {
                    "attempts": 5,
                    "timeout_seconds": 60,
                    "model_ready": False,
                    "route_ready": False,
                },
                "suggested_commands": ["gpustackctl models status --id 10"],
            },
        ),
        meta={"command": "gpustackctl models wait"},
    )
    stream = StringIO()
    emit(payload, pretty=True, stream=stream)
    text = stream.getvalue()
    assert "Next:\n- gpustackctl models status --id 10" in text
    assert "Next actions:" not in text


# --- 5. WaitProgress label and clean failure exit ---


def test_wait_progress_custom_label_and_non_duplicating_error_exit():
    entry = {
        "phase": "waiting",
        "elapsed_seconds": 4.0,
        "ready_replicas": 0,
        "expected_replicas": 1,
        "identity": {"model_id": 9},
    }
    plain = StringIO()
    with (
        pytest.raises(APIError, match="boom"),
        WaitProgress("plain", pretty=True, stream=plain, label="wait") as progress,
    ):
        progress(entry)
        raise APIError("boom")
    assert "[wait] waiting" in plain.getvalue()
    assert "[deploy]" not in plain.getvalue()
    assert "boom" not in plain.getvalue()

    jsonl_stream = StringIO()
    with (
        pytest.raises(APIError, match="boom"),
        WaitProgress(
            "jsonl", pretty=False, stream=jsonl_stream, label="rollout"
        ) as progress,
    ):
        progress(entry)
        raise APIError("boom")
    events = [json.loads(line) for line in jsonl_stream.getvalue().splitlines()]
    assert [event["type"] for event in events] == ["progress", "error", "end"]
    assert events[1]["data"]["message"] == "boom"


# --- 6. Interactive launch_deployment formatting & canonical flag ---


def test_catalog_spec_prompt_formats_concisely_without_raw_json():
    spec = {
        "backend": "vLLM",
        "backend_version": "0.8.5",
        "size": 8,
        "quantization": "BF16",
        "mode": "throughput",
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-8B",
    }
    summary = _format_catalog_spec(spec)
    assert summary == (
        "vLLM 0.8.5 | size=8 | BF16 | mode=throughput | huggingface=Qwen/Qwen3-8B"
    )
    assert "{" not in summary

    stderr = StringIO()
    selected = _select_catalog_spec(
        {
            "choices": [
                {"index": 0, "spec": spec},
                {
                    "index": 1,
                    "spec": {
                        "backend": "SGLang",
                        "source": "local_path",
                        "local_path": "/models/qwen",
                    },
                },
            ]
        },
        stdin=StringIO("1\n"),
        stderr=stderr,
    )
    assert selected == 1
    rendered = stderr.getvalue()
    assert "Catalog specification 0: vLLM 0.8.5 | size=8 | BF16" in rendered
    assert "Catalog specification 1: SGLang | local_path=/models/qwen" in rendered
    assert '{"backend"' not in rendered


def test_continuation_commands_emit_canonical_placement_strategy_flag():
    request = LaunchRequest(
        query="Qwen/Qwen3-8B",
        sources=("huggingface",),
        explicit_sources=True,
        cluster=1,
        backend="vllm",
        replicas=2,
        replicas_overridden=True,
        distributed_across_workers="enable",
        scheduling_preference="spread",
        wait_timeout_seconds=600.0,
        wait_interval_seconds=2.0,
    )
    commands = _continuation_commands(request, ("gpustackctl",))
    plan_cmd = next(cmd for cmd in commands if "deploy plan" in cmd)
    assert "--placement-strategy spread" in plan_cmd
    assert "--scheduling-preference" not in plan_cmd


# --- 7. Help hierarchy, ordering, stub elimination & Global options group ---


def test_no_auto_generated_stub_option_help_remains():
    root = build_parser()
    stubs = []
    for parser in _all_parsers(root):
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                continue
            if action.dest == "help" or action.help is argparse.SUPPRESS:
                continue
            expected_stub = action.dest.replace("_", " ").capitalize() + "."
            if action.help == expected_stub:
                stubs.append((parser.prog, action.dest, action.option_strings))
    assert stubs == []


def test_models_subcommands_place_restart_after_stop_and_before_update():
    models_parser = _subparser(("models",))
    subparsers = next(
        action
        for action in models_parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    names = list(subparsers.choices)
    assert names.index("stop") + 1 == names.index("restart")
    assert names.index("restart") + 1 == names.index("update")


def test_global_options_group_follows_command_groups_and_root_help_groups_commands():
    root_text = build_parser().format_help()
    assert "Command groups:" in root_text
    for heading in (
        "Setup & profiles:",
        "Models & deploy:",
        "Access & routing:",
        "Infrastructure:",
    ):
        assert heading in root_text
    assert "Global options:" in root_text

    plan_text = _subparser(("deploy", "plan")).format_help()
    assert "Global options:" in plan_text
    assert plan_text.index("Examples:") < plan_text.index("\noptions:")
    assert plan_text.index("Plan file and validity:") < plan_text.index(
        "Global options:"
    )

    delete_text = _subparser(("config", "delete")).format_help()
    assert "Local profile deletion requires explicit --yes" in delete_text
    assert "gpustackctl config delete staging --yes --no-input" in delete_text
    assert delete_text.index("Examples:") < delete_text.index("\noptions:")
    assert delete_text.index("\noptions:") < delete_text.index("Global options:")


def test_tty_color_check_tolerates_broken_isatty():
    class _BrokenStream(StringIO):
        def isatty(self) -> bool:
            raise ValueError("closed")

    with patch.dict("os.environ", {"TERM": "xterm"}, clear=False):
        assert use_ansi_color(_BrokenStream()) is False


def test_table_replaces_tabs_to_preserve_column_alignment():
    stream = StringIO()
    write_table(
        stream,
        headers=("ID", "NAME\tTAG", "STATE"),
        rows=[
            ("1", "a\tb", "ready"),
            ("2", "xyz", "ready"),
        ],
    )
    rendered = stream.getvalue()
    assert "\t" not in rendered
    lines = rendered.splitlines()
    assert lines[0].index("STATE") == lines[1].index("ready") == lines[2].index("ready")
    assert "a b" in lines[1]


def test_pretty_error_keeps_suggested_commands_when_data_next_actions_prints_observe():
    error = UserActionRequiredError(
        "Rollout stopped after unknown deletion.",
        details={
            "reason": "delete_outcome_unknown",
            "suggested_commands": ["gpustackctl models status --id 10"],
        },
    )
    error.data = {
        "operation_phase": "deletion",
        "remote_write": "unknown",
        "next_actions": [
            {
                "kind": "observe",
                "command": "gpustackctl models rollout status --rollout-file rollout.json",
            }
        ],
    }
    payload = render_error(error, meta={"command": "gpustackctl models rollout apply"})
    stream = StringIO()
    emit(payload, pretty=True, stream=stream)
    text = stream.getvalue()

    assert "Retained operation facts:" in text
    assert (
        "Observe: gpustackctl models rollout status --rollout-file rollout.json" in text
    )
    # Observe command is not duplicated in Next actions, while suggested_commands is preserved.
    assert text.count("gpustackctl models rollout status") == 1
    assert "Next actions:" in text
    assert "- [read] gpustackctl models status --id 10" in text
    assert "suggested_commands:" not in text


def test_pretty_error_skips_next_actions_heading_when_observe_covers_all_follow_up():
    error = UserActionRequiredError(
        "Rollout stopped after unknown deletion.",
        details={"reason": "delete_outcome_unknown"},
    )
    error.data = {
        "operation_phase": "deletion",
        "next_actions": [
            {
                "kind": "observe",
                "command": "gpustackctl models rollout status --rollout-file rollout.json",
            }
        ],
    }
    payload = render_error(error, meta={"command": "gpustackctl models rollout apply"})
    stream = StringIO()
    emit(payload, pretty=True, stream=stream)
    text = stream.getvalue()

    assert (
        "Observe: gpustackctl models rollout status --rollout-file rollout.json" in text
    )
    assert "Next actions:" not in text


def test_pretty_error_does_not_suppress_details_when_later_error_has_dedicated_renderer():
    payload = {
        "ok": False,
        "errors": [
            {
                "code": "user_action_required",
                "message": "Primary failure.",
                "details": {
                    "suggested_commands": ["gpustackctl models status --id 10"],
                },
            },
            {
                "code": "wait_timeout",
                "message": "Timed out waiting.",
                "details": {
                    "model": {
                        "id": 10,
                        "name": "demo",
                        "replicas": 1,
                        "ready_replicas": 0,
                    },
                    "route": {
                        "name": "demo",
                        "target_count": 1,
                        "ready_target_count": 0,
                    },
                    "wait": {
                        "attempts": 1,
                        "timeout_seconds": 5,
                        "model_ready": False,
                        "route_ready": False,
                    },
                },
            },
        ],
        "meta": {
            "command": "gpustackctl models wait",
            "follow_up": {
                "version": 1,
                "actions": [
                    {
                        "command": "gpustackctl models status --id 10",
                        "effect": "read",
                        "source": "errors[0].details.suggested_commands",
                    }
                ],
            },
        },
    }
    stream = StringIO()
    emit(payload, pretty=True, stream=stream)
    text = stream.getvalue()

    assert "suggested_commands:" in text
    assert "- gpustackctl models status --id 10" in text
    assert "Next actions:" not in text


def test_pretty_error_deduplicates_list_dict_next_actions_and_keeps_uncovered_entries():
    error = APIError(
        "Model creation outcome is unknown.",
        code="write_outcome_unknown",
        details={
            "reason": "timeout",
            "recovery_commands": ["gpustackctl models list --search demo"],
            "next_actions": [
                {
                    "kind": "observe",
                    "requires_confirmation": False,
                    "commands": ["gpustackctl models list --search demo"],
                },
                {
                    "kind": "inspect",
                    "command": "gpustackctl models status --id 10",
                },
                {
                    "kind": "resolve",
                    "commands": [
                        "gpustackctl models status --id 10",
                        "gpustackctl models resolve qwen3",
                    ],
                },
            ],
        },
    )
    payload = render_error(error, meta={"command": "gpustackctl deploy apply"})
    stream = StringIO()
    emit(payload, pretty=True, stream=stream)
    text = stream.getvalue()

    assert "Next actions:" in text
    assert "- [read] gpustackctl models list --search demo" in text
    assert "- [read] gpustackctl models status --id 10" in text
    assert text.count("gpustackctl models list --search demo") == 1
    assert text.count("gpustackctl models status --id 10") == 1
    assert "recovery_commands:" not in text
    # Uncaptured `models resolve` command inside list[dict] next_actions is retained.
    assert "gpustackctl models resolve qwen3" in text


def test_command_specific_option_help_for_generic_proxy_and_local_path():
    routes_create = _subparser(("routes", "create"))._option_string_actions[
        "--generic-proxy"
    ]
    assert "Enable generic proxy" in routes_create.help
    assert "or disable" not in routes_create.help

    routes_update = _subparser(("routes", "update"))._option_string_actions[
        "--generic-proxy"
    ]
    assert "Enable or disable" in routes_update.help

    models_update_proxy = _subparser(("models", "update"))._option_string_actions[
        "--generic-proxy"
    ]
    assert "Enable or disable" in models_update_proxy.help

    models_inspect_path = _subparser(("models", "inspect"))._option_string_actions[
        "--local-path"
    ]
    assert "local model path" in models_inspect_path.help
    assert "null" not in models_inspect_path.help
    assert "update" not in models_inspect_path.help

    models_update_path = _subparser(("models", "update"))._option_string_actions[
        "--local-path"
    ]
    assert "or null to clear" in models_update_path.help


def test_gpu_devices_list_preserves_full_id_column_on_80_col_tty(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    tty = _FakeTTY(columns=80)
    devices = [
        {
            "id": f"worker-npu:cann:{idx}",
            "name": f"Ascend-910B3-Very-Long-Accelerator-Model-Name-{idx}",
            "worker_name": "worker-npu-long-hostname.cluster.local",
            "vendor": "ascend",
            "temperature": 33.0,
            "core": {"utilization_rate": 0.0},
            "memory": {"utilization_rate": 98.86},
        }
        for idx in range(8)
    ]
    emit(
        {
            "ok": True,
            "summary": "Listed GPU devices.",
            "data": {"items": devices},
            "meta": {"command": "gpustackctl gpu-devices list"},
        },
        pretty=True,
        stream=tty,
    )
    rendered = tty.getvalue()
    for idx in range(8):
        assert f"worker-npu:cann:{idx}" in rendered
    assert "worker-npu:..." not in rendered
    # Wide non-ID columns still shrink/truncate to keep the table narrow-TTY friendly.
    assert "..." in rendered


def test_restore_plan_pretty_prints_summary_exactly_once():
    stream = StringIO()
    summary = (
        "Generated restoration plan plan-ee8e3b00ee3d; no remote write was performed."
    )
    emit(
        {
            "ok": True,
            "summary": summary,
            "data": {
                "plan_file": "/tmp/restore-plan.json",
                "plan": {
                    "plan_id": "plan-ee8e3b00ee3d",
                    "plan_hash": "abc123",
                    "plan_kind": "restore",
                    "status": "no_changes",
                },
            },
            "meta": {"command": "gpustackctl models restore-plan"},
        },
        pretty=True,
        stream=stream,
    )
    rendered = stream.getvalue()
    assert rendered.count(summary) == 1
    assert "Plan file:\n- path: /tmp/restore-plan.json\n" in rendered
    assert "Reviewed change:\n- plan_id: plan-ee8e3b00ee3d\n" in rendered


def test_root_help_uses_clean_usage_commands_section_and_hides_false_defaults():
    root = build_parser()
    root_text = root.format_help()
    assert root_text.startswith("usage: gpustackctl [options] <command> [args]\n")
    assert "Commands:\n  <command>\n" in root_text
    assert "{configure," not in root_text
    assert "(default: False)" not in root_text
    assert root_text.index("Commands:") < root_text.index("\noptions:")
    assert root_text.index("\noptions:") < root_text.index("Global options:")

    for parser in _all_parsers(root):
        assert "(default: False)" not in parser.format_help(), parser.prog


def test_help_formatter_preserves_non_false_defaults():
    parser = argparse.ArgumentParser(prog="demo", formatter_class=HelpFormatter)
    parser.add_argument("--flag-false", action="store_true", help="False flag.")
    parser.add_argument(
        "--flag-true", action="store_false", default=True, help="True flag."
    )
    parser.add_argument("--mode", default="auto", help="Mode choice.")
    parser.add_argument("--timeout", type=float, default=10.0, help="Timeout value.")
    text = parser.format_help()
    assert "(default: False)" not in text
    assert "(default: True)" in text
    assert "(default: auto)" in text
    assert "(default: 10.0)" in text


def test_nested_parent_help_replaces_brace_subcommand_blocks():
    for path in (
        ("config",),
        ("models", "rollout"),
        ("routes",),
    ):
        text = _subparser(path).format_help()
        expected_prog = "gpustackctl " + " ".join(path)
        assert text.startswith(f"usage: {expected_prog} ["), (path, text[:120])
        assert "[options] <command> [args]" not in text
        assert "<subcommand>" in text
        assert "(default: False)" not in text

    models_text = _subparser(("models",)).format_help()
    assert "<subcommand>" in models_text
    assert "{list,status," not in models_text
    assert "(default: False)" not in models_text

    deploy_text = _subparser(("deploy",)).format_help()
    assert "Staged and assessment commands:\n  <subcommand>\n" in deploy_text
    assert "(default: False)" not in deploy_text


def test_suggest_for_error_handles_angle_bracket_subparser_metavars_and_cli(capsys):
    root = build_parser()
    assert _suggest_for_error(
        "argument <command>: invalid choice: 'statu' (choose from configure, status)",
        root,
    ) == (["status"], True)
    assert _suggest_for_error(
        "argument <command>: invalid choice: 'model-files' (choose from configure, models)",
        root,
    ) == (["models files"], True)
    nested = _suggest_for_error(
        "argument <subcommand>: invalid choice: 'statu' (choose from list, status)",
        _subparser(("models",)),
    )
    assert nested is not None and "status" in nested[0] and nested[1] is True
    assert (
        _suggest_for_error(
            "argument --output/-o: invalid choice: 'lis' (choose from 'json', 'pretty', 'jsonl')",
            _subparser(("models",)),
        )
        is None
    )

    assert main(["staut", "-o", "json"]) == 2
    root_err = json.loads(capsys.readouterr().out)
    assert "did you mean status?" in root_err["summary"]

    assert main(["orgs", "-o", "json"]) == 2
    orgs_err = json.loads(capsys.readouterr().out)
    assert (
        "did you mean config whoami or config check --check-tenant?"
        in orgs_err["summary"]
    )

    assert main(["models", "statu", "-o", "json"]) == 2
    sub_err = json.loads(capsys.readouterr().out)
    assert "did you mean status" in sub_err["summary"]


def test_root_help_and_capabilities_document_exit_codes():
    root_text = build_parser().format_help()
    normalized = " ".join(root_text.split())
    assert "(81 commands)" in normalized
    assert (
        "Exit codes: 0 ok, 1 unknown, 2 usage/validation, 3 config, 4 remote/timeout, 5 plan invalid"
        in normalized
    )
    assert "130 interrupted." in normalized

    from gpustack_ctl.resources.capability_management import local_capabilities

    cli_caps = local_capabilities()["environment"]["capabilities"]["cli"]
    assert cli_caps["exit_codes"]["0"] == "ok"
    assert cli_caps["exit_codes"]["5"] == "plan_invalid"
    assert cli_caps["exit_codes"]["6"] == "user_action_required"
    assert cli_caps["exit_codes"]["130"] == "interrupted"


def test_pruned_commands_are_absent_from_parent_help_and_root_orders_infra_last():
    clusters_text = _subparser(("clusters",)).format_help()
    for removed in ("create", "update", "delete", "set-default", "topology-locations"):
        assert f"\n    {removed} " not in clusters_text
    assert clusters_text.count("Inspect GPUStack Server clusters.") == 1

    workers_text = _subparser(("workers",)).format_help()
    for removed in ("delete", "labels", "label-options", "privatekey"):
        assert f"\n    {removed} " not in workers_text
    assert "\n    update " in workers_text
    assert workers_text.count("Inspect and manage Workers.") == 1

    targets_text = _subparser(("route-targets",)).format_help()
    assert "\n    create " not in targets_text
    for retained in ("list", "get", "update", "set-fallback", "delete"):
        assert f"\n    {retained} " in targets_text

    root_text = build_parser().format_help()
    assert "benchmarks" not in root_text
    commands_section = root_text.split("Commands:\n", 1)[1].split("\noptions:", 1)[0]
    for core_cmd in ("deploy", "models"):
        for infra_cmd in ("clusters", "workers", "gpu-devices", "backends"):
            assert commands_section.index(f"    {core_cmd}") < commands_section.index(
                f"    {infra_cmd}"
            )
