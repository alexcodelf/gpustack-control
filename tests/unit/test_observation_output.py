from __future__ import annotations

import json
import os
import pty
import select
import time
from io import StringIO
from unittest.mock import patch

import pytest

from gpustack_ctl.core.errors import APIError
from gpustack_ctl.deploy.wait_progress import build_wait_progress_entry
from gpustack_ctl.models.observation_output import WaitProgress

pytestmark = pytest.mark.slow


def snapshot(percent=10, elapsed=0, phase="downloading"):
    return {
        "phase": phase,
        "elapsed_seconds": elapsed,
        "download_progress": percent,
        "ready_replicas": 0,
        "expected_replicas": 1,
        "identity": {"model_id": 42},
    }


def test_json_default_is_quiet_but_explicit_progress_streams():
    stderr = StringIO()
    with WaitProgress(None, pretty=False, stream=stderr) as display:
        display(snapshot())
    assert stderr.getvalue() == ""
    with WaitProgress("jsonl", pretty=False, stream=stderr) as display:
        display(snapshot())
        display(snapshot(100, 10, "ready"))
    events = [json.loads(line) for line in stderr.getvalue().splitlines()]
    assert [e["sequence"] for e in events] == [1, 2]
    assert events[0]["identity"]["model_id"] == 42
    assert events[-1]["data"]["phase"] == "ready"


def test_plain_throttles_percentages_and_emits_heartbeat_and_phase_change():
    stderr = StringIO()
    with WaitProgress(None, pretty=True, stream=stderr) as display:
        for item in [
            snapshot(10, 0),
            snapshot(11, 2),
            snapshot(15, 4),
            snapshot(15, 32),
            snapshot(15, 34),
            snapshot(100, 35, "starting"),
        ]:
            display(item)
    lines = stderr.getvalue().splitlines()
    assert len(lines) == 4
    assert "10.00%" in lines[0] and "15.00%" in lines[1]
    assert "elapsed 34s" in lines[2] and "starting" in lines[3]
    assert "\x1b" not in stderr.getvalue()


@pytest.mark.parametrize("read_size", [1, 65536])
def test_tty_restores_cursor_after_failure(read_size):
    master, slave = pty.openpty()
    try:
        with (
            os.fdopen(slave, "w", buffering=1) as stream,
            patch.dict(os.environ, {"TERM": "xterm"}),
        ):
            with (
                pytest.raises(APIError, match="test failure"),
                WaitProgress("auto", pretty=True, stream=stream) as display,
            ):
                display(snapshot())
                display(snapshot(20, 2))
                raise APIError("test failure")
            # Keep the slave open: closing it can discard unread output on macOS.
            marker = b"progress-output-complete"
            stream.write(marker.decode())
            stream.flush()
            captured = bytearray()
            deadline = time.monotonic() + 5
            while marker not in captured:
                remaining = max(0, deadline - time.monotonic())
                assert select.select([master], [], [], remaining)[0], (
                    "Timed out reading progress output from PTY"
                )
                captured.extend(os.read(master, read_size))
        output = captured.decode()
        assert "\x1b[2K" in output
        assert output.count("Logs:") == 1
        assert "\x1b[?25h" in output
        assert "test failure" not in output
    finally:
        os.close(master)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 101, True, "nan"])
def test_unusable_download_progress_is_not_serialized(value):
    entry = build_wait_progress_entry(
        attempt=1,
        elapsed_seconds=0,
        next_check_seconds=2,
        model={"state": "downloading", "download_progress": value},
        expected_replicas=1,
        model_ready=False,
        route_ready=False,
        route_lookup_observed=True,
        route_info={},
    )
    assert "download_progress" not in entry
    json.dumps(entry, allow_nan=False)


def test_error_phase_wins_over_incomplete_download():
    entry = build_wait_progress_entry(
        attempt=1,
        elapsed_seconds=0,
        next_check_seconds=2,
        model={"state": "error", "download_progress": 40},
        expected_replicas=1,
        model_ready=False,
        route_ready=False,
        route_lookup_observed=True,
        route_info={},
    )
    assert entry["phase"] == "blocked"


def test_group_model_progress_shows_role_totals_not_model_switch():
    model = {
        "id": 1,
        "name": "pd-group",
        "state": "running",
        "replicas": 1,
        "ready_replicas": 1,
        "roles": [{"name": "prefill"}, {"name": "decode"}],
        "role_status": {
            "prefill": {"ready": 2, "desired": 2, "draining": 0},
            "decode": {"ready": 0, "desired": 3, "draining": 0},
        },
    }
    entry = build_wait_progress_entry(
        attempt=1,
        elapsed_seconds=0,
        next_check_seconds=2,
        model=model,
        expected_replicas=1,
        model_ready=False,
        route_ready=False,
        route_lookup_observed=True,
        route_info={},
    )
    assert entry["ready_replicas"] == 2
    assert entry["expected_replicas"] == 5
    assert entry["replicas"] == 1


@pytest.mark.parametrize(
    "role_status",
    [
        {"prefill": {"ready": 2, "desired": 2}},
        {
            "prefill": {"ready": 2, "desired": 2},
            "decode": {"ready": 0, "desired": True},
        },
        {
            "prefill": {"ready": 2, "desired": 2},
            "decode": {"ready": -1, "desired": 3},
        },
    ],
)
def test_group_progress_keeps_model_counts_when_role_evidence_is_incomplete(
    role_status,
):
    model = {
        "replicas": 1,
        "ready_replicas": 1,
        "roles": [{"name": "prefill"}, {"name": "decode"}],
        "role_status": role_status,
    }
    entry = build_wait_progress_entry(
        attempt=1,
        elapsed_seconds=0,
        next_check_seconds=2,
        model=model,
        expected_replicas=1,
        model_ready=False,
        route_ready=False,
        route_lookup_observed=True,
        route_info={},
    )
    assert entry["ready_replicas"] == 1
    assert entry["expected_replicas"] == 1


def test_ordinary_progress_keeps_pinned_expected_replicas_when_model_drifts():
    entry = build_wait_progress_entry(
        attempt=1,
        elapsed_seconds=0,
        next_check_seconds=2,
        model={"replicas": 3, "ready_replicas": 1},
        expected_replicas=2,
        model_ready=False,
        route_ready=False,
        route_lookup_observed=True,
        route_info={},
    )
    assert entry["ready_replicas"] == 1
    assert entry["expected_replicas"] == 2
    assert entry["replicas"] == 3


def test_group_model_all_failed_instances_block_the_wait_immediately():
    from gpustack_ctl.deploy.readiness_observation import (
        instances_failed_without_restart,
    )

    model = {
        "restart_on_error": False,
        "replicas": 1,
        "ready_replicas": 0,
        "roles": [{"name": "router"}, {"name": "prefill"}, {"name": "decode"}],
        "role_status": {
            "router": {"ready": 0, "desired": 1, "draining": 0},
            "prefill": {"ready": 0, "desired": 2, "draining": 0},
            "decode": {"ready": 0, "desired": 2, "draining": 0},
        },
    }
    instances = [{"id": n, "state": "error"} for n in range(1, 6)]
    assert instances_failed_without_restart(model, instances) is True
    assert instances_failed_without_restart(model, instances[:4]) is False

    for role in ("router", "prefill", "decode"):
        incomplete = {**model, "role_status": dict(model["role_status"])}
        incomplete["role_status"].pop(role)
        assert instances_failed_without_restart(incomplete, instances) is False

    invalid = {
        **model,
        "role_status": {
            **model["role_status"],
            "router": {"ready": 0, "desired": -1},
        },
    }
    assert instances_failed_without_restart(invalid, instances) is False


def test_stale_progress_is_labelled_even_when_percentage_is_unchanged():
    stream = StringIO()
    with WaitProgress("plain", pretty=True, stream=stream) as display:
        display(snapshot())
        display(
            {
                **snapshot(10, 2),
                "observation_stale": True,
                "last_observed_at": "2026-09-18T10:00:00Z",
            }
        )
    assert "status update failed" in stream.getvalue()
    assert "2026-09-18T10:00:00Z" in stream.getvalue()


def test_instance_only_download_changes_are_visible_in_plain_output():
    stream = StringIO()
    with WaitProgress("plain", pretty=True, stream=stream) as display:
        for percent in (10, 12, 15):
            display(
                {
                    **snapshot(None, percent),
                    "instances": [
                        {"id": 7, "state": "downloading", "download_progress": percent}
                    ],
                }
            )
    assert "instance 7: downloading 10.00%" in stream.getvalue()
    assert "instance 7: downloading 15.00%" in stream.getvalue()
    assert "12.00%" not in stream.getvalue()


@pytest.mark.parametrize("progress", [None, "jsonl"])
def test_apply_cli_keeps_final_json_separate_from_progress(progress):
    from gpustack_ctl.cli import main
    from tests.unit.test_deploy_apply import FakeClient, _build_plan

    client = FakeClient(ready_after_model_gets=1)
    stdout, stderr = StringIO(), StringIO()
    args = [
        "deploy",
        "apply",
        "--plan-json",
        json.dumps(_build_plan()),
        "--confirm",
        "--wait",
        "--wait-timeout",
        "5",
        "--wait-interval",
        "0.001",
        "--output",
        "json",
    ]
    if progress:
        args.extend(["--progress", progress])
    with (
        patch.dict(
            os.environ,
            {"GPUSTACK_URL": "http://gpu.example", "GPUSTACK_API_KEY": "test"},
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=client),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ):
        assert main(args) == 0
    result = json.loads(stdout.getvalue())
    assert result["ok"] and result["data"]["wait"]["completed"]
    if progress:
        events = [json.loads(line) for line in stderr.getvalue().splitlines()]
        assert events[-1]["data"]["phase"] == "ready"
        assert events[-1]["identity"]["model_id"] == result["data"]["model"]["id"]
        assert events[-1]["identity"]["server_url"] == "http://gpu.example"
    else:
        assert stderr.getvalue() == ""


def test_non_deploy_wait_progress_callers_pass_command_specific_labels(tmp_path):
    from argparse import Namespace
    from types import SimpleNamespace

    from gpustack_ctl.commands import models as models_cmd
    from gpustack_ctl.commands import rollouts as rollouts_cmd
    from gpustack_ctl.core.config import Settings

    progress_entry = {
        "phase": "waiting",
        "elapsed_seconds": 1.0,
        "ready_replicas": 0,
        "expected_replicas": 1,
        "identity": {"model_id": 10},
    }
    settings = Settings("http://gpu.example", "secret", "1")
    ctx = SimpleNamespace(
        settings=settings,
        pretty=True,
        client_builder=lambda _settings: object(),
    )

    def _emit_and_return(result):
        def _inner(*_args, **kwargs):
            kwargs["progress_callback"](progress_entry)
            return result

        return _inner

    # 1. models wait -> [wait]
    wait_stderr = StringIO()
    with (
        patch("sys.stderr", wait_stderr),
        patch(
            "gpustack_ctl.commands.models.resolve_model_selector",
            return_value=({"id": 10, "name": "demo", "replicas": 1}, []),
        ),
        patch(
            "gpustack_ctl.commands.models.wait_for_existing_model_readiness",
            side_effect=_emit_and_return(
                (
                    {
                        "model": {"id": 10, "name": "demo"},
                        "wait": {"completed": True},
                    },
                    [],
                )
            ),
        ),
    ):
        models_cmd.handle_wait(
            Namespace(
                id=10,
                name=None,
                route=None,
                target=None,
                wait_timeout=30.0,
                wait_interval=1.0,
                progress="plain",
            ),
            ctx,
        )
    assert "[wait] waiting" in wait_stderr.getvalue()
    assert "[deploy]" not in wait_stderr.getvalue()

    # 2. models restart -> [restart]
    restart_stderr = StringIO()
    with (
        patch("sys.stderr", restart_stderr),
        patch(
            "gpustack_ctl.commands.models.restart_model",
            side_effect=_emit_and_return(
                (
                    {
                        "restart": {
                            "mode": "native",
                            "model_id": 10,
                            "model_name": "demo",
                            "response": {"restarted": True},
                        }
                    },
                    [],
                )
            ),
        ),
    ):
        models_cmd.handle_restart(
            Namespace(
                id=10,
                name=None,
                route=None,
                target=None,
                wait_timeout=30.0,
                wait_interval=1.0,
                progress="plain",
                result_file=None,
            ),
            ctx,
        )
    assert "[restart] waiting" in restart_stderr.getvalue()
    assert "[deploy]" not in restart_stderr.getvalue()

    # 3. models restore-verify -> [restore]
    restore_stderr = StringIO()
    with (
        patch("sys.stderr", restore_stderr),
        patch(
            "gpustack_ctl.commands.models.load_plan_and_receipt",
            return_value=({"plan_id": "plan-1"}, {"phase": "written"}),
        ),
        patch(
            "gpustack_ctl.commands.models.load_inference_key",
            return_value=("gsk_scoped", "file"),
        ),
        patch(
            "gpustack_ctl.models.restoration_verification.verify_restoration",
            side_effect=_emit_and_return(({"restore_success": True}, [])),
        ),
    ):
        models_cmd.handle_restore_verify(
            Namespace(
                plan_file="plan.json",
                apply_result_file="receipt.json",
                receipt_file=None,
                api_key_stdin=False,
                api_key_file="key.txt",
                wait_timeout=30.0,
                wait_interval=1.0,
                smoke_timeout=10.0,
                smoke_max_tokens=16,
                rollout_file=None,
                result_file=None,
                progress="plain",
            ),
            ctx,
        )
    assert "[restore] waiting" in restore_stderr.getvalue()
    assert "[deploy]" not in restore_stderr.getvalue()

    # 4. models rollout apply -> [rollout]
    rollout_stderr = StringIO()
    with (
        patch("sys.stderr", rollout_stderr),
        patch(
            "gpustack_ctl.commands.rollouts.load_rollout_record",
            return_value={"spec": {"purpose": "recovery"}},
        ),
        patch(
            "gpustack_ctl.commands.rollouts.execute_rollout",
            side_effect=_emit_and_return({"status": "completed"}),
        ),
    ):
        rollouts_cmd.handle_apply(
            Namespace(
                rollout_file=str(tmp_path / "rollout.json"),
                confirm=True,
                allow_downtime=True,
                observation_only=False,
                api_key_file=None,
                api_key_stdin=False,
                wait_timeout=30.0,
                wait_interval=1.0,
                smoke_timeout=10.0,
                progress="plain",
            ),
            ctx,
        )
    assert "[rollout] waiting" in rollout_stderr.getvalue()
    assert "[deploy]" not in rollout_stderr.getvalue()

    # 5. models runtime verify -> [verify]
    verify_stderr = StringIO()
    with (
        patch("sys.stderr", verify_stderr),
        patch(
            "gpustack_ctl.commands.rollouts.load_plan_and_receipt",
            return_value=({"plan_id": "plan-1"}, {"phase": "written"}),
        ),
        patch(
            "gpustack_ctl.commands.rollouts._key",
            return_value="gsk_scoped",
        ),
        patch(
            "gpustack_ctl.commands.rollouts.verify_restoration",
            side_effect=_emit_and_return(({"runtime_success": True}, [])),
        ),
    ):
        rollouts_cmd.handle_verify(
            Namespace(
                plan_file="plan.json",
                apply_result_file="receipt.json",
                receipt_file=None,
                rollout_file=None,
                result_file=None,
                api_key_file="key.txt",
                api_key_stdin=False,
                wait_timeout=30.0,
                wait_interval=1.0,
                smoke_timeout=10.0,
                smoke_max_tokens=16,
                progress="plain",
            ),
            ctx,
        )
    assert "[verify] waiting" in verify_stderr.getvalue()
    assert "[deploy]" not in verify_stderr.getvalue()
