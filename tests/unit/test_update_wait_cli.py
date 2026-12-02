"""Unit and HTTP-CLI tests for `gpustackctl models update --wait`."""

from __future__ import annotations

import argparse
import json
import signal
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import build_parser
from gpustack_ctl.core.errors import UserActionRequiredError, WaitTimeoutError
from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.recovery_workflow_support import invoke


class WaitUpdateService(RuntimeService):
    """Local HTTP service double modeling update persistence and readiness polling."""

    def __init__(
        self,
        *,
        ready_after_poll_gets: int = 0,
        never_ready: bool = False,
        block_on_error: bool = False,
    ) -> None:
        super().__init__()
        self.ready_after_poll_gets = ready_after_poll_gets
        self.never_ready = never_ready
        self.block_on_error = block_on_error
        self.put_seen = False
        self.poll_model_gets = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/models/10" and request.method == "PUT":
            self.calls.append(request)
            body = json.loads(request.content)
            self.model.update(body)
            self.put_seen = True
            if (
                self.never_ready
                or self.block_on_error
                or self.ready_after_poll_gets > 0
            ):
                self.model["ready_replicas"] = 0
                self.targets[0]["state"] = "inactive"
            if self.block_on_error:
                self.model["restart_on_error"] = False
                self.instances = [
                    {
                        **self.instance(20),
                        "state": "error",
                        "state_message": "CUDA out of memory",
                        "restart_count": 0,
                    }
                ]
            return httpx.Response(200, json=self.model)

        if path == "/v2/models/10" and request.method == "GET" and self.put_seen:
            # First GET after PUT is the update readback check; subsequent GETs
            # belong to readiness polling.
            self.poll_model_gets += 1
            if (
                not self.never_ready
                and not self.block_on_error
                and self.poll_model_gets - 1 >= self.ready_after_poll_gets
            ):
                desired = max(1, int(self.model.get("replicas") or 1))
                self.model["ready_replicas"] = desired
                self.instances = [self.instance(20 + n) for n in range(desired)]
                self.targets[0]["state"] = "active"
            self.calls.append(request)
            return httpx.Response(200, json=self.model)

        return super().handler(request)


def test_update_parser_registers_wait_options_and_help():
    parser = build_parser()
    defaults = parser.parse_args(
        ["models", "update", "--id", "10", "--description", "x"]
    )
    assert defaults.wait is False
    assert defaults.wait_timeout == 300.0
    assert defaults.wait_interval == 2.0
    assert defaults.progress is None

    parsed = parser.parse_args(
        [
            "models",
            "update",
            "--id",
            "10",
            "--description",
            "x",
            "--wait",
            "--timeout",
            "45",
            "--wait-interval",
            "1.5",
            "--progress",
            "jsonl",
        ]
    )
    assert parsed.wait is True
    assert parsed.wait_timeout == 45.0
    assert parsed.wait_interval == 1.5
    assert parsed.progress == "jsonl"

    models_parser = next(
        a.choices["models"]
        for a in parser._actions
        if isinstance(a, argparse._SubParsersAction)
    )
    update_leaf = next(
        a.choices["update"]
        for a in models_parser._actions
        if isinstance(a, argparse._SubParsersAction)
    )
    help_text = update_leaf.format_help()
    for token in (
        "Wait for readiness:",
        "--wait",
        "--wait-timeout",
        "--timeout",
        "--wait-interval",
        "--progress",
    ):
        assert token in help_text


def test_update_without_wait_preserves_receipt_and_runs_in_worker_thread():
    service = WaitUpdateService()
    with ThreadPoolExecutor(max_workers=1) as executor:
        code, result, stderr = executor.submit(
            invoke,
            service.client,
            ["models", "update", "--id", "10", "--description", "changed", "--yes"],
        ).result(timeout=5)
    assert code == 0, (result, stderr)
    data = result["data"]
    assert "wait" not in data
    assert data["restart_required"] is True
    assert data["verification"]["runtime"] == "not_checked"
    assert data["next_actions"][0]["command"] == (
        "gpustackctl models status --id 10 --output json"
    )
    assert result["summary"] == "Updated model demo (description)."


@pytest.mark.parametrize(
    ("extra_flags", "expected_reason"),
    [
        (["--replicas", "0"], "wait_requires_positive_replicas"),
        (["--patch-json", '{"replicas": 0}'], "wait_requires_positive_replicas"),
        (["--description", "x", "--wait-timeout", "-1"], None),
        (["--description", "x", "--wait-interval", "0"], None),
    ],
)
def test_update_wait_rejects_invalid_inputs_before_remote_calls(
    extra_flags, expected_reason
):
    service = WaitUpdateService()
    code, result, _ = invoke(
        service.client,
        ["models", "update", "--id", "10", *extra_flags, "--wait", "--yes"],
    )
    assert code == 2, result
    assert result["ok"] is False
    assert result["errors"][0]["code"] == "validation_error"
    if expected_reason is not None:
        assert result["errors"][0]["details"]["reason"] == expected_reason
    assert service.calls == []


def test_update_wait_rejects_unavailable_read_deadline_runtime_before_remote_calls():
    service = WaitUpdateService()
    with ThreadPoolExecutor(max_workers=1) as executor:
        code, result, _ = executor.submit(
            invoke,
            service.client,
            ["models", "update", "--id", "10", "--description", "x", "--wait", "--yes"],
        ).result(timeout=5)
    assert code == 1, result
    assert result["errors"][0]["code"] == "dependency_error"
    assert result["errors"][0]["details"]["reason"] == "read_deadline_unavailable"
    assert service.calls == []

    old_handler = signal.getsignal(signal.SIGALRM)
    signal.setitimer(signal.ITIMER_REAL, 30)
    try:
        code, result, _ = invoke(
            service.client,
            ["models", "update", "--id", "10", "--description", "x", "--wait", "--yes"],
        )
        assert code == 1, result
        assert result["errors"][0]["details"]["reason"] == "read_deadline_timer_in_use"
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 25
        assert signal.getsignal(signal.SIGALRM) == old_handler
        assert service.calls == []
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def test_update_wait_rejects_zero_replicas_after_write_and_retains_receipt():
    service = WaitUpdateService()
    service.model["replicas"] = 0
    service.model["ready_replicas"] = 0
    code, result, _ = invoke(
        service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--description",
            "saved-while-stopped",
            "--wait",
            "--yes",
        ],
    )
    assert code == 2, result
    assert result["ok"] is False
    assert result["errors"][0]["code"] == "validation_error"
    details = result["errors"][0]["details"]
    assert details["reason"] == "wait_requires_positive_replicas"
    assert details["request_outcome"] == "succeeded"
    assert details["write_performed"] is True
    assert result["data"]["request_outcome"] == "succeeded"
    assert result["data"]["model_after"]["description"] == "saved-while-stopped"
    assert len([r for r in service.calls if r.method == "PUT"]) == 1


@pytest.mark.parametrize(
    "selector_flags",
    [["--id", "10"], ["--route", "demo"]],
)
def test_update_wait_polls_until_ready_and_preserves_runtime_boundary(selector_flags):
    service = WaitUpdateService(ready_after_poll_gets=2)
    code, result, stderr = invoke(
        service.client,
        [
            "models",
            "update",
            *selector_flags,
            "--replicas",
            "2",
            "--wait",
            "--wait-timeout",
            "5",
            "--wait-interval",
            "0.001",
            "--progress",
            "jsonl",
            "--yes",
        ],
    )
    assert code == 0, (result, stderr)
    data = result["data"]
    assert data["request_outcome"] == "succeeded"
    assert data["model_after"]["replicas"] == 2
    assert data["verification"]["configuration"] == "matched"
    assert data["verification"]["runtime"] == "not_checked"
    assert data["restart_required"] is True
    assert data["wait"]["requested"] is True
    assert data["wait"]["ready"] is True
    readiness = data["wait"]["readiness"]
    assert readiness["wait"]["completed"] is True
    assert readiness["wait"]["attempts"] >= 2
    assert readiness["model"]["ready_replicas"] == 2
    assert "runtime activation is not verified" in result["summary"]
    assert "observed readiness" in result["summary"]
    progress_events = [json.loads(line) for line in stderr.splitlines() if line.strip()]
    assert any(event["type"] == "progress" for event in progress_events)


@pytest.mark.parametrize("mode", ["timeout", "blocked", "interrupt"])
def test_update_wait_failure_retains_write_receipt_and_readiness_phase(mode):
    if mode == "timeout":
        service = WaitUpdateService(never_ready=True)
        patch_ctx = patch(
            "gpustack_ctl.commands.models.wait_for_existing_model_readiness",
            side_effect=WaitTimeoutError(
                "Timed out waiting for readiness.",
                details={
                    "reason": "wait_timeout",
                    "diagnostics": {"status": "available"},
                },
            ),
        )
    elif mode == "blocked":
        service = WaitUpdateService(block_on_error=True)
        patch_ctx = patch(
            "gpustack_ctl.commands.models.wait_for_existing_model_readiness",
            side_effect=UserActionRequiredError(
                "Readiness is blocked.",
                details={"reason": "readiness_blocked"},
            ),
        )
    else:
        service = WaitUpdateService(never_ready=True)
        patch_ctx = patch(
            "gpustack_ctl.commands.models.wait_for_existing_model_readiness",
            side_effect=KeyboardInterrupt,
        )

    with patch_ctx:
        code, result, _ = invoke(
            service.client,
            [
                "models",
                "update",
                "--id",
                "10",
                "--description",
                "persisted-before-wait-failure",
                "--wait",
                "--yes",
            ],
        )

    assert code == 6, result
    assert result["ok"] is False
    assert result["data"]["request_outcome"] == "succeeded"
    assert result["data"]["model_after"]["description"] == (
        "persisted-before-wait-failure"
    )
    assert result["data"]["wait"] == {"requested": True, "ready": False}
    err = result["errors"][0]
    details = err["details"]
    assert details["request_outcome"] == "succeeded"
    assert details["write_performed"] is True
    assert details["phase"] == "readiness"
    if mode == "timeout":
        assert err["code"] == "wait_timeout"
        assert details["diagnostics"] == {"status": "available"}
    elif mode == "blocked":
        assert err["code"] == "user_action_required"
        assert details["reason"] == "readiness_blocked"
    else:
        assert err["code"] == "user_action_required"
        assert details["reason"] == "wait_interrupted"
        actions = result["meta"]["follow_up"]["actions"]
        assert all(action["effect"] == "read" for action in actions)
        assert any("models status" in action["command"] for action in actions)


def test_update_wait_real_timeout_and_blocked_without_mock_retain_diagnostics():
    timeout_service = WaitUpdateService(never_ready=True)
    code, result, _ = invoke(
        timeout_service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--description",
            "real-timeout-receipt",
            "--wait",
            "--wait-timeout",
            "0.01",
            "--wait-interval",
            "0.001",
            "--yes",
        ],
    )
    assert code == 6, result
    assert result["errors"][0]["code"] == "wait_timeout"
    assert result["errors"][0]["details"]["phase"] == "readiness"
    assert result["errors"][0]["details"]["write_performed"] is True
    assert result["errors"][0]["details"]["request_outcome"] == "succeeded"
    assert result["data"]["wait"] == {"requested": True, "ready": False}
    assert result["data"]["model_after"]["description"] == "real-timeout-receipt"

    blocked_service = WaitUpdateService(block_on_error=True)
    code, blocked_result, _ = invoke(
        blocked_service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--description",
            "real-blocked-receipt",
            "--wait",
            "--wait-timeout",
            "5",
            "--wait-interval",
            "0.001",
            "--yes",
        ],
    )
    assert code == 6, blocked_result
    assert blocked_result["errors"][0]["code"] == "user_action_required"
    assert blocked_result["errors"][0]["details"]["reason"] == "readiness_blocked"
    assert blocked_result["errors"][0]["details"]["phase"] == "readiness"
    assert blocked_result["errors"][0]["details"]["write_performed"] is True
    assert blocked_result["errors"][0]["details"]["request_outcome"] == "succeeded"
    assert blocked_result["data"]["wait"] == {"requested": True, "ready": False}
    assert blocked_result["data"]["model_after"]["description"] == (
        "real-blocked-receipt"
    )


@pytest.mark.slow
def test_update_wait_crosses_subprocess_and_http(tmp_path):
    service = WaitUpdateService(ready_after_poll_gets=1)
    with http_cli(tmp_path, service) as (_, cli, _):
        ready = cli(
            "models",
            "update",
            "--id",
            "10",
            "--replicas",
            "2",
            "--wait",
            "--wait-timeout",
            "5",
            "--wait-interval",
            "0.005",
            "--yes",
        )
    assert ready["data"]["wait"]["requested"] is True
    assert ready["data"]["wait"]["ready"] is True
    assert ready["data"]["wait"]["readiness"]["model"]["ready_replicas"] == 2
    assert ready["data"]["verification"]["runtime"] == "not_checked"
    assert ready["data"]["restart_required"] is True
    assert len([r for r in service.wire_calls if r.method == "PUT"]) == 1

    timeout_service = WaitUpdateService(never_ready=True)
    with http_cli(tmp_path, timeout_service) as (_, cli, _):
        timed_out = cli(
            "models",
            "update",
            "--id",
            "10",
            "--description",
            "subprocess-timeout",
            "--wait",
            "--wait-timeout",
            "0.01",
            "--wait-interval",
            "0.001",
            "--yes",
            expected=6,
        )
    assert timed_out["errors"][0]["code"] == "wait_timeout"
    assert timed_out["errors"][0]["details"]["request_outcome"] == "succeeded"
    assert timed_out["errors"][0]["details"]["write_performed"] is True
    assert timed_out["errors"][0]["details"]["phase"] == "readiness"
    assert timed_out["data"]["wait"] == {"requested": True, "ready": False}
    assert timed_out["data"]["model_after"]["description"] == "subprocess-timeout"
