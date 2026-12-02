"""Readiness, deadline and failure evidence regression coverage."""

from __future__ import annotations

import signal
import time
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.core.errors import UserActionRequiredError, WaitTimeoutError
from gpustack_ctl.core.read_deadline import ReadDeadlineExpired, bounded_read
from gpustack_ctl.deploy.deployment_readiness import (
    ReadinessWaitResult,
    wait_for_deployment_readiness,
)
from gpustack_ctl.output import print_pretty, render_error
from tests.unit.test_log_follow import make_client


def wait_for(client, model, *, timeout=1, progress=None, expected_replicas=1):
    return wait_for_deployment_readiness(
        client,
        initial_model=model,
        model_id=42,
        expected_replicas=expected_replicas,
        default_route_name="demo",
        timeout_seconds=timeout,
        interval_seconds=0.01,
        progress_callback=progress,
    )


def route(ready=False):
    return (
        {
            "name": "demo",
            "target_count": 1,
            "ready_target_count": int(ready),
            "targets": [],
        },
        None,
        True,
    )


def test_ready_does_not_block_on_optional_instance_read():
    model = {"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1}
    with (
        patch(
            "gpustack_ctl.deploy.deployment_readiness.lookup_route_info",
            return_value=route(True),
        ),
        patch(
            "gpustack_ctl.deploy.deployment_readiness.list_model_instances",
            side_effect=AssertionError("unnecessary I/O"),
        ),
    ):
        result = wait_for(object(), model)
    assert result.wait["completed"] is True


@pytest.mark.parametrize("model_type", [dict, SimpleNamespace])
def test_ready_result_preserves_observations_warnings_and_progress(model_type):
    model = model_type(
        id=42,
        name="demo",
        replicas=1,
        ready_replicas=1,
        server_only_field={"future_setting": True},
    )
    route_info, _, _ = route(True)
    warning = {"code": "route_warning", "message": "Observed route warning."}
    events = []
    with (
        patch(
            "gpustack_ctl.deploy.deployment_readiness.lookup_route_info",
            return_value=(route_info, warning, True),
        ),
        patch(
            "gpustack_ctl.deploy.deployment_readiness.list_model_instances",
            side_effect=AssertionError("unnecessary I/O"),
        ),
    ):
        result = wait_for(object(), model, progress=events.append)

    assert isinstance(result, ReadinessWaitResult)
    assert result.model is model
    assert result.route is route_info
    assert result.warnings == [warning]
    assert result.wait["requested"] is True
    assert result.wait["completed"] is True
    assert result.wait["attempts"] == 1
    assert result.wait["model_ready"] is True
    assert result.wait["route_ready"] is True
    assert result.wait["route_lookup_observed"] is True
    assert len(result.progress) == len(events) == 1
    assert result.progress[0] is events[0]
    assert result.progress[0]["phase"] == "ready"


@pytest.mark.parametrize("restart", [False, True, None])
def test_failed_instances_require_explicit_no_restart_before_early_exit(restart):
    client, _ = make_client(
        lambda request: httpx.Response(200, text="Fatal: invalid model configuration")
    )
    model = {
        "id": 42,
        "name": "demo",
        "replicas": 1,
        "ready_replicas": 0,
        "restart_on_error": restart,
    }
    client.models.items = [model]
    client.model_instances.items = [
        {
            "id": 7,
            "model_id": 42,
            "worker_id": 12,
            "state": "error",
            "state_message": "invalid model configuration",
        }
    ]
    progress = []
    with patch(
        "gpustack_ctl.deploy.deployment_readiness.lookup_route_info",
        return_value=route(),
    ):
        if restart is False:
            with patch(
                "gpustack_ctl.deploy.deployment_readiness.sleep",
                side_effect=AssertionError("must fail before polling"),
            ):
                with pytest.raises(UserActionRequiredError) as caught:
                    wait_for(client, model, progress=progress.append)
            assert caught.value.details["reason"] == "readiness_blocked"
            assert progress[0]["phase"] == "blocked"
            assert "Fatal" in caught.value.details["diagnostics"]["logs"]["text"]
        else:
            with pytest.raises(WaitTimeoutError):
                wait_for(client, model, timeout=0)


@pytest.mark.parametrize(
    "replicas,ready_replicas,instance_count",
    [(2, 0, 1), (1, 0, 2), (None, 0, 1), (1, None, 1)],
)
def test_terminal_failure_requires_complete_replica_evidence(
    replicas, ready_replicas, instance_count
):
    client, _ = make_client(lambda request: httpx.Response(403))
    model = {
        "id": 42,
        "name": "demo",
        "replicas": replicas,
        "ready_replicas": ready_replicas,
        "restart_on_error": False,
    }
    client.models.items = [model]
    client.model_instances.items = [
        {"id": index + 1, "model_id": 42, "state": "error"}
        for index in range(instance_count)
    ]
    progress = []
    with patch(
        "gpustack_ctl.deploy.deployment_readiness.lookup_route_info",
        return_value=route(),
    ):
        with pytest.raises(WaitTimeoutError):
            wait_for(client, model, timeout=0, progress=progress.append)
    assert progress[0]["phase"] != "blocked"


@pytest.mark.parametrize(
    "restart,replicas,ready_replicas,states",
    [
        pytest.param(True, 1, 0, ["error"], id="restart_enabled"),
        pytest.param(None, 1, 0, ["error"], id="restart_unknown"),
        pytest.param(False, 1, 0, ["starting"], id="starting"),
        pytest.param(False, 2, 0, ["error", "starting"], id="mixed"),
        pytest.param(False, 1, 0, [], id="missing"),
        pytest.param(False, 2, 0, ["error"], id="incomplete"),
        pytest.param(False, 1, 0, ["error", "error"], id="excess"),
        pytest.param(False, None, 0, ["error"], id="replicas_unknown"),
        pytest.param(False, 1, None, ["error"], id="ready_unknown"),
    ],
)
def test_wait_continues_until_recoverable_failure_becomes_ready(
    restart, replicas, ready_replicas, states
):
    client, requests = make_client(lambda request: httpx.Response(403))
    http = client.http_client.get_httpx_client()
    client.models.get = lambda item_id, use_cache=False: http.get(
        f"models/{item_id}"
    ).json()
    model = {
        "id": 42,
        "name": "demo",
        "replicas": replicas,
        "ready_replicas": ready_replicas,
        "restart_on_error": restart,
    }
    client.models.items = [model]
    client.model_instances.items = [
        {"id": index + 1, "model_id": 42, "state": state}
        for index, state in enumerate(states)
    ]
    expected_replicas = replicas or 1
    progress = []

    def recover(seconds):
        model.update(replicas=expected_replicas, ready_replicas=expected_replicas)
        client.model_instances.items = [
            {"id": index + 1, "model_id": 42, "state": "running"}
            for index in range(expected_replicas)
        ]

    with (
        http,
        patch(
            "gpustack_ctl.deploy.deployment_readiness.lookup_route_info",
            return_value=route(True),
        ),
        patch("gpustack_ctl.deploy.deployment_readiness.sleep", side_effect=recover),
    ):
        result = wait_for(
            client, model, progress=progress.append, expected_replicas=expected_replicas
        )

    assert result.wait["completed"] is True
    assert result.wait["attempts"] == 2
    assert [entry["model_ready"] for entry in progress] == [False, True]
    assert progress[0]["phase"] != "blocked"
    assert progress[-1]["phase"] == "ready"
    assert result.model["ready_replicas"] == expected_replicas
    assert sum(request.url.path == "/v2/models/42" for request in requests) == 1
    assert all(request.method == "GET" for request in requests)


def test_slow_observation_is_interrupted_and_timer_is_restored():
    model = {"id": 42, "replicas": 1, "ready_replicas": 0}
    original_handler = signal.getsignal(signal.SIGALRM)
    unavailable = {"status": "unavailable", "reason": {"code": "not_observed"}}
    started = time.monotonic()
    with (
        patch(
            "gpustack_ctl.deploy.deployment_readiness.lookup_route_info",
            return_value=route(),
        ),
        patch(
            "gpustack_ctl.deploy.deployment_readiness.list_model_instances",
            side_effect=lambda *args: time.sleep(1),
        ),
        patch(
            "gpustack_ctl.deploy.deployment_readiness._collect_wait_timeout_diagnostics",
            return_value=unavailable,
        ),
    ):
        with pytest.raises(WaitTimeoutError) as caught:
            wait_for(object(), model, timeout=0.03)
    assert time.monotonic() - started < 0.4
    assert caught.value.details["wait"]["attempts"] == 1
    assert caught.value.details["progress"][0]["elapsed_seconds"] >= 0.02
    assert caught.value.details["progress"][0]["observation_stale"]
    assert signal.getsignal(signal.SIGALRM) == original_handler
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_final_diagnostics_cannot_hide_or_indefinitely_delay_timeout():
    model = {"id": 42, "replicas": 1, "ready_replicas": 0}
    started = time.monotonic()
    with (
        patch(
            "gpustack_ctl.deploy.deployment_readiness.lookup_route_info",
            return_value=route(),
        ),
        patch(
            "gpustack_ctl.deploy.deployment_readiness.list_model_instances",
            return_value=[],
        ),
        patch(
            "gpustack_ctl.deploy.deployment_readiness.DIAGNOSTIC_TIMEOUT_SECONDS", 0.03
        ),
        patch(
            "gpustack_ctl.deploy.deployment_readiness._collect_wait_timeout_diagnostics",
            side_effect=lambda *a, **kw: time.sleep(1),
        ),
    ):
        with pytest.raises(WaitTimeoutError) as caught:
            wait_for(object(), model, timeout=0)
    assert time.monotonic() - started < 0.4
    assert caught.value.code == "wait_timeout"
    assert caught.value.details["diagnostics"]["reason"]["code"] == "diagnostic_timeout"


def test_deadline_does_not_run_expired_work_and_releases_on_error():
    with pytest.raises(ReadDeadlineExpired):
        bounded_read(0, lambda: pytest.fail("expired work must not run"))
    handler = signal.getsignal(signal.SIGALRM)
    with pytest.raises(ValueError):
        bounded_read(1, lambda: (_ for _ in ()).throw(ValueError("invalid")))
    assert signal.getsignal(signal.SIGALRM) == handler
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_final_log_failure_preserves_failed_instance_evidence():
    client, _ = make_client(lambda request: httpx.Response(403))
    model = {"id": 42, "replicas": 1, "ready_replicas": 0, "restart_on_error": False}
    client.models.items = [model]
    client.model_instances.items = [
        {
            "id": 7,
            "model_id": 42,
            "worker_id": 12,
            "state": "error",
            "state_message": "invalid configuration",
        }
    ]
    with patch(
        "gpustack_ctl.deploy.deployment_readiness.lookup_route_info",
        return_value=route(),
    ):
        with pytest.raises(UserActionRequiredError) as caught:
            wait_for(client, model)
    diagnostic = caught.value.details["diagnostics"]
    assert diagnostic["selected_instance"]["id"] == 7
    assert diagnostic["selected_instance"]["state_message"] == "invalid configuration"
    assert diagnostic["logs"]["status"] == "unavailable"
    assert caught.value.details["reason"] == "readiness_blocked"


def test_deadline_refuses_to_replace_an_existing_timer():
    from gpustack_ctl.core.errors import DependencyError

    handler = signal.getsignal(signal.SIGALRM)
    signal.setitimer(signal.ITIMER_REAL, 30)
    try:
        with pytest.raises(DependencyError) as caught:
            bounded_read(1, lambda: pytest.fail("must not replace the timer"))
        assert caught.value.details["reason"] == "read_deadline_timer_in_use"
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 25
        assert signal.getsignal(signal.SIGALRM) == handler
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def test_real_http_trickle_cannot_exceed_total_read_budget():
    from contextlib import suppress
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                for _ in range(100):
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.01)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        with httpx.Client(trust_env=False, timeout=0.2) as client:
            started = time.monotonic()
            with pytest.raises(ReadDeadlineExpired):
                bounded_read(
                    0.06, lambda: client.get(f"http://127.0.0.1:{server.server_port}/")
                )
            assert time.monotonic() - started < 0.4
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_blocking_diagnostics_keep_the_same_log_instance():
    from gpustack_ctl.deploy.deployment_readiness import _final_diagnostics
    from gpustack_ctl.models.model_observation import ModelObservation

    client, requests = make_client(
        lambda request: httpx.Response(200, text="source-seven")
    )
    model = {"id": 42, "replicas": 1, "ready_replicas": 0}
    instances = [
        {"id": 7, "model_id": 42, "state": "pending", "worker_id": 12},
        {"id": 8, "model_id": 42, "state": "error", "worker_id": 12},
    ]
    existing = {
        "status": "available",
        "selected_instance": instances[0],
        "analysis": {},
    }
    result, _ = _final_diagnostics(
        client,
        model_id=42,
        model=model,
        resource_remediation={},
        existing=existing,
        observation=ModelObservation(
            model, instances, [], route_targets_observed=False
        ),
    )
    paths = [
        request.url.path for request in requests if request.url.path.endswith("/logs")
    ]
    assert paths == ["/v2/model-instances/7/logs"]
    assert result["selected_instance"]["id"] == 7
    assert result["logs"]["text"] == "source-seven"


def test_timeout_pretty_keeps_ambiguous_log_candidates():
    error = WaitTimeoutError(
        "timeout",
        details={
            "model": {"id": 42},
            "diagnostics": {
                "status": "unavailable",
                "reason": {
                    "code": "user_action_required",
                    "message": "select a source",
                    "details": {"instances": [{"id": 7}, {"id": 8}]},
                },
            },
        },
    )
    output = StringIO()
    print_pretty(render_error(error), stream=output)
    assert "instance 7" in output.getvalue()
    assert "instance 8" in output.getvalue()
    assert "--instance-id" in output.getvalue()
