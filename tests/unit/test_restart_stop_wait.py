"""Bounded model shutdown and restart evidence through their public seams."""

import json
from unittest.mock import patch

import pytest

from gpustack_ctl.core.errors import CLIError, ValidationError, WaitTimeoutError
from gpustack_ctl.deploy.deployment_readiness import wait_for_instances_stopped
from gpustack_ctl.models.model_management import ModelSelector, restart_model
from tests.unit.rollout_support import Service, deletions


class _Collection:
    def __init__(self, owner: "StubClient") -> None:
        self._owner = owner

    def list(self, **kwargs):
        params = kwargs.get("params") or {}
        assert params.get("model_id") == 7
        return self._owner.next_payload()


class StubClient:
    """Return successive instance observations, then repeat the last one."""

    def __init__(self, snapshots: list[list[dict]]) -> None:
        self._snapshots = snapshots
        self.calls = 0
        self.model_instances = _Collection(self)

    def next_payload(self) -> dict:
        index = min(self.calls, len(self._snapshots) - 1)
        self.calls += 1
        items = self._snapshots[index]
        return {
            "items": items,
            "pagination": {
                "page": 1,
                "perPage": 200,
                "total": len(items),
                "totalPage": 1,
            },
        }


def _instances(*states: str) -> list[dict]:
    return [{"id": 100 + index, "state": state} for index, state in enumerate(states)]


def test_returns_when_every_instance_is_terminal():
    client = StubClient([_instances("stopped", "exited")])

    result = wait_for_instances_stopped(
        client, model_id=7, timeout_seconds=1, interval_seconds=0.001
    )

    assert result["model_id"] == 7
    assert result["observed_states"] == ["stopped", "exited"]
    assert result["instance_count"] == 2


def test_waits_through_running_state_before_returning():
    client = StubClient([_instances("running"), _instances("stopped")])

    result = wait_for_instances_stopped(
        client, model_id=7, timeout_seconds=5, interval_seconds=0.001
    )

    assert result["observed_states"] == ["stopped"]
    assert client.calls == 2


def test_empty_instance_list_counts_as_stopped():
    client = StubClient([[]])

    result = wait_for_instances_stopped(
        client, model_id=7, timeout_seconds=1, interval_seconds=0.001
    )

    assert result["instance_count"] == 0
    assert result["observed_states"] == []


def test_timeout_raises_instead_of_assuming_stopped():
    client = StubClient([_instances("running")])

    with pytest.raises(WaitTimeoutError) as excinfo:
        wait_for_instances_stopped(
            client, model_id=7, timeout_seconds=0, interval_seconds=0.001
        )

    assert excinfo.value.details["observed_states"] == ["running"]


@pytest.mark.parametrize("state", ["error", "unreachable"])
def test_unconfirmed_process_exit_keeps_the_wait_going(state):
    client = StubClient([_instances(state)])

    with pytest.raises(WaitTimeoutError):
        wait_for_instances_stopped(
            client, model_id=7, timeout_seconds=0, interval_seconds=0.001
        )


def test_running_instance_keeps_the_wait_going():
    client = StubClient([_instances("running")])

    with pytest.raises(WaitTimeoutError):
        wait_for_instances_stopped(
            client, model_id=7, timeout_seconds=0, interval_seconds=0.001
        )


def test_stop_wait_clamps_sleep_to_remaining_time():
    from unittest.mock import patch

    client = StubClient([_instances("running")])
    with (
        patch(
            "gpustack_ctl.deploy.deployment_readiness.monotonic",
            side_effect=[0, 0, 0, 0.01, 0.011, 0.02],
        ),
        patch("gpustack_ctl.deploy.deployment_readiness.sleep") as sleep,
        patch(
            "gpustack_ctl.deploy.deployment_readiness.bounded_read",
            side_effect=lambda _, fn: fn(),
        ),
        pytest.raises(WaitTimeoutError),
    ):
        wait_for_instances_stopped(
            client, model_id=7, timeout_seconds=0.02, interval_seconds=60
        )
    assert sleep.call_args.args[0] <= 0.02


def test_invalid_timeout_is_rejected():
    client = StubClient([_instances("stopped")])

    with pytest.raises(ValidationError):
        wait_for_instances_stopped(
            client, model_id=7, timeout_seconds=-1, interval_seconds=0.001
        )


class RestartService(Service):
    """Apply this test's replica count to its simulated instances."""

    def handler(self, request):
        result = super().handler(request)
        if request.url.path == "/openapi.json":
            import httpx

            return httpx.Response(200, json={**result.json(), "paths": {}})
        if request.method == "PUT" and request.url.path == "/v2/models/10":
            replicas = self.model["replicas"]
            self.model["ready_replicas"] = replicas
            self.instances = [self.instance(20 + n) for n in range(replicas)]
        return result


def _restart(service: Service, **options):
    return restart_model(
        service.client,
        selector=ModelSelector(model_id=10),
        wait_timeout_seconds=options.get("timeout", 1),
        wait_interval_seconds=0.001,
        progress_callback=options.get("progress"),
    )


def test_restart_binds_fixed_model_and_returns_observed_stages():
    service = RestartService(replicas=2)
    result, warnings = _restart(service)

    assert warnings == []
    assert result["restart"]["previous_replicas"] == 2
    assert result["restart"]["stopped"]["model_after"]["replicas"] == 0
    assert result["restart"]["resumed"]["model_after"]["replicas"] == 2
    assert result["restart"]["readiness"]["wait"]["completed"] is True
    assert not deletions(service)


class NativeRestartService(RestartService):
    """Declare the native restart endpoint so the POST path is selected."""

    def handler(self, request):
        result = super().handler(request)
        if request.url.path == "/openapi.json":
            import httpx

            return httpx.Response(
                200,
                json={
                    **result.json(),
                    "paths": {"/v2/models/{id}/restart": {"post": {}}},
                },
            )
        return result


def test_restart_that_never_reaches_the_transport_reports_not_sent():
    from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter

    service = NativeRestartService()
    real_request = GPUStackAdapter._request_target

    def refuse_before_sending(self, method, path, transport):
        if method == "post" and path.endswith("/restart"):
            raise RuntimeError("transport unavailable")
        return real_request(self, method, path, transport)

    with patch.object(GPUStackAdapter, "_request_target", refuse_before_sending):
        with pytest.raises(CLIError) as error:
            _restart(service)

    assert error.value.code == "write_not_sent"
    assert error.value.details["request_outcome"] == "not_sent"
    assert not any(call.method == "POST" for call in service.calls)


def test_restart_timeout_after_submission_stays_unknown():
    from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter

    service = NativeRestartService()
    real_request = GPUStackAdapter.request

    def lose_the_response(self, method, path, **kwargs):
        response = real_request(self, method, path, **kwargs)
        if method == "POST" and path.endswith("/restart"):
            raise TimeoutError("response lost")
        return response

    with patch.object(GPUStackAdapter, "request", lose_the_response):
        with pytest.raises(CLIError) as error:
            _restart(service)

    assert error.value.code == "write_outcome_unknown"
    assert error.value.details["request_outcome"] == "unknown"


@pytest.mark.parametrize(
    "settings",
    [
        {"roles": [{"name": "prefill", "replicas": 1}]},
        {"scaling_schedule": {"enabled": True, "paused": False}},
        {"scaling_schedule": {"enabled": True, "paused": True}},
    ],
)
def test_restart_refuses_server_controlled_replicas_before_writing(settings):
    service = RestartService()
    service.model.update(settings)
    with pytest.raises(CLIError) as error:
        _restart(service)
    assert error.value.details["reason"] == "restart_replica_control_unsupported"
    assert error.value.details["request_outcome"] == "not_sent"
    assert not any(call.method in {"POST", "PUT", "DELETE"} for call in service.calls)


def test_restart_refuses_stopped_model_without_a_write():
    service = RestartService(replicas=0)
    service.instances = []
    with pytest.raises(ValidationError) as error:
        _restart(service)
    assert error.value.details["replicas"] == 0
    assert error.value.details["reason"] == "model_stopped"
    assert error.value.details["phase"] == "preflight"
    assert error.value.details["request_outcome"] == "not_sent"
    assert "models status --id 10" in error.value.details["next_action"]
    assert not any(call.method == "PUT" for call in service.calls)


def test_restart_stop_timeout_retains_saved_zero_replicas():
    service = RestartService()
    with patch(
        "gpustack_ctl.models.model_management.wait_for_instances_stopped",
        side_effect=WaitTimeoutError(
            "timed out", details={"observed_states": ["running"]}
        ),
    ):
        with pytest.raises(WaitTimeoutError) as error:
            _restart(service)

    details = error.value.details
    assert details["stage"] == "wait_for_stop"
    assert details["saved_replicas"] == 0
    assert details["previous_replicas"] == 1
    assert "--id 10" in details["next_action"]
    assert error.value.data["restart"]["stopped"]["model_after"]["replicas"] == 0
    assert error.value.data["restart"]["resumed"] is None
    assert sum(call.method == "PUT" for call in service.calls) == 1


def test_restart_interrupt_during_stop_wait_returns_stage_evidence():
    service = RestartService()
    with patch(
        "gpustack_ctl.models.model_management.wait_for_instances_stopped",
        side_effect=KeyboardInterrupt,
    ):
        with pytest.raises(CLIError) as error:
            _restart(service)

    assert error.value.code == "user_action_required"
    assert error.value.details["reason"] == "restart_interrupted_during_stop_wait"
    assert error.value.details["stage"] == "wait_for_stop"
    assert error.value.details["request_outcome"] == "unknown"
    assert error.value.data["restart"]["stopped"]["model_after"]["replicas"] == 0
    assert sum(call.method == "PUT" for call in service.calls) == 1


def test_restart_interrupt_during_resume_keeps_stop_and_never_resends():
    service = RestartService()
    calls = []

    from gpustack_ctl.models.model_management import scale_model

    real_scale = scale_model

    def interrupted_scale(client, *, selector, replicas):
        calls.append((selector.model_id, replicas))
        if replicas:
            raise KeyboardInterrupt
        return real_scale(client, selector=selector, replicas=replicas)

    with patch("gpustack_ctl.models.model_management.scale_model", interrupted_scale):
        with pytest.raises(CLIError) as error:
            _restart(service)

    assert error.value.details["reason"] == "restart_interrupted_during_resume"
    assert error.value.details["request_outcome"] == "unknown"
    assert error.value.data["restart"]["stopped"]["model_after"]["replicas"] == 0
    assert error.value.data["restart"]["resumed"] is None
    assert calls == [(10, 0), (10, 1)]
    assert len([call for call in service.calls if call.method == "PUT"]) == 1


def test_restart_resume_failure_retains_stop_and_original_error():
    service = RestartService()

    from gpustack_ctl.models.model_management import scale_model

    real_scale = scale_model

    def lost_resume(client, *, selector, replicas):
        if replicas:
            raise CLIError(code="write_outcome_unknown", message="lost resume response")
        return real_scale(client, selector=selector, replicas=replicas)

    with patch("gpustack_ctl.models.model_management.scale_model", lost_resume):
        with pytest.raises(CLIError) as error:
            _restart(service)

    assert error.value.code == "write_outcome_unknown"
    assert error.value.details["stage"] == "resume"
    assert error.value.details["saved_replicas"] == 0
    assert error.value.data["restart"]["stopped"]["model_after"]["replicas"] == 0
    assert json.loads(json.dumps(error.value.data))["restart"]["resumed"] is None


def test_restart_readiness_timeout_keeps_resumed_stage():
    service = RestartService()
    with patch(
        "gpustack_ctl.models.model_management.wait_for_existing_model_readiness",
        side_effect=WaitTimeoutError("not ready", details={"attested": False}),
    ):
        with pytest.raises(WaitTimeoutError) as error:
            _restart(service)

    assert error.value.details["stage"] == "wait_for_readiness"
    assert error.value.details["saved_replicas"] == 1
    assert error.value.data["restart"]["resumed"]["model_after"]["replicas"] == 1
    assert sum(call.method == "PUT" for call in service.calls) == 2


def test_cli_restart_interrupt_returns_structured_stage_evidence():
    from unittest.mock import patch

    from tests.unit.recovery_workflow_support import invoke

    service = RestartService()
    with patch(
        "gpustack_ctl.models.model_management.wait_for_instances_stopped",
        side_effect=KeyboardInterrupt,
    ):
        code, result, _ = invoke(
            service.client,
            ["models", "restart", "--id", "10", "--yes"],
        )

    assert code == 6
    details = result["errors"][0]["details"]
    assert details["reason"] == "restart_interrupted_during_stop_wait"
    assert details["stage"] == "wait_for_stop"
    assert details["request_outcome"] == "unknown"
    assert result["data"]["restart"]["stopped"]["model_after"]["replicas"] == 0
    assert result["data"]["restart"]["previous_replicas"] == 1
    assert len([call for call in service.calls if call.method == "PUT"]) == 1
