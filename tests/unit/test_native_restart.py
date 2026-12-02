import httpx
import pytest

from gpustack_ctl.core.errors import CLIError, WaitTimeoutError
from gpustack_ctl.models.model_management import ModelSelector, restart_model
from tests.unit.rollout_support import Service

pytestmark = pytest.mark.slow

ENABLED_SCHEDULE = {
    "enabled": True,
    "paused": False,
    "baseline_replicas": 1,
    "rules": [
        {
            "start_cron": "0 9 * * *",
            "duration_seconds": 3600,
            "replicas": 2,
        }
    ],
}


class NativeRestartService(Service):
    def __init__(
        self,
        mode="success",
        roles=False,
        schedule=None,
        scheduler_tick=None,
        post_drift=None,
    ):
        super().__init__()
        self.native_mode = mode
        self.posted = False
        self.spec_digest = "sha1:restart-test"
        self.scheduler_tick = scheduler_tick
        self.post_drift = post_drift
        self.model_reads = 0
        if schedule is not None:
            self.model["scaling_schedule"] = schedule
        if roles:
            self.model.update(
                roles=[
                    {"name": "prefill", "replicas": 1},
                    {"name": "decode", "replicas": 1},
                ],
                state="running",
                stale=False,
                role_status={
                    "prefill": {"desired": 1, "ready": 1},
                    "decode": {"desired": 1, "ready": 1},
                },
            )

    def handler(self, request):
        path = request.url.path
        if request.method == "GET" and path == "/v2/models/10":
            self.model_reads += 1
            if self.scheduler_tick == "preflight" and self.model_reads == 2:
                self.model.update(replicas=2, ready_replicas=2)
                self.instances = [self.instance(20 + index) for index in range(2)]
        if path == "/openapi.json":
            self.calls.append(request)
            return httpx.Response(
                200, json={"paths": {"/v2/models/{id}/restart": {"post": {}}}}
            )
        if request.method == "POST" and path == "/v2/models/10/restart":
            self.calls.append(request)
            self.posted = True
            if self.native_mode == "conflict":
                return httpx.Response(409, json={"message": "already restarting"})
            if self.native_mode == "lost":
                raise httpx.ReadTimeout("response lost")
            if self.native_mode == "malformed":
                return httpx.Response(200, json={"restarted": True})
            old = self.instances
            response = {
                "restarted": bool(old),
                "spec_digest": self.spec_digest,
                "deleted_instances": [item["name"] for item in old],
            }
            self.old_instances = old
            if self.native_mode != "old_ready":
                if self.model.get("roles"):
                    self.instances = [
                        {
                            **self.instance(120 + n),
                            "role": role["name"],
                            "spec_digest": self.spec_digest,
                        }
                        for n, role in enumerate(self.model["roles"])
                    ]
                else:
                    self.instances = [
                        self.instance(120 + index)
                        for index in range(self.model["replicas"])
                    ]
            if self.scheduler_tick == "post":
                replicas = self.model["replicas"] + 1
                self.model.update(replicas=replicas, ready_replicas=replicas)
                self.instances = [
                    self.instance(120 + index) for index in range(replicas)
                ]
            if self.native_mode == "wrong_digest":
                self.instances[0]["spec_digest"] = "sha1:other"
            if self.native_mode == "missing_role":
                self.instances = self.instances[:1]
            if self.post_drift:
                self.model.update(self.post_drift)
            return httpx.Response(200, json=response)
        return super().handler(request)


def run(service, timeout=0.02):
    return restart_model(
        service.client,
        selector=ModelSelector(model_id=10),
        wait_timeout_seconds=timeout,
        wait_interval_seconds=0.001,
    )


def writes(service):
    return [
        (item.method, item.url.path)
        for item in service.calls
        if item.method in {"PUT", "POST", "DELETE"}
    ]


def test_native_restart_uses_one_post_and_new_instances():
    service = NativeRestartService()
    result, _ = run(service)
    assert result["restart"]["generation_verified"] is True
    assert result["restart"]["response"]["deleted_instances"] == ["instance-20"]
    assert writes(service) == [("POST", "/v2/models/10/restart")]


@pytest.mark.parametrize(
    "mode,code,outcome",
    [
        ("conflict", "remote_conflict", "failed"),
        ("lost", "write_outcome_unknown", "unknown"),
        ("malformed", "write_observation_failed", "succeeded"),
    ],
)
def test_native_failure_never_falls_back_or_replays(mode, code, outcome):
    service = NativeRestartService(mode)
    with pytest.raises(CLIError) as error:
        run(service)
    assert error.value.code == code
    assert error.value.data["restart"]["request_outcome"] == outcome
    assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_old_ready_state_cannot_complete_restart():
    service = NativeRestartService("old_ready")
    with pytest.raises(WaitTimeoutError) as error:
        run(service)
    assert error.value.data["restart"]["request_outcome"] == "succeeded"
    assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_group_restart_checks_all_roles_and_digest():
    service = NativeRestartService(roles=True)
    result, _ = run(service)
    assert result["restart"]["generation_verified"] is True
    assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_native_noop_is_distinct_from_a_completed_restart():
    service = NativeRestartService()
    service.instances = []
    service.model.update(replicas=0, ready_replicas=0)
    result, _ = run(service)
    assert result["restart"]["response"]["restarted"] is False
    assert result["restart"]["generation_verified"] is False
    assert writes(service) == [("POST", "/v2/models/10/restart")]


@pytest.mark.parametrize("mode", ["wrong_digest", "missing_role"])
def test_group_restart_refuses_unverified_generation(mode):
    service = NativeRestartService(mode, roles=True)
    with pytest.raises(WaitTimeoutError) as error:
        run(service)
    assert error.value.data["restart"]["request_outcome"] == "succeeded"
    assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_scheduler_replica_tick_before_preflight_is_not_drift():
    service = NativeRestartService(
        schedule=ENABLED_SCHEDULE, scheduler_tick="preflight"
    )
    result, _ = run(service)
    assert result["restart"]["generation_verified"] is True
    assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_scheduler_replica_tick_after_write_uses_observed_replicas():
    service = NativeRestartService(schedule=ENABLED_SCHEDULE, scheduler_tick="post")
    result, _ = run(service)
    assert result["restart"]["generation_verified"] is True
    assert result["restart"]["new_instance_ids"] == [120, 121]
    assert writes(service) == [("POST", "/v2/models/10/restart")]


@pytest.mark.parametrize(
    ("initial_replicas", "ticked_replicas", "expected_ids"),
    [
        (1, 2, [120, 121]),
        (2, 1, [120]),
    ],
)
def test_scheduler_replica_tick_mid_wait_on_poll_2(
    initial_replicas, ticked_replicas, expected_ids
):
    class MidWaitTickService(NativeRestartService):
        def __init__(self):
            super().__init__(schedule=ENABLED_SCHEDULE)
            self.model.update(
                replicas=initial_replicas, ready_replicas=initial_replicas
            )
            self.instances = [
                self.instance(20 + index) for index in range(initial_replicas)
            ]
            self.post_restart_reads = 0

        def handler(self, request):
            path = request.url.path
            if request.method == "POST" and path == "/v2/models/10/restart":
                response = super().handler(request)
                # New instances are still starting on poll 1 after restart.
                self.model["ready_replicas"] = 0
                self.instances = [
                    {**self.instance(120 + index), "state": "starting"}
                    for index in range(initial_replicas)
                ]
                return response
            if request.method == "GET" and path == "/v2/models/10" and self.posted:
                self.post_restart_reads += 1
                if self.post_restart_reads >= 2:
                    # Scheduler ticks during poll 2 inside wait_for_deployment_readiness.
                    self.model.update(
                        replicas=ticked_replicas, ready_replicas=ticked_replicas
                    )
                    self.instances = [
                        self.instance(120 + index) for index in range(ticked_replicas)
                    ]
            return super().handler(request)

    service = MidWaitTickService()
    result, _ = run(service, timeout=0.5)
    assert result["restart"]["generation_verified"] is True
    assert result["restart"]["new_instance_ids"] == expected_ids
    assert result["restart"]["readiness"]["model"]["replicas"] == ticked_replicas
    assert result["restart"]["readiness"]["progress"][-1]["expected_replicas"] == (
        ticked_replicas
    )
    assert service.post_restart_reads >= 2
    assert writes(service) == [("POST", "/v2/models/10/restart")]


@pytest.mark.parametrize("drop_at", ["before_wait", "poll_2"])
def test_scheduler_drop_to_zero_after_restart_reports_scheduled_replicas_zero(drop_at):
    zero_schedule = {**ENABLED_SCHEDULE, "baseline_replicas": 0}

    class ZeroDropService(NativeRestartService):
        def __init__(self):
            super().__init__(schedule=zero_schedule)
            self.post_restart_reads = 0

        def handler(self, request):
            path = request.url.path
            if request.method == "POST" and path == "/v2/models/10/restart":
                response = super().handler(request)
                if drop_at == "before_wait":
                    self.model.update(replicas=0, ready_replicas=0)
                    self.instances = []
                else:
                    self.model["ready_replicas"] = 0
                    self.instances = [{**self.instance(120), "state": "starting"}]
                return response
            if (
                drop_at == "poll_2"
                and request.method == "GET"
                and path == "/v2/models/10"
                and self.posted
            ):
                self.post_restart_reads += 1
                if self.post_restart_reads >= 2:
                    self.model.update(replicas=0, ready_replicas=0)
                    self.instances = []
            return super().handler(request)

    service = ZeroDropService()
    with pytest.raises(CLIError) as error:
        run(service, timeout=0.5)
    assert error.value.details["reason"] == "scheduled_replicas_zero"
    assert error.value.details["request_outcome"] == "succeeded"
    assert error.value.data["restart"]["request_outcome"] == "succeeded"
    assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_out_of_schedule_replica_count_mid_wait_does_not_complete():
    class OutOfScheduleService(NativeRestartService):
        def __init__(self):
            super().__init__(schedule=ENABLED_SCHEDULE)
            self.post_restart_reads = 0

        def handler(self, request):
            path = request.url.path
            if request.method == "POST" and path == "/v2/models/10/restart":
                response = super().handler(request)
                self.model["ready_replicas"] = 0
                self.instances = [{**self.instance(120), "state": "starting"}]
                return response
            if request.method == "GET" and path == "/v2/models/10" and self.posted:
                self.post_restart_reads += 1
                if self.post_restart_reads >= 2:
                    self.model.update(replicas=99, ready_replicas=99)
                    self.instances = [self.instance(120 + index) for index in range(99)]
            return super().handler(request)

    service = OutOfScheduleService()
    with pytest.raises(WaitTimeoutError) as error:
        run(service, timeout=0.05)
    assert error.value.data["restart"]["request_outcome"] == "succeeded"
    assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_paused_scheduler_replica_tick_is_still_drift():
    service = NativeRestartService(
        schedule={**ENABLED_SCHEDULE, "paused": True}, scheduler_tick="post"
    )
    with pytest.raises(CLIError) as error:
        run(service)
    assert error.value.details["reason"] == "restart_model_drift"
    assert error.value.data["restart"]["request_outcome"] == "succeeded"
    assert writes(service) == [("POST", "/v2/models/10/restart")]


@pytest.mark.parametrize(
    "change",
    [
        {"description": "concurrent change"},
        {"scaling_schedule": {**ENABLED_SCHEDULE, "enabled": False}},
        {"scaling_schedule": {**ENABLED_SCHEDULE, "paused": True}},
        {"scaling_schedule": {**ENABLED_SCHEDULE, "baseline_replicas": 2}},
        {
            "scaling_schedule": {
                **ENABLED_SCHEDULE,
                "rules": [
                    {
                        "start_cron": "0 10 * * *",
                        "duration_seconds": 3600,
                        "replicas": 2,
                    }
                ],
            }
        },
        {"roles": []},
    ],
)
def test_configuration_drift_preserves_accepted_restart(change):
    service = NativeRestartService(schedule=ENABLED_SCHEDULE, post_drift=change)
    with pytest.raises(CLIError) as error:
        run(service)
    assert error.value.details["reason"] == "restart_model_drift"
    assert error.value.data["restart"]["request_outcome"] == "succeeded"
    assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_unpinned_backend_version_writeback_after_restart_is_not_drift():
    service = NativeRestartService(post_drift={"backend_version": "0.11.0"})
    service.model["backend_version"] = None
    result, _ = run(service)
    assert result["restart"]["generation_verified"] is True
    assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_unpinned_backend_version_writeback_before_preflight_is_not_drift():
    class PreflightResolveService(NativeRestartService):
        def handler(self, request):
            if (
                request.method == "GET"
                and request.url.path == "/v2/models/10"
                and self.model_reads == 1
            ):
                self.model["backend_version"] = "0.11.0"
            return super().handler(request)

    service = PreflightResolveService()
    service.model["backend_version"] = None
    result, _ = run(service)
    assert result["restart"]["generation_verified"] is True
    assert writes(service) == [("POST", "/v2/models/10/restart")]


@pytest.mark.parametrize(
    ("initial", "after"),
    [
        ("0.10.0", "0.11.0"),
        ("0.10.0", None),
        (None, ""),
        (None, "   "),
    ],
)
def test_pinned_or_empty_backend_version_change_remains_drift(initial, after):
    service = NativeRestartService(post_drift={"backend_version": after})
    service.model["backend_version"] = initial
    with pytest.raises(CLIError) as error:
        run(service)
    assert error.value.details["reason"] == "restart_model_drift"
    assert error.value.data["restart"]["request_outcome"] == "succeeded"
    assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_backend_version_resolved_in_preflight_then_changed_after_restart_is_drift():
    class DriftAfterResolveService(NativeRestartService):
        def handler(self, request):
            if (
                request.method == "GET"
                and request.url.path == "/v2/models/10"
                and self.model_reads == 1
            ):
                self.model["backend_version"] = "0.11.0"
            return super().handler(request)

    service = DriftAfterResolveService(post_drift={"backend_version": "0.12.0"})
    service.model["backend_version"] = None
    with pytest.raises(CLIError) as error:
        run(service)
    assert error.value.details["reason"] == "restart_model_drift"
    assert error.value.data["restart"]["request_outcome"] == "succeeded"
    assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_native_restart_succeeded_write_outcome_is_observation_failed():
    from gpustack_ctl.core.errors import APIError

    class SucceededWriteErrorService(NativeRestartService):
        def handler(self, request):
            if request.method == "POST" and request.url.path == "/v2/models/10/restart":
                self.calls.append(request)
                raise APIError(
                    "post-commit decode error",
                    code="api_error",
                    details={"request_outcome": "succeeded"},
                )
            return super().handler(request)

    service = SucceededWriteErrorService()
    with pytest.raises(CLIError) as error:
        run(service)
    assert error.value.code == "write_observation_failed"
    assert error.value.data["restart"]["request_outcome"] == "succeeded"
    assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_cli_native_restart_saves_receipt_without_replica_writes(tmp_path):
    import json

    from tests.unit.cli_runtime_support import http_cli

    path = tmp_path / "restart.json"
    with http_cli(tmp_path, NativeRestartService()) as (service, cli, _):
        result = cli(
            "models",
            "restart",
            "--id",
            "10",
            "--yes",
            "--result-file",
            path,
            "--wait-timeout",
            "1",
            "--wait-interval",
            "0.01",
        )
        assert result["data"]["restart"]["generation_verified"] is True
        saved = json.loads(path.read_text())
        assert saved["data"] == result["data"]
        assert path.stat().st_mode & 0o777 == 0o600
        assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_cli_unknown_restart_keeps_one_write_and_receipt(tmp_path):
    import json

    from tests.unit.cli_runtime_support import http_cli

    path = tmp_path / "unknown.json"
    with http_cli(tmp_path, NativeRestartService("malformed")) as (service, cli, _):
        result = cli(
            "models",
            "restart",
            "--id",
            "10",
            "--yes",
            "--result-file",
            path,
            expected=4,
        )
        assert result["data"]["restart"]["request_outcome"] == "succeeded"
        assert json.loads(path.read_text())["data"] == result["data"]
        assert writes(service) == [("POST", "/v2/models/10/restart")]


def test_existing_receipt_stops_before_remote_calls(tmp_path):
    from tests.unit.cli_runtime_support import http_cli

    path = tmp_path / "exists.json"
    path.write_text("preserve")
    with http_cli(tmp_path, NativeRestartService()) as (service, cli, _):
        cli(
            "models",
            "restart",
            "--id",
            "10",
            "--yes",
            "--result-file",
            path,
            expected=2,
        )
        assert service.wire_calls == []
        assert path.read_text() == "preserve"
