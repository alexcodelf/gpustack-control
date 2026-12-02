"""An observation timeout must not consume the whole rollout's deadline."""

from unittest.mock import patch

import pytest

import gpustack_ctl.runtime.instance_rollout as rollout
from gpustack_ctl.core.errors import APIError, CLIError
from gpustack_ctl.core.read_deadline import ReadDeadlineExpired
from tests.unit.rollout_support import Service, deletions, execute


def test_single_read_timeout_retries_with_remaining_total_budget():
    clock = [100.0]
    budgets = []
    expected = ({"id": 10}, [])
    notices = []

    def read(seconds, operation):
        budgets.append(seconds)
        if len(budgets) == 1:
            clock[0] += seconds
            raise ReadDeadlineExpired()
        clock[0] += 2
        return expected

    with (
        patch.object(rollout, "bounded_read", side_effect=read),
        patch.object(rollout.time, "monotonic", side_effect=lambda: clock[0]),
        patch.object(
            rollout.time,
            "sleep",
            side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
        ),
    ):
        result = rollout._read_with_budget(None, {}, 130, retry_callback=notices.append)
    assert result == expected
    assert budgets == [10, 10]
    assert clock[0] < 130
    assert notices == ["observation_read_timeout"]


def test_repeated_read_timeouts_stop_at_absolute_deadline():
    clock = [100.0]
    budgets = []

    def read(seconds, operation):
        budgets.append(seconds)
        clock[0] += seconds
        raise ReadDeadlineExpired()

    with (
        patch.object(rollout, "bounded_read", side_effect=read),
        patch.object(rollout.time, "monotonic", side_effect=lambda: clock[0]),
        patch.object(
            rollout.time,
            "sleep",
            side_effect=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
        ),
        pytest.raises(CLIError) as caught,
    ):
        rollout._read_with_budget(None, {}, 115)
    assert caught.value.details["reason"] == "rollout_wait_timeout"
    assert clock[0] == 115
    assert budgets == [10, 4]


def test_transient_read_transport_failure_is_retried():
    expected = ({"id": 10}, [])
    with (
        patch.object(
            rollout,
            "bounded_read",
            side_effect=[
                APIError("temporarily unavailable", code="remote_unavailable"),
                expected,
            ],
        ) as read,
        patch.object(rollout.time, "sleep"),
    ):
        assert (
            rollout._read_with_budget(None, {}, rollout.time.monotonic() + 30)
            == expected
        )
    assert read.call_count == 2


@pytest.mark.parametrize(
    "code", ["remote_access_denied", "remote_not_found", "user_action_required"]
)
def test_permanent_failure_or_drift_is_not_retried(code):
    error = APIError("cannot observe", code=code)
    with (
        patch.object(rollout, "bounded_read", side_effect=error) as read,
        patch.object(rollout.time, "sleep") as sleep,
        pytest.raises(CLIError) as caught,
    ):
        rollout._read_with_budget(None, {}, rollout.time.monotonic() + 30)
    assert caught.value is error
    assert read.call_count == 1
    sleep.assert_not_called()


def test_read_timeout_after_delete_never_resends_mutation(tmp_path):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    original = rollout.bounded_read
    injected = False
    progress = []

    def read(seconds, operation):
        nonlocal injected
        if deletions(service) and not injected:
            injected = True
            raise ReadDeadlineExpired()
        return original(seconds, operation)

    with (
        patch.object(rollout, "bounded_read", side_effect=read),
        patch.object(rollout.time, "sleep"),
    ):
        result = execute(service, path, progress_callback=progress.append)
    assert injected
    assert result["rollout"]["phase"] == "complete"
    assert len(deletions(service)) == 1
    assert any(event.get("observation_stale") is True for event in progress)
