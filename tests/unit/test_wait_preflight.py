"""Unavailable wait runtime must be rejected before a deployment is mutated."""

from __future__ import annotations

import signal
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from gpustack_ctl.core.errors import DependencyError
from gpustack_ctl.deploy.deploy_executor import apply_deployment_plan
from gpustack_ctl.deploy.deployment_change import apply_model_change_plan
from tests.unit.configuration_support import _model
from tests.unit.test_deploy_apply import FakeClient, _build_plan
from tests.unit.test_deployment_change import _client
from tests.unit.test_review_configuration_regressions import plan_for


def test_existing_change_refuses_wait_in_worker_thread_before_put():
    model = _model()
    client = _client(model)
    plan = plan_for(client)
    http = client.http_client.get_httpx_client()
    with patch.object(http, "put", side_effect=AssertionError("must not mutate")):
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                apply_model_change_plan, client, plan=plan, confirmed=True, wait=True
            )
            with pytest.raises(DependencyError) as caught:
                future.result(timeout=2)
    assert caught.value.details["reason"] == "read_deadline_unavailable"
    assert model["replicas"] == 1


def test_create_with_wait_checks_runtime_before_collecting_or_creating():
    client = FakeClient()
    with patch(
        "gpustack_ctl.deploy.deploy_executor.recheck_deployment",
        side_effect=AssertionError("must fail before I/O"),
    ):
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                apply_deployment_plan,
                client,
                raw_plan_payload=_build_plan(),
                wait=True,
            )
            with pytest.raises(DependencyError):
                future.result(timeout=2)


def test_existing_timer_is_preserved_before_confirmed_change():
    model = _model()
    client = _client(model)
    plan = plan_for(client)
    old_handler = signal.getsignal(signal.SIGALRM)
    signal.setitimer(signal.ITIMER_REAL, 30)
    try:
        with pytest.raises(DependencyError) as caught:
            apply_model_change_plan(client, plan=plan, confirmed=True, wait=True)
        assert caught.value.details["reason"] == "read_deadline_timer_in_use"
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 25
        assert signal.getsignal(signal.SIGALRM) == old_handler
        assert model["replicas"] == 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def test_change_without_wait_does_not_require_signal_ownership():
    model = _model()
    client = _client(model)
    plan = plan_for(client)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result, _ = executor.submit(
            apply_model_change_plan, client, plan=plan, confirmed=True
        ).result(timeout=2)
    assert result["request_outcome"] == "succeeded"
    assert model["replicas"] == 2
