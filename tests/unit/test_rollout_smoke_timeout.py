from __future__ import annotations

import asyncio

import httpx
import pytest

from gpustack_ctl.core.errors import CLIError, ValidationError
from tests.unit.recovery_workflow_support import invoke
from tests.unit.rollout_support import Service, deletions, execute


def delayed_inference(service, delay):
    async def handler(request):
        if request.url.path != "/v1/chat/completions":
            return service.handler(request)
        service.calls.append(request)
        await asyncio.sleep(delay)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]},
        )

    service.client.inference_client_factory = lambda: httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    )


def test_cli_configures_bounded_preflight_without_changing_request_count(tmp_path):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    delayed_inference(service, 0.05)
    code, result, _ = invoke(
        service.client,
        [
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            str(path),
            "--confirm",
            "--allow-downtime",
            "--api-key-stdin",
            "--wait-timeout",
            "3",
            "--wait-interval",
            "0.001",
            "--smoke-timeout",
            "0.2",
        ],
        key="scoped-test",
    )
    assert code == 0, result
    assert result["data"]["inference_requests"] == 1
    assert result["data"]["inference_preflight_limits"] == {
        "timeout_seconds": 0.2,
        "max_tokens": 256,
    }
    assert len(deletions(service)) == 1


def test_short_preflight_timeout_keeps_old_instance(tmp_path):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    delayed_inference(service, 0.2)
    with pytest.raises(CLIError):
        execute(service, path, smoke_timeout_seconds=0.02)
    assert not deletions(service)
    assert [instance["id"] for instance in service.instances] == [20]


def test_preflight_cannot_outlive_total_rollout_budget(tmp_path):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    delayed_inference(service, 0.4)
    with pytest.raises(CLIError):
        execute(service, path, timeout_seconds=0.2, smoke_timeout_seconds=1)
    assert not deletions(service)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), 3601])
def test_invalid_preflight_limits_send_no_request(tmp_path, timeout):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    service.calls.clear()
    with pytest.raises(ValidationError):
        execute(service, path, smoke_timeout_seconds=timeout)
    assert service.calls == []
