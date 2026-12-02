"""Fail closed before mutation and retain uncertain intents after cancellation."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.core.errors import CLIError
from gpustack_ctl.core.read_deadline import ReadDeadlineExpired
from gpustack_ctl.models.configuration_identity import configuration_digest
from gpustack_ctl.runtime.instance_rollout import inspect_rollout, prepare_rollout
from gpustack_ctl.runtime.rollout_store import RolloutStore
from gpustack_ctl.runtime.runtime_configuration import runtime_support
from tests.unit.rollout_support import Service, deletions, execute


def test_unavailable_posix_lock_does_not_break_command_imports(tmp_path):
    import builtins

    from gpustack_ctl.runtime.rollout_store import locked_rollout

    original_import = builtins.__import__

    def without_fcntl(name, *args, **kwargs):
        if name == "fcntl":
            raise ImportError("platform has no fcntl")
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=without_fcntl):
        with (
            pytest.raises(CLIError) as caught,
            locked_rollout(str(tmp_path / "unused.json")),
        ):
            pytest.fail("unsupported lock must not enter the operation")
    assert caught.value.details["reason"] == "rollout_lock_unsupported"
    assert not (tmp_path / "unused.json").exists()


def seal(record):
    record["spec_hash"] = configuration_digest(record["spec"])
    record["record_hash"] = configuration_digest(
        {k: v for k, v in record.items() if k != "record_hash"}
    )
    return record


@pytest.mark.parametrize(
    "field,value",
    [
        ("deletions", []),
        ("replacements", [None]),
        ("phase", "complete"),
        ("version", True),
        ("last_error", {}),
    ],
)
def test_malformed_rehashed_record_cannot_trigger_delete(tmp_path, field, value):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(seal(record)))
    with pytest.raises(CLIError):
        execute(service, path)
    assert not deletions(service)


def test_expiry_prevents_new_delete_but_not_observation(tmp_path):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    record = json.loads(path.read_text())
    now = datetime.now(UTC)
    record["spec"].update(
        created_at=(now - timedelta(hours=2)).isoformat(),
        expires_at=(now - timedelta(hours=1, seconds=1)).isoformat(),
    )
    path.write_text(json.dumps(seal(record)))
    assert inspect_rollout(service.client, str(path))["remote_write"] is False
    with pytest.raises(CLIError) as caught:
        execute(service, path)
    assert caught.value.details["reason"] == "rollout_plan_expired"
    assert not deletions(service)


def test_read_deadline_expiry_is_structured_not_unhandled_base_exception(tmp_path):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    with patch(
        "gpustack_ctl.runtime.instance_rollout.bounded_read",
        side_effect=ReadDeadlineExpired,
    ):
        with pytest.raises(CLIError) as caught:
            inspect_rollout(service.client, str(path))
    assert caught.value.details["reason"] == "rollout_observation_timeout"
    assert not deletions(service)


def test_cancelled_delete_stays_uncertain_and_is_not_resent(tmp_path):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    clients = []

    async def transport(request):
        if request.method == "DELETE":
            service.calls.append(request)
            assert request.headers["authorization"] == "Bearer management-test"
            await asyncio.sleep(10)
        return service.handler(request)

    def factory():
        client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        clients.append(client)
        return client

    service.client.inference_client_factory = factory
    started = time.monotonic()
    with pytest.raises(CLIError) as caught:
        execute(service, path, timeout_seconds=0.2)
    assert time.monotonic() - started < 1
    assert caught.value.details["reason"] == "rollout_delete_outcome_unknown"
    assert json.loads(path.read_text())["deletions"]["20"] == "intent"
    assert all(client.is_closed for client in clients)
    with pytest.raises(CLIError):
        execute(service, path, timeout_seconds=0.1)
    assert len(deletions(service)) == 1


def test_maximum_plan_ttl_and_disabled_feature_defaults_are_supported(tmp_path):
    service = Service()
    plan, applied, _ = service.prepare(tmp_path)
    prepare_rollout(
        service.client,
        plan=plan,
        applied_result=applied,
        path=str(tmp_path / "max-ttl.json"),
        ttl_seconds=3600,
    )
    config = {
        **service.model,
        "speculative_config": {"enabled": False, "draft_model": None},
        "extended_kv_cache": {"enabled": False},
    }
    assert runtime_support(config, {}) == []
    assert runtime_support(
        {**config, "speculative_config": {"enabled": True, "algorithm": "unknown"}}, {}
    ) == ["speculative_config"]


def test_budget_exhausted_before_delete_keeps_the_journal_retryable(tmp_path):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    original_save = RolloutStore.save
    slowed = []
    clock = [100.0]

    def save_slowly(store):
        original_save(store)
        if not slowed and "intent" in store.record["deletions"].values():
            slowed.append(True)
            clock[0] += 1.2

    with (
        patch.object(RolloutStore, "save", save_slowly),
        patch(
            "gpustack_ctl.runtime.instance_rollout.time.monotonic",
            side_effect=lambda: clock[0],
        ),
    ):
        with pytest.raises(CLIError) as caught:
            execute(service, path, timeout_seconds=1)

    assert caught.value.details["reason"] == "rollout_wait_timeout"
    assert not deletions(service)
    assert json.loads(path.read_text())["deletions"] == {"20": "pending"}

    execute(service, path, timeout_seconds=5)
    assert len(deletions(service)) == 1
