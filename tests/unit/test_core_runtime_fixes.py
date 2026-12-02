"""Regression tests for Wave 1 core-runtime fixes."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import os
import signal
import threading
import time
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest

from gpustack_ctl.clients import gpustack_adapter as adapter_module
from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter, adapt_client
from gpustack_ctl.clients.gpustack_client import build_client
from gpustack_ctl.core import read_deadline
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import (
    APIError,
    CLIError,
    DependencyError,
    UserActionRequiredError,
    ValidationError,
)
from gpustack_ctl.inference import (
    benchmark,
    inference_execution,
    inference_protocol,
    inference_smoke,
    trial_measurement,
)
from gpustack_ctl.inference.benchmark import load_prompts_file, run_benchmark
from gpustack_ctl.inference.inference_execution import (
    InferenceRun,
    observe_with_deadline,
)
from gpustack_ctl.inference.inference_protocol import (
    StreamResponseParser,
    parse_stream_response,
)
from gpustack_ctl.inference.inference_smoke import run_inference_smoke
from gpustack_ctl.output import render_success
from gpustack_ctl.resources.write_workflow import write_outcome
from gpustack_ctl.runtime import runtime_evidence
from gpustack_ctl.runtime.operation_records import (
    private_result_file,
    reserve_result_file,
    write_operation_result,
    write_result_document,
)
from gpustack_ctl.runtime.rollout_store import create_rollout_record, locked_rollout
from gpustack_ctl.runtime.runtime_observation import read_runtime_evidence
from gpustack_ctl.runtime.vllm_runtime import parse_startup
from tests.unit.configuration_support import RUNTIME_PARAMETERS, startup_logs
from tests.unit.result_file_support import result_file_fault
from tests.unit.rollout_support import Service as RolloutService
from tests.unit.rollout_support import deletions, execute
from tests.unit.test_inference_execution import AsyncChunks, make_client
from tests.unit.test_reasoning_benchmark import _reasoning_events

pytestmark = pytest.mark.slow

# ---------------------------------------------------------------------------
# Task 2: clients/gpustack_client.py
# ---------------------------------------------------------------------------


def test_build_client_bypasses_proxy_for_ipv4_and_ipv6_without_mutating_environ():
    with patch.dict(os.environ, {"NO_PROXY": "127.0.0.1/32"}, clear=True):
        with patch.object(
            os.environ, "__setitem__", wraps=os.environ.__setitem__
        ) as set_env:
            for url in (
                "http://[2001:0db8:0000:0000::1]:8080",
                "http://[::1]:8080",
                "http://10.0.0.1:80",
            ):
                with build_client(Settings(url, "gsk-secret")) as client:
                    assert client.http_client._trust_env is False
            with build_client(
                Settings("https://gpustack.example.com", "gsk-secret")
            ) as host_client:
                assert host_client.http_client._trust_env is True
        set_env.assert_not_called()
        assert os.environ.get("NO_PROXY") == "127.0.0.1/32"


def test_build_client_concurrent_ip_urls_do_not_mutate_no_proxy():
    results: list[tuple[str, bool, str | None]] = []
    errors: list[BaseException] = []

    def worker(label: str, url: str) -> None:
        try:
            with build_client(Settings(url, "gsk-secret")) as client:
                results.append(
                    (label, client.http_client._trust_env, os.environ.get("NO_PROXY"))
                )
        except BaseException as exc:
            errors.append(exc)

    with patch.dict(os.environ, {"NO_PROXY": "base"}, clear=True):
        threads = [
            threading.Thread(target=worker, args=("ipv4", "http://10.0.0.1:80")),
            threading.Thread(target=worker, args=("ipv6", "http://[::1]:80")),
            threading.Thread(
                target=worker, args=("host", "https://gpustack.example.com")
            ),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2.0)
        assert os.environ.get("NO_PROXY") == "base"

    assert errors == []
    assert sorted(results) == [
        ("host", True, "base"),
        ("ipv4", False, "base"),
        ("ipv6", False, "base"),
    ]


# ---------------------------------------------------------------------------
# Task 3: clients/gpustack_adapter.py & runtime_observation.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda req: httpx.ReadTimeout("timed out", request=req),
        lambda req: httpx.ConnectError("refused", request=req),
    ],
)
def test_read_runtime_logs_maps_transport_and_timeout_to_api_error(error_factory):
    def handler(request):
        raise error_factory(request)

    http = httpx.Client(
        base_url="https://gpu.example", transport=httpx.MockTransport(handler)
    )
    adapter = adapt_client(
        SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
    )
    with pytest.raises(APIError) as caught:
        adapter.read_runtime_logs(20, tail=2000, max_bytes=1000)
    assert caught.value.code == "remote_unavailable"
    assert caught.value.details["reason"] == "runtime_log_transport_failed"


def test_runtime_observation_counts_raw_bytes_before_utf8_replacement():
    # Invalid UTF-8 bytes expand 3x under U+FFFD replacement when re-encoded.
    raw_window_one = b"\xff" * 400
    raw_window_two = startup_logs(262144).encode("utf-8")
    seen_bounds = []

    def handler(request):
        if request.url.params.get("tail") == "2000":
            return httpx.Response(200, content=raw_window_one)
        return httpx.Response(200, content=raw_window_two)

    http = httpx.Client(
        base_url="https://gpu.example", transport=httpx.MockTransport(handler)
    )
    adapter = adapt_client(
        SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
    )
    original_read_bytes = adapter.read_runtime_logs_bytes

    def spy_read_bytes(instance_id, *, tail, max_bytes):
        seen_bounds.append((tail, max_bytes))
        return original_read_bytes(instance_id, tail=tail, max_bytes=max_bytes)

    adapter.read_runtime_logs_bytes = spy_read_bytes
    instance = {
        "id": 20,
        "model_id": 10,
        "worker_id": 1,
        "created_at": "2026-09-25T00:00:00Z",
        "restart_count": 0,
        "pid": 20,
        "last_restart_time": None,
    }
    config = {"backend": "vLLM", "backend_parameters": RUNTIME_PARAMETERS}
    result = read_runtime_evidence(adapter, config, [instance])

    assert seen_bounds == [(2000, 2_000_000), (10_000, 2_000_000 - len(raw_window_one))]
    windows = result[0]["log_observation"]["windows"]
    assert windows[0]["bytes"] == len(raw_window_one)
    assert windows[0]["sha256"] == hashlib.sha256(raw_window_one).hexdigest()
    assert result[0]["status"] == "matched"


def test_delete_runtime_instance_once_marks_pre_send_dependency_error_not_sent():
    adapter = GPUStackAdapter(SimpleNamespace())
    for kwargs in (
        {"instance_id": 0, "timeout_seconds": 1.0},
        {"instance_id": 10, "timeout_seconds": 0.0},
        {"instance_id": 10, "timeout_seconds": 1.0},
    ):
        with pytest.raises(DependencyError) as caught:
            adapter.delete_runtime_instance_once(**kwargs)
        assert write_outcome(caught.value) == "not_sent"


@pytest.mark.parametrize("status_code", [204, 403])
def test_delete_runtime_instance_once_preserves_known_outcome_when_aclose_times_out(
    status_code,
):
    class SlowCloseTransport(httpx.MockTransport):
        async def aclose(self):
            await asyncio.sleep(5)

    sync_http = httpx.Client(
        base_url="https://gpu.example",
        headers={"Authorization": "Bearer mgmt"},
        transport=httpx.MockTransport(lambda req: httpx.Response(200)),
    )

    def factory():
        return httpx.AsyncClient(
            base_url="https://gpu.example",
            transport=SlowCloseTransport(lambda req: httpx.Response(status_code)),
            trust_env=False,
        )

    adapter = adapt_client(
        SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: sync_http),
            inference_client_factory=factory,
        )
    )
    if status_code == 204:
        adapter.delete_runtime_instance_once(20, timeout_seconds=0.1)
    else:
        with pytest.raises(APIError) as caught:
            adapter.delete_runtime_instance_once(20, timeout_seconds=0.1)
        assert caught.value.details["status_code"] == 403
        assert write_outcome(caught.value) == "failed"


@pytest.mark.parametrize(
    ("base_url", "path", "allowed"),
    [
        ("https://gpu.example", "https://GPU.EXAMPLE:443/openapi.json", True),
        ("http://gpu.example:80", "http://GPU.Example/openapi.json", True),
        ("https://gpu.example", "https://gpu.example:8443/openapi.json", False),
        ("https://gpu.example", "https://user:pw@gpu.example/openapi.json", False),
        ("https://gpu.example", "http://gpu.example:443/openapi.json", False),
    ],
)
def test_request_target_normalizes_origin_case_and_default_ports(
    base_url, path, allowed
):
    http = httpx.Client(
        base_url=base_url,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={})),
    )
    adapter = adapt_client(
        SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
    )
    if allowed:
        assert adapter._request_target("get", path, http) == path
    else:
        with pytest.raises(DependencyError):
            adapter._request_target("get", path, http)


def test_list_items_inspects_collection_signature_once_across_pages():
    pages = {
        1: {"items": [{"id": 1}], "pagination": {"page": 1, "totalPage": 3}},
        2: {"items": [{"id": 2}], "pagination": {"page": 2, "totalPage": 3}},
        3: {"items": [{"id": 3}], "pagination": {"page": 3, "totalPage": 3}},
    }

    class ThreePageCollection:
        def list(self, params=None, use_cache=False):
            return pages[params["page"]]

    adapter = adapt_client(SimpleNamespace(models=ThreePageCollection()))
    with patch(
        "gpustack_ctl.clients.gpustack_adapter.signature",
        wraps=adapter_module.signature,
    ) as spy:
        items = adapter.list_items("models", resource_name="models", paginate=True)

    assert [item["id"] for item in items] == [1, 2, 3]
    assert spy.call_count == 1


# ---------------------------------------------------------------------------
# Task 4: inference_execution, inference_protocol, benchmark, inference_smoke
# ---------------------------------------------------------------------------


def test_observe_with_deadline_uses_monotonic_clock_not_perf_counter(monkeypatch):
    # Simulate an epoch offset between time.monotonic() and time.perf_counter().
    monkeypatch.setattr(inference_execution, "monotonic", lambda: 100.0)
    monkeypatch.setattr(inference_execution, "perf_counter", lambda: 5000.0)
    observed_budgets = []

    def fake_bounded_read(seconds, operation):
        observed_budgets.append(seconds)
        return operation()

    monkeypatch.setattr(inference_execution, "bounded_read", fake_bounded_read)
    assert observe_with_deadline(105.0, lambda: "ok") == "ok"
    assert observed_budgets == [5.0]


def test_parse_stream_response_deadline_uses_monotonic_clock(monkeypatch):
    monkeypatch.setattr(inference_protocol, "monotonic", lambda: 200.0)
    monkeypatch.setattr(inference_protocol, "perf_counter", lambda: 0.0)
    response = SimpleNamespace(
        status_code=200,
        iter_lines=lambda: iter(['data: {"choices":[{"delta":{"content":"hi"}}]}']),
    )
    with pytest.raises(APIError) as caught:
        parse_stream_response(response, status=200, deadline=199.0)
    assert caught.value.code == "remote_unavailable"


def test_http_408_marks_inference_consumption_unknown():
    client, _ = make_client(lambda req: httpx.Response(408))
    report, _ = run_benchmark(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="scoped",
        prompts=["one"],
    )
    facts = report["samples"][0]["execution"]
    assert facts["http_status"] == 408
    assert facts["request_rejected"] is False
    assert facts["response_complete"] is False
    assert facts["remote_consumption_unknown"] is True
    assert report["remote_consumption_unknown"] is True


def test_stream_parser_allows_null_error_and_strips_utf8_bom():
    parser = StreamResponseParser(status=200)
    parser.feed(
        b'\xef\xbb\xbfdata: {"error": null, "choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n'
        b"\xef\xbb\xbfdata: [DONE]\n"
    )
    parsed = parser.finish()
    assert parsed["content"] == "OK"
    assert parsed["finish_reason"] == "stop"
    assert parser.done is True


def test_incomplete_stream_and_truncated_trailing_sse_keep_response_incomplete():
    # Case 1: reasoning-only stream missing [DONE]
    chunks = _reasoning_events(done=False)
    client, _ = make_client(lambda req: httpx.Response(200, stream=AsyncChunks(chunks)))
    report, _ = run_benchmark(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="scoped",
        prompts=["one"],
    )
    facts = report["samples"][0]["execution"]
    assert report["samples"][0]["error"]["validation_reason"] == "incomplete_stream"
    assert facts["response_complete"] is False
    assert facts["remote_consumption_unknown"] is True

    # Case 2: truncated trailing SSE JSON line without newline
    truncated = [b'data: {"choices":[{"delta":{"content":"hi']
    client2, _ = make_client(
        lambda req: httpx.Response(200, stream=AsyncChunks(truncated))
    )
    report2, _ = run_benchmark(
        client2,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="scoped",
        prompts=["one"],
    )
    facts2 = report2["samples"][0]["execution"]
    assert report2["samples"][0]["error"]["validation_reason"] == "invalid_json"
    assert facts2["response_complete"] is False
    assert facts2["remote_consumption_unknown"] is True


def test_inference_run_bounds_cancellation_teardown_for_hung_transport():
    unblock = asyncio.Event()

    async def scenario():
        class HungTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    # Simulate an uncooperative transport ignoring cancellation until released.
                    while not unblock.is_set():
                        with suppress(asyncio.CancelledError):
                            await asyncio.sleep(0.02)
                    raise

        client = SimpleNamespace(
            inference_client_factory=lambda: httpx.AsyncClient(
                base_url="http://gpu.example",
                transport=HungTransport(),
                trust_env=False,
            )
        )
        started = time.monotonic()
        async with InferenceRun(
            client,
            endpoint="http://gpu.example/v1/chat/completions",
            api_key="scoped",
            deadline=time.monotonic() + 0.08,
        ) as run:
            await run.execute([{"model": "qwen"}], concurrency=1, timeout_seconds=5.0)
            elapsed = time.monotonic() - started
            stop_reason = run.stop_reason
            unblock.set()
        return elapsed, stop_reason

    elapsed, stop_reason = asyncio.run(scenario())
    assert elapsed < 1.0
    assert stop_reason == "cleanup_failed"


def _hung_inference_client(hang_phase: str):
    class HungCloseStream(httpx.AsyncByteStream):
        def __init__(self, release: asyncio.Event) -> None:
            self._release = release

        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            await asyncio.sleep(10)

        async def aclose(self) -> None:
            while not self._release.is_set():
                with suppress(asyncio.CancelledError):
                    await asyncio.sleep(0.01)

    class HungTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.release = asyncio.Event()

        async def handle_async_request(self, request):
            if hang_phase == "response_close":
                return httpx.Response(200, stream=HungCloseStream(self.release))
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                while not self.release.is_set():
                    with suppress(asyncio.CancelledError):
                        await asyncio.sleep(0.01)
                raise

        async def aclose(self) -> None:
            self.release.set()

    client, _ = make_client(lambda req: httpx.Response(200))
    client.inference_client_factory = lambda: httpx.AsyncClient(
        base_url="http://gpu.example",
        transport=HungTransport(),
        trust_env=False,
    )
    return client


@pytest.mark.parametrize("hang_phase", ["send", "response_close"])
def test_run_benchmark_handles_hung_transport_without_crashing(hang_phase):
    client = _hung_inference_client(hang_phase)
    report, _ = run_benchmark(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="scoped",
        prompts=["one"],
        timeout_seconds=5.0,
        max_duration_seconds=0.2,
    )
    assert report["benchmark_success"] is False
    assert report["termination_reason"] == "cleanup_failed"
    assert report["remote_consumption_unknown"] is True
    sample = report["samples"][0]
    assert sample["sent"] is True
    assert sample["success"] is False
    assert sample["error"]["code"] == "inference_cleanup_failed"
    assert sample["execution"]["remote_consumption_unknown"] is True
    if hang_phase == "response_close":
        assert sample["execution"]["response_cleanup"] == "failed"


@pytest.mark.parametrize("hang_phase", ["send", "response_close"])
def test_run_inference_smoke_preserves_cleanup_error_for_hung_transport(hang_phase):
    client = _hung_inference_client(hang_phase)
    with pytest.raises(APIError) as caught:
        run_inference_smoke(
            client,
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="scoped",
            timeout_seconds=0.2,
            stream=True,
        )
    assert caught.value.code == "inference_smoke_failed"
    assert caught.value.details["reason"] == "inference_request_failed"
    assert caught.value.details["remote_error"]["code"] == "inference_cleanup_failed"
    assert caught.value.details["request_count"] == 1
    assert caught.value.details["remote_consumption_unknown"] is True
    execution = caught.value.details["execution"]
    assert isinstance(execution, dict)
    assert execution["request_sent"] is True
    assert execution["remote_consumption_unknown"] is True
    if hang_phase == "response_close":
        assert execution["response_cleanup"] == "failed"


def test_api_key_whitespace_is_stripped_for_header_and_smoke_redaction():
    seen_headers = []

    def handler(request):
        seen_headers.append(request.headers["authorization"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "echo secret-key-123 done"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    client, _ = make_client(handler)
    result, _ = run_inference_smoke(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="  secret-key-123  \n",
    )
    assert seen_headers == ["Bearer secret-key-123"]
    assert "secret-key-123" not in result["response_excerpt"]
    assert "[REDACTED]" in result["response_excerpt"]


@pytest.mark.parametrize(
    "bad_option",
    [
        {"iterations": True},
        {"concurrency": True},
        {"warmup": False},
        {"max_tokens": True},
        {"timeout_seconds": True},
        {"max_duration_seconds": True},
    ],
)
def test_benchmark_validators_reject_booleans(bad_option):
    client, _ = make_client(lambda req: pytest.fail("must not send requests"))
    with pytest.raises(ValidationError):
        run_benchmark(
            client,
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="scoped",
            prompts=["one"],
            **bad_option,
        )


@pytest.mark.parametrize(
    "bad_option", [{"max_tokens": True}, {"timeout_seconds": True}]
)
def test_smoke_validators_reject_booleans(bad_option):
    client, _ = make_client(lambda req: pytest.fail("must not send requests"))
    with pytest.raises(ValidationError):
        run_inference_smoke(
            client,
            management_base_url="http://gpu.example",
            route_name="qwen",
            api_key="scoped",
            **bad_option,
        )


def test_benchmark_fallback_dataset_digest_matches_load_prompts_file(tmp_path):
    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("first prompt\n\nsecond prompt\n", encoding="utf-8")
    prompts, file_digest = load_prompts_file(str(prompts_file))
    client, _ = make_client(
        lambda req: httpx.Response(
            200,
            content=b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\ndata: [DONE]\n',
        )
    )
    result, _ = run_benchmark(
        client,
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="scoped",
        prompts=prompts,
        dataset_digest=None,
    )
    assert result["load"]["dataset_digest"] == file_digest


# ---------------------------------------------------------------------------
# Task 5: rollout_store.py & instance_rollout.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exc_type", [ConnectionError, TimeoutError, BrokenPipeError])
def test_locked_rollout_does_not_swallow_caller_os_errors(tmp_path, exc_type):
    service = RolloutService()
    _, _, path = service.prepare(tmp_path)

    with pytest.raises(exc_type):
        with locked_rollout(str(path)):
            raise exc_type("network fault")

    # Lock must have been released so a subsequent acquire succeeds immediately.
    with locked_rollout(str(path)) as store:
        assert store.record["phase"] == "planned"


@pytest.mark.parametrize("err_code", [errno.EINVAL, errno.EPERM])
def test_rollout_store_save_ignores_dir_fsync_einval_and_eperm(
    tmp_path, monkeypatch, err_code
):
    service = RolloutService()
    _, _, path = service.prepare(tmp_path)
    real_fsync = os.fsync
    call_count = 0

    def selective_fsync(fd):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise OSError(err_code, "directory fsync unsupported")
        return real_fsync(fd)

    monkeypatch.setattr("gpustack_ctl.runtime.rollout_store.os.fsync", selective_fsync)
    with locked_rollout(str(path)) as store:
        store.record["phase"] = "running"
        store.save()

    assert json.loads(path.read_text())["phase"] == "running"


def test_rollout_store_save_suppresses_unlink_oserror_in_finally(tmp_path, monkeypatch):
    service = RolloutService()
    _, _, path = service.prepare(tmp_path)
    monkeypatch.setattr(
        "gpustack_ctl.runtime.rollout_store.os.replace",
        Mock(side_effect=OSError(errno.EIO, "replace failed")),
    )
    monkeypatch.setattr(
        "gpustack_ctl.runtime.rollout_store.os.unlink",
        Mock(side_effect=OSError(errno.ENOENT, "already gone")),
    )
    with locked_rollout(str(path)) as store:
        with pytest.raises(ValidationError) as caught:
            store.save()
    assert caught.value.details["reason"] == "rollout_record_write_failed"


def test_create_rollout_record_unlinks_partial_file_on_serialization_failure(
    tmp_path, monkeypatch
):
    service = RolloutService()
    _, _, valid_path = service.prepare(tmp_path)
    spec = json.loads(valid_path.read_text())["spec"]
    target = tmp_path / "failed-rollout.json"
    real_dumps = json.dumps

    def fail_on_record_dumps(obj, *args, **kwargs):
        if isinstance(obj, dict) and "record_hash" in obj:
            raise ValueError("serialization error")
        return real_dumps(obj, *args, **kwargs)

    monkeypatch.setattr(
        "gpustack_ctl.runtime.rollout_store.json.dumps",
        fail_on_record_dumps,
    )
    with pytest.raises(ValidationError) as caught:
        create_rollout_record(str(target), spec)
    assert caught.value.details["reason"] == "rollout_record_create_failed"
    assert not target.exists()


def test_instance_rollout_reverts_journal_to_pending_on_not_sent_delete(tmp_path):
    service = RolloutService()
    _, _, path = service.prepare(tmp_path)
    original_factory = service.client.inference_client_factory

    def broken_factory():
        # Succeeds during inference smoke, then fails pre-send during deletion.
        if any(req.url.path == "/v1/chat/completions" for req in service.calls):
            return "not-an-async-client"
        return original_factory()

    service.client.inference_client_factory = broken_factory
    with pytest.raises(DependencyError) as caught:
        execute(service, path)
    assert write_outcome(caught.value) == "not_sent"
    assert caught.value.data["remote_write"] is False
    assert caught.value.data["deletion_attempts"] == [
        {"instance_id": 20, "request_outcome": "not_sent"}
    ]
    assert json.loads(path.read_text())["deletions"] == {"20": "pending"}
    assert not deletions(service)

    # Restoring the factory allows resuming without stranding the journal.
    service.client.inference_client_factory = original_factory
    resumed = execute(service, path)
    assert resumed["rollout"]["phase"] == "complete"
    assert deletions(service) == ["/v2/model-instances/20"]


def test_instance_rollout_keyboard_interrupt_preserves_int_inference_requests(
    tmp_path, monkeypatch
):
    service = RolloutService()
    _, _, path = service.prepare(tmp_path)
    monkeypatch.setattr(
        "gpustack_ctl.runtime.instance_rollout.run_inference_smoke",
        Mock(side_effect=KeyboardInterrupt),
    )
    with pytest.raises(UserActionRequiredError) as caught:
        execute(service, path)
    report = caught.value.data
    assert type(report["inference_requests"]) is int
    assert report["inference_requests"] == 0
    assert report["remote_consumption_unknown"] is True
    assert report["smoke"]["request_count"] == 0


# ---------------------------------------------------------------------------
# Task 6: operation_records.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phase", ["write", "flush", "fsync"])
def test_write_result_document_is_atomic_and_cleans_temp_on_fault(tmp_path, phase):
    path = tmp_path / "atomic-result.json"
    payload = render_success(summary="Done.", data={"request_outcome": "succeeded"})
    with result_file_fault(phase) as streams, pytest.raises(CLIError) as caught:
        with private_result_file(str(path)) as destination:
            write_operation_result(destination, payload)
    assert caught.value.code == "result_file_write_failed"
    assert len(streams) == 1 and streams[0].closed and streams[0].close_count == 1
    # Destination never exposes partial/un-fsynced JSON, and temp file is removed.
    assert path.read_bytes() == b""
    assert path.stat().st_mode & 0o777 == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["atomic-result.json"]


def test_write_result_document_atomic_replace_failure_cleans_temp(
    tmp_path, monkeypatch
):
    path = tmp_path / "replace-fail.json"
    monkeypatch.setattr(
        "gpustack_ctl.runtime.operation_records.os.replace",
        Mock(side_effect=OSError(errno.EXDEV, "replace failed")),
    )
    with pytest.raises(CLIError) as caught:
        with reserve_result_file(str(path)) as destination:
            write_result_document(
                destination, {"ok": True, "data": {}}, evidence={"id": 1}
            )
    assert caught.value.code == "result_file_write_failed"
    assert path.read_bytes() == b""
    assert [p.name for p in tmp_path.iterdir()] == ["replace-fail.json"]


def test_write_result_document_rejects_nan_without_leaving_temp_or_partial_file(
    tmp_path,
):
    path = tmp_path / "nan-fail.json"
    with pytest.raises(CLIError) as caught:
        with reserve_result_file(str(path)) as destination:
            write_result_document(
                destination, {"metric": float("nan")}, evidence={"id": 1}
            )
    assert caught.value.code == "result_file_write_failed"
    assert path.read_bytes() == b""
    assert [p.name for p in tmp_path.iterdir()] == ["nan-fail.json"]


@pytest.mark.parametrize(
    "target",
    [
        "gpustack_ctl.core.file_input.tempfile.mkstemp",
        "gpustack_ctl.core.file_input.os.fchmod",
        "gpustack_ctl.core.file_input.os.fdopen",
    ],
)
def test_reserve_result_file_unlinks_destination_on_temp_setup_failure(
    tmp_path, monkeypatch, target
):
    path = tmp_path / "setup-fail.json"
    monkeypatch.setattr(target, Mock(side_effect=OSError(errno.ENOSPC, "disk full")))
    with pytest.raises(ValidationError) as caught:
        with reserve_result_file(str(path)):
            pytest.fail("reservation failure must not yield")
    assert caught.value.details["reason"] == "result_file_unavailable"
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_reserve_result_file_never_unlinks_preexisting_destination(tmp_path):
    path = tmp_path / "existing.json"
    path.write_text("keep-me", encoding="utf-8")
    with pytest.raises(ValidationError) as caught:
        with reserve_result_file(str(path)):
            pytest.fail("existing destination must not yield")
    assert caught.value.details["reason"] == "result_file_unavailable"
    assert path.read_text(encoding="utf-8") == "keep-me"


# ---------------------------------------------------------------------------
# Task 7: vllm_runtime.py & runtime_evidence.py
# ---------------------------------------------------------------------------


def test_runtime_evidence_splits_log_lines_once(monkeypatch):
    with patch(
        "gpustack_ctl.runtime.runtime_evidence._iter_log_lines",
        wraps=runtime_evidence._iter_log_lines,
    ) as spy:
        analysis = runtime_evidence.analyze_runtime_evidence(
            log_text="\n".join(
                [
                    "Model files are ready.",
                    "Started model instance demo on ports [40030]",
                ]
            ),
            selected_instance={"state": "starting", "download_progress": 100},
        )
    assert spy.call_count == 1
    assert [c["code"] for c in analysis["probable_causes"]] == [
        "runtime_readiness_not_reported"
    ]


@pytest.mark.parametrize(
    ("kv_repr", "expected_status"),
    [
        ("kv_cache_dtype=fp8", "matched"),
        ("kv_cache_dtype='fp8'", "matched"),
        ('kv_cache_dtype="fp8"', "matched"),
        ("kv_cache_dtype='fp8\"", "unknown"),
    ],
)
def test_vllm_runtime_parses_quoted_engine_values(kv_repr, expected_status):
    config = {"backend": "vLLM", "backend_parameters": RUNTIME_PARAMETERS}
    logs = startup_logs(262144).replace("kv_cache_dtype=fp8", kv_repr)
    result = parse_startup(config, logs)
    check = next(item for item in result["checks"] if item["field"] == "kv-cache-dtype")
    assert check["status"] == expected_status


def test_vllm_runtime_accepts_int_float_equivalence_but_rejects_bool():
    config = {
        "backend": "vLLM",
        "backend_parameters": ["--max-model-len=8192", "--gpu-memory-utilization=1"],
    }
    base_log = (
        "(APIServer pid=1) INFO 10-15 23:38:40 [api_utils.py:272] non-default args: "
        "{'gpu_memory_utilization': 1}\n"
        "(EngineCore_DP0 pid=2) INFO 10-15 23:38:41 [core.py:92] "
        "Initializing a V1 LLM engine (v0.30.0) with config: max_seq_len=8192\n"
    )
    matched = parse_startup(config, base_log)
    assert matched["status"] == "matched"

    bool_log = base_log.replace(
        "{'gpu_memory_utilization': 1}", "{'gpu_memory_utilization': True}"
    )
    mismatched = parse_startup(config, bool_log)
    assert mismatched["status"] == "mismatched"


@pytest.mark.parametrize(
    "runner_file",
    ["gpu_model_runner.py", "npu_model_runner.py", "xpu_model_runner.py"],
)
def test_vllm_runtime_matches_platform_model_runner_graph_capture(runner_file):
    config = {
        "backend": "vLLM",
        "backend_parameters": [
            "--max-model-len=8192",
            '--compilation-config={"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}',
        ],
    }
    logs = "\n".join(
        [
            "(EngineCore_DP0 pid=2) INFO 10-15 23:38:41 [core.py:92] "
            "Initializing a V1 LLM engine (v0.30.0) with config: "
            "max_seq_len=8192, enforce_eager=False, "
            "compilation_config={'cudagraph_mode': <CUDAGraphMode.FULL_DECODE_ONLY: 1>, "
            "'cudagraph_capture_sizes': [1]}",
            f"(EngineCore_DP0 pid=2) INFO 10-15 23:39:00 [{runner_file}:412] "
            "Graph capturing finished in 1.5 secs, took 0.25 GiB",
        ]
    )
    result = parse_startup(config, logs)
    assert result["status"] == "matched", result


# ---------------------------------------------------------------------------
# Task 8: read_deadline.py
# ---------------------------------------------------------------------------


def test_read_timeout_rejects_unrestorable_c_sigalrm_handler(monkeypatch):
    real_getsignal = signal.getsignal
    real_signal = signal.signal
    sigalrm_calls = []

    def fake_getsignal(sig):
        if sig == signal.SIGALRM:
            return None
        return real_getsignal(sig)

    def spy_signal(sig, handler):
        if sig == signal.SIGALRM:
            sigalrm_calls.append(handler)
        return real_signal(sig, handler)

    monkeypatch.setattr(read_deadline.signal, "getsignal", fake_getsignal)
    monkeypatch.setattr(read_deadline.signal, "signal", spy_signal)

    with pytest.raises(DependencyError) as validate_caught:
        read_deadline.validate_read_deadline_runtime()
    assert validate_caught.value.details == {"reason": "read_deadline_timer_in_use"}

    with pytest.raises(DependencyError) as timeout_caught:
        with read_deadline.read_timeout(5.0):
            pytest.fail(
                "read_timeout must not enter with an external C SIGALRM handler"
            )
    assert timeout_caught.value.details == {"reason": "read_deadline_timer_in_use"}
    assert sigalrm_calls == []
    assert read_deadline._deadline_active is False


def test_benchmark_and_smoke_deadlines_use_monotonic_clock():
    # Static sanity check that both modules import and use monotonic for deadlines.
    assert benchmark.monotonic is time.monotonic
    assert inference_smoke.monotonic is time.monotonic
    assert trial_measurement.time.monotonic is time.monotonic
