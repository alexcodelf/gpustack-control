"""Real HTTP and OS-process tests for the same public inference commands."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from gpustack_ctl.clients.gpustack_client import build_client
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import APIError
from gpustack_ctl.inference.benchmark import run_benchmark
from gpustack_ctl.inference.inference_smoke import run_inference_smoke

pytestmark = pytest.mark.slow


@contextmanager
def local_server(mode, *, stream_body=None):
    calls = []
    release = threading.Event()
    inference_started = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append(
                (
                    self.path,
                    self.headers.get("Authorization"),
                    self.headers.get("X-Organization-Id"),
                )
            )
            path = urlsplit(self.path).path
            if path.endswith("model-routes"):
                body = {
                    "items": [
                        {
                            "id": 3,
                            "name": "qwen",
                            "effective_name": "team/qwen",
                            "ready_targets": 1,
                            "targets": 1,
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                }
            elif path.endswith("model-route-targets"):
                body = {
                    "items": [{"id": 8, "route_id": 3, "model_id": 10}],
                    "pagination": {"totalPage": 1, "total": 1},
                }
            else:
                body = {"id": 10, "name": "qwen", "replicas": 1, "cluster_id": 2}
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            calls.append(
                (
                    self.path,
                    self.headers.get("Authorization"),
                    self.headers.get("X-Organization-Id"),
                )
            )
            inference_started.set()
            with suppress(BrokenPipeError, ConnectionResetError):
                if mode == "silent_headers":
                    release.wait(5)
                self.send_response(200)
                if stream_body is not None:
                    self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.flush()
                if stream_body is not None:
                    self.wfile.write(stream_body)
                    return
                if mode == "silent_body":
                    release.wait(5)
                elif mode == "trickle":
                    for _ in range(100):
                        self.wfile.write(b" ")
                        self.wfile.flush()
                        if release.wait(0.01):
                            break
                self.wfile.write(
                    b'{"choices":[{"message":{"content":"OK"},"finish_reason":"stop"}]}'
                )

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/gateway", calls, inference_started
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_real_sdk_reuses_connection_settings_without_reusing_closed_async_clients():
    with local_server("success") as (url, calls, _):
        client = build_client(Settings(url, "admin-secret", "42"))
        try:
            for _ in range(2):
                result, _ = run_inference_smoke(
                    client,
                    management_base_url=url,
                    route_name="qwen",
                    api_key="scoped-secret",
                )
                assert result["smoke_success"]
            assert (
                sum(
                    path.endswith("/gateway/v1/chat/completions")
                    for path, _, _ in calls
                )
                == 2
            )
            assert all(org == "42" for _, _, org in calls)
            for path, auth, _ in calls:
                assert auth == (
                    "Bearer scoped-secret" if "/v1/" in path else "Bearer admin-secret"
                )
        finally:
            client.http_client.get_httpx_client().close()


def test_real_http_reasoning_measurement_does_not_certify_smoke():
    from tests.unit.test_reasoning_benchmark import _reasoning_events

    with local_server("success", stream_body=b"".join(_reasoning_events())) as (
        url,
        calls,
        _,
    ):
        client = build_client(Settings(url, "admin-secret", "42"))
        try:
            report, _ = run_benchmark(
                client,
                management_base_url=url,
                route_name="qwen",
                api_key="scoped-secret",
                prompts=["one"],
                max_duration_seconds=5,
            )
            assert report["benchmark_success"] is True
            assert report["samples"][0]["final_text_present"] is False
            assert report["samples"][0]["output_tokens"] == 8
            with pytest.raises(APIError) as caught:
                run_inference_smoke(
                    client,
                    management_base_url=url,
                    route_name="qwen",
                    api_key="scoped-secret",
                    stream=True,
                )
            assert (
                caught.value.details["remote_error"]["validation_reason"]
                == "empty_text"
            )
            inference_calls = [call for call in calls if "/v1/" in call[0]]
            assert len(inference_calls) == 2
            assert all(auth == "Bearer scoped-secret" for _, auth, _ in inference_calls)
            assert "private-thinking" not in json.dumps(report)
        finally:
            client.http_client.get_httpx_client().close()


@pytest.mark.parametrize("mode", ["silent_headers", "silent_body", "trickle"])
def test_real_http_smoke_deadline_includes_headers_and_complete_json_body(mode):
    with local_server(mode) as (url, calls, _):
        client = build_client(Settings(url, "admin", "42"))
        client.http_client.get_httpx_client()
        started = time.monotonic()
        try:
            with pytest.raises(APIError) as caught:
                run_inference_smoke(
                    client,
                    management_base_url=url,
                    route_name="qwen",
                    api_key="scoped",
                    timeout_seconds=0.2,
                )
            assert time.monotonic() - started < 0.8
            assert caught.value.code == "inference_smoke_failed"
            assert len([p for p, _, _ in calls if "/v1/" in p]) == 1
        finally:
            client.http_client.get_httpx_client().close()


def test_sigint_cancels_silent_benchmark_and_returns_partial_results():
    import selectors
    import signal

    with local_server("silent_body") as (url, _, inference_started):
        source = """
import json, sys
from gpustack_ctl.inference.benchmark import run_benchmark
from gpustack_ctl.clients.gpustack_client import build_client
from gpustack_ctl.core.config import Settings
client = build_client(Settings(sys.argv[1], "admin", "42"))
print("READY", flush=True)
result, _ = run_benchmark(client, management_base_url=sys.argv[1], route_name="qwen", api_key="scoped", prompts=["one"], iterations=3, max_duration_seconds=10, timeout_seconds=10)
client.http_client.get_httpx_client().close()
print(json.dumps({"counts": result["counts"], "reason": result["termination_reason"], "interrupted": result["interrupted"]}))
"""
        proc = subprocess.Popen(
            [sys.executable, "-B", "-c", source, url],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=Path(__file__).resolve().parents[2],
        )
        try:
            # Separate interpreter/SDK cold startup from the cancellation bound.
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                assert selector.select(10), "Child did not complete startup"
                assert proc.stdout.readline().strip() == "READY"
            assert inference_started.wait(3), "Inference did not start after readiness"
            proc.send_signal(signal.SIGINT)
            stdout, stderr = proc.communicate(timeout=2)
            assert proc.returncode == 0, stderr
            result = json.loads(stdout)
            assert result["reason"] == "user_interrupted" and result["interrupted"]
            assert result["counts"]["sent"] == 1 and result["counts"]["cancelled"] == 2
            assert "Traceback" not in stderr
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=2)


def test_benchmark_process_exits_without_waiting_for_silent_http_request():
    with local_server("silent_headers") as (url, _, _):
        source = """
import json, sys
from gpustack_ctl.inference.benchmark import run_benchmark
from gpustack_ctl.clients.gpustack_client import build_client
from gpustack_ctl.core.config import Settings
client = build_client(Settings(sys.argv[1], "admin", "42"))
client.http_client.get_httpx_client()
print("READY", flush=True)
result, _ = run_benchmark(client, management_base_url=sys.argv[1], route_name="qwen", api_key="scoped", prompts=["one"], iterations=3, max_duration_seconds=0.25, timeout_seconds=3)
client.http_client.get_httpx_client().close()
print(json.dumps({"counts": result["counts"], "reason": result["termination_reason"], "unknown": result["remote_consumption_unknown"]}), flush=True)
"""
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.Popen(
            [sys.executable, "-B", "-c", source, url],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=Path(__file__).resolve().parents[2],
            env=env,
        )
        try:
            assert proc.stdout.readline().strip() == "READY"
            started = time.monotonic()
            stdout, stderr = proc.communicate(timeout=2)
            elapsed = time.monotonic() - started
            assert proc.returncode == 0, stderr
            assert elapsed < 1.2
            result = json.loads(stdout)
            assert result["counts"]["sent"] == 1
            assert result["counts"]["cancelled"] == 2
            assert result["reason"] == "deadline_exceeded" and result["unknown"]
            assert "Traceback" not in stderr
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=2)
