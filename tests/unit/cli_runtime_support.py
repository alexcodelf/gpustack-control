"""Shared local HTTP fixtures for independent CLI measurement and recovery tests."""

from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import sys
import threading
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from tests.unit.configuration_support import (
    RUNTIME_METADATA,
    RUNTIME_PARAMETERS,
    startup_logs,
)
from tests.unit.recovery_workflow_support import invoke
from tests.unit.rollout_support import Service


class TrialService(Service):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.inference_hook = None

    def handler(self, request):
        if request.url.path == "/v1/chat/completions" and json.loads(
            request.content
        ).get("stream"):
            self.calls.append(request)
            if self.inference_hook:
                self.inference_hook()
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"OK"}}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: {"choices":[],"usage":{"completion_tokens":2}}\n\ndata: [DONE]\n\n',
            )
        return super().handler(request)


def save(path: Path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    path.chmod(0o600)
    return str(path)


def prepare_baseline(tmp_path, service):
    code, result, _ = invoke(
        service.client,
        [
            "models",
            "snapshot",
            "create",
            "--route",
            "demo",
            "--save-to",
            str(tmp_path / "baseline.json"),
        ],
    )
    assert code == 0, result
    (tmp_path / "prompts.txt").write_text("Reply OK.\n", encoding="utf-8")
    return service


class RuntimeService(TrialService):
    def __init__(self):
        super().__init__()
        self.runtime_contexts = {20: 262144}
        self.drop_put_response = False
        self.drop_delete_response = False
        self.drop_inference_response = False

    def handler(self, request):
        path = request.url.path
        if path.endswith("/logs"):
            self.calls.append(request)
            identifier = int(path.split("/")[-2])
            if self.log_hook:
                self.log_hook()
            return httpx.Response(
                200, text=startup_logs(self.runtime_contexts[identifier])
            )
        if path == "/v1/chat/completions" and not self.key_ok:
            self.calls.append(request)
            return httpx.Response(401)
        result = super().handler(request)
        if request.method == "DELETE":
            for instance in self.instances:
                self.runtime_contexts.setdefault(
                    instance["id"], self.model["meta"]["max_model_len"]
                )
        return result


@contextmanager
def http_cli(tmp_path, service=None, *, base_path=""):
    service = RuntimeService() if service is None else service
    service.wire_calls = []

    class Handler(BaseHTTPRequestHandler):
        def handle_request(self):
            content = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            request = httpx.Request(
                self.command,
                f"http://127.0.0.1:{self.server.server_port}{self.path}",
                headers=dict(self.headers),
                content=content,
            )
            service.wire_calls.append(request)
            if base_path and request.url.path.startswith(base_path + "/"):
                request = httpx.Request(
                    self.command,
                    str(request.url.copy_with(path=request.url.path[len(base_path) :])),
                    headers=dict(request.headers),
                    content=content,
                )
            result = (
                httpx.Response(getattr(service, "duplicate_prefix_status", 404))
                if request.url.path.startswith("/v2/v2/")
                else service.handler(request)
            )
            if result.extensions.get("drop_connection"):
                self.close_connection = True
                return
            if (
                self.command == "PUT"
                and request.url.path == "/v2/models/10"
                and service.drop_put_response
            ):
                service.drop_put_response = False
                self.close_connection = True
                return
            if (
                self.command == "DELETE"
                and request.url.path.startswith("/v2/model-instances/")
                and service.drop_delete_response
            ):
                service.drop_delete_response = False
                self.close_connection = True
                return
            if (
                self.command == "POST"
                and request.url.path == "/v1/chat/completions"
                and service.drop_inference_response
            ):
                service.drop_inference_response = False
                self.close_connection = True
                return
            self.send_response(result.status_code)
            self.send_header("Content-Length", str(len(result.content)))
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(result.content)

        do_GET = handle_request
        do_POST = handle_request
        do_PUT = handle_request
        do_DELETE = handle_request

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    root = Path(__file__).resolve().parents[2]
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GPUSTACK_")}
    environment.update(
        GPUSTACK_URL=f"http://127.0.0.1:{server.server_port}{base_path}",
        GPUSTACK_API_KEY="management-test",
        GPUSTACK_INFERENCE_API_KEY="scoped-test",
        NO_PROXY="127.0.0.1",
        PYTHONFAULTHANDLER="1",
        PYTHONPATH=str(root / "src"),
        XDG_CONFIG_HOME=str(tmp_path),
    )

    installed = os.environ.get("GPUSTACK_TEST_CLI_BIN")
    entry = [installed] if installed else [sys.executable, "-B", "-m", "gpustack_ctl"]
    if installed:
        environment.pop("PYTHONPATH", None)
        environment.pop("PYTHONHOME", None)

    def cli(*args, expected=0):
        completed = subprocess.run(
            [
                *entry,
                *map(str, args),
                "--output",
                "json",
            ],
            cwd=tmp_path if installed else root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=45,
        )
        if completed.returncode != expected:
            termination = (
                signal.Signals(-completed.returncode).name
                if completed.returncode < 0
                else "no signal"
            )
            raise AssertionError(
                f"CLI exit code: expected {expected}, got {completed.returncode} "
                f"({termination})\n"
                f"runner_python={platform.python_version()}; "
                f"platform={platform.platform()}; entry={entry[0]}\n"
                f"stdout={completed.stdout!r}; stderr={completed.stderr!r}"
            )
        result = json.loads(completed.stdout)
        assert result["ok"] == (expected == 0)
        assert (
            "management-test" not in completed.stdout
            and "scoped-test" not in completed.stdout
        )
        return result

    try:
        yield service, cli, environment
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def candidate(cli, tmp_path, *, baseline=None):
    change = {
        "backend_parameters": ["--max-model-len=131072", *RUNTIME_PARAMETERS[1:]],
        "meta": {**RUNTIME_METADATA, "max_model_len": 131072},
    }
    path = tmp_path / "candidate.json"
    cli(
        "deploy",
        "plan",
        "--model-id",
        "10",
        "--route-id",
        "7",
        "--change-json",
        json.dumps(change),
        "--save-to",
        path,
        *(["--baseline-snapshot", baseline] if baseline else []),
    )
    return str(path)
