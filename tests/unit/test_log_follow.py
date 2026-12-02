from __future__ import annotations

import json
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.errors import APIError, UserActionRequiredError
from gpustack_ctl.models.log_follow import follow_model_logs
from gpustack_ctl.models.model_observation import ModelSelector
from gpustack_ctl.output.event_stream import EventStream

pytestmark = pytest.mark.slow


class Chunks(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __iter__(self):
        for chunk in self.chunks:
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk

    def close(self):
        self.closed = True


class Collection:
    def __init__(self, items):
        self.items = items

    def get(self, item_id, use_cache=False):
        for item in self.items:
            if item["id"] == item_id:
                return item
        raise APIError(
            "not found", code="remote_not_found", details={"status_code": 404}
        )

    def list(self, params=None, use_cache=False):
        return {
            "items": self.items,
            "pagination": {"totalPage": 1, "total": len(self.items)},
        }


def make_client(handler):
    requests = []

    def dispatch(request):
        requests.append(request)
        if request.url.path.endswith("/models/42"):
            return httpx.Response(200, json=client.models.items[0])
        if request.url.path.endswith("/model-instances"):
            return httpx.Response(
                200,
                json={
                    "items": client.model_instances.items,
                    "pagination": {
                        "totalPage": 1,
                        "total": len(client.model_instances.items),
                    },
                },
            )
        if request.url.path.endswith("/model-instances/7"):
            instance = next(
                (i for i in client.model_instances.items if i["id"] == 7), None
            )
            return (
                httpx.Response(200, json=instance) if instance else httpx.Response(404)
            )
        if request.url.path.endswith("/log-options"):
            return httpx.Response(404, text="not available")
        return handler(request)

    http = httpx.Client(
        base_url="https://example.test/v2/",
        headers={"Authorization": "Bearer test"},
        transport=httpx.MockTransport(dispatch),
    )
    client = SimpleNamespace(
        models=Collection(
            [{"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 0}]
        ),
        model_instances=Collection([{"id": 7, "model_id": 42, "state": "starting"}]),
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
    )
    return client, requests


def follow(client, *, stream=None):
    output = stream if stream is not None else StringIO()
    events = EventStream(output, jsonl=True)
    follow_model_logs(
        client,
        selector=ModelSelector(model_id=42),
        events=events,
        instance_id=None,
        worker_id=None,
        container_name=None,
        tail=20,
    )
    return [json.loads(line) for line in output.getvalue().splitlines()]


def test_stream_decodes_split_utf8_and_keeps_one_source_and_credentials():
    encoded = "下载完成\nready\n".encode()
    chunks = Chunks([encoded[:2], encoded[2:8], encoded[8:]])
    client, requests = make_client(lambda r: httpx.Response(200, stream=chunks))
    events = follow(client)
    assert (
        "".join(e["data"]["text"] for e in events if e["type"] == "log")
        == "下载完成\nready\n"
    )
    assert events[0]["type"] == "start" and events[-1]["type"] == "end"
    assert {e["identity"]["instance_id"] for e in events} == {7}
    log_request = next(r for r in requests if r.url.path.endswith("/logs"))
    assert log_request.headers["authorization"] == "Bearer test"
    assert log_request.url.params["follow"] == "true"
    assert log_request.url.params["tail"] == "20"
    assert chunks.closed


def test_reconnect_is_bounded_even_when_each_connection_produces_logs():
    streams = []

    def handler(request):
        chunks = Chunks([b"same message\n", httpx.ReadError("lost")])
        streams.append(chunks)
        return httpx.Response(200, stream=chunks)

    client, requests = make_client(handler)
    output = StringIO()
    with (
        patch("gpustack_ctl.models.log_follow.sleep") as sleep,
        pytest.raises(APIError),
    ):
        follow(client, stream=output)
    assert [c.args[0] for c in sleep.call_args_list] == [1, 2, 4]
    assert len(streams) == 4 and all(s.closed for s in streams)
    events = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len([e for e in events if e["type"] == "log"]) == 4
    assert (
        len([e for e in events if e["data"].get("code") == "log_continuity_unknown"])
        == 3
    )
    assert len({r.url.path for r in requests if r.url.path.endswith("/logs")}) == 1


@pytest.mark.parametrize("status", [401, 403, 400])
def test_permanent_errors_do_not_retry(status):
    client, requests = make_client(lambda r: httpx.Response(status))
    with (
        patch("gpustack_ctl.models.log_follow.sleep") as sleep,
        pytest.raises(APIError),
    ):
        follow(client)
    sleep.assert_not_called()
    assert len([r for r in requests if r.url.path.endswith("/logs")]) == 1


def test_replacement_instance_is_not_followed():
    def handler(request):
        client.model_instances.items = [{"id": 8, "model_id": 42, "state": "starting"}]
        return httpx.Response(404)

    client, requests = make_client(handler)
    with pytest.raises(UserActionRequiredError) as error:
        follow(client)
    assert error.value.details["reason"] == "log_instance_disappeared"
    assert not any("/8/" in r.url.path for r in requests)


def test_log_404_is_not_assumed_to_mean_instance_deleted():
    client, _ = make_client(lambda r: httpx.Response(404))
    with pytest.raises(APIError) as error:
        follow(client)
    assert error.value.code == "remote_not_found"


def test_long_retry_after_does_not_hammer_server():
    client, _ = make_client(
        lambda r: httpx.Response(429, headers={"Retry-After": "60"})
    )
    with (
        patch("gpustack_ctl.models.log_follow.sleep") as sleep,
        pytest.raises(APIError) as error,
    ):
        follow(client)
    assert error.value.details["retry_after_seconds"] == 60
    sleep.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ["models", "logs", "--id", "42", "--output", "jsonl"],
        ["models", "logs", "--id", "42", "--follow", "--output", "jsonl", "--previous"],
        [
            "models",
            "logs",
            "--id",
            "42",
            "--follow",
            "--output",
            "jsonl",
            "--tail",
            "0",
        ],
        ["models", "list", "--output", "jsonl"],
        ["deploy", "apply", "--plan-file", "absent", "--progress", "plain"],
    ],
)
def test_invalid_combinations_fail_before_context_or_remote_access(args):
    with (
        patch("gpustack_ctl.cli.create_context") as context,
        patch("sys.stdout", StringIO()),
    ):
        assert main(args) == 2
    context.assert_not_called()


@pytest.mark.parametrize("tail", ["0", "-2"])
def test_invalid_follow_tail_keeps_argument_error_without_loading_settings(tail):
    stdout = StringIO()
    with (
        patch("gpustack_ctl.cli.create_context") as context,
        patch("sys.stdout", stdout),
    ):
        code = main(
            [
                "models",
                "logs",
                "--id",
                "42",
                "--follow",
                "--output",
                "jsonl",
                "--tail",
                tail,
            ]
        )
    events = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert code == 2
    assert events[0]["data"]["code"] == "argument_error"
    assert events[-1]["type"] == "end"
    context.assert_not_called()


def test_cli_follow_forwards_tail_all_without_rejecting_it():
    from gpustack_ctl.core.context import CLIContext

    chunks = Chunks([b"ready\n"])
    client, requests = make_client(lambda r: httpx.Response(200, stream=chunks))
    context = CLIContext(
        None, "jsonl", False, False, "models logs", "test", lambda s: client
    )
    stdout = StringIO()
    with (
        patch("gpustack_ctl.cli.create_context", return_value=context),
        patch("sys.stdout", stdout),
    ):
        code = main(
            [
                "models",
                "logs",
                "--id",
                "42",
                "--follow",
                "--output",
                "jsonl",
                "--tail",
                "-1",
            ]
        )
    assert code == 0, stdout.getvalue()
    log_requests = [r for r in requests if r.url.path.endswith("/logs")]
    assert len(log_requests) == 1
    assert log_requests[0].url.params["tail"] == "-1"
    assert chunks.closed


def test_jsonl_configuration_error_remains_parseable():
    from gpustack_ctl.core.errors import ConfigError

    stdout = StringIO()
    with (
        patch(
            "gpustack_ctl.cli.create_context",
            side_effect=ConfigError("missing settings"),
        ),
        patch("sys.stdout", stdout),
    ):
        assert (
            main(["models", "logs", "--id", "42", "--follow", "--output", "jsonl"]) == 3
        )
    events = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [event["type"] for event in events] == ["error", "end"]
    assert events[-1]["data"]["exit_code"] == 3


@pytest.mark.parametrize("failure,code", [(None, 0), (KeyboardInterrupt(), 6)])
def test_cli_stream_termination_closes_response_without_final_json_document(
    failure, code
):
    from gpustack_ctl.core.context import CLIContext

    chunks = Chunks([b"ready\n", *([failure] if failure is not None else [])])
    client, _ = make_client(lambda r: httpx.Response(200, stream=chunks))
    context = CLIContext(
        None, "jsonl", False, False, "models logs", "test", lambda s: client
    )
    stdout = StringIO()
    with (
        patch("gpustack_ctl.cli.create_context", return_value=context),
        patch("sys.stdout", stdout),
    ):
        assert (
            main(["models", "logs", "--id", "42", "--follow", "--output", "jsonl"])
            == code
        )
    events = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert chunks.closed
    assert events[-1]["type"] == "end" and events[-1]["data"]["exit_code"] == code
    assert not any("ok" in event for event in events)
    assert [event["sequence"] for event in events] == list(range(1, len(events) + 1))


def test_closed_downstream_releases_the_log_connection():
    from gpustack_ctl.core.context import CLIContext

    class ClosedOnLog(StringIO):
        def write(self, value):
            if '"type": "log"' in value:
                raise BrokenPipeError()
            return super().write(value)

    chunks = Chunks([b"ready\n", b"more\n"])
    client, _ = make_client(lambda r: httpx.Response(200, stream=chunks))
    context = CLIContext(
        None, "jsonl", False, False, "models logs", "test", lambda s: client
    )
    with (
        patch("gpustack_ctl.cli.create_context", return_value=context),
        patch("sys.stdout", ClosedOnLog()),
    ):
        assert (
            main(["models", "logs", "--id", "42", "--follow", "--output", "jsonl"]) == 0
        )
    assert chunks.closed


def test_unterminated_long_line_is_emitted_in_bounded_fragments():
    text = b"x" * 200000
    client, _ = make_client(lambda r: httpx.Response(200, stream=Chunks([text])))
    events = follow(client)
    logs = [e["data"]["text"] for e in events if e["type"] == "log"]
    assert "".join(logs).encode() == text
    assert all(len(part) <= 65536 for part in logs)


def test_real_sdk_and_http_transport_stream_from_management_endpoint():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from urllib.parse import urlsplit

    from gpustack_ctl.clients.gpustack_client import build_client
    from gpustack_ctl.core.config import Settings

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            requests.append((self.path, self.headers.get("Authorization")))
            bodies = {
                "/v2/models/42": {
                    "id": 42,
                    "name": "demo",
                    "replicas": 1,
                    "ready_replicas": 0,
                },
                "/v2/model-instances": {
                    "items": [{"id": 7, "model_id": 42, "state": "starting"}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                "/v2/model-instances/7": {"id": 7, "model_id": 42, "state": "starting"},
            }
            if path.endswith("/logs"):
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()
                for chunk in [b"hello ", "世界\n".encode()]:
                    self.wfile.write(chunk)
                    self.wfile.flush()
            else:
                self.send_response(200 if path in bodies else 404)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(bodies.get(path, {})).encode())

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = None
    try:
        client = build_client(
            Settings(
                gpustack_url=f"http://127.0.0.1:{server.server_port}",
                gpustack_api_key="test",
            )
        )
        events = follow(client)
        assert (
            "".join(e["data"]["text"] for e in events if e["type"] == "log")
            == "hello 世界\n"
        )
        assert events[-1]["data"]["exit_code"] == 0
        log_path, authorization = next(r for r in requests if "/logs?" in r[0])
        assert (
            log_path.startswith("/v2/model-instances/7/logs?")
            and "follow=true" in log_path
        )
        assert authorization == "Bearer test"
    finally:
        if client is not None:
            client.http_client.get_httpx_client().close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
