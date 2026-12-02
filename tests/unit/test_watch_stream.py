"""Unit tests for shared collection watch streaming helpers."""

from __future__ import annotations

import argparse
import json
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.clients.watch_stream import (
    MAX_WATCH_EVENTS_LIMIT,
    register_watch_options,
    validate_watch_arguments,
    watch_collection,
)
from gpustack_ctl.core.cli_schema import GLOBAL_OPTION_DESTS, extract_parser_schema
from gpustack_ctl.core.errors import APIError, ArgumentError
from gpustack_ctl.output.event_stream import EventStream


class _Chunks(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes | BaseException]) -> None:
        self._chunks = chunks
        self.closed = False

    def __iter__(self):
        for chunk in self._chunks:
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk

    def close(self) -> None:
        self.closed = True


def _mock_client(handler):
    requests: list[httpx.Request] = []

    def dispatch(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    http = httpx.Client(
        base_url="https://gpustack.example/v2/",
        headers={"Authorization": "Bearer mgmt-secret"},
        transport=httpx.MockTransport(dispatch),
    )
    client = SimpleNamespace(
        base_url="https://gpustack.example/v2/",
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        close=http.close,
    )
    return client, requests


def test_register_watch_options_schema_and_validation() -> None:
    parser = argparse.ArgumentParser(prog="test")
    register_watch_options(parser)
    schema = extract_parser_schema(parser, exclude_dests=GLOBAL_OPTION_DESTS)
    props = schema["arguments_schema"]["properties"]
    assert props["watch"]["type"] == "boolean"
    assert props["watch_timeout"]["type"] == "number"
    assert props["watch_timeout"]["default"] == 60.0
    assert props["max_events"]["type"] == "integer"

    parsed = parser.parse_args(
        ["--watch", "--watch-timeout", "12.5", "--max-events", "25"]
    )
    assert parsed.watch is True
    assert parsed.watch_timeout == 12.5
    assert parsed.max_events == 25

    validate_watch_arguments(parsed, output_mode="pretty")
    validate_watch_arguments(parsed, output_mode="jsonl")
    validate_watch_arguments(parsed, output_mode="json")

    for bad_timeout in ("0", "-5", "3600.1", "nan", "inf"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--watch-timeout", bad_timeout])

    for bad_max in ("0", "-1"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--max-events", bad_max])

    over_cap = parser.parse_args(["--max-events", str(MAX_WATCH_EVENTS_LIMIT + 1)])
    with pytest.raises(ArgumentError) as err_cap:
        validate_watch_arguments(over_cap, output_mode="pretty")
    assert err_cap.value.details["reason"] == "invalid_max_events"


def test_watch_collection_handles_sse_and_ndjson_scrubs_and_caps() -> None:
    secret_tok = "gsk-watch-secret-999"
    lines = [
        b": keepalive comment\n",
        b'{"type": 5, "data": null}\n\n',  # heartbeat ignored
        (
            b"data: "
            + json.dumps(
                {
                    "type": 1,
                    "id": 10,
                    "data": {
                        "id": 10,
                        "name": "item-10",
                        "state": "running",
                        "api_key": secret_tok,
                        "url": f"https://u:{secret_tok}@host.local/v1",
                    },
                    "changed_fields": {
                        "api_key": [None, secret_tok],
                        "state": ["pending", "running"],
                    },
                }
            ).encode()
            + b"\n\n"
        ),
        (
            json.dumps(
                {
                    "type": "UPDATED",
                    "id": 11,
                    "data": {
                        "id": 11,
                        "name": "item-11",
                        "state": "completed",
                        "token": secret_tok,
                    },
                }
            ).encode()
            + b"\n\n"
        ),
        (
            b"data: "
            + json.dumps({"type": 3, "id": 12, "data": {"id": 12}}).encode()
            + b"\n"
        ),
    ]
    # Split across chunks mid-UTF-8 / mid-line.
    raw_bytes = b"".join(lines)
    chunks = _Chunks([raw_bytes[:40], raw_bytes[40:180], raw_bytes[180:]])
    client, requests = _mock_client(lambda _r: httpx.Response(200, stream=chunks))
    buf = StringIO()
    events = EventStream(buf, jsonl=True)
    try:
        summary = watch_collection(
            client,
            "/v2/models",
            params={"state": "running"},
            resource_name="model",
            scrub_item=lambda item: item,
            watch_timeout=10.0,
            max_events=10,
            events=events,
        )
    finally:
        client.close()

    assert chunks.closed
    assert summary == {
        "resource": "model",
        "event_count": 3,
        "reason": "stream_ended",
    }
    assert len(requests) == 1
    assert requests[0].url.params["watch"] == "true"
    assert requests[0].url.params["state"] == "running"

    serialized = buf.getvalue()
    assert secret_tok not in serialized
    decoded = [json.loads(line) for line in serialized.splitlines()]
    assert [e["type"] for e in decoded] == [
        "start",
        "created",
        "updated",
        "deleted",
        "end",
    ]
    assert decoded[1]["data"]["item"]["name"] == "item-10"
    assert "api_key" not in decoded[1]["data"]["item"]
    assert decoded[1]["data"]["item"]["url"] == "https://host.local"
    assert "api_key" not in decoded[1]["data"]["changed_fields"]
    assert decoded[1]["data"]["changed_fields"]["state"] == ["pending", "running"]
    assert decoded[-1]["data"]["reason"] == "stream_ended"
    assert decoded[-1]["data"]["event_count"] == 3


def test_watch_collection_exits_on_max_events_and_watch_timeout_and_pretty() -> None:
    payload = b"".join(
        json.dumps(
            {
                "type": 1,
                "id": i,
                "data": {"id": i, "name": f"svc-{i}", "state": "running"},
            }
        ).encode()
        + b"\n\n"
        for i in range(1, 6)
    )
    chunks = _Chunks([payload])
    client, _ = _mock_client(lambda _r: httpx.Response(200, stream=chunks))
    pretty_buf = StringIO()
    pretty_events = EventStream(pretty_buf, jsonl=False)
    try:
        res = watch_collection(
            client,
            "workers",
            params={},
            resource_name="worker",
            scrub_item=lambda item: item,
            watch_timeout=30.0,
            max_events=2,
            events=pretty_events,
            pretty_formatter=lambda kind, item: f"{kind} {item.get('name')}",
        )
    finally:
        client.close()

    assert chunks.closed
    assert res == {
        "resource": "worker",
        "event_count": 2,
        "reason": "max_events",
    }
    text = pretty_buf.getvalue()
    assert "[start]" in text
    assert "[created] created svc-1" in text
    assert "[created] created svc-2" in text
    assert "svc-3" not in text
    assert "[end] max_events" in text

    # ReadTimeout after 200 headers exits cleanly with watch_timeout.
    timeout_chunks = _Chunks(
        [
            json.dumps({"type": 1, "id": 1, "data": {"id": 1, "name": "s1"}}).encode()
            + b"\n",
            httpx.ReadTimeout("idle timeout"),
        ]
    )
    t_client, _ = _mock_client(lambda _r: httpx.Response(200, stream=timeout_chunks))
    t_buf = StringIO()
    try:
        t_res = watch_collection(
            t_client,
            "/v2/workers",
            params={},
            resource_name="worker",
            scrub_item=lambda item: item,
            watch_timeout=1.0,
            max_events=10,
            events=EventStream(t_buf, jsonl=True),
        )
    finally:
        t_client.close()
    assert t_res == {
        "resource": "worker",
        "event_count": 1,
        "reason": "watch_timeout",
    }
    t_events = [json.loads(line) for line in t_buf.getvalue().splitlines()]
    assert t_events[-1]["data"]["reason"] == "watch_timeout"

    # Monotonic deadline expiration exits cleanly.
    mono_chunks = _Chunks(
        [
            json.dumps({"type": 1, "id": 1, "data": {"id": 1, "name": "s1"}}).encode()
            + b"\n",
            json.dumps({"type": 2, "id": 2, "data": {"id": 2, "name": "s2"}}).encode()
            + b"\n",
        ]
    )
    m_client, _ = _mock_client(lambda _r: httpx.Response(200, stream=mono_chunks))
    m_buf = StringIO()
    try:
        with patch(
            "gpustack_ctl.clients.watch_stream.monotonic",
            side_effect=[100.0, 100.1, 102.0],
        ):
            m_res = watch_collection(
                m_client,
                "/v2/models",
                params={},
                resource_name="model",
                scrub_item=lambda item: item,
                watch_timeout=1.0,
                max_events=10,
                events=EventStream(m_buf, jsonl=True),
            )
    finally:
        m_client.close()
    assert m_res["reason"] == "watch_timeout"
    assert m_res["event_count"] == 1


def test_watch_collection_enforces_line_and_stream_caps_and_errors() -> None:
    oversized_line = _Chunks([b'{"id": 1, "blob": "' + b"a" * 200 + b'"}\n'])
    client, _ = _mock_client(lambda _r: httpx.Response(200, stream=oversized_line))
    try:
        with pytest.raises(APIError) as err_line:
            watch_collection(
                client,
                "/v2/models",
                params={},
                resource_name="model",
                scrub_item=lambda x: x,
                events=EventStream(StringIO(), jsonl=True),
                max_line_bytes=128,
            )
        assert err_line.value.code == "watch_line_too_large"
    finally:
        client.close()

    oversized_stream = _Chunks([b"{}\n"] * 10)
    s_client, _ = _mock_client(lambda _r: httpx.Response(200, stream=oversized_stream))
    try:
        with pytest.raises(APIError) as err_stream:
            watch_collection(
                s_client,
                "/v2/models",
                params={},
                resource_name="model",
                scrub_item=lambda x: x,
                events=EventStream(StringIO(), jsonl=True),
                max_stream_bytes=16,
            )
        assert err_stream.value.code == "watch_stream_too_large"
    finally:
        s_client.close()

    gzip_client, _ = _mock_client(
        lambda _r: httpx.Response(
            200, stream=_Chunks([b"{}\n"]), headers={"Content-Encoding": "gzip"}
        )
    )
    try:
        with pytest.raises(APIError) as err_enc:
            watch_collection(
                gzip_client,
                "/v2/models",
                params={},
                resource_name="model",
                scrub_item=lambda x: x,
                events=EventStream(StringIO(), jsonl=True),
            )
        assert err_enc.value.code == "watch_encoding_unsupported"
    finally:
        gzip_client.close()


def _make_cli_context(
    client, *, output: str | None = None, pretty: bool = False, command: str = ""
):
    from gpustack_ctl.core.config import Settings
    from gpustack_ctl.core.context import CLIContext

    return CLIContext(
        settings=Settings("https://gpustack.example", "mgmt-secret"),
        output=output,
        pretty=pretty,
        debug=False,
        command=command,
        version="0.1.0",
        client_builder=lambda _s: client,
    )


@pytest.mark.parametrize(
    ("argv", "collection_path", "sample", "expected_name"),
    [
        (
            ["models", "list", "--watch", "--output", "jsonl", "--max-events", "1"],
            "/v2/models",
            {
                "id": 10,
                "name": "qwen3",
                "state": "ready",
                "replicas": 1,
                "ready_replicas": 1,
            },
            "qwen3",
        ),
        (
            ["instances", "list", "--watch", "--output", "jsonl", "--max-events", "1"],
            "/v2/model-instances",
            {"id": 7, "name": "inst-7", "model_name": "qwen3", "state": "running"},
            "inst-7",
        ),
        (
            ["workers", "list", "--watch", "--output", "jsonl", "--max-events", "1"],
            "/v2/workers",
            {"id": 3, "name": "worker-3", "state": "ready", "ip": "10.0.0.3"},
            "worker-3",
        ),
        (
            [
                "gpu-devices",
                "list",
                "--watch",
                "--output",
                "jsonl",
                "--max-events",
                "1",
            ],
            "/v2/gpu-devices",
            {"id": 5, "name": "gpu-5", "worker_name": "worker-3"},
            "gpu-5",
        ),
    ],
)
def test_cli_main_watch_supports_jsonl_and_pretty_across_list_commands(
    argv: list[str],
    collection_path: str,
    sample: dict,
    expected_name: str,
) -> None:
    from gpustack_ctl.cli import main as cli_main

    secret_val = "gsk-watch-e2e-secret"
    enriched = {**sample, "api_key": secret_val}
    chunks = _Chunks(
        [
            b"data: "
            + json.dumps({"type": 1, "id": sample["id"], "data": enriched}).encode()
            + b"\n\n"
        ]
    )
    client, reqs = _mock_client(lambda _r: httpx.Response(200, stream=chunks))
    stdout = StringIO()
    ctx = _make_cli_context(
        client, output="jsonl", pretty=False, command=" ".join(argv[:2])
    )
    try:
        with (
            patch("gpustack_ctl.cli.create_context", return_value=ctx),
            patch("sys.stdout", stdout),
        ):
            code = cli_main(argv)
    finally:
        client.close()

    assert code == 0
    assert reqs[0].url.path == collection_path
    assert reqs[0].url.params["watch"] == "true"
    raw_out = stdout.getvalue()
    assert secret_val not in raw_out
    events = [json.loads(line) for line in raw_out.splitlines()]
    assert [e["type"] for e in events] == ["start", "created", "end"]
    assert events[1]["data"]["item"]["name"] == expected_name
    assert events[-1]["data"]["reason"] == "max_events"


def test_cli_main_watch_pretty_and_non_streaming_jsonl_rejections() -> None:
    from gpustack_ctl.cli import main as cli_main

    for list_cmd in (
        ["models", "list"],
        ["instances", "list"],
        ["workers", "list"],
        ["gpu-devices", "list"],
    ):
        # Streaming-capable list without --watch rejects --output jsonl.
        err_out = StringIO()
        with (
            patch("gpustack_ctl.cli.create_context") as create_ctx,
            patch("sys.stdout", err_out),
        ):
            assert cli_main([*list_cmd, "--output", "jsonl"]) == 2
        create_ctx.assert_not_called()
        err_event = json.loads(err_out.getvalue().splitlines()[0])
        assert "--follow" in err_event["data"]["message"]
        assert "--watch" in err_event["data"]["message"]

        # Non-streaming command rejects --output jsonl with jsonl_unsupported_for_command.
        non_stream_out = StringIO()
        with (
            patch("gpustack_ctl.cli.create_context") as create_ctx,
            patch("sys.stdout", non_stream_out),
        ):
            assert cli_main(["config", "list", "--output", "jsonl"]) == 2
        create_ctx.assert_not_called()
        non_stream_event = json.loads(non_stream_out.getvalue().splitlines()[0])
        assert (
            non_stream_event["data"]["details"]["reason"]
            == "jsonl_unsupported_for_command"
        )

        # --watch with --output json succeeds (NDJSON streaming).
        json_out = StringIO()
        stream_chunks = _Chunks(
            [
                b"data: "
                + json.dumps(
                    {
                        "type": 2,
                        "id": 10,
                        "data": {"id": 10, "name": "demo", "state": "ready"},
                    }
                ).encode("utf-8")
                + b"\n\n"
            ]
        )
        stream_client, _ = _mock_client(
            lambda _r, _chunks=stream_chunks: httpx.Response(200, stream=_chunks)
        )
        mock_ctx = _make_cli_context(
            stream_client,
            output="json",
            pretty=False,
            command=" ".join(list_cmd),
        )
        try:
            with (
                patch("gpustack_ctl.cli.create_context", return_value=mock_ctx),
                patch("sys.stdout", json_out),
            ):
                assert (
                    cli_main(
                        [*list_cmd, "--watch", "--output", "json", "--max-events", "1"]
                    )
                    == 0
                )
        finally:
            stream_client.close()
        events = [json.loads(line) for line in json_out.getvalue().splitlines()]
        assert [event["type"] for event in events] == ["start", "updated", "end"]

        # --jq with --watch is rejected pre-dispatch.
        jq_out = StringIO()
        with (
            patch("gpustack_ctl.cli.create_context") as create_ctx,
            patch("sys.stdout", jq_out),
        ):
            assert cli_main([*list_cmd, "--watch", "--jq", ".data"]) == 2
        create_ctx.assert_not_called()

    # --pretty watch end-to-end on models list
    pretty_chunks = _Chunks(
        [
            b"data: "
            + json.dumps(
                {
                    "type": 2,
                    "id": 10,
                    "data": {
                        "id": 10,
                        "name": "qwen3",
                        "state": "ready",
                        "replicas": 1,
                        "ready_replicas": 1,
                    },
                }
            ).encode()
            + b"\n\n"
        ]
    )
    pretty_client, _ = _mock_client(
        lambda _r: httpx.Response(200, stream=pretty_chunks)
    )
    pretty_out = StringIO()
    ctx = _make_cli_context(
        pretty_client, output="pretty", pretty=True, command="models list"
    )
    try:
        with (
            patch("gpustack_ctl.cli.create_context", return_value=ctx),
            patch("sys.stdout", pretty_out),
        ):
            assert (
                cli_main(["models", "list", "--watch", "--pretty", "--max-events", "1"])
                == 0
            )
    finally:
        pretty_client.close()
    assert (
        "[updated] model updated id=10 name=qwen3 state=ready ready=1/1"
        in pretty_out.getvalue()
    )


def test_cli_main_follow_jsonl_supported_for_models_logs() -> None:
    from gpustack_ctl.cli import main as cli_main

    argv = ["models", "logs", "--id", "42", "--follow", "--output", "jsonl"]

    def dispatch(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/models/42":
            return httpx.Response(200, json={"id": 42, "name": "demo"})
        if path == "/v2/model-instances":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"id": 7, "model_id": 42, "name": "inst-7", "state": "running"}
                    ],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        if path == "/v2/model-instances/7":
            return httpx.Response(
                200,
                json={"id": 7, "model_id": 42, "name": "inst-7", "state": "running"},
            )
        if path == "/v2/model-instances/7/log-options":
            return httpx.Response(200, json={"main_worker_id": 1, "workers": []})
        if path.endswith("/logs"):
            return httpx.Response(200, stream=_Chunks([b"line one\n"]))
        raise AssertionError(f"Unexpected path: {path}")

    client, reqs = _mock_client(dispatch)
    stdout = StringIO()
    ctx = _make_cli_context(
        client, output="jsonl", pretty=False, command=" ".join(argv[:2])
    )
    try:
        with (
            patch("gpustack_ctl.cli.create_context", return_value=ctx),
            patch("sys.stdout", stdout),
        ):
            code = cli_main(argv)
    finally:
        client.close()

    assert code == 0
    assert any(req.url.path.startswith("/v2/models/42") for req in reqs)
    events = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [e["type"] for e in events] == ["start", "log", "end"]
    assert events[1]["data"]["text"] == "line one\n"

    # --previous --follow --output jsonl still rejected pre-dispatch.
    with (
        patch("gpustack_ctl.cli.create_context") as create_ctx,
        patch("sys.stdout", StringIO()),
    ):
        assert cli_main([*argv, "--previous"]) == 2
    create_ctx.assert_not_called()


def test_watch_changed_fields_redacts_across_all_resource_streams() -> None:
    from gpustack_ctl.cli import main as cli_main
    from gpustack_ctl.clients.watch_stream import _scrub_changed_fields
    from gpustack_ctl.models.model_discovery import watch_my_models

    # Tuple diff converts to list and preserves safe values while non-pair values scrub with key context.
    tuple_result = _scrub_changed_fields(
        {
            "state": ("pending", "running"),
            "api_key": ("old-secret", "new-secret"),
            "backend_parameters": ["--api-key", "single-list-secret"],
        },
        None,
    )
    assert tuple_result == {"state": ["pending", "running"]}

    # 1. Worker watch: slash-qualified labels scrubbed on both old and new sides.
    worker_old = "worker-old-secret-111"
    worker_new = "worker-new-secret-222"
    worker_chunks = _Chunks(
        [
            b"data: "
            + json.dumps(
                {
                    "type": 2,
                    "id": 3,
                    "data": {
                        "id": 3,
                        "name": "worker-3",
                        "state": "ready",
                        "labels": {
                            "credentials/api-key": worker_new,
                            "zone": "us-west",
                        },
                    },
                    "changed_fields": {
                        "labels": [
                            {"credentials/api-key": worker_old, "zone": "us-east"},
                            {"credentials/api-key": worker_new, "zone": "us-west"},
                        ],
                        "state": ["initializing", "ready"],
                    },
                }
            ).encode()
            + b"\n\n"
        ]
    )
    w_client, _ = _mock_client(lambda _r: httpx.Response(200, stream=worker_chunks))
    w_out = StringIO()
    try:
        with (
            patch(
                "gpustack_ctl.cli.create_context",
                return_value=_make_cli_context(
                    w_client, output="jsonl", command="workers list"
                ),
            ),
            patch("sys.stdout", w_out),
        ):
            assert (
                cli_main(
                    [
                        "workers",
                        "list",
                        "--watch",
                        "--output",
                        "jsonl",
                        "--max-events",
                        "1",
                    ]
                )
                == 0
            )
    finally:
        w_client.close()
    w_raw = w_out.getvalue()
    assert worker_old not in w_raw
    assert worker_new not in w_raw
    w_events = [json.loads(line) for line in w_raw.splitlines()]
    assert w_events[1]["data"]["changed_fields"] == {
        "labels": [
            {"credentials/api-key": "[REDACTED]", "zone": "us-east"},
            {"credentials/api-key": "[REDACTED]", "zone": "us-west"},
        ],
        "state": ["initializing", "ready"],
    }

    # 2. GPU device watch: slash-qualified labels scrubbed on both sides.
    gpu_old = "gpu-old-secret-111"
    gpu_new = "gpu-new-secret-222"
    gpu_chunks = _Chunks(
        [
            b"data: "
            + json.dumps(
                {
                    "type": 2,
                    "id": 5,
                    "data": {"id": 5, "name": "gpu-5"},
                    "changed_fields": {
                        "labels": [
                            {"credentials/api-key": gpu_old, "rack": "r1"},
                            {"credentials/api-key": gpu_new, "rack": "r2"},
                        ]
                    },
                }
            ).encode()
            + b"\n\n"
        ]
    )
    g_client, _ = _mock_client(lambda _r: httpx.Response(200, stream=gpu_chunks))
    g_out = StringIO()
    try:
        with (
            patch(
                "gpustack_ctl.cli.create_context",
                return_value=_make_cli_context(
                    g_client, output="jsonl", command="gpu-devices list"
                ),
            ),
            patch("sys.stdout", g_out),
        ):
            assert (
                cli_main(
                    [
                        "gpu-devices",
                        "list",
                        "--watch",
                        "--output",
                        "jsonl",
                        "--max-events",
                        "1",
                    ]
                )
                == 0
            )
    finally:
        g_client.close()
    g_raw = g_out.getvalue()
    assert gpu_old not in g_raw
    assert gpu_new not in g_raw
    g_events = [json.loads(line) for line in g_raw.splitlines()]
    assert g_events[1]["data"]["changed_fields"]["labels"] == [
        {"credentials/api-key": "[REDACTED]", "rack": "r1"},
        {"credentials/api-key": "[REDACTED]", "rack": "r2"},
    ]

    # 3. Model watch: split-arg backend_parameters dropped when either side has credentials,
    # clean nested argv lists preserved without recursive splitting, no fabricated keys.
    model_secret = "model-split-secret-333"
    model_chunks = _Chunks(
        [
            b"data: "
            + json.dumps(
                {
                    "type": 2,
                    "id": 10,
                    "data": {"id": 10, "name": "qwen3", "state": "ready"},
                    "changed_fields": {
                        "backend_parameters": [
                            ["--max-model-len", "4096"],
                            ["--api-key", model_secret],
                        ],
                        "state": ["starting", "ready"],
                    },
                }
            ).encode()
            + b"\n\n",
            b"data: "
            + json.dumps(
                {
                    "type": 2,
                    "id": 10,
                    "data": {"id": 10, "name": "qwen3", "state": "ready"},
                    "changed_fields": {
                        "backend_parameters": [
                            ["--max-model-len", "4096"],
                            ["--max-model-len", "8192"],
                        ]
                    },
                }
            ).encode()
            + b"\n\n",
        ]
    )
    m_client, _ = _mock_client(lambda _r: httpx.Response(200, stream=model_chunks))
    m_out = StringIO()
    try:
        with (
            patch(
                "gpustack_ctl.cli.create_context",
                return_value=_make_cli_context(
                    m_client, output="jsonl", command="models list"
                ),
            ),
            patch("sys.stdout", m_out),
        ):
            assert (
                cli_main(
                    [
                        "models",
                        "list",
                        "--watch",
                        "--output",
                        "jsonl",
                        "--max-events",
                        "2",
                    ]
                )
                == 0
            )
    finally:
        m_client.close()
    m_raw = m_out.getvalue()
    assert model_secret not in m_raw
    m_events = [json.loads(line) for line in m_raw.splitlines()]
    assert m_events[1]["data"]["changed_fields"] == {"state": ["starting", "ready"]}
    assert m_events[2]["data"]["changed_fields"] == {
        "backend_parameters": [
            ["--max-model-len", "4096"],
            ["--max-model-len", "8192"],
        ]
    }

    # 4. Instance watch: split-arg backend_parameters, cache_config.env & .key files,
    # resolved_path .key URL creds, and distributed_servers.legacy_stop.token.
    inst_secrets = (
        "inst-bp-secret-444",
        "inst-auth-old-555",
        "inst-auth-new-666",
        "inst-priv-key-old-777",
        "inst-priv-key-new-888",
        "inst-path-old-999",
        "inst-path-new-000",
        "inst-stop-tok-old",
        "inst-stop-tok-new",
    )
    inst_chunks = _Chunks(
        [
            b"data: "
            + json.dumps(
                {
                    "type": 2,
                    "id": 7,
                    "data": {"id": 7, "name": "inst-7", "state": "running"},
                    "changed_fields": {
                        "backend_parameters": [
                            ["--api-key", inst_secrets[0]],
                            ["--max-model-len", "8192"],
                        ],
                        "cache_config": [
                            {
                                "env": {
                                    "LMCACHE_AUTH_KEY": inst_secrets[1],
                                    "SAFE": "1",
                                },
                                "files": {"/etc/lmcache/tls.key": inst_secrets[3]},
                            },
                            {
                                "env": {
                                    "LMCACHE_AUTH_KEY": inst_secrets[2],
                                    "SAFE": "2",
                                },
                                "files": {"/etc/lmcache/tls.key": inst_secrets[4]},
                            },
                        ],
                        "resolved_path": [
                            f"https://user:{inst_secrets[5]}@files.internal/tls.key",
                            f"https://user:{inst_secrets[6]}@files.internal/tls.key",
                        ],
                        "distributed_servers": [
                            {
                                "legacy_stop": {
                                    "token": inst_secrets[7],
                                    "restart_count": 1,
                                }
                            },
                            {
                                "legacy_stop": {
                                    "token": inst_secrets[8],
                                    "restart_count": 2,
                                }
                            },
                        ],
                        "state": ["starting", "running"],
                    },
                }
            ).encode()
            + b"\n\n"
        ]
    )
    i_client, _ = _mock_client(lambda _r: httpx.Response(200, stream=inst_chunks))
    i_out = StringIO()
    try:
        with (
            patch(
                "gpustack_ctl.cli.create_context",
                return_value=_make_cli_context(
                    i_client, output="jsonl", command="instances list"
                ),
            ),
            patch("sys.stdout", i_out),
        ):
            assert (
                cli_main(
                    [
                        "instances",
                        "list",
                        "--watch",
                        "--output",
                        "jsonl",
                        "--max-events",
                        "1",
                    ]
                )
                == 0
            )
    finally:
        i_client.close()
    i_raw = i_out.getvalue()
    for secret in inst_secrets:
        assert secret not in i_raw
    i_events = [json.loads(line) for line in i_raw.splitlines()]
    i_changed = i_events[1]["data"]["changed_fields"]
    assert "backend_parameters" not in i_changed
    assert i_changed["cache_config"] == [
        {"env": {"SAFE": "1"}, "files": {"/etc/lmcache/tls.key": "[REDACTED]"}},
        {"env": {"SAFE": "2"}, "files": {"/etc/lmcache/tls.key": "[REDACTED]"}},
    ]
    assert i_changed["resolved_path"] == [
        "https://files.internal",
        "https://files.internal",
    ]
    assert i_changed["distributed_servers"] == [
        {"legacy_stop": {"restart_count": 1}},
        {"legacy_stop": {"restart_count": 2}},
    ]
    assert i_changed["state"] == ["starting", "running"]

    # 5. Model-file watch: drops non-public relationship keys (instances, draft_instances)
    # without fabricating path/ready keys.
    mf_secret = "model-file-inst-secret-123"
    mf_chunks = _Chunks(
        [
            b"data: "
            + json.dumps(
                {
                    "type": 2,
                    "id": 9,
                    "data": {
                        "id": 9,
                        "worker_id": 1,
                        "state": "ready",
                        "resolved_paths": ["/models/demo"],
                    },
                    "changed_fields": {
                        "instances": [
                            [{"id": 1, "api_key": mf_secret}],
                            [{"id": 2}],
                        ],
                        "draft_instances": [[{"id": 3}], []],
                        "state": ["downloading", "ready"],
                    },
                }
            ).encode()
            + b"\n\n"
        ]
    )
    f_client, _ = _mock_client(lambda _r: httpx.Response(200, stream=mf_chunks))
    f_out = StringIO()
    try:
        with (
            patch(
                "gpustack_ctl.cli.create_context",
                return_value=_make_cli_context(
                    f_client, output="jsonl", command="models files"
                ),
            ),
            patch("sys.stdout", f_out),
        ):
            assert (
                cli_main(
                    [
                        "models",
                        "files",
                        "--watch",
                        "--output",
                        "jsonl",
                        "--max-events",
                        "1",
                    ]
                )
                == 0
            )
    finally:
        f_client.close()
    f_raw = f_out.getvalue()
    assert mf_secret not in f_raw
    f_events = [json.loads(line) for line in f_raw.splitlines()]
    assert f_events[1]["data"]["changed_fields"] == {"state": ["downloading", "ready"]}

    # 6. My-models watch: scrubs sensitive fields in changed_fields without fabricating keys.
    mm_secret = "my-model-secret-456"
    mm_chunks = _Chunks(
        [
            b"data: "
            + json.dumps(
                {
                    "type": 2,
                    "id": 4,
                    "data": {"id": 4, "name": "qwen-route", "state": "ready"},
                    "changed_fields": {
                        "api_key": [None, mm_secret],
                        "state": ["not_ready", "ready"],
                    },
                }
            ).encode()
            + b"\n\n"
        ]
    )
    mm_client, _ = _mock_client(lambda _r: httpx.Response(200, stream=mm_chunks))
    mm_buf = StringIO()
    try:
        watch_my_models(
            mm_client,
            events=EventStream(mm_buf, jsonl=True),
            max_events=1,
        )
    finally:
        mm_client.close()
    mm_raw = mm_buf.getvalue()
    assert mm_secret not in mm_raw
    mm_events = [json.loads(line) for line in mm_raw.splitlines()]
    assert mm_events[1]["data"]["changed_fields"] == {"state": ["not_ready", "ready"]}


def test_workers_list_me_with_watch_rejected_pre_connect() -> None:
    from gpustack_ctl.cli import main as cli_main
    from gpustack_ctl.core.errors import ValidationError
    from gpustack_ctl.resources.worker_management import watch_workers

    client, reqs = _mock_client(
        lambda _r: (_ for _ in ()).throw(AssertionError("should not send HTTP request"))
    )
    try:
        with pytest.raises(ValidationError) as exc_info:
            watch_workers(client, events=EventStream(StringIO(), jsonl=True), me=True)
        assert exc_info.value.details["reason"] == "watch_me_unsupported"
        assert "2.3.1" in str(exc_info.value)
        assert reqs == []

        stdout = StringIO()
        ctx = _make_cli_context(client, output="jsonl", command="workers list")
        with (
            patch("gpustack_ctl.cli.create_context", return_value=ctx),
            patch("sys.stdout", stdout),
        ):
            code = cli_main(["workers", "list", "--me", "--watch", "--output", "jsonl"])
        assert code == 2
        assert reqs == []
        err_events = [json.loads(line) for line in stdout.getvalue().splitlines()]
        assert err_events[0]["type"] == "error"
        assert err_events[0]["data"]["details"]["reason"] == "watch_me_unsupported"
    finally:
        client.close()


def test_watch_collection_strips_sort_by_and_warns_while_preserving_validation() -> (
    None
):
    from gpustack_ctl.cli import main as cli_main

    chunks = _Chunks(
        [
            b"data: "
            + json.dumps(
                {"type": 1, "id": 1, "data": {"id": 1, "name": "worker-1"}}
            ).encode()
            + b"\n\n"
        ]
    )
    client, reqs = _mock_client(lambda _r: httpx.Response(200, stream=chunks))
    caller_params = {"sort_by": "-created_at", "state": "running"}
    buf = StringIO()
    try:
        watch_collection(
            client,
            "/v2/workers",
            params=caller_params,
            resource_name="worker",
            scrub_item=lambda item: item,
            max_events=1,
            events=EventStream(buf, jsonl=True),
        )
    finally:
        client.close()

    assert caller_params == {"sort_by": "-created_at", "state": "running"}
    assert len(reqs) == 1
    assert "sort_by" not in reqs[0].url.params
    assert reqs[0].url.params["watch"] == "true"
    assert reqs[0].url.params["state"] == "running"

    decoded = [json.loads(line) for line in buf.getvalue().splitlines()]
    warnings = [e for e in decoded if e["type"] == "warning"]
    assert len(warnings) == 1
    assert warnings[0]["sequence"] == 2
    assert warnings[0]["data"] == {
        "code": "watch_sort_by_ignored",
        "message": "--sort-by is not applied to server watch streams.",
        "details": {"sort_by": "-created_at"},
    }

    # End-to-end CLI caller emits warning and omits sort_by on the wire.
    cli_chunks = _Chunks(
        [
            b"data: "
            + json.dumps(
                {
                    "type": 1,
                    "id": 3,
                    "data": {"id": 3, "name": "worker-3", "state": "ready"},
                }
            ).encode()
            + b"\n\n"
        ]
    )
    cli_client, cli_reqs = _mock_client(
        lambda _r: httpx.Response(200, stream=cli_chunks)
    )
    cli_out = StringIO()
    try:
        with (
            patch(
                "gpustack_ctl.cli.create_context",
                return_value=_make_cli_context(
                    cli_client, output="jsonl", command="workers list"
                ),
            ),
            patch("sys.stdout", cli_out),
        ):
            assert (
                cli_main(
                    [
                        "workers",
                        "list",
                        "--watch",
                        "--sort-by=-created_at",
                        "--output",
                        "jsonl",
                        "--max-events",
                        "1",
                    ]
                )
                == 0
            )
    finally:
        cli_client.close()
    assert len(cli_reqs) == 1
    assert "sort_by" not in cli_reqs[0].url.params
    cli_events = [json.loads(line) for line in cli_out.getvalue().splitlines()]
    assert any(
        ev["type"] == "warning"
        and ev["data"]["code"] == "watch_sort_by_ignored"
        and ev["data"]["details"] == {"sort_by": "-created_at"}
        for ev in cli_events
    )

    # Invalid --sort-by still fails fast pre-connect before any HTTP call.
    bad_client, bad_reqs = _mock_client(
        lambda _r: (_ for _ in ()).throw(AssertionError("should not send HTTP request"))
    )
    bad_out = StringIO()
    try:
        with (
            patch(
                "gpustack_ctl.cli.create_context",
                return_value=_make_cli_context(
                    bad_client, output="jsonl", command="workers list"
                ),
            ),
            patch("sys.stdout", bad_out),
        ):
            assert (
                cli_main(
                    [
                        "workers",
                        "list",
                        "--watch",
                        "--sort-by",
                        "not_a_field",
                        "--output",
                        "jsonl",
                    ]
                )
                == 2
            )
    finally:
        bad_client.close()
    assert bad_reqs == []


def test_watch_changed_fields_redacts_sqlalchemy_history_list_shapes() -> None:
    from gpustack_ctl.cli import main as cli_main

    # 1. Worker labels in 2.3.1 SQLAlchemy history-list form: [[old_dict], [new_dict]].
    worker_old = "worker-hist-secret-old"
    worker_new = "worker-hist-secret-new"
    worker_chunks = _Chunks(
        [
            b"data: "
            + json.dumps(
                {
                    "type": 2,
                    "id": 3,
                    "data": {
                        "id": 3,
                        "name": "worker-3",
                        "state": "ready",
                        "labels": {
                            "credentials/api-key": worker_new,
                            "zone": "us-west",
                        },
                    },
                    "changed_fields": {
                        "labels": [
                            [{"credentials/api-key": worker_old, "zone": "us-east"}],
                            [{"credentials/api-key": worker_new, "zone": "us-west"}],
                        ],
                    },
                }
            ).encode()
            + b"\n\n"
        ]
    )
    w_client, _ = _mock_client(lambda _r: httpx.Response(200, stream=worker_chunks))
    w_out = StringIO()
    try:
        with (
            patch(
                "gpustack_ctl.cli.create_context",
                return_value=_make_cli_context(
                    w_client, output="jsonl", command="workers list"
                ),
            ),
            patch("sys.stdout", w_out),
        ):
            assert (
                cli_main(
                    [
                        "workers",
                        "list",
                        "--watch",
                        "--output",
                        "jsonl",
                        "--max-events",
                        "1",
                    ]
                )
                == 0
            )
    finally:
        w_client.close()
    w_raw = w_out.getvalue()
    assert worker_old not in w_raw
    assert worker_new not in w_raw
    w_events = [json.loads(line) for line in w_raw.splitlines()]
    assert w_events[1]["data"]["changed_fields"] == {
        "labels": [
            [{"credentials/api-key": "[REDACTED]", "zone": "us-east"}],
            [{"credentials/api-key": "[REDACTED]", "zone": "us-west"}],
        ]
    }

    # 2. Model backend_parameters in history-list form: [[[old_argv]], [[new_argv]]].
    model_secret = "model-hist-secret-333"
    model_chunks = _Chunks(
        [
            b"data: "
            + json.dumps(
                {
                    "type": 2,
                    "id": 10,
                    "data": {"id": 10, "name": "qwen3", "state": "ready"},
                    "changed_fields": {
                        "backend_parameters": [
                            [["--api-key", model_secret]],
                            [["--port", "8080"]],
                        ],
                        "state": [["starting"], ["ready"]],
                    },
                }
            ).encode()
            + b"\n\n",
            b"data: "
            + json.dumps(
                {
                    "type": 2,
                    "id": 10,
                    "data": {"id": 10, "name": "qwen3", "state": "ready"},
                    "changed_fields": {
                        "backend_parameters": [
                            [["--port", "8080"]],
                            [["--port", "9090"]],
                        ]
                    },
                }
            ).encode()
            + b"\n\n",
        ]
    )
    m_client, _ = _mock_client(lambda _r: httpx.Response(200, stream=model_chunks))
    m_out = StringIO()
    try:
        with (
            patch(
                "gpustack_ctl.cli.create_context",
                return_value=_make_cli_context(
                    m_client, output="jsonl", command="models list"
                ),
            ),
            patch("sys.stdout", m_out),
        ):
            assert (
                cli_main(
                    [
                        "models",
                        "list",
                        "--watch",
                        "--output",
                        "jsonl",
                        "--max-events",
                        "2",
                    ]
                )
                == 0
            )
    finally:
        m_client.close()
    m_raw = m_out.getvalue()
    assert model_secret not in m_raw
    m_events = [json.loads(line) for line in m_raw.splitlines()]
    assert m_events[1]["data"]["changed_fields"] == {"state": [["starting"], ["ready"]]}
    assert m_events[2]["data"]["changed_fields"] == {
        "backend_parameters": [[["--port", "8080"]], [["--port", "9090"]]]
    }

    # 3. Instance cache_config and state_message in history-list form.
    inst_secret = "inst-master-secret-999"
    inst_chunks = _Chunks(
        [
            b"data: "
            + json.dumps(
                {
                    "type": 2,
                    "id": 7,
                    "data": {"id": 7, "name": "inst-7", "state": "running"},
                    "changed_fields": {
                        "cache_config": [
                            [{"args": ["--master-key", inst_secret, "--port", "8080"]}],
                            [{}],
                        ],
                        "state_message": [["starting"], ["running"]],
                    },
                }
            ).encode()
            + b"\n\n"
        ]
    )
    i_client, _ = _mock_client(lambda _r: httpx.Response(200, stream=inst_chunks))
    i_out = StringIO()
    try:
        with (
            patch(
                "gpustack_ctl.cli.create_context",
                return_value=_make_cli_context(
                    i_client, output="jsonl", command="instances list"
                ),
            ),
            patch("sys.stdout", i_out),
        ):
            assert (
                cli_main(
                    [
                        "instances",
                        "list",
                        "--watch",
                        "--output",
                        "jsonl",
                        "--max-events",
                        "1",
                    ]
                )
                == 0
            )
    finally:
        i_client.close()
    i_raw = i_out.getvalue()
    assert inst_secret not in i_raw
    i_events = [json.loads(line) for line in i_raw.splitlines()]
    i_changed = i_events[1]["data"]["changed_fields"]
    assert i_changed["state_message"] == [["starting"], ["running"]]
    assert i_changed["cache_config"] == [
        [{"args": ["--master-key", "[REDACTED]", "--port", "8080"]}],
        [{}],
    ]
