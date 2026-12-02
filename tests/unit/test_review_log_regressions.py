"""Exercise real process output, not just StringIO write failures."""

from __future__ import annotations

import json
import subprocess
import sys
from io import StringIO
from pathlib import Path

import httpx
import pytest

from gpustack_ctl.models.log_follow import follow_model_logs
from gpustack_ctl.models.model_observation import ModelSelector
from gpustack_ctl.output.event_stream import EventStream
from tests.unit.test_log_follow import Chunks, make_client

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "chunks",
    [
        [b"first\r\nsecond\r\n"],
        [b"first\r", b"\nsecond\r", b"\n"],
        [b"x" * 65535 + b"\r", b"\n"],
    ],
)
def test_crlf_chunk_boundaries_preserve_json_and_pretty_lines(chunks):
    raw = b"".join(chunks).decode()
    for jsonl in (True, False):
        client, _ = make_client(
            lambda request: httpx.Response(200, stream=Chunks(chunks))
        )
        output = StringIO()
        follow_model_logs(
            client,
            selector=ModelSelector(model_id=42),
            events=EventStream(output, jsonl=jsonl),
            instance_id=None,
            worker_id=None,
            container_name=None,
            tail=20,
        )
        if jsonl:
            events = [json.loads(line) for line in output.getvalue().splitlines()]
            assert (
                "".join(e["data"]["text"] for e in events if e["type"] == "log") == raw
            )
        else:
            assert raw.replace("\r\n", "\n") in output.getvalue()
            assert "\n\n" not in output.getvalue()


@pytest.mark.parametrize("error_on_close", [False, True])
def test_actual_subprocess_closed_pipe_has_no_shutdown_error(error_on_close):
    source = """
import sys
from unittest.mock import patch
import httpx
from gpustack_ctl.cli import main
from gpustack_ctl.core.context import CLIContext
from tests.unit.test_log_follow import Chunks, make_client
class Stream(Chunks):
    def __iter__(self):
        print("stream_entered", file=sys.stderr, flush=True)
        sys.stdin.readline()  # Parent closes its pipe before allowing the write.
        if ERROR_ON_CLOSE:
            raise httpx.ReadError("connection lost")
        yield b"ready\\n"
    def close(self):
        super().close()
        print("response_closed", file=sys.stderr, flush=True)
stream = Stream([])
client, _ = make_client(lambda request: httpx.Response(200, stream=stream))
context = CLIContext(None, "jsonl", False, False, "models logs", "test", lambda _: client)
with patch("gpustack_ctl.cli.create_context", return_value=context), patch("gpustack_ctl.models.log_follow.sleep"):
    raise SystemExit(main(["models", "logs", "--id", "42", "--follow", "--output", "jsonl"]))
""".replace("ERROR_ON_CLOSE", repr(error_on_close))
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", source],
        cwd=Path(__file__).resolve().parents[2],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert json.loads(process.stdout.readline())["type"] == "start"
        assert process.stderr.readline().strip() == "stream_entered"
        process.stdout.close()
        process.stdin.write("continue\n")
        process.stdin.flush()
        process.stdin.close()
        assert process.wait(timeout=10) == 0
        stderr = process.stderr.read()
        assert "response_closed" in stderr
        assert "BrokenPipeError" not in stderr
        assert "Traceback" not in stderr
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stderr.close()
