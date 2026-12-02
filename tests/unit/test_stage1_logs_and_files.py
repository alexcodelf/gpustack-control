"""Unit tests for Stage 1 distributed model logs, model file reset, and benchmark cleanup."""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import zipfile
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.clients.gpustack_adapter import adapt_client
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import APIError, UserActionRequiredError, ValidationError
from gpustack_ctl.models.log_follow import follow_model_logs
from gpustack_ctl.models.model_logs import (
    download_model_logs,
    get_model_logs,
    resolve_log_worker_and_source,
    select_log_source,
)
from gpustack_ctl.models.model_observation import (
    ModelObservation,
    ModelSelector,
    reset_model_file,
)
from gpustack_ctl.output.event_stream import EventStream

pytestmark = pytest.mark.slow


class _Chunks(httpx.SyncByteStream):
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


def _distributed_log_options(
    *,
    worker1_sources: list[dict] | None = None,
    worker2_sources: list[dict] | None = None,
) -> dict:
    return {
        "main_worker_id": 11,
        "workers": [
            {
                "worker_id": 11,
                "name": "worker-main",
                "error": None,
                "restarts": [
                    {
                        "previous": False,
                        "containers": ["vllm"],
                        "sources": (
                            worker1_sources
                            if worker1_sources is not None
                            else [
                                {
                                    "id": "prep-main",
                                    "worker_id": 11,
                                    "restart_count": 0,
                                    "previous": False,
                                    "kind": "preparation",
                                    "label": "Preparation",
                                    "available": True,
                                },
                                {
                                    "id": "shared-workload",
                                    "worker_id": 11,
                                    "restart_count": 0,
                                    "previous": False,
                                    "kind": "workload",
                                    "label": "Engine",
                                    "available": True,
                                },
                            ]
                        ),
                    }
                ],
            },
            {
                "worker_id": 12,
                "name": "worker-sub",
                "error": None,
                "restarts": [
                    {
                        "previous": False,
                        "containers": ["sub-vllm"],
                        "sources": (
                            worker2_sources
                            if worker2_sources is not None
                            else [
                                {
                                    "id": "sub-rank-0",
                                    "worker_id": 12,
                                    "restart_count": 0,
                                    "previous": False,
                                    "kind": "rank",
                                    "label": "Rank 0",
                                    "available": True,
                                },
                                {
                                    "id": "shared-workload",
                                    "worker_id": 12,
                                    "restart_count": 0,
                                    "previous": False,
                                    "kind": "workload",
                                    "label": "Engine",
                                    "available": True,
                                },
                                {
                                    "id": "sub-unavailable",
                                    "worker_id": 12,
                                    "restart_count": 0,
                                    "previous": False,
                                    "kind": "rank",
                                    "label": "Rank 1",
                                    "available": False,
                                },
                            ]
                        ),
                    }
                ],
            },
        ],
    }


def _make_log_client(
    *,
    log_options: dict | None = None,
    log_options_status: int = 200,
    logs_handler=None,
    download_handler=None,
):
    requests: list[httpx.Request] = []
    effective_options = (
        _distributed_log_options()
        if log_options is None and log_options_status == 200
        else log_options
    )
    model_payload = {
        "id": 42,
        "name": "demo-dist",
        "replicas": 1,
        "ready_replicas": 0,
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-8B",
        "distributed_inference_across_workers": True,
    }
    instance_payload = {
        "id": 7,
        "name": "demo-dist-inst-1",
        "model_id": 42,
        "model_name": "demo-dist",
        "worker_id": 11,
        "worker_name": "worker-main",
        "state": "error",
        "state_message": "startup failed",
        "restart_count": 0,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = request.url.path
        if path == "/v2/models/42":
            return httpx.Response(200, json=model_payload)
        if path == "/v2/model-instances":
            return httpx.Response(
                200,
                json={
                    "items": [instance_payload],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if path == "/v2/model-instances/7":
            return httpx.Response(200, json=instance_payload)
        if path == "/v2/model-instances/7/log-options":
            if log_options_status >= 400:
                return httpx.Response(log_options_status, json={"detail": "not found"})
            return httpx.Response(200, json=effective_options)
        if path == "/v2/model-instances/7/logs":
            if logs_handler is not None:
                return logs_handler(request)
            return httpx.Response(200, text="rank 0 started\nrank 0 ready\n")
        if path == "/v2/model-instances/7/logs/download":
            if download_handler is not None:
                return download_handler(request)
            return httpx.Response(
                200,
                content=b"full log line 1\nfull log line 2\n",
                headers={"Content-Type": "text/plain; charset=utf-8"},
            )
        return httpx.Response(404, json={"detail": f"unexpected {path}"})

    http = httpx.Client(
        base_url="https://example.test/v2/",
        headers={"Authorization": "Bearer management-secret"},
        transport=httpx.MockTransport(handler),
    )
    client = SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
    return client, requests


def _invoke_cli(
    client,
    args: list[str],
    *,
    output: str = "json",
    env_extra: dict[str, str] | None = None,
):
    stdout, stderr = StringIO(), StringIO()
    env = {"GPUSTACK_URL": "https://example.test", "GPUSTACK_API_KEY": "mgmt-secret"}
    if env_extra:
        env.update(env_extra)
    flag = ["--pretty"] if output == "pretty" else ["--output", output]
    with (
        patch.dict(os.environ, env, clear=False),
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("https://example.test", "mgmt-secret"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=client),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ):
        code = main([*args, *flag, "--no-input"])
    out_text = stdout.getvalue()
    err_text = stderr.getvalue()
    if output == "json":
        return code, json.loads(out_text), err_text
    return code, out_text, err_text


# --- 1. Distributed models logs --source ---


def test_select_log_source_preserves_four_tuple_return():
    client, _ = _make_log_client()
    observation = ModelObservation(
        {"id": 42, "name": "demo-dist", "replicas": 1, "ready_replicas": 0},
        [{"id": 7, "model_id": 42, "state": "error"}],
        [],
    )
    result = select_log_source(
        client,
        observation,
        instance_id=None,
        worker_id=None,
        container_name=None,
    )
    assert isinstance(result, tuple) and len(result) == 4
    selected_instance, reason, log_options, warnings = result
    assert selected_instance["id"] == 7
    assert reason == "single_instance"
    assert log_options["main_worker_id"] == 11
    assert warnings == []


def test_logs_source_explicit_worker_and_pretty_output():
    client, requests = _make_log_client()
    code, payload, stderr = _invoke_cli(
        client,
        ["models", "logs", "--id", "42", "--worker-id", "11", "--source", "prep-main"],
    )
    assert code == 0, (payload, stderr)
    data = payload["data"]
    assert data["log_request"]["worker_id"] == 11
    assert data["log_request"]["source"] == "prep-main"
    assert data["log_request"]["container_name"] is None
    log_req = next(r for r in requests if r.url.path.endswith("/logs"))
    assert dict(log_req.url.params) == {
        "tail": "200",
        "worker_id": "11",
        "source": "prep-main",
    }
    assert "previous" not in log_req.url.params
    assert "container_name" not in log_req.url.params

    client2, _ = _make_log_client()
    code2, pretty_text, stderr2 = _invoke_cli(
        client2,
        ["models", "logs", "--id", "42", "--worker-id", "11", "--source", "prep-main"],
        output="pretty",
    )
    assert code2 == 0, stderr2
    assert "- source: prep-main" in pretty_text
    assert "- worker_id: 11" in pretty_text


def test_logs_source_auto_infers_unique_worker():
    client, requests = _make_log_client()
    result, warnings = get_model_logs(
        client,
        selector=ModelSelector(model_id=42),
        source="sub-rank-0",
        tail=50,
    )
    assert warnings == []
    assert result["log_request"]["worker_id"] == 12
    assert result["log_request"]["source"] == "sub-rank-0"
    log_req = next(r for r in requests if r.url.path.endswith("/logs"))
    assert dict(log_req.url.params) == {
        "tail": "50",
        "worker_id": "12",
        "source": "sub-rank-0",
    }


def test_logs_source_rejects_ambiguous_worker():
    client, requests = _make_log_client()
    with pytest.raises(ValidationError) as caught:
        get_model_logs(
            client,
            selector=ModelSelector(model_id=42),
            source="shared-workload",
        )
    assert caught.value.details["reason"] == "log_source_worker_ambiguous"
    assert caught.value.details["matching_worker_ids"] == [11, 12]
    assert not any(r.url.path.endswith("/logs") for r in requests)


def test_logs_source_rejects_unavailable_and_unknown_sources():
    client, requests = _make_log_client()
    with pytest.raises(ValidationError) as unavail_inferred:
        get_model_logs(
            client,
            selector=ModelSelector(model_id=42),
            source="sub-unavailable",
        )
    assert unavail_inferred.value.details["reason"] == "log_source_unavailable"
    assert not any(r.url.path.endswith("/logs") for r in requests)

    with pytest.raises(ValidationError) as unavail_explicit:
        get_model_logs(
            client,
            selector=ModelSelector(model_id=42),
            worker_id=12,
            source="sub-unavailable",
        )
    assert unavail_explicit.value.details["reason"] == "log_source_unavailable"

    with pytest.raises(ValidationError) as unknown_explicit:
        get_model_logs(
            client,
            selector=ModelSelector(model_id=42),
            worker_id=11,
            source="sub-rank-0",
        )
    assert unknown_explicit.value.details["reason"] == "invalid_log_source"

    with pytest.raises(ValidationError) as unknown_inferred:
        get_model_logs(
            client,
            selector=ModelSelector(model_id=42),
            source="does-not-exist",
        )
    assert unknown_inferred.value.details["reason"] == "invalid_log_source"


def test_logs_source_missing_log_options_requires_worker_id_or_uses_explicit():
    client, requests = _make_log_client(log_options_status=404)
    with pytest.raises(ValidationError) as caught:
        get_model_logs(
            client,
            selector=ModelSelector(model_id=42),
            source="prep-main",
        )
    assert caught.value.details["reason"] == "worker_id_required_for_source"
    assert not any(r.url.path.endswith("/logs") for r in requests)

    client2, requests2 = _make_log_client(log_options_status=404)
    result, warnings = get_model_logs(
        client2,
        selector=ModelSelector(model_id=42),
        worker_id=11,
        source="prep-main",
    )
    assert result["log_request"]["worker_id"] == 11
    assert any(w["code"] == "log_options_endpoint_unavailable" for w in warnings)
    log_req = next(r for r in requests2 if r.url.path.endswith("/logs"))
    assert dict(log_req.url.params) == {
        "tail": "200",
        "worker_id": "11",
        "source": "prep-main",
    }


def test_resolve_log_worker_and_source_mixed_restarts_availability():
    options = {
        "workers": [
            {
                "worker_id": 11,
                "restarts": [
                    {"previous": False, "sources": [{"id": "s1", "available": False}]},
                    {"previous": True, "sources": [{"id": "s1", "available": True}]},
                ],
            }
        ]
    }
    assert resolve_log_worker_and_source(options, worker_id=None, source="s1") == 11
    assert resolve_log_worker_and_source(options, worker_id=11, source=None) == 11


@pytest.mark.parametrize(
    ("extra_args", "expected_reason"),
    [
        (["--source", ""], "invalid_log_source"),
        (["--source", "   "], "invalid_log_source"),
        (
            ["--source", "prep-main", "--container", "vllm"],
            "conflicting_log_source_options",
        ),
        (["--source", "prep-main", "--previous"], "conflicting_log_source_options"),
    ],
)
def test_logs_source_preflight_conflicts_send_zero_http_requests(
    extra_args, expected_reason
):
    client, requests = _make_log_client()
    code, payload, _ = _invoke_cli(
        client,
        ["models", "logs", "--id", "42", *extra_args],
    )
    assert code == 2
    assert payload["errors"][0]["details"]["reason"] == expected_reason
    assert requests == []


# --- 2. Distributed models logs --download-to ---


def test_logs_download_to_log_and_zip_streaming_and_pretty(tmp_path):
    # .log stream with inferred worker + source and parent directory creation
    client_log, requests_log = _make_log_client()
    dest_log = tmp_path / "nested" / "sub" / "worker.log"
    code, payload, stderr = _invoke_cli(
        client_log,
        [
            "models",
            "logs",
            "--id",
            "42",
            "--source",
            "sub-rank-0",
            "--download-to",
            str(dest_log),
        ],
    )
    assert code == 0, (payload, stderr)
    assert dest_log.read_bytes() == b"full log line 1\nfull log line 2\n"
    assert dest_log.stat().st_mode & 0o777 == 0o600
    assert list(dest_log.parent.glob(".*")) == []
    data = payload["data"]
    assert data["logs"] is None
    assert data["analysis"] is None
    assert data["log_request"]["worker_id"] == 12
    assert data["log_request"]["source"] == "sub-rank-0"
    assert data["download"] == {
        "saved_to": str(dest_log),
        "bytes_written": len(b"full log line 1\nfull log line 2\n"),
        "content_type": "text/plain",
        "archive_format": "log",
    }
    assert "state" in data and "identity" in data and "evidence" in data
    dl_req = next(r for r in requests_log if r.url.path.endswith("/logs/download"))
    assert dict(dl_req.url.params) == {"worker_id": "12", "source": "sub-rank-0"}
    assert dl_req.headers["accept-encoding"] == "identity"

    # Pretty output for download
    dest_pretty = tmp_path / "pretty.log"
    code_p, pretty_out, stderr_p = _invoke_cli(
        client_log,
        [
            "models",
            "logs",
            "--id",
            "42",
            "--source",
            "sub-rank-0",
            "--download-to",
            str(dest_pretty),
        ],
        output="pretty",
    )
    assert code_p == 0, stderr_p
    assert "Download:" in pretty_out
    assert f"- saved_to: {dest_pretty}" in pretty_out
    assert "- archive_format: log" in pretty_out
    assert "Logs:\n(empty)" not in pretty_out

    # .zip full-instance archive stream (omitting worker_id and source)
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as archive:
        archive.writestr("worker-main.Engine.log", "main log\n")
        archive.writestr("worker-sub.Rank0.log", "sub log\n")
    zip_bytes = zip_buffer.getvalue()
    chunks = [zip_bytes[:17], zip_bytes[17:43], zip_bytes[43:]]

    client_zip, requests_zip = _make_log_client(
        download_handler=lambda r: httpx.Response(
            200,
            stream=_Chunks(chunks),
            headers={"Content-Type": "application/zip"},
        )
    )
    dest_zip = tmp_path / "instance.logs.zip"
    code_z, payload_z, stderr_z = _invoke_cli(
        client_zip,
        ["models", "logs", "--id", "42", "--download-to", str(dest_zip)],
    )
    assert code_z == 0, (payload_z, stderr_z)
    assert dest_zip.read_bytes() == zip_bytes
    assert dest_zip.stat().st_mode & 0o777 == 0o600
    assert payload_z["data"]["download"]["archive_format"] == "zip"
    assert payload_z["data"]["download"]["content_type"] == "application/zip"
    assert payload_z["data"]["download"]["bytes_written"] == len(zip_bytes)
    zip_req = next(r for r in requests_zip if r.url.path.endswith("/logs/download"))
    assert dict(zip_req.url.params) == {}


@pytest.mark.parametrize(
    ("extra_args", "expected_reason"),
    [
        (["--download-to", ""], "invalid_log_download_path"),
        (["--download-to", "   "], "invalid_log_download_path"),
        (["--download-to", "out.log", "--follow"], "conflicting_log_download_options"),
        (
            ["--download-to", "out.log", "--grep", "err"],
            "conflicting_log_download_options",
        ),
        (
            ["--download-to", "out.log", "--grep-context", "2"],
            "conflicting_log_download_options",
        ),
        (
            ["--download-to", "out.log", "--previous"],
            "conflicting_log_download_options",
        ),
        (
            ["--download-to", "out.log", "--container", "vllm"],
            "conflicting_log_download_options",
        ),
        (
            ["--download-to", "out.log", "--worker-id", "11"],
            "source_required_for_worker_download",
        ),
    ],
)
def test_logs_download_to_option_conflicts_send_zero_http_requests(
    extra_args, expected_reason
):
    client, requests = _make_log_client()
    output_mode = "pretty" if "--follow" in extra_args else "json"
    code, _, _err = _invoke_cli(
        client,
        ["models", "logs", "--id", "42", *extra_args],
        output=output_mode,
    )
    assert code == 2
    assert requests == []
    with pytest.raises(ValidationError) as caught:
        download_model_logs(
            client,
            selector=ModelSelector(model_id=42),
            download_to=extra_args[1],
            worker_id=11 if "--worker-id" in extra_args else None,
            container_name="vllm" if "--container" in extra_args else None,
            previous="--previous" in extra_args,
            follow="--follow" in extra_args,
            grep="err" if "--grep" in extra_args else None,
            grep_context=2 if "--grep-context" in extra_args else 0,
        )
    assert caught.value.details["reason"] == expected_reason
    assert requests == []


def test_logs_download_to_existing_destination_and_dangling_symlink_stop_before_network(
    tmp_path,
):
    existing = tmp_path / "already.log"
    existing.write_text("keep-me")
    dangling = tmp_path / "dangling.log"
    dangling.symlink_to(tmp_path / "missing-target.log")

    for target in (existing, dangling):
        client, requests = _make_log_client()
        code, payload, _ = _invoke_cli(
            client,
            ["models", "logs", "--id", "42", "--download-to", str(target)],
        )
        assert code == 2
        assert (
            payload["errors"][0]["details"]["reason"] == "download_destination_exists"
        )
        assert requests == []
    assert existing.read_text() == "keep-me"
    assert os.path.lexists(dangling)


@pytest.mark.parametrize(
    "failure_kind",
    ["http_502", "transport_midstream", "too_large", "compressed", "source_missing"],
)
def test_logs_download_to_failure_unlinks_reserved_file_leaving_zero_orphan(
    tmp_path, failure_kind
):
    dest = tmp_path / "out.log"
    if failure_kind == "http_502":
        client, _ = _make_log_client(
            download_handler=lambda r: httpx.Response(502, text="bad gateway")
        )
    elif failure_kind == "transport_midstream":
        client, _ = _make_log_client(
            download_handler=lambda r: httpx.Response(
                200,
                stream=_Chunks([b"partial ", httpx.ReadError("reset")]),
                headers={"Content-Type": "text/plain"},
            )
        )
    elif failure_kind == "too_large":
        client, _ = _make_log_client(
            download_handler=lambda r: httpx.Response(
                200,
                stream=_Chunks([b"a" * 60, b"b" * 60]),
                headers={"Content-Type": "text/plain"},
            )
        )
    elif failure_kind == "compressed":
        client, _ = _make_log_client(
            download_handler=lambda r: httpx.Response(
                200,
                content=b"\x1f\x8b\x08\x00",
                headers={
                    "Content-Type": "text/plain",
                    "Content-Encoding": "gzip",
                },
            )
        )
    else:
        client, _ = _make_log_client()

    with pytest.raises((APIError, ValidationError)) as caught:
        download_model_logs(
            client,
            selector=ModelSelector(model_id=42),
            download_to=str(dest),
            source="missing-src" if failure_kind == "source_missing" else None,
            max_bytes=100 if failure_kind == "too_large" else 104_857_600,
        )
    if failure_kind == "too_large":
        assert caught.value.code == "log_download_too_large"
    elif failure_kind == "compressed":
        assert caught.value.code == "log_download_encoding_unsupported"
    elif failure_kind == "source_missing":
        assert caught.value.details["reason"] == "invalid_log_source"
    assert not dest.exists()
    assert not os.path.lexists(dest)
    assert list(tmp_path.iterdir()) == []


def test_adapter_download_instance_logs_rejects_oversized_content_length():
    client, _ = _make_log_client(
        download_handler=lambda r: httpx.Response(
            200,
            content=b"small",
            headers={"Content-Length": "999999", "Content-Type": "text/plain"},
        )
    )
    written = bytearray()
    with pytest.raises(APIError) as caught:
        adapt_client(client).download_instance_logs(
            7, write_chunk=written.extend, max_bytes=100
        )
    assert caught.value.code == "log_download_too_large"
    assert written == b""


# --- 3. Distributed models logs --follow --source ---


def test_logs_follow_with_source_infers_worker_and_records_identity():
    chunks = _Chunks([b"rank line 1\n", b"rank line 2\n"])
    client, requests = _make_log_client(
        logs_handler=lambda r: httpx.Response(200, stream=chunks)
    )
    output = StringIO()
    events = EventStream(output, jsonl=True)
    follow_model_logs(
        client,
        selector=ModelSelector(model_id=42),
        events=events,
        instance_id=None,
        worker_id=None,
        container_name=None,
        tail=25,
        source="sub-rank-0",
    )
    parsed = [json.loads(line) for line in output.getvalue().splitlines()]
    assert parsed[0]["type"] == "start"
    assert parsed[0]["identity"]["worker_id"] == 12
    assert parsed[0]["identity"]["source"] == "sub-rank-0"
    assert "".join(e["data"]["text"] for e in parsed if e["type"] == "log") == (
        "rank line 1\nrank line 2\n"
    )
    assert parsed[-1]["type"] == "end"
    log_req = next(r for r in requests if r.url.path.endswith("/logs"))
    assert dict(log_req.url.params) == {
        "tail": "25",
        "worker_id": "12",
        "source": "sub-rank-0",
        "follow": "true",
    }
    assert "previous" not in log_req.url.params
    assert chunks.closed


def test_cli_logs_follow_source_and_conflict_checks():
    chunks = _Chunks([b"followed line\n"])
    client, requests = _make_log_client(
        logs_handler=lambda r: httpx.Response(200, stream=chunks)
    )
    stdout, stderr = StringIO(), StringIO()
    with (
        patch.dict(
            os.environ,
            {"GPUSTACK_URL": "https://example.test", "GPUSTACK_API_KEY": "mgmt"},
            clear=False,
        ),
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("https://example.test", "mgmt"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=client),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ):
        code = main(
            [
                "models",
                "logs",
                "--id",
                "42",
                "--follow",
                "--source",
                "prep-main",
                "--worker-id",
                "11",
                "--output",
                "jsonl",
            ]
        )
    assert code == 0, stderr.getvalue()
    events = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert events[0]["identity"]["source"] == "prep-main"
    assert events[0]["identity"]["worker_id"] == 11
    log_req = next(r for r in requests if r.url.path.endswith("/logs"))
    assert dict(log_req.url.params) == {
        "tail": "200",
        "worker_id": "11",
        "source": "prep-main",
        "follow": "true",
    }

    # Conflicting --follow --source --container fails before remote calls
    client2, requests2 = _make_log_client()
    stdout2 = StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("https://example.test", "mgmt"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=client2),
        patch("sys.stdout", stdout2),
        patch("sys.stderr", StringIO()),
    ):
        code2 = main(
            [
                "models",
                "logs",
                "--id",
                "42",
                "--follow",
                "--source",
                "prep-main",
                "--container",
                "vllm",
                "--output",
                "jsonl",
            ]
        )
    assert code2 == 2
    assert requests2 == []


# --- 4. models file-reset & parser leaf invariants ---


def _make_model_file_client(
    *,
    initial_state: str = "error",
    initial_ready: bool | None = None,
    after_state: str = "downloading",
    observe_fail: bool = False,
):
    requests: list[tuple[str, str]] = []
    file_state = {
        "id": 55,
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-8B",
        "local_dir": "/var/lib/gpustack/cache/hf/Qwen3-8B",
        "resolved_paths": ["/var/lib/gpustack/cache/hf/Qwen3-8B"],
        "worker_id": 11,
        "state": initial_state,
        "download_progress": 100.0 if initial_state == "ready" else 12.5,
        "state_message": "stale error" if initial_state == "error" else "",
    }
    if initial_ready is not None:
        file_state["ready"] = initial_ready
    gets_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal gets_count
        requests.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path == "/v2/model-files/55":
            gets_count += 1
            if observe_fail and gets_count >= 2:
                return httpx.Response(502, json={"detail": "observe failed"})
            return httpx.Response(200, json=dict(file_state))
        if request.method == "POST" and request.url.path == "/v2/model-files/55/reset":
            file_state["state"] = after_state
            file_state["download_progress"] = 0
            file_state["state_message"] = ""
            if after_state == "ready":
                file_state["ready"] = True
            else:
                file_state.pop("ready", None)
            return httpx.Response(200, json=dict(file_state))
        return httpx.Response(404, json={"detail": "not found"})

    http = httpx.Client(
        base_url="https://example.test/v2/",
        headers={"Authorization": "Bearer management-secret"},
        transport=httpx.MockTransport(handler),
    )
    client = SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
    return client, requests


@pytest.mark.parametrize("initial_state", ["error", "downloading"])
@pytest.mark.parametrize("id_args", [["55"], ["--id", "55"]])
def test_models_file_reset_happy_path_and_pretty(initial_state, id_args):
    client, requests = _make_model_file_client(
        initial_state=initial_state, after_state="downloading"
    )
    code, payload, stderr = _invoke_cli(
        client,
        ["models", "file-reset", *id_args, "--yes"],
    )
    assert code == 0, (payload, stderr)
    assert payload["data"]["operation"] == "models file-reset"
    assert payload["data"]["observation"]["status"] == "verified"
    assert payload["data"]["resource"]["id"] == 55
    assert payload["data"]["resource"]["state"] == "downloading"
    assert requests == [
        ("GET", "/v2/model-files/55"),
        ("POST", "/v2/model-files/55/reset"),
        ("GET", "/v2/model-files/55"),
    ]

    client_pretty, _ = _make_model_file_client(
        initial_state=initial_state, after_state="downloading"
    )
    code_p, pretty_out, stderr_p = _invoke_cli(
        client_pretty,
        ["models", "file-reset", *id_args, "--yes"],
        output="pretty",
    )
    assert code_p == 0, stderr_p
    assert "Model file:" in pretty_out
    assert "- id: 55" in pretty_out
    assert "- state: downloading" in pretty_out
    assert "- observation: verified" in pretty_out


def test_models_file_reset_requires_confirmation_without_sending_requests():
    client, requests = _make_model_file_client(initial_state="error")
    with pytest.raises(UserActionRequiredError) as caught:
        reset_model_file(client, file_id=55, yes=False)
    assert caught.value.details == {
        "reason": "confirmation_required",
        "operation": "models file-reset",
        "resource": "model-files",
        "id": 55,
        "request_outcome": "not_sent",
    }
    assert requests == []

    code, payload, _ = _invoke_cli(client, ["models", "file-reset", "55"])
    assert code == 6
    assert payload["errors"][0]["code"] == "user_action_required"
    assert requests == []

    with pytest.raises(ValidationError) as bad_id:
        reset_model_file(client, file_id=0, yes=True)
    assert bad_id.value.details["request_outcome"] == "not_sent"
    assert requests == []


@pytest.mark.parametrize(
    ("initial_state", "initial_ready"),
    [("ready", None), ("error", True)],
)
def test_models_file_reset_refuses_ready_file_before_post(initial_state, initial_ready):
    client, requests = _make_model_file_client(
        initial_state=initial_state, initial_ready=initial_ready
    )
    code, payload, _ = _invoke_cli(
        client, ["models", "file-reset", "--id", "55", "--yes"]
    )
    assert code == 2
    details = payload["errors"][0]["details"]
    assert details["reason"] == "model_file_already_ready"
    assert details["id"] == 55
    assert details["state"] == initial_state
    assert details["request_outcome"] == "not_sent"
    assert requests == [("GET", "/v2/model-files/55")]


def test_models_file_reset_observe_failure_uses_valid_recovery_command():
    client, requests = _make_model_file_client(initial_state="error", observe_fail=True)
    with pytest.raises(APIError) as caught:
        reset_model_file(client, file_id=55, yes=True)
    assert caught.value.code == "write_observation_failed"
    assert (
        caught.value.details["recovery_command"]
        == "gpustackctl models files --output json"
    )
    assert requests == [
        ("GET", "/v2/model-files/55"),
        ("POST", "/v2/model-files/55/reset"),
        ("GET", "/v2/model-files/55"),
    ]


def test_models_files_and_file_reset_are_pure_leaves_and_redact_unknown_flags():
    parser = build_parser()
    models_parser = next(
        a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
    ).choices["models"]
    models_sub = next(
        a for a in models_parser._actions if isinstance(a, argparse._SubParsersAction)
    )
    files_parser = models_sub.choices["files"]
    file_reset_parser = models_sub.choices["file-reset"]
    assert not any(
        isinstance(a, argparse._SubParsersAction) for a in files_parser._actions
    )
    assert not any(
        isinstance(a, argparse._SubParsersAction) for a in file_reset_parser._actions
    )

    secret = "super-secret-flag-value-123"
    for argv in (
        ["models", "files", f"--unknown={secret}"],
        ["models", "files", "--unknown", secret],
        ["models", "file-reset", "--id", "55", "--yes", f"--unknown={secret}"],
        ["models", "file-reset", "55", "--yes", f"--unknown={secret}"],
    ):
        stdout, stderr = StringIO(), StringIO()
        with (
            patch("gpustack_ctl.cli.create_context") as create_ctx,
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main([*argv, "--no-input", "--output", "json"])
        assert code == 2, argv
        create_ctx.assert_not_called()
        combined = stdout.getvalue() + stderr.getvalue()
        assert secret not in combined
        err_payload = json.loads(stdout.getvalue())
        assert err_payload["errors"][0]["code"] == "argument_error"


# --- 5. Workstream C1: benchmark --result-file empty placeholder cleanup ---


def test_benchmark_preflight_failure_cleans_result_file_so_retry_succeeds(tmp_path):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("hello\n", encoding="utf-8")
    out_file = tmp_path / "out.json"
    route_category = "embedding"

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/model-routes":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 9,
                            "name": "embed-route",
                            "effective_name": "embed-route",
                            "categories": [route_category],
                            "ready_targets": 1,
                            "targets": 1,
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if path == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"id": 1, "route_id": 9, "model_id": 42, "state": "active"}
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if path == "/v2/models/42":
            return httpx.Response(
                200,
                json={"id": 42, "name": "demo-llm", "replicas": 1, "ready_replicas": 1},
            )
        if path == "/v1/chat/completions":
            sse_lines = [
                'data: {"choices":[{"delta":{"role":"assistant"}}]}',
                'data: {"choices":[{"delta":{"content":"OK"}}]}',
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
                'data: {"choices":[],"usage":{"completion_tokens":2}}',
                "data: [DONE]",
            ]
            return httpx.Response(
                200,
                content=("\n".join(sse_lines) + "\n").encode("utf-8"),
                headers={"Content-Type": "text/event-stream"},
                request=request,
            )
        return httpx.Response(404, json={})

    http = httpx.Client(
        base_url="https://example.test/v2/",
        headers={"Authorization": "Bearer management-secret"},
        transport=httpx.MockTransport(handler),
    )
    client = SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        inference_client_factory=lambda: httpx.AsyncClient(
            base_url="https://example.test",
            transport=httpx.MockTransport(handler),
        ),
    )

    code1, payload1, stderr1 = _invoke_cli(
        client,
        [
            "models",
            "benchmark",
            "--route",
            "embed-route",
            "-f",
            str(prompts),
            "--result-file",
            str(out_file),
        ],
        env_extra={"GPUSTACK_INFERENCE_API_KEY": "restricted-inference-key"},
    )
    assert code1 == 2, (payload1, stderr1)
    assert payload1["errors"][0]["details"]["reason"] == "unsupported_route_category"
    assert not out_file.exists()
    assert not os.path.lexists(out_file)
    assert [p.name for p in tmp_path.iterdir()] == ["prompts.txt"]

    # Immediate retry with the same --result-file path succeeds
    route_category = "llm"
    code2, payload2, stderr2 = _invoke_cli(
        client,
        [
            "models",
            "benchmark",
            "--route",
            "embed-route",
            "-f",
            str(prompts),
            "--result-file",
            str(out_file),
        ],
        env_extra={"GPUSTACK_INFERENCE_API_KEY": "restricted-inference-key"},
    )
    assert code2 == 0, (payload2, stderr2)
    assert out_file.is_file()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["counts"]["succeeded"] == 1


def test_runtime_modules_have_zero_gpustack_or_pydantic_imports():
    script = (
        "import sys; "
        "import gpustack_ctl.cli, gpustack_ctl.clients.gpustack_adapter, "
        "gpustack_ctl.models.model_observation, gpustack_ctl.models.model_logs, gpustack_ctl.models.log_follow, "
        "gpustack_ctl.commands.models, gpustack_ctl.output.pretty_models; "
        "bad = [m for m in sys.modules if m == 'gpustack' or m.startswith('gpustack.') "
        "or m == 'pydantic' or m.startswith('pydantic.')]; "
        "assert not bad, bad"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
