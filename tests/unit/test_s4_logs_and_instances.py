"""Unit tests for Stage 4 Issue #49: models logs range slicing, instance redaction, and instances CLI."""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from copy import deepcopy
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import jsonschema
import pytest
from gpustack.schemas.models import (
    CacheConfigSnapshot,
    DistributedServers,
    ModelInstancePublic,
    ModelInstanceStateEnum,
)

from gpustack_ctl.cli import (
    _ArgumentParser,
    _bind_command_paths,
    _build_global_runtime_options_parent,
)
from gpustack_ctl.cli import (
    main as cli_main,
)
from gpustack_ctl.cli_help import complete_help
from gpustack_ctl.commands import instances as instances_cmd
from gpustack_ctl.core.cli_schema import (
    GLOBAL_OPTION_DESTS,
    classify_side_effect,
    extract_parser_schema,
)
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import APIError, ValidationError
from gpustack_ctl.models.model_logs import (
    DEFAULT_LOG_RESPONSE_MAX_BYTES,
    get_model_logs,
    validate_log_download_options,
    validate_log_range_options,
)
from gpustack_ctl.models.model_observation import (
    ModelSelector,
    get_model_status,
    normalize_instance,
    normalize_instance_identity,
    normalize_instance_status,
)
from gpustack_ctl.output import emit, render_success
from gpustack_ctl.output.pretty_instances import PRETTY_RENDERERS
from gpustack_ctl.resources.instance_management import (
    MODEL_INSTANCE_STATES,
    get_instance,
    list_instances,
)
from gpustack_ctl.resources.instance_redaction import redact_instance_record

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
OWNED_RUNTIME_FILES = (
    ROOT / "src/gpustack_ctl/models/model_logs.py",
    ROOT / "src/gpustack_ctl/models/model_observation.py",
    ROOT / "src/gpustack_ctl/resources/instance_management.py",
    ROOT / "src/gpustack_ctl/resources/instance_redaction.py",
    ROOT / "src/gpustack_ctl/commands/instances.py",
    ROOT / "src/gpustack_ctl/output/pretty_instances.py",
)

SECRET_MARKER = "s4-top-secret-value-9876"


class _Chunks(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.yielded = 0
        self.closed = False

    def __iter__(self):
        for chunk in self._chunks:
            self.yielded += 1
            yield chunk

    def close(self) -> None:
        self.closed = True


def _build_standalone_instances_parser() -> _ArgumentParser:
    global_options = _build_global_runtime_options_parent(defaults=True)
    subcommand_global_options = _build_global_runtime_options_parent(defaults=False)
    parser = _ArgumentParser(prog="gpustackctl", parents=[global_options])
    subparsers = parser.add_subparsers(dest="command")
    instances_cmd.register(subparsers, parents=(subcommand_global_options,))
    _bind_command_paths(parser)
    complete_help(parser)
    return parser


def _find_subparser(
    root: argparse.ArgumentParser, path: tuple[str, ...]
) -> argparse.ArgumentParser:
    current = root
    for segment in path:
        subparsers = next(
            a for a in current._actions if isinstance(a, argparse._SubParsersAction)
        )
        current = subparsers.choices[segment]
    return current


def _invoke_standalone(
    parser: _ArgumentParser,
    argv: list[str],
    client: Any,
    *,
    output: str = "json",
) -> tuple[int, Any, str]:
    with patch("gpustack_ctl.cli.build_parser", return_value=parser):
        stdout, stderr = StringIO(), StringIO()
        flag = ["--pretty"] if output == "pretty" else ["--output", output]
        with (
            patch.dict(
                os.environ,
                {
                    "GPUSTACK_URL": "https://gpustack.example",
                    "GPUSTACK_API_KEY": "mgmt-secret",
                },
                clear=False,
            ),
            patch(
                "gpustack_ctl.core.context.load_settings",
                return_value=Settings("https://gpustack.example", "mgmt-secret"),
            ),
            patch("gpustack_ctl.core.context.build_client", return_value=client),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = cli_main([*argv, *flag, "--no-input"])
    out_text = stdout.getvalue()
    err_text = stderr.getvalue()
    if output == "json":
        return code, json.loads(out_text), err_text
    return code, out_text, err_text


def _mock_client(handler, *, base_url: str = "https://gpustack.example/v2/"):
    requests: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    http = httpx.Client(
        base_url=base_url,
        headers={"Authorization": "Bearer mgmt-secret"},
        transport=httpx.MockTransport(wrapped),
    )
    client = SimpleNamespace(
        base_url=base_url,
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
    )
    return client, requests


def _make_logs_client(
    *, logs_handler=None, instance_extra: dict[str, Any] | None = None
):
    model_payload = {
        "id": 42,
        "name": "demo-model",
        "replicas": 1,
        "ready_replicas": 1,
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-8B",
    }
    instance_payload: dict[str, Any] = {
        "id": 7,
        "name": "demo-model-inst-1",
        "model_id": 42,
        "model_name": "demo-model",
        "worker_id": 11,
        "worker_name": "worker-main",
        "cluster_id": 1,
        "state": "running",
        "state_message": None,
        "restart_count": 0,
    }
    if instance_extra:
        instance_payload.update(instance_extra)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/models/42":
            return httpx.Response(200, json=model_payload)
        if path == "/v2/model-instances":
            return httpx.Response(
                200,
                json={
                    "items": [instance_payload],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        if path == "/v2/model-instances/7/log-options":
            return httpx.Response(
                200,
                json={
                    "main_worker_id": 11,
                    "workers": [
                        {
                            "worker_id": 11,
                            "name": "worker-main",
                            "restarts": [
                                {
                                    "previous": False,
                                    "containers": ["vllm"],
                                    "sources": [
                                        {
                                            "id": "workload-main",
                                            "worker_id": 11,
                                            "restart_count": 0,
                                            "previous": False,
                                            "kind": "workload",
                                            "label": "Engine",
                                            "available": True,
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                },
            )
        if path == "/v2/model-instances/7/logs":
            if logs_handler is not None:
                return logs_handler(request)
            return httpx.Response(200, text="line 0\nline 1\n")
        return httpx.Response(404, json={"detail": f"unexpected {path}"})

    return _mock_client(handler)


def _secret_rich_instance() -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    return {
        "id": 7,
        "name": "demo-inst-7",
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-8B",
        "model_id": 42,
        "model_name": "demo-model",
        "worker_id": 11,
        "worker_name": "worker-main",
        "cluster_id": 1,
        "backend": "vLLM",
        "backend_version": "0.10.0",
        "role": "prefill",
        "group_id": "grp-1",
        "spec_digest": "sha256:abc",
        "port": 8000,
        "ports": [8000, 8001],
        "pid": 1234,
        "restart_count": 1,
        "download_progress": 100.0,
        "gpu_type": "nvidia",
        "gpu_indexes": [0, 1],
        "gpu_addresses": ["0000:01:00.0", "0000:02:00.0"],
        "state": "error",
        "state_message": (
            f"Dial failed at https://ops:{SECRET_MARKER}@cache.internal:8443/v1?api_key={SECRET_MARKER} "
            f"with Bearer {SECRET_MARKER}"
        ),
        "injected_backend_parameters": [f"--hf-token={SECRET_MARKER}"],
        "cache_config": {
            "cache_service_id": 3,
            "cache_service_name": "lmcache-prod",
            "provider_name": "lmcache",
            "provider_version": "0.3.0",
            "chunk_size": 256,
            "injected": True,
            "endpoint_live": True,
            "reason": f"Connected via Token {SECRET_MARKER}",
            "endpoint": {
                "host": "cache.internal",
                "port": 8443,
                "url": f"https://cacheuser:{SECRET_MARKER}@cache.internal:8443/api?token={SECRET_MARKER}",
                "params": {
                    "locality": "local",
                    "api_key": SECRET_MARKER,
                    "auth_key": SECRET_MARKER,
                },
            },
            "env": {
                "LMCACHE_USE_EXPERIMENTAL": "True",
                "REDIS_PASSWORD": SECRET_MARKER,
                "LMCACHE_AUTH_KEY": SECRET_MARKER,
                "CACHE_DSN": f"redis://default:{SECRET_MARKER}@redis.internal:6379/0",
                "AUTH_HEADER": f"Bearer {SECRET_MARKER}",
                "INLINE_CRED": f"PASSWORD={SECRET_MARKER}",
            },
            "args": [
                "--port",
                "8443",
                "--api-key",
                SECRET_MARKER,
                f"--hf-token={SECRET_MARKER}",
                f"--openai-api-key {SECRET_MARKER}",
                f"--auth-key={SECRET_MARKER}",
                f"REDIS_PASSWORD={SECRET_MARKER}",
                "--endpoint",
                f"https://u:{SECRET_MARKER}@cache.internal:8443/path?k=1",
                f"Bearer {SECRET_MARKER}",
            ],
            "files": {
                "/etc/lmcache/config.yaml": (
                    f"remote_url: redis://user:{SECRET_MARKER}@redis.internal:6379/0\n"
                    f"api_key: {SECRET_MARKER}\n"
                    "chunk_size: 256\n"
                ),
                "/etc/lmcache/auth.json": json.dumps(
                    {
                        "token": SECRET_MARKER,
                        "endpoint": f"https://u:{SECRET_MARKER}@cache.internal:8443/v1",
                        "chunk_size": 256,
                    }
                ),
                "/etc/lmcache/secret.token": SECRET_MARKER,
                "/etc/lmcache/tls.key": SECRET_MARKER,
            },
        },
        "distributed_servers": {
            "mode": "delegated",
            "orchestration_mode": "legacy",
            "download_model_files": True,
            "stop_requested": False,
            "legacy_stop": {
                "token": "550e8400-e29b-41d4-a716-446655440000",
                "restart_count": 1,
                "worker_ids": [11, 12],
                "worker_principal_ids": {"11": 1, "12": 1},
                "confirmed_worker_ids": [11],
            },
            "subordinate_workers": [
                {
                    "worker_id": 12,
                    "worker_name": "worker-sub",
                    "state": "error",
                    "ports": [8002],
                    "arguments": [
                        "--host",
                        "10.0.0.12",
                        "--access-token",
                        SECRET_MARKER,
                        f"--password={SECRET_MARKER}",
                        "--url",
                        f"https://sub:{SECRET_MARKER}@worker-sub:9000/v1",
                    ],
                    "state_message": (
                        f"Subordinate failed at http://adm:{SECRET_MARKER}@10.0.0.12:9000/health "
                        f"Basic {SECRET_MARKER}"
                    ),
                }
            ],
        },
        "created_at": now,
        "updated_at": now,
    }


# --- 1. Pure-Python runtime & schema parity ---


def test_owned_runtime_modules_have_zero_gpustack_or_pydantic_imports() -> None:
    forbidden = {"gpustack", "pydantic"}
    offenders: list[tuple[str, str]] = []
    for path in OWNED_RUNTIME_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden:
                        offenders.append((str(path), alias.name))
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.split(".")[0] in forbidden
            ):
                offenders.append((str(path), node.module))
    assert offenders == []

    script = (
        "import sys; "
        "import gpustack_ctl.models.model_observation, "
        "gpustack_ctl.resources.instance_management, "
        "gpustack_ctl.commands.instances, "
        "gpustack_ctl.output.pretty_instances; "
        "bad = [m for m in sys.modules if m == 'gpustack' or m.startswith('gpustack.') "
        "or m == 'pydantic' or m.startswith('pydantic.')]; "
        "assert not bad, bad"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_model_instance_states_match_gpustack_2_3_1_enum() -> None:
    upstream_states = tuple(member.value for member in ModelInstanceStateEnum)
    assert upstream_states == MODEL_INSTANCE_STATES
    assert len(MODEL_INSTANCE_STATES) == 9


# --- 2. models logs --offset / --limit validation & range mode ---


@pytest.mark.parametrize(
    ("kwargs", "expected_reason"),
    [
        ({"offset": None, "limit": 10}, "limit_requires_offset"),
        ({"offset": 0, "limit": None, "tail": 200}, "conflicting_log_range_options"),
        ({"offset": 0, "limit": 50, "tail": -1}, "conflicting_log_range_options"),
        ({"offset": None, "limit": 50, "tail": 10}, "conflicting_log_range_options"),
        ({"offset": 0, "limit": None, "follow": True}, "conflicting_log_range_options"),
        (
            {"offset": None, "limit": 50, "follow": True},
            "conflicting_log_range_options",
        ),
        ({"offset": -1, "limit": None}, "invalid_log_offset"),
        ({"offset": True, "limit": None}, "invalid_log_offset"),
        ({"offset": "0", "limit": None}, "invalid_log_offset"),
        ({"offset": 0, "limit": 0}, "invalid_log_limit"),
        ({"offset": 0, "limit": -5}, "invalid_log_limit"),
        ({"offset": 0, "limit": 10001}, "invalid_log_limit"),
        ({"offset": 0, "limit": True}, "invalid_log_limit"),
    ],
)
def test_validate_log_range_options_matrix(kwargs, expected_reason) -> None:
    with pytest.raises(ValidationError) as caught:
        validate_log_range_options(**kwargs)
    assert caught.value.details["reason"] == expected_reason


def test_validate_log_range_options_valid_defaults_and_bounds() -> None:
    assert validate_log_range_options(offset=None, limit=None) == (None, None, 200)
    assert validate_log_range_options(offset=None, limit=None, tail=50) == (
        None,
        None,
        50,
    )
    assert validate_log_range_options(offset=None, limit=None, tail=-1) == (
        None,
        None,
        -1,
    )
    assert validate_log_range_options(offset=0, limit=None) == (0, 1000, -1)
    assert validate_log_range_options(offset=25, limit=10000) == (25, 10000, -1)


def test_validate_log_download_options_rejects_range_and_download_conflicts() -> None:
    for bad in (
        {"download_to": "out.log", "offset": 0},
        {"download_to": "out.log", "limit": 50},
        {"download_to": "out.log", "offset": 0, "limit": 50},
    ):
        with pytest.raises(ValidationError) as caught:
            validate_log_download_options(
                source=None,
                worker_id=None,
                container_name=None,
                **bad,
            )
        assert caught.value.details["reason"] == "conflicting_log_download_options"

    with pytest.raises(ValidationError) as range_conflict:
        validate_log_download_options(
            download_to=None,
            source=None,
            worker_id=None,
            container_name=None,
            offset=0,
            tail=200,
        )
    assert range_conflict.value.details["reason"] == "conflicting_log_range_options"

    with pytest.raises(ValidationError) as follow_conflict:
        validate_log_download_options(
            download_to=None,
            source=None,
            worker_id=None,
            container_name=None,
            follow=True,
            offset=0,
        )
    assert follow_conflict.value.details["reason"] == "conflicting_log_range_options"

    assert validate_log_download_options(
        download_to=None,
        source="workload-main",
        worker_id=None,
        container_name=None,
        offset=10,
        limit=25,
    ) == (None, "workload-main")


def test_get_model_logs_range_mode_sends_offset_limit_omits_tail_and_parses_headers() -> (
    None
):
    client, requests = _make_logs_client(
        logs_handler=lambda req: httpx.Response(
            200,
            text="line 10\nline 11\n",
            headers={
                "X-Log-Offset": "10",
                "X-Log-Line-Count": "2",
                "X-Log-Total-Lines": "50",
                "X-Log-Total-Bytes": "4096",
            },
        )
    )
    result, warnings = get_model_logs(
        client,
        selector=ModelSelector(model_id=42),
        offset=10,
        limit=2,
        previous=True,
    )
    log_req = next(r for r in requests if r.url.path.endswith("/logs"))
    assert dict(log_req.url.params) == {
        "offset": "10",
        "limit": "2",
        "previous": "true",
    }
    assert "tail" not in log_req.url.params
    assert result["log_request"] == {
        "tail": None,
        "offset": 10,
        "limit": 2,
        "previous": True,
        "worker_id": None,
        "source": None,
        "container_name": None,
    }
    assert result["log_window"] == {
        "offset": 10,
        "line_count": 2,
        "total_lines": 50,
        "total_bytes": 4096,
        "has_more": True,
    }
    assert result["logs"] == {"text": "line 10\nline 11\n", "line_count": 2}
    assert len(warnings) == 1
    assert warnings[0]["code"] == "log_sample_may_be_truncated"
    assert "--offset 12" in warnings[0]["message"]


def test_get_model_logs_range_mode_with_source_and_eof_omits_truncation_warning() -> (
    None
):
    client, requests = _make_logs_client(
        logs_handler=lambda req: httpx.Response(
            200,
            text="line 8\nline 9\n",
            headers={
                "x-log-offset": "8",
                "x-log-line-count": "2",
                "x-log-total-lines": "10",
            },
        )
    )
    result, warnings = get_model_logs(
        client,
        selector=ModelSelector(model_id=42),
        source="workload-main",
        offset=8,
        limit=2,
    )
    log_req = next(r for r in requests if r.url.path.endswith("/logs"))
    assert dict(log_req.url.params) == {
        "offset": "8",
        "limit": "2",
        "source": "workload-main",
        "worker_id": "11",
    }
    assert result["log_window"] == {
        "offset": 8,
        "line_count": 2,
        "total_lines": 10,
        "total_bytes": None,
        "has_more": False,
    }
    assert warnings == []


def test_get_model_logs_ignores_malformed_x_log_headers_and_handles_missing_headers() -> (
    None
):
    client_bad, _ = _make_logs_client(
        logs_handler=lambda req: httpx.Response(
            200,
            text="line 0\nline 1\n",
            headers={
                "X-Log-Offset": "bad",
                "X-Log-Line-Count": "-1",
                "X-Log-Total-Lines": "10",
                "X-Log-Total-Bytes": "NaN",
            },
        )
    )
    result_bad, warnings_bad = get_model_logs(
        client_bad,
        selector=ModelSelector(model_id=42),
        offset=0,
        limit=2,
    )
    assert result_bad["log_window"] == {
        "offset": None,
        "line_count": None,
        "total_lines": 10,
        "total_bytes": None,
        "has_more": None,
    }
    assert any(w["code"] == "log_sample_may_be_truncated" for w in warnings_bad)

    client_none, _ = _make_logs_client(
        logs_handler=lambda req: httpx.Response(200, text="only one line\n")
    )
    result_none, warnings_none = get_model_logs(
        client_none,
        selector=ModelSelector(model_id=42),
        offset=0,
        limit=10,
    )
    assert result_none["log_window"] is None
    assert warnings_none == []


def test_get_model_logs_enforces_10_mib_response_cap_streaming_and_content_length() -> (
    None
):
    chunk = b"x" * (2 * 1024 * 1024)
    stream_chunks = _Chunks([chunk] * 8)  # 16 MiB total
    client_stream, _ = _make_logs_client(
        logs_handler=lambda req: httpx.Response(200, stream=stream_chunks)
    )
    with pytest.raises(APIError) as caught_stream:
        get_model_logs(
            client_stream,
            selector=ModelSelector(model_id=42),
            offset=0,
            limit=100,
        )
    assert caught_stream.value.code == "log_response_too_large"
    assert caught_stream.value.details["max_bytes"] == DEFAULT_LOG_RESPONSE_MAX_BYTES
    # 5 chunks = 10 MiB; 6th chunk triggers abort before reading chunks 7-8.
    assert stream_chunks.yielded == 6
    assert stream_chunks.closed

    client_cl, _ = _make_logs_client(
        logs_handler=lambda req: httpx.Response(
            200,
            content=b"small",
            headers={"Content-Length": str(DEFAULT_LOG_RESPONSE_MAX_BYTES + 1)},
        )
    )
    with pytest.raises(APIError) as caught_cl:
        get_model_logs(client_cl, selector=ModelSelector(model_id=42))
    assert caught_cl.value.code == "log_response_too_large"


# --- 3. Instance redaction bug fix ---


def test_normalize_instance_and_status_redact_all_secrets_without_mutating_input() -> (
    None
):
    raw = _secret_rich_instance()
    snapshot_before = deepcopy(raw)

    # Validate against gpustack==2.3.1 schemas to confirm test payload fidelity.
    validated_pub = ModelInstancePublic.model_validate(raw)
    assert isinstance(validated_pub.cache_config, CacheConfigSnapshot)
    assert isinstance(validated_pub.distributed_servers, DistributedServers)

    norm = normalize_instance(raw)
    norm_status = normalize_instance_status(raw)
    norm_identity = normalize_instance_identity(raw)
    redacted_full = redact_instance_record(raw)

    # Original object stays completely untouched.
    assert raw == snapshot_before

    for payload in (norm, norm_status, norm_identity, redacted_full):
        serialized = json.dumps(payload)
        assert SECRET_MARKER not in serialized, serialized
        assert "550e8400-e29b-41d4-a716-446655440000" not in serialized, serialized

    # Verify normalize_instance_status no longer overwrites redacted fields.
    assert "https://cache.internal:8443" in norm["state_message"]
    assert "[REDACTED_CREDENTIAL]" in norm["state_message"]
    assert norm_status["state_message"] == norm["state_message"]
    assert norm_status["distributed_servers"] == norm["distributed_servers"]
    assert "injected_backend_parameters" not in norm_status

    # Verify legacy_stop.token is stripped while metadata survives.
    legacy_stop = norm["distributed_servers"]["legacy_stop"]
    assert "token" not in legacy_stop
    assert legacy_stop["worker_ids"] == [11, 12]
    assert legacy_stop["restart_count"] == 1

    # Verify subordinate_workers arguments & state_message are scrubbed.
    sub = norm["distributed_servers"]["subordinate_workers"][0]
    assert "--host" in sub["arguments"]
    assert "10.0.0.12" in sub["arguments"]
    assert "http://10.0.0.12:9000" in sub["state_message"]
    assert "[REDACTED_CREDENTIAL]" in sub["state_message"]

    # Verify cache_config env, args, files, endpoint, reason are scrubbed cleanly.
    cc = norm_status["cache_config"]
    assert cc["cache_service_id"] == 3
    assert cc["chunk_size"] == 256
    assert cc["endpoint"]["url"] == "https://cache.internal:8443"
    assert cc["endpoint"]["params"] == {"locality": "local"}
    assert cc["env"]["LMCACHE_USE_EXPERIMENTAL"] == "True"
    assert cc["env"]["CACHE_DSN"] == "redis://redis.internal:6379"
    assert cc["env"]["AUTH_HEADER"] == "[REDACTED_CREDENTIAL]"
    assert cc["env"]["INLINE_CRED"] == "PASSWORD=[REDACTED]"
    assert "REDIS_PASSWORD" not in cc["env"]
    assert "LMCACHE_AUTH_KEY" not in cc["env"]
    assert "--port" in cc["args"] and "8443" in cc["args"]
    assert cc["files"]["/etc/lmcache/secret.token"] == "[REDACTED]"
    assert cc["files"]["/etc/lmcache/tls.key"] == "[REDACTED]"
    assert "chunk_size: 256" in cc["files"]["/etc/lmcache/config.yaml"]
    assert "api_key: [REDACTED]" in cc["files"]["/etc/lmcache/config.yaml"]
    assert "redis://redis.internal:6379" in cc["files"]["/etc/lmcache/config.yaml"]
    parsed_json_file = json.loads(cc["files"]["/etc/lmcache/auth.json"])
    assert "token" not in parsed_json_file
    assert parsed_json_file["endpoint"] == "https://cache.internal:8443"
    assert parsed_json_file["chunk_size"] == 256


# --- 4. Standalone instances resource & CLI & pretty rendering ---


def test_list_instances_filters_pagination_validation_and_redaction() -> None:
    inst1 = _secret_rich_instance()
    inst2 = {
        **_secret_rich_instance(),
        "id": 8,
        "name": "demo-inst-8",
        "state": "running",
        "state_message": None,
        "role": "decode",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/model-instances"
        page = request.url.params.get("page")
        assert request.url.params.get("model_id") == "42"
        assert request.url.params.get("worker_id") == "11"
        assert request.url.params.get("cluster_id") == "1"
        assert request.url.params.get("state") == "error"
        assert request.url.params.get("search") == "demo"
        if page == "1":
            return httpx.Response(
                200,
                json={
                    "items": [inst1],
                    "pagination": {"page": 1, "perPage": 1, "total": 2, "totalPage": 2},
                },
            )
        return httpx.Response(
            200,
            json={
                "items": [inst2],
                "pagination": {"page": 2, "perPage": 1, "total": 2, "totalPage": 2},
            },
        )

    client, requests = _mock_client(handler)
    result = list_instances(
        client,
        model_id=42,
        worker_id=11,
        cluster_id=1,
        state="error",
        search=" demo ",
    )
    assert len(requests) == 2
    assert result["count"] == 2
    assert result["filters"] == {
        "model_id": 42,
        "worker_id": 11,
        "cluster_id": 1,
        "state": "error",
        "search": "demo",
    }
    assert SECRET_MARKER not in json.dumps(result)

    # Empty state string is ignored as unset; invalid non-empty state and bad IDs fail pre-HTTP.
    uncalled, no_reqs = _mock_client(
        lambda r: pytest.fail(f"unexpected HTTP call: {r.method} {r.url}")
    )
    for bad_kwargs in (
        {"model_id": 0},
        {"model_id": True},
        {"worker_id": -2},
        {"cluster_id": 0},
        {"state": "not_a_real_state"},
        {"state": 123},
        {"search": 123},
    ):
        with pytest.raises(ValidationError):
            list_instances(uncalled, **bad_kwargs)
    assert no_reqs == []


def test_get_instance_normal_check_configuration_200_409_and_identity_mismatch() -> (
    None
):
    inst = _secret_rich_instance()

    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/model-instances/7"
        return httpx.Response(200, json=inst)

    client_ok, reqs_ok = _mock_client(ok_handler)
    res_plain = get_instance(client_ok, 7)
    assert dict(reqs_ok[0].url.params) == {}
    assert res_plain["check_configuration"] is False
    assert res_plain["configuration_fresh"] is None
    assert res_plain["instance"]["id"] == 7
    assert SECRET_MARKER not in json.dumps(res_plain)

    res_checked = get_instance(client_ok, 7, check_configuration=True)
    assert dict(reqs_ok[1].url.params) == {"check_configuration": "true"}
    assert res_checked["check_configuration"] is True
    assert res_checked["configuration_fresh"] is True
    assert SECRET_MARKER not in json.dumps(res_checked)

    client_stale, _ = _mock_client(
        lambda r: httpx.Response(
            409, json={"message": "The deployment configuration changed before launch"}
        )
    )
    with pytest.raises(APIError) as stale_err:
        get_instance(client_stale, 7, check_configuration=True)
    assert stale_err.value.code == "configuration_stale"
    assert stale_err.value.details == {
        "reason": "configuration_stale",
        "instance_id": 7,
        "status_code": 409,
    }

    client_mismatch, _ = _mock_client(
        lambda r: httpx.Response(200, json={**inst, "id": 999})
    )
    with pytest.raises(APIError) as mismatch_err:
        get_instance(client_mismatch, 7)
    assert mismatch_err.value.code == "instance_identity_unverified"

    uncalled, no_reqs = _mock_client(
        lambda r: pytest.fail(f"unexpected HTTP call: {r.method} {r.url}")
    )
    for bad_id in (0, -1, True):
        with pytest.raises(ValidationError):
            get_instance(uncalled, bad_id)
    assert no_reqs == []


def test_instances_cli_parser_schema_side_effects_and_end_to_end() -> None:
    parser = _build_standalone_instances_parser()
    for command in ("instances list", "instances get"):
        leaf = _find_subparser(parser, tuple(command.split()))
        assert classify_side_effect(command, leaf) == {
            "effect": "read",
            "confirmation": "none",
            "requires_settings": True,
        }
        assert "--read-timeout" in leaf._option_string_actions
        assert "--yes" not in leaf._option_string_actions
        assert "--confirm" not in leaf._option_string_actions
        schema = extract_parser_schema(leaf, exclude_dests=GLOBAL_OPTION_DESTS)
        jsonschema.Draft202012Validator.check_schema(schema)
        help_text = leaf.format_help()
        assert "Examples:" in help_text

    inst = _secret_rich_instance()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/model-instances":
            return httpx.Response(
                200,
                json={
                    "items": [inst],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        if request.url.path == "/v2/model-instances/7":
            if request.url.params.get("check_configuration") == "true":
                return httpx.Response(409, json={"detail": "stale"})
            return httpx.Response(200, json=inst)
        return httpx.Response(404)

    client, _ = _mock_client(handler)

    code_list, payload_list, err_list = _invoke_standalone(
        parser,
        ["instances", "list", "--model-id", "42", "--state", "error"],
        client,
    )
    assert code_list == 0, (payload_list, err_list)
    assert payload_list["data"]["count"] == 1
    assert SECRET_MARKER not in json.dumps(payload_list)

    code_get, payload_get, err_get = _invoke_standalone(
        parser,
        ["instances", "get", "7"],
        client,
    )
    assert code_get == 0, (payload_get, err_get)
    assert payload_get["data"]["instance"]["id"] == 7
    assert SECRET_MARKER not in json.dumps(payload_get)

    code_stale, payload_stale, _ = _invoke_standalone(
        parser,
        ["instances", "get", "--id", "7", "--check-configuration"],
        client,
    )
    assert code_stale == 4
    assert payload_stale["errors"][0]["code"] == "configuration_stale"
    assert payload_stale["errors"][0]["details"]["reason"] == "configuration_stale"

    # Invalid unknown option never leaks secret flag values.
    code_bad, payload_bad, err_bad = _invoke_standalone(
        parser,
        ["instances", "get", "7", f"--unknown={SECRET_MARKER}"],
        client,
    )
    assert code_bad == 2
    assert payload_bad["errors"][0]["code"] == "argument_error"
    assert SECRET_MARKER not in json.dumps(payload_bad) + err_bad


def test_pretty_instances_renderers_cover_list_empty_and_get_safely() -> None:
    inst = redact_instance_record(_secret_rich_instance())

    list_payload = render_success(
        summary="Listed 1 model instance(s).",
        data={"items": [inst], "count": 1},
        meta={"command": "gpustackctl instances list"},
    )
    list_buf = StringIO()
    with patch.dict(
        "gpustack_ctl.output.envelope._PRETTY_RENDERERS",
        PRETTY_RENDERERS,
    ):
        emit(list_payload, pretty=True, stream=list_buf)
    list_text = list_buf.getvalue()
    assert "demo-inst-7" in list_text
    assert "ROLE" in list_text
    assert "prefill" in list_text
    assert SECRET_MARKER not in list_text

    empty_payload = render_success(
        summary="Listed 0 model instance(s).",
        data={"items": [], "count": 0},
        meta={"command": "gpustackctl instances list"},
    )
    empty_buf = StringIO()
    with patch.dict(
        "gpustack_ctl.output.envelope._PRETTY_RENDERERS",
        PRETTY_RENDERERS,
    ):
        emit(empty_payload, pretty=True, stream=empty_buf)
    assert "No model instances matched the requested filters." in empty_buf.getvalue()

    get_payload = render_success(
        summary="Retrieved model instance 7 (configuration fresh).",
        data={
            "instance": inst,
            "check_configuration": True,
            "configuration_fresh": True,
        },
        meta={"command": "gpustackctl instances get"},
    )
    get_buf = StringIO()
    with patch.dict(
        "gpustack_ctl.output.envelope._PRETTY_RENDERERS",
        PRETTY_RENDERERS,
    ):
        emit(get_payload, pretty=True, stream=get_buf)
    get_text = get_buf.getvalue()
    assert "Configuration check:" in get_text
    assert "configuration_fresh: true" in get_text
    assert "Cache config:" in get_text
    assert "Distributed servers:" in get_text
    assert "Subordinate workers:" in get_text
    assert SECRET_MARKER not in get_text


def test_get_model_logs_fallback_non_streaming_client_and_status_redaction() -> None:
    inst = _secret_rich_instance()

    class _PlainHTTP:
        def __init__(self, log_text: str) -> None:
            self.log_text = log_text

        def get(self, path: str, *, params: dict[str, Any] | None = None):
            if path == "/v2/models/42":
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "id": 42,
                        "name": "demo-model",
                        "replicas": 1,
                        "ready_replicas": 1,
                    },
                )
            if path == "/v2/model-instances":
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "items": [inst],
                        "pagination": {
                            "page": 1,
                            "perPage": 200,
                            "total": 1,
                            "totalPage": 1,
                        },
                    },
                )
            if path == "/v2/model-route-targets":
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "items": [],
                        "pagination": {
                            "page": 1,
                            "perPage": 200,
                            "total": 0,
                            "totalPage": 1,
                        },
                    },
                )
            if path.endswith("/log-options"):
                return SimpleNamespace(status_code=404, json=lambda: {"detail": "nope"})
            if path.endswith("/logs"):
                return SimpleNamespace(
                    status_code=200,
                    text=self.log_text,
                    content=self.log_text.encode("utf-8"),
                )
            raise AssertionError(path)

    client_ok = SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: _PlainHTTP("ok\n"))
    )
    status_res, _ = get_model_status(client_ok, selector=ModelSelector(model_id=42))
    assert SECRET_MARKER not in json.dumps(status_res)
    assert "550e8400-e29b-41d4-a716-446655440000" not in json.dumps(status_res)

    logs_res, logs_warn = get_model_logs(
        client_ok, selector=ModelSelector(model_id=42), tail=1
    )
    assert logs_res["log_window"] is None
    assert logs_res["log_request"]["tail"] == 1
    assert any(w["code"] == "log_sample_may_be_truncated" for w in logs_warn)
    assert SECRET_MARKER not in json.dumps(logs_res)

    oversized = "a" * (DEFAULT_LOG_RESPONSE_MAX_BYTES + 10)
    client_big = SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: _PlainHTTP(oversized))
    )
    with pytest.raises(APIError) as big_err:
        get_model_logs(client_big, selector=ModelSelector(model_id=42))
    assert big_err.value.code == "log_response_too_large"

    client_502, _ = _make_logs_client(
        logs_handler=lambda req: httpx.Response(502, text="bad gateway")
    )
    with pytest.raises(APIError) as err_502:
        get_model_logs(client_502, selector=ModelSelector(model_id=42), offset=0)
    assert err_502.value.code == "remote_unavailable"

    # Empty --state is ignored as unset in list_instances.
    def empty_state_handler(request: httpx.Request) -> httpx.Response:
        assert "state" not in request.url.params
        return httpx.Response(
            200,
            json={
                "items": [],
                "pagination": {"page": 1, "perPage": 200, "total": 0, "totalPage": 1},
            },
        )

    empty_state_client, _ = _mock_client(empty_state_handler)
    empty_res = list_instances(empty_state_client, state="   ")
    assert empty_res["count"] == 0
    assert empty_res["filters"]["state"] is None


def test_models_logs_previous_follow_is_rejected_across_cli_and_helpers(capsys) -> None:
    from gpustack_ctl.commands.models import handle_logs
    from gpustack_ctl.models.log_follow import follow_model_logs
    from gpustack_ctl.output.event_stream import EventStream

    for extra_output in (
        ["--no-input", "--output", "json"],
        ["--no-input", "--output", "jsonl"],
        ["--no-input", "--pretty"],
    ):
        with patch("gpustack_ctl.cli.create_context") as create:
            assert (
                cli_main(
                    ["models", "logs", "demo", "--previous", "--follow", *extra_output]
                )
                == 2
            )
            create.assert_not_called()
        captured = capsys.readouterr()
        combined = captured.out + captured.err
        assert "previous container logs" in combined

    no_client_ctx = SimpleNamespace(
        settings=Settings("https://gpustack.example.com", "gsk-test"),
        client_builder=lambda _settings: (_ for _ in ()).throw(
            AssertionError("client should not be constructed")
        ),
    )
    direct_args = SimpleNamespace(
        download_to=None,
        source=None,
        worker_id=None,
        container=None,
        previous=True,
        follow=True,
        grep=None,
        grep_context=0,
        offset=None,
        limit=None,
        tail=None,
        instance_id=None,
        name="demo",
        model_id=None,
        log_events=EventStream(StringIO(), jsonl=True),
    )
    with pytest.raises(ValidationError) as handler_err:
        handle_logs(direct_args, no_client_ctx)
    assert handler_err.value.details["reason"] == "previous_follow_incompatible"
    assert "previous container logs" in handler_err.value.message

    with pytest.raises(ValidationError) as follow_err:
        follow_model_logs(
            SimpleNamespace(),
            selector=ModelSelector(model_id=42),
            events=EventStream(StringIO(), jsonl=True),
            instance_id=None,
            worker_id=None,
            container_name=None,
            tail=200,
            previous=True,
        )
    assert follow_err.value.details["reason"] == "previous_follow_incompatible"


def test_download_model_logs_rejects_user_owned_symlink_parent(tmp_path) -> None:
    from gpustack_ctl.models.model_logs import download_model_logs

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real_dir, target_is_directory=True)
    client, requests = _make_logs_client()

    with pytest.raises(ValidationError) as caught:
        download_model_logs(
            client,
            selector=ModelSelector(model_id=42),
            download_to=str(linked / "instance.log"),
        )
    assert caught.value.details["reason"] == "download_destination_unavailable"
    assert requests == []
    assert list(real_dir.iterdir()) == []


def test_instances_log_options_schema_cli_and_redaction() -> None:
    from gpustack.schemas.models import ModelInstanceLogOptions

    parser = _build_standalone_instances_parser()
    leaf = _find_subparser(parser, ("instances", "log-options"))
    assert classify_side_effect("instances log-options", leaf) == {
        "effect": "read",
        "confirmation": "none",
        "requires_settings": True,
    }
    assert "--read-timeout" in leaf._option_string_actions
    assert "--yes" not in leaf._option_string_actions
    assert "--confirm" not in leaf._option_string_actions
    schema = extract_parser_schema(leaf, exclude_dests=GLOBAL_OPTION_DESTS)
    jsonschema.Draft202012Validator.check_schema(schema)
    assert leaf.description and "Examples:" in leaf.description

    raw_options = ModelInstanceLogOptions(
        main_worker_id=11,
        workers=[
            {
                "worker_id": 11,
                "name": "worker-main",
                "restarts": [
                    {
                        "previous": False,
                        "containers": ["default"],
                        "sources": [
                            {
                                "id": "workload-main",
                                "worker_id": 11,
                                "restart_count": 0,
                                "previous": False,
                                "kind": "workload",
                                "label": "Engine",
                                "available": True,
                            }
                        ],
                    }
                ],
                "error": f"Failed fetching https://ops:{SECRET_MARKER}@worker-main:10150/logs",
            }
        ],
    ).model_dump(mode="json")
    raw_options["workers"][0]["api_token"] = SECRET_MARKER

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/v2/model-instances/7/log-options"
        return httpx.Response(200, json=raw_options)

    client, requests = _mock_client(handler)
    code, payload, err = _invoke_standalone(
        parser, ["instances", "log-options", "7"], client
    )
    assert code == 0, (payload, err)
    assert len(requests) == 1
    assert payload["data"]["instance_id"] == 7
    assert payload["data"]["main_worker_id"] == 11
    assert payload["data"]["workers"][0]["worker_id"] == 11
    assert "api_token" not in payload["data"]["workers"][0]
    assert "[REDACTED_URL]" in payload["data"]["workers"][0]["error"]
    assert SECRET_MARKER not in json.dumps(payload)

    uncalled, no_reqs = _mock_client(
        lambda r: pytest.fail(f"unexpected HTTP call: {r.method} {r.url}")
    )
    code_bad, bad_payload, _ = _invoke_standalone(
        parser, ["instances", "log-options", "--id", "0"], uncalled
    )
    assert code_bad == 2
    assert bad_payload["errors"][0]["code"] == "argument_error"
    assert no_reqs == []
