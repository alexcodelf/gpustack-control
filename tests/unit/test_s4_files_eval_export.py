"""Unit tests for Stage 4 Issue #49: logs flags, model-files get, and multi-spec evaluate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from gpustack.schemas.model_evaluations import (
    ModelEvaluationRequest,
    ModelEvaluationResponse,
)
from gpustack.schemas.model_files import ModelFilePublic

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.commands.models import handle_logs
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.context import CLIContext
from gpustack_ctl.core.errors import APIError, ArgumentError, ValidationError
from gpustack_ctl.models.model_evaluation import (
    evaluate_model,
    validate_evaluation_request,
)
from gpustack_ctl.models.model_file_management import get_model_file
from gpustack_ctl.output import emit

pytestmark = pytest.mark.slow

SPEC_BASE = {
    "source": "local_path",
    "local_path": "/models/demo",
    "backend": "vLLM",
    "replicas": 1,
    "gpu_selector": {"gpus_per_replica": 1},
}
RESULT_BASE = {
    "compatible": True,
    "compatibility_messages": [],
    "scheduling_messages": ["Fits cluster"],
    "default_spec": {**SPEC_BASE, "backend_version": "0.8.0"},
    "resource_claim": {"ram": 1024, "vram": 2048},
    "resource_claim_by_cluster_id": {"1": {"ram": 1024, "vram": 2048}},
    "error": None,
    "error_message": None,
}


def _make_client(
    handler,
    *,
    base_url: str = "http://test-server",
    organization_id: str | None = None,
) -> tuple[SimpleNamespace, list[httpx.Request]]:
    calls: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return handler(request)

    headers = {"Authorization": "Bearer mgmt-secret"}
    if organization_id is not None:
        headers["X-Organization-Id"] = organization_id
    http = httpx.Client(
        base_url=base_url,
        headers=headers,
        transport=httpx.MockTransport(wrapped),
    )
    client = SimpleNamespace(
        base_url=base_url,
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        close=http.close,
    )
    return client, calls


def _invoke_cli(
    client,
    argv: list[str],
    *,
    output: str = "json",
    organization_id: str | None = None,
):
    stdout, stderr = StringIO(), StringIO()
    flag = ["--pretty"] if output == "pretty" else ["--output", output]
    settings = Settings(
        "http://test-server",
        "mgmt-secret",
        gpustack_organization_id=organization_id,
    )
    with (
        patch("gpustack_ctl.core.context.load_settings", return_value=settings),
        patch("gpustack_ctl.core.context.build_client", return_value=client),
        patch("sys.stdin", StringIO()),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ):
        code = main([*argv, *flag, "--no-input"])
    out_text = stdout.getvalue()
    err_text = stderr.getvalue()
    if output == "json":
        return code, json.loads(out_text), err_text
    return code, out_text, err_text


# ---------------------------------------------------------------------------
# 1. models logs --offset / --limit / --tail default=None contract
# ---------------------------------------------------------------------------


def test_models_logs_parser_defaults_and_range_options() -> None:
    parser = build_parser()
    ns_default = parser.parse_args(["models", "logs", "demo"])
    assert ns_default.tail is None
    assert ns_default.offset is None
    assert ns_default.limit is None

    ns_range = parser.parse_args(
        ["models", "logs", "--id", "42", "--offset", "10", "--limit", "50"]
    )
    assert ns_range.tail is None
    assert ns_range.offset == 10
    assert ns_range.limit == 50

    ns_tail = parser.parse_args(["models", "logs", "--id", "42", "--tail", "120"])
    assert ns_tail.tail == 120


def test_handle_logs_forwards_offset_limit_tail_and_blocks_follow_range() -> None:
    context = CLIContext(
        settings=Settings("http://test-server", "mgmt-secret"),
        output="json",
        pretty=False,
        debug=False,
        command="gpustackctl models logs",
        version="0.1.0",
        client_builder=lambda _settings: SimpleNamespace(),
    )

    for conflict_ns in (
        SimpleNamespace(
            download_to=None,
            follow=True,
            offset=0,
            limit=None,
            tail=None,
            grep=None,
            grep_context=0,
            source=None,
            worker_id=None,
            container=None,
            previous=False,
            instance_id=None,
            model_id=42,
            name=None,
            route=None,
        ),
        SimpleNamespace(
            download_to=None,
            follow=True,
            offset=None,
            limit=50,
            tail=None,
            grep=None,
            grep_context=0,
            source=None,
            worker_id=None,
            container=None,
            previous=False,
            instance_id=None,
            model_id=42,
            name=None,
            route=None,
        ),
    ):
        with pytest.raises(ArgumentError) as caught:
            handle_logs(conflict_ns, context)
        assert caught.value.details["reason"] == "conflicting_log_range_options"

    captured: dict[str, object] = {}

    def fake_validate(**kwargs):
        captured["validate"] = kwargs
        return None, kwargs.get("source")

    def fake_get_logs(client, **kwargs):
        captured["get_logs"] = kwargs
        return (
            {
                "model": {"id": 42, "name": "demo"},
                "selected_instance": {"id": 7, "name": "demo-inst-1"},
                "selection": {"reason": "single_instance", "reason_detail": "only"},
                "log_request": {
                    "tail": None,
                    "offset": kwargs["offset"],
                    "limit": kwargs["limit"],
                    "previous": False,
                },
                "log_window": {
                    "offset": 10,
                    "line_count": 2,
                    "total_lines": 100,
                    "total_bytes": 4096,
                    "has_more": True,
                },
                "logs": {"text": "line a\nline b\n", "line_count": 2},
                "analysis": {},
                "identity": {},
            },
            [],
        )

    range_args = SimpleNamespace(
        download_to=None,
        follow=False,
        offset=10,
        limit=25,
        tail=None,
        grep=None,
        grep_context=0,
        source=None,
        worker_id=None,
        container=None,
        previous=False,
        instance_id=None,
        model_id=42,
        name=None,
        route=None,
    )
    with (
        patch(
            "gpustack_ctl.commands.models.validate_log_download_options",
            side_effect=fake_validate,
        ),
        patch(
            "gpustack_ctl.commands.models.get_model_logs",
            side_effect=fake_get_logs,
        ),
    ):
        envelope = handle_logs(range_args, context)

    assert captured["validate"]["offset"] == 10
    assert captured["validate"]["limit"] == 25
    assert captured["validate"]["tail"] is None
    assert captured["get_logs"]["offset"] == 10
    assert captured["get_logs"]["limit"] == 25
    assert captured["get_logs"]["tail"] is None

    stream = StringIO()
    emit(
        {
            **envelope,
            "meta": {"command": "gpustackctl models logs"},
        },
        pretty=True,
        stream=stream,
    )
    pretty_text = stream.getvalue()
    assert "- offset: 10" in pretty_text
    assert "- limit: 25" in pretty_text
    assert "Log window:" in pretty_text
    assert "- has_more: true" in pretty_text

    follow_captured: dict[str, object] = {}
    follow_args = SimpleNamespace(
        download_to=None,
        follow=True,
        offset=None,
        limit=None,
        tail=None,
        grep=None,
        grep_context=0,
        source=None,
        worker_id=None,
        container=None,
        previous=False,
        instance_id=None,
        model_id=42,
        name=None,
        route=None,
        log_events=SimpleNamespace(identity={}),
    )
    with (
        patch(
            "gpustack_ctl.commands.models.validate_log_download_options",
            side_effect=fake_validate,
        ),
        patch(
            "gpustack_ctl.commands.models.follow_model_logs",
            side_effect=lambda _client, **kw: follow_captured.update(kw),
        ),
    ):
        assert handle_logs(follow_args, context) is None
    assert follow_captured["tail"] == 200

    download_captured: dict[str, object] = {}

    def fake_validate_dl(**kwargs):
        download_captured["validate"] = kwargs
        return kwargs["download_to"], kwargs["source"]

    dl_args = SimpleNamespace(
        download_to="out.log",
        follow=False,
        offset=5,
        limit=None,
        tail=None,
        grep=None,
        grep_context=0,
        source=None,
        worker_id=None,
        container=None,
        previous=False,
        instance_id=None,
        model_id=42,
        name=None,
        route=None,
    )
    with (
        patch(
            "gpustack_ctl.commands.models.validate_log_download_options",
            side_effect=fake_validate_dl,
        ),
        patch(
            "gpustack_ctl.commands.models.download_model_logs",
            return_value=(
                {
                    "model": {"id": 42, "name": "demo"},
                    "selected_instance": {"id": 7, "name": "demo-inst-1"},
                    "download": {"saved_to": "out.log"},
                    "identity": {},
                },
                [],
            ),
        ),
    ):
        handle_logs(dl_args, context)
    assert download_captured["validate"]["offset"] == 5
    assert download_captured["validate"]["limit"] is None
    assert download_captured["validate"]["tail"] is None


def test_models_logs_download_commit_oserror_maps_to_write_failed(
    tmp_path: Path,
) -> None:
    model = {"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1}
    instance = {
        "id": 7,
        "name": "demo-inst-1",
        "model_id": 42,
        "model_name": "demo",
        "worker_id": 11,
        "worker_name": "worker-main",
        "state": "running",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/models/42":
            return httpx.Response(200, json=model)
        if path == "/v2/model-instances":
            return httpx.Response(
                200,
                json={"items": [instance], "pagination": {"totalPage": 1, "total": 1}},
            )
        if path == "/v2/model-instances/7":
            return httpx.Response(200, json=instance)
        if path == "/v2/model-instances/7/log-options":
            return httpx.Response(404, json={"detail": "not found"})
        if path == "/v2/model-instances/7/logs/download":
            return httpx.Response(
                200,
                content=b"log line\n",
                headers={"Content-Type": "text/plain; charset=utf-8"},
            )
        return httpx.Response(404, json={"detail": f"unexpected {path}"})

    client, calls = _make_client(handler)
    dest = tmp_path / "instance.log"
    with patch(
        "gpustack_ctl.core.file_input.PrivateFileReservation.commit",
        side_effect=OSError("disk full"),
    ):
        code, payload, _ = _invoke_cli(
            client, ["models", "logs", "--id", "42", "--download-to", str(dest)]
        )

    assert code != 0
    error = payload["errors"][0]
    assert error["code"] == "log_download_write_failed"
    assert error["details"]["reason"] == "log_download_write_failed"
    assert error["details"]["path"] == str(dest)
    assert "disk full" not in json.dumps(payload)
    assert any(r.url.path.endswith("/logs/download") for r in calls)
    assert not dest.exists() or dest.read_bytes() == b""
    assert list(tmp_path.glob(".*")) == []


# ---------------------------------------------------------------------------
# 2. models file-get
# ---------------------------------------------------------------------------


def _file_row(**overrides) -> dict:
    row = {
        "id": 55,
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-8B",
        "huggingface_filename": None,
        "model_scope_model_id": None,
        "model_scope_file_path": None,
        "local_path": None,
        "local_dir": "/var/lib/gpustack/cache/hf/Qwen3-8B",
        "worker_id": 11,
        "cleanup_on_delete": True,
        "is_lora": False,
        "base_model": None,
        "size": 1024,
        "download_progress": 100.0,
        "resolved_paths": ["/var/lib/gpustack/cache/hf/Qwen3-8B"],
        "state": "ready",
        "state_message": None,
        "owner_principal_id": 12,
        "created_at": "2026-11-23T01:00:00Z",
        "updated_at": "2026-11-23T01:05:00Z",
    }
    row.update(overrides)
    return row


def test_models_file_get_projects_timestamps_and_redacts_urls() -> None:
    row = _file_row(
        state_message="failed https://user:topsecret@hf.co/Qwen/Qwen3-8B?token=abc"
    )
    ModelFilePublic.model_validate(row)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v2/model-files/55":
            return httpx.Response(200, json=row)
        return httpx.Response(404, json={"detail": "not found"})

    client, calls = _make_client(handler)
    try:
        code, payload, stderr = _invoke_cli(client, ["models", "file-get", "55"])
        assert code == 0, (payload, stderr)
        resource = payload["data"]["resource"]
        assert resource["id"] == 55
        assert resource["created_at"] == "2026-11-23T01:00:00Z"
        assert resource["updated_at"] == "2026-11-23T01:05:00Z"
        assert resource["ready"] is True
        assert "topsecret" not in json.dumps(payload)
        assert len(calls) == 1
    finally:
        client.close()

    client_p, _ = _make_client(handler)
    try:
        code_p, pretty_out, stderr_p = _invoke_cli(
            client_p, ["models", "file-get", "--id", "55"], output="pretty"
        )
        assert code_p == 0, stderr_p
        assert "Model file:" in pretty_out
        assert "- id: 55" in pretty_out
        assert "- created_at: 2026-11-23T01:00:00Z" in pretty_out
    finally:
        client_p.close()

    client_err, _ = _make_client(handler)
    try:
        with pytest.raises(ValidationError):
            get_model_file(client_err, file_id=0)
    finally:
        client_err.close()


# ---------------------------------------------------------------------------
# 3. Multi-spec deploy evaluate
# ---------------------------------------------------------------------------


def test_deploy_evaluate_multi_spec_and_backward_compatibility(tmp_path: Path) -> None:
    spec2 = {**SPEC_BASE, "local_path": "/models/demo-2", "replicas": 2}
    res2 = {
        **RESULT_BASE,
        "compatible": False,
        "compatibility_messages": ["Insufficient VRAM"],
    }

    # Default allow_multiple_specs=False still rejects >1 spec (keeps planner 1-spec).
    with pytest.raises(ValidationError):
        validate_evaluation_request(
            {"cluster_id": 1, "model_specs": [SPEC_BASE, spec2]}
        )
    # cluster_id=None remains strictly rejected even with allow_multiple_specs=True.
    for bad_cluster in (None, 0, -1, True):
        with pytest.raises(ValidationError):
            validate_evaluation_request(
                {"cluster_id": bad_cluster, "model_specs": [SPEC_BASE, spec2]},
                allow_multiple_specs=True,
            )

    # >20 specs rejected cleanly before network.
    over_20 = [{**SPEC_BASE, "local_path": f"/models/demo-{idx}"} for idx in range(21)]
    fail_client, fail_calls = _make_client(lambda _r: httpx.Response(500))
    try:
        over_path = tmp_path / "over20.json"
        over_path.write_text(json.dumps({"cluster_id": 1, "model_specs": over_20}))
        over_path.chmod(0o600)
        code, payload, _ = _invoke_cli(
            fail_client, ["deploy", "evaluate", "-f", str(over_path)]
        )
        assert code == 2
        assert (
            payload["errors"][0]["details"]["reason"]
            == "evaluation_spec_count_exceeded"
        )
        assert fail_calls == []
    finally:
        fail_client.close()

    # Single-spec keeps exact backward-compatible report shape (no spec_count/results).
    single_client, _ = _make_client(
        lambda _r: httpx.Response(200, json={"results": [RESULT_BASE]})
    )
    try:
        single_path = tmp_path / "single.json"
        single_path.write_text(
            json.dumps({"cluster_id": 1, "model_specs": [SPEC_BASE]})
        )
        single_path.chmod(0o600)
        code, payload, stderr = _invoke_cli(
            single_client, ["deploy", "evaluate", "-f", str(single_path)]
        )
        assert code == 0, (payload, stderr)
        assert payload["data"]["status"] == "compatible"
        assert payload["data"]["result"] == RESULT_BASE
        assert "results" not in payload["data"]
        assert "spec_count" not in payload["data"]
    finally:
        single_client.close()

    # Multi-spec mixed results -> status="partial", independent_evaluation=True.
    batch_body = {"cluster_id": 1, "model_specs": [SPEC_BASE, spec2]}
    ModelEvaluationRequest.model_validate(batch_body)
    ModelEvaluationResponse.model_validate({"results": [RESULT_BASE, res2]})

    batch_out = tmp_path / "batch-result.json"
    batch_in = tmp_path / "batch.json"
    batch_in.write_text(json.dumps(batch_body))
    batch_in.chmod(0o600)
    batch_client, batch_calls = _make_client(
        lambda r: (
            httpx.Response(200, json={"results": [RESULT_BASE, res2]})
            if r.method == "POST" and r.url.path == "/v2/model-evaluations"
            else httpx.Response(404)
        )
    )
    try:
        code, payload, stderr = _invoke_cli(
            batch_client,
            [
                "deploy",
                "evaluate",
                "-f",
                str(batch_in),
                "--result-file",
                str(batch_out),
            ],
        )
        assert code == 0, (payload, stderr)
        data = payload["data"]
        assert data["status"] == "partial"
        assert data["spec_count"] == 2
        assert data["compatible_count"] == 1
        assert data["incompatible_count"] == 1
        assert data["error_count"] == 0
        assert data["independent_evaluation"] is True
        assert data["results"] == [RESULT_BASE, res2]
        assert data["result"] == RESULT_BASE
        assert len(batch_calls) == 1
        assert batch_out.stat().st_mode & 0o777 == 0o600
    finally:
        batch_client.close()

    # All-compatible (20 specs) and all-incompatible and all-failed modes.
    twenty_specs = [
        {**SPEC_BASE, "local_path": f"/models/demo-{idx}"} for idx in range(20)
    ]
    twenty_results = [deepcopy(RESULT_BASE) for _ in range(20)]
    all_ok_client, _ = _make_client(
        lambda _r: httpx.Response(200, json={"results": twenty_results})
    )
    try:
        report_20 = evaluate_model(
            all_ok_client,
            request={"cluster_id": 1, "model_specs": twenty_specs},
            server_url="http://test-server",
            allow_multiple_specs=True,
        )
        assert report_20["status"] == "compatible"
        assert report_20["spec_count"] == 20
        assert report_20["compatible_count"] == 20
    finally:
        all_ok_client.close()

    all_err_results = [
        {
            **RESULT_BASE,
            "compatible": False,
            "error": True,
            "error_message": "eval failed",
        },
        {
            **RESULT_BASE,
            "compatible": False,
            "error": True,
            "error_message": "eval failed 2",
        },
    ]
    all_err_client, _ = _make_client(
        lambda _r: httpx.Response(200, json={"results": all_err_results})
    )
    try:
        with pytest.raises(APIError) as caught:
            evaluate_model(
                all_err_client,
                request=batch_body,
                server_url="http://test-server",
                allow_multiple_specs=True,
            )
        assert caught.value.code == "evaluation_failed"
        assert caught.value.data["status"] == "failed"
        assert caught.value.data["error_count"] == 2
    finally:
        all_err_client.close()

    # Uncorrelated response length (1 result for 2 specs) fails as invalid.
    mismatch_client, _ = _make_client(
        lambda _r: httpx.Response(200, json={"results": [RESULT_BASE]})
    )
    try:
        with pytest.raises(APIError) as caught:
            evaluate_model(
                mismatch_client,
                request=batch_body,
                server_url="http://test-server",
                allow_multiple_specs=True,
            )
        assert caught.value.code == "evaluation_response_invalid"
    finally:
        mismatch_client.close()


# ---------------------------------------------------------------------------
# 4. Runtime dependency boundary (zero gpustack / pydantic imports)
# ---------------------------------------------------------------------------


def test_stage4_files_eval_export_runtime_modules_have_no_gpustack_or_pydantic() -> (
    None
):
    script = (
        "import sys; "
        "import gpustack_ctl.models.model_file_management, "
        "gpustack_ctl.models.model_evaluation, "
        "gpustack_ctl.commands.models, "
        "gpustack_ctl.commands.model_evaluations, "
        "gpustack_ctl.output.pretty_models; "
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
