"""Tier 5 white-box adversarial hardening & regression tests for M6 Phase 2."""

from __future__ import annotations

import json
import time
from argparse import Namespace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.clients.watch_stream import watch_collection
from gpustack_ctl.commands.routes import handle_policy_get, handle_policy_set
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.control_input import (
    build_dry_run_preview,
    confirm_change,
    validate_sort_by,
)
from gpustack_ctl.core.errors import APIError, UserActionRequiredError, ValidationError
from gpustack_ctl.core.file_input import object_contains_secrets
from gpustack_ctl.core.log_scrubbing import (
    compute_tail_quote_mask,
    has_unquoted_whitespace,
    has_valid_opening_quote_bs,
    log_fragments,
    safe_fragment_split,
    scan_quote_states,
    scrub_log_fragments,
)
from gpustack_ctl.core.redaction import (
    flag_assignment_rhs_values,
    has_credential_arguments,
    redact_error_payload,
    redact_kv_or_comma_list,
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_log_text,
)
from gpustack_ctl.core.structured_input import load_structured_file_or_stdin
from gpustack_ctl.models.log_follow import follow_model_logs
from gpustack_ctl.models.model_discovery import _redact_value as discovery_redact_value
from gpustack_ctl.models.model_evaluation import (
    evaluate_model,
    public_evaluation_result,
)
from gpustack_ctl.models.model_file_management import project_model_file
from gpustack_ctl.models.model_file_observation import (
    model_file_record,
    safe_model_file,
)
from gpustack_ctl.models.model_logs import (
    download_model_logs,
    get_model_logs,
)
from gpustack_ctl.models.model_observation import (
    ModelSelector,
    normalize_model,
    normalize_model_for_update,
    normalize_model_list_item,
    normalize_model_status,
)
from gpustack_ctl.output.envelope import render_error
from gpustack_ctl.output.event_stream import EventStream
from gpustack_ctl.output.pretty_deploy import _print_pretty_apply
from gpustack_ctl.output.pretty_models import _print_pretty_rollout
from gpustack_ctl.output.projection import (
    project_deployment_response,
    project_response,
    public_deployment_output,
)
from gpustack_ctl.resources.access_management import (
    AccessShowOptions,
    create_route_access,
    show_route_access,
)
from gpustack_ctl.resources.api_key_management import (
    _scrub_api_key,
    create_key,
    get_key,
    list_keys,
    update_key,
)
from gpustack_ctl.resources.capability_management import discover_capabilities
from gpustack_ctl.resources.cluster_management import (
    _public_cluster,
    _redact_topology_response,
)
from gpustack_ctl.resources.fleet_status import (
    _redact_record as fleet_redact_record,
)
from gpustack_ctl.resources.fleet_status import _redact_text as fleet_redact_text
from gpustack_ctl.resources.inference_backend_management import (
    _public_backend,
)
from gpustack_ctl.resources.instance_management import get_instance_log_options
from gpustack_ctl.resources.instance_redaction import (
    redact_argv,
    redact_instance_record,
)
from gpustack_ctl.resources.inventory_management import (
    get_inventory,
    list_inventory,
    watch_gpu_devices,
)
from gpustack_ctl.resources.model_provider_management import (
    _public_provider,
)
from gpustack_ctl.resources.resource_selector import redact_diff_value
from gpustack_ctl.resources.route_management import (
    create_route,
    get_route,
    list_routes,
    update_route,
)
from gpustack_ctl.resources.route_target_management import (
    get_target,
    list_targets,
    set_fallback,
    update_target,
)
from gpustack_ctl.resources.worker_management import (
    _public_worker,
    get_worker,
    update_worker,
)
from gpustack_ctl.resources.write_workflow import run_creation

# Linear O(N) scans over 60-140 KiB inputs finish well under 1s even on noisy CI
# runners, whereas quadratic O(N^2) ReDoS regressions take tens of seconds.
_LINEAR_TIME_BUDGET_SECONDS = 2.0


class _Chunks(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.closed = False

    def __iter__(self):
        yield from self._chunks

    def close(self) -> None:
        self.closed = True


def _mock_sdk_client(handler: Any) -> tuple[Any, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def dispatch(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    http = httpx.Client(
        base_url="https://gpustack.example/v2/",
        headers={"Authorization": "Bearer test-mgmt-token"},
        transport=httpx.MockTransport(dispatch),
    )
    client = SimpleNamespace(
        base_url="https://gpustack.example",
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        close=http.close,
    )
    return client, requests


def _run_cli(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    handler: Any,
) -> tuple[int, dict[str, Any]]:
    monkeypatch.setenv("GPUSTACK_URL", "https://gpustack.example")
    monkeypatch.setenv("GPUSTACK_API_KEY", "test-mgmt-key")
    monkeypatch.setattr(
        "gpustack_ctl.core.context.build_client",
        lambda settings: _mock_sdk_client(handler)[0],
    )
    code = main([*argv, "--no-input", "--output", "json"])
    out = capsys.readouterr().out
    return code, json.loads(out)


# ---------------------------------------------------------------------------
# Defect 1: Scrub secrets in models logs & models logs --follow
# ---------------------------------------------------------------------------


def test_defect1_models_logs_and_follow_scrub_secrets_across_chunks() -> None:
    def make_handler(chunks: list[bytes] | None = None, body_text: str = ""):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/v2/models/42":
                return httpx.Response(
                    200,
                    json={"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1},
                )
            if path == "/v2/model-instances":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 7,
                                "model_id": 42,
                                "name": "demo-inst",
                                "state": "running",
                            }
                        ],
                        "pagination": {"totalPage": 1, "total": 1},
                    },
                )
            if path == "/v2/model-instances/7":
                return httpx.Response(
                    200,
                    json={
                        "id": 7,
                        "model_id": 42,
                        "name": "demo-inst",
                        "state": "running",
                    },
                )
            if path.endswith("/log-options"):
                return httpx.Response(404, json={"detail": "not found"})
            if path.endswith("/logs"):
                if chunks is not None:
                    return httpx.Response(200, stream=_Chunks(chunks))
                return httpx.Response(200, text=body_text)
            return httpx.Response(404)

        return handler

    raw_log = (
        "Authorization: Bearer sk-model-secret-999\n"
        "2026-11-26 info HF_TOKEN=hf_model_secret_999\n"
        "2026-11-26 info api_key=sk-model-secret-888\n"
        "2026-11-26 info --api-key=sk-cli-secret-111 --api-key sk-cli-secret-222\n"
        "2026-11-26 info url=https://user:pass@registry.example/v2\n"
        "2026-11-26 info Authorization: Bearer [REDACTED] (401)\n"
        "2026-11-26 info ready\n"
    )
    client, _ = _mock_sdk_client(make_handler(body_text=raw_log))
    try:
        result, _ = get_model_logs(client, selector=ModelSelector(model_id=42))
    finally:
        client.close()

    scrubbed_text = result["logs"]["text"]
    for secret in (
        "sk-model-secret-999",
        "hf_model_secret_999",
        "sk-model-secret-888",
        "sk-cli-secret-111",
        "sk-cli-secret-222",
        "user:pass",
    ):
        assert secret not in scrubbed_text
    assert "2026-11-26 info ready" in scrubbed_text
    assert "Authorization: Bearer [REDACTED] (401)" in scrubbed_text
    assert "https://registry.example" in scrubbed_text

    # Now split every secret across HTTP chunk boundaries in follow_model_logs,
    # including a trailing line without a newline.
    split_chunks = [
        b"2026-11-26 info Authoriz",
        b"ation: Bearer sk-follow-999\n2026-11-26 info HF_",
        b"TOKEN=hf_follow_999\n2026-11-26 info api_",
        b"key=sk-follow-888\n2026-11-26 info url=https://u:p",
        b"w@registry.example/v2",
    ]
    follow_client, _ = _mock_sdk_client(make_handler(chunks=split_chunks))
    out_buf = StringIO()
    try:
        follow_model_logs(
            follow_client,
            selector=ModelSelector(model_id=42),
            events=EventStream(out_buf, jsonl=True),
            instance_id=None,
            worker_id=None,
            container_name=None,
            tail=50,
        )
    finally:
        follow_client.close()

    serialized = out_buf.getvalue()
    for secret in ("sk-follow-999", "hf_follow_999", "sk-follow-888", "u:pw"):
        assert secret not in serialized
    events = [json.loads(line) for line in serialized.splitlines()]
    log_text = "".join(e["data"]["text"] for e in events if e["type"] == "log")
    assert "HF_TOKEN=[REDACTED]" in log_text
    assert "api_key=[REDACTED]" in log_text
    assert "https://registry.example" in log_text


# ---------------------------------------------------------------------------
# Defect 2: Quoted-space inline credentials & 0644 Tier 2 YAML rejection
# ---------------------------------------------------------------------------


def test_defect2_quoted_space_inline_credentials_and_tier2_0644_rejection(
    tmp_path: Path,
) -> None:
    assert has_credential_arguments("vllm serve --env='API_KEY=my secret'") is True
    assert has_credential_arguments('vllm serve --env="API_KEY=my secret"') is True
    assert has_credential_arguments('vllm serve --env=API_KEY="my secret"') is True
    assert (
        has_credential_arguments(
            "vllm serve --env='VLLM_MAX_TOKEN=1024' --dtype=bfloat16"
        )
        is False
    )
    assert has_credential_arguments("See --note='check max=1' for tuning") is False

    assert (
        redact_sensitive_fields({"run_command": "vllm serve --env='API_KEY=my secret'"})
        == {}
    )
    safe = {"run_command": "vllm serve --env='VLLM_MAX_TOKEN=1024'"}
    assert redact_sensitive_fields(safe) == safe

    pub_secret_yaml = tmp_path / "pub_secret.yaml"
    pub_secret_yaml.write_text(
        "name: demo\nrun_command: \"vllm serve --env='API_KEY=my secret'\"\n",
        encoding="utf-8",
    )
    pub_secret_yaml.chmod(0o644)
    with pytest.raises(ValidationError) as exc_info:
        load_structured_file_or_stdin(
            str(pub_secret_yaml),
            require_private=False,
            require_private_if_secrets=True,
        )
    assert exc_info.value.details["reason"] == "verification_record_not_private"

    pub_secret_yaml.chmod(0o600)
    loaded = load_structured_file_or_stdin(
        str(pub_secret_yaml),
        require_private=False,
        require_private_if_secrets=True,
    )
    assert loaded["name"] == "demo"

    pub_safe_yaml = tmp_path / "pub_safe.yaml"
    pub_safe_yaml.write_text(
        "name: demo\nrun_command: \"vllm serve --env='VLLM_MAX_TOKEN=1024'\"\n",
        encoding="utf-8",
    )
    pub_safe_yaml.chmod(0o644)
    loaded_safe = load_structured_file_or_stdin(
        str(pub_safe_yaml),
        require_private=False,
        require_private_if_secrets=True,
    )
    assert loaded_safe["name"] == "demo"


# ---------------------------------------------------------------------------
# Defect 3: --dry-run --result-file must not leave 0-byte orphan in clusters/backends
# ---------------------------------------------------------------------------


def test_defect3_dry_run_result_file_not_reserved_for_routes_create(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    created_route: dict[str, Any] = {}

    def route_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v2/model-routes":
            items = [created_route] if created_route else []
            return httpx.Response(
                200,
                json={
                    "items": items,
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": len(items),
                        "totalPage": 1,
                    },
                },
            )
        if request.method == "POST" and request.url.path == "/v2/model-routes":
            posted = json.loads(request.content.decode("utf-8"))
            created_route.clear()
            created_route.update(
                {
                    "id": 10,
                    "name": posted["name"],
                    "categories": posted.get("categories", []),
                    "generic_proxy": posted.get("generic_proxy", False),
                }
            )
            return httpx.Response(201, json=created_route)
        if request.method == "GET" and request.url.path == "/v2/model-routes/10":
            return httpx.Response(200, json=created_route)
        return httpx.Response(404)

    route_result = tmp_path / "route_result.json"
    code, body = _run_cli(
        monkeypatch,
        capsys,
        [
            "routes",
            "create",
            "--name",
            "r1",
            "--dry-run",
            "--result-file",
            str(route_result),
        ],
        route_handler,
    )
    assert code == 0, body
    assert not route_result.exists()

    code2, body2 = _run_cli(
        monkeypatch,
        capsys,
        [
            "routes",
            "create",
            "--name",
            "r1",
            "--yes",
            "--result-file",
            str(route_result),
        ],
        route_handler,
    )
    assert code2 == 0, body2
    assert route_result.exists()
    assert (route_result.stat().st_mode & 0o777) == 0o600


# ---------------------------------------------------------------------------
# Defect 5: Preserve [REDACTED] + trailing context in redact_url_credentials
# ---------------------------------------------------------------------------


def test_defect5_redact_url_credentials_preserves_redacted_with_trailing_text() -> None:
    assert (
        redact_url_credentials("Authorization: Bearer [REDACTED] (401)")
        == "Authorization: Bearer [REDACTED] (401)"
    )
    assert (
        redact_url_credentials("Bearer [REDACTED] from upstream")
        == "Bearer [REDACTED] from upstream"
    )
    assert (
        redact_url_credentials(
            "Authorization: Bearer [REDACTED] Bearer sk-second-secret"
        )
        == "Authorization: Bearer [REDACTED] [REDACTED_CREDENTIAL]"
    )
    assert (
        redact_url_credentials("Authorization: Bearer [REDACTED]foo")
        == "[REDACTED_CREDENTIAL]"
    )


# ---------------------------------------------------------------------------
# Defect 6: validate_sort_by default safe field_pattern rejects injection/flags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_sort", ["--name", "-.", "name;drop", "name=1&admin=1"])
@pytest.mark.parametrize(
    "argv_prefix",
    [
        ["models", "list"],
        ["clusters", "list"],
        ["workers", "list"],
        ["routes", "list"],
        ["api-keys", "list"],
    ],
)
def test_defect6_sort_by_rejects_flag_or_special_chars_without_http(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv_prefix: list[str],
    bad_sort: str,
) -> None:
    calls: list[str] = []

    def forbid_http(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        raise AssertionError(f"Unexpected HTTP call to {request.url.path}")

    code, body = _run_cli(
        monkeypatch,
        capsys,
        [*argv_prefix, f"--sort-by={bad_sort}"],
        forbid_http,
    )
    assert code == 2, (argv_prefix, bad_sort, body)
    assert body["errors"][0]["details"]["reason"] == "invalid_sort_by"
    assert body["errors"][0]["details"]["request_outcome"] == "not_sent"
    assert calls == []
    assert validate_sort_by("name,-created_at") == "name,-created_at"


# ---------------------------------------------------------------------------
# Defect 7: watch_collection buffers multi-line pretty-printed PaginatedList JSON
# ---------------------------------------------------------------------------


def test_defect7_watch_collection_handles_multiline_pretty_paginated_list() -> None:
    pretty_body = json.dumps(
        {
            "items": [{"id": 1, "name": "brace } in string", "state": "running"}],
            "pagination": {"total": 1},
        },
        indent=2,
    ).encode("utf-8")

    for headers in ({"Content-Type": "application/json"}, {}):
        chunks = _Chunks([pretty_body[:24], pretty_body[24:]])
        client, _ = _mock_sdk_client(
            lambda _r, c=chunks, h=headers: httpx.Response(200, stream=c, headers=h)
        )
        buf = StringIO()
        try:
            summary = watch_collection(
                client,
                "/v2/clusters",
                params={},
                resource_name="cluster",
                scrub_item=lambda item: item,
                events=EventStream(buf, jsonl=True),
            )
        finally:
            client.close()
        assert summary["event_count"] == 1
        events = [json.loads(line) for line in buf.getvalue().splitlines()]
        warnings = [e for e in events if e["type"] == "warning"]
        assert not any(
            w["data"].get("code") == "watch_invalid_event" for w in warnings
        ), warnings
        assert any(
            w["data"].get("code") == "watch_non_streaming_snapshot" for w in warnings
        )
        snap = next(e for e in events if e["type"] == "snapshot")
        assert snap["data"]["item"]["name"] == "brace } in string"

    # Malformed single-line JSON recovers cleanly on the following valid event.
    mixed_chunks = _Chunks(
        [b'{bad json}\n{"type": 1, "id": 9, "data": {"id": 9, "name": "ok"}}\n']
    )
    mixed_client, _ = _mock_sdk_client(
        lambda _r: httpx.Response(200, stream=mixed_chunks)
    )
    mixed_buf = StringIO()
    try:
        mixed_summary = watch_collection(
            mixed_client,
            "/v2/clusters",
            params={},
            resource_name="cluster",
            scrub_item=lambda item: item,
            events=EventStream(mixed_buf, jsonl=True),
        )
    finally:
        mixed_client.close()
    assert mixed_summary["event_count"] == 1
    mixed_events = [json.loads(line) for line in mixed_buf.getvalue().splitlines()]
    assert any(
        e["type"] == "warning" and e["data"].get("code") == "watch_invalid_event"
        for e in mixed_events
    )


# ---------------------------------------------------------------------------
# Defect 9: sibling commands/*.py modules tolerate SimpleNamespace without .output
# ---------------------------------------------------------------------------


def test_defect9_sibling_command_handlers_tolerate_context_without_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from gpustack_ctl.commands import (
        api_keys,
        backends,
        clusters,
        instances,
        inventory,
        model_providers,
        route_targets,
        routes,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "items": [{"id": 1, "name": "item-1"}],
                "pagination": {"page": 1, "perPage": 200, "total": 1, "totalPage": 1},
            },
        )

    client, _ = _mock_sdk_client(handler)
    try:
        ctx = SimpleNamespace(
            pretty=False,
            settings=Settings(
                gpustack_url="https://gpustack.example",
                gpustack_api_key="test-key",
            ),
            client_builder=lambda _s: client,
        )
        api_keys.handle_list(
            SimpleNamespace(user_id=None, search=None, sort_by=None), ctx
        )
        backends.handle_list(
            SimpleNamespace(
                search=None,
                backend_source=None,
                community=None,
                include_deprecated=False,
            ),
            ctx,
        )
        clusters.handle_list(SimpleNamespace(), ctx)
        instances.handle_list(
            SimpleNamespace(
                model_id=None,
                worker_id=None,
                state=None,
                search=None,
                watch=False,
            ),
            ctx,
        )
        inventory.handle_inventory_list(
            SimpleNamespace(
                collection="workers",
                resource_label="workers",
                cluster_id=None,
                name=None,
                search=None,
                uuid=None,
                me=False,
                labels=None,
                sort_by=None,
                watch=False,
            ),
            ctx,
        )
        model_providers.handle_list(SimpleNamespace(), ctx)
        route_targets.handle_list(
            SimpleNamespace(
                route_id=None,
                route_name=None,
                model_id=None,
                provider_id=None,
                name=None,
                search=None,
                sort_by=None,
            ),
            ctx,
        )
        routes.handle_list(
            SimpleNamespace(
                search=None,
                name=None,
                categories=None,
                sort_by=None,
            ),
            ctx,
        )
    finally:
        client.close()
    capsys.readouterr()


# ---------------------------------------------------------------------------
# Defect 10: projection._parse_literal rejects unescaped internal single quotes
# ---------------------------------------------------------------------------


def test_defect10_projection_rejects_unescaped_internal_single_quotes() -> None:
    payload = {"ok": True, "data": {"items": [{"a": "ok"}]}}
    with pytest.raises(ValidationError) as exc_info:
        project_response(payload, path=".data.items[] | 'a' + 'b'")
    assert exc_info.value.details["reason"] == "unsupported_path"
    assert (
        project_response(
            {"ok": True, "data": {"items": [{"a": "ok"}]}},
            path=".data.items[] | select(.a == 'ok') | 'matched'",
        )
        == "matched"
    )


# ---------------------------------------------------------------------------
# Defect 11: --plan-json "" boundary contract & usage unknown -f keys rejection
# ---------------------------------------------------------------------------


def test_defect11_plan_json_empty_boundary_and_usage_unknown_payload_keys(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def forbid_http(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        raise AssertionError(f"Unexpected HTTP call to {request.url.path}")

    code_empty, body_empty = _run_cli(
        monkeypatch,
        capsys,
        ["deploy", "apply", "--plan-json", "", "--confirm"],
        forbid_http,
    )
    assert code_empty == 2, body_empty
    assert body_empty["errors"][0]["code"] == "argument_error"

    code_bad, body_bad = _run_cli(
        monkeypatch,
        capsys,
        ["deploy", "apply", "--plan-json", "{bad", "--confirm"],
        forbid_http,
    )
    assert code_bad == 5, body_bad
    assert body_bad["errors"][0]["code"] == "plan_invalid"
    assert calls == []


# ---------------------------------------------------------------------------
# Iteration 2 Gap 1: model_observation argv quotes/env & state_message/reason
# ---------------------------------------------------------------------------


def test_iter2_gap1_model_observation_argv_and_state_message_redaction() -> None:
    assert redact_argv(["--api-key='my secret'"]) == ["--api-key=[REDACTED]"]
    assert redact_argv(['--api-key="my secret"']) == ["--api-key=[REDACTED]"]
    assert redact_argv(["--api-key 'my secret'"]) == ["--api-key [REDACTED]"]
    assert redact_argv(["--env 'API_KEY=my secret'"]) == ["--env 'API_KEY=[REDACTED]'"]
    assert redact_argv(["vllm serve --env 'API_KEY=my secret'"]) == [
        "vllm serve --env 'API_KEY=[REDACTED]'"
    ]
    assert redact_argv(["--env=A=1,API_KEY=secret123"]) == [
        "--env=A=1,API_KEY=[REDACTED]"
    ]
    assert redact_argv(["--env='A=1,API_KEY=my secret'"]) == [
        "--env='A=1,API_KEY=[REDACTED]'"
    ]
    assert redact_argv(["--env", "API_KEY=my secret"]) == [
        "--env",
        "API_KEY=[REDACTED]",
    ]
    assert redact_argv(["-e", "API_KEY=mysecret"]) == ["-e", "API_KEY=[REDACTED]"]
    assert redact_argv(["--env", "A=1,API_KEY=secret123"]) == [
        "--env",
        "A=1,API_KEY=[REDACTED]",
    ]
    assert redact_argv(["--env", "VLLM_MAX_TOKEN=1024", "--port", "8000"]) == [
        "--env",
        "VLLM_MAX_TOKEN=1024",
        "--port",
        "8000",
    ]

    record = {
        "id": 1,
        "state_message": (
            "Error with api_key=sk-inst-secret and --api-key=sk-inst-2 "
            "and --env 'API_KEY=my secret'"
        ),
        "cache_config": {
            "reason": "Cache init failed api_key=sk-cache-secret --hf-token=hf_cache_1",
            "args": [
                "--api-key='my cache secret'",
                "--env=A=1,API_KEY=cache-comma-secret",
                "--env 'VLLM_MAX_TOKEN=1024'",
            ],
        },
        "distributed_servers": {
            "subordinate_workers": [
                {
                    "worker_id": 2,
                    "state_message": "Sub failed with api_key=sk-sub-1 --api-key='sub sec'",
                    "arguments": [
                        "--env 'API_KEY=sub-env-secret'",
                        "--api-key='sub-arg-secret'",
                    ],
                }
            ]
        },
    }
    redacted = redact_instance_record(record)
    serialized = json.dumps(redacted)
    for secret in (
        "sk-inst-secret",
        "sk-inst-2",
        "my secret",
        "sk-cache-secret",
        "hf_cache_1",
        "my cache secret",
        "cache-comma-secret",
        "sk-sub-1",
        "sub sec",
        "sub-env-secret",
        "sub-arg-secret",
    ):
        assert secret not in serialized, serialized
    assert "VLLM_MAX_TOKEN=1024" in serialized
    assert redacted["state_message"] == (
        "Error with api_key=[REDACTED] and --api-key=[REDACTED] "
        "and --env 'API_KEY=[REDACTED]'"
    )
    assert (
        redacted["cache_config"]["reason"]
        == "Cache init failed api_key=[REDACTED] --hf-token=[REDACTED]"
    )
    assert (
        redacted["distributed_servers"]["subordinate_workers"][0]["state_message"]
        == "Sub failed with api_key=[REDACTED] --api-key=[REDACTED]"
    )


# ---------------------------------------------------------------------------
# Iteration 2 Gap 2: Space-separated & comma-joined env flags across Tier 2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        "vllm serve --env 'API_KEY=my secret'",
        'vllm serve --env "API_KEY=my secret"',
        "vllm serve --env API_KEY=mysecret",
        "vllm serve -e API_KEY=mysecret",
        "vllm serve --api-key 'my secret'",
        "vllm serve --env='A=1,API_KEY=my secret'",
        "vllm serve --env=A=1,API_KEY=secret123",
        "vllm serve -e 'A=1,API_KEY=my secret'",
        ["vllm", "serve", "--env", "API_KEY=my secret"],
        ["vllm", "serve", "-e", "API_KEY=mysecret"],
        ["vllm", "serve", "--env", "A=1,API_KEY=my secret"],
        ["vllm", "serve", "--env=A=1,API_KEY=secret123"],
        ["vllm", "serve", "--api-key", "my secret"],
    ],
)
def test_iter2_gap2_spaced_and_comma_env_credentials_detected_and_rejected(
    tmp_path: Path, cmd: str | list[str]
) -> None:
    assert has_credential_arguments(cmd) is True
    assert redact_sensitive_fields({"run_command": cmd}) == {}
    param_val = cmd if isinstance(cmd, list) else [cmd]
    assert redact_sensitive_fields({"backend_parameters": param_val}) == {}

    if isinstance(cmd, str):
        pub_yaml = tmp_path / "pub_spaced_secret.yaml"
        pub_yaml.write_text(
            json.dumps({"name": "demo", "run_command": cmd}),
            encoding="utf-8",
        )
        pub_yaml.chmod(0o644)
        with pytest.raises(ValidationError) as exc_info:
            load_structured_file_or_stdin(
                str(pub_yaml),
                require_private=False,
                require_private_if_secrets=True,
            )
        assert exc_info.value.details["reason"] == "verification_record_not_private"

        pub_yaml.chmod(0o600)
        loaded = load_structured_file_or_stdin(
            str(pub_yaml),
            require_private=False,
            require_private_if_secrets=True,
        )
        assert loaded["name"] == "demo"


@pytest.mark.parametrize(
    "safe_cmd",
    [
        "vllm serve --env 'VLLM_MAX_TOKEN=1024' --dtype bfloat16",
        "vllm serve --env VLLM_MAX_TOKEN=1024",
        "vllm serve -e VLLM_MAX_TOKEN=1024",
        "vllm serve --env='A=1,VLLM_MAX_TOKEN=1024'",
        "See --note 'check max=1' for tuning",
        "See --note 'Bearer of good news' for tuning",
        ["vllm", "serve", "--env", "VLLM_MAX_TOKEN=1024"],
        ["vllm", "serve", "-e", "VLLM_MAX_TOKEN=1024"],
        ["vllm", "serve", "--env", "A=1,VLLM_MAX_TOKEN=1024"],
        ["vllm", "serve", "--note", "check max=1"],
    ],
)
def test_iter2_gap2_benign_spaced_flags_and_vllm_max_token_preserved(
    tmp_path: Path, safe_cmd: str | list[str]
) -> None:
    assert has_credential_arguments(safe_cmd) is False
    assert redact_sensitive_fields({"run_command": safe_cmd}) == {
        "run_command": safe_cmd
    }
    if isinstance(safe_cmd, str):
        pub_safe = tmp_path / "pub_safe_spaced.yaml"
        pub_safe.write_text(
            json.dumps({"name": "demo", "run_command": safe_cmd}),
            encoding="utf-8",
        )
        pub_safe.chmod(0o644)
        loaded = load_structured_file_or_stdin(
            str(pub_safe),
            require_private=False,
            require_private_if_secrets=True,
        )
        assert loaded["run_command"] == safe_cmd


# ---------------------------------------------------------------------------
# Iteration 2 Gap 3: scrub_log_text escapes/JSON + 65536-byte fragment splitting
# ---------------------------------------------------------------------------


def test_iter2_gap3_scrub_log_text_escaped_quotes_and_json_fields() -> None:
    escaped_dq = scrub_log_text('--env "API_KEY=my \\"escaped\\" secret"')
    assert escaped_dq == '--env "API_KEY=[REDACTED]"'
    escaped_sq = scrub_log_text("--env 'API_KEY=my \\'escaped\\' secret'")
    assert escaped_sq == "--env 'API_KEY=[REDACTED]'"
    comma_quoted = scrub_log_text("--env='A=1,API_KEY=my secret'")
    assert comma_quoted == "--env='A=1,API_KEY=[REDACTED]'"

    json_line = scrub_log_text(
        '{"token": "sk-json-secret-1", "password": "pw1", "secret": "sec1", '
        '"api_key": "ak1", "max_tokens": "1024"}'
    )
    parsed_json = json.loads(json_line)
    assert parsed_json == {
        "token": "[REDACTED]",
        "password": "[REDACTED]",
        "secret": "[REDACTED]",
        "api_key": "[REDACTED]",
        "max_tokens": "1024",
    }

    auth_json = scrub_log_text(
        '{"Authorization": "Bearer sk-auth-1", "HF_TOKEN": "hf_json_1"}'
    )
    assert json.loads(auth_json) == {
        "Authorization": "[REDACTED]",
        "HF_TOKEN": "[REDACTED]",
    }

    msg_json = scrub_log_text(
        '{"message": "Authorization: Bearer sk-auth-1", "HF_TOKEN": "hf_json_1"}'
    )
    assert json.loads(msg_json) == {
        "message": "[REDACTED_CREDENTIAL]",
        "HF_TOKEN": "[REDACTED]",
    }

    single_quote_dict = scrub_log_text(
        "{'token': 'sk-sq-1', 'HF_TOKEN': 'hf-sq-1', 'model': 'qwen'}"
    )
    assert "sk-sq-1" not in single_quote_dict
    assert "hf-sq-1" not in single_quote_dict
    assert "'model': 'qwen'" in single_quote_dict

    escaped_json_str = scrub_log_text(
        'payload="{\\"token\\": \\"sk-esc-1\\", \\"password\\": \\"pw-esc-1\\"}"'
    )
    assert "sk-esc-1" not in escaped_json_str
    assert "pw-esc-1" not in escaped_json_str


def test_iter2_gap3_follow_model_logs_65536_boundary_does_not_split_secrets() -> None:
    def make_handler(chunks: list[bytes]):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/v2/models/42":
                return httpx.Response(
                    200,
                    json={"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1},
                )
            if path == "/v2/model-instances":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 7,
                                "model_id": 42,
                                "name": "demo-inst",
                                "state": "running",
                            }
                        ],
                        "pagination": {"totalPage": 1, "total": 1},
                    },
                )
            if path == "/v2/model-instances/7":
                return httpx.Response(
                    200,
                    json={
                        "id": 7,
                        "model_id": 42,
                        "name": "demo-inst",
                        "state": "running",
                    },
                )
            if path.endswith("/log-options"):
                return httpx.Response(404, json={"detail": "not found"})
            if path.endswith("/logs"):
                return httpx.Response(200, stream=_Chunks(chunks))
            return httpx.Response(404)

        return handler

    burst = (
        ("A" * (65536 - 24) + "Authorization: Bearer sk-65k-split-secret\n").encode()
        + ("A" * (65536 - 5) + "HF_TOKEN=hf_65k_secret\n").encode()
        + ("B" * 65000 + " info Authorization: Bearer sk-65k-ws-secret\n").encode()
    )
    client, _ = _mock_sdk_client(make_handler([burst[:65536], burst[65536:]]))
    out_buf = StringIO()
    try:
        follow_model_logs(
            client,
            selector=ModelSelector(model_id=42),
            events=EventStream(out_buf, jsonl=True),
            instance_id=None,
            worker_id=None,
            container_name=None,
            tail=50,
        )
    finally:
        client.close()

    serialized = out_buf.getvalue()
    for secret in ("65k-split-secret", "hf_65k_secret", "sk-65k-ws-secret"):
        assert secret not in serialized
    events = [json.loads(line) for line in serialized.splitlines()]
    logs = [e["data"]["text"] for e in events if e["type"] == "log"]
    assert all(len(part) <= 65536 for part in logs)


# ---------------------------------------------------------------------------
# Iteration 2 Gap 4: redact_url_credentials [REDACTED]<suffix> with prefix text
# ---------------------------------------------------------------------------


def test_iter2_gap4_redact_url_credentials_handles_redacted_suffix_with_prefix() -> (
    None
):
    assert (
        redact_url_credentials("error: Bearer [REDACTED]foo")
        == "error: [REDACTED_CREDENTIAL]"
    )
    assert (
        redact_url_credentials("error: Authorization: Bearer [REDACTED]foo")
        == "error: [REDACTED_CREDENTIAL]"
    )
    assert (
        redact_url_credentials("error: Bearer [REDACTED] (401)")
        == "error: Bearer [REDACTED] (401)"
    )
    assert (
        redact_url_credentials('{"message": "Bearer [REDACTED]"}')
        == '{"message": "Bearer [REDACTED]"}'
    )


# ---------------------------------------------------------------------------
# Iteration 3 Gap A: safe_fragment_split quotes, unspaced/quoted prefixes, 61440 straddling
# ---------------------------------------------------------------------------


def test_iter3_gap_a_safe_fragment_split_quotes_and_straddling_61440() -> None:
    # Exact unspaced synthetic boundary cases must never split inside flags/quotes/tokens.
    unspaced_1 = "A" * (65536 - 20) + '--env "API_KEY=my secret"\n'
    assert safe_fragment_split(unspaced_1) == 61440
    unspaced_2 = "A" * (65536 - 20) + "--env 'API_KEY=my secret'\n"
    assert safe_fragment_split(unspaced_2) == 61440
    unspaced_3 = "A" * (65536 - 18) + '--api-key "my secret"\n'
    assert safe_fragment_split(unspaced_3) == 61440
    unspaced_4 = "A" * (65536 - 15) + '{"token": "my secret"}\n'
    assert safe_fragment_split(unspaced_4) == 61440
    unspaced_bearer = "A" * 65520 + "Bearer secret_token_123\n"
    assert safe_fragment_split(unspaced_bearer) == 61440

    cases = [
        ("A" * (65536 - 21) + ' --env "API_KEY=my secret"\n', ("my", "secret")),
        ("A" * (65536 - 21) + " --env 'API_KEY=my secret'\n", ("my", "secret")),
        ("A" * (65536 - 19) + ' --api-key "my secret"\n', ("my", "secret")),
        ("A" * (65536 - 16) + ' {"token": "my secret"}\n', ("my", "secret")),
        (
            "A" * 61430 + "HF_TOKEN=hf_65k_secret" + "B" * 4100 + "\n",
            ("hf_65k_secret",),
        ),
        ("A" * 61430 + "--api-key=sk-65k-split" + "B" * 4100 + "\n", ("sk-65k-split",)),
        ("A" * 61430 + "--api-key sk-65k-split" + "B" * 4100 + "\n", ("sk-65k-split",)),
        (
            "A" * 61420 + "Bearer sk-65k-cross-61440-secret-" + "B" * 5000 + "\n",
            ("sk-65k-cross-61440-secret",),
        ),
        (
            "A" * 65520 + " Bearer secret_token_123\n",
            ("secret_token_123",),
        ),
        (
            "A" * 65500 + " info Authorization:Bearer sk-unspaced-auth-123\n",
            ("sk-unspaced-auth-123",),
        ),
        (
            "A" * 65500 + ' {"Authorization": "Bearer sk-json-bearer-123"}\n',
            ("sk-json-bearer-123",),
        ),
    ]

    def make_handler(chunks: list[bytes]):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/v2/models/42":
                return httpx.Response(
                    200,
                    json={"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1},
                )
            if path == "/v2/model-instances":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 7,
                                "model_id": 42,
                                "name": "demo-inst",
                                "state": "running",
                            }
                        ],
                        "pagination": {"totalPage": 1, "total": 1},
                    },
                )
            if path == "/v2/model-instances/7":
                return httpx.Response(
                    200,
                    json={
                        "id": 7,
                        "model_id": 42,
                        "name": "demo-inst",
                        "state": "running",
                    },
                )
            if path.endswith("/log-options"):
                return httpx.Response(404, json={"detail": "not found"})
            if path.endswith("/logs"):
                return httpx.Response(200, stream=_Chunks(chunks))
            return httpx.Response(404)

        return handler

    for line, secrets in cases:
        cut = safe_fragment_split(line)
        assert 1 <= cut <= 65536
        # Verify the split never severs a secret across fragments.
        scrubbed_both = scrub_log_text(line[:cut]) + scrub_log_text(line[cut:])
        for secret in secrets:
            assert secret not in scrubbed_both, (line[-60:], cut, scrubbed_both[-120:])

        raw = line.encode()
        client, _ = _mock_sdk_client(make_handler([raw[:65536], raw[65536:]]))
        out_buf = StringIO()
        try:
            follow_model_logs(
                client,
                selector=ModelSelector(model_id=42),
                events=EventStream(out_buf, jsonl=True),
                instance_id=None,
                worker_id=None,
                container_name=None,
                tail=50,
            )
        finally:
            client.close()
        serialized = out_buf.getvalue()
        for secret in secrets:
            assert secret not in serialized, serialized

    # Verify CRLF preservation at index 65535 still skips splitting between \r and \n.
    crlf_line = ("A" * 65500) + " info " + ("B" * 29) + "\r\n" + "tail\n"
    assert len("A" * 65500 + " info " + "B" * 29) == 65535
    crlf_cut = safe_fragment_split(crlf_line)
    assert crlf_cut <= 65535
    assert not (crlf_line[crlf_cut - 1] == "\r" and crlf_line[crlf_cut] == "\n")


# ---------------------------------------------------------------------------
# Iteration 3 Gap B: Escaped double quotes inside JSON log lines
# ---------------------------------------------------------------------------


def test_iter3_gap_b_scrub_log_text_escaped_quotes_preserve_valid_json() -> None:
    payloads = [
        ('{"note": "error api_key=\\"sk-json-esc\\"", "model": "qwen"}', "sk-json-esc"),
        (
            '{"note": "error --api-key=\\"sk-json-esc2\\"", "model": "qwen"}',
            "sk-json-esc2",
        ),
        (
            '{"note": "error --api-key \\"sk-json-esc3\\"", "model": "qwen"}',
            "sk-json-esc3",
        ),
        (
            '{"note": "error Bearer \\"sk-json-bearer\\"", "model": "qwen"}',
            "sk-json-bearer",
        ),
        (
            '{"note": "error Authorization: Bearer \\"sk-json-auth\\"", "model": "qwen"}',
            "sk-json-auth",
        ),
        (
            '{"note": "error --env \\"API_KEY=my esc secret\\"", "model": "qwen"}',
            "my esc secret",
        ),
    ]
    for raw_line, secret in payloads:
        scrubbed = scrub_log_text(raw_line)
        assert secret not in scrubbed, scrubbed
        parsed = json.loads(scrubbed)
        assert parsed["model"] == "qwen"
        assert "REDACTED" in parsed["note"]
        # Idempotent on second pass.
        assert scrub_log_text(scrubbed) == scrubbed

    # Benign escaped-quote value remains intact and valid JSON.
    benign = '{"note": "max_tokens=\\"1024\\"", "model": "qwen"}'
    assert scrub_log_text(benign) == benign
    assert json.loads(scrub_log_text(benign)) == {
        "note": 'max_tokens="1024"',
        "model": "qwen",
    }

    # Instance record state_message inherits clean JSON redaction.
    inst = redact_instance_record(
        {"id": 1, "state_message": '{"note": "error api_key=\\"sk-j2\\"", "ok": 1}'}
    )
    assert "sk-j2" not in inst["state_message"]
    assert json.loads(inst["state_message"])["ok"] == 1


# ---------------------------------------------------------------------------
# Iteration 3 Reviewer Note #2: mixed individually-quoted comma segments
# ---------------------------------------------------------------------------


def test_iter3_reviewer_note2_mixed_individually_quoted_comma_segments(
    tmp_path: Path,
) -> None:
    for cmd in (
        "vllm serve --env='A=1','API_KEY=my secret'",
        "vllm serve --env 'A=1','API_KEY=my secret'",
        'vllm serve --env="A=1","API_KEY=my secret"',
    ):
        assert has_credential_arguments(cmd) is True
        assert redact_sensitive_fields({"run_command": cmd}) == {}
        pub = tmp_path / "mixed_quoted.yaml"
        pub.write_text(
            json.dumps({"name": "demo", "run_command": cmd}),
            encoding="utf-8",
        )
        pub.chmod(0o644)
        with pytest.raises(ValidationError) as exc_info:
            load_structured_file_or_stdin(
                str(pub),
                require_private=False,
                require_private_if_secrets=True,
            )
        assert exc_info.value.details["reason"] == "verification_record_not_private"

    assert redact_argv(["--env='A=1','API_KEY=my secret'"]) == [
        "--env='A=1','API_KEY=[REDACTED]'"
    ]
    assert redact_argv(["--env 'A=1','API_KEY=my secret'"]) == [
        "--env 'A=1','API_KEY=[REDACTED]'"
    ]
    assert redact_argv(["--env='A=1','API_KEY=my secret',"]) == [
        "--env='A=1','API_KEY=[REDACTED]',"
    ]
    assert redact_argv(["--env='A=1','VLLM_MAX_TOKEN=1024'"]) == [
        "--env='A=1','VLLM_MAX_TOKEN=1024'"
    ]
    assert has_credential_arguments("vllm serve --env='A=1','VLLM_MAX_TOKEN=1024'") is (
        False
    )


# ---------------------------------------------------------------------------
# Iteration 4 Gap 1 + Reviewer Finding 1: JSON \" preservation, leading \"/\"/' flags,
# \'...\' quoted KV, doubly-escaped \\\"...\\\", and linear-time _URL_TEXT scan
# ---------------------------------------------------------------------------


def test_iter4_gap1_json_escaped_quotes_and_doubly_escaped_values_stay_valid() -> None:
    json_cases = [
        (
            '{"note": "error \\"Bearer sk-json-inner-1\\"", "model": "qwen"}',
            ("sk-json-inner-1",),
            "[REDACTED_CREDENTIAL]",
        ),
        (
            '{"note": "error \\"Authorization: Bearer sk-json-inner-2\\"", "model": "qwen"}',
            ("sk-json-inner-2",),
            "[REDACTED_CREDENTIAL]",
        ),
        (
            '{"note": "error Bearer sk-json-eof\\"", "model": "qwen"}',
            ("sk-json-eof",),
            "[REDACTED_CREDENTIAL]",
        ),
        (
            '{"note": "error --env=\\"A=1,API_KEY=my secret\\"", "model": "qwen"}',
            ("my secret",),
            "API_KEY=[REDACTED]",
        ),
        (
            '{"note": "error --env \\"A=1,API_KEY=sk 123\\"", "model": "qwen"}',
            ("sk 123",),
            "API_KEY=[REDACTED]",
        ),
        (
            '{"note": "error --env=\\"A=1,API_KEY=sk 123\\"", "model": "qwen"}',
            ("sk 123",),
            "API_KEY=[REDACTED]",
        ),
        (
            '{"note": "failed \\"https://user:secretpw@example.com/v1\\"", "model": "qwen"}',
            ("user", "secretpw"),
            "https://example.com",
        ),
        (
            '{"note": "error api_key=sk-123\\"", "model": "qwen"}',
            ("sk-123",),
            "api_key=[REDACTED]",
        ),
        (
            '{"note": "error --api-key=sk-123\\"", "model": "qwen"}',
            ("sk-123",),
            "--api-key=[REDACTED]",
        ),
        (
            '{"note": "error --api-key sk-123\\"", "model": "qwen"}',
            ("sk-123",),
            "--api-key [REDACTED]",
        ),
        (
            '{"note": "error Bearer sk-123\\"", "model": "qwen"}',
            ("sk-123",),
            "[REDACTED_CREDENTIAL]",
        ),
        (
            '{"note": "error Authorization: Bearer sk-123\\"", "model": "qwen"}',
            ("sk-123",),
            "[REDACTED_CREDENTIAL]",
        ),
        (
            '{"note": "error \\"--api-key=sk-json-inner-3\\"", "model": "qwen"}',
            ("sk-json-inner-3",),
            "--api-key=[REDACTED]",
        ),
        (
            '{"note": "error \\"--api-key sk-json-inner-4\\"", "model": "qwen"}',
            ("sk-json-inner-4",),
            "--api-key [REDACTED]",
        ),
        (
            '{"note": "error api_key=\\"my \\\\\\"inner\\\\\\" secret\\"", "model": "qwen"}',
            ("my", "inner", "secret"),
            "[REDACTED]",
        ),
        (
            '{"note": "error --api-key=\\"my \\\\\\"inner\\\\\\" secret\\"", "model": "qwen"}',
            ("my", "inner", "secret"),
            "[REDACTED]",
        ),
        (
            '{"note": "error --api-key \\"my \\\\\\"inner\\\\\\" secret\\"", "model": "qwen"}',
            ("my", "inner", "secret"),
            "[REDACTED]",
        ),
        (
            '{"note": "error --env \\"API_KEY=my \\\\\\"inner\\\\\\" secret\\"", "model": "qwen"}',
            ("my", "inner", "secret"),
            "API_KEY=[REDACTED]",
        ),
        (
            '{"note": "error Bearer \\"my \\\\\\"inner\\\\\\" secret\\"", "model": "qwen"}',
            ("my", "inner", "secret"),
            "[REDACTED_CREDENTIAL]",
        ),
    ]
    for raw_line, secrets, expected_marker in json_cases:
        scrubbed = scrub_log_text(raw_line)
        for secret in secrets:
            assert secret not in scrubbed, scrubbed
        parsed = json.loads(scrubbed)
        assert parsed["model"] == "qwen"
        assert expected_marker in parsed["note"], parsed
        assert scrub_log_text(scrubbed) == scrubbed

    for raw_state in (
        '{"note": "error \\"Bearer sk-inst-1\\"", "ok": 1}',
        '{"note": "error --env \\"A=1,API_KEY=sk 123\\"", "ok": 1}',
    ):
        inst = redact_instance_record({"id": 1, "state_message": raw_state})
        parsed_state = json.loads(inst["state_message"])
        assert parsed_state["ok"] == 1
        assert "sk-inst-1" not in inst["state_message"]
        assert "sk 123" not in inst["state_message"]

    assert scrub_log_text("--env \\'API_KEY=my secret\\'") == (
        "--env \\'API_KEY=[REDACTED]\\'"
    )
    assert scrub_log_text('Bearer \\"my \\\\\\"inner\\\\\\" secret\\"') == (
        "[REDACTED_CREDENTIAL]"
    )
    assert scrub_log_text('--env \\"API_KEY=my \\\\\\"inner\\\\\\" secret\\"') == (
        '--env \\"API_KEY=[REDACTED]\\"'
    )
    assert (
        redact_url_credentials(
            '{"note": "failed \\"https://user:secretpw@example.com/v1\\"", "model": "qwen"}'
        )
        == '{"note": "failed \\"https://example.com\\"", "model": "qwen"}'
    )


def test_iter4_gap1_scrub_log_text_linear_scan_no_redos() -> None:
    long_alpha = "A" * 61440
    start = time.perf_counter()
    assert scrub_log_text(long_alpha) == long_alpha
    elapsed = time.perf_counter() - start
    assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
        f"Quadratic ReDoS regression: {elapsed:.4f}s"
    )


# ---------------------------------------------------------------------------
# Iteration 4 Gap 2: JSON "key": "secret" / \"key\": \"secret\" straddling 61440
# ---------------------------------------------------------------------------


def test_iter4_gap2_json_kv_straddling_61440_moves_cut_before_key() -> None:
    cases = [
        (
            ("A " * 30707) + 'A{"token": "my secret_tail"}' + "B" * 4100 + "\n",
            ("my", "secret_tail"),
        ),
        (
            "A" * 61415 + '{\\"token\\": \\"my secret_tail\\"}' + "B" * 4100 + "\n",
            ("my", "secret_tail"),
        ),
        (
            "A" * 61410
            + '{\\"token\\": \\"my \\\\\\"inner\\\\\\" secret_tail\\"}'
            + "B" * 4100
            + "\n",
            ("my", "inner", "secret_tail"),
        ),
    ]

    def make_handler(chunks: list[bytes]):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/v2/models/42":
                return httpx.Response(
                    200,
                    json={"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1},
                )
            if path == "/v2/model-instances":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 7,
                                "model_id": 42,
                                "name": "demo-inst",
                                "state": "running",
                            }
                        ],
                        "pagination": {"totalPage": 1, "total": 1},
                    },
                )
            if path == "/v2/model-instances/7":
                return httpx.Response(
                    200,
                    json={
                        "id": 7,
                        "model_id": 42,
                        "name": "demo-inst",
                        "state": "running",
                    },
                )
            if path.endswith("/log-options"):
                return httpx.Response(404, json={"detail": "not found"})
            if path.endswith("/logs"):
                return httpx.Response(200, stream=_Chunks(chunks))
            return httpx.Response(404)

        return handler

    for line, secrets in cases:
        cut = safe_fragment_split(line)
        assert cut < 61440
        scrubbed_both = scrub_log_text(line[:cut]) + scrub_log_text(line[cut:])
        for secret in secrets:
            assert secret not in scrubbed_both, (cut, line[cut - 20 : cut + 30])

        raw = line.encode()
        client, _ = _mock_sdk_client(make_handler([raw[:65536], raw[65536:]]))
        out_buf = StringIO()
        try:
            follow_model_logs(
                client,
                selector=ModelSelector(model_id=42),
                events=EventStream(out_buf, jsonl=True),
                instance_id=None,
                worker_id=None,
                container_name=None,
                tail=50,
            )
        finally:
            client.close()
        serialized = out_buf.getvalue()
        for secret in secrets:
            assert secret not in serialized, serialized


# ---------------------------------------------------------------------------
# Iteration 4 Observation 3: has_credential_arguments comma+space alignment
# ---------------------------------------------------------------------------


def test_iter4_observation3_has_credential_arguments_comma_space_alignment(
    tmp_path: Path,
) -> None:
    for cmd in (
        "vllm serve --env='A=1', 'API_KEY=my secret'",
        "vllm serve --env 'A=1', 'API_KEY=my secret'",
        'vllm serve --env="A=1", "API_KEY=my secret"',
        ["vllm", "serve", "--env='A=1',", "'API_KEY=my secret'"],
        ["vllm", "serve", "--env", "'A=1',", "'API_KEY=my secret'"],
    ):
        assert has_credential_arguments(cmd) is True
        assert redact_sensitive_fields({"run_command": cmd}) == {}
        if isinstance(cmd, str):
            pub = tmp_path / "comma_space_secret.yaml"
            pub.write_text(
                json.dumps({"name": "demo", "run_command": cmd}),
                encoding="utf-8",
            )
            pub.chmod(0o644)
            with pytest.raises(ValidationError) as exc_info:
                load_structured_file_or_stdin(
                    str(pub),
                    require_private=False,
                    require_private_if_secrets=True,
                )
            assert exc_info.value.details["reason"] == "verification_record_not_private"

    assert redact_argv(["--env='A=1', 'API_KEY=my secret'"]) == [
        "--env='A=1', 'API_KEY=[REDACTED]'"
    ]
    assert has_credential_arguments(
        "vllm serve --env='A=1', 'VLLM_MAX_TOKEN=1024'"
    ) is (False)
    assert has_credential_arguments("vllm serve --env='A=1', --model qwen") is False


# ---------------------------------------------------------------------------
# Iteration 5 Gap 1: symmetric \", \', \\\", \\ quote-state tracking
# ---------------------------------------------------------------------------


def test_iter5_symmetric_escaped_quote_state_reproducers(tmp_path: Path) -> None:
    repro_cmds = [
        'vllm serve --env="NOTE=\\"a,b\\",API_KEY=my secret"',
        'vllm serve --env=\\"A=1\\",\\"API_KEY=my secret\\"',
        'vllm serve --env=\\"A=1\\", \\"API_KEY=my secret\\"',
        'vllm serve --env=\\"NOTE=\\\\\\"a,b\\\\\\",API_KEY=my secret\\"',
        "vllm serve --env=\"NOTE=\\'it's,fine\\',API_KEY=my secret\"",
        "vllm serve --env=\\'A=1\\',\\'API_KEY=my secret\\'",
        "vllm serve --env=\\'A=1\\', \\'API_KEY=my secret\\'",
        'vllm serve --env="NOTE=\\"a\\\\b\\",API_KEY=my secret"',
        'vllm serve --env="NOTE=a\\\\,API_KEY=my secret"',
        'vllm serve --env="NOTE=a\\\\",API_KEY=my secret',
    ]
    for idx, cmd in enumerate(repro_cmds):
        assert has_credential_arguments(cmd) is True, cmd
        assert redact_sensitive_fields({"run_command": cmd}) == {}, cmd
        pub = tmp_path / f"escaped_quote_secret_{idx}.yaml"
        pub.write_text(
            json.dumps({"name": "demo", "run_command": cmd}),
            encoding="utf-8",
        )
        pub.chmod(0o644)
        with pytest.raises(ValidationError) as exc_info:
            load_structured_file_or_stdin(
                str(pub),
                require_private=False,
                require_private_if_secrets=True,
            )
        assert exc_info.value.details["reason"] == "verification_record_not_private"

    # Reproducers 4 & 5 + nested JSON quoted API_KEY + spaced cmd JSON log.
    for raw_note, expected_fragment in (
        ('error --env "NOTE=\\"a,b\\",API_KEY=my secret"', "API_KEY=[REDACTED]"),
        ('error --env="NOTE=\\"a,b\\",API_KEY=my secret"', "API_KEY=[REDACTED]"),
        ('vllm serve --env="A=1,\\"API_KEY=my secret\\""', '\\"API_KEY=[REDACTED]\\"'),
        (
            'vllm serve --env "NOTE=a b" "API_KEY=my secret" ok',
            '"API_KEY=[REDACTED]"',
        ),
    ):
        payload = json.dumps({"note": raw_note, "model": "qwen"})
        scrubbed = scrub_log_text(payload)
        assert "my secret" not in scrubbed
        assert "secret" not in scrubbed
        parsed = json.loads(scrubbed)
        assert parsed["model"] == "qwen"
        assert expected_fragment in parsed["note"], parsed
        assert scrub_log_text(scrubbed) == scrubbed

    # Reproducer 6: redact_argv preserves NOTE="a,b" and scrubs full API_KEY value.
    assert redact_argv(['--env="NOTE=\\"a,b\\",API_KEY=my secret"']) == [
        '--env="NOTE=\\"a,b\\",API_KEY=[REDACTED]"'
    ]
    assert redact_argv(['--env=\\"A=1\\", \\"API_KEY=my secret\\"']) == [
        '--env=\\"A=1\\", \\"API_KEY=[REDACTED]\\"'
    ]
    assert redact_argv(['vllm serve --env "NOTE=a b" "API_KEY=my secret" ok']) == [
        'vllm serve --env "NOTE=a b" "API_KEY=[REDACTED]" ok'
    ]


def test_iter5_symmetric_escaped_quote_benign_controls_and_bounds() -> None:
    benign_cmds = [
        'vllm serve --env="NOTE=\\"a,b\\",VLLM_MAX_TOKEN=1024"',
        'vllm serve --env=\\"A=1\\",\\"VLLM_MAX_TOKEN=1024\\"',
        'vllm serve --env=\\"A=1\\", \\"VLLM_MAX_TOKEN=1024\\"',
        "vllm serve --env=\"NOTE=\\'it's,fine\\',VLLM_MAX_TOKEN=1024\"",
        'vllm serve --env=\\"A=1\\", --model qwen',
        'vllm serve --env="PATH=C:\\\\Users\\\\alice,VLLM_MAX_TOKEN=1024"',
        'vllm serve --env=\\"VLLM_MAX_TOKEN=1024',
    ]
    for cmd in benign_cmds:
        assert has_credential_arguments(cmd) is False, cmd
        assert redact_sensitive_fields({"run_command": cmd}) == {"run_command": cmd}
        assert redact_argv([cmd]) == [cmd]

    # Linear-time bound for large inputs with escaped quotes and backslashes.
    adversarial = '--env="NOTE=\\"' + ("\\\\" * 15000) + 'a,b\\",VLLM_MAX_TOKEN=1024"'
    start = time.perf_counter()
    assert has_credential_arguments(adversarial) is False
    assert scrub_log_text(adversarial) == adversarial
    elapsed = time.perf_counter() - start
    assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
        f"Non-linear quote scan regression: {elapsed:.4f}s"
    )


# ---------------------------------------------------------------------------
# Iteration 6: Reviewer Finding 1 + Observation 1 + Challenger Gaps 1-5
# ---------------------------------------------------------------------------


def test_iter6_nested_comma_in_quoted_segment_and_0644_rejection(
    tmp_path: Path,
) -> None:
    secret_cases = [
        (
            'vllm serve --env="A=1,API_KEY=my secret",B=2',
            '"A=1,API_KEY=my secret",B=2',
            '"A=1,API_KEY=[REDACTED]",B=2',
        ),
        (
            'vllm serve --env=\\"A=1,API_KEY=my secret\\",B=2',
            '\\"A=1,API_KEY=my secret\\",B=2',
            '\\"A=1,API_KEY=[REDACTED]\\",B=2',
        ),
        (
            "vllm serve --env='A=1,API_KEY=my secret',B=2",
            "'A=1,API_KEY=my secret',B=2",
            "'A=1,API_KEY=[REDACTED]',B=2",
        ),
        (
            'vllm serve --env="A=1,\\"API_KEY=my secret\\"",B=2',
            '"A=1,\\"API_KEY=my secret\\"",B=2',
            '"A=1,\\"API_KEY=[REDACTED]\\"",B=2',
        ),
    ]
    for idx, (cmd, rhs, expected_rhs) in enumerate(secret_cases):
        assert has_credential_arguments(cmd) is True, cmd
        assert redact_sensitive_fields({"run_command": cmd}) == {}, cmd
        assert redact_kv_or_comma_list(rhs) == (expected_rhs, True), rhs
        pub = tmp_path / f"nested_comma_secret_{idx}.yaml"
        pub.write_text(
            json.dumps({"name": "demo", "run_command": cmd}),
            encoding="utf-8",
        )
        pub.chmod(0o644)
        with pytest.raises(ValidationError) as exc_info:
            load_structured_file_or_stdin(
                str(pub),
                require_private=False,
                require_private_if_secrets=True,
            )
        assert exc_info.value.details["reason"] == "verification_record_not_private"

    benign_cmd = 'vllm serve --env="A=1,VLLM_MAX_TOKEN=1024",B=2'
    assert has_credential_arguments(benign_cmd) is False
    assert redact_sensitive_fields({"run_command": benign_cmd}) == {
        "run_command": benign_cmd
    }
    assert redact_kv_or_comma_list('"A=1,VLLM_MAX_TOKEN=1024",B=2') == (
        '"A=1,VLLM_MAX_TOKEN=1024",B=2',
        False,
    )


def test_iter6_gap1_json_wrapped_comma_quoted_segments_do_not_overrun(
    tmp_path: Path,
) -> None:
    for idx, raw_cmd in enumerate(
        (
            'vllm serve --env="A=1","API_KEY=my secret"',
            'vllm serve --env=A=1,"API_KEY=my secret"',
            'vllm serve --env "A=1","API_KEY=my secret"',
            'vllm serve --env=\\"A=1\\",\\"API_KEY=my secret\\"',
        )
    ):
        wrapped = json.dumps({"cmd": raw_cmd, "model": "qwen"})
        rhs_vals = flag_assignment_rhs_values(wrapped)
        assert all('"model": "qwen"' not in v for v in rhs_vals), rhs_vals
        assert has_credential_arguments(wrapped) is True, wrapped
        assert redact_sensitive_fields({"run_command": wrapped}) == {}, wrapped
        assert object_contains_secrets({"run_command": wrapped}) is True, wrapped
        pub = tmp_path / f"json_wrapped_{idx}.yaml"
        pub.write_text(
            json.dumps({"name": "demo", "run_command": wrapped}),
            encoding="utf-8",
        )
        pub.chmod(0o644)
        with pytest.raises(ValidationError) as exc_info:
            load_structured_file_or_stdin(
                str(pub),
                require_private=False,
                require_private_if_secrets=True,
            )
        assert exc_info.value.details["reason"] == "verification_record_not_private"

    benign = json.dumps(
        {"cmd": 'vllm serve --env="A=1","VLLM_MAX_TOKEN=1024"', "model": "qwen"}
    )
    assert has_credential_arguments(benign) is False
    assert redact_sensitive_fields({"run_command": benign}) == {"run_command": benign}


def test_iter6_gap3_and_obs1_log_non_kv_quoted_flags_and_3bs_quotes() -> None:
    for raw_line, expected_sub in (
        ('cmd --opt="--flag=1,API_KEY=my secret"', "API_KEY=[REDACTED]"),
        ('cmd --env="hello world,API_KEY=my secret"', "API_KEY=[REDACTED]"),
        ('cmd --env "hello world,API_KEY=my secret"', "API_KEY=[REDACTED]"),
        ("cmd --opt='--flag=1,API_KEY=my secret'", "API_KEY=[REDACTED]"),
    ):
        scrubbed = scrub_log_text(raw_line)
        assert "secret" not in scrubbed, scrubbed
        assert expected_sub in scrubbed, scrubbed
        assert scrub_log_text(scrubbed) == scrubbed

        wrapped = json.dumps({"note": raw_line, "model": "qwen"})
        wrapped_scrubbed = scrub_log_text(wrapped)
        assert "secret" not in wrapped_scrubbed, wrapped_scrubbed
        parsed = json.loads(wrapped_scrubbed)
        assert parsed["model"] == "qwen"
        assert expected_sub in parsed["note"], parsed
        assert scrub_log_text(wrapped_scrubbed) == wrapped_scrubbed

    # Reviewer Observation 1: 2-level JSON escaped \"...\" (3 backslashes \\\")
    obs1 = json.dumps(
        {"note": 'error --env=\\"A=1\\",\\"API_KEY=my secret\\"', "model": "qwen"}
    )
    obs1_scrubbed = scrub_log_text(obs1)
    assert "secret" not in obs1_scrubbed, obs1_scrubbed
    parsed_obs1 = json.loads(obs1_scrubbed)
    assert parsed_obs1["model"] == "qwen"
    assert "API_KEY=[REDACTED]" in parsed_obs1["note"], parsed_obs1
    assert scrub_log_text(obs1_scrubbed) == obs1_scrubbed

    benign = 'cmd --opt="--flag=1,VLLM_MAX_TOKEN=1024" --env="hello world"'
    assert scrub_log_text(benign) == benign


def test_iter6_gap4_log_follow_double_backslash_and_opening_quote_split() -> None:
    mask = compute_tail_quote_mask('foo\\\\ "API_KEY=my secret_tail" bar', 0, 34)
    assert mask[26] == 1  # space inside "API_KEY=my secret_tail" is quoted
    assert mask[30] == 0  # space before bar is unquoted
    assert has_unquoted_whitespace('foo\\\\"bar baz"') is False
    assert has_unquoted_whitespace('foo\\\\"bar" baz') is True

    cases = [
        (
            ("A" * 61420) + 'foo\\\\ "API_KEY=my secret_tail"' + ("B" * 4100) + "\n",
            ("my", "secret_tail"),
        ),
        (
            ("A" * 61420) + 'foo\\\\"API_KEY=my secret_tail"' + ("B" * 4100) + "\n",
            ("my", "secret_tail"),
        ),
        (
            ("A" * 61420) + 'foo\\\\ "Bearer my secret_tail"' + ("B" * 4100) + "\n",
            ("my", "secret_tail"),
        ),
        (
            ("A" * 61415) + ' --env="A=1,API_KEY=my secret_tail"' + ("B" * 4100) + "\n",
            ("my", "secret_tail"),
        ),
    ]

    def make_handler(chunks: list[bytes]):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/v2/models/42":
                return httpx.Response(
                    200,
                    json={"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1},
                )
            if path == "/v2/model-instances":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 7,
                                "model_id": 42,
                                "name": "demo-inst",
                                "state": "running",
                            }
                        ],
                        "pagination": {"totalPage": 1, "total": 1},
                    },
                )
            if path == "/v2/model-instances/7":
                return httpx.Response(
                    200,
                    json={
                        "id": 7,
                        "model_id": 42,
                        "name": "demo-inst",
                        "state": "running",
                    },
                )
            if path.endswith("/log-options"):
                return httpx.Response(404, json={"detail": "not found"})
            if path.endswith("/logs"):
                return httpx.Response(200, stream=_Chunks(chunks))
            return httpx.Response(404)

        return handler

    for line, secrets in cases:
        cut = safe_fragment_split(line)
        assert cut < 61440, (cut, line[cut - 10 : cut + 30])
        scrubbed_both = scrub_log_text(line[:cut]) + scrub_log_text(line[cut:])
        for secret in secrets:
            assert secret not in scrubbed_both, (cut, scrubbed_both[-120:])

        raw = line.encode()
        client, _ = _mock_sdk_client(make_handler([raw[:65536], raw[65536:]]))
        out_buf = StringIO()
        try:
            follow_model_logs(
                client,
                selector=ModelSelector(model_id=42),
                events=EventStream(out_buf, jsonl=True),
                instance_id=None,
                worker_id=None,
                container_name=None,
                tail=50,
            )
        finally:
            client.close()
        serialized = out_buf.getvalue()
        for secret in secrets:
            assert secret not in serialized, serialized


def test_iter6_60kib_linear_time_bounds_for_escaped_and_quoted_bearer() -> None:
    inputs = [
        '--env=\\\\\\"NOTE=\\\\\\"'
        + ("\\\\\\\\" * 7500)
        + 'a,b\\\\\\",VLLM_MAX_TOKEN=1024\\\\\\"',
        '\\"' * 30720,
        '\\\\\\"' * 15360,
        '"Bearer ' + ('\\"a' * 20000),
        '\\"Bearer ' + ('\\\\\\"Bearer ' * 3000),
    ]
    for payload in inputs:
        start = time.perf_counter()
        scrub_log_text(payload)
        has_credential_arguments(payload)
        elapsed = time.perf_counter() - start
        assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
            f"Non-linear 60 KiB regression: {elapsed:.4f}s"
        )


# ---------------------------------------------------------------------------
# Iteration 7: Reviewer Findings 1-2 + Observation 1 + Challenger Gaps 1-3
# ---------------------------------------------------------------------------


def test_iter7_reviewer_finding1_non_sensitive_kv_and_comma_quoted_segments() -> None:
    assert (
        scrub_log_text('log_msg="hello world,API_KEY=my secret"')
        == 'log_msg="hello world,API_KEY=[REDACTED]"'
    )

    secret_cmds = (
        'cmd --env="A=1","hello,API_KEY=my secret"',
        'cmd --env "A=1","hello,API_KEY=my secret"',
        'cmd --env=A=1,"hello,API_KEY=my secret"',
        'cmd --env="A=1","--flag=1,API_KEY=my secret"',
        'cmd --env="A=1","--api-key=my secret"',
    )
    for cmd in secret_cmds:
        scrubbed = scrub_log_text(cmd)
        assert "secret" not in scrubbed, (cmd, scrubbed)
        assert "[REDACTED]" in scrubbed, (cmd, scrubbed)
        assert scrub_log_text(scrubbed) == scrubbed

        # 1-level JSON-wrapped
        wrapped_1 = json.dumps({"note": cmd, "model": "qwen"})
        scrubbed_1 = scrub_log_text(wrapped_1)
        assert "secret" not in scrubbed_1, (cmd, scrubbed_1)
        parsed_1 = json.loads(scrubbed_1)
        assert parsed_1["model"] == "qwen"
        assert "[REDACTED]" in parsed_1["note"]
        assert scrub_log_text(scrubbed_1) == scrubbed_1

        # 2-level JSON-wrapped (\\\"...\\\")
        wrapped_2 = json.dumps({"note": json.dumps(cmd)[1:-1], "model": "qwen"})
        scrubbed_2 = scrub_log_text(wrapped_2)
        assert "secret" not in scrubbed_2, (cmd, scrubbed_2)
        parsed_2 = json.loads(scrubbed_2)
        assert parsed_2["model"] == "qwen"
        assert "[REDACTED]" in parsed_2["note"]
        assert scrub_log_text(scrubbed_2) == scrubbed_2

    benign_lines = (
        'log_msg="hello world,VLLM_MAX_TOKEN=1024"',
        'cmd --env="A=1","hello,VLLM_MAX_TOKEN=1024"',
        'cmd --env="A=1","--flag=1,VLLM_MAX_TOKEN=1024"',
        'it\'s "hello,VLLM_MAX_TOKEN=1024"',
        '{"note": "a, b", "model": "qwen"}',
    )
    for benign in benign_lines:
        assert scrub_log_text(benign) == benign


def test_iter7_challenger_gap1_quoted_auth_headers_and_kv_authorization() -> None:
    assert (
        redact_url_credentials(
            'curl -H "Authorization: Bearer my secret" https://example.com'
        )
        == 'curl -H "[REDACTED_CREDENTIAL]" https://example.com'
    )
    assert (
        redact_url_credentials(
            'curl -H "Authorization: Bearer my secret" https://u:p@example.com/v1',
            preserve_locations=True,
        )
        == 'curl -H "[REDACTED_CREDENTIAL]" [REDACTED_URL]'
    )
    assert (
        redact_url_credentials(
            "Authorization: Bearer [REDACTED]", preserve_locations=True
        )
        == "Authorization: Bearer [REDACTED]"
    )
    assert (
        scrub_log_text('curl -H "Authorization: Bearer my secret" https://example.com')
        == 'curl -H "[REDACTED_CREDENTIAL]" https://example.com'
    )
    assert (
        scrub_log_text('cmd --env="A=1,Authorization=Bearer my secret"')
        == 'cmd --env="A=1,Authorization=[REDACTED]"'
    )
    assert (
        scrub_log_text('log_msg="hello world,Authorization=Bearer my secret"')
        == 'log_msg="hello world,Authorization=[REDACTED]"'
    )
    assert scrub_log_text("cmd Authorization=Bearer mysecret") == (
        "cmd [REDACTED_CREDENTIAL]"
    )

    def make_handler(chunks: list[bytes]):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/v2/models/42":
                return httpx.Response(
                    200,
                    json={"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1},
                )
            if path == "/v2/model-instances":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 7,
                                "model_id": 42,
                                "name": "demo-inst",
                                "state": "running",
                            }
                        ],
                        "pagination": {"totalPage": 1, "total": 1},
                    },
                )
            if path == "/v2/model-instances/7":
                return httpx.Response(
                    200,
                    json={
                        "id": 7,
                        "model_id": 42,
                        "name": "demo-inst",
                        "state": "running",
                    },
                )
            if path.endswith("/log-options"):
                return httpx.Response(404, json={"detail": "not found"})
            if path.endswith("/logs"):
                return httpx.Response(200, stream=_Chunks(chunks))
            return httpx.Response(404)

        return handler

    for prefix_len in (61415, 61400):
        line = (
            ("A" * prefix_len)
            + 'curl -H "Authorization: Bearer my secret_tail"'
            + ("B" * 4100)
            + "\n"
        )
        cut = safe_fragment_split(line)
        assert cut < 61440
        assert "secret_tail" not in (
            scrub_log_text(line[:cut]) + scrub_log_text(line[cut:])
        )
        raw = line.encode()
        client, _ = _mock_sdk_client(make_handler([raw[:65536], raw[65536:]]))
        out_buf = StringIO()
        try:
            follow_model_logs(
                client,
                selector=ModelSelector(model_id=42),
                events=EventStream(out_buf, jsonl=True),
                instance_id=None,
                worker_id=None,
                container_name=None,
                tail=50,
            )
        finally:
            client.close()
        assert "secret_tail" not in out_buf.getvalue()


def test_iter7_reviewer_obs1_long_quoted_span_inside_scan_window_not_split() -> None:
    line = (
        ("A" * 61000)
        + '"prefix '
        + ("C" * 420)
        + ' API_KEY=my secret_tail"'
        + ("B" * 4100)
        + "\n"
    )
    cut = safe_fragment_split(line)
    assert cut == 61000
    scrubbed_both = scrub_log_text(line[:cut]) + scrub_log_text(line[cut:])
    assert "secret_tail" not in scrubbed_both

    # Small cap where quote starts at index 0 must still make forward progress (cut >= 1).
    small_line = '"' + ("C" * 120) + ' API_KEY=my secret_tail"' + ("B" * 200)
    assert safe_fragment_split(small_line, cap=256) >= 1


def test_iter7_60kib_linear_time_bounds_for_quoted_spans() -> None:
    inputs = [
        'log_msg="' + ("A=1," * 12000) + 'VLLM_MAX_TOKEN=1024"',
        'cmd --env="A=1",' + ('"hello,VLLM_MAX_TOKEN=1024",' * 2000) + '"end"',
        '"Authorization: Bearer ' + ('\\"a' * 18000),
        '{"note": "' + ("\\\\\\" * 10000) + 'API_KEY=1"}',
    ]
    for payload in inputs:
        start = time.perf_counter()
        scrub_log_text(payload)
        redact_url_credentials(payload)
        has_credential_arguments(payload)
        elapsed = time.perf_counter() - start
        assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
            f"Non-linear 60 KiB regression: {elapsed:.4f}s"
        )


# ---------------------------------------------------------------------------
# Iteration 8: Reviewer Findings 1-3 + Challenger Gaps 1-3 + Auditor Caveats 1-2
# ---------------------------------------------------------------------------


def test_iter8_reviewer_finding1_sensitive_flags_in_comma_and_prose_quotes() -> None:
    assert (
        scrub_log_text('cmd --env="A=1,--api-key=my secret"')
        == 'cmd --env="A=1,--api-key=[REDACTED]"'
    )
    assert (
        scrub_log_text('cmd --note="run --api-key=my secret"')
        == 'cmd --note="run --api-key=[REDACTED]"'
    )
    assert (
        scrub_log_text('cmd --note="run --api-key=my secret --max-tokens=1024"')
        == 'cmd --note="run --api-key=[REDACTED] --max-tokens=1024"'
    )
    assert (
        scrub_log_text('cmd --note="run --max-tokens=1024"')
        == 'cmd --note="run --max-tokens=1024"'
    )
    assert (
        scrub_log_text('cmd --env="A=1,--max-tokens=1024"')
        == 'cmd --env="A=1,--max-tokens=1024"'
    )

    wrapped = json.dumps({"cmd": 'cmd --env="A=1,--api-key=my secret"'})
    scrubbed_wrapped = scrub_log_text(wrapped)
    assert "secret" not in scrubbed_wrapped
    assert json.loads(scrubbed_wrapped)["cmd"] == 'cmd --env="A=1,--api-key=[REDACTED]"'
    assert scrub_log_text(scrubbed_wrapped) == scrubbed_wrapped

    wrapped_2 = json.dumps(
        {"cmd": json.dumps('cmd --note="run --api-key=my secret"')[1:-1]}
    )
    scrubbed_wrapped_2 = scrub_log_text(wrapped_2)
    assert "secret" not in scrubbed_wrapped_2
    assert scrub_log_text(scrubbed_wrapped_2) == scrubbed_wrapped_2


def test_iter8_reviewer_finding2_challenger_gap1_and_auditor_caveat2() -> None:
    assert (
        scrub_log_text('users\' note: cmd --env="A=1","hello,API_KEY=my secret"')
        == 'users\' note: cmd --env="A=1","hello,API_KEY=[REDACTED]"'
    )
    assert (
        scrub_log_text(
            'msg=\'unclosed prefix cmd --env="A=1","hello,API_KEY=my secret"'
        )
        == 'msg=\'unclosed prefix cmd --env="A=1","hello,API_KEY=[REDACTED]"'
    )
    unclosed_dq = scrub_log_text(
        'msg="unclosed prefix log_msg="hello world,API_KEY=my secret"'
    )
    assert "secret" not in unclosed_dq
    assert "API_KEY=[REDACTED]" in unclosed_dq

    quoted_cases = (
        (
            "\"prefix API_KEY=my secret, note='ok'\"",
            "\"prefix API_KEY=[REDACTED], note='ok'\"",
        ),
        (
            "log_msg=\"prefix API_KEY=secret1 note='ok'\"",
            "log_msg=\"prefix API_KEY=[REDACTED] note='ok'\"",
        ),
        (
            'log_msg="prefix API_KEY=\\"secret1\\" note=\\"ok\\""',
            'log_msg="prefix API_KEY=\\"[REDACTED]\\" note=\\"ok\\""',
        ),
        (
            "log_msg=\"prefix API_KEY=secret1,note='ok'\"",
            "log_msg=\"prefix API_KEY=[REDACTED],note='ok'\"",
        ),
    )
    for raw, expected in quoted_cases:
        assert scrub_log_text(raw) == expected
        assert scrub_log_text(expected) == expected

    wrapped_2 = json.dumps(
        {"note": json.dumps("log_msg=\"prefix API_KEY=secret1 note='ok'\"")[1:-1]}
    )
    scrubbed_2 = scrub_log_text(wrapped_2)
    assert "secret1" not in scrubbed_2
    assert scrub_log_text(scrubbed_2) == scrubbed_2

    # Auditor Caveat 2: literal backslash(es) immediately before API_KEY= inside JSON string
    bs_payload = '{"note": "\\\\\\\\\\\\API_KEY=secret_tail"}'
    bs_scrubbed = scrub_log_text(bs_payload)
    assert "secret_tail" not in bs_scrubbed
    assert "API_KEY=[REDACTED]" in bs_scrubbed
    assert scrub_log_text(bs_scrubbed) == bs_scrubbed


def test_iter8_reviewer_finding3_and_challenger_gap2_non_leading_quoted_auth() -> None:
    cases = (
        (
            'cmd --env="A=1,Authorization: Bearer my secret"',
            'cmd --env="A=1,[REDACTED_CREDENTIAL]"',
        ),
        (
            'log_msg="hello world,Authorization: Bearer my secret"',
            'log_msg="hello world,[REDACTED_CREDENTIAL]"',
        ),
        (
            'curl -H "X-Header: 1; Authorization: Bearer my secret" https://example.com',
            'curl -H "X-Header: 1; [REDACTED_CREDENTIAL]" https://example.com',
        ),
        (
            'msg="failed: Authorization: Bearer my secret1"',
            'msg="failed: [REDACTED_CREDENTIAL]"',
        ),
        (
            json.dumps({"err": "request failed: Authorization: Bearer my secret1"}),
            '{"err": "request failed: [REDACTED_CREDENTIAL]"}',
        ),
        (
            json.dumps({"err": "got Bearer my secret1"}),
            '{"err": "got [REDACTED_CREDENTIAL]"}',
        ),
        (
            json.dumps({"note": 'curl -H "failed: Authorization: Bearer my secret1"'}),
            '{"note": "curl -H \\"failed: [REDACTED_CREDENTIAL]\\""}',
        ),
    )
    for raw, expected in cases:
        assert scrub_log_text(raw) == expected
        assert redact_url_credentials(raw) == expected
        assert scrub_log_text(expected) == expected

    # Benign prose & already-redacted markers preserved
    for benign in (
        "Bearer of good news",
        "Token usage is 100",
        '{"msg": "Token usage is 100"}',
        '{"msg": "Bearer of good news"}',
        "Authorization: Bearer [REDACTED]",
    ):
        assert scrub_log_text(benign) == benign
        assert redact_url_credentials(benign) == benign

    # log_follow across 61440..65536 split boundary with non-leading quoted auth
    line = (
        ("A" * 61410)
        + '"failed: Authorization: Bearer my secret_tail"'
        + ("B" * 4100)
        + "\n"
    )
    cut = safe_fragment_split(line)
    assert cut <= 61410
    assert "secret_tail" not in (
        scrub_log_text(line[:cut]) + scrub_log_text(line[cut:])
    )

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/models/42":
            return httpx.Response(
                200, json={"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1}
            )
        if path == "/v2/model-instances":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 7,
                            "model_id": 42,
                            "name": "demo-inst",
                            "state": "running",
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if path == "/v2/model-instances/7":
            return httpx.Response(
                200,
                json={"id": 7, "model_id": 42, "name": "demo-inst", "state": "running"},
            )
        if path.endswith("/log-options"):
            return httpx.Response(404, json={"detail": "not found"})
        if path.endswith("/logs"):
            raw = line.encode()
            return httpx.Response(200, stream=_Chunks([raw[:65536], raw[65536:]]))
        return httpx.Response(404)

    client, _ = _mock_sdk_client(handler)
    out_buf = StringIO()
    try:
        follow_model_logs(
            client,
            selector=ModelSelector(model_id=42),
            events=EventStream(out_buf, jsonl=True),
            instance_id=None,
            worker_id=None,
            container_name=None,
            tail=50,
        )
    finally:
        client.close()
    assert "secret_tail" not in out_buf.getvalue()


def test_iter8_challenger_gap3_stopword_aware_delegation_across_modules() -> None:
    prov_secret = _public_provider(
        {"id": 1, "description": 'curl -H "Authorization: Bearer my secret_mp"'}
    )
    assert prov_secret["description"] == 'curl -H "[REDACTED_CREDENTIAL]"'

    prov_prose = _public_provider(
        {"id": 2, "description": "Token usage is 100 and Bearer of good news"}
    )
    assert prov_prose["description"] == "Token usage is 100 and Bearer of good news"

    assert (
        fleet_redact_text("See Bearer of good news and Token usage is 100")
        == "See Bearer of good news and Token usage is 100"
    )
    assert (
        fleet_redact_text('curl -H "Authorization: Bearer my secret_fleet"')
        == 'curl -H "[REDACTED_CREDENTIAL]"'
    )


def test_iter8_auditor_caveat1_and_60kib_linear_bounds() -> None:
    line = (
        ("A" * 61000)
        + '"prefix '
        + ("C" * 500)
        + ' API_KEY=my secret_tail"'
        + ("B" * 4100)
        + "\n"
    )
    cut = safe_fragment_split(line)
    assert cut == 61000
    assert "secret_tail" not in (
        scrub_log_text(line[:cut]) + scrub_log_text(line[cut:])
    )

    adversarial_60k = [
        'log_msg="prefix ' + ("'a' " * 15000) + 'API_KEY=1"',
        'x="' * 20000,
        "users' " * 10000 + 'cmd --env="A=1","hello,VLLM_MAX_TOKEN=1024"',
        '"Authorization: Bearer ' + ('\\"a' * 18000),
    ]
    for payload in adversarial_60k:
        start = time.perf_counter()
        scrub_log_text(payload)
        redact_url_credentials(payload)
        has_credential_arguments(payload)
        elapsed = time.perf_counter() - start
        assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
            f"Non-linear 60 KiB regression: {elapsed:.4f}s"
        )


# ---------------------------------------------------------------------------
# Iteration 9: Challenger Gaps 1-3 + Reviewer Minor Observation 1
# ---------------------------------------------------------------------------


def test_iter9_gap1_over_64kib_quote_parity_and_end_to_end_follow_streams() -> None:
    line_json = (
        json.dumps(
            {
                "big_field": "x" * 61400,
                "err": "Authorization: Bearer my secret_tail" + (" B" * 2100),
            }
        )
        + "\n"
    )
    line2 = (
        '{"big": "'
        + ("x" * 61400)
        + '", "err": "failed: Authorization: Bearer my secret_tail '
        + ("B" * 4100)
        + '"}\n'
    )
    line3 = (
        ("A" * 60000)
        + '"prefix '
        + ("C" * 1500)
        + ' API_KEY=my secret_tail"'
        + ("B" * 4100)
        + "\n"
    )

    for line in (line_json, line2, line3):
        cut = safe_fragment_split(line)
        assert 1 <= cut <= 65536
        combined = scrub_log_text(line[:cut]) + scrub_log_text(line[cut:])
        assert "secret_tail" not in combined

    assert safe_fragment_split(line3) == 60000

    # Apostrophe possessives before 64 KiB quoted span must not invert quote parity.
    line_ap = (
        "user1's "
        + ("A" * 60000)
        + '"prefix '
        + ("C" * 1500)
        + ' API_KEY=my secret_tail"'
        + ("B" * 4100)
        + "\n"
    )
    cut_ap = safe_fragment_split(line_ap)
    assert cut_ap == 60008
    assert "secret_tail" not in (
        scrub_log_text(line_ap[:cut_ap]) + scrub_log_text(line_ap[cut_ap:])
    )

    # Quote opened at index 0 spanning [window_start, cap): preserve quote context across forced cuts.
    open0_kv = '"' + ("C" * 61428) + " API_KEY=my secret_tail" + (" B" * 2100) + '"\n'
    cut_open0_kv = safe_fragment_split(open0_kv)
    assert cut_open0_kv == 61430
    open0_bearer = (
        '"' + ("C" * 61428) + " Bearer my secret_tail" + (" B" * 2100) + '"\n'
    )
    cut_open0_bearer = safe_fragment_split(open0_bearer)
    assert cut_open0_bearer == 61430
    open0_spaced_flag = (
        '"' + ("C" * 61420) + " --api-key my secret_tail" + (" B" * 2100) + '"\n'
    )
    open0_bracket_kv = (
        '"' + ("C" * 61420) + " [API_KEY=my secret_tail]" + (" B" * 2100) + '"\n'
    )
    adv_open0_long_val = (
        '"'
        + ("C" * 61100)
        + " API_KEY="
        + ("word " * 70)
        + "secret_tail"
        + (" B" * 2100)
        + '"\n'
    )
    for open0_line in (
        open0_kv,
        open0_bearer,
        open0_spaced_flag,
        open0_bracket_kv,
        adv_open0_long_val,
    ):
        cut_o0 = safe_fragment_split(open0_line)
        assert 1 <= cut_o0 <= 65536
        combined_o0 = "".join(
            scrub_log_fragments(
                [open0_line[:cut_o0], open0_line[cut_o0:]], scrub_line=scrub_log_text
            )
        )
        assert "secret_tail" not in combined_o0

    # End-to-end across follow_model_logs.
    for payload in (
        line_json,
        line2,
        line3,
        open0_kv,
        open0_bearer,
        open0_spaced_flag,
        open0_bracket_kv,
        adv_open0_long_val,
    ):
        raw = payload.encode()

        def model_handler(
            request: httpx.Request, stream_bytes: bytes = raw
        ) -> httpx.Response:
            path = request.url.path
            if path == "/v2/models/42":
                return httpx.Response(
                    200,
                    json={"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1},
                )
            if path == "/v2/model-instances":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 7,
                                "model_id": 42,
                                "name": "demo-inst",
                                "state": "running",
                            }
                        ],
                        "pagination": {"totalPage": 1, "total": 1},
                    },
                )
            if path == "/v2/model-instances/7":
                return httpx.Response(
                    200,
                    json={
                        "id": 7,
                        "model_id": 42,
                        "name": "demo-inst",
                        "state": "running",
                    },
                )
            if path.endswith("/log-options"):
                return httpx.Response(404, json={"detail": "not found"})
            if path.endswith("/logs"):
                return httpx.Response(
                    200, stream=_Chunks([stream_bytes[:65536], stream_bytes[65536:]])
                )
            return httpx.Response(404)

        m_client, _ = _mock_sdk_client(model_handler)
        m_out = StringIO()
        try:
            follow_model_logs(
                m_client,
                selector=ModelSelector(model_id=42),
                events=EventStream(m_out, jsonl=True),
                instance_id=None,
                worker_id=None,
                container_name=None,
                tail=50,
            )
        finally:
            m_client.close()
        assert "secret_tail" not in m_out.getvalue()


def test_iter9_gap2_spaced_flags_in_quotes_and_bracket_colon_kv_delimiters() -> None:
    # 2a: Spaced sensitive flags inside quotes / --note "..." / JSON / benchmark & instance records.
    spaced_cases = (
        (
            'cmd --note "vllm serve --api-key sk-12345"',
            'cmd --note "vllm serve --api-key [REDACTED]"',
        ),
        (
            'cmd --note="vllm serve --api-key my secret"',
            'cmd --note="vllm serve --api-key [REDACTED]"',
        ),
        (
            'cmd --note "vllm serve --port 8000 --api-key my secret --max-tokens 1024"',
            'cmd --note "vllm serve --port 8000 --api-key [REDACTED] --max-tokens 1024"',
        ),
        (
            json.dumps({"cmd": "vllm serve --api-key my secret"}),
            '{"cmd": "vllm serve --api-key [REDACTED]"}',
        ),
        (
            json.dumps({"cmd": 'cmd --note "vllm serve --api-key my secret"'}),
            '{"cmd": "cmd --note \\"vllm serve --api-key [REDACTED]\\""}',
        ),
        (
            'cmd --note "vllm serve --api-key \\"my secret\\""',
            'cmd --note "vllm serve --api-key \\"[REDACTED]\\""',
        ),
    )
    for raw, expected in spaced_cases:
        assert scrub_log_text(raw) == expected
        assert scrub_log_text(expected) == expected

    inst = redact_instance_record(
        {"id": 1, "state_message": 'cmd --note "vllm serve --api-key sk-12345"'}
    )
    assert inst["state_message"] == 'cmd --note "vllm serve --api-key [REDACTED]"'

    # Benign spaced flags inside quotes preserved.
    for benign in (
        'cmd --note "vllm serve --port 8000"',
        'cmd --note "run --max-tokens 1024"',
        'cmd --note "vllm serve --api-key --port 8000"',
    ):
        assert scrub_log_text(benign) == benign

    # 2b: [, {, : prefix delimiters before KEY=VAL inside quotes & unquoted strings.
    kv_delim_cases = (
        ('msg="info:API_KEY=my_secret"', 'msg="info:API_KEY=[REDACTED]"'),
        ('msg="[API_KEY=my_secret]"', 'msg="[API_KEY=[REDACTED]]"'),
        ('msg="{API_KEY=my_secret}"', 'msg="{API_KEY=[REDACTED]}"'),
        ('msg="[info:API_KEY=my_secret]"', 'msg="[info:API_KEY=[REDACTED]]"'),
        ("msg=[API_KEY=my_secret]", "msg=[API_KEY=[REDACTED]]"),
        ("msg={API_KEY=my_secret}", "msg={API_KEY=[REDACTED]}"),
        ("info:API_KEY=my_secret", "info:API_KEY=[REDACTED]"),
    )
    for raw, expected in kv_delim_cases:
        assert scrub_log_text(raw) == expected
        assert scrub_log_text(expected) == expected

    inst_env = redact_instance_record(
        {"id": 1, "cache_config": {"env": {"SAFE": "msg=[API_KEY=my_secret]"}}}
    )
    assert inst_env["cache_config"]["env"]["SAFE"] == "msg=[API_KEY=[REDACTED]]"

    # Benign URIs & non-sensitive colon/bracketed keys preserved.
    for benign in (
        'msg="info:port=8000"',
        'msg="https://example.com:8080/p?x=1"',
        'msg="[port=8000]"',
    ):
        expected_benign = (
            'msg="https://example.com:8080"' if "https://" in benign else benign
        )
        assert scrub_log_text(benign) == expected_benign


def test_iter9_gap3_digit_possessive_and_reviewer_obs1_quoted_stopword_prose() -> None:
    # Gap 3: digit-preceded possessive apostrophes.
    assert (
        scrub_log_text("user1's note: 'hello,API_KEY=my secret'")
        == "user1's note: 'hello,API_KEY=[REDACTED]'"
    )
    assert (
        scrub_log_text(
            "user1's note: curl -H 'failed: Authorization: Bearer my secret_sq_ap'"
        )
        == "user1's note: curl -H 'failed: [REDACTED_CREDENTIAL]'"
    )
    assert (
        scrub_log_text("worker2's cmd --note='run --api-key my secret'")
        == "worker2's cmd --note='run --api-key [REDACTED]'"
    )
    assert scrub_log_text("API_KEY='my secret'") == "API_KEY=[REDACTED]"

    # Reviewer Minor Observation 1: 2-word quoted prose ending in a stopword preserved.
    for prose in (
        '{"msg": "Token usage"}',
        '"Bearer of"',
        "See 'Token count'",
        'See \\"Token usage\\"',
    ):
        assert scrub_log_text(prose) == prose
        assert redact_url_credentials(prose) == prose

    # Real secrets near stopwords / explicit auth headers / quoted values still redact.
    assert (
        scrub_log_text('{"msg": "Token usage_123"}')
        == '{"msg": "[REDACTED_CREDENTIAL]"}'
    )
    assert (
        scrub_log_text('{"msg": "Authorization: Bearer usage"}')
        == '{"msg": "[REDACTED_CREDENTIAL]"}'
    )
    assert (
        scrub_log_text('{"msg": "Bearer \\"usage\\""}')
        == '{"msg": "[REDACTED_CREDENTIAL]"}'
    )


def test_iter9_60kib_linear_time_bounds() -> None:
    payloads = [
        'cmd --note "' + ("--port 8000 " * 5000) + '--api-key my secret"',
        'msg="' + ("info:port=8000," * 4000) + 'info:API_KEY=my_secret"',
        "user1's " * 10000 + "note: 'hello,API_KEY=my secret'",
    ]
    for payload in payloads:
        start = time.perf_counter()
        scrub_log_text(payload)
        redact_url_credentials(payload)
        has_credential_arguments(payload)
        elapsed = time.perf_counter() - start
        assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
            f"Non-linear 60 KiB regression: {elapsed:.4f}s"
        )

    line_json = (
        json.dumps(
            {
                "big_field": "x" * 61400,
                "err": "Authorization: Bearer my secret_tail" + (" B" * 2100),
            }
        )
        + "\n"
    )
    start = time.perf_counter()
    scan_quote_states(line_json, 0, 61440, 65536)
    cut = safe_fragment_split(line_json)
    scrub_log_text(line_json[:cut])
    scrub_log_text(line_json[cut:])
    elapsed = time.perf_counter() - start
    assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
        f"Non-linear 64 KiB log_follow regression: {elapsed:.4f}s"
    )


# ---------------------------------------------------------------------------
# Iteration 10: Reviewer Findings 1-4 + Challenger Gaps 1-5
# ---------------------------------------------------------------------------


def test_iter10_reviewer_finding2_multi_equals_in_value_split() -> None:
    adv_b64 = ("A" * 61425) + " API_KEY=p1=secret_tail" + ("B" * 4200) + "\n"
    cut = safe_fragment_split(adv_b64)
    assert cut == 61426
    combined = scrub_log_text(adv_b64[:cut]) + scrub_log_text(adv_b64[cut:])
    assert "secret_tail" not in combined

    adv_b64_pad = ("A" * 61425) + " API_KEY=abc==tail" + ("B" * 4200) + "\n"
    cut_pad = safe_fragment_split(adv_b64_pad)
    assert cut_pad == 61426
    assert "tail" not in (
        scrub_log_text(adv_b64_pad[:cut_pad]) + scrub_log_text(adv_b64_pad[cut_pad:])
    )

    # eq_fwd case where window_start lands inside p1 of API_KEY=p1=secret_tail
    adv_fwd = ("A" * 61430) + " API_KEY=p1=secret_tail" + ("B" * 4200) + "\n"
    cut_fwd = safe_fragment_split(adv_fwd)
    assert cut_fwd == 61431
    assert "secret_tail" not in (
        scrub_log_text(adv_fwd[:cut_fwd]) + scrub_log_text(adv_fwd[cut_fwd:])
    )


def test_iter10_challenger_gap3_short_flag_single_quotes_vs_apostrophes() -> None:
    assert (
        scrub_log_text("curl -H'Authorization: Bearer my secret' https://example.com")
        == "curl -H'[REDACTED_CREDENTIAL]' https://example.com"
    )
    assert (
        scrub_log_text("docker run -e'hello,API_KEY=my secret' img")
        == "docker run -e'hello,API_KEY=[REDACTED]' img"
    )
    assert (
        scrub_log_text("sh -c'export API_KEY=my secret'")
        == "sh -c'export API_KEY=[REDACTED]'"
    )
    assert (
        scrub_log_text("curl -s's=1,API_KEY=my secret'")
        == "curl -s's=1,API_KEY=[REDACTED]'"
    )

    # Contractions and possessives remain skipped as apostrophes.
    for case, expected in (
        (
            "user1's note: 'hello,API_KEY=my secret'",
            "user1's note: 'hello,API_KEY=[REDACTED]'",
        ),
        (
            "users's note: 'hello,API_KEY=my secret'",
            "users's note: 'hello,API_KEY=[REDACTED]'",
        ),
        (
            "don't leak 'API_KEY=my secret'",
            "don't leak 'API_KEY=[REDACTED]'",
        ),
        (
            "it's ok 'API_KEY=my secret'",
            "it's ok 'API_KEY=[REDACTED]'",
        ),
        (
            "users' keys: 'API_KEY=my secret'",
            "users' keys: 'API_KEY=[REDACTED]'",
        ),
        (
            "non-user's note: 'API_KEY=my secret'",
            "non-user's note: 'API_KEY=[REDACTED]'",
        ),
    ):
        assert scrub_log_text(case) == expected

    # >64 KiB streaming with -e'...' across all three follow_*_logs functions.
    flag_sq = (
        ("A" * 60000)
        + "docker run -e'prefix "
        + ("C" * 1500)
        + " API_KEY=my secret_tail"
        + (" B" * 2100)
        + "' done\n"
    )
    cut_sq = safe_fragment_split(flag_sq)
    assert cut_sq == 60013
    assert "secret_tail" not in "".join(
        scrub_log_fragments([flag_sq[:cut_sq], flag_sq[cut_sq:]])
    )
    raw = flag_sq.encode()

    def model_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/models/42":
            return httpx.Response(
                200, json={"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1}
            )
        if path == "/v2/model-instances":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 7,
                            "model_id": 42,
                            "name": "demo-inst",
                            "state": "running",
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if path == "/v2/model-instances/7":
            return httpx.Response(
                200,
                json={"id": 7, "model_id": 42, "name": "demo-inst", "state": "running"},
            )
        if path.endswith("/log-options"):
            return httpx.Response(404, json={"detail": "not found"})
        if path.endswith("/logs"):
            return httpx.Response(200, stream=_Chunks([raw[:65536], raw[65536:]]))
        return httpx.Response(404)

    m_client, _ = _mock_sdk_client(model_handler)
    m_out = StringIO()
    try:
        follow_model_logs(
            m_client,
            selector=ModelSelector(model_id=42),
            events=EventStream(m_out, jsonl=True),
            instance_id=None,
            worker_id=None,
            container_name=None,
            tail=50,
        )
    finally:
        m_client.close()
    assert "secret_tail" not in m_out.getvalue()


def test_iter10_reviewer_finding3_4_and_challenger_gap4_nested_eq_parens_and_escaped_prose() -> (
    None
):
    # Reviewer Finding 3: =-prefixed nested assignments inside quotes.
    for raw, expected in (
        ('msg="data=API_KEY=my_secret"', 'msg="data=API_KEY=[REDACTED]"'),
        ('msg="data=--api-key=my_secret"', 'msg="data=--api-key=[REDACTED]"'),
        ('msg="tag=foo,bar=API_KEY=my_secret"', 'msg="tag=foo,bar=API_KEY=[REDACTED]"'),
        ('msg="data=API_KEY=my secret"', 'msg="data=API_KEY=[REDACTED]"'),
        ('msg="data=--api-key my secret"', 'msg="data=--api-key [REDACTED]"'),
        ('msg="data=port=8000"', 'msg="data=port=8000"'),
    ):
        assert scrub_log_text(raw) == expected
        assert scrub_log_text(expected) == expected

    # Challenger Gap 4: ( / ) balanced depth inside quotes & unquoted parens.
    for raw, expected in (
        ('msg="(API_KEY=my_secret)"', 'msg="(API_KEY=[REDACTED])"'),
        ('msg="(API_KEY=my secret) done"', 'msg="(API_KEY=[REDACTED]) done"'),
        ('msg="func(API_KEY=my_secret) ok"', 'msg="func(API_KEY=[REDACTED]) ok"'),
        ('msg="(API_KEY=foo(bar)) ok"', 'msg="(API_KEY=[REDACTED]) ok"'),
        ("msg=(API_KEY=my_secret)", "msg=(API_KEY=[REDACTED])"),
        ("msg=(port=8000)", "msg=(port=8000)"),
    ):
        assert scrub_log_text(raw) == expected
        assert scrub_log_text(expected) == expected

    inst = redact_instance_record(
        {"id": 1, "state_message": 'msg="(API_KEY=my secret) ok"'}
    )
    assert inst["state_message"] == 'msg="(API_KEY=[REDACTED]) ok"'

    # Reviewer Finding 4: 2-level escaped closing quote on stopword prose.
    prose_2esc = 'See \\\\\\"Token usage\\\\\\"'
    assert scrub_log_text(prose_2esc) == prose_2esc
    assert redact_url_credentials(prose_2esc) == prose_2esc
    assert (
        scrub_log_text('See \\\\\\"Token usage_123\\\\\\"')
        == 'See \\\\\\"[REDACTED_CREDENTIAL]\\\\\\"'
    )


def test_iter10_challenger_gap5_cross_module_inline_scrubbing() -> None:
    worker_payload = {
        "id": 7,
        "name": "worker-7",
        "state_message": 'cmd --note "vllm serve --api-key sk-worker-123" prose="Token usage is 100"',
        "labels": {
            "note": 'msg="API_KEY=worker_label_secret"',
            "ok": "Token usage is 100",
        },
    }
    pub_w = _public_worker(worker_payload)
    assert "sk-worker-123" not in str(pub_w)
    assert "worker_label_secret" not in str(pub_w)
    assert (
        pub_w["state_message"]
        == 'cmd --note "vllm serve --api-key [REDACTED]" prose="Token usage is 100"'
    )
    assert pub_w["labels"]["note"] == 'msg="API_KEY=[REDACTED]"'
    assert pub_w["labels"]["ok"] == "Token usage is 100"

    w_client, _ = _mock_sdk_client(
        lambda req: (
            httpx.Response(200, json=worker_payload)
            if req.url.path == "/v2/workers/7"
            else httpx.Response(404)
        )
    )
    try:
        got_w = get_worker(w_client, 7)
    finally:
        w_client.close()
    assert "sk-worker-123" not in str(got_w)
    assert "worker_label_secret" not in str(got_w)

    fr = fleet_redact_record(
        {
            "id": 1,
            "state_message": 'msg="API_KEY=fleet_secret"',
            "note": "Bearer of good news",
        }
    )
    assert fr["state_message"] == 'msg="API_KEY=[REDACTED]"'
    assert fr["note"] == "Bearer of good news"
    assert (
        fleet_redact_text('cmd --note "vllm serve --api-key sk-fleet"')
        == 'cmd --note "vllm serve --api-key [REDACTED]"'
    )


def test_iter10_60kib_to_100kib_linear_time_bounds() -> None:
    payloads = [
        'msg="' + ("data=port=8000," * 4500) + 'data=API_KEY=my_secret"',
        'msg="' + ("func(port=8000) " * 4000) + '(API_KEY=my_secret) done"',
        "-H'info' " * 8000 + "curl -H'Authorization: Bearer my secret'",
        "user1's " * 10000 + "don't leak -e'API_KEY=my secret'",
    ]
    for payload in payloads:
        start = time.perf_counter()
        scrub_log_text(payload)
        redact_url_credentials(payload)
        has_credential_arguments(payload)
        elapsed = time.perf_counter() - start
        assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
            f"Non-linear 60-100 KiB regression: {elapsed:.4f}s"
        )

    adv_long = (
        '"'
        + ("C" * 61100)
        + " API_KEY="
        + ("word " * 70)
        + "secret_tail"
        + (" B" * 2100)
        + '"\n'
    )
    start = time.perf_counter()
    cut = safe_fragment_split(adv_long)
    combined = "".join(scrub_log_fragments([adv_long[:cut], adv_long[cut:]]))
    elapsed = time.perf_counter() - start
    assert "secret_tail" not in combined
    assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
        f"Non-linear 64 KiB stateful fragment scrub: {elapsed:.4f}s"
    )


# ---------------------------------------------------------------------------
# Iteration 11: Reviewer Findings 1-3 + Challenger Gaps 1-4
# ---------------------------------------------------------------------------


def test_iter11_reviewer_finding1_and_challenger_gaps3_4_fragment_scrubber() -> None:
    # Reviewer Finding 1: dangling Bearer / API_KEY= + 400 spaces spanning [min_cut, window_start].
    for prefix in (" Bearer", " API_KEY="):
        line = (
            '"'
            + ("C" * 61100)
            + prefix
            + (" " * 400)
            + "secret_tail"
            + (" B" * 2100)
            + '"\n'
        )
        cut = safe_fragment_split(line)
        assert "secret_tail" not in "".join(
            scrub_log_fragments([line[:cut], line[cut:]])
        )
        raw = line.encode()

        def model_handler(
            request: httpx.Request, payload: bytes = raw
        ) -> httpx.Response:
            path = request.url.path
            if path == "/v2/models/42":
                return httpx.Response(
                    200,
                    json={"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1},
                )
            if path == "/v2/model-instances":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 7,
                                "model_id": 42,
                                "name": "demo-inst",
                                "state": "running",
                            }
                        ],
                        "pagination": {"totalPage": 1, "total": 1},
                    },
                )
            if path == "/v2/model-instances/7":
                return httpx.Response(
                    200,
                    json={
                        "id": 7,
                        "model_id": 42,
                        "name": "demo-inst",
                        "state": "running",
                    },
                )
            if path.endswith("/log-options"):
                return httpx.Response(404, json={"detail": "not found"})
            if path.endswith("/logs"):
                return httpx.Response(
                    200, stream=_Chunks([payload[:65536], payload[65536:]])
                )
            return httpx.Response(404)

        m_client, _ = _mock_sdk_client(model_handler)
        m_out = StringIO()
        try:
            follow_model_logs(
                m_client,
                selector=ModelSelector(model_id=42),
                events=EventStream(m_out, jsonl=True),
                instance_id=None,
                worker_id=None,
                container_name=None,
                tail=50,
            )
        finally:
            m_client.close()
        assert "secret_tail" not in m_out.getvalue()

    # Benign prose ending with whitespace does not trigger continuation redaction.
    benign_prose = ['"' + ("C" * 61100) + " Bearer of good news   ", 'kept_tail"\n']
    assert "kept_tail" in "".join(scrub_log_fragments(benign_prose))

    # Challenger Gap 3: kv <-> auth transitions inside used_continuation (and dangling whitespace).
    kv_to_auth = [
        '"' + ("C" * 61100) + " API_KEY=" + ("word " * 66),
        'word" "Bearer ' + ("tok " * 16380),
        'secret_tail"\n',
    ]
    out_kv_to_auth = "".join(scrub_log_fragments(kv_to_auth))
    assert "secret_tail" not in out_kv_to_auth

    auth_to_kv = [
        '"' + ("C" * 61100) + " Bearer " + ("word " * 66),
        'word" "API_KEY=' + ("tok " * 16380),
        'secret_tail"\n',
    ]
    out_auth_to_kv = "".join(scrub_log_fragments(auth_to_kv))
    assert "secret_tail" not in out_auth_to_kv

    kv_to_dangling_auth = [
        '"' + ("C" * 61100) + " API_KEY=" + ("word " * 66),
        'word" "Bearer   ',
        'secret_tail"\n',
    ]
    assert "secret_tail" not in "".join(scrub_log_fragments(kv_to_dangling_auth))

    auth_to_dangling_kv = [
        '"' + ("C" * 61100) + " Bearer " + ("word " * 66),
        'word" "API_KEY=   ',
        'secret_tail"\n',
    ]
    assert "secret_tail" not in "".join(scrub_log_fragments(auth_to_dangling_kv))

    # Challenger Gap 4: preserve trailing --flag / non-secret text after split KV continuations.
    for q in ('"', "'", '\\"', "\\'", '\\\\\\"'):
        open0_long_term = (
            q
            + ("C" * 61100)
            + " API_KEY="
            + ("word " * 70)
            + "secret_tail --port 8000 ok"
            + (" B" * 2100)
            + q
            + "\n"
        )
        cut_lt = safe_fragment_split(open0_long_term)
        out_lt = "".join(
            scrub_log_fragments([open0_long_term[:cut_lt], open0_long_term[cut_lt:]])
        )
        assert "secret_tail" not in out_lt
        assert "--port 8000 ok" in out_lt


def test_iter11_reviewer_finding2_inline_auth_in_quote_parens() -> None:
    for raw, expected in (
        ('msg="(Bearer my secret) done"', 'msg="([REDACTED_CREDENTIAL]) done"'),
        (
            'msg="(Authorization: Bearer my secret) done"',
            'msg="([REDACTED_CREDENTIAL]) done"',
        ),
        ('msg="func(Bearer my_secret) ok"', 'msg="func([REDACTED_CREDENTIAL]) ok"'),
        ('msg="(Bearer foo(bar)) done"', 'msg="([REDACTED_CREDENTIAL]) done"'),
        ('msg="[Bearer my secret] done"', 'msg="[[REDACTED_CREDENTIAL]] done"'),
        ('msg="{Bearer my secret} done"', 'msg="{[REDACTED_CREDENTIAL]} done"'),
        (
            'msg="(Bearer of good news) done"',
            'msg="(Bearer of good news) done"',
        ),
    ):
        assert scrub_log_text(raw) == expected
        assert scrub_log_text(expected) == expected


def test_iter11_challenger_gap1_and_reviewer_finding3_worker_and_provider_parity() -> (
    None
):
    worker_raw = {
        "id": 7,
        "name": "w7",
        "state_message": 'cmd --note "vllm serve --api-key sk-state-secret"',
        "labels": {
            "acme.io/api_key": "sk-slash-secret",
            "note": 'msg="API_KEY=label_inline_secret"',
            "env": "prod",
        },
        "maintenance": {
            "enabled": False,
            "message": "https://user:pass@internal.example/path",
        },
    }

    w_dry_client, _ = _mock_sdk_client(
        lambda req: (
            httpx.Response(200, json=worker_raw)
            if req.url.path == "/v2/workers/7"
            else httpx.Response(404)
        )
    )
    try:
        dry_maint = update_worker(w_dry_client, 7, maintenance=True, dry_run=True)
    finally:
        w_dry_client.close()

    serialized = json.dumps(dry_maint)
    for secret in (
        "sk-state-secret",
        "sk-slash-secret",
        "label_inline_secret",
        "user:pass",
    ):
        assert secret not in serialized, (secret, serialized)
    assert dry_maint["diff"][0]["before"]["message"] == "[REDACTED_URL]"

    current_state = dict(worker_raw)

    def write_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v2/workers/7":
            return httpx.Response(404)
        if request.method == "GET":
            return httpx.Response(200, json=current_state)
        if request.method == "PUT":
            payload = json.loads(request.content)
            current_state.update(payload)
            return httpx.Response(200, json=current_state)
        return httpx.Response(405)

    w_write_client, _ = _mock_sdk_client(write_handler)
    try:
        written = update_worker(
            w_write_client,
            7,
            maintenance=True,
            maintenance_message="",
            yes=True,
        )
    finally:
        w_write_client.close()

    written_json = json.dumps(written)
    for secret in ("sk-state-secret", "sk-slash-secret", "label_inline_secret"):
        assert secret not in written_json, (secret, written_json)
    assert written["resource"]["labels"]["acme.io/api_key"] == "[REDACTED]"
    assert written["resource"]["labels"]["note"] == 'msg="API_KEY=[REDACTED]"'
    assert (
        written["resource"]["state_message"]
        == 'cmd --note "vllm serve --api-key [REDACTED]"'
    )

    diff_redacted = redact_diff_value(
        {
            "acme.io/api_key": "sk-slash",
            "note": 'msg="API_KEY=diff_sec"',
            "url": "https://u:p@h.example/v1",
        },
        redact_urls=True,
    )
    assert diff_redacted == {
        "acme.io/api_key": "[REDACTED]",
        "note": 'msg="API_KEY=[REDACTED]"',
        "url": "[REDACTED_URL]",
    }

    # Reviewer Finding 3: _public_provider scrubs inline secrets in description & config.
    prov = _public_provider(
        {
            "id": 1,
            "name": "p1",
            "description": 'msg="API_KEY=prov_desc_secret"',
            "proxy_url": "http://u:pw@proxy.internal:8080",
            "api_tokens": ["sk-raw-token"],
            "config": {
                "type": "openai",
                "openaiCustomUrl": "https://api.openai.com/v1",
                "note": 'msg="API_KEY=cfg_secret" cmd --note "vllm serve --api-key sk-cfg"',
            },
        }
    )
    prov_json = json.dumps(prov)
    for secret in ("prov_desc_secret", "cfg_secret", "sk-cfg", "u:pw", "sk-raw-token"):
        assert secret not in prov_json, (secret, prov_json)
    assert prov["config"]["openaiCustomUrl"] == "https://api.openai.com/v1"
    assert prov["proxy_url"] == "[REDACTED_URL]"
    assert prov["api_token_count"] == 1


def test_iter11_challenger_gap2_inventory_cluster_route_target_parity() -> None:
    # cluster_management._public_cluster & _redact_topology_response
    pub_cluster = _public_cluster(
        {
            "id": 1,
            "state_message": 'cmd --note "vllm serve --api-key sk-clus"',
            "description": 'msg="API_KEY=clus_desc_sec"',
        }
    )
    assert "sk-clus" not in json.dumps(pub_cluster)
    assert "clus_desc_sec" not in json.dumps(pub_cluster)

    topo = _redact_topology_response(
        {
            "workers": [
                {
                    "id": 1,
                    "state_message": 'msg="API_KEY=topo_sec"',
                    "labels": {
                        "note": 'msg="API_KEY=topo_lbl"',
                        "acme.io/api_key": "sk-topo-slash",
                    },
                    "location": {
                        "zone": {"key": "note", "value": 'msg="API_KEY=loc_sec"'}
                    },
                }
            ],
            "suggestions": [{"key": "note", "value": 'msg="API_KEY=sugg_sec"'}],
        }
    )
    topo_json = json.dumps(topo)
    for secret in ("topo_sec", "topo_lbl", "sk-topo-slash", "loc_sec", "sugg_sec"):
        assert secret not in topo_json, (secret, topo_json)

    # route_target_management.update_target (no_changes)
    target_row = {
        "id": 9,
        "route_id": 7,
        "model_id": 11,
        "provider_id": None,
        "overridden_model_name": None,
        "weight": 1,
        "fallback_status_codes": None,
        "api_key": "sk-target-field",
        "state_message": 'msg="API_KEY=target_inline_sec"',
    }
    rt_client, _ = _mock_sdk_client(
        lambda req: (
            httpx.Response(
                200,
                json={
                    "items": [target_row],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
            if req.url.path == "/v2/model-route-targets"
            else httpx.Response(404)
        )
    )
    try:
        no_chg = update_target(rt_client, 9, {"weight": 1}, yes=True)
    finally:
        rt_client.close()
    assert no_chg["phase"] == "no_changes"
    no_chg_json = json.dumps(no_chg)
    assert "sk-target-field" not in no_chg_json
    assert "target_inline_sec" not in no_chg_json
    assert "api_key" not in no_chg["resource"]
    assert no_chg["resource"]["state_message"] == 'msg="API_KEY=[REDACTED]"'


def test_iter11_60kib_to_100kib_linear_time_bounds() -> None:
    paren_auth_payload = (
        'msg="' + ("func(port=8000) " * 4500) + '(Bearer my_secret) done"'
    )
    start = time.perf_counter()
    assert scrub_log_text(paren_auth_payload).endswith('([REDACTED_CREDENTIAL]) done"')
    redact_url_credentials(paren_auth_payload)
    has_credential_arguments(paren_auth_payload)
    elapsed_auth = time.perf_counter() - start
    assert elapsed_auth < _LINEAR_TIME_BUDGET_SECONDS, (
        f"Non-linear 80 KiB paren auth: {elapsed_auth:.4f}s"
    )

    for prefix in (" Bearer", " API_KEY="):
        dangling = (
            '"'
            + ("C" * 61100)
            + prefix
            + (" " * 400)
            + "secret_tail --port 8000 ok"
            + (" B" * 2100)
            + '"\n'
        )
        start = time.perf_counter()
        cut = safe_fragment_split(dangling)
        out = "".join(scrub_log_fragments([dangling[:cut], dangling[cut:]]))
        elapsed = time.perf_counter() - start
        assert "secret_tail" not in out
        assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
            f"Non-linear dangling split: {elapsed:.4f}s"
        )

    start = time.perf_counter()
    out_trans = "".join(
        scrub_log_fragments(
            [
                '"' + ("C" * 61100) + " API_KEY=" + ("word " * 66),
                'word" "Bearer ' + ("tok " * 16380),
                'secret_tail"\n',
            ]
        )
    )
    elapsed_trans = time.perf_counter() - start
    assert "secret_tail" not in out_trans
    assert elapsed_trans < _LINEAR_TIME_BUDGET_SECONDS, (
        f"Non-linear kv->auth transition: {elapsed_trans:.4f}s"
    )


# ---------------------------------------------------------------------------
# Iteration 12: Reviewer Findings 1-3 + Challenger Gaps 1-4
# ---------------------------------------------------------------------------


def _run_follow_model_stream(raw: bytes) -> str:
    chunks = [raw[i : i + 65536] for i in range(0, len(raw), 65536)]

    def model_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/models/42":
            return httpx.Response(
                200,
                json={"id": 42, "name": "demo", "replicas": 1, "ready_replicas": 1},
            )
        if path == "/v2/model-instances":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 7,
                            "model_id": 42,
                            "name": "demo-inst",
                            "state": "running",
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if path == "/v2/model-instances/7":
            return httpx.Response(
                200,
                json={
                    "id": 7,
                    "model_id": 42,
                    "name": "demo-inst",
                    "state": "running",
                },
            )
        if path.endswith("/log-options"):
            return httpx.Response(404, json={"detail": "not found"})
        if path.endswith("/logs"):
            return httpx.Response(200, stream=_Chunks(chunks))
        return httpx.Response(404)

    m_client, _ = _mock_sdk_client(model_handler)
    m_out = StringIO()
    try:
        follow_model_logs(
            m_client,
            selector=ModelSelector(model_id=42),
            events=EventStream(m_out, jsonl=True),
            instance_id=None,
            worker_id=None,
            container_name=None,
            tail=50,
        )
    finally:
        m_client.close()

    return m_out.getvalue()


def test_iter12_challenger_gap1_hyphen_continuation_across_streams() -> None:
    line_hyphen_exact = (
        '"'
        + ("C" * 61100)
        + " API_KEY="
        + ("A" * 330)
        + "-secret_tail"
        + (" B" * 2100)
        + '"\n'
    )
    line_bearer_hyphen = (
        '"'
        + ("C" * 61100)
        + " Bearer "
        + ("A" * 331)
        + "-secret_tail"
        + (" B" * 2100)
        + '"\n'
    )
    for line in (line_hyphen_exact, line_bearer_hyphen):
        cut = safe_fragment_split(line)
        frag_out = "".join(scrub_log_fragments([line[:cut], line[cut:]]))
        assert "secret_tail" not in frag_out
        m_out = _run_follow_model_stream(line.encode())
        assert "secret_tail" not in m_out

    # Whitespace-preceded flag terminator still preserves trailing CLI flags.
    flag_after_space = [
        '"' + ("C" * 61100) + " API_KEY=" + ("A" * 330),
        " --port 8000 ok" + (" B" * 2100) + '"\n',
    ]
    out_flag = "".join(scrub_log_fragments(flag_after_space))
    assert "--port 8000 ok" in out_flag


def test_iter12_reviewer_finding1_whitespace_128kib_intermediate_fragments() -> None:
    for prefix in (" Bearer", " API_KEY=", " Bearer word", " API_KEY=word"):
        line = (
            '"'
            + ("C" * 61100)
            + prefix
            + (" " * 70000)
            + "secret_tail"
            + (" B" * 2100)
            + '"\n'
        )
        chunks = [line[i : i + 65536] for i in range(0, len(line), 65536)]
        frag_out = "".join(scrub_log_fragments(chunks))
        assert "secret_tail" not in frag_out
        m_out = _run_follow_model_stream(line.encode())
        assert "secret_tail" not in m_out

    # Benign prose spanning >128 KiB whitespace-only intermediate fragment is preserved.
    benign_128k = [
        '"' + ("C" * 61100) + " Bearer of good news ",
        " " * 65536,
        (" " * 4000) + 'kept_tail"\n',
    ]
    assert "kept_tail" in "".join(scrub_log_fragments(benign_128k))


def test_iter12_challenger_gap2_json_kv_and_digest_continuations() -> None:
    reproducers = {
        "line_json_sp": (
            "'"
            + ("C" * 61100)
            + ' "API_KEY": "'
            + (" " * 400)
            + 'secret_tail"'
            + (" B" * 2100)
            + "'\n"
        ),
        "line_json_val": (
            "'"
            + ("C" * 61100)
            + ' "API_KEY": "'
            + ("X" * 400)
            + 'secret_tail"'
            + (" B" * 2100)
            + "'\n"
        ),
        "line_esc_json": (
            '"'
            + ("C" * 61100)
            + ' \\"API_KEY\\": \\"'
            + ("X" * 400)
            + 'secret_tail\\"'
            + (" B" * 2100)
            + '"\n'
        ),
        "line_sq_json": (
            '"'
            + ("C" * 61100)
            + " 'API_KEY': '"
            + ("X" * 400)
            + "secret_tail'"
            + (" B" * 2100)
            + '"\n'
        ),
        "line_esc_sq_json": (
            "'"
            + ("C" * 61100)
            + " \\'API_KEY\\': \\'"
            + ("X" * 400)
            + "secret_tail\\'"
            + (" B" * 2100)
            + "'\n"
        ),
        "line_digest": (
            '"'
            + ("C" * 61100)
            + " Authorization: Digest "
            + (" " * 400)
            + "response=secret_tail"
            + (" B" * 2100)
            + '"\n'
        ),
        "line_digest_kv": (
            '"'
            + ("C" * 61100)
            + ' Authorization: Digest username="alice", '
            + (" " * 400)
            + 'response="secret_tail"'
            + (" B" * 2100)
            + '"\n'
        ),
    }
    for name, line in reproducers.items():
        assert "secret_tail" not in scrub_log_text(line), name
        cut = safe_fragment_split(line)
        frag_out = "".join(scrub_log_fragments([line[:cut], line[cut:]]))
        assert "secret_tail" not in frag_out, name
        assert "B B" in frag_out, name
        m_out = _run_follow_model_stream(line.encode())
        assert "secret_tail" not in m_out, name
        assert "B B" in m_out, name

    # >128 KiB intermediate whitespace-only and value-only fragments in JSON KV and Digest.
    for long_line in (
        "'"
        + ("C" * 61100)
        + ' "API_KEY": "'
        + (" " * 70000)
        + 'secret_tail"'
        + (" B" * 2100)
        + "'\n",
        '"'
        + ("C" * 61100)
        + " Authorization: Digest "
        + (" " * 70000)
        + "response=secret_tail"
        + (" B" * 2100)
        + '"\n',
        '"'
        + ("C" * 61100)
        + ' Authorization: Digest username="alice", '
        + (" " * 70000)
        + 'response="secret_tail"'
        + (" B" * 2100)
        + '"\n',
    ):
        chunks = [long_line[i : i + 65536] for i in range(0, len(long_line), 65536)]
        out = "".join(scrub_log_fragments(chunks))
        assert "secret_tail" not in out
        assert "B B" in out

    # Benign JSON key and non-auth Digest prose remain intact.
    benign_json = (
        "'"
        + ("C" * 61100)
        + ' "MODEL_NAME": "'
        + ("X" * 400)
        + 'kept_tail"'
        + (" B" * 2100)
        + "'\n"
    )
    cut_bj = safe_fragment_split(benign_json)
    assert "kept_tail" in "".join(
        scrub_log_fragments([benign_json[:cut_bj], benign_json[cut_bj:]])
    )
    benign_digest = (
        '"'
        + ("C" * 61100)
        + " The Digest of news "
        + (" " * 400)
        + "kept_tail"
        + (" B" * 2100)
        + '"\n'
    )
    cut_bd = safe_fragment_split(benign_digest)
    assert "kept_tail" in "".join(
        scrub_log_fragments([benign_digest[:cut_bd], benign_digest[cut_bd:]])
    )


def test_iter12_challenger_gap4_inline_auth_pipe_and_ampersand_delimiters() -> None:
    cases = (
        ('msg="Bearer my_secret | jq ."', 'msg="[REDACTED_CREDENTIAL] | jq ."'),
        ('msg="Bearer my_secret & echo hi"', 'msg="[REDACTED_CREDENTIAL] & echo hi"'),
        ('msg="Bearer my_secret&&echo hi"', 'msg="[REDACTED_CREDENTIAL]&&echo hi"'),
        ('msg="Bearer my_secret|jq ."', 'msg="[REDACTED_CREDENTIAL]|jq ."'),
        ('msg="Bearer my_secret&embedded"', 'msg="[REDACTED_CREDENTIAL]"'),
    )
    for raw, expected in cases:
        assert scrub_log_text(raw) == expected
        assert scrub_log_text(expected) == expected


def test_iter12_cross_module_redaction_parity() -> None:
    # 1. route_target_management: list, watch, get, update (dry_run & complete), set_fallback
    rt_row = {
        "id": 9,
        "route_id": 2,
        "model_id": 3,
        "provider_id": None,
        "overridden_model_name": None,
        "weight": 50,
        "fallback_status_codes": None,
        "state_message": 'cmd --note "vllm serve --api-key sk-rt-state" msg="API_KEY=rt_inline"',
        "route_name": "https://u:p@rt.example/x",
    }
    rt_state = dict(rt_row)

    def rt_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/model-route-targets" and request.method == "GET":
            return httpx.Response(
                200,
                json={"items": [rt_state], "pagination": {"totalPage": 1, "total": 1}},
            )
        if path == "/v2/model-route-targets/9" and request.method == "PUT":
            rt_state.update(json.loads(request.content))
            return httpx.Response(200, json=rt_state)
        if (
            path == "/v2/model-route-targets/9/set-fallback"
            and request.method == "POST"
        ):
            rt_state.update(json.loads(request.content))
            return httpx.Response(200, json=rt_state)
        return httpx.Response(404)

    rt_client, _ = _mock_sdk_client(rt_handler)
    try:
        listed = list_targets(rt_client)
        got = get_target(rt_client, 9)
        dry_rt = update_target(rt_client, 9, {"weight": 60}, yes=False, dry_run=True)
        written_rt = update_target(rt_client, 9, {"weight": 60}, yes=True)
        fb_rt = set_fallback(rt_client, 9, ["5xx"], yes=True)
    finally:
        rt_client.close()

    for payload in (listed, got, dry_rt, written_rt, fb_rt):
        serialized = json.dumps(payload)
        for sec in ("sk-rt-state", "rt_inline", "u:p"):
            assert sec not in serialized, (sec, serialized)

    # 2. worker_management.update_worker changes redact slash-suffixed labels
    worker_raw = {
        "id": 7,
        "name": "w7",
        "labels": {"acme.io/api_key": "sk-slash-chg", "note": 'msg="API_KEY=w_chg"'},
        "maintenance": {"enabled": False, "message": None},
    }
    captured_changes: list[dict[str, Any]] = []
    w_client, _ = _mock_sdk_client(
        lambda req: (
            httpx.Response(200, json=worker_raw)
            if req.url.path == "/v2/workers/7" and req.method == "GET"
            else httpx.Response(404)
        )
    )
    try:
        with patch(
            "gpustack_ctl.resources.worker_management.run_write",
            side_effect=lambda **kw: (
                captured_changes.append(kw["changes"])
                or {"operation": kw["operation"], "resource": dict(worker_raw)}
            ),
        ):
            update_worker(w_client, 7, maintenance=True, yes=True)
    finally:
        w_client.close()
    assert captured_changes[0]["labels"] == {
        "acme.io/api_key": "[REDACTED]",
        "note": 'msg="API_KEY=[REDACTED]"',
    }

    # 3. route_management: list, get, update (dry_run & complete)
    route_row = {
        "id": 4,
        "name": "r4",
        "description": 'msg="API_KEY=route_desc_sec" cmd --note "vllm serve --api-key sk-route-meta"',
        "meta": {"url": "https://u:p@route.internal/v1"},
        "categories": [],
        "generic_proxy": False,
    }
    route_state = dict(route_row)

    def route_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/model-routes" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [route_state],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if path == "/v2/model-routes/4" and request.method == "GET":
            return httpx.Response(200, json=route_state)
        if path == "/v2/model-routes/4" and request.method == "PUT":
            route_state.update(json.loads(request.content))
            return httpx.Response(200, json=route_state)
        if path == "/v2/model-route-targets" and request.method == "GET":
            return httpx.Response(
                200, json={"items": [], "pagination": {"totalPage": 1, "total": 0}}
            )
        return httpx.Response(404)

    r_client, _ = _mock_sdk_client(route_handler)
    try:
        r_list = list_routes(r_client)
        r_get = get_route(r_client, route_id=4)
        r_dry = update_route(r_client, route_id=4, generic_proxy=True, dry_run=True)
        r_upd = update_route(r_client, route_id=4, generic_proxy=True, yes=True)
    finally:
        r_client.close()
    for payload in (r_list, r_get, r_dry, r_upd):
        serialized = json.dumps(payload)
        for sec in ("route_desc_sec", "sk-route-meta", "u:p"):
            assert sec not in serialized, (sec, serialized)

    # 4. instance_management.get_instance_log_options
    inst_client, _ = _mock_sdk_client(
        lambda req: (
            httpx.Response(
                200,
                json={
                    "main_worker_id": 1,
                    "workers": [
                        {
                            "worker_id": 1,
                            "worker_name": "w1",
                            "note": 'msg="API_KEY=logopt_sec" https://u:p@h.internal/v1',
                        }
                    ],
                },
            )
            if req.url.path == "/v2/model-instances/5/log-options"
            else httpx.Response(404)
        )
    )
    try:
        log_opts = get_instance_log_options(inst_client, 5)
    finally:
        inst_client.close()
    assert "logopt_sec" not in json.dumps(log_opts)
    assert "u:p" not in json.dumps(log_opts)

    # 5. api_key_management
    ak_row = {
        "id": 12,
        "name": "k12",
        "description": 'msg="API_KEY=apikey_desc_sec" https://u:p@ak.internal/v1',
        "scope": ["inference"],
        "allowed_model_names": [],
    }
    assert "apikey_desc_sec" not in json.dumps(_scrub_api_key(ak_row))
    assert "u:p" not in json.dumps(_scrub_api_key(ak_row))
    ak_client, _ = _mock_sdk_client(
        lambda req: (
            httpx.Response(
                200,
                json={"items": [ak_row], "pagination": {"totalPage": 1, "total": 1}},
            )
            if req.url.path == "/v2/api-keys"
            else httpx.Response(404)
        )
    )
    try:
        ak_list = list_keys(ak_client)
        ak_get = get_key(ak_client, 12)
        ak_dry = update_key(
            ak_client, 12, {"scope": ["management"]}, yes=False, dry_run=True
        )
    finally:
        ak_client.close()
    for payload in (ak_list, ak_get, ak_dry):
        assert "apikey_desc_sec" not in json.dumps(payload)
        assert "u:p" not in json.dumps(payload)

    # 6. inventory_management
    gpu_row = {
        "id": "gpu-1",
        "name": "GPU-0",
        "state_message": 'msg="API_KEY=gpu_sec" https://u:p@inv.internal/v1',
    }
    inv_client, _ = _mock_sdk_client(
        lambda req: (
            httpx.Response(
                200,
                json={"items": [gpu_row], "pagination": {"totalPage": 1, "total": 1}},
            )
            if req.url.path == "/v2/gpu-devices"
            else (
                httpx.Response(200, json=gpu_row)
                if req.url.path == "/v2/gpu-devices/gpu-1"
                else httpx.Response(404)
            )
        )
    )
    try:
        inv_list = list_inventory(inv_client, "gpu_devices", "gpu device")
        inv_get = get_inventory(inv_client, "gpu_devices", "gpu device", "gpu-1")
    finally:
        inv_client.close()
    for payload in (inv_list, inv_get):
        assert "gpu_sec" not in json.dumps(payload)
        assert "u:p" not in json.dumps(payload)

    watch_inv_client, _ = _mock_sdk_client(
        lambda req: httpx.Response(
            200,
            content=(json.dumps({"type": "ADDED", "data": gpu_row}) + "\n").encode(
                "utf-8"
            ),
        )
    )
    watch_inv_out = StringIO()
    try:
        watch_gpu_devices(
            watch_inv_client,
            events=EventStream(watch_inv_out, jsonl=True),
            max_events=1,
        )
    finally:
        watch_inv_client.close()
    assert "gpu_sec" not in watch_inv_out.getvalue()
    assert "u:p" not in watch_inv_out.getvalue()

    # 7. inference_backend_management._public_backend
    pub_bk = _public_backend(
        {
            "id": 1,
            "backend_name": "custom-bk",
            "description": 'msg="API_KEY=bk_desc_sec" cmd --note "vllm serve --api-key sk-bk"',
        }
    )
    assert "bk_desc_sec" not in json.dumps(pub_bk)
    assert "sk-bk" not in json.dumps(pub_bk)

    # 8. model_file_observation.model_file_record & model_file_management.project_model_file
    mf_raw = {
        "id": 22,
        "source": "local_path",
        "local_path": "/models/qwen",
        "state": "error",
        "state_message": 'msg="API_KEY=mf_sec" https://u:p@mf.internal/v1',
    }
    assert "mf_sec" not in json.dumps(model_file_record(mf_raw))
    assert "u:p" not in json.dumps(model_file_record(mf_raw))
    assert "mf_sec" not in json.dumps(project_model_file(mf_raw))
    assert "u:p" not in json.dumps(project_model_file(mf_raw))

    # 9. model_observation: normalize_model_for_update, normalize_model, normalize_model_status, normalize_model_list_item
    model_raw = {
        "id": 33,
        "name": "m33",
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen2.5-0.5B",
        "replicas": 1,
        "ready_replicas": 1,
        "backend": "vLLM",
        "description": 'msg="API_KEY=ml_sec" cmd --note "vllm serve --api-key sk-ml"',
        "state_message": 'msg="API_KEY=ml_state_sec"',
        "meta": {"note": 'msg="Bearer tok-ml"'},
    }
    for norm_fn in (
        normalize_model,
        normalize_model_status,
        normalize_model_list_item,
        normalize_model_for_update,
    ):
        norm_json = json.dumps(norm_fn(model_raw))
        for sec in ("ml_sec", "sk-ml", "ml_state_sec", "tok-ml"):
            assert sec not in norm_json, (norm_fn.__name__, sec, norm_json)


def test_iter12_64kib_to_140kib_linear_time_bounds() -> None:
    payloads = [
        '"'
        + ("C" * 61100)
        + " Bearer"
        + (" " * 70000)
        + "secret_tail"
        + (" B" * 2100)
        + '"\n',
        '"'
        + ("C" * 61100)
        + " API_KEY="
        + (" " * 70000)
        + "secret_tail"
        + (" B" * 2100)
        + '"\n',
        "'"
        + ("C" * 61100)
        + ' "API_KEY": "'
        + ("X" * 70000)
        + 'secret_tail"'
        + (" B" * 2100)
        + "'\n",
        '"'
        + ("C" * 61100)
        + ' \\"API_KEY\\": \\"'
        + ("X" * 70000)
        + 'secret_tail\\"'
        + (" B" * 2100)
        + '"\n',
        '"'
        + ("C" * 61100)
        + ' Authorization: Digest username="alice", '
        + (" " * 70000)
        + 'response="secret_tail"'
        + (" B" * 2100)
        + '"\n',
        '"'
        + ("C" * 61100)
        + " API_KEY="
        + ("A" * 330)
        + "-secret_tail"
        + (" B" * 2100)
        + '"\n',
    ]
    for line in payloads:
        chunks = [line[i : i + 65536] for i in range(0, len(line), 65536)]
        start = time.perf_counter()
        out = "".join(scrub_log_fragments(chunks))
        elapsed = time.perf_counter() - start
        assert "secret_tail" not in out
        assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
            f"Non-linear fragment scrub ({len(line)} B): {elapsed:.4f}s"
        )


def _assert_all_follow_streams_scrub(
    line: str, *, expect_present: str | None = None
) -> str:
    raw = line.encode("utf-8")
    chunks = [line[i : i + 65536] for i in range(0, len(line), 65536)]
    frags = list(log_fragments(SimpleNamespace(iter_text=lambda ch=chunks: ch)))
    frag_out = "".join(scrub_log_fragments(frags))

    # 1. follow_model_logs
    m_client, _ = _mock_sdk_client(
        lambda req: (
            httpx.Response(
                200,
                json={"id": 1, "name": "m1", "replicas": 1, "ready_replicas": 1},
            )
            if req.url.path == "/v2/models/1"
            else httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 9,
                            "model_id": 1,
                            "name": "inst-9",
                            "state": "running",
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
            if req.url.path == "/v2/model-instances"
            else httpx.Response(
                200,
                json={"id": 9, "model_id": 1, "name": "inst-9", "state": "running"},
            )
            if req.url.path == "/v2/model-instances/9"
            else httpx.Response(200, json={"workers": []})
            if req.url.path == "/v2/model-instances/9/log-options"
            else httpx.Response(200, stream=_Chunks([raw]))
        )
    )
    m_logs: list[str] = []
    m_ev = EventStream(StringIO(), jsonl=True)
    m_ev.emit = lambda kind, payload: (
        m_logs.append(payload.get("text", "")) if kind == "log" else None
    )
    try:
        follow_model_logs(
            m_client,
            selector=ModelSelector(model_id=1),
            events=m_ev,
            instance_id=9,
            worker_id=None,
            container_name=None,
            tail=10,
        )
    finally:
        m_client.close()
    m_out = "".join(m_logs)

    for label, stream_out in (
        ("frag", frag_out),
        ("model", m_out),
    ):
        assert "secret_tail" not in stream_out, (label, stream_out[-160:])
        if expect_present is not None:
            assert expect_present in stream_out, (label, stream_out[-160:])
    return frag_out


def test_iter13_unquoted_digest_and_unquoted_auth_kv_continuations_all_streams() -> (
    None
):
    secret_cases = [
        (
            "unquoted_digest_70k",
            ("C" * 65450)
            + ':Authorization: Digest username="alice", '
            + (" " * 4500)
            + 'response="secret_tail"'
            + (" B" * 2100)
            + "\n",
            "B B",
        ),
        (
            "unquoted_digest_in_tok_70k",
            ("C" * 65480)
            + ':Authorization: Digest username="alice", response='
            + ("X" * 4500)
            + "secret_tail"
            + (" B" * 2100)
            + "\n",
            "B B",
        ),
        (
            "unquoted_digest_after_param_70k",
            ("C" * 65450)
            + ':Authorization: Digest username="alice"'
            + (" " * 4500)
            + ', response="secret_tail"'
            + (" B" * 2100)
            + "\n",
            "B B",
        ),
        (
            "unquoted_digest_128k_sp",
            ("C" * 65500)
            + ':Authorization: Digest username="alice", '
            + (" " * 70000)
            + 'response="secret_tail"'
            + (" B" * 2100)
            + "\n",
            "B B",
        ),
        (
            "unquoted_bearer_70k_sp",
            "Bearer" + (" " * 70000) + "secret_tail" + (" B" * 2100) + "\n",
            "B B",
        ),
        (
            "unquoted_bearer_70k_sp_mid",
            ("C" * 61100)
            + " Bearer"
            + (" " * 70000)
            + "secret_tail"
            + (" B" * 2100)
            + "\n",
            "B B",
        ),
        (
            "unquoted_kv_70k_X",
            ("C" * 61100)
            + " API_KEY="
            + ("X" * 70000)
            + "secret_tail"
            + (" B" * 2100)
            + "\n",
            "B B",
        ),
        (
            "unquoted_kv_0_X",
            "API_KEY=" + ("X" * 70000) + "secret_tail" + (" B" * 2100) + "\n",
            "B B",
        ),
        (
            "unquoted_flag_70k_sp",
            ("C" * 61100)
            + " --api-key"
            + (" " * 70000)
            + "secret_tail"
            + (" B" * 2100)
            + "\n",
            "B B",
        ),
        (
            "unquoted_bearer_70k_X",
            ("C" * 61100)
            + " Bearer "
            + ("X" * 70000)
            + "secret_tail"
            + (" B" * 2100)
            + "\n",
            "B B",
        ),
    ]
    for name, line, expect_tail in secret_cases:
        assert "secret_tail" not in scrub_log_text(line), name
        _assert_all_follow_streams_scrub(line, expect_present=expect_tail)

    benign_cases = [
        ("C" * 61100) + " --port" + (" " * 4500) + "8000 kept_tail\n",
        ("C" * 61100) + " Bearer" + (" " * 4500) + "the kept_tail\n",
        ("C" * 61100) + " API_KEY=foo" + (" " * 4500) + "kept_tail\n",
    ]
    for benign in benign_cases:
        _assert_all_follow_streams_scrub(benign, expect_present="kept_tail")


def test_iter13_nested_unclosed_json_kv_and_colon_whitespace_splits_all_streams() -> (
    None
):
    secret_cases = [
        (
            "unquoted_json_kv_128k_sp",
            ("C" * 61440)
            + ("D" * 4080)
            + '{"API_KEY": "'
            + (" " * 70000)
            + 'secret_tail"}'
            + (" B" * 2100)
            + "\n",
        ),
        (
            "nested_open0_dq",
            "'"
            + ("C" * 61100)
            + ' "MSG": "hello \\"API_KEY\\": \\"'
            + ("X" * 400)
            + 'secret_tail\\""'
            + (" B" * 2100)
            + "'\n",
        ),
        (
            "nested_open0_sq",
            '"'
            + ("C" * 61100)
            + " 'MSG': 'hello \\'API_KEY\\': \\'"
            + ("X" * 400)
            + "secret_tail\\''"
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "nested_unquoted_outer_dq",
            ("C" * 61100)
            + ' "MSG": "hello \\"API_KEY\\": \\"'
            + ("X" * 400)
            + 'secret_tail\\""'
            + (" B" * 2100)
            + "\n",
        ),
        (
            "json_colon_sp_open0",
            "'"
            + ("C" * 61100)
            + ' "API_KEY":'
            + (" " * 400)
            + '"secret_tail"'
            + (" B" * 2100)
            + "'\n",
        ),
        (
            "json_colon_sp_no_open0",
            ("C" * 61100)
            + ' "API_KEY":'
            + (" " * 4500)
            + '"secret_tail"'
            + (" B" * 2100)
            + "\n",
        ),
        (
            "json_colon_sp_esc_open0",
            '"'
            + ("C" * 61100)
            + ' \\"API_KEY\\":'
            + (" " * 400)
            + '\\"secret_tail\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "json_colon_sp_128k",
            ("C" * 61100)
            + ' "API_KEY":'
            + (" " * 70000)
            + '"secret_tail"'
            + (" B" * 2100)
            + "\n",
        ),
    ]
    for name, line in secret_cases:
        assert "secret_tail" not in scrub_log_text(line), name
        _assert_all_follow_streams_scrub(line, expect_present="B B")

    # Direct safe_fragment_split prefix-backtrack checks when quote_open_pos < min_cut
    for prefix in ('{"API_KEY": "', 'API_KEY="', '--api-key "', 'Bearer "'):
        p_line = ("D" * 4080) + " " + prefix + (" " * 70000) + 'secret_tail"\n'
        cut = safe_fragment_split(p_line)
        assert cut <= 4096
        assert "secret_tail" not in "".join(
            scrub_log_fragments([p_line[:cut], p_line[cut:]])
        )

    # Index-0 prefix stays intact with first 61440 window instead of severing key from opening quote
    idx0_line = '"API_KEY": "' + (" " * 70000) + 'secret_tail"\n'
    assert safe_fragment_split(idx0_line) == 61440
    _assert_all_follow_streams_scrub(idx0_line)

    # Zero-space split right after ':'
    colon_frags = ['"API_KEY":', ' "secret_tail" kept_tail\n']
    colon_out = "".join(scrub_log_fragments(colon_frags))
    assert "secret_tail" not in colon_out
    assert "kept_tail" in colon_out

    # Benign non-sensitive JSON controls must remain intact
    benign_cases = [
        ("C" * 61100) + ' "MSG":' + (" " * 4500) + '"kept_tail"' + (" B" * 2100) + "\n",
        "'"
        + ("C" * 61100)
        + ' "MSG": "hello \\"DETAIL\\": \\"'
        + ("X" * 400)
        + 'kept_tail\\""'
        + (" B" * 2100)
        + "'\n",
        ("C" * 61100) + ' "API_KEY":' + (" " * 4500) + "12345 kept_tail\n",
    ]
    for benign in benign_cases:
        _assert_all_follow_streams_scrub(benign, expect_present="kept_tail")


def test_iter13_dry_run_confirm_and_sibling_inline_scrubbing() -> None:
    # 1. build_dry_run_preview + resource create dry-runs
    preview = build_dry_run_preview(
        operation="test",
        method="POST",
        path="/v2/test",
        payload={
            "description": 'msg="API_KEY=dry_inline_sec" https://u:p@dry.internal/v1',
            "url": "https://plain.internal/v1/health",
        },
    )
    preview_json = json.dumps(preview)
    assert "dry_inline_sec" not in preview_json
    assert "u:p" not in preview_json
    assert "https://plain.internal/v1/health" in preview_json

    c_dry, _ = _mock_sdk_client(lambda _req: httpx.Response(404))
    try:
        dry_outputs = [
            create_route(
                c_dry, name="r1", description="API_KEY=route_dry_sec", dry_run=True
            ),
            create_key(
                c_dry,
                {
                    "name": "k1",
                    "scope": ["inference"],
                    "description": "API_KEY=key_dry_sec",
                },
                dry_run=True,
            ),
        ]
    finally:
        c_dry.close()
    dry_blob = json.dumps(dry_outputs)
    for sec in ("route_dry_sec", "key_dry_sec"):
        assert sec not in dry_blob

    # 2. confirm_change
    with pytest.raises(UserActionRequiredError) as confirm_exc:
        confirm_change(
            yes=False,
            url="https://gpustack.example",
            operation="routes update",
            changes={
                "description": "API_KEY=confirm_inline_sec https://u:p@h.internal/v1"
            },
        )
    confirm_json = json.dumps(render_error(confirm_exc.value))
    assert "confirm_inline_sec" not in confirm_json
    assert "u:p" not in confirm_json

    # 3. Sibling parity: watch_collection, model_discovery._redact_value, write_workflow.run_creation, create_key raw value
    w_client, _ = _mock_sdk_client(
        lambda _req: httpx.Response(
            200,
            content=(
                json.dumps(
                    {
                        "type": "MODIFIED",
                        "data": {"id": 1, "note": "API_KEY=watch_item_sec"},
                        "changed_fields": {"description": "API_KEY=watch_chg_sec"},
                    }
                )
                + "\n"
            ).encode("utf-8"),
        )
    )
    w_out = StringIO()
    try:
        watch_collection(
            w_client,
            "/v2/model-routes",
            resource_name="route",
            scrub_item=lambda x: x,
            events=EventStream(w_out, jsonl=True),
            max_events=1,
        )
    finally:
        w_client.close()
    assert "watch_item_sec" not in w_out.getvalue()
    assert "watch_chg_sec" not in w_out.getvalue()

    disc_redacted = discovery_redact_value(
        {
            "note": "API_KEY=disc_sec",
            "url": "https://plain.internal/catalog",
            "bad_url": "https://u:p@bad.internal/catalog",
        }
    )
    disc_blob = json.dumps(disc_redacted)
    assert "disc_sec" not in disc_blob and "u:p" not in disc_blob
    assert "https://plain.internal/catalog" in disc_blob

    rw_res = run_creation(
        operation="routes create",
        intent={"name": "r1", "description": "API_KEY=rw_intent_sec"},
        context={"note": "Bearer rw_ctx_tok"},
        write=lambda: SimpleNamespace(
            json=lambda: {"id": 10, "name": "r1", "description": "API_KEY=rw_res_sec"}
        ),
        identify=lambda obj: obj,
        observe=lambda item_id: {
            "id": item_id,
            "name": "r1",
            "description": "API_KEY=rw_obs_sec",
        },
        verify=lambda obs, created: obs["id"] == created["id"],
    )
    rw_blob = json.dumps(rw_res)
    for sec in ("rw_intent_sec", "rw_ctx_tok", "rw_res_sec", "rw_obs_sec"):
        assert sec not in rw_blob

    ak_client, _ = _mock_sdk_client(
        lambda req: (
            httpx.Response(
                201,
                json={
                    "id": 99,
                    "name": "k99",
                    "scope": ["inference"],
                    "allowed_model_names": [],
                    "description": "API_KEY=ak_desc_sec",
                    "value": "gpustack_raw_key_99",
                },
            )
            if req.method == "POST"
            else httpx.Response(404)
        )
    )
    try:
        ak_created = create_key(
            ak_client,
            {
                "name": "k99",
                "scope": ["inference"],
                "description": "API_KEY=ak_desc_sec",
            },
            yes=True,
        )
    finally:
        ak_client.close()
    assert ak_created["value"] == "gpustack_raw_key_99"
    assert "ak_desc_sec" not in json.dumps(ak_created)


def test_iter13_64kib_to_140kib_linear_time_bounds() -> None:
    secret_payloads = [
        ("C" * 65500)
        + ':Authorization: Digest username="alice", '
        + (" " * 70000)
        + 'response="secret_tail"'
        + (" B" * 2100)
        + "\n",
        ("C" * 61440)
        + ("D" * 4080)
        + '{"API_KEY": "'
        + (" " * 70000)
        + 'secret_tail"}'
        + (" B" * 2100)
        + "\n",
        ("C" * 61100)
        + ' "API_KEY":'
        + (" " * 70000)
        + '"secret_tail"'
        + (" B" * 2100)
        + "\n",
        ("C" * 61100) + " Bearer" + (" " * 70000) + "secret_tail\n",
        ("C" * 61100) + " API_KEY=" + ("X" * 70000) + "secret_tail\n",
    ]
    for line in secret_payloads:
        chunks = [line[i : i + 65536] for i in range(0, len(line), 65536)]
        start = time.perf_counter()
        frags = list(log_fragments(SimpleNamespace(iter_text=lambda ch=chunks: ch)))
        out = "".join(scrub_log_fragments(frags))
        elapsed = time.perf_counter() - start
        assert "secret_tail" not in out
        assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
            f"Non-linear fragment scrub ({len(line)} B): {elapsed:.4f}s"
        )

    benign_nested = (
        ("C" * 60000) + ' "MSG0": "' + ('\\"M\\": \\"' * 2000) + "kept_tail\n"
    )
    b_chunks = [
        benign_nested[i : i + 65536] for i in range(0, len(benign_nested), 65536)
    ]
    start = time.perf_counter()
    b_frags = list(log_fragments(SimpleNamespace(iter_text=lambda ch=b_chunks: ch)))
    b_out = "".join(scrub_log_fragments(b_frags))
    b_elapsed = time.perf_counter() - start
    assert "kept_tail" in b_out
    assert b_elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
        f"Non-linear nested JSON scan: {b_elapsed:.4f}s"
    )


def test_iter14_single_quoted_escaped_json_kv_and_digest_continuations_all_streams() -> (
    None
):
    secret_cases = [
        (
            "sq_json_escaped_sq_open0",
            '"'
            + ("C" * 61100)
            + " 'API_KEY': '"
            + ("X" * 400)
            + "\\'secret_tail'"
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "sq_json_expect_quote_escaped_sq",
            ("C" * 61100)
            + " 'API_KEY':"
            + (" " * 4500)
            + "'"
            + ("X" * 10)
            + "\\'secret_tail'"
            + (" B" * 2100)
            + "\n",
        ),
        (
            "digest_sq_open0",
            '"'
            + ("C" * 61100)
            + " Authorization: Digest response='"
            + ("X" * 400)
            + "\\'secret_tail'"
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "digest_sq_frag1_escaped",
            '"'
            + ("C" * 61100)
            + " Authorization: Digest response='foo\\'bar"
            + ("X" * 400)
            + "secret_tail'"
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "digest_sq_expect_quote_escaped",
            ("C" * 61100)
            + " Authorization: Digest username='alice', "
            + (" " * 4500)
            + "response='"
            + ("X" * 10)
            + "\\'secret_tail'"
            + (" B" * 2100)
            + "\n",
        ),
    ]
    for name, line in secret_cases:
        assert "secret_tail" not in scrub_log_text(line), name
        _assert_all_follow_streams_scrub(line, expect_present="B B")

    # Backslash-only fragment parity inside single-quoted JSON KV and Digest
    odd_bs_out = "".join(
        scrub_log_fragments(["'API_KEY': 'abc\\", "\\\\", "'secret_tail' kept_tail\n"])
    )
    assert "secret_tail" not in odd_bs_out and "kept_tail" in odd_bs_out
    digest_bs_out = "".join(
        scrub_log_fragments(
            [
                "Authorization: Digest response='abc\\",
                "\\\\",
                "'secret_tail' kept_tail\n",
            ]
        )
    )
    assert "secret_tail" not in digest_bs_out and "kept_tail" in digest_bs_out

    even_bs_out = "".join(
        scrub_log_fragments(["'API_KEY': 'abc\\", "\\", "'kept_after' kept_tail\n"])
    )
    assert "kept_after" in even_bs_out and "kept_tail" in even_bs_out

    # Benign non-sensitive single-quoted dict with escaped apostrophe stays intact
    benign = (
        '"' + ("C" * 61100) + " 'MSG': 'hello \\'kept_tail\\''" + (" B" * 2100) + '"\n'
    )
    _assert_all_follow_streams_scrub(benign, expect_present="kept_tail")


def test_iter14_digest_after_comma_and_unquoted_comma_continuations_all_streams() -> (
    None
):
    secret_cases = [
        (
            "140k_digest_comma",
            ("C" * 65500)
            + ":Authorization: Digest "
            + ('a="1", ' * 10000)
            + 'response="secret_tail"'
            + (" B" * 2100)
            + "\n",
        ),
        (
            "140k_digest_comma_pending_eq",
            ("C" * 65500)
            + ":Authorization: Digest "
            + ('a="1", ' * 9300)
            + "response="
            + ("X" * 5000)
            + "secret_tail"
            + (" B" * 2100)
            + "\n",
        ),
    ]
    for name, line in secret_cases:
        assert "secret_tail" not in scrub_log_text(line), name
        _assert_all_follow_streams_scrub(line, expect_present="B B")

    # Unquoted Digest param split right before comma
    comma_frags = [
        "Authorization: Digest a=foo",
        ', response="secret_tail" kept_tail\n',
    ]
    comma_out = "".join(scrub_log_fragments(comma_frags))
    assert "secret_tail" not in comma_out and "kept_tail" in comma_out

    # Benign trailing non-Digest prose after comma remains intact
    benign_frags = [
        'Authorization: Digest a="1", ',
        "kept_prose_after_digest\n",
    ]
    benign_out = "".join(scrub_log_fragments(benign_frags))
    assert "kept_prose_after_digest" in benign_out


def test_iter14_json_kv_colon_large_whitespace_splits_all_streams() -> None:
    secret_cases = [
        (
            "json_colon_300sp_before_and_4500_after",
            ("C" * 61100)
            + ' "API_KEY"'
            + (" " * 300)
            + ":"
            + (" " * 4500)
            + '"secret_tail"'
            + (" B" * 2100)
            + "\n",
        ),
        (
            "json_colon_300sp_before_open0",
            "'"
            + ("C" * 61100)
            + ' "API_KEY"'
            + (" " * 300)
            + ":"
            + (" " * 400)
            + '"secret_tail"'
            + (" B" * 2100)
            + "'\n",
        ),
        (
            "json_5000sp_before_and_5000_after",
            ("C" * 60000)
            + ' "API_KEY"'
            + (" " * 5000)
            + ":"
            + (" " * 5000)
            + '"secret_tail"'
            + (" B" * 2100)
            + "\n",
        ),
        (
            "json_70ksp_before_colon",
            ("C" * 61100)
            + ' "API_KEY"'
            + (" " * 70000)
            + ': "secret_tail"'
            + (" B" * 2100)
            + "\n",
        ),
        (
            "sq_json_esc_300sp_before_colon",
            '"'
            + ("C" * 61100)
            + " \\'API_KEY\\'"
            + (" " * 300)
            + ":"
            + (" " * 4500)
            + "\\'secret_tail\\'"
            + (" B" * 2100)
            + '"\n',
        ),
    ]
    for name, line in secret_cases:
        assert "secret_tail" not in scrub_log_text(line), name
        _assert_all_follow_streams_scrub(line, expect_present="B B")

    # Benign controls: quoted sensitive word without ':', and non-sensitive key with >300 spaces before ':'
    benign_frags = ['"API_KEY"   ', "not_a_colon kept_tail\n"]
    benign_out = "".join(scrub_log_fragments(benign_frags))
    assert "kept_tail" in benign_out
    benign_msg = (
        ("C" * 61100)
        + ' "MSG"'
        + (" " * 400)
        + ":"
        + (" " * 4500)
        + '"kept_tail"'
        + (" B" * 2100)
        + "\n"
    )
    _assert_all_follow_streams_scrub(benign_msg, expect_present="kept_tail")


def test_iter14_projection_evaluation_and_sibling_inline_secret_scrubbing() -> None:
    # 1. evaluate_model + public_evaluation_result + project_deployment_response (success & error paths)
    for is_error in (False, True):
        hc = httpx.Client(
            base_url="https://gpustack.example/v2/",
            transport=httpx.MockTransport(
                lambda _req, is_error=is_error: httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "compatible": not is_error,
                                "error": is_error,
                                "error_message": (
                                    "API_KEY=eval_err_sec https://plain.internal/v1/health"
                                    if is_error
                                    else None
                                ),
                                "scheduling_messages": [
                                    "API_KEY=sched_msg_sec https://plain.internal/v1/health"
                                ],
                                "compatibility_messages": [
                                    "note: Bearer compat_tok_sec normal prose"
                                ],
                                "resource_claim": {"ram": 1, "vram": 1},
                                "resource_claim_by_cluster_id": {
                                    "1": {"ram": 1, "vram": 1}
                                },
                                "default_spec": {
                                    "source": "huggingface",
                                    "huggingface_repo_id": "Qwen/Qwen2.5-0.5B",
                                    "cluster_id": 1,
                                    "backend": "vLLM",
                                    "env": {
                                        "SAFE_ENV": "API_KEY=eval_env_sec",
                                        "PLAIN_URL": "https://plain.internal/v1/health",
                                    },
                                    "roles": [
                                        {
                                            "name": "prefill",
                                            "env": {
                                                "ROLE_SAFE": "API_KEY=role_env_sec",
                                                "HF_TOKEN": "raw_hf_tok",
                                            },
                                        }
                                    ],
                                    "meta": {"note": "API_KEY=eval_default_meta_sec"},
                                },
                            }
                        ]
                    },
                )
            ),
        )
        c = SimpleNamespace(
            base_url="https://gpustack.example",
            http_client=SimpleNamespace(get_httpx_client=lambda hc=hc: hc),
            requested_organization_id=lambda: None,
        )
        try:
            if not is_error:
                res = evaluate_model(
                    c,
                    request={
                        "cluster_id": 1,
                        "model_specs": [
                            {
                                "source": "huggingface",
                                "huggingface_repo_id": "Qwen/Qwen2.5-0.5B",
                            }
                        ],
                    },
                    server_url="https://gpustack.example",
                    preserve_locations=True,
                )
                envelope = {
                    "ok": True,
                    "data": res,
                    "meta": {},
                    "errors": [],
                    "warnings": [],
                }
            else:
                with pytest.raises(APIError) as eval_exc:
                    evaluate_model(
                        c,
                        request={
                            "cluster_id": 1,
                            "model_specs": [
                                {
                                    "source": "huggingface",
                                    "huggingface_repo_id": "Qwen/Qwen2.5-0.5B",
                                }
                            ],
                        },
                        server_url="https://gpustack.example",
                        preserve_locations=True,
                    )
                envelope = render_error(eval_exc.value)
        finally:
            hc.close()

        projected = project_deployment_response(envelope)
        blob = json.dumps(projected)
        for sec in (
            "sched_msg_sec",
            "compat_tok_sec",
            "eval_env_sec",
            "role_env_sec",
            "raw_hf_tok",
            "eval_default_meta_sec",
            "eval_err_sec",
        ):
            assert sec not in blob
        assert "normal prose" in blob
        assert "https://plain.internal" in blob

    # Direct public_evaluation_result(preserve_locations=True) keeps plain URLs and normal keys
    eval_public = public_evaluation_result(
        {
            "scheduling_messages": [
                "API_KEY=sched_direct_sec https://plain.internal/v1/health"
            ],
            "default_spec": {
                "source": "huggingface",
                "env": {
                    "SAFE_ENV": "API_KEY=env_direct_sec",
                    "PLAIN_URL": "https://plain.internal/v1/health",
                },
            },
        },
        preserve_locations=True,
    )
    assert "sched_direct_sec" not in json.dumps(eval_public)
    assert "env_direct_sec" not in json.dumps(eval_public)
    assert (
        eval_public["default_spec"]["env"]["PLAIN_URL"]
        == "https://plain.internal/v1/health"
    )
    assert "https://plain.internal/v1/health" in eval_public["scheduling_messages"][0]

    # public_deployment_output preserves plain environment URLs while scrubbing inline secrets
    dep_pub = public_deployment_output(
        {
            "data": {
                "environment": {"url": "https://gpu.example/gpu"},
                "reviewed_spec": {"description": "API_KEY=rev_sec"},
                "model_before": {"description": "API_KEY=before_sec"},
                "model_after": {"description": "API_KEY=after_sec"},
                "error_message": "Bearer err_msg_tok",
            },
            "summary": "API_KEY=sum_sec",
        }
    )
    dep_blob = json.dumps(dep_pub)
    for sec in ("rev_sec", "before_sec", "after_sec", "err_msg_tok", "sum_sec"):
        assert sec not in dep_blob
    assert dep_pub["data"]["environment"]["url"] == "https://gpu.example/gpu"

    # redact_error_payload inline secret scrubbing
    err_redacted = redact_error_payload(
        {
            "message": "Failed with API_KEY=err_payload_sec",
            "data": {"url": "https://plain.internal/v1/health"},
        }
    )
    assert "err_payload_sec" not in json.dumps(err_redacted)
    assert err_redacted["data"]["url"] == "https://plain.internal/v1/health"

    # Sibling pretty dry-run renderers, dashboard, usage
    apply_stream = StringIO()
    _print_pretty_apply(
        {
            "data": {
                "dry_run": True,
                "planned_request": {
                    "method": "POST",
                    "path": "/v2/models",
                    "payload": {
                        "description": "API_KEY=pretty_apply_sec",
                        "url": "https://plain.internal/v1/health",
                    },
                },
            }
        },
        stream=apply_stream,
    )
    assert "pretty_apply_sec" not in apply_stream.getvalue()
    assert "https://plain.internal/v1/health" in apply_stream.getvalue()

    rollout_stream = StringIO()
    _print_pretty_rollout(
        {
            "data": {
                "dry_run": True,
                "planned_request": {
                    "method": "DELETE",
                    "path": "/v2/model-instances/1",
                    "payload": {"note": "API_KEY=pretty_rollout_sec"},
                },
            }
        },
        stream=rollout_stream,
    )
    assert "pretty_rollout_sec" not in rollout_stream.getvalue()


def test_iter14_64kib_to_140kib_linear_time_bounds() -> None:
    payloads = [
        ("C" * 65500)
        + ":Authorization: Digest "
        + ('a="1", ' * 10000)
        + 'response="secret_tail"'
        + (" B" * 2100)
        + "\n",
        ("C" * 61100)
        + ' "API_KEY"'
        + (" " * 300)
        + ":"
        + (" " * 70000)
        + '"secret_tail"'
        + (" B" * 2100)
        + "\n",
        ("C" * 61100)
        + ' "API_KEY"'
        + (" " * 70000)
        + ': "secret_tail"'
        + (" B" * 2100)
        + "\n",
        '"'
        + ("C" * 61100)
        + " Authorization: Digest response='"
        + ("X" * 70000)
        + "\\'secret_tail'"
        + (" B" * 2100)
        + '"\n',
    ]
    for line in payloads:
        chunks = [line[i : i + 65536] for i in range(0, len(line), 65536)]
        start = time.perf_counter()
        frags = list(log_fragments(SimpleNamespace(iter_text=lambda ch=chunks: ch)))
        out = "".join(scrub_log_fragments(frags))
        elapsed = time.perf_counter() - start
        assert "secret_tail" not in out
        assert "B B" in out
        assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
            f"Non-linear Iter 14 fragment scrub ({len(line)} B): {elapsed:.4f}s"
        )


def test_iter15_safe_fragment_split_json_key_large_whitespace_all_streams() -> None:
    secret_cases = [
        (
            "dq_key_140_spaces_before_colon",
            '"'
            + ("C" * 61435)
            + ' "API_KEY"'
            + (" " * 140)
            + ': "secret_tail"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "sq_key_140_spaces_before_colon",
            '"'
            + ("C" * 61435)
            + " 'API_KEY'"
            + (" " * 140)
            + ": 'secret_tail'"
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "esc_dq_key_140_spaces_before_colon",
            '"'
            + ("C" * 61435)
            + ' \\"API_KEY\\"'
            + (" " * 140)
            + ': \\"secret_tail\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "esc_sq_key_140_spaces_before_colon",
            '"'
            + ("C" * 61435)
            + " \\'API_KEY\\'"
            + (" " * 140)
            + ": \\'secret_tail\\'"
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "esc2_dq_key_140_spaces_before_colon",
            '"'
            + ("C" * 61435)
            + ' \\\\\\"API_KEY\\\\\\"'
            + (" " * 140)
            + ': \\\\\\"secret_tail\\\\\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "esc2_sq_key_140_spaces_before_colon",
            '"'
            + ("C" * 61435)
            + " \\\\\\'API_KEY\\\\\\'"
            + (" " * 140)
            + ": \\\\\\'secret_tail\\\\\\'"
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "esc_dq_key_split_in_opening_quote",
            '"'
            + ("C" * 61438)
            + '\\"API_KEY\\"'
            + (" " * 200)
            + ': \\"secret_tail\\"'
            + (" B" * 2100)
            + '"\n',
        ),
    ]
    for name, line in secret_cases:
        cut = safe_fragment_split(line)
        assert cut < 61440, (name, cut)
        assert "secret_tail" not in scrub_log_text(line), name
        _assert_all_follow_streams_scrub(line, expect_present="B B")

    benign_line = (
        '"'
        + ("C" * 61435)
        + ' \\"MSG\\"'
        + (" " * 140)
        + ': \\"kept_tail\\"'
        + (" B" * 2100)
        + '"\n'
    )
    _assert_all_follow_streams_scrub(benign_line, expect_present="kept_tail")


def test_iter15_escaped_inner_quote_backslash_parity_all_streams() -> None:
    secret_cases = [
        (
            "json_esc_dq_bs2_before_quote",
            '"'
            + ("C" * 61000)
            + ' \\"API_KEY\\": \\"'
            + ("X" * 421)
            + '\\\\\\"secret_tail\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "json_esc_sq_bs2_before_quote",
            '"'
            + ("C" * 61000)
            + " \\'API_KEY\\': \\'"
            + ("X" * 421)
            + "\\\\\\'secret_tail\\'"
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "digest_esc_dq_bs2_before_quote",
            '"'
            + ("C" * 61000)
            + ' Authorization: Digest response=\\"'
            + ("X" * 403)
            + '\\\\\\"secret_tail\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "digest_esc_sq_bs2_before_quote",
            '"'
            + ("C" * 61000)
            + " Authorization: Digest response=\\'"
            + ("X" * 403)
            + "\\\\\\'secret_tail\\'"
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "json_esc2_dq_bs_across_61440",
            '"'
            + ("C" * 61000)
            + ' \\\\\\"API_KEY\\\\\\": \\\\\\"'
            + ("X" * 415)
            + '\\\\\\\\\\\\\\"secret_tail\\\\\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "json_esc2_sq_bs_across_61440",
            '"'
            + ("C" * 61000)
            + " \\\\\\'API_KEY\\\\\\': \\\\\\'"
            + ("X" * 415)
            + "\\\\\\\\\\\\\\'secret_tail\\\\\\'"
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "digest_esc2_dq_bs_across_61440",
            '"'
            + ("C" * 61000)
            + ' Authorization: Digest response=\\\\\\"'
            + ("X" * 397)
            + '\\\\\\\\\\\\\\"secret_tail\\\\\\"'
            + (" B" * 2100)
            + '"\n',
        ),
    ]
    for name, line in secret_cases:
        assert "secret_tail" not in scrub_log_text(line), name
        _assert_all_follow_streams_scrub(line, expect_present="B B")

    # Backslash-only intermediate fragments and split closing escaped quotes across fragments
    frag_cases = [
        (
            ['\\"API_KEY\\": \\"sec_a\\', "\\", '\\"secret_tail\\" kept_tail\n'],
            "secret_tail",
            "kept_tail",
        ),
        (
            ['\\"API_KEY\\": \\"sec_b\\\\', "\\\\", '\\" kept_tail\n'],
            "sec_b",
            "kept_tail",
        ),
        (
            ['"\\"API_KEY\\": \\"sec_c\\', '" kept_tail"\n'],
            "sec_c",
            "kept_tail",
        ),
        (
            [
                '\\\\\\"API_KEY\\\\\\": \\\\\\"sec_d\\\\\\',
                "\\\\\\",
                '\\"secret_tail\\\\\\" kept_tail\n',
            ],
            "secret_tail",
            "kept_tail",
        ),
        (
            [
                '"\\\\\\"API_KEY\\\\\\": \\\\\\"sec_e\\',
                "\\",
                '\\" kept_tail"\n',
            ],
            "sec_e",
            "kept_tail",
        ),
        (
            [
                'Authorization: Digest response=\\"d_a\\',
                "\\",
                '\\"secret_tail\\" kept_tail\n',
            ],
            "secret_tail",
            "kept_tail",
        ),
        (
            [
                'Authorization: Digest response=\\\\\\"d_b\\\\\\',
                "\\\\\\",
                '\\"secret_tail\\\\\\" kept_tail\n',
            ],
            "secret_tail",
            "kept_tail",
        ),
    ]
    for frags, secret, kept in frag_cases:
        out = "".join(scrub_log_fragments(frags))
        assert secret not in out
        assert kept in out

    benign_line = (
        '"'
        + ("C" * 61000)
        + ' \\"MSG\\": \\"'
        + ("X" * 421)
        + '\\\\\\"kept_tail\\"'
        + (" B" * 2100)
        + '"\n'
    )
    _assert_all_follow_streams_scrub(benign_line, expect_present="kept_tail")


def test_iter15_routes_policy_and_sibling_command_views_redaction() -> None:
    def _wrap(handler: Any) -> tuple[httpx.Client, Any]:
        hx = httpx.Client(
            base_url="https://gpu.example",
            transport=httpx.MockTransport(handler),
        )
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda hx=hx: hx),
            workers=SimpleNamespace(
                list=lambda params=None, use_cache=False: {
                    "items": [
                        {
                            "id": 11,
                            "cluster_id": 1,
                            "name": "worker-1",
                            "description": "API_KEY=cap_worker_sec",
                            "url": "https://user:cap_worker_pass@worker.internal/v1",
                            "ok_url": "https://gpu.example/v1/health",
                            "status": {"gpu_devices": []},
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                }
            ),
            inference_backends=SimpleNamespace(
                list=lambda params=None, use_cache=False: {
                    "items": [
                        {
                            "id": 7,
                            "backend_name": "vLLM",
                            "enabled": True,
                            "default_version": "0.8.5",
                            "default_backend_param": [
                                "--api-key=cap_backend_sec",
                                "--max-model-len=4096",
                            ],
                        },
                        {
                            "id": 8,
                            "backend_name": "vLLM-clean",
                            "enabled": True,
                            "default_version": "0.8.5",
                            "default_backend_param": ["--max-model-len=4096"],
                        },
                    ],
                    "pagination": {"totalPage": 1, "total": 2},
                }
            ),
            models=SimpleNamespace(
                list=lambda params=None, use_cache=False: {
                    "items": [],
                    "pagination": {"totalPage": 0, "total": 0},
                }
            ),
        )
        return hx, client

    policy_get_payload = {
        "access_policy": "API_KEY=route_inline_sec",
        "principals": [
            {
                "principal_type": "user",
                "principal_id": 1,
                "name": "Bearer prin_tok_sec",
                "url": "https://user:pass_sec@internal.example/v1",
                "ok_url": "https://gpu.example/v1/health",
            }
        ],
    }

    def policy_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path == "/v2/model-routes/3/access":
            return httpx.Response(200, json={"ok": True}, request=req)
        if req.method == "GET" and req.url.path == "/v2/model-routes/3/access":
            if getattr(policy_handler, "after_set", False):
                return httpx.Response(
                    200,
                    json={
                        "access_policy": "allowed_principals",
                        "principals": [
                            {
                                "principal_type": "user",
                                "principal_id": 1,
                                "name": "API_KEY=policy_set_inline_sec",
                                "url": "https://user:policy_set_pass@internal.example/v1",
                                "ok_url": "https://gpu.example/v1/health",
                            }
                        ],
                    },
                    request=req,
                )
            return httpx.Response(200, json=policy_get_payload, request=req)
        raise AssertionError(f"unexpected {req.method} {req.url.path}")

    hx_pol, client_pol = _wrap(policy_handler)
    try:
        ctx = SimpleNamespace(
            settings=Settings("https://gpu.example", "k"),
            client_builder=lambda _s: client_pol,
        )
        got = handle_policy_get(
            Namespace(route_id=3, resource_selector=None, selector_name=None), ctx
        )
        got_blob = json.dumps(got)
        for sec in ("route_inline_sec", "prin_tok_sec", "pass_sec"):
            assert sec not in got_blob
        assert got["data"]["resource"]["principals"][0]["ok_url"] == (
            "https://gpu.example/v1/health"
        )

        policy_handler.after_set = True
        updated = handle_policy_set(
            Namespace(
                route_id=3,
                resource_selector=None,
                selector_name=None,
                policy="allowed_principals",
                principals_json='[{"principal_type": "user", "principal_id": 1}]',
                yes=True,
                dry_run=False,
            ),
            ctx,
        )
        upd_blob = json.dumps(updated)
        for sec in ("policy_set_inline_sec", "policy_set_pass"):
            assert sec not in upd_blob
        assert "https://gpu.example/v1/health" in upd_blob
    finally:
        hx_pol.close()

    # Sibling views: access show/create & capabilities
    def access_handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if req.method == "GET" and p == "/v2/model-routes":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 3,
                            "name": "qwen-main",
                            "owner_principal_id": 9,
                            "access_policy": "allowed_principals",
                            "ready_targets": 1,
                            "target_count": 1,
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                request=req,
            )
        if req.method == "GET" and p == "/v2/users/9":
            return httpx.Response(
                200, json={"id": 9, "username": "team-a"}, request=req
            )
        if req.method == "GET" and p == "/v2/my-models/3":
            return httpx.Response(
                200,
                json={"id": 3, "name": "team-a/qwen-main", "owner_principal_id": 9},
                request=req,
            )
        if req.method == "GET" and p == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "route_id": 3, "model_id": 20}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                request=req,
            )
        if req.method == "GET" and p == "/v2/models/20":
            return httpx.Response(200, json={"id": 20, "name": "qwen-m"}, request=req)
        if req.method == "GET" and p == "/v2/model-routes/3/access":
            return httpx.Response(
                200,
                json={
                    "access_policy": "allowed_principals",
                    "principals": [
                        {
                            "id": 1,
                            "name": "API_KEY=access_prin_sec",
                            "url": "https://u:access_prin_pass@internal.example/v1",
                            "ok_url": "https://gpu.example/v1/health",
                        }
                    ],
                },
                request=req,
            )
        if req.method == "POST" and p == "/v2/api-keys":
            return httpx.Response(
                200,
                json={
                    "id": 501,
                    "name": "gpustack-route-qwen-main",
                    "description": "Bearer key_desc_tok_sec",
                    "value": "gsk_raw_created_secret",
                    "masked_value": "gsk_****",
                    "scope": ["inference"],
                    "allowed_model_names": ["team-a/qwen-main"],
                },
                request=req,
            )
        raise AssertionError(f"unexpected {req.method} {p}")

    hx_acc, client_acc = _wrap(access_handler)
    try:
        shown, _ = show_route_access(
            client_acc,
            management_base_url="https://gpu.example",
            options=AccessShowOptions(route_name="qwen-main"),
        )
        shown_blob = json.dumps(shown)
        assert "access_prin_sec" not in shown_blob
        assert "access_prin_pass" not in shown_blob
        assert shown["route"]["principals"][0]["ok_url"] == (
            "https://gpu.example/v1/health"
        )

        created, _ = create_route_access(
            client_acc,
            management_base_url="https://gpu.example",
            route_name="qwen-main",
        )
        assert created["api_key"]["value"] == "gsk_raw_created_secret"
        assert "key_desc_tok_sec" not in created["api_key"]["description"]
        assert "access_prin_sec" not in json.dumps(created)
    finally:
        hx_acc.close()

    def cap_handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/openapi.json":
            return httpx.Response(
                200, json={"info": {"version": "2.3.1"}, "paths": {}}, request=req
            )
        if p == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 1,
                            "name": "prod",
                            "description": "API_KEY=cap_cluster_sec",
                            "server_url": "https://u:cap_cluster_pass@cluster.internal/v1",
                            "ok_url": "https://gpu.example/v1/health",
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                request=req,
            )
        return httpx.Response(
            200,
            json={"items": [], "pagination": {"totalPage": 0, "total": 0}},
            request=req,
        )

    hx_cap, client_cap = _wrap(cap_handler)
    try:
        cap = discover_capabilities(client_cap)
        cap_blob = json.dumps(cap)
        for sec in (
            "cap_cluster_sec",
            "cap_cluster_pass",
            "cap_worker_sec",
            "cap_worker_pass",
            "cap_backend_sec",
        ):
            assert sec not in cap_blob
        assert cap["cluster"]["items"][0]["ok_url"] == "https://gpu.example/v1/health"
        assert cap["backends"]["items"][0]["parameters"] == []
        assert "--max-model-len=4096" in cap["backends"]["items"][1]["parameters"]
    finally:
        hx_cap.close()


def test_iter15_triple_escaped_json_kv_and_linear_time_bounds() -> None:
    assert (
        scrub_log_text('msg="\\\\\\"API_KEY\\\\\\": \\\\\\"sec_esc2\\\\\\"" kept')
        == 'msg="\\\\\\"API_KEY\\\\\\": \\\\\\"[REDACTED]\\\\\\"" kept'
    )
    assert (
        scrub_log_text("msg='\\\\\\'API_KEY\\\\\\': \\\\\\'sec_esc2_sq\\\\\\'' kept")
        == "msg='\\\\\\'API_KEY\\\\\\': \\\\\\'[REDACTED]\\\\\\'' kept"
    )
    nested = (
        'msg="\\\\\\"API_KEY\\\\\\": '
        '\\\\\\"abc\\\\\\\\\\\\\\"inner\\\\\\\\\\\\\\"def\\\\\\"" kept'
    )
    nested_out = scrub_log_text(nested)
    assert (
        "abc" not in nested_out and "inner" not in nested_out and "kept" in nested_out
    )
    assert (
        scrub_log_text('msg="\\\\\\"MODEL\\\\\\": \\\\\\"kept_model\\\\\\""')
        == 'msg="\\\\\\"MODEL\\\\\\": \\\\\\"kept_model\\\\\\""'
    )

    payloads = [
        '"'
        + ("C" * 61435)
        + ' \\\\\\"API_KEY\\\\\\"'
        + (" " * 140)
        + ': \\\\\\"secret_tail\\\\\\"'
        + (" B" * 20000)
        + '"\n',
        '"'
        + ("C" * 61000)
        + ' \\\\\\"API_KEY\\\\\\": \\\\\\"'
        + ("X" * 70000)
        + '\\\\\\\\\\\\\\"secret_tail\\\\\\"'
        + (" B" * 2100)
        + '"\n',
        '"'
        + ("C" * 61000)
        + ' Authorization: Digest response=\\\\\\"'
        + ("X" * 70000)
        + '\\\\\\\\\\\\\\"secret_tail\\\\\\"'
        + (" B" * 2100)
        + '"\n',
    ]
    for line in payloads:
        chunks = [line[i : i + 65536] for i in range(0, len(line), 65536)]
        start = time.perf_counter()
        frags = list(log_fragments(SimpleNamespace(iter_text=lambda ch=chunks: ch)))
        out = "".join(scrub_log_fragments(frags))
        elapsed = time.perf_counter() - start
        assert "secret_tail" not in out
        assert "B B" in out
        assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
            f"Non-linear Iter 15 fragment scrub ({len(line)} B): {elapsed:.4f}s"
        )

    # Direct scrub_log_text 140 KiB triple-escaped JSON KV unclosed pathological input
    unclosed_esc2 = '\\\\\\"API_KEY\\\\\\": \\\\\\"' + ("A" * 140000)
    t0 = time.perf_counter()
    assert scrub_log_text(unclosed_esc2) == unclosed_esc2
    assert (time.perf_counter() - t0) < _LINEAR_TIME_BUDGET_SECONDS


# ---------------------------------------------------------------------------
# Iteration 16: Challenger Iter 15 Gaps 1-4 + Reviewer Minor Finding
# ---------------------------------------------------------------------------


def test_iter16_gap1_escaped_quote_split_and_bs4_parity_all_streams() -> None:
    # Gap 1: Escaped opening quote of a non-identifier secret after >=257 spaces
    # must never split inside the backslash sequence or leak across any stream.
    gap1_cases = [
        (
            "esc_dq_json_kv_425_spaces",
            '"'
            + ("C" * 61000)
            + ' \\"API_KEY\\":'
            + (" " * 425)
            + '\\"123_secret_tail\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "esc2_dq_json_kv_421_spaces",
            '"'
            + ("C" * 61000)
            + ' \\\\\\"API_KEY\\\\\\":'
            + (" " * 421)
            + '\\\\\\"123_secret_tail\\\\\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "esc_sq_json_kv_outer_sq_425_spaces",
            "'"
            + ("C" * 61000)
            + " \\'API_KEY\\':"
            + (" " * 425)
            + "\\'123_secret_tail\\'"
            + (" B" * 2100)
            + "'\n",
        ),
        (
            "esc2_sq_json_kv_outer_sq_421_spaces",
            "'"
            + ("C" * 61000)
            + " \\\\\\'API_KEY\\\\\\':"
            + (" " * 421)
            + "\\\\\\'123_secret_tail\\\\\\'"
            + (" B" * 2100)
            + "'\n",
        ),
        (
            "flag_esc_dq_429_spaces",
            '"'
            + ("C" * 61000)
            + " --api-key"
            + (" " * 429)
            + '\\"123_secret_tail\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "bearer_esc_dq_431_spaces",
            '"'
            + ("C" * 61000)
            + " Bearer"
            + (" " * 431)
            + '\\"123_secret_tail\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "bearer_esc2_dq_429_spaces",
            '"'
            + ("C" * 61000)
            + " Bearer"
            + (" " * 429)
            + '\\\\\\"123_secret_tail\\\\\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "bearer_esc_sq_outer_sq_422_spaces",
            "'"
            + ("C" * 61000)
            + " Bearer"
            + (" " * 422)
            + "\\'123_secret_tail\\'"
            + (" B" * 2100)
            + "'\n",
        ),
    ]
    for name, line in gap1_cases:
        assert "123_secret_tail" not in scrub_log_text(line), name
        out = _assert_all_follow_streams_scrub(line, expect_present="B B")
        assert "123_secret_tail" not in out, name

    # Reviewer Minor: has_valid_opening_quote_bs parity for bs=4 before \\\" / \\\'
    assert has_valid_opening_quote_bs('\\\\\\\\\\\\\\"k', 4, '\\\\\\"')
    assert has_valid_opening_quote_bs("\\\\\\\\\\\\\\'k", 4, "\\\\\\'")
    assert not has_valid_opening_quote_bs('\\\\\\\\\\"k', 2, '\\\\\\"')
    for outer_q in ('"', ""):
        bs7_line = (
            outer_q
            + ("C" * 61425)
            + ' \\\\\\\\\\\\\\"API_KEY\\\\\\"'
            + (" " * 160)
            + ': \\\\\\"secret_tail\\\\\\"'
            + (" B" * 2100)
            + outer_q
            + "\n"
        )
        assert "secret_tail" not in scrub_log_text(bs7_line)
        _assert_all_follow_streams_scrub(bs7_line, expect_present="B B")

    benign_line = (
        '"'
        + ("C" * 61000)
        + ' \\"MSG\\":'
        + (" " * 425)
        + '\\"123_kept_tail\\"'
        + (" B" * 2100)
        + '"\n'
    )
    _assert_all_follow_streams_scrub(benign_line, expect_present="123_kept_tail")


def test_iter16_gap2_flag_whitespace_under_outer_quote_all_streams() -> None:
    # Gap 2: Sensitive --flag + >=257 spaces under active outer quote must enter
    # kv_expect_val (not kv), while '='-attached forms still scrub cleanly.
    flag_cases = [
        (
            "flag_sq_430_spaces",
            '"'
            + ("C" * 61000)
            + " --api-key"
            + (" " * 430)
            + "'123_secret_tail'"
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "flag_dq_431_spaces",
            "'"
            + ("C" * 61000)
            + " --api-key"
            + (" " * 431)
            + '"123_secret_tail"'
            + (" B" * 2100)
            + "'\n",
        ),
        (
            "flag_esc_dq_430_spaces",
            '"'
            + ("C" * 61000)
            + " --api-key"
            + (" " * 430)
            + '\\"secret_tail\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "flag_esc2_dq_430_spaces",
            '"'
            + ("C" * 61000)
            + " --api-key"
            + (" " * 430)
            + '\\\\\\"secret_tail\\\\\\"'
            + (" B" * 2100)
            + '"\n',
        ),
        (
            "flag_eq_esc_dq_430_spaces",
            '"'
            + ("C" * 61000)
            + " --api-key="
            + '\\"secret_tail\\"'
            + (" " * 430)
            + (" B" * 2100)
            + '"\n',
        ),
    ]
    for name, line in flag_cases:
        assert "secret_tail" not in scrub_log_text(line), name
        _assert_all_follow_streams_scrub(line, expect_present="B B")

    # Multi-fragment unclosed inner quote after --api-key + >=257 spaces and Bearer + >=257 spaces
    multi_frags = [
        '"' + ("C" * 61000) + " --api-key" + (" " * 430),
        ' \\"part1 ',
        'secret_tail\\" --max-model-len=4096"\n',
    ]
    multi_out = "".join(scrub_log_fragments(multi_frags))
    assert "part1" not in multi_out and "secret_tail" not in multi_out
    assert "--max-model-len=4096" in multi_out

    auth_multi_frags = [
        '"' + ("C" * 61000) + " Bearer" + (" " * 431),
        ' \\"tok1 ',
        'secret_tail\\" kept_tail"\n',
    ]
    auth_out = "".join(scrub_log_fragments(auth_multi_frags))
    assert "tok1" not in auth_out and "secret_tail" not in auth_out
    assert "kept_tail" in auth_out

    # O(N) scaling on 140 KiB pathological Gap 1 & Gap 2 lines (< 2.0s)
    perf_line = (
        '"'
        + ("C" * 61000)
        + " --api-key"
        + (" " * 430)
        + '\\\\\\"secret_tail\\\\\\"'
        + (" B" * 40000)
        + '"\n'
    )
    chunks = [perf_line[i : i + 65536] for i in range(0, len(perf_line), 65536)]
    t0 = time.perf_counter()
    frags = list(log_fragments(SimpleNamespace(iter_text=lambda ch=chunks: ch)))
    perf_out = "".join(scrub_log_fragments(frags))
    elapsed = time.perf_counter() - t0
    assert "secret_tail" not in perf_out
    assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
        f"Non-linear Iter 16 fragment scrub: {elapsed:.4f}s"
    )


def test_iter16_gap3_models_logs_and_download_log_options_redaction(
    tmp_path: Path,
) -> None:
    from gpustack_ctl.commands.models import handle_logs

    raw_log_options = {
        "main_worker_id": 2,
        "workers": [
            {
                "worker_id": 2,
                "worker_name": "Bearer logopt_tok_sec",
                "api_key": "logopt_raw_api_key",
                "url": "https://user:logopt_url_pass@worker.internal/v1",
                "ok_url": "https://gpu.example/v1/health",
                "restarts": [
                    {
                        "previous": False,
                        "containers": ["vllm"],
                        "sources": [
                            {
                                "id": "serve",
                                "path": "/var/log/API_KEY=logopt_path_sec",
                                "available": True,
                            }
                        ],
                    }
                ],
            }
        ],
    }

    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/v2/models/1":
            return httpx.Response(
                200,
                json={"id": 1, "name": "qwen", "replicas": 1, "ready_replicas": 1},
                request=req,
            )
        if p == "/v2/model-instances":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"id": 9, "model_id": 1, "name": "inst-9", "state": "running"}
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                request=req,
            )
        if p == "/v2/model-instances/9/log-options":
            return httpx.Response(200, json=raw_log_options, request=req)
        if p in (
            "/v2/model-instances/9/logs",
            "/v2/model-instances/9/logs/download",
        ):
            return httpx.Response(
                200,
                content=b"ready --max-model-len=4096\n",
                headers={"Content-Type": "text/plain"},
                request=req,
            )
        raise AssertionError(f"unexpected {req.method} {p}")

    client, _ = _mock_sdk_client(handler)
    try:
        ctx = SimpleNamespace(
            settings=Settings("https://gpu.example", "k"),
            client_builder=lambda _s: client,
            output="json",
            pretty=False,
        )
        logs_res = handle_logs(
            Namespace(
                model_id=1,
                name=None,
                route=None,
                resource_selector=None,
                selector_name=None,
                instance_id=None,
                worker_id=None,
                source=None,
                container=None,
                tail=10,
                offset=None,
                limit=None,
                previous=False,
                follow=False,
                grep=None,
                grep_context=0,
                download_to=None,
            ),
            ctx,
        )
        logs_opts = logs_res["data"]["log_options"]
        logs_blob = json.dumps(logs_opts)
        for sec in (
            "logopt_tok_sec",
            "logopt_raw_api_key",
            "logopt_url_pass",
            "logopt_path_sec",
        ):
            assert sec not in logs_blob, sec
        assert "api_key" not in logs_opts["workers"][0]
        assert logs_opts["workers"][0]["ok_url"] == "https://gpu.example/v1/health"
        assert logs_opts["workers"][0]["restarts"][0]["containers"] == ["vllm"]
        assert logs_opts["workers"][0]["restarts"][0]["sources"][0]["id"] == "serve"
        assert logs_opts["workers"][0]["restarts"][0]["sources"][0]["available"] is True

        dl_path = tmp_path / "inst9.log"
        dl_res, _ = download_model_logs(
            client,
            selector=ModelSelector(model_id=1),
            download_to=str(dl_path),
        )
        dl_opts = dl_res["log_options"]
        dl_blob = json.dumps(dl_opts)
        for sec in (
            "logopt_tok_sec",
            "logopt_raw_api_key",
            "logopt_url_pass",
            "logopt_path_sec",
        ):
            assert sec not in dl_blob, sec
        assert "api_key" not in dl_opts["workers"][0]
        assert dl_opts["workers"][0]["ok_url"] == "https://gpu.example/v1/health"
        assert dl_opts["workers"][0]["restarts"][0]["sources"][0]["id"] == "serve"
    finally:
        client.close()


def test_iter16_gap4_model_file_observation_redaction_and_inspection(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from gpustack_ctl.commands._models_files import (
        handle_file_reset,
        handle_files,
        handle_inspect,
    )

    secret_file_raw = {
        "id": 4,
        "source": "local_path",
        "local_path": "/models/API_KEY=mf_path_sec",
        "local_dir": "/dirs/HF_TOKEN=mf_dir_sec",
        "resolved_path": "https://u:mf_url_pass@files.internal/m",
        "resolved_paths": [
            "https://u:mf_url_pass@files.internal/m",
            "https://gpu.example/v1/health",
        ],
        "name": "API_KEY=mf_name_sec",
        "worker_id": 2,
        "worker_name": "Bearer mf_worker_tok",
        "cluster_id": 1,
        "state": "error",
        "state_message": "token=mf_state_sec",
        "ready": False,
        "api_key": "mf_field_api_key",
    }

    rec = model_file_record(secret_file_raw)
    safe = safe_model_file(secret_file_raw)
    for blob in (json.dumps(rec), json.dumps(safe)):
        for sec in (
            "mf_path_sec",
            "mf_dir_sec",
            "mf_url_pass",
            "mf_worker_tok",
            "mf_field_api_key",
        ):
            assert sec not in blob, sec
    assert "mf_name_sec" not in json.dumps(rec)
    assert "mf_state_sec" not in json.dumps(rec)
    assert "https://gpu.example/v1/health" in rec["resolved_paths"]

    safe_plain = safe_model_file(
        {
            "id": 5,
            "path": "/models/qwen-2.5",
            "resolved_path": "https://gpu.example/v1/health",
            "worker_id": 2,
            "worker_name": "worker-2",
            "state": "ready",
            "ready": True,
        }
    )
    assert safe_plain["path"] == "/models/qwen-2.5"
    assert safe_plain["resolved_path"] == "https://gpu.example/v1/health"

    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/v2/model-files" and req.url.params.get("watch") == "true":
            return httpx.Response(
                200,
                content=(
                    json.dumps({"type": "ADDED", "data": secret_file_raw}) + "\n"
                ).encode("utf-8"),
                request=req,
            )
        if p == "/v2/model-files":
            return httpx.Response(
                200,
                json={"items": [secret_file_raw], "pagination": {"totalPage": 1}},
                request=req,
            )
        if p == "/v2/model-files/4":
            return httpx.Response(200, json=secret_file_raw, request=req)
        if p == "/v2/models":
            return httpx.Response(
                200, json={"items": [], "pagination": {"totalPage": 0}}, request=req
            )
        raise AssertionError(f"unexpected {req.method} {p}")

    client, _ = _mock_sdk_client(handler)
    try:
        ctx = SimpleNamespace(
            settings=Settings("https://gpu.example", "k"),
            client_builder=lambda _s: client,
            output="json",
            pretty=False,
        )
        files_res = handle_files(
            Namespace(
                ready_only=False,
                limit=None,
                sort_by=None,
                search=None,
                worker_id=None,
                watch=False,
            ),
            ctx,
        )
        files_blob = json.dumps(files_res)
        for sec in (
            "mf_path_sec",
            "mf_dir_sec",
            "mf_url_pass",
            "mf_name_sec",
            "mf_worker_tok",
            "mf_state_sec",
        ):
            assert sec not in files_blob, sec
        assert "https://gpu.example/v1/health" in files_blob

        reset_res = handle_file_reset(
            Namespace(id=4, yes=False, dry_run=True),
            ctx,
        )
        reset_blob = json.dumps(reset_res)
        for sec in ("mf_path_sec", "mf_url_pass", "mf_worker_tok", "mf_state_sec"):
            assert sec not in reset_blob, sec

        inspect_res = handle_inspect(
            Namespace(
                candidate_id=None,
                local_path="/models/API_KEY=mf_path_sec",
                include_source_response=False,
                probe_remote=True,
            ),
            ctx,
        )
        inspect_evidence_blob = json.dumps(inspect_res["data"]["path_evidence"])
        for sec in ("mf_path_sec", "mf_url_pass", "mf_worker_tok"):
            assert sec not in inspect_evidence_blob, sec
        assert (
            inspect_res["data"]["path_evidence"]["workers"]["evidence"][0]["items"][0][
                "worker_id"
            ]
            == 2
        )

        # models files --watch stream via CLI main()
        monkeypatch.setenv("GPUSTACK_URL", "https://gpu.example")
        monkeypatch.setenv("GPUSTACK_API_KEY", "test-mgmt-key")
        monkeypatch.setattr(
            "gpustack_ctl.core.context.build_client",
            lambda _settings: client,
        )
        watch_code = main(
            [
                "models",
                "files",
                "--watch",
                "--max-events",
                "1",
                "--no-input",
                "--output",
                "jsonl",
            ]
        )
        assert watch_code == 0
        watch_out = capsys.readouterr().out
        for sec in (
            "mf_path_sec",
            "mf_dir_sec",
            "mf_url_pass",
            "mf_name_sec",
            "mf_worker_tok",
            "mf_state_sec",
            "mf_field_api_key",
        ):
            assert sec not in watch_out, sec
        assert "https://gpu.example" in watch_out
    finally:
        client.close()


def test_iter17_gap1_and_auditor_advisory_model_observation_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from gpustack_ctl.models.configuration_identity import (
        compare_configuration_revisions,
    )
    from gpustack_ctl.models.model_file_usage import summarise_file_usage
    from gpustack_ctl.models.model_logs import (
        collect_model_log_evidence,
        download_model_logs,
        get_model_logs,
    )
    from gpustack_ctl.models.model_management import delete_model, restart_model
    from gpustack_ctl.models.model_observation import (
        ModelObservation,
        build_observation_contract,
        group_route_targets,
        list_model_route_targets,
        normalize_model_list_item,
    )
    from gpustack_ctl.output.event_stream import EventStream

    secret_model = {
        "id": 1,
        "name": "m1 API_KEY=mname_sec",
        "source": "local_path",
        "local_path": "/models/API_KEY=lp_sec",
        "replicas": 1,
        "ready_replicas": 1,
        "backend": "vllm",
        "backend_parameters": ["--custom-arg", "/models/API_KEY=bp_sec"],
        "cluster_id": 1,
        "state": "not_ready",
    }
    url_secret_model = {
        "id": 2,
        "name": "https://user:url_mname_pass@host.example/m1",
        "source": "local_path",
        "local_path": "/models/qwen",
        "replicas": 1,
        "ready_replicas": 1,
        "backend": "vllm",
        "backend_parameters": ["--max-model-len", "4096"],
        "env": {"HEALTH_URL": "https://gpu.example/v1/health"},
        "cluster_id": 1,
        "state": "ready",
    }
    secret_rt = {
        "id": 3,
        "name": "rt API_KEY=rt_name_sec",
        "route_id": 7,
        "route_name": "route Bearer rt_tok_sec",
        "model_id": 1,
        "state": "active",
    }
    plain_model = {
        "id": 4,
        "name": "plain-model",
        "source": "local_path",
        "local_path": "/models/qwen-2.5",
        "replicas": 1,
        "ready_replicas": 1,
        "backend": "vllm",
        "backend_parameters": ["--max-model-len", "8192"],
        "env": {"HEALTH_URL": "https://gpu.example/v1/health"},
        "cluster_id": 1,
        "state": "ready",
    }

    # 1. Direct helpers: normalize_model_list_item, group_route_targets, build_observation_contract
    list_item = normalize_model_list_item(secret_model)
    for sec in ("mname_sec", "lp_sec", "bp_sec"):
        assert sec not in json.dumps(list_item), sec

    grouped_routes = group_route_targets([secret_rt])
    for sec in ("rt_tok_sec", "rt_name_sec"):
        assert sec not in json.dumps(grouped_routes), sec

    contract = build_observation_contract(
        secret_model, [], grouped_routes, lifecycle_state="not_ready"
    )
    contract_blob = json.dumps(contract)
    for sec in ("mname_sec", "lp_sec", "bp_sec", "rt_tok_sec", "rt_name_sec"):
        assert sec not in contract_blob, sec
    rev = contract["identity"]["configuration_revision"]
    for field in ("name", "local_path", "backend_parameters"):
        assert field not in rev["configuration"]
        assert rev["missing_field_reasons"][field] == "redacted_secret"
    assert rev["complete"] is False
    compared = compare_configuration_revisions(rev, rev)
    assert compared["status"] == "unknown"

    plain_contract = build_observation_contract(
        plain_model, [], [], lifecycle_state="ready"
    )
    plain_cfg = plain_contract["identity"]["configuration_revision"]["configuration"]
    assert plain_cfg["backend_parameters"] == ["--max-model-len", "8192"]
    assert plain_cfg["env"] == {"HEALTH_URL": "https://gpu.example/v1/health"}

    url_contract = build_observation_contract(
        url_secret_model, [], [], lifecycle_state="unknown"
    )
    assert "url_mname_pass" not in json.dumps(url_contract)
    assert url_contract["identity"]["model_name"] == "https://host.example"
    assert url_contract["identity"]["configuration_revision"]["configuration"][
        "env"
    ] == {"HEALTH_URL": "https://gpu.example/v1/health"}

    # 2. summarise_file_usage with raw models
    usage = summarise_file_usage(
        [{"id": 9, "source": "local_path", "path": "/models/qwen", "size": 100}],
        [secret_model],
    )
    assert "mname_sec" not in json.dumps(usage)

    # 3. list_model_route_targets warning reason scrubbing
    def rt_err_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v2/model-route-targets":
            return httpx.Response(
                500,
                json={"message": "route lookup err Bearer rt_err_tok"},
                request=req,
            )
        raise AssertionError(f"unexpected {req.method} {req.url.path}")

    err_client, _ = _mock_sdk_client(rt_err_handler)
    try:
        _, rt_warnings = list_model_route_targets(
            err_client, model_id=1, required=False
        )
        assert "rt_err_tok" not in json.dumps(rt_warnings)
    finally:
        err_client.close()

    # 4. Auditor advisory: ValidationError details.model_name & EventStream emit/error
    no_inst_client, _ = _mock_sdk_client(
        lambda req: httpx.Response(
            200,
            json=secret_model
            if req.url.path == "/v2/models/1"
            else {"items": [], "pagination": {"totalPage": 0}},
            request=req,
        )
    )
    try:
        for fn in (
            lambda: get_model_logs(no_inst_client, selector=ModelSelector(model_id=1)),
            lambda: collect_model_log_evidence(
                no_inst_client,
                ModelObservation(model=secret_model, instances=[], route_targets=[]),
            ),
            lambda: download_model_logs(
                no_inst_client,
                selector=ModelSelector(model_id=1),
                download_to=str(tmp_path / "dl.log"),
            ),
        ):
            with pytest.raises(ValidationError) as exc_info:
                fn()
            assert "mname_sec" not in json.dumps(exc_info.value.details)
    finally:
        no_inst_client.close()

    ev_buf = StringIO()
    ev = EventStream(
        ev_buf,
        jsonl=True,
        identity={
            "model_id": 1,
            "model_name": "m1 API_KEY=ev_id_sec",
            "url": "https://u:ev_url_pass@h/x",
            "ok_url": "https://gpu.example/v1/health",
        },
    )
    ev.emit("status", {"ok": True})
    ev.error(
        ValidationError(
            "failed Bearer ev_msg_tok",
            details={"model_name": "m1 API_KEY=ev_det_sec", "api_key": "ev_raw_k"},
        )
    )
    ev_text = ev_buf.getvalue()
    for sec in ("ev_id_sec", "ev_url_pass", "ev_msg_tok", "ev_det_sec", "ev_raw_k"):
        assert sec not in ev_text, sec
    assert "https://gpu.example/v1/health" in ev_text

    # 5. End-to-end CLI commands: models list, models status, models files, status, models delete, models restart --dry-run
    deleted_called = False

    def cli_handler(req: httpx.Request) -> httpx.Response:
        nonlocal deleted_called
        p = req.url.path
        if p == "/v2/models":
            return httpx.Response(
                200,
                json={
                    "items": [] if deleted_called else [secret_model],
                    "pagination": {"totalPage": 1, "total": 0 if deleted_called else 1},
                },
                request=req,
            )
        if p == "/v2/models/1" and req.method == "GET":
            if deleted_called:
                return httpx.Response(404, json={"message": "not found"}, request=req)
            return httpx.Response(200, json=secret_model, request=req)
        if p == "/v2/models/1" and req.method == "DELETE":
            deleted_called = True
            return httpx.Response(204, request=req)
        if p == "/v2/model-instances":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 11,
                            "model_id": 1,
                            "name": "inst API_KEY=inst_sec",
                            "state": "running",
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                request=req,
            )
        if p == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": [] if deleted_called else [secret_rt],
                    "pagination": {"totalPage": 1, "total": 0 if deleted_called else 1},
                },
                request=req,
            )
        if p == "/v2/model-files":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 5,
                            "source": "local_path",
                            "path": "/models/qwen",
                            "size": 100,
                            "ready": True,
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                request=req,
            )
        if p in ("/v2/clusters", "/v2/workers", "/v2/gpu-devices", "/v2/model-routes"):
            return httpx.Response(
                200,
                json={"items": [], "pagination": {"totalPage": 1, "total": 0}},
                request=req,
            )
        if p == "/openapi.json":
            return httpx.Response(
                200,
                json={"paths": {"/v2/models/{id}/restart": {"post": {}}}},
                request=req,
            )
        raise AssertionError(f"unexpected {req.method} {p}")

    created_clients: list[Any] = []

    def _new_cli_client(_settings: Any = None) -> Any:
        c, _ = _mock_sdk_client(cli_handler)
        created_clients.append(c)
        return c

    cli_client = _new_cli_client()
    try:
        monkeypatch.setenv("GPUSTACK_URL", "https://gpu.example")
        monkeypatch.setenv("GPUSTACK_API_KEY", "test-mgmt-key")
        monkeypatch.delenv("GPUSTACK_PROFILE", raising=False)
        monkeypatch.setattr(
            "gpustack_ctl.core.context.build_client",
            _new_cli_client,
        )

        for argv in (
            ["models", "list", "--output", "json"],
            ["models", "status", "--id", "1", "--output", "json"],
            ["models", "files", "--output", "json"],
            ["status", "--output", "json"],
        ):
            rc = main(argv)
            assert rc == 0, argv
            out = capsys.readouterr().out
            for sec in (
                "mname_sec",
                "lp_sec",
                "bp_sec",
                "rt_tok_sec",
                "rt_name_sec",
                "inst_sec",
            ):
                assert sec not in out, (argv, sec)

        restart_preview, _ = restart_model(
            cli_client,
            selector=ModelSelector(model_id=1),
            wait_timeout_seconds=10.0,
            wait_interval_seconds=1.0,
            dry_run=True,
        )
        assert "mname_sec" not in json.dumps(restart_preview)

        del_res, _ = delete_model(cli_client, selector=ModelSelector(model_id=1))
        del_blob = json.dumps(del_res)
        for sec in ("mname_sec", "rt_tok_sec", "rt_name_sec", "inst_sec"):
            assert sec not in del_blob, sec
    finally:
        for c in created_clients:
            c.close()


def test_iter17_gap2_yaml_linear_flow_and_recursion_error_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from gpustack_ctl.core.structured_input import parse_yaml_text

    t0 = time.perf_counter()
    parsed = parse_yaml_text("items: [\n" + ("  1,\n" * 5000) + "]\n")
    elapsed = time.perf_counter() - t0
    assert len(parsed["items"]) == 5000
    assert elapsed < _LINEAR_TIME_BUDGET_SECONDS, (
        f"Quadratic multiline flow regression: {elapsed:.4f}s"
    )

    nested = tmp_path / "deep.yaml"
    nested.write_text(
        "\n".join((" " * i) + f"k{i}:" for i in range(1200)) + "\n",
        encoding="utf-8",
    )
    nested.chmod(0o644)

    monkeypatch.setenv("GPUSTACK_URL", "https://gpu.example")
    monkeypatch.setenv("GPUSTACK_API_KEY", "test-mgmt-key")
    monkeypatch.delenv("GPUSTACK_PROFILE", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))

    code = main(["deploy", "evaluate", "-f", str(nested), "--output", "json"])
    assert code == 2
    err = json.loads(capsys.readouterr().out)["errors"][0]
    assert err["code"] == "validation_error"
    assert err["details"]["reason"] == "yaml_parse_error"


def test_iter18_finding1_wait_progress_jsonl_and_event_stream_redaction(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from gpustack_ctl.deploy.wait_progress import build_wait_progress_entry
    from gpustack_ctl.models.observation_output import WaitProgress

    secret_model = {
        "id": 1,
        "name": "m1 API_KEY=mname_sec",
        "cluster_id": 2,
        "replicas": 1,
        "ready_replicas": 1,
        "state": "running",
    }
    entry = build_wait_progress_entry(
        attempt=1,
        elapsed_seconds=0.5,
        next_check_seconds=None,
        model=secret_model,
        expected_replicas=1,
        model_ready=True,
        route_ready=True,
        route_lookup_observed=True,
        route_info={"ready_target_count": 1},
    )
    assert "mname_sec" not in json.dumps(entry)
    assert entry["identity"]["model_name"] == "m1 API_KEY=[REDACTED]"

    plain_url_entry = build_wait_progress_entry(
        attempt=1,
        elapsed_seconds=0.5,
        next_check_seconds=None,
        model={"id": 2, "name": "https://gpu.example/v1/health"},
        expected_replicas=1,
        model_ready=True,
        route_ready=True,
        route_lookup_observed=True,
        route_info={},
    )
    assert plain_url_entry["identity"]["model_name"] == "https://gpu.example/v1/health"

    cred_url_entry = build_wait_progress_entry(
        attempt=1,
        elapsed_seconds=0.5,
        next_check_seconds=None,
        model={"id": 3, "name": "https://u:mname_pass@gpu.example/m"},
        expected_replicas=1,
        model_ready=True,
        route_ready=True,
        route_lookup_observed=True,
        route_info={},
    )
    assert "mname_pass" not in json.dumps(cred_url_entry)
    assert cred_url_entry["identity"]["model_name"] == "[REDACTED_URL]"

    # Defense-in-depth when raw unredacted entry is passed to WaitProgress / EventStream
    wp_buf = StringIO()
    with WaitProgress("jsonl", pretty=False, stream=wp_buf) as wp:
        wp(
            {
                "phase": "starting",
                "elapsed_seconds": 1.0,
                "ready_replicas": 0,
                "expected_replicas": 1,
                "identity": {
                    "model_id": 1,
                    "model_name": "m1 API_KEY=raw_wp_sec",
                    "ok_url": "https://gpu.example/v1/health",
                },
            }
        )
    wp_text = wp_buf.getvalue()
    assert "raw_wp_sec" not in wp_text
    assert "https://gpu.example/v1/health" in wp_text
    wp_event = json.loads(wp_text.splitlines()[0])
    assert wp_event["identity"]["model_name"] == "m1 API_KEY=[REDACTED]"
    assert wp_event["data"]["identity"]["model_name"] == "m1 API_KEY=[REDACTED]"

    ev_buf = StringIO()
    ev = EventStream(ev_buf, jsonl=True)
    ev.emit(
        "progress",
        {
            "phase": "starting",
            "identity": {"model_id": 1, "model_name": "m1 Bearer es_prog_sec"},
        },
    )
    ev.emit(
        "status",
        {
            "ok": True,
            "identity": {"model_id": 1, "model_name": "m1 API_KEY=es_stat_sec"},
        },
    )
    ev_text = ev_buf.getvalue()
    assert "es_prog_sec" not in ev_text
    assert "es_stat_sec" not in ev_text

    # End-to-end CLI models wait --progress jsonl
    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/v2/models/1":
            return httpx.Response(200, json=secret_model, request=req)
        if p == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 10,
                            "route_id": 5,
                            "route_name": "m1 Bearer rt_cli_sec",
                            "model_id": 1,
                            "state": "active",
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                request=req,
            )
        raise AssertionError(f"unexpected {req.method} {p}")

    client, _ = _mock_sdk_client(handler)
    try:
        monkeypatch.setenv("GPUSTACK_URL", "https://gpu.example")
        monkeypatch.setenv("GPUSTACK_API_KEY", "test-mgmt-key")
        monkeypatch.delenv("GPUSTACK_PROFILE", raising=False)
        monkeypatch.setattr("gpustack_ctl.core.context.build_client", lambda _s: client)
        rc = main(
            [
                "models",
                "wait",
                "--id",
                "1",
                "--wait-timeout",
                "5",
                "--wait-interval",
                "0.001",
                "--progress",
                "jsonl",
                "--no-input",
                "--output",
                "json",
            ]
        )
        assert rc == 0
        captured = capsys.readouterr()
        assert "mname_sec" not in captured.out
        assert "mname_sec" not in captured.err
        assert "rt_cli_sec" not in captured.out
        assert "rt_cli_sec" not in captured.err
        stderr_events = [json.loads(line) for line in captured.err.splitlines()]
        assert stderr_events
        assert (
            stderr_events[0]["data"]["identity"]["model_name"]
            == "m1 API_KEY=[REDACTED]"
        )
    finally:
        client.close()


def test_iter18_finding2_normalize_model_info_and_readiness_sibling_redaction() -> None:
    from gpustack_ctl.deploy.deployment_readiness import (
        _empty_route_info,
        build_wait_observation_contract,
        normalize_model_info,
    )

    info_secret = normalize_model_info(
        {"id": 1, "name": "m1 API_KEY=mname_sec"}, fallback_name=None
    )
    assert "mname_sec" not in json.dumps(info_secret)
    assert info_secret["name"] == "m1 API_KEY=[REDACTED]"

    info_fallback = normalize_model_info(
        {"id": 1, "name": None}, fallback_name="fb Bearer fb_sec"
    )
    assert "fb_sec" not in json.dumps(info_fallback)
    assert info_fallback["name"] == "fb [REDACTED_CREDENTIAL]"

    info_plain_url = normalize_model_info(
        {"id": 1, "name": "https://gpu.example/v1/health"}, fallback_name=None
    )
    assert info_plain_url["name"] == "https://gpu.example/v1/health"

    info_cred_url = normalize_model_info(
        {"id": 1, "name": "https://u:pw_sec@gpu.example/v1"}, fallback_name=None
    )
    assert "pw_sec" not in json.dumps(info_cred_url)
    assert info_cred_url["name"] == "[REDACTED_URL]"

    contract = build_wait_observation_contract(
        {"id": 1, "name": "m1 API_KEY=mname_sec", "cluster_id": 2},
        {"name": "rt Bearer rt_sec", "route_id": 9},
        {"completed": True},
        progress=[],
    )
    contract_blob = json.dumps(contract)
    assert "mname_sec" not in contract_blob
    assert "rt_sec" not in contract_blob

    empty_rt = _empty_route_info("rt API_KEY=empty_rt_sec")
    assert "empty_rt_sec" not in json.dumps(empty_rt)


def test_iter18_gap1_yaml_trailing_content_rejected_across_all_root_nodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from gpustack_ctl.core.structured_input import YAMLParseError, parse_yaml_text

    for bad_yaml in (
        "{\n  a: 1\n}\nb: 2\n",
        "{cluster_id: 1}\n\tbad_tab: true\n",
        "[1]\na: 1\na: 2\n",
        "- 1\nextra: 2\n",
        "|\n  block\nextra: 2\n",
        ">\n  folded\nextra: 2\n",
        '"ok"\n!!python/object:os.system [ls]\n',
        "hello\nextra: 2\n",
    ):
        with pytest.raises(YAMLParseError):
            parse_yaml_text(bad_yaml)

    # Trailing blank lines, comments, and document end marker remain valid
    assert parse_yaml_text("{\n  a: 1\n}\n# trailing comment\n\n") == {"a": 1}
    assert parse_yaml_text("[1, 2]\n# ok\n...\n") == [1, 2]
    assert parse_yaml_text("|\n  block\n\n# trailing comment\n") == "block\n"

    def forbid_http(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Unexpected HTTP request to {request.url.path}")

    monkeypatch.setenv("GPUSTACK_URL", "https://gpu.example")
    monkeypatch.setenv("GPUSTACK_API_KEY", "test-mgmt-key")
    monkeypatch.delenv("GPUSTACK_PROFILE", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setattr(
        "gpustack_ctl.core.context.build_client",
        lambda _s: _mock_sdk_client(forbid_http)[0],
    )

    eval_extra_trailing = tmp_path / "eval_extra_trailing.yaml"
    eval_extra_trailing.write_text(
        '{\n  "cluster_id": 1,\n  "model_specs": [{"source": "huggingface", "huggingface_repo_id": "Qwen/Qwen3-8B"}]\n}\ncompletely_invalid_extra_key: : : [\n',
        encoding="utf-8",
    )
    eval_extra_trailing.chmod(0o644)
    c_code = main(
        [
            "deploy",
            "evaluate",
            "-f",
            str(eval_extra_trailing),
            "--output",
            "json",
        ]
    )
    assert c_code == 2
    c_err = json.loads(capsys.readouterr().out)["errors"][0]
    assert c_err["details"]["reason"] == "yaml_parse_error"

    eval_trailing = tmp_path / "eval_trailing.yaml"
    eval_trailing.write_text(
        '{\n  "cluster_id": 1,\n  "model_specs": [{"source": "huggingface", "huggingface_repo_id": "Qwen/Qwen3-8B"}]\n}\n\tbad_tab_trailing: 1\n',
        encoding="utf-8",
    )
    eval_trailing.chmod(0o644)
    e_code = main(["deploy", "evaluate", "-f", str(eval_trailing), "--output", "json"])
    assert e_code == 2
    e_err = json.loads(capsys.readouterr().out)["errors"][0]
    assert e_err["details"]["reason"] == "yaml_parse_error"


def test_iter18_gap2_and_advisory1_summarise_file_usage_direct_raw_redaction() -> None:
    from gpustack_ctl.models.model_file_usage import summarise_file_usage

    annotated = summarise_file_usage(
        [
            {
                "id": 1,
                "source": "huggingface",
                "huggingface_repo_id": "org/API_KEY=raw_file_sec",
                "path": "/cache/API_KEY=raw_path_sec",
                "local_path": "/models/API_KEY=raw_lp_sec",
                "resolved_paths": ["/models/token=raw_rp_sec"],
                "name": "file Bearer raw_name_sec",
                "worker_name": "w1 token=raw_worker_sec",
                "state_message": "err Bearer raw_sm_sec",
                "size": 100,
            },
            {
                "id": 2,
                "source": "local_path",
                "path": "/models/qwen-2.5",
                "resolved_path": "https://gpu.example/v1/health",
                "size": 200,
            },
        ],
        [
            {
                "id": 2,
                "name": "m API_KEY=raw_m_sec",
                "source": "huggingface",
                "huggingface_repo_id": "org/API_KEY=raw_file_sec",
                "replicas": 1,
                "ready_replicas": 1,
            }
        ],
    )
    blob = json.dumps(annotated)
    for secret in (
        "raw_file_sec",
        "raw_path_sec",
        "raw_lp_sec",
        "raw_rp_sec",
        "raw_name_sec",
        "raw_worker_sec",
        "raw_sm_sec",
        "raw_m_sec",
    ):
        assert secret not in blob, secret
    assert annotated[1]["path"] == "/models/qwen-2.5"
    assert annotated[1]["resolved_path"] == "https://gpu.example/v1/health"


def test_iter19_finding1_and_gap1_build_deployment_identity_cli_redaction_and_disk_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.unit.configuration_support import RUNTIME_METADATA, RUNTIME_PARAMETERS
    from tests.unit.rollout_support import Service

    class SecretRouteService(Service):
        def __init__(self) -> None:
            super().__init__()
            self.route_name = "rt API_KEY=bdi_rt_sec"
            self.effective_name = "eff_org Bearer bdi_eff_sec/rt API_KEY=bdi_rt_sec"
            self.model["name"] = "https://gpu.example/v1/health"
            self.targets[0]["route_name"] = self.route_name
            self.inference_models_sent: list[Any] = []

        def handler(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/chat/completions":
                body = json.loads(request.content.decode("utf-8"))
                self.inference_models_sent.append(body.get("model"))
                if body.get("stream"):
                    sse = (
                        'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n'
                        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                        'data: {"choices":[],"usage":{"completion_tokens":2}}\n\n'
                        "data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200,
                        text=sse,
                        headers={"content-type": "text/event-stream"},
                        request=request,
                    )
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"message": {"content": "OK"}, "finish_reason": "stop"}
                        ],
                        "usage": {"completion_tokens": 2},
                    },
                    request=request,
                )
            if request.url.path == "/v2/model-routes/7":
                return httpx.Response(
                    200,
                    json={
                        "id": 7,
                        "name": self.route_name,
                        "effective_name": self.effective_name,
                        "ready_targets": int(bool(self.instances)),
                        "targets": 1,
                        "categories": ["llm"],
                        "created_at": self.model["created_at"],
                        "updated_at": self.model["updated_at"],
                    },
                    request=request,
                )
            if request.url.path == "/v2/model-routes":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 7,
                                "name": self.route_name,
                                "effective_name": self.effective_name,
                                "ready_targets": int(bool(self.instances)),
                                "targets": 1,
                                "categories": ["llm"],
                                "created_at": self.model["created_at"],
                                "updated_at": self.model["updated_at"],
                            }
                        ],
                        "pagination": {
                            "page": 1,
                            "perPage": 100,
                            "total": 1,
                            "totalPage": 1,
                        },
                    },
                    request=request,
                )
            return super().handler(request)

    service = SecretRouteService()
    monkeypatch.setenv("GPUSTACK_URL", "https://gpu.example")
    monkeypatch.setenv("GPUSTACK_API_KEY", "management-test")
    monkeypatch.delenv("GPUSTACK_PROFILE", raising=False)
    monkeypatch.delenv("GPUSTACK_ORGANIZATION_ID", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setattr(
        "gpustack_ctl.core.context.build_client", lambda _s: service.client
    )

    key_file = tmp_path / "inf.key"
    key_file.write_text("scoped-test\n", encoding="utf-8")
    key_file.chmod(0o600)
    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("hello\n", encoding="utf-8")
    prompts_file.chmod(0o600)

    def run_cli(*argv: str) -> dict[str, Any]:
        rc = main([*argv, "--output", "json"])
        captured = capsys.readouterr()
        assert rc == 0, captured.out + captured.err
        assert "bdi_rt_sec" not in captured.out + captured.err
        assert "bdi_eff_sec" not in captured.out + captured.err
        payload = json.loads(captured.out)
        target = payload.get("meta", {}).get("follow_up", {}).get("target", {})
        assert "bdi_rt_sec" not in json.dumps(target)
        assert "bdi_eff_sec" not in json.dumps(target)
        return payload

    # 1. Baseline snapshot (preserves raw route/effective names in 0600 file for correlation)
    snap_path = tmp_path / "snap.json"
    snap_out = run_cli(
        "models",
        "snapshot",
        "create",
        "--route",
        service.route_name,
        "--save-to",
        str(snap_path),
    )
    assert (snap_path.stat().st_mode & 0o777) == 0o600
    assert (
        json.loads(snap_path.read_text(encoding="utf-8"))["identity"]["route_name"]
        == service.route_name
    )
    assert (
        snap_out["data"]["snapshot"]["identity"]["model_name"]
        == "https://gpu.example/v1/health"
    )

    # 2. models runtime observe
    obs_res = tmp_path / "obs_res.json"
    obs_out = run_cli(
        "models",
        "runtime",
        "observe",
        "--snapshot-file",
        str(snap_path),
        "--result-file",
        str(obs_res),
    )
    assert (obs_res.stat().st_mode & 0o777) == 0o600
    assert obs_out["data"]["identity"]["route_name"] == "rt API_KEY=[REDACTED]"
    assert "[REDACTED_CREDENTIAL]" in obs_out["data"]["identity"]["effective_name"]
    assert "API_KEY=[REDACTED]" in obs_out["data"]["identity"]["effective_name"]
    assert obs_out["data"]["identity"]["model_name"] == "https://gpu.example/v1/health"
    assert "--max-model-len=262144" in json.dumps(obs_out)

    # 3. models benchmark --trials
    trials_res = tmp_path / "trials_res.json"
    trials_out = run_cli(
        "models",
        "benchmark",
        "--snapshot-file",
        str(snap_path),
        "--trials",
        "2",
        "--prompts-file",
        str(prompts_file),
        "--api-key-file",
        str(key_file),
        "--result-file",
        str(trials_res),
        "--timeout",
        "5",
    )
    assert (trials_res.stat().st_mode & 0o777) == 0o600
    assert trials_out["data"]["identity"]["route_name"] == "rt API_KEY=[REDACTED]"
    assert trials_out["data"]["trials"][0]["benchmark"]["credential_evidence"]

    # 4. Change plan + apply for rollout + runtime verify
    plan_path = tmp_path / "change_plan.json"
    run_cli(
        "deploy",
        "plan",
        "--model-id",
        "10",
        "--route-id",
        "7",
        "--change-json",
        json.dumps(
            {
                "backend_parameters": [
                    "--max-model-len=131072",
                    *RUNTIME_PARAMETERS[1:],
                ],
                "meta": {**RUNTIME_METADATA, "max_model_len": 131072},
            }
        ),
        "--save-to",
        str(plan_path),
    )
    receipt_path = tmp_path / "apply_receipt.json"
    run_cli(
        "deploy",
        "apply",
        "--plan-file",
        str(plan_path),
        "--confirm",
        "--result-file",
        str(receipt_path),
    )

    # 5. models rollout plan / status / apply
    rollout_path = tmp_path / "rollout.json"
    rollout_plan_out = run_cli(
        "models",
        "rollout",
        "plan",
        "--plan-file",
        str(plan_path),
        "--apply-result-file",
        str(receipt_path),
        "--save-to",
        str(rollout_path),
    )
    assert (rollout_path.stat().st_mode & 0o777) == 0o600
    assert (
        json.loads(rollout_path.read_text(encoding="utf-8"))["spec"]["identity"][
            "route_name"
        ]
        == service.route_name
    )
    assert (
        rollout_plan_out["data"]["rollout"]["spec"]["identity"]["route_name"]
        == "rt API_KEY=[REDACTED]"
    )

    rollout_status_out = run_cli(
        "models", "rollout", "status", "--rollout-file", str(rollout_path)
    )
    assert (
        "[REDACTED_CREDENTIAL]"
        in rollout_status_out["data"]["rollout"]["spec"]["identity"]["effective_name"]
    )

    rollout_apply_out = run_cli(
        "models",
        "rollout",
        "apply",
        "--rollout-file",
        str(rollout_path),
        "--confirm",
        "--allow-downtime",
        "--api-key-file",
        str(key_file),
        "--wait-timeout",
        "5",
        "--wait-interval",
        "0.005",
    )
    assert (
        rollout_apply_out["data"]["identity"]["route_name"] == "rt API_KEY=[REDACTED]"
    )
    assert service.effective_name in service.inference_models_sent

    # 6. models runtime verify
    verify_res = tmp_path / "verify_res.json"
    verify_out = run_cli(
        "models",
        "runtime",
        "verify",
        "--plan-file",
        str(plan_path),
        "--apply-result-file",
        str(receipt_path),
        "--rollout-file",
        str(rollout_path),
        "--api-key-file",
        str(key_file),
        "--result-file",
        str(verify_res),
        "--wait-timeout",
        "5",
        "--wait-interval",
        "0.005",
    )
    assert (verify_res.stat().st_mode & 0o777) == 0o600
    assert verify_out["data"]["runtime_success"] is True
    assert verify_out["data"]["identity"]["route_name"] == "rt API_KEY=[REDACTED]"

    # 7. models restore-plan + apply + models restore-verify
    restore_plan_path = tmp_path / "restore_plan.json"
    run_cli(
        "models",
        "restore-plan",
        "--snapshot-file",
        str(snap_path),
        "--save-to",
        str(restore_plan_path),
    )
    restore_receipt_path = tmp_path / "restore_receipt.json"
    run_cli(
        "deploy",
        "apply",
        "--plan-file",
        str(restore_plan_path),
        "--confirm",
        "--result-file",
        str(restore_receipt_path),
    )

    restore_rollout_path = tmp_path / "restore_rollout.json"
    run_cli(
        "models",
        "rollout",
        "plan",
        "--plan-file",
        str(restore_plan_path),
        "--apply-result-file",
        str(restore_receipt_path),
        "--purpose",
        "recovery",
        "--snapshot-file",
        str(snap_path),
        "--save-to",
        str(restore_rollout_path),
    )
    run_cli(
        "models",
        "rollout",
        "apply",
        "--rollout-file",
        str(restore_rollout_path),
        "--confirm",
        "--allow-downtime",
        "--wait-timeout",
        "5",
        "--wait-interval",
        "0.005",
    )

    restore_res = tmp_path / "restore_res.json"
    restore_verify_out = run_cli(
        "models",
        "restore-verify",
        "--plan-file",
        str(restore_plan_path),
        "--apply-result-file",
        str(restore_receipt_path),
        "--rollout-file",
        str(restore_rollout_path),
        "--api-key-file",
        str(key_file),
        "--result-file",
        str(restore_res),
        "--wait-timeout",
        "5",
        "--wait-interval",
        "0.005",
    )
    assert (restore_res.stat().st_mode & 0o777) == 0o600
    assert restore_verify_out["data"]["restore_success"] is True
    assert (
        restore_verify_out["data"]["identity"]["route_name"] == "rt API_KEY=[REDACTED]"
    )
    assert "[REDACTED_CREDENTIAL]" in restore_verify_out["data"]["smoke"]["model"]


def test_iter19_gap2_smoke_benchmark_api_keys_and_sibling_summary_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sent_models: list[Any] = []

    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            sent_models.append(body.get("model"))
            if body.get("stream"):
                sse = (
                    'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n'
                    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                    'data: {"choices":[],"usage":{"completion_tokens":2}}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    text=sse,
                    headers={"content-type": "text/event-stream"},
                    request=req,
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ],
                    "usage": {"completion_tokens": 2},
                },
                request=req,
            )
        if p == "/v2/model-routes":
            routes = [
                {
                    "id": 10,
                    "name": "rt API_KEY=smk_rt_sec",
                    "effective_name": "eff Bearer smk_eff_sec",
                    "ready_targets": 1,
                    "targets": 1,
                    "categories": ["llm"],
                },
                {
                    "id": 11,
                    "name": "https://gpu.example/v1/health",
                    "effective_name": "https://gpu.example/v1/health",
                    "ready_targets": 1,
                    "targets": 1,
                    "categories": ["llm"],
                },
            ]
            return httpx.Response(
                200,
                json={
                    "items": routes,
                    "pagination": {"page": 1, "total": 2, "totalPage": 1},
                },
                request=req,
            )
        if p == "/v2/model-routes/10":
            return httpx.Response(
                200,
                json={
                    "id": 10,
                    "name": "rt API_KEY=smk_rt_sec",
                    "effective_name": "eff Bearer smk_eff_sec",
                    "ready_targets": 1,
                    "targets": 1,
                    "categories": ["llm"],
                },
                request=req,
            )
        if p == "/v2/model-routes/11":
            return httpx.Response(
                200,
                json={
                    "id": 11,
                    "name": "https://gpu.example/v1/health",
                    "effective_name": "https://gpu.example/v1/health",
                    "ready_targets": 1,
                    "targets": 1,
                    "categories": ["llm"],
                },
                request=req,
            )
        if p == "/v2/model-routes/10/access":
            return httpx.Response(
                200,
                json={"access_policy": "authed", "items": []},
                request=req,
            )
        if p == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 8, "model_id": 1, "route_id": 10, "weight": 100}],
                    "pagination": {"page": 1, "total": 1, "totalPage": 1},
                },
                request=req,
            )
        if p == "/v2/models/1":
            return httpx.Response(
                200,
                json={
                    "id": 1,
                    "name": "m1",
                    "cluster_id": 1,
                    "backend": "vLLM",
                    "backend_version": "0.8.0",
                    "backend_parameters": ["--max-model-len=4096"],
                    "replicas": 1,
                    "ready_replicas": 1,
                },
                request=req,
            )
        if p == "/openapi.json":
            return httpx.Response(
                200, json={"openapi": "3.1.0", "paths": {}}, request=req
            )
        if p == "/v2/api-keys" and req.method == "POST":
            body = json.loads(req.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"id": 99, **body, "value": "gpustack_test_key"},
                request=req,
            )
        if p == "/v2/api-keys/99" and req.method == "GET":
            return httpx.Response(
                200,
                json={
                    "id": 99,
                    "name": "k API_KEY=ak_live_sec",
                    "allowed_endpoints": ["/v2/*"],
                    "allowed_model_names": [],
                },
                request=req,
            )
        if p == "/v2/routes" and req.method == "POST":
            body = json.loads(req.content.decode("utf-8"))
            return httpx.Response(200, json={"id": 50, **body}, request=req)
        if p == "/v2/routes/50" and req.method == "GET":
            return httpx.Response(
                200, json={"id": 50, "name": "rt Bearer rt_sum_sec"}, request=req
            )
        raise AssertionError(f"Unexpected {req.method} {p}")

    client, _ = _mock_sdk_client(handler)
    real_close = client.close
    client.close = lambda: None
    client.inference_client_factory = lambda: httpx.AsyncClient(
        base_url="https://gpu.example", transport=httpx.MockTransport(handler)
    )
    try:
        monkeypatch.setenv("GPUSTACK_URL", "https://gpu.example")
        monkeypatch.setenv("GPUSTACK_API_KEY", "test-mgmt-key")
        monkeypatch.delenv("GPUSTACK_PROFILE", raising=False)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
        monkeypatch.setattr("gpustack_ctl.core.context.build_client", lambda _s: client)

        key_file = tmp_path / "inf.key"
        key_file.write_text("scoped-test\n", encoding="utf-8")
        key_file.chmod(0o600)
        prompts_file = tmp_path / "prompts.txt"
        prompts_file.write_text("hello\n", encoding="utf-8")
        prompts_file.chmod(0o600)

        def invoke_ok(*argv: str, secrets: tuple[str, ...]) -> dict[str, Any]:
            rc = main([*argv, "--output", "json"])
            captured = capsys.readouterr()
            assert rc == 0, captured.out + captured.err
            for secret in secrets:
                assert secret not in captured.out + captured.err, secret
            return json.loads(captured.out)

        # 1. models smoke (secret route + plain URL route)
        smoke_out = invoke_ok(
            "models",
            "smoke",
            "--route",
            "rt API_KEY=smk_rt_sec",
            "--api-key-file",
            str(key_file),
            secrets=("smk_rt_sec", "smk_eff_sec"),
        )
        assert smoke_out["data"]["route"]["route_name"] == "rt API_KEY=[REDACTED]"
        assert (
            smoke_out["data"]["route"]["effective_model_name"]
            == "eff [REDACTED_CREDENTIAL]"
        )
        assert smoke_out["data"]["model"] == "eff [REDACTED_CREDENTIAL]"
        assert smoke_out["data"]["credential_source"] == "file"
        assert "eff Bearer smk_eff_sec" in sent_models

        plain_smoke = invoke_ok(
            "models",
            "smoke",
            "--route",
            "https://gpu.example/v1/health",
            "--api-key-file",
            str(key_file),
            secrets=("smk_rt_sec",),
        )
        assert (
            plain_smoke["data"]["route"]["route_name"]
            == "https://gpu.example/v1/health"
        )
        assert "https://gpu.example/v1/health" in plain_smoke["summary"]

        # 2. models benchmark (single-route)
        bm_out = invoke_ok(
            "models",
            "benchmark",
            "--route",
            "rt API_KEY=smk_rt_sec",
            "--prompts-file",
            str(prompts_file),
            "--api-key-file",
            str(key_file),
            "--iterations",
            "1",
            secrets=("smk_rt_sec", "smk_eff_sec"),
        )
        assert bm_out["data"]["route"]["route_name"] == "rt API_KEY=[REDACTED]"
        assert bm_out["data"]["credential_source"] == "file"
        assert bm_out["data"]["credential_evidence"]

        # 3. api-keys create --dry-run and live create
        ak_dry = invoke_ok(
            "api-keys",
            "create",
            "--name",
            "k API_KEY=ak_dry_sec",
            "--scope",
            "management",
            "--dry-run",
            secrets=("ak_dry_sec",),
        )
        assert "ak_dry_sec" not in ak_dry["summary"]
        ak_live = invoke_ok(
            "api-keys",
            "create",
            "--name",
            "k API_KEY=ak_live_sec",
            "--scope",
            "management",
            "--yes",
            secrets=("ak_live_sec",),
        )
        assert "ak_live_sec" not in ak_live["summary"]

        # 4. Sibling commands summary redaction
        access_out = invoke_ok(
            "access",
            "show",
            "--route",
            "rt API_KEY=smk_rt_sec",
            secrets=("smk_rt_sec", "smk_eff_sec"),
        )
        assert "API_KEY=[REDACTED]" in access_out["summary"]
        invoke_ok(
            "routes",
            "create",
            "--name",
            "rt-plain",
            "--dry-run",
            secrets=("smk_rt_sec",),
        )

        cfg_dir = tmp_path / "cfg" / "gpustackctl"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg_file = cfg_dir / "config.toml"
        cfg_file.write_text(
            'default_profile = "prof.demo"\n\n[profiles."prof.demo"]\nurl = "https://gpu.example"\n',
            encoding="utf-8",
        )
        cfg_file.chmod(0o600)
        invoke_ok(
            "config",
            "delete",
            "prof.demo",
            "--dry-run",
            secrets=("cfg_sec",),
        )
        rc_cfg = main(
            [
                "config",
                "delete",
                "prof API_KEY=cfg_sec",
                "--dry-run",
                "--output",
                "json",
            ]
        )
        cap_cfg = capsys.readouterr()
        assert rc_cfg == 3
        assert "cfg_sec" not in cap_cfg.out + cap_cfg.err
    finally:
        real_close()


def test_iter20_gap1_clean_and_tainted_configuration_projection_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.unit.rollout_support import Service

    class ProjectionProbeService(Service):
        def __init__(self, route_name: str, effective_name: str) -> None:
            super().__init__()
            self.route_name = route_name
            self.effective_name = effective_name
            self.model["env"] = {"OMP_NUM_THREADS": "1"}
            self.model["name"] = "clean-model"
            self.targets[0]["route_name"] = self.route_name

        def handler(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/chat/completions":
                body = json.loads(request.content.decode("utf-8"))
                if body.get("stream"):
                    sse = (
                        'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n'
                        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                        'data: {"choices":[],"usage":{"completion_tokens":2}}\n\n'
                        "data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200,
                        text=sse,
                        headers={"content-type": "text/event-stream"},
                        request=request,
                    )
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"message": {"content": "OK"}, "finish_reason": "stop"}
                        ],
                        "usage": {"completion_tokens": 2},
                    },
                    request=request,
                )
            if request.url.path == "/v2/model-routes/7":
                return httpx.Response(
                    200,
                    json={
                        "id": 7,
                        "name": self.route_name,
                        "effective_name": self.effective_name,
                        "ready_targets": 1,
                        "targets": 1,
                        "categories": ["llm"],
                        "created_at": self.model["created_at"],
                        "updated_at": self.model["updated_at"],
                    },
                    request=request,
                )
            if request.url.path == "/v2/model-routes":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 7,
                                "name": self.route_name,
                                "effective_name": self.effective_name,
                                "ready_targets": 1,
                                "targets": 1,
                                "categories": ["llm"],
                                "created_at": self.model["created_at"],
                                "updated_at": self.model["updated_at"],
                            }
                        ],
                        "pagination": {
                            "page": 1,
                            "perPage": 100,
                            "total": 1,
                            "totalPage": 1,
                        },
                    },
                    request=request,
                )
            return super().handler(request)

    monkeypatch.setenv("GPUSTACK_URL", "https://gpu.example")
    monkeypatch.setenv("GPUSTACK_API_KEY", "mgmt")
    monkeypatch.delenv("GPUSTACK_PROFILE", raising=False)
    monkeypatch.delenv("GPUSTACK_ORGANIZATION_ID", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))

    key_file = tmp_path / "inf.key"
    key_file.write_text("scoped-test\n", encoding="utf-8")
    key_file.chmod(0o600)
    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("hello\n", encoding="utf-8")
    prompts_file.chmod(0o600)

    def run_json(*argv: str) -> dict[str, Any]:
        rc = main([*argv, "--output", "json"])
        captured = capsys.readouterr()
        assert rc == 0, captured.out + captured.err
        return json.loads(captured.out)

    # 1. Clean envelope: configuration_values_projected must NOT be set,
    # while meta.follow_up.authorization and configuration_sources.api_key remain intact.
    clean_service = ProjectionProbeService("clean-route", "team/clean-route")
    monkeypatch.setattr(
        "gpustack_ctl.core.context.build_client", lambda _s: clean_service.client
    )
    snap_path = tmp_path / "clean_snap.json"
    for args in (
        (
            "models",
            "snapshot",
            "create",
            "--route",
            "clean-route",
            "--save-to",
            str(snap_path),
        ),
        ("models", "runtime", "observe", "--snapshot-file", str(snap_path)),
        (
            "models",
            "benchmark",
            "--route",
            "clean-route",
            "--prompts-file",
            str(prompts_file),
            "--api-key-file",
            str(key_file),
            "--iterations",
            "1",
        ),
        (
            "models",
            "benchmark",
            "--snapshot-file",
            str(snap_path),
            "--trials",
            "2",
            "--prompts-file",
            str(prompts_file),
            "--api-key-file",
            str(key_file),
            "--timeout",
            "5",
        ),
    ):
        out = run_json(*args)
        meta = out["meta"]
        assert "configuration_values_projected" not in meta, (args[:3], meta)
        assert meta["follow_up"]["authorization"] == "not_granted", args[:3]
        assert (
            meta["environment"]["configuration_sources"]["api_key"]
            == "environment:GPUSTACK_API_KEY"
        ), args[:3]

    # 2. Tainted route name: scrubs data, summary, and meta.follow_up.target,
    # sets meta.configuration_values_projected = True, and preserves provenance keys.
    tainted_service = ProjectionProbeService(
        "rt API_KEY=iter20_tainted_sec", "team/rt API_KEY=iter20_tainted_sec"
    )
    monkeypatch.setattr(
        "gpustack_ctl.core.context.build_client", lambda _s: tainted_service.client
    )
    tainted_snap = tmp_path / "tainted_snap.json"
    tainted_snap_out = run_json(
        "models",
        "snapshot",
        "create",
        "--route",
        "rt API_KEY=iter20_tainted_sec",
        "--save-to",
        str(tainted_snap),
    )
    tainted_obs_out = run_json(
        "models", "runtime", "observe", "--snapshot-file", str(tainted_snap)
    )
    tainted_bm_out = run_json(
        "models",
        "benchmark",
        "--route",
        "rt API_KEY=iter20_tainted_sec",
        "--prompts-file",
        str(prompts_file),
        "--api-key-file",
        str(key_file),
        "--iterations",
        "1",
    )
    for out in (tainted_snap_out, tainted_obs_out, tainted_bm_out):
        assert "iter20_tainted_sec" not in json.dumps(out)
        assert out["meta"]["configuration_values_projected"] is True
        assert out["meta"]["follow_up"]["authorization"] == "not_granted"
        assert (
            out["meta"]["environment"]["configuration_sources"]["api_key"]
            == "environment:GPUSTACK_API_KEY"
        )
    assert (
        tainted_obs_out["meta"]["follow_up"]["target"]["route_name"]
        == "rt API_KEY=[REDACTED]"
    )
    assert tainted_bm_out["data"]["route"]["route_name"] == "rt API_KEY=[REDACTED]"


def test_iter21_logs_preflight_follow_and_grep_parity(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify models logs rejects invalid --follow/--grep/--grep-context at preflight."""
    from gpustack_ctl.commands.models import handle_logs as models_handle_logs
    from gpustack_ctl.core.errors import ArgumentError
    from gpustack_ctl.models.log_filter import validate_grep

    with pytest.raises(ValidationError):
        validate_grep("[", 0)

    # 1. Direct handler invocations must reject before client_builder / HTTP calls.
    no_client_ctx = SimpleNamespace(
        settings=Settings("https://gpu.example", "k"),
        output="json",
        pretty=False,
        client_builder=lambda _s: (_ for _ in ()).throw(
            AssertionError("client_builder should not be called")
        ),
    )

    def _models_ns(**overrides: Any) -> Namespace:
        base: dict[str, Any] = {
            "model_id": 1,
            "name": None,
            "route": None,
            "resource_selector": None,
            "selector_name": None,
            "instance_id": None,
            "worker_id": None,
            "source": None,
            "container": None,
            "tail": None,
            "offset": None,
            "limit": None,
            "previous": False,
            "follow": False,
            "grep": None,
            "grep_context": 0,
            "download_to": None,
            "log_events": EventStream(StringIO(), jsonl=True),
        }
        base.update(overrides)
        return Namespace(**base)

    with pytest.raises(ArgumentError) as err_follow_ctx:
        models_handle_logs(_models_ns(follow=True, grep_context=2), no_client_ctx)
    assert err_follow_ctx.value.details["reason"] == "grep_follow_incompatible"

    with pytest.raises(ArgumentError) as err_follow_grep:
        models_handle_logs(_models_ns(follow=True, grep="err"), no_client_ctx)
    assert err_follow_grep.value.details["reason"] == "grep_follow_incompatible"

    with pytest.raises(ValidationError):
        models_handle_logs(_models_ns(follow=False, grep="["), no_client_ctx)

    with pytest.raises(ValidationError):
        models_handle_logs(
            _models_ns(follow=False, grep=None, grep_context=2), no_client_ctx
        )

    with pytest.raises(ValidationError):
        models_handle_logs(_models_ns(follow=False, grep="   "), no_client_ctx)

    # Preserve existing models_handle_logs exception types for --previous and --offset.
    with pytest.raises(ValidationError) as err_prev:
        models_handle_logs(_models_ns(follow=True, previous=True), no_client_ctx)
    assert err_prev.value.details["reason"] == "previous_follow_incompatible"

    with pytest.raises(ArgumentError) as err_range:
        models_handle_logs(_models_ns(follow=True, offset=0), no_client_ctx)
    assert err_range.value.details["reason"] == "conflicting_log_range_options"

    # 2. Full CLI invocations fail before create_context and before HTTP requests.
    for argv in (
        [
            "models",
            "logs",
            "--id",
            "1",
            "--follow",
            "--grep-context",
            "2",
            "--output",
            "json",
        ],
        ["models", "logs", "--id", "1", "--grep", "[", "--output", "json"],
        ["models", "logs", "--id", "1", "--grep-context", "2", "--output", "json"],
    ):
        with patch("gpustack_ctl.cli.create_context") as mock_create_ctx:
            rc = main(argv)
        captured = capsys.readouterr()
        assert rc == 2, (argv, captured.out, captured.err)
        mock_create_ctx.assert_not_called()

    # 3. Full CLI invocations with configured mock client send 0 HTTP requests and return expected errors.
    seen_requests: list[httpx.Request] = []

    def _reject_http(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(500, json={"message": "unexpected"}, request=request)

    mock_client, _ = _mock_sdk_client(_reject_http)
    try:
        monkeypatch.setenv("GPUSTACK_URL", "https://gpu.example")
        monkeypatch.setenv("GPUSTACK_API_KEY", "test-key")
        monkeypatch.setattr(
            "gpustack_ctl.core.context.build_client", lambda _s: mock_client
        )

        cmd_prefix = ["models", "logs", "--id", "1"]
        seen_requests.clear()
        rc_follow = main(
            [*cmd_prefix, "--follow", "--grep-context", "2", "--output", "json"]
        )
        out_follow = capsys.readouterr().out
        assert rc_follow == 2, (cmd_prefix, out_follow)
        assert seen_requests == [], (cmd_prefix, seen_requests)
        first_event = json.loads(out_follow.strip().splitlines()[0])
        assert first_event["type"] == "error"
        assert first_event["data"]["details"]["reason"] == "grep_follow_incompatible"

        for bad_grep in (
            ["--grep", "["],
            ["--grep-context", "2"],
            ["--grep", "  "],
        ):
            seen_requests.clear()
            rc_grep = main([*cmd_prefix, *bad_grep, "--output", "json"])
            out_grep = capsys.readouterr().out
            assert rc_grep == 2, (cmd_prefix, bad_grep, out_grep)
            assert seen_requests == [], (cmd_prefix, bad_grep, seen_requests)
            payload = json.loads(out_grep)
            assert payload["ok"] is False
            assert payload["errors"][0]["code"] == "validation_error"
    finally:
        mock_client.close()
