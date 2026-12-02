"""Unit tests for Track B1-B5 pretty rendering, diffs, tables, follow-ups, and config check UX."""

from __future__ import annotations

import json
import os
import shlex
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings, save_config_profile
from gpustack_ctl.core.errors import ArgumentError, ConfigError
from gpustack_ctl.core.exit_codes import ExitCode
from gpustack_ctl.deploy.launch_output import write_launch_plan_review
from gpustack_ctl.deploy.planner.contracts import (
    compute_plan_hash,
    extract_plan_document,
)
from gpustack_ctl.models.configuration_snapshot import load_snapshot, validate_snapshot
from gpustack_ctl.output import emit, render_error, render_success
from gpustack_ctl.output.follow_up import follow_up_scope
from gpustack_ctl.output.rendering import (
    display_width,
    use_ansi_color,
    write_key_values,
    write_table,
)
from gpustack_ctl.runtime.rollout_store import load_rollout_record
from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.configuration_support import RUNTIME_METADATA, RUNTIME_PARAMETERS
from tests.unit.deployment_cli_support import AssessedDeploymentService

pytestmark = pytest.mark.slow


class _FakeTTY(StringIO):
    def __init__(self, *, columns: int = 80) -> None:
        super().__init__()
        self.columns = columns

    def isatty(self) -> bool:
        return True


def _render_pretty(payload: dict, *, stream: StringIO | None = None) -> str:
    target = StringIO() if stream is None else stream
    emit(payload, pretty=True, stream=target)
    return target.getvalue()


def test_deploy_plan_model_change_pretty_renders_clean_diff_and_sections() -> None:
    plan_data = {
        "plan_version": 3,
        "change_plan_version": 1,
        "plan_kind": "model_change",
        "plan_id": "plan-1a2b3c4d5e6f",
        "plan_hash": "1a2b3c4d5e6f" * 5 + "1a2b",
        "status": "ready",
        "expires_at": "2026-11-22T12:00:00+00:00",
        "target_identity": {
            "server_url": "https://gpustack.example.com",
            "model_id": 10,
            "model_name": "qwen3-8b",
            "route_id": 20,
            "route_name": "qwen3-8b",
            "effective_name": "team-a/qwen3-8b",
            "cluster_id": 1,
        },
        "configuration_before": {
            "replicas": 1,
            "backend": "vLLM",
            "backend_parameters": ["--max-model-len=8192", "--enforce-eager"],
            "meta": {"max_model_len": 8192, "owner": "ml-platform"},
        },
        "configuration_after": {
            "replicas": 2,
            "backend": "vLLM",
            "backend_parameters": [
                "--max-model-len=32768",
                "--gpu-memory-utilization=0.92",
            ],
            "meta": {
                "max_model_len": 32768,
                "owner": "ml-platform",
                "tier": "latency",
            },
        },
        "changes": {
            "replicas": 2,
            "backend_parameters": [
                "--max-model-len=32768",
                "--gpu-memory-utilization=0.92",
            ],
            "meta": {
                "max_model_len": 32768,
                "owner": "ml-platform",
                "tier": "latency",
            },
        },
        "change_effect": {
            "version": 1,
            "category": "engine_activation",
            "changed_fields": ["backend_parameters", "meta", "replicas"],
            "instance_replacement_required": True,
            "runtime_evidence_required": True,
            "verification_scope": "vllm",
        },
        "change_impact": {
            "model_id": 10,
            "targets": [{"id": 301, "route_id": 20, "model_id": 10, "weight": 100}],
            "routes": [
                {
                    "id": 20,
                    "name": "qwen3-8b",
                    "effective_name": "team-a/qwen3-8b",
                }
            ],
        },
        "follow_up": {
            "route_attribution": "single_model_observed",
            "instance_replacement": "requires_rollout",
            "candidate_verification": "preflight_observed",
            "runtime_verification": {
                "status": "requires_observation",
                "unsupported_fields": [],
                "scope": "vllm",
            },
            "recovery": "requires_baseline_and_fresh_plan",
            "runtime_before": {
                "status": "matched",
                "instances": [{"generation": {"id": 99, "blob": "x" * 600}}],
            },
        },
    }
    payload = render_success(
        summary="Generated existing-model change plan plan-1a2b3c4d5e6f.",
        data=plan_data,
        meta={
            "command": "gpustackctl deploy plan",
            "plan_file": "/tmp/change-plan.json",
            "suggested_commands": [
                "gpustackctl deploy apply -f /tmp/change-plan.json --confirm"
            ],
        },
    )
    rendered = _render_pretty(payload)

    assert "Reviewed change:" in rendered
    assert (
        "- change_summary: replicas, backend_parameters, meta; removed 2 collection entries"
        in rendered
    )
    assert "Target identity:" in rendered
    assert "- model_id: 10" in rendered
    assert "- model_name: qwen3-8b" in rendered
    assert "- route_id: 20" in rendered
    assert "- effective_name: team-a/qwen3-8b" in rendered
    assert "- cluster_id: 1" in rendered
    assert "Changes:" in rendered
    assert "- replicas: 1 -> 2" in rendered
    assert "- backend_parameters: replaced (2 entries), 2 removed, 2 added" in rendered
    assert "    removed: --max-model-len=8192" in rendered
    assert "    removed: --enforce-eager" in rendered
    assert "    added: --max-model-len=32768" in rendered
    assert "    added: --gpu-memory-utilization=0.92" in rendered
    assert "- meta: replaced (3 entries), 1 added, 1 updated" in rendered
    assert "    added: tier=latency" in rendered
    assert "    max_model_len: 8192 -> 32768" in rendered
    assert "Change impact:" in rendered
    assert "- change_effect: engine_activation" in rendered
    assert "- affected_routes: team-a/qwen3-8b (id=20)" in rendered
    assert "Follow-up:" in rendered
    assert "- instance_replacement: requires_rollout" in rendered
    assert "- candidate_verification: preflight_observed" in rendered
    assert "runtime_before" not in rendered
    assert "Next actions:" in rendered
    assert (
        "- [write] gpustackctl deploy apply -f /tmp/change-plan.json --confirm"
        in rendered
    )
    assert all(len(line) < 160 for line in rendered.splitlines())


def test_write_server_plan_review_formats_nested_deployment_fields_multiline() -> None:
    plan = {
        "plan_kind": "deployment",
        "plan_version": 1,
        "plan_id": "plan-deploy-01",
        "plan_hash": "ab" * 32,
        "status": "ready",
        "expires_at": "2026-11-22T12:00:00+00:00",
        "environment": {
            "url": "https://gpustack.example.com",
            "organization_id": "7",
        },
        "evaluation": {
            "request": {
                "cluster_id": 1,
                "model_specs": [
                    {
                        "source": "huggingface",
                        "huggingface_repo_id": "Qwen/Qwen3-32B",
                        "backend": "vLLM",
                        "backend_parameters": [
                            f"--param-{index}=value-{index}" for index in range(12)
                        ],
                    }
                ],
            },
            "result": {
                "compatible": True,
                "resource_claim": {"ram": 34359738368, "vram": 68719476736},
                "scheduling_messages": ["Fits on worker-01"],
            },
            "freshness": {
                "requested_at": "2026-11-22T10:00:00+00:00",
                "received_at": "2026-11-22T10:00:01+00:00",
            },
            "context": {"effective_tenant": "org-7"},
        },
        "default_changes": [
            {"field": "replicas", "action": "defaulted", "proposed": 1},
            {
                "field": "placement_strategy",
                "action": "defaulted",
                "proposed": "spread",
            },
        ],
        "reviewed_spec": {
            "name": "qwen3-32b",
            "source": "huggingface",
            "huggingface_repo_id": "Qwen/Qwen3-32B",
            "backend": "vLLM",
            "replicas": 1,
            "backend_parameters": [
                f"--param-{index}=value-{index}" for index in range(12)
            ],
            "env": {"OMP_NUM_THREADS": "4", "VLLM_LOGGING_LEVEL": "INFO"},
            "gpu_selector": {"gpu_ids": ["worker-01:cuda:0", "worker-01:cuda:1"]},
        },
        "blockers": [],
    }
    snapshot_before = deepcopy(plan)

    pretty_text = _render_pretty(
        {
            "ok": True,
            "data": plan,
            "meta": {
                "command": "gpustackctl deploy plan",
                "plan_file": "/tmp/deploy-plan.json",
            },
        }
    )
    launch_stream = StringIO()
    write_launch_plan_review(plan, stream=launch_stream)
    launch_text = launch_stream.getvalue()

    assert plan == snapshot_before
    for required in (
        "Server-assessed deployment; not a reservation or performance ranking.",
        "Plan:",
        "Submitted assessment:",
        "Server result:",
        "Freshness and scope:",
        "Proposed additions / explicit conflicts:",
        "Exact reviewed specification:",
        "OMP_NUM_THREADS: 4",
        "- --param-11=value-11",
    ):
        assert required in pretty_text
        assert required in launch_text
    assert "Apply requires --confirm." in pretty_text
    assert "Choose action 1 to confirm an available plan." in launch_text
    assert all(len(line) < 140 for line in pretty_text.splitlines())


def test_benchmark_and_trials_pretty_render_aligned_metrics_without_json_dumps() -> (
    None
):
    benchmark_payload = {
        "ok": True,
        "summary": "Benchmark completed for route demo: 8/8 measurements succeeded.",
        "data": {
            "run_status": "completed",
            "benchmark_success": True,
            "termination_reason": "completed",
            "counts": {
                "planned": 8,
                "sent": 8,
                "succeeded": 8,
                "failed": 0,
                "cancelled": 0,
                "warmup_sent": 1,
                "truncated": 0,
            },
            "metrics": {
                "success_rate": 1.0,
                "truncation_rate": 0.125,
                "overall_output_tokens_per_second": 128.456,
                "ttft_seconds": {
                    "count": 8,
                    "unit": "seconds",
                    "p50": 0.084,
                    "p90": 0.112,
                    "p99": 0.129,
                },
                "generation_ttft_seconds": {
                    "count": 8,
                    "unit": "seconds",
                    "p50": 0.145,
                    "p90": 0.190,
                    "p99": 0.210,
                },
                "latency_seconds": {
                    "count": 8,
                    "unit": "seconds",
                    "p50": 0.612,
                    "p90": 0.744,
                    "p99": 0.801,
                },
                "request_output_tokens_per_second": {
                    "count": 8,
                    "unit": "tokens/second",
                    "p50": 52.35,
                    "p90": 58.10,
                    "p99": 60.05,
                },
            },
            "result_file": "/tmp/bench.json",
            "remote_consumption_unknown": False,
        },
        "meta": {"command": "gpustackctl models benchmark"},
    }
    tty = _FakeTTY(columns=80)
    with patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False):
        bench_text = _render_pretty(benchmark_payload, stream=tty)

    assert "Run result:" in bench_text
    assert "- succeeded: 8" in bench_text
    assert "- result_file: /tmp/bench.json" in bench_text
    assert "Metrics:" in bench_text
    for metric_name in (
        "ttft_seconds",
        "generation_ttft_seconds",
        "latency_seconds",
        "request_output_tokens_per_second",
    ):
        assert metric_name in bench_text
    assert "0.084" in bench_text
    assert "52.35" in bench_text
    assert "- overall_output_tokens_per_second: 128.46 tokens/second" in bench_text
    assert "- success_rate: 100.0%" in bench_text
    assert "- truncation_rate: 12.5%" in bench_text

    trials_payload = {
        "ok": True,
        "summary": "Repeated trials completed; attribution is not a performance improvement claim.",
        "data": {
            "result_version": "trials-v2",
            "trial_id": "trial-abc",
            "trial_success": False,
            "measurement_valid": True,
            "outcomes": {
                "planned": 8,
                "succeeded": 7,
                "failed": 1,
                "success_rate": 0.875,
            },
            "metric_scope": {
                "latency": "successful_requests_only",
                "success_rate": "all_measurement_requests",
            },
            "attribution": "verified_single_target",
            "inference_requests": 10,
            "remote_consumption_unknown": False,
            "elapsed_seconds": 6.4321,
            "trials": [
                {
                    "ordinal": 0,
                    "benchmark": {
                        "counts": {"planned": 4, "succeeded": 4, "failed": 0},
                        "metrics": {
                            "success_rate": 1.0,
                            "ttft_seconds": {"p50": 0.080},
                            "latency_seconds": {"p50": 0.500, "p99": 0.620},
                            "overall_output_tokens_per_second": 90.0,
                        },
                    },
                },
                {
                    "ordinal": 1,
                    "benchmark": {
                        "counts": {"planned": 4, "succeeded": 3, "failed": 1},
                        "metrics": {
                            "success_rate": 0.75,
                            "ttft_seconds": {"p50": 0.100},
                            "latency_seconds": {"p50": 0.600, "p99": 0.740},
                            "overall_output_tokens_per_second": 80.0,
                        },
                    },
                },
            ],
            "comparison": {
                "status": "inconclusive",
                "reasons": ["background_load_uncontrolled", "cache_state_uncontrolled"],
            },
        },
        "meta": {"command": "gpustackctl models benchmark"},
    }
    trials_text = _render_pretty(trials_payload)
    assert (
        "- outcomes: planned=8, succeeded=7, failed=1, success_rate=87.5%"
        in trials_text
    )
    assert (
        "- metric_scope: latency=successful_requests_only, success_rate=all_measurement_requests"
        in trials_text
    )
    assert "- elapsed_seconds: 6.43s" in trials_text
    assert "Trial metrics:" in trials_text
    assert "#1" in trials_text and "4/4" in trials_text
    assert "#2" in trials_text and "3/4" in trials_text
    assert "- mean_ttft_p50: 0.090s" in trials_text
    assert "- mean_latency_p50: 0.550s" in trials_text
    assert "- mean_output_tokens_per_second: 85.00 tokens/second" in trials_text
    assert (
        "Comparison:\n- status: inconclusive\n- reasons: background_load_uncontrolled, cache_state_uncontrolled\n"
        in trials_text
    )
    assert '{"' not in trials_text
    assert '["' not in trials_text


def test_follow_up_preserved_across_pretty_renderers_without_apply_duplication() -> (
    None
):
    apply_payload = render_success(
        summary="Applied plan plan-1.",
        data={
            "plan_id": "plan-1",
            "phase": "complete",
            "request_outcome": "succeeded",
            "next_actions": [
                {
                    "action": "runtime_verify",
                    "command": "gpustackctl models runtime verify -f /tmp/receipt.json",
                }
            ],
        },
        meta={
            "command": "gpustackctl deploy apply",
            "result_file": "/tmp/receipt.json",
            "suggested_commands": ["gpustackctl models status --id 10"],
        },
    )
    apply_text = _render_pretty(apply_payload)
    assert (
        "Next (runtime_verify): gpustackctl models runtime verify -f /tmp/receipt.json"
        in apply_text
    )
    assert apply_text.count("models runtime verify") == 1
    assert "Next actions:" in apply_text
    assert "- [read] gpustackctl models status --id 10" in apply_text

    arg_err = render_error(
        ArgumentError(
            "Missing required option --cluster-id.",
            details={
                "usage": "usage: gpustackctl deploy plan [OPTIONS]",
                "help_command": "gpustackctl deploy plan --help",
            },
        ),
        meta={"command": "gpustackctl deploy plan"},
    )
    assert arg_err["meta"]["follow_up"]["actions"] == [
        {
            "command": "gpustackctl deploy plan --help",
            "effect": "read",
            "source": "errors[0].details.help_command",
        }
    ]
    err_text = _render_pretty(arg_err)
    assert "- [read] gpustackctl deploy plan --help" in err_text
    assert "  help_command:" not in err_text

    unknown_help = render_error(
        ArgumentError(
            "Unknown command.",
            details={"help_command": "gpustackctl nonexistent-subcmd --help"},
        )
    )
    assert unknown_help["meta"]["follow_up"]["actions"] == []


def test_staging_commands_emit_follow_up_without_polluting_validated_files(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path) as (_, cli, _):
        snap_res = cli("models", "snapshot", "create", "demo")
        snap_path = snap_res["data"]["snapshot_file"]
        loaded_snap = load_snapshot(snap_path)
        validate_snapshot(loaded_snap)
        assert [a["command"] for a in snap_res["meta"]["follow_up"]["actions"]] == [
            f"gpustackctl models snapshot show {shlex.quote(snap_path)}"
        ]
        snap_pretty = _render_pretty(snap_res)
        assert "Next actions:" in snap_pretty
        assert f"models snapshot show {shlex.quote(snap_path)}" in snap_pretty

        change_file = save(
            tmp_path / "changes.json",
            {
                "backend_parameters": [
                    "--max-model-len=131072",
                    *RUNTIME_PARAMETERS[1:],
                ],
                "meta": {**RUNTIME_METADATA, "max_model_len": 131072},
            },
        )
        plan_res = cli(
            "deploy", "plan", "--baseline-snapshot", snap_path, "-f", change_file
        )
        plan_path = plan_res["meta"]["plan_file"]
        saved_plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
        assert "suggested_commands" not in saved_plan
        assert compute_plan_hash(saved_plan) == saved_plan["plan_hash"]
        assert [a["command"] for a in plan_res["meta"]["follow_up"]["actions"]] == [
            f"gpustackctl deploy apply -f {shlex.quote(plan_path)} --confirm"
        ]
        plan_pretty = _render_pretty(plan_res)
        assert f"deploy apply -f {shlex.quote(plan_path)} --confirm" in plan_pretty

        applied = cli("deploy", "apply", "-f", plan_path, "--confirm")
        receipt_path = applied["meta"]["result_file"]

        rollout_res = cli("models", "rollout", "plan", "-f", receipt_path)
        journal_path = rollout_res["data"]["rollout_file"]
        loaded_journal = load_rollout_record(journal_path)
        assert loaded_journal["phase"] == "planned"
        assert [a["command"] for a in rollout_res["meta"]["follow_up"]["actions"]] == [
            f"gpustackctl models rollout apply -f {shlex.quote(journal_path)} --confirm"
        ]
        rollout_pretty = _render_pretty(rollout_res)
        assert (
            f"models rollout apply -f {shlex.quote(journal_path)} --confirm"
            in rollout_pretty
        )

        restore_res = cli("models", "restore-plan", "-f", snap_path)
        restore_path = restore_res["data"]["plan_file"]
        saved_restore = json.loads(Path(restore_path).read_text(encoding="utf-8"))
        assert compute_plan_hash(saved_restore) == saved_restore["plan_hash"]
        assert [a["command"] for a in restore_res["meta"]["follow_up"]["actions"]] == [
            f"gpustackctl deploy apply -f {shlex.quote(restore_path)} --confirm"
        ]
        restore_pretty = _render_pretty(restore_res)
        assert (
            f"deploy apply -f {shlex.quote(restore_path)} --confirm" in restore_pretty
        )

    with http_cli(tmp_path, AssessedDeploymentService()) as (_, cli, _):
        deploy_plan_res = cli(
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--cluster-id",
            "1",
            "--backend",
            "vllm",
        )
        deploy_plan_path = deploy_plan_res["meta"]["plan_file"]
        extracted = extract_plan_document(
            json.loads(Path(deploy_plan_path).read_text(encoding="utf-8"))
        )
        assert compute_plan_hash(extracted) == extracted["plan_hash"]
        assert [
            a["command"] for a in deploy_plan_res["meta"]["follow_up"]["actions"]
        ] == [f"gpustackctl deploy apply -f {shlex.quote(deploy_plan_path)} --confirm"]


def test_access_create_and_show_pretty_render_api_key_and_client_examples() -> None:
    create_payload = {
        "ok": True,
        "summary": "Generated access info for route qwen-main.",
        "data": {
            "route": {
                "name": "qwen-main",
                "id": 401,
                "effective_name": "team-a/qwen-main",
                "access_policy": "authed",
                "ready_targets": 1,
            },
            "access": {
                "access_url": "https://gpustack.example.com/v1",
                "model": "team-a/qwen-main",
                "scope": ["inference"],
                "api_key": "gsk_created_once_secret",
            },
            "api_key": {
                "id": 501,
                "name": "gpustack-route-qwen-main",
                "scope": ["inference"],
                "allowed_model_names": ["team-a/qwen-main"],
                "expires_at": None,
                "value": "gsk_created_once_secret",
            },
            "snippets": {
                "openai": {
                    "base_url": "https://gpustack.example.com/v1",
                    "api_key": "gsk_created_once_secret",
                    "model": "team-a/qwen-main",
                },
                "openclaw": {
                    "api_base_url": "https://gpustack.example.com/v1",
                    "api_key": "gsk_created_once_secret",
                    "model_id": "team-a/qwen-main",
                },
            },
        },
        "meta": {"command": "gpustackctl access create"},
    }
    created_text = _render_pretty(create_payload)
    assert "Route:" in created_text
    assert "Access:" in created_text
    assert "API key:" in created_text
    assert "- id: 501" in created_text
    assert "- name: gpustack-route-qwen-main" in created_text
    assert "- scope: inference" in created_text
    assert "- allowed_model_names: team-a/qwen-main" in created_text
    assert "- expires_at: never" in created_text
    assert "- value: gsk_created_once_secret" in created_text
    assert "Store this secret securely; it cannot be retrieved later." in created_text
    assert "Snippets:" in created_text
    assert "Client examples:" in created_text
    assert "export OPENAI_BASE_URL=https://gpustack.example.com/v1" in created_text
    assert "export OPENAI_API_KEY=gsk_created_once_secret" in created_text
    curl_line = next(
        line.strip()
        for line in created_text.splitlines()
        if line.strip().startswith("curl ")
    )
    curl_tokens = shlex.split(curl_line)
    assert curl_tokens[0] == "curl"
    assert "https://gpustack.example.com/v1/chat/completions" in curl_tokens
    body_json = json.loads(curl_tokens[curl_tokens.index("-d") + 1])
    assert body_json["model"] == "team-a/qwen-main"

    show_payload = {
        "ok": True,
        "summary": "Generated access info for route qwen-main.",
        "data": {
            "route": {"name": "qwen-main", "id": 401, "effective_name": "qwen-main"},
            "access": {
                "access_url": "https://gpustack.example.com/v1",
                "model": "qwen-main",
                "scope": ["inference"],
                "api_key": None,
            },
            "snippets": {
                "openai": {
                    "base_url": "https://gpustack.example.com/v1",
                    "model": "qwen-main",
                },
                "openclaw": {
                    "api_base_url": "https://gpustack.example.com/v1",
                    "model_id": "qwen-main",
                },
            },
        },
        "warnings": [
            {
                "code": "api_key_value_unavailable",
                "message": "Raw API key values are only available when created.",
            }
        ],
        "meta": {"command": "gpustackctl access show"},
    }
    show_text = _render_pretty(show_payload)
    assert "API key:" not in show_text
    assert "- api_key: not included" in show_text
    assert "export OPENAI_API_KEY='<YOUR_API_KEY>'" in show_text
    assert "[api_key_value_unavailable]" in show_text


def test_config_check_pretty_renderer_healthy_and_failed_cli(tmp_path: Path) -> None:
    config_path = tmp_path / "gpustackctl" / "config.toml"
    save_config_profile(
        profile="prod",
        settings=Settings(
            gpustack_url="https://gpustack.example.com",
            gpustack_api_key="gsk-never-display-secret",
            gpustack_organization_id="9",
        ),
        path=config_path,
    )

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"info": {"version": "2.3.1"}, "paths": {}})
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "c1"}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        raise AssertionError(request.url.path)

    http = httpx.Client(
        base_url="https://gpustack.example.com/v2",
        transport=httpx.MockTransport(ok_handler),
    )
    mock_client = SimpleNamespace(
        base_url="https://gpustack.example.com",
        http_client=SimpleNamespace(get_httpx_client=lambda: http),
        close=http.close,
    )

    stdout, stderr = StringIO(), StringIO()
    with (
        patch.dict(os.environ, {"XDG_CONFIG_HOME": str(tmp_path)}, clear=True),
        patch("gpustack_ctl.core.context.build_client", return_value=mock_client),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ):
        exit_code = main(["--profile", "prod", "config", "check", "--pretty"])
    assert exit_code == int(ExitCode.OK)
    assert stderr.getvalue() == ""
    out_text = stdout.getvalue()
    assert "Configuration and GPUStack management connectivity verified." in out_text
    assert "Profile:" in out_text
    assert "- healthy: true" in out_text
    assert "- selected: prod" in out_text
    assert "- url: https://gpustack.example.com" in out_text
    assert "- api_key_configured: true" in out_text
    assert "- read_only: true" in out_text
    assert "- inference_request_count: 0" in out_text
    assert "Checks:" in out_text
    assert "CHECK" in out_text and "STATUS" in out_text and "DETAIL" in out_text
    for check_name in (
        "config_file",
        "tls_and_proxy",
        "server_openapi",
        "management_auth",
    ):
        assert check_name in out_text
    assert "2.3.1" in out_text
    assert "gsk-never-display-secret" not in out_text

    # Unhealthy error path renders error message, Profile, Checks table, and Next actions.
    with follow_up_scope(("gpustackctl", "--profile", "prod")):
        failed_err = ConfigError(
            "Missing required connection setting GPUSTACK_API_KEY.",
            details={
                "reason": "missing_api_key",
                "suggested_commands": [
                    "gpustackctl configure",
                    "gpustackctl config get",
                ],
            },
        )
        failed_err.data = {
            "healthy": False,
            "read_only": True,
            "inference_request_count": 0,
            "profile": {
                "selected": "prod",
                "url": "https://gpustack.example.com",
                "organization_id": None,
                "api_key_configured": False,
                "sources": {"url": "profile:prod", "api_key": "unset"},
            },
            "checks": [
                {
                    "name": "config_file",
                    "status": "ok",
                    "detail": "Loaded profile prod.",
                },
                {
                    "name": "tls_and_proxy",
                    "status": "ok",
                    "detail": "System trust store.",
                },
                {
                    "name": "server_openapi",
                    "status": "skipped",
                    "detail": "Key missing.",
                },
                {
                    "name": "management_auth",
                    "status": "failed",
                    "detail": "Missing GPUSTACK_API_KEY.",
                },
            ],
        }
        failed_payload = render_error(
            failed_err, meta={"command": "gpustackctl config check"}
        )

    failed_text = _render_pretty(failed_payload)
    assert "error: Missing required connection setting GPUSTACK_API_KEY." in failed_text
    assert "Profile:" in failed_text
    assert "- healthy: false" in failed_text
    assert "Checks:" in failed_text
    assert "management_auth" in failed_text and "failed" in failed_text
    assert "Next actions:" in failed_text
    assert "- [write] gpustackctl --profile prod configure" in failed_text
    assert "- [read] gpustackctl --profile prod config get" in failed_text


def test_deploy_evaluate_pretty_renders_single_multi_and_blocked_payloads() -> None:
    single_payload = render_success(
        summary="Server assessment: compatible; no deployment was created.",
        data={
            "status": "compatible",
            "cluster_name": "prod-cluster",
            "phase": "complete",
            "request_outcome": "succeeded",
            "evaluation_requests": 1,
            "deployment_mutation": False,
            "inference_requests": 0,
            "remote_execution_unknown": False,
            "request": {
                "cluster_id": 7,
                "model_specs": [
                    {"source": "huggingface", "huggingface_repo_id": "Qwen/Qwen3-8B"}
                ],
            },
            "result": {
                "compatible": True,
                "compatibility_messages": ["Fits on cluster 7"],
                "scheduling_messages": ["Worker gpu-1 has 48 GiB free"],
                "resource_claim": {"ram": 8 * 1024**3, "vram": 16 * 1024**3},
                "role_resource_demands_by_cluster_id": {
                    "7": [
                        {
                            "role": "prefill",
                            "replicas": 1,
                            "placeable": 1,
                            "ram": 4 * 1024**3,
                            "vram": 16 * 1024**3,
                        }
                    ]
                },
            },
            "next": ["gpustackctl deploy plan -f spec.json"],
        },
        meta={"command": "gpustackctl deploy evaluate"},
    )
    single_text = _render_pretty(single_payload)
    assert "Assessment:" in single_text
    assert "- verdict: compatible" in single_text
    assert "- compatible: true" in single_text
    assert "- cluster_id: 7" in single_text
    assert "- cluster_name: prod-cluster" in single_text
    assert "Resource demand:" in single_text
    assert "8.0 GiB" in single_text and "16.0 GiB" in single_text
    assert "Role resource demands:" in single_text
    assert "prefill" in single_text
    assert "Next:\n- gpustackctl deploy plan -f spec.json" in single_text
    assert "Next actions:" not in single_text
    assert '{"' not in single_text

    multi_blocked_payload = {
        "ok": True,
        "summary": "Server assessment across 2 model specs: partial.",
        "data": {
            "status": "partial",
            "spec_count": 2,
            "compatible_count": 1,
            "incompatible_count": 1,
            "error_count": 0,
            "evaluation": {
                "request": {"cluster_id": 2},
                "result": {
                    "compatible": False,
                    "reason": "insufficient_vram",
                },
            },
            "results": [
                {
                    "compatible": True,
                    "error": False,
                    "resource_claim": {"ram": 4 * 1024**3, "vram": 8 * 1024**3},
                    "compatibility_messages": ["Fits"],
                },
                {
                    "compatible": False,
                    "error": False,
                    "resource_claim": {"ram": 16 * 1024**3, "vram": 80 * 1024**3},
                    "compatibility_messages": ["Insufficient VRAM"],
                },
            ],
            "blockers": [
                {"code": "insufficient_vram", "message": "Spec #2 needs 80 GiB VRAM."}
            ],
        },
        "meta": {"command": "gpustackctl deploy evaluate"},
    }
    multi_text = _render_pretty(multi_blocked_payload)
    assert "- verdict: partial" in multi_text
    assert "- reason: insufficient_vram" in multi_text
    assert "- cluster_id: 2" in multi_text
    assert "Per-spec results:" in multi_text
    assert "#1" in multi_text and "compatible" in multi_text
    assert "#2" in multi_text and "incompatible" in multi_text
    assert "Blockers:\n- [insufficient_vram] Spec #2 needs 80 GiB VRAM." in multi_text


def test_models_benchmark_supports_route_ms_metrics_and_trials_environment() -> None:
    single_ms = _render_pretty(
        {
            "ok": True,
            "summary": "Benchmark succeeded for route qwen-route: 4/4 measurements succeeded.",
            "data": {
                "route_name": "qwen-route",
                "run_status": "succeeded",
                "benchmark_success": True,
                "counts": {"planned": 4, "sent": 4, "succeeded": 4, "failed": 0},
                "metrics": {
                    "ttft_ms": {"p50": 42.5, "p90": 51.0, "p99": 60.2},
                    "tpot_ms": {"p50": 11.2, "p90": 13.4, "p99": 15.8},
                    "e2e_latency_ms": {"p50": 320.0, "p90": 390.0, "p99": 440.0},
                    "tokens_per_second": 95.4,
                },
            },
            "meta": {"command": "gpustackctl models benchmark"},
        }
    )
    assert "- route_name: qwen-route" in single_ms
    assert "- status: succeeded" in single_ms
    assert "- benchmark_success: true" in single_ms
    assert "- planned: 4" in single_ms and "- failed: 0" in single_ms
    assert "ttft_ms" in single_ms and "42.50" in single_ms
    assert "tpot_ms" in single_ms and "11.20" in single_ms
    assert "e2e_latency_ms" in single_ms and "320.00" in single_ms
    assert "- tokens_per_second: 95.40 tokens/second" in single_ms

    trials_with_env = _render_pretty(
        {
            "ok": True,
            "data": {
                "result_version": "trials-v1",
                "trial_id": "t-env-1",
                "trial_success": True,
                "identity": {"route_name": "qwen-route", "effective_name": "team/qwen"},
                "environment": {
                    "backend": "vLLM",
                    "configured_backend_version": "0.8.5",
                    "backend_version": "0.8.5",
                    "server_version": "v2.3.1",
                    "background_load": "unknown",
                },
                "trials": [
                    {
                        "ordinal": 0,
                        "benchmark": {
                            "counts": {"planned": 2, "succeeded": 2},
                            "metrics": {
                                "success_rate": 1.0,
                                "ttft_seconds": {"p50": 0.05},
                                "latency_seconds": {"p50": 0.3, "p99": 0.4},
                                "overall_output_tokens_per_second": 100.0,
                            },
                        },
                    }
                ],
                "comparison": {
                    "status": "inconclusive",
                    "reasons": ["cache_state_uncontrolled"],
                },
            },
            "meta": {"command": "gpustackctl models benchmark"},
        }
    )
    assert "- route_name: team/qwen" in trials_with_env
    assert "- trial_success: true" in trials_with_env
    assert "Environment:" in trials_with_env
    assert "- backend: vLLM" in trials_with_env
    assert "- server_version: v2.3.1" in trials_with_env
    assert "Trial metrics:" in trials_with_env
    assert "Comparison:" in trials_with_env


def test_models_scale_stop_and_delete_pretty_renderers() -> None:
    scale_text = _render_pretty(
        render_success(
            summary="Saved desired replicas=3 for model qwen3; instance convergence is not verified.",
            data={
                "model_before": {"id": 10, "name": "qwen3", "replicas": 1},
                "model_after": {"id": 10, "name": "qwen3", "replicas": 3},
                "phase": "written",
                "request_outcome": "succeeded",
                "restart_required": False,
                "verification": {
                    "configuration": "matched",
                    "runtime": "not_checked",
                    "replica_convergence": "not_checked",
                    "capacity_released": "not_checked",
                },
                "next_actions": [
                    {"command": "gpustackctl models status --id 10 --output json"}
                ],
            },
            meta={"command": "gpustackctl models scale"},
        )
    )
    assert "Scale:" in scale_text
    assert "- id: 10" in scale_text
    assert "- name: qwen3" in scale_text
    assert "- replicas: 1 -> 3" in scale_text
    assert "- phase: written" in scale_text
    assert "Verification:" in scale_text
    assert "- configuration: matched" in scale_text
    assert "Next actions:" in scale_text

    stop_text = _render_pretty(
        {
            "ok": True,
            "summary": "Saved replicas=0 for model qwen3.",
            "data": {
                "model_before": {"id": 10, "name": "qwen3", "replicas": 2},
                "model_after": {
                    "id": 10,
                    "name": "qwen3",
                    "replicas": 0,
                    "state": "stopped",
                },
                "phase": "written",
                "verification": {"configuration": "matched", "runtime": "not_checked"},
                "wait": {"completed": True, "attempts": 2, "timeout_seconds": 30},
            },
            "meta": {"command": "gpustackctl models stop"},
        }
    )
    assert "Stop:" in stop_text
    assert "- state: stopped" in stop_text
    assert "- replicas: 2 -> 0" in stop_text
    assert "Wait:\n- completed: true\n- attempts: 2" in stop_text

    delete_pending_text = _render_pretty(
        {
            "ok": True,
            "summary": "Deletion accepted for model qwen3; managed stop-barrier cleanup is pending.",
            "data": {
                "id": 10,
                "deleted": False,
                "cleanup_pending": True,
                "deleted_at": "2026-11-23T12:00:00Z",
                "phase": "cleanup_pending",
                "request_outcome": "succeeded",
                "model": {"id": 10, "name": "qwen3"},
                "route_cleanup": {"status": "pending", "removed_target_count": 0},
                "verification": {
                    "resource": "deletion_pending",
                    "scope": "current_context",
                },
            },
            "meta": {"command": "gpustackctl models delete"},
        }
    )
    assert "Model deletion:" in delete_pending_text
    assert "- id: 10" in delete_pending_text
    assert "- name: qwen3" in delete_pending_text
    assert "- deleted: false" in delete_pending_text
    assert "- cleanup_pending: true" in delete_pending_text
    assert "- phase: cleanup_pending" in delete_pending_text
    assert "- resource: deletion_pending" in delete_pending_text


def test_inventory_deletes_and_set_fallback() -> None:
    fallback_text = _render_pretty(
        {
            "ok": True,
            "summary": "Updated route target fallback.",
            "data": {
                "id": 9,
                "route_id": 7,
                "phase": "complete",
                "request_outcome": "succeeded",
                "observed_before": [
                    {"id": 8, "fallback_status_codes": ["5xx"]},
                    {"id": 9, "fallback_status_codes": None},
                ],
                "observed_targets": [
                    {"id": 8, "fallback_status_codes": None},
                    {"id": 9, "fallback_status_codes": ["4xx", "5xx"]},
                ],
                "resource": {
                    "id": 9,
                    "route_id": 7,
                    "fallback_status_codes": ["4xx", "5xx"],
                },
                "observation": {"status": "verified"},
            },
            "meta": {"command": "gpustackctl route-targets set-fallback"},
        }
    )
    assert "Route target fallback:" in fallback_text
    assert "- target_id: 9" in fallback_text
    assert "- route_id: 7" in fallback_text
    assert "- fallback_status_codes: 4xx, 5xx" in fallback_text
    assert "- sibling_targets_cleared: 8 (was 5xx)" in fallback_text

    for cmd, data, expected_tokens in (
        (
            "routes delete",
            {
                "resource": {
                    "id": 7,
                    "name": "chat",
                    "deleted": True,
                    "phase": "complete",
                }
            },
            (
                "Route deletion:",
                "- id: 7",
                "- name: chat",
                "- deleted: true",
                "- phase: complete",
            ),
        ),
        (
            "route-targets delete",
            {
                "resource": {
                    "id": 9,
                    "route_id": 7,
                    "deleted": True,
                    "phase": "complete",
                }
            },
            ("Route target deletion:", "- id: 9", "- route_id: 7", "- deleted: true"),
        ),
        (
            "api-keys delete",
            {
                "resource": {
                    "id": 501,
                    "name": "ci-key",
                    "deleted": True,
                    "phase": "complete",
                }
            },
            ("API key deletion:", "- id: 501", "- name: ci-key", "- deleted: true"),
        ),
    ):
        text = _render_pretty(
            {"ok": True, "data": data, "meta": {"command": f"gpustackctl {cmd}"}}
        )
        for token in expected_tokens:
            assert token in text


def test_color_env_flags_and_semantic_tty_status_coloring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in ("NO_COLOR", "FORCE_COLOR", "CLICOLOR_FORCE", "CLICOLOR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    tty = _FakeTTY(columns=80)
    plain = StringIO()
    assert use_ansi_color(tty) is True
    assert use_ansi_color(plain) is False

    # CLICOLOR=0 disables color on TTY unless forced; FORCE_COLOR/CLICOLOR_FORCE override non-TTY.
    monkeypatch.setenv("CLICOLOR", "0")
    assert use_ansi_color(tty) is False
    monkeypatch.setenv("CLICOLOR_FORCE", "1")
    assert use_ansi_color(tty) is True
    assert use_ansi_color(plain) is True

    # NO_COLOR non-empty takes highest precedence over FORCE_COLOR and CLICOLOR_FORCE.
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("NO_COLOR", "1")
    assert use_ansi_color(tty) is False
    assert use_ansi_color(plain) is False

    # Semantic status colors appear on color TTY and never on plain StringIO / NO_COLOR.
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("CLICOLOR_FORCE", raising=False)
    monkeypatch.setenv("CLICOLOR", "1")

    table_tty = _FakeTTY(columns=80)
    table_plain = StringIO()
    headers = ("ID", "NAME", "STATE", "HEALTH")
    rows = [
        ("1", "m-ok", "running", "ready"),
        ("2", "m-bad", "error", "unhealthy"),
        ("3", "m-hold", "stopped", "unknown"),
        ("4", "m-blk", "paused", "blocked"),
    ]
    write_table(table_tty, headers, rows)
    write_table(table_plain, headers, rows)

    tty_out = table_tty.getvalue()
    plain_out = table_plain.getvalue()
    assert "\x1b" not in plain_out
    assert "\x1b" not in tty_out.splitlines()[0]
    assert "\x1b[32mrunning\x1b[0m" in tty_out
    assert "\x1b[32mready\x1b[0m" in tty_out
    assert "\x1b[31merror\x1b[0m" in tty_out
    assert "\x1b[31munhealthy\x1b[0m" in tty_out
    assert "\x1b[33mstopped\x1b[0m" in tty_out
    assert "\x1b[33mpaused\x1b[0m" in tty_out
    assert "\x1b[33mblocked\x1b[0m" in tty_out
    assert "\x1b[2munknown\x1b[0m" in tty_out
    for line in tty_out.splitlines()[1:]:
        assert display_width(line) <= 80

    kv_tty = _FakeTTY(columns=80)
    kv_plain = StringIO()
    kv_rows = [
        ("name", "error"),
        ("state", "succeeded"),
        ("configuration", "matched"),
        ("runtime", "mismatched"),
        ("health", "failed"),
        ("phase", "unknown"),
    ]
    write_key_values(kv_tty, "Check", kv_rows)
    write_key_values(kv_plain, "Check", kv_rows)
    assert "\x1b" not in kv_plain.getvalue()
    kv_tty_out = kv_tty.getvalue()
    assert "\x1b[2m- name:\x1b[0m error\n" in kv_tty_out
    assert "\x1b[32msucceeded\x1b[0m" in kv_tty_out
    assert "\x1b[32mmatched\x1b[0m" in kv_tty_out
    assert "\x1b[31mmismatched\x1b[0m" in kv_tty_out
    assert "\x1b[31mfailed\x1b[0m" in kv_tty_out
    assert "\x1b[2munknown\x1b[0m" in kv_tty_out
