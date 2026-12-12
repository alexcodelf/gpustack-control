"""Tests for output envelopes, follow_up, projection (--jq), rendering, and pretty."""

from __future__ import annotations

import hashlib
import json
from io import StringIO
from unittest.mock import patch

import pytest

from gpustack_ctl.core import errors
from gpustack_ctl.output import (
    envelope,
    follow_up,
    pretty,
    projection,
    rendering,
    terminal,
)
from tests.unit.fakes import make_plan

_BAD = pytest.raises


class _TTYStringIO(StringIO):
    def __init__(self, cols: int = 40) -> None:
        super().__init__()
        self.columns = cols

    def isatty(self) -> bool:
        return True


_PRETTY_CASES = json.loads(
    r"""{
"models list": {"models": [{"id": 10, "name": "demo", "cluster_id": 1, "state": "ready", "ready_replicas": 1, "replicas": 1, "backend": "vllm"}]},
"models status": {"model": {"id": 10, "name": "demo", "lifecycle_state": "ready", "ready_replicas": 1, "replicas": 1}, "instance_summary": {"count": 1, "state_counts": {"running": 1}}, "routes": [{"route_name": "demo", "target_count": 1, "ready_target_count": 1}], "recent_issues": [{"instance_id": 20, "instance_name": "i1", "state": "error"}]},
"models logs": {"selection": {"selected_instance": {"id": 20, "name": "i1", "worker_id": 11}}, "log_request": {"tail": 100}, "log_window": {"line_count": 1}, "logs": {"text": "hello"}, "analysis": {}},
"models resolve": {"sources": ["huggingface"], "recommended_candidate_id": "hf:a/b", "candidates": [{"candidate_id": "hf:a/b", "display_name": "a/b", "source": "huggingface", "confidence": "high"}]},
"models update": {"dry_run": true, "change_summary": {"fields": [{"field": "replicas", "before": 1, "after": 2, "changed": true}, {"field": "env", "before": {"A": "1"}, "after": {"A": "2", "B": "3"}, "changed": true, "added": ["B"], "removed": []}]}},
"models rollout apply": {"dry_run": true, "operation": "models rollout apply", "planned_request": {"method": "DELETE", "path": "/v2/model-instances/20", "body": {"token": "sec"}}, "rollout": {"phase": "planned", "deletions": {"20": "pending"}, "replacements": [], "spec": {"identity": {"model_id": 10}, "replicas": 1, "max_unavailable": 1, "old_instances": [{"id": 20}], "affected_targets": [{"route_id": 7}]}}},
"models rollout plan": {"plan_file": "/tmp/r.json", "rollout": {"phase": "planned", "spec": {"identity": {"model_id": 10}, "replicas": 1, "max_unavailable": 1, "old_instances": [{"id": 20}], "affected_targets": [{"route_id": 7}]}}},
"models rollout status": {"model": {"id": 10, "name": "demo", "ready_replicas": 1, "replicas": 1}, "rollout": {"phase": "verified", "remaining_old_instances": [], "new_instances": [{"id": 21, "state": "running"}]}},
"models restore-plan": {"plan_file": "/tmp/p.json", "plan": {"plan_id": "p1", "plan_hash": "h1", "plan_kind": "restore", "status": "ready", "expires_at": "2026-09-20T00:00:00Z", "configuration_before": {"a": 1}, "configuration_after": {"a": 2}, "changes": {"a": 2}, "change_effect": {"category": "restart"}, "change_impact": {"routes": [{"id": 7, "name": "demo"}], "targets": [8]}, "follow_up": {"runtime_verification": {"status": "required", "unsupported_fields": ["x"]}}}},
"status": {"healthy": true, "identity": {"server_url": "https://gpu.example", "organization_id": "1"}, "filters": {"cluster_id": 1}, "clusters": {"count": 1, "ready": 1, "items": [{"id": 1, "name": "prod", "state": "ready", "provider": "Docker", "workers": 1, "ready_workers": 1, "gpus": 2, "models": 1}]}, "workers": {"count": 1, "ready": 1}, "gpus": {"count": 2, "vendors": {"NVIDIA": 2}, "memory_used_bytes": 1073741824, "memory_total_bytes": 2147483648, "avg_utilization_rate": 50.0}, "models": {"count": 1, "ready": 1}, "routes": {"count": 1, "ready": 1, "scope": "tenant"}, "attention": [{"kind": "model", "id": 10, "name": "demo", "state": "error", "replicas": 1, "ready_replicas": 0, "state_message": "OOM"}]},
"config check": {"healthy": true, "read_only": true, "inference_request_count": 0, "profile": {"selected": "default", "url": "https://gpu.example", "sources": {"url": "env"}}, "checks": [{"name": "server_probes", "status": "ok", "detail": "ok", "healthz": "ok", "readyz": "ok", "version": "2.3.1"}, {"name": "tenant_scope", "status": "ok", "detail": "ok", "principal": {"id": 1, "username": "admin", "is_admin": true}, "organizations": [{"id": 1, "name": "default", "role": "owner"}]}]},
"deploy evaluate": {"status": "compatible", "cluster_id": 1, "request": {"cluster_id": 1}, "result": {"compatible": true, "resource_claim": {"ram": 1024, "vram": 2048}, "role_resource_claims": [{"role": "main", "replicas": 1, "ram": 1024, "vram": 2048}]}, "results": [{"compatible": true}, {"compatible": false, "compatibility_messages": ["no fit"]}], "blockers": ["b1"], "next": "gpustackctl deploy plan"},
"models benchmark::trials": {"result_version": "trials-v1", "route_name": "demo", "trial_success": true, "trials": [{"ordinal": 0, "status": "ok", "counts": {"planned": 1, "succeeded": 1}, "metrics": {"ttft_seconds": {"p50": 0.1}, "latency_seconds": {"p50": 0.5, "p99": 0.9}, "overall_output_tokens_per_second": 40.0, "success_rate": 1.0}}], "comparison": {"status": "passed", "reasons": ["ok"]}},
"models benchmark": {"route_name": "demo", "counts": {"planned": 1, "succeeded": 1}, "metrics": {"ttft_ms": {"p50": 10.0, "p90": 15.0, "p99": 20.0}, "overall_output_tokens_per_second": 50.0, "success_rate": 1.0}},
"capabilities": {"scope": {"local": true, "resource": "models"}, "versions": {"cli": "0.1.0", "server": "2.3.1"}, "environment": {"capabilities": {"cli": {"commands": [{"command": "models list", "description": "List", "side_effect": {"effect": "read", "confirmation": "none", "requires_settings": true}, "arguments_schema": {"properties": {"id": {"type": "integer"}}, "required": ["id"]}, "flags": {"id": ["--id"]}}]}, "server": {"model_update_fields": {"status": "supported", "reason": "ok", "details": {"path": "/v2/models/{id}", "method": "PUT", "fields": [{"name": "replicas", "patch": true, "cli_flag": "--replicas", "schema": {"type": "integer"}}]}}}}}, "backends": {"items": [{"name": "vllm", "version": "0.11.0", "source": "built_in", "enabled": true}]}, "collections": {"models": {"status": "supported", "count": 1}}},
"access create": {"route": {"id": 7, "name": "demo", "effective_name": "demo", "bound_models": [{"id": 10, "name": "demo"}]}, "access": {"access_url": "https://gpu.example/v1", "model": "demo", "scope": ["inference"], "api_key": "gsk-secret"}, "snippets": {"openai": {"base_url": "https://gpu.example/v1", "model": "demo"}}},
"access show": {"route": {"id": 7, "name": "demo", "effective_name": "demo", "bound_models": []}, "access": {"access_url": "https://gpu.example/v1", "model": "demo", "scope": ["inference"]}, "snippets": {"openai": {"base_url": "https://gpu.example/v1"}}},
"clusters topology": {"total_workers": 1, "unclassified_workers": 0, "layers": [{"id": 1, "name": "prod", "label_keys": ["env"]}], "workers": [{"id": 11, "name": "w1", "state": "ready", "labels": {"env": "prod"}}], "tree": {"layer": "cluster", "name": "prod", "workers": 1, "gpus": 2, "free_gpus": 1, "children": []}},
"instances log-options": {"instance_id": 20, "main_worker_id": 11, "workers": [{"worker_id": 11, "name": "w1", "restarts": [{"previous": false, "containers": ["vllm"], "sources": [{"id": "s1", "kind": "file", "available": true}]}]}]},
"route-targets set-fallback": {"dry_run": true, "target_id": 8, "route_id": 7, "planned_request": {"method": "PUT", "path": "/v2/model-route-targets/8", "payload": {"fallback_status_codes": ["503"]}}, "affected_target_ids": [8, 9]},
"workers list": {"items": [{"id": 11, "name": "w1", "state": "ready", "ip": "192.0.2.1", "cluster_id": 1}]},
"models catalog": {"model_set_id": 1, "cluster_id": 1, "count": 1, "items": [{"name": "spec1", "mode": "standard", "quantization": "fp8", "backend": "vllm", "source": "local_path", "local_path": "/m"}]},
"models pd-modes": {"resolution": {"mode": "prefill", "vendor": "NVIDIA", "cluster_vendors": ["NVIDIA"], "candidate_vendors": ["NVIDIA"], "options": [{"name": "prefill", "eligible": true, "recommended": true}]}},
"models files": {"items": [{"id": 1, "size": 2048, "reference_status": "known", "referenced_model_count": 1, "active_reference_count": 1, "referenced_by": [{"name": "demo"}], "path": "/m", "source": "local_path"}], "disk_use": {"total_bytes": 2048, "note": "ok"}},
"models runtime observe": {"identity": {"model_id": 10, "model_name": "demo", "route_id": 7, "route_name": "demo", "effective_name": "demo", "cluster_id": 1}, "runtime_configuration": {"status": "matched", "scope": "vllm", "instances": [{"generation": {"id": 20, "name": "i1", "worker_id": 11, "restart_count": 0}, "status": "matched"}], "instance_replacement": "completed"}, "remote_write": false, "inference_request_count": 0},
"deploy plan": {"plan_id": "p1", "plan_hash": "h1", "plan_kind": "deployment", "plan_version": 1, "plan_file": "/tmp/p.json", "status": "ready", "expires_at": "2026-09-20T00:00:00Z", "cluster": {"id": 1, "name": "prod"}, "evaluation": {"compatible": true, "compatibility_messages": [], "scheduling_messages": []}, "reviewed_spec": {"name": "demo", "backend": "vllm", "replicas": 1}, "default_changes": [{"field": "replicas", "before": 0, "after": 1}], "blockers": []},
"deploy apply": {"phase": "complete", "model": {"id": 10, "name": "demo", "state": "ready", "ready_replicas": 1, "replicas": 1}, "route": {"id": 7, "name": "demo", "effective_name": "demo"}, "verification": {"configuration": "matched"}, "wait": {"attempts": 1, "model_ready": true, "route_ready": true}},
"deploy": {"dry_run": true, "plan": {"plan_id": "p1", "status": "ready"}, "planned_request": {"method": "POST", "path": "/v2/models"}},
"models inspect": {"model_set": {"id": 1, "name": "qwen"}, "recommended_spec": {"name": "q8", "backend": "vllm", "source": "huggingface"}, "specs": [{"name": "q8", "mode": "standard", "backend": "vllm"}]},
"models smoke": {"route_name": "demo", "endpoint": "https://gpu.example/v1/chat/completions", "smoke_success": true, "usage": {"completion_tokens": 5}, "latency_ms": 12.0, "preview": "OK"},
"models runtime verify": {"identity": {"model_id": 10, "model_name": "demo", "route_name": "demo"}, "runtime_configuration": {"status": "matched", "instances": [{"generation": {"id": 20, "name": "i1", "worker_id": 11, "restart_count": 0}, "status": "matched"}]}, "inference_smoke": {"smoke_success": true, "latency_ms": 9.0}},
"models restore-verify": {"identity": {"model_id": 10, "model_name": "demo"}, "verification": {"configuration": "matched", "runtime": "matched"}, "runtime_configuration": {"status": "matched", "instances": []}, "inference_smoke": {"smoke_success": true}},
"routes list": {"items": [{"id": 7, "name": "demo", "effective_name": "demo", "targets": 1, "ready_targets": 1, "lb_mode": "weighted", "access_policy": "public"}]},
"config list": {"config_exists": true, "config_file": "/c.toml", "default_profile": "default", "profiles": [{"name": "default", "default": true, "url": "https://gpu.example", "api_key_set": true}]},
"config whoami": {"principal": {"id": 1, "username": "admin", "is_admin": true}, "requested_organization_id": "1", "organizations": [{"id": 1, "name": "default", "is_personal": true}]},
"config get": {"config_file": "/c.toml", "config_exists": true, "profile": "default", "default_profile": "default", "values": {"url": "https://gpu.example", "api_key_set": true}, "sources": {"url": "env"}},
"config use": {"config_file": "/c.toml", "default_profile": "default", "profile": "default"},
"config clear-key": {"dry_run": true, "profile": "default", "changed": true},
"config delete": {"config_file": "/c.toml", "profile": "work", "deleted": true, "remaining_profiles": ["default"]},
"configure": {"config_file": "/c.toml", "profile": "default", "default_profile": "default", "values": {"url": "https://gpu.example"}},
"models scale": {"dry_run": true, "planned_request": {"method": "PUT", "path": "/v2/models/10", "payload": {"replicas": 2}}},
"models stop": {"operation": "models stop", "phase": "stopped", "resource": {"id": 10, "name": "demo"}},
"models restart": {"operation": "models restart", "phase": "verified", "resource": {"id": 10, "name": "demo"}},
"models delete": {"operation": "models delete", "phase": "complete", "id": 10, "deleted": true},
"models wait": {"model": {"id": 10, "name": "demo", "ready_replicas": 1, "replicas": 1}, "route": {"name": "demo", "ready_target_count": 1, "target_count": 1}, "wait": {"attempts": 1, "model_ready": true, "route_ready": true}},
"models my-models": {"items": [{"id": 7, "name": "demo", "categories": ["llm"]}]},
"models draft-models": {"items": [{"id": 1, "name": "d"}]},
"models file-get": {"resource": {"id": 1, "size": 1024, "source": "local_path"}},
"models file-reset": {"resource": {"id": 1, "size": 1024}},
"models snapshot create": {"snapshot_file": "/tmp/s.json", "snapshot": {"snapshot_id": "s1", "model": {"id": 10, "name": "demo"}}},
"models snapshot show": {"snapshot_file": "/tmp/s.json", "snapshot": {"snapshot_id": "s1", "model": {"id": 10, "name": "demo"}}},
"api-keys create": {"resource": {"id": 401, "name": "k1", "value": "gsk-secret", "scope": ["inference"]}},
"api-keys list": {"items": [{"id": 401, "name": "k1", "scope": ["inference"]}]},
"api-keys get": {"resource": {"id": 401, "name": "k1", "scope": ["inference"]}},
"api-keys update": {"resource": {"id": 401, "name": "k1"}},
"api-keys delete": {"resource": {"id": 401, "deleted": true}},
"backends catalog": {"items": [{"name": "spec1", "backend": "vllm"}]},
"backends list": {"items": [{"id": 1, "backend_name": "vllm", "default_version": "0.11.0"}]},
"backends get": {"resource": {"id": 1, "backend_name": "vllm", "default_version": "0.11.0"}},
"clusters list": {"items": [{"id": 1, "name": "prod", "state": "ready"}]},
"clusters get": {"resource": {"id": 1, "name": "prod", "state": "ready"}},
"clusters access": {"items": [{"id": 1, "name": "admin"}]},
"workers get": {"resource": {"id": 11, "name": "w1", "state": "ready"}},
"workers update": {"resource": {"id": 11, "name": "w1", "maintenance": {"enabled": true}}},
"gpu-devices list": {"items": [{"id": "11-0", "name": "H100"}]},
"gpu-devices get": {"resource": {"id": "11-0", "name": "H100"}},
"instances list": {"items": [{"id": 20, "name": "i1", "state": "running"}]},
"instances get": {"instance": {"id": 20, "name": "i1", "state": "running"}},
"model-providers list": {"items": [{"id": 1, "name": "openai"}]},
"model-providers get": {"resource": {"id": 1, "name": "openai"}},
"routes create": {"resource": {"id": 7, "name": "demo"}},
"routes get": {"resource": {"id": 7, "name": "demo"}},
"routes update": {"resource": {"id": 7, "name": "demo"}},
"routes delete": {"resource": {"id": 7, "deleted": true}},
"routes policy get": {"resource": {"id": 7, "access_policy": "public"}},
"routes policy set": {"resource": {"id": 7, "access_policy": "public"}},
"route-targets list": {"items": [{"id": 8, "route_id": 7, "weight": 100}]},
"route-targets get": {"resource": {"id": 8, "route_id": 7, "weight": 100}},
"route-targets update": {"resource": {"id": 8, "route_id": 7, "weight": 50}},
"route-targets delete": {"resource": {"id": 8, "deleted": true}}
}"""
)


def test_terminal_rendering_and_follow_up() -> None:
    assert terminal.terminal_text("a\x1b[31mb\x00c\n") == "abc\n"
    assert rendering.display_width("中文a") == 5
    assert rendering.format_bytes(2048) == "2.0 KiB (2048 bytes)"
    assert rendering.format_bytes(None) is None
    assert rendering.format_bytes(1024, include_bytes=False) == "1.0 KiB"
    assert "GiB" in rendering.format_bytes(2 * 1024**3)
    assert (
        rendering.truncate_cell("abcd", 2) == "ab"
        and rendering.truncate_cell("abcdef", 5) == "ab..."
    )
    assert (
        rendering.download_percentage("42.5") == 42.5
        and rendering.download_percentage("101") is None
    )

    tty = _TTYStringIO(cols=24)
    with patch.dict("os.environ", {"FORCE_COLOR": "1"}, clear=False):
        rendering.write_table(
            tty, ("ID", "NAME", "STATUS"), [["1", "very-long-model-name", "ready"]]
        )
        rendering.write_key_values(
            tty,
            "S",
            [("state", "running"), ("n", {"a": [1, 2], "b": {"c": "d"}})],
            multiline=True,
        )
        rem = json.loads(
            '{"available_vram_bytes":1024,"required_vram_floor_bytes":2048,"stop_candidates":[{"model_id":1,"model_name":"m1","observed_vram_claim_bytes":4096,"stop_command":"s","restore_command":"r"}],"replan_command":"rp"}'
        )
        rendering.write_resource_remediation(tty, rem)
        pl = make_plan() | json.loads(
            '{"evaluation":{"freshness":{},"request":{"a":1},"result":{"b":2},"context":{"effective_tenant":"t1"}}}'
        )
        rendering.write_server_plan_review(tty, pl)
    out = tty.getvalue()
    assert "\x1b[" in out and "..." in out and "Resource actions" in out

    sc = json.loads(
        '{"model":{"id":10,"name":"demo"},"plan":{"plan_file":"/tmp/p.json","target_identity":{"cluster_id":1}},"suggested_commands":["gpustackctl models status --id 10","gpustackctl bad; rm -rf /","gpustackctl deploy --help"],"request_outcome":"succeeded"}'
    )
    with follow_up.follow_up_scope(("gpustackctl", "--no-input", "--profile", "ops")):
        fu_res = follow_up.attach_follow_up(
            {"data": sc, "errors": [{"code": "e", "details": {"reason": "r"}}]}
        )
    acts = fu_res["meta"]["follow_up"]["actions"]
    assert len(acts) == 2 and "--no-input --profile ops" in acts[0]["command"]


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (".data.items[].name", ["m1", "m2"]),
        (".data.items[1].name?", "m2"),
        (".data.items[] | select(.ready == true and .count > 1) | .name", ["m1"]),
        ('.data.items | map(select(.name | contains("2"))) | .[0].name', "m2"),
        (".data.items | map(select(not .ready)) | length", 1),
        ('.data.missing? // .data.fallback // "def"', "fb"),
        (".data.items[0] | keys", ["count", "name", "ready"]),
        (".data.items[0] | values | length", 3),
        ('.data.items[0] | has("name")', True),
        (".data.items | first | .type_check? // type", "object"),
        (".data.items | last | .name", "m2"),
        (".data.items[99]?.name?", None),
        (
            ".data.items | map(select(.count >= 1 and .ready != false or .count < 0)) | length",
            1,
        ),
        ('.data.items[0] | select(.name | endswith("1")) | .name', "m1"),
        ('.data.items[0] | select((.name | startswith("m"))) | .count', 2),
        (".data.items[0] | keys_unsorted | length", 3),
        (".data.items[0] | select(.count <= 2 and .count != 9) | .name", "m1"),
        (".data.items[] | empty", []),
        (".data.fallback[]? | .name", []),
        (".data.items[0].name | length", 2),
    ],
)
def test_projection_jq_queries(expr: str, expected) -> None:
    pl = {
        "ok": True,
        "data": {
            "fallback": "fb",
            "items": [
                {"name": "m1", "ready": True, "count": 2},
                {"name": "m2", "ready": False, "count": 1},
            ],
        },
    }
    assert projection.project_response(pl, path=expr) == expected


def test_projection_errors_and_deployment_redaction() -> None:
    assert (
        projection.project_response({"ok": True, "data": [10, 20]}, path=".data[0]")
        == 10
    )
    assert (
        projection.project_response({"ok": True, "data": [10, 20]}, path=".")["ok"]
        is True
    )
    assert projection.parse_path(".a.b[0].c") == ["a", "b", 0, "c"]
    assert projection.resolve_path({"a": {"b": [{"c": 7}]}}, ["a", "b", 0, "c"]) == 7
    assert projection.render_value_only("abc") == "abc"
    assert projection.render_value_only({"a": 1}, compact=True) == '{"a":1}'
    assert '"a": 1' in projection.render_value_only({"a": 1}, compact=False)
    for bad in (
        "{.a}",
        ".a | ",
        ".a // ",
        "bad",
        "x" * 505,
        ".a.missing",
        ".a[-1]",
        ".a[0]",
        ".a.b.c",
        ".a | length",
        ".a | keys",
        ".empty | first",
        ".a | map(.)",
    ):
        with _BAD(errors.ValidationError):
            projection.project_response(
                {"ok": True, "data": {"a": 1, "empty": []}}, path=bad
            )
    env = json.loads(
        '{"ok":true,"data":{"reviewed_spec":{"env":{"TOKEN":"secret"},"url":"https://u:p@gpu.example/v2"}},"meta":{}}'
    )
    proj = projection.project_deployment_response(env)
    assert proj["meta"]["configuration_values_projected"] and "secret" not in str(proj)

    rc = "python3 -m custom_srv --model /models/demo --port {{port}}"
    expected_rc = {
        "present": True,
        "length": len(rc),
        "sha256": hashlib.sha256(rc.encode("utf-8")).hexdigest(),
    }
    rc_env = {
        "ok": True,
        "data": {
            "run_command": rc,
            "changes": {"run_command": rc},
            "configuration": {"run_command": rc},
            "configuration_before": {"run_command": ""},
            "configuration_after": {"run_command": None},
            "reviewed_spec": {"run_command": rc},
            "model_specs": [{"run_command": rc}, {"run_command": ""}],
        },
        "meta": {},
    }
    rc_proj = projection.project_deployment_response(rc_env)
    assert rc_proj["meta"]["configuration_values_projected"] is True
    assert rc not in json.dumps(rc_proj)
    assert rc_proj["data"]["run_command"] == expected_rc
    assert rc_proj["data"]["changes"]["run_command"] == expected_rc
    assert rc_proj["data"]["configuration"]["run_command"] == expected_rc
    assert rc_proj["data"]["configuration_before"]["run_command"] == ""
    assert rc_proj["data"]["configuration_after"]["run_command"] is None
    assert rc_proj["data"]["reviewed_spec"]["run_command"] == expected_rc
    assert rc_proj["data"]["model_specs"] == [
        {"run_command": expected_rc},
        {"run_command": ""},
    ]


def test_envelopes_events_and_error_rendering() -> None:
    meta = envelope.render_meta(
        command="gpustackctl models wait", output="pretty", version="0.1.0"
    )
    ok_env = envelope.render_success(
        summary="ok",
        data={"a": 1},
        meta=meta,
        warnings=[{"code": "w", "message": "warn"}],
    )
    buf = StringIO()
    with rendering.compact_output_scope(True):
        envelope.emit(ok_env, pretty=False, stream=buf)
    assert json.loads(buf.getvalue())["data"] == {"a": 1}

    wt_err = json.loads(
        r'{"ok":false,"meta":{"command":"gpustackctl models wait"},"errors":[{"code":"wait_timeout","message":"Timed out","details":{"model":{"id":10,"name":"demo","backend":"vllm","ready_replicas":0,"replicas":1},"route":{"name":"demo","ready_target_count":0,"target_count":1},"wait":{"attempts":3,"timeout_seconds":60,"model_ready":false,"route_ready":false},"progress":[{"phase":"wait","message":"waiting"},{"phase":"wait","message":"waiting"}],"diagnostics":{"status":"unavailable","selected_instance":{"id":20,"name":"i1","state":"error","worker_name":"w1","restart_count":1},"logs":{"text":"RuntimeError: OOM\n"},"analysis":{"status":"matched","scope":{"basis":"unfiltered_sample","total_line_count":10},"probable_causes":[{"code":"oom","confidence":"high","evidence":[{"source":"log","text":"OOM"}]}],"suggested_actions":["reduce max-model-len"]}}}}]}'
    )
    ebuf = StringIO()
    envelope.emit(wt_err, pretty=True, stream=ebuf)
    assert "Timed out" in ebuf.getvalue() and "wait (x2)" in ebuf.getvalue()

    err_cases = json.loads(
        r'[{"ok":false,"errors":[{"code":"api_error","message":"blk","details":{"reason":"readiness_blocked","model":{"id":1,"name":"m"},"diagnostics":{"selected_instance":{"id":2,"state":"error"},"logs":{"status":"unavailable","reason":{"code":"c","details":{"instances":[{"id":2}]}}}},"suggested_commands":["gpustackctl models logs --id 1"]}}]},{"ok":false,"errors":[{"code":"v","message":"ambig","details":{"selection_reason":"multi","instances":[{"id":2,"name":"i2","state":"running","state_message":"ok"}]}}]},{"ok":false,"meta":{"command":"gpustackctl config check","follow_up":{"actions":[{"command":"gpustackctl configure"}]}},"data":{"checks":[{"name":"config_file","status":"failed","detail":"bad"}],"operation_phase":"write","remote_write":true,"smoke":{"smoke_success":false},"recovery":{"next":"verify"},"next_actions":[{"command":"gpustackctl models list"}]},"errors":[{"code":"config_error","message":"bad cfg","details":{"result_file":"/tmp/r.json","extra":{"k":"v"},"suggested_commands":["gpustackctl configure"]}}]},{"ok":false,"errors":[]}]'
    )
    for pl in err_cases:
        b2 = StringIO()
        envelope.emit(pl, pretty=True, stream=b2)
        assert b2.getvalue().strip()

    try:
        raise ValueError("boom")
    except ValueError:
        unexp = envelope.render_unexpected_error(
            debug=True, runtime_identity={"server_url": "https://gpu.example"}
        )
    assert (
        unexp["errors"][0]["code"] == "unexpected_error"
        and "traceback" in unexp["errors"][0]["details"]
    )

    es_buf, err_buf = StringIO(), StringIO()
    es = envelope.EventStream(
        es_buf, jsonl=False, identity={"server_url": "https://u:p@gpu.example"}
    )
    es.emit("log", {"text": "line\r"})
    es.emit("progress", {"message": "step"})
    det_e = {"instances": [{"id": 5, "state": "error"}], "suggested_commands": ["cmd1"]}
    with patch("sys.stderr", err_buf):
        es.error(errors.ValidationError("bad", details=det_e))
    assert "u:p" not in err_buf.getvalue() and "Instance 5: error" in err_buf.getvalue()


@pytest.mark.parametrize("case_key", list(_PRETTY_CASES))
def test_pretty_renderers_matrix(case_key: str) -> None:
    assert len(pretty.PRETTY_RENDERERS) == 79
    cmd = case_key.split("::", 1)[0]
    buf = StringIO()
    pl = {
        "ok": True,
        "summary": None,
        "data": _PRETTY_CASES[case_key],
        "warnings": [],
        "meta": {"command": f"gpustackctl {cmd}"},
    }
    envelope.print_pretty(pl, stream=buf)
    assert buf.getvalue().strip()


def test_rendering_packed_table_invariants() -> None:
    from gpustack_ctl.output import rendering

    assert len(rendering._T) == 9
    assert rendering._UB == ("bytes", "KiB", "MiB", "GiB")
    assert rendering._US == ("B", "KiB", "MiB", "GiB", "TiB")
    assert rendering.format_bytes(True) is None


def test_wave2_jq_nested_fanout_followup_ids_and_stream_reason() -> None:
    nested = {"ok": True, "data": {"items": [{"instances": [{"id": 10}, {"id": 20}]}]}}
    assert projection.project_response(
        nested, path=".data.items[].instances[] | .id"
    ) == [
        10,
        20,
    ]
    with _BAD(errors.ValidationError) as exc_obj:
        projection.project_response(nested, path=".data | {a: .items}")
    assert "Object-literal construction" in exc_obj.value.message

    fu_pl = {
        "data": {
            "selected_instance": {"id": 359, "worker_id": 3},
            "download": {"saved_to": "/tmp/a.log"},
            "suggested_commands": ["gpustackctl --compact models status --id 138"],
        }
    }
    fu = follow_up.attach_follow_up(fu_pl)["meta"]["follow_up"]
    assert fu["target"]["instance_id"] == 359 and fu["target"]["worker_id"] == 3
    assert any(a["kind"] == "download" for a in fu["artifacts"])
    assert any("--compact" in a["command"] for a in fu["actions"])

    es_j = StringIO()
    stream = envelope.EventStream(es_j, jsonl=True)
    stream.error(errors.ValidationError("bad", details={"reason": "my_detail_reason"}))
    assert '"reason": "my_detail_reason"' in es_j.getvalue().splitlines()[-1]


def test_pretty_renderers_access_dry_run_projected_keys_and_config_list() -> None:
    dry_acc = {
        "ok": True,
        "summary": None,
        "data": {
            "operation": "access create",
            "dry_run": True,
            "request_outcome": "not_sent",
            "access_url": "https://gpu.example/v1",
            "save_key_to": "/tmp/inf.key",
            "route": {
                "id": 7,
                "name": "demo",
                "effective_name": "demo",
                "bound_models": [{"id": 10, "name": "demo"}],
            },
            "planned_request": {
                "method": "POST",
                "path": "/v2/api-keys",
                "payload": {
                    "name": "gpustack-route-demo-123",
                    "scope": ["inference"],
                    "allowed_model_names": ["demo"],
                    "expires_in": 3600,
                },
            },
        },
        "warnings": [],
        "meta": {"command": "gpustackctl access create"},
    }
    b_acc = StringIO()
    envelope.print_pretty(dry_acc, stream=b_acc)
    out_acc = b_acc.getvalue()
    assert "[DRY RUN]" in out_acc
    assert "Preview:" in out_acc
    assert "path: /v2/api-keys" in out_acc
    assert "save_key_to: /tmp/inf.key" in out_acc
    assert "api_key: not included" not in out_acc

    b_cs = StringIO()
    pretty.print_change_summary_fields(
        b_cs,
        [
            {
                "field": "env",
                "changed": True,
                "values_projected": True,
                "removed_keys": ["OPENAI_API_KEY"],
                "added_keys": ["NEW_KEY"],
                "changed_keys": ["ROTATED_KEY"],
            }
        ],
    )
    out_cs = b_cs.getvalue()
    assert "changed (full values hidden, 1 removed, 1 added, 1 updated)" in out_cs
    assert "removed: OPENAI_API_KEY" in out_cs
    assert "added: NEW_KEY (value hidden)" in out_cs
    assert "updated: ROTATED_KEY (value hidden)" in out_cs

    cfg_lst = {
        "ok": True,
        "summary": None,
        "data": {
            "config_exists": True,
            "config_file": "/c.toml",
            "default_profile": "dev",
            "profiles": [
                {
                    "name": "dev",
                    "default": True,
                    "url": "https://gpu.example",
                    "api_key_set": True,
                    "inference_api_key_file": "/private/inf.key",
                }
            ],
        },
        "warnings": [],
        "meta": {"command": "gpustackctl config list"},
    }
    b_cfg = StringIO()
    envelope.print_pretty(cfg_lst, stream=b_cfg)
    out_cfg = b_cfg.getvalue()
    assert "INFERENCE_KEY_FILE" in out_cfg
    assert "/private/inf.key" in out_cfg


def test_wait_timeout_pretty_and_readiness_diagnostics() -> None:
    import httpx

    from gpustack_ctl.deploy import deployment_readiness as dr
    from gpustack_ctl.models import model_observation as mo
    from tests.unit import fakes as _f

    # 1. _print_wait_timeout renders logs on stalled starting/initializing/downloading and scrubbed state_message
    for st in ("starting", "initializing", "downloading"):
        wt_stalled = {
            "ok": False,
            "meta": {"command": "gpustackctl models wait"},
            "errors": [
                {
                    "code": "wait_timeout",
                    "message": "Timed out",
                    "details": {
                        "model": {
                            "id": 10,
                            "name": "demo",
                            "backend": "vllm",
                            "ready_replicas": 0,
                            "replicas": 1,
                        },
                        "route": {
                            "name": "demo",
                            "ready_target_count": 0,
                            "target_count": 1,
                        },
                        "wait": {
                            "attempts": 2,
                            "timeout_seconds": 30,
                            "model_ready": False,
                            "route_ready": False,
                        },
                        "diagnostics": {
                            "status": "available",
                            "selected_instance": {
                                "id": 20,
                                "name": "i1",
                                "state": st,
                                "state_message": "token=secret_123 Waiting for weights",
                                "worker_name": "w1",
                                "restart_count": 1,
                            },
                            "logs": {"text": "Loading model shard 1/4\n"},
                            "previous_logs": {
                                "text": "RuntimeError: CUDA out of memory\n"
                            },
                            "analysis": {
                                "status": "matched",
                                "probable_causes": [
                                    {"code": "insufficient_vram", "confidence": "high"}
                                ],
                                "suggested_actions": ["reduce max-model-len"],
                            },
                        },
                    },
                }
            ],
        }
        buf = StringIO()
        envelope.emit(wt_stalled, pretty=True, stream=buf)
        txt = buf.getvalue()
        assert "Recent logs (instance 20):" in txt, st
        assert "Loading model shard 1/4" in txt, st
        assert "Previous logs (instance 20):" in txt, st
        assert "CUDA out of memory" in txt, st
        assert "state_message" in txt and "Waiting for weights" in txt
        assert "secret_123" not in txt

    # When current logs returned 404 (no text) and previous_logs recovered, _print_wait_timeout renders previous_logs tail
    wt_prev_only = {
        "ok": False,
        "meta": {"command": "gpustackctl models wait"},
        "errors": [
            {
                "code": "wait_timeout",
                "message": "Timed out",
                "details": {
                    "model": {
                        "id": 10,
                        "name": "demo",
                        "backend": "vllm",
                        "ready_replicas": 0,
                        "replicas": 1,
                    },
                    "route": {
                        "name": "demo",
                        "ready_target_count": 0,
                        "target_count": 1,
                    },
                    "wait": {
                        "attempts": 1,
                        "timeout_seconds": 10,
                        "model_ready": False,
                        "route_ready": False,
                    },
                    "diagnostics": {
                        "status": "available",
                        "selected_instance": {
                            "id": 20,
                            "name": "i1",
                            "state": "starting",
                            "restart_count": 1,
                        },
                        "logs": {
                            "status": "unavailable",
                            "reason": {"code": "remote_not_found"},
                        },
                        "previous_logs": {"text": "RuntimeError: NPU out of memory\n"},
                    },
                },
            }
        ],
    }
    buf_prev = StringIO()
    envelope.emit(wt_prev_only, pretty=True, stream=buf_prev)
    assert "NPU out of memory" in buf_prev.getvalue()

    # 2. WaitProgress._instance_line shows worker_name/worker_id and scrubbed short state_message
    ln_w_name = mo._instance_line(
        {
            "id": 20,
            "state": "error",
            "worker_name": "gpu-node-a",
            "worker_id": 11,
            "restart_count": 2,
            "state_message": "token=abc123\n" + ("x" * 120),
        }
    )
    assert "restarts=2, worker=gpu-node-a" in ln_w_name
    assert "abc123" not in ln_w_name
    assert ln_w_name.endswith("...")
    ln_w_id = mo._instance_line({"id": 21, "state": "starting", "worker_id": 12})
    assert "instance 21: starting (worker=12)" in ln_w_id

    # 3. build_wait_progress_entry aggregates min numeric download_progress from instances when model-level is None
    mdl_no_dl = {
        "id": 10,
        "name": "demo",
        "cluster_id": 1,
        "replicas": 2,
        "ready_replicas": 0,
        "state": "starting",
    }
    ins_dl = [
        {"id": 20, "state": "starting", "download_progress": 100.0},
        {"id": 21, "state": "downloading", "download_progress": 42.5},
    ]
    prog_agg = dr.build_wait_progress_entry(
        attempt=1,
        elapsed_seconds=1.0,
        next_check_seconds=2.0,
        model=mdl_no_dl,
        expected_replicas=2,
        model_ready=False,
        route_ready=None,
        route_lookup_observed=True,
        route_info={},
        instances=ins_dl,
    )
    assert prog_agg["download_progress"] == 42.5
    assert prog_agg["phase"] == "downloading"

    # When a downloading instance reports None, do not claim 100% from another instance
    ins_partial = [
        {"id": 20, "state": "running", "download_progress": 100.0},
        {"id": 21, "state": "downloading", "download_progress": None},
    ]
    prog_none = dr.build_wait_progress_entry(
        attempt=2,
        elapsed_seconds=2.0,
        next_check_seconds=2.0,
        model=mdl_no_dl,
        expected_replicas=2,
        model_ready=False,
        route_ready=None,
        route_lookup_observed=True,
        route_info={},
        instances=ins_partial,
    )
    assert "download_progress" not in prog_none

    # 4a. _collect_wait_timeout_diagnostics bounded previous=True fallback on insufficient_evidence + worker summary
    s1 = _f.FakeGPUStackService()
    s1.instances[20].update(state="starting", worker_id=11, restart_count=2)
    s1.workers[11].update(
        state="maintenance", maintenance={"enabled": True}, unreachable=False
    )

    def _l_insuf(req: httpx.Request) -> httpx.Response:
        if req.url.params.get("previous") == "true":
            return httpx.Response(200, text="RuntimeError: CUDA out of memory\n")
        return httpx.Response(200, text="Starting container...\n")

    s1.status_overrides[("GET", "/v2/model-instances/20/logs")] = _l_insuf
    diag1 = dr._collect_wait_timeout_diagnostics(s1.client, model_id=10)
    assert diag1["status"] == "available"
    assert diag1["logs"]["text"] == "Starting container..."
    assert diag1["previous_logs"]["previous"] is True
    assert "CUDA out of memory" in diag1["previous_logs"]["text"]
    assert diag1["analysis"]["status"] == "matched"
    assert diag1["analysis"]["probable_causes"][0]["code"] == "insufficient_vram"
    assert diag1["worker"] == {
        "worker_id": 11,
        "worker_state": "maintenance",
        "maintenance": True,
        "unreachable": False,
    }

    # 4b. _collect_wait_timeout_diagnostics bounded previous=True recovery when current logs return 404, ignoring worker 403/404
    s2 = _f.FakeGPUStackService()
    s2.instances[20].update(state="starting", worker_id=11, restart_count=1)
    s2.status_overrides[("GET", "/v2/workers/11")] = 403

    def _l_404_cur(req: httpx.Request) -> httpx.Response:
        if req.url.params.get("previous") == "true":
            return httpx.Response(200, text="ValueError: HF token missing\n")
        return httpx.Response(404, json={"message": "container not running"})

    s2.status_overrides[("GET", "/v2/model-instances/20/logs")] = _l_404_cur
    diag2 = dr._collect_wait_timeout_diagnostics(s2.client, model_id=10)
    assert diag2["status"] == "available"
    assert diag2["logs"]["status"] == "unavailable"
    assert diag2["logs"]["reason"]["code"] == "remote_not_found"
    assert "HF token missing" in diag2["previous_logs"]["text"]
    assert diag2["analysis"]["probable_causes"][0]["code"] == "model_source_auth_failed"
    assert "worker" not in diag2


def test_pretty_benchmark_cache_and_token_metrics():
    data = {
        "load": {"cache_policy": "bust_prefix"},
        "metrics": {
            "tpot_seconds": {"p50": 0.012},
            "itl_seconds": {"p50": 0.015},
            "input_tokens_per_second": {"p50": 23.5},
            "prompt_tokens_per_request": {"p50": 10},
            "overall_input_tokens_per_second": 42.5,
        },
    }
    stream = StringIO()
    pretty.print_pretty_benchmark({"data": data}, stream=stream)
    lines = [" ".join(line.split()) for line in stream.getvalue().splitlines()]
    assert "- cache_policy: bust_prefix" in lines
    assert "tpot_seconds 0.012 - - seconds" in lines
    assert "itl_seconds 0.015 - - seconds" in lines
    assert "input_tokens_per_second 23.50 - - tokens/second" in lines
    assert "prompt_tokens_per_request 10.00 - - tokens" in lines
    assert "- overall_input_tokens_per_second: 42.50 tokens/second" in lines


def test_pretty_trials_cache_and_token_metrics():
    trials = [
        {
            "status": "ok",
            "benchmark": {
                "metrics": {
                    "tpot_seconds": {"p50": value},
                    "itl_seconds": {"p50": value / 2},
                    "overall_input_tokens_per_second": value * 100,
                }
            },
        }
        for value in (0.2, 0.4)
    ]
    trials.append({"status": "ok", "benchmark": {"metrics": {}}})
    stream = StringIO()
    pretty.print_pretty_trials(
        {"data": {"workload": {"cache_policy": "bust_prefix"}, "trials": trials}},
        stream=stream,
    )
    lines = [" ".join(line.split()) for line in stream.getvalue().splitlines()]
    assert (
        "TRIAL STATUS SUCCEEDED TTFT_P50 LATENCY_P50 LATENCY_P99 OUTPUT_TOK_S SUCCESS_RATE"
        in lines
    )
    assert "- cache_policy: bust_prefix" in lines
    assert "- mean_tpot_p50: 0.300s" in lines
    assert "- mean_itl_p50: 0.150s" in lines
    assert "- mean_input_tokens_per_second: 30.00 tokens/second" in lines


@pytest.mark.parametrize(
    ("renderer", "fixture"),
    [
        (pretty.print_pretty_benchmark, "models benchmark"),
        (pretty.print_pretty_trials, "models benchmark::trials"),
    ],
)
def test_pretty_benchmark_omits_missing_cache_and_token_metrics(renderer, fixture):
    stream = StringIO()
    renderer({"data": _PRETTY_CASES[fixture]}, stream=stream)
    output = stream.getvalue()
    for name in (
        "cache_policy",
        "mean_tpot_p50",
        "mean_itl_p50",
        "input_tokens_per_second",
        "Baseline comparison:",
    ):
        assert name not in output


def test_pretty_benchmark_and_trials_baseline_diff():
    single_data = {
        "route_name": "demo",
        "counts": {"planned": 2, "succeeded": 2},
        "metrics": {"ttft_seconds": {"p50": 0.150, "unit": "seconds"}},
        "comparison": {
            "comparable": False,
            "reason": "baseline_workload_mismatch",
            "baseline_diff": {
                "mode": "single_run",
                "baseline_id": "bm-base-1",
                "baseline_file": "/tmp/base.json",
                "workload_matched": False,
                "workload_mismatches": ["max_tokens", "cache_policy"],
                "metrics": {
                    "ttft_seconds": {
                        "unit": "seconds",
                        "baseline": 0.200,
                        "candidate": 0.150,
                        "delta": -0.050,
                        "pct_change": -25.0,
                    },
                    "overall_output_tokens_per_second": {
                        "unit": "tokens/second",
                        "baseline": 40.0,
                        "candidate": 50.0,
                        "delta": 10.0,
                        "pct_change": 25.0,
                    },
                    "truncation_rate": {
                        "unit": "ratio",
                        "baseline": 0.0,
                        "candidate": 0.0,
                        "delta": 0.0,
                        "pct_change": None,
                    },
                },
            },
        },
    }
    s_single = StringIO()
    pretty.print_pretty_benchmark({"data": single_data}, stream=s_single)
    out_single = "\n".join(
        " ".join(ln.split()) for ln in s_single.getvalue().splitlines()
    )
    assert "Baseline comparison:" in out_single
    assert "- mode: single_run" in out_single
    assert "- workload_matched: false" in out_single
    assert "- workload_mismatches: max_tokens, cache_policy" in out_single
    assert "METRIC BASELINE CANDIDATE DELTA PCT_CHANGE" in out_single
    assert "ttft_seconds 0.200s 0.150s -0.050s -25.0%" in out_single
    assert (
        "overall_output_tokens_per_second 40.00 tok/s 50.00 tok/s +10.00 tok/s +25.0%"
        in out_single
    )
    assert "truncation_rate 0.0% 0.0% +0.0pp -" in out_single

    trials_data = {
        "result_version": "trials-v1",
        "route_name": "demo",
        "trial_success": True,
        "trials": [
            {
                "ordinal": 0,
                "status": "ok",
                "counts": {"planned": 1, "succeeded": 1},
                "metrics": {
                    "ttft_seconds": {"p50": 0.120},
                    "latency_seconds": {"p50": 0.400, "p99": 0.600},
                    "overall_output_tokens_per_second": 52.0,
                    "success_rate": 1.0,
                },
            }
        ],
        "comparison": {
            "status": "inconclusive",
            "reasons": ["background_load_uncontrolled"],
            "baseline_diff": {
                "mode": "trials",
                "baseline_id": "tr-base-1",
                "baseline_file": "/tmp/base-trials.json",
                "workload_matched": True,
                "workload_mismatches": [],
                "metrics": {
                    "ttft_seconds": {
                        "unit": "seconds",
                        "baseline": 0.200,
                        "candidate": 0.120,
                        "delta": -0.080,
                        "pct_change": -40.0,
                        "range_overlap": False,
                    },
                    "overall_output_tokens_per_second": {
                        "unit": "tokens/second",
                        "baseline": 48.0,
                        "candidate": 52.0,
                        "delta": 4.0,
                        "pct_change": 8.333,
                        "range_overlap": True,
                    },
                },
            },
        },
    }
    s_trials = StringIO()
    pretty.print_pretty_trials({"data": trials_data}, stream=s_trials)
    out_trials = "\n".join(
        " ".join(ln.split()) for ln in s_trials.getvalue().splitlines()
    )
    assert "- baseline_diff:" not in out_trials
    assert "Baseline comparison:" in out_trials
    assert "METRIC BASELINE CANDIDATE DELTA PCT_CHANGE OVERLAP" in out_trials
    assert "ttft_seconds 0.200s 0.120s -0.080s -40.0% no" in out_trials
    assert (
        "overall_output_tokens_per_second 48.00 tok/s 52.00 tok/s +4.00 tok/s +8.3% yes"
        in out_trials
    )

    unk_data = json.loads(json.dumps(single_data))
    unk_data["comparison"]["comparable"] = None
    unk_data["comparison"]["reason"] = "baseline_workload_unknown"
    unk_data["comparison"]["baseline_diff"]["workload_matched"] = None
    unk_data["comparison"]["baseline_diff"]["workload_mismatches"] = []
    unk_data["comparison"]["baseline_diff"]["workload_unknown_fields"] = [
        "timeout_seconds"
    ]
    unk_data["comparison"]["baseline_diff"]["execution_complete"] = True
    unk_data["comparison"]["baseline_diff"]["execution_mismatches"] = []
    s_unk = StringIO()
    pretty.print_pretty_benchmark({"data": unk_data}, stream=s_unk)
    out_unk = "\n".join(" ".join(ln.split()) for ln in s_unk.getvalue().splitlines())
    assert "- workload_matched: unknown" in out_unk
    assert "- workload_unknown_fields: timeout_seconds" in out_unk
    assert "- execution_complete: true" in out_unk
    assert "- execution_mismatches:" not in out_unk

    inc_data = json.loads(json.dumps(single_data))
    inc_data["comparison"]["baseline_diff"]["workload_mismatches"] = []
    inc_data["comparison"]["baseline_diff"]["execution_complete"] = False
    inc_data["comparison"]["baseline_diff"]["execution_mismatches"] = [
        "baseline_incomplete",
        "candidate_incomplete",
    ]
    s_inc = StringIO()
    pretty.print_pretty_benchmark({"data": inc_data}, stream=s_inc)
    out_inc = "\n".join(" ".join(ln.split()) for ln in s_inc.getvalue().splitlines())
    assert "- workload_matched: false" in out_inc
    assert "- execution_complete: false" in out_inc
    assert (
        "- execution_mismatches: baseline_incomplete, candidate_incomplete" in out_inc
    )


def test_projection_preserves_benign_urls_and_user_kv_run_command() -> None:
    from gpustack_ctl.models import configuration_identity as ci

    cfg = {
        "backend": "vLLM",
        "backend_parameters": [
            "--otlp-traces-endpoint=http://jaeger.internal:4318/v1/traces"
        ],
        "env": {"run_command": "custom_value", "APP_MODE": "prod"},
        "worker_selector": {"run_command": "ws_value"},
        "gpu_selector": {"run_command": "gs_value"},
        "gpu_type_selector": {"run_command": "gts_value"},
        "run_command": "vllm serve /models/qwen --port {{port}}",
    }
    rev = {
        "version": 3,
        "hash": ci.configuration_digest(cfg),
        "configuration": cfg,
        "missing_fields": [],
        "missing_field_reasons": {},
    }
    env_doc = {
        "ok": True,
        "data": {
            "configuration_revision": rev,
            "env": {"run_command": "top_level_env_val"},
            "default_env": {"run_command": "default_env_val"},
            "meta": {"run_command": "top_level_meta_val"},
            "backend_parameters": [
                "--otlp-traces-endpoint=http://jaeger.internal:4318/v1/traces",
            ],
        },
        "meta": {"command": "gpustackctl deploy apply"},
    }
    pub = projection.project_deployment_response(env_doc)
    p_rev = pub["data"]["configuration_revision"]
    p_cfg = p_rev["configuration"]

    # Benign URL path preserved in backend_parameters; credentials still redacted on public_deployment_output
    assert p_cfg["backend_parameters"] == [
        "--otlp-traces-endpoint=http://jaeger.internal:4318/v1/traces"
    ]
    assert (
        pub["data"]["backend_parameters"][0]
        == "--otlp-traces-endpoint=http://jaeger.internal:4318/v1/traces"
    )
    pub_cred = projection.public_deployment_output(
        {"backend_parameters": ["--proxy=http://user:secret@proxy.internal:8080/path"]}
    )
    assert "user:secret" not in pub_cred["backend_parameters"][0]
    assert "[REDACTED_URL]" in pub_cred["backend_parameters"][0]

    # User KV maps keep literal "run_command" keys untouched
    assert p_cfg["env"]["run_command"] == "custom_value"
    assert p_cfg["worker_selector"]["run_command"] == "ws_value"
    assert p_cfg["gpu_selector"]["run_command"] == "gs_value"
    assert p_cfg["gpu_type_selector"]["run_command"] == "gts_value"
    assert pub["data"]["env"]["run_command"] == "top_level_env_val"
    assert pub["data"]["default_env"]["run_command"] == "default_env_val"
    assert pub["data"]["meta"]["run_command"] == "top_level_meta_val"

    # Real run_command is summarized and projected_configuration_hash validates
    assert ci.is_projected_run_command(p_cfg["run_command"])
    assert p_rev["projected_configuration_hash"] == ci.configuration_digest(p_cfg)
    assert ci._rev_error(p_rev) is None
    assert ci.compare_configuration_revisions(rev, p_rev)["status"] == "matched"


def test_envelope_nan_null_guards_and_pretty_trials_metric_separation() -> None:
    from unittest.mock import patch

    from gpustack_ctl.core.errors import ValidationError
    from gpustack_ctl.output.envelope import EventStream, print_json, print_pretty

    with pytest.raises(ValueError):
        print_json({"ok": True, "val": float("nan")}, stream=StringIO())

    for bad_data in (None, {"result_version": []}):
        buf = StringIO()
        print_pretty(
            {"ok": False, "errors": [{"message": "bad report"}], "data": bad_data},
            stream=buf,
        )
        assert "bad report" in buf.getvalue()

    err_out = StringIO()
    with patch("sys.stderr", err_out):
        EventStream(err_out, jsonl=False).error(
            ValidationError(
                "bad", details={"instances": None, "suggested_commands": None}
            )
        )
    assert "[error] bad" in err_out.getvalue()

    r1 = {
        "overall_output_tokens_per_second": 10.0,
        "request_output_tokens_per_second": {"p50": 100.0},
    }
    r2 = {
        "overall_output_tokens_per_second": None,
        "request_output_tokens_per_second": {"p50": 500.0},
    }
    out = StringIO()
    pretty.print_pretty_trials(
        {
            "data": {
                "trials": [
                    {"benchmark": {"metrics": r1}},
                    {"benchmark": {"metrics": r2}},
                ]
            }
        },
        stream=out,
    )
    assert "- mean_output_tokens_per_second: 10.00 tokens/second" in out.getvalue()
