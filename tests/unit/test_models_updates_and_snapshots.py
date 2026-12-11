"""Unit tests for model updates, configuration schemas, snapshots, and restore."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from gpustack_ctl.core.errors import APIError as _A
from gpustack_ctl.core.errors import CLIError as _C
from gpustack_ctl.core.errors import UserActionRequiredError as _U
from gpustack_ctl.core.errors import ValidationError as _V
from gpustack_ctl.core.file_input import (
    overwrite_private_file_atomic as _ovw,
)
from gpustack_ctl.core.file_input import (
    write_private_file_atomic as _wpf,
)
from gpustack_ctl.deploy import deployment_change as dc
from gpustack_ctl.models import configuration_identity as ci
from gpustack_ctl.models import configuration_snapshot as cs
from gpustack_ctl.models import model_update_payload as mup
from gpustack_ctl.models import restoration_verification as rv

from . import fakes as _f


def _svc() -> _f.FakeGPUStackService:
    s = _f.FakeGPUStackService()
    up = dict(local_path="/models/demo", cluster_id=1, backend="vllm")
    s.models[10].update(up | {"owner_principal_id": 1})
    s.routes[7]["owner_principal_id"] = s.clusters[1]["owner_principal_id"] = 1
    l1 = "INFO 2026-09-20 00:00:00 [api_server.py:1] non-default args: {'max_model_len': 131072, 'kv_cache_dtype': 'fp8'}\n"
    l2 = "INFO 2026-09-20 00:00:01 [llm_engine.py:2] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=131072, kv_cache_dtype=fp8, enforce_eager=False, speculative_config=None\n"
    s.logs_by_instance[20] = l1 + l2
    return s


def _fail(exc: type[Any], fn: object, *a: object, **kw: object) -> Any:
    with pytest.raises(exc) as ei:
        fn(*a, **kw)  # type: ignore[operator]
    return ei.value


def _doc_with_body(extra_props: dict | None = None) -> dict:
    doc = _f.make_openapi_spec(extended_docs=True)
    sch = {"$ref": "#/components/schemas/ModelUpdate"}
    doc["paths"]["/v2/models/{id}"]["put"]["requestBody"] = {
        "content": {"application/json": {"schema": sch}}
    }
    props = doc["components"]["schemas"]["ModelUpdate"]["properties"]
    for f, sp in ci.MODEL_UPDATE_SCHEMA.items():
        if sp.kind == "int":
            props[f] = {"type": "integer"}
        elif sp.kind == "bool":
            props[f] = {"type": "boolean"}
        elif f in {"backend_parameters", "categories", "lora_list"}:
            props[f] = {"type": "array", "items": {"type": "string"}}
        else:
            props[f] = {"type": "string"}
    if extra_props:
        props.update(extra_props)
    return doc


def test_backend_parameters_and_env_meta_checks() -> None:
    cases = (
        (None, None),
        (["--max-model-len=8192", "--enforce-eager"], None),
        (["--compilation-config.mode=1"], None),
        (["--no-enforce-eager", "--enforce-eager"], "invalid_backend_parameters"),
        (["--hf-token=hf_secret"], "redacted_secret"),
        (["--worker-plugin=custom.Plugin"], "unsafe_value"),
        (["--compilation-config", '{"inductor_passes":{"x":1}}'], "unsafe_value"),
        (["--compilation-config", '{"api_key":"secret"}'], "redacted_secret"),
        (["bad-arg"], "invalid_backend_parameters"),
    )
    for params, exp in cases:
        assert ci.backend_parameters_issue(params, "vLLM") == exp
        assert ci.backend_parameters_replayable(params, "vLLM") is (exp is None)
    assert ci.environment_issue(None) is None
    assert ci.environment_issue({"FOO": "bar"}) is None
    assert ci.environment_issue({"A=B": "1"}) == "invalid_environment"
    assert ci.environment_issue("bad") == "invalid_environment"
    m_ok = dict(max_model_len=4096, gpustack_control_selection="recommended")
    assert ci.metadata_replayable(m_ok)
    assert not ci.metadata_replayable({"max_model_len": 0})
    assert not ci.metadata_replayable({"unknown_key": "x"})
    assert ci.normalize_source("modelscope") == "model_scope"
    assert ci.neutral_value("roles", None) and not ci.neutral_value("roles", [])
    nf = next(iter(ci.NEUTRAL_FIELDS))
    rp_ok = {
        "default": ci.NEUTRAL_FIELDS[nf],
        "anyOf": [ci._REV_MEMBERS[nf], {"type": "null"}],
    }
    assert ci.reviewed_property(nf, rp_ok)
    assert not ci.reviewed_property(nf, "bad")
    assert not ci.reviewed_property("unknown_x", {})
    assert not ci.reviewed_property(nf, {**rp_ok, "default": "bad"})
    rb = dict(replicas=1, start_cron="* * * * *")
    ga = dict(type="A100", accelerator_sliced_memory_percentage=101)
    gb = dict(
        type="A100",
        accelerator_partitioned_profile="p",
        accelerator_sliced_memory_percentage=50,
    )
    kv_b = dict(enabled=True, mode="local", cache_service_id=1)
    sc1, sc2 = (
        dict(enabled=True, baseline_replicas=1, rules=[{}]),
        dict(enabled=True, baseline_replicas=1, rules=[rb]),
    )
    bad_reqs = (
        "bad",
        {},
        {"unknown_f": 1},
        {nf: []},
        {"replicas": -1},
        {"backend": "   "},
        {"access_policy": "bad"},
        {"backend_parameters": "not-list"},
        {"backend_parameters": [""]},
        {"lora_list": ["not-dict"]},
        {"lora_list": [{"lora_name": ""}]},
        {"lora_list": [{"lora_name": "a", "source": "s3"}]},
        {"scaling_schedule": {"enabled": True}},
        {"scaling_schedule": sc1},
        {"scaling_schedule": sc2},
        {"gpu_type_selector": {}},
        {"gpu_type_selector": ga},
        {"gpu_type_selector": gb},
        {"extended_kv_cache": {"mode": "shared"}},
        {"extended_kv_cache": kv_b},
        {"gpu_selector": {"gpu_ids": [""]}},
        {"speculative_config": {"algorithm": "bad"}},
        {"env": {1: "v"}},
    )
    for bad_req in bad_reqs:
        _fail(_V, ci.validate_model_update_request, bad_req)
    gn = ci.validate_model_update_request({"gpu_selector": {"gpus_per_replica": None}})
    ln = ci.validate_model_update_request(
        {"lora_list": [{"lora_name": "a", "source": "modelscope"}]}
    )
    assert gn["gpu_selector"] is None and ln["lora_list"][0]["source"] == "model_scope"


def test_schema_evidence_and_revision_comparison() -> None:
    s = _svc()
    doc = _f.make_openapi_spec(extended_docs=True)
    ev = ci.schema_evidence(doc, "https://gpu.example/v2")
    assert ev is not None and ev["server_url"] == "https://gpu.example"
    ci.validate_schema_evidence(ev, server_url="https://gpu.example")
    assert ci.unmodeled_schema_fields(ev) == set()
    assert ci.read_configuration_schema(s.adapter, force=True) is not None
    _fail(_V, ci.validate_schema_evidence, {**ev, "fingerprint": "bad"})
    base = dict(local_path="/models/demo", cluster_id=1, backend="vllm")
    bp = ["--max-model-len=4096"]
    m1 = _f.make_model(
        **base,
        backend_parameters=bp,
        meta={"gpustack_control_selection": "recommended"},
    )
    m2 = _f.make_model(
        **base,
        backend_parameters=bp,
        meta={"gpustack_control_selection": "recommended", "max_model_len": 4096},
    )
    r1 = ci.configuration_revision(m1, schema=ev, require_complete=True)
    r2 = ci.configuration_revision(m2, schema=ev, require_complete=True)
    assert r1["complete"]
    assert ci.compare_configuration_revisions(r1, r2)["status"] == "mismatched"
    cmp_s = ci.compare_configuration_revisions(r1, r2, allow_runtime_meta_sync=True)
    assert cmp_s["status"] == "matched"
    r_unk = {
        **r1,
        "missing_fields": ["env"],
        "missing_field_reasons": {"env": "redacted_secret"},
        "complete": False,
    }
    assert ci.compare_configuration_revisions(r_unk, r1)["status"] == "unknown"
    assert ci.schema_evidence({"openapi": "2.0"}, "https://gpu.example") is None
    assert (
        ci.schema_evidence(
            {"openapi": "3.1.0", "components": {}}, "https://gpu.example"
        )
        is None
    )
    for bad_s in (
        {"anyOf": []},
        {"additionalProperties": True},
        {"$ref": "#/other/X"},
        {"allOf": []},
        {"properties": {1: {}}},
        {"readOnly": True, "properties": {}},
    ):
        _fail(ValueError, ci.writable_schema_properties, {}, bad_s)
    sub = {
        "properties": {
            "a": {"type": "string"},
            "ro": {"type": "string", "readOnly": True},
        }
    }
    doc_ao = {
        "components": {"schemas": {"Sub": sub}},
        "allOf": [
            {"$ref": "#/components/schemas/Sub"},
            {"properties": {"b": {"type": "integer"}}},
        ],
    }
    assert ci.writable_schema_properties(doc_ao, doc_ao) == {"a", "b"}


def test_model_update_payload_validation_and_persistence(tmp_path: Path) -> None:
    s = _svc()
    doc = _doc_with_body(
        {
            "extra_ro": {"type": "string", "readOnly": True},
            "custom_x": {"type": "string"},
        }
    )
    assert "replicas" in mup.model_update_properties(doc)[1]
    assert mup.is_read_only(
        doc["components"]["schemas"]["ModelUpdate"]["properties"]["extra_ro"]
    )
    vp = mup.validate_model_update_patch
    for bad_patch in ({"id": 1}, {"extra_ro": "v"}):
        _fail(_V, vp, bad_patch, openapi_document=doc)
    _fail(_V, vp, {"undeclared": 1}, openapi_document=doc, require_openapi=True)
    assert vp({"custom_x": "ok"}, openapi_document=doc) == {"custom_x": "ok"}
    req = mup.ModelUpdateRequest(
        dict(replicas=2, backend_parameters=["--max-model-len=4096"])
    )
    s.openapi_spec = doc
    vc = mup.validate_model_update_capabilities
    vc(s.adapter, req)
    prep = mup.prepare_model_update(s.models[10], req)
    mup.submit_model_update(s.adapter, model_id=10, prepared=prep)
    after = mup.read_verified_model_update(s.adapter, model_id=10, prepared=prep)
    assert after["replicas"] == 2
    pe = _fail(
        _C,
        mup.verify_model_update_persistence,
        {**after, "replicas": 99},
        prep,
        model_id=10,
    )
    assert pe.details["reason"] == "fields_not_persisted"
    p = argparse.ArgumentParser()
    mup.register_model_update_options(p)
    a1 = ["--replicas", "2", "--backend-parameter=--tp=2", "--patch-json"]
    ns1 = p.parse_args([*a1, '{"description":"hi"}'])
    assert mup.build_model_update_request(ns1).all_values()["description"] == "hi"
    oa_ep = ("GET", "/openapi.json")
    s.status_overrides[oa_ep] = 404
    req_c = mup.ModelUpdateRequest({}, patch={"custom_x": "v"})
    assert _fail(_C, vc, s.adapter, req_c).details["reason"] == "schema_unavailable"
    nf = next(iter(ci.NEUTRAL_FIELDS))
    vg = next(iter(ci.MODEL_UPDATE_VERSION_GATED_FIELDS))
    empty_oa = _doc_with_body({})
    empty_oa["components"]["schemas"]["ModelUpdate"]["properties"].pop(vg, None)
    vcs = mup.validate_model_update_server_capabilities
    assert (
        _fail(_C, vcs, [vg], openapi_document=empty_oa).details["reason"]
        == "model_update_fields_unsupported"
    )
    doc_ro = _doc_with_body({vg: {"type": "string", "readOnly": True}})
    assert (
        _fail(_C, vcs, [vg], openapi_document=doc_ro).details["reason"]
        == "model_update_fields_read_only"
    )
    doc_ur = _doc_with_body({nf: {"type": "string"}})
    assert (
        _fail(_C, vcs, [nf], openapi_document=doc_ur).details["reason"]
        == "unreviewed_field_schema"
    )
    for bad_p in ("not-map", {"": 1}):
        _fail(_V, vp, bad_p)
    assert vp({"extra": 1}) == {"extra": 1}
    s.status_overrides[oa_ep] = httpx.Response(500, json={})
    _fail(_A, vc, s.adapter, req_c)
    s.status_overrides.clear()
    kv_o = {"type": "object", "properties": {"enabled": {"type": "boolean"}}}
    s.openapi_spec = _doc_with_body({"extended_kv_cache": kv_o})
    _fail(
        _C,
        vc,
        s.adapter,
        mup.ModelUpdateRequest({"extended_kv_cache": {"mode": "local"}}),
    )
    cust_m = _f.make_model(
        name="m0", source="local_path", local_path="/m", backend="Custom"
    )
    cust_m |= dict(run_command="serve", lora_list=[{"lora_name": "m0:ad1"}])
    ov = dict(name="m1", source="huggingface", huggingface_repo_id="a/b")
    pl_r = mup.build_model_update_payload(cust_m, overrides=ov)
    assert pl_r["backend"] == "Custom" and pl_r["local_path"] is None
    assert pl_r["lora_list"][0]["lora_name"] == "ad1"
    _fail(
        _V,
        mup.build_model_update_payload,
        cust_m,
        overrides={"huggingface_repo_id": "a/b"},
    )
    pf_p = tmp_path / "patch.json"
    _wpf(pf_p, '{"description": "pf"}\n', label="patch")
    a2 = ["--patch-file", str(pf_p), "--restart-on-error", "false"]
    a2 += ["--backend-parameters-json", '["--tp=1"]']
    req2 = mup.build_model_update_request(p.parse_args(a2))
    assert req2.patch_dict()["description"] == "pf"
    assert req2.as_dict()["restart_on_error"] is False
    for bad_cli in (
        "--restart-on-error maybe",
        "--replicas abc",
        "--backend-parameters-json [1]",
    ):
        _fail(_V, mup.build_model_update_request, p.parse_args(bad_cli.split()))


def test_configuration_snapshot_create_load_and_validate(tmp_path: Path) -> None:
    s = _svc()
    sp = tmp_path / "snap.json"
    skw = dict(
        route_name="demo", model_id=None, server_url=s.base_url, organization_id=None
    )
    out, warns = cs.create_snapshot(s.client, **skw, path=sp)
    assert out["snapshot"]["restoration_complete"] and warns == []
    loaded = cs.load_snapshot(sp)
    assert loaded["snapshot_id"] == out["snapshot"]["snapshot_id"]
    assert cs.restoration_assessment(loaded)["status"] == "plan_available"
    _fail(_V, cs.create_snapshot, s.client, **skw, path=sp)
    bad = tmp_path / "bad.json"
    _wpf(bad, "{bad json", label="bad")
    _fail(_V, cs.load_snapshot, bad)
    s.models[10]["env"] = {"OPENAI_API_KEY": "sk-secret-123"}
    sp2 = tmp_path / "snap_blk.json"
    sk2 = dict(
        route_name=None, model_id=10, server_url=s.base_url, organization_id=None
    )
    out2, warns2 = cs.create_snapshot(s.client, **sk2, path=sp2)
    assert not out2["snapshot"]["restoration_complete"]
    assert warns2[0]["code"] == "snapshot_not_restorable"
    assert cs.restoration_assessment(out2["snapshot"])["blockers"][0]["field"] == "env"


def test_verify_restoration_success_and_blockers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = _svc()
    ak = _f.make_api_key(
        id=402, name="inf", scope=["inference"], allowed_model_names=["demo"]
    )
    s.api_keys[402] = ak
    sp = tmp_path / "base.json"
    skw = dict(
        route_name="demo", model_id=None, server_url=s.base_url, organization_id=None
    )
    snap = cs.create_snapshot(s.client, **skw, path=sp)[0]["snapshot"]
    pk = dict(snapshot_path=str(sp), server_url=s.base_url, organization_id=None)
    plan = dc.build_restore_plan(s.client, **pk)[0]
    rev = ci.configuration_revision(
        s.models[10],
        schema=ci.read_configuration_schema(s.adapter),
        require_complete=True,
    )
    rcpt = dict(
        plan_id=plan["plan_id"], plan_hash=plan["plan_hash"], phase="no_changes"
    )
    rcpt |= dict(identity=plan["target_identity"], request_outcome="succeeded")
    rcpt["verification"] = dict(configuration="matched", configuration_revision=rev)

    def _vr(sv: _f.FakeGPUStackService, **kw: Any) -> Any:
        dk = dict(plan=plan, applied_result=rcpt, management_base_url=sv.base_url)
        dk["inference_api_key"] = "inf-secret-value"
        return rv.verify_restoration(sv.client, **(dk | kw))

    res = _vr(s)[0]
    assert res["restore_success"] and res["inference_request_count"] == 1
    assert snap["snapshot_id"] == res["snapshot_id"]
    for bad_rcpt in (
        {**rcpt, "request_outcome": "failed"},
        {**rcpt, "plan_hash": "0" * 64},
        {**rcpt, "phase": "written"},
    ):
        _fail(_C, _vr, s, applied_result=bad_rcpt)
    _fail(_V, _vr, s, inference_api_key=" ")
    pf, rf = tmp_path / "plan.json", tmp_path / "rcpt.json"
    _ovw(pf, json.dumps(plan) + "\n", label="plan")
    _ovw(rf, json.dumps(rcpt) + "\n", label="rcpt")
    rv_p = tmp_path / "rv.json"
    c1 = f"models restore-verify --plan-file {pf} --result-file {rv_p}"
    cmd = f"{c1} --apply-result-file {rf} --api-key-stdin --output json".split()
    c, _, _, p = _f.invoke_cli(cmd, service=s, stdin_text="inf-secret-value\n")
    assert c == 0 and p["data"]["restore_success"]
    _fail(_C, _vr, s, management_base_url="https://other.example")
    s_bad = _svc()
    s_bad.api_keys[402] = ak
    chat_ep = ("POST", "/v1/chat/completions")

    def _ki(_r: httpx.Request) -> httpx.Response:
        raise KeyboardInterrupt()

    s_bad.status_overrides[chat_ep] = _ki
    ki_s = _fail(_U, _vr, s_bad)
    assert (
        ki_s.details["reason"] == "stream_interrupted"
        and ki_s.data["remote_consumption_unknown"]
    )
    s_bad.status_overrides[chat_ep] = httpx.Response(500, json={"error": "fail"})
    assert _fail(_C, _vr, s_bad).data["smoke"]["smoke_success"] is False

    def _ki_smk(*_a: object, **_k: object) -> object:
        raise KeyboardInterrupt()

    monkeypatch.setattr(
        "gpustack_ctl.inference.inference_smoke.run_inference_smoke", _ki_smk
    )
    assert _fail(_U, _vr, s).details["reason"] == "restore_verification_interrupted"


def _cli(s: _f.FakeGPUStackService, line: str) -> tuple[int, dict]:
    c, _, _, p = _f.invoke_cli([*line.split(), "--output", "json"], service=s)
    return c, p


def test_update_snapshot_and_restore_plan_cli(tmp_path: Path) -> None:
    s = _svc()
    c, p = _cli(s, "models update --id 10 --replicas 2 --dry-run --wait")
    assert (
        c != 0 and p["errors"][0]["details"]["reason"] == "dry_run_conflicts_with_wait"
    )
    c, p = _cli(
        s, "models update --id 10 --description hi --yes --wait --wait-timeout 5"
    )
    assert c == 0 and p["data"]["wait"]["ready"]
    sp, rp = tmp_path / "s.json", tmp_path / "rp.json"
    c, p = _cli(s, f"models snapshot create --route demo --save-to {sp}")
    assert c == 0 and p["data"]["snapshot"]["restoration_complete"]
    c, p = _cli(s, f"models snapshot show {sp}")
    assert c == 0 and p["data"]["restoration"]["status"] == "plan_available"
    c, p = _cli(s, f"models restore-plan --snapshot-file {sp} --save-to {rp}")
    assert c == 0 and p["data"]["plan"]["plan_kind"] == "restore"
    ov = dict(local_path="/models/demo", cluster_id=1, backend="vllm")
    assert cs.validate_snapshot(_f.make_snapshot(model_overrides=ov)) is None


def test_incremental_model_update_cli_and_validation() -> None:
    s = _svc()
    s.models[10]["backend_parameters"] = [
        "--trust-remote-code",
        "--max-model-len",
        "4096",
        "--no-enforce-eager",
        "--disable-log-requests",
    ]
    s.models[10]["env"] = {"EXISTING_VAR": "keep", "OPENAI_API_KEY": "sk-secret-123"}

    # Preview incremental backend_parameters and env changes with --dry-run (no PUT, secrets redacted)
    cmd_dry = [
        "models",
        "update",
        "--id",
        "10",
        "--set-backend-parameter=--max-model-len=8192",
        "--set-backend-parameter=--enforce-eager",
        "--remove-backend-parameter=--disable-log-requests",
        "--remove-backend-parameter=--not-there",
        "--set-env",
        "VLLM_USE_RUST_FRONTEND=1",
        "--unset-env",
        "MISSING_ENV",
        "--dry-run",
        "--output",
        "json",
    ]
    c, _, _, p = _f.invoke_cli(cmd_dry, service=s)
    assert c == 0 and p["data"]["remote_write"] is False
    wcodes = {w["code"] for w in p["warnings"]}
    assert wcodes == {"backend_parameter_not_found", "env_key_not_found"}
    aft = p["data"]["model_after"]
    assert aft["backend_parameters"] == [
        "--trust-remote-code",
        "--max-model-len=8192",
        "--enforce-eager",
    ]
    assert aft["env"]["VLLM_USE_RUST_FRONTEND"] == "1"
    assert aft["env"]["EXISTING_VAR"] == "keep"
    assert "OPENAI_API_KEY" not in aft["env"] and "sk-secret-123" not in json.dumps(p)
    assert not any(r.method == "PUT" and "/v2/models/10" in r.url.path for r in s.calls)

    # Apply incremental edits via CLI with --yes
    cmd_apply = [*cmd_dry[:-3], "--yes", "--output", "json"]
    c, _, _, p = _f.invoke_cli(cmd_apply, service=s)
    assert c == 0 and p["data"]["phase"] == "written"
    assert s.models[10]["backend_parameters"] == [
        "--trust-remote-code",
        "--max-model-len=8192",
        "--enforce-eager",
    ]
    assert s.models[10]["env"] == {
        "EXISTING_VAR": "keep",
        "OPENAI_API_KEY": "sk-secret-123",
        "VLLM_USE_RUST_FRONTEND": "1",
    }

    # Unsetting a sensitive key removes it from remote env without leaking secrets in JSON output
    c, _, _, p = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--unset-env",
            "OPENAI_API_KEY",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c == 0 and p["data"]["phase"] == "written"
    assert "sk-secret-123" not in json.dumps(p)
    assert "OPENAI_API_KEY" not in s.models[10]["env"]
    env_cs = p["data"]["change_summary"]["fields"][0]
    assert env_cs["values_projected"] is True
    assert env_cs["removed_keys"] == ["OPENAI_API_KEY"]
    assert env_cs["added_keys"] == [] and env_cs["changed_keys"] == []
    assert p["data"]["change_summary"]["removed_entry_count"] == 1
    assert "removed 1 collection entry" in p["summary"]

    # Pure no-op incremental update skips PUT and reports phase=no_changes
    puts_before = sum(1 for r in s.calls if r.method == "PUT")
    cmd_noop = [
        "models",
        "update",
        "--id",
        "10",
        "--set-backend-parameter=--max-model-len=8192",
        "--remove-backend-parameter=--missing-flag",
        "--unset-env",
        "NO_SUCH_KEY",
        "--yes",
        "--output",
        "json",
    ]
    c, _, _, p = _f.invoke_cli(cmd_noop, service=s)
    puts_after = sum(1 for r in s.calls if r.method == "PUT")
    assert c == 0 and puts_after == puts_before
    assert p["data"]["phase"] == "no_changes"
    assert p["data"]["request_outcome"] == "not_sent"
    assert p["data"]["change_summary"]["changed_count"] == 0
    assert {w["code"] for w in p["warnings"]} == {
        "backend_parameter_not_found",
        "env_key_not_found",
    }

    # Preserve None on no-op when model had backend_parameters=None / env=None
    s.models[10]["backend_parameters"] = None
    s.models[10]["env"] = None
    c, _, _, p = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--remove-backend-parameter=--missing",
            "--unset-env",
            "MISSING",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c == 0 and p["data"]["phase"] == "no_changes"
    assert p["data"]["model_after"]["backend_parameters"] is None
    assert p["data"]["model_after"]["env"] is None

    # Standalone register_model_update_options parity + offline validation rejections
    par = argparse.ArgumentParser()
    mup.register_model_update_options(par)
    ns = par.parse_args(["--set-backend-parameter=--tp=2", "--set-env", "A=1"])
    req_par = mup.build_model_update_request(ns)
    assert req_par.set_backend_parameters == ("--tp=2",) and req_par.set_env == {
        "A": "1"
    }

    req_before = len(s.calls)
    bad_cmds = [
        ["--backend-parameter=--tp=1", "--set-backend-parameter=--tp=2"],
        ["--backend-parameters-json", "[]", "--remove-backend-parameter=--tp"],
        [
            "--set-backend-parameter=--enforce-eager",
            "--remove-backend-parameter=--no-enforce-eager",
        ],
        ["--remove-backend-parameter=tp"],
        ["--remove-backend-parameter=--tp 2"],
        ["--remove-backend-parameter=--tp\n2"],
        ["--env-json", "{}", "--set-env", "A=1"],
        ["--set-env", "A=1", "--unset-env", "A"],
        ["--set-env", "NO_EQUALS"],
        ["--unset-env", "A=1"],
        ["--set-backend-parameter=--max-model-len 8192"],
        ["--backend-parameter=--max-model-len 8192"],
        ["--set-backend-parameter=--api-key=sec123"],
        ["--set-backend-parameter=--worker-plugin=evil"],
        ["--set-env", "OPENAI_API_KEY=sk-secret-123"],
        ["--set-env", "MY_VAR=hf_abcdefghijklmnop"],
        ["--set-env", f"BIG={'x' * 8200}"],
    ]
    for extra in bad_cmds:
        c, _, _, _ = _f.invoke_cli(
            ["models", "update", "--id", "10", "--yes", "--output", "json", *extra],
            service=s,
        )
        assert c == 2, f"Expected usage/validation exit 2 for {extra}"
    assert len(s.calls) == req_before
    assert ci.backend_parameters_issue(["--max-model-len 8192"], "vLLM") is None
    _fail(_V, mup.ModelUpdateRequest, {"backend_parameters": ["--max-model-len 8192"]})

    # Quoted spaces inside JSON '=' values stay valid
    c_sp, _, _, _ = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--set-backend-parameter",
            '--speculative-config={"method": "mtp"}',
            "--dry-run",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_sp == 0

    # Delete-only backend_parameters path still checks merged result for residual secrets
    s.models[10]["backend_parameters"] = ["--api-key=secret", "--max-model-len=4096"]
    c_rem_sec, _, _, p_rem_sec = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--remove-backend-parameter=--max-model-len",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert (
        c_rem_sec == 2
        and p_rem_sec["errors"][0]["details"]["reason"] == "redacted_secret"
    )
    c_rem_ok, _, _, p_rem_ok = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--remove-backend-parameter=--api-key",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_rem_ok == 0 and p_rem_ok["data"]["model_after"]["backend_parameters"] == [
        "--max-model-len=4096"
    ]

    # Wait error on no_changes reports write_performed=False and request_outcome=not_sent
    s.models[10]["replicas"] = 0
    s.models[10]["backend_parameters"] = ["--max-model-len=8192"]
    c_nw, _, _, p_nw = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--set-backend-parameter=--max-model-len=8192",
            "--wait",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_nw == 2
    assert p_nw["errors"][0]["details"]["write_performed"] is False
    assert p_nw["errors"][0]["details"]["request_outcome"] == "not_sent"

    # Legacy space-separated server entry can be replaced or removed via incremental flags
    s.models[10]["replicas"] = 1
    s.models[10]["backend_parameters"] = ["--max-model-len 4096", "--trust-remote-code"]
    c_rep_l, _, _, p_rep_l = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--set-backend-parameter=--max-model-len=8192",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_rep_l == 0
    assert p_rep_l["data"]["model_after"]["backend_parameters"] == [
        "--max-model-len=8192",
        "--trust-remote-code",
    ]

    s.models[10]["backend_parameters"] = ["--max-model-len 4096", "--trust-remote-code"]
    c_rem_l, _, _, p_rem_l = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--remove-backend-parameter=--max-model-len",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_rem_l == 0
    assert p_rem_l["data"]["model_after"]["backend_parameters"] == [
        "--trust-remote-code"
    ]


def test_verify_restoration_when_route_omits_effective_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = _svc()
    s.routes[7].pop("effective_name", None)
    s.status_overrides[("GET", "/v2/my-models/7")] = httpx.Response(
        200,
        json={"id": 7, "name": "team-a/demo", "owner_principal_id": 1},
    )
    s.api_keys[402] = _f.make_api_key(
        id=402,
        name="inf",
        scope=["inference"],
        allowed_model_names=["team-a/demo"],
    )
    sp = tmp_path / "base.json"
    skw = dict(
        route_name=None, model_id=10, server_url=s.base_url, organization_id=None
    )
    cs.create_snapshot(s.client, **skw, path=sp)
    plan = dc.build_restore_plan(
        s.client, snapshot_path=str(sp), server_url=s.base_url, organization_id=None
    )[0]
    assert plan["target_identity"]["effective_name"] is None
    rev = ci.configuration_revision(
        s.models[10],
        schema=ci.read_configuration_schema(s.adapter),
        require_complete=True,
    )
    rcpt = dict(
        plan_id=plan["plan_id"],
        plan_hash=plan["plan_hash"],
        phase="no_changes",
        identity=plan["target_identity"],
        request_outcome="succeeded",
        verification=dict(configuration="matched", configuration_revision=rev),
    )

    def _run_vr() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return rv.verify_restoration(
            s.client,
            plan=plan,
            applied_result=rcpt,
            management_base_url=s.base_url,
            inference_api_key="inf-secret-value",
        )

    res = _run_vr()[0]
    assert res["restore_success"] is True
    assert res["smoke"]["model"] == "team-a/demo"
    assert res["smoke"]["route"]["route_name"] == "demo"

    from gpustack_ctl.inference import inference_smoke as ismk

    orig_smoke = ismk.run_inference_smoke

    def _bad_model(*a: object, **kw: object) -> tuple[dict[str, Any], list[Any]]:
        smk, ws = orig_smoke(*a, **kw)
        return {**smk, "model": "demo"}, ws

    monkeypatch.setattr(ismk, "run_inference_smoke", _bad_model)
    assert _fail(_U, _run_vr).details["reason"] == "restore_smoke_unverified"

    def _bad_route_name(*a: object, **kw: object) -> tuple[dict[str, Any], list[Any]]:
        smk, ws = orig_smoke(*a, **kw)
        return {**smk, "route": {**smk["route"], "route_name": "other"}}, ws

    monkeypatch.setattr(ismk, "run_inference_smoke", _bad_route_name)
    assert _fail(_U, _run_vr).details["reason"] == "restore_smoke_unverified"


def test_models_update_wait_roles_and_read_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gpustack_ctl.deploy import deployment_readiness as dr

    s = _svc()
    s.models[10].update(
        {
            "replicas": 2,
            "ready_replicas": 2,
            "state": "not_ready",
            "roles": [
                {"name": "prefill", "replicas": 1},
                {"name": "decode", "replicas": 1},
            ],
            "role_status": {
                "prefill": {"ready": 0, "desired": 1},
                "decode": {"ready": 1, "desired": 1},
            },
        }
    )
    c, p = _cli(
        s,
        "models update --id 10 --description updated --wait --wait-timeout 0 --yes",
    )
    assert c != 0
    assert p["data"]["wait"] == {"requested": True, "ready": False}
    assert p["errors"][0]["details"]["write_performed"] is True
    assert p["errors"][0]["details"]["request_outcome"] == "succeeded"

    # Normalized model missing roles/state passed directly to wait_for_existing_model_readiness
    norm_m = {"id": 10, "name": "demo", "replicas": 2, "ready_replicas": 2}
    _fail(
        _C,
        dr.wait_for_existing_model_readiness,
        s.client,
        initial_model=norm_m,
        default_route_name="demo",
        timeout_seconds=0.0,
        interval_seconds=0.01,
    )

    # disaggregation.readiness='all' checks desired per role even when state == running
    s.models[10].update(
        {
            "state": "running",
            "disaggregation": {"readiness": "all"},
            "role_status": {
                "prefill": {"ready": 1, "desired": 2},
                "decode": {"ready": 1, "desired": 1},
            },
        }
    )
    c_dis, p_dis = _cli(
        s,
        "models update --id 10 --description updated2 --wait --wait-timeout 0 --yes",
    )
    assert c_dis != 0 and p_dis["data"]["wait"]["ready"] is False

    # Ready roles model passes models update --wait
    s.models[10]["role_status"] = {
        "prefill": {"ready": 2, "desired": 2},
        "decode": {"ready": 1, "desired": 1},
    }
    c_ok, p_ok = _cli(
        s,
        "models update --id 10 --description ready --wait --wait-timeout 1 --wait-interval 0.01 --yes",
    )
    assert c_ok == 0 and p_ok["data"]["wait"]["ready"] is True
    assert p_ok["data"]["wait"]["readiness"]["phase"] == "ready"

    # Raw model refresh during --wait respects --wait-timeout
    s_to = _svc()
    get_cnt = {"n": 0}

    def _slow_after_write(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/v2/models/10":
            get_cnt["n"] += 1
            if get_cnt["n"] >= 4:
                import time

                time.sleep(0.15)
        return httpx.Response(200, json=s_to.models[10])

    s_to.status_overrides[("GET", "/v2/models/10")] = _slow_after_write
    monkeypatch.setattr(dr, "SINGLE_OBSERVATION_TIMEOUT_SECONDS", 0.05)
    c_to, p_to = _cli(
        s_to,
        "models update --id 10 --description slow --wait --wait-timeout 0.05 --wait-interval 0.01 --yes",
    )
    assert c_to != 0
    assert p_to["errors"][0]["details"]["reason"] == "readiness_read_timeout"


def test_backend_parameters_error_messages_and_untouched_legacy_entries() -> None:
    s = _svc()
    non_size_cases = (
        ["--backend-parameters-json", '["not-a-flag"]'],
        ["--backend-parameters-json", '["--tp=1", "--tp=2"]'],
        ["--backend-parameter=--max-model-len 4096"],
    )
    for extra in non_size_cases:
        c, _, _, p = _f.invoke_cli(
            ["models", "update", "--id", "10", "--yes", "--output", "json", *extra],
            service=s,
        )
        assert c == 2
        assert p["errors"][0]["details"]["reason"] == "invalid_backend_parameters"
        assert "exceed size limits" not in p["errors"][0]["message"]

    c_cc, _, _, p_cc = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--yes",
            "--output",
            "json",
            "--backend-parameters-json",
            '["--compilation-config", "{bad"]',
        ],
        service=s,
    )
    assert c_cc == 2
    assert p_cc["errors"][0]["details"]["reason"] == "invalid_backend_parameters"
    assert "compilation-config" in p_cc["errors"][0]["message"]
    assert "exceed size limits" not in p_cc["errors"][0]["message"]

    too_many = json.dumps([f"--f{i}=1" for i in range(129)])
    too_long = json.dumps([f"--x={'a' * 8200}"])
    for big_json in (too_many, too_long):
        c_b, _, _, p_b = _f.invoke_cli(
            [
                "models",
                "update",
                "--id",
                "10",
                "--yes",
                "--output",
                "json",
                "--backend-parameters-json",
                big_json,
            ],
            service=s,
        )
        assert c_b == 2
        assert p_b["errors"][0]["details"]["reason"] == "invalid_backend_parameters"
        assert "exceed size limits" in p_b["errors"][0]["message"]

    # Untouched legacy space-separated entry survives unrelated --set-backend-parameter and no-op --remove-backend-parameter
    s.models[10]["backend_parameters"] = [
        "--max-model-len 4096",
        "--trust-remote-code",
    ]
    c_set, _, _, p_set = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--set-backend-parameter=--dtype=float16",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_set == 0 and p_set["data"]["phase"] == "written"
    assert p_set["data"]["model_after"]["backend_parameters"] == [
        "--max-model-len 4096",
        "--trust-remote-code",
        "--dtype=float16",
    ]

    s.models[10]["backend_parameters"] = [
        "--max-model-len 4096",
        "--trust-remote-code",
    ]
    puts_before = sum(1 for r in s.calls if r.method == "PUT")
    c_noop, _, _, p_noop = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--remove-backend-parameter=--nonexistent",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_noop == 0
    assert sum(1 for r in s.calls if r.method == "PUT") == puts_before
    assert p_noop["data"]["phase"] == "no_changes"
    assert p_noop["data"]["request_outcome"] == "not_sent"
    assert p_noop["warnings"][0]["code"] == "backend_parameter_not_found"
    assert p_noop["data"]["model_after"]["backend_parameters"] == [
        "--max-model-len 4096",
        "--trust-remote-code",
    ]

    # Delete-only removing another flag still preserves untouched legacy entry
    c_del, _, _, p_del = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--remove-backend-parameter=--trust-remote-code",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_del == 0
    assert p_del["data"]["model_after"]["backend_parameters"] == [
        "--max-model-len 4096"
    ]

    # Delete-only no-op still enforces residual secret and size checks
    s.models[10]["backend_parameters"] = ["--api-key secret", "--trust-remote-code"]
    puts_before = sum(1 for r in s.calls if r.method == "PUT")
    c_sec, _, _, p_sec = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--remove-backend-parameter=--nonexistent",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_sec == 2 and p_sec["errors"][0]["details"]["reason"] == "redacted_secret"
    assert sum(1 for r in s.calls if r.method == "PUT") == puts_before

    s.models[10]["backend_parameters"] = [f"--f{i}=1" for i in range(129)]
    c_sz, _, _, p_sz = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--remove-backend-parameter=--nonexistent",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_sz == 2
    assert p_sz["errors"][0]["details"]["reason"] == "invalid_backend_parameters"
    assert "exceed size limits" in p_sz["errors"][0]["message"]
    assert sum(1 for r in s.calls if r.method == "PUT") == puts_before

    # Whole-collection validation remains strict
    s.models[10]["backend_parameters"] = ["--trust-remote-code"]
    c_wc, _, _, p_wc = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--backend-parameters-json",
            '["--max-model-len 4096"]',
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_wc == 2
    assert p_wc["errors"][0]["details"]["reason"] == "invalid_backend_parameters"
    assert "exceed size limits" not in p_wc["errors"][0]["message"]


def test_remove_backend_parameter_flag_and_exact_value_matching() -> None:
    s = _svc()
    s.models[10]["backend_parameters"] = [
        "--tp",
        "2",
        "--tp=4",
        "--max-model-len=8192",
        "--dtype bfloat16",
        "--trust-remote-code",
    ]

    # Exact --flag=VALUE removes matching normalized entries only
    c, _, _, p = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--remove-backend-parameter=--tp=2",
            "--remove-backend-parameter=--dtype=bfloat16",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c == 0
    assert s.models[10]["backend_parameters"] == [
        "--tp=4",
        "--max-model-len=8192",
        "--trust-remote-code",
    ]
    assert p["warnings"] == []

    # Value mismatch preserves existing parameter, warns, and skips PUT on pure no-op
    puts_before = sum(1 for r in s.calls if r.method == "PUT")
    c_nm, _, _, p_nm = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--remove-backend-parameter=--max-model-len=4096",
            "--remove-backend-parameter=--token=mysecretvalue123",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    puts_after = sum(1 for r in s.calls if r.method == "PUT")
    assert c_nm == 0 and puts_after == puts_before
    assert p_nm["data"]["phase"] == "no_changes"
    assert {w["code"] for w in p_nm["warnings"]} == {"backend_parameter_not_found"}
    assert "mysecretvalue123" not in json.dumps(p_nm)

    # Multiple distinct --flag=VALUE removals for the same canonical flag are allowed,
    # while duplicate exact entries or mixing bare --flag with --flag=VALUE fail as bp_dup
    s.models[10]["backend_parameters"] = ["--tp=2", "--tp=4", "--tp=8"]
    c_multi, _, _, _ = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--remove-backend-parameter=--tp=2",
            "--remove-backend-parameter=--tp=4",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_multi == 0
    assert s.models[10]["backend_parameters"] == ["--tp=8"]

    for dup_args in (
        ["--remove-backend-parameter=--tp=2", "--remove-backend-parameter=--tp=2"],
        ["--remove-backend-parameter=--tp", "--remove-backend-parameter=--tp=2"],
        ["--remove-backend-parameter=--tp=2", "--remove-backend-parameter=--tp"],
    ):
        c_dup, _, _, _ = _f.invoke_cli(
            ["models", "update", "--id", "10", *dup_args, "--yes", "--output", "json"],
            service=s,
        )
        assert c_dup == 2

    # Flag-only removal removes all canonical entries with that flag
    s.models[10]["backend_parameters"] = [
        "--tp",
        "2",
        "--tp=4",
        "--trust-remote-code",
    ]
    c_all, _, _, _ = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--remove-backend-parameter=--tp",
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_all == 0
    assert s.models[10]["backend_parameters"] == ["--trust-remote-code"]

    # Set + remove conflict rejects canonical flag collisions across --flag and --flag=VAL
    for rem in ("--remove-backend-parameter=--tp", "--remove-backend-parameter=--tp=4"):
        c_cf, _, _, p_cf = _f.invoke_cli(
            [
                "models",
                "update",
                "--id",
                "10",
                "--set-backend-parameter=--tp=2",
                rem,
                "--yes",
                "--output",
                "json",
            ],
            service=s,
        )
        assert c_cf == 2
        assert p_cf["errors"][0]["details"]["fields"] == ["tp"]


def test_image_name_and_backend_version_mutual_exclusion_preflight() -> None:
    s = _svc()
    puts0 = sum(1 for r in s.calls if r.method == "PUT")

    # Reject explicit non-null image_name + backend_version together even when model has neither
    s.models[10]["backend_version"] = None
    s.models[10]["image_name"] = None
    c_both, _, _, p_both = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            '{"image_name":"custom/vllm:1","backend_version":"0.11.0"}',
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_both == 2
    assert p_both["errors"][0]["details"]["reason"] == "image_backend_version_conflict"

    # Reject non-null image_name when model already has truthy backend_version
    s.models[10]["backend_version"] = "0.11.0"
    s.models[10]["image_name"] = None
    c_ib, _, _, p_ib = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            '{"image_name":"custom/vllm:1"}',
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_ib == 2
    assert p_ib["errors"][0]["details"]["reason"] == "image_backend_version_conflict"
    assert sum(1 for r in s.calls if r.method == "PUT") == puts0

    # Allow setting image_name when backend_version=None is explicitly cleared
    c_clr_bv, _, _, _ = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            '{"image_name":"custom/vllm:1","backend_version":null}',
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_clr_bv == 0
    assert s.models[10]["image_name"] == "custom/vllm:1"
    assert s.models[10]["backend_version"] is None

    # Allow setting image_name when switching backend even if existing model had backend_version
    s.models[10]["backend"] = "vllm"
    s.models[10]["backend_version"] = "0.11.0"
    s.models[10]["image_name"] = None
    c_sw1, _, _, _ = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            '{"backend":"sglang","image_name":"custom/sglang:1"}',
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_sw1 == 0
    assert s.models[10]["backend"] == "sglang"
    assert s.models[10]["image_name"] == "custom/sglang:1"

    # Reject non-null backend_version when existing model has truthy image_name
    s.models[10]["backend"] = "vllm"
    s.models[10]["image_name"] = "custom/vllm:1"
    s.models[10]["backend_version"] = None
    puts_mid = sum(1 for r in s.calls if r.method == "PUT")
    c_bi, _, _, p_bi = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            '{"backend_version":"0.12.0"}',
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_bi == 2
    assert p_bi["errors"][0]["details"]["reason"] == "image_backend_version_conflict"
    assert sum(1 for r in s.calls if r.method == "PUT") == puts_mid

    # Allow setting backend_version when clearing image_name=null or switching backend
    c_clr_img, _, _, _ = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            '{"backend_version":"0.12.0","image_name":null}',
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_clr_img == 0
    assert s.models[10]["backend_version"] == "0.12.0"
    assert s.models[10]["image_name"] is None

    s.models[10]["image_name"] = "custom/vllm:1"
    s.models[10]["backend_version"] = None
    c_sw2, _, _, _ = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            '{"backend":"sglang","backend_version":"0.4.0"}',
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_sw2 == 0
    assert s.models[10]["backend_version"] == "0.4.0"

    # Allow updating image_name when image_name was already truthy on existing model
    s.models[10]["backend"] = "vllm"
    s.models[10]["image_name"] = "custom/vllm:1"
    s.models[10]["backend_version"] = "0.11.0"
    c_keep_img, _, _, _ = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            '{"image_name":"custom/vllm:2"}',
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_keep_img == 0
    assert s.models[10]["image_name"] == "custom/vllm:2"

    # Allow clearing both to null together
    c_nulls, _, _, _ = _f.invoke_cli(
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            '{"image_name":null,"backend_version":null}',
            "--yes",
            "--output",
            "json",
        ],
        service=s,
    )
    assert c_nulls == 0
    assert s.models[10]["image_name"] is None
    assert s.models[10]["backend_version"] is None


def test_run_command_validation_snapshot_parity_and_restore(tmp_path: Path) -> None:
    for ok_cmd in (
        None,
        "",
        "python3 -m sglang.launch_server --model-path /models/qwen --port {{port}}",
        "vllm serve /models/hf_qwen_7b --compilation-config '{\"level\": 3}' --port {{port}}",
        'python3 -m custom.srv --label "model: {{model_name}}"',
        "vllm serve hf_internal_testing_model --port {{port}}",
        "vllm serve /models/qwen --served-model-name sk-model-v2-large --port {{port}}",
        "vllm serve /models/qwen --served-model-name=sk-model-v2-large --port {{port}}",
        "vllm serve /models/qwen --model-name sk-model-v2-large --port {{port}}",
        "vllm serve /models/qwen --bos-token-id 1 --eos-token-id 2 --pad-token-id 0 --max-tokens 1024 --token-healing",
        "vllm serve /models/qwen --label '$HOME' --port {{port}}",
        r"vllm serve /models/qwen --label \$HOME --port {{port}}",
        "python3 -m custom.srv -- -c literal",
    ):
        assert ci.run_command_issue(ok_cmd) is None, ok_cmd

    for bad_cmd in (
        123,
        ["serve"],
        "   ",
        "x" * 4097,
        "serve\nrm -rf /",
        "serve\rrm -rf /",
        "serve\x00rm",
        "serve\x1b[31m",
        'serve "unclosed',
        "serve; rm -rf /",
        "serve && id",
        "serve || id",
        "serve | cat",
        "serve > /tmp/out",
        "serve < /tmp/in",
        "serve $(whoami)",
        'serve "`id`"',
        "serve --dir $HOME",
        "serve --dir ${IFS}",
        "serve --arg $1",
        'serve --arg "$HOME"',
        "FOO=1 python3 app.py",
        "env FOO=1 python3 app.py",
        "sh -c 'vllm serve /m'",
        "/bin/bash -c 'vllm serve /m'",
        "env zsh -c 'vllm serve /m'",
        "/usr/bin/env dash -c 'vllm serve /m'",
        "eval vllm serve /m",
        "exec vllm serve /m",
        "python -c 'import os'",
        "python3 -c 'import os'",
        "/usr/bin/python3.11 -c 'import os'",
        "env python3 -c 'import os'",
        "node -e 'process.exit(1)'",
        "perl -e 'print 1'",
        "ruby -e 'puts 1'",
        "php -e 'echo 1'",
        "lua -e 'print(1)'",
        "awk -e '{print}'",
    ):
        assert ci.run_command_issue(bad_cmd) == "unsafe_value", bad_cmd

    jwt_tok = "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123signature"
    for sec_cmd in (
        "serve --note [REDACTED]",
        "serve [REDACTED_CREDENTIAL]",
        "serve [REDACTED_URL]",
        "serve --url https://user:pass@gpu.example/model",
        "serve --api-key supersecret123",
        "env OPENAI_API_KEY=sk-secret123456 serve",
        "DB_PASS=hunter2 python3 app.py",
        "/usr/bin/env OPENAI_KEY=plainval serve",
        "FOO=sk-secret123456 serve",
        "serve --db-pass hunter2",
        "serve --db-pass=hunter2",
        "serve --basic-auth myval",
        "serve --aws-cred myval",
        "serve -k mysecret",
        "serve -p mypass",
        "serve --opt=hf_secret123456",
        f"serve --header {jwt_tok}",
        f"serve --opt={jwt_tok}",
        "vllm serve /models/qwen --served-model-name sk-proj-abc-def",
        "vllm serve /models/qwen --served-model-name sk-live-abc-def",
        "vllm serve /models/qwen --served-model-name sk-test-abc-def",
        "vllm serve /models/qwen --served-model-name sk-ant-abc-def",
    ):
        assert ci.run_command_issue(sec_cmd) == "redacted_secret", sec_cmd

    # Empty / None run_command preserves exact v3 snapshot hash and empty_external_fields
    s_compat = _svc()
    sch = ci.read_configuration_schema(s_compat.adapter)
    s_compat.models[10]["run_command"] = None
    rev_none = ci.configuration_revision(s_compat.models[10], schema=sch)
    s_compat.models[10]["run_command"] = ""
    rev_empty = ci.configuration_revision(s_compat.models[10], schema=sch)
    assert rev_none == rev_empty
    assert rev_none["version"] == 3
    assert "run_command" in rev_none["empty_external_fields"]
    assert "run_command" not in rev_none["configuration"]
    expected_cfg = dict(rev_none["configuration"])
    assert rev_none["hash"] == ci.configuration_digest(expected_cfg)

    # Safe single-line run_command projects into v3 snapshot and clears back to "" on restore
    s = _svc()
    s.models[10]["backend"] = "custom"
    s.models[10]["backend_version"] = None
    sp_empty = tmp_path / "snap_empty_rc.json"
    out_e, _ = cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        path=sp_empty,
    )
    assert out_e["snapshot"]["restoration_complete"] is True
    assert "run_command" in out_e["snapshot"]["empty_external_configuration_fields"]

    cmd = "python3 -m custom_srv --model /models/demo --port {{port}}"
    s.models[10]["run_command"] = cmd
    sp_cmd = tmp_path / "snap_cmd.json"
    cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        path=sp_cmd,
    )
    snap_c = cs.load_snapshot(sp_cmd)
    assert snap_c["restoration_complete"] is True
    assert snap_c["configuration"]["run_command"] == cmd
    assert snap_c["configuration_revision"]["version"] == 3
    assert "run_command" not in snap_c["empty_external_configuration_fields"]

    # _rev_error validates version, non-empty string, projected summary, and run_command safety
    rev_c = snap_c["configuration_revision"]
    assert ci._rev_error({**rev_c, "version": 2}) == "configuration_policy"
    proj_cfg = {**rev_c["configuration"], "run_command": ci.run_command_summary(cmd)}
    rev_proj = {
        **rev_c,
        "configuration": proj_cfg,
        "projected_configuration_hash": ci.configuration_digest(proj_cfg),
    }
    assert ci._rev_error(rev_proj) is None
    assert ci.compare_configuration_revisions(rev_proj, rev_proj)["status"] == "matched"
    assert ci._rev_error({**rev_c, "configuration": proj_cfg}) == "configuration_hash"
    tampered_cfg = {**proj_cfg, "replicas": 99}
    assert (
        ci._rev_error({**rev_proj, "configuration": tampered_cfg})
        == "configuration_hash"
    )
    bad_proj_cfg = {
        **rev_c["configuration"],
        "run_command": {"present": True, "length": 0, "sha256": "0" * 64},
    }
    assert (
        ci._rev_error(
            {
                **rev_c,
                "configuration": bad_proj_cfg,
                "hash": ci.configuration_digest(bad_proj_cfg),
            }
        )
        == "configuration_policy"
    )
    bad_empty_cfg = {**rev_c["configuration"], "run_command": ""}
    assert (
        ci._rev_error(
            {
                **rev_c,
                "configuration": bad_empty_cfg,
                "hash": ci.configuration_digest(bad_empty_cfg),
            }
        )
        == "configuration_policy"
    )
    bad_inj_cfg = {**rev_c["configuration"], "run_command": "serve; rm -rf /"}
    assert (
        ci._rev_error(
            {
                **rev_c,
                "configuration": bad_inj_cfg,
                "hash": ci.configuration_digest(bad_inj_cfg),
            }
        )
        == "configuration_policy"
    )

    # Restore against empty-run_command snapshot emits run_command="" and clears cleanly
    rp = dc.build_restore_plan(
        s.client,
        snapshot_path=str(sp_empty),
        server_url=s.base_url,
        organization_id=None,
    )[0]
    assert rp["changes"] == {"run_command": ""}
    assert rp["configuration_after"] == cs.load_snapshot(sp_empty)["configuration"]
    dc.apply_model_change_plan(
        s.client, plan=rp, confirmed=True, expected_url=s.base_url
    )
    assert s.models[10]["run_command"] == ""
    rp_noop = dc.build_restore_plan(
        s.client,
        snapshot_path=str(sp_empty),
        server_url=s.base_url,
        organization_id=None,
    )[0]
    assert rp_noop["status"] == "no_changes"

    # Schema-less snapshot restore also clears run_command back to ""
    s_ns = _svc()
    s_ns.models[10]["backend"] = "custom"
    s_ns.models[10]["backend_version"] = None
    s_ns.status_overrides[("GET", "/openapi.json")] = httpx.Response(404, json={})
    sp_ns = tmp_path / "snap_noschema.json"
    cs.create_snapshot(
        s_ns.client,
        route_name="demo",
        model_id=None,
        server_url=s_ns.base_url,
        organization_id=None,
        path=sp_ns,
    )
    s_ns.models[10]["run_command"] = cmd
    rp_ns = dc.build_restore_plan(
        s_ns.client,
        snapshot_path=str(sp_ns),
        server_url=s_ns.base_url,
        organization_id=None,
    )[0]
    assert rp_ns["changes"] == {"run_command": ""}


def test_legacy_space_backend_parameters_and_boolean_negation_conflicts(
    tmp_path: Path,
) -> None:
    # P1-4a: 0.1.0 legacy "--flag value" entries remain valid on read/snapshot/compare without mutating list/hash
    s = _svc()
    s.models[10]["backend_parameters"] = ["--max-model-len 4096"]
    assert ci.backend_parameter_items(["--max-model-len 4096"]) == [
        ("max-model-len", "4096")
    ]
    assert ci.backend_parameters_issue(["--max-model-len 4096"], "vLLM") is None
    assert (
        ci.backend_parameters_issue(["--max-model-len\n4096"], "vLLM")
        == "invalid_backend_parameters"
    )
    assert (
        ci.backend_parameters_issue(["--max-model-len   "], "vLLM")
        == "invalid_backend_parameters"
    )

    sch = ci.read_configuration_schema(s.adapter)
    rev = ci.configuration_revision(s.models[10], schema=sch, require_complete=True)
    assert rev["complete"] is True
    assert rev["configuration"]["backend_parameters"] == ["--max-model-len 4096"]
    assert rev["hash"] == ci.configuration_digest(rev["configuration"])
    assert ci.compare_configuration_revisions(rev, rev)["status"] == "matched"

    sp = tmp_path / "legacy-bp-snap.json"
    out, warns = cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        path=sp,
    )
    assert out["snapshot"]["restoration_complete"] is True and warns == []
    loaded = cs.load_snapshot(sp)
    assert loaded["configuration"]["backend_parameters"] == ["--max-model-len 4096"]
    assert (
        ci.compare_configuration_revisions(loaded["configuration_revision"], rev)[
            "status"
        ]
        == "matched"
    )

    # New write inputs still enforce strict "--flag=value" syntax
    _fail(_V, mup.ModelUpdateRequest, {"backend_parameters": ["--max-model-len 4096"]})
    _fail(
        _V,
        mup.ModelUpdateRequest,
        set_backend_parameters=("--max-model-len 4096",),
    )

    # P3-2: Generalized boolean negation conflict detection across any --flag / --no-flag pair
    assert (
        ci.backend_parameters_issue(
            ["--enable-prefix-caching", "--no-enable-prefix-caching"], "vLLM"
        )
        == "invalid_backend_parameters"
    )
    assert (
        ci.backend_parameters_issue(
            ["--no-enable-prefix-caching", "--enable-prefix-caching"], "vLLM"
        )
        == "invalid_backend_parameters"
    )
    _fail(
        _V,
        mup.ModelUpdateRequest,
        {
            "backend_parameters": [
                "--enable-prefix-caching",
                "--no-enable-prefix-caching",
            ]
        },
    )
    _fail(
        _V,
        mup.ModelUpdateRequest,
        set_backend_parameters=("--enable-prefix-caching",),
        remove_backend_parameters=("--no-enable-prefix-caching",),
    )


def test_r2_run_command_wrappers_interp_and_projected_comparison() -> None:
    # P1-10: legitimate python -m / script args with -c or -e must pass
    for ok_cmd in (
        "python3 -m custom.srv -c /etc/config.yaml",
        "python3 -u -m custom.srv -c /etc/config.yaml",
        "python3 -um custom.srv -c /etc/config.yaml",
        "python3 -Wonce -m custom.srv -c /etc/config.yaml",
        "python3 /app/serve.py -c /etc/config.yaml",
        "node /app/server.js -e prod --port 8000",
        "perl /app/serve.pl -e prod",
    ):
        assert ci.run_command_issue(ok_cmd) is None, ok_cmd

    # P1-10: wrapper / split-string / short-option cluster bypasses rejected as unsafe_value
    for bad_cmd in (
        "env -S 'sh -c id'",
        "env --split-string='vllm serve /m'",
        "/usr/bin/ENV -S 'vllm serve /m'",
        "fish -c 'vllm serve /m'",
        "busybox sh -c 'vllm serve /m'",
        "busybox awk 'BEGIN{system(\"id\")}'",
        "awk '{print}'",
        "gawk '{print}'",
        "mawk '{print}'",
        "python3 -W ignore -c 'import os'",
        "python3 -X utf8 -Ic 'import os'",
        "python3 -uc 'print(1)'",
        "perl -pe 's/a/b/'",
        "perl -ne 'print'",
        "perl -le 'print 1'",
        "perl -E 'say 1'",
        "ruby -pe 'puts 1'",
        "ruby -ne 'puts 1'",
        "ruby -E utf-8",
        "node --eval 'process.exit(1)'",
        "node --eval=1",
        "node -ip '1+1'",
        "node --print '1+1'",
        "node --print=1",
        "node -r dotenv --print 1",
        "php -r 'echo 1;'",
        "php --run 'echo 1;'",
        "php -nr 'echo 1;'",
        "lua -ie 'print(1)'",
    ):
        assert ci.run_command_issue(bad_cmd) == "unsafe_value", bad_cmd

    # P1-10: env flags before secret assignments still classify as redacted_secret
    for sec_cmd in (
        "env - DB_PASS=hunter2 serve",
        "env -C /tmp DB_PASS=hunter2 serve",
        "env -u FOO DB_PASS=hunter2 serve",
        "env --chdir=/tmp DB_PASS=hunter2 serve",
        "env -a myarg DB_PASS=hunter2 serve",
        "/usr/bin/ENV - DB_PASS=hunter2 serve",
    ):
        assert ci.run_command_issue(sec_cmd) == "redacted_secret", sec_cmd

    # P1-R3: compare_configuration_revisions correlates raw vs projected run_command and guards raw hash
    s = _svc()
    sch = ci.read_configuration_schema(s.adapter)
    cmd = "python3 -m custom_srv --model /models/demo --port {{port}}"
    s.models[10]["backend"] = "Custom"
    s.models[10]["backend_version"] = None
    s.models[10]["backend_parameters"] = ["--max-model-len=4096"]
    s.models[10]["run_command"] = cmd
    rev_raw = ci.configuration_revision(s.models[10], schema=sch)
    proj_cfg = {**rev_raw["configuration"], "run_command": ci.run_command_summary(cmd)}
    rev_proj = {
        **rev_raw,
        "configuration": proj_cfg,
        "projected_configuration_hash": ci.configuration_digest(proj_cfg),
    }

    assert ci.compare_configuration_revisions(rev_raw, rev_proj) == {
        "status": "matched",
        "fields": [],
    }
    assert ci.compare_configuration_revisions(rev_proj, rev_raw) == {
        "status": "matched",
        "fields": [],
    }

    # Mismatched raw hash with matching projected summary must report mismatched run_command
    other_hash = "0" * 64 if rev_raw["hash"] != "0" * 64 else "1" * 64
    rev_proj_bad_h = {**rev_proj, "hash": other_hash}
    assert ci.compare_configuration_revisions(rev_raw, rev_proj_bad_h) == {
        "status": "mismatched",
        "fields": ["run_command"],
    }
    assert ci.compare_configuration_revisions(rev_proj, rev_proj_bad_h) == {
        "status": "mismatched",
        "fields": ["run_command"],
    }

    # Different run_command summary reports mismatched run_command
    other_proj_cfg = {
        **rev_raw["configuration"],
        "run_command": ci.run_command_summary(cmd + " --extra"),
    }
    rev_proj_other = {
        **rev_raw,
        "configuration": other_proj_cfg,
        "projected_configuration_hash": ci.configuration_digest(other_proj_cfg),
    }
    assert ci.compare_configuration_revisions(rev_raw, rev_proj_other) == {
        "status": "mismatched",
        "fields": ["run_command"],
    }

    # allow_runtime_meta_sync with raw vs projected run_command succeeds when meta syncs
    s_sync = _svc()
    s_sync.models[10].update(
        {
            "backend": "Custom",
            "backend_version": None,
            "backend_parameters": ["--max-model-len=4096"],
            "run_command": cmd,
            "meta": {**(s.models[10].get("meta") or {}), "max_model_len": 4096},
        }
    )
    rev_synced = ci.configuration_revision(s_sync.models[10], schema=sch)
    proj_synced_cfg = {
        **rev_synced["configuration"],
        "run_command": ci.run_command_summary(cmd),
    }
    rev_proj_synced = {
        **rev_synced,
        "configuration": proj_synced_cfg,
        "projected_configuration_hash": ci.configuration_digest(proj_synced_cfg),
    }
    assert ci.compare_configuration_revisions(
        rev_raw, rev_proj_synced, allow_runtime_meta_sync=True
    ) == {"status": "matched", "fields": []}


def test_r2_legacy_bp_trailing_space_backend_case_and_exact_removal() -> None:
    # P1-5: trailing whitespace in legacy backend_parameters must fail incremental validation
    model_ws = _f.make_model(id=10, backend_parameters=["--max-model-len   "])
    req_inc = mup.ModelUpdateRequest(set_backend_parameters=("--enforce-eager",))
    _fail(_V, mup.resolve_incremental_model_update, model_ws, req_inc)

    # P1-5: unmodified valid legacy "--flag value" survives incremental update
    model_leg = _f.make_model(id=10, backend_parameters=["--max-model-len 4096"])
    resolved, warns = mup.resolve_incremental_model_update(model_leg, req_inc)
    assert warns == []
    assert resolved.all_values()["backend_parameters"] == [
        "--max-model-len 4096",
        "--enforce-eager",
    ]

    # P2-2: case-insensitive backend comparison catches image_name vs backend_version conflict
    model_vllm = _f.make_model(
        id=10, backend="vLLM", backend_version="0.11.0", local_path="/models/demo"
    )
    err = _fail(
        _V,
        mup.build_model_update_payload,
        model_vllm,
        overrides={"backend": "vllm", "image_name": "custom/vllm:v1"},
    )
    assert err.details["reason"] == "image_backend_version_conflict"

    # Switching to a genuinely different backend still allows image_name
    pl_sw = mup.build_model_update_payload(
        model_vllm,
        overrides={"backend": "sglang", "image_name": "custom/sglang:v1"},
    )
    assert pl_sw["backend"] == "sglang" and pl_sw["image_name"] == "custom/sglang:v1"

    # P2-2: --remove-backend-parameter matches exact flag name (preserving no- prefix)
    model_pc = _f.make_model(id=10, backend_parameters=["--enable-prefix-caching"])
    req_rem_no = mup.ModelUpdateRequest(
        remove_backend_parameters=("--no-enable-prefix-caching",)
    )
    res_rem_no, warns_rem_no = mup.resolve_incremental_model_update(
        model_pc, req_rem_no
    )
    assert res_rem_no.all_values()["backend_parameters"] == ["--enable-prefix-caching"]
    assert [w["code"] for w in warns_rem_no] == ["backend_parameter_not_found"]

    # Removing the exact matching --no-flag still works
    model_nopc = _f.make_model(id=10, backend_parameters=["--no-enable-prefix-caching"])
    res_rem_ok, warns_rem_ok = mup.resolve_incremental_model_update(
        model_nopc, req_rem_no
    )
    assert res_rem_ok.all_values()["backend_parameters"] == []
    assert warns_rem_ok == []

    # --set-backend-parameter still replaces opposite boolean polarity via canonical key
    req_set_no = mup.ModelUpdateRequest(
        set_backend_parameters=("--no-enable-prefix-caching",)
    )
    res_set_no, warns_set_no = mup.resolve_incremental_model_update(
        model_pc, req_set_no
    )
    assert res_set_no.all_values()["backend_parameters"] == [
        "--no-enable-prefix-caching"
    ]
    assert warns_set_no == []
