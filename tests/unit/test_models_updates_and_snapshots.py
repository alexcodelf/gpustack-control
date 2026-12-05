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
