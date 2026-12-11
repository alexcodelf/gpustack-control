"""Unit tests for runtime evidence, operation records, rollouts, and CLI handlers."""

from __future__ import annotations

import gzip
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from gpustack_ctl.core.errors import APIError as _A
from gpustack_ctl.core.errors import CLIError as _C
from gpustack_ctl.core.errors import UserActionRequiredError as _U
from gpustack_ctl.core.errors import ValidationError as _V
from gpustack_ctl.core.file_input import write_private_file_atomic as _wpf
from gpustack_ctl.deploy import deployment_change as dc
from gpustack_ctl.models import configuration_snapshot as cs
from gpustack_ctl.models import model_observation as mo
from gpustack_ctl.runtime import instance_rollout as ir
from gpustack_ctl.runtime import operation_records as rec_m
from gpustack_ctl.runtime import runtime_evidence as re_m

from . import fakes as _f

_LM1 = "INFO 2026-09-20 00:00:00 [api_server.py:1] non-default args: {'max_model_len': 8192, 'kv_cache_dtype': 'fp8', 'gpu_memory_utilization': 0.9}\n"
_LM2 = "INFO 2026-09-20 00:00:02 [llm_engine.py:3] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=8192, kv_cache_dtype=fp8, enforce_eager=False, speculative_config=None\n"
_LM = _LM1 + _LM2
_LF1 = "WARNING 2026-09-20 00:00:01 [platform.py:2] GPU-specific parameter is not supported on Ascend. parameter=disable_cascade_attn, value=True, action: resetting to False.\n"
_LF2 = "INFO 2026-09-20 00:00:02 [llm_engine.py:3] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=8192, kv_cache_dtype=fp8, enforce_eager=False, compilation_config={'cudagraph_mode': 'FULL_DECODE_ONLY', 'cudagraph_capture_sizes': [1, 2]}, speculative_config=SpeculativeConfig(method='mtp', num_spec_tokens=2)\n"
_LF3 = "INFO 2026-09-20 00:00:03 [gpu_model_runner.py:4] Graph capturing finished in 1.2 secs, took 0.5 GiB\n"
_LF = f"{_LM.splitlines()[0]}\n{_LF1}{_LF2}{_LF3}"


def _svc(*, bps: list[str] | None = None) -> _f.FakeGPUStackService:
    s = _f.FakeGPUStackService()
    bp = bps or ["--max-model-len=8192", "--kv-cache-dtype=fp8"]
    up = dict(
        local_path="/models/demo", cluster_id=1, backend="vllm", owner_principal_id=1
    )
    s.models[10].update(up | {"backend_parameters": bp})
    s.routes[7]["owner_principal_id"] = s.clusters[1]["owner_principal_id"] = 1
    s.api_keys[402] = _f.make_api_key(
        id=402, name="inf", scope=["inference"], allowed_model_names=["demo"]
    )
    s.logs_by_instance[20] = _LM
    return s


def _fail(exc: type[Any], fn: object, *a: object, **kw: object) -> Any:
    with pytest.raises(exc) as ei:
        fn(*a, **kw)  # type: ignore[operator]
    return ei.value


def _cp(s: _f.FakeGPUStackService) -> tuple[dict[str, Any], dict[str, Any]]:
    sel, chg = (
        mo.ModelSelector(model_id=10),
        {"backend_parameters": ["--max-model-len=8192"]},
    )
    pl = dc.build_model_change_plan(
        s.client, selector=sel, changes=chg, server_url=s.base_url, organization_id=None
    )[0]
    rc = dc.apply_model_change_plan(
        s.client, plan=pl, confirmed=True, expected_url=s.base_url
    )[0]
    return pl, rc


def _sn(s: _f.FakeGPUStackService, p: Path) -> None:
    k = dict(
        route_name="demo", model_id=None, server_url=s.base_url, organization_id=None
    )
    cs.create_snapshot(s.client, **k, path=p)


def _cli(s: _f.FakeGPUStackService, cmd: str, stdin_text: str = "") -> tuple[int, dict]:
    c, _, _, p = _f.invoke_cli(
        [*cmd.split(), "--output", "json"], service=s, stdin_text=stdin_text
    )
    return c, p


def _swap_del(s: _f.FakeGPUStackService, iid: int, *, log_m: bool = True) -> None:
    def _del(_r: httpx.Request) -> httpx.Response:
        s.instances.clear()
        s.instances[iid] = _f.make_instance(
            id=iid, name=f"demo-inst-{iid}", state="running"
        )
        if log_m:
            s.logs_by_instance[iid] = _LM
        return httpx.Response(204)

    s.status_overrides[("DELETE", "/v2/model-instances/20")] = _del


def test_runtime_evidence_startup_parsing_and_analysis() -> None:
    cc = '--compilation-config={"cudagraph_mode":"FULL_DECODE_ONLY"}'
    bp = ["--max-model-len=8192", "--kv-cache-dtype=fp8", "--disable-cascade-attn", cc]
    sc = dict(enabled=True, algorithm="mtp", num_draft_tokens=2)
    cfg = dict(backend="vllm", backend_parameters=bp, speculative_config=sc)
    parsed = re_m.parse_startup(cfg, _LF)
    assert parsed["status"] == "matched"
    assert parsed["backend_version_evidence"]["version"] == "v0.11.0"
    assert "compilation-config" in re_m.expected_sources(cfg)
    assert (
        re_m.parse_startup({"backend": "sglang"}, _LM)["reason"]
        == "runtime_probe_unsupported"
    )
    no_r = re_m.parse_startup(
        {"backend": "vllm", "backend_parameters": ["--max-model-len=8192"]}, "x\n"
    )
    assert no_r["reason"] == "runtime_startup_record_missing"
    mis = re_m.parse_startup(
        {"backend": "vllm", "backend_parameters": ["--max-model-len=4096"]}, _LM
    )
    assert mis["status"] == "mismatched"
    inst, ar = _f.make_instance(id=20, state="error"), re_m.analyze_runtime_evidence
    assert (
        ar(log_text="CUDA out of memory", selected_instance=inst)["probable_causes"][0][
            "code"
        ]
        == "insufficient_vram"
    )
    assert (
        ar(log_text="plain", selected_instance=inst)["status"]
        == "insufficient_evidence"
    )
    assert re_m.phase_for_runtime_cause("insufficient_vram") is not None
    dl_i = _f.make_instance(id=20, state="downloading", download_progress=45)
    assert ar(log_text="fetching", selected_instance=dl_i)["probable_causes"]
    st_i = _f.make_instance(id=20, state="starting", download_progress=100)
    assert ar(
        log_text="Started model instance on ports [8000]", selected_instance=st_i
    )["probable_causes"]
    assert ar(log_text="Repository Not Found on HuggingFace", selected_instance=inst)[
        "probable_causes"
    ]
    uo = re_m.unobservable_options(
        {"backend_parameters": ["--trust-remote-code", "--custom-arg=1"]}
    )
    assert uo == ["custom-arg"]
    assert re_m.runtime_support(cfg, {"run_command": "x"}) == ["run_command"]


def test_operation_records_and_rollout_journal(tmp_path: Path) -> None:
    rf_p = tmp_path / "out.json"
    with rec_m.reserve_result_file(str(rf_p)) as rf:
        rec_m.write_result_document(
            rf, {"ok": True, "data": {"x": 1}}, evidence={"id": 1}
        )
    assert (
        rec_m.load_verification_record(str(rf_p), require_private=True)["data"]["x"]
        == 1
    )
    rp = tmp_path / "rollout.json"
    base = _f.make_rollout()
    cr = rec_m.create_rollout_record(str(rp), base["spec"])
    assert rec_m.load_rollout_record(str(rp))["phase"] == "planned"
    assert not rec_m.observation_only(cr)
    bad_p, arr_p = tmp_path / "bad_r.json", tmp_path / "arr.json"
    _wpf(bad_p, json.dumps({**cr, "record_hash": "0" * 64}) + "\n", label="bad")
    _wpf(arr_p, "[1, 2]\n", label="arr")
    _fail(_V, rec_m.load_rollout_record, str(bad_p))
    with rec_m.locked_rollout(str(rp)) as store:
        store.record["phase"] = "complete"
        store.record["deletions"] = {"20": "gone"}
        store.record["replacements"] = [
            re_m.instance_generation(_f.make_instance(id=21))
        ]
        store.save()
    assert rec_m.load_rollout_record(str(rp))["phase"] == "complete"
    for fn, args, kw in (
        (rec_m.load_verification_record, ("-",), {}),
        (rec_m.load_verification_record, (str(bad_p),), {"max_bytes": 4}),
        (rec_m.load_user_json_record, ("-",), {"allow_stdin": False}),
        (rec_m.load_verification_record, (str(arr_p),), {}),
        (rec_m.extract_apply_receipt, ({"ok": False},), {}),
    ):
        _fail(_V, fn, *args, **kw)
    p_f, r_f = tmp_path / "p_l.json", tmp_path / "r_l.json"
    pl_l, rc_l = _cp(_svc())
    _wpf(p_f, json.dumps(pl_l) + "\n", label="pl")
    _wpf(r_f, json.dumps({**rc_l, "source_plan_file": str(p_f)}) + "\n", label="rl")
    lpr = rec_m.load_plan_and_receipt
    assert (
        lpr(None, None, linked_receipt_file=str(r_f))[0]["plan_id"] == pl_l["plan_id"]
    )
    b_lks = (
        {**rc_l, "request_outcome": "failed"},
        {**rc_l, "source_plan_file": "rel.json"},
        {**rc_l, "source_plan_file": str(p_f), "plan_id": "plan-bad"},
    )
    for i, blk in enumerate(b_lks):
        lf = tmp_path / f"lk_{i}.json"
        _wpf(lf, json.dumps(blk) + "\n", label="lk")
        _fail(_V, lpr, None, None, linked_receipt_file=str(lf))
    err_rf = tmp_path / "err_res.json"
    with pytest.raises(_V), rec_m.private_result_file(str(err_rf)):
        raise _V("fail-op", details={"reason": "bad_op"})
    assert json.loads(err_rf.read_text())["ok"] is False
    ov = tmp_path / "ov.json"
    with rec_m.reserve_result_file(str(ov)) as rf2:
        rec_m.write_result_document(rf2, {"a": 1}, evidence={"a": 1})
        rec_m.write_result_document(rf2, {"a": 2}, evidence={"a": 2})
    assert json.loads(ov.read_text())["a"] == 2
    rec_d = dict(snapshot_id="bad", snapshot_hash="0" * 64)
    rec_sp = {**base["spec"], "purpose": "recovery", "recovery": rec_d}
    _fail(_V, rec_m.validate_record, _f.make_rollout(spec=rec_sp))


def test_instance_rollout_prepare_execute_and_verify(tmp_path: Path) -> None:
    s = _svc()
    plan, rcpt = _cp(s)
    rf = str(tmp_path / "ro.json")
    ex, pr, vr_fn = ir.execute_rollout, ir.prepare_rollout, ir.verify_rollout_runtime
    prep = pr(s.client, plan=plan, applied_result=rcpt, path=rf)
    assert prep["rollout"]["phase"] == "planned"
    assert (
        ir.inspect_rollout(s.client, rf)["rollout"]["spec"]["identity"]["model_id"]
        == 10
    )
    for kw in (
        {"allow_downtime": False},
        {"allow_downtime": True, "require_observation_only": True},
    ):
        _fail(_U, ex, s.client, path=rf, confirmed=True, inference_api_key="inf", **kw)
    _swap_del(s, 21)
    ek = dict(
        confirmed=True, allow_downtime=True, timeout_seconds=5.0, interval_seconds=0.01
    )
    done = ex(s.client, path=rf, inference_api_key="inf-secret", **ek)
    assert (
        done["rollout"]["phase"] == "complete"
        and done["inference_preflight"] == "verified"
    )
    assert (
        ex(s.client, path=rf, require_observation_only=True, **ek)["operation_phase"]
        == "completed"
    )
    vr = vr_fn(s.client, path=rf, plan=plan, applied_result=rcpt)
    assert vr["status"] == "matched" and vr["instance_replacement"] == "verified"
    s2 = _svc(bps=["--max-model-len=8192"])
    s2.logs_by_instance[20] = _LM
    p2, r2 = _cp(s2)
    cv = ir.verify_runtime_configuration(
        s2.client, path=None, plan=p2, applied_result=r2
    )
    assert cv["status"] == "matched" and cv["instance_replacement"] == "not_required"
    s.status_overrides[("DELETE", "/v2/model-instances/21")] = 422
    rf2 = str(tmp_path / "ro2.json")
    pr(s.client, plan=plan, applied_result=rcpt, path=rf2)
    _fail(_C, ex, s.client, path=rf2, inference_api_key="inf", **ek)
    assert rec_m.load_rollout_record(rf2)["deletions"]["21"] == "rejected"
    for br in (
        {**rcpt, "request_outcome": "failed"},
        {**rcpt, "plan_hash": "0" * 64},
        {**rcpt, "phase": "no_changes"},
        {**rcpt, "verification": {}},
    ):
        _fail(_C, ir.correlate_receipt, s.client, plan, br)
    _fail(_V, pr, s.client, plan=plan, applied_result=rcpt, path=rf2, ttl_seconds=0)
    _fail(_V, pr, s.client, plan=plan, applied_result=rcpt, path=rf2, snapshot_path="x")
    _fail(_C, vr_fn, s.client, path=None, plan=plan, applied_result=rcpt)
    ca_b = {**plan["configuration_after"], "access_policy": "public"}
    bad_cf = {
        **plan,
        "changes": {"access_policy": "public"},
        "configuration_after": ca_b,
    }
    b_rc = {**rcpt, "plan_id": bad_cf["plan_id"], "plan_hash": bad_cf["plan_hash"]}
    _fail(_C, vr_fn, s.client, path=rf, plan=bad_cf, applied_result=b_rc)
    ca_vrc = {
        **plan["configuration_after"],
        "run_command": "python3 -m vllm.srv --port {{port}}",
    }
    bad_vrc = {
        **plan,
        "changes": {"run_command": ca_vrc["run_command"]},
        "configuration_after": ca_vrc,
    }
    b_vrc_rc = {
        **rcpt,
        "plan_id": bad_vrc["plan_id"],
        "plan_hash": bad_vrc["plan_hash"],
    }
    _fail(_C, vr_fn, s.client, path=rf, plan=bad_vrc, applied_result=b_vrc_rc)
    sr = _svc()
    spr = tmp_path / "rec_snap.json"
    _sn(sr, spr)
    sr.models[10]["backend_parameters"] = ["--max-model-len=8192"]
    rpl = dc.build_restore_plan(
        sr.client, snapshot_path=str(spr), server_url=sr.base_url, organization_id=None
    )[0]
    rrc = dc.apply_model_change_plan(
        sr.client, plan=rpl, confirmed=True, expected_url=sr.base_url
    )[0]
    sr.instances[20]["distributed_servers"] = {"subordinate_workers": [1]}
    r_kw = dict(
        plan=rpl, applied_result=rrc, purpose="recovery", snapshot_path=str(spr)
    )
    rb = _fail(_C, pr, sr.client, path=str(tmp_path / "rb.json"), **r_kw)
    assert rb.data["recovery"]["status"] == "blocked"
    sr.instances[20]["distributed_servers"] = None
    rf_rec = str(tmp_path / "ro_rec.json")
    rec_p = pr(sr.client, path=rf_rec, **r_kw)
    assert rec_p["rollout"]["spec"]["purpose"] == "recovery"
    _swap_del(sr, 22, log_m=False)
    assert (
        ex(sr.client, path=rf_rec, **ek)["inference_preflight"]
        == "not_required_for_recovery"
    )
    for bad_ek in (
        {"confirmed": False, "allow_downtime": True},
        {"confirmed": True, "allow_downtime": True, "timeout_seconds": 0},
    ):
        _fail(_C, ex, sr.client, path=rf, **bad_ek)
    sf = _svc()
    pf_x, rf_x = _cp(sf)
    rfx = str(tmp_path / "ro_f.json")
    pr(sf.client, plan=pf_x, applied_result=rf_x, path=rfx)
    chat_ep = ("POST", "/v1/chat/completions")
    sf.status_overrides[chat_ep] = httpx.Response(500, json={"err": "down"})
    e_inf = _fail(_C, ex, sf.client, path=rfx, inference_api_key="inf", **ek)
    assert e_inf.data["inference_preflight"] == "unknown"
    ok_chat = dict(choices=[dict(message={"content": "OK"}, finish_reason="stop")])
    sf.status_overrides[chat_ep] = httpx.Response(200, json=ok_chat)
    sf.status_overrides[("DELETE", "/v2/model-instances/20")] = httpx.Response(
        500, json={"error": "unk"}
    )
    e_del = _fail(_C, ex, sf.client, path=rfx, inference_api_key="inf", **ek)
    assert e_del.details["reason"] == "rollout_delete_outcome_unknown"


def test_runtime_and_rollouts_cli_commands(tmp_path: Path) -> None:
    s = _svc()
    sp = tmp_path / "snap.json"
    _sn(s, sp)
    c, p = _cli(s, f"models runtime observe --snapshot-file {sp}")
    assert c == 0 and p["data"]["runtime_configuration"]["status"] == "matched"
    plan, rcpt = _cp(s)
    pf, af, rf = tmp_path / "plan.json", tmp_path / "apply.json", tmp_path / "ro.json"
    _wpf(pf, json.dumps(plan) + "\n", label="plan")
    _wpf(af, json.dumps(rcpt) + "\n", label="apply")
    c, p = _cli(
        s,
        f"models rollout plan --plan-file {pf} --apply-result-file {af} --save-to {rf}",
    )
    assert c == 0 and p["data"]["rollout"]["phase"] == "planned"
    assert (
        _cli(s, f"models rollout status -f {rf}")[1]["data"]["rollout"]["phase"]
        == "planned"
    )
    assert _cli(s, f"models rollout apply -f {rf} --dry-run")[1]["data"]["dry_run"]
    _swap_del(s, 21)
    ap_cmd = f"models rollout apply -f {rf} --confirm --allow-downtime --api-key-stdin"
    c, p = _cli(s, ap_cmd, "inf\n")
    assert c == 0 and p["data"]["rollout"]["phase"] == "complete"
    rv = tmp_path / "rv.json"
    rv1 = f"models runtime verify --plan-file {pf} --apply-result-file {af}"
    c, p = _cli(
        s, f"{rv1} --rollout-file {rf} --result-file {rv} --api-key-stdin", "inf\n"
    )
    assert c == 0 and p["data"]["runtime_success"]

    ro_open = tmp_path / "ro_open.json"
    ro_open.write_text("{}", encoding="utf-8")
    ro_open.chmod(0o644)
    err_ro = _fail(_V, rec_m.load_rollout_record, str(ro_open))
    assert err_ro.details["reason"] == "rollout_record_not_private"
    assert err_ro.details["path"] == str(ro_open)
    assert err_ro.details["mode"] == "0o644"
    assert "chmod 600" in err_ro.details["suggested_commands"][0]


def test_runtime_observe_unverified_and_rollout_intent_fast_fail(
    tmp_path: Path,
) -> None:
    # cudagraph_mode FULL_AND_PIECEWISE + multi-engine latest block selection
    cc_fp = '--compilation-config={"cudagraph_mode":"FULL_AND_PIECEWISE"}'
    cfg_fp = {
        "backend": "vllm",
        "backend_parameters": ["--max-model-len=8192", cc_fp],
    }
    log_old = (
        "INFO 2026-09-20 00:00:00 [api_server.py:1] non-default args: {'max_model_len': 4096}\n"
        "INFO 2026-09-20 00:00:01 [llm_engine.py:2] Initializing a V1 LLM engine (v0.10.0) with config: max_seq_len=4096, compilation_config={'cudagraph_mode': 'NONE'}\n"
    )
    log_new = (
        "INFO 2026-09-20 00:00:02 [api_server.py:1] non-default args: {'max_model_len': 8192}\n"
        "INFO 2026-09-20 00:00:03 [llm_engine.py:2] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=8192, enforce_eager=False, compilation_config={'cudagraph_mode': 'FULL_AND_PIECEWISE', 'cudagraph_capture_sizes': [1, 2]}\n"
        f"{_LF3}"
    )
    parsed = re_m.parse_startup(cfg_fp, log_old + log_new)
    assert parsed["status"] == "matched"
    assert parsed["backend_version_evidence"]["version"] == "v0.11.0"

    # Selector mode: generation_verified on SGLang vs unverified zero-check vLLM
    s_sg = _svc(bps=["--mem-fraction-static=0.85"])
    s_sg.models[10]["backend"] = "sglang"
    c_sg, p_sg = _cli(s_sg, "models runtime observe --id 10")
    assert c_sg == 0
    rc_sg = p_sg["data"]["runtime_configuration"]
    assert rc_sg["status"] == "generation_verified"
    assert rc_sg["scope"] == "configuration_and_instance_generation"
    assert (
        "backend_parameters.mem-fraction-static" in rc_sg["unverified_runtime_fields"]
    )
    assert {chk["field"] for chk in rc_sg["instances"][0]["checks"]} == {
        "instance_state",
        "instance_generation",
    }

    s_v0 = _svc(bps=["--trust-remote-code"])
    s_v0.logs_by_instance[20] = _LM
    c_v0, p_v0 = _cli(s_v0, "models runtime observe --id 10")
    assert c_v0 == 0
    assert p_v0["data"]["runtime_configuration"]["status"] == "unverified"

    # Resuming a rollout whose DELETE outcome was unknown must fast-fail when old instance still running
    sf = _svc()
    pf_x, rf_x = _cp(sf)
    rfx = str(tmp_path / "ro_intent.json")
    ir.prepare_rollout(sf.client, plan=pf_x, applied_result=rf_x, path=rfx)
    sf.status_overrides[("DELETE", "/v2/model-instances/20")] = httpx.Response(
        500, json={"error": "timeout"}
    )
    ek = dict(
        confirmed=True,
        allow_downtime=True,
        timeout_seconds=5.0,
        interval_seconds=0.01,
        inference_api_key="inf",
    )
    e1 = _fail(_C, ir.execute_rollout, sf.client, path=rfx, **ek)
    assert e1.details["reason"] == "rollout_delete_outcome_unknown"
    e2 = _fail(_C, ir.execute_rollout, sf.client, path=rfx, **ek)
    assert e2.details["reason"] == "rollout_delete_intent_still_running"


def test_parse_startup_epoch_isolation_regressions() -> None:
    cc = '--compilation-config={"cudagraph_mode":"FULL_DECODE_ONLY"}'
    old_srv = "INFO 2026-09-20 00:00:00 [api_server.py:1] non-default args: {'max_model_len': 8192, 'gpu_memory_utilization': 0.9}\n"
    old_eng = "INFO 2026-09-20 00:00:01 [llm_engine.py:2] Initializing a V1 LLM engine (v0.10.0) with config: max_seq_len=8192, enforce_eager=False, compilation_config={'cudagraph_mode': 'FULL_DECODE_ONLY', 'cudagraph_capture_sizes': [1, 2]}\n"
    new_srv = "INFO 2026-09-20 00:00:04 [api_server.py:1] non-default args: {'max_model_len': 8192}\n"
    new_eng_cc = "INFO 2026-09-20 00:00:05 [llm_engine.py:3] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=8192, enforce_eager=False, compilation_config={'cudagraph_mode': 'FULL_DECODE_ONLY', 'cudagraph_capture_sizes': [1, 2]}\n"
    new_eng_plain = "INFO 2026-09-20 00:00:05 [llm_engine.py:3] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=8192, kv_cache_dtype=fp8, enforce_eager=False, speculative_config=None\n"

    # 1. Old graph capture before new engine without graph capture -> compilation-config is unknown
    cfg_cc = {"backend": "vllm", "backend_parameters": ["--max-model-len=8192", cc]}
    res_cc = re_m.parse_startup(cfg_cc, old_srv + old_eng + _LF3 + new_srv + new_eng_cc)
    chk_cc = {c["field"]: c["status"] for c in res_cc["checks"]}
    assert chk_cc["compilation-config"] == "unknown"
    assert res_cc["status"] == "unknown"
    assert res_cc["startup_records"] == {"engine": 2, "server": 2, "selected": "latest"}
    assert res_cc["backend_version_evidence"]["version"] == "v0.11.0"

    # 2. Old server args + old engine + new engine without new server args -> server option unknown
    cfg_gmu = {
        "backend": "vllm",
        "backend_parameters": ["--max-model-len=8192", "--gpu-memory-utilization=0.9"],
    }
    res_srv = re_m.parse_startup(cfg_gmu, old_srv + old_eng + new_eng_plain)
    chk_srv = {c["field"]: c["status"] for c in res_srv["checks"]}
    assert chk_srv["max-model-len"] == "matched"
    assert chk_srv["gpu-memory-utilization"] == "unknown"
    assert res_srv["status"] == "unknown"

    # 3. Old cascade warning + old engine + new engine without new cascade warning -> unknown
    cfg_cas = {
        "backend": "vllm",
        "backend_parameters": ["--max-model-len=8192", "--disable-cascade-attn"],
    }
    res_cas = re_m.parse_startup(
        cfg_cas, old_srv + _LF1 + old_eng + new_srv + new_eng_plain
    )
    chk_cas = {c["field"]: c["status"] for c in res_cas["checks"]}
    assert chk_cas["disable-cascade-attn"] == "unknown"
    assert res_cas["status"] == "unknown"

    # 4. Truncated earlier epoch (old server + old cascade + old graph, old engine scrolled off)
    res_trunc = re_m.parse_startup(
        {
            "backend": "vllm",
            "backend_parameters": [
                "--max-model-len=8192",
                "--gpu-memory-utilization=0.9",
                "--disable-cascade-attn",
            ],
        },
        old_srv + _LF1 + _LF3 + new_eng_plain,
    )
    chk_tr = {c["field"]: c["status"] for c in res_trunc["checks"]}
    assert chk_tr["max-model-len"] == "matched"
    assert chk_tr["gpu-memory-utilization"] == "unknown"
    assert chk_tr["disable-cascade-attn"] == "unknown"


def test_unrouted_runtime_observe_mid_drift_and_prep_timeout() -> None:
    # Unchanged unrouted model succeeds
    s_ok = _svc(bps=["--max-model-len=8192"])
    s_ok.route_targets.clear()
    c_ok, p_ok = _cli(s_ok, "models runtime observe --id 10")
    assert c_ok == 0 and p_ok["data"]["runtime_configuration"]["status"] == "matched"

    # Mid-observation backend_parameters change on unrouted model must block with rollout_configuration_drift
    s_drift = _svc(bps=["--max-model-len=8192"])
    s_drift.route_targets.clear()

    def _mut_on_logs(_req: httpx.Request) -> httpx.Response:
        s_drift.models[10]["backend_parameters"] = ["--max-model-len=4096"]
        return httpx.Response(200, headers={"content-type": "text/plain"}, text=_LM)

    s_drift.status_overrides[("GET", "/v2/model-instances/20/logs")] = _mut_on_logs
    c_dr, p_dr = _cli(s_drift, "models runtime observe --id 10")
    assert c_dr != 0
    assert p_dr["errors"][0]["details"]["reason"] == "rollout_configuration_drift"

    # Unrouted environment mismatch, identity drift, and invalid instance set
    from gpustack_ctl.models import configuration_identity as ci

    rev_ok = ci.configuration_revision(s_ok.models[10])
    bad_url_id = {
        "server_url": "https://other.example",
        "requested_organization_id": None,
        "model_id": 10,
        "model_name": "demo",
        "cluster_id": 1,
        "route_id": None,
    }
    e_env = _fail(
        _U,
        re_m.observe_current_runtime,
        s_ok.client,
        identity=bad_url_id,
        revision=rev_ok,
    )
    assert e_env.details["reason"] == "rollout_environment_mismatch"

    bad_name_id = {**bad_url_id, "server_url": s_ok.base_url, "model_name": "other"}
    e_id = _fail(
        _U,
        re_m.observe_current_runtime,
        s_ok.client,
        identity=bad_name_id,
        revision=rev_ok,
    )
    assert e_id.details["reason"] == "rollout_identity_drift"

    s_many = _svc(bps=["--max-model-len=8192"])
    s_many.route_targets.clear()
    s_many.instances = {
        i: _f.make_instance(id=i, name=f"demo-inst-{i}", state="running")
        for i in range(1, 258)
    }
    c_many, p_many = _cli(s_many, "models runtime observe --id 10")
    assert c_many != 0
    assert p_many["errors"][0]["details"]["reason"] == "rollout_instance_set_invalid"

    # Initial model GET sleeping longer than --timeout must fail with runtime_observation_timeout
    s_to = _svc()

    def _slow_model(_req: httpx.Request) -> httpx.Response:
        time.sleep(0.15)
        return httpx.Response(200, json=s_to.models[10])

    s_to.status_overrides[("GET", "/v2/models/10")] = _slow_model
    c_to, p_to = _cli(s_to, "models runtime observe --id 10 --timeout 0.05")
    assert c_to != 0
    assert p_to["errors"][0]["details"]["reason"] == "runtime_observation_timeout"


def test_rollout_record_and_prepare_limits(tmp_path: Path) -> None:
    # Positive: 33 replicas with 1800s TTL
    s33 = _svc()
    s33.models[10]["replicas"] = 33
    s33.models[10]["ready_replicas"] = 33
    s33.instances = {
        i: _f.make_instance(id=i, name=f"demo-inst-{i}", state="running")
        for i in range(20, 53)
    }
    pl33, rc33 = _cp(s33)
    ro33 = str(tmp_path / "ro33.json")
    prep33 = ir.prepare_rollout(
        s33.client, plan=pl33, applied_result=rc33, path=ro33, ttl_seconds=1800
    )
    assert len(prep33["rollout"]["spec"]["old_instances"]) == 33
    assert len(rec_m.load_rollout_record(ro33)["spec"]["old_instances"]) == 33

    # Positive: 1 replica with 7200s TTL
    s1 = _svc()
    pl1, rc1 = _cp(s1)
    ro1 = str(tmp_path / "ro7200.json")
    prep1 = ir.prepare_rollout(
        s1.client, plan=pl1, applied_result=rc1, path=ro1, ttl_seconds=7200
    )
    assert prep1["rollout"]["spec"]["replicas"] == 1
    assert len(rec_m.load_rollout_record(ro1)["spec"]["old_instances"]) == 1

    # Negative boundaries: 86401s TTL and 257 replicas
    def _seal(spec: dict[str, Any]) -> dict[str, Any]:
        dels = {str(i["id"]): "pending" for i in spec["old_instances"]}
        r = {
            "version": 2,
            "spec": spec,
            "spec_hash": _f._digest(spec),
            "phase": "planned",
            "deletions": dels,
            "replacements": [],
            "last_error": None,
        }
        return r | {"record_hash": _f._digest(r)}

    base_spec = _f.make_rollout()["spec"]
    t0 = datetime.fromisoformat(base_spec["created_at"])

    rec_86400 = _seal(
        {**base_spec, "expires_at": (t0 + timedelta(seconds=86400)).isoformat()}
    )
    rec_m.validate_record(rec_86400)

    rec_86401 = _seal(
        {**base_spec, "expires_at": (t0 + timedelta(seconds=86401)).isoformat()}
    )
    e_ttl = _fail(_V, rec_m.validate_record, rec_86401)
    assert e_ttl.details["reason"] == "rollout_record_invalid"

    insts_256 = [_f.make_instance(id=i) for i in range(1, 257)]
    rec_256 = _seal({**base_spec, "replicas": 256, "old_instances": insts_256})
    rec_m.validate_record(rec_256)

    insts_257 = [_f.make_instance(id=i) for i in range(1, 258)]
    rec_257 = _seal({**base_spec, "replicas": 257, "old_instances": insts_257})
    e_rep = _fail(_V, rec_m.validate_record, rec_257)
    assert e_rep.details["reason"] == "rollout_record_invalid"


def test_modern_vllm_startup_rust_frontend_and_mtp_passthrough() -> None:
    log_modern = (
        "(MainProcess pid=1) INFO 12-06 03:51:31 [startup.py:96] non-default args: "
        "{'tool_call_parser': 'qwen4', 'reasoning_parser': 'qwen4', 'kv_cache_dtype': 'nvfp4', "
        "'max_model_len': 262144, 'trust_remote_code': True, 'max_num_batched_tokens': 16384, "
        "'attention_config': AttentionConfig(backend=None, indexer_kv_dtype='fp8'), "
        "'engram_config': EngramConfig(cpu_offload=False)}\n"
        "(MainProcess pid=1) INFO 12-06 03:51:36 [utils.py:464] Launching Rust frontend: "
        '/usr/local/bin/vllm-rs frontend --args-json {"max_model_len": 262144, "reasoning_parser": "qwen4", "tool_call_parser": "qwen4"}\n'
        "(EngineCore pid=43) INFO 12-06 03:51:44 [core.py:156] Initializing a V1 LLM engine "
        "(v0.1.dev26393+gf247de72b) with config: model='/m', "
        "speculative_config=SpeculativeConfig(method='mtp', model='/m', num_spec_tokens=3), "
        "trust_remote_code=True, max_seq_len=262144, kv_cache_dtype=nvfp4, enable_prefix_caching=True\n"
    )
    cfg_mtp = {
        "backend": "vllm",
        "backend_parameters": [
            "--trust-remote-code",
            "--max-model-len=262144",
            "--kv-cache-dtype=nvfp4",
            "--tool-call-parser=qwen4",
            "--reasoning-parser=qwen4",
            "--max-num-batched-tokens=16384",
            '--speculative-config={"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}',
            "--disable-flashinfer-autotune",
        ],
        "speculative_config": None,
    }
    res = re_m.parse_startup(cfg_mtp, log_modern)
    assert res["status"] == "matched"
    assert res["backend_version_evidence"] == {
        "status": "observed",
        "source": "engine_initialization.version",
        "version": "v0.1.dev26393+gf247de72b",
        "build_identity": "unknown",
    }
    assert res["startup_records"] == {"engine": 1, "server": 1, "rust_frontend": 1}
    checks = {c["field"]: c for c in res["checks"]}
    assert checks["tool-call-parser"]["status"] == "matched"
    assert checks["reasoning-parser"]["status"] == "matched"
    assert checks["max-num-batched-tokens"]["status"] == "matched"
    assert checks["speculative_config"]["status"] == "matched"

    unv = re_m.unverified_runtime_fields(cfg_mtp)
    assert "backend_parameters.speculative-config.index_share_for_mtp_iteration" in unv
    assert "backend_parameters.speculative-config" not in unv
    assert "backend_parameters.disable-flashinfer-autotune" in unv

    # Rust frontend provides server args even if Python non-default args omits them
    log_rust_only = "\n".join(log_modern.splitlines()[1:]) + "\n"
    cfg_rust = {
        "backend": "vllm",
        "backend_parameters": [
            "--trust-remote-code",
            "--max-model-len=262144",
            "--kv-cache-dtype=nvfp4",
            "--tool-call-parser=qwen4",
            "--reasoning-parser=qwen4",
            '--speculative-config={"method":"mtp","num_speculative_tokens":3}',
        ],
    }
    res_rust = re_m.parse_startup(cfg_rust, log_rust_only)
    assert res_rust["status"] == "matched"
    assert res_rust["startup_records"] == {"engine": 1, "server": 0, "rust_frontend": 1}

    # Passthrough MTP mismatch on num_speculative_tokens is caught cleanly
    cfg_bad_tok = {
        **cfg_mtp,
        "backend_parameters": [
            '--speculative-config={"method":"mtp","num_speculative_tokens":5}'
        ],
    }
    res_mis = re_m.parse_startup(cfg_bad_tok, log_modern)
    assert res_mis["status"] == "mismatched"

    # Non-MTP passthrough speculative-config stays unverified, never falsely mismatched
    cfg_eagle = {
        "backend": "vllm",
        "backend_parameters": [
            "--max-model-len=262144",
            '--speculative-config={"method":"eagle","num_speculative_tokens":3}',
        ],
        "speculative_config": None,
    }
    res_eagle = re_m.parse_startup(cfg_eagle, log_modern)
    assert res_eagle["status"] == "matched"
    assert "speculative_config" not in re_m.expected_sources(cfg_eagle)
    assert "backend_parameters.speculative-config" in re_m.unverified_runtime_fields(
        cfg_eagle
    )

    # Disagreement between enabled top-level speculative_config and passthrough stays unknown
    cfg_conflict = {
        **cfg_mtp,
        "speculative_config": {
            "enabled": True,
            "algorithm": "mtp",
            "num_draft_tokens": 5,
        },
    }
    res_conf = re_m.parse_startup(cfg_conflict, log_modern)
    conf_c = {c["field"]: c for c in res_conf["checks"]}
    assert conf_c["speculative_config"]["status"] == "unknown"


def test_runtime_evidence_parens_and_unparseable_server_args() -> None:
    log_paren = (
        "(MainProcess pid=1) INFO 12-06 03:51:31 [startup.py:96] non-default args: "
        "{'tool_call_parser': 'qwen4', 'weird': <Foo object at 0xdeadbeef>}\n"
        "(EngineCore pid=43) INFO 12-06 03:51:44 [core.py:156] Initializing a V1 LLM engine "
        "(v0.1.dev26393+gf247de72b) with config: model='org/Qwen(7B)', "
        "speculative_config=SpeculativeConfig(method='mtp', model='org/Qwen(7B)', num_spec_tokens=3), "
        "max_seq_len=8192, kv_cache_dtype=fp8\n"
    )
    cfg = {
        "backend": "vllm",
        "backend_parameters": [
            "--max-model-len=8192",
            "--kv-cache-dtype=fp8",
            "--tool-call-parser=qwen4",
            '--speculative-config={"method":"mtp","num_speculative_tokens":3}',
        ],
    }
    res_ok = re_m.parse_startup(cfg, log_paren)
    assert res_ok["status"] == "matched"
    c_ok = {c["field"]: c for c in res_ok["checks"]}
    assert c_ok["speculative_config"]["status"] == "matched"
    assert c_ok["tool-call-parser"]["status"] == "matched"

    res_mis = re_m.parse_startup(
        {
            **cfg,
            "backend_parameters": [
                '--speculative-config={"method":"mtp","num_speculative_tokens":5}'
            ],
        },
        log_paren,
    )
    assert res_mis["status"] == "mismatched"

    # Completely malformed Python non-default args degrades server-only keys without dropping engine evidence
    log_corrupt = (
        "(MainProcess pid=1) INFO 12-06 03:51:31 [startup.py:96] non-default args: {broken syntax\n"
        + log_paren.splitlines()[1]
        + "\n"
    )
    res_deg = re_m.parse_startup(cfg, log_corrupt)
    c_deg = {c["field"]: c for c in res_deg["checks"]}
    assert res_deg.get("reason") is None
    assert res_deg["status"] == "unknown"
    assert c_deg["max-model-len"]["status"] == "matched"
    assert c_deg["kv-cache-dtype"]["status"] == "matched"
    assert c_deg["speculative_config"]["status"] == "matched"
    assert c_deg["tool-call-parser"]["status"] == "unknown"

    # Comparison '<' and quoted '>' do not hijack _mask_angle_reprs across <...> object reprs
    log_cmp = (
        "(MainProcess pid=1) INFO 12-06 03:51:31 [startup.py:96] non-default args: "
        "{'cmp': 1 < 2, 'note': 'a > b', 'cls': <class 'vllm.Attention'>, "
        "'tool_call_parser': 'qwen4', 'weird': <Foo object at 0xdeadbeef>}\n"
        + log_paren.splitlines()[1]
        + "\n"
    )
    res_cmp = re_m.parse_startup(cfg, log_cmp)
    c_cmp = {c["field"]: c for c in res_cmp["checks"]}
    assert c_cmp["tool-call-parser"]["status"] == "matched"
    assert res_cmp["status"] == "matched"


def test_runtime_observe_missing_fields_angle_quotes_log_cap_and_distributed(
    tmp_path: Path,
) -> None:
    # 1. Passive observe degrades cleanly on missing_fields (secret env / unsafe run_command)
    for extra in (
        {"env": {"HF_TOKEN": "supersecret"}},
        {"run_command": "python -m vllm.entrypoints.openai.api_server; rm -rf /"},
    ):
        for routed in (True, False):
            s_m = _svc(bps=["--max-model-len=8192"])
            s_m.models[10].update(extra)
            if not routed:
                s_m.route_targets.clear()
            c_m, p_m = _cli(s_m, "models runtime observe --id 10")
            assert c_m == 0, (extra, routed, p_m)
            rc = p_m["data"]["runtime_configuration"]
            assert rc["status"] == "unverified"
            assert rc["reason"] == "runtime_starting_configuration_unknown"
            assert rc["instances"][0]["status"] == "matched"
    s_vrc = _svc(bps=["--max-model-len=8192"])
    s_vrc.models[10]["run_command"] = (
        "python3 -m vllm.entrypoints.openai.api_server --port {{port}}"
    )
    c_vrc, p_vrc = _cli(s_vrc, "models runtime observe --id 10")
    assert c_vrc == 0, p_vrc
    rc_vrc = p_vrc["data"]["runtime_configuration"]
    assert rc_vrc["status"] == "unverified"
    assert rc_vrc["reason"] == "runtime_verification_unsupported"
    assert "run_command" in rc_vrc["unsupported_fields"]

    # Actual mismatch mid-observation still blocks even with secret env and allow_unverified=True
    s_mm = _svc(bps=["--max-model-len=8192"])
    s_mm.models[10]["env"] = {"HF_TOKEN": "supersecret"}

    def _drift_on_logs(_req: httpx.Request) -> httpx.Response:
        s_mm.models[10]["backend_parameters"] = ["--max-model-len=4096"]
        return httpx.Response(200, headers={"content-type": "text/plain"}, text=_LM)

    s_mm.status_overrides[("GET", "/v2/model-instances/20/logs")] = _drift_on_logs
    c_mm, p_mm = _cli(s_mm, "models runtime observe --id 10")
    assert c_mm != 0
    assert p_mm["errors"][0]["details"]["reason"] == "rollout_configuration_drift"

    # rollout=True always forbids allow_unverified inside _check_obs_revision
    s_ro = _svc(bps=["--max-model-len=8192"])
    s_ro.models[10]["env"] = {"HF_TOKEN": "supersecret"}
    from gpustack_ctl.models import configuration_identity as ci

    rev_secret = ci.configuration_revision(s_ro.models[10])
    e_ro = _fail(
        _U,
        re_m._check_obs_revision,
        s_ro.adapter,
        s_ro.models[10],
        rev_secret,
        rollout=True,
        allow_unverified=True,
    )
    assert e_ro.details["reason"] == "rollout_configuration_drift"

    # 2. Angle reprs with '>' inside quotes mask cleanly without dropping server args
    log_q_angle = (
        "(MainProcess pid=1) INFO 12-06 03:51:31 [startup.py:96] non-default args: "
        "{'cb': <Foo val='a>b'>, 'esc': <Bar val='x\\'y>z'>, "
        "'dbl': <Baz expr=\"1>0\">, 'reasoning_parser': 'qwen3'}\n" + _LM2
    )
    cfg_rp = {
        "backend": "vllm",
        "backend_parameters": ["--max-model-len=8192", "--reasoning-parser=qwen3"],
    }
    res_qa = re_m.parse_startup(cfg_rp, log_q_angle)
    c_qa = {c["field"]: c for c in res_qa["checks"]}
    assert res_qa["status"] == "matched"
    assert c_qa["reasoning-parser"]["status"] == "matched"

    # 3a. Skipping escalation when (rem_b - head_reserve) <= len(raw) tries bounded head fallback and degrades to runtime_log_byte_limit
    s_cap1 = _svc(bps=["--max-model-len=8192"])
    big_2k = ("INFO 2026-09-20 00:00:00 [worker.py:1] " + ("x" * 1000) + "\n") * 2000
    seen_caps: list[dict[str, str]] = []

    def _cap1_logs(req: httpx.Request) -> httpx.Response:
        seen_caps.append(dict(req.url.params))
        return httpx.Response(200, headers={"content-type": "text/plain"}, text=big_2k)

    s_cap1.status_overrides[("GET", "/v2/model-instances/20/logs")] = _cap1_logs
    c_cap1, p_cap1 = _cli(s_cap1, "models runtime observe --id 10")
    assert c_cap1 == 0, p_cap1
    assert [
        ("tail", w["tail"]) if "tail" in w else ("range", w["offset"], w["limit"])
        for w in seen_caps
    ] == [("tail", "2000"), ("range", "0", "500")]
    rc_cap1 = p_cap1["data"]["runtime_configuration"]
    assert rc_cap1["status"] == "unverified"
    assert rc_cap1["reason"] == "runtime_log_byte_limit"
    assert rc_cap1["instances"][0]["log_observation"]["requests"] == 2

    # 3b. Tail escalation hitting APIError(runtime_log_byte_limit) tries head fallback and degrades instead of crashing
    s_cap2 = _svc(bps=["--max-model-len=8192"])
    w1_txt = ("INFO 2026-09-20 00:00:00 [worker.py:1] " + ("y" * 700) + "\n") * 2000
    w2_txt = ("INFO 2026-09-20 00:00:00 [worker.py:1] " + ("z" * 700) + "\n") * 4500
    cap2_seen: list[dict[str, str]] = []

    def _cap2_logs(req: httpx.Request) -> httpx.Response:
        cap2_seen.append(dict(req.url.params))
        txt = w1_txt if req.url.params.get("tail") == "2000" else w2_txt
        return httpx.Response(200, headers={"content-type": "text/plain"}, text=txt)

    s_cap2.status_overrides[("GET", "/v2/model-instances/20/logs")] = _cap2_logs
    c_cap2, p_cap2 = _cli(s_cap2, "models runtime observe --id 10")
    assert c_cap2 == 0, p_cap2
    assert [
        ("tail", w["tail"]) if "tail" in w else ("range", w["offset"], w["limit"])
        for w in cap2_seen
    ] == [("tail", "2000"), ("tail", "10000"), ("range", "0", "500")]
    rc_cap2 = p_cap2["data"]["runtime_configuration"]
    assert rc_cap2["status"] == "unverified"
    assert rc_cap2["reason"] == "runtime_log_byte_limit"
    assert rc_cap2["instances"][0]["log_observation"]["requests"] == 3

    e_strict_cap = _fail(
        _U,
        re_m.read_runtime_evidence,
        s_cap2.adapter,
        s_cap2.models[10],
        [s_cap2.instances[20]],
        allow_unverified=False,
    )
    assert e_strict_cap.details["reason"] == "runtime_configuration_unknown"
    assert e_strict_cap.details["evidence"]["reason"] == "runtime_log_byte_limit"

    # 3d. Aged-out long-running container logs resolve via bounded head fallback (offset=0, limit=500)
    head_ok_log = (
        "INFO 2026-09-20 00:00:00 [startup.py:96] non-default args: {'max_model_len': 8192}\n"
        + "INFO 2026-09-20 00:00:01 [core.py:2] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=8192, enforce_eager=False, speculative_config=None\n"
        + "INFO 2026-09-20 00:00:02 [kv_cache_utils.py:10] GPU KV cache size: 1,234,567 tokens, Maximum concurrency for 8,192 tokens per request: 12.50x\n"
        + "INFO 2026-09-20 00:00:03 [gpu_model_runner.py:4] Graph capturing finished in 14 secs, took 1.12 GiB\n"
    )
    s_aged = _svc(bps=["--max-model-len=8192"])
    aged_seen: list[dict[str, str]] = []

    def _aged_logs(req: httpx.Request) -> httpx.Response:
        aged_seen.append(dict(req.url.params))
        if req.url.params.get("offset") == "0":
            return httpx.Response(
                200, headers={"content-type": "text/plain"}, text=head_ok_log
            )
        tail_n = int(req.url.params.get("tail", "2000"))
        n_lines = {2000: 50, 10000: 100, 50000: 150}.get(tail_n, 200)
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            text="INFO 2026-09-20 01:00:00 [access.py:1] GET /v1/models 200\n"
            * n_lines,
        )

    s_aged.status_overrides[("GET", "/v2/model-instances/20/logs")] = _aged_logs
    c_aged, p_aged = _cli(s_aged, "models runtime observe --id 10")
    assert c_aged == 0, p_aged
    rc_aged = p_aged["data"]["runtime_configuration"]
    assert rc_aged["status"] == "matched"
    inst_aged = rc_aged["instances"][0]
    assert inst_aged["engine_facts"]["kv_cache_tokens"] == 1234567
    assert inst_aged["log_observation"]["windows"][-1]["offset"] == 0
    assert inst_aged["log_observation"]["windows"][-1]["limit"] == 500
    assert "offset" in aged_seen[-1]

    # Head fallback catching a mismatch still fails strict verification as runtime_configuration_mismatched
    s_aged_mm = _svc(bps=["--max-model-len=16384"])
    s_aged_mm.status_overrides[("GET", "/v2/model-instances/20/logs")] = _aged_logs
    e_aged_mm = _fail(
        _U,
        re_m.read_runtime_evidence,
        s_aged_mm.adapter,
        s_aged_mm.models[10],
        [s_aged_mm.instances[20]],
        allow_unverified=False,
    )
    assert e_aged_mm.details["reason"] == "runtime_configuration_mismatched"

    # Older server returning HTTP 400 on offset/limit degrades cleanly to unverified tail reason
    s_old_srv = _svc(bps=["--max-model-len=8192"])

    def _old_srv_logs(req: httpx.Request) -> httpx.Response:
        if req.url.params.get("offset") is not None:
            return httpx.Response(400, json={"message": "offset unsupported"})
        return httpx.Response(200, headers={"content-type": "text/plain"}, text=big_2k)

    s_old_srv.status_overrides[("GET", "/v2/model-instances/20/logs")] = _old_srv_logs
    c_old, p_old = _cli(s_old_srv, "models runtime observe --id 10")
    assert c_old == 0, p_old
    assert p_old["data"]["runtime_configuration"]["status"] == "unverified"
    assert p_old["data"]["runtime_configuration"]["reason"] == "runtime_log_byte_limit"

    # 3e. Initial tail=2000 still retains the full 4 MB window budget (e.g. 3.6 MB with late startup lines)
    s_big_first = _svc(bps=["--max-model-len=8192"])
    pad_line = "INFO 2026-09-20 00:00:00 [worker.py:1] " + ("p" * 1760) + "\n"
    big_ok_first = (pad_line * 2000) + head_ok_log
    assert 3_500_000 < len(big_ok_first.encode("utf-8")) < 4_000_000
    s_big_first.status_overrides[("GET", "/v2/model-instances/20/logs")] = lambda _req: (
        httpx.Response(200, headers={"content-type": "text/plain"}, text=big_ok_first)
    )
    c_bf, p_bf = _cli(s_big_first, "models runtime observe --id 10")
    assert c_bf == 0, p_bf
    assert p_bf["data"]["runtime_configuration"]["status"] == "matched"
    assert (
        p_bf["data"]["runtime_configuration"]["instances"][0]["log_observation"][
            "requests"
        ]
        == 1
    )

    # 3f. Head fallback propagates 503 APIError, degrades on compressed responses, and ignores **kwargs stubs
    assert re_m._rd_supports_head(lambda *a, **kw: "") is False
    with pytest.raises(TypeError):
        re_m._decode_log_payload(123)

    s_503 = _svc(bps=["--max-model-len=8192"])
    s_503.status_overrides[("GET", "/v2/model-instances/20/logs")] = lambda req: (
        httpx.Response(503, json={"message": "busy"})
        if req.url.params.get("offset") is not None
        else httpx.Response(200, headers={"content-type": "text/plain"}, text=big_2k)
    )
    e_503 = _fail(
        _A,
        re_m.read_runtime_evidence,
        s_503.adapter,
        s_503.models[10],
        [s_503.instances[20]],
        allow_unverified=True,
    )
    assert e_503.details["status_code"] == 503

    s_gzip = _svc(bps=["--max-model-len=8192"])
    s_gzip.status_overrides[("GET", "/v2/model-instances/20/logs")] = lambda req: (
        httpx.Response(
            200,
            headers={"content-type": "text/plain", "content-encoding": "gzip"},
            content=gzip.compress(b"compressed"),
        )
        if req.url.params.get("offset") is not None
        else httpx.Response(200, headers={"content-type": "text/plain"}, text=big_2k)
    )
    c_gz, p_gz = _cli(s_gzip, "models runtime observe --id 10")
    assert c_gz == 0, p_gz
    assert p_gz["data"]["runtime_configuration"]["status"] == "unverified"
    assert p_gz["data"]["runtime_configuration"]["reason"] == "runtime_log_byte_limit"

    # Identical tail bytes on tail=2000 and tail=10000 indicate complete short log -> skip head fallback
    s_short_miss = _svc(bps=["--max-model-len=8192"])
    short_seen: list[dict[str, str]] = []

    def _short_miss_logs(req: httpx.Request) -> httpx.Response:
        short_seen.append(dict(req.url.params))
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            text="INFO 2026-09-20 00:00:00 [worker.py:1] plain line\n",
        )

    s_short_miss.status_overrides[("GET", "/v2/model-instances/20/logs")] = (
        _short_miss_logs
    )
    c_sm, p_sm = _cli(s_short_miss, "models runtime observe --id 10")
    assert c_sm == 0, p_sm
    assert [w.get("tail") for w in short_seen] == ["2000", "10000"]
    assert all("offset" not in w for w in short_seen)
    assert (
        p_sm["data"]["runtime_configuration"]["instances"][0]["log_observation"][
            "requests"
        ]
        == 2
    )

    # 3c. Distributed subordinate workers degrade to unverified in passive observe, still block strictly
    s_dist = _svc(bps=["--max-model-len=8192"])
    s_dist.instances[20]["distributed_servers"] = {
        "subordinate_workers": [{"worker_id": 12}]
    }
    c_dist, p_dist = _cli(s_dist, "models runtime observe --id 10")
    assert c_dist == 0, p_dist
    rc_dist = p_dist["data"]["runtime_configuration"]
    assert rc_dist["status"] == "unverified"
    assert rc_dist["reason"] == "distributed_runtime_verification_unsupported"
    assert rc_dist["instances"][0]["status"] == "unknown"

    e_strict_dist = _fail(
        _U,
        re_m.read_runtime_evidence,
        s_dist.adapter,
        s_dist.models[10],
        [s_dist.instances[20]],
        allow_unverified=False,
    )
    assert (
        e_strict_dist.details["reason"]
        == "distributed_runtime_verification_unsupported"
    )


def test_runtime_evidence_rules_expansion_unverified_and_engine_facts() -> None:
    inst, ar = _f.make_instance(id=20, state="error"), re_m.analyze_runtime_evidence

    # 1. Preventive OOM phrases must NOT trigger insufficient_vram or memory_pressure_unknown
    for benign in (
        "INFO Pre-load weights during engine init to avoid CUDA OOM.",
        "WARNING Reduce batch size to prevent GPU out of memory errors.",
        "INFO Configured chunked prefill to mitigate HBM OOM.",
    ):
        assert (
            ar(log_text=benign, selected_instance=inst)["status"]
            == "insufficient_evidence"
        )
    for real_oom in (
        "RuntimeError: CUDA error: CUDA_ERROR_OUT_OF_MEMORY",
        "Pre-load to avoid CUDA OOM.\ntorch.OutOfMemoryError: CUDA out of memory. Tried 2.00 GiB",
        "RuntimeError: NPU out of memory on device 0",
        "HBM memory exhausted during KV allocation",
    ):
        causes = ar(log_text=real_oom, selected_instance=inst)["probable_causes"]
        assert causes[0]["code"] == "insufficient_vram", real_oom

    # 2. Container image pull errors -> runner_image_pull_failed
    for pull_err in (
        "rpc error: code = NotFound desc = failed to pull: manifest unknown",
        "Pod status: ErrImagePull for ghcr.io/org/runner:v1",
        "Back-off pulling image (ImagePullBackOff)",
        "failed to resolve reference docker.io/library/missing:latest",
    ):
        causes = ar(log_text=pull_err, selected_instance=inst)["probable_causes"]
        assert causes[0]["code"] == "runner_image_pull_failed", pull_err

    # 3. NVIDIA CUDA/driver/PTX/sm and NCCL//dev/shm incompatibility vs healthy logs
    for hw_err in (
        "CUDA driver version is insufficient for CUDA runtime version",
        "cudaErrorUnsupportedPtxVersion: the provided PTX was compiled with an unsupported toolchain",
        "NVIDIA H100 with CUDA capability sm_90 is not compatible with current PyTorch",
        "NCCL error: unhandled system error (ncclSystemError)",
        "RuntimeError: ncclUnhandledCudaError: CUDA failure",
        "ERROR: Unexpected bus error encountered in worker; insufficient space on /dev/shm",
    ):
        causes = ar(log_text=hw_err, selected_instance=inst)["probable_causes"]
        assert causes[0]["code"] == "runtime_hardware_incompatible", hw_err
    for healthy in (
        "WARNING Disabling the extensible KV cache: GPU driver error 999",
        "INFO dist_init backend=nccl 'nccl_port': None",
        "INFO compiled kernel for sm120a_cute_dsl",
        "INFO mounted /dev/shm volume",
    ):
        assert (
            ar(log_text=healthy, selected_instance=inst)["status"]
            == "insufficient_evidence"
        ), healthy

    # 4. Non-vLLM unverified_runtime_fields lists sorted parameters, speculation, extended_kv_cache, env
    for bk in ("sglang", "mindie", "custom"):
        cfg_nv = {
            "backend": bk,
            "env": {"B_VAR": "2", "A_VAR": "1"},
            "backend_parameters": ["--tp-size=4", "--mem-fraction-static", "0.88"],
            "speculative_config": {"enabled": True, "algorithm": "eagle"},
            "extended_kv_cache": {"enabled": True, "ram_ratio": 1.5},
        }
        assert re_m.unverified_runtime_fields(cfg_nv) == [
            "env.A_VAR",
            "env.B_VAR",
            "backend_parameters.mem-fraction-static",
            "backend_parameters.tp-size",
            "speculative_config",
            "extended_kv_cache",
        ]
    assert re_m.unverified_runtime_fields({"backend": "sglang"}) == []

    # 5. Tail expansion when engine record is present in tail=2000 but server args are further up
    s_exp = _svc(bps=["--max-model-len=8192", "--reasoning-parser=qwen3"])
    log_full = (
        "INFO 2026-09-20 00:00:00 [startup.py:1] non-default args: {'max_model_len': 8192, 'reasoning_parser': 'qwen3'}\n"
        + ("INFO 2026-09-20 00:00:01 [worker.py:1] loading shard\n" * 5)
        + "INFO 2026-09-20 00:00:02 [core.py:2] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=8192, enforce_eager=False, speculative_config=None\n"
    )
    tails_seen: list[str] = []

    def _exp_logs(req: httpx.Request) -> httpx.Response:
        tails_seen.append(req.url.params["tail"])
        if req.url.params["tail"] == "2000":
            # Partial tail has engine config line but omits earlier non-default args line
            partial = "\n".join(log_full.splitlines()[1:]) + "\n"
            return httpx.Response(200, text=partial)
        return httpx.Response(200, text=log_full)

    s_exp.status_overrides[("GET", "/v2/model-instances/20/logs")] = _exp_logs
    ev = re_m.read_runtime_evidence(
        s_exp.adapter, s_exp.models[10], [s_exp.instances[20]]
    )
    assert tails_seen == ["2000", "10000"]
    assert ev[0]["status"] == "matched"
    assert ev[0]["log_observation"]["requests"] == 2

    # SGLang does NOT expand tail beyond 2000 since startup verification is unsupported
    s_sg_noexp = _svc(bps=["--mem-fraction-static=0.85"])
    s_sg_noexp.models[10]["backend"] = "sglang"
    sg_tails: list[str] = []

    def _sg_logs(req: httpx.Request) -> httpx.Response:
        sg_tails.append(req.url.params["tail"])
        return httpx.Response(200, text="plain log\n")

    s_sg_noexp.status_overrides[("GET", "/v2/model-instances/20/logs")] = _sg_logs
    re_m.read_runtime_evidence(
        s_sg_noexp.adapter,
        s_sg_noexp.models[10],
        [s_sg_noexp.instances[20]],
        allow_unverified=True,
    )
    assert sg_tails == ["2000"]

    # 6. P2.2 engine_facts in parse_startup (single epoch, multi-epoch isolation, and same_runtime_observation)
    cfg_ef = {
        "backend": "vllm",
        "backend_parameters": ["--max-model-len=8192"],
    }
    stale_epoch = (
        "INFO 2026-09-20 00:00:00 [api_server.py:1] non-default args: {'max_model_len': 4096, 'override_generation_config': {'temperature': 0.1}}\n"
        "INFO 2026-09-20 00:00:01 [core.py:2] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=4096, enforce_eager=False\n"
        "INFO 2026-09-20 00:00:02 [kv_cache_utils.py:10] GPU KV cache size: 1,000 tokens, Maximum concurrency for 1,000 tokens per request: 1.00x\n"
        "INFO 2026-09-20 00:00:03 [gpu_model_runner.py:4] Graph capturing finished in 5 secs, took 0.25 GiB\n"
    )
    latest_epoch = (
        "INFO 2026-09-20 00:01:00 [startup.py:96] non-default args: {'max_model_len': 8192, 'override_generation_config': {'temperature': 0.6, 'top_p': 0.95}}\n"
        "INFO 2026-09-20 00:01:01 [core.py:2] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=8192, enforce_eager=False, generation_config='auto'\n"
        "INFO 2026-09-20 00:01:02 [kv_cache_utils.py:1218] GPU KV cache size: 2,888,561 tokens, Maximum concurrency for 262,144 tokens per request: 11.02x\n"
        "INFO 2026-09-20 00:01:03 [model_runner.py:1248] Graph capturing finished in 39 secs, took 1.35 GiB\n"
    )
    parsed_ef = re_m.parse_startup(cfg_ef, stale_epoch + latest_epoch)
    assert parsed_ef["status"] == "matched"
    assert parsed_ef["unknown_fields"] == []
    assert parsed_ef["engine_facts"] == {
        "kv_cache_tokens": 2888561,
        "max_concurrency": 11.02,
        "graph_capture": {"duration_seconds": 39.0, "memory_gib": 1.35},
        "generation_config_overrides": {"temperature": 0.6, "top_p": 0.95},
    }

    # same_runtime_observation treats unchanged logs identically across timestamps
    s_obs = _svc(bps=["--max-model-len=8192"])
    s_obs.logs_by_instance[20] = latest_epoch
    _, p1 = _cli(s_obs, "models runtime observe --id 10")
    _, p2 = _cli(s_obs, "models runtime observe --id 10")
    assert re_m.same_runtime_observation(
        p1["data"]["runtime_configuration"], p2["data"]["runtime_configuration"]
    )


def test_extract_apply_receipt_chains_post_write_wait_failure_receipts(
    tmp_path: Path,
) -> None:
    s = _svc()
    plan, rcpt = _cp(s)
    pf = tmp_path / "plan.json"
    _wpf(pf, json.dumps(plan) + "\n", label="plan")
    base_data = {
        **rcpt,
        "write_performed": True,
        "request_outcome": "succeeded",
        "source_plan_file": str(pf),
    }

    # ok=False post-write wait-failure receipt envelope unwraps and chains via -f
    fail_env = {
        "ok": False,
        "data": base_data,
        "errors": [{"code": "wait_timeout", "message": "Timed out"}],
    }
    assert rec_m.extract_apply_receipt(fail_env) == base_data

    rf_wait = tmp_path / "wait_fail_receipt.json"
    _wpf(rf_wait, json.dumps(fail_env) + "\n", label="receipt")
    loaded_plan, loaded_rcpt = rec_m.load_plan_and_receipt(
        None, None, linked_receipt_file=str(rf_wait)
    )
    assert loaded_plan["plan_id"] == plan["plan_id"]
    assert loaded_rcpt["plan_hash"] == plan["plan_hash"]

    ro_out = tmp_path / "chained_rollout.json"
    c, p = _cli(s, f"models rollout plan -f {rf_wait} --save-to {ro_out}")
    assert c == 0, p
    assert p["data"]["rollout"]["phase"] == "planned"

    # Non-succeeded / incomplete ok=False envelopes remain rejected
    for bad_env in (
        {"ok": False},
        {"ok": False, "data": None},
        {"ok": False, "data": {**base_data, "write_performed": False}},
        {"ok": False, "data": {**base_data, "request_outcome": "unknown"}},
        {
            "ok": False,
            "data": {"write_performed": True, "request_outcome": "succeeded"},
        },
    ):
        err = _fail(_V, rec_m.extract_apply_receipt, bad_env)
        assert err.details["reason"] == "restore_receipt_incomplete"


def test_multi_backend_generation_verification_and_negative_paths(
    tmp_path: Path,
) -> None:
    from gpustack_ctl.models import configuration_identity as ci
    from gpustack_ctl.resources import inventory as inv

    assert inv.canonicalize_backend_name("vLLM") == "vllm"
    assert inv.canonicalize_backend_name("ascend_mindie") == "mindie"
    assert inv.canonicalize_backend_name("Ascend MindIE") == "mindie"
    assert inv.canonicalize_backend_name("voxbox") == "vox-box"
    assert inv.canonicalize_backend_name("Custom") == "custom"
    assert inv.canonicalize_backend_name("trt-llm") == "trt-llm"
    assert inv.canonicalize_backend_name("   ") is None
    assert (
        inv.runtime_verification_scope("vllm")
        == "explicit_vllm_backend_parameters_and_speculation"
    )
    for bk in (
        "sglang",
        "ascend_mindie",
        "Ascend MindIE",
        "custom",
        "lmdeploy",
        "tgi",
        "ollama",
        "voxbox",
        "trt-llm",
    ):
        assert (
            inv.runtime_verification_scope(bk)
            == "configuration_and_instance_generation"
        )
        assert (
            re_m.parse_startup({"backend": bk}, _LM)["reason"]
            == "runtime_probe_unsupported"
        )
        assert (
            re_m.parse_runtime_startup({"backend": bk}, _LM)["reason"]
            == "runtime_verification_unsupported"
        )
    assert inv.runtime_verification_scope("  ") is None
    assert inv.runtime_verification_scope(None) is None

    assert (
        re_m.runtime_support(
            {"backend": "sglang", "backend_parameters": ["--mem-fraction-static=0.85"]},
            {"backend_parameters": ["--mem-fraction-static=0.9"]},
        )
        == []
    )
    assert (
        re_m.runtime_support(
            {"backend": "custom", "run_command": "python3 -m app --port {{port}}"},
            {"run_command": "python3 -m app --port {{port}} --tp 2"},
        )
        == []
    )
    assert re_m.runtime_support({"backend": "sglang"}, {"access_policy": "public"}) == [
        "access_policy"
    ]
    assert re_m.runtime_support({"backend": "custom"}, {"run_command": "app; rm"}) == [
        "run_command"
    ]
    assert re_m.runtime_support({"backend": ""}, {}) == ["backend"]

    # SGLang generation_verified with api_detected_backend_version and single tail=2000 read
    s_sg = _svc(bps=["--mem-fraction-static=0.85"])
    s_sg.models[10]["backend"] = "sglang"
    s_sg.models[10]["backend_version"] = "0.4.6"
    s_sg.instances[20]["api_detected_backend_version"] = "0.4.6"
    tails_seen: list[str] = []

    def _sg_log(req: httpx.Request) -> httpx.Response:
        tails_seen.append(req.url.params["tail"])
        return httpx.Response(200, text="SGLang worker ready\n")

    s_sg.status_overrides[("GET", "/v2/model-instances/20/logs")] = _sg_log
    c_sg, p_sg = _cli(s_sg, "models runtime observe --id 10")
    assert c_sg == 0, p_sg
    assert tails_seen == ["2000"]
    rc_sg = p_sg["data"]["runtime_configuration"]
    assert rc_sg["status"] == "generation_verified"
    assert rc_sg["scope"] == "configuration_and_instance_generation"
    assert "startup-log parameter" in p_sg["summary"]
    assert rc_sg["instances"][0]["backend_version_evidence"] == {
        "status": "observed",
        "source": "instance.api_detected_backend_version",
        "version": "0.4.6",
        "build_identity": "unknown",
    }
    assert rc_sg["unverified_runtime_fields"] == [
        "backend_parameters.mem-fraction-static"
    ]

    rev_sg = ci.configuration_revision(s_sg.models[10])
    id_sg = rc_sg["binding"]["identity"]
    assert re_m.runtime_evidence_matches(rc_sg, identity=id_sg, revision=rev_sg)
    assert not re_m.runtime_evidence_matches(
        {**rc_sg, "status": "matched"}, identity=id_sg, revision=rev_sg
    )
    assert not re_m.runtime_evidence_matches(
        {**rc_sg, "unverified_runtime_fields": []}, identity=id_sg, revision=rev_sg
    )
    bad_chks = [
        c
        for c in rc_sg["instances"][0]["checks"]
        if c["field"] != "instance_generation"
    ]
    bad_insts = [{**rc_sg["instances"][0], "checks": bad_chks}]
    assert not re_m.runtime_evidence_matches(
        {**rc_sg, "instances": bad_insts}, identity=id_sg, revision=rev_sg
    )

    # Ascend MindIE + Custom run_command end-to-end rollout verify
    s_mi = _svc()
    s_mi.models[10]["backend"] = "ascend_mindie"
    s_mi.models[10]["backend_parameters"] = []
    s_mi.models[10]["backend_version"] = "2.1.0"
    s_mi.models[10]["env"] = {"NPU_VISIBLE_DEVICES": "0"}
    s_mi.instances[20]["backend_version"] = "2.1.0"
    pl_mi = dc.build_model_change_plan(
        s_mi.client,
        selector=mo.ModelSelector(model_id=10),
        changes={"env": {"NPU_VISIBLE_DEVICES": "0,1"}},
        server_url=s_mi.base_url,
        organization_id=None,
    )[0]
    rc_mi = dc.apply_model_change_plan(
        s_mi.client, plan=pl_mi, confirmed=True, expected_url=s_mi.base_url
    )[0]
    rf_mi = str(tmp_path / "mi-ro.json")
    ir.prepare_rollout(s_mi.client, plan=pl_mi, applied_result=rc_mi, path=rf_mi)

    def _swap_mi(_r: httpx.Request) -> httpx.Response:
        s_mi.instances.clear()
        s_mi.instances[21] = _f.make_instance(
            id=21, name="demo-inst-21", state="running", backend_version="2.1.0"
        )
        s_mi.logs_by_instance[21] = "MindIE service started\n"
        return httpx.Response(204)

    s_mi.status_overrides[("DELETE", "/v2/model-instances/20")] = _swap_mi
    ek = dict(
        confirmed=True,
        allow_downtime=True,
        timeout_seconds=5.0,
        interval_seconds=0.01,
        inference_api_key="inf-secret",
    )
    ir.execute_rollout(s_mi.client, path=rf_mi, **ek)
    vr_mi = ir.verify_rollout_runtime(
        s_mi.client, path=rf_mi, plan=pl_mi, applied_result=rc_mi
    )
    assert vr_mi["status"] == "generation_verified"
    assert vr_mi["instance_replacement"] == "verified"
    assert vr_mi["unverified_runtime_fields"] == ["env.NPU_VISIBLE_DEVICES"]

    s_cu = _svc(bps=[])
    s_cu.models[10]["backend"] = "custom"
    s_cu.models[10]["backend_version"] = None
    cmd = "python3 -m custom_runner.server --model /models/demo --port {{port}}"
    pl_cu = dc.build_model_change_plan(
        s_cu.client,
        selector=mo.ModelSelector(model_id=10),
        changes={"run_command": cmd},
        server_url=s_cu.base_url,
        organization_id=None,
    )[0]
    rc_cu = dc.apply_model_change_plan(
        s_cu.client, plan=pl_cu, confirmed=True, expected_url=s_cu.base_url
    )[0]
    rf_cu = str(tmp_path / "cu-ro.json")
    ir.prepare_rollout(s_cu.client, plan=pl_cu, applied_result=rc_cu, path=rf_cu)
    _swap_del(s_cu, 22, log_m=False)
    s_cu.logs_by_instance[22] = "custom server listening\n"
    ir.execute_rollout(s_cu.client, path=rf_cu, **ek)
    vr_cu = ir.verify_rollout_runtime(
        s_cu.client, path=rf_cu, plan=pl_cu, applied_result=rc_cu
    )
    assert vr_cu["status"] == "generation_verified"
    assert "run_command" in vr_cu["unverified_runtime_fields"]

    # Negative paths: missing, non-running, stale, contradictory versions, generation change
    s_sg.instances.clear()
    err_miss = _fail(
        _U, re_m.observe_current_runtime, s_sg.client, identity=id_sg, revision=rev_sg
    )
    assert err_miss.details["reason"] == "runtime_generation_unverified"

    s_sg.instances[20] = _f.make_instance(id=20, state="starting")
    err_start = _fail(
        _U, re_m.observe_current_runtime, s_sg.client, identity=id_sg, revision=rev_sg
    )
    assert err_start.details["reason"] == "runtime_generation_unverified"

    s_sg.instances[20] = _f.make_instance(id=20, state="running", stale=True)
    err_stale = _fail(
        _U, re_m.observe_current_runtime, s_sg.client, identity=id_sg, revision=rev_sg
    )
    assert err_stale.details["reason"] == "runtime_generation_unverified"
    ev_stale = re_m.read_runtime_evidence(
        s_sg.adapter, s_sg.models[10], [s_sg.instances[20]], allow_unverified=True
    )
    assert ev_stale[0]["status"] == "unknown"
    assert ev_stale[0]["reason"] == "runtime_instance_stale"

    s_sg.instances[20] = _f.make_instance(
        id=20,
        state="running",
        backend_version="0.4.5",
        api_detected_backend_version="0.4.6",
    )
    err_bv = _fail(
        _U, re_m.observe_current_runtime, s_sg.client, identity=id_sg, revision=rev_sg
    )
    assert err_bv.details["reason"] == "runtime_configuration_mismatched"

    s_sg.instances[20] = _f.make_instance(
        id=20, state="running", backend_version="0.4.5"
    )
    err_cfg_bv = _fail(
        _U, re_m.observe_current_runtime, s_sg.client, identity=id_sg, revision=rev_sg
    )
    assert err_cfg_bv.details["reason"] == "runtime_configuration_mismatched"

    s_2 = _svc(bps=[])
    s_2.models[10]["backend"] = "sglang"
    s_2.models[10]["backend_version"] = None
    s_2.models[10]["replicas"] = 2
    s_2.instances[20] = _f.make_instance(
        id=20, state="running", backend_version="0.4.6"
    )
    s_2.instances[21] = _f.make_instance(
        id=21, name="demo-inst-21", state="running", backend_version="0.4.5"
    )
    s_2.logs_by_instance[21] = "ok\n"
    rev_2 = ci.configuration_revision(s_2.models[10])
    err_mix = _fail(
        _U,
        re_m.observe_current_runtime,
        s_2.client,
        identity={**id_sg, "route_id": 7},
        revision=rev_2,
    )
    assert err_mix.details["reason"] == "runtime_backend_version_mismatch"

    s_bk = _svc(bps=[])
    s_bk.models[10]["backend"] = "sglang"
    s_bk.models[10]["backend_version"] = None
    s_bk.instances[20]["backend"] = "mindie"
    rev_bk = ci.configuration_revision(s_bk.models[10])
    err_bk = _fail(
        _U, re_m.observe_current_runtime, s_bk.client, identity=id_sg, revision=rev_bk
    )
    assert err_bk.details["reason"] == "runtime_configuration_mismatched"

    s_gc = _svc(bps=[])
    s_gc.models[10]["backend"] = "sglang"
    s_gc.models[10]["backend_version"] = None
    rev_gc = ci.configuration_revision(s_gc.models[10])

    def _bump_gen(_req: httpx.Request) -> httpx.Response:
        s_gc.instances[20]["restart_count"] = 1
        return httpx.Response(200, text="restarted\n")

    # Cold-start (0 -> 1) touching unsupported field still blocks verify_runtime_configuration cleanly
    s_cs = _svc(bps=["--max-model-len=8192"])
    s_cs.models[10]["replicas"] = 0
    s_cs.models[10]["ready_replicas"] = 0
    s_cs.instances.clear()
    pl_cs = dc.build_model_change_plan(
        s_cs.client,
        selector=mo.ModelSelector(model_id=10),
        changes={
            "replicas": 1,
            "image_name": "custom/vllm:v1",
            "backend_version": None,
        },
        server_url=s_cs.base_url,
        organization_id=None,
    )[0]
    rc_cs = dc.apply_model_change_plan(
        s_cs.client, plan=pl_cs, confirmed=True, expected_url=s_cs.base_url
    )[0]
    err_cs = _fail(
        _U,
        ir.verify_runtime_configuration,
        s_cs.client,
        path=None,
        plan=pl_cs,
        applied_result=rc_cs,
    )
    assert err_cs.details["reason"] == "runtime_verification_unsupported"

    s_gc.status_overrides[("GET", "/v2/model-instances/20/logs")] = _bump_gen
    err_gc = _fail(
        _U, re_m.observe_current_runtime, s_gc.client, identity=id_sg, revision=rev_gc
    )
    assert err_gc.details["reason"] == "runtime_generation_changed"


def test_non_vllm_backend_mismatch_with_vllm_instance_and_unverified_fields() -> None:
    from gpustack_ctl.deploy import deployment_identity as di
    from gpustack_ctl.models import configuration_identity as ci

    s = _svc(bps=[])
    s.models[10]["backend"] = "sglang"
    s.models[10]["backend_version"] = None
    s.instances[20] = _f.make_instance(id=20, state="running", backend="vllm")
    rev = ci.configuration_revision(s.models[10])
    _, id_sg = di.observe_deployment_identity(
        s.adapter,
        model_id=10,
        route_id=7,
        server_url=s.base_url,
        organization_id=None,
        require_unique_target=True,
    )

    # FakeGPUStackService preserves explicit backend="vllm" on an SGLang model.
    err = _fail(
        _U, re_m.observe_current_runtime, s.client, identity=id_sg, revision=rev
    )
    assert err.details["reason"] == "runtime_configuration_mismatched"
    ev = err.details["evidence"]
    assert ev["status"] == "mismatched"
    assert ev["reason"] == "runtime_backend_mismatch"
    gen_chk = next(c for c in ev["checks"] if c["field"] == "instance_generation")
    assert gen_chk["status"] == "mismatched"

    s.models[10].update(
        image_name="lmsysorg/sglang:v0.4.6",
        gpu_selector={"gpu_ids": ["11-0"]},
        cpu_offloading=True,
    )
    cfg = ci.configuration_revision(s.models[10])["configuration"]
    unverified = re_m.unverified_runtime_fields(cfg)
    assert "image_name" in unverified
    assert "gpu_selector" in unverified
    assert "cpu_offloading" in unverified


def test_cold_start_rejects_lingering_pre_existing_instance() -> None:
    from datetime import UTC

    s = _svc()
    s.models[10]["replicas"] = 0
    s.models[10]["ready_replicas"] = 0
    s.instances[20] = _f.make_instance(
        id=20, state="running", created_at="2020-01-01T00:00:00Z"
    )
    pl = dc.build_model_change_plan(
        s.client,
        selector=mo.ModelSelector(model_id=10),
        changes={"replicas": 1},
        server_url=s.base_url,
        organization_id=None,
    )[0]
    rc = dc.apply_model_change_plan(
        s.client, plan=pl, confirmed=True, expected_url=s.base_url
    )[0]
    assert rc["verification"]["pre_existing_instance_ids"] == [20]
    s.models[10]["ready_replicas"] = 1

    # Lingering pre-existing instance id=20 must be rejected via pre_existing_instance_ids.
    err_pre = _fail(
        _U,
        ir.verify_runtime_configuration,
        s.client,
        path=None,
        plan=pl,
        applied_result=rc,
    )
    assert err_pre.details["reason"] == "runtime_generation_unverified"

    # Fresh instance id=21 passes when pre_existing_instance_ids is recorded.
    s.instances.clear()
    s.instances[21] = _f.make_instance(
        id=21, state="running", created_at="2020-01-01T00:00:00Z"
    )
    s.logs_by_instance[21] = _LM
    res_ok = ir.verify_runtime_configuration(
        s.client, path=None, plan=pl, applied_result=rc
    )
    assert res_ok["status"] == "matched"

    # Fallback when pre_existing_instance_ids is absent from receipt: reject created_at < plan.created_at.
    rc_no_pre = {
        **rc,
        "verification": {
            k: v
            for k, v in rc["verification"].items()
            if k != "pre_existing_instance_ids"
        },
    }
    err_ts = _fail(
        _U,
        ir.verify_runtime_configuration,
        s.client,
        path=None,
        plan=pl,
        applied_result=rc_no_pre,
    )
    assert err_ts.details["reason"] == "runtime_generation_unverified"

    # Fallback succeeds once instance created_at >= plan.created_at.
    s.instances[21]["created_at"] = (
        datetime.now(UTC) + timedelta(seconds=60)
    ).isoformat()
    res_fb = ir.verify_runtime_configuration(
        s.client, path=None, plan=pl, applied_result=rc_no_pre
    )
    assert res_fb["status"] == "matched"


def test_cold_start_verify_restoration_waits_for_starting_instance() -> None:
    from gpustack_ctl.models import restoration_verification as rv

    s = _svc()
    s.models[10]["replicas"] = 0
    s.models[10]["ready_replicas"] = 0
    s.instances.clear()
    pl = dc.build_model_change_plan(
        s.client,
        selector=mo.ModelSelector(model_id=10),
        changes={"replicas": 1},
        server_url=s.base_url,
        organization_id=None,
    )[0]
    rc = dc.apply_model_change_plan(
        s.client, plan=pl, confirmed=True, expected_url=s.base_url
    )[0]
    s.models[10]["ready_replicas"] = 0
    s.instances[21] = _f.make_instance(id=21, state="starting")
    s.logs_by_instance[21] = _LM

    polls = {"n": 0}

    def _inst_list(_r: httpx.Request) -> httpx.Response:
        polls["n"] += 1
        if polls["n"] >= 2:
            s.instances[21]["state"] = "running"
            s.models[10]["ready_replicas"] = 1
        items = list(s.instances.values())
        pg = {"page": 1, "perPage": 100, "total": len(items), "totalPage": 1}
        return httpx.Response(200, json={"items": items, "pagination": pg})

    s.status_overrides[("GET", "/v2/model-instances")] = _inst_list
    phases: list[str] = []
    res, _ = rv.verify_restoration(
        s.client,
        plan=pl,
        applied_result=rc,
        management_base_url=s.base_url,
        inference_api_key="inf-secret-value",
        allow_model_change=True,
        wait_timeout_seconds=10.0,
        wait_interval_seconds=0.01,
        progress_callback=lambda ev: phases.append(str(ev.get("phase"))),
    )
    assert res["runtime_success"] is True
    assert res["readiness"]["wait"]["completed"] is True
    assert res["runtime_configuration"]["status"] == "matched"
    assert res["smoke"]["smoke_success"] is True
    assert polls["n"] >= 2
    assert phases.index("runtime_before") < phases.index("smoke")

    # Fail-fast when instance replacement is required and rollout_file is omitted.
    s_rep = _svc()
    pl_rep, rc_rep = _cp(s_rep)
    s_rep.models[10]["ready_replicas"] = 0
    s_rep.instances[20]["state"] = "starting"
    err_rep = _fail(
        _U,
        rv.verify_restoration,
        s_rep.client,
        plan=pl_rep,
        applied_result=rc_rep,
        management_base_url=s_rep.base_url,
        inference_api_key="inf-secret-value",
        allow_model_change=True,
        wait_timeout_seconds=10.0,
        wait_interval_seconds=0.01,
    )
    assert err_rep.details["reason"] == "runtime_rollout_evidence_required"


def test_unverified_runtime_fields_excludes_disabled_and_shares_scheduling() -> None:
    cfg_disabled = {
        "backend": "sglang",
        "speculative_config": {"enabled": False, "algorithm": "eagle"},
        "extended_kv_cache": {"enabled": False, "ram_ratio": 1.5},
        "placement_strategy": "spread",
        "scaling_schedule": {"enabled": False},
    }
    assert re_m.unverified_runtime_fields(cfg_disabled) == []

    shared_cfg = {
        "image_name": "custom/engine:v1",
        "cpu_offloading": True,
        "distributed_inference_across_workers": True,
        "distributable": True,
        "worker_selector": {"role": "gpu"},
        "gpu_selector": {"gpu_ids": ["11-0"]},
        "gpu_type_selector": {"vendor": "nvidia"},
        "placement_strategy": "binpack",
        "scaling_schedule": {"enabled": True},
        "generic_proxy": True,
        "native_anthropic_api": True,
    }
    expected_shared = {
        "image_name",
        "cpu_offloading",
        "distributed_inference_across_workers",
        "distributable",
        "worker_selector",
        "gpu_selector",
        "gpu_type_selector",
        "placement_strategy",
        "scaling_schedule",
        "generic_proxy",
        "native_anthropic_api",
    }
    for bk in ("vllm", "sglang"):
        got = set(re_m.unverified_runtime_fields({"backend": bk, **shared_cfg}))
        assert expected_shared <= got, (bk, got)

    # Duplicate space-separated parameters trigger fallback; parameter values must not leak.
    dup_bp = ["--tp-size 4", "--tp-size 8", "--mem-fraction-static=0.9"]
    unv_dup = re_m.unverified_runtime_fields(
        {"backend": "sglang", "backend_parameters": dup_bp}
    )
    assert unv_dup == [
        "backend_parameters.mem-fraction-static",
        "backend_parameters.tp-size",
    ]


def test_non_vllm_instance_evidence_unknown_when_backend_or_pinned_version_missing() -> (
    None
):
    from gpustack_ctl.deploy import deployment_identity as di
    from gpustack_ctl.models import configuration_identity as ci

    s = _svc(bps=[])
    s.models[10]["backend"] = "sglang"
    s.models[10]["backend_version"] = None
    s.instances[20] = _f.make_instance(id=20, state="running")
    s.instances[20]["backend"] = None
    rev = ci.configuration_revision(s.models[10])
    _, id_sg = di.observe_deployment_identity(
        s.adapter,
        model_id=10,
        route_id=7,
        server_url=s.base_url,
        organization_id=None,
        require_unique_target=True,
    )

    # Missing instance backend when model backend is known -> unknown, not generation_verified.
    err_bk = _fail(
        _U, re_m.observe_current_runtime, s.client, identity=id_sg, revision=rev
    )
    assert err_bk.details["reason"] == "runtime_configuration_unknown"
    ev_bk = err_bk.details["evidence"]
    assert ev_bk["status"] == "unknown"
    assert "backend" in ev_bk["unknown_fields"]
    gen_bk = next(c for c in ev_bk["checks"] if c["field"] == "instance_generation")
    assert gen_bk["status"] == "unknown"

    # Pinned backend_version unobserved on instance -> unknown with backend_version in unknown_fields.
    s.models[10]["backend_version"] = "0.4.6"
    s.instances[20]["backend"] = "sglang"
    s.instances[20]["backend_version"] = None
    s.instances[20]["api_detected_backend_version"] = None
    rev_bv = ci.configuration_revision(s.models[10])
    err_bv = _fail(
        _U, re_m.observe_current_runtime, s.client, identity=id_sg, revision=rev_bv
    )
    assert err_bv.details["reason"] == "runtime_configuration_unknown"
    ev_bv = err_bv.details["evidence"]
    assert ev_bv["status"] == "unknown"
    assert "backend_version" in ev_bv["unknown_fields"]
    gen_bv = next(c for c in ev_bv["checks"] if c["field"] == "instance_generation")
    assert gen_bv["status"] == "unknown"

    # allow_unverified=True returns unverified result instead of claiming generation_verified.
    unv = re_m.observe_current_runtime(
        s.client, identity=id_sg, revision=rev_bv, allow_unverified=True
    )
    assert unv["status"] == "unverified"
    assert unv["instances"][0]["status"] == "unknown"
    assert "backend_version" in unv["instances"][0]["unknown_fields"]
