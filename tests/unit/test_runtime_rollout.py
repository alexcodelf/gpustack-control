"""Unit tests for runtime evidence, operation records, rollouts, and CLI handlers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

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
    ca_b = {**plan["configuration_after"], "run_command": "x"}
    bad_cf = {**plan, "changes": {"run_command": "x"}, "configuration_after": ca_b}
    b_rc = {**rcpt, "plan_id": bad_cf["plan_id"], "plan_hash": bad_cf["plan_hash"]}
    _fail(_C, vr_fn, s.client, path=rf, plan=bad_cf, applied_result=b_rc)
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
