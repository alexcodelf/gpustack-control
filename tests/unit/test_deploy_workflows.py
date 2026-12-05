"""Unit tests for deploy planning, execution, verification, change, and readiness."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from gpustack_ctl.core.errors import APIError as _A
from gpustack_ctl.core.errors import CLIError as _C
from gpustack_ctl.core.errors import UserActionRequiredError as _U
from gpustack_ctl.deploy import creation_verification as cv
from gpustack_ctl.deploy import deploy_executor as de
from gpustack_ctl.deploy import deployment_change as dc
from gpustack_ctl.deploy import deployment_identity as di
from gpustack_ctl.deploy import deployment_readiness as dr
from gpustack_ctl.deploy import launch_deployment as ld
from gpustack_ctl.deploy.planner import contracts as pc
from gpustack_ctl.deploy.planner import deploy as pd
from gpustack_ctl.models import configuration_snapshot as cs
from gpustack_ctl.models import model_observation as mo

from . import fakes as _f

_EB_K = (
    "compatible compatibility_messages scheduling_messages default_spec "
    "resource_claim error error_message resource_claim_by_cluster_id"
)
_EB = dict.fromkeys(_EB_K.split()) | {"compatible": True}
_EB |= {"compatibility_messages": [], "scheduling_messages": []}
_L1 = "INFO 2026-09-20 00:00:00 [api_server.py:1] non-default args: {'max_model_len': 131072, 'kv_cache_dtype': 'fp8'}\n"
_L2 = "INFO 2026-09-20 00:00:01 [llm_engine.py:2] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=131072, kv_cache_dtype=fp8, enforce_eager=False, speculative_config=None\n"
_LOG = _L1 + _L2
_WK = dict(wait_timeout_seconds=5.0, wait_interval_seconds=0.01)


def _svc(*, auto_route: bool = True) -> _f.FakeGPUStackService:
    s = _f.FakeGPUStackService()
    s.eval_result = dict(_EB)
    m_up = dict(local_path="/models/demo", cluster_id=1, backend="vllm")
    s.models[10].update(m_up | {"owner_principal_id": 1})
    s.routes[7]["owner_principal_id"] = s.clusters[1]["owner_principal_id"] = 1
    s.backends[1]["version_configs"] = {"0.11.0": {}, "default": {}}
    s.logs_by_instance[20] = _LOG
    if auto_route:

        def _post_m(req: httpx.Request) -> httpx.Response:
            pl = json.loads(req.content)
            nid = max(s.models, default=10) + 1
            ts = "2026-09-20T00:00:00+00:00"
            m = {"id": nid, **pl, "ready_replicas": pl.get("replicas", 1)}
            m |= {"owner_principal_id": 1, "created_at": ts, "updated_at": ts}
            s.models[nid] = m
            rid = max(s.routes, default=7) + 1
            rk = {"name": pl["name"], "effective_name": pl["name"]}
            s.routes[rid] = _f.make_route(
                id=rid, **rk, models=[nid], owner_principal_id=1
            )
            tid = max(s.route_targets, default=8) + 1
            s.route_targets[tid] = _f.make_route_target(
                id=tid, route_id=rid, route_name=pl["name"], model_id=nid
            )
            return httpx.Response(200, json=m)

        s.status_overrides[("POST", "/v2/models")] = _post_m
    return s


def _fail(exc: type[Any], fn: object, *a: object, **kw: object) -> Any:
    with pytest.raises(exc) as ei:
        fn(*a, **kw)  # type: ignore[operator]
    return ei.value


def _prep(s: _f.FakeGPUStackService, model: str = "/models/ex", **kw: Any) -> dict:
    it_k = dict(source="local_path", model=model, cluster=1, backend="vllm")
    it = pd.DeploymentIntent(**(it_k | kw))
    return pd.prepare_deployment(s.client, it, environment_url=s.base_url)[0].to_dict()


def _app(s: _f.FakeGPUStackService, p: dict, **kw: Any) -> Any:
    k = dict(raw_plan_payload=p, expected_url=s.base_url) | kw
    return de.apply_deployment_plan(s.client, **k)


def _chg(s: _f.FakeGPUStackService, chg: dict, **kw: Any) -> dict:
    k = dict(selector=mo.ModelSelector(model_id=10), changes=chg)
    k |= dict(server_url=s.base_url, organization_id=None) | kw
    return dc.build_model_change_plan(s.client, **k)[0]


def _wait(s: _f.FakeGPUStackService, m: dict | None = None, **kw: Any) -> Any:
    dk = dict(initial_model=m or s.models[10], model_id=10, expected_replicas=1)
    return dr.wait_for_deployment_readiness(
        s.client, **(dk | {"default_route_name": "demo"} | kw)
    )


def _snap(tmp_path: Path, s: _f.FakeGPUStackService) -> Path:
    sp = tmp_path / "snap.json"
    k = dict(route_name=None, model_id=10, server_url=s.base_url, organization_id=None)
    cs.create_snapshot(s.client, **k, path=sp)
    return sp


def _lreq(**over: object) -> ld.LaunchRequest:
    base: dict = dict(query="/models/demo-x", sources=("local_path",), cluster=1)
    base |= dict(explicit_sources=False, backend=None, replicas=1, no_input=True)
    base |= dict(replicas_overridden=False, distributed_across_workers="auto")
    base |= dict(scheduling_preference="auto", wait_timeout_seconds=5.0)
    return ld.LaunchRequest(**(base | {"wait_interval_seconds": 0.01} | over))


class _TTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def _cli(s: Any, line: str, *extra: str, stdin_text: str = "") -> tuple[int, Any]:
    cmd = [*line.split(), *extra, "--output", "json"]
    c, _, _, p = _f.invoke_cli(cmd, service=s, stdin_text=stdin_text)
    return c, p


def test_planner_prepare_review_validate_and_recheck() -> None:
    s = _svc()
    pdict = _prep(s, model="/models/qwen", cluster="1", replicas=1)
    assert pdict["status"] == "ready"
    assert pc.build_model_create_payload(pdict)["name"].startswith("local-qwen")
    pd.validate_assessed_plan(pdict)
    it_cat = pd.DeploymentIntent(candidate_id="catalog:1", cluster=1)
    cp = pd.prepare_deployment(s.client, it_cat, environment_url=s.base_url)[0]
    assert cp.requested["source"] == "catalog"
    ms0 = dict(source="local_path", local_path="/m", backend="vllm", name="m1")
    ms0["replicas"] = 1
    def_s = {**ms0, "backend": "sglang", "gpu_filters": {"vendor": "nvidia"}}
    ev_def = {"request": {"cluster_id": 1, "model_specs": [ms0]}}
    ev_def["result"] = {"default_spec": def_s}
    _, chg, blk = pd.review_server_defaults(ms0, ev_def)
    assert "server_defaults_conflict" in {b["code"] for b in blk}
    assert any(c["kind"] == "conflict" for c in chg)
    assert pd.recheck_deployment(s.client, pdict)["status"] == "compatible"
    s.clusters[1]["owner_principal_id"] = "999"
    _fail(_C, pd.recheck_deployment, s.client, pdict)
    _fail(_C, pc.extract_plan_document, {"plan_hash": "0" * 64})
    it_b = pd.DeploymentIntent(source="catalog", model_set_id=1, model_set_name="bad")
    _fail(_C, pd.resolve_deployment_intent, s.client, it_b, 1)
    it_ok = pd.DeploymentIntent(source="catalog", model_set_id=1, backend="vllm")
    assert pd.resolve_deployment_intent(s.client, it_ok, 1)[0]["backend"] == "vllm"


def test_apply_executor_and_creation_verification() -> None:
    s = _svc()
    pdict = _prep(s, model="/models/new-m", name="new-m")
    prev = de.preview_deployment_plan(pdict, expected_url=s.base_url)
    assert prev["dry_run"] and prev["planned_request"]["path"] == "/v2/models"
    _fail(_U, _app, s, pdict, confirmed=False)
    past = (datetime.now(UTC) - timedelta(seconds=5)).isoformat()
    _fail(_C, _app, s, {**pdict, "expires_at": past}, confirmed=True)
    res = _app(s, pdict, confirmed=True, wait=True, **_WK)[0]
    assert res["phase"] == "complete"
    assert res["verification"]["configuration"] == "matched"
    pl_spec = dict(name="m", access_policy="allowed_users", replicas=2)
    pl_spec |= {"lora_list": [{"lora_name": "m:adapter1"}]}
    pl_spec["gpu_type_selector"] = {"type": "A100"}
    pl_spec |= dict(scaling_schedule=dict(enabled=True, paused=True, mode="time"))
    pl_spec |= dict(extended_kv_cache=dict(enabled=True, mode="shared"))
    exp = cv.expected_model_configuration(pl_spec, model_id=12, owner_principal_id=1)
    assert exp["access_policy"] == "allowed_principals" and exp["replicas"] == 0
    kv_o = dict(enabled=True, mode="shared", ram_size=None, ram_ratio=None)
    gts = {**exp["gpu_type_selector"], "accelerator_partitioned_profile": None}
    obs = {**exp, "extended_kv_cache": kv_o, "gpu_type_selector": gts}
    kv_p = dict(enabled=True, mode="shared", ram_size=10)
    ms = cv.model_field_matches
    assert ms("extended_kv_cache", kv_p, obs["extended_kv_cache"])
    assert ms("gpu_type_selector", exp["gpu_type_selector"], obs["gpu_type_selector"])
    s.models[12] = {**_f.make_model(id=12), "name": "wrong"}
    vc_m = cv.verify_created_model
    _fail(_A, vc_m, s.client, model_id=12, create_payload={"name": "m"})
    ng = cv._norm_gpu({"accelerator_sliced_memory_percentage": 50})
    assert ng["accelerator_sliced_cores_percentage"] == 100
    assert cv._norm_sched({"enabled": False, "paused": True})["paused"] is False
    sc_r = dict(enabled=True, baseline_replicas=1, rules=[{"replicas": 3}])
    assert cv._allowed_reps(sc_r) == {1, 3}
    assert ms(
        "scaling_schedule", {"enabled": False}, {"enabled": False, "paused": False}
    )
    assert ms("roles", [{"replicas": 1}], [{"replicas": 1}])
    assert ms("lora_list", [{"lora_name": "a"}], [{"lora_name": "a"}])


def test_identity_and_readiness_wait_paths() -> None:
    s = _svc()
    assert di.same_org_scope(1, "1") and not di.same_org_scope(1, "2")
    _fail(_C, di.require_requested_model_scope, {"organization_id": 2}, "1")
    idk = dict(model_id=10, server_url=s.base_url, organization_id=None)
    id1 = di.observe_deployment_identity(s.adapter, **idk)[1]
    assert id1["model_id"] == 10 and id1["route_id"] == 7
    di.require_route_attribution(s.adapter, id1, reason="verify")
    assert "cluster_id" in di.identity_mismatches(id1, {**id1, "cluster_id": 99})
    w_ok = _wait(
        s, timeout_seconds=1.0, interval_seconds=0.01, discover_existing_route=True
    )
    assert w_ok.wait["completed"]
    s.models[10].update({"ready_replicas": 0, "restart_on_error": False})
    s.instances[20]["state"] = "error"
    _fail(_U, _wait, s, timeout_seconds=0.1, interval_seconds=0.01)
    rpl = dr.build_replan_command({"source": "huggingface", "model": "org/m"})
    assert "deploy plan" in rpl


def test_deployment_change_and_restore_paths(tmp_path: Path) -> None:
    s = _svc()
    sp = _snap(tmp_path, s)
    chg = {"backend_parameters": ["--max-model-len=8192"]}
    plan = _chg(s, chg)
    assert plan["status"] == "ready"
    assert plan["change_effect"]["instance_replacement_required"]
    pf = dc.save_change_plan(plan, tmp_path / "chg.json")
    assert Path(pf).is_file()
    prev = de.preview_deployment_plan(plan, expected_url=s.base_url)
    assert prev["planned_request"]["method"] == "PUT"
    ap, ak = dc.apply_model_change_plan, dict(confirmed=True, expected_url=s.base_url)
    applied = ap(s.client, plan=plan, wait=True, **ak, **_WK)[0]
    assert applied["phase"] == "written"
    assert applied["verification"]["configuration"] == "matched"
    s.models[10]["description"] = "drifted"
    e_d = _fail(_C, ap, s.client, plan=plan, **ak)
    assert e_d.details["reason"] == "configuration_drift"
    s.models[10]["meta"] = {"old": "1"}
    _fail(_U, _chg, s, chg, baseline_snapshot=str(sp))
    s = _svc()
    assert _chg(s, chg, baseline_snapshot=str(sp))["baseline"]["snapshot_id"]
    rk_p = dict(snapshot_path=str(sp), organization_id=None)
    rp = dc.build_restore_plan(s.client, **rk_p, server_url=s.base_url)[0]
    assert rp["plan_kind"] == dc.RESTORE_PLAN_KIND
    assert de.preview_deployment_plan(rp)["plan_kind"] == dc.RESTORE_PLAN_KIND
    assert _chg(s, {"replicas": 1}, plan_kind=dc.RESTORE_PLAN_KIND)["status"] == "ready"
    assert _app(s, rp, confirmed=True)[0]["plan_id"] == rp["plan_id"]
    s2 = _svc()
    s2.models[10]["backend_parameters"] = ["--max-model-len=8192"]
    put10 = ("PUT", "/v2/models/10")
    s2.status_overrides[put10] = _f.FakeGPUStackService().handler
    rp2 = dc.build_restore_plan(s2.client, **rk_p, server_url=s2.base_url)[0]
    ak2 = dict(plan=rp2, confirmed=True, expected_url=s2.base_url)
    s2.status_overrides[put10] = httpx.Response(422, json={"message": "bad req"})
    assert _fail(_C, ap, s2.client, **ak2).details["request_outcome"] == "failed"
    for br in (httpx.Response(500, json={"message": "err"}), httpx.ReadTimeout("to")):
        s2.status_overrides[put10] = br
        assert _fail(_C, ap, s2.client, **ak2).details["request_outcome"] == "unknown"


def test_launch_and_deploy_cli_commands(tmp_path: Path) -> None:
    s = _svc()
    rld = ld.run_launch_deployment
    ik = dict(stdin=io.StringIO(), stderr=io.StringIO(), environment_url=s.base_url)
    dry_res = rld(s.client, _lreq(dry_run=True), **ik)[0]
    assert dry_res["dry_run"] and "dry_run_plan_id" in dry_res["launch"]
    lr_live = _lreq(query="/models/live-x", confirmed=True, backend="vllm")
    live_res = rld(s.client, lr_live, **ik)[0]
    assert live_res["phase"] == "complete"
    assert "access create" in live_res["next_steps"]["access_create"]
    s.clusters[2] = dict(id=2, name="c2", state="ready", provider="Docker")
    s.model_sets[10] = {"id": 10, "name": "qwen"}
    s.model_set_specs[10] = [
        dict(name="s0", backend="vllm"),
        dict(name="s1", backend="sglang"),
    ]
    es, rq0, p0 = io.StringIO(), _lreq(cluster=None), ("gpustackctl",)
    assert ld._select_cluster(s.client, _TTY("9\n2\n"), es, False, rq0, p0) == 2
    c0 = dict(index=0, spec=dict(backend="vllm", description="d"))
    cat_c = {"choices": [c0, {"index": 1, "spec": {"backend": "sglang"}}]}
    assert ld._select_catalog_spec(cat_c, _TTY("9\n1\n"), es) == 1
    rdy = dict(status="ready", blockers=[])
    assert ld._select_launch_action(rdy, _TTY("bad\n2\n"), es) == "refresh"
    assert ld._select_launch_action(rdy, _TTY("1\n"), es) == "apply"
    blk = dict(status="blocked", blockers=["b"])
    assert ld._select_launch_action(blk, _TTY("\n"), es) == "cancel"
    c1 = dict(
        candidate_id="catalog:1", source="catalog", model_set_id=1, display_name="c1"
    )
    c1["metadata"] = {"tasks": ["chat"]}
    c2 = dict(candidate_id="huggingface:a/b", source="huggingface", model="a/b")
    cands = dict(recommended_candidate_id="huggingface:a/b", candidates=[c1, c2])
    sc = ld._select_candidate
    assert sc(cands, _TTY("1\n"), es, False, _lreq(query="c1"), p0) == "catalog:1"
    one = dict(query="a/b", candidates=[c2])
    assert sc(one, io.StringIO(), es, True, _lreq(query="a/b"), p0) == "huggingface:a/b"
    _fail(_U, sc, cands, io.StringIO(), es, True, _lreq(query="a/b"), p0)
    prog = dict(phase="downloading", download_progress=42.5, message="pulling")
    ld.write_launch_wait_progress(prog | {"next_check_seconds": 1.5}, stream=es)
    assert "42.50%" in es.getvalue() and "next check 1.5s" in es.getvalue()
    lk = dict(
        backend="vllm", replicas=2, replicas_overridden=True, progress_mode="lines"
    )
    lr_c = _lreq(
        **lk, distributed_across_workers="true", scheduling_preference="spread"
    )
    assert any(
        "--progress lines" in x for x in ld.deploy_continuation_commands(lr_c, p0)
    )
    pt = ld._prompt_target(_lreq(query=None), _TTY("  /models/t  \n"), es)
    assert pt.query == "/models/t"
    _fail(_U, ld._select_cluster, s.client, _TTY(""), es, True, rq0, p0)
    rq_n = _lreq(query=None, no_input=False)
    _fail(_U, rld, s.client, rq_n, stdin=io.StringIO(), stderr=es)
    eb = tmp_path / "ev.json"
    ms_e = [dict(source="local_path", local_path="/models/a")]
    eb.write_text(json.dumps({"cluster_id": 1, "model_specs": ms_e}))
    assert _cli(s, f"deploy evaluate -f {eb}")[0] == 0
    pf, rf = tmp_path / "plan.json", tmp_path / "rcpt.json"
    pc1 = "deploy plan --source local_path --model /models/cli-m --cluster-id 1"
    c, p = _cli(s, f"{pc1} --backend vllm --save-to {pf}")
    assert c == 0 and p["data"]["status"] == "ready"
    assert _cli(s, f"deploy apply -f {pf} --dry-run")[1]["data"]["dry_run"]
    acmd = f"deploy apply -f - --confirm --wait --wait-timeout 5 --result-file {rf}"
    assert _cli(s, acmd, stdin_text=pf.read_text())[1]["data"]["phase"] == "complete"
    cf = tmp_path / "chg_in.json"
    chg_s = '{"backend_parameters":["--max-model-len=4096"]}'
    cf.write_text(chg_s)
    c_out = tmp_path / "c.json"
    _, p_mc = _cli(
        s, "deploy plan --model-id 10 --change-json", chg_s, "--save-to", str(c_out)
    )
    assert p_mc["data"]["plan_kind"] == "model_change"
    sp = _snap(tmp_path, _svc())
    bcmd = f"deploy plan --baseline-snapshot {sp} -f {cf}"
    assert (
        _cli(s, f"{bcmd} --save-to {tmp_path / 'c2.json'}")[1]["data"]["plan_kind"]
        == "model_change"
    )
    lc1 = "deploy --model /models/launch-x --cluster-id 1 --sources local_path"
    assert _cli(s, f"{lc1} --wait-timeout 5 --dry-run")[1]["data"]["dry_run"]
    for bad_cmd in (
        "deploy --model /m --spec-file x.json",
        "deploy --model /m plan --source local_path",
        f"deploy plan -f {pf} --source local_path",
        "deploy plan --model-id 10 --cluster-id 1",
        "deploy plan --model-id 10 --route-id 0",
        "deploy plan --model-id 10 --change-json [1,2]",
        "deploy plan --model-id 10 --change-json {",
        f"deploy plan --model-id 10 --change-json {{}} -f {cf}",
        "deploy plan --cluster-id 1",
        f"deploy plan --baseline-snapshot {tmp_path / 'missing.json'} --change-json {{}}",
    ):
        assert _cli(s, bad_cmd)[0] != 0
    assert _cli(s, "deploy apply -f - --confirm", stdin_text="\xff")[0] != 0
    assert _cli(s, "deploy apply -f - --dry-run", stdin_text=pf.read_text())[0] == 0
    _cli(s, "deploy --help")


def test_executor_readiness_planner_and_verification_edge_cases(
    tmp_path: Path, monkeypatch: Any
) -> None:
    s = _svc()
    for pf, pj, st in (
        ("-", None, "   "),
        (None, None, None),
        (str(tmp_path / "no.json"), None, None),
        (None, "[1]", None),
    ):
        _fail(_C, de.load_plan_payload, plan_file=pf, plan_json=pj, stdin_text=st)
    big = tmp_path / "big.json"
    big.write_bytes(b"{" + b" " * (de.MAX_RECORD_BYTES + 5) + b"}")
    big.chmod(0o600)
    _fail(_C, de.load_plan_payload, plan_file=str(big), plan_json=None, stdin_text=None)
    pdict = _prep(s, model="/models/ex", name="ex", replicas=1)
    rs = {**pdict["reviewed_spec"], "scaling_schedule": dict(enabled=True, paused=True)}
    zp = {**pdict, "reviewed_spec": rs}
    zp["plan_hash"] = pc.compute_plan_hash(zp)
    zp["plan_id"] = f"plan-{zp['plan_hash'][:12]}"
    _fail(_C, _app, s, zp, confirmed=True, wait=False)
    _fail(_C, _app, s, pdict, expected_organization_id="99", confirmed=True)
    sz = _svc()
    r0 = dict(start_cron="0 0 * * *", replicas=1, duration_seconds=60)
    sc0 = dict(enabled=True, paused=True, baseline_replicas=0, rules=[r0])
    ms_z = dict(source="local_path", local_path="/models/z0", name="z0")
    ms_z |= dict(cluster_id=1, backend="vllm", scaling_schedule=sc0)
    it0 = pd.DeploymentIntent(model_spec=ms_z, cluster=1)
    sp0 = pd.prepare_deployment(sz.client, it0, environment_url=sz.base_url)[
        0
    ].to_dict()

    def _post_z(req: httpx.Request) -> httpx.Response:
        pl = json.loads(req.content)
        zm = {**_f.make_model(id=11), **pl, "replicas": 0, "ready_replicas": 0}
        zm["owner_principal_id"] = 1
        sz.models[11] = zm
        return httpx.Response(200, json=zm)

    sz.status_overrides[("POST", "/v2/models")] = _post_z
    _fail(_U, _app, sz, sp0, confirmed=True, wait=True)
    s2 = _svc()
    s2.status_overrides[("POST", "/v2/models")] = httpx.ReadTimeout("timeout")
    mk_h = {"gpustack_control_plan_hash": pdict["plan_hash"]}
    s2.models[19] = {**_f.make_model(id=19, name="ex"), "meta": mk_h}
    cf_e = _fail(_A, _app, s2, pdict, confirmed=True)
    assert cf_e.code == "write_outcome_unknown"
    assert cf_e.details["reconciliation"]["status"] == "found"
    s2.models[20] = _f.make_model(id=20, name="ex")
    assert de._reconcile(s2.client, "ex", pdict["plan_hash"])["status"] == "found"
    s2.models[19]["meta"] = {}
    assert de._reconcile(s2.client, "ex", pdict["plan_hash"])["status"] == "ambiguous"

    def _ki_wait(*_a: object, **_k: object) -> object:
        raise KeyboardInterrupt()

    monkeypatch.setattr(de, "wait_for_deployment_readiness", _ki_wait)
    ki = _fail(_U, _app, _svc(), pdict, confirmed=True, wait=True)
    assert ki.details["phase"] == "wait"
    monkeypatch.undo()
    dr.validate_wait_options(wait_timeout_seconds=1.0, wait_interval_seconds=0.5)
    for tb, ib in ((-1, 1), (1, 0), (float("inf"), 1)):
        _fail(
            _C,
            dr.validate_wait_options,
            wait_timeout_seconds=tb,
            wait_interval_seconds=ib,
        )
    sch = dict(enabled=True, paused=False, baseline_replicas=2, rules=[{"replicas": 3}])
    sm = dict(replicas=2, scaling_schedule=sch)
    exp_r = dr.resolve_expected_replicas(
        sm, expected_replicas=1, allowed_replicas={1, 2, 3}
    )
    assert exp_r == 2
    rm = dict(state="running", replicas=1, ready_replicas=1)
    rm |= dict(
        roles=[dict(name="worker", replicas=2)], disaggregation={"readiness": "all"}
    )
    rm["role_status"] = dict(worker=dict(ready=2, desired=2))
    assert dr.role_replica_counts(rm) == (2, 2) and dr._model_ready(rm, 2)
    m_fail = dict(restart_on_error=False, replicas=1, ready_replicas=0)
    assert dr.instances_failed_without_restart(m_fail, [{"state": "error"}])
    sr = _svc()
    sr.status_overrides[("GET", "/v2/model-route-targets")] = httpx.Response(
        500, json={"message": "down"}
    )
    ri, iss, obs = dr.lookup_route_info(
        sr.adapter, model_id=10, default_route_name="demo"
    )
    assert (
        not obs and ri["route_id"] == 7 and iss["code"] == "route_target_lookup_failed"
    )
    sr.routes[8] = _f.make_route(id=8, name="demo", models=[10])
    rs_fn = dr.lookup_route_summary
    assert (
        rs_fn(sr.adapter, route_name="demo")[1]["code"]
        == "route_summary_lookup_ambiguous"
    )
    sr.status_overrides[("GET", "/v2/model-routes")] = httpx.Response(
        500, json={"message": "rt"}
    )
    assert (
        rs_fn(sr.adapter, route_name="demo")[1]["code"] == "route_summary_lookup_failed"
    )
    sr.status_overrides.clear()
    sr.route_targets[9] = _f.make_route_target(
        id=9, route_id=8, route_name="alt", model_id=10
    )
    ri2 = dr.lookup_route_info(
        sr.adapter, model_id=10, default_route_name="none", discover_existing_route=True
    )
    assert ri2[1]["code"] == "route_target_identity_ambiguous"
    assert dr._route_observation_issue(
        route_lookup_succeeded=True, route_targets_seen=False
    )
    amb = dict(
        code="route_target_identity_ambiguous", details={"routes": [{"name": "r1"}]}
    )
    _fail(_U, dr._require_route_choice, amb, operation="restart")
    ss = _svc()
    ss.instances.clear()
    ws_k = dict(model_id=10, timeout_seconds=0.5, interval_seconds=0.01)
    assert dr.wait_for_instances_stopped(ss.client, **ws_k)["instance_count"] == 0
    ss.instances[20] = _f.make_instance(id=20, model_id=10, state="running")
    _fail(
        _C,
        dr.wait_for_instances_stopped,
        ss.client,
        **(ws_k | {"timeout_seconds": 0.05}),
    )
    we = dr.wait_for_existing_model_readiness
    we_k = dict(default_route_name=None, timeout_seconds=1.0, interval_seconds=0.01)
    for bm in (
        {"id": 10, "replicas": 0, "scaling_schedule": {"enabled": True}},
        {"id": 10, "replicas": 0},
    ):
        _fail(_C, we, s.client, initial_model=bm, **we_k)
    sw = _svc()
    sw.models[10] |= dict(state="running", roles=[dict(name="w", replicas=1)])
    sw.models[10]["role_status"] = dict(w=dict(ready=1, desired=1))
    assert we(sw.client, initial_model=sw.models[10], **we_k)[0]["wait"]["completed"]
    s0 = _svc()
    m0 = {**s0.models[10], "replicas": 0, "ready_replicas": 0}
    m0["scaling_schedule"] = dict(enabled=True, baseline_replicas=0)
    err0 = _fail(_U, _wait, s0, m0, timeout_seconds=0.5, interval_seconds=0.01)
    assert err0.details["reason"] == "scheduled_replicas_zero"
    st = _svc()
    st.models[10]["ready_replicas"] = 0
    st.instances[20].update(
        state="error", state_message="0/1 nodes available; insufficient VRAM"
    )
    _fail(_C, _wait, st, timeout_seconds=0.01, interval_seconds=0.01)
    dl_m = dict(id=10, name="demo", cluster_id=1, replicas=1, ready_replicas=0)
    dl_m |= dict(state="downloading", download_progress=50)
    wk_e = dict(attempt=1, elapsed_seconds=1.0, next_check_seconds=2.0, model=dl_m)
    wk_e |= dict(expected_replicas=1, model_ready=False, route_ready=None)
    wk_e |= dict(route_lookup_observed=True, route_info={}, instances=[])
    pdl = dr.build_wait_progress_entry(**wk_e)
    assert pdl["phase"] == "downloading"
    sv = _svc()
    sv.instances[20]["computed_resource_claim"] = {"vram": {"0": 1024}}
    rk_b = dict(target_cluster=dict(id=1, name="c1"), available_vram_bytes=100)
    rk_b |= dict(required_vram_floor_bytes=500, reason_codes={"insufficient_vram"})
    rem = dr.build_resource_remediation(sv.client, **rk_b)
    rr_m = dict(id=10, source="huggingface", huggingface_repo_id="a/b", cluster_id=1)
    rr_m |= dict(replicas=1, placement_strategy="spread")
    rr_m["distributed_inference_across_workers"] = False
    msg_v = "Available VRAM 8.0 GiB, required VRAM 24.0 GiB"
    rr_s = dict(selected_instance={"state_message": msg_v})
    rr_s["analysis"] = {"probable_causes": [{"code": "insufficient_vram"}]}
    rrem = dr._build_readiness_remediation(sv.client, rr_m, rr_s)
    assert (
        rem["status"] == "action_required"
        and rem["stop_candidates"][0]["model_id"] == 10
    )
    assert rrem["stop_candidates"]
    cat_q = dict(source="catalog", model_set_id=5, model_set_name="qwen")
    cat_q |= dict(catalog_spec_index=1, cluster=1)
    assert "--catalog-spec-index 1" in dr.build_replan_command(cat_q)
