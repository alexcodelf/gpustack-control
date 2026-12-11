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


def test_launch_interactive_quiet_and_jsonl_preserve_prompts_and_menus() -> None:
    rld = ld.run_launch_deployment
    for mode in ("quiet", "jsonl"):
        s = _svc()
        s.clusters[2] = dict(
            id=2, name="c2", state="ready", provider="Docker", owner_principal_id=1
        )
        s.model_sets = {
            1: {"id": 1, "name": "qwen-set"},
            2: {"id": 2, "name": "qwen-alt"},
        }
        sp0 = dict(
            name="s0", backend="vllm", source="local_path", local_path="/models/demo"
        )
        sp1 = dict(
            name="s1", backend="sglang", source="local_path", local_path="/models/demo"
        )
        s.model_set_specs = {1: [sp0, sp1], 2: [sp0, sp1]}
        err = io.StringIO()
        req = _lreq(
            query=None,
            sources=("catalog",),
            explicit_sources=True,
            cluster=None,
            no_input=False,
            progress_mode=mode,
        )
        inp = _TTY("qwen\n1\n1\n0\n2\n1\n")
        res = rld(s.client, req, stdin=inp, stderr=err, environment_url=s.base_url)[0]
        assert res["phase"] == "complete"
        out = err.getvalue()
        for expected in (
            "Model reference or search query",
            "1. prod (cluster ID 1)",
            "Select deployment cluster 1-2",
            "Model candidates:",
            "Select model candidate 1-2",
            "Catalog specification 0:",
            "Select a listed Catalog specification index",
            "Server-assessed deployment",
            "Exact reviewed specification",
            "Choose an action:",
            "1. Apply reviewed plan and wait",
        ):
            assert expected in out
        for suppressed in (
            "No GPUStack resources will change",
            "Effective target:",
            "Resolving model candidates...",
            "Requesting Server assessment",
            "Refreshing GPUStack resources",
            "Applying the confirmed plan",
            "Route is ready.",
        ):
            assert suppressed not in out
        prog_lines = [
            json.loads(ln[ln.index("{") :])
            for ln in out.splitlines()
            if '"type": "progress"' in ln
        ]
        assert bool(prog_lines) is (mode == "jsonl")
        if mode == "jsonl":
            assert prog_lines[0]["type"] == "progress"
            assert prog_lines[0]["data"]["phase"] == "ready"

    s_auto = _svc()
    err_auto = io.StringIO()
    req_auto = _lreq(
        query="/models/demo",
        cluster=None,
        backend="vllm",
        no_input=False,
        progress_mode="quiet",
    )
    res_auto = rld(
        s_auto.client,
        req_auto,
        stdin=_TTY("1\n"),
        stderr=err_auto,
        environment_url=s_auto.base_url,
    )[0]
    assert res_auto["phase"] == "complete"
    out_auto = err_auto.getvalue()
    assert "Exact reviewed specification" in out_auto
    assert "Choose an action:" in out_auto
    for suppressed in (
        "Using the only visible cluster",
        "Using the only explicit model match",
        "Model candidates:",
        "Resolving model candidates...",
        "Requesting Server assessment",
        "Route is ready.",
    ):
        assert suppressed not in out_auto

    s_cfm = _svc()
    err_cfm = io.StringIO()
    req_cfm = _lreq(
        query="/models/demo-cfm",
        cluster=1,
        backend="vllm",
        confirmed=True,
        no_input=False,
        progress_mode="quiet",
    )
    assert (
        rld(
            s_cfm.client,
            req_cfm,
            stdin=_TTY(""),
            stderr=err_cfm,
            environment_url=s_cfm.base_url,
        )[0]["phase"]
        == "complete"
    )
    assert err_cfm.getvalue() == ""

    err_blk = io.StringIO()
    req_blk = _lreq(
        query="/models/demo-blk",
        cluster=1,
        backend=None,
        confirmed=True,
        no_input=False,
        progress_mode="quiet",
    )
    _fail(
        _U,
        rld,
        s_cfm.client,
        req_blk,
        stdin=_TTY("3\n"),
        stderr=err_blk,
        environment_url=s_cfm.base_url,
    )
    assert "Execution blockers:" in err_blk.getvalue()
    assert "Choose an action:" in err_blk.getvalue()
    assert "Requesting Server assessment" not in err_blk.getvalue()

    s_hd = _svc()
    err_hd = io.StringIO()
    req_hd = _lreq(
        query="/models/demo-hd",
        cluster=None,
        backend="vllm",
        confirmed=True,
        no_input=True,
        progress_mode="quiet",
    )
    assert (
        rld(
            s_hd.client,
            req_hd,
            stdin=io.StringIO(),
            stderr=err_hd,
            environment_url=s_hd.base_url,
        )[0]["phase"]
        == "complete"
    )
    assert err_hd.getvalue() == ""

    s_hd.clusters[2] = dict(
        id=2, name="c2", state="ready", provider="Docker", owner_principal_id=1
    )
    err_mc = io.StringIO()
    _fail(
        _U,
        rld,
        s_hd.client,
        req_hd,
        stdin=io.StringIO(),
        stderr=err_mc,
        environment_url=s_hd.base_url,
    )
    assert err_mc.getvalue() == ""

    s_hd.model_sets = {
        1: {"id": 1, "name": "qwen-set"},
        2: {"id": 2, "name": "qwen-alt"},
    }
    err_amb = io.StringIO()
    req_amb = _lreq(
        query="qwen",
        sources=("catalog",),
        explicit_sources=True,
        cluster=1,
        confirmed=True,
        no_input=True,
        progress_mode="quiet",
    )
    _fail(
        _U,
        rld,
        s_hd.client,
        req_amb,
        stdin=io.StringIO(),
        stderr=err_amb,
        environment_url=s_hd.base_url,
    )
    assert err_amb.getvalue() == ""


def test_deploy_apply_next_actions_saved_vs_inline_plan(tmp_path: Path) -> None:
    cases = [
        (
            "rollout_plan",
            '{"backend_parameters":["--max-model-len=4096"]}',
            "models rollout plan",
            "--save-to rollout.json",
        ),
        (
            "runtime_verify",
            '{"replicas":1}',
            "models runtime verify",
            "--api-key-file KEYFILE",
        ),
    ]
    for idx, (action, chg_json, subcmd, tail) in enumerate(cases):
        s_plan = _svc()
        pf = tmp_path / f"chg-plan-{idx}.json"
        c_p, _ = _cli(
            s_plan,
            "deploy plan --model-id 10 --change-json",
            chg_json,
            "--save-to",
            str(pf),
        )
        assert c_p == 0
        raw_plan = pf.read_text()

        rf_saved = tmp_path / f"rcpt-saved-{idx}.json"
        s_saved = _svc()
        c_s, p_s = _cli(
            s_saved, f"deploy apply -f {pf} --confirm --result-file {rf_saved}"
        )
        assert c_s == 0
        d_s = p_s["data"]
        assert d_s["source_plan_file"] == str(pf.absolute())
        cmd_s = next(a["command"] for a in d_s["next_actions"] if a["action"] == action)
        assert cmd_s == f"gpustackctl {subcmd} -f {rf_saved}"
        assert "--plan-file PLAN" not in cmd_s
        saved_doc = json.loads(rf_saved.read_text())["data"]
        assert saved_doc["source_plan_file"] == str(pf.absolute())
        assert saved_doc["next_actions"] == d_s["next_actions"]
        if action == "rollout_plan":
            ro_s = tmp_path / f"rollout-saved-{idx}.json"
            assert (
                _cli(s_saved, f"models rollout plan -f {rf_saved} --save-to {ro_s}")[0]
                == 0
            )

        for mode_idx, (extra, stdin_txt) in enumerate(
            [
                (["--plan-json", raw_plan], ""),
                (["-f", "-"], raw_plan),
            ]
        ):
            rf_in = tmp_path / f"rcpt-inline-{idx}-{mode_idx}.json"
            s_in = _svc()
            c_i, p_i = _cli(
                s_in,
                f"deploy apply --confirm --result-file {rf_in}",
                *extra,
                stdin_text=stdin_txt,
            )
            assert c_i == 0
            d_i = p_i["data"]
            assert "source_plan_file" not in d_i
            cmd_i = next(
                a["command"] for a in d_i["next_actions"] if a["action"] == action
            )
            assert f"-f {rf_in}" not in cmd_i
            expected_prefix = (
                f"gpustackctl {subcmd} --plan-file PLAN --apply-result-file {rf_in}"
            )
            assert cmd_i.startswith(expected_prefix)
            inline_doc = json.loads(rf_in.read_text())["data"]
            assert "source_plan_file" not in inline_doc
            cmd_disk = next(
                a["command"]
                for a in inline_doc["next_actions"]
                if a["action"] == action
            )
            assert cmd_disk == f"{expected_prefix} {tail}"
            if action == "rollout_plan":
                ro_bad = tmp_path / f"rollout-bad-{idx}-{mode_idx}.json"
                c_b, p_b = _cli(
                    s_in, f"models rollout plan -f {rf_in} --save-to {ro_bad}"
                )
                assert c_b != 0
                assert p_b["errors"][0]["details"]["reason"] == (
                    "receipt_plan_reference_missing"
                )
                ro_ok = tmp_path / f"rollout-ok-{idx}-{mode_idx}.json"
                c_ok, _ = _cli(
                    s_in,
                    f"models rollout plan --plan-file {pf} --apply-result-file {rf_in} --save-to {ro_ok}",
                )
                assert c_ok == 0


def test_change_plan_allowed_fields_and_engine_category() -> None:
    s = _svc()
    assert "distributed_across_workers" not in dc.ALLOWED_CHANGE_FIELDS
    for field in (
        "distributed_inference_across_workers",
        "env",
        "image_name",
        "extended_kv_cache",
        "lora_list",
    ):
        assert field in dc.ALLOWED_CHANGE_FIELDS

    bad_err = _fail(_C, _chg, s, {"distributed_across_workers": True})
    assert bad_err.details["reason"] == "change_field_not_allowed"

    engine_cases: list[dict[str, Any]] = [
        {"distributed_inference_across_workers": True},
        {"env": {"NEW_KEY": "val"}},
        {"extended_kv_cache": {"enabled": True, "ram_size": 1024}},
        {
            "lora_list": [
                {
                    "lora_name": "adapter-1",
                    "source": "local_path",
                    "local_path": "/loras/a1",
                }
            ]
        },
        {"image_name": "custom/vllm:v1", "backend_version": None},
    ]
    for changes in engine_cases:
        plan = _chg(s, changes)
        assert plan["change_effect"]["category"] == "engine_activation", changes
        assert plan["change_effect"]["instance_replacement_required"] is True, changes

    dist_plan = _chg(s, {"distributed_inference_across_workers": True})
    res, _ = _app(s, dist_plan, confirmed=True)
    assert res["phase"] == "written"
    assert s.models[10]["distributed_inference_across_workers"] is True


def test_deploy_plan_incremental_flags_and_noop(tmp_path: Path) -> None:
    s = _svc()
    s.models[10]["backend_parameters"] = ["--tp=1", "--max-model-len", "4096"]
    s.models[10]["env"] = {"KEEP": "1", "DROP": "old", "APP_MODE": "prod"}
    pf = tmp_path / "inc-plan.json"
    c, p = _cli(
        s,
        f"deploy plan --model-id 10 --save-to {pf}",
        "--set-backend-parameter=--max-model-len=8192",
        "--remove-backend-parameter=--tp=1",
        "--set-env",
        "ADDED=yes",
        "--unset-env",
        "DROP",
    )
    assert c == 0
    pl = p["data"]
    assert pl["plan_kind"] == "model_change"
    assert pl["status"] == "ready"
    assert pl["changes"]["backend_parameters"] == ["--max-model-len=8192"]
    assert pl["changes"]["env"] == {
        "KEEP": "1",
        "APP_MODE": "prod",
        "ADDED": "yes",
    }

    rf = tmp_path / "inc-apply.json"
    c_app, p_app = _cli(s, f"deploy apply -f {pf} --confirm --result-file {rf}")
    assert c_app == 0 and p_app["data"]["phase"] == "written"
    assert s.models[10]["backend_parameters"] == ["--max-model-len=8192"]
    assert s.models[10]["env"] == {
        "KEEP": "1",
        "APP_MODE": "prod",
        "ADDED": "yes",
    }

    # Incremental flags alone with --baseline-snapshot
    s_b = _svc()
    sp = _snap(tmp_path, s_b)
    pf_b = tmp_path / "inc-base-plan.json"
    c_b, p_b = _cli(
        s_b,
        f"deploy plan --baseline-snapshot {sp} --save-to {pf_b}",
        "--set-backend-parameter=--enforce-eager",
    )
    assert c_b == 0
    assert p_b["data"]["baseline"]["snapshot_file"] == str(sp.resolve())
    assert p_b["data"]["changes"]["backend_parameters"] == [
        "--max-model-len=131072",
        "--kv-cache-dtype=fp8",
        "--enforce-eager",
    ]

    # Mixing incremental flags with non-conflicting --change-json
    pf_mix = tmp_path / "inc-mix-plan.json"
    c_mix, p_mix = _cli(
        s,
        f"deploy plan --model-id 10 --save-to {pf_mix}",
        "--change-json",
        '{"replicas": 2}',
        "--set-backend-parameter=--enforce-eager",
    )
    assert c_mix == 0
    assert p_mix["data"]["changes"] == {
        "replicas": 2,
        "backend_parameters": ["--max-model-len=8192", "--enforce-eager"],
    }

    # Partial no-op omits unchanged collection key from changes
    c_pn, p_pn = _cli(
        s,
        "deploy plan --model-id 10",
        "--change-json",
        '{"replicas": 2}',
        "--remove-backend-parameter=--missing",
    )
    assert c_pn == 0
    assert p_pn["data"]["changes"] == {"replicas": 2}
    assert any(w["code"] == "backend_parameter_not_found" for w in p_pn["warnings"])

    # Pure no-op plan skips PUT on deploy apply
    pf_noop = tmp_path / "inc-noop.json"
    c_np, p_np = _cli(
        s,
        f"deploy plan --model-id 10 --save-to {pf_noop}",
        "--remove-backend-parameter=--missing",
        "--unset-env",
        "MISSING_KEY",
    )
    assert c_np == 0
    assert p_np["data"]["status"] == "no_changes"
    assert p_np["data"]["changes"] == {}
    assert {w["code"] for w in p_np["warnings"]} == {
        "backend_parameter_not_found",
        "env_key_not_found",
    }
    puts_before = sum(1 for r in s.calls if r.method == "PUT")
    c_na, p_na = _cli(s, f"deploy apply -f {pf_noop} --confirm")
    puts_after = sum(1 for r in s.calls if r.method == "PUT")
    assert c_na == 0 and puts_after == puts_before
    assert p_na["data"]["phase"] == "no_changes"
    assert p_na["data"]["write_performed"] is False

    # Conflict rejections
    bad_cmds = [
        (
            ["--model-id", "10", "--set-backend-parameter=--tp=2", "--replicas", "2"],
            ("reason", "change_options_conflict"),
        ),
        (
            [
                "--model-id",
                "10",
                "--change-json",
                '{"backend_parameters": []}',
                "--set-backend-parameter=--tp=2",
            ],
            ("field", "backend_parameters"),
        ),
        (
            [
                "--model-id",
                "10",
                "--change-json",
                '{"env": {}}',
                "--set-env",
                "A=1",
            ],
            ("field", "env"),
        ),
    ]
    for argv, (kind, expected) in bad_cmds:
        c_bad, _, _, p_bad = _f.invoke_cli(
            ["deploy", "plan", *argv, "--output", "json"], service=s
        )
        assert c_bad == 2
        assert p_bad["errors"][0]["details"][kind] == expected


def test_restore_apply_next_actions_and_wait_failure_receipts(tmp_path: Path) -> None:
    # Provenance-only restore (instance_replacement_required=False) -> restore_verify + quoted smoke route
    s = _svc()
    s.models[10]["name"] = "demo model"
    s.routes[7]["name"] = s.routes[7]["effective_name"] = "demo model"
    sp = _snap(tmp_path, s)
    s.models[10]["meta"]["gpustack_control_deployment_name"] = "drifted"
    rp_non = tmp_path / "restore-non-eng.json"
    c_rp, _ = _cli(s, f"models restore-plan --snapshot-file {sp} --save-to {rp_non}")
    assert c_rp == 0

    rf_non = tmp_path / "restore-non-eng-result.json"
    c_rn, p_rn = _cli(s, f"deploy apply -f {rp_non} --confirm --result-file {rf_non}")
    assert c_rn == 0
    assert p_rn["data"]["verification"]["restore_verification_required"] is True
    acts_rn = {a["action"]: a["command"] for a in p_rn["data"]["next_actions"]}
    assert f"models restore-verify -f {rf_non.resolve()}" in acts_rn["restore_verify"]
    assert acts_rn["smoke"] == "gpustackctl models smoke --route 'demo model'"

    # Inline stdin restore also maps restore_verify properly
    s.models[10]["meta"]["gpustack_control_deployment_name"] = "drifted"
    c_ri, p_ri = _cli(
        s,
        "deploy apply -f - --confirm",
        "--result-file",
        str(tmp_path / "restore-inline-result.json"),
        stdin_text=rp_non.read_text(),
    )
    assert c_ri == 0
    acts_ri = {a["action"]: a["command"] for a in p_ri["data"]["next_actions"]}
    assert (
        "models restore-verify --plan-file PLAN --apply-result-file"
        in acts_ri["restore_verify"]
    )

    # Engine restore (instance_replacement_required=True) -> rollout_plan includes --purpose recovery
    s.models[10]["backend_parameters"] = ["--tp=4"]
    rp_eng = tmp_path / "restore-eng.json"
    c_re, _ = _cli(s, f"models restore-plan --snapshot-file {sp} --save-to {rp_eng}")
    assert c_re == 0
    rf_eng = tmp_path / "restore-eng-result.json"
    c_ea, p_ea = _cli(s, f"deploy apply -f {rp_eng} --confirm --result-file {rf_eng}")
    assert c_ea == 0
    assert p_ea["data"]["verification"]["restore_verification_required"] is True
    acts_ea = {a["action"]: a["command"] for a in p_ea["data"]["next_actions"]}
    assert "restore_verify" not in acts_ea
    assert "models rollout plan --purpose recovery -f" in acts_ea["rollout_plan"]
    assert acts_ea["smoke"] == "gpustackctl models smoke --route 'demo model'"

    s.models[10]["backend_parameters"] = ["--tp=4"]
    c_ei, p_ei = _cli(
        s,
        "deploy apply -f - --confirm",
        "--result-file",
        str(tmp_path / "restore-eng-inline-result.json"),
        stdin_text=rp_eng.read_text(),
    )
    assert c_ei == 0
    acts_ei = {a["action"]: a["command"] for a in p_ei["data"]["next_actions"]}
    assert (
        "models rollout plan --purpose recovery --plan-file PLAN"
        in acts_ei["rollout_plan"]
    )

    # --wait failure after PUT retains write_performed, model_id, source_plan_file & receipt
    s_wt = _svc()
    pf_wt = tmp_path / "change-wait-fail.json"
    assert (
        _cli(
            s_wt,
            f"deploy plan --model-id 10 --save-to {pf_wt}",
            "--change-json",
            '{"replicas": 2}',
        )[0]
        == 0
    )
    s_wt.instances[20]["state"] = "downloading"
    s_wt.models[10]["ready_replicas"] = 0
    s_wt.routes[7]["ready_targets"] = 0
    rf_wt = tmp_path / "change-wait-fail-result.json"
    c_wt, p_wt = _cli(
        s_wt,
        f"deploy apply -f {pf_wt} --confirm --wait --wait-timeout 0.01 --wait-interval 0.005 --result-file {rf_wt}",
    )
    assert c_wt != 0
    det_wt = p_wt["errors"][0]["details"]
    assert det_wt["write_performed"] is True
    assert det_wt["model_id"] == 10
    assert det_wt["source_plan_file"] == str(pf_wt.resolve())
    assert p_wt["data"]["write_performed"] is True
    assert p_wt["data"]["source_plan_file"] == str(pf_wt.resolve())
    assert p_wt["data"]["wait"]["ready"] is False
    saved_rcpt = json.loads(rf_wt.read_text())
    assert saved_rcpt["data"]["source_plan_file"] == str(pf_wt.resolve())
    assert saved_rcpt["errors"][0]["details"]["source_plan_file"] == str(
        pf_wt.resolve()
    )


def test_multi_backend_deploy_plan_rollout_verify_and_restore(tmp_path: Path) -> None:
    from gpustack_ctl.runtime import instance_rollout as ir

    # deploy plan rejects unsafe/whitespace/secret run_command
    s_bad = _svc()
    s_bad.models[10]["backend"] = "custom"
    s_bad.models[10]["backend_version"] = None
    for bad_rc, rsn in (
        ("python3 -m app --port {{port}}; rm -rf /", "unsafe_value"),
        ("python3 -m app --api-key sk-secret123456", "redacted_secret"),
        ("   ", "unsafe_value"),
    ):
        c_b, p_b = _cli(
            s_bad,
            "deploy plan --model-id 10",
            "--change-json",
            json.dumps({"run_command": bad_rc}),
        )
        assert c_b == 2, (bad_rc, p_b)
        assert p_b["errors"][0]["details"]["reason"] == rsn

    # SGLang and ascend_mindie: deploy plan -> apply -> rollout -> runtime verify
    for bk, bv, chg, exp_unv in (
        (
            "sglang",
            "0.4.6",
            {"backend_parameters": ["--mem-fraction-static=0.88"]},
            ["backend_parameters.mem-fraction-static"],
        ),
        (
            "ascend_mindie",
            "2.1.0",
            {"env": {"ATB_LLM_ENABLE_AUTO_TRANSPOSE": "1"}},
            ["env.ATB_LLM_ENABLE_AUTO_TRANSPOSE"],
        ),
    ):
        sb = _svc()
        sb.models[10]["backend"] = bk
        sb.models[10]["backend_parameters"] = []
        sb.models[10]["backend_version"] = bv
        sb.instances[20]["backend_version"] = bv
        sb.logs_by_instance[20] = f"{bk} started\n"
        sb.api_keys[402] = _f.make_api_key(
            id=402, name="inf", scope=["inference"], allowed_model_names=["demo"]
        )
        pf, rf, ro = (
            tmp_path / f"{bk}-pl.json",
            tmp_path / f"{bk}-rc.json",
            tmp_path / f"{bk}-ro.json",
        )
        c_p, p_p = _cli(
            sb,
            f"deploy plan --model-id 10 --save-to {pf}",
            "--change-json",
            json.dumps(chg),
        )
        assert c_p == 0, p_p
        rtv = p_p["data"]["follow_up"]["runtime_verification"]
        assert rtv["status"] == "requires_observation"
        assert rtv["scope"] == "configuration_and_instance_generation"
        assert _cli(sb, f"deploy apply -f {pf} --confirm --result-file {rf}")[0] == 0
        assert _cli(sb, f"models rollout plan -f {rf} --save-to {ro}")[0] == 0

        def _swap_bk(_r: httpx.Request, sv=sb, ver=bv) -> httpx.Response:
            sv.instances.clear()
            sv.instances[21] = _f.make_instance(
                id=21, name="demo-inst-21", state="running", backend_version=ver
            )
            sv.logs_by_instance[21] = "started\n"
            return httpx.Response(204)

        sb.status_overrides[("DELETE", "/v2/model-instances/20")] = _swap_bk
        sb.status_overrides[("POST", "/v1/chat/completions")] = httpx.Response(
            200,
            json={"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]},
        )
        c_ex, p_ex = _cli(
            sb,
            f"models rollout apply -f {ro} --confirm --allow-downtime --wait-timeout 5 --wait-interval 0.01 --api-key-stdin",
            stdin_text="inf-secret\n",
        )
        assert c_ex == 0, p_ex
        vr = ir.verify_rollout_runtime(
            sb.client,
            path=str(ro),
            plan=json.loads(pf.read_text()),
            applied_result=json.loads(rf.read_text())["data"],
        )
        assert vr["status"] == "generation_verified"
        assert vr["unverified_runtime_fields"] == exp_unv

    # Custom backend: snapshot empty run_command -> deploy safe run_command -> rollout -> restore-plan -> restore-verify
    sc = _svc()
    sc.models[10]["backend"] = "custom"
    sc.models[10]["backend_version"] = None
    sc.logs_by_instance[20] = "custom started\n"
    sc.api_keys[402] = _f.make_api_key(
        id=402, name="inf", scope=["inference"], allowed_model_names=["demo"]
    )
    sc.status_overrides[("POST", "/v1/chat/completions")] = httpx.Response(
        200, json={"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}
    )
    sp = _snap(tmp_path, sc)
    cmd = "python3 -m custom.server --model /models/demo --port {{port}}"
    pf_c, rf_c, ro_c = (
        tmp_path / "cu-p.json",
        tmp_path / "cu-r.json",
        tmp_path / "cu-ro.json",
    )
    c_cp, p_cp = _cli(
        sc,
        f"deploy plan --model-id 10 --save-to {pf_c}",
        "--change-json",
        json.dumps({"run_command": cmd}),
    )
    assert (
        c_cp == 0
        and p_cp["data"]["follow_up"]["runtime_verification"]["scope"]
        == "configuration_and_instance_generation"
    )
    assert _cli(sc, f"deploy apply -f {pf_c} --confirm --result-file {rf_c}")[0] == 0
    assert _cli(sc, f"models rollout plan -f {rf_c} --save-to {ro_c}")[0] == 0

    def _swap_to_21(_r: httpx.Request) -> httpx.Response:
        sc.instances.clear()
        sc.instances[21] = _f.make_instance(id=21, name="demo-inst-21", state="running")
        sc.logs_by_instance[21] = "custom started\n"
        return httpx.Response(204)

    sc.status_overrides[("DELETE", "/v2/model-instances/20")] = _swap_to_21
    assert (
        _cli(
            sc,
            f"models rollout apply -f {ro_c} --confirm --allow-downtime --wait-timeout 5 --wait-interval 0.01 --api-key-stdin",
            stdin_text="inf-secret\n",
        )[0]
        == 0
    )

    rp, rr, rro = (
        tmp_path / "cu-rp.json",
        tmp_path / "cu-rr.json",
        tmp_path / "cu-rro.json",
    )
    c_rp, p_rp = _cli(sc, f"models restore-plan --snapshot-file {sp} --save-to {rp}")
    assert c_rp == 0, p_rp
    assert json.loads(rp.read_text())["changes"] == {"run_command": ""}
    assert _cli(sc, f"deploy apply -f {rp} --confirm --result-file {rr}")[0] == 0
    assert (
        _cli(sc, f"models rollout plan --purpose recovery -f {rr} --save-to {rro}")[0]
        == 0
    )

    def _swap_to_22(_r: httpx.Request) -> httpx.Response:
        sc.instances.clear()
        sc.instances[22] = _f.make_instance(id=22, name="demo-inst-22", state="running")
        sc.logs_by_instance[22] = "restored\n"
        return httpx.Response(204)

    sc.status_overrides[("DELETE", "/v2/model-instances/21")] = _swap_to_22
    assert (
        _cli(
            sc,
            f"models rollout apply -f {rro} --confirm --allow-downtime --wait-timeout 5 --wait-interval 0.01",
        )[0]
        == 0
    )
    c_rv, p_rv = _cli(
        sc,
        f"models restore-verify --plan-file {rp} --apply-result-file {rr} --rollout-file {rro} --api-key-stdin",
        stdin_text="inf-secret\n",
    )
    assert c_rv == 0, p_rv
    assert p_rv["data"]["runtime_configuration"]["status"] == "generation_verified"


def test_cold_start_replica_activation_and_stopped_restore_verify(
    tmp_path: Path,
) -> None:
    eff_scale = dc.assess_change_effect({"replicas": 0}, {"replicas": 1})
    assert eff_scale["category"] == "replica_reconciliation"
    assert eff_scale["instance_replacement_required"] is False

    eff_eng = dc.assess_change_effect(
        {"replicas": 0, "backend_parameters": ["--max-model-len=4096"]},
        {"replicas": 1, "backend_parameters": ["--max-model-len=8192"]},
    )
    assert eff_eng["category"] == "engine_activation"
    assert eff_eng["instance_replacement_required"] is False

    for repl_req_case in (
        (
            {"replicas": 0, "backend_parameters": []},
            {"replicas": 0, "backend_parameters": ["--tp=2"]},
        ),
        (
            {"replicas": 1, "backend_parameters": []},
            {"replicas": 2, "backend_parameters": []},
        ),
        (
            {"replicas": 1, "backend_parameters": []},
            {"replicas": 0, "backend_parameters": []},
        ),
        (
            {"replicas": 0, "roles": [{"name": "worker", "replicas": 0}]},
            {"replicas": 1, "roles": [{"name": "worker", "replicas": 0}]},
        ),
    ):
        assert (
            dc.assess_change_effect(*repl_req_case)["instance_replacement_required"]
            is True
        )

    # End-to-end stopped production model restore (replicas 0 -> 1 + backend_parameters): restore-verify works directly without rollout
    s = _svc()
    s.models[10]["backend_parameters"] = ["--max-model-len=8192"]
    s.logs_by_instance[20] = (
        "INFO 2026-09-20 00:00:00 [api_server.py:1] non-default args: {'max_model_len': 8192}\n"
        "INFO 2026-09-20 00:00:01 [llm_engine.py:2] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=8192, enforce_eager=False, speculative_config=None\n"
    )
    s.api_keys[402] = _f.make_api_key(
        id=402, name="inf", scope=["inference"], allowed_model_names=["demo"]
    )
    sp = _snap(tmp_path, s)

    # Simulate stopped model with different candidate backend parameters before restoration
    s.models[10]["replicas"] = 0
    s.models[10]["ready_replicas"] = 0
    s.models[10]["backend_parameters"] = ["--max-model-len=4096"]
    s.instances.clear()

    rp = tmp_path / "cold-restore-plan.json"
    c_rp, p_rp = _cli(s, f"models restore-plan --snapshot-file {sp} --save-to {rp}")
    assert c_rp == 0, p_rp
    assert (
        p_rp["data"]["plan"]["change_effect"]["instance_replacement_required"] is False
    )

    def _put_activate(req: httpx.Request) -> httpx.Response:
        pl = json.loads(req.content)
        s.models[10].update(pl)
        s.models[10]["ready_replicas"] = s.models[10]["replicas"]
        s.instances[21] = _f.make_instance(id=21, name="demo-inst-21", state="running")
        s.logs_by_instance[21] = (
            "INFO 2026-09-20 00:00:00 [api_server.py:1] non-default args: {'max_model_len': 8192}\n"
            "INFO 2026-09-20 00:00:01 [llm_engine.py:2] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=8192, enforce_eager=False, speculative_config=None\n"
        )
        return httpx.Response(200, json=s.models[10])

    s.status_overrides[("PUT", "/v2/models/10")] = _put_activate
    s.status_overrides[("POST", "/v1/chat/completions")] = httpx.Response(
        200, json={"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}
    )

    rcpt_path = tmp_path / "cold-restore-receipt.json"
    c_app, p_app = _cli(
        s,
        f"deploy apply -f {rp} --confirm --wait --wait-timeout 5 --wait-interval 0.01 --result-file {rcpt_path}",
    )
    assert c_app == 0, p_app
    assert p_app["data"]["change_effect"]["instance_replacement_required"] is False
    acts = [a["action"] for a in p_app["data"]["next_actions"]]
    assert acts[0] == "restore_verify"
    assert "rollout_plan" not in acts

    c_rv, p_rv = _cli(
        s,
        f"models restore-verify -f {rcpt_path} --api-key-stdin",
        stdin_text="inf-secret\n",
    )
    assert c_rv == 0, p_rv
    assert p_rv["data"]["restore_success"] is True
    assert p_rv["data"]["instance_replacement"] == "not_required"
    assert p_rv["data"]["runtime_configuration"]["status"] == "matched"


def test_meta_only_engine_activation_and_change_effect_version_compat() -> None:
    # P2-4: non-provenance meta-only changes classify as engine_activation (not unknown)
    eff_meta_eng = dc.assess_change_effect(
        {"meta": {"max_model_len": 4096}, "replicas": 1},
        {"meta": {"max_model_len": 8192}, "replicas": 1},
    )
    assert eff_meta_eng["version"] == 2
    assert eff_meta_eng["category"] == "engine_activation"
    assert eff_meta_eng["changed_fields"] == ["meta"]
    assert eff_meta_eng["instance_replacement_required"] is True

    eff_meta_prov = dc.assess_change_effect(
        {"meta": {}, "replicas": 1},
        {"meta": {"gpustack_control_selection": "recommended"}, "replicas": 1},
    )
    assert eff_meta_prov["version"] == 2
    assert eff_meta_prov["category"] == "provenance_only"
    assert eff_meta_prov["instance_replacement_required"] is False

    # P1-4b: new plans emit change_effect version 2, while 0.1.0 version 1 cold-start plans validate
    s = _svc()
    s.models[10]["replicas"] = 0
    s.models[10]["ready_replicas"] = 0
    plan_v2 = _chg(s, {"replicas": 1})
    assert plan_v2["change_effect"]["version"] == 2
    assert plan_v2["change_effect"]["instance_replacement_required"] is False
    dc.validate_change_plan(plan_v2, expected_url=s.base_url)

    # Construct a 0.1.0-style version == 1 0 -> 1 plan (instance_replacement_required=True) with valid plan_hash
    legacy_ce = dc.assess_change_effect(
        plan_v2["configuration_before"], plan_v2["configuration_after"], version=1
    )
    assert legacy_ce["version"] == 1
    assert legacy_ce["category"] == "replica_reconciliation"
    assert legacy_ce["instance_replacement_required"] is True
    plan_v1 = dc._seal_plan(
        {**plan_v2, "change_effect": legacy_ce, "restart_required": True}
    )
    validated = dc.validate_change_plan(plan_v1, expected_url=s.base_url)
    assert validated["change_effect"]["version"] == 1
    assert validated["change_effect"]["instance_replacement_required"] is True

    # Invalid change_effect version or non-mapping fails with change_effect_mismatch
    for bad_ce in (
        {**legacy_ce, "version": 3},
        {**legacy_ce, "version": True},
        "not-a-mapping",
    ):
        bad_plan = dc._seal_plan({**plan_v2, "change_effect": bad_ce})
        err = _fail(dc._PI, dc.validate_change_plan, bad_plan, expected_url=s.base_url)
        assert err.details["reason"] == "change_effect_mismatch"


def test_r2_projected_plan_rejection_legacy_restore_inc_and_cold_start_pre_existing_ids(
    tmp_path: Path,
) -> None:
    from gpustack_ctl.models import configuration_identity as ci

    # P1-R3: resealed plans containing projected run_command dicts must fail validate_change_plan
    s_rc = _svc()
    s_rc.models[10]["backend"] = "Custom"
    s_rc.models[10]["backend_version"] = None
    s_rc.models[10]["run_command"] = "python3 -m custom_srv --port {{port}}"
    p_rc = _chg(s_rc, {"replicas": 2})
    dc.validate_change_plan(p_rc, expected_url=s_rc.base_url)
    rc_sum = ci.run_command_summary(s_rc.models[10]["run_command"])
    for mut in (
        lambda p: {
            **p,
            "configuration_before": {
                **p["configuration_before"],
                "run_command": rc_sum,
            },
        },
        lambda p: {
            **p,
            "configuration_after": {**p["configuration_after"], "run_command": rc_sum},
        },
        lambda p: {
            **p,
            "configuration_revision": {
                **p["configuration_revision"],
                "configuration": {
                    **p["configuration_revision"]["configuration"],
                    "run_command": rc_sum,
                },
            },
        },
        lambda p: {
            **p,
            "configuration_after_revision": {
                **p["configuration_after_revision"],
                "configuration": {
                    **p["configuration_after_revision"]["configuration"],
                    "run_command": rc_sum,
                },
            },
        },
    ):
        resealed = dc._seal_plan(mut(p_rc))
        err = _fail(
            dc._PI, dc.validate_change_plan, resealed, expected_url=s_rc.base_url
        )
        assert err.details["reason"] == "change_field_not_allowed"
        assert err.details["fields"] == ["run_command"]

    # P1-5: 0.1.0 legacy "--flag value" snapshot succeeds through restore-plan, validate, and apply
    s_leg = _svc()
    s_leg.models[10]["backend_parameters"] = ["--max-model-len 4096"]
    sp_leg = _snap(tmp_path, s_leg)
    s_leg.models[10]["backend_parameters"] = ["--max-model-len=8192"]
    rp_leg, _ = dc.build_restore_plan(
        s_leg.client,
        snapshot_path=str(sp_leg),
        server_url=s_leg.base_url,
        organization_id=None,
    )
    dc.validate_change_plan(rp_leg, expected_url=s_leg.base_url)
    rcpt_leg, _ = dc.apply_model_change_plan(
        s_leg.client, plan=rp_leg, confirmed=True, expected_url=s_leg.base_url
    )
    assert rcpt_leg["request_outcome"] == "succeeded"
    assert s_leg.models[10]["backend_parameters"] == ["--max-model-len 4096"]

    # P1-5: incremental change preserves unmodified legacy "--flag value" end-to-end
    plan_inc, warns_inc = dc.build_model_change_plan(
        s_leg.client,
        selector=dc._mo.ModelSelector(model_id=10),
        changes={},
        server_url=s_leg.base_url,
        organization_id=None,
        set_backend_parameters=("--enforce-eager",),
    )
    assert warns_inc == []
    assert plan_inc["changes"]["backend_parameters"] == [
        "--max-model-len 4096",
        "--enforce-eager",
    ]
    dc.validate_change_plan(plan_inc, expected_url=s_leg.base_url)
    rcpt_inc, _ = dc.apply_model_change_plan(
        s_leg.client, plan=plan_inc, confirmed=True, expected_url=s_leg.base_url
    )
    assert rcpt_inc["request_outcome"] == "succeeded"
    assert s_leg.models[10]["backend_parameters"] == [
        "--max-model-len 4096",
        "--enforce-eager",
    ]

    # Newly supplied "--flag value" in a regular change plan is still rejected
    _fail(
        dc._VE,
        dc.build_model_change_plan,
        s_leg.client,
        selector=dc._mo.ModelSelector(model_id=10),
        changes={"backend_parameters": ["--tensor-parallel-size 2"]},
        server_url=s_leg.base_url,
        organization_id=None,
    )

    # P1-6: cold-start 0 -> N apply captures pre_existing_instance_ids right before PUT
    s_cs = _svc()
    s_cs.models[10]["replicas"] = 0
    s_cs.models[10]["ready_replicas"] = 0
    s_cs.instances = {20: _f.make_instance(id=20, name="demo-stale", state="error")}
    plan_cs = _chg(s_cs, {"replicas": 1})

    def _put_cs(req: httpx.Request) -> httpx.Response:
        pl = json.loads(req.content)
        s_cs.models[10].update(pl)
        s_cs.instances[21] = _f.make_instance(id=21, name="demo-new", state="running")
        return httpx.Response(200, json=s_cs.models[10])

    s_cs.status_overrides[("PUT", "/v2/models/10")] = _put_cs
    rcpt_cs, _ = dc.apply_model_change_plan(
        s_cs.client, plan=plan_cs, confirmed=True, expected_url=s_cs.base_url
    )
    assert rcpt_cs["verification"]["pre_existing_instance_ids"] == [20]
