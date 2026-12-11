"""Tests for resource CLI commands and consolidated resources modules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.clients.gpustack_client import build_client
from gpustack_ctl.core.config import load_settings, save_config_profile
from gpustack_ctl.core.context import CLIContext
from gpustack_ctl.core.errors import (
    APIError,
    CLIError,
    PlanExpiredError,
    PlanInvalidError,
    UserActionRequiredError,
    ValidationError,
)
from gpustack_ctl.core.read_deadline import ReadDeadlineExpired
from gpustack_ctl.resources import access_management as AM
from gpustack_ctl.resources import capability_management as CM
from gpustack_ctl.resources import config_check as CC
from gpustack_ctl.resources import fleet_status as FS
from gpustack_ctl.resources import inventory as INV
from gpustack_ctl.resources import route_management as RM
from gpustack_ctl.resources import route_target_management as RTM
from gpustack_ctl.resources import write_workflow as WW
from tests.unit import fakes

_NS = argparse.Namespace
_BAD = pytest.raises
_SVC = fakes.FakeGPUStackService
_CTX = fakes.make_context
_SET = fakes.make_settings


def _err(fn, *a, exc=ValidationError, **kw):
    with _BAD(exc) as e:
        fn(*a, **kw)
    return e.value


def _run(argv: list[str] | str, svc=None, *, org_id=None):
    sv = svc or _SVC()
    st = None if org_id is None else _SET(url=sv.base_url, org_id=org_id)
    arg = argv.split() if isinstance(argv, str) else argv
    return fakes.invoke_cli(arg, service=sv, settings=st)


_READ_ROWS = [
    r.split("|")
    for r in """
access show --route demo|access|1
access show --route demo --api-key-value raw-1|snippets|0
api-keys list|items|1
api-keys get --id 401|resource|1
api-keys get --name ci-key|resource|0
backends list --include-deprecated|items|1
backends catalog --cluster-id 1|items|1
backends get --id 1|resource|0
clusters list --mine --gpu-instance-enabled true|items|1
clusters get --id 1|resource|0
clusters access --id 1|items|1
clusters topology --id 1|cluster|1
workers list --me --cluster-id 1 --label env=prod|items|1
workers get --id 11|resource|0
gpu-devices list --cluster-id 1|items|1
gpu-devices get --id 11-0|resource|0
instances list --model-id 10 --worker-id 11 --cluster-id 1 --state running|items|1
instances get --id 20 --check-configuration|instance|0
instances log-options --id 20|workers|0
model-providers list|items|1
model-providers get --id 1|resource|0
routes list --categories llm --search demo|items|1
routes get --id 7|resource|1
routes policy get --id 7|resource|1
route-targets list --route-id 7 --model-id 10|items|1
route-targets get --id 8|resource|0
""".strip().splitlines()
]

_WRITE_ROWS = [
    r.split("|")
    for r in """
access create --route demo --key-name rk1 --expires-in 3600 --yes|api_key
api-keys create --name k2 --scope inference --allowed-model-name demo --expires-in 3600 --dry-run|dry_run
api-keys create --name k2 --scope inference --allowed-model-name demo --expires-in 3600 --yes|resource
api-keys update --id 401 --description d2 --dry-run|dry_run
api-keys update --id 401 --description d2 --yes|resource
api-keys delete --id 401 --dry-run|dry_run
api-keys delete --id 401 --yes|resource
workers update --id 11 --maintenance enabled --maintenance-message drain --dry-run|dry_run
workers update --id 11 --maintenance enabled --maintenance-message drain --yes|resource
workers update --id 11 --maintenance disabled --yes|resource
route-targets update --id 8 --weight 50 --dry-run|dry_run
route-targets update --id 8 --weight 50 --yes|resource
route-targets set-fallback --id 8 --status-code 5xx --dry-run|dry_run
route-targets set-fallback --id 8 --status-code 5xx --yes|affected_target_ids
route-targets set-fallback --id 8 --clear --yes|affected_target_ids
route-targets delete --id 8 --dry-run|dry_run
route-targets delete --id 8 --yes|resource
routes create --name r2 --description d --categories llm --dry-run|dry_run
routes create --name r2 --description d --categories llm --yes|resource
routes update --id 7 --description d2 --plugins-json {"least-load":{"enabled":true}} --dry-run|dry_run
routes update --id 7 --description d2 --plugins-json {"least-load":{"enabled":true}} --yes|resource
routes policy set --id 7 --policy public --principals-json [] --dry-run|dry_run
routes policy set --id 7 --policy public --principals-json [] --yes|resource
routes delete --id 7 --dry-run|dry_run
routes delete --id 7 --yes|resource
""".strip().splitlines()
]


@pytest.mark.parametrize(("cmd", "data_key", "do_pretty"), _READ_ROWS)
def test_resource_cli_reads_json_and_pretty(cmd, data_key, do_pretty):
    code, _o, _e, p = _run(f"{cmd} -o json")
    assert code == 0 and p is not None and data_key in p["data"]
    if do_pretty == "1":
        pc, pout, perr, _ = _run(f"{cmd} -o pretty")
        assert pc == 0 and (pout or perr)


def test_resource_cli_watches_and_writes():
    items = [
        ("workers", fakes.make_worker()),
        ("gpu-devices", fakes.make_gpu_device()),
        ("instances", fakes.make_instance()),
    ]
    for col, obj in items:
        sv = _SVC()
        sv.stream_events = [f"data: {json.dumps({'type': 'ADDED', 'data': obj})}\n"]
        rc, out, _e, _p = _run(f"{col} list --watch --max-events 1 -o jsonl", sv)
        assert rc == 0 and out.strip()
    sv = _SVC()
    for cmd, key in _WRITE_ROWS:
        rc, _o, _e, pl = _run(f"{cmd} -o json", sv)
        assert rc == 0 and key in pl["data"], (cmd, pl)


def test_config_check_and_whoami_branches(monkeypatch, tmp_path):
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    sv, ca = _SVC(), tmp_path / "ca.pem"
    ca.write_text("dummy", encoding="utf-8")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.local:8080")
    monkeypatch.setenv("NO_PROXY", "bypass.example")
    assert isinstance(CC.use_proxy_env_for_url("https://gpu.example"), bool)

    bad_tls = [
        ("SSL_CERT_FILE", str(tmp_path / "missing.pem")),
        ("SSL_CERT_DIR", str(tmp_path / "missing_dir")),
        ("SSL_CERT_FILE", str(tmp_path)),
    ]
    for ev, val in bad_tls:
        monkeypatch.setenv(ev, val)
        _err(CC.tls_context, exc=CLIError)
        monkeypatch.delenv(ev, raising=False)
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    assert CC.tls_context() is not None
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    st = _SET(url=sv.base_url, api_key=sv.api_key, org_id="1")
    save_config_profile(profile="other", settings=st)
    save_config_profile(profile="default", settings=st)
    c1 = "config check --probes --check-tenant --organization-id 1 -o json"
    assert _run(c1, sv)[0] == 0
    assert _run("config check --probes --check-tenant -o pretty", sv)[0] == 0

    sp = _SVC()
    ov = sp.status_overrides
    ov[("GET", "/healthz")] = httpx.Response(200, json={"status": "ok"})
    ov[("GET", "/readyz")] = 503
    ov[("GET", "/version")] = httpx.Response(200, json={"version": "v2.3.1"})
    assert _run("config check --probes -o pretty", sp)[0] == 0
    ov[("GET", "/healthz")] = 500
    assert _run("config check --probes -o json", sp)[0] == 0

    cfg_f = xdg / "gpustackctl" / "config.toml"
    cfg_f.chmod(0o644)
    assert _run("config check -o json", sv)[0] != 0
    cfg_f.chmod(0o600)

    env = {"XDG_CONFIG_HOME": str(xdg), "GPUSTACK_URL": sv.base_url}
    env |= {"GPUSTACK_API_KEY": sv.api_key, "HTTPS_PROXY": "http://proxy.local:8080"}
    env["GPUSTACK_CTL_CA_BUNDLE"] = str(ca)

    def _cc(n, c, **kw):
        return _err(CC.run_config_check, n, c, **kw, exc=CLIError)

    ns = _NS(profile=None, organization_id="1", check_tenant=True, read_timeout=5.0)
    ns.check_probes = True
    ctx = _CTX(settings=load_settings(env=env), client=sv.client)
    res_e = CC.run_config_check(ns, ctx, env={**env, "GPUSTACK_PROFILE": "other"})
    w_codes = [w["code"] for w in res_e["warnings"]]
    assert res_e["data"]["healthy"] and "environment_overrides_active" in w_codes
    _cc(ns, ctx, env={**env, "GPUSTACKCTL_STATE_DIR": str(ca)})

    ns0 = _NS(profile=None, organization_id=None, check_tenant=False, read_timeout=5.0)
    cfg_f.write_text("bad = [", encoding="utf-8")
    _cc(ns0, _CTX(client=sv.client))
    cfg_f.unlink()
    cfg_f.symlink_to(tmp_path / "missing_target")
    _cc(ns0, _CTX(client=sv.client))
    cfg_f.unlink()

    sd = _SVC()
    sd.status_overrides[("GET", "/v2/users/me")] = httpx.Response(200, json=[])
    sd.status_overrides[("GET", "/v2/users/me/organizations")] = httpx.Response(
        200, json={}
    )
    sd.status_overrides[("GET", "/openapi.json")] = 404
    chk_o = _NS(
        profile=None, organization_id="999", check_tenant=True, read_timeout=5.0
    )
    _cc(
        chk_o,
        _CTX(settings=_SET(url="http://127.0.0.1:80", org_id="999"), client=sd.client),
    )
    for ov_k in ({("GET", "/v2/clusters"): 401}, {("GET", "/v2/users/me"): 403}):
        sd.status_overrides.update(ov_k)
        _cc(ns, _CTX(client=sd.client))

    c_h = _CTX(settings=_SET(url="http://gpu.example", api_key="k"), client=sv.client)
    env_h = {"XDG_CONFIG_HOME": str(xdg), "GPUSTACK_URL": "http://gpu.example"}
    env_h["GPUSTACK_API_KEY"] = "k"
    assert CC.run_config_check(ns0, c_h, env=env_h)["ok"]
    c_no = CLIContext(
        _SET(url="", api_key=""), "json", False, False, "t", "0.1.0", build_client
    )
    _cc(ns0, c_no)

    s_p = _SVC()
    save_config_profile(
        profile="default", settings=_SET(url=s_p.base_url, api_key=s_p.api_key)
    )
    s_p.users_me["is_admin"] = False
    s_p.api_keys[401]["owner_principal_id"] = "2"
    o1 = {"id": 1, "name": "default", "is_personal": True, "role": "owner"}
    s_p.organizations = [{"organization": o1}]
    assert (
        _run(
            "config check --check-tenant --organization-id 99 -o json", s_p, org_id="99"
        )[0]
        == 0
    )

    s_t = _SVC()
    k5 = fakes.make_api_key(id=5, owner_principal_id=None)
    s_t.api_keys = {
        i: fakes.make_api_key(id=i, name=f"k{i}", owner_principal_id=None)
        for i in range(1, 205)
    }
    r_tr = httpx.Response(200, json={"items": [k5], "pagination": {"totalPage": 99}})
    s_t.status_overrides[("GET", "/v2/api-keys")] = r_tr
    assert (
        _run(
            "config check --check-tenant --organization-id 1 -o json", s_t, org_id="1"
        )[0]
        == 0
    )

    s_p.status_overrides[("GET", "/openapi.json")] = httpx.Response(
        200, content=b"{bad"
    )
    assert _run("config check -o json", s_p)[0] != 0
    wh = CC.run_config_whoami(_NS(profile=None, read_timeout=5.0), ctx)
    assert wh["data"]["principal"]["username"] == "admin"
    sd.status_overrides[("GET", "/v2/users/me")] = 401
    _err(
        CC.run_config_whoami,
        _NS(profile=None, read_timeout=5.0),
        _CTX(client=sd.client),
        exc=CLIError,
    )


def test_capability_and_fleet_status_branches(tmp_path):
    lf = tmp_path / "model.bin"
    lf.write_text("x", encoding="utf-8")
    sv = _SVC()
    sv.openapi_spec = fakes.make_openapi_spec(extended_docs=False)
    rb = {"$ref": "#/components/requestBodies/K"}
    sv.openapi_spec["paths"]["/v2/api-keys"] = {"post": {"requestBody": rb}}
    k_sch = {"type": "object", "properties": {"scope": {}, "allowed_model_names": {}}}
    c_rb = {"K": {"content": {"application/json": {"schema": k_sch}}}}
    sv.openapi_spec["components"]["requestBodies"] = c_rb
    sv.status_overrides[("GET", "/v2/model-routes")] = 403
    res, warns = CM.discover_capabilities_with_warnings(
        sv.client, model=str(lf), source="local_path", cluster_id=1
    )
    srv = res["environment"]["capabilities"]["server"]
    assert res["model"]["path_visibility"]["reason"] == "management_host_path_observed"
    assert (
        isinstance(warns, list)
        and not srv["extended_api_docs"]["extended_api_docs_enabled"]
    )

    s2 = _SVC()
    s2.status_overrides[("GET", "/openapi.json")] = httpx.ConnectError("down")
    s2.status_overrides[("GET", "/v2/api-keys")] = 404
    s2.openapi_spec = {}
    r2, _ = CM.discover_capabilities_with_warnings(
        s2.client, model="Q/q", source="huggingface", cluster_name="prod"
    )
    assert (
        r2["environment"]["capabilities"]["server"]["scoped_key"]["status"] == "unknown"
    )
    for kw in (
        {"source": "bad_src"},
        {"source": "huggingface"},
        {"cluster_id": 1, "cluster_name": "prod"},
    ):
        _err(CM.discover_capabilities, sv.client, **kw)
    uf = CM.discover_model_update_fields(sv.client, field="no_such")
    assert (
        uf["environment"]["capabilities"]["server"]["model_update_fields"]["status"]
        == "unknown"
    )

    sv.clusters[2] = fakes.make_cluster(
        id=2, name="c2", state="not_ready", state_message="down"
    )
    sv.workers[12] = fakes.make_worker(
        id=12, cluster_id=2, state="ready", unreachable=True
    )
    m_bad = {"enabled": True, "message": "tok=secret"}
    sv.workers[13] = fakes.make_worker(
        id=13, cluster_id=1, state="error", maintenance=m_bad
    )
    sv.models[11] = fakes.make_model(id=11, cluster_id=2, replicas=0, state="stopped")
    sv.models[12] = fakes.make_model(
        id=12, cluster_id=1, replicas=2, ready_replicas=1, state="error"
    )
    sv.routes[8] = fakes.make_route(
        id=8, name="r-bad", targets=1, ready_targets=0, lb_mode="invalid"
    )
    sv.routes[9] = fakes.make_route(
        id=9, name="r-stop", targets=0, ready_targets=0, lb_mode=None
    )
    st, _ = FS.collect_fleet_status(sv.client)
    assert st["healthy"] is False and st["workers"]["unreachable"] == 1
    assert (
        FS.collect_fleet_status(sv.client, cluster_id=1)[0]["filters"]["cluster_id"]
        == 1
    )
    for cid in (0, 999):
        _err(FS.collect_fleet_status, sv.client, cluster_id=cid)
    for sec in ("workers", "gpu-devices", "models", "model-routes", "clusters"):
        s_one = _SVC()
        s_one.status_overrides[("GET", f"/v2/{sec}")] = 404
        assert FS.collect_fleet_status(s_one.client)[0]["degraded_sections"]
        sv.status_overrides[("GET", f"/v2/{sec}")] = 403
    _err(FS.collect_fleet_status, sv.client, exc=APIError)

    sb = _SVC()
    b1_d = json.loads(
        '{"id":1,"owner_principal_id":null,"is_built_in":false,"version_configs":{"0.10.0":{"run_command":"vllm"},"0.11.0-rc1":{"built_in_frameworks":["b","a"],"entrypoint":"e"}},"default_env":{"A":"1","B":"2"},"default_run_command":"rc","default_entrypoint":"ep"}'
    )
    b2_d = json.loads(
        '{"id":2,"owner_principal_id":5,"is_built_in":true,"default_version":"0.12.0","version_configs":{"0.12.0":{"image_name":"img"}}}'
    )
    sb.backends = {1: fakes.make_backend(**b1_d), 2: fakes.make_backend(**b2_d)}
    sb.http.headers["X-Organization-Id"] = "5"
    sp_d = json.loads(
        '{"backend":"vllm","backend_version":"0.12.0","env":{"A":"ovr"},"run_command":"custom","roles":[{"name":"worker","backend":"Custom"}]}'
    )
    dep = FS.observe_backend_dependency(sb.client, sp_d)
    assert dep["status"] == "bound"
    assert FS.recheck_backend_dependency(sb.client, sp_d, dep) == dep
    sb.backends[2]["version_configs"]["0.12.0"]["image_name"] = "changed-img"
    _err(FS.recheck_backend_dependency, sb.client, sp_d, dep, exc=PlanExpiredError)
    _err(FS.validate_backend_dependency, {}, exc=PlanInvalidError)
    assert (
        FS.resolve_target_version(
            version_configs={"0.11.0-alpha1": {}, "0.11.0": {}}, is_built_in=False
        )
        == "0.11.0"
    )


def test_access_and_inventory_edge_paths():
    _err(AM.validate_key_expiry, -1)
    kerr = AM.key_creation_error(
        {"id": 9, "value": "secret-val", "name": "k"}, reason="r", message="m"
    )
    assert "secret-val" not in json.dumps(kerr.data)
    pl_k = {"scope": ["inference"], "allowed_model_names": ["m"]}
    for r, o in [
        ({"id": None}, {}),
        ({"id": 1, "scope": ["wrong"], "allowed_model_names": ["m"], "value": "v"}, {}),
        (
            {"id": 1, **pl_k, "owner_principal_id": 2, "value": "v"},
            {"expected_owner_principal_id": 1},
        ),
    ]:
        _err(AM.validate_created_key, r, pl_k, **o)

    sv = _SVC()
    sv.status_overrides[("POST", "/v2/api-keys")] = httpx.Response(
        409, json={"message": "dup"}
    )
    k_dup = {"name": "dup", "scope": ["inference"], "allowed_model_names": ["demo"]}
    cf = _err(AM.create_api_key_once, sv.adapter, k_dup, exc=APIError)
    assert cf.details["reason"] == "key_name_conflict"

    k_emp = {
        "id": 88,
        "scope": ["inference"],
        "allowed_model_names": ["demo"],
        "value": "",
    }
    sv.status_overrides[("POST", "/v2/api-keys")] = httpx.Response(200, json=k_emp)
    _err(
        AM.create_route_access,
        sv.client,
        management_base_url=sv.base_url,
        route_name="demo",
        exc=CLIError,
    )

    s2 = _SVC()
    s2.models[10]["owner_principal_id"] = 1
    r_d = json.loads(
        '{"id":7,"name":"r-dec","effective_name":null,"owner_principal_id":1,"categories":["decision"],"models":[10]}'
    )
    s2.routes[7] = fakes.make_route(**r_d)
    t_d = {
        "id": 9,
        "route_id": 7,
        "model_id": 10,
        "provider_id": 1,
        "overridden_model_name": "ov",
    }
    s2.route_targets[9] = fakes.make_route_target(**t_d)
    acc = AM.create_route_access(
        s2.client, management_base_url=s2.base_url, route_name="r-dec"
    )
    assert acc[0]["snippets"]["endpoint_example"]["protocol"] == "decision"

    s2.http.headers["X-Organization-Id"] = "99"
    for kid in (401, 9999):
        _err(AM.require_api_key_write_scope, s2.adapter, kid)
    assert INV.delete_key(_SVC().client, 401, dry_run=True)["dry_run"]
    s_ok = _SVC()
    s_ok.http.headers["X-Organization-Id"] = "1"
    s_ok.api_keys[401]["owner_principal_id"] = 1
    assert INV.delete_key(s_ok.client, 401, dry_run=True)["dry_run"]
    assert INV.delete_key(s_ok.client, 401, yes=True)["phase"] == "complete"

    _err(INV.validate_key_update_payload, {"scope": ["invalid"]})
    _err(INV.validate_worker_update_inputs)
    assert INV.find_catalog_model_set(s2.adapter, 1)["id"] == 1
    assert INV.list_catalog_specs(s2.adapter, model_set_id=1)
    assert INV.find_catalog_model_set(s2.adapter, 999) is None
    uk_pl = {"allowed_model_names": None, "description": None}
    assert (
        INV.update_key(_SVC().client, 401, uk_pl, yes=True)["allowed_model_names"]
        is None
    )

    sp_c = json.loads(
        '{"source":"huggingface","huggingface_repo_id":"Q/q","backend":"vllm","env":{"A":"1"},"replicas":1,"gpu_filters":null,"roles":null}'
    )
    cs = INV.normalize_catalog_spec(sp_c)
    assert INV.project_catalog_model_create_fields(cs)["env"] == {"A": "1"}
    gf = INV.normalize_catalog_spec({**sp_c, "gpu_filters": {"vendor": "NVIDIA"}})
    assert gf["gpu_filters"] == {"vendor": "NVIDIA"}
    cl_q = dict(
        mine=False, gpu_instance_enabled=False, name="prod", search="p", sort_by="name"
    )
    assert INV.list_clusters(s2.client, **cl_q)["count"] == 1
    assert INV.list_workers(s2.client, search="w")["count"] == 1
    _err(INV.list_workers, s2.client, labels=["no-equals"])

    sw = _SVC()
    sw.status_overrides[("GET", "/v2/workers/11")] = [
        fakes.make_worker(id=11, maintenance={"enabled": True}),
        fakes.make_worker(id=11, maintenance={"enabled": False}),
    ]
    _err(INV.update_worker, sw.client, 11, maintenance="disabled", yes=True)
    si = _SVC()
    si.models[10]["backend_parameters"] = ["--other=1"]
    assert INV.list_instances(si.client, model="demo", search="demo")["count"] == 1
    gi = INV.get_instance(si.client, 20, check_configuration=True)
    assert gi["instance"]["id"] == 20
    si.status_overrides[("GET", "/v2/clusters/999/topology")] = 404
    si.status_overrides[("GET", "/v2/clusters/999/access")] = 404
    _err(INV.get_cluster_topology, si.client, 999, exc=APIError)
    _err(INV.get_cluster_access, si.client, 999, exc=APIError)


def test_routes_and_targets_validation_and_conflicts():
    _err(RM.validate_categories_filter, ["bogus"])
    _err(
        RM.ensure_chat_completions_route_category,
        {"categories": ["embedding"]},
        {"name": "emb"},
        operation="smoke",
    )
    p_raw = '{"lb":{"enabled":true,"health":{"fail_open":true,"unhealthy_threshold":2},"reject":{"status":503,"message":"busy"}},"least-load":{"enabled":true,"weight":1.0},"session-affinity":{"enabled":true,"sessionKeys":[{"header":"X-Session"}],"enableOnPathSuffix":["/v1/chat/completions"],"weight":0.5},"decision-service":{"enabled":true,"modelId":1,"decisionModel":"m1","modelSelection":{"instructions":"pick","criteria":{"fast":"low latency"}}}}'
    p_ok = RM.validate_route_plugins(json.loads(p_raw))
    assert set(p_ok) == {"lb", "least-load", "session-affinity", "decision-service"}
    bads = (
        {"fallback": {}},
        {"bogus": {}},
        {"lb": None},
        {"lb": {"health": []}},
        {"session-affinity": {"sessionKeys": [{"bad": 1}]}},
    )
    for bad in bads:
        _err(RM.validate_route_plugins, bad, allow_null=False)

    sv = _SVC()
    sv.routes[7] = fakes.make_route(
        id=7, name="demo", effective_name="org2/demo", owner_principal_id=2
    )
    sv.organizations.append({"id": 2, "name": "org2", "is_personal": False})
    sv.status_overrides[("GET", "/v2/my-models/7")] = 404
    ri, _ = RM.resolve_route_identity(
        sv.client, "org2/demo", require_effective_name=True
    )
    assert ri["effective_name"] == "org2/demo"
    _err(
        RM.resolve_route_identity, sv.client, "wrong/demo", require_effective_name=True
    )

    so = _SVC()
    so.routes[7] = fakes.make_route(
        id=7, name="demo", effective_name=None, owner_principal_id=3
    )
    so.organizations = [{"organization": {"id": 3, "name": "p3", "is_personal": True}}]
    so.status_overrides[("GET", "/v2/my-models/7")] = 404

    def r_so(n="demo"):
        return RM.resolve_route_identity(so.client, n, require_effective_name=True)

    assert r_so()[0]["effective_name"] == "demo"
    so.routes[7]["owner_principal_id"] = 4
    so.status_overrides[("GET", "/v2/organizations/4")] = httpx.Response(
        200, json={"id": 4, "name": "plat", "is_platform": True}
    )
    assert r_so()[0]["effective_name"] == "demo"
    so.routes[7]["owner_principal_id"] = 99
    so.status_overrides[("GET", "/v2/organizations/99")] = 404
    assert r_so()[1][0]["code"] == "effective_route_name_unverified"

    _err(
        RM.create_route,
        sv.client,
        name="r-lb",
        plugins={"lb": {"enabled": True}},
        yes=True,
    )
    sv.models[10]["owner_principal_id"] = 2
    pl_sa = {
        "lb": {"enabled": True},
        "session-affinity": {"enabled": True, "sessionKeys": [{"header": "X-S"}]},
    }
    tg = [{"id": 8, "model_id": 10, "weight": 0}]
    assert RM.update_route(
        sv.client, route_id=7, targets=tg, plugins=pl_sa, yes=False, dry_run=True
    )["dry_run"]
    upd = RM.update_route(
        sv.client, route_id=7, name="demo2", targets=tg, plugins=pl_sa, yes=True
    )
    assert upd["phase"] == "written" and upd["observation"]["status"] == "verified"
    assert upd["resource"]["name"] == "demo2"

    sd = _SVC()
    sd.http.headers["X-Organization-Id"] = "1"
    sd.routes[7]["owner_principal_id"] = 1
    assert RM.delete_route(sd.client, route_id=7, yes=True)["phase"] == "complete"

    st = _SVC()
    _err(RTM.validate_target, {"model_id": 10, "overridden_model_name": "no-colon"})
    _err(RTM.update_target, st.client, 8, {"fallback_status_codes": ["5xx"]}, yes=True)
    assert (
        RTM.update_target(st.client, 8, {"weight": 100}, yes=True)["phase"]
        == "no_changes"
    )
    _st = st.providers
    st.routes[7]["owner_principal_id"] = 1
    _st[1]["owner_principal_id"] = 1
    _st[1]["models"] = [{"name": "ov"}]
    _st[2] = fakes.make_provider(
        id=2, name="dec", config={"type": "gpustack-lb-typesafe"}
    )
    ds_err = _err(RTM.target_relationship, st.adapter, {"id": 7}, {"provider_id": 2})
    assert ds_err.details["reason"] == "provider_decision_service_unsupported"
    assert ds_err.details["request_outcome"] == "not_sent"
    t_ov = {"provider_id": 1, "overridden_model_name": "ov"}
    dt = RTM.update_target(st.client, 8, t_ov, yes=False, dry_run=True)
    assert dt["dry_run"] is True


def test_write_workflow_helpers_and_redaction():
    assert WW.write_outcome(RuntimeError("drop")) == "unknown"
    e_ns = RuntimeError("not sent")
    e_ns._gpustack_write_submitted = False
    assert WW.write_outcome(e_ns) == "not_sent"
    assert WW.write_outcome(APIError("bad", details={"status_code": 422})) == "failed"

    def _boom(e):
        raise e

    cr_id, cr_o = lambda r: r, lambda _i: {}
    cr_v = lambda *_: True  # noqa: E731
    cr0 = dict(operation="create", context={}, intent={"api_key": "sec"})
    cr0 |= dict(identify=cr_id, write=lambda: None, observe=cr_o, verify=cr_v)
    for exc, r_exp in [
        (ReadDeadlineExpired(1.0), "observation_timeout"),
        (RuntimeError("pf"), "preflight_failed"),
    ]:
        rc = _err(
            WW.run_creation, **cr0, preflight=lambda e=exc: _boom(e), exc=APIError
        )
        assert rc.details["reason"] == r_exp
        assert rc.details["request_outcome"] == "not_sent"

    cr1 = dict(cr0, intent={}, preflight=lambda: {})
    cr1.pop("write")
    cr1.pop("observe")

    def _rj(i):
        return lambda: httpx.Response(200, json={"id": i})

    cr_bad = [
        (lambda: _boom(RuntimeError("w")), cr_o, "write"),
        (_rj(0), cr_o, "observe"),
        (_rj(9), lambda _i: _boom(ReadDeadlineExpired(1.0)), "observe"),
    ]
    for w_fn, o_fn, ph in cr_bad:
        ec = _err(WW.run_creation, **cr1, write=w_fn, observe=o_fn, exc=APIError)
        assert ec.details["phase"] == ph

    rw_kw = json.loads(
        '{"yes":true,"url":"https://gpu.example","operation":"upd","resource":"routes","item_id":7,"changes":{}}'
    )
    rw_ex = dict(
        write=lambda: {"id": 7}, observe=lambda: {"id": 7}, verify=lambda _o: False
    )
    rw = _err(WW.run_write, **rw_kw, **rw_ex, exc=APIError)
    assert rw.code == "write_observation_failed"

    obs_p = {
        "deleted": False,
        "cleanup_pending": True,
        "deleted_at": "2026-09-20T00:00:00Z",
    }
    rd0 = dict(resource="models", item_id=10, write=lambda: None)
    r_del = WW.run_delete(**rd0, allow_pending_cleanup=True, observe=lambda: obs_p)
    assert r_del["phase"] == "cleanup_pending"
    _err(
        WW.run_delete,
        **rd0,
        allow_pending_cleanup=False,
        before_write=lambda: None,
        observe=lambda: {"deleted": False},
        exc=APIError,
    )

    so = _SVC()
    assert WW.observe_deleted(so.adapter, resource="models", item_id=10) == {
        "id": 10,
        "deleted": False,
    }
    so.status_overrides[("GET", "/v2/models/10")] = 500
    _err(WW.observe_deleted, so.adapter, resource="models", item_id=10, exc=APIError)

    sv = _SVC()
    sv.routes[7] = fakes.make_route(id=7, name="demo", effective_name="org2/demo")

    def _rri(ns, c="models", lbl="model"):
        sl = "route" if c == "model_routes" else "model"
        return WW.resolve_resource_id(
            sv.client, ns, collection=c, resource_label=lbl, resource_slug=sl
        )

    ns_r = _NS(id=None, selector_name="org2/demo", resource_selector=None)
    assert _rri(ns_r, "model_routes", "route") == 7
    assert _rri(_NS(id=None, selector_name=None, resource_selector="10")) == 10
    sv.routes[8] = fakes.make_route(id=8, name="demo")
    ns_amb = _NS(id=None, selector_name="demo", resource_selector=None)
    _err(_rri, ns_amb, "model_routes", "model route", exc=UserActionRequiredError)
    for sn, rs, i_id in [
        ("missing", None, None),
        (None, None, 0),
        (" ", None, None),
        (None, " ", None),
    ]:
        _err(_rri, _NS(id=i_id, selector_name=sn, resource_selector=rs))

    d_kw = json.loads(
        '{"operation":"upd","item_id":1,"fields":["env"],"before_raw":{"env":{"api_key":"a"}},"after_raw":{"env":{"api_key":"b"}},"public_before":{},"public_after":{},"redact_urls":true}'
    )
    d_res = WW.build_update_dry_run_preview(**d_kw)
    assert d_res["diff"][0]["after"]["api_key"] == "[REDACTED]"
    assert WW.redact_argv(None) is None and WW.redact_argv(123) == 123
    av_red = WW.redact_argv(
        ["--api-key", "secret", "--token=abc", "ENV_KEY=xyz", "--bare-secret"]
    )
    assert av_red[1] == "[REDACTED]"
    assert (
        WW.redact_instance_record(None) == {} and WW.redact_instance_record([1]) == {}
    )
    assert WW.redact_instance_record(SimpleNamespace()) == {}
    inst_d = json.loads(
        r'{"id":1,"cache_config":{"env":{"API_TOKEN":"x","FOO":"API_KEY=sec"},"args":["--password","p"],"files":{"tls.key":"priv","app.json":"{\"token\":\"x\",\"ok\":1}","env.txt":"SECRET_KEY=top\n"},"reason":"ok"},"distributed_servers":{"legacy_stop":{"token":"t"},"subordinate_workers":[{"arguments":["--api-key=z"],"state_message":"err"}]}}'
    )
    red = WW.redact_instance_record(SimpleNamespace(**inst_d))
    assert red["cache_config"]["files"]["tls.key"] == "[REDACTED]"
    assert "token" not in red["distributed_servers"]["legacy_stop"]
    assert INV._SC_INTS == (
        "num_draft_tokens",
        "ngram_min_match_length",
        "ngram_max_match_length",
    )
    assert "ngram" in INV.CATALOG_SPECULATIVE_ALGORITHMS


def test_wave4_access_unique_dry_run_api_keys_name_and_capabilities_degrade(
    monkeypatch,
) -> None:
    sv = _SVC()
    sv.models[10]["owner_principal_id"] = sv.routes[7]["owner_principal_id"] = 1
    sv.clusters[1]["owner_principal_id"] = 1
    k1 = AM.create_route_access(
        sv.client, management_base_url=sv.base_url, route_name="demo"
    )[0]["api_key"]["name"]
    k2 = AM.create_route_access(
        sv.client, management_base_url=sv.base_url, route_name="demo"
    )[0]["api_key"]["name"]
    assert (
        k1 != k2
        and k1.startswith("gpustack-route-demo-")
        and k2.startswith("gpustack-route-demo-")
    )

    seen_reqs = len(sv.calls)
    before_keys = set(sv.api_keys)
    c_dry, _, _, p_dry = _run("access create --route demo --dry-run -o json", svc=sv)
    assert c_dry == 0 and p_dry["data"]["dry_run"] is True
    assert p_dry["data"]["planned_request"]["path"] == "/v2/api-keys"
    assert set(sv.api_keys) == before_keys
    assert not any(r.method == "POST" for r in sv.calls[seen_reqs:])

    c_ak, _, _, p_ak = _run(
        "api-keys update --name ci-key --description updated --dry-run -o json",
        svc=sv,
    )
    assert c_ak == 0 and p_ak["data"]["dry_run"] is True

    monkeypatch.setattr(CM, "remaining_seconds", lambda: 1.0)
    res_c, warns_c = CM.discover_capabilities_with_warnings(sv.client)
    v23 = res_c["environment"]["capabilities"]["server"]["v2_3_resources"]["resources"]
    assert v23["benchmark_profiles"]["status"] == "unknown"
    assert (
        v23["benchmark_profiles"]["evidence"][0]["code"]
        == "optional_probe_skipped_deadline"
    )
    assert any(w["code"] == "optional_capability_probes_skipped" for w in warns_c)


def test_access_create_save_key_to_atomic_and_redacted(tmp_path: Path) -> None:
    sv = _SVC()
    sv.models[10]["owner_principal_id"] = sv.routes[7]["owner_principal_id"] = 1
    sv.clusters[1]["owner_principal_id"] = 1

    key_dest = tmp_path / "keys" / "inf.key"
    seen_reqs = len(sv.calls)
    c_dry, _, _, p_dry = _run(
        f"access create --route demo --save-key-to {key_dest} --dry-run -o json",
        svc=sv,
    )
    assert c_dry == 0 and p_dry["data"]["save_key_to"] == str(key_dest)
    assert not key_dest.exists() and not any(
        r.method == "POST" for r in sv.calls[seen_reqs:]
    )

    c, out_raw, _, p = _run(
        f"access create --route demo --key-name saved-inf --save-key-to {key_dest} --yes -o json",
        svc=sv,
    )
    assert c == 0
    assert key_dest.exists() and (key_dest.stat().st_mode & 0o777) == 0o600
    secret_val = key_dest.read_text(encoding="utf-8").strip()
    assert secret_val and secret_val not in out_raw
    assert p["data"]["key_file"] == str(key_dest)
    assert p["data"]["api_key"]["value"] is None
    assert p["data"]["api_key"]["saved_to"] == str(key_dest)
    assert p["data"]["access"]["api_key"] is None
    assert p["data"]["snippets"]["openai"]["api_key"] is None

    # Refuses overwriting existing file, '-', control-char path (incl. trailing newline), or file-ancestor path BEFORE any HTTP call
    existing_file = tmp_path / "existing_file"
    existing_file.write_text("not-a-dir", encoding="utf-8")
    before_calls = len(sv.calls)
    for bad_dst, exp_reason in (
        (str(key_dest), "destination_exists"),
        ("-", "invalid_output_path"),
        (str(key_dest.parent / "bad\n.key"), "invalid_output_path"),
        (str(key_dest.parent / "bad\x00.key"), "invalid_output_path"),
        (str(key_dest.parent / "trail.key") + "\n", "invalid_output_path"),
        ("\r" + str(key_dest.parent / "lead.key"), "invalid_output_path"),
        (str(existing_file / "sub" / "k.txt"), "destination_unavailable"),
    ):
        for flag in ("--yes", "--dry-run"):
            c_b, _, _, p_b = _run(
                [
                    "access",
                    "create",
                    "--route",
                    "demo",
                    "--save-key-to",
                    bad_dst,
                    flag,
                    "-o",
                    "json",
                ],
                svc=sv,
            )
            assert c_b == 2, (bad_dst, flag, p_b)
            assert p_b["errors"][0]["details"]["reason"] == exp_reason
    assert len(sv.calls) == before_calls

    # Cleans up reserved destination when POST /v2/api-keys fails
    fail_dest = tmp_path / "keys" / "failed.key"
    sv.status_overrides[("POST", "/v2/api-keys")] = 500
    c_f, _, _, _ = _run(
        f"access create --route demo --save-key-to {fail_dest} --yes -o json",
        svc=sv,
    )
    assert c_f != 0 and not fail_dest.exists()
    sv.status_overrides.clear()


def test_access_create_save_key_to_write_failure_cleans_up_remote_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gpustack_ctl.core import file_input as FI

    sv = _SVC()
    sv.models[10]["owner_principal_id"] = sv.routes[7]["owner_principal_id"] = 1
    sv.clusters[1]["owner_principal_id"] = 1

    def _boom_commit(self) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(FI.PrivateFileReservation, "commit", _boom_commit)

    # 1. Cleanup DELETE succeeds -> remote key removed, cleanup.succeeded is True
    dst_ok = tmp_path / "keys" / "clean.key"
    c1, raw1, _, p1 = _run(
        f"access create --route demo --key-name write-fail-ok --save-key-to {dst_ok} --yes -o json",
        svc=sv,
    )
    assert c1 == 2 and not dst_ok.exists()
    det1 = p1["errors"][0]["details"]
    assert det1["reason"] == "destination_unavailable"
    assert det1["request_outcome"] == "succeeded"
    assert det1["api_key_name"] == "write-fail-ok"
    assert det1["cleanup"]["succeeded"] is True
    assert "cleanup_required" not in det1
    assert any(r.method == "DELETE" for r in sv.calls)
    assert "k-write-fail" not in raw1

    # 2. Cleanup DELETE fails -> cleanup_required=True and key id/name reported
    def _fail_del(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"message": "cleanup unavailable"})

    sv.status_overrides[("DELETE", "/v2/api-keys/402")] = _fail_del
    dst_orphan = tmp_path / "keys" / "orphan.key"
    c2, _, _, p2 = _run(
        f"access create --route demo --key-name write-fail-orphan --save-key-to {dst_orphan} --yes -o json",
        svc=sv,
    )
    assert c2 == 2 and not dst_orphan.exists()
    det2 = p2["errors"][0]["details"]
    assert det2["reason"] == "destination_unavailable"
    assert det2["api_key_id"] == 402
    assert det2["api_key_name"] == "write-fail-orphan"
    assert det2["cleanup"]["succeeded"] is None
    assert det2["cleanup"]["request_outcome"] == "unknown"
    assert det2["cleanup_required"] is True
    sv.status_overrides.clear()


def test_strict_id_and_org_matching_helpers() -> None:
    assert WW.same_id({"id": 7}, 7) is True
    for bad in ("7", " 7 ", 7.0, 0, -7, None):
        assert WW.same_id({"id": bad}, 7) is False
    assert WW.same_id({"id": True}, 1) is False
    assert WW.same_id({"id": 1}, True) is False

    assert WW.org_matches("9", 9) is True
    assert WW.org_matches(9, 9) is True
    for bad_owner in ("9", " 9 ", 9.0, 0, -9, None):
        assert WW.org_matches(9, bad_owner) is False
    assert WW.org_matches(1, True) is False


def test_route_target_relationship_prewrite_checks() -> None:
    # 1. routes update --targets-json rejects unexposed provider model before any PUT
    sv = _SVC()
    sv.routes[7]["owner_principal_id"] = 1
    sv.providers[1]["owner_principal_id"] = 1
    sv.providers[1]["models"] = [{"name": "gpt-4o"}]
    bad_targets = json.dumps(
        [{"provider_id": 1, "overridden_model_name": "not-exposed", "weight": 100}]
    )
    code, _, _, payload = _run(
        [
            "routes",
            "update",
            "--id",
            "7",
            "--targets-json",
            bad_targets,
            "--yes",
            "-o",
            "json",
        ],
        svc=sv,
    )
    assert code == 2
    det = payload["errors"][0]["details"]
    assert det["reason"] == "provider_model_not_exposed"
    assert det["provider_id"] == 1
    assert det["overridden_model_name"] == "not-exposed"
    assert det["request_outcome"] == "not_sent"
    assert not any(r.method == "PUT" for r in sv.calls)

    # 2. Mismatched or string id on referenced model/provider fails with zero PUTs
    for bad_id in (999, "10", 10.0):
        sm = _SVC()
        sm.routes[7]["owner_principal_id"] = 1
        sm.models[10]["owner_principal_id"] = 1
        sm.models[10]["id"] = bad_id
        err = _err(
            RM.update_route,
            sm.client,
            route_id=7,
            targets=[{"model_id": 10, "weight": 100}],
            yes=True,
        )
        assert err.details["reason"] == "target_identity_mismatch"
        assert err.details["model_id"] == 10
        assert err.details["request_outcome"] == "not_sent"
        assert not any(r.method == "PUT" for r in sm.calls)

    for bad_id in (999, "1", 1.0):
        sp = _SVC()
        sp.routes[7]["owner_principal_id"] = 1
        sp.providers[1]["owner_principal_id"] = 1
        sp.providers[1]["models"] = [{"name": "gpt-4o"}]
        sp.providers[1]["id"] = bad_id
        err = _err(
            RM.update_route,
            sp.client,
            route_id=7,
            targets=[
                {"provider_id": 1, "overridden_model_name": "gpt-4o", "weight": 100}
            ],
            yes=True,
        )
        assert err.details["reason"] == "target_identity_mismatch"
        assert err.details["provider_id"] == 1
        assert err.details["request_outcome"] == "not_sent"
        assert not any(r.method == "PUT" for r in sp.calls)

    # 3. Strict owner_principal_id type comparison rejects float/bool/str against int
    for bad_owner in ("1", 1.0, True):
        so = _SVC()
        so.routes[7]["owner_principal_id"] = 1
        so.models[10]["owner_principal_id"] = bad_owner
        err_m = _err(
            RM.update_route,
            so.client,
            route_id=7,
            targets=[{"model_id": 10, "weight": 100}],
            yes=True,
        )
        assert err_m.details["request_outcome"] == "not_sent"
        assert not any(r.method == "PUT" for r in so.calls)

        so.providers[1]["owner_principal_id"] = bad_owner
        so.providers[1]["models"] = [{"name": "gpt-4o"}]
        err_p = _err(
            RM.update_route,
            so.client,
            route_id=7,
            targets=[
                {"provider_id": 1, "overridden_model_name": "gpt-4o", "weight": 100}
            ],
            yes=True,
        )
        assert err_p.details["request_outcome"] == "not_sent"
        assert not any(r.method == "PUT" for r in so.calls)


def test_target_relationship_owner_matrix_and_provider_requirements() -> None:
    # 1. Decision service provider rejected with canonical reason
    sd = _SVC()
    sd.routes[7]["owner_principal_id"] = 1
    sd.providers[2] = fakes.make_provider(
        id=2,
        name="dec",
        owner_principal_id=None,
        config={"type": "gpustack-lb-typesafe"},
        models=[{"name": "m1"}],
    )
    err_ds = _err(
        RM.update_route,
        sd.client,
        route_id=7,
        targets=[{"provider_id": 2, "overridden_model_name": "m1", "weight": 100}],
        yes=True,
    )
    assert err_ds.details["reason"] == "provider_decision_service_unsupported"
    assert err_ds.details["provider_id"] == 2
    assert err_ds.details["request_outcome"] == "not_sent"
    assert not any(r.method == "PUT" for r in sd.calls)

    # 2. Provider target ALWAYS requires non-empty overridden_model_name in exposed models
    sp = _SVC()
    sp.providers[1]["owner_principal_id"] = None
    sp.providers[1]["models"] = [{"name": "gpt-4o"}, "bad-entry", {"name": 123}]
    for bad_ov in (None, "", "   ", "other"):
        err_ov = _err(
            RTM.target_relationship,
            sp.adapter,
            {"id": 7, "owner_principal_id": 1},
            {"provider_id": 1, "overridden_model_name": bad_ov},
        )
        assert err_ov.details["reason"] == "provider_model_not_exposed"
        assert err_ov.details["request_outcome"] == "not_sent"
    # Missing key altogether is also rejected
    err_missing = _err(
        RTM.target_relationship,
        sp.adapter,
        {"id": 7, "owner_principal_id": 1},
        {"provider_id": 1},
    )
    assert err_missing.details["reason"] == "provider_model_not_exposed"
    assert err_missing.details["request_outcome"] == "not_sent"

    # 3. Org-scoped route can bind platform-wide shared ModelProvider (owner None),
    #    but NOT a platform-wide Model (owner None).
    RTM.target_relationship(
        sp.adapter,
        {"id": 7, "owner_principal_id": 1},
        {"provider_id": 1, "overridden_model_name": "gpt-4o"},
    )
    sp.models[10]["owner_principal_id"] = None
    err_org_plat_m = _err(
        RTM.target_relationship,
        sp.adapter,
        {"id": 7, "owner_principal_id": 1},
        {"model_id": 10},
    )
    assert err_org_plat_m.details["request_outcome"] == "not_sent"

    # 4. Platform route (owner None) allows platform targets, rejects tenant-private targets
    RTM.target_relationship(
        sp.adapter, {"id": 7, "owner_principal_id": None}, {"model_id": 10}
    )
    RTM.target_relationship(
        sp.adapter,
        {"id": 7, "owner_principal_id": None},
        {"provider_id": 1, "overridden_model_name": "gpt-4o"},
    )
    sp.models[10]["owner_principal_id"] = 1
    err_pm = _err(
        RTM.target_relationship,
        sp.adapter,
        {"id": 7, "owner_principal_id": None},
        {"model_id": 10},
    )
    assert err_pm.details["request_outcome"] == "not_sent"
    sp.providers[1]["owner_principal_id"] = 1
    err_pp = _err(
        RTM.target_relationship,
        sp.adapter,
        {"id": 7, "owner_principal_id": None},
        {"provider_id": 1, "overridden_model_name": "gpt-4o"},
    )
    assert err_pp.details["request_outcome"] == "not_sent"

    # 5. Reject non-positive-int, bool, string, negative, zero, or mismatched owners
    for p_own, t_own in (
        (0, 0),
        (-1, -1),
        (True, True),
        ("1", "1"),
        (1, 2),
        (1, 0),
        (1, -2),
        (0, None),
        (True, None),
        ("1", None),
    ):
        sp.models[10]["owner_principal_id"] = t_own
        em = _err(
            RTM.target_relationship,
            sp.adapter,
            {"id": 7, "owner_principal_id": p_own},
            {"model_id": 10},
        )
        assert em.details["request_outcome"] == "not_sent"
        sp.providers[1]["owner_principal_id"] = t_own
        ep = _err(
            RTM.target_relationship,
            sp.adapter,
            {"id": 7, "owner_principal_id": p_own},
            {"provider_id": 1, "overridden_model_name": "gpt-4o"},
        )
        assert ep.details["request_outcome"] == "not_sent"


def test_route_update_strict_identity_and_target_snap_validation() -> None:
    # 1. routes update without --organization-id rejects mismatched route id with zero PUTs
    for bad_rid in (999, "7", True):
        sv = _SVC()
        sv.routes[7]["id"] = bad_rid
        err = _err(RM.update_route, sv.client, route_id=7, description="x", yes=True)
        assert err.details["reason"] == "route_identity_mismatch"
        assert err.details["request_outcome"] == "not_sent"
        assert not any(r.method == "PUT" for r in sv.calls)

    # 2. _target_snap rejects None/string/non-positive target IDs without TypeError or PUTs
    for bad_tid in (None, "8", 0, -1, True):
        sv = _SVC()
        sv.route_targets[8]["id"] = bad_tid
        sv.route_targets[9] = fakes.make_route_target(id=9, route_id=7, model_id=10)
        err = _err(RM.update_route, sv.client, route_id=7, description="x", yes=True)
        assert err.details["reason"] == "target_identity_unverified"
        assert err.details["request_outcome"] == "not_sent"
        assert not any(r.method == "PUT" for r in sv.calls)

    # 3. _recheck rejects mismatched route id on second GET before PUT
    sr = _SVC()
    rc_seq = [
        fakes.make_route(id=7, description="old"),
        fakes.make_route(id=999, description="old"),
    ]
    sr.status_overrides[("GET", "/v2/model-routes/7")] = lambda _r: httpx.Response(
        200, json=rc_seq.pop(0)
    )
    err_rc = _err(RM.update_route, sr.client, route_id=7, description="new", yes=True)
    assert err_rc.details["reason"] == "route_identity_mismatch"
    assert err_rc.details["request_outcome"] == "not_sent"
    assert not any(r.method == "PUT" for r in sr.calls)

    # 4. _verify fails observation when post-write GET returns mismatched route id
    sv2 = _SVC()
    r_before = fakes.make_route(id=7, description="old")
    r_after_bad = fakes.make_route(id="7", description="new")
    v_seq = [r_before, r_before, r_after_bad]
    sv2.status_overrides[("GET", "/v2/model-routes/7")] = lambda _r: httpx.Response(
        200, json=v_seq.pop(0)
    )
    err_v = _err(
        RM.update_route,
        sv2.client,
        route_id=7,
        description="new",
        yes=True,
        exc=APIError,
    )
    assert err_v.code == "write_observation_failed"
    assert err_v.details["request_outcome"] == "succeeded"


def test_strict_id_rejects_coerced_strings_across_targets_instances_and_keys() -> None:
    # 1. get_target rejects string "8"
    st = _SVC()
    st.route_targets[8]["id"] = "8"
    _err(RTM.get_target, st.client, 8)

    # 2. delete_target._obs fails closed when surviving target has string "8"
    sd = _SVC()
    sd.status_overrides[("GET", "/v2/model-route-targets")] = httpx.Response(
        200,
        json={
            "items": [fakes.make_route_target(id="8", route_id=7)],
            "pagination": {"totalPage": 1},
        },
    )
    err_del = _err(RTM.delete_target, sd.client, 8, yes=True, exc=APIError)
    assert err_del.code == "write_observation_failed"
    assert err_del.data["deleted"] is None

    # 3. get_instance rejects string "20"
    si = _SVC()
    si.instances[20]["id"] = "20"
    err_inst = _err(INV.get_instance, si.client, 20, exc=APIError)
    assert err_inst.code == "instance_identity_unverified"
    assert err_inst.details["observed_id"] == "20"

    # 4. get_key and require_api_key_write_scope / update_key reject string "401" pre-write
    sk = _SVC()
    sk.api_keys[401]["id"] = "401"
    sk.api_keys[401]["owner_principal_id"] = 1
    _err(INV.get_key, sk.client, 401)
    sk.http.headers["X-Organization-Id"] = "1"
    err_scope = _err(AM.require_api_key_write_scope, sk.adapter, 401)
    assert err_scope.details["reason"] == "api_key_not_found"
    assert err_scope.details["request_outcome"] == "not_sent"
    err_upd = _err(INV.update_key, sk.client, 401, {"description": "d2"}, yes=True)
    assert err_upd.details["request_outcome"] == "not_sent"
    assert not any(r.method == "PUT" for r in sk.calls)

    # 5. update_key post-write observation fails if returned key id is non-int "401"
    sk2 = _SVC()
    k_str = fakes.make_api_key(id="401", description="d2", owner_principal_id=1)
    sk2.status_overrides[("GET", "/v2/api-keys")] = httpx.Response(
        200, json={"items": [k_str], "pagination": {"totalPage": 1}}
    )
    err_obs = _err(
        INV.update_key, sk2.client, 401, {"description": "d2"}, yes=True, exc=APIError
    )
    assert err_obs.code == "write_observation_failed"
    assert err_obs.details["request_outcome"] == "succeeded"
