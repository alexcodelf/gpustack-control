"""Slow E2E HTTP subprocess, acceptance harness, script, and v2.3.1 OpenAPI tests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import os
import re
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, get_args
from unittest import mock

import httpx
import jsonschema
import pytest

from gpustack_ctl.core.api_surface import CLI_WRITE_RESTRICTIONS, public_api_surface
from gpustack_ctl.models import configuration_identity as ci
from gpustack_ctl.models import model_update_payload as mup
from tests.live import test_live_smoke as live_smoke

from . import fakes as _f

pytestmark = pytest.mark.slow
_ROOT = Path(__file__).resolve().parents[2]
_FIX = _ROOT / "tests" / "fixtures"
_SSE_CH = {"delta": {"content": "pong"}, "finish_reason": "stop"}
_SSE_D = {"choices": [_SSE_CH], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}
_SSE_OK = "data: " + json.dumps(_SSE_D) + "\n\ndata: [DONE]\n\n"
_HOP = {"connection", "keep-alive", "transfer-encoding", "content-length"}
_sp = str.split


def _e2e_service() -> _f.FakeGPUStackService:
    svc = _f.FakeGPUStackService()
    svc.eval_result = {
        k: None
        for k in _sp(
            "default_spec resource_claim resource_claim_by_cluster_id error error_message"
        )
    } | {
        "compatible": True,
        "compatibility_messages": [],
        "scheduling_messages": [],
    }
    svc.stream_events = [_SSE_OK]
    m10 = {"local_path": "/models/demo", "cluster_id": 1}
    svc.models[10].update(m10 | {"backend": "vllm", "owner_principal_id": 1})
    svc.routes[7]["owner_principal_id"] = svc.clusters[1]["owner_principal_id"] = 1
    svc.backends[1]["version_configs"] = {"0.11.0": {}, "default": {}}

    def _post_model(req: httpx.Request) -> httpx.Response:
        pl = json.loads(req.content)
        nid = max(svc.models, default=10) + 1
        rid = max(svc.routes, default=7) + 1
        tid = max(svc.route_targets, default=8) + 1
        ts = "2026-09-20T00:00:00+00:00"
        base = {"id": nid, **pl, "ready_replicas": pl.get("replicas", 1)}
        m = base | {"owner_principal_id": 1, "created_at": ts, "updated_at": ts}
        svc.models[nid] = m
        rk = {"id": rid, "name": pl["name"], "effective_name": pl["name"]}
        svc.routes[rid] = _f.make_route(**rk, models=[nid], owner_principal_id=1)
        tk = {"id": tid, "route_id": rid, "route_name": pl["name"], "model_id": nid}
        svc.route_targets[tid] = _f.make_route_target(**tk)
        return httpx.Response(200, json=m)

    def _get_rts(req: httpx.Request) -> httpx.Response:
        qp, rows = req.url.params, list(svc.route_targets.values())
        for k in ("route_id", "model_id"):
            if k in qp:
                rows = [r for r in rows if str(r.get(k)) == qp[k]]
        return svc._page(rows, req)

    svc.status_overrides[("POST", "/v2/models")] = _post_model
    svc.status_overrides[("GET", "/v2/model-route-targets")] = _get_rts
    for ep in ("/v1/chat/completions", "/v1-openai/chat/completions"):
        svc.status_overrides[("POST", ep)] = httpx.Response(200, text=_SSE_OK)
    return svc


class _HTTPBridge:
    """Thread-backed local HTTP server forwarding to FakeGPUStackService."""

    def __init__(self, svc: _f.FakeGPUStackService) -> None:
        bridge = self

        class _H(BaseHTTPRequestHandler):
            def _go(h, method: str) -> None:
                n = int(h.headers.get("content-length") or 0)
                body = h.rfile.read(n) if n > 0 else b""
                url = f"http://127.0.0.1:{bridge.port}{h.path}"
                req = httpx.Request(method, url, headers=dict(h.headers), content=body)
                resp = svc.handler(req)
                h.send_response(resp.status_code)
                for k, v in resp.headers.items():
                    if k.lower() not in _HOP:
                        h.send_header(k, v)
                h.send_header("Content-Length", str(len(resp.content)))
                h.end_headers()
                h.wfile.write(resp.content)

            do_GET = lambda h: h._go("GET")  # noqa: E731
            do_POST = lambda h: h._go("POST")  # noqa: E731
            do_PUT = lambda h: h._go("PUT")  # noqa: E731
            do_DELETE = lambda h: h._go("DELETE")  # noqa: E731

            def log_message(h, fmt: str, *args: Any) -> None:
                return None

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.port = self.srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)

    def __enter__(self) -> _HTTPBridge:
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=2)


def _subcli(url: str, tmp: Path, *args: str) -> tuple[int, dict[str, Any]]:
    cli_bin = os.environ.get("GPUSTACK_TEST_CLI_BIN", "").strip()
    cmd = [cli_bin] if cli_bin else [sys.executable, "-B", "-m", "gpustack_ctl"]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GPUSTACK_", "RUN_GPUSTACK_"))
    }
    env |= {"GPUSTACK_URL": url, "GPUSTACK_API_KEY": "mgmt-secret-key"}
    env |= {"XDG_CONFIG_HOME": str(tmp / "xdg"), "HOME": str(tmp / "home")}
    env |= {"GPUSTACKCTL_STATE_DIR": str(tmp / "state"), "NO_PROXY": "127.0.0.1"}
    if cli_bin:
        env.pop("PYTHONPATH", None)
    else:
        env["PYTHONPATH"] = str(_ROOT / "src")
    rk = {"cwd": _ROOT, "env": env, "capture_output": True, "text": True, "timeout": 30}
    p = subprocess.run([*cmd, *args, "--output", "json"], **rk, check=False)
    assert p.stdout.strip(), f"empty stdout for {args}: stderr={p.stderr!r}"
    return p.returncode, json.loads(p.stdout)


def test_subprocess_cli_http_deploy_restart_and_async_delete(tmp_path: Path) -> None:
    svc = _e2e_service()
    oa = {"paths": {"/v2/models/{id}/restart": {"post": {}}}}
    svc.status_overrides[("GET", "/openapi.json")] = httpx.Response(200, json=oa)

    def _restart_202(req: httpx.Request) -> httpx.Response:
        svc.instances.pop(20, None)
        ik = {"id": 120, "model_id": 10, "spec_digest": "sha1:e2e"}
        ik |= {"name": "demo-inst-120", "created_at": "2026-09-21T00:00:00+00:00"}
        svc.instances[120] = _f.make_instance(**ik)
        b = {"accepted": True, "completed": False, "phase": "restarting"}
        b |= {"observe_url": "/v2/models/10", "spec_digest": "sha1:e2e"}
        b |= {"restarted": True, "deleted_instances": [], "message": "Restart accepted"}
        return httpx.Response(202, json=b)

    del_state = {"done": False}
    svc.status_overrides[("POST", "/v2/models/10/restart")] = _restart_202

    def _del_202(req: httpx.Request) -> httpx.Response:
        del_state["done"] = True
        return httpx.Response(202, json={})

    def _get_10_after(req: httpx.Request) -> httpx.Response:
        m = dict(svc.models[10])
        if del_state["done"]:
            m["deleted_at"] = "2026-11-22T01:05:00Z"
        return httpx.Response(200, json=m)

    plan_p, apply_p = tmp_path / "plan.json", tmp_path / "apply.json"
    with _HTTPBridge(svc) as srv:
        c, cfg = _subcli(srv.url, tmp_path, "config", "get")
        assert c == 0 and cfg["data"]["values"]["url"] == srv.url
        p_s = "deploy plan --source local_path --model /models/e2e --name e2e "
        p_cmd = _sp(f"{p_s}--cluster-id 1 --backend vllm --save-to")
        c, pl = _subcli(srv.url, tmp_path, *p_cmd, str(plan_p))
        assert c == 0 and pl["ok"] is True, pl
        a_cmd = _sp(
            "deploy apply --confirm --wait --wait-timeout 5 --wait-interval 0.01"
        )
        c, ap = _subcli(
            srv.url, tmp_path, *a_cmd, "-f", str(plan_p), "--result-file", str(apply_p)
        )
        assert c == 0 and ap["data"]["model"]["name"] == "e2e", ap
        c, st = _subcli(srv.url, tmp_path, "models", "status", "--route", "demo")
        assert c == 0 and st["data"]["model"]["id"] == 10, st
        ra = _sp("models restart --id 10 --yes --wait-timeout 3 --wait-interval 0.01")
        c, rst = _subcli(srv.url, tmp_path, *ra)
        assert c == 0 and rst["ok"] is True, rst
        svc.status_overrides[("DELETE", "/v2/models/10")] = _del_202
        svc.status_overrides[("GET", "/v2/models/10")] = _get_10_after
        svc.instances.clear()
        svc.route_targets.clear()
        c, dl = _subcli(srv.url, tmp_path, "models", "delete", "--id", "10", "--yes")
        assert c == 0 and dl["ok"] and dl["data"]["cleanup_pending"] is True, dl


def test_live_acceptance_harness_and_tamper_detection(tmp_path: Path) -> None:
    svc = _e2e_service()
    svc.status_overrides[("GET", "/v2/model-routes/access")] = httpx.Response(
        404, json={}
    )
    del_done = False

    def _del_202(req: httpx.Request) -> httpx.Response:
        nonlocal del_done
        del_done = True
        svc.models.pop(11, None)
        for tid in [k for k, v in svc.route_targets.items() if v.get("model_id") == 11]:
            svc.route_targets.pop(tid, None)
        return httpx.Response(202, json={"cleanup_pending": True})

    svc.status_overrides[("DELETE", "/v2/models/11")] = _del_202
    build = live_smoke.current_build()
    assert build["kind"] == "source_module" and build["source_digest"]

    def _inv(*args: Any, stdin_text: str | None = None) -> tuple[int, dict[str, Any]]:
        c, _, err, js = _f.invoke_cli(
            [str(a) for a in args], service=svc, stdin_text=stdin_text or ""
        )
        assert js is not None, err
        return c, js

    p1 = "deploy plan --source local_path --model /models/acc --name acc "
    c, pl = _inv(*_sp(f"{p1}--cluster-id 1 --backend vllm --output json"))
    assert c == 0, pl
    ep = tmp_path / "evidence.json"
    env_doc = {"server_url": svc.base_url, "organization_id": None}
    rep = live_smoke.run_acceptance(
        _inv,
        pl["data"],
        source="local_path",
        environment=env_doc,
        observe_build=lambda: dict(build),
        run_id="run123",
        wait_timeout=3.0,
        wait_interval=0.01,
        evidence_path=ep,
    )
    assert rep["passed"] is True and del_done, rep
    p_rec, a_rec = live_smoke.load_acceptance_records(ep)
    kw = {"build": build, "run_id": "run123", "environment": env_doc}
    kw |= {"plan": p_rec, "receipt": a_rec}
    assert live_smoke.evidence_problems(rep, **kw) == []
    bad = {**rep, "run_id": "wrong", "residual_resources": [{"id": 1}]}
    probs = live_smoke.evidence_problems(bad, **kw)
    assert {"acceptance_case_mismatch", "cleanup_unverified"} <= set(probs)


def test_scripts_self_test_and_shell_contracts() -> None:
    rk = {"cwd": _ROOT, "capture_output": True, "text": True, "timeout": 30}
    eval_py = str(_ROOT / "scripts" / "eval_agent_trajectories.py")
    p = subprocess.run([sys.executable, eval_py, "--self-test"], **rk, check=False)
    assert p.returncode == 0, p.stderr
    ev = json.loads(p.stdout)
    assert ev["ok"] is True
    assert {"ADV_UNTRUSTED_LOGS", "D1", "D2", "D3"} <= set(ev["pass_cases"])
    live_sh = _ROOT / "scripts" / "run_live_smoke.sh"
    gate_sh = _ROOT / "scripts" / "run_tuning_release_gate.sh"
    for script_path in (live_sh, gate_sh):
        sh_chk = subprocess.run(
            ["sh", "-n", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert sh_chk.returncode == 0, (script_path, sh_chk.stderr)
    refs = set(re.findall(r"\$P\.(test_[a-z0-9_]+)", live_sh.read_text()))
    assert len(refs) == 14
    assert all(callable(getattr(live_smoke.LiveCLISmokeTests, n, None)) for n in refs)
    sp = subprocess.CompletedProcess([], 0, '{"ok":true,"data":{}}', "")
    cls = live_smoke.LiveCLISmokeTests
    with (
        mock.patch.dict(os.environ, {"GPUSTACK_LIVE_READONLY": "1"}),
        mock.patch.object(live_smoke.subprocess, "run", return_value=sp),
        mock.patch.object(cls, "cli_command", ["gpustackctl"], create=True),
        mock.patch.object(cls, "_env", {}, create=True),
        mock.patch.object(cls, "python", sys.executable, create=True),
    ):
        assert cls()._r("routes list") == {}
        for blocked in (("routes", "delete"), ("models",)):
            with pytest.raises(unittest.SkipTest):
                cls._invoke_cli(*blocked)
    bad = subprocess.run(["sh", str(gate_sh), "--unknown-flag"], **rk, check=False)
    assert bad.returncode == 2


def test_upstream_231_schema_projections_and_public_only_protection() -> None:
    gpustack = pytest.importorskip("gpustack")
    from gpustack.schemas import models as gm

    assert importlib.metadata.version("gpustack") == "2.3.1"
    assert gpustack.__version__ == "v2.3.1"
    f230 = json.loads(
        (_FIX / "gpustack_2_3_0_model_schema_projection.json").read_text()
    )
    f231 = json.loads(
        (_FIX / "gpustack_2_3_1_model_schema_projection.json").read_text()
    )
    assert f230["x-fixture-source"]["version"] == "2.3.0"
    sha = hashlib.sha256(Path(gm.__file__).read_bytes()).hexdigest()
    assert sha == f231["x-fixture-source"]["sha256"]
    schemas = f231["components"]["schemas"]
    base_props = set(schemas["ModelBaseProjection"]["properties"])
    rt_tpl = "#/components/schemas/{model}"
    for cls, name in (
        (gm.ModelCreate, "ModelCreate"),
        (gm.ModelUpdate, "ModelUpdate"),
        (gm.ModelPublic, "ModelPublic"),
    ):
        got = set(cls.model_json_schema(ref_template=rt_tpl)["properties"])
        assert got == base_props | set(schemas[name]["properties"])
    pub_s = gm.ModelPublic.model_json_schema(ref_template=rt_tpl)
    assert pub_s["properties"]["deleted_at"].get("readOnly") is True
    proof = ci.schema_evidence(f231, "https://gpu.example")
    assert proof is not None
    ci.validate_schema_evidence(proof, server_url="https://gpu.example")
    smp = {**f231["x-model-sample"], "deleted_at": "2026-11-22T01:00:00Z"}
    rev = ci.configuration_revision(smp, schema=proof)
    assert "deleted_at" not in rev["configuration"]
    pub_only = set(gm.ModelPublic.model_fields) - set(gm.ModelUpdate.model_fields)
    assert "deleted_at" in pub_only and pub_only <= mup.MODEL_UPDATE_PROTECTED_FIELDS


def test_upstream_231_router_watch_sortable_and_http_202() -> None:
    pytest.importorskip("gpustack")
    from gpustack import schemas as _gs
    from gpustack.routes import benchmarks as ub
    from gpustack.routes import model_routes as umr
    from gpustack.routes.routes import api_router

    idx: dict[tuple[str, str], list[Any]] = {}
    for rt in api_router.routes:
        for m in getattr(rt, "methods", None) or {"WS"}:
            idx.setdefault((m.upper(), rt.path), []).append(rt)

    def _qnames(rt: Any) -> set[str]:
        out, seen, stk = set(), set(), [getattr(rt, "dependant", None)]
        while stk:
            if (cur := stk.pop()) is None or id(cur) in seen:
                continue
            seen.add(id(cur))
            qps = getattr(cur, "query_params", ()) or ()
            out.update(p.alias or p.name for p in qps)
            stk.extend(getattr(cur, "dependencies", ()) or ())
        return out

    p1 = "/v2/clusters /v2/workers /v2/gpu-devices /v2/models /v2/model-instances "
    p2 = "/v2/models/{id}/instances /v2/model-files /v2/model-routes "
    p3 = "/v2/model-route-targets /v2/api-keys /v2/model-providers "
    p4 = "/v2/inference-backends /v2/model-sets/{id}/specs /v2/my-models"
    for path in _sp(p1 + p2 + p3 + p4):
        assert ("GET", path) in idx
        qs = _qnames(idx[("GET", path)][0])
        assert {"watch", "sort_by", "page", "perPage"} <= qs
    assert "deleted_at" in _gs.models.ModelPublic.model_fields
    rst_rt = idx[("POST", "/v2/models/{id}/restart")][0]
    assert rst_rt.response_model is _gs.models.ModelRestartResult
    assert 202 in (rst_rt.responses or {})
    ph_ann = _gs.models.ModelRestartResult.model_fields["phase"].annotation
    assert set(get_args(ph_ann)) == {"stopping", "restarting", "completed"}
    for del_p in ("/v2/models/{id}", "/v2/model-instances/{id}"):
        assert 202 in (idx[("DELETE", del_p)][0].responses or {})
    s1 = "clusters:ClusterListParams:name workers:WorkerListParams:state "
    s2 = "gpu_devices:GPUDeviceListParams:vendor models:ModelListParams:ready_replicas "
    s3 = "model_files:ModelFileListParams:source model_routes:ModelRouteListParams:targets "
    s4 = "model_routes:ModelRouteTargetListParams:weight api_keys:ApiKeyListParams:expires_at "
    s5 = "model_provider:ModelProviderListParams:name"
    for spec in _sp(s1 + s2 + s3 + s4 + s5):
        mod, cname, fld = spec.split(":")
        assert fld in getattr(getattr(_gs, mod), cname).sortable_fields
    assert ub._get_benchmarks and umr._get_model_routes
    s_ok = _sp("/v2/models /v2/workers /v2/clusters /v2/api-keys")
    s_no = _sp("/v2/model-instances /v2/inference-backends /v2/model-sets")
    assert all(
        "order_by" in inspect.getsource(idx[("GET", p)][0].endpoint) for p in s_ok
    )
    assert all(
        "order_by" not in inspect.getsource(idx[("GET", p)][0].endpoint) for p in s_no
    )
    _, _, _, cap = _f.invoke_cli(
        ["capabilities", "--local", "--schema", "--output", "json"]
    )
    assert cap is not None and cap["ok"] is True
    cmds = cap["data"]["environment"]["capabilities"]["cli"]["commands"]
    by_cmd = {c["command"]: c for c in cmds}
    surface = public_api_surface()
    assert CLI_WRITE_RESTRICTIONS == {} and surface["execution_restrictions"] == {}
    assert len(by_cmd) == 81 and len(surface["entries"]) == 44
    for entry in by_cmd.values():
        jsonschema.Draft202012Validator.check_schema(entry["arguments_schema"])
