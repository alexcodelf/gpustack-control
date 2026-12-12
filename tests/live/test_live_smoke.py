"""Live GPUStack CLI smoke tests and release acceptance harness."""

from __future__ import annotations

import hashlib
import importlib.metadata as _im
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path[:0] = [str(SRC)] if str(SRC) not in sys.path else []

import gpustack_ctl
from gpustack_ctl.core import errors as _ce
from gpustack_ctl.core import file_input as _fi
from gpustack_ctl.core import value_utils as _vu
from gpustack_ctl.deploy import creation_verification as _cv
from gpustack_ctl.deploy.planner import contracts as _pc
from gpustack_ctl.deploy.planner import deploy as _pd
from gpustack_ctl.models import model_evaluation as _me
from gpustack_ctl.models import model_observation as _mo
from gpustack_ctl.runtime import operation_records as _or

_E, _eg, _SC = os.environ, os.environ.get, "same-deployment-generation-cleanup"
_sp, _QM = str.split, "Qwen/Qwen2.5-0.5B-Instruct"
_S1 = "preflight apply ready access smoke target_after"
_S2 = "cleanup_key cleanup_model cleanup_targets cleanup_route build"
STAGES = tuple(_sp(f"{_S1} {_S2}"))
_RV = set(_sp("files get inspect list logs resolve show status"))
_RO = _RV | {"check", "wait", "whoami"}
_RO3 = {"models:runtime:observe", "models:snapshot:show", "routes:policy:get"}
_SK5 = tuple(_sp("smoke_success request_count model http_status finish_reason"))
_SK6 = ("smoke_success", "route_id", *_SK5[1:])
_RM = ("connection refused", "timed out", "temporarily unavailable")
_CL1 = "cleanup_key:api_key:key cleanup_model:model:model "
_CL2 = "cleanup_targets:route_targets:route cleanup_route:route:route"
_T3 = _sp("model_id route_id target_id")
_EC = _sp(
    "evidence_contract_invalid acceptance_case_mismatch tested_build_mismatch "
    "plan_identity_invalid acceptance_stage_incomplete deployment_identity_invalid "
    "deployment_drift apply_target_or_plan_mismatch configuration_not_verified "
    "generation_not_verified credential_scope_mismatch cleanup_unverified"
)


class AcceptanceFailure(Exception):
    pass


def _sk(msg: str) -> Any:
    if _eg("GPUSTACK_LIVE_STRICT") == "1":
        raise AssertionError(msg)
    raise unittest.SkipTest(msg)


def _sha(b: Any) -> str:
    raw = b if isinstance(b, bytes) else json.dumps(b, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def save_evidence(path: Path, rep: dict, *, create: bool = False) -> None:
    t = json.dumps(rep, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    fn = "write_private_file_atomic" if create else "overwrite_private_file_atomic"
    getattr(_fi, fn)(path, t, label="live evidence")


def current_build() -> dict[str, Any]:
    r = Path(gpustack_ctl.__file__).resolve().parent
    sh = {str(p.relative_to(r)): _sha(p.read_bytes()) for p in sorted(r.rglob("*.py"))}
    f = "tests/live/test_live_smoke.py scripts/run_live_smoke.sh"
    acc = _sp(f"{f} scripts/run_tuning_release_gate.sh")
    ah = {k: _sha(p.read_bytes()) if (p := ROOT / k).is_file() else None for k in acc}
    deps: dict[str, str | None] = {}
    for p in _sp("gpustack httpx jsonschema pydantic truststore"):
        deps[p] = None
        with suppress(_im.PackageNotFoundError):
            deps[p] = _im.version(p)
    b = {"kind": "source_module", "source_digest": _sha(sh)}
    b |= {"acceptance_digest": _sha(ah), "cli_version": gpustack_ctl.__version__}
    return b | {"python_version": sys.version.split()[0], "dependency_versions": deps}


def load_acceptance_records(evidence_path: Path) -> tuple[dict, dict]:
    lr, p = _or.load_verification_record, str(evidence_path)
    r1 = lr(f"{p}.plan.json", require_private=True)
    return r1, lr(f"{p}.apply-result.json", require_private=True)


def _cfg_ok(v: Any) -> bool:
    if not isinstance(v, dict):
        return False
    fs, ob = v.get("checked_fields"), v.get("observed_at")
    ok = (v.get("configuration"), v.get("source")) == ("matched", "model_detail")
    ok &= isinstance(fs, list) and "id" in fs and len(set(fs)) == len(fs)
    ok &= not (v.get("missing_fields") or v.get("mismatched_fields"))
    with suppress(ValueError, TypeError):
        ut = isinstance(ob, str) and datetime.fromisoformat(ob).utcoffset() is not None
        return bool(ok and ut and all(isinstance(f, str) and f for f in fs))
    return False


def _handoff_problems(rep: dict, plan: Any, rec: Any) -> list[str]:
    if plan is None or rec is None:
        return ["native_handoff_unavailable"]
    try:
        pl, rc = _pc.extract_plan_document(plan), _or.extract_apply_receipt(rec)
        _pd.validate_assessed_plan(pl)
        d, t, e = _pc.compute_plan_hash(pl), rep["target"], rep["environment"]
        pe, pid, rs = pl["environment"], pl["plan_id"], pl["reviewed_spec"]
        r4 = [rc.get(k) for k in _sp("plan_hash plan_id phase request_outcome")]
        g = [pl.get("plan_version"), pl.get("plan_hash"), rep["plan"], pe["url"]]
        g += [pe.get("organization_id"), rc.get("wait", {}).get("completed"), *r4]
        g += [rc.get("model", {}).get("id"), rc.get("route", {}).get("route_id")]
        w = [1, d, {"id": pid, "hash": d}, e["server_url"], e.get("organization_id")]
        w += [True, d, pid, "complete", "succeeded", t["model_id"], t["route_id"]]
        if pid != f"plan-{d[:12]}" or g != w:
            return ["native_handoff_mismatch"]
        ver, cl, rk = rc["verification"], pl["cluster"], rc["server_evaluation"]
        op = _vu.int_or_none(cl.get("owner_principal_id"))
        ek = {"model_id": t["model_id"], "owner_principal_id": op}
        exp = _cv.expected_model_configuration(_pc.build_model_create_payload(pl), **ek)
        apv, cf = rep["stages"]["apply"]["verification"], ver["checked_fields"]
        if not (_cfg_ok(ver) and ver == apv and set(exp) <= set(cf)):
            return ["configuration_receipt_mismatch"]
        req = {"cluster_id": cl["id"], "model_specs": [rs]}
        _me.validate_evaluation_request(rk["request"])
        _me.validate_evaluation_result(rk["result"], req["cluster_id"])
        rev, _, blks = _pd.review_server_defaults(rs, rk)
        rb = rk["request"] != req or rk["status"] != "compatible" or rev != rs
        rb |= rk["result"]["compatible"] is not True or bool(blks)
        return ["server_recheck_not_correlated"] if rb else []
    except (_ce.CLIError, KeyError, TypeError, ValueError, AttributeError):
        return ["native_handoff_invalid"]


def evidence_problems(report, *, build, run_id, environment, **kw) -> list[str]:
    src, plan, rec = kw.get("source", "local_path"), kw.get("plan"), kw.get("receipt")
    try:
        r, t = report, report["target"]
        ph, s, cr = r["plan"]["hash"], r["smoke"], r["credential"]
        sl, ap = s.get("response_content_length"), r["stages"]["apply"]
        a, eid = ap["identity"], t["effective_name"]
        p_ok = len(ph) == 64 and all(c in "0123456789abcdef" for c in ph)
        p_ok &= r["plan"]["id"] == f"plan-{ph[:12]}"
        b_s = any(r["stages"].get(x, {}).get("status") != "passed" for x in STAGES)
        b_i = any(type(t.get(k)) is not int or t[k] <= 0 for k in _T3)
        ag = [a.get(k) for k in _sp("model_id route_id plan_id plan_hash")]
        g_ok = [s.get(k) for k in _SK6] == [True, t["route_id"], 1, eid, 200, "stop"]
        g_ok = g_ok and isinstance(sl, int) and sl > 0
        evb = (r.get("evidence_version"), r.get("scope")) != (1, _SC)
        cm = (r.get("run_id"), r.get("environment"), r.get("source"))
        bm = r.get("build_before") != build or r.get("build_after") != build
        ew = [t["model_id"], t["route_id"], r["plan"]["id"], ph]
        cb = cr.get("scope") != ["inference"]
        cb |= cr.get("allowed_model_names") != [eid]
        fl = [evb, cm != (run_id, environment, src), bm, not p_ok]
        fl += [bool(r.get("errors")) or b_s, b_i, r["target_after"] != t, ag != ew]
        fl += [not _cfg_ok(ap.get("verification")), not g_ok, cb]
        fl.append(r.get("residual_resources") != [])
        hp = _handoff_problems(r, plan, rec)
        return [c for b, c in zip(fl, _EC, strict=True) if b] + hp
    except (KeyError, TypeError, ValueError, AttributeError):
        return ["acceptance_evidence_missing_or_invalid"]


def run_acceptance(invoke: Any, plan: dict, **kw: Any) -> dict[str, Any]:
    src, env, obs = kw["source"], kw["environment"], kw["observe_build"]
    wt, wi = float(kw.get("wait_timeout", 300.0)), float(kw.get("wait_interval", 2.0))
    st, ep = int(kw.get("smoke_timeout", 30)), kw.get("evidence_path")
    rid, nm = kw.get("run_id") or os.urandom(8).hex(), plan["reviewed_spec"]["name"]
    rep: dict[str, Any] = {"evidence_version": 1, "scope": _SC, "run_id": rid}
    rep |= {"source": src, "environment": env, "errors": [], "residual_resources": []}
    rep |= {"started_at": datetime.now(UTC).isoformat(), "build_before": obs()}
    rep |= {"plan": {"id": plan["plan_id"], "hash": plan["plan_hash"]}}
    rep |= {"stages": {s: {"status": "not_run"} for s in STAGES}, "passed": False}
    ep and save_evidence(Path(f"{ep}.plan.json"), plan, create=True)
    ep and save_evidence(ep, rep, create=True)
    owned: dict[str, int | None] = {"model": None, "route": None, "key": None}
    att, cur = {"model": False, "key": False}, ["preflight"]
    applied, now = None, time.monotonic

    def _chk(ok: bool, rsn: str) -> None:
        if not ok:
            raise AcceptanceFailure(rsn)

    def call(stg: str, line: str, *extra: Any, stdin_text: str | None = None) -> Any:
        cur[0] = stg
        args = [*line.split(), *extra]
        if ep and args[:2] == ["deploy", "apply"]:
            args += ["--result-file", f"{ep}.apply-result.json"]
        c, pl = invoke(*args, stdin_text=stdin_text)
        if c != 0 or pl.get("ok") is not True:
            rep["stages"][stg] = {"status": "failed", "exit_code": c}
            raise AcceptanceFailure("cli_operation_failed")
        rep["stages"][stg] = {"status": "passed"}
        return pl["data"]

    def tgt(stg: str, mid: int, r_id: int) -> dict[str, Any]:
        m = call(stg, f"models status --id {mid}")["model"]
        _chk(m["replicas"] > 0 and m["replicas"] == m["ready_replicas"], "not_ready")
        rt = call(stg, f"routes get --id {r_id}")["resource"]
        ts = call(stg, f"route-targets list --route-id {r_id}")["items"]
        _chk(len(ts) == 1 and ts[0]["model_id"] == mid, "route_not_exclusive")
        out = {"model_id": mid, "route_id": r_id, "target_id": ts[0]["id"]}
        return out | {"effective_name": rt.get("effective_name") or nm}

    try:
        bm = call("preflight", "models list")["models"]
        br = call("preflight", "routes list")["items"]
        bk = call("preflight", "api-keys list")["items"]
        _chk(not any(x["name"] == nm for x in bm + br), "preexisting_resource")
        att["model"] = True
        aa = f"deploy apply --plan-file - --confirm --wait --wait-timeout {wt}"
        applied = call("apply", aa, "--wait-interval", wi, stdin_text=json.dumps(plan))
        mid, r_id = applied["model"]["id"], applied["route"].get("route_id")
        _chk(isinstance(mid, int) and mid not in {x["id"] for x in bm}, "bad_id")
        _chk(isinstance(r_id, int) and r_id not in {x["id"] for x in br}, "bad_id")
        owned["model"], owned["route"] = mid, r_id
        ap_id = {"model_id": mid, "route_id": r_id, "plan_id": applied["plan_id"]}
        ap_s = rep["stages"]["apply"]
        ap_s["identity"] = ap_id | {"plan_hash": applied["plan_hash"]}
        ap_s["verification"] = applied["verification"]
        rep["target"], att["key"] = tgt("ready", mid, r_id), True
        ka = f"access create --yes --route {nm} --expires-in 120 --key-name"
        key = call("access", ka, f"gpustackctl-acceptance-{rid}")["api_key"]
        _chk(isinstance(key["id"], int) and key["id"] not in {x["id"] for x in bk}, "k")
        owned["key"] = key["id"]
        cks = _sp("id name scope allowed_model_names expires_at")
        rep["credential"] = {k: key.get(k) for k in cks}
        cur[0], kv = "smoke", key["value"]
        sa = f"models smoke --route {nm} --stream --max-tokens 256 --timeout {st}"
        smk = call("smoke", sa, "--api-key-stdin", stdin_text=kv)
        sd = {k: smk.get(k) for k in (*_SK5, "response_content_length")}
        rep["smoke"] = sd | {"route_id": smk["route"]["route_id"]}
        rep["target_after"] = tgt("target_after", mid, r_id)
    except (AcceptanceFailure, KeyError, TypeError, ValueError) as exc:
        rep["errors"].append({"stage": cur[0], "reason": str(exc)})
    finally:
        for itm in _sp(_CL1 + _CL2):
            stg, res, k = itm.split(":")
            oid, fl = owned[k], att["key"] if k == "key" else att["model"]
            if oid is None:
                rep["stages"][stg] = {"status": "unknown" if fl else "not_required"}
                fl and rep["residual_resources"].append({"resource": res, "id": None})
                continue
            try:
                if stg == "cleanup_key":
                    call(stg, f"api-keys delete --id {oid} --yes")
                elif stg == "cleanup_model":
                    dl, end = call(stg, f"models delete --id {oid} --yes"), now() + wt
                    while dl.get("cleanup_pending") is True and now() < end:
                        c, pl = invoke(*_sp(f"models status --id {oid} --output json"))
                        es = pl.get("errors") or [{}]
                        if c != 0 and es[0].get("code") == "remote_not_found":
                            break
                        time.sleep(min(wi, max(0.0, end - now())))
                    else:
                        _chk(dl.get("cleanup_pending") is not True, "still_present")
                elif stg == "cleanup_targets":
                    ts = call(stg, f"route-targets list --route-id {oid}")["items"]
                    _chk(not ts, "t")
                elif any(r["id"] == oid for r in call(stg, "routes list")["items"]):
                    call(stg, f"routes delete --id {oid} --yes")
            except Exception as exc:
                rep["stages"][stg] = {"status": "failed"}
                rep["errors"].append({"stage": stg, "reason": str(exc)})
                rep["residual_resources"].append({"resource": res, "id": oid})
        rep["owned_resources"] = {f"{k}_id": v for k, v in owned.items()}
        rep |= {"build_after": obs(), "completed_at": datetime.now(UTC).isoformat()}
        b_ok = rep["build_after"] == rep["build_before"]
        rep["stages"]["build"] = {"status": "passed" if b_ok else "failed"}
        np, nr = plan, applied
        if ep:
            with suppress(_ce.CLIError, OSError, ValueError):
                np, nr = load_acceptance_records(ep)
        ek = {"build": rep["build_before"], "run_id": rid, "environment": env}
        rep["problems"] = evidence_problems(rep, **ek, source=src, plan=np, receipt=nr)
        rep["passed"] = not rep["problems"]
        ep and save_evidence(ep, rep)
    return rep


@unittest.skipUnless(_eg("RUN_GPUSTACK_LIVE") == "1", "Set RUN_GPUSTACK_LIVE=1.")
class LiveCLISmokeTests(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.python = _eg("GPUSTACK_LIVE_PYTHON") or sys.executable
        cls.gpustack_url = _eg("GPUSTACK_URL") or _sk("Missing GPUSTACK_URL.")
        cls.gpustack_api_key = _eg("GPUSTACK_API_KEY") or _sk("Missing API key.")
        cls.public_base = _vu.derive_public_server_base(cls.gpustack_url)
        cls.organization_id = _eg("GPUSTACK_ORGANIZATION_ID")
        cfg, b = _eg("GPUSTACK_LIVE_CLI_BIN"), shutil.which("gpustackctl")
        acc_build = bool(_eg("GPUSTACK_ACCEPTANCE_BUILD"))
        if acc_build and cfg:
            raise RuntimeError(
                "GPUSTACK_LIVE_CLI_BIN cannot be combined with GPUSTACK_ACCEPTANCE_BUILD."
            )
        mod = _eg("GPUSTACK_LIVE_RUN_DEPLOY_APPLY") == "1" or not b or acc_build
        if cfg:
            cls.cli_command = [str(Path(shutil.which(cfg) or _sk("No CLI.")).resolve())]
        else:
            cls.cli_command = [cls.python, "-m", "gpustack_ctl"] if mod else [b]  # type: ignore[list-item]
        env = _E.copy()
        pp = env.pop("PYTHONPATH", None)
        if not cfg:
            env["PYTHONPATH"] = f"{SRC}{os.pathsep}{pp}" if pp else str(SRC)
        env.update(GPUSTACK_URL=cls.gpustack_url, GPUSTACK_API_KEY=cls.gpustack_api_key)
        if cls.organization_id:
            env["GPUSTACK_ORGANIZATION_ID"] = cls.organization_id
        cls._env = env
        rp = cls._invoke_cli(*_sp("routes list --output json"), timeout=30)[2]
        tp = cls._invoke_cli(*_sp("route-targets list --output json"), timeout=30)[2]
        ts = (tp.get("data") or {}).get("items", [])
        mids = {t.get("route_id") for t in ts if _vu.int_or_none(t.get("model_id"))}
        raw = (rp.get("data") or {}).get("items", [])
        rs = [r for r in raw if r.get("id") in mids and r.get("name")]
        rdy = [r["name"] for r in rs if int(r.get("ready_targets") or 0) > 0]
        fb = [r["name"] for r in rs if int(r.get("targets") or 0) > 0]
        cls.route_name = _eg("GPUSTACK_LIVE_ROUTE") or (rdy or fb or [None])[0]

    @classmethod
    def _invoke_cli(cls, *args: Any, **kw: Any) -> tuple[list[str], Any, dict]:
        sa = [str(a) for a in args]
        rw = (
            sa[:1] == ["capabilities"]
            or ":".join(sa[:3]) in _RO3
            or (len(sa) >= 2 and sa[1] in _RO)
        )
        _eg("GPUSTACK_LIVE_READONLY") == "1" and not rw and _sk("Readonly mode.")
        m = [cls.python, "-B", "-m", "gpustack_ctl"]
        cmd = (m if kw.get("mod") else list(cls.cli_command)) + sa
        rk = {"cwd": ROOT, "env": cls._env, "text": True, "capture_output": True}
        rk |= {"input": kw.get("stdin_text"), "timeout": kw.get("timeout")}
        res = subprocess.run(cmd, **rk)
        return cmd, res, json.loads(res.stdout)

    def _r(self, line: str, *extra: Any, retries: int = 2, **kw: Any) -> dict:
        args, st = [*line.split(), *extra], kw.get("stdin_text")
        can_r = bool(args) and (
            args[0] == "capabilities" or (len(args) >= 2 and args[1] in _RV)
        )
        for att in range((retries if can_r else 0) + 1):
            cmd, res, pl = self._invoke_cli(*args, stdin_text=st)
            if res.returncode == 0 and pl.get("ok") is True:
                return pl["data"]
            es = pl.get("errors")
            e0 = es[0] if isinstance(es, list) and es else {}
            d = e0 if isinstance(e0, dict) else {}
            code, hay = d.get("code"), json.dumps(d.get("details") or {}).lower()
            api = code == "api_error" and any(n in hay for n in _RM)
            if not (can_r and (code == "remote_unavailable" or api)):
                self.fail(f"{cmd}: {res.stderr or pl}")
            att < retries and time.sleep(1.0)
        _sk(f"GPUStack unavailable for {line}")

    def _rn(self) -> str:
        return self.route_name or _sk("Set GPUSTACK_LIVE_ROUTE.")

    def _req_local(self) -> str:
        lp = _eg("GPUSTACK_LIVE_LOCAL_PATH_MODEL")
        lp or self.skipTest("Set GPUSTACK_LIVE_LOCAL_PATH_MODEL.")
        if lp.strip().lower() != "auto":
            return lp
        cands = []
        for i in self._r("models files --ready-only --limit 200")["items"]:
            if isinstance(i, dict) and _mo.model_file_ready(i):
                p = _mo.absolute_model_file_path(i)
                p and cands.append((_vu.int_or_none(i.get("size")) or 10**18, p))
        return min(cands)[1] if cands else _sk("No ready local_path model.")

    def _plan_cmd(self, src: str, mdl: str, cid: str | None = None) -> tuple[Any, ...]:
        cs = _eg("GPUSTACK_LIVE_CLUSTER")
        if not cs or not cs.isdigit():
            raise AssertionError("Set GPUSTACK_LIVE_CLUSTER.")
        be = _eg(f"GPUSTACK_LIVE_{src.upper()}_BACKEND") or _eg("GPUSTACK_LIVE_BACKEND")
        bk = ("--backend", be) if be else ()
        if cid:
            return (f"deploy plan --candidate-id {cid}", *bk, "--cluster-id", cs)
        return (f"deploy plan --source {src} --model", mdl, *bk, "--cluster-id", cs)

    def _dp(self, src: str, key: str) -> None:
        d = self._r(*self._plan_cmd(src, _eg(key, _QM) or ""))
        self.assertEqual(d["requested"]["source"], src)

    def _da(self, src: str, mdl: str, resolve: bool = False) -> None:
        _eg("GPUSTACK_LIVE_RUN_DEPLOY_APPLY") == "1" or _sk("Need APPLY=1.")
        cid = None
        if resolve:
            mdl = _eg(mdl, _QM) or ""
            cs = self._r(f"models resolve {mdl} --sources {src}")["candidates"]
            m_ok = (c for c in cs if (c.get("source"), c.get("model")) == (src, mdl))
            cid = (next(m_ok, None) or {}).get("candidate_id")
        plan = self._r(*self._plan_cmd(src, mdl, cid))
        self.assertEqual(plan["status"], "ready")
        wt = float(_eg("GPUSTACK_LIVE_WAIT_TIMEOUT") or 600)
        wi = float(_eg("GPUSTACK_LIVE_WAIT_INTERVAL") or 2)

        def inv(*a: Any, stdin_text: str | None = None) -> tuple[int, dict]:
            kw_i = {"stdin_text": stdin_text, "timeout": wt + 60, "mod": True}
            _, r, pl = self._invoke_cli(*a, "--output", "json", **kw_i)
            return r.returncode, pl

        ev = _eg("GPUSTACK_ACCEPTANCE_EVIDENCE_FILE")
        env = {"server_url": self.public_base, "organization_id": self.organization_id}
        kw = {"source": src, "environment": env, "observe_build": current_build}
        kw |= {"wait_timeout": wt, "wait_interval": wi}
        kw["run_id"] = _eg("GPUSTACK_ACCEPTANCE_RUN_ID")
        rep = run_acceptance(inv, plan, **kw, evidence_path=Path(ev) if ev else None)
        self.assertTrue(rep["passed"], json.dumps(rep))

    def test_access_show(self) -> None:
        d = self._r(f"access show --route {self._rn()}")
        self.assertEqual(d["access"]["access_url"], f"{self.public_base}/v1")

    def test_models_status(self) -> None:
        rn = self._rn()
        rs = self._r(f"models status --route {rn}")["routes"]
        self.assertTrue(any(r.get("route_name") == rn for r in rs))

    def test_models_logs(self) -> None:
        rn = self._rn()
        cnt = self._r(f"models status --route {rn}")["instance_summary"]["count"]
        int(cnt) <= 0 and self.skipTest("No instances.")
        lg = self._r(f"models logs --route {rn} --tail 5")["logs"]
        self.assertGreaterEqual(lg["line_count"], 1)

    def test_catalog_cluster_scoped_specs_capability(self) -> None:
        cs = _eg("GPUSTACK_LIVE_CLUSTER") or ""
        cs.isdigit() or _sk("Set GPUSTACK_LIVE_CLUSTER.")
        jd = json.dumps
        for ms in self._r("models catalog")["items"]:
            msid = isinstance(ms, dict) and _vu.int_or_none(ms.get("id"))
            if not msid:
                continue
            bc = f"models catalog --id {msid}"
            un = self._r(bc)["items"]
            imp = self._r(f"{bc} --cluster-id 2147483647")["items"]
            im = {jd(x, sort_keys=True) for x in imp if isinstance(x, dict)}
            for x in un:
                gf = x.get("gpu_filters") if isinstance(x, dict) else None
                ok_g = isinstance(gf, dict) and any(gf.values())
                if ok_g and jd(x, sort_keys=True) not in im:
                    cid = f"catalog:{msid}"
                    d = self._r(f"deploy plan --candidate-id {cid} --cluster-id {cs}")
                    self.assertEqual(d["requested"]["source"], "catalog")
                    return
        _sk("No Catalog model set proved cluster filtering.")

    def test_deploy_plan_huggingface(self) -> None:
        self._dp("huggingface", "GPUSTACK_LIVE_HF_MODEL")

    def test_deploy_plan_modelscope(self) -> None:
        self._dp("modelscope", "GPUSTACK_LIVE_MODELSCOPE_MODEL")

    def test_deploy_plan_local_path(self) -> None:
        d = self._r(*self._plan_cmd("local_path", (lp := self._req_local())))
        self.assertEqual(d["requested"]["model"], lp)

    def test_readiness_environment_has_ready_route(self) -> None:
        st = self._r(f"models status --route {self._rn()}").get("lifecycle_state")
        st != "ready" and _sk(f"Route not ready: {st}")

    def test_access_create_scoped_key_and_cleanup(self) -> None:
        _eg("GPUSTACK_LIVE_RUN_SCOPED_KEY") == "1" or _sk("Need SCOPED_KEY=1.")
        kn = f"gpustackctl-live-smoke-{int(time.time())}"
        ac = f"access create --yes --route {self._rn()} --key-name {kn}"
        d = self._r(f"{ac} --expires-in 120")
        self._r(f"api-keys delete --id {d['api_key']['id']} --yes", retries=0)

    def test_isolated_route_key_lifecycle(self) -> None:
        _eg("GPUSTACK_LIVE_RUN_ROUTE_KEY") == "1" or _sk("Need ROUTE_KEY=1.")
        ev = _eg("GPUSTACK_LIVE_CONTROL_EVIDENCE_FILE") or _sk("Need EVIDENCE_FILE.")
        nm = f"gpustackctl-case-{os.urandom(8).hex()}"
        rt = self._r(f"routes create --name {nm} --yes")["resource"]
        try:
            k1 = f"api-keys create --name {nm} --scope inference "
            ak = self._r(f"{k1}--allowed-model-name {nm} --yes")["resource"]
            self._r(f"api-keys delete --id {ak['id']} --yes")
        finally:
            self._r(f"routes delete --id {rt['id']} --yes")
        doc = {"name": nm, "passed": True, "residual_resources": []}
        save_evidence(Path(ev), doc, create=True)

    def test_deploy_apply_huggingface_and_cleanup(self) -> None:
        self._da("huggingface", "GPUSTACK_LIVE_HF_MODEL", True)

    def test_deploy_apply_modelscope_and_cleanup(self) -> None:
        self._da("modelscope", "GPUSTACK_LIVE_MODELSCOPE_MODEL", True)

    def test_deploy_apply_local_path_and_cleanup(self) -> None:
        self._da("local_path", self._req_local())

    def test_deploy_apply_rechecks_original_plan_and_cleanup(self) -> None:
        _eg("GPUSTACK_LIVE_RUN_DEPLOY_APPLY") == "1" or _sk("Need APPLY=1.")
        m, js = _eg("GPUSTACK_LIVE_MODELSCOPE_MODEL", _QM) or "", json.dumps
        plan, mid = self._r(*self._plan_cmd("modelscope", m)), None
        try:
            app = self._r("deploy apply --plan-file - --confirm", stdin_text=js(plan))
            mid = app["model"]["id"]
            got = (app["plan_hash"], app["verification"]["configuration"])
            self.assertEqual(got, (plan["plan_hash"], "matched"))
        finally:
            mid is not None and self._r(f"models delete --yes --id {mid}")


if __name__ == "__main__":
    unittest.main()
