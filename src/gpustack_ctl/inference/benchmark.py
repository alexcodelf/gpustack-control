"""Bounded inference benchmarks and repeated route-attributed trials."""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, perf_counter
from typing import Any

from .. import __version__
from ..clients.gpustack_adapter import adapt_client
from ..core import errors as _er
from ..core.file_input import read_record_or_stdin_bytes
from ..core.value_utils import derive_inference_api_base
from ..models import configuration_identity as _ci
from ..models import configuration_snapshot as _cs
from ..resources import route_management as _rm
from ..runtime import instance_rollout as _ir
from ..runtime import operation_records as _or
from ..runtime import runtime_evidence as _re
from . import inference_execution as _ie

D = dict[str, Any]
BENCHMARK_RESULT_VERSION = "v1"
MAX_ITERATIONS, MAX_CONCURRENCY, MAX_WARMUP = 10_000, 256, 100
MAX_REQUESTS, MAX_PROMPTS_BYTES = 10_000, 8_000_000
_LIMS = {"max_response_bytes": 2_000_000, "max_line_bytes": 262_144}
_K_WL = "dataset_digest iterations concurrency warmup max_tokens timeout_seconds"
_K_CNT = "planned sent succeeded failed cancelled warmup_sent"
_K_ER = "inference_request_failed inference_service_error"
_K_PK = "ttft_seconds generation_ttft_seconds final_text_present reasoning_present"
_WL_KEYS, _CNT_KEYS = tuple(_K_WL.split()), tuple(_K_CNT.split())
_ERR_REASONS, _P_KEYS = frozenset(_K_ER.split()), tuple(_K_PK.split())
_ID_KS = ("model_id", "route_id", "cluster_id")
_MS_1 = "ttft_seconds:ttft_seconds:seconds generation_ttft_seconds:generation_ttft_seconds:seconds"
_MS_2 = "latency_seconds:latency_seconds:seconds request_output_tokens_per_second:output_rate_tokens_per_second:tokens/second"
_M_SPECS = tuple(tuple(p.split(":")) for p in f"{_MS_1} {_MS_2}".split())
_CMP0 = {"comparable": None, "attribution": "route_only"}
_CMP0["reason"] = "requires_matching_environment_configuration_and_load"
_BVS = "current_instance_startup_logs"
_ENV0: D = {"backend_version": None, "server_version": None}
_ENV0 |= {"background_load": "unknown", "backend_version_source": _BVS}
_ENV0["backend_build_identity"] = "unknown"
_REP0: D = {"trial_success": False, "attribution": "inconclusive"}
_REP0 |= {"inference_requests": 0, "remote_consumption_unknown": False}
_SCOPE2 = {"latency": "successful_requests_only"}
_SCOPE2["success_rate"] = "all_measurement_requests"
_VER_RE = re.compile(r"v?[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.+-]+)?")
_E1 = (KeyError, TypeError, ValueError)
_TR_EXCS = (*_E1, AttributeError, OverflowError, _er.CLIError)


_TR_S = "snapshot plan receipt rollout_file trials trial_seconds cache_policy allow_sample_failures on_progress"
_TR_OPT_RM = frozenset(_TR_S.split())


def _req(ok: bool) -> None:
    if not ok:
        raise ValueError


def _prompts_digest(prompts):
    return hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest()


def _notify_progress(on_progress: Callable[[str], None] | None, message: str) -> None:
    if on_progress is not None:
        with suppress(Exception):
            on_progress(message)


def load_prompts_file(path: str) -> tuple[list[str], str]:
    """Load one non-empty UTF-8 prompt per line and return a dataset digest."""
    try:
        mp = MAX_PROMPTS_BYTES
        raw = read_record_or_stdin_bytes(path, allow_stdin=True, max_bytes=mp)
        content = raw.decode("utf-8")
    except (OSError, UnicodeError, ValueError, _er.CLIError):
        s0 = "Prompts must be piped UTF-8 stdin or a regular UTF-8 file of at most 8000000 bytes;"
        det = {"path": path, "reason": "prompts_input_invalid"}
        m = f"{s0} links and special files are not accepted."
        raise _er.ValidationError(m, details=det) from None
    if not (prompts := [ln.strip() for ln in content.splitlines() if ln.strip()]):
        m = "Benchmark prompts file must contain at least one non-empty line."
        raise _er.ValidationError(m)
    return prompts, _prompts_digest(prompts)


def run_benchmark(client, **o):
    """Run a bounded benchmark while keeping unsent work cancelable."""
    rn, key, prompts = o["route_name"], o["api_key"], o["prompts"]
    it, conc, wm = o.get("iterations", 1), o.get("concurrency", 1), o.get("warmup", 0)
    mt, ts = o.get("max_tokens", 32), o.get("timeout_seconds", 30.0)
    md, on_prog = o.get("max_duration_seconds", 300.0), o.get("on_progress")
    bv, bad_s, bad_i, bad_t = _ie._bv, _ie._bad_str, _ie._bad_int, _ie._bad_timeout
    try:
        bv(bad_s(key), "Benchmark requires a non-empty restricted inference key.")
        bad_p = not prompts or any(bad_s(p) for p in prompts)
        bv(bad_p, "Benchmark prompts must contain at least one non-empty prompt.")
        b0 = ("iterations", it, 1, MAX_ITERATIONS)
        b1 = ("concurrency", conc, 1, MAX_CONCURRENCY)
        for k, v, lo, hi in (b0, b1, ("warmup", wm, 0, MAX_WARMUP)):
            m_b = f"Benchmark {k} must be between {lo} and {hi}."
            bv(bad_i(v, lo, hi), m_b, **{k: v})
        m_mt = "Benchmark max tokens must be a positive integer."
        bv(bad_i(mt, 1), m_mt, max_tokens=mt)
        over = it * len(prompts) + wm > MAX_REQUESTS
        bv(over, f"Benchmark allows at most {MAX_REQUESTS} requests including warmup.")
        tl_m = "Benchmark time limits must be finite and between 0 and 86400 seconds."
        bv(bad_t(ts), tl_m, option="timeout_seconds")
        bv(bad_t(md), tl_m, option="max_duration_seconds")
        rb, lb = _ie.response_limits(o.get("max_response_bytes"))
        run_started, dl = perf_counter(), monotonic() + md
        ar = (client, rn, key, dl, _rm.resolve_route_identity)
        erid = o.get("expected_route_id")
        dm = "Benchmark route changed; no inference was sent."
        ri_x = _ie.prepare_route(*ar, erid, "benchmark", dm, "benchmark_route_drift")
        key, cred_ev, route, ri, warnings, raw_eff = ri_x
        _rm.ensure_chat_completions_route_category(route, ri, operation="benchmark")
        _ie.check_route_ready(route, ri, op_label="benchmark")
        adapter = adapt_client(client)
        _notify_progress(on_prog, f"Inspecting route {ri['requested_route']}")
        dep_before = _observe_deployments(adapter, ri["route_id"], deadline=dl)
        ep = f"{derive_inference_api_base(o['management_base_url'])}/chat/completions"
    except _er.CLIError as exc:
        exc.details.update(request_count=0, remote_consumption_unknown=False)
        raise
    planned = it * len(prompts)

    def _payloads(count):
        b = {"model": raw_eff, "max_tokens": mt, "stream": True, "temperature": 0}
        b["stream_options"] = {"include_usage": True}
        ms = [[{"role": "user", "content": p}] for p in prompts]
        return [{**b, "messages": ms[i % len(ms)]} for i in range(count)]

    async def _measure():
        rk = {"endpoint": ep, "api_key": key, "deadline": dl, "max_bytes": rb}
        rk |= {"max_line_bytes": lb, "stop_event": o.get("stop_event")}
        run = _ie.InferenceRun(client, **rk, allow_reasoning_only=True)
        warm, meas, el, to_d = [], [], 0.0, {"timeout_seconds": ts}
        try:
            async with run:
                if wm > 0:
                    m_w = f"Warmup {wm} {'sample' if wm == 1 else 'samples'}"
                    _notify_progress(on_prog, m_w)
                    warm = await run.execute(_payloads(wm), concurrency=1, **to_d)
                uw = "iteration" if it == 1 else "iterations"
                ur = "request" if planned == 1 else "requests"
                m_b = f"Benchmarking {it} {uw} ({planned} {ur}, concurrency={conc})"
                _notify_progress(on_prog, m_b)
                exec_cb = (
                    (
                        lambda done, tot: _notify_progress(
                            on_prog, f"Benchmarking {done}/{tot} completed"
                        )
                    )
                    if on_prog is not None and planned > 1
                    else None
                )
                t0 = perf_counter()
                meas = await run.execute(
                    _payloads(planned), concurrency=conc, **to_d, on_progress=exec_cb
                )
                el = perf_counter() - t0
        except _er.CLIError as exc:
            if exc.code != "inference_cleanup_failed":
                raise
            run.stop_reason = "cleanup_failed"
        _pr = _project_samples
        return _pr(warm, "warmup"), _pr(meas, "measurement"), el, run.stop_reason

    warm_res, measured, elapsed, stop_rsn = _ie.run_sync(_measure)
    sent = sum(s["sent"] for s in measured)
    bkw = {"route_identity": ri, "endpoint": ep, "prompts": prompts, "sent": sent}
    bkw |= {"dataset_digest": o.get("dataset_digest"), "iterations": it}
    bkw |= {"concurrency": conc, "warmup": wm, "max_tokens": mt}
    bkw |= {"timeout_seconds": ts, "planned": planned, "cancelled": planned - sent}
    bkw |= {"elapsed_seconds": elapsed, "samples": measured, "warmup_results": warm_res}
    res = _build_result(**bkw, interrupted=stop_rsn == "user_interrupted")
    res["load"] |= {"max_duration_seconds": md, "max_response_bytes": rb}
    res["load"]["max_line_bytes"] = lb
    _notify_progress(on_prog, "Verifying deployment configuration")
    dep_after = _observe_deployments(adapter, ri["route_id"], deadline=dl)
    cmp = res["comparison"]
    if not (dep_before["observed"] and dep_after["observed"]):
        cmp["configuration_unchanged"] = None
    elif dep_before != dep_after:
        rsn_d = "deployment_changed_during_measurement"
        cmp.update(configuration_unchanged=False, comparable=False, reason=rsn_d)
    elif all(m["configuration_complete"] for m in dep_before["models"]):
        cmp["configuration_unchanged"] = True
    else:
        rsn_i = "configuration_comparison_incomplete"
        cmp.update(configuration_unchanged=None, reason=rsn_i)
    tr, all_s = stop_rsn or "completed", [*measured, *warm_res]
    unk = any(s["execution"]["remote_consumption_unknown"] for s in all_s)
    vers = {"cli": __version__, "server": None, "backend": None}
    res |= {"credential_evidence": cred_ev, "termination_reason": tr, "versions": vers}
    dur = perf_counter() - run_started
    res["run_duration_seconds"], res["remote_consumption_unknown"] = dur, unk
    res["deployments"] = {"before": dep_before, "after": dep_after}
    ok = tr == "completed" and res["counts"]["succeeded"] == planned
    ok = ok and all(s.get("success") for s in warm_res)
    rs_f = "failed" if res["counts"]["succeeded"] == 0 else "partial"
    st = "succeeded" if ok else ("aborted" if tr != "completed" else rs_f)
    res.update(benchmark_success=ok, run_status=st)
    if trunc := res["counts"]["truncated"]:
        w = f"{trunc} measurement sample(s) ended with finish_reason=length. Check final_text_present separately; request success does not prove a complete answer."
        warnings.append({"code": "benchmark_samples_truncated", "message": w})
    return res, warnings


def _obs(dl, fn):
    return _ie.observe_with_deadline(dl, fn)


def _uar(msg, rsn, **det):
    return _er.UserActionRequiredError(msg, details={"reason": rsn, **det})


def _observe_deployments(adapter, route_id, *, deadline):
    try:
        rcs = _ci.read_configuration_schema
        schema = _obs(deadline, lambda: rcs(adapter, force=True))
        kw = {"resource_name": "route targets", "paginate": True}
        kw["params"] = {"route_id": route_id}
        li, gi = adapter.list_items_json, adapter.get_item_json
        raw_t = _obs(deadline, lambda: li("model_route_targets", **kw))
        tgts, models = [t for t in raw_t if t.get("route_id") == route_id], []
        mids = sorted({t["model_id"] for t in tgts if type(t.get("model_id")) is int})
        for mid in mids:
            m = _obs(deadline, lambda x=mid: gi("models", x, resource_name="model"))
            if m.get("id") != mid:
                m_id = "Model observation did not match the requested identity."
                raise _er.ValidationError(m_id)
            rev, _g = _ci.configuration_revision(m, schema=schema), m.get
            rsns, mf = rev["missing_field_reasons"], rev["missing_fields"]
            miss = [f for f in mf if rsns.get(f) != "preserved_current"]
            sfp = schema["fingerprint"] if schema else None
            na = rev.get("not_applicable_fields", [])
            ks = ("cluster_id", "backend", "backend_version", "organization_id")
            rec = {"model_id": mid, **{k: m.get(k) for k in ks}}
            rec |= {"configuration_hash": rev["hash"], "configuration_schema": sfp}
            rec |= {"configuration_complete": not miss, "not_applicable_fields": na}
            models.append(rec | {"missing_configuration_fields": miss})
        tks = ("id", "model_id", "weight", "fallback_status_codes")
        rt_tgts = [{k: t.get(k) for k in tks} for t in tgts]
        rt_tgts.sort(key=lambda t: str(t["id"]))
        obs_ok = bool(tgts) and bool(models)
        return {"observed": obs_ok, "models": models, "targets": rt_tgts}
    except _er.CLIError as exc:
        return {"observed": False, "models": [], "targets": [], "error_code": exc.code}


def save_benchmark_result(result: D, path: str) -> str:
    """Write a private, versioned result without overwriting an existing file."""
    with _or.reserve_result_file(path, create_parents=True) as stream:
        _or.write_result_document(stream, result, evidence=result)
    return str(Path(path).expanduser())


def _project_samples(samples, phase):
    out = []
    for idx, s in enumerate(samples):
        p, lat = s["result"] or {}, s["latency_seconds"]
        tk = _ie.completion_tokens(p.get("usage")) if s["success"] else None
        rate = tk / lat if tk is not None and lat else None
        item = dict(ordinal=idx, phase=phase, sent=s["sent"], execution=s["execution"])
        item |= dict(success=s["success"], latency_seconds=lat, output_tokens=tk)
        item["output_rate_tokens_per_second"] = rate
        item |= {k: p.get(k) for k in _P_KEYS}
        if s["error"] is not None:
            cs = {"reason": "cancelled_before_send"}
            item["error"] = _classify_exception(s["error"]) if s["sent"] else cs
        else:
            item.update(http_status=p["http_status"], finish_reason=p["finish_reason"])
        out.append(item)
    return out


def _build_result(**kw):
    samples, warmup_results = kw["samples"], kw["warmup_results"]
    prompts, sent, el = kw["prompts"], kw["sent"], kw["elapsed_seconds"]
    succ = [s for s in samples if s.get("success")]
    fail = [s for s in samples if s.get("sent") and not s.get("success")]

    def _vals(key, fn=float):
        return [fn(s[key]) for s in succ if s.get(key) is not None]

    tks = _vals("output_tokens", int)
    tot_tk = sum(tks) if succ and len(tks) == len(succ) else None
    trunc = sum(s.get("finish_reason") == "length" for s in succ)
    dig = kw["dataset_digest"] or _prompts_digest(prompts)
    ld = {f: kw[f] for f in _WL_KEYS}
    ld |= {"dataset_digest": dig, "prompt_count": len(prompts), "temperature": 0}
    ws = sum(s["sent"] for s in warmup_results)
    cnts = {"planned": kw["planned"], "sent": sent, "succeeded": len(succ)}
    cnts |= {"failed": len(fail), "cancelled": kw["cancelled"]}
    cnts |= {"warmup_sent": ws, "truncated": trunc}
    mts = {dst: _summary(_vals(src), unit=u) for dst, src, u in _M_SPECS}
    rate = tot_tk / el if tot_tk is not None and el > 0 else None
    tok_s = _summary([float(v) for v in tks], unit="tokens")
    tok_s = tok_s if len(tks) == len(succ) else None
    sr, tr = len(succ) / sent if sent else None, trunc / len(succ) if succ else None
    mts |= {"success_rate": sr, "truncation_rate": tr}
    mts |= {"concurrency": kw["concurrency"], "measurement_window_seconds": el}
    mts |= {"gpu_telemetry": None, "overall_output_tokens_per_second": rate}
    mts["output_tokens_per_request"] = tok_s
    grp: dict[str, int] = {}
    for s in fail:
        e = s.get("error")
        rsn_e = e.get("reason", "unknown") if isinstance(e, dict) else "unknown"
        grp[rsn_e] = grp.get(rsn_e, 0) + 1
    errs = [{"reason": r, "count": c} for r, c in sorted(grp.items())]
    rv, uid = BENCHMARK_RESULT_VERSION, str(uuid.uuid4())
    out = {"result_version": rv, "benchmark_id": uid}
    out |= {"created_at": datetime.now(UTC).isoformat()}
    out |= {"route": kw["route_identity"], "endpoint": kw["endpoint"]}
    out |= {"load": ld, "counts": cnts, "metrics": mts, "errors": errs}
    out |= {"warmup_samples": warmup_results}
    out["samples"] = sorted(samples, key=lambda s: s["ordinal"])
    return out | {"interrupted": kw["interrupted"], "comparison": dict(_CMP0)}


def _summary(values, *, unit="seconds"):
    if not values:
        return None
    o = sorted(values)

    def pct(f):
        if len(o) == 1:
            return o[0]
        pos, lo = (len(o) - 1) * f, int((len(o) - 1) * f)
        return o[lo] + (o[min(lo + 1, len(o) - 1)] - o[lo]) * (pos - lo)

    res = dict(count=len(o), unit=unit, percentile_method="linear_interpolation")
    return res | dict(p50=pct(0.50), p90=pct(0.90), p99=pct(0.99))


def _classify_exception(error):
    if isinstance(error, _er.APIError):
        tr = "timeout_or_transport_failure"
        rsn = _ie.classify_api_reason(error, timeout_reason=tr)
        sc = error.details.get("status_code")
        d = {"reason": rsn, "code": error.code, "status_code": sc}
        return d | _ie.response_validation_details(error.details)
    if isinstance(error, (_er.UserActionRequiredError, KeyboardInterrupt)):
        return {"reason": "interrupted"}
    return {"reason": "unexpected_error", "exception_type": type(error).__name__}


def _server_version(client, deadline):
    now = datetime.now(UTC).isoformat()
    ev: D = {"source": "openapi.info.version", "status": "unknown", "observed_at": now}
    ev["server_version"] = None
    try:
        dl = min(deadline, time.monotonic() + 2.0)
        doc = _obs(dl, lambda: adapt_client(client).get_openapi_json(refresh=True))
    except _er.CLIError as exc:
        return ev | {"reason": exc.code}
    info = doc.get("info") if isinstance(doc, dict) else None
    ver = info.get("version") if isinstance(info, dict) else None
    ok_i = isinstance(info, dict) and info.get("title") == "GPUStack"
    if ok_i and isinstance(ver, str) and len(ver) <= 96 and _VER_RE.fullmatch(ver):
        ev.update(status="observed", server_version=ver)
    return ev


def trial_outcomes(report: dict) -> D:
    """Aggregate known measurement outcomes; warmup is accounted separately."""
    cs = [t["benchmark"]["counts"] for t in report["trials"]]
    pl = sum(c["planned"] for c in cs)
    ok, fl = sum(c["succeeded"] for c in cs), sum(c["failed"] for c in cs)
    sr = ok / pl if pl else None
    return {"planned": pl, "succeeded": ok, "failed": fl, "success_rate": sr}


def _samps_ok(samps, exp_n, ph, mixed):
    if not isinstance(samps, list) or len(samps) != exp_n:
        return False
    for i, s in enumerate(samps):
        if type(s.get("success")) is not bool or s.get("sent") is not True:
            return False
        bad_o = type(s.get("ordinal")) is not int or s["ordinal"] != i
        if bad_o or s.get("phase") != ph:
            return False
        e = s.get("error")
        bad_e = not isinstance(e, dict) or e.get("reason") not in _ERR_REASONS
        if not s["success"] and (not mixed or ph == "warmup" or bad_e):
            return False
    return True


def complete_trial_evidence(report: Any) -> bool:
    """Require the per-trial chain, not only a top-level success flag."""

    def _ints(d, *ks):
        return isinstance(d, dict) and all(type(d.get(k)) is int for k in ks)

    try:
        r, rem, sro = report, _re.runtime_evidence_matches, _re.same_runtime_observation
        rvs = {"trials-v1", "trials-v2"}
        _req(isinstance(r, dict) and r.get("result_version") in rvs)
        mixed = r["result_version"] == "trials-v2"
        t_r = r.get("attribution_reason") == "truncated_samples_only"
        trunc_only = (attr := r.get("attribution")) == "inconclusive" and t_r
        rev, ident, wl = r["configuration_revision"], r["identity"], r["workload"]
        trials, env = r["trials"], r["environment"]
        legacy, lims = "response_limits" not in r, r.get("response_limits", _LIMS)
        ok_top = r.get("measurement_valid") if mixed else r.get("trial_success")
        _req(ok_top is True and (attr == "verified_single_target" or trunc_only))
        _req(r.get("remote_consumption_unknown") is False)
        _req(_ci.compare_configuration_revisions(rev, rev)["status"] == "matched")
        _req(all(isinstance(x, dict) for x in (ident, wl, env, lims)))
        _req(isinstance(trials, list) and type(wl.get("trials")) is int)
        _req(2 <= len(trials) == wl["trials"] <= 10)
        _req(_ints(ident, *_ID_KS) and isinstance(ident.get("server_url"), str))
        _req(len(ident.get("target_ids", [])) == 1)
        _req(_ints(lims, *_LIMS) and all(lims[k] > 0 for k in _LIMS))
        reqs, prev = 0, None
        for idx, tr in enumerate(trials):
            bef, aft, bm = tr["runtime_before"], tr["runtime_after"], tr["benchmark"]
            ld, cnt = bm["load"], bm["counts"]
            pl = ld["prompt_count"] * wl["iterations"]
            _req(tr["ordinal"] == idx and rem(bef, identity=ident, revision=rev))
            _req(rem(aft, identity=ident, revision=rev) and sro(bef, aft))
            _req(prev is None or sro(bef, prev))
            _req(isinstance(bef.get("instances"), list) and bool(bef["instances"]))
            rt_ok = bm["route"]["route_id"] == ident["route_id"]
            _req(bm["result_version"] == "v1" and rt_ok)
            rcu_ok = bm["remote_consumption_unknown"] is False
            cfg_ok = bm["comparison"].get("configuration_unchanged") is True
            _req(rcu_ok and cfg_ok and bm["termination_reason"] == "completed")
            _req(mixed or bm["benchmark_success"])
            if legacy:
                _req(not any(k in ld for k in _LIMS))
            else:
                _req(all(type(ld.get(k)) is int and ld[k] == lims[k] for k in _LIMS))
            _req(all(ld[k] == wl[k] for k in _WL_KEYS))
            _req(type(ld["prompt_count"]) is int and ld["prompt_count"] > 0)
            _req(_ints(cnt, *_CNT_KEYS) and 0 < pl == cnt["planned"] == cnt["sent"])
            cs, cf = cnt["succeeded"], cnt["failed"]
            _req(cnt["sent"] == cs + cf and min(cs, cf) >= 0 and cnt["cancelled"] == 0)
            _req((mixed or cf == 0) and cnt["warmup_sent"] == wl["warmup"])
            _req(_samps_ok(bm["samples"], pl, "measurement", mixed))
            _req(_samps_ok(bm["warmup_samples"], wl["warmup"], "warmup", mixed))
            _req(sum(s["success"] for s in bm["samples"]) == cs)
            _req(bm["benchmark_success"] is (cf == 0))
            if trunc_only:
                trc, bs, ln = cnt.get("truncated"), bm["samples"], "length"
                n_tr = sum(s["success"] and s.get("finish_reason") == ln for s in bs)
                _req(cs > 0 and type(trc) is int and trc == cs == n_tr)
            if "environment_before" in tr or "environment_after" in tr:
                eb, ea = tr.get("environment_before"), tr.get("environment_after")
                _req(isinstance(eb, dict) and isinstance(ea, dict))
                sv = "server_version"
                _req(eb.get(sv) == ea.get(sv) == env.get(sv))
            prev = aft
            reqs += cnt["sent"] + cnt["warmup_sent"]
        if mixed:
            _req(r.get("outcomes") == trial_outcomes(r))
            all_b = all(t["benchmark"]["benchmark_success"] for t in trials)
            _req(r.get("trial_success") is all_b)
        return type(r["inference_requests"]) is int and r["inference_requests"] == reqs
    except _TR_EXCS:
        return False


def run_trials(client, **o):
    """Run repeated route-attributed benchmark trials with pre/post runtime proof."""
    g = o.get
    sn, pln, rcpt, rf = g("snapshot"), g("plan"), g("receipt"), g("rollout_file")
    trials, ts = g("trials", 2), g("trial_seconds", 30.0)
    cp, asf = g("cache_policy", "uncontrolled"), g("allow_sample_failures", False)
    on_progress = g("on_progress")
    options = {k: v for k, v in o.items() if k not in _TR_OPT_RM}
    bv = _ie._bv
    bv(_ie._bad_int(trials, 2, 10), "Trials must be an integer between 2 and 10.")
    bad_t = _ie._bad_timeout
    ts_bad = bad_t(ts, lo=0.01, strict_lo=False)
    ts_bad = ts_bad or bad_t(options["max_duration_seconds"], lo=0.01, strict_lo=False)
    bv(ts_bad, "Trial time limits must be finite and between 0.01 and 86400 seconds.")
    bad_pol = cp != "uncontrolled" or (sn is None) == (pln is None)
    m_pol = "Trials require exactly one snapshot or correlated runtime plan; cache policy is uncontrolled."
    bv(bad_pol, m_pol)
    rb, lb = _ie.response_limits(options.get("max_response_bytes"))
    if sn is not None:
        _cs.validate_snapshot(sn)
        if not sn["restoration_complete"]:
            raise _er.ValidationError("Trial snapshot is incomplete.")
        ident, rev = sn["identity"], sn["configuration_revision"]
    else:
        chk = _ir.correlate_receipt(client, pln, rcpt)
        ident, rev = chk["target_identity"], chk["configuration_after_revision"]
    rns = (ident.get("route_name"), ident.get("effective_name"))
    if options["route_name"] not in rns:
        raise _er.ValidationError("Trial route does not match its evidence.")
    started, deadline = (t0 := time.monotonic()), t0 + options["max_duration_seconds"]
    cfg, wl = rev["configuration"], {k: options[k] for k in _WL_KEYS}
    wl |= {"trials": trials, "trial_seconds": ts, "cache_policy": cp}
    rv = "trials-v2" if asf else "trials-v1"
    pid, phash = (pln.get("plan_id"), pln.get("plan_hash")) if pln else (None, None)
    rep: D = dict(_REP0, result_version=rv, trial_id=str(uuid.uuid4()), trials=[])
    rep |= {"created_at": datetime.now(UTC).isoformat(), "identity": ident}
    rep |= {"configuration_revision": rev, "workload": wl, "source_plan_id": pid}
    rep["source_plan_hash"] = phash
    rep["response_limits"] = {"max_response_bytes": rb, "max_line_bytes": lb}
    rep["environment"] = dict(_ENV0, backend=cfg.get("backend"))
    rep["environment"]["configured_backend_version"] = cfg.get("backend_version")
    rsn0 = ["background_load_uncontrolled", "cache_state_uncontrolled"]
    rep["comparison"] = {"status": "inconclusive", "reasons": rsn0}
    if asf:
        rep |= {"measurement_valid": False, "metric_scope": dict(_SCOPE2)}
    env, cmp_d, warnings = rep["environment"], rep["comparison"], []
    md_s = options["max_duration_seconds"]
    if trials * ts > md_s:
        m_cap = (
            f"Requested trial budget ({trials} * {ts:g}s = {trials * ts:g}s) exceeds "
            f"--max-duration ({md_s:g}s); the outer deadline limits total runtime."
        )
        warnings.append(
            {
                "code": "trial_budget_exceeds_max_duration",
                "message": m_cap,
                "details": {
                    "trials": trials,
                    "trial_seconds": ts,
                    "max_duration_seconds": md_s,
                    "requested_trial_budget_seconds": trials * ts,
                },
            }
        )

    def check_step(prev_rt, prev_env, drift_msg):
        if pln is not None:
            kw_v = {"path": rf, "plan": pln, "applied_result": rcpt}
            rt = _ir.verify_runtime_configuration(client, **kw_v, deadline=deadline)
        else:
            kw_o = {"identity": ident, "revision": rev, "deadline": deadline}
            rt = _ir.observe_current_runtime(client, **kw_o)
        ev = _server_version(client, deadline)
        rsns = cmp_d["reasons"]
        if not rep["trials"] and prev_rt is None:
            env["server_version"] = ev["server_version"]
            vs = [i.get("backend_version_evidence", {}) for i in rt["instances"]]
            ok_v = vs and all(v.get("status") == "observed" for v in vs)
            obs = {v.get("version") for v in vs} if ok_v else set()
            is_gen = rt.get("scope") == "configuration_and_instance_generation"
            if len(obs) == 1 and None not in obs:
                env["backend_version"] = obs.pop()
                if is_gen:
                    srcs = {
                        v.get("source") for v in vs if isinstance(v.get("source"), str)
                    }
                    env["backend_version_source"] = (
                        srcs.pop() if len(srcs) == 1 else "instance_metadata"
                    )
            else:
                if is_gen:
                    env["backend_version_source"] = "instance_metadata"
                rsns.append("backend_version_unobserved_or_mixed")
        if ev["status"] == "unknown" and "server_version_unobserved" not in rsns:
            rsns.append("server_version_unobserved")
        if prev_rt is not None and prev_env is not None:
            if prev_env["server_version"] != ev["server_version"]:
                ok_b = prev_env["status"] == ev["status"] == "observed"
                tu = "trial_environment_unverifiable"
                rsn = "trial_environment_drift" if ok_b else tu
                m = "Server version evidence changed during the trial set; paid samples were retained."
                raise _uar(m, rsn)
            if not _re.same_runtime_observation(rt, prev_rt):
                raise _uar(drift_msg, "trial_runtime_drift")
        return rt, ev

    in_prog = False
    try:
        for idx in range(trials):
            tn, pt = idx + 1, rep["trials"][-1] if rep["trials"] else None
            _notify_progress(on_progress, f"Trial {tn}/{trials}: observing runtime")
            pr = pt["runtime_after"] if pt else None
            pe = pt["environment_after"] if pt else None
            bef, env_bef = check_step(pr, pe, "Runtime changed between trials.")
            if (rem := deadline - time.monotonic()) <= 0:
                raise _uar("Trial budget exhausted.", "trial_deadline")
            in_prog = True
            _notify_progress(on_progress, f"Trial {tn}/{trials}: measuring runtime")
            opts = {**options, "expected_route_id": ident["route_id"]}
            opts["max_duration_seconds"] = min(ts, rem)

            def _cb(msg, n=tn):
                _notify_progress(on_progress, f"Trial {n}/{trials}: {msg}")

            cb = _cb if on_progress else None
            res, notes = run_benchmark(client, **opts, on_progress=cb)
            warnings.extend(notes)
            in_prog = False
            cnt = res["counts"]
            rep["inference_requests"] += cnt["sent"] + cnt["warmup_sent"]
            rep["remote_consumption_unknown"] |= res["remote_consumption_unknown"]
            entry = {"ordinal": idx, "runtime_before": bef, "runtime_after": None}
            entry |= {"environment_before": env_bef, "environment_after": None}
            entry["benchmark"] = res
            rep["trials"].append(entry)
            m_pv = f"Trial {tn}/{trials}: verifying post-trial runtime"
            _notify_progress(on_progress, m_pv)
            dm_r = "Runtime changed during measurement."
            aft, env_aft = check_step(bef, env_bef, dm_r)
            entry["runtime_after"], entry["environment_after"] = aft, env_aft
            ok1 = (asf or res["benchmark_success"]) and cnt["cancelled"] == 0
            ok_t = res["termination_reason"] == "completed"
            ok2 = cnt["sent"] == cnt["planned"] and ok_t
            ok3 = res["comparison"].get("configuration_unchanged") is True
            ok4 = not res["remote_consumption_unknown"]
            ok_w = all(s["success"] for s in res["warmup_samples"])
            if not (ok1 and ok2 and ok3 and ok4 and ok_w):
                m = "Measurement did not retain complete successful evidence."
                raise _uar(m, "trial_measurement_incomplete")
        ts_list = rep["trials"]
        rep["trial_success"] = all(t["benchmark"]["benchmark_success"] for t in ts_list)
        cs = [t["benchmark"]["counts"] for t in ts_list]
        if ts_list and all(0 < c["succeeded"] == c["truncated"] for c in cs):
            rep["attribution"] = "inconclusive"
            rep["attribution_reason"] = "truncated_samples_only"
        else:
            rep["attribution"] = "verified_single_target"
        if asf:
            rep.update(measurement_valid=True, outcomes=trial_outcomes(rep))
            if not complete_trial_evidence(rep):
                rep["measurement_valid"] = False
                m = "Measurement evidence is incomplete or inconsistent."
                raise _uar(m, "trial_measurement_incomplete")
    except _er.CLIError as exc:
        if in_prog:
            rc, unk = _ie.err_req_info(exc.details)
            rep["inference_requests"] += rc
            rep["remote_consumption_unknown"] |= unk
        rep["reason"] = exc.details.get("reason", exc.code)
        cmp_d["reasons"].append(rep["reason"])
        rep["elapsed_seconds"] = time.monotonic() - started
        exc.data = rep
        if warnings:
            exc.warnings = [*warnings, *(w for w in exc.warnings if w not in warnings)]
        raise
    rep["elapsed_seconds"] = time.monotonic() - started
    return rep, warnings
