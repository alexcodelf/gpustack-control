"""Unit tests for inference execution, SSE parsing, smoke, and benchmarking."""

from __future__ import annotations

import asyncio
import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from gpustack_ctl.core.errors import APIError as _A
from gpustack_ctl.core.errors import CLIError as _C
from gpustack_ctl.core.errors import DependencyError as _D
from gpustack_ctl.core.errors import UserActionRequiredError as _U
from gpustack_ctl.core.errors import ValidationError as _V
from gpustack_ctl.deploy import deployment_change as dc
from gpustack_ctl.inference import benchmark as bm
from gpustack_ctl.inference import inference_execution as ie
from gpustack_ctl.inference import inference_smoke as ismk
from gpustack_ctl.models import configuration_snapshot as cs
from gpustack_ctl.models import model_observation as mo

from . import fakes as _f

_LV1 = "INFO 2026-09-20 00:00:00 [api_server.py:1] non-default args: {'max_model_len': 131072, 'kv_cache_dtype': 'fp8'}\n"
_LV2 = "INFO 2026-09-20 00:00:01 [llm_engine.py:2] Initializing a V1 LLM engine (v0.11.0) with config: max_seq_len=131072, kv_cache_dtype=fp8, enforce_eager=False, speculative_config=None\n"
_LOG_V = _LV1 + _LV2


def _svc(*, category: str = "llm") -> _f.FakeGPUStackService:
    s = _f.FakeGPUStackService()
    s.routes[7]["categories"] = [category]
    s.routes[7]["owner_principal_id"] = 1
    up = dict(
        local_path="/models/demo", cluster_id=1, backend="vllm", owner_principal_id=1
    )
    s.models[10].update(up | {"categories": [category]})
    s.clusters[1]["owner_principal_id"] = 1
    s.api_keys[402] = _f.make_api_key(
        id=402, name="inf", scope=["inference"], allowed_model_names=["demo"]
    )
    s.logs_by_instance[20] = _LOG_V

    def _chat(req: httpx.Request) -> httpx.Response:
        if json.loads(req.content or b"{}").get("stream"):
            s0 = 'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}],"usage":{"completion_tokens":1}}\n\n'
            return httpx.Response(200, text=s0 + "data: [DONE]\n\n")
        msg = {"message": {"content": "OK"}, "finish_reason": "stop"}
        return httpx.Response(
            200, json={"choices": [msg], "usage": {"completion_tokens": 1}}
        )

    s.status_overrides[("POST", "/v1/chat/completions")] = _chat
    return s


def _fail(exc: type[Any], fn: object, *a: object, **kw: object) -> Any:
    with pytest.raises(exc) as ei:
        fn(*a, **kw)  # type: ignore[operator]
    return ei.value


def _smk(s: _f.FakeGPUStackService, **kw: Any) -> Any:
    dk = dict(route_name="demo", management_base_url=s.base_url, api_key="inf")
    return ismk.run_inference_smoke(s.client, **(dk | kw))


def _ic(s: _f.FakeGPUStackService, cmd: str, stdin_text: str = "inf-secret\n") -> tuple:
    args = [*cmd.split(), "--output", "json"]
    c, _, _, p = _f.invoke_cli(args, service=s, stdin_text=stdin_text)
    return c, p


def test_parse_response_protocols_and_errors() -> None:
    ms_d = dict(choice="a", confidence=0.8, probabilities={"a": 0.8})
    msg = dict(message={"content": "hi"}, finish_reason="stop")
    cases = (
        ("chat_completions", {"choices": [msg]}, "hi"),
        ("embeddings", {"data": [{"embedding": [0.1, 0.2]}]}, "embedding_dim=2"),
        ("rerank", {"results": [{"index": 0, "relevance_score": 0.9}]}, "top_index=0"),
        ("decision", {"answers": {"model_selection": ms_d}}, "choice=a"),
    )
    for proto, pl, exp in cases:
        resp = SimpleNamespace(status_code=200, json=lambda p=pl: p)
        out = ie.parse_response(resp, stream=False, protocol=proto)
        assert out["http_status"] == 200 and exp in out["content"]
    for bad in (
        {"choices": []},
        {"choices": [{"message": {}, "finish_reason": "stop"}]},
    ):
        r_b = SimpleNamespace(status_code=200, json=lambda b=bad: b)
        _fail(_A, ie.parse_response, r_b, stream=False)


def test_stream_parser_ttft_reasoning_and_byte_limits() -> None:
    p = ie.StreamResponseParser(status=200, started=0.0, allow_reasoning_only=True)
    p.feed(b'\xef\xbb\xbfdata: {"choices":[{"delta":{"reasoning":"think"}}]}\r\n\r\n')
    d_len = (
        b'data: {"choices":[{"delta":{},"finish_reason":"length"}],'
        b'"usage":{"completion_tokens":3}}\n'
    )
    p.feed(d_len + b"data: [DONE]\n\n")
    done = p.finish()
    assert done["reasoning_present"] and done["finish_reason"] == "length"
    p_tok = ie.StreamResponseParser(status=200, started=0.0)
    d_ok = b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n'
    p_tok.feed(d_ok + b"data: [DONE]\n")
    tok_res = p_tok.finish()
    assert tok_res["content"] == "OK" and tok_res["ttft_seconds"] is not None
    p_cap = ie.StreamResponseParser(status=200, max_bytes=64, max_line_bytes=12)
    le = _fail(_A, p_cap.feed, b"data: 0123456789abc\n")
    assert ie.response_validation_details(le.details)["limit_kind"] == "sse_line_bytes"
    p_b = ie.StreamResponseParser(status=200, max_bytes=8)
    assert _fail(_A, p_b.feed, b"0123456789").details["limit_kind"] == "response_bytes"
    _fail(_A, ie.StreamResponseParser(status=200).feed, b"data: {bad json\n")
    assert ie.response_limits(2048) == (2048, 2048)

    async def _in_loop() -> None:
        _fail(_D, ie.run_sync, lambda: asyncio.sleep(0))

    asyncio.run(_in_loop())
    dl_e = _fail(_A, ie.observe_with_deadline, 0.0, lambda: None)
    assert dl_e.details["reason"] == "total_deadline_exceeded"
    for sc, cd, tr in (
        (401, "api_error", "authentication_failed"),
        (404, "api_error", "route_or_model_not_found"),
        (502, "api_error", "inference_service_error"),
        (None, "remote_unavailable", "to_rsn"),
        (400, "api_error", "inference_request_failed"),
    ):
        err = _A("e", code=cd, details={"status_code": sc})
        assert ie.classify_api_reason(err, timeout_reason="to_rsn") == tr
    svc = _svc()
    rb = dict(id=8, name="x", effective_name="", identity_verified=False)

    def _pr_bad(rn: str, fn: Any, eid: int | None) -> None:
        _fail(_U, ie.prepare_route, svc.client, rn, "k", 9e9, fn, eid, "s", "d", "r")

    _pr_bad("demo", lambda _c, _r, _b: ({"id": 99}, []), 7)
    _pr_bad("x", lambda _c, _r, _b: (rb, []), None)
    for rt_r in ({"ready_targets": None}, {"ready_targets": 0}):
        _fail(
            _U,
            ie.check_route_ready,
            rt_r,
            {"requested_route": "demo"},
            op_label="smoke",
            include_cmd=True,
        )
    assert ie._text_reason(123, None) == "invalid_text_type"
    assert ie._text_reason("  ", None) == "empty_text"
    assert ie._text_reason("ok", 1) == "invalid_finish_reason"

    def _bad_json() -> object:
        raise ValueError()

    ns = SimpleNamespace
    for raw_r in (
        ns(status_code=200, json=_bad_json),
        ns(status_code=200, json=lambda: [1]),
    ):
        _fail(_A, ie.parse_response, raw_r, stream=False)
    st_ev = threading.Event()
    st_ev.set()
    sr = ns(iter_lines=lambda: [b"data: {}\n"])
    _fail(_U, ie.parse_stream_response, sr, status=200, stop_event=st_ev)
    _fail(_A, ie.parse_stream_response, sr, status=200, deadline=0.0)

    def _ki_lines() -> object:
        raise KeyboardInterrupt()

    _fail(_U, ie.parse_stream_response, ns(iter_lines=_ki_lines), status=200)

    def _to_exc(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("to", request=req)

    async def _run_edge_cases() -> None:
        ep = f"{svc.base_url}/v1/chat/completions"
        irun = ie.InferenceRun(svc.client, endpoint=ep, api_key="k", deadline=9e9)
        with pytest.raises(RuntimeError):
            await irun.execute([{"model": "demo"}], concurrency=1, timeout_seconds=5.0)
        ov_cases = (
            (httpx.Response(422, json={"error": "bad"}), False),
            (httpx.Response(500, json={"error": "err"}), True),
            (httpx.Response(200, text="x", headers={"Content-Encoding": "gzip"}), True),
            (httpx.Response(200, content=b"x" * 200), True),
            (_to_exc, True),
        )
        for ov, exp_unk in ov_cases:
            s2 = _svc()
            s2.status_overrides[("POST", "/v1/chat/completions")] = ov
            ep2 = f"{s2.base_url}/v1/chat/completions"
            kw2 = dict(endpoint=ep2, api_key="k", deadline=9e9, max_bytes=32)
            async with ie.InferenceRun(s2.client, **kw2) as r2:
                smps = await r2.execute(
                    [{"model": "demo", "stream": False}],
                    concurrency=1,
                    timeout_seconds=5.0,
                )
            assert not smps[0]["success"]
            assert smps[0]["error"].details["remote_consumption_unknown"] is exp_unk
        kw_s = dict(endpoint=ep, api_key="k", deadline=9e9, stop_event=st_ev)
        async with ie.InferenceRun(svc.client, **kw_s) as r_st:
            smps_st = await r_st.execute(
                [{"model": "demo"}], concurrency=1, timeout_seconds=5.0
            )
        assert not smps_st[0]["success"] and r_st.stop_reason == "user_interrupted"

    asyncio.run(_run_edge_cases())


def test_smoke_across_protocols_validation_and_keys() -> None:
    ms_d = dict(choice="demo", confidence=0.9, probabilities={"demo": 0.9})
    msg = dict(message={"content": "OK"}, finish_reason="stop")
    cases = (
        ("llm", "/v1/chat/completions", {"choices": [msg]}, "chat_completions"),
        ("embedding", "/v1/embeddings", {"data": [{"embedding": [0.1]}]}, "embeddings"),
        (
            "reranker",
            "/v1/rerank",
            {"results": [{"index": 0, "relevance_score": 0.9}]},
            "rerank",
        ),
        (
            "decision",
            "/v1/systemone",
            {"answers": {"model_selection": ms_d}},
            "decision",
        ),
    )
    for cat, path, rj, proto in cases:
        s = _svc(category=cat)
        s.status_overrides[("POST", path)] = httpx.Response(200, json=rj)
        res = _smk(s, stream=False)[0]
        assert res["smoke_success"] and res["protocol"] == proto
        assert res["request_count"] == 1
        if proto != "chat_completions":
            _fail(_V, _smk, s, stream=True)
    s = _svc()
    res = _smk(s, stream=True)[0]
    assert (
        res["smoke_success"] and res["stream"] and res["response_content_length"] == 2
    )
    for bad in ({"api_key": ""}, {"max_tokens": 0}, {"timeout_seconds": 0}):
        _fail(_V, _smk, s, **bad)
    s.routes[7]["categories"] = ["image"]
    _fail(_V, _smk, s)
    assert ismk.load_inference_key(env={"GPUSTACK_INFERENCE_API_KEY": "k1"}) == (
        "k1",
        "environment",
    )
    _fail(_V, ismk.load_inference_key, env={})
    assert ismk._route_cats({"raw": {"categories": ["llm"]}}) == ["llm"]
    for ex, exp_cd in (
        (KeyboardInterrupt(), None),
        (_A("down", code="remote_unavailable"), "inference_smoke_failed"),
        (ValueError("bad"), "inference_smoke_failed"),
    ):
        se = _fail(
            _C, ismk._raise_smoke_err, ex, {"route_id": 7}, "https://inf/v1", 0.1
        )
        if exp_cd:
            assert se.code == exp_cd


def test_benchmark_route_only_trials_and_cli(tmp_path: Path) -> None:
    s = _svc()
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("Prompt 1\nPrompt 2\n")
    prompts, dig = bm.load_prompts_file(str(pfile))
    assert len(prompts) == 2 and len(dig) == 64
    ep_file = tmp_path / "empty.txt"
    ep_file.write_text("\n  \n")
    _fail(_V, bm.load_prompts_file, str(tmp_path / "missing.txt"))
    _fail(_V, bm.load_prompts_file, str(ep_file))
    msgs: list[str] = []
    bm_kw = dict(
        route_name="demo", management_base_url=s.base_url, api_key="inf-secret"
    )
    bm_kw |= dict(prompts=prompts, dataset_digest=dig, iterations=2, concurrency=2)
    bm_kw |= dict(
        warmup=1, max_tokens=16, on_progress=msgs.append, stop_event=threading.Event()
    )
    res = bm.run_benchmark(s.client, **bm_kw)[0]
    assert res["benchmark_success"] and res["counts"]["sent"] == 4
    assert res["counts"]["warmup_sent"] == 1
    assert res["comparison"]["configuration_unchanged"] is True and msgs
    for bad_bm in ({"api_key": ""}, {"prompts": []}, {"iterations": 0}):
        _fail(_V, bm.run_benchmark, s.client, **(bm_kw | bad_bm))
    saved = bm.save_benchmark_result(res, str(tmp_path / "bm.json"))
    assert Path(saved).is_file()
    sp = tmp_path / "snap.json"
    skw = dict(
        route_name="demo", model_id=None, server_url=s.base_url, organization_id=None
    )
    snap = cs.create_snapshot(s.client, **skw, path=sp)[0]["snapshot"]

    def _trials(sv: _f.FakeGPUStackService, **kw: Any) -> dict:
        tk = dict(
            route_name="demo", management_base_url=sv.base_url, api_key="inf-secret"
        )
        tk |= dict(prompts=prompts, dataset_digest=dig, trials=2, trial_seconds=5.0)
        tk |= dict(iterations=1, concurrency=1, warmup=0, max_tokens=16)
        tk |= dict(timeout_seconds=5.0, max_duration_seconds=30.0)
        return bm.run_trials(sv.client, **(tk | kw))[0]

    t_res = _trials(s, snapshot=snap)
    assert t_res["trial_success"] and len(t_res["trials"]) == 2
    assert (
        bm.complete_trial_evidence(t_res) and bm.trial_outcomes(t_res)["succeeded"] == 4
    )
    tk_b = dict(snapshot=snap, route_name="demo", management_base_url=s.base_url)
    tk_b |= dict(api_key="k", prompts=prompts, trials=1, max_duration_seconds=30.0)
    _fail(_V, bm.run_trials, s.client, **tk_b)
    assert _ic(s, "models smoke --route demo --stream --api-key-stdin")[1]["data"][
        "smoke_success"
    ]
    rf1, rf2 = tmp_path / "b1.json", tmp_path / "b2.json"
    b1 = f"models benchmark --route demo -f {pfile} --iterations 1"
    c, p = _ic(s, f"{b1} --result-file {rf1} --api-key-stdin")
    assert c == 0 and p["data"]["benchmark_success"] and rf1.is_file()
    b2 = (
        f"models benchmark --snapshot-file {sp} --trials 2 --require-success -f {pfile}"
    )
    c, p = _ic(s, f"{b2} --result-file {rf2} --api-key-stdin")
    assert c == 0 and p["data"]["trial_success"] and rf2.is_file()
    st0 = 'data: {"choices":[{"delta":{"content":"tr"},"finish_reason":"length"}],"usage":{"completion_tokens":1}}\n\n'
    s.status_overrides[("POST", "/v1/chat/completions")] = httpx.Response(
        200, text=st0 + "data: [DONE]\n\n"
    )
    tr_trunc = _trials(s, snapshot=snap, allow_sample_failures=True)
    assert tr_trunc["attribution_reason"] == "truncated_samples_only"
    assert bm.complete_trial_evidence(tr_trunc)
    svc_p = _svc()
    chg = {"backend_parameters": ["--max-model-len=131072", "--kv-cache-dtype=fp8"]}
    cp_k = dict(
        selector=mo.ModelSelector(model_id=10),
        changes=chg,
        server_url=svc_p.base_url,
        organization_id=None,
    )
    cplan = dc.build_model_change_plan(svc_p.client, **cp_k)[0]
    crcpt = dc.apply_model_change_plan(
        svc_p.client, plan=cplan, confirmed=True, expected_url=svc_p.base_url
    )[0]
    svc_p.logs_by_instance[20] = _LOG_V
    assert (
        _trials(svc_p, plan=cplan, receipt=crcpt)["source_plan_id"] == cplan["plan_id"]
    )
    ep_c = ("POST", "/v1/chat/completions")
    s.status_overrides[ep_c] = httpx.Response(500, json={"error": "err"})
    rf3 = tmp_path / "b3.json"
    b3 = f"models benchmark --route demo -f {pfile} --iterations 1 --require-success"
    c, _ = _ic(s, f"{b3} --progress plain --result-file {rf3} --api-key-stdin")
    assert c != 0 and rf3.is_file()
    for bad_bm in (
        f"models benchmark --result-file {rf1}",
        "models benchmark",
        "models benchmark --route demo --allow-sample-failures",
        f"models benchmark --snapshot-file {sp} --trials 1",
        "models benchmark --route demo --trials 2",
    ):
        assert _ic(s, bad_bm, stdin_text="")[0] != 0


def test_reasoning_only_smoke_and_benchmark_ceilings() -> None:
    s = _svc()

    def _reasoning_chat(req: httpx.Request) -> httpx.Response:
        if json.loads(req.content or b"{}").get("stream"):
            c0 = 'data: {"choices":[{"delta":{"reasoning_content":"step 1"}}]}\n\n'
            c1 = 'data: {"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"completion_tokens":12}}\n\n'
            return httpx.Response(200, text=f"{c0}{c1}data: [DONE]\n\n")
        msg = {
            "message": {"content": "", "reasoning_content": "step 1"},
            "finish_reason": "length",
        }
        return httpx.Response(
            200, json={"choices": [msg], "usage": {"completion_tokens": 12}}
        )

    s.status_overrides[("POST", "/v1/chat/completions")] = _reasoning_chat
    r_ns, _ = _smk(s, max_tokens=1024, stream=False)
    assert r_ns["smoke_success"] and r_ns["reasoning_present"]
    assert not r_ns["final_text_present"] and r_ns["finish_reason"] == "length"
    r_st, _ = _smk(s, max_tokens=1024, stream=True)
    assert r_st["smoke_success"] and r_st["reasoning_present"]
    assert not r_st["final_text_present"] and r_st["finish_reason"] == "length"
    err = _fail(_A, _smk, s, max_tokens=1024, stream=False, allow_reasoning_only=False)
    assert err.details["remote_error"]["validation_reason"] == "empty_text"

    assert (bm.MAX_ITERATIONS, bm.MAX_CONCURRENCY, bm.MAX_REQUESTS) == (
        10_000,
        256,
        10_000,
    )
    assert not ie._bad_timeout(7200) and ie._bad_timeout(86401)
    s_fast = _svc()
    res_big, _ = bm.run_benchmark(
        s_fast.client,
        route_name="demo",
        management_base_url=s_fast.base_url,
        api_key="inf-secret",
        prompts=["hi"],
        dataset_digest="sha256:" + "a" * 64,
        iterations=2000,
        concurrency=64,
        warmup=0,
        max_tokens=16,
        timeout_seconds=7200.0,
        max_duration_seconds=7200.0,
    )
    assert res_big["benchmark_success"] and res_big["counts"]["sent"] == 2000


def test_load_inference_key_precedence_and_profile_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli_f = tmp_path / "cli.key"
    env_f = tmp_path / "env.key"
    prof_f = tmp_path / "prof.key"
    for fp, val in ((cli_f, "k-cli"), (env_f, "k-env-file"), (prof_f, "k-prof")):
        fp.write_text(f"{val}\n", encoding="utf-8")
        fp.chmod(0o600)

    # Strict 5-level precedence; management GPUSTACK_API_KEY never selected
    env_full = {
        "GPUSTACK_API_KEY": "k-mgmt-never",
        "GPUSTACK_INFERENCE_API_KEY": "k-env-val",
        "GPUSTACK_INFERENCE_API_KEY_FILE": str(env_f),
    }
    monkeypatch.setattr(
        "sys.stdin",
        SimpleNamespace(
            isatty=lambda: False, buffer=SimpleNamespace(read=lambda _n: b"k-stdin\n")
        ),
    )
    assert ismk.load_inference_key(
        use_stdin=True,
        key_file=str(cli_f),
        profile_key_file=str(prof_f),
        env=env_full,
    ) == ("k-stdin", "stdin")
    assert ismk.load_inference_key(
        key_file=str(cli_f), profile_key_file=str(prof_f), env=env_full
    ) == ("k-cli", "file")
    assert ismk.load_inference_key(profile_key_file=str(prof_f), env=env_full) == (
        "k-env-file",
        "env_file",
    )
    assert ismk.load_inference_key(
        profile_key_file=str(prof_f),
        env={"GPUSTACK_INFERENCE_API_KEY": "k-env-val"},
    ) == ("k-env-val", "environment")
    assert ismk.load_inference_key(
        profile_key_file=str(prof_f), env={"GPUSTACK_API_KEY": "k-mgmt-never"}
    ) == ("k-prof", "profile_file")
    _fail(_V, ismk.load_inference_key, env={"GPUSTACK_API_KEY": "k-mgmt-never"})

    # End-to-end profile inference_api_key_file reuse in CLI models smoke
    s = _svc()
    seen_auth: list[str | None] = []
    orig_chat = s.status_overrides[("POST", "/v1/chat/completions")]

    def _capture_auth(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("authorization"))
        return orig_chat(req)

    s.status_overrides[("POST", "/v1/chat/completions")] = _capture_auth
    st = _f.make_settings(
        url=s.base_url,
        api_key="mgmt-secret",
        gpustack_inference_api_key_file=str(prof_f),
    )
    c, _, _, p = _f.invoke_cli(
        ["models", "smoke", "--route", "demo", "--output", "json"],
        settings=st,
        service=s,
    )
    assert c == 0 and p["data"]["credential_source"] == "profile_file"
    assert seen_auth == ["Bearer k-prof"]

    # Bad permissions on profile_key_file fails safely when smoke tries to read it
    prof_f.chmod(0o644)
    c_bad, _, _, _ = _f.invoke_cli(
        ["models", "smoke", "--route", "demo", "--output", "json"],
        settings=st,
        service=s,
    )
    assert c_bad != 0
    prof_f.chmod(0o600)


def test_run_trials_budget_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = _svc()
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("Prompt 1\n", encoding="utf-8")
    prompts, dig = bm.load_prompts_file(str(pfile))
    sp = tmp_path / "snap.json"
    cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        path=sp,
    )
    snap = cs.load_snapshot(sp)

    base_kw = dict(
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=5.0,
        snapshot=snap,
    )

    _, ok_warns = bm.run_trials(
        s.client, **base_kw, trials=2, trial_seconds=5.0, max_duration_seconds=30.0
    )
    assert not any(
        w.get("code") == "trial_budget_exceeds_max_duration" for w in ok_warns
    )

    res_w, over_warns = bm.run_trials(
        s.client, **base_kw, trials=2, trial_seconds=20.0, max_duration_seconds=30.0
    )
    assert res_w["trial_success"] is True
    cap_w = [
        w for w in over_warns if w.get("code") == "trial_budget_exceeds_max_duration"
    ]
    assert len(cap_w) == 1
    assert cap_w[0]["details"]["requested_trial_budget_seconds"] == 40.0
    assert cap_w[0]["details"]["max_duration_seconds"] == 30.0

    # Warning is preserved on CLIError if the outer deadline fires
    fake_t = [0.0]
    monkeypatch.setattr(bm.time, "monotonic", lambda: fake_t[0])
    orig_sv = bm._server_version

    def _advancing_sv(client: Any, deadline: float) -> dict[str, Any]:
        res = orig_sv(client, deadline)
        fake_t[0] += 1.5
        return res

    monkeypatch.setattr(bm, "_server_version", _advancing_sv)
    err_to = _fail(
        _U,
        bm.run_trials,
        s.client,
        **base_kw,
        trials=2,
        trial_seconds=5.0,
        max_duration_seconds=1.0,
    )
    assert err_to.details["reason"] == "trial_deadline"
    assert any(
        w.get("code") == "trial_budget_exceeds_max_duration" for w in err_to.warnings
    )
    monkeypatch.undo()

    c_cli, p_cli = _ic(
        s,
        f"models benchmark --snapshot-file {sp} --trials 2 --trial-seconds 20 --max-duration 30 -f {pfile} --api-key-stdin",
    )
    assert c_cli == 0
    assert any(
        w.get("code") == "trial_budget_exceeds_max_duration" for w in p_cli["warnings"]
    )


def test_benchmark_plan_and_receipt_aliases(tmp_path: Path) -> None:
    # Alias parity (--plan-file / --receipt-file) wired in commands/models.py
    from gpustack_ctl.core.file_input import write_private_file_atomic

    s = _svc()
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("Prompt 1\n", encoding="utf-8")
    chg = {"backend_parameters": ["--max-model-len=131072", "--kv-cache-dtype=fp8"]}
    cplan = dc.build_model_change_plan(
        s.client,
        selector=mo.ModelSelector(model_id=10),
        changes=chg,
        server_url=s.base_url,
        organization_id=None,
    )[0]
    crcpt = dc.apply_model_change_plan(
        s.client, plan=cplan, confirmed=True, expected_url=s.base_url
    )[0]
    pf, af, rf = tmp_path / "p.json", tmp_path / "a.json", tmp_path / "r.json"
    write_private_file_atomic(pf, json.dumps(cplan) + "\n", label="plan")
    write_private_file_atomic(af, json.dumps(crcpt) + "\n", label="apply")
    write_private_file_atomic(
        rf, json.dumps({**crcpt, "source_plan_file": str(pf)}) + "\n", label="rcpt"
    )
    c_al1, p_al1 = _ic(
        s,
        f"models benchmark -f {pfile} --plan-file {pf} --apply-result-file {af} --trials 2 --api-key-stdin",
    )
    assert c_al1 == 0 and p_al1["data"]["source_plan_id"] == cplan["plan_id"]
    c_al2, p_al2 = _ic(
        s,
        f"models benchmark -f {pfile} --receipt-file {rf} --trials 2 --api-key-stdin",
    )
    assert c_al2 == 0 and p_al2["data"]["source_plan_id"] == cplan["plan_id"]


def test_multi_backend_benchmark_trials_and_generation_attribution(
    tmp_path: Path,
) -> None:
    from gpustack_ctl.core.file_input import write_private_file_atomic

    pfile = tmp_path / "prompts.txt"
    pfile.write_text("Prompt 1\nPrompt 2\n", encoding="utf-8")

    # SGLang, ascend_mindie, and custom (with run_command) plan/receipt benchmark --trials
    cases = [
        (
            "sglang",
            "0.4.6",
            {"api_detected_backend_version": "0.4.6"},
            {"backend_parameters": ["--mem-fraction-static=0.88"]},
            "0.4.6",
            "instance.api_detected_backend_version",
        ),
        (
            "ascend_mindie",
            "2.1.0",
            {"backend_version": "2.1.0"},
            {"env": {"ATB_LLM_ENABLE_AUTO_TRANSPOSE": "1"}},
            "2.1.0",
            "instance.backend_version",
        ),
        (
            "custom",
            None,
            {},
            {"run_command": "python3 -m custom_srv --port {{port}}"},
            None,
            "instance_metadata",
        ),
    ]
    reports: dict[str, dict[str, Any]] = {}
    for bk, cfg_bv, inst_over, chg, exp_bv, exp_src in cases:
        sv = _svc()
        sv.models[10]["backend"] = bk
        sv.models[10]["backend_version"] = cfg_bv
        sv.instances[20].update(inst_over)
        sv.logs_by_instance[20] = f"{bk} started\n"
        plan = dc.build_model_change_plan(
            sv.client,
            selector=mo.ModelSelector(model_id=10),
            changes=chg,
            server_url=sv.base_url,
            organization_id=None,
        )[0]
        rcpt = dc.apply_model_change_plan(
            sv.client, plan=plan, confirmed=True, expected_url=sv.base_url
        )[0]
        pf = tmp_path / f"{bk}-plan.json"
        rf = tmp_path / f"{bk}-rcpt.json"
        write_private_file_atomic(pf, json.dumps(plan) + "\n", label="plan")
        write_private_file_atomic(
            rf, json.dumps({**rcpt, "source_plan_file": str(pf)}) + "\n", label="rcpt"
        )
        ro_f = tmp_path / f"{bk}-rollout.json"
        from gpustack_ctl.runtime import instance_rollout as ir

        ir.prepare_rollout(sv.client, plan=plan, applied_result=rcpt, path=str(ro_f))

        def _swap_trial(
            _r: httpx.Request, s_x=sv, ov=inst_over, b=bk
        ) -> httpx.Response:
            s_x.instances.clear()
            s_x.instances[21] = _f.make_instance(
                id=21, name="demo-inst-21", state="running", **ov
            )
            s_x.logs_by_instance[21] = f"{b} ready\n"
            return httpx.Response(204)

        sv.status_overrides[("DELETE", "/v2/model-instances/20")] = _swap_trial
        ir.execute_rollout(
            sv.client,
            path=str(ro_f),
            confirmed=True,
            allow_downtime=True,
            timeout_seconds=5.0,
            interval_seconds=0.01,
            inference_api_key="inf-secret",
        )

        c_t, p_t = _ic(
            sv,
            f"models benchmark -f {pfile} --receipt-file {rf} --rollout-file {ro_f} --trials 2 --api-key-stdin",
        )
        assert c_t == 0, (bk, p_t)
        rep = p_t["data"]
        reports[bk] = rep
        assert rep["trial_success"] is True
        assert rep["attribution"] == "verified_single_target"
        assert (
            rep["runtime_verification_scope"] == "configuration_and_instance_generation"
        )
        assert rep["environment"]["backend"] == bk
        assert rep["environment"]["backend_version"] == exp_bv
        assert rep["environment"]["backend_version_source"] == exp_src
        if exp_bv is None:
            assert "backend_version_unobserved_or_mixed" in rep["comparison"]["reasons"]
        rt0 = rep["trials"][0]["runtime_before"]
        assert rt0["status"] == "generation_verified"
        assert rt0["scope"] == "configuration_and_instance_generation"
        assert bm.complete_trial_evidence(rep) is True

    # Negative attribution checks on SGLang trial report
    sg_rep = reports["sglang"]
    bad_unv = json.loads(json.dumps(sg_rep))
    bad_unv["trials"][0]["runtime_before"]["unverified_runtime_fields"] = []
    assert bm.complete_trial_evidence(bad_unv) is False

    bad_status = json.loads(json.dumps(sg_rep))
    bad_status["trials"][0]["runtime_before"]["status"] = "matched"
    assert bm.complete_trial_evidence(bad_status) is False

    bad_chk = json.loads(json.dumps(sg_rep))
    bad_chk["trials"][0]["runtime_before"]["instances"][0]["checks"] = [
        {
            "field": "instance_state",
            "status": "generation_verified",
            "source": "current_instance_generation",
        }
    ]
    assert bm.complete_trial_evidence(bad_chk) is False

    bad_bve = json.loads(json.dumps(sg_rep))
    bad_bve["trials"][0]["runtime_before"]["instances"][0][
        "backend_version_evidence"
    ] = {
        "status": "mismatched",
        "source": "instance_metadata",
        "version": None,
        "build_identity": "unknown",
    }
    assert bm.complete_trial_evidence(bad_bve) is False

    # Contradictory backend_version on instance aborts run_trials before inference
    s_bad = _svc()
    s_bad.models[10]["backend"] = "sglang"
    s_bad.models[10]["backend_version"] = "0.4.6"
    s_bad.instances[20]["api_detected_backend_version"] = "0.4.5"
    sp_bad = tmp_path / "sg-bad-snap.json"
    snap_bad = cs.create_snapshot(
        s_bad.client,
        route_name="demo",
        model_id=None,
        server_url=s_bad.base_url,
        organization_id=None,
        path=sp_bad,
    )[0]["snapshot"]
    prompts, dig = bm.load_prompts_file(str(pfile))
    err_bv = _fail(
        _U,
        bm.run_trials,
        s_bad.client,
        snapshot=snap_bad,
        route_name="demo",
        management_base_url=s_bad.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        trials=2,
        trial_seconds=5.0,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=5.0,
        max_duration_seconds=30.0,
    )
    assert err_bv.details["reason"] == "runtime_configuration_mismatched"


def test_benchmark_deterministic_sampling_and_extra_body_propagation(
    tmp_path: Path,
) -> None:
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("Prompt A\nPrompt B\n", encoding="utf-8")
    prompts, dig = bm.load_prompts_file(str(pfile))

    def _capture_svc() -> tuple[_f.FakeGPUStackService, list[dict[str, Any]]]:
        sv = _svc()
        seen: list[dict[str, Any]] = []
        orig = sv.status_overrides[("POST", "/v1/chat/completions")]

        def _cap(req: httpx.Request) -> httpx.Response:
            seen.append(json.loads(req.content or b"{}"))
            return orig(req)

        sv.status_overrides[("POST", "/v1/chat/completions")] = _cap
        return sv, seen

    # 1. Backward compatibility when all 4 new controls are omitted
    s_def, seen_def = _capture_svc()
    sp_def = tmp_path / "snap-def.json"
    snap_def = cs.create_snapshot(
        s_def.client,
        route_name="demo",
        model_id=None,
        server_url=s_def.base_url,
        organization_id=None,
        path=sp_def,
    )[0]["snapshot"]
    r_def, _ = bm.run_benchmark(
        s_def.client,
        route_name="demo",
        management_base_url=s_def.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
    )
    assert len(seen_def) == 2
    for req_pl in seen_def:
        assert req_pl["temperature"] == 0 and type(req_pl["temperature"]) is int
        assert "top_p" not in req_pl and "seed" not in req_pl
    assert r_def["load"]["temperature"] == 0
    assert type(r_def["load"]["temperature"]) is int
    for k in ("top_p", "seed", "extra_body"):
        assert k not in r_def["load"]

    seen_def.clear()
    tr_def, _ = bm.run_trials(
        s_def.client,
        snapshot=snap_def,
        route_name="demo",
        management_base_url=s_def.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        trials=2,
        trial_seconds=5.0,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=5.0,
        max_duration_seconds=30.0,
    )
    assert tr_def["workload"]["temperature"] == 0
    assert type(tr_def["workload"]["temperature"]) is int
    for k in ("top_p", "seed", "extra_body"):
        assert k not in tr_def["workload"]
    assert bm.complete_trial_evidence(tr_def) is True

    # 2. Active sampling + extra_body propagation in Python API (including warmup)
    s_api, seen_api = _capture_svc()
    eb = {
        "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": True},
        "top_k": 20,
        "reference_url": "https://example.com/docs",
    }
    r_api, _ = bm.run_benchmark(
        s_api.client,
        route_name="demo",
        management_base_url=s_api.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        iterations=2,
        concurrency=2,
        warmup=1,
        max_tokens=16,
        temperature=0.6,
        top_p=0.95,
        seed=42,
        extra_body=eb,
    )
    assert len(seen_api) == 5
    for req_pl in seen_api:
        assert req_pl["temperature"] == 0.6
        assert req_pl["top_p"] == 0.95
        assert req_pl["seed"] == 42
        assert req_pl["chat_template_kwargs"] == {
            "enable_thinking": False,
            "preserve_thinking": True,
        }
        assert req_pl["top_k"] == 20
        assert req_pl["reference_url"] == "https://example.com/docs"
    assert r_api["load"]["temperature"] == 0.6
    assert r_api["load"]["top_p"] == 0.95
    assert r_api["load"]["seed"] == 42
    assert r_api["load"]["extra_body"] == eb

    # 3. CLI route-only & trials-v1 & trials-v2 propagation + boundary valid inputs
    s_cli, seen_cli = _capture_svc()
    sp_cli = tmp_path / "snap-cli.json"
    cs.create_snapshot(
        s_cli.client,
        route_name="demo",
        model_id=None,
        server_url=s_cli.base_url,
        organization_id=None,
        path=sp_cli,
    )
    rf_cli = tmp_path / "cli-sampling.json"
    eb_str = json.dumps(
        {
            "chat_template_kwargs": {"enable_thinking": False},
            "repetition_penalty": 1.05,
        }
    )
    c_bm, p_bm = _f.invoke_cli(
        [
            "models",
            "benchmark",
            "--route",
            "demo",
            "-f",
            str(pfile),
            "--iterations",
            "1",
            "--temperature",
            "0.25",
            "--top-p",
            "0.9",
            "--seed",
            "-7",
            "--extra-body-json",
            eb_str,
            "--result-file",
            str(rf_cli),
            "--api-key-stdin",
            "--output",
            "json",
        ],
        service=s_cli,
        stdin_text="inf-secret\n",
    )[0::3]
    assert c_bm == 0, p_bm
    assert len(seen_cli) == 2
    assert seen_cli[0]["temperature"] == 0.25
    assert seen_cli[0]["top_p"] == 0.9
    assert seen_cli[0]["seed"] == -7
    assert seen_cli[0]["repetition_penalty"] == 1.05
    assert p_bm["data"]["load"]["temperature"] == 0.25
    assert p_bm["data"]["load"]["top_p"] == 0.9
    assert p_bm["data"]["load"]["seed"] == -7
    assert p_bm["data"]["load"]["extra_body"]["repetition_penalty"] == 1.05
    assert rf_cli.is_file()

    seen_cli.clear()
    rf_tr = tmp_path / "cli-trials-sampling.json"
    c_tr, p_tr = _f.invoke_cli(
        [
            "models",
            "benchmark",
            "--snapshot-file",
            str(sp_cli),
            "--trials",
            "2",
            "-f",
            str(pfile),
            "--temperature",
            "0.0",
            "--top-p",
            "1.0",
            "--seed",
            str(-(2**63)),
            "--extra-body-json",
            "{}",
            "--result-file",
            str(rf_tr),
            "--api-key-stdin",
            "--output",
            "json",
        ],
        service=s_cli,
        stdin_text="inf-secret\n",
    )[0::3]
    assert c_tr == 0, p_tr
    tr_rep = p_tr["data"]
    assert tr_rep["workload"]["temperature"] == 0.0
    assert tr_rep["workload"]["top_p"] == 1.0
    assert tr_rep["workload"]["seed"] == -(2**63)
    assert tr_rep["workload"]["extra_body"] == {}
    assert bm.complete_trial_evidence(tr_rep) is True

    # Boundary valid values: temperature=2.0, seed=2**63-1, exact 16384-char extra_body_json
    pad = "a" * (bm.MAX_EXTRA_BODY_CHARS - len('{"note":""}'))
    exact_16k = f'{{"note":"{pad}"}}'
    assert len(exact_16k) == bm.MAX_EXTRA_BODY_CHARS
    r_max, _ = bm.run_benchmark(
        s_cli.client,
        route_name="demo",
        management_base_url=s_cli.base_url,
        api_key="inf-secret",
        prompts=prompts,
        temperature=2.0,
        top_p=1.0,
        seed=2**63 - 1,
        extra_body_json=exact_16k,
    )
    assert r_max["benchmark_success"] is True
    assert r_max["load"]["seed"] == 2**63 - 1

    # trials-v2 with sampling controls and truncated responses
    st_trunc = (
        'data: {"choices":[{"delta":{"content":"tr"},"finish_reason":"length"}],'
        '"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n'
    )
    s_cli.status_overrides[("POST", "/v1/chat/completions")] = httpx.Response(
        200, text=st_trunc
    )
    snap_cli = cs.load_snapshot(sp_cli)
    tr_v2, _ = bm.run_trials(
        s_cli.client,
        snapshot=snap_cli,
        route_name="demo",
        management_base_url=s_cli.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        trials=2,
        trial_seconds=5.0,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=5.0,
        max_duration_seconds=30.0,
        allow_sample_failures=True,
        temperature=0.5,
        top_p=0.85,
        seed=99,
        extra_body={"top_k": 40},
    )
    assert tr_v2["result_version"] == "trials-v2"
    assert tr_v2["workload"]["top_p"] == 0.85
    assert bm.complete_trial_evidence(tr_v2) is True


def test_benchmark_sampling_validation_rejects_invalid_and_unsafe_inputs(
    tmp_path: Path,
) -> None:
    s = _svc()
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("Prompt 1\n", encoding="utf-8")
    prompts, dig = bm.load_prompts_file(str(pfile))
    sp = tmp_path / "snap.json"
    snap = cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        path=sp,
    )[0]["snapshot"]
    s.calls.clear()

    base_bm = dict(
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
    )
    base_tr = dict(
        **base_bm,
        snapshot=snap,
        trials=2,
        trial_seconds=5.0,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=5.0,
        max_duration_seconds=30.0,
    )

    bad_cases: list[tuple[dict[str, Any], str | None]] = [
        ({"temperature": 10**400}, "invalid_temperature"),
        ({"top_p": 10**400}, "invalid_top_p"),
        ({"temperature": -0.01}, "invalid_temperature"),
        ({"temperature": 2.01}, "invalid_temperature"),
        ({"temperature": float("nan")}, "invalid_temperature"),
        ({"temperature": float("inf")}, "invalid_temperature"),
        ({"temperature": float("-inf")}, "invalid_temperature"),
        ({"temperature": True}, "invalid_temperature"),
        ({"temperature": False}, "invalid_temperature"),
        ({"temperature": "0.5"}, "invalid_temperature"),
        ({"top_p": 0}, "invalid_top_p"),
        ({"top_p": 0.0}, "invalid_top_p"),
        ({"top_p": -0.1}, "invalid_top_p"),
        ({"top_p": 1.01}, "invalid_top_p"),
        ({"top_p": float("nan")}, "invalid_top_p"),
        ({"top_p": float("inf")}, "invalid_top_p"),
        ({"top_p": True}, "invalid_top_p"),
        ({"top_p": "0.9"}, "invalid_top_p"),
        ({"seed": True}, "invalid_seed"),
        ({"seed": False}, "invalid_seed"),
        ({"seed": 1.0}, "invalid_seed"),
        ({"seed": "42"}, "invalid_seed"),
        ({"seed": -(2**63) - 1}, "invalid_seed"),
        ({"seed": 2**63}, "invalid_seed"),
        (
            {"extra_body_json": '{"note":"' + "a" * 16380 + '"}'},
            "extra_body_too_large",
        ),
        ({"extra_body_json": "{bad"}, "invalid_extra_body_json"),
        ({"extra_body_json": '{"a": 1, "a": 2}'}, "invalid_extra_body_json"),
        ({"extra_body_json": '{"x": {"k": 1, "k": 2}}'}, "invalid_extra_body_json"),
        ({"extra_body_json": '{"a": NaN}'}, "invalid_extra_body_json"),
        ({"extra_body_json": '{"a": Infinity}'}, "invalid_extra_body_json"),
        ({"extra_body_json": "[1, 2]"}, "invalid_extra_body_type"),
        ({"extra_body_json": "null"}, "invalid_extra_body_type"),
        ({"extra_body_json": "123"}, "invalid_extra_body_type"),
        ({"extra_body": ["x"]}, "invalid_extra_body_type"),
        ({"extra_body": {"a": {1: 2}}}, "invalid_extra_body_type"),
        ({"extra_body": {}, "extra_body_json": "{}"}, "conflicting_extra_body"),
        ({"extra_body": {"nested": {"v": float("nan")}}}, "unsafe_extra_body"),
        ({"extra_body": {"arr": [float("inf")]}}, "unsafe_extra_body"),
        ({"extra_body": {"authorization": "Bearer topsecret"}}, "unsafe_extra_body"),
        (
            {"extra_body": {"headers": {"Authorization": "Bearer topsecret"}}},
            "unsafe_extra_body",
        ),
        ({"extra_body": {"api_key": "sk-topsecret"}}, "unsafe_extra_body"),
        ({"extra_body": {"nested": {"secret": "topsecret"}}}, "unsafe_extra_body"),
        ({"extra_body": {"note": "Bearer topsecret"}}, "unsafe_extra_body"),
        ({"extra_body": {"note": "api_key=topsecret"}}, "unsafe_extra_body"),
        ({"extra_body": {"args": ["--api-key", "topsecret"]}}, "unsafe_extra_body"),
        ({"extra_body": {"nested": ["--token", "topsecret"]}}, "unsafe_extra_body"),
        (
            {"extra_body": {"nested": {"url": "https://user:topsecret@gpu.example"}}},
            "unsafe_extra_body",
        ),
    ]
    for rk in (
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "n",
        "best_of",
        "use_beam_search",
        "stream",
        "stream_options",
        "temperature",
        "top_p",
        "seed",
    ):
        bad_cases.append(({"extra_body": {rk: "x"}}, "reserved_extra_body_key"))

    for over, exp_rsn in bad_cases:
        e_bm = _fail(_V, bm.run_benchmark, s.client, **(base_bm | over))
        assert e_bm.details["request_count"] == 0
        assert e_bm.details["remote_consumption_unknown"] is False
        assert e_bm.details.get("reason") == exp_rsn
        assert "topsecret" not in str(e_bm) and "topsecret" not in json.dumps(
            e_bm.details
        )

        e_tr = _fail(_V, bm.run_trials, s.client, **(base_tr | over))
        assert e_tr.details["request_count"] == 0
        assert e_tr.details["remote_consumption_unknown"] is False
        assert e_tr.details.get("reason") == exp_rsn
        assert "topsecret" not in str(e_tr) and "topsecret" not in json.dumps(
            e_tr.details
        )

    e_ov = _fail(
        _V,
        bm.run_benchmark,
        s.client,
        **(base_bm | {"extra_body": {"seed": 1, "model": "x"}}),
    )
    assert e_ov.details == {
        "reason": "reserved_extra_body_key",
        "keys": ["model", "seed"],
        "request_count": 0,
        "remote_consumption_unknown": False,
    }
    assert s.calls == []

    # CLI validation checks also reject before touching /v1 or keeping --result-file
    cli_bad = [
        ("--temperature", "-0.1", "invalid_temperature"),
        ("--temperature", "2.1", "invalid_temperature"),
        ("--top-p", "0", "invalid_top_p"),
        ("--top-p", "1.1", "invalid_top_p"),
        ("--seed", str(2**63), "invalid_seed"),
        ("--extra-body-json", '{"a": 1, "a": 2}', "invalid_extra_body_json"),
        ("--extra-body-json", '{"a": NaN}', "invalid_extra_body_json"),
        ("--extra-body-json", '{"x": "' + "z" * 16385 + '"}', "extra_body_too_large"),
        ("--extra-body-json", '{"model": "override"}', "reserved_extra_body_key"),
        (
            "--extra-body-json",
            '{"max_completion_tokens": 128}',
            "reserved_extra_body_key",
        ),
        ("--extra-body-json", '{"n": 4}', "reserved_extra_body_key"),
        ("--extra-body-json", '{"best_of": 4}', "reserved_extra_body_key"),
        (
            "--extra-body-json",
            '{"use_beam_search": true}',
            "reserved_extra_body_key",
        ),
        (
            "--extra-body-json",
            '{"api_key": "sk-never-leak"}',
            "unsafe_extra_body",
        ),
        (
            "--extra-body-json",
            '{"note": "Bearer never-leak-tok"}',
            "unsafe_extra_body",
        ),
    ]
    for idx, (flag, val, exp_rsn) in enumerate(cli_bad):
        rf_bad = tmp_path / f"bad-res-{idx}.json"
        c_b, _, _, p_b = _f.invoke_cli(
            [
                "models",
                "benchmark",
                "--route",
                "demo",
                "-f",
                str(pfile),
                flag,
                val,
                "--result-file",
                str(rf_bad),
                "--api-key-stdin",
                "--output",
                "json",
            ],
            service=s,
            stdin_text="inf-secret\n",
        )
        assert c_b == 2
        det = p_b["errors"][0]["details"]
        assert det["reason"] == exp_rsn
        assert det["request_count"] == 0
        assert det["remote_consumption_unknown"] is False
        assert not rf_bad.exists()
        assert "never-leak" not in json.dumps(p_b)
    assert s.calls == []


def test_complete_trial_evidence_sampling_consistency_and_legacy_compat(
    tmp_path: Path,
) -> None:
    s = _svc()
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("Prompt 1\n", encoding="utf-8")
    prompts, dig = bm.load_prompts_file(str(pfile))
    sp = tmp_path / "snap.json"
    snap = cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        path=sp,
    )[0]["snapshot"]

    def _run_tr(**over: Any) -> dict[str, Any]:
        kw = dict(
            snapshot=snap,
            route_name="demo",
            management_base_url=s.base_url,
            api_key="inf-secret",
            prompts=prompts,
            dataset_digest=dig,
            trials=2,
            trial_seconds=5.0,
            iterations=1,
            concurrency=1,
            warmup=0,
            max_tokens=16,
            timeout_seconds=5.0,
            max_duration_seconds=30.0,
        )
        return bm.run_trials(s.client, **(kw | over))[0]

    # Legacy trials-v1 and trials-v2 reports lacking temperature/top_p/seed/extra_body keys
    rep_v1 = _run_tr()
    legacy_v1 = json.loads(json.dumps(rep_v1))
    legacy_v1["workload"].pop("temperature", None)
    assert bm.complete_trial_evidence(legacy_v1) is True
    for t in legacy_v1["trials"]:
        t["benchmark"]["load"].pop("temperature", None)
    assert bm.complete_trial_evidence(legacy_v1) is True

    rep_v2 = _run_tr(allow_sample_failures=True)
    legacy_v2 = json.loads(json.dumps(rep_v2))
    legacy_v2["workload"].pop("temperature", None)
    assert bm.complete_trial_evidence(legacy_v2) is True

    for legacy in (legacy_v1, legacy_v2):
        for trial in legacy["trials"]:
            trial["benchmark"]["load"].pop("cache_policy")
        assert bm.complete_trial_evidence(legacy)
        legacy["workload"].pop("cache_policy")
        assert bm.complete_trial_evidence(legacy)

    # Reports with sampling controls validate when consistent and fail on any mismatch
    rep_s = _run_tr(temperature=0.4, top_p=0.9, seed=7, extra_body={"top_k": 20})
    assert bm.complete_trial_evidence(rep_s) is True

    for key, bad_val in (
        ("temperature", 0.5),
        ("temperature", False),
        ("temperature", "0.4"),
        ("temperature", float("nan")),
        ("top_p", 0.8),
        ("top_p", None),
        ("top_p", True),
        ("seed", 8),
        ("seed", None),
        ("seed", True),
        ("extra_body", {"top_k": 40}),
        ("extra_body", None),
        ("extra_body", ["not-a-dict"]),
    ):
        tampered = json.loads(json.dumps(rep_s))
        if bad_val is None:
            tampered["trials"][1]["benchmark"]["load"].pop(key, None)
        else:
            tampered["trials"][1]["benchmark"]["load"][key] = bad_val
        assert bm.complete_trial_evidence(tampered) is False, (key, bad_val)

    for opts in (
        {"seed": True},
        {"temperature": 3},
        {"extra_body": {"api_key": "dummy"}},
    ):
        tampered = json.loads(json.dumps(rep_s))
        tampered["workload"].update(opts)
        for trial in tampered["trials"]:
            trial["benchmark"]["load"].update(opts)
        assert not bm.complete_trial_evidence(tampered)

    typed = _run_tr(extra_body_json='{"flags":[true]}', seed=1)
    assert typed["workload"]["extra_body"] == {"flags": [True]}
    assert bm.complete_trial_evidence(typed)
    typed["trials"][1]["benchmark"]["load"]["extra_body"] = {"flags": [1]}
    assert not bm.complete_trial_evidence(typed)


def test_stream_parser_itl_and_prompt_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ie.prompt_tokens({"prompt_tokens": 128}) == 128
    assert ie.prompt_tokens({"prompt_tokens": 0}) == 0
    for bad_u in (
        None,
        {},
        {"prompt_tokens": -1},
        {"prompt_tokens": True},
        {"prompt_tokens": "12"},
    ):
        assert ie.prompt_tokens(bad_u) is None

    ticks = iter([1.05, 1.08, 1.14])
    monkeypatch.setattr(ie, "perf_counter", lambda: next(ticks))
    parser = ie.StreamResponseParser(status=200, started=1.00)
    parser.feed(
        b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
        b'"usage":{"prompt_tokens":24,"completion_tokens":5}}\n\n'
        b"data: [DONE]\n\n"
    )
    out = parser.finish()
    assert out["generation_ttft_seconds"] == pytest.approx(0.05)
    assert out["ttft_seconds"] == pytest.approx(0.08)
    assert len(out["itl_samples"]) == 2
    assert out["itl_samples"][0] == pytest.approx(0.03)
    assert out["itl_samples"][1] == pytest.approx(0.06)


def test_benchmark_tpot_itl_and_input_throughput_metrics(tmp_path: Path) -> None:
    s = _svc()

    def _multi_chunk_chat(_req: httpx.Request) -> httpx.Response:
        body = (
            'data: {"choices":[{"delta":{"content":"A"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"B"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"C"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":40,"completion_tokens":5}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=body)

    s.status_overrides[("POST", "/v1/chat/completions")] = _multi_chunk_chat
    prompts = ["Prompt 1", "Prompt 2"]
    dig = bm._prompts_digest(prompts)
    res, _ = bm.run_benchmark(
        s.client,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
    )
    assert res["result_version"] == "v1"
    assert res["benchmark_success"] is True
    for smp in res["samples"]:
        assert smp["prompt_tokens"] == 40
        assert smp["output_tokens"] == 5
        exp_tpot = (smp["latency_seconds"] - smp["generation_ttft_seconds"]) / 4.0
        assert smp["tpot_seconds"] == pytest.approx(exp_tpot)
        assert smp["itl_seconds"] is not None and smp["itl_seconds"]["count"] == 2
        assert smp["input_rate_tokens_per_second"] is not None
        assert smp["input_rate_tokens_per_second"] > 0

    mts = res["metrics"]
    assert mts["tpot_seconds"] is not None and mts["tpot_seconds"]["count"] == 2
    assert mts["tpot_seconds"]["unit"] == "seconds"
    assert mts["itl_seconds"] is not None and mts["itl_seconds"]["count"] == 4
    assert mts["itl_seconds"]["unit"] == "seconds"
    assert mts["input_tokens_per_second"] is not None
    assert mts["input_tokens_per_second"]["unit"] == "tokens/second"
    assert (
        mts["overall_input_tokens_per_second"] is not None
        and mts["overall_input_tokens_per_second"] > 0
    )
    assert mts["prompt_tokens_per_request"] is not None
    assert mts["prompt_tokens_per_request"]["p50"] == 40.0

    # Snapshot --benchmark-result remains compatible with enriched v1 metrics
    bm_path = bm.save_benchmark_result(res, str(tmp_path / "enriched-bm.json"))
    snap_path = tmp_path / "snap-with-bm.json"
    snap_out, _ = cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        benchmark_result=bm_path,
        path=snap_path,
    )
    assert snap_out["snapshot"]["restoration_complete"] is True

    # Single-token stream without prompt_tokens leaves tpot/itl/input metrics None
    s_one = _svc()
    res_one, _ = bm.run_benchmark(
        s_one.client,
        route_name="demo",
        management_base_url=s_one.base_url,
        api_key="inf-secret",
        prompts=["One"],
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=8,
    )
    assert res_one["samples"][0]["tpot_seconds"] is None
    assert res_one["samples"][0]["itl_seconds"] is None
    assert res_one["samples"][0]["prompt_tokens"] is None
    assert res_one["metrics"]["tpot_seconds"] is None
    assert res_one["metrics"]["itl_seconds"] is None
    assert res_one["metrics"]["overall_input_tokens_per_second"] is None
    assert res_one["metrics"]["prompt_tokens_per_request"] is None


def test_benchmark_cache_buster_and_trials_compatibility(tmp_path: Path) -> None:
    s = _svc()
    seen_msgs: list[str] = []
    orig_chat = s.status_overrides[("POST", "/v1/chat/completions")]

    def _cap_chat(req: httpx.Request) -> httpx.Response:
        pl = json.loads(req.content or b"{}")
        seen_msgs.append(pl["messages"][0]["content"])
        return orig_chat(req)

    s.status_overrides[("POST", "/v1/chat/completions")] = _cap_chat
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("Alpha prompt\nBeta prompt\n", encoding="utf-8")
    prompts, dig = bm.load_prompts_file(str(pfile))

    res_cb, _ = bm.run_benchmark(
        s.client,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest="stale-input-digest",
        iterations=2,
        concurrency=2,
        warmup=1,
        max_tokens=16,
        cache_buster=True,
    )
    assert res_cb["load"]["dataset_digest"] == dig
    assert res_cb["load"]["cache_policy"] == "bust_prefix"
    assert res_cb["load"]["cache_buster"] is True
    assert len(seen_msgs) == 5
    prefixes = set()
    for msg in seen_msgs:
        assert msg.startswith("[cb:") and "] " in msg
        pfx, rest = msg.split("] ", 1)
        prefixes.add(pfx)
        assert rest in {"Alpha prompt", "Beta prompt"}
    assert len(prefixes) == 5

    # Trials with cache_buster=True preserve dataset_digest and pass complete_trial_evidence
    seen_msgs.clear()
    sp = tmp_path / "snap-cb.json"
    snap = cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        path=sp,
    )[0]["snapshot"]

    tr_cb, _ = bm.run_trials(
        s.client,
        snapshot=snap,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        trials=2,
        trial_seconds=5.0,
        iterations=1,
        concurrency=1,
        warmup=1,
        max_tokens=16,
        timeout_seconds=5.0,
        max_duration_seconds=30.0,
        cache_buster=True,
    )
    assert tr_cb["workload"]["dataset_digest"] == dig
    assert tr_cb["workload"]["cache_policy"] == "bust_prefix"
    assert tr_cb["workload"]["cache_buster"] is True
    assert "cache_state_uncontrolled" not in tr_cb["comparison"]["reasons"]
    assert len(seen_msgs) == 6
    assert len({m.split("] ", 1)[0] for m in seen_msgs}) == 6
    assert bm.complete_trial_evidence(tr_cb) is True

    for tamper_fn in (
        lambda r: r["workload"].pop("cache_buster"),
        lambda r: r["trials"][1]["benchmark"]["load"].pop("cache_buster"),
        lambda r: r["workload"].update(cache_buster=1),
        lambda r: r["trials"][1]["benchmark"]["load"].update(
            cache_policy="uncontrolled"
        ),
        lambda r: r["trials"][1]["benchmark"]["load"].update(cache_buster=False),
        lambda r: r["workload"].update(cache_policy="invalid"),
    ):
        bad_rep = json.loads(json.dumps(tr_cb))
        tamper_fn(bad_rep)
        assert bm.complete_trial_evidence(bad_rep) is False

    # Validation errors on invalid/conflicting cache options send zero requests
    s.calls.clear()
    base_kw = dict(
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
    )
    for bad_opts, exp_reason in (
        ({"cache_buster": "yes"}, "invalid_cache_buster"),
        ({"cache_buster": 1}, "invalid_cache_buster"),
        ({"cache_policy": "invalid"}, "invalid_cache_policy"),
        ({"cache_policy": 123}, "invalid_cache_policy"),
        (
            {"cache_buster": True, "cache_policy": "uncontrolled"},
            "conflicting_cache_policy",
        ),
    ):
        e1 = _fail(_V, bm.run_benchmark, s.client, **(base_kw | bad_opts))
        assert e1.details["reason"] == exp_reason
        assert e1.details["request_count"] == 0
        assert e1.details["remote_consumption_unknown"] is False
        e2 = _fail(
            _V,
            bm.run_trials,
            s.client,
            **(
                base_kw
                | dict(
                    snapshot=snap,
                    trials=2,
                    trial_seconds=5.0,
                    iterations=1,
                    concurrency=1,
                    warmup=0,
                    max_tokens=16,
                    timeout_seconds=5.0,
                    max_duration_seconds=30.0,
                )
                | bad_opts
            ),
        )
        assert e2.details["reason"] == exp_reason
        assert e2.details["request_count"] == 0
        assert e2.details["remote_consumption_unknown"] is False
    assert s.calls == []


def test_cache_tag_collision(monkeypatch: pytest.MonkeyPatch) -> None:
    tags = iter(["123456780", "123456781", "876543210"])
    monkeypatch.setattr(bm.uuid, "uuid4", lambda: SimpleNamespace(hex=next(tags)))
    stream = bm._cache_tags()
    assert [next(stream), next(stream)] == ["12345678", "87654321"]


def test_sampling_depth_and_signed_zero() -> None:
    controls = bm.validate_sampling_controls(temperature=-0.0)
    record = {}
    bm._record_sampling_controls(record, controls)
    assert math.copysign(1, record["temperature"]) == 1
    nested = {}
    nested["cycle"] = nested
    with pytest.raises(_V) as exc:
        bm.validate_sampling_controls(extra_body=nested)
    assert exc.value.details["request_count"] == 0


def test_stream_empty_deltas_and_clock_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter([2.0, 1.5, 2.5])
    monkeypatch.setattr(ie, "perf_counter", lambda: next(ticks))
    parser = ie.StreamResponseParser(status=200, started=1.0)
    for delta in (
        {"reasoning": "r"},
        {"content": ""},
        {},
        {"content": "a"},
        {"content": "b"},
    ):
        event = {"choices": [{"delta": delta}]}
        parser.feed(b"data: " + json.dumps(event).encode() + b"\n")
    parser.feed(b'data: {"choices":[{"finish_reason":"stop"}]}\ndata: [DONE]\n')
    result = parser.finish()
    assert result["itl_samples"] == [0, 0.5]
    assert result["ttft_seconds"] == result["generation_ttft_seconds"] == 1
    assert parser.content_parts == ["a", "b"]
    with pytest.raises(_A) as exc_non_dict:
        ie.StreamResponseParser(status=200).feed(b"data: [1]\n")
    assert exc_non_dict.value.details["validation_reason"] == "invalid_stream_event"
    nested_list = b"data: " + b"[" * 50_000 + b"]" * 50_000 + b"\n"
    with pytest.raises(_A) as exc:
        ie.StreamResponseParser(status=200).feed(nested_list)
    assert exc.value.details["validation_reason"] == "invalid_json"
    with pytest.raises(_A) as exc_bad:
        ie.StreamResponseParser(status=200).feed(b"data: {\n\n")
    assert exc_bad.value.details["validation_reason"] == "invalid_json"
    monkeypatch.setattr(
        ie.json,
        "loads",
        lambda _s, **_kw: (_ for _ in ()).throw(RecursionError("deep")),
    )
    with pytest.raises(_A) as exc_rec:
        ie.StreamResponseParser(status=200).feed(b"data: {}\n")
    assert exc_rec.value.details["validation_reason"] == "invalid_json"


def test_deeply_nested_usage_sanitized_in_smoke_cli_stream_and_non_stream() -> None:
    s = _svc()
    deep_json = '{"a":' * 600 + "1" + "}" * 600
    usage_json = (
        '{"prompt_tokens":4,"completion_tokens":2,'
        '"completion_tokens_details":{"reasoning_tokens":1},'
        f'"deep":{deep_json}}}'
    )

    def _chat(req: httpx.Request) -> httpx.Response:
        if json.loads(req.content or b"{}").get("stream"):
            body = (
                'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}],'
                f'"usage":{usage_json}}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=body)
        body = (
            '{"choices":[{"message":{"content":"OK"},"finish_reason":"stop"}],'
            f'"usage":{usage_json}}}'
        )
        return httpx.Response(
            200,
            content=body.encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    s.status_overrides[("POST", "/v1/chat/completions")] = _chat
    expected_usage = {
        "prompt_tokens": 4,
        "completion_tokens": 2,
        "completion_tokens_details": {"reasoning_tokens": 1},
    }
    for cmd in (
        "models smoke --route demo --api-key-stdin",
        "models smoke --route demo --stream --api-key-stdin",
    ):
        rc, stdout, stderr, payload = _f.invoke_cli(
            [*cmd.split(), "--output", "json"],
            service=s,
            stdin_text="inf-secret\n",
        )
        assert rc == 0, stderr
        assert json.loads(stdout) == payload
        assert payload["data"]["usage"] == expected_usage
    assert ie._sanitize_usage(["not", "a", "mapping"]) is None
    deep_mapping: dict[str, object] = {"leaf": 1}
    for _ in range(2500):
        deep_mapping = {"a": deep_mapping}
    assert (
        ie._sanitize_usage({**expected_usage, "deep": deep_mapping}) == expected_usage
    )


def test_benchmark_missing_prompt_usage_and_timing_bounds() -> None:
    svc = _svc()
    counts = iter([{"prompt_tokens": 0}, {}])

    def chat(req: httpx.Request) -> httpx.Response:
        event = {
            "choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 2, **next(counts)},
        }
        return httpx.Response(200, text=f"data: {json.dumps(event)}\ndata: [DONE]\n")

    svc.status_overrides[("POST", "/v1/chat/completions")] = chat
    result, _ = bm.run_benchmark(
        svc.client,
        route_name="demo",
        management_base_url=svc.base_url,
        api_key="inf",
        prompts=["a", "b"],
        concurrency=1,
    )
    assert [s["prompt_tokens"] for s in result["samples"]] == [0, None]
    assert [s["input_rate_tokens_per_second"] for s in result["samples"]] == [0, None]
    assert result["metrics"]["input_tokens_per_second"]["count"] == 1
    for metric in ("overall_input_tokens_per_second", "prompt_tokens_per_request"):
        assert result["metrics"][metric] is None
    for first, expected_tpot, expected_rate in (
        (0, 1, None),
        (2, None, None),
        (-1, None, None),
    ):
        parsed = {
            "usage": {"prompt_tokens": 8, "completion_tokens": 2},
            "generation_ttft_seconds": first,
            "http_status": 200,
            "finish_reason": "stop",
        }
        sample = {
            "result": parsed,
            "success": True,
            "sent": True,
            "execution": {},
            "error": None,
            "latency_seconds": 1,
        }
        (item,) = bm._project_samples([sample], "measurement")
        assert item["tpot_seconds"] == expected_tpot
        assert item["input_rate_tokens_per_second"] == expected_rate


def test_benchmark_compare_to_single_run_trials_and_preflight_guards(
    tmp_path: Path,
) -> None:
    from gpustack_ctl.core.file_input import write_private_file_atomic

    s = _svc()

    def _chunk_chat(_req: httpx.Request) -> httpx.Response:
        body = (
            'data: {"choices":[{"delta":{"content":"A"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"B"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":20,"completion_tokens":3}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=body)

    s.status_overrides[("POST", "/v1/chat/completions")] = _chunk_chat
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("Prompt 1\nPrompt 2\n", encoding="utf-8")
    prompts, dig = bm.load_prompts_file(str(pfile))

    # 1. Single-run baseline vs candidate (including CLI envelope unwrapping & legacy omission)
    base_v1, _ = bm.run_benchmark(
        s.client,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
    )
    # Synthesize controlled baseline metrics to verify exact delta and pct_change math
    base_v1["metrics"]["ttft_seconds"] = {
        "count": 2,
        "unit": "seconds",
        "percentile_method": "linear_interpolation",
        "p50": 0.200,
        "p90": 0.250,
        "p99": 0.300,
    }
    base_v1["metrics"]["overall_output_tokens_per_second"] = 40.0
    base_v1["metrics"]["truncation_rate"] = 0.0
    # Drop optional Cut-1 fields on a legacy copy to verify legacy baseline compatibility
    legacy_v1 = json.loads(json.dumps(base_v1))
    legacy_v1["load"].pop("cache_policy", None)
    legacy_v1["load"].pop("temperature", None)
    legacy_v1["metrics"].pop("tpot_seconds", None)
    legacy_v1["metrics"].pop("itl_seconds", None)
    legacy_path = tmp_path / "legacy-v1-env.json"
    write_private_file_atomic(
        legacy_path,
        json.dumps({"ok": True, "data": legacy_v1}) + "\n",
        label="legacy-baseline",
    )

    cand_v1, w_v1 = bm.run_benchmark(
        s.client,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        compare_to=str(legacy_path),
    )
    assert not any(
        w.get("code") == "benchmark_baseline_workload_mismatch" for w in w_v1
    )
    bdiff_1 = cand_v1["comparison"]["baseline_diff"]
    assert bdiff_1["mode"] == "single_run"
    assert bdiff_1["baseline_id"] == base_v1["benchmark_id"]
    assert bdiff_1["candidate_id"] == cand_v1["benchmark_id"]
    assert bdiff_1["baseline_file"] == str(legacy_path.absolute())
    assert bdiff_1["workload_matched"] is True
    assert bdiff_1["workload_mismatches"] == []
    # Legacy missing tpot_seconds yields baseline=None, delta=None without error
    assert bdiff_1["metrics"]["tpot_seconds"]["baseline"] is None
    assert bdiff_1["metrics"]["tpot_seconds"]["candidate"] is not None
    assert bdiff_1["metrics"]["tpot_seconds"]["delta"] is None
    # Zero baseline truncation_rate yields delta=0.0, pct_change=None
    assert bdiff_1["metrics"]["truncation_rate"]["delta"] == pytest.approx(0.0)
    assert bdiff_1["metrics"]["truncation_rate"]["pct_change"] is None

    # Exact arithmetic check on compare_benchmark_reports
    syn_cand = json.loads(json.dumps(base_v1))
    syn_cand["metrics"]["ttft_seconds"]["p50"] = 0.150
    syn_cand["metrics"]["ttft_seconds"]["p99"] = 0.240
    syn_cand["metrics"]["overall_output_tokens_per_second"] = 50.0
    exact_diff = bm.compare_benchmark_reports(base_v1, syn_cand)
    assert exact_diff["metrics"]["ttft_seconds"]["delta"] == pytest.approx(-0.050)
    assert exact_diff["metrics"]["ttft_seconds"]["pct_change"] == pytest.approx(-25.0)
    assert exact_diff["metrics"]["ttft_seconds"]["percentiles"]["p99"][
        "pct_change"
    ] == pytest.approx(-20.0)
    assert exact_diff["metrics"]["overall_output_tokens_per_second"][
        "delta"
    ] == pytest.approx(10.0)
    assert exact_diff["metrics"]["overall_output_tokens_per_second"][
        "pct_change"
    ] == pytest.approx(25.0)

    # Single-run workload mismatch sets comparable=False and emits warning
    cand_mm, w_mm = bm.run_benchmark(
        s.client,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        iterations=2,
        concurrency=1,
        warmup=0,
        max_tokens=32,
        cache_buster=True,
        temperature=0.3,
        compare_to=str(legacy_path),
    )
    assert cand_mm["comparison"]["comparable"] is False
    assert cand_mm["comparison"]["reason"] == "baseline_workload_mismatch"
    assert cand_mm["comparison"]["baseline_diff"]["workload_matched"] is False
    assert set(cand_mm["comparison"]["baseline_diff"]["workload_mismatches"]) == {
        "iterations",
        "max_tokens",
        "cache_policy",
        "temperature",
    }
    assert any(w.get("code") == "benchmark_baseline_workload_mismatch" for w in w_mm)

    # Snapshot --benchmark-result remains compatible with v1 report containing baseline_diff
    cand_saved = bm.save_benchmark_result(cand_v1, str(tmp_path / "cand-v1.json"))
    sp = tmp_path / "snap-diff.json"
    snap = cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        benchmark_result=cand_saved,
        path=sp,
    )[0]["snapshot"]

    # 2. Multi-trial baseline vs candidate: range_overlap, complete_trial_evidence, CLI --compare-to
    base_tr, _ = bm.run_trials(
        s.client,
        snapshot=snap,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        trials=2,
        trial_seconds=5.0,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=5.0,
        max_duration_seconds=30.0,
    )
    # Controlled non-overlapping vs overlapping ranges across 2 trials
    syn_tr_base = json.loads(json.dumps(base_tr))
    syn_tr_cand = json.loads(json.dumps(base_tr))
    for idx, (b_ttft, c_ttft, b_tps, c_tps) in enumerate(
        ((0.20, 0.10, 40.0, 44.0), (0.24, 0.14, 50.0, 60.0))
    ):
        syn_tr_base["trials"][idx]["benchmark"]["metrics"]["ttft_seconds"]["p50"] = (
            b_ttft
        )
        syn_tr_cand["trials"][idx]["benchmark"]["metrics"]["ttft_seconds"]["p50"] = (
            c_ttft
        )
        syn_tr_base["trials"][idx]["benchmark"]["metrics"][
            "overall_output_tokens_per_second"
        ] = b_tps
        syn_tr_cand["trials"][idx]["benchmark"]["metrics"][
            "overall_output_tokens_per_second"
        ] = c_tps
    tr_diff = bm.compare_benchmark_reports(syn_tr_base, syn_tr_cand)
    assert tr_diff["mode"] == "trials"
    ttft_d = tr_diff["metrics"]["ttft_seconds"]
    assert ttft_d["baseline"] == pytest.approx(0.22)
    assert ttft_d["candidate"] == pytest.approx(0.12)
    assert ttft_d["baseline_range"] == [0.20, 0.24]
    assert ttft_d["candidate_range"] == [0.10, 0.14]
    assert ttft_d["range_overlap"] is False
    tps_d = tr_diff["metrics"]["overall_output_tokens_per_second"]
    assert tps_d["baseline_range"] == [40.0, 50.0]
    assert tps_d["candidate_range"] == [44.0, 60.0]
    assert tps_d["range_overlap"] is True

    base_tr_file = tmp_path / "base-trials.json"
    write_private_file_atomic(
        base_tr_file, json.dumps(base_tr) + "\n", label="base-trials"
    )
    cand_tr_file = tmp_path / "cand-trials.json"
    c_cli, p_cli = _ic(
        s,
        f"models benchmark --snapshot-file {sp} --trials 2 --max-tokens 32 --timeout 5 --trial-seconds 5 -f {pfile} --compare-to {base_tr_file} --result-file {cand_tr_file} --api-key-stdin",
    )
    assert c_cli == 0, p_cli
    rep_cli = p_cli["data"]
    assert rep_cli["comparison"]["baseline_diff"]["mode"] == "trials"
    assert rep_cli["comparison"]["baseline_diff"]["workload_matched"] is False
    assert rep_cli["comparison"]["baseline_diff"]["workload_mismatches"] == [
        "max_tokens"
    ]
    assert "baseline_workload_mismatch" in rep_cli["comparison"]["reasons"]
    assert any(
        w.get("code") == "benchmark_baseline_workload_mismatch"
        for w in p_cli["warnings"]
    )
    assert bm.complete_trial_evidence(rep_cli) is True
    assert cand_tr_file.is_file()

    # 3. Preflight rejections send zero requests and create no --result-file
    open_file = tmp_path / "open-base.json"
    open_file.write_text(json.dumps(base_v1) + "\n", encoding="utf-8")
    open_file.chmod(0o644)
    bad_json = tmp_path / "bad.json"
    write_private_file_atomic(bad_json, "{not-json\n", label="bad")
    empty_env = tmp_path / "empty-env.json"
    write_private_file_atomic(
        empty_env, json.dumps({"ok": False, "data": {}}) + "\n", label="empty-env"
    )
    bad_ver = tmp_path / "bad-ver.json"
    write_private_file_atomic(
        bad_ver, json.dumps({"result_version": "v99"}) + "\n", label="bad-ver"
    )

    s.calls.clear()
    e_conf = _fail(
        _V,
        bm.run_benchmark,
        s.client,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        compare_to=str(legacy_path),
        baseline_report=base_v1,
    )
    assert e_conf.details["reason"] == "conflicting_baseline_inputs"
    assert e_conf.details["request_count"] == 0
    assert s.calls == []

    preflight_cases = [
        (["--route", "demo", "--compare-to", "-"], "baseline_report_invalid"),
        (
            ["--route", "demo", "--compare-to", str(tmp_path / "missing.json")],
            "baseline_report_invalid",
        ),
        (
            ["--route", "demo", "--compare-to", str(open_file)],
            "verification_record_not_private",
        ),
        (
            ["--route", "demo", "--compare-to", str(bad_json)],
            "baseline_report_invalid",
        ),
        (
            ["--route", "demo", "--compare-to", str(empty_env)],
            "baseline_report_invalid",
        ),
        (
            ["--route", "demo", "--compare-to", str(bad_ver)],
            "baseline_report_invalid",
        ),
        (
            ["--route", "demo", "--compare-to", str(base_tr_file)],
            "baseline_report_kind_mismatch",
        ),
        (
            [
                "--snapshot-file",
                str(sp),
                "--trials",
                "2",
                "--compare-to",
                str(legacy_path),
            ],
            "baseline_report_kind_mismatch",
        ),
    ]
    for idx, (extra_args, exp_reason) in enumerate(preflight_cases):
        rf_never = tmp_path / f"never-{idx}.json"
        code, _, _, pl_err = _f.invoke_cli(
            [
                "models",
                "benchmark",
                "-f",
                str(pfile),
                *extra_args,
                "--result-file",
                str(rf_never),
                "--api-key-stdin",
                "--output",
                "json",
            ],
            service=s,
            stdin_text="inf-secret\n",
        )
        assert code == 2, (extra_args, pl_err)
        det = pl_err["errors"][0]["details"]
        assert det["reason"] == exp_reason
        assert det["request_count"] == 0
        assert det["remote_consumption_unknown"] is False
        assert not rf_never.exists()
    assert s.calls == []


def test_server_version_transient_retry_and_non_retry_boundaries(
    tmp_path: Path,
) -> None:
    import traceback

    s = _svc()
    sp = tmp_path / "snap-sv.json"
    cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        path=sp,
    )
    snap = cs.load_snapshot(sp)
    prompts = ("Prompt 1",)
    base_kw = dict(
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=bm._prompts_digest(prompts),
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=5.0,
        snapshot=snap,
        trials=2,
        trial_seconds=5.0,
        max_duration_seconds=30.0,
    )

    def _in_server_version() -> bool:
        return any(f.name == "_server_version" for f in traceback.extract_stack())

    # 1. Single transient ReadTimeout on post-trial _server_version retries once and succeeds
    sv_calls = 0

    def _one_blip(_req: httpx.Request) -> httpx.Response:
        nonlocal sv_calls
        if _in_server_version():
            sv_calls += 1
            if sv_calls == 2:
                raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json=s.openapi_spec)

    s.status_overrides[("GET", "/openapi.json")] = _one_blip
    rep_ok, _ = bm.run_trials(s.client, **base_kw)
    assert rep_ok["trial_success"] is True
    assert rep_ok["attribution"] == "verified_single_target"
    assert (
        rep_ok["runtime_verification_scope"]
        == "explicit_vllm_backend_parameters_and_speculation"
    )
    assert rep_ok["environment"]["server_version"] == s.openapi_spec["info"]["version"]
    assert sv_calls == 5

    # 2. Two consecutive ReadTimeouts on post-trial _server_version fail honestly as trial_environment_unverifiable
    sv_double = 0

    def _two_blips(_req: httpx.Request) -> httpx.Response:
        nonlocal sv_double
        if _in_server_version():
            sv_double += 1
            if sv_double in {2, 3}:
                raise httpx.ReadTimeout("still down")
        return httpx.Response(200, json=s.openapi_spec)

    s.status_overrides[("GET", "/openapi.json")] = _two_blips
    err_env = _fail(_U, bm.run_trials, s.client, **base_kw)
    assert err_env.details["reason"] == "trial_environment_unverifiable"
    assert sv_double == 3

    # 3. Non-transient 403 on /openapi.json is NOT retried inside _server_version
    sv_403 = 0

    def _deny(_req: httpx.Request) -> httpx.Response:
        nonlocal sv_403
        sv_403 += 1
        return httpx.Response(403, json={"message": "forbidden"})

    s.status_overrides[("GET", "/openapi.json")] = _deny
    ev_deny = bm._server_version(s.client, bm.time.monotonic() + 10.0)
    assert ev_deny["status"] == "unknown"
    assert ev_deny["reason"] == "remote_access_denied"
    assert sv_403 == 1


def test_baseline_preflight_overflow_and_timing_workload_parity(
    tmp_path: Path,
) -> None:
    from gpustack_ctl.core.file_input import write_private_file_atomic

    s = _svc()
    sp = tmp_path / "snap-parity.json"
    cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        path=sp,
    )
    snap = cs.load_snapshot(sp)
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("Prompt 1\n", encoding="utf-8")
    prompts, dig = bm.load_prompts_file(str(pfile))

    assert bm._finite_num(10**400) is None
    assert bm._finite_num(True) is None
    assert bm._finite_num(float("inf")) is None
    assert bm._delta_pair(-1e308, 1e308) == (None, None)

    base_v1, _ = bm.run_benchmark(
        s.client,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=1.0,
    )
    base_tr, _ = bm.run_trials(
        s.client,
        snapshot=snap,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        trials=2,
        trial_seconds=5.0,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=1.0,
        max_duration_seconds=30.0,
    )

    # 1. Oversized integers (10**400), booleans, and non-finite numbers fail preflight with 0 requests
    huge_v1_metric = json.loads(json.dumps(base_v1))
    huge_v1_metric["metrics"]["ttft_seconds"]["p50"] = 10**400
    huge_v1_load = json.loads(json.dumps(base_v1))
    huge_v1_load["load"]["timeout_seconds"] = 10**400
    bool_v1_metric = json.loads(json.dumps(base_v1))
    bool_v1_metric["metrics"]["overall_output_tokens_per_second"] = True
    huge_tr_metric = json.loads(json.dumps(base_tr))
    huge_tr_metric["trials"][0]["benchmark"]["metrics"]["success_rate"] = 10**400
    huge_tr_wl = json.loads(json.dumps(base_tr))
    huge_tr_wl["workload"]["trial_seconds"] = 10**400

    s.calls.clear()
    for idx, (doc, extra) in enumerate(
        (
            (huge_v1_metric, ["--route", "demo"]),
            (huge_v1_load, ["--route", "demo"]),
            (bool_v1_metric, ["--route", "demo"]),
            (huge_tr_metric, ["--snapshot-file", str(sp), "--trials", "2"]),
            (huge_tr_wl, ["--snapshot-file", str(sp), "--trials", "2"]),
        )
    ):
        bf = tmp_path / f"bad-num-{idx}.json"
        write_private_file_atomic(bf, json.dumps(doc) + "\n", label="bad-num")
        rf = tmp_path / f"unused-{idx}.json"
        code, _, _, err_p = _f.invoke_cli(
            [
                "models",
                "benchmark",
                "-f",
                str(pfile),
                *extra,
                "--compare-to",
                str(bf),
                "--result-file",
                str(rf),
                "--api-key-stdin",
                "--output",
                "json",
            ],
            service=s,
            stdin_text="inf-secret\n",
        )
        assert code == 2, (idx, err_p)
        det = err_p["errors"][0]["details"]
        assert det["reason"] == "baseline_report_invalid"
        assert det["request_count"] == 0
        assert det["remote_consumption_unknown"] is False
        assert not rf.exists()
    assert s.calls == []

    # 2. timeout_seconds (1s vs 30s) & trial_seconds mismatches flag False; differing trials count stays True
    b_v1_1s = tmp_path / "base-v1-1s.json"
    write_private_file_atomic(b_v1_1s, json.dumps(base_v1) + "\n", label="base-1s")
    cand_30s, w_30s = bm.run_benchmark(
        s.client,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=30.0,
        compare_to=str(b_v1_1s),
    )
    bdiff_30s = cand_30s["comparison"]["baseline_diff"]
    assert bdiff_30s["workload_matched"] is False
    assert bdiff_30s["workload_mismatches"] == ["timeout_seconds"]
    assert bdiff_30s["workload_unknown_fields"] == []
    assert any(w.get("code") == "benchmark_baseline_workload_mismatch" for w in w_30s)

    b_tr_file = tmp_path / "base-tr-1s-5s.json"
    write_private_file_atomic(b_tr_file, json.dumps(base_tr) + "\n", label="base-tr-1s")
    cand_tr_diff, w_tr_diff = bm.run_trials(
        s.client,
        snapshot=snap,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        trials=3,
        trial_seconds=30.0,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=1.0,
        max_duration_seconds=30.0,
        compare_to=str(b_tr_file),
    )
    bdiff_tr = cand_tr_diff["comparison"]["baseline_diff"]
    assert bdiff_tr["workload_matched"] is False
    assert bdiff_tr["workload_mismatches"] == ["trial_seconds"]
    assert any(
        w.get("code") == "benchmark_baseline_workload_mismatch" for w in w_tr_diff
    )

    cand_tr_same, w_tr_same = bm.run_trials(
        s.client,
        snapshot=snap,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        trials=3,
        trial_seconds=5.0,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=1.0,
        max_duration_seconds=30.0,
        compare_to=str(b_tr_file),
    )
    bdiff_same = cand_tr_same["comparison"]["baseline_diff"]
    assert bdiff_same["workload_matched"] is True
    assert bdiff_same["workload_mismatches"] == []
    assert bdiff_same["workload_unknown_fields"] == []
    assert not any(
        w.get("code") == "benchmark_baseline_workload_mismatch" for w in w_tr_same
    )

    # 3. Missing timing fields on legacy reports produce unknown (None), never false workload_matched=True
    leg_v1_notime = json.loads(json.dumps(base_v1))
    leg_v1_notime["load"].pop("timeout_seconds", None)
    leg_v1_path = tmp_path / "leg-v1-notime.json"
    write_private_file_atomic(
        leg_v1_path, json.dumps(leg_v1_notime) + "\n", label="leg-v1-notime"
    )
    cand_unk, w_unk = bm.run_benchmark(
        s.client,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=30.0,
        compare_to=str(leg_v1_path),
    )
    assert cand_unk["comparison"]["comparable"] is None
    assert cand_unk["comparison"]["reason"] == "baseline_workload_unknown"
    bdiff_unk = cand_unk["comparison"]["baseline_diff"]
    assert bdiff_unk["workload_matched"] is None
    assert bdiff_unk["workload_mismatches"] == []
    assert bdiff_unk["workload_unknown_fields"] == ["timeout_seconds"]
    assert any(w.get("code") == "benchmark_baseline_workload_unknown" for w in w_unk)

    leg_tr_notime = json.loads(json.dumps(base_tr))
    leg_tr_notime["workload"].pop("timeout_seconds", None)
    leg_tr_notime["workload"].pop("trial_seconds", None)
    leg_tr_path = tmp_path / "leg-tr-notime.json"
    write_private_file_atomic(
        leg_tr_path, json.dumps(leg_tr_notime) + "\n", label="leg-tr-notime"
    )
    cand_tr_unk, w_tr_unk = bm.run_trials(
        s.client,
        snapshot=snap,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        trials=2,
        trial_seconds=5.0,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=1.0,
        max_duration_seconds=30.0,
        compare_to=str(leg_tr_path),
    )
    bdiff_tr_unk = cand_tr_unk["comparison"]["baseline_diff"]
    assert bdiff_tr_unk["workload_matched"] is None
    assert bdiff_tr_unk["workload_mismatches"] == []
    assert bdiff_tr_unk["workload_unknown_fields"] == [
        "timeout_seconds",
        "trial_seconds",
    ]
    assert "baseline_workload_unknown" in cand_tr_unk["comparison"]["reasons"]
    assert any(w.get("code") == "benchmark_baseline_workload_unknown" for w in w_tr_unk)


def test_benchmark_comparison_incomplete_and_itl_release(tmp_path: Path) -> None:
    from array import array

    from gpustack_ctl.core.file_input import write_private_file_atomic

    s = _svc()
    pfile = tmp_path / "prompts.txt"
    pfile.write_text("Prompt 1\nPrompt 2\n", encoding="utf-8")
    prompts, dig = bm.load_prompts_file(str(pfile))

    base_v1, _ = bm.run_benchmark(
        s.client,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
    )

    # 1. Truncated deadline_exceeded (50/1000, cancelled=950) candidate cannot claim workload_matched=True
    base_1000 = json.loads(json.dumps(base_v1))
    base_1000["load"]["iterations"] = 500
    base_1000["counts"].update(planned=1000, sent=1000, succeeded=1000, cancelled=0)
    cand_trunc = json.loads(json.dumps(base_1000))
    cand_trunc["termination_reason"] = "deadline_exceeded"
    cand_trunc["run_status"] = "aborted"
    cand_trunc["counts"].update(planned=1000, sent=50, succeeded=50, cancelled=950)

    diff_trunc = bm.compare_benchmark_reports(base_1000, cand_trunc)
    assert diff_trunc["execution_complete"] is False
    assert diff_trunc["execution_mismatches"] == ["candidate_incomplete"]
    assert diff_trunc["workload_matched"] is False
    assert diff_trunc["workload_mismatches"] == []

    # 2. Incomplete baseline passed to --compare-to attaches benchmark_comparison_incomplete warning
    bad_base_path = tmp_path / "incomplete-base.json"
    bad_base = json.loads(json.dumps(base_v1))
    bad_base["termination_reason"] = "deadline_exceeded"
    bad_base["counts"].update(planned=2, sent=1, succeeded=1, cancelled=1)
    write_private_file_atomic(
        bad_base_path, json.dumps(bad_base) + "\n", label="incomplete-base"
    )
    cand_vs_inc, w_inc = bm.run_benchmark(
        s.client,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        compare_to=str(bad_base_path),
    )
    bdiff_inc = cand_vs_inc["comparison"]["baseline_diff"]
    assert bdiff_inc["execution_complete"] is False
    assert bdiff_inc["execution_mismatches"] == ["baseline_incomplete"]
    assert bdiff_inc["workload_matched"] is False
    assert cand_vs_inc["comparison"]["comparable"] is False
    assert cand_vs_inc["comparison"]["reason"] == "baseline_comparison_incomplete"
    assert any(w.get("code") == "benchmark_comparison_incomplete" for w in w_inc)
    assert not any(
        w.get("code") == "benchmark_baseline_workload_mismatch" for w in w_inc
    )

    # 3. Trials report with an incomplete inner trial marks execution_complete=False
    sp = tmp_path / "snap-inc.json"
    snap = cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        path=sp,
    )[0]["snapshot"]
    base_tr, _ = bm.run_trials(
        s.client,
        snapshot=snap,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        trials=2,
        trial_seconds=5.0,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=5.0,
        max_duration_seconds=30.0,
    )
    assert (
        base_tr["runtime_verification_scope"]
        == "explicit_vllm_backend_parameters_and_speculation"
    )
    cand_tr_inc = json.loads(json.dumps(base_tr))
    cand_tr_inc["trials"][1]["benchmark"]["termination_reason"] = "deadline_exceeded"
    cand_tr_inc["trials"][1]["benchmark"]["counts"].update(
        planned=2, sent=1, succeeded=1, cancelled=1
    )
    tr_diff_inc = bm.compare_benchmark_reports(base_tr, cand_tr_inc)
    assert tr_diff_inc["execution_complete"] is False
    assert tr_diff_inc["execution_mismatches"] == ["candidate_incomplete"]
    assert tr_diff_inc["workload_matched"] is False

    # 4. _project_samples with pooled_itl + release_itl pools into array('d') and drops raw list
    raw_s = {
        "sent": True,
        "execution": {"remote_consumption_unknown": False},
        "success": True,
        "latency_seconds": 0.4,
        "error": None,
        "result": {
            "http_status": 200,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 4, "completion_tokens": 3},
            "generation_ttft_seconds": 0.1,
            "ttft_seconds": 0.1,
            "final_text_present": True,
            "reasoning_present": False,
            "itl_samples": [0.05, 0.15],
        },
    }
    pooled: array[float] = array("d")
    (projected,) = bm._project_samples(
        [raw_s], "measurement", pooled_itl=pooled, release_itl=True
    )
    assert list(pooled) == pytest.approx([0.05, 0.15])
    assert projected["itl_seconds"]["count"] == 2
    assert projected["itl_seconds"]["p50"] == pytest.approx(0.10)
    assert "itl_samples" not in raw_s["result"]


def test_r2_usage_sanitization_and_extra_body_secrets(tmp_path: Path) -> None:
    # 1. _is_usage_scalar rejects bool, str, non-finite float; accepts None, int (incl. huge), finite float
    assert ie._is_usage_scalar(None) is True
    assert ie._is_usage_scalar(0) is True
    assert ie._is_usage_scalar(10**400) is True
    assert ie._is_usage_scalar(1.5) is True
    assert ie._is_usage_scalar(True) is False
    assert ie._is_usage_scalar(False) is False
    assert ie._is_usage_scalar("42") is False
    assert ie._is_usage_scalar("sk-secret1234567890") is False
    assert ie._is_usage_scalar(float("inf")) is False
    assert ie._is_usage_scalar(float("nan")) is False

    # 2. _sanitize_usage drops sensitive keys, bools, and strings at top level and 1-level detail dicts
    dirty_usage = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "api_key": 123,
        "authorization": "Bearer secret-token",
        "bool_flag": True,
        "raw_note": "should-be-dropped",
        "prompt_tokens_details": {
            "cached_tokens": 4,
            "api_key": 99,
            "secret": 7,
            "flag": False,
            "text": "nope",
        },
        "api_key_details": {"cached_tokens": 1},
    }
    cleaned = ie._sanitize_usage(dirty_usage)
    assert cleaned == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 4},
    }

    # 3. _has_nested_credential_args detects standalone token prefixes, ignores paths/short strings
    assert bm._has_nested_credential_args("sk-1234567890abcdef") is True
    assert (
        bm._has_nested_credential_args("prefix gh" + "p_1234567890abcdef suffix")
        is True
    )
    assert bm._has_nested_credential_args("/tmp/sk-1234567890abcdef") is False
    assert bm._has_nested_credential_args("sk-short") is False

    # 4. _validate_extra_body & run_benchmark reject secret token prefixes and PEM blocks with 0 /v1 requests
    s = _svc()
    prompts = ("hello",)
    dig = bm._prompts_digest(prompts)
    pem_block = (
        "-----BEGIN "
        + "RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END "
        + "RSA PRIVATE KEY-----"
    )
    for bad_json in (
        json.dumps({"user_meta": "sk-1234567890abcdef"}),
        json.dumps({"pem": pem_block}),
    ):
        with pytest.raises(_V) as exc_info:
            bm.run_benchmark(
                s.client,
                route_name="demo",
                management_base_url=s.base_url,
                api_key="inf-secret",
                prompts=prompts,
                dataset_digest=dig,
                iterations=1,
                concurrency=1,
                warmup=0,
                max_tokens=16,
                extra_body_json=bad_json,
            )
        assert exc_info.value.details["reason"] == "unsafe_extra_body"
        assert exc_info.value.details["request_count"] == 0
    assert s.calls == []


def test_r2_trial_evidence_and_execution_complete_guards(tmp_path: Path) -> None:
    s = _svc()
    prompts = ("hello",)
    dig = bm._prompts_digest(prompts)
    sp = tmp_path / "snap-r2.json"
    snap = cs.create_snapshot(
        s.client,
        route_name="demo",
        model_id=None,
        server_url=s.base_url,
        organization_id=None,
        path=sp,
    )[0]["snapshot"]
    rep, _ = bm.run_trials(
        s.client,
        snapshot=snap,
        route_name="demo",
        management_base_url=s.base_url,
        api_key="inf-secret",
        prompts=prompts,
        dataset_digest=dig,
        trials=2,
        trial_seconds=5.0,
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=5.0,
        max_duration_seconds=30.0,
    )
    assert bm.complete_trial_evidence(rep) is True

    # Explicit None for runtime_verification_scope must fail validation
    rep_none_scope = json.loads(json.dumps(rep))
    rep_none_scope["runtime_verification_scope"] = None
    assert bm.complete_trial_evidence(rep_none_scope) is False

    # Omitting runtime_verification_scope (v0.1.0 report) remains valid
    rep_legacy = json.loads(json.dumps(rep))
    rep_legacy.pop("runtime_verification_scope", None)
    assert bm.complete_trial_evidence(rep_legacy) is True

    # _single_run_execution_complete requires planned > 0
    zero_planned = {
        "termination_reason": "completed",
        "counts": {"planned": 0, "sent": 0, "cancelled": 0},
    }
    assert bm._single_run_execution_complete(zero_planned) is False

    # _execution_complete for trials reports requires non-empty trials, wl_trials >= 1 matching len, and runtime_after dict
    assert bm._execution_complete(rep, is_trials=True) is True

    rep_empty_trials = json.loads(json.dumps(rep))
    rep_empty_trials["trials"] = []
    assert bm._execution_complete(rep_empty_trials, is_trials=True) is False

    rep_zero_wl = json.loads(json.dumps(rep))
    rep_zero_wl["workload"]["trials"] = 0
    assert bm._execution_complete(rep_zero_wl, is_trials=True) is False

    rep_mismatch_wl = json.loads(json.dumps(rep))
    rep_mismatch_wl["workload"]["trials"] = 3
    assert bm._execution_complete(rep_mismatch_wl, is_trials=True) is False

    rep_no_rt_after = json.loads(json.dumps(rep))
    rep_no_rt_after["trials"][0]["runtime_after"] = None
    assert bm._execution_complete(rep_no_rt_after, is_trials=True) is False

    rep_del_rt_after = json.loads(json.dumps(rep))
    del rep_del_rt_after["trials"][1]["runtime_after"]
    assert bm._execution_complete(rep_del_rt_after, is_trials=True) is False


def test_strict_json_constants_safe_token_bounds_and_sse_framing() -> None:
    from unittest.mock import patch

    s, key = _svc(), "mock-inference-value"
    ep = ("POST", "/v1/chat/completions")

    # 1. NaN JSON response rejected by smoke
    s.status_overrides[ep] = httpx.Response(
        200,
        content=(
            b'{"choices":[{"message":{"content":"OK"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":NaN}}'
        ),
        headers={"content-type": "application/json"},
    )
    rc_nan, _, _, p_nan = _f.invoke_cli(
        ["models", "smoke", "demo", "--api-key-stdin", "--output", "json"],
        service=s,
        stdin_text=key + "\n",
    )
    assert rc_nan == 4 and p_nan["errors"][0]["code"] == "inference_smoke_failed"

    # 2. Non-string content rejected even when allow_reasoning_only=True
    for bad_ct in (7, ["bad"]):
        s.status_overrides[ep] = httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"reasoning": "think", "content": bad_ct},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"completion_tokens": 2},
            },
        )
        rc_b, _, _, p_b = _f.invoke_cli(
            ["models", "smoke", "demo", "--api-key-stdin", "--output", "json"],
            service=s,
            stdin_text="inf\n",
        )
        assert rc_b == 4 and p_b["errors"][0]["code"] == "inference_smoke_failed"

    # 3. Huge completion_tokens (10**400) bounded safely in token accessors while custom scalar usage survives
    sanitized = ie._sanitize_usage({"completion_tokens": 10**400, "cached_tokens": 8})
    assert sanitized == {"completion_tokens": 10**400, "cached_tokens": 8}
    assert ie.completion_tokens({"completion_tokens": 10**400}) is None
    assert ie.prompt_tokens({"prompt_tokens": 10**400}) is None

    s2 = _svc()
    ev = {
        "choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 10**400, "cached_tokens": 8},
    }
    s2.status_overrides[ep] = httpx.Response(
        200, text="data: " + json.dumps(ev) + "\n\ndata: [DONE]\n\n"
    )
    with patch.dict("os.environ", {"GPUSTACK_INFERENCE_API_KEY": "inf"}):
        rc2, _, _, p2 = _f.invoke_cli(
            ["models", "benchmark", "demo", "-f", "-", "--output", "json"],
            service=s2,
            stdin_text="hello\n",
        )
        assert rc2 == 0 and p2["data"]["counts"]["sent"] == 1

    # 4. SSE CR, multi-line data:, split UTF-8 BOM, premature EOF, event: error, and choice index > 0
    body = json.dumps(
        {"choices": [{"delta": {"content": "好"}, "finish_reason": "stop"}]},
        ensure_ascii=False,
    ).encode()
    for wire in (
        b"\xef\xbb\xbfdata:" + body + b"\r\rdata: [DONE]\r\r",
        b"data: {\ndata:" + body[1:] + b"\n\ndata: [DONE]\n\n",
    ):
        p = ie.StreamResponseParser(status=200)
        for ch_b in wire:
            p.feed(bytes([ch_b]))
        assert p.finish()["content"] == "好"
    p_eof = ie.StreamResponseParser(status=200)
    p_eof.feed(b"data:" + body)
    assert _fail(_A, p_eof.finish).details["validation_reason"] == "incomplete_stream"
    p_err = ie.StreamResponseParser(status=200)
    assert (
        _fail(_A, p_err.feed, b'event: error\ndata: {"message":"fail"}\n\n').details[
            "validation_reason"
        ]
        == "invalid_stream_event"
    )
    p_idx = ie.StreamResponseParser(status=200)
    assert (
        _fail(
            _A,
            p_idx.feed,
            b'data: {"choices":[{"index":1,"delta":{"content":"x"}}]}\n\n',
        ).details["validation_reason"]
        == "invalid_stream_event"
    )
