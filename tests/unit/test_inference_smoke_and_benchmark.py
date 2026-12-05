"""Unit tests for inference execution, SSE parsing, smoke, and benchmarking."""

from __future__ import annotations

import asyncio
import json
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
