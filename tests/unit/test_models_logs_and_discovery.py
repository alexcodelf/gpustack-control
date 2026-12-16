"""Unit tests for model logs, sources, discovery, inspection, and evaluation."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.core.errors import APIError as _A
from gpustack_ctl.core.errors import CLIError as _C
from gpustack_ctl.core.errors import UserActionRequiredError as _U
from gpustack_ctl.core.errors import ValidationError as _V
from gpustack_ctl.models import model_discovery as md
from gpustack_ctl.models import model_evaluation as me
from gpustack_ctl.models import model_inspection as mi
from gpustack_ctl.models import model_logs as ml
from gpustack_ctl.models import model_observation as mo
from gpustack_ctl.models import model_resolution as mr
from gpustack_ctl.models.sources import base as msb
from gpustack_ctl.output.envelope import EventStream

from . import fakes as _f

_SP = {"source": "local_path", "local_path": "/m"}


def _svc() -> _f.FakeGPUStackService:
    s = _f.FakeGPUStackService()
    s.models[10].update({"local_path": "/models/demo", "cluster_id": 1})
    return s


def _fail(exc: type[Any], fn: object, *a: object, **kw: object) -> Any:
    with pytest.raises(exc) as ei:
        fn(*a, **kw)  # type: ignore[operator]
    return ei.value


def test_log_validation_grep_and_worker_source_resolution() -> None:
    vr, vd = ml.validate_log_range_options, ml.validate_log_download_options
    assert vr(offset=None, limit=None, tail=50) == (None, None, 50)
    assert vr(offset=0, limit=100) == (0, 100, -1)
    for kw in (
        {"offset": 0, "limit": 10, "tail": 5},
        {"offset": None, "limit": 5},
        {"offset": -1, "limit": 5},
        {"offset": 0, "limit": 0},
    ):
        _fail(_V, vr, **kw)
    for kw in (
        {"download_to": " ", "source": None},
        {"download_to": "/tmp/a.log", "grep": "x"},
        {"download_to": "/tmp/a.log", "tail": 5},
        {"download_to": "/tmp/a.log", "tail": -99},
        {"download_to": "/tmp/a.log", "worker_id": 11, "source": None},
    ):
        _fail(_V, vd, **kw)
    assert vd(download_to=" /tmp/a.log ", source="main") == ("/tmp/a.log", "main")
    ml.validate_grep("ERROR", 1)
    for bg in (("(", 0), ("x", -1), ("", 0)):
        _fail(_V, ml.validate_grep, *bg)
    flt = ml.filter_log_text("a\nERROR ok\nc\nz\n", pattern="ERROR", context=1)
    assert flt["selected_line_count"] == 3 and "z" not in flt["text"]
    s1, s2 = {"id": "main", "available": True}, {"id": "dead", "available": False}
    w11 = {"worker_id": 11, "restarts": [{"previous": False, "sources": [s1, s2]}]}
    w12 = {"worker_id": 12, "restarts": [{"previous": False, "sources": [s1]}]}
    lo = {"main_worker_id": 11, "workers": [w11, w12]}
    rw = ml.resolve_log_worker_and_source
    assert rw(lo, worker_id=11, source="main") == 11
    for l_o, wid, src in (
        (lo, 11, "dead"),
        (lo, 99, "main"),
        (lo, 11, "no"),
        (lo, None, "main"),
        (lo, None, "no"),
        (None, None, "main"),
    ):
        _fail(_C, rw, l_o, worker_id=wid, source=src)


def test_get_download_follow_and_select_model_logs(tmp_path: Path) -> None:
    s = _svc()
    c, sel = s.client, mo.ModelSelector(model_id=10)
    s.logs_by_instance[20] = "L1\nERROR token=secret_val\nL3\n"
    hdr = {"X-Log-Offset": "0", "X-Log-Line-Count": "3", "X-Log-Total-Lines": "10"}
    lp = ("GET", "/v2/model-instances/20/logs")
    s.status_overrides[lp] = lambda _r: httpx.Response(
        200, text=s.logs_by_instance[20], headers=hdr
    )
    res, ws = ml.get_model_logs(
        c, selector=mo.ModelSelector(route="demo"), offset=0, limit=3
    )
    assert res["logs"]["line_count"] == 3 and res["log_window"]["has_more"]
    assert ws[0]["code"] == "log_sample_may_be_truncated"
    dest = tmp_path / "inst.log"
    dl, _ = ml.download_model_logs(c, selector=sel, download_to=str(dest))
    assert dl["download"]["saved_to"] == str(dest) and dest.read_bytes()
    s.instances[21] = _f.make_instance(
        id=21, state="error", updated_at="2026-09-20T01:00:00+00:00"
    )
    lo20 = ("GET", "/v2/model-instances/20/log-options")
    lo21 = ("GET", "/v2/model-instances/21/log-options")
    s.status_overrides[lo21] = 404

    def _obs() -> dict[str, object]:
        return ml._obs(c, sel)[0]

    def _sel(iid: int | None = None, cnt: str | None = None) -> tuple[object, ...]:
        return ml.select_log_source(
            c, _obs(), instance_id=iid, worker_id=None, container_name=cnt
        )

    si, rsn, _, lw = _sel()
    assert si["id"] == 21 and rsn == "failed_instance"
    assert lw[0]["code"] == "log_options_endpoint_unavailable"
    s.status_overrides[lo21] = 500
    assert _sel(21)[3][0]["code"] == "log_options_lookup_failed"
    s.status_overrides.pop(lo21)
    lo_ok = dict(
        main_worker_id=11,
        workers=[dict(worker_id=11, restarts=[{"containers": ["vllm"]}])],
    )
    s.status_overrides[lo20] = httpx.Response(200, json=lo_ok)
    _fail(_V, _sel, 20, "missing")
    s.instances[20]["state"] = s.instances[21]["state"] = "running"
    _fail(_U, _sel)
    s.instances = {20: s.instances[20]}
    for hdrs in ({"Content-Encoding": "br"}, {"Content-Length": "999999999"}):
        s.status_overrides[lp] = httpx.Response(200, text="hi", headers=hdrs)
        _fail(_A, ml.fetch_logs, c, instance_id=20)
    calls = {"n": 0}

    def _stream(_r: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            s.instances[20]["restart_count"] = 1
            return httpx.Response(503, headers={"Retry-After": "0"})
        return httpx.Response(200, text="line1\nline2\n")

    s.status_overrides[lp] = _stream
    out = io.StringIO()

    def _follow(buf: io.StringIO | None = None) -> dict[str, object]:
        ev = EventStream(buf or io.StringIO(), jsonl=True)
        return ml.follow_model_logs(c, selector=sel, events=ev, tail=5)

    with patch("gpustack_ctl.models.model_logs.sleep", return_value=None):
        _follow(out)
    txt = out.getvalue()
    assert "reconnecting" in txt and "log_instance_restarted" in txt
    assert "stream_ended" in txt
    s.status_overrides[lp] = 405
    _fail(_U, _follow)
    fut = format_datetime(datetime.now(UTC) + timedelta(seconds=120))
    s.status_overrides[lp] = httpx.Response(503, headers={"Retry-After": fut})
    _fail(_A, _follow)
    s.status_overrides[lp] = 404
    s.status_overrides[("GET", "/v2/model-instances/20")] = 404
    _fail(_U, _follow)


def test_discovery_inspection_and_resolution() -> None:
    s = _svc()
    c = s.client
    ilv, rmc, imp = (
        mi.inspect_local_path_visibility,
        mr.resolve_model_candidates,
        mi.inspect_model_profile,
    )
    assert md.discover_catalog(c)["count"] == 1
    assert md.discover_catalog(c, model_set_id=1, cluster_id=1)["count"] == 1
    for bc in ({"cluster_id": 1}, {"model_set_id": 1, "search": "q"}):
        _fail(_V, md.validate_catalog_options, **bc)
    pd1 = dict(id=1, name="ascend-pd", backends=["vLLM"], preferred=True)
    pd1["gpu_filters"] = {"vendor": ["Ascend"]}
    s.pd_modes = {1: pd1, 2: dict(id=2, name="nv-pd", backends=["SGLang"])}
    pdr = ("GET", "/v2/pd-modes/resolve")
    s.status_overrides[pdr] = 404
    pd_res = md.discover_pd_modes(c, resolve=True, backend="vllm", vendor="ascend")
    assert pd_res["fallback"] and pd_res["resolution"]["mode"] == "ascend-pd"
    s.status_overrides[pdr] = 200
    assert md.discover_pd_modes(c, resolve=True, backend="vllm")["resolution"] == {}
    pg = dict(page=1, perPage=200, totalPage=1, total=1)
    mm = {"items": [{"id": 7, "name": "demo"}], "pagination": pg}
    s.status_overrides[("GET", "/v2/my-models")] = httpx.Response(200, json=mm)
    assert md.discover_my_models(c)["count"] == 1
    assert md.discover_my_models(c, route_id=7)["resource"]["name"] == "demo"
    ev_line = f"data: {json.dumps({'type': 1, 'data': {'id': 7, 'name': 'demo'}})}"
    s.stream_events = [ev_line, ""]
    ev = EventStream(io.StringIO(), jsonl=True)
    assert md.watch_my_models(c, events=ev, max_events=1)["event_count"] == 1
    assert ilv(None, local_path="/models/demo")["server"]["status"] == "unknown"
    assert ilv(c, local_path="/models/demo")["workers"]["status"] == "supported"
    cp, cw = imp(c, candidate_id="catalog:1")
    assert cp["catalog_model_set"]["id"] == 1
    assert cw[0]["code"] == "catalog_model_set_not_executable"
    assert mr.parse_resolve_sources("huggingface,catalog") == ("catalog", "huggingface")
    assert mr.split_candidate_id("huggingface:org/m") == ("huggingface", "org/m")
    rlp, lw = rmc(c, query="/models/demo")
    assert rlp["recommended_candidate_id"] == "local_path:/models/demo" and lw
    r_cat = rmc(c, query="qwen-set", sources=("catalog",))[0]
    assert r_cat["candidates"][0]["candidate_id"] == "catalog:1"

    def r_md(mid: str, *, pt: str | None = None, t: tuple = ()) -> msb.ModelMetadata:
        return msb.ModelMetadata(
            "huggingface", mid, mid, None, False, False, None, pt, tasks=list(t)
        )

    def _raise_api(st: int) -> object:
        def _fn(**_kw: object) -> object:
            raise _A("err", details={"status_code": st})

        return _fn

    ft = {"huggingface": _raise_api(404), "modelscope": lambda *, model: r_md("org/ms")}
    sc_l = [
        r_md("org/qwen-chat", pt="text-generation"),
        r_md("org/qwen-helper", t=("qwen", "chat")),
        r_md("org/other-chat"),
    ]
    sc = {
        "huggingface": lambda *, query, limit: sc_l,
        "modelscope": lambda *, query, limit: [],
    }
    rk = dict(
        sources=("huggingface",),
        explicit_sources=True,
        remote_fetchers=ft,
        remote_searchers=sc,
    )
    rr, wr = rmc(c, query="org/qwen-chat", **rk)
    assert [x["confidence"] for x in rr["candidates"]] == ["high", "medium", "low"]
    assert not wr
    fte, no_sc = (
        {"huggingface": _raise_api(503)},
        {"huggingface": lambda *, query, limit: []},
    )
    rk2 = dict(
        sources=("catalog", "huggingface"), remote_fetchers=fte, remote_searchers=no_sc
    )
    rmc(c, query="qwen chat", **rk2)
    rk3 = dict(
        sources=("huggingface",),
        explicit_sources=True,
        remote_fetchers=fte,
        remote_searchers=no_sc,
    )
    _fail(_A, rmc, c, query="org/x", **rk3)
    mf = lambda *, source, model: r_md(model)  # noqa: E731
    hp = imp(
        c,
        candidate_id="huggingface:org/x",
        include_source_response=True,
        metadata_fetcher=mf,
    )[0]
    assert hp["candidate_id"] == "huggingface:org/x" and "source_response" in hp
    pe = imp(c, local_path="/models/demo")[0]["path_evidence"]
    assert pe["server"]["evidence"]["code"] == "remote_probe_not_requested"
    for bkw in (
        {"candidate_id": "c", "local_path": "/m"},
        {"candidate_id": "catalog:1", "include_source_response": True},
        {"candidate_id": "catalog:abc"},
        {"candidate_id": "catalog:999"},
    ):
        _fail(_V, imp, c, **bkw)
    for st, ev_s in ((403, "forbidden"), (404, "unsupported")):
        s.status_overrides[("GET", "/v2/model-files")] = st
        assert ilv(c, local_path="/models/demo")["server"]["status"] == ev_s
    s.status_overrides.clear()
    pe2 = ilv(c, local_path="/models/other")["workers"]["evidence"]["code"]
    assert pe2 == "path_not_listed"


def test_sources_hf_ms_local_path_and_evaluation(tmp_path: Path) -> None:
    hi = dict(id="org/M1", sha="abc", pipeline_tag="text-generation")
    hi["siblings"] = [{"rfilename": "w.safetensors", "size": 10}]
    hc = dict(architectures=["Qwen2ForCausalLM"], max_position_embeddings=32768)
    ms_f = [{"name": "m.safetensors", "size": 20}]
    mi_d = dict(
        Revision="v1",
        License="Apache-2.0",
        Architectures=["Qwen2ForCausalLM"],
        ModelType=["qwen2"],
    )
    mi_d |= dict(
        Tasks=[{"Name": "text-generation"}],
        BackendSupport={"backend_info": {"vLLM": True}},
    )
    mi_d["ModelInfos"] = {"safetensor": {"files": ms_f, "parameter_count": 500}}
    fj_t = "gpustack_ctl.models.sources.base.fetch_json"
    with patch(fj_t, side_effect=[hi, hc, {"Code": 200, "Data": mi_d}, hc]):
        hfm = msb.fetch_model_metadata(source="huggingface", model="org/M1")
        msm = msb.fetch_model_metadata(source="modelscope", model="org/M1")
    assert hfm.context_window == 32768 and "vLLM" in msm.backend_candidates
    assert msm.context_window == 32768
    assert msm.raw["config"]["max_position_embeddings"] == 32768

    ms_urls: list[str] = []

    def _ms_cfg_404(url: str, **_kw: object) -> dict[str, Any]:
        ms_urls.append(url)
        if "/repo?" in url:
            raise _A("not found", details={"status_code": 404})
        return {"Code": 200, "Data": mi_d}

    with (
        patch.dict("os.environ", {"MODELSCOPE_ENDPOINT": "https://www.modelscope.ai/"}),
        patch(fj_t, side_effect=_ms_cfg_404),
    ):
        msm_ai = msb.fetch_model_metadata(source="modelscope", model="org/M1")
    assert ms_urls[0].startswith("https://www.modelscope.ai/api/v1/models/org/M1")
    assert "/repo?Revision=v1&FilePath=config.json" in ms_urls[1]
    assert msm_ai.source_url == "https://www.modelscope.ai/models/org/M1"
    assert "vLLM" in msm_ai.backend_candidates
    assert any(w["code"] == "modelscope_config_unavailable" for w in msm_ai.warnings)

    for bad_ep in (
        "ftp://bad.example",
        "https://user:pass@www.modelscope.ai",
        "https://www.modelscope.ai?token=secret",
        "https://www.modelscope.ai?",
        "https://www.modelscope.ai#",
        "https://@www.modelscope.ai",
        "https://www.modelscope.ai:0",
        "https://www.modelscope.ai/a\nb",
        "https://www.modelscope.ai\\bad",
    ):
        with patch.dict("os.environ", {"MODELSCOPE_ENDPOINT": bad_ep}):
            err = _fail(
                _V, msb.fetch_model_metadata, source="modelscope", model="org/M1"
            )
            assert err.details["reason"] == "invalid_modelscope_endpoint"

    # Strip /api/v1 suffix, redact URL/inline secrets in source_response, ignore false quant flags,
    # pin /repo to Data.Revision, and degrade on HTTP-200 error envelopes & huge digits.
    ms_cfg_sec = {
        "architectures": ["Qwen2ForCausalLM"],
        "max_position_embeddings": "9" * 5000,
        "quantization_config": {"load_in_4bit": False, "quant_method": "awq"},
        "notes_url": "https://cdn.example/f?token=supersecret123",
        "comment": "Authorization: Bearer mysecret123456",
    }
    ms_seen: list[str] = []

    def _ms_sec_fetch(url: str, **_kw: object) -> dict[str, Any]:
        ms_seen.append(url)
        if "/repo?" in url:
            return ms_cfg_sec
        return {"Code": 200, "Data": {**mi_d, "max_position_embeddings": 16384}}

    with (
        patch.dict(
            "os.environ", {"MODELSCOPE_ENDPOINT": "https://www.modelscope.ai/api/v1/"}
        ),
        patch(fj_t, side_effect=_ms_sec_fetch),
    ):
        msm_sec = msb.fetch_model_metadata(
            source="modelscope", model="org/M1", revision="master"
        )
    assert (
        ms_seen[0] == "https://www.modelscope.ai/api/v1/models/org/M1?Revision=master"
    )
    assert "/repo?Revision=v1&FilePath=config.json" in ms_seen[1]
    assert msm_sec.source_url == "https://www.modelscope.ai/models/org/M1"
    assert "awq" in msm_sec.quantizations and "4bit" not in msm_sec.quantizations
    sr_txt = json.dumps(msm_sec.to_source_response_dict())
    assert "supersecret123" not in sr_txt and "mysecret123456" not in sr_txt

    with patch(
        fj_t,
        side_effect=[
            {"Code": 200, "Data": mi_d},
            {"Code": 10010, "Success": False, "Message": "missing"},
        ],
    ):
        msm_env = msb.fetch_model_metadata(source="modelscope", model="org/M1")
    assert any(
        w["code"] == "modelscope_config_unavailable"
        and w["details"]["reason"] == "remote_error_envelope"
        for w in msm_env.warnings
    )
    assert "config" not in msm_env.raw

    with patch(
        fj_t,
        side_effect=[
            {"Code": 200, "Data": mi_d},
            _V("bad redirect", details={"reason": "unsupported_url_scheme"}),
        ],
    ):
        msm_redir = msb.fetch_model_metadata(source="modelscope", model="org/M1")
    assert any(w["code"] == "modelscope_config_unavailable" for w in msm_redir.warnings)
    with patch(
        "gpustack_ctl.models.sources.base.fetch_json_payload", return_value=[hi]
    ):
        assert (
            msb.search_huggingface_models(query="M1")[0].canonical_model_id == "org/M1"
        )
    ms_r = {"Code": 200, "Data": {"Models": [{"Path": "org", "Name": "M1"}]}}
    with patch("gpustack_ctl.models.sources.base.put_json", return_value=ms_r):
        assert (
            msb.search_modelscope_models(query="org/M1")[0].canonical_model_id
            == "org/M1"
        )
    md1 = tmp_path / "m"
    md1.mkdir()
    (md1 / "config.json").write_text(json.dumps(hc))
    (md1 / "w.safetensors").write_bytes(b"0" * 8)
    lpm = msb.fetch_local_path_metadata(model=str(md1))
    assert lpm.context_window == 32768 and lpm.weight_bytes == 8
    assert "safetensors" in lpm.libraries
    assert msb.fetch_local_path_metadata(model=str(tmp_path / "missing")).warnings
    assert msb.search_modelscope_models(query="no_slash") == []
    gf = tmp_path / "m.gguf"
    gf.write_bytes(b"gguf")
    (tmp_path / "config.json").write_text('["not-obj"]')
    assert "custom" in msb.fetch_local_path_metadata(model=str(gf)).backend_candidates
    ed = tmp_path / "empty_m"
    ed.mkdir()
    (ed / "config.json").write_text("{bad")
    assert msb.fetch_local_path_metadata(model=str(ed)).warnings
    for bs, bm, br in (
        ("s3", "a", None),
        ("local_path", "rel/p", None),
        ("local_path", "/m", "v1"),
    ):
        _fail(_V, msb.fetch_model_metadata, source=bs, model=bm, revision=br)
    _fail(_V, msb.fetch_json_payload, "ftp://bad.example/x")
    hdrs_seen: list[dict[str, str]] = []
    tb = msb.MAX_SOURCE_RESPONSE_BYTES + 2

    def _tr(req: httpx.Request) -> httpx.Response:
        hdrs_seen.append(dict(req.headers))
        u = str(req.url)
        rs = {
            "/r1": httpx.Response(
                302, headers={"location": "https://other.example/ok"}
            ),
            "/rloop": httpx.Response(
                302, headers={"location": "https://a.example/rloop"}
            ),
            "/rnoloc": httpx.Response(302),
            "/bad": httpx.Response(502),
            "/cl": httpx.Response(200, text="x", headers={"content-length": str(tb)}),
            "/big": httpx.Response(200, content=b"x" * tb),
            "/badj": httpx.Response(200, text="{not json"),
            "/arr": httpx.Response(200, json=[1, 2]),
        }
        if u.endswith("/err"):
            raise httpx.ConnectError("boom", request=req)
        dflt = httpx.Response(200, json={"ok": True})
        return next((v for k, v in rs.items() if u.endswith(k)), dflt)

    rc = httpx.Client

    def _mk_cl(**kw: object) -> httpx.Client:
        kw.pop("verify", None)
        return rc(transport=httpx.MockTransport(_tr), **kw)  # type: ignore[arg-type]

    with patch("gpustack_ctl.models.sources.base.httpx.Client", side_effect=_mk_cl):
        fj = msb.fetch_json
        assert fj("https://a.example/r1", headers={"Authorization": "Bearer s"}) == {
            "ok": True
        }
        assert "authorization" not in hdrs_seen[-1]
        for bu in ("/rloop", "/rnoloc", "/bad", "/cl", "/big", "/badj", "/arr", "/err"):
            _fail(_A, fj, f"https://a.example{bu}")
    s = _svc()
    c, u0 = s.client, s.base_url
    doc = _f.make_openapi_spec()
    rs_p = dict(type="array", items=dict(type="object", properties={"name": {}}))
    ms_s = dict(type="array", items=dict(type="object", properties={"roles": rs_p}))
    sch = dict(type="object", properties={"model_specs": ms_s})
    doc["paths"]["/v2/model-evaluations"]["post"]["requestBody"] = {
        "content": {"application/json": {"schema": sch}}
    }
    s.openapi_spec = doc
    eb = dict(
        compatible=True,
        compatibility_messages=[],
        scheduling_messages=[],
        default_spec=None,
    )
    eb |= dict(
        resource_claim=None,
        resource_claim_by_cluster_id=None,
        error=None,
        error_message=None,
    )
    s.eval_result = eb
    req1 = dict(cluster_id=1, model_specs=[{**_SP, "roles": [{"name": "prefill"}]}])
    assert me.evaluate_model(c, request=req1, server_url=u0)["status"] == "compatible"
    ev_ep = ("POST", "/v2/model-evaluations")
    bad_eb = {**eb, "compatible": False, "error": True, "error_message": "bad"}
    s.status_overrides[ev_ep] = httpx.Response(200, json={"results": [eb, bad_eb]})
    req2 = dict(cluster_id=1, model_specs=[_SP, {**_SP, "local_path": "/models/b"}])
    ev2 = me.evaluate_model(c, request=req2, server_url=u0, allow_multiple_specs=True)
    assert ev2["status"] == "partial" and ev2["error_count"] == 1
    s.status_overrides[ev_ep] = httpx.Response(200, json={"results": [bad_eb]})
    req0 = {"cluster_id": 1, "model_specs": [_SP]}
    _fail(_A, me.evaluate_model, c, request=req0, server_url=u0)
    for exc_t in (KeyboardInterrupt(), RecursionError("deep")):

        def _boom(_r: httpx.Request, e: BaseException = exc_t) -> httpx.Response:
            raise e

        s.status_overrides[ev_ep] = _boom
        _fail(_C, me.evaluate_model, c, request=req0, server_url=u0)
    r_p = dict(name="prefill", replicas=1)
    for bs in (
        {**_SP, "unknown_x": 1},
        {"source": "s3", "local_path": "/m"},
        {"source": "local_path", "local_path": "rel/m"},
        {**_SP, "huggingface_repo_id": "a/b"},
        {**_SP, "disaggregation": {}},
        {**_SP, "roles": [{"name": "bad", "replicas": 1}]},
        {**_SP, "roles": [r_p, r_p]},
        {**_SP, "gpu_filters": {"compute_capability": ["8.0"]}},
        {**_SP, "run_command": "echo secret"},
    ):
        _fail(_C, me._validate_evaluation_spec, bs)
    ds = {
        **_SP,
        "env": {"API_KEY": "sec", "OK": "1"},
        "backend_parameters": ["--hf-token=sec"],
    }
    ds["roles"] = [{"env": {"X": "1"}}]
    pub = me.public_evaluation_result(
        {**eb, "default_spec": ds}, preserve_locations=False
    )
    assert "backend_parameters" not in pub["default_spec"]
    assert "API_KEY" in pub["default_spec"]["env_omitted_fields"]
    rc_claim = dict(ram=1, vram=1)
    rc_d = {"1": [{"role": "p", "replicas": 1, **rc_claim}]}
    for br in (
        {**eb, "compatible": "yes"},
        {**eb, "error_message": "orphan"},
        {**eb, "default_spec": {"source": "bad"}},
        {**eb, "default_spec": {"source": "local_path", "local_path": " "}},
        {**eb, "resource_claim": {"ram": -1, "vram": 1}},
        {**eb, "role_resource_claims": [{"role": "", "replicas": 1, **rc_claim}]},
        {**eb, "resource_claim_by_cluster_id": {"99": rc_claim}},
        {**eb, "role_resource_demands_by_cluster_id": rc_d},
    ):
        _fail(_A, me.validate_evaluation_result, br, 1)


def test_models_logs_and_discovery_cli_handlers(tmp_path: Path) -> None:
    s = _svc()
    pg = dict(page=1, perPage=200, totalPage=1, total=1)
    mm = {"items": [{"id": 7, "name": "demo"}], "pagination": pg}
    s.status_overrides[("GET", "/v2/my-models")] = httpx.Response(200, json=mm)
    dl = tmp_path / "cli.log"
    cmds = (
        ("models logs --route demo --tail 5 --grep ERROR", "log_filter"),
        (f"models logs --id 10 --download-to {dl}", "download"),
        ("models catalog", "count"),
        ("models pd-modes --resolve --backend vllm --vendor ascend", "resolution"),
        ("models draft-models", "items"),
        ("models my-models --id 7", "resource"),
        ("models resolve /models/demo", "recommended_candidate_id"),
        ("models inspect --local-path /models/demo --probe-remote", "path_evidence"),
    )
    for cmd, key in cmds:
        c, _, _, p = _f.invoke_cli([*cmd.split(), "--output", "json"], service=s)
        assert c == 0 and key in p["data"]
    with redirect_stdout(io.StringIO()):
        cmd_f = ["models", "logs", "--id", "10", "--follow", "--tail", "5"]
        assert _f.invoke_cli(cmd_f, service=s)[0] == 0
    ev_l = f"data: {json.dumps({'type': 1, 'data': {'id': 7, 'name': 'demo'}})}"
    s.stream_events = [ev_l, ""]
    with redirect_stdout(io.StringIO()):
        cmd_w = ["models", "my-models", "--watch", "--max-events", "1"]
        assert _f.invoke_cli(cmd_w, service=s)[0] == 0

    me._validate_evaluation_spec(
        {
            "source": "huggingface",
            "huggingface_repo_id": "Qwen/Qwen4",
            "description": "See https://huggingface.co/Qwen/Qwen4?tab=model#usage",
        }
    )
    _fail(
        _C,
        me._validate_evaluation_spec,
        {
            "source": "huggingface",
            "huggingface_repo_id": "Qwen/Qwen4",
            "description": "Leaked https://huggingface.co/Qwen/Qwen4?token=secret",
        },
    )
    from gpustack_ctl.runtime.runtime_evidence import analyze_runtime_evidence

    s.logs_by_instance[20] = "ValueError: HuggingFace token missing or invalid\n"
    fetched, _ = ml.get_model_logs(s.client, selector=mo.ModelSelector(model_id=10))
    assert "token missing" in fetched["logs"]["text"]
    assert any(
        c["code"] == "model_source_auth_failed"
        for c in analyze_runtime_evidence(
            log_text=fetched["logs"]["text"],
            selected_instance=fetched["selected_instance"],
        )["probable_causes"]
    )


def test_download_to_rejects_tail_options(tmp_path: Path) -> None:
    s = _svc()
    for tail_val in ("5", "-99"):
        dest = tmp_path / f"tail_{tail_val}.log"
        calls_before = len(s.calls)
        c, _, _, p = _f.invoke_cli(
            [
                "models",
                "logs",
                "--id",
                "10",
                "--download-to",
                str(dest),
                "--tail",
                tail_val,
                "--output",
                "json",
            ],
            service=s,
        )
        assert c == 2
        assert p["errors"][0]["details"]["reason"] == "conflicting_log_download_options"
        assert "--tail" in p["errors"][0]["message"]
        assert not dest.exists()
        assert len(s.calls) == calls_before

    err = _fail(
        _V,
        ml.download_model_logs,
        s.client,
        selector=mo.ModelSelector(model_id=10),
        download_to=str(tmp_path / "direct.log"),
        tail=5,
    )
    assert err.details["reason"] == "conflicting_log_download_options"
    assert not (tmp_path / "direct.log").exists()


def test_log_running_state_source_previous_and_404_hints() -> None:
    # 1. Running instance preserves analysis without promoting failure cause into res["reason"]
    s_run = _svc()
    s_run.instances[20]["state"] = "running"
    s_run.logs_by_instance[20] = "RuntimeError: CUDA out of memory\n"
    fetched_run, _ = ml.get_model_logs(
        s_run.client, selector=mo.ModelSelector(model_id=10)
    )
    assert fetched_run["analysis"]["probable_causes"][0]["code"] == "insufficient_vram"
    assert fetched_run.get("reason") != "insufficient_vram"
    assert all(e.get("source") != "logs" for e in fetched_run["evidence"])

    # Failed instance STILL promotes blocked cause into res["reason"] and res["evidence"]
    s_run.instances[20]["state"] = "error"
    fetched_err, _ = ml.get_model_logs(
        s_run.client, selector=mo.ModelSelector(model_id=10)
    )
    assert fetched_err["reason"] == "insufficient_vram"
    assert fetched_err["evidence"]

    # 2. --source + --previous validated via log_options; --source + --container rejected
    s_sp = _svc()
    lo_sp = {
        "main_worker_id": 11,
        "workers": [
            {
                "worker_id": 11,
                "restarts": [
                    {
                        "previous": False,
                        "containers": ["serve"],
                        "sources": [{"id": "main", "available": True}],
                    },
                    {
                        "previous": True,
                        "containers": ["serve"],
                        "sources": [{"id": "prev-main", "available": True}],
                    },
                ],
            }
        ],
    }
    s_sp.status_overrides[("GET", "/v2/model-instances/20/log-options")] = (
        httpx.Response(200, json=lo_sp)
    )
    seen_params: list[dict[str, str]] = []

    def _sp_logs(req: httpx.Request) -> httpx.Response:
        seen_params.append(dict(req.url.params))
        return httpx.Response(200, text="previous crash line\n")

    s_sp.status_overrides[("GET", "/v2/model-instances/20/logs")] = _sp_logs
    c_ok, _, _, p_ok = _f.invoke_cli(
        [
            "models",
            "logs",
            "--id",
            "10",
            "--source",
            "prev-main",
            "--previous",
            "--output",
            "json",
        ],
        service=s_sp,
    )
    assert c_ok == 0, p_ok
    assert seen_params[-1]["source"] == "prev-main"
    assert seen_params[-1]["previous"] == "true"

    # Reject --source + --previous when source only exists under previous=false
    c_cfl, _, _, p_cfl = _f.invoke_cli(
        [
            "models",
            "logs",
            "--id",
            "10",
            "--source",
            "main",
            "--previous",
            "--output",
            "json",
        ],
        service=s_sp,
    )
    assert c_cfl == 2
    assert p_cfl["errors"][0]["details"]["reason"] == "conflicting_log_source_options"

    # Reject --source + --container upfront
    c_cnt, _, _, p_cnt = _f.invoke_cli(
        [
            "models",
            "logs",
            "--id",
            "10",
            "--source",
            "main",
            "--container",
            "serve",
            "--output",
            "json",
        ],
        service=s_sp,
    )
    assert c_cnt == 2
    assert p_cnt["errors"][0]["details"]["reason"] == "conflicting_log_source_options"

    # Reject --source + --previous when no matching previous=true source exists
    err_nf = _fail(
        _C,
        ml.resolve_log_worker_and_source,
        lo_sp,
        worker_id=None,
        source="missing-prev",
        previous=True,
    )
    assert err_nf.details["reason"] == "invalid_log_source"

    # 3. 404 (remote_not_found) attaches scrubbed available_sources and suggested_commands
    s_404 = _svc()
    s_404.instances[20]["restart_count"] = 2
    lo_404 = {
        "main_worker_id": 11,
        "workers": [
            {
                "worker_id": 11,
                "restarts": [
                    {
                        "previous": False,
                        "sources": [
                            {"id": "serve", "available": True},
                            {"id": "unavailable-src", "available": False},
                        ],
                    }
                ],
            }
        ],
    }
    s_404.status_overrides[("GET", "/v2/model-instances/20/log-options")] = (
        httpx.Response(200, json=lo_404)
    )
    s_404.status_overrides[("GET", "/v2/model-instances/20/logs")] = 404
    err_404 = _fail(
        _A, ml.get_model_logs, s_404.client, selector=mo.ModelSelector(model_id=10)
    )
    assert err_404.code == "remote_not_found"
    assert err_404.details["available_sources"] == ["serve"]
    assert (
        "gpustackctl models logs --id 10 --instance-id 20 --previous"
        in err_404.details["suggested_commands"]
    )
    assert (
        "gpustackctl models logs --id 10 --instance-id 20 --source serve"
        in err_404.details["suggested_commands"]
    )
