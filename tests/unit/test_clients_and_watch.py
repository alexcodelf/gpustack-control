"""Tests for gpustack_client, gpustack_adapter, and watch_stream."""

from __future__ import annotations

import argparse
import asyncio
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.clients import gpustack_adapter, gpustack_client, watch_stream
from gpustack_ctl.core import errors
from gpustack_ctl.output.event_stream import EventStream
from tests.unit.fakes import FakeGPUStackService, make_model, make_settings

_BAD = pytest.raises


def test_native_http_client_and_tls_proxy(tmp_path: Path) -> None:
    st = make_settings(url="https://gpu.example:8443/v2", api_key="k1", org_id="9")
    c = gpustack_client.build_client(st)
    assert (
        c.base_url == "https://gpu.example:8443"
        and c.headers["X-Organization-Id"] == "9"
    )
    assert c.http_client.versioned_url == "https://gpu.example:8443/v2"
    cloned = c.http_client.with_headers({"authorization": "Bearer k2", "X-Test": "1"})
    assert cloned._headers["authorization"] == "Bearer k2"
    assert "NativeHTTPClient" in repr(cloned) and "GPUStackClient" in repr(c)
    with c:
        _ = c.http_client.get_httpx_client()
        _ = c.http_client.get_async_httpx_client()

    async def _close_in_loop() -> None:
        c2 = gpustack_client.build_client(st)
        _ = c2.http_client.get_async_httpx_client()
        c2.close()
        await asyncio.sleep(0)

    asyncio.run(_close_in_loop())
    assert not gpustack_client.use_proxy_env_for_url("http://127.0.0.1:8080")
    assert gpustack_client.use_proxy_env_for_url("https://gpu.example")

    with (
        patch.dict(
            "os.environ", {"SSL_CERT_DIR": str(tmp_path / "missing")}, clear=False
        ),
        _BAD(errors.ConfigError),
    ):
        gpustack_client.tls_context()
    with patch.dict("os.environ", {"SSL_CERT_DIR": str(tmp_path)}, clear=False):
        assert gpustack_client.tls_context() is not None


@pytest.mark.parametrize(
    ("payloads", "expected_reason"),
    [
        (
            [{"items": [], "pagination": {"page": 1, "totalPage": "bad"}}],
            "pagination_incomplete",
        ),
        (
            [{"items": [], "pagination": {"page": 1, "totalPage": 2000}}],
            "pagination_limit_exceeded",
        ),
        (
            [{"items": [], "pagination": {"page": 2, "totalPage": 1}}],
            "pagination_page_mismatch",
        ),
        (
            [
                {
                    "items": [{"id": 1}],
                    "pagination": {"page": 1, "perPage": 1, "totalPage": 2, "total": 2},
                },
                {
                    "items": [{"id": 2}],
                    "pagination": {"page": 2, "perPage": 1, "totalPage": 3, "total": 2},
                },
            ],
            "pagination_changed",
        ),
        (
            [
                {
                    "items": [{"id": 1}],
                    "pagination": {"page": 1, "perPage": 1, "totalPage": 1, "total": 9},
                }
            ],
            "pagination_total_mismatch",
        ),
        (
            [
                {
                    "items": [{"id": 1}],
                    "pagination": {"page": 1, "perPage": 1, "totalPage": 2, "total": 2},
                },
                {
                    "items": [{"id": 1}],
                    "pagination": {"page": 2, "perPage": 1, "totalPage": 2, "total": 2},
                },
            ],
            "pagination_duplicate_identity",
        ),
    ],
)
def test_collection_pages_validation_errors(
    payloads: list[dict], expected_reason: str
) -> None:
    pages = gpustack_adapter.CollectionPages("models")
    with _BAD(errors.APIError) as exc:
        for i, pl in enumerate(payloads, 1):
            pages.more(pl, pl["items"], i)
    assert (
        exc.value.code == "inventory_incomplete"
        and exc.value.details["reason"] == expected_reason
    )


def test_management_transport_policy_and_adapter_crud() -> None:
    pol = gpustack_adapter.MANAGEMENT_TRANSPORT_POLICY
    assert pol.list_path("model_files") == "/v2/model-files"
    assert (
        pol.collection_supports_legacy_write("models")
        and pol.legacy_path("/v2/models/1") == "/models/1"
    )
    doc = {"paths": {"/models": {"get": {}}, "/v2/clusters": {"get": {}}}}
    assert pol.select_path(method="GET", path="/v2/models", document=doc) == "/models"
    assert (
        pol.select_path(method="GET", path="/v2/clusters", document=doc)
        == "/v2/clusters"
    )

    svc = FakeGPUStackService()
    adp = gpustack_adapter.adapt_client(svc.client)
    assert gpustack_adapter.adapt_client(adp) is adp
    assert adp.requested_organization_id() is None
    assert adp.connection_identity()["server_url"] == "https://gpu.example"
    assert adp.get_openapi_json(refresh=True)["info"]["version"] == "2.3.1"
    assert adp.get_openapi_json(refresh=False)["info"]["version"] == "2.3.1"

    svc.models[11] = {**svc.models[10], "id": 11, "name": "m2"}
    ms = adp.list_items_json(
        "models", resource_name="models", params={"perPage": 1}, paginate=True
    )
    assert len(ms) == 2 and adp.extract_items([make_model()], "models") == [
        make_model()
    ]

    svc.status_overrides[("GET", "/v2/model_files")] = 404
    ok_mf = {"items": [make_model()], "pagination": {"page": 1, "totalPage": 1}}
    svc.status_overrides[("GET", "/v2/model-files")] = httpx.Response(200, json=ok_mf)
    assert len(adp.list_items_json("model_files", resource_name="model files")) == 1
    svc.status_overrides.clear()

    m_pay = {"name": "m3", "source": "local_path", "local_path": "/m3", "cluster_id": 1}
    created = adp.create_item("models", m_pay, resource_name="model")
    upd = adp.update_item_json(
        "models", created["id"], {"description": "d"}, resource_name="model"
    )
    assert upd["description"] == "d"
    assert (
        adp.delete_item(
            "models", created["id"], resource_name="model", return_status=True
        )
        == 204
    )
    with _BAD(errors.DependencyError):
        adp.request("GET", "https://other.example/v2/models")
    assert adp.post_json("/v2/models", {**m_pay, "name": "m4"})["name"] == "m4"

    for st, exp_code in (
        (401, "remote_access_denied"),
        (403, "remote_access_denied"),
        (404, "remote_not_found"),
        (408, "remote_unavailable"),
        (409, "remote_conflict"),
        (429, "remote_unavailable"),
        (502, "remote_unavailable"),
        (503, "remote_unavailable"),
        (422, "api_error"),
    ):
        svc.status_overrides[("GET", "/v2/models/999")] = httpx.Response(
            st, headers={"Retry-After": "2"} if st == 429 else {}, json={}
        )
        with _BAD(errors.APIError) as e_st:
            adp.get_item_json("models", 999, resource_name="model")
        assert e_st.value.code == exp_code
    for bad_r in (httpx.Response(200, content=b"{bad"), httpx.Response(200, json=[1])):
        svc.status_overrides[("GET", "/v2/models/999")] = bad_r
        with _BAD(errors.APIError):
            adp.get_item_json("models", 999, resource_name="model")
    svc.status_overrides[("GET", "/v2/models/999")] = httpx.ConnectError("refused")
    with _BAD(errors.APIError) as e_ce:
        adp.get_item_json("models", 999, resource_name="model")
    assert e_ce.value.code == "remote_unavailable"
    svc.status_overrides[("PUT", "/v2/models/10")] = httpx.ReadTimeout("timeout")
    with _BAD(errors.APIError) as e_to:
        adp.update_item_json("models", 10, {"description": "x"}, resource_name="model")
    assert (
        e_to.value.code == "remote_unavailable"
        and getattr(e_to.value, "_gpustack_write_submitted", None) is True
    )

    PydValErr = type(
        "ValidationError", (Exception,), {"__module__": "pydantic.error_wrappers"}
    )
    sdk_col = SimpleNamespace(
        list=lambda use_cache=False: [{"id": 1}],
        get=lambda i, use_cache=False: {"id": i},
        update=lambda i, b: (_ for _ in ()).throw(PydValErr("bad")),
    )
    sdk_adp = gpustack_adapter.GPUStackAdapter(SimpleNamespace(models=sdk_col))
    assert sdk_adp.list_items_json("models", resource_name="models") == [{"id": 1}]
    assert sdk_adp.get_item_json("models", 5, resource_name="model")["id"] == 5
    with _BAD(errors.APIError) as e_pyd:
        sdk_adp.update_item_json("models", 5, {"a": 1}, resource_name="model")
    assert e_pyd.value.code == "unsupported_response"
    with _BAD(errors.DependencyError):
        sdk_adp.list_items("models", resource_name="models", params={"x": 1})
    with _BAD(errors.DependencyError):
        gpustack_adapter.GPUStackAdapter(SimpleNamespace()).connection_identity()


def test_adapter_streaming_logs_eval_and_delete() -> None:
    svc = FakeGPUStackService()
    adp = svc.adapter
    assert (
        adp.evaluate_model_json({"cluster_id": 1}, timeout_seconds=5.0)["results"][0][
            "compatible"
        ]
        is True
    )
    for resp, code in (
        (httpx.Response(500, json={}), "api_error"),
        (
            httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=b"x"),
            "evaluation_response_invalid",
        ),
        (httpx.Response(200, content=b"{bad"), "evaluation_response_invalid"),
        (httpx.Response(200, json=[1]), "evaluation_response_invalid"),
        (httpx.ReadTimeout("t"), "evaluation_timeout"),
        (httpx.ConnectError("c"), "remote_unavailable"),
    ):
        svc.status_overrides[("POST", "/v2/model-evaluations")] = resp
        with _BAD(errors.APIError) as e_ev:
            adp.evaluate_model_json({}, timeout_seconds=5.0)
        assert e_ev.value.code == code
    svc.status_overrides.pop(("POST", "/v2/model-evaluations"))

    lp = "/v2/model-instances/20/logs"
    raw, hdrs = adp.stream_bounded_bytes(lp, max_bytes=1024)
    assert b"max_model_len" in raw and hdrs["content-type"] == "text/plain"
    with _BAD(errors.ValidationError):
        adp.stream_bounded_bytes("/v2/models", method="TRACE", max_bytes=10)
    with _BAD(errors.APIError) as e_sz:
        adp.stream_bounded_bytes(lp, max_bytes=3)
    assert e_sz.value.code == "log_response_too_large"
    svc.status_overrides[("GET", lp)] = httpx.ConnectError("drop")
    with _BAD(errors.APIError):
        adp.stream_bounded_bytes(lp, max_bytes=100)
    svc.status_overrides.pop(("GET", lp))

    r_tx = httpx.Response(200, content=b"abc", headers={"content-type": "text/plain"})
    ns_http = SimpleNamespace(get=lambda url, **kw: r_tx)
    ns_adp = gpustack_adapter.GPUStackAdapter(
        SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: ns_http))
    )
    assert ns_adp.stream_bounded_bytes("/v2/x", max_bytes=10)[0] == b"abc"
    with _BAD(errors.APIError):
        ns_adp.stream_bounded_bytes("/v2/x", max_bytes=1)

    chunks: list[bytes] = []
    assert (
        adp.download_instance_logs(20, write_chunk=chunks.append)["archive_format"]
        == "log"
    )
    dl_p = "/v2/model-instances/20/logs/download"
    r_zip = httpx.Response(
        200,
        headers={"content-type": "application/octet-stream"},
        content=b"PK\x03\x04zip",
    )
    svc.status_overrides[("GET", dl_p)] = r_zip
    assert (
        adp.download_instance_logs(20, write_chunk=lambda _: None)["archive_format"]
        == "zip"
    )
    svc.status_overrides[("GET", dl_p)] = httpx.ConnectError("dl")
    with _BAD(errors.APIError):
        adp.download_instance_logs(20, write_chunk=lambda _: None)
    svc.status_overrides.pop(("GET", dl_p))

    with adp.stream_logs(20, params={"tail": 10}) as resp:
        assert resp.status_code == 200
    svc.status_overrides[("GET", lp)] = 503
    with _BAD(errors.APIError), adp.stream_logs(20, params={"tail": 10}):
        pass
    with _BAD(errors.APIError):
        adp.read_runtime_logs(20, tail=50, max_bytes=1000)
    svc.status_overrides.pop(("GET", lp))
    assert "max_model_len" in adp.read_runtime_logs(20, tail=50, max_bytes=1000)
    seen_rng_params: list[dict[str, str]] = []

    def _rng_logs(req: httpx.Request) -> httpx.Response:
        seen_rng_params.append(dict(req.url.params))
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            text="INFO startup max_model_len=131072\n",
        )

    svc.status_overrides[("GET", lp)] = _rng_logs
    assert "max_model_len" in adp.read_runtime_logs(
        20, offset=0, limit=500, max_bytes=1000
    )
    assert seen_rng_params == [
        {"offset": "0", "limit": "500", "follow": "false", "previous": "false"}
    ]
    svc.status_overrides.pop(("GET", lp))
    for r_kw in (
        {"tail": 0},
        {"max_bytes": 0},
        {"offset": -1, "limit": 10},
        {"offset": 0, "limit": 0},
        {"offset": 0},
        {"limit": 10},
        {"tail": 10, "offset": 0, "limit": 10},
    ):
        with _BAD(errors.ValidationError):
            adp.read_runtime_logs(20, **r_kw)

    with _BAD(errors.UserActionRequiredError):
        adp.validate_restricted_inference_key("mgmt-secret-key")
    assert (
        adp.validate_restricted_inference_key("inf-only-key")["management_key_reused"]
        is False
    )

    dp = "/v2/model-instances/20"
    for ov_d, code_d in ((403, "remote_access_denied"), (404, "remote_not_found")):
        svc.status_overrides[("DELETE", dp)] = ov_d
        with _BAD(errors.APIError) as e_del:
            adp.delete_runtime_instance_once(20, timeout_seconds=2.0)
        assert e_del.value.code == code_d
    svc.status_overrides.pop(("DELETE", dp))
    adp.delete_runtime_instance_once(20, timeout_seconds=2.0)
    assert 20 not in svc.instances


def test_watch_stream_sse_snapshots_and_limits() -> None:
    p = argparse.ArgumentParser()
    watch_stream.register_watch_options(p)
    ns = p.parse_args(["--watch", "--watch-timeout", "10", "--max-events", "5"])
    watch_stream.validate_watch_arguments(ns, output_mode="json")
    with _BAD(SystemExit):
        p.parse_args(["--watch-timeout", "0"])

    svc = FakeGPUStackService()
    svc.stream_events = [
        ": keepalive",
        'data: {"type": "heartbeat", "data": {}}',
        'data: {"type": "added",',
        'data: "data": {"id": 10, "name": "demo", "api_key": "secret"}, "changed_fields": {"name": ["old", "demo"], "token": ["a", "b"], "nested": [{"password": "x"}]}}',
        'data: {"items": [{"id": 10, "name": "demo"}], "pagination": {"page": 1}}',
        "data: not-json",
        "data: [DONE]",
    ]
    buf, evs_kw = StringIO(), {"resource_name": "models", "scrub_item": lambda x: x}
    evs = EventStream(buf, jsonl=True, identity={"server_url": "https://gpu.example"})

    def _wc(ev_s, **kw):
        return watch_stream.watch_collection(
            svc.client, "models", events=ev_s, **evs_kw, **kw
        )

    res = _wc(evs, params={"sort_by": "name"}, max_events=5)
    assert res["reason"] == "stream_ended" and res["event_count"] == 2
    assert "secret" not in buf.getvalue()

    txt_buf = StringIO()
    res2 = _wc(EventStream(txt_buf, jsonl=False), max_events=1)
    assert (
        res2["reason"] == "max_events" and "created: models id=10" in txt_buf.getvalue()
    )

    for bad_kw in ({"watch_timeout": 0}, {"max_events": 0}):
        with _BAD(errors.ArgumentError):
            _wc(evs, **bad_kw)

    bad_streams = [
        (
            httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=b"x"),
            "watch_encoding_unsupported",
            32,
            200,
        ),
        (httpx.Response(200, text="x" * 64 + "\n"), "watch_line_too_large", 32, 200),
        (
            httpx.Response(200, text="data: {}\n" * 10),
            "watch_stream_too_large",
            200,
            40,
        ),
        (403, "remote_access_denied", 200, 200),
    ]
    for ov, code, ml, ms in bad_streams:
        svc.status_overrides[("GET", "/v2/models")] = ov
        with _BAD(errors.APIError) as e_w:
            _wc(evs, max_line_bytes=ml, max_stream_bytes=ms)
        assert e_w.value.code == code


def test_watch_stream_runtime_timeout_and_incomplete_line_limit() -> None:
    svc = FakeGPUStackService()

    class _ChunkStream(httpx.SyncByteStream):
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        def __iter__(self):
            yield from self._chunks

    def _run_watch(stream_chunks: list[bytes], **kw):
        buf = StringIO()
        svc.status_overrides[("GET", "/v2/models")] = httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=_ChunkStream(stream_chunks),
        )
        res = watch_stream.watch_collection(
            svc.client,
            "models",
            resource_name="models",
            events=EventStream(buf, jsonl=True),
            scrub_item=lambda x: x,
            **kw,
        )
        return res, buf.getvalue()

    # Exit via watch_timeout before processing an arriving chunk (line 142).
    ticks_pre = iter([0.0, 10.0])
    with patch.object(watch_stream, "monotonic", side_effect=lambda: next(ticks_pre)):
        res_pre, out_pre = _run_watch(
            [b'data: {"type": "added", "data": {"id": 10, "name": "demo"}}\n'],
            watch_timeout=5.0,
            max_events=5,
        )
    assert res_pre["reason"] == "watch_timeout" and res_pre["event_count"] == 0
    assert '"reason": "watch_timeout"' in out_pre

    # Exit via watch_timeout between events inside a single chunk (line 152).
    two_events = (
        b'data: {"type": "added", "data": {"id": 10, "name": "demo"}}\n'
        b'data: {"type": "added", "data": {"id": 11, "name": "demo2"}}\n'
    )
    ticks_mid = iter([0.0, 1.0, 6.0])
    with patch.object(watch_stream, "monotonic", side_effect=lambda: next(ticks_mid)):
        res_mid, out_mid = _run_watch([two_events], watch_timeout=5.0, max_events=5)
    assert res_mid["reason"] == "watch_timeout" and res_mid["event_count"] == 1
    assert '"reason": "watch_timeout"' in out_mid

    # Incomplete-line buffer without a newline exceeds max_line_bytes (lines 153-154).
    with _BAD(errors.APIError) as exc_line:
        _run_watch([b"x" * 20, b"x" * 20], max_line_bytes=32, max_stream_bytes=200)
    assert exc_line.value.code == "watch_line_too_large"
    assert exc_line.value.details["max_line_bytes"] == 32
    assert exc_line.value.details["line_bytes"] == 40


@pytest.mark.slow
def test_slow_aclose_delete_timeout_and_watch_read_timeout() -> None:
    svc = FakeGPUStackService()
    aclose_called = False

    class _SlowAsync(httpx.AsyncClient):
        async def aclose(self) -> None:
            nonlocal aclose_called
            aclose_called = True
            raise TimeoutError("aclose timed out")

    svc.client.inference_client_factory = lambda: _SlowAsync(
        base_url=svc.base_url, transport=httpx.MockTransport(svc.handler)
    )
    svc.adapter.delete_runtime_instance_once(20, timeout_seconds=1.0)
    assert aclose_called is True and 20 not in svc.instances

    svc.instances[21] = {**(svc.instances.get(20) or {}), "id": 21}
    svc.status_overrides[("DELETE", "/v2/model-instances/21")] = httpx.ReadTimeout(
        "lost"
    )
    with _BAD(errors.APIError) as exc:
        svc.adapter.delete_runtime_instance_once(21, timeout_seconds=1.0)
    assert exc.value.code == "remote_unavailable"

    svc.status_overrides[("GET", "/v2/models")] = httpx.ReadTimeout("slow")
    with _BAD(errors.APIError) as w_exc:
        watch_stream.watch_collection(
            svc.client,
            "models",
            resource_name="models",
            events=EventStream(StringIO(), jsonl=True),
            scrub_item=lambda x: x,
        )
    assert w_exc.value.code == "remote_unavailable"


def test_watch_sse_recovers_after_corrupt_frame_and_handles_bad_types() -> None:
    import json

    s = FakeGPUStackService()
    for bad, exp_events in (
        ('{"type":', 1),
        (json.dumps({"type": [], "data": {}}), 1),
        (json.dumps({"type": True, "data": {}}), 1),
    ):
        body = (
            f"data: {bad}\n\n"
            f"data: {json.dumps({'type': 'updated', 'data': {'id': 10}})}\n\n"
        )
        s.status_overrides[("GET", "/v2/models")] = httpx.Response(
            200, text=body, headers={"Content-Type": "text/event-stream"}
        )
        res = watch_stream.watch_collection(
            s.client,
            "models",
            resource_name="models",
            scrub_item=dict,
            events=EventStream(StringIO(), jsonl=True),
        )
        assert res["event_count"] == exp_events
        assert res["reason"] == "stream_ended"
