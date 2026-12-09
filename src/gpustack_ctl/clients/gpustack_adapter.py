"""Compatibility adapter, pagination validation, and path policy."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from inspect import signature
from typing import Any, NoReturn
from urllib.parse import urlsplit

import httpx

from ..core import errors, value_utils
from .gpustack_client import GPUStackClient

MAX_PAGES, MAX_ITEMS, _UNSET = 1000, 100_000, object()
# Keep 400/422/500 unmapped so Exit 4 api_error stays above Exit 2.
HTTP_ERROR_CODE_MAP = (
    dict.fromkeys((401, 403), "remote_access_denied")
    | {404: "remote_not_found", 409: "remote_conflict"}
    | dict.fromkeys((408, 429, 502, 503, 504), "remote_unavailable")
)
_CM, _ID_HDR = HTTP_ERROR_CODE_MAP, {"Accept-Encoding": "identity"}
_READ_M = frozenset(("GET", "HEAD", "OPTIONS"))
_HTTP_VERBS = frozenset(("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"))
_TR_BASE = (ConnectionError, ConnectionResetError, TimeoutError)


def _w(text: str, sep: str | None = None) -> frozenset[str]:
    return frozenset(text.split(sep))


_HTTP_COLLECTIONS = _w(
    "api_keys benchmarks cache_providers cache_service_instances cache_services "
    "clusters draft_models gpu_devices inference_backends model_files "
    "model_instances model_providers model_route_targets model_routes "
    "model_sets models pd_modes users workers"
)
_TR_NAMES = _w(
    "ConnectError ConnectTimeout ConnectionError NetworkError PoolTimeout "
    "ProtocolError ReadError ReadTimeout RemoteProtocolError TimeoutException "
    "TimeoutError TransportError WriteError WriteTimeout"
)
_TR_NEEDLES = _w(
    "connection refused|connection reset|connection aborted|network is unreachable|"
    "failed to establish a new connection|temporarily unavailable|timed out",
    "|",
)


def _api(msg: str, code: str = "api_error", d: Any = None) -> errors.APIError:
    return errors.APIError(msg, code=code, details={} if d is None else d)


def _dep(msg: str, d: Any = None) -> errors.DependencyError:
    return errors.DependencyError(msg, details=d)


def _pos_int(val: Any, key: str) -> None:
    if type(val) is not int or val <= 0:
        raise errors.ValidationError(f"Invalid {key}.", details={key: val})


def _bad_enc(hdrs: Any) -> str | None:
    hv = value_utils.header_value(hdrs, "Content-Encoding") or "identity"
    return None if (enc := hv.strip().lower()) in {"", "identity"} else enc


def _cp(col: str, item_id: Any = None) -> str:
    return f"/v2/{col.replace('_', '-')}" + ("" if item_id is None else f"/{item_id}")


def _sig_params(fn: Any) -> tuple[bool, Mapping[str, Any]]:
    try:
        ps = signature(fn).parameters
    except (TypeError, ValueError):
        return False, {}
    return any(p.kind == p.VAR_KEYWORD for p in ps.values()), ps


def _read_chunks(resp: Any, cap: int, on_chunk: Any, on_over: Any, sz=None) -> int:
    total = 0
    it = resp.iter_bytes() if sz is None else resp.iter_bytes(chunk_size=sz)
    for chunk in it:
        if chunk:
            if total + len(chunk) > cap:
                raise on_over(total) if callable(on_over) else on_over
            on_chunk(chunk)
            total += len(chunk)
    return total


def _path_match(ps: list[str], tmpl: str) -> bool:
    exp = tmpl.strip("/").split("/")
    if len(ps) != len(exp):
        return False
    return all(
        a == b or (b[:1] == "{" and b[-1:] == "}") for a, b in zip(ps, exp, strict=True)
    )


class CollectionPages:
    """Validate pagination metadata so incomplete pages fail cleanly."""

    def __init__(self, resource: str) -> None:
        self.resource, self.count, self.ids = resource, 0, set()
        self.total_pages = self.total_items = self.page_size = None

    def more(self, payload: Any, items: list[Any], page: int) -> bool:
        gf = value_utils.get_field
        pag = gf(payload, "pagination")
        pg, rep = gf(pag, "totalPage"), gf(pag, "page", page)
        tot, pp = gf(pag, "total"), gf(pag, "perPage")

        def need(ok: bool, r: str) -> None:
            if not ok:
                self.fail(r, page)

        def chk(val: Any, cur: Any, lo: int, hi: int | None, bad: str) -> Any:
            need(val is not None or cur is None, "pagination_incomplete")
            if val is None:
                return cur
            need(type(val) is int and val >= lo and (hi is None or val <= hi), bad)
            need(cur in (None, val), "pagination_changed")
            return val

        need(type(pg) is int and pg >= 0, "pagination_incomplete")
        need(pg <= MAX_PAGES, "pagination_limit_exceeded")
        need(type(rep) is int and rep == page, "pagination_page_mismatch")
        need(self.total_pages in (None, pg), "pagination_changed")
        self.total_pages = pg
        self.total_items = chk(
            tot, self.total_items, 0, MAX_ITEMS, "pagination_total_invalid"
        )
        lo = max(1, len(items))
        self.page_size = chk(
            pp, self.page_size, lo, None, "pagination_page_size_invalid"
        )
        if (p_sz := self.page_size) is not None and tot is not None and pp is not None:
            ok_t = pg == (tot + p_sz - 1) // p_sz or (tot == 0 and pg in (0, 1))
            need(ok_t, "pagination_total_mismatch")
        need(not (pg == 0 and (page != 1 or items)), "pagination_incomplete")
        need(not ((page < pg or page > 1) and not items), "pagination_incomplete")
        for it in items:
            if type(ident := gf(it, "id")) in (int, str):
                need(ident not in self.ids, "pagination_duplicate_identity")
                self.ids.add(ident)
        self.count += len(items)
        need(self.count <= MAX_ITEMS, "pagination_limit_exceeded")
        if page >= pg and self.total_items is not None:
            need(self.count == self.total_items, "pagination_total_mismatch")
        return page < pg

    def fail(self, reason: str, page: int) -> NoReturn:
        d = {"reason": reason, "resource": self.resource, "page": page}
        d["observed_items"] = self.count
        msg = "GPUStack inventory is incomplete; it cannot authorize a write."
        raise _api(msg, "inventory_incomplete", d)


class ManagementTransportPolicy:
    """Narrow compatibility path policy for management collections."""

    def __init__(self, list_fallback_paths: dict[str, str], write_fb: frozenset[str]):
        self.list_fallback_paths = list_fallback_paths
        self.write_fallback_collections = write_fb

    def list_path(self, collection_name: str) -> str | None:
        return self.list_fallback_paths.get(collection_name)

    def select_path(self, *, method: str, path: str, document: Any) -> str:
        """Select a legacy path when OpenAPI declares it and omits /v2."""
        paths = document.get("paths") if isinstance(document, Mapping) else None
        if not (path.startswith("/v2/") and isinstance(paths, Mapping)):
            return path
        m, leg = method.lower(), path[3:]

        def has(c: str) -> bool:
            ps = c.strip("/").split("/")
            return any(
                isinstance(op, Mapping) and m in op and _path_match(ps, t)
                for t, op in paths.items()
                if isinstance(t, str)
            )

        return leg if not has(path) and has(leg) else path

    def collection_supports_legacy_write(self, collection_name: str) -> bool:
        return collection_name in self.write_fallback_collections

    @staticmethod
    def legacy_path(path: str) -> str:
        return path[3:] if path.startswith("/v2/") else path


_FB_P = {
    "inference_backends": "/v2/inference-backends",
    "model_route_targets": "/v2/model-route-targets",
    "model_files": "/v2/model-files",
}
_FB_W = _w("models model_routes model_route_targets api_keys")
MANAGEMENT_TRANSPORT_POLICY = ManagementTransportPolicy(_FB_P, _FB_W)


def adapt_client(client: Any) -> GPUStackAdapter:
    """Wrap a raw client unless it is already adapted."""
    return client if isinstance(client, GPUStackAdapter) else GPUStackAdapter(client)


class _WriteAttempt:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled, self.submitted = enabled, False

    def __enter__(self) -> _WriteAttempt:
        return self

    def __exit__(self, _t: Any, err: Any, _tb: Any) -> None:
        if self.enabled and err is not None:
            err.__dict__.setdefault("_gpustack_write_submitted", self.submitted)


class _JSONRequestBody:
    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def model_dump(self, mode: str = "json") -> Any:
        return value_utils.jsonable(self.payload)

    def model_dump_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"))


class GPUStackAdapter:
    """Adapter normalizing collection SDK and native HTTPX access."""

    def __init__(self, client: Any) -> None:
        self._client, self._openapi_cache = client, None

    def _has_http(self, method: str) -> bool:
        try:
            c = self._get_httpx_client()
        except errors.DependencyError:
            return False
        m = getattr(c, method.lower(), None)
        return callable(m) or callable(getattr(c, "request", None))

    def _paginate(self, fetch, res, params, pag, req_d=False, pge=False, cb=None):
        merged, pages, page = [], CollectionPages(res) if pag else None, 1
        while True:
            pp = dict(params)
            if pag:
                pp |= {"page": page, "perPage": params.get("perPage", 200)}
            try:
                payload = fetch(pp)
                items = self.extract_items(payload, res)
                if req_d and not all(isinstance(i, dict) for i in items):
                    raise _api(f"Bad {res}.", "api_error", {"resource": res})
            except errors.APIError as exc:
                if pge:
                    exc.details["page"] = page
                raise
            more = pages.more(payload, items, page) if pages is not None else False
            merged.extend(items)
            if cb is not None:
                cb(items)
            if not more:
                return merged
            page += 1

    def list_items(self, col_name: str, *, resource_name: str, **kw: Any):
        rp, pag = dict(kw.get("params") or {}), bool(kw.get("paginate", False))
        try:
            col = self._get_collection(col_name, require_list=True)
        except errors.DependencyError as exc:
            orig, fb = exc.details, MANAGEMENT_TRANSPORT_POLICY.list_path(col_name)
            if not isinstance(self._client, GPUStackClient) and fb is not None:

                def fetch(pp):
                    try:
                        return self.get_json(fb, params=pp)
                    except errors.APIError as err:
                        if err.code != "remote_not_found":
                            raise
                        d = {"missing_attribute": col_name, "fallback_path": fb}
                        d |= {"missing_method": f"{col_name}.list", "params": pp}
                        d |= {"resource": resource_name, "original_error": orig}
                        raise _dep(f"{col_name}.list() unavailable.", d) from err

            elif col_name in _HTTP_COLLECTIONS and self._has_http("GET"):
                p = _cp(col_name)

                def fetch(pp):
                    return self.get_json(p, params=pp or None)

            else:
                raise
            return self._paginate(fetch, resource_name, rp, pag)
        akw, ps = _sig_params(col.list)
        has_p, has_c = "params" in ps or akw, "use_cache" in ps or akw

        def call(pp):
            ak: dict[str, Any] = {"use_cache": False} if has_c else {}
            if has_p:
                ak["params"] = pp or None
            elif pp:
                d = {"collection": col_name, "params": pp}
                raise _dep(f"Client cannot filter {col_name}.list().", d)
            try:
                return col.list(**ak)
            except Exception as exc:
                d = {"collection": col_name, "resource": resource_name}
                self._raise_mapped(exc, "list", {**d, "operation": "list"})
                raise

        return self._paginate(call, resource_name, rp, pag)

    def list_items_json(self, col_name: str, *, resource_name: str, **kw: Any):
        """List a collection via HTTP JSON, falling back to collection methods."""
        rp = dict(kw.get("params") or {})
        pag, cb = bool(kw.get("paginate", False)), kw.get("on_page")
        pri, fb = _cp(col_name), MANAGEMENT_TRANSPORT_POLICY.list_path(col_name)
        paths = [pri, *([fb] if fb and fb != pri else [])]
        try:
            for idx, p in enumerate(paths):
                try:

                    def _fetch(pp, q=p):
                        return self.get_json(q, params=pp or None)

                    return self._paginate(
                        _fetch, resource_name, rp, pag, True, True, cb
                    )
                except errors.APIError as exc:
                    st = exc.details.get("status_code")
                    ok4 = exc.code == "remote_not_found" or st in {404, 405}
                    more = idx + 1 < len(paths)
                    if not (more and exc.details.get("page") == 1 and ok4):
                        raise
            raise AssertionError("unreachable")
        except errors.DependencyError:
            kws = {"resource_name": resource_name, "params": rp, "paginate": pag}
            out = [value_utils.jsonable(i) for i in self.list_items(col_name, **kws)]
            if not all(isinstance(i, dict) for i in out):
                d = {"resource": resource_name}
                raise _api(f"Bad {resource_name}.", "api_error", d) from None
            if cb is not None:
                cb(out)
            return out

    def _fb(self, col, op, res, method, item_id=None, payload=_UNSET, write=False):
        c = getattr(self._client, col, None)
        if c is not None and callable(fn := getattr(c, op, None)):
            with _WriteAttempt(enabled=write) as attempt:
                args = (item_id,) if item_id is not None else ()
                if payload is not _UNSET:
                    args = (*args, _JSONRequestBody(value_utils.jsonable(payload)))
                attempt.submitted = True
                try:
                    return fn(*args) if write else fn(*args, use_cache=False)
                except Exception as exc:
                    d = {"collection": col, "resource": res, "operation": op}
                    if item_id is not None:
                        d["item_id"] = item_id
                    self._raise_mapped(exc, op, d)
                    raise
        pol = MANAGEMENT_TRANSPORT_POLICY
        leg = op == "delete" and pol.collection_supports_legacy_write(col)
        if (col in _HTTP_COLLECTIONS or leg) and self._has_http(method):
            p = _cp(col, item_id)
            if op == "get":
                return self.get_json(p)
            if op == "create":
                return self.post_json(p, payload)
            jp = payload if op == "update" else None
            resp = self.request(method, p, json_payload=jp)
            return self._decode(resp, p, res) if op == "update" else resp
        with _WriteAttempt(enabled=write):
            self._get_collection(col, require_list=False)
            d = {"missing_method": f"{col}.{op}"}
            raise _dep(f"Client omits {col}.{op}().", d)

    def _item_json(self, col: str, item_id: int, res: str, p: Any = _UNSET):
        path = _cp(col, item_id)
        try:
            if p is _UNSET:
                return self.get_json(path)
            return self._decode(self.request("PUT", path, json_payload=p), path, res)
        except errors.DependencyError as exc:
            if p is _UNSET:
                raw = self.get_item(col, item_id, resource_name=res)
            else:
                d = exc.details
                miss = "missing_attribute" in d or "missing_method" in d
                sub = getattr(exc, "_gpustack_write_submitted", None)
                if sub is not False or not miss:
                    raise
                raw = self.update_item(col, item_id, p, resource_name=res)
            if not isinstance(out := value_utils.jsonable(raw), dict):
                d = {"resource": res, "item_id": item_id}
                raise _dep(f"Unexpected {res} payload.", d) from None
            return out

    def get_item(self, col: str, item_id: int, *, resource_name: str):
        return self._fb(col, "get", resource_name, "GET", item_id)

    def get_item_json(self, col: str, item_id: int, *, resource_name: str):
        return self._item_json(col, item_id, resource_name)

    def get_openapi_json(self, *, refresh: bool = False):
        if refresh or self._openapi_cache is None:
            self._openapi_cache = None
            base = getattr(self._client, "base_url", None)
            ok = isinstance(base, str) and base.strip()
            root = value_utils.derive_public_server_base(base) if ok else ""
            self._openapi_cache = self.get_json(f"{root}/openapi.json")
        return self._openapi_cache

    def create_item(self, col: str, payload: Any, *, resource_name: str):
        return self._fb(col, "create", resource_name, "POST", None, payload, True)

    def update_item(self, col: str, item_id: int, p: Any, *, resource_name: str):
        return self._fb(col, "update", resource_name, "PUT", item_id, p, True)

    def update_item_json(self, col: str, item_id: int, p: Any, *, resource_name: str):
        return self._item_json(col, item_id, resource_name, p)

    def delete_item(
        self, col: str, item_id: int, *, resource_name: str, return_status=False
    ):
        res = self._fb(col, "delete", resource_name, "DELETE", item_id, write=True)
        if not return_status:
            return None
        raw = res.get("status_code") if isinstance(res, dict) else res
        raw = raw if type(raw) is int else getattr(res, "status_code", None)
        return value_utils.int_or_none(raw, coerce=True)

    @staticmethod
    def _decode(resp, path, res=None, allow_list=True):
        d = {"path": path} if res is None else {"path": path, "resource": res}
        try:
            dec = resp.json()
        except (errors.APIError, errors.DependencyError):
            raise
        except Exception as exc:
            raise _api("GPUStack returned invalid JSON.", "api_error", d) from exc
        if not isinstance(dec, (dict, list) if allow_list else dict):
            raise _api("GPUStack returned non-object JSON.", "api_error", d)
        return dec

    def get_json(self, path: str, *, params=None):
        return self._decode(self.request("GET", path, params=params), path, None, False)

    def post_json(self, path: str, payload: Any, *, headers=None):
        resp = self.request("POST", path, json_payload=payload, headers=headers)
        return self._decode(resp, path)

    def _val_hdrs(self, hdrs, path, cap, lc, l_msg, ec):
        if (enc := _bad_enc(hdrs)) is not None:
            d = {"path": path, "content_encoding": enc, "reason": ec}
            raise _api("Compressed response unsupported.", ec, d)
        decl = value_utils.header_value(hdrs, "Content-Length")
        s = decl.strip() if decl is not None else ""
        if s.isascii() and s.isdigit() and int(s) > cap:
            d = {"path": path, "max_bytes": cap, "content_length": int(s), "reason": lc}
            raise _api(l_msg, lc, d)
        if not hasattr(hdrs, "items"):
            return {}
        return {str(k).lower(): str(v) for k, v in hdrs.items()}

    def _bounded_stream(self, method, path, client, cap, on_chunk, kw, cfg):
        lc, l_msg, ec, st_msg, bkey = cfg
        tgt = self._request_target(method.lower(), path, client)
        with client.stream(method, tgt, **kw) as resp:
            raw_st = getattr(resp, "status_code", None)
            st = value_utils.int_or_none(raw_st, coerce=True) or 0
            if not 200 <= st < 300:
                d = {"path": path, "status_code": st, "response_body_omitted": True}
                raise _api(st_msg, _CM.get(st, "api_error"), d)
            rh = getattr(resp, "headers", None)
            hdrs = self._val_hdrs(rh, path, cap, lc, l_msg, ec)

            def on_over(n: int) -> errors.APIError:
                d = {"path": path, "max_bytes": cap, bkey: n, "reason": lc}
                return _api(l_msg, lc, d)

            return _read_chunks(resp, cap, on_chunk, on_over), hdrs

    def _stream_hc(self, msg: str, det: Any = None) -> Any:
        c = self._get_httpx_client()
        if not callable(getattr(c, "stream", None)):
            raise _dep(msg, det)
        return c

    def evaluate_model_json(self, payload: Any, *, timeout_seconds: float):
        d0 = {"evaluation_requests": 0, "request_outcome": "not_sent"}
        c = self._stream_hc("Evaluation requires streaming transport.", d0)
        tgt = self._request_target("post", "/v2/model-evaluations", c)
        hdrs = {"Content-Type": "application/json", **_ID_HDR}
        kw = {"content": json.dumps(payload, allow_nan=False), "headers": hdrs}
        kw |= {"timeout": timeout_seconds, "follow_redirects": False}
        buf, ok = bytearray(), {"request_outcome": "succeeded"}
        unk, inv = {"request_outcome": "unknown"}, "evaluation_response_invalid"
        try:
            with c.stream("POST", tgt, **kw) as resp:
                if not 200 <= (st := resp.status_code) < 300:
                    d = {"status_code": st, "request_outcome": "failed"}
                    d["remote_execution_unknown"] = st >= 500 or st == 408
                    raise _api("Evaluation rejected.", _CM.get(st, "api_error"), d)
                if _bad_enc(resp.headers) is not None:
                    raise _api("Bad evaluation encoding.", inv, ok)
                err = _api("Response too large.", "evaluation_response_too_large", ok)
                _read_chunks(resp, 2_000_000, buf.extend, err, 65536)
            res = value_utils.strict_json_loads(buf)
        except (ValueError, UnicodeError, RecursionError):
            raise _api("Invalid evaluation JSON.", inv, ok) from None
        except httpx.TimeoutException:
            raise _api("Evaluation timed out.", "evaluation_timeout", unk) from None
        except httpx.TransportError:
            raise _api("Evaluation failed.", "remote_unavailable", unk) from None
        if not isinstance(res, dict):
            raise _api("Non-object evaluation response.", inv, ok)
        return res

    @contextmanager
    def stream_logs(self, instance_id: int, *, params: Any):
        path = f"/v2/model-instances/{instance_id}/logs"
        c = self._stream_hc("HTTP client cannot stream logs.")
        to = httpx.Timeout(None, connect=10, write=10, pool=10)
        kw = {"params": {**params, "follow": "true"}, "timeout": to}
        kw["follow_redirects"] = False
        try:
            with c.stream("GET", self._request_target("get", path, c), **kw) as resp:
                if not 200 <= (st := resp.status_code) < 300:
                    ra = resp.headers.get("Retry-After")
                    d = {"status_code": st, "retry_after": ra, "path": path}
                    raise _api("Log stream failed.", _CM.get(st, "api_error"), d)
                yield resp
        except httpx.TransportError as exc:
            d = {"path": path, "exception_type": type(exc).__name__}
            raise _api("Log stream failed.", "remote_unavailable", d) from None

    def stream_bounded_bytes(self, path: str, **kw_in: Any):
        m, max_b = kw_in.get("method", "GET"), kw_in["max_bytes"]
        _pos_int(max_b, "max_bytes")
        norm = m.strip().upper() if isinstance(m, str) else ""
        if norm not in _HTTP_VERBS:
            raise errors.ValidationError("Unsupported method.", details={"method": m})
        params, jp = kw_in.get("params"), kw_in.get("json_payload")
        to = kw_in.get("timeout")
        lc = kw_in.get("too_large_code", "log_response_too_large")
        ec = kw_in.get("encoding_error_code", "log_download_encoding_unsupported")
        over = kw_in.get("too_large_message") or "Response exceeds the size limit."
        cfg = (lc, over, ec, "Request returned non-success status.", "bytes_read")
        c, m_low = self._get_httpx_client(), norm.lower()
        if callable(getattr(c, "stream", None)):
            kw: dict[str, Any] = {"headers": dict(_ID_HDR), "follow_redirects": False}
            if jp is not None:
                kw["headers"]["Content-Type"] = "application/json"
                kw["content"] = json.dumps(value_utils.jsonable(jp), allow_nan=False)
            for k, v in (("params", params), ("timeout", to)):
                if v is not None:
                    kw[k] = v
            chunks = bytearray()
            try:
                _, hdrs = self._bounded_stream(
                    norm, path, c, max_b, chunks.extend, kw, cfg
                )
                return bytes(chunks), hdrs
            except (errors.APIError, errors.DependencyError, errors.ValidationError):
                raise
            except Exception as exc:
                self._raise_mapped(exc, op := f"http_{m_low}", {"path": path})
                if not isinstance(exc, httpx.HTTPError):
                    raise
                et = type(exc).__name__
                d = {"path": path, "operation": op, "exception_type": et, "reason": et}
                raise _api("Stream unavailable.", "remote_unavailable", d) from exc
        akw, ps = _sig_params(getattr(c, m_low, None) or getattr(c, "request", None))
        rh = dict(_ID_HDR) if ("headers" in ps or akw) else None
        rt = to if isinstance(to, (int, float)) and ("timeout" in ps or akw) else None
        resp = self.request(
            norm, path, params=params, json_payload=jp, headers=rh, timeout=rt
        )
        hdrs = self._val_hdrs(getattr(resp, "headers", None), path, max_b, lc, over, ec)
        rc, txt = getattr(resp, "content", None), getattr(resp, "text", None)
        if isinstance(rc, (bytes, bytearray)):
            raw = bytes(rc)
        else:
            raw = str(txt or "").encode("utf-8", "replace")
        if len(raw) > max_b:
            d = {"path": path, "max_bytes": max_b, "bytes_read": len(raw), "reason": lc}
            raise _api(over, lc, d)
        return raw, hdrs

    def download_instance_logs(self, instance_id: int, **kw_in: Any):
        write_chunk, params = kw_in["write_chunk"], kw_in.get("params")
        max_b = kw_in.get("max_bytes", 104_857_600)
        _pos_int(instance_id, "instance_id")
        _pos_int(max_b, "max_bytes")
        c = self._stream_hc(
            "Log download requires stream().", {"missing_method": "http_client.stream"}
        )
        path, prefix = f"/v2/model-instances/{instance_id}/logs/download", bytearray()
        to = httpx.Timeout(None, connect=10.0, read=120.0, write=10.0, pool=10.0)
        p = dict(params) if params else None
        kw = {"params": p, "headers": _ID_HDR, "timeout": to}
        kw["follow_redirects"] = False

        def on_chunk(b: bytes) -> None:
            if len(prefix) < 4:
                prefix.extend(b[: 4 - len(prefix)])
            write_chunk(b)

        lc, ec = "log_download_too_large", "log_download_encoding_unsupported"
        l_msg, st_msg = "Log download exceeds limit.", "Log download failed."
        cfg = (lc, l_msg, ec, st_msg, "bytes_written")
        try:
            n, hdrs = self._bounded_stream("GET", path, c, max_b, on_chunk, kw, cfg)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            d = {"path": path, "reason": "log_download_transport_failed"}
            d["exception_type"] = type(exc).__name__
            raise _api("Log download failed.", "remote_unavailable", d) from None
        media = hdrs.get("content-type", "").split(";", 1)[0].strip().lower() or None
        is_log = media == "application/x-log"
        txt = media is not None and (media.startswith("text/") or is_log)
        zip_m = bytes(prefix[:4]) in {b"PK\x03\x04", b"PK\x05\x06"}
        fmt = "zip" if media == "application/zip" or (not txt and zip_m) else "log"
        return {"bytes_written": n, "content_type": media, "archive_format": fmt}

    def read_runtime_logs(
        self,
        instance_id: int,
        *,
        tail: int | None = None,
        offset: int | None = None,
        limit: int | None = None,
        max_bytes: int = 4_000_000,
    ):
        ok_b = type(max_bytes) is int and 1 <= max_bytes <= 4_000_000
        if offset is not None or limit is not None:
            ok_args = (
                tail is None
                and type(offset) is int
                and offset >= 0
                and type(limit) is int
                and 1 <= limit <= 10_000
            )
            p = {
                "offset": offset,
                "limit": limit,
                "follow": "false",
                "previous": "false",
            }
        else:
            eff_tail = 2000 if tail is None else tail
            ok_args = type(eff_tail) is int and 1 <= eff_tail <= 50_000
            p = {"tail": eff_tail, "follow": "false", "previous": "false"}
        if not (ok_b and ok_args):
            raise errors.ValidationError("Runtime log bounds invalid.")
        c, path = self._get_httpx_client(), f"/v2/model-instances/{instance_id}/logs"
        url, chunks = f"{self.connection_identity()['server_url']}{path}", bytearray()
        kw = {"params": p, "headers": _ID_HDR, "timeout": 15.0}
        kw["follow_redirects"] = False
        try:
            with c.stream("GET", url, **kw) as resp:
                if (st := resp.status_code) != 200:
                    d = {"status_code": st, "reason": "runtime_log_request_failed"}
                    raise _api("Runtime logs unavailable.", "api_error", d)
                if _bad_enc(resp.headers) is not None:
                    d = {"reason": "runtime_log_encoding_unsupported"}
                    raise _api("Compressed logs unsupported.", "api_error", d)
                d = {"reason": "runtime_log_byte_limit", "max_bytes": max_bytes}
                err = _api("Runtime logs exceed limit.", "api_error", d)
                _read_chunks(resp, max_bytes, chunks.extend, err)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            d = {"path": path, "reason": "runtime_log_transport_failed"}
            d["exception_type"] = type(exc).__name__
            raise _api("Runtime logs unavailable.", "remote_unavailable", d) from None
        return bytes(chunks).decode("utf-8", errors="replace")

    def requested_organization_id(self) -> str | None:
        try:
            hdrs = getattr(self._get_httpx_client(), "headers", {})
        except errors.DependencyError:
            hdrs = getattr(self._client, "headers", {})
        v = value_utils.header_value(hdrs, "X-Organization-Id")
        return (v.strip() or None) if v is not None else None

    def connection_identity(self) -> dict[str, str | None]:
        c = self._get_httpx_client()
        if not (base := getattr(c, "base_url", None)):
            raise _dep("Server identity unavailable.")
        url = value_utils.derive_public_server_base(str(base))
        v = value_utils.header_value(getattr(c, "headers", {}), "X-Organization-Id")
        org = (v.strip() or None) if v is not None else None
        return {"server_url": url, "requested_organization_id": org}

    def delete_runtime_instance_once(self, instance_id: int, *, timeout_seconds: float):
        with _WriteAttempt() as attempt:
            ok_i = type(instance_id) is int and instance_id > 0
            if not (ok_i and 0 < timeout_seconds < math.inf):
                raise _dep("Valid instance and timeout required.")
            with suppress(RuntimeError):
                asyncio.get_running_loop()
                raise _dep("Cannot run inside an active event loop.")
            base = self.connection_identity()["server_url"]
            url = f"{base}/v2/model-instances/{instance_id}"
            hdrs = dict(self._get_httpx_client().headers)

            async def remove() -> None:
                loop = asyncio.get_running_loop()
                client, known, rej = self.new_inference_http_client(), False, None
                dl = loop.time() + timeout_seconds
                bud = max(0.001, timeout_seconds - min(0.25, timeout_seconds * 0.1))
                kw_d = {"headers": hdrs, "follow_redirects": False}
                try:
                    async with asyncio.timeout(bud):
                        attempt.submitted = True
                        async with client.stream("DELETE", url, **kw_d) as resp:
                            if not 200 <= (sc := resp.status_code) < 300:
                                d = {"status_code": sc, "instance_id": instance_id}
                                m = _CM.get(sc, "api_error")
                                rej = _api("Delete rejected.", m, d)
                                known = True
                                raise rej
                            known = True
                except (TimeoutError, httpx.TransportError):
                    if not known:
                        raise
                    if rej is not None:
                        raise rej from None
                finally:
                    try:
                        async with asyncio.timeout(max(0.001, dl - loop.time())):
                            await client.aclose()
                    except (TimeoutError, httpx.TransportError):
                        if not known:
                            raise

            try:
                asyncio.run(remove())
            except (TimeoutError, httpx.TransportError):
                r = "delete_transport_or_cleanup_timeout"
                d = {"instance_id": instance_id, "reason": r}
                raise _api(
                    "Deletion outcome unknown.", "remote_unavailable", d
                ) from None

    def validate_restricted_inference_key(self, api_key: str) -> dict[str, Any]:
        mgmt = getattr(self._get_httpx_client(), "headers", {}).get("Authorization", "")
        if not (k := api_key.strip()) or mgmt == f"Bearer {k}":
            d = {"reason": "restricted_inference_key_required", "request_count": 0}
            d["remote_consumption_unknown"] = False
            raise errors.UserActionRequiredError("Restricted key required.", details=d)
        return {
            "management_key_reused": False if mgmt else None,
            "scope_status": "unknown",
            "scope_source": "external_credential_not_introspected",
        }

    def new_inference_http_client(self) -> httpx.AsyncClient:
        if callable(factory := getattr(self._client, "inference_client_factory", None)):
            c = factory()
        else:
            hc = getattr(self._client, "http_client", None)
            if not callable(clone := getattr(hc, "with_headers", None)):
                raise _dep("Async inference client factory required.")
            getter = getattr(clone({}), "get_async_httpx_client", None)
            if not callable(getter):
                raise _dep("HTTP client omits async inference.")
            c = getter()
        if not isinstance(c, httpx.AsyncClient) or c.is_closed:
            raise _dep("Inference factory must return fresh httpx.AsyncClient.")
        return c

    def request(self, method: str, path: str, **opts: Any) -> Any:
        params, jp = opts.get("params"), opts.get("json_payload")
        headers, timeout = opts.get("headers"), opts.get("timeout")
        with _WriteAttempt(enabled=method.upper() not in _READ_M) as attempt:
            hc, m_low = self._get_httpx_client(), method.lower()
            target = self._request_target(m_low, path, hc)
            kw: dict[str, Any] = {}
            if isinstance(hc, httpx.Client):
                kw["follow_redirects"] = False
            for k, v in (("params", params), ("timeout", timeout)):
                if v is not None and (k != "params" or v):
                    kw[k] = v
            if jp is not None:
                rh = dict(headers or {})
                if not any(n.lower() == "content-type" for n in rh):
                    rh["Content-Type"] = "application/json"
                kw["headers"], kw["content"] = rh, json.dumps(value_utils.jsonable(jp))
            elif headers:
                kw["headers"] = headers
            req_fn, gen_fn = getattr(hc, m_low, None), getattr(hc, "request", None)
            if not callable(req_fn) and not callable(gen_fn):
                d = {"missing_method": "http_client.request"}
                raise _dep("HTTP client lacks request().", d)
            attempt.submitted = True
            try:
                if callable(req_fn):
                    resp = req_fn(target, **kw)
                else:
                    resp = gen_fn(method.upper(), target, **kw)
            except Exception as exc:
                self._raise_mapped(exc, f"http_{m_low}", {"path": path})
                raise
            raw_st = getattr(resp, "status_code", None)
            st = value_utils.int_or_none(raw_st, coerce=True) or 0
            if 200 <= st < 300:
                return resp
            d = {"path": path, "status_code": st, "response_body_omitted": True}
            raise _api("Request failed.", _CM.get(st, "api_error"), d)

    def _request_target(self, method: str, path: str, transport: Any) -> str:
        base = getattr(transport, "base_url", None)
        if urlsplit(path).scheme:
            if base:
                pub = value_utils.derive_public_server_base(str(base))
                if _origin(path) != _origin(pub):
                    raise _dep("Management requests must use configured server.")
            return path
        bp = urlsplit(str(base)).path.rstrip("/") if base else ""
        if (
            bp.endswith("/v2")
            and path != "/openapi.json"
            and not path.startswith(("/v2/", "/v1/"))
        ):
            path = "/v2/" + path.lstrip("/")
        pol = MANAGEMENT_TRANSPORT_POLICY
        sel = pol.select_path(method=method, path=path, document=self._openapi_cache)
        if not base:
            return sel
        return f"{value_utils.derive_public_server_base(str(base))}/{sel.lstrip('/')}"

    def extract_items(self, payload: Any, resource_name: str) -> list[Any]:
        if isinstance(payload, dict) and isinstance(
            items := payload.get("items"), list
        ):
            return items
        if isinstance(items_attr := getattr(payload, "items", None), list):
            return items_attr
        if isinstance(payload, list):
            return payload
        d = {"resource": resource_name}
        raise _api(f"Unexpected {resource_name}.", "api_error", d)

    def _get_collection(self, col: str, *, require_list: bool) -> Any:
        if (c := getattr(self._client, col, None)) is None:
            raise _dep(f"Client omits {col}.", {"missing_attribute": col})
        if require_list and not callable(getattr(c, "list", None)):
            raise _dep(f"Client omits {col}.list().", {"missing_method": f"{col}.list"})
        return c

    def _get_httpx_client(self) -> Any:
        if (hc := getattr(self._client, "http_client", None)) is None:
            d = {"missing_attribute": "http_client"}
            raise _dep("Client omits http_client.", d)
        if not callable(getter := getattr(hc, "get_httpx_client", None)):
            d = {"missing_method": "http_client.get_httpx_client"}
            raise _dep("Client omits get_httpx_client().", d)
        return getter()

    def _raise_mapped(self, exc, op, details) -> None:
        m = self._map_transport_exception(exc, operation=op, details=details)
        if m is not None:
            raise m from exc

    def _map_transport_exception(self, exc, *, operation: str, details):
        if isinstance(exc, (errors.APIError, errors.DependencyError, AssertionError)):
            return None
        raw = getattr(exc, "status_code", None) or getattr(exc, "status", None)
        st = value_utils.int_or_none(raw, coerce=True)
        mapped = {**details, "exception_type": type(exc).__name__}
        if st is not None:
            d = {**mapped, "status_code": st, "response_body_omitted": True}
            return _api("Request failed.", _CM.get(st, "api_error"), d)
        et = type(exc).__name__
        if et == "ValidationError" and type(exc).__module__.startswith("pydantic"):
            d = {**mapped, "reason": "sdk_validation_failed"}
            return _api("Response validation failed.", "unsupported_response", d)
        low, tr = str(exc).lower(), isinstance(exc, _TR_BASE) or et in _TR_NAMES
        if tr or any(n in low for n in _TR_NEEDLES):
            d = {**mapped, "reason": et}
            return _api("Service unavailable.", "remote_unavailable", d)
        return None


def _origin(url: str):
    p = urlsplit(url)
    sc, hn = p.scheme.lower(), p.hostname.lower() if p.hostname is not None else None
    try:
        port = p.port
    except ValueError:
        raise _dep("Management requests must use configured server.") from None
    dflt = 80 if sc == "http" else 443 if sc == "https" else None
    return (sc, p.username, p.password, hn, port if port is not None else dflt)
