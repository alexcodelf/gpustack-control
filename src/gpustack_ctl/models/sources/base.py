"""Model metadata structures, HTTP transport, and source fetchers."""

from __future__ import annotations

import json
import os
import re
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import quote, urlencode, urljoin, urlsplit

import httpx

from ...clients.gpustack_client import tls_context, use_proxy_env_for_url
from ...core import value_utils as _vu
from ...core.errors import APIError, ValidationError
from ...core.redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)
from ..configuration_identity import _errs, _t

_sl, _sn, _in = _vu.string_list_or_empty, _vu.string_or_none, _vu.int_or_none
DEFAULT_TIMEOUT, MAX_SOURCE_RESPONSE_BYTES, MAX_SOURCE_REDIRECTS = 10.0, 8_000_000, 5
_TO, _REDIR = DEFAULT_TIMEOUT, frozenset({301, 302, 303, 307, 308})
_SH = frozenset({"authorization", "proxy-authorization", "cookie"})
_HFU, _MSU, _SPU = (
    "huggingface_config_unavailable",
    "modelscope_config_unavailable",
    "local_path_metadata_sparse",
)
KNOWN_BACKEND_SIGNALS = _t("vllm sglang lmdeploy ollama tgi text-generation-inference")
KNOWN_QUANTIZATION_SIGNALS = _t("awq gptq gguf bnb-4bit 4bit 8bit int4 int8 fp8")
_BS, _QS = KNOWN_BACKEND_SIGNALS, KNOWN_QUANTIZATION_SIGNALS
_TK = "max_position_embeddings max_sequence_length seq_length max_seq_len model_max_length n_positions;;source_url revision license parameter_count weight_bytes context_window private gated file_count download_count like_count;;architectures model_types tasks libraries dtypes;;pipeline_tag architectures model_types context_window tensor_types;;revision private gated license pipeline_tag context_window file_count weight_bytes;;tasks architectures model_types libraries tensor_types"
CONTEXT_KEYS, _PROF_S, _PROF_L, _SPARSE_K, _MN, _ML = (_t(x) for x in _TK.split(";;"))
WEIGHT_FILE_EXTENSIONS = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
_HF_API = "https://huggingface.co/api/models"
_MS_API = "https://www.modelscope.cn/api/v1/models"
_DTYPES = {"bfloat16": "BF16", "float16": "FP16", "float32": "FP32"}
_MSGS_S = "incomplete=The model source did not provide all normalized profile evidence.;;hf_cfg=Hugging Face config.json could not be hydrated; available model-info evidence was preserved.;;ms_cfg=ModelScope config.json could not be hydrated; available model-info evidence was preserved.;;ms_ep=MODELSCOPE_ENDPOINT must be a valid http or https base URL without credentials, query, or fragment.;;ms_rev=ModelScope did not confirm the requested revision; the reported revision is preserved.;;lp_read=config.json exists for the local_path but could not be read from the control machine.;;lp_json=config.json exists for the local_path but is not valid JSON.;;lp_obj=config.json exists for the local_path but does not decode to a JSON object.;;lp_unseen=The local_path is not visible on the control machine; GPUStack may still resolve it from the server or workers.;;lp_trunc=Local model directory inspection was truncated to keep planning bounded; metadata may be partial.;;lp_nocfg=The local model directory did not expose a readable config.json; planner confidence is reduced.;;sp_unobserved=Only sparse metadata could be inferred from the local_path string; review backend and cluster selection before apply.;;sp_file=Observed a GGUF file locally, but companion metadata was limited; review the generated plan before apply.;;sp_directory=Only partial metadata could be inferred from the local model directory; review the generated plan before apply.;;lp_gguf=local_path file inputs must point to a .gguf file. Use the containing model directory for non-GGUF local models.;;lp_type=local_path must resolve to a regular file or directory when it is visible locally.;;too_large=Model source response exceeds the inspection size limit.;;bad_scheme=Remote source URL must use the http or https scheme.;;bad_url=Remote source URL must be a valid http or https URL.;;redir=Remote source exceeded the redirect limit.;;reach=Failed to reach remote model source.;;bad_json=Remote source returned invalid or ambiguous JSON.;;non_obj=Remote source returned a non-object JSON payload.;;ms_code=ModelScope returned a non-success response.;;ms_data=ModelScope response did not include a Data object.;;empty_id=Model identifier cannot be empty.;;empty_rev=Model revision cannot be empty.;;lp_rev=local_path source does not support revision selection.;;lp_abs=local_path model identifier must be an absolute path.;;bad_src=Unsupported model source.;;miss_pt=Hugging Face payload did not include pipeline_tag."
_MSGS = dict(p.split("=", 1) for p in _MSGS_S.split(";;"))
_val, _vr = _errs(_MSGS)
_api, _ar = _errs(_MSGS, dflt=APIError)


@dataclass(slots=True)
class ModelMetadata:
    """Normalized metadata extracted from a model source."""

    source: str
    model_id: str
    canonical_model_id: str
    revision: str | None
    private: bool | None
    gated: bool | None
    license: str | None
    pipeline_tag: str | None
    source_url: str | None = None
    parameter_count: int | None = None
    weight_bytes: int | None = None
    dtypes: list[str] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)
    architectures: list[str] = field(default_factory=list)
    model_types: list[str] = field(default_factory=list)
    libraries: list[str] = field(default_factory=list)
    backend_candidates: list[str] = field(default_factory=list)
    tensor_types: list[str] = field(default_factory=list)
    quantizations: list[str] = field(default_factory=list)
    context_window: int | None = None
    file_count: int | None = None
    download_count: int | None = None
    like_count: int | None = None
    tags: list[str] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    def to_profile_dict(self):
        """Return the public profile without raw upstream response payloads."""
        p = asdict(self)
        p.pop("raw", None)
        p["dtypes"] = dedupe(self.dtypes or self.tensor_types)
        m1 = [f for f in _PROF_S if p.get(f) is None]
        p["missing_evidence"] = miss = m1 + [f for f in _PROF_L if not p.get(f)]
        w = [dict(x) for x in self.warnings]
        if miss:
            _wi(w, "model_profile_evidence_incomplete", "incomplete", {"fields": miss})
        p["warnings"] = w
        return p

    def to_source_response_dict(self):
        """Return the redacted upstream response for source inspection."""
        p = redact_sensitive_fields(self.raw, drop_fields={"env"})
        p = redact_url_credentials(p, preserve_locations=True)
        p = scrub_inline_secrets(p, preserve_url_locations=True)
        return p if isinstance(p, dict) else {}


def _wi(w, code, key=None, det=None, *, msg=None, **kw):
    d = {**(det or {}), **kw} or None
    w.append(_vu.render_issue(code, msg or _MSGS[key or code], details=d))


def _lw(w, lp, code, key=None, **kw):
    _wi(w, code, key, {"local_path": lp}, **kw)


def _http_err(st, ru):
    d = {"url": ru, "status_code": st, "response_body_omitted": True}
    return _api(f"Remote source returned HTTP {st}.", **d)


def _chk_url(url):
    ru = redact_url_credentials(url)
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise _val("bad_url", url=ru, reason="unsupported_url_scheme") from None
    sc = parts.scheme.lower()
    bad = sc not in {"http", "https"} or not parts.netloc or not parts.hostname
    _vr(bad, "bad_scheme", url=ru, reason="unsupported_url_scheme")
    return sc, parts.hostname.lower(), port or (443 if sc == "https" else 80)


def fetch_json_payload(
    url, *, method="GET", json_payload=None, headers=None, timeout=10.0
):
    """Fetch a JSON payload from an HTTP endpoint with bounded redirects and size."""
    orig, cur, m, redir = _chk_url(url), url, method.upper(), 0
    hdrs = {"Accept": "application/json", **(headers or {})}
    body = None if json_payload is None else json.dumps(json_payload).encode("utf-8")
    if body is not None and not any(k.lower() == "content-type" for k in hdrs):
        hdrs["Content-Type"] = "application/json"
    mx, tl = MAX_SOURCE_RESPONSE_BYTES, "source_response_too_large"
    deadline = None if timeout is None else monotonic() + float(timeout)
    while True:
        ru = redact_url_credentials(cur)
        hop_to = timeout
        if deadline is not None:
            hop_to = deadline - monotonic()
            if hop_to <= 0:
                raise _api("reach", url=ru, reason="Request timed out.")
        try:
            ver, te = tls_context(), use_proxy_env_for_url(cur)
            kw = {"timeout": hop_to, "follow_redirects": False, "verify": ver}
            c = httpx.Client(**kw, trust_env=te)
            with c, c.stream(m, cur, content=body, headers=hdrs) as r:
                st = r.status_code
                if m == "GET" and st in _REDIR:
                    if not (loc := r.headers.get("location")):
                        raise _http_err(st, ru)
                    nxt = urljoin(cur, loc)
                    n_orig, nru = _chk_url(nxt), redact_url_credentials(nxt)
                    if redir >= MAX_SOURCE_REDIRECTS:
                        rkw = {"url": nru, "status_code": st}
                        raise _api("redir", **rkw, reason="too_many_redirects")
                    if n_orig != orig:
                        hdrs = {k: v for k, v in hdrs.items() if k.lower() not in _SH}
                    cur, orig, redir = nxt, n_orig, redir + 1
                    continue
                if not 200 <= st < 300:
                    raise _http_err(st, ru)
                cl = r.headers.get("content-length") if hasattr(r, "headers") else None
                cs = cl.strip() if isinstance(cl, str) else ""
                over = cs.isascii() and cs.isdigit() and int(cs) > mx
                _ar(over, "too_large", url=ru, reason=tl)
                chunks = bytearray()
                for chunk in r.iter_bytes():
                    if deadline is not None and monotonic() > deadline:
                        raise _api("reach", url=ru, reason="Request timed out.")
                    _ar(len(chunks) + len(chunk) > mx, "too_large", url=ru, reason=tl)
                    chunks.extend(chunk)
                raw_body = bytes(chunks)
                break
        except httpx.HTTPError as exc:
            rsn = redact_url_credentials(str(exc)).strip() or type(exc).__name__
            raise _api("reach", url=ru, reason=rsn) from exc
    try:
        return _vu.strict_json_loads(raw_body)
    except (ValueError, UnicodeError, RecursionError):
        raise _api("bad_json", url=ru, reason="source_response_invalid") from None


def _jobj(url, **kw):
    p = fetch_json_payload(url, **kw)
    _ar(not isinstance(p, dict), "non_obj", url=redact_url_credentials(url))
    return p


def fetch_json(url, *, headers=None, timeout=_TO):
    """Fetch a JSON object from an HTTP endpoint."""
    return _jobj(url, headers=headers, timeout=timeout)


def put_json(url, *, payload, headers=None, timeout=_TO):
    """Send a JSON PUT request and require a JSON object response."""
    kw = {"method": "PUT", "json_payload": payload}
    return _jobj(url, **kw, headers=headers, timeout=timeout)


def _cwb(value, *, name_field):
    if not isinstance(value, list):
        return None
    sizes = []
    for it in value:
        if not isinstance(it, dict) or not (nm := _sn(it.get(name_field))):
            continue
        if nm.lower().endswith(WEIGHT_FILE_EXTENSIONS):
            if (sz := _in(it.get("size"))) is None or sz < 0:
                return None
            sizes.append(sz)
    return sum(sizes) if sizes else None


def _rmid(source, model):
    if not (norm := model.strip()):
        raise _val("empty_id", source=source)
    return norm


def dedupe(items):
    return list(dict.fromkeys(x for x in items if x))


def _cw(payload):
    tc, limits = payload.get("text_config"), set()
    for sc in (payload, tc) if isinstance(tc, dict) else (payload,):
        for k in CONTEXT_KEYS:
            if (v := sc.get(k)) is None:
                continue
            i = _in(v)
            n = (
                int(v)
                if i is None and isinstance(v, str) and len(v) <= 20 and v.isdecimal()
                else i
            )
            if n is None or n <= 0:
                return None
            limits.add(n)
    return next(iter(limits)) if len(limits) == 1 else None


def _fnk(p, k):
    if isinstance(p, dict):
        if k in p:
            return p[k]
        return next((r for v in p.values() if (r := _fnk(v, k)) is not None), None)
    if isinstance(p, list):
        return next((r for it in p if (r := _fnk(it, k)) is not None), None)
    return None


def _sig(candidates, *texts):
    low = " ".join(s.lower() for s in texts if s)
    return dedupe([n for n in candidates if n in low])


def _ep(model):
    return "/".join(quote(p, safe="") for p in model.split("/"))


def _d(v):
    return v if isinstance(v, dict) else {}


def _hf_meta(item, mid, canon, rev, cfg=None, w=None, raw=None):
    tags, card = _sl(item.get("tags")), _d(item.get("cardData"))
    pt = pt_r if isinstance(pt_r := item.get("pipeline_tag"), str) else None
    kt = {"text-generation", "feature-extraction", "text-classification"}
    tasks = dedupe(([pt] if pt else []) + [t for t in tags if t in kt])
    lic_t = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    lic = _sn(card.get("license")) or lic_t
    gv, pv = item.get("gated"), item.get("private")
    gated = True if gv in ("auto", "manual") else (gv if isinstance(gv, bool) else None)
    priv = pv if isinstance(pv, bool) else None
    libs = dedupe(_sl(item.get("library_name")) + _sl(card.get("library_name")))
    sibs, dtypes, arch, mtypes, pc, wb, cw, fc = [], [], [], [], None, None, None, None
    if cfg is not None:
        rs = item.get("siblings") if isinstance(item.get("siblings"), list) else ()
        sibs = [s for x in rs if isinstance(x, dict) and (s := _sn(x.get("rfilename")))]
        st = _d(item.get("safetensors"))
        pm = _d(st.get("parameters"))
        dtypes = dedupe([k.strip().upper() for k in pm if isinstance(k, str) and k])
        pc = _in(st.get("total"))
        if (pc is None or pc < 0) and pm:
            cs = [_in(v) for v in pm.values()]
            pc = None if any(v is None or v < 0 for v in cs) else sum(cs)
        arch, mtypes = _sl(cfg.get("architectures")), _sl(cfg.get("model_type"))
        wb = _cwb(item.get("siblings"), name_field="rfilename")
        cw, fc = _cw(cfg) or _cw(item), len(sibs) or None
    sig = (" ".join(tags), " ".join(sibs)) if sibs else (" ".join(tags),)
    bc, qs = _sig(_BS, *sig), _sig(_QS, *sig)
    dl, lk = _in(item.get("downloads")), _in(item.get("likes"))
    a = (rev, priv, gated, lic, pt, f"https://huggingface.co/{canon}", pc, wb, dtypes)
    b = (tasks, arch, mtypes, libs, bc, dtypes, qs, cw, fc, dl, lk, tags, w or [])
    r = item if raw is None else raw
    return ModelMetadata("huggingface", mid, canon, *a, *b, r)


def fetch_huggingface_metadata(*, model, revision=None, timeout=_TO):
    """Fetch and normalize model metadata from Hugging Face."""
    mid, start = _rmid("huggingface", model), monotonic()
    rq = f"/revision/{quote(revision, safe='')}" if revision is not None else ""
    url = f"{_HF_API}/{_ep(mid)}{rq}"
    pl = fetch_json(f"{url}?{urlencode({'blobs': 'true'})}", timeout=timeout)
    emb = cfg = _d(pl.get("config"))
    canon = str(pl.get("id") or pl.get("modelId") or mid)
    rev, rem, w = _sn(pl.get("sha")), max(0.0, timeout - (monotonic() - start)), []
    ok_a = bool(_sl(emb.get("architectures")) and _sl(emb.get("model_type")))
    if not (ok_a and _cw(emb) is not None):
        r_to = "timeout_budget_exhausted" if rem <= 0 else None
        rsn = "resolved_revision_missing" if rev is None else r_to
        det_b = {"model": canon, "revision": rev}
        if rsn:
            _wi(w, _HFU, "hf_cfg", det_b | {"reason": rsn})
        else:
            try:
                ep, qr = _ep(canon), quote(rev or "", safe="")
                cu = f"https://huggingface.co/{ep}/resolve/{qr}/config.json"
                cfg = {**emb, **fetch_json(cu, timeout=rem)}
            except APIError as exc:
                det = det_b | {"error_code": exc.code}
                if (sc := exc.details.get("status_code")) is not None:
                    det["status_code"] = sc
                _wi(w, _HFU, "hf_cfg", det, reason="remote_request_failed")
    for k in ("architectures", "model_type"):
        if not _sl(cfg.get(k)):
            m = f"Hugging Face payload did not include {k}."
            _wi(w, f"missing_{k}", msg=m)
    if not isinstance(pl.get("pipeline_tag"), str):
        _wi(w, "missing_pipeline_tag", "miss_pt")
    return _hf_meta(pl, mid, canon, rev, cfg, w, {"model_info": pl, "config": cfg})


def search_huggingface_models(*, query, limit=5, timeout=5.0):
    """Search Hugging Face Hub models and normalize lightweight metadata."""
    nq, lim = _rmid("huggingface", query), str(max(1, min(limit, 20)))
    qd = {"search": nq, "limit": lim, "sort": "downloads", "direction": "-1"}
    pl = fetch_json_payload(f"{_HF_API}?{urlencode(qd)}", timeout=timeout)
    out, xs = [], pl if isinstance(pl, list) else ()
    for it in (x for x in xs if isinstance(x, dict)):
        if mid := _sn(it.get("id")) or _sn(it.get("modelId")):
            out.append(_hf_meta(it, mid, mid, None))
    return out


def _ms_endpoints():
    raw_env = os.environ.get("MODELSCOPE_ENDPOINT", "")
    if not raw_env.strip():
        return _MS_API, "https://modelscope.cn"
    raw = raw_env.strip()
    ru = redact_url_credentials(raw)

    def _bad_ep():
        raise _val("ms_ep", url=ru, reason="invalid_modelscope_endpoint")

    if (
        any(ch.isspace() or ord(ch) < 32 for ch in raw)
        or "\\" in raw
        or any(d in raw for d in ("?", "#", "@"))
    ):
        _bad_ep()
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError:
        _bad_ep()
    sc = parts.scheme.lower()
    host = parts.hostname
    if (
        sc not in {"http", "https"}
        or not parts.netloc
        or not host
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or (port is not None and not (1 <= port <= 65535))
        or ".." in parts.path.split("/")
    ):
        _bad_ep()
    path = re.sub(r"/+", "/", parts.path).rstrip("/")
    for sfx in ("/api/v1/models", "/api/v1"):
        if path.lower().endswith(sfx):
            path = path[: -len(sfx)].rstrip("/")
            break
    host_fmt = f"[{host}]" if ":" in host else host.lower()
    netloc = f"{host_fmt}:{port}" if port is not None else host_fmt
    base = f"{sc}://{netloc}{path}"
    return f"{base}/api/v1/models", base


def _cfg_quant_signals(cfg_d):
    tokens: list[str] = []

    def _walk(node: Any, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(node, str):
            tokens.append(node)
        elif isinstance(node, dict):
            for k, v in node.items():
                if v is True and isinstance(k, str):
                    tokens.append(k)
                elif (
                    isinstance(k, str)
                    and k.lower() in {"bits", "w_bit", "weight_bits"}
                    and type(v) is int
                    and v in (4, 8)
                ):
                    tokens.append(f"{v}bit")
                else:
                    _walk(v, depth + 1)
        elif isinstance(node, list):
            for it in node:
                _walk(it, depth + 1)

    _walk(cfg_d)
    return _sig(_QS, *tokens)


def _ms_meta(
    item, mid, canon, raw, w, *, full, cfg=None, web_base="https://modelscope.cn"
):
    bi = _d(_d(item.get("BackendSupport")).get("backend_info"))
    sf = _d(_d(item.get("ModelInfos")).get("safetensor"))
    cfg_d = _d(cfg)
    rt = item.get("Tasks") if isinstance(item.get("Tasks"), list) else ()
    tn = [n for x in rt if isinstance(x, dict) if (n := _sn(x.get("Name")))]
    tasks = dedupe(tn) or _sl(bi.get("deploy_task"))
    bcs = dedupe([k for k, v in bi.items() if k != "deploy_task" and v])
    files = sf.get("files", [])
    fnames = [f.get("name", "") for f in files if isinstance(f, dict)]
    cfg_tt, cfg_qs = [], []
    if full and cfg_d:
        for k in ("torch_dtype", "dtype"):
            if isinstance(v := _fnk(cfg_d, k), str) and v.strip():
                cfg_tt.append(_DTYPES.get(v.strip().lower(), v.strip().upper()))
        cfg_qs = _cfg_quant_signals(cfg_d)
    ttypes = dedupe(_sl(sf.get("tensor_type")) + cfg_tt)
    arch = dedupe(_sl(item.get("Architectures")) + _sl(cfg_d.get("architectures")))
    mtypes = dedupe(_sl(item.get("ModelType")) + _sl(cfg_d.get("model_type")))
    pks = ("parameter_count", "total_parameters", "model_size")
    pc_v = next((v for k in pks if (v := _in(sf.get(k))) is not None and v >= 0), None)
    pc = pc_v if full else None
    wb = _cwb(files, name_field="name") if full else None
    qs = dedupe(_sig(_QS, " ".join([*mtypes, *fnames, *ttypes])) + cfg_qs)
    libs = dedupe(_sl(item.get("Libraries")) + _sl(item.get("Frameworks")))
    rev, lic = _sn(item.get("Revision")), _sn(item.get("License"))
    pt = tasks[0] if tasks else None
    dt, tags = ttypes if full else [], [] if full else _sl(item.get("Tags"))
    dl, lk = _in(item.get("Downloads")), _in(item.get("Stars"))
    cw, fc = _cw(cfg_d) or _cw(item), len(files) or None
    a = (rev, None, None, lic, pt, f"{web_base}/models/{canon}", pc, wb, dt)
    b = (tasks, arch, mtypes, libs, bcs, ttypes, qs, cw, fc, dl, lk, tags, w, raw)
    return ModelMetadata("modelscope", mid, canon, *a, *b), bcs


def _ms_check(pl, **det):
    _ar(pl.get("Code") != 200, "ms_code", **det, payload_code=pl.get("Code"))
    _ar(not isinstance(d := pl.get("Data"), dict), "ms_data", **det)
    return d


def fetch_modelscope_metadata(*, model, revision=None, timeout=_TO):
    """Fetch and normalize model metadata from ModelScope."""
    mid, start = _rmid("modelscope", model), monotonic()
    req_rev = _sn(revision)
    _vr(revision is not None and req_rev is None, "empty_rev", source="modelscope")
    ms_api, web_base = _ms_endpoints()
    q = f"?{urlencode({'Revision': req_rev})}" if req_rev is not None else ""
    payload = fetch_json(f"{ms_api}/{_ep(mid)}{q}", timeout=timeout)
    data = _ms_check(payload, model=mid)
    canon = _sn(_d(data.get("BackendSupport")).get("model_id")) or mid
    w, cfg = [], _d(data.get("config"))
    rep_rev = _sn(data.get("Revision"))
    rev_q = rep_rev or req_rev or "master"
    rem = max(0.0, timeout - (monotonic() - start))
    if not cfg:
        det_b = {"model": canon, "revision": rev_q}
        if rem <= 0:
            _wi(w, _MSU, "ms_cfg", det_b | {"reason": "timeout_budget_exhausted"})
        else:
            try:
                rq = urlencode({"Revision": rev_q, "FilePath": "config.json"})
                cu = f"{ms_api}/{_ep(canon)}/repo?{rq}"
                fetched = fetch_json(cu, timeout=rem)
                mc = fetched.get("Code")
                is_err_env = (
                    "architectures" not in fetched
                    and "model_type" not in fetched
                    and (
                        fetched.get("Success") is False
                        or (type(mc) is int and mc != 200)
                    )
                )
                if is_err_env:
                    det = det_b | {"reason": "remote_error_envelope"}
                    if type(mc) is int:
                        det["payload_code"] = mc
                    _wi(w, _MSU, "ms_cfg", det)
                else:
                    cfg = fetched
            except (APIError, ValidationError) as exc:
                det = det_b | {"error_code": exc.code}
                if (sc := exc.details.get("status_code")) is not None:
                    det["status_code"] = sc
                _wi(w, _MSU, "ms_cfg", det, reason="remote_request_failed")
    raw_out = {**payload, "config": cfg} if cfg else payload
    md, bcs = _ms_meta(
        data, mid, canon, raw_out, w, full=True, cfg=cfg, web_base=web_base
    )
    ms_c1 = (md.architectures, "missing_architectures", "Architectures")
    ms_c2 = (md.model_types, "missing_model_type", "ModelType")
    ms_c3 = (bcs, "missing_backend_candidates", "backend recommendations")
    for val, code, f in (ms_c1, ms_c2, ms_c3):
        if not val:
            _wi(w, code, msg=f"ModelScope payload did not include {f}.")
    if req_rev is not None and req_rev != md.revision:
        d = {"requested_revision": req_rev, "reported_revision": md.revision}
        _wi(w, "source_revision_unverified", "ms_rev", d)
    return md


def search_modelscope_models(*, query, limit=5, timeout=5.0):
    """Search ModelScope models when the query includes an owner prefix."""
    nq = _rmid("modelscope", query)
    owner, _, m_q = nq.partition("/")
    if "/" not in nq or not owner.strip() or not m_q.strip():
        return []
    ms_api, web_base = _ms_endpoints()
    body = {"Path": owner.strip(), "Search": m_q.strip(), "PageNumber": 1}
    body["PageSize"] = max(1, min(limit * 4, 20))
    data = _ms_check(put_json(ms_api, payload=body, timeout=timeout), query=nq)
    if not isinstance(models := data.get("Models"), list):
        return []
    out = []
    for it in (x for x in models if isinstance(x, dict)):
        own, nm = _sn(it.get("Path")), _sn(it.get("Name"))
        fb = f"{own}/{nm}" if own and nm else None
        if mid := _sn(_d(it.get("BackendSupport")).get("model_id")) or fb:
            out.append(_ms_meta(it, mid, mid, it, [], full=False, web_base=web_base)[0])
            if len(out) >= limit:
                break
    return out


def _scan_dir(path):
    md, me, mf, fnames, n, trunc, wb, wb_ok = 4, 1000, 200, [], 0, False, 0, True
    allowed = (*WEIGHT_FILE_EXTENSIONS, ".json")
    try:
        for dp, dnames, files in os.walk(path):
            dnames.sort()
            files.sort()
            if (n := n + len(dnames)) > me:
                trunc = True
                break
            cur = Path(dp)
            if (len(cur.relative_to(path).parts) if cur != path else 0) >= md:
                trunc = trunc or bool(dnames)
                dnames.clear()
            for fn in files:
                if (n := n + 1) > me:
                    trunc = True
                    break
                if (sfx := Path(fn).suffix.lower()) in allowed:
                    fnames.append(fn)
                    if sfx in WEIGHT_FILE_EXTENSIONS:
                        try:
                            wb += (cur / fn).stat().st_size
                        except OSError:
                            wb_ok = False
                    if len(fnames) >= mf:
                        trunc = True
                        break
            if trunc and (n > me or len(fnames) >= mf):
                break
    except OSError:
        trunc, fnames, wb = True, [], None
    w_res = None if (trunc and wb is None) else (wb if wb_ok and wb else None)
    d = {"scanned_entries": n, "truncated": trunc, "max_depth": md, "max_entries": me}
    d["max_file_names"], d["weight_bytes"] = mf, w_res
    return sorted(fnames), d


def _gguf_bc(meta):
    if any(q.lower() == "gguf" for q in meta["quantizations"]):
        meta["backend_candidates"] = dedupe(meta["backend_candidates"] + ["custom"])


def _apply_local_cfg(meta, cfg):
    if cfg:
        qs, tt = _sig(_QS, json.dumps(cfg, ensure_ascii=True, sort_keys=True)), []
        for k in ("torch_dtype", "dtype"):
            if isinstance(v := _fnk(cfg, k), str) and v.strip():
                tt.append(_DTYPES.get(v.strip().lower(), v.strip().upper()))
        ak = "architectures"
        for mk, ck in ((ak, ak), ("model_types", "model_type")):
            meta[mk] = dedupe(meta[mk] + _sl(cfg.get(ck)))
        for mk, vs in (("tensor_types", tt), ("quantizations", qs)):
            meta[mk] = dedupe(meta[mk] + vs)
        meta["libraries"] = dedupe(meta["libraries"] + ["transformers"])
        meta["context_window"] = meta["context_window"] or _cw(cfg)
        _gguf_bc(meta)
    parts = meta["architectures"] + meta["model_types"] + meta["quantizations"]
    sig = " ".join(parts).lower()
    if not meta["pipeline_tag"]:
        t1 = ("text-generation", ("causallm", "text-generation", "gguf"))
        t2 = ("feature-extraction", ("embedding", "feature-extraction"))
        for tag, keys in (t1, t2):
            if any(x in sig for x in keys):
                meta["pipeline_tag"] = tag
                break
    if not meta["tasks"] and meta["pipeline_tag"]:
        meta["tasks"] = [meta["pipeline_tag"]]


def _load_cfg(cfg_path, w, lp):
    if not cfg_path.exists():
        return {}
    det = {"local_path": lp, "config_path": str(cfg_path)}
    try:
        p = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(p, dict):
            return p
        _wi(w, "local_path_config_invalid_json", "lp_obj", det)
    except (OSError, json.JSONDecodeError) as exc:
        if isinstance(exc, OSError):
            _wi(w, "local_path_config_unreadable", "lp_read", det)
        else:
            _wi(w, "local_path_config_invalid_json", "lp_json", det)
    return {}


def fetch_local_path_metadata(*, model, revision=None, timeout=_TO):
    """Inspect a local_path source without assuming the control machine sees worker files."""
    lp = _rmid("local_path", model)
    _vr(bool(revision), "lp_rev", source="local_path", revision=revision)
    _vr(not (path := Path(lp)).is_absolute(), "lp_abs", source="local_path", model=lp)
    raw = {"local_path": lp, "observed_locally": False, "path_kind": "unobserved"}
    w, meta = [], dict.fromkeys(_MN) | {k: [] for k in _ML}
    meta["quantizations"] = ["gguf"] if path.suffix.lower() == ".gguf" else []
    meta["backend_candidates"] = ["custom"] if meta["quantizations"] else []
    _apply_local_cfg(meta, {})
    if not path.exists():
        _lw(w, lp, "local_path_not_observable_from_control_machine", "lp_unseen")
        _lw(w, lp, _SPU, "sp_unobserved", path_kind="unobserved")
    elif path.is_file():
        raw["observed_locally"], raw["path_kind"] = True, "file"
        _vr(path.suffix.lower() != ".gguf", "lp_gguf", source="local_path", model=lp)
        meta["file_count"], meta["weight_bytes"] = 1, None
        with suppress(OSError):
            meta["weight_bytes"] = path.stat().st_size
        _apply_local_cfg(meta, _load_cfg(path.parent / "config.json", w, lp))
    else:
        _vr(not path.is_dir(), "lp_type", source="local_path", model=lp)
        raw["observed_locally"], raw["path_kind"] = True, "directory"
        fnames, scan = _scan_dir(path)
        raw["scan"] = scan
        if scan["truncated"]:
            dt = scan | {"observed_file_names": len(fnames)}
            _lw(w, lp, "local_path_scan_truncated", "lp_trunc", **dt)
        meta["file_count"] = len(fnames) or None
        meta["weight_bytes"] = None if scan["truncated"] else scan["weight_bytes"]
        meta["quantizations"] = dedupe(meta["quantizations"] + _sig(_QS, *fnames))
        _gguf_bc(meta)
        exts = ((".safetensors", "safetensors"), (".gguf", "gguf"))
        meta["libraries"] = [lb for e, lb in exts if any(n.endswith(e) for n in fnames)]
        if cfg := _load_cfg(path / "config.json", w, lp):
            _apply_local_cfg(meta, cfg)
        else:
            _lw(w, lp, "local_path_directory_missing_config", "lp_nocfg")
        cfg_j = json.dumps(cfg, ensure_ascii=True, sort_keys=True) if cfg else ""
        fn_s, lib_s = " ".join(fnames), " ".join(meta["libraries"])
        s = _sig(_BS, cfg_j, fn_s, lib_s)
        meta["backend_candidates"] = dedupe(meta["backend_candidates"] + s)
    if path.exists() and not any(meta[k] for k in _SPARSE_K):
        pk = raw["path_kind"]
        _lw(w, lp, _SPU, f"sp_{pk}", path_kind=pk)
    leaf = path.stem if path.suffix.lower() == ".gguf" else path.name
    meta["dtypes"], meta["warnings"], meta["raw"] = meta["tensor_types"], w, raw
    cid = f"local/{leaf.strip() or 'model'}"
    meta |= {"source": "local_path", "model_id": str(path), "canonical_model_id": cid}
    return ModelMetadata(**meta)


def fetch_model_metadata(*, source, model, revision=None, timeout=_TO):
    """Fetch metadata from a supported model source."""
    if (s := source.strip().lower()) in {"huggingface", "modelscope", "local_path"}:
        fn = globals()[f"fetch_{s}_metadata"]
        return fn(model=model, revision=revision, timeout=timeout)
    raise _val("bad_src", source=source)
