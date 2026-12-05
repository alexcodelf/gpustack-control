"""Read-only model candidate resolution for agent deployment flows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import APIError, DependencyError, ValidationError
from ..core.value_utils import get_field, int_or_none, render_issue, string_or_none
from . import sources as _src

ModelMetadata = _src.ModelMetadata
fetch_huggingface_metadata = _src.fetch_huggingface_metadata
fetch_modelscope_metadata = _src.fetch_modelscope_metadata
search_huggingface_models = _src.search_huggingface_models
search_modelscope_models = _src.search_modelscope_models

SUPPORTED_RESOLVE_SOURCES = ("catalog", "huggingface", "modelscope", "local_path")
REMOTE_RESOLVE_SOURCES = ("huggingface", "modelscope")
DEFAULT_RESOLVE_SOURCES = ("catalog", "huggingface", "modelscope")
_CONFIDENCE_RANK = {"high": 0, "medium": 1, "low": 2}
_SOURCE_RANK = {s: i for i, s in enumerate(SUPPORTED_RESOLVE_SOURCES)}


@dataclass(slots=True)
class ModelCandidate:
    """One read-only model reference candidate."""

    candidate_id: str
    source: str
    display_name: str
    confidence: str
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)
    model_set_id: int | None = None
    model_set_name: str | None = None
    model: str | None = None
    revision: str | None = None

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None}


def _req(cond, msg, **d):
    if not cond:
        raise ValidationError(msg, details=d or None)


def _cf(v):
    return " ".join(v.casefold().split())


def _nat(q):
    ns, sep, mod = q.partition("/")
    return not q.startswith("/") and bool(sep and ns.strip() and mod.strip())


def _rc(src, md, c, r, meta):
    cm, kw = (
        md.canonical_model_id,
        {"model": md.canonical_model_id, "revision": md.revision},
    )
    return ModelCandidate(f"{src}:{cm}", src, cm, c, r, meta, **kw)


def _fw(code, msg, src, q, exc):
    d = {"source": src, "query": q, "error_code": exc.code}
    d |= {"error_message": exc.message, "error_details": exc.details}
    return render_issue(code, msg, details=d)


def parse_resolve_sources(value):
    """Parse a comma-separated models resolve --sources value."""
    if value is None:
        return DEFAULT_RESOLVE_SOURCES
    items = [x for x in (p.strip().lower() for p in value.split(",")) if x]
    _req(bool(items), "At least one model source must be provided.", sources=value)
    bad = [x for x in items if x not in SUPPORTED_RESOLVE_SOURCES]
    sup = list(SUPPORTED_RESOLVE_SOURCES)
    d = {"sources": value, "unsupported": bad, "supported": sup}
    _req(not bad, "Unsupported model resolve source.", **d)
    sel = set(items)
    return tuple(s for s in SUPPORTED_RESOLVE_SOURCES if s in sel)


def split_candidate_id(candidate_id):
    """Split a source:<source-native-id> candidate id on the first colon."""
    src, sep, nid = candidate_id.partition(":")
    m = "Candidate id must use source:<source-native-id> format."
    _req(bool(sep and src and nid), m, candidate_id=candidate_id)
    sup = list(SUPPORTED_RESOLVE_SOURCES)
    d = {"candidate_id": candidate_id, "source": src, "supported": sup}
    _req(src in sup, "Candidate id uses an unsupported source.", **d)
    return src, nid


def _cat(client, q):
    ad, out = adapt_client(client), []
    terms = [q] + ([q.rsplit("/", 1)[-1]] if _nat(q) else [])
    for t in dict.fromkeys(x for x in terms if x):
        p = ad.get_json("/model-sets", params={"search": t, "page": 1, "perPage": 200})
        for it in ad.extract_items(p, "model sets"):
            mid = int_or_none(get_field(it, "id"), coerce=True)
            mnm = string_or_none(get_field(it, "name"), coerce=True)
            if mid is None or mnm is None:
                continue
            nq, nn = _cf(t), _cf(mnm)
            cf = "high" if nq in (str(mid), nn) else "medium"
            fb = f"catalog_{'id_exact' if nq == str(mid) else 'name_search'}_match"
            rs = "catalog_name_exact_match" if nq == nn else fb
            m = {"query": q, "search_term": t, "model_set_id": mid}
            m["model_set_name"] = mnm
            c = ModelCandidate(f"catalog:{mid}", "catalog", mnm, cf, rs, {"match": m})
            c.model_set_id, c.model_set_name = mid, mnm
            out.append(c)
    return out


def resolve_model_candidates(client, *, query, **kw):
    """Resolve read-only model candidates without writing GPUStack resources."""
    g = kw.get
    sources, esrc = g("sources", DEFAULT_RESOLVE_SOURCES), g("explicit_sources", False)
    _req(bool(nq := query.strip()), "Model query cannot be empty.")
    sel, sup = set(sources), list(SUPPORTED_RESOLVE_SOURCES)
    unsup = sorted(s for s in sel if s not in SUPPORTED_RESOLVE_SOURCES)
    m_u = "Unsupported model resolve source."
    _req(not unsup, m_u, unsupported=unsup, supported=sup)
    _req(bool(sel), "At least one model source must be provided.", supported=sup)
    ns = tuple(s for s in SUPPORTED_RESOLVE_SOURCES if s in sel)
    if nq.startswith("/"):
        mw = (
            "A Worker path requires --sources local_path or automatic source selection."
        )
        _req(not (esrc and "local_path" not in ns), mw)
        cid = f"local_path:{nq}"
        c = ModelCandidate(cid, "local_path", nq, "high", "explicit_worker_path")
        c.model = nq
        m = "This identifies a Worker path only; Server assessment and deployment must verify availability."
        res = {"query": nq, "sources": ["local_path"], "recommended_candidate_id": cid}
        res["candidates"] = [c.to_dict()]
        return res, [render_issue("worker_path_requires_server_assessment", m)]
    ml = "local_path model identifier must be an absolute Worker path."
    _req("local_path" not in ns, ml)
    ft = {"huggingface": fetch_huggingface_metadata}
    ft["modelscope"] = fetch_modelscope_metadata
    ft.update(g("remote_fetchers") or {})
    sc = {"huggingface": search_huggingface_models}
    sc["modelscope"] = search_modelscope_models
    sc.update(g("remote_searchers") or {})
    ws, cs = [], _cat(client, nq) if "catalog" in ns else []
    re = esrc and set(ns).issubset(set(REMOTE_RESOLVE_SOURCES))
    if _nat(nq) or (esrc and not any(ch.isspace() for ch in nq)):
        for src in REMOTE_RESOLVE_SOURCES:
            if src not in ns:
                continue
            try:
                md = ft[src](model=nq)
                prof = md.to_profile_dict()
                cs.append(_rc(src, md, "low", "remote_exact_id_probe", prof))
            except (APIError, DependencyError) as exc:
                ed = exc.details
                st404 = 404 in (ed.get("status_code"), ed.get("payload_code"))
                is_nf = exc.code == "remote_not_found" or st404
                if not (isinstance(exc, APIError) and is_nf):
                    if re:
                        raise
                    m = f"Remote exact-id probe failed for {src}."
                    ws.append(_fw("remote_probe_failed", m, src, nq, exc))
    has_cat_high = any(c.source == "catalog" and c.confidence == "high" for c in cs)
    if (esrc or not _nat(nq)) and not has_cat_high:
        for src in REMOTE_RESOLVE_SOURCES:
            if src not in ns or any(c.source == src for c in cs):
                continue
            try:
                found = sc[src](query=nq, limit=5)
            except (APIError, DependencyError) as exc:
                if re:
                    raise
                m = f"Remote fuzzy search failed for {src}."
                ws.append(_fw("remote_search_failed", m, src, nq, exc))
                continue
            for md in found:
                if _cf(nq) in {_cf(md.canonical_model_id), _cf(md.model_id)}:
                    cf, rsn = "high", "remote_search_exact_match"
                else:
                    pts = [md.canonical_model_id, md.model_id, md.pipeline_tag or ""]
                    hay = _cf(" ".join([*pts, *md.tasks, *md.tags]))
                    stxt = _cf(_cf(nq.rsplit("/", 1)[-1]) if "/" in nq else nq)
                    toks = stxt.replace("/", " ").replace("-", " ").split()
                    cf, rsn = None, "remote_search_no_match"
                    if toks and all(t in hay for t in toks):
                        cf, rsn = "medium", "remote_search_token_match"
                    elif toks and any(t in hay for t in toks):
                        cf, rsn = "low", "remote_search_partial_match"
                if cf is not None:
                    meta = {"match": {"query": nq, "search_source": src}}
                    cs.append(_rc(src, md, cf, rsn, md.to_profile_dict() | meta))

    def _ck(c):
        sr, cr = _SOURCE_RANK.get(c.source, 99), _CONFIDENCE_RANK.get(c.confidence, 99)
        return sr, cr, c.display_name.lower()

    cs.sort(key=_ck)
    seen = {}
    for c in cs:
        seen.setdefault(c.candidate_id, c)
    if not (ded := list(seen.values())):
        m = "No deployable model candidates were found for the query."
        det = {"query": nq, "sources": list(ns)}
        ws.append(render_issue("no_candidates", m, details=det))
    high = [c for c in ded if c.confidence == "high"]
    rec = high[0].candidate_id if len(high) == 1 else None
    out = {"query": nq, "sources": list(ns), "recommended_candidate_id": rec}
    return out | {"candidates": [c.to_dict() for c in ded]}, ws
