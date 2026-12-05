"""Read-only catalog, PD mode, draft model, and route discovery."""

from __future__ import annotations

from ..clients.gpustack_adapter import CollectionPages, adapt_client
from ..clients.watch_stream import watch_collection
from ..core.control_input import validate_sort_by
from ..core.errors import APIError, ArgumentError, ValidationError
from ..core.value_utils import jsonable
from ..core.value_utils import string_or_none as _sn
from ..resources.inventory import display_backend_name
from ..resources.route_management import validate_categories_filter
from .configuration_identity import _t, _z, scrub_public

# Exact sortable fields from gpustack==2.3.1 ModelFileListParams & MyModelListParams.
_MFS = "source worker_id state resolved_paths created_at updated_at"
MODEL_FILE_SORTABLE_FIELDS = _t(_MFS)
MY_MODELS_SORTABLE_FIELDS = _t("id created_at updated_at name targets ready_targets")
ALLOWED_MY_MODEL_STATES = ("ready", "not_ready", "stopped")
_MM_LB = "accessible model routes"
_PO_S = "name eligible recommended ineligible_reason ineligible_code ineligible_params"
_PR_S = "mode vendor unresolved_reason unresolved_code unresolved_params candidate_vendors cluster_vendors options fallback"
_PD_OPT_K, _PD_RES_K = _t(_PO_S), _t(_PR_S)
_E_S = "cat_cfl=--id cannot be combined with --search or --categories.;;cat_cid=--cluster-id requires --id.;;pd_req=--cluster-id, --backend, and --vendor require --resolve.;;pd_cfl=--resolve cannot be combined with --search.;;mm_cfl=--id cannot be combined with --state, --search, --categories, --sort-by, or --watch.;;ep_404=Server does not expose /v2/pd-modes/resolve or /v2/pd-modes (HTTP 404).;;no_pref=Multiple catalog recipes match without a single preferred mode.;;pd_unk=Server does not expose /v2/pd-modes/resolve; inspect catalog options."
_E = dict(p.split("=", 1) for p in _E_S.split(";;"))


def _rv(v):
    return scrub_public(jsonable(v), preserve_locations=True)


_redact_value = _rv


def _pos(v, opt, lbl):
    if type(v) is not int or v <= 0:
        d = {"option": opt, "value": v}
        raise ValidationError(f"{lbl} must be a positive integer.", details=d)
    return v


def _areq(cond, k, rsn):
    if not cond:
        raise ArgumentError(_E.get(k, k), details={"reason": rsn})


def _items(ad, pl, rname):
    items = ad.extract_items(pl, rname)
    if not all(isinstance(x, dict) for x in items):
        d = {"resource": rname}
        raise APIError(f"GPUStack returned an unexpected {rname} payload.", details=d)
    return items


def _cget(ad, path, rname, params=None):
    base, pages, merged, pg = dict(params or {}), CollectionPages(rname), [], 1
    while True:
        try:
            pl = ad.get_json(path, params={**base, "page": pg, "perPage": 200})
            items = _items(ad, pl, rname)
        except APIError as exc:
            exc.details["page"] = pg
            raise
        merged.extend(items)
        if not pages.more(pl, items, pg):
            return merged
        pg += 1


def _rget(ad, path, rname, params=None):
    red = [_rv(x) for x in _cget(ad, path, rname, params)]
    return {"items": red, "count": len(red)}


def validate_catalog_options(**kw):
    """Validate models catalog arguments before issuing requests."""
    ms_id, cid = kw.get("model_set_id"), kw.get("cluster_id")
    search, cats = kw.get("search"), kw.get("categories")
    if ms_id is not None:
        _pos(ms_id, "--id", "Model set ID")
        if cid is not None:
            _pos(cid, "--cluster-id", "Cluster ID")
        _areq(search is None and cats is None, "cat_cfl", "catalog_selector_conflict")
        return ms_id, cid, None, None
    _areq(cid is None, "cat_cid", "catalog_cluster_id_requires_id")
    cats_v = validate_categories_filter(cats, label="Catalog")
    return None, None, _sn(search), cats_v


def discover_catalog(client, **kw):
    """List model sets in the catalog or inspect specs for one model set."""
    vid, vcid, q, cats = validate_catalog_options(**kw)
    ad = adapt_client(client)
    if vid is not None:
        # v2.3.1 returns all matching specs on page 1; fetch without CollectionPages.
        ps = {"cluster_id": vcid} if vcid is not None else None
        pl = ad.get_json(f"/v2/model-sets/{vid}/specs", params=ps)
        red = [_rv(x) for x in _items(ad, pl, "model set specs")]
        return {
            "model_set_id": vid,
            "cluster_id": vcid,
            "items": red,
            "count": len(red),
        }
    lp = {k: v for k, v in (("search", q), ("categories", cats)) if v}
    lkw = {"resource_name": "model sets", "params": lp or None, "paginate": True}
    red = [_rv(x) for x in ad.list_items_json("model_sets", **lkw)]
    return {"items": red, "count": len(red)}


def validate_pd_modes_options(**kw):
    """Validate models pd-modes arguments before issuing requests."""
    g = kw.get
    cid, be, vn, search = g("cluster_id"), g("backend"), g("vendor"), g("search")
    if not g("resolve", False):
        no_o = all(x is None for x in (cid, be, vn))
        _areq(no_o, "pd_req", "pd_modes_resolve_required")
        return {"resolve": False, "search": _sn(search)}
    _areq(search is None, "pd_cfl", "pd_modes_resolve_conflict")
    if cid is not None:
        _pos(cid, "--cluster-id", "Cluster ID")
    sb = _sn(be)
    bd = display_backend_name(sb) if sb is not None else None
    return {"resolve": True, "cluster_id": cid, "backend": bd, "vendor": _sn(vn)}


def discover_pd_modes(client, **kw):
    """List built-in PD recipes or resolve an eligible PD recipe."""
    opts, ad = validate_pd_modes_options(**kw), adapt_client(client)
    if not opts["resolve"]:
        q = {"search": opts["search"]} if opts["search"] else None
        return _rget(ad, "/v2/pd-modes", "pd modes", q)
    ks = ("cluster_id", "backend", "vendor")
    p = {k: opts[k] for k in ks if opts.get(k) not in (None, "")}
    try:
        return {
            "resolution": _rv(ad.get_json("/v2/pd-modes/resolve", params=p or None))
        }
    except APIError as exc:
        if (exc.details or {}).get("status_code") != 404:
            raise
    be, vn = opts["backend"], opts["vendor"]
    try:
        items = _cget(ad, "/v2/pd-modes", "pd modes")
    except APIError as exc:
        if (exc.details or {}).get("status_code") != 404:
            raise
        items = []
    red = [_rv(x) for x in items]
    bl, vl = be.lower() if be else None, vn.lower() if vn else None
    opts_l, elig, vset = [], [], set()
    for it in red:
        if not isinstance(nm := it.get("name"), str) or not nm:
            continue
        ibs = [str(b).lower() for b in it.get("backends") or [] if isinstance(b, str)]
        gf = it.get("gpu_filters")
        gf_v = gf.get("vendor", []) if isinstance(gf, dict) else []
        ivs = [str(v).lower() for v in gf_v if isinstance(v, str)]
        bok, vok = (
            bl is None or not ibs or bl in ibs,
            vl is None or not ivs or vl in ivs,
        )
        cd = rsn = None
        if not bok:
            cd, rsn = "backend_mismatch", f"Recipe does not target backend {be}."
        elif not vok:
            cd, rsn = "vendor_mismatch", f"Recipe does not target vendor {vn}."
        elif nm != "custom":
            elig.append(it)
            vset.update(ivs)
        opts_l.append(_z(_PD_OPT_K, nm, bok and vok, False, rsn, cd, None))
    cv, rmode, uc, ur = sorted(vset), None, None, None
    if not red:
        uc, ur = "endpoint_unavailable", _E["ep_404"]
    elif vl and len(cv) == 1:
        pref = [m for m in elig if m.get("preferred") is True]
        pick = pref[0] if len(pref) == 1 else (elig[0] if len(elig) == 1 else None)
        if pick is not None:
            rmode = pick["name"]
            next(o for o in opts_l if o["name"] == rmode)["recommended"] = True
        else:
            uc, ur = "no_preferred_recipe", _E["no_pref"]
    else:
        uc, ur = "multiple_vendors" if len(cv) > 1 else "vendors_unknown", _E["pd_unk"]
    res = _z(_PD_RES_K, rmode, vl, ur, uc, None, cv, [], opts_l, True)
    return {"resolution": res, "items": red, "count": len(red), "fallback": True}


def discover_draft_models(client, *, search=None, algorithm=None):
    """List catalog draft models for speculative decoding."""
    q, alg = _sn(search), _sn(algorithm)
    p = {k: v for k, v in (("search", q), ("algorithm", alg)) if v is not None}
    return _rget(adapt_client(client), "/v2/draft-models", "draft models", p or None)


def validate_my_models_options(**kw):
    """Validate models my-models arguments before issuing requests."""
    g = kw.get
    rid, state, search, cats = g("route_id"), g("state"), g("search"), g("categories")
    sort_by, watch = g("sort_by"), g("watch", False)
    if rid is not None:
        _pos(rid, "--id", "Route ID")
        cfl = not watch and all(x is None for x in (state, search, cats, sort_by))
        _areq(cfl, "mm_cfl", "my_models_selector_conflict")
        return rid, None, None, None
    if state is not None and state not in ALLOWED_MY_MODEL_STATES:
        det = {"state": state, "allowed_states": list(ALLOWED_MY_MODEL_STATES)}
        raise ValidationError("Invalid state filter.", details=det)
    vcats = validate_categories_filter(cats, label="Route")
    skw = {"allowed_fields": MY_MODELS_SORTABLE_FIELDS, "resource_label": _MM_LB}
    validate_sort_by(sort_by, **skw)
    return None, state, _sn(search), vcats


def _mm_query(kw, watch=False):
    vid, st, q, cats = validate_my_models_options(**(kw | {"watch": watch}))
    skw = {"allowed_fields": MY_MODELS_SORTABLE_FIELDS, "resource_label": _MM_LB}
    ns = validate_sort_by(kw.get("sort_by"), **skw)
    p = {"state": st, "search": q, "sort_by": ns, "categories": cats}
    return vid, {k: v for k, v in p.items() if v}


def discover_my_models(client, **kw):
    """List accessible model routes or read one accessible route by ID."""
    vid, params = _mm_query(kw)
    ad = adapt_client(client)
    if vid is not None:
        return {"resource": _rv(ad.get_json(f"/v2/my-models/{vid}"))}
    return _rget(ad, "/v2/my-models", "my models", params or None)


def watch_my_models(client, *, events, watch_timeout=60.0, max_events=None, **kw):
    """Stream watch events for accessible model routes."""
    _, p = _mm_query(kw, True)
    wkw = {"events": events, "params": p or None, "scrub_item": _rv}
    wkw |= {"scrub_changed": _rv, "watch_timeout": watch_timeout}
    wkw |= {"max_events": max_events, "resource_name": "accessible model route"}
    return watch_collection(client, "/v2/my-models", **wkw)
