"""Canonical deployment identity projection and drift comparison."""

from ..core import errors as _e
from ..core import value_utils as _vu

_gf, _PI, _UA = _vu.get_field, _e.PlanInvalidError, _e.UserActionRequiredError
_G = "server_url model_id cluster_id route_id;;model_created_at owner_principal_id route_owner_principal_id route_name effective_name;;id weight fallback_status_codes;;name effective_name owner_principal_id;;name created_at owner_principal_id;;requested_organization_id organization_id owner_principal_id route_owner_principal_id;;server_url organization_id tenant_context requested_organization_id model_id model_name model_created_at owner_principal_id cluster_id route_id route_name effective_name route_owner_principal_id target_ids target_bindings;;model route targets server_url organization_id require_unique_target"
_MK, _OK, _TK, _RK, _MF, _SK, _IK, _BK = [tuple(x.split()) for x in _G.split(";;")]
_M_RAW = "os:organization_scope_unverified:The model's requested organization scope could not be verified.;;om:organization_mismatch:Model ownership differs from the requested organization scope.;;ii:identity_incomplete:Deployment identity is incomplete.;;ta:target_identity_ambiguous:The deployment does not have one unambiguous route target.;;ra:target_identity_ambiguous:The model does not have one unambiguous route target.;;td:target_identity_drift:The requested route target is no longer attached to the model.;;ru:route_identity_unverified:The model route identity could not be verified.;;rt:route_attr:This workflow requires a single-model route without fallback targets."
_TBL = {k: (r, m) for x in _M_RAW.split(";;") for k, r, m in [x.split(":", 2)]}
_OI, _RO = "organization_id", "requested_organization_id"


def _fail(cls, k, rsn=None, **det):
    dr, msg = _TBL[k]
    raise cls(msg, details={"reason": rsn or dr, **det})


def _list(ad, ep, rn, **p):
    return ad.list_items_json(ep, resource_name=rn, params=p, paginate=True)


def same_org_scope(left, right):
    """Compare two organization or principal scopes, normalizing positive integers."""
    if left is None or right is None:
        return left is None and right is None
    no = _vu.normalize_positive_org_id
    li, ri = no(left), no(right)
    both = li is not None and ri is not None
    return li == ri if both else str(left).strip() == str(right).strip()


def identity_org_scope(identity, *, environment=None):
    """Resolve effective org or principal scope across v2.x and v2.3.1 fields."""
    ev = environment.get(_OI) if hasattr(environment, "get") else None
    cs = [identity.get(_SK[0]), ev, *(identity.get(k) for k in _SK[1:])]
    return next((c for c in cs if c is not None), None)


def require_requested_model_scope(model, organization_id):
    """Verify the model's observed scope against the requested organization."""
    if organization_id is None:
        return
    obs, oid = _gf(model, _OI), organization_id
    obs = _gf(model, "owner_principal_id") if obs is None else obs
    if obs is None:
        _fail(_PI, "os", requested_organization_id=oid)
    if not same_org_scope(obs, oid):
        _fail(_PI, "om", requested_organization_id=oid, observed_model_scope=obs)


def build_deployment_identity(
    *, model, route, targets, server_url, organization_id, require_unique_target=True
):
    """Project one deployment identity from observed model, route, and target data."""
    mid, cid, rid = _gf(model, "id"), _gf(model, "cluster_id"), _gf(route, "id")
    if type(mid) is not int or type(cid) is not int or type(rid) is not int:
        _fail(_PI, "ii")
    mt = [t for t in targets if t.get("route_id") == rid and t.get("model_id") == mid]
    if require_unique_target and (len(mt) != 1 or mt[0].get("fallback_status_codes")):
        tids = [t.get("id") for t in mt]
        _fail(_UA, "ta", model_id=mid, route_id=rid, target_ids=tids)
    raw = route.get("raw")
    rr = raw if isinstance(raw, dict) or hasattr(raw, "get") else {}
    m_org = _gf(model, _OI, None)
    eo = m_org if m_org is not None else rr.get(_OI)
    require_requested_model_scope(model, organization_id)
    mt_i = [{k: t.get(k) for k in _TK} for t in mt if type(t.get("id")) is int]
    bs = sorted(mt_i, key=lambda b: b["id"])
    tc = {"status": "unknown", "reason": "effective_auth_context_not_observed"}
    u = _vu.derive_public_server_base(server_url)
    se, ro = (None if x is None else str(x) for x in (eo, organization_id))
    mf, rf = [_gf(model, k) for k in _MF], [route.get(k) for k in _RK]
    vals = (u, se, tc, ro, mid, *mf, cid, rid, *rf, [b["id"] for b in bs], bs)
    return dict(zip(_IK, vals, strict=True))


def observe_deployment_identity(
    adapter,
    *,
    model_id,
    server_url,
    organization_id,
    route_id=None,
    require_unique_target=True,
):
    """Read a model, its route target, and route identity as one projection."""
    ad, mid, rid = adapter, model_id, route_id
    m = ad.get_item_json("models", mid, resource_name="model")
    raw_t = _list(ad, "model_route_targets", "route targets", model_id=mid)
    mts = [t for t in raw_t if t.get("model_id") == mid]
    rids = sorted({t.get("route_id") for t in mts if type(t.get("route_id")) is int})
    if rid is None:
        if len(rids) != 1:
            _fail(_UA, "ra", model_id=mid, route_ids=rids)
        rid = rids[0]
    elif rid not in rids:
        _fail(_UA, "td", field="route_id", model_id=mid, route_id=rid)
    try:
        rr = ad.get_item_json("model_routes", rid, resource_name="model route")
    except Exception:
        rs = _list(ad, "model_routes", "model routes", id=rid)
        rr = next((x for x in rs if x.get("id") == rid), {})
    if rr.get("id") != rid:
        _fail(_UA, "ru", route_id=rid)
    rt = {k: rr.get(k) for k in _RK} | {"id": rid, "raw": rr}
    args = (m, rt, mts, server_url, organization_id, require_unique_target)
    return m, build_deployment_identity(**dict(zip(_BK, args, strict=True)))


def require_route_attribution(adapter, identity, *, reason):
    """Require the whole route to serve only this model without fallback targets."""
    rid, mid = identity["route_id"], identity["model_id"]
    raw_t = _list(adapter, "model_route_targets", "route targets", route_id=rid)
    ts = [t for t in raw_t if t.get("route_id") == rid]
    bad = len(ts) != 1 or ts[0].get("model_id") != mid
    if bad or ts[0].get("fallback_status_codes"):
        _fail(_UA, "rt", rsn=reason, status="unknown", model_id=mid, route_id=rid)


def identity_mismatches(planned, observed, *, allow_requested_org_promotion=False):
    """Return field-level differences between two identity projections."""
    pg, og = planned.get, observed.get
    out = {f: {"planned": pg(f), "current": og(f)} for f in _MK if pg(f) != og(f)}
    for f in (_OI, _RO):
        prm = f == _RO and allow_requested_org_promotion and pg(f) is None
        if not prm and not same_org_scope(pg(f), og(f)):
            out[f] = {"planned": pg(f), "current": og(f)}
    for f in _OK:
        if pg(f) is not None and pg(f) != og(f):
            out[f] = {"planned": planned[f], "current": og(f)}
    pb, ob = pg("target_bindings"), og("target_bindings")
    if pb is not None and ob is not None:
        if pb != ob:
            out["target_bindings"] = {"planned": pb, "current": ob}
    elif pg("target_ids") != og("target_ids"):
        out["route_target"] = {"planned": pg("target_ids"), "current": og("target_ids")}
    return out
