"""Deployment intent resolution, Server assessment, and plan validation."""

import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from ...clients.gpustack_adapter import adapt_client
from ...core import errors, value_utils
from ...models import model_evaluation, model_resolution, model_update_payload
from ...resources import fleet_status, inventory
from .contracts import DeploymentPlan, compute_plan_hash

_e, _vu, _fs, _inv = errors, value_utils, fleet_status, inventory
_me, _mr, _mu = model_evaluation, model_resolution, model_update_payload

DEPLOYMENT_PLAN_VERSION = _DPV = 1
_SR_RAW = "huggingface:huggingface_repo_id;;model_scope:model_scope_model_id;;local_path:local_path"
SOURCE_REFERENCE_FIELDS = _SRF = dict(x.split(":") for x in _SR_RAW.split(";;"))
_INT, _JSON = _vu.int_or_none, _vu.jsonable
_VE, _UA = _e.ValidationError, _e.UserActionRequiredError
_PI, _PE = _e.PlanInvalidError, _e.PlanExpiredError
_CLS = {"VE": _VE, "UA": _UA, "PI": _PI, "PE": _PE}
_S_RAW = "source candidate_id model model_set_id model_set_name catalog_spec_index backend replicas;;source model model_set_id model_set_name;;model_set_id model_set_name catalog_spec_index;;id name owner_principal_id created_at;;spec cluster_id requested server_url organization_id ttl_seconds;;cluster_id spec_cluster_id;;model_set_id cluster_id backend_filter spec_count choices choices_truncated;;replan_required changes blockers;;server_evaluation evaluation_requests deployment_mutation;;source model_set_id model_set_name catalog_spec_index;;field kind proposed;;field kind requested proposed;;index spec redacted;;id owner_principal_id created_at;;requested_organization_id cluster_owner_principal_id server_evaluation_changed application/json"
_SP = [tuple(x.split()) for x in _S_RAW.split(";;")]
_SPEC_EX, _CAND_EX, _NAT_EX, _CL_F, _CID_K = _SP[0], _SP[1], _SP[2], _SP[3], _SP[13]
_K_RO, _K_OP, _R_SEC, _AJ = _SP[14]
_M_RAW = "csr:VE:cluster_selection_required:Select one numeric cluster ID with --cluster-id; inspect clusters list for available targets.;;cii:VE:cluster_id_invalid:cluster_id in the specification file must be a positive integer.;;cic:VE:cluster_id_conflict:--cluster-id conflicts with cluster_id in the specification file.;;cmnf:VE:catalog_model_set_not_found:The selected Catalog model set is not visible.;;cmm:VE:catalog_model_set_mismatch:Catalog name does not match the selected model-set ID.;;csu:UA:catalog_spec_unavailable:No Catalog specification matches the selected model set, cluster, and backend.;;cssr:UA:catalog_spec_selection_required:Choose one Catalog specification with --catalog-spec-index; no backend or performance ranking is inferred.;;cnv:VE:cluster_not_visible:The selected cluster is not uniquely visible in this context.;;api:PI:assessed_plan_invalid:The deployment plan does not bind one complete Server assessment to its reviewed input; regenerate it.;;cicg:PE:cluster_identity_changed:Selected cluster identity changed; create a new plan.;;cg:PE:cluster_identity_changed:The selected cluster is no longer uniquely visible; re-observe the target.;;gsu:VE:group_create_schema_unavailable:Server does not declare a group creation request.;;sec:UA:server_evaluation_changed:Server recheck did not preserve the approved specification; no deployment was created.;;sei:VE:server_evaluation_incompatible:Server did not find this specification compatible; inspect its assessment.;;sdr:VE:server_defaults_redacted:Server returned redacted evidence; it cannot supply an executable specification.;;sdi:VE:server_defaults_invalid:A default specification included runtime state.;;sdu:VE:server_defaults_unrepresentable:Server defaults cannot be safely represented by this deployment contract.;;dbu:VE:deployment_backend_unresolved:Select an explicit backend or a Catalog specification with a backend.;;eop:VE:evaluation_only_placement:Catalog GPU filters are not ModelCreate placement constraints; select an explicit native specification with a worker/gpu selector.;;ne:VE::An explicit deployment name must be a non-empty string.;;br:VE::Deployment replicas must be at least one.;;nu:VE::Deployment planning requires the selected Server URL.;;bt:VE::Plan lifetime must be between 1 and 86400 seconds.;;nc:VE::--name conflicts with the selected specification.;;nr:VE::The selected source requires an exact model reference.;;sm:VE::--spec-file cannot be combined with model-reference or configuration overrides.;;ns:VE::The specification requires a native source.;;cm:VE::candidate_id cannot be combined with explicit model-reference fields.;;nsr:VE::Deployment requires an exact supported source and model reference.;;cs:VE::Catalog selectors require a Catalog model set.;;bd:VE::Invalid distributed inference choice.;;bs:VE::Invalid placement strategy.;;cnm:VE::Catalog plans require a model-set selection, not --model.;;ci:VE::Catalog plans require a positive model-set ID.;;csh:VE::Catalog returned a non-object specification; no choice can be approved.;;nn:VE::The deployment requires an explicit non-empty name.;;mp:VE::Model metadata cannot replace CLI receipt provenance.||Server proposed changing explicit input {p}; create and review a new specification."
_MS, _CONF_MSG = _M_RAW.split("||")
_TBL = {k: (_CLS[c], r, m) for x in _MS.split(";;") for k, c, r, m in [x.split(":", 3)]}
_CL_KW = {"resource_name": "clusters", "paginate": True}
_EV_KW = {"preserve_locations": True}
_HDR_K = ("deployment", "compatible", "succeeded", False, True, "ready", [])


@dataclass(frozen=True, slots=True)
class DeploymentIntent:
    """User-selected inputs before Server assessment and default review."""

    candidate_id: str | None = None
    source: str | None = None
    model: str | None = None
    model_set_id: int | str | None = None
    model_set_name: str | None = None
    cluster: str | int | None = None
    backend: str | None = None
    replicas: int | None = None
    distributed_across_workers: str = "auto"
    scheduling_preference: str = "auto"
    model_spec: dict[str, Any] | None = None
    catalog_spec_index: int | None = None
    name: str | None = None
    ttl_seconds: int = 900


_DP_FIELDS = frozenset(DeploymentPlan.__dataclass_fields__)


def _p(idx, *vs):
    return dict(zip(_SP[idx], vs, strict=True))


def _chk(bad, mk, **det):
    if not bad:
        return
    cls, rsn, msg = _TBL[mk]
    raise cls(msg, details={"reason": rsn, **det} if rsn else det)


def _blk(k, msg=None):
    c, m = _TBL[k][1] if k in _TBL else k, msg or _TBL[k][2]
    return {"code": c, "message": m, "details": {}}


def _any(obj, names):
    return any(getattr(obj, k) is not None for k in names)


def prepare_deployment(
    client, intent, *, environment_url=None, environment_organization_id=None
):
    """Resolve user inputs into a ModelSpec and ask Server to assess it."""
    i, u, eo = intent, environment_url, environment_organization_id
    cid, reps, ms = _INT(i.cluster, coerce=True), i.replicas, i.model_spec
    _chk(isinstance(i.cluster, bool) or cid is None or cid <= 0, "csr")
    _chk(not u, "nu")
    _chk(reps is not None and (type(reps) is not int or reps < 1), "br", replicas=reps)
    ns = (i.name, ms.get("name") if ms is not None else None)
    bad_n = any(n is not None and (not isinstance(n, str) or not n.strip()) for n in ns)
    _chk(bad_n, "ne", field="name")
    spec, req = resolve_deployment_intent(client, i, cid)
    if i.name is not None:
        _chk(ms is not None and spec.get("name") not in (None, i.name), "nc")
        spec["name"] = i.name
    if not spec.get("name"):
        src = spec.get("source")
        ref = spec.get(SOURCE_REFERENCE_FIELDS.get(src or "", ""))
        _chk(not isinstance(ref, str) or not ref.strip(), "nr")
        tail = ref.rstrip("/").rsplit("/", 1)[-1]
        raw = f"local-{tail}" if src == "local_path" else ref
        slug = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
        nm_s = slug if slug and slug[0].isalpha() else f"m-{slug}"
        spec["name"] = nm_s[:48].rstrip("-")
    spec.setdefault("replicas", 1)
    bdp = _p(4, spec, cid, req, u, eo, i.ttl_seconds)
    return build_deployment_plan(client, **bdp)


def resolve_deployment_intent(client, intent, cluster_id):
    """Resolve explicit spec files, candidate IDs, Catalog entries, or native references."""
    i, cid = intent, cluster_id
    if i.model_spec is not None:
        dw, sp = i.distributed_across_workers, i.scheduling_preference
        _chk(_any(i, _SPEC_EX) or dw != "auto" or sp != "auto", "sm")
        spec = deepcopy(i.model_spec)
        if "cluster_id" in spec:
            scid = spec.pop("cluster_id")
            _chk(isinstance(scid, bool), "cii", **_p(5, cid, scid))
            _chk(scid is not None and scid != cid, "cic", **_p(5, cid, scid))
        _chk(not isinstance(src := spec.get("source"), str), "ns")
        ref = spec.get(SOURCE_REFERENCE_FIELDS.get(src, ""))
        ms = "modelscope" if src == "model_scope" else src
        return spec, {"source": ms, "model": ref, "input": "spec_file"}
    if i.candidate_id:
        _chk(_any(i, _CAND_EX), "cm")
        src, mdl = _mr.split_candidate_id(i.candidate_id)
    else:
        src, mdl = i.source, i.model
    if src == "catalog":
        _chk(i.model is not None, "cnm")
        ident = _INT(mdl if i.candidate_id else i.model_set_id, coerce=True)
        _chk(ident is None or ident <= 0, "ci")
        ad = adapt_client(client)
        mset = _inv.find_catalog_model_set(ad, ident)
        _chk(mset is None, "cmnf", model_set_id=ident)
        _chk(i.model_set_name not in (None, mset["name"]), "cmm", model_set_id=ident)
        specs = [_JSON(x) for x in _inv.list_catalog_specs(ad, ident, cluster_id=cid)]
        _chk(any(not isinstance(x, dict) for x in specs), "csh")
        if (b := i.backend) is not None:
            w = (_cb := _inv.canonicalize_backend_name)(b)
            specs = [s for s in specs if _cb(s.get("backend")) == w]
        _chk(not specs, "csu", model_set_id=ident, backend=b)
        idx = 0 if (ci := i.catalog_spec_index) is None and len(specs) == 1 else ci
        if type(idx) is not int or not 0 <= idx < len(specs):
            cs, _per = [], _me.public_evaluation_result
            for k, s in enumerate(specs[:20]):
                p = _per({"default_spec": s}).get("default_spec", {})
                cs.append(_p(12, k, p, p != s))
            det = _p(6, ident, cid, b, len(specs), cs, len(specs) > len(cs))
            _chk(True, "cssr", **det)
        spec = deepcopy(specs[idx])
        spec.pop("owner_principal_id", None)
        spec.pop("ready_replicas", None)
        req = _p(9, "catalog", ident, mset["name"], idx)
    else:
        nat = "model_scope" if src == "modelscope" else src
        ok_m = isinstance(mdl, str) and bool(mdl.strip())
        _chk(nat not in SOURCE_REFERENCE_FIELDS or not ok_m, "nsr")
        _chk(_any(i, _NAT_EX), "cs")
        spec = {"source": nat, SOURCE_REFERENCE_FIELDS[nat]: mdl}
        req = {"source": src, "model": mdl}
        if (b := i.backend) is not None:
            cb = _inv.canonicalize_backend_name(b)
            spec["backend"] = _inv.display_backend_name(cb) or b
    if i.replicas is not None:
        spec["replicas"] = i.replicas
    if (dw := i.distributed_across_workers) != "auto":
        _chk(dw not in {"true", "false"}, "bd")
        spec["distributed_inference_across_workers"] = dw == "true"
    if (sp := i.scheduling_preference) != "auto":
        _chk(sp not in {"binpack", "spread"}, "bs")
        spec["placement_strategy"] = sp
    return spec, req


def observe_cluster(client, cluster_id):
    """Read cluster identity fields for one uniquely visible cluster ID."""
    items = adapt_client(client).list_items_json("clusters", **_CL_KW)
    ms = [x for x in items if _INT(x.get("id")) == cluster_id]
    _chk(len(ms) != 1, "cnv", cluster_id=cluster_id)
    return {k: ms[0].get(k) for k in _CL_F}


def build_deployment_plan(
    client,
    *,
    spec,
    cluster_id,
    requested,
    server_url,
    organization_id=None,
    ttl_seconds=900,
):
    """Evaluate a specification on the Server and construct a hash-sealed plan."""
    req, u = {"cluster_id": cluster_id, "model_specs": [deepcopy(spec)]}, server_url
    _me.validate_evaluation_request(req)
    _chk(type(ttl_seconds) is not int or not 1 <= ttl_seconds <= 86400, "bt")
    _validate_input(spec)
    cl = observe_cluster(client, cluster_id)
    ev = _me.evaluate_model(client, request=req, server_url=u, **_EV_KW)
    rev, chg, blk = review_server_defaults(spec, ev)
    if ev["status"] != "compatible":
        blk.append(_blk("sei"))
    st, now = "blocked" if blk else "ready", datetime.now(UTC)
    env = {"url": _vu.derive_public_server_base(u)}
    if organization_id is not None:
        env["organization_id"] = str(organization_id)
    opid, dep = cl.get("owner_principal_id"), {"status": "not_assessed"}
    if st == "ready":
        dep = _fs.observe_backend_dependency(client, rev, **{_K_OP: opid})
    c0, ex = now.isoformat(), (now + timedelta(seconds=ttl_seconds)).isoformat()
    rcp = deepcopy(requested)
    plan = DeploymentPlan(_DPV, st, c0, ex, rcp, env, cl, ev, rev, chg, blk, dep)
    plan.plan_hash = compute_plan_hash(plan)
    plan.plan_id = f"plan-{plan.plan_hash[:12]}"
    return plan, []


def _validate_input(spec):
    _chk(not isinstance(spec.get("name"), str) or not spec["name"].strip(), "nn")
    _chk(type(spec.get("replicas")) is not int or spec["replicas"] < 1, "br")
    bad_m = any(str(k).startswith("gpustack_control_") for k in spec.get("meta") or {})
    _chk(bad_m, "mp")


def review_server_defaults(spec, evaluation):
    """Merge missing Server defaults without overwriting explicit caller inputs."""
    rev, chg, blk = deepcopy(spec), [], []
    if evaluation.get("result_redacted"):
        blk.append(_blk("sdr"))
    if (prop := evaluation["result"].get("default_spec")) is not None:
        prop = deepcopy(prop)
        ready = prop.pop("ready_replicas", 0)
        if ready not in (0, None) or isinstance(ready, bool):
            blk.append(_blk("sdi"))
        _merge(rev, prop, chg, blk)
    try:
        cid = evaluation["request"]["cluster_id"]
        _me.validate_evaluation_request({"cluster_id": cid, "model_specs": [rev]})
        _validate_input(rev)
    except _VE:
        blk.append(_blk("sdu"))
    if not isinstance(rev.get("backend"), str) or not rev["backend"].strip():
        blk.append(_blk("dbu"))
    if rev.get("gpu_filters"):
        blk.append(_blk("eop"))
    chg.sort(key=lambda x: x["field"])
    blk.sort(key=lambda x: (x["code"], x["message"]))
    return rev, chg, blk


def _merge(tgt, prop, chg, blk, pfx=""):
    for k, v in prop.items():
        p = f"{pfx}.{k}" if pfx else k
        if k not in tgt:
            tgt[k] = deepcopy(v)
            chg.append(_p(10, p, "added", deepcopy(v)))
        elif isinstance(tgt[k], dict) and isinstance(v, dict):
            _merge(tgt[k], v, chg, blk, p)
        elif tgt[k] != v or type(tgt[k]) is not type(v):
            chg.append(_p(11, p, "conflict", deepcopy(tgt[k]), deepcopy(v)))
            blk.append(_blk("server_defaults_conflict", _CONF_MSG.format(p=p)))


def validate_assessed_plan(plan):
    """Recompute and verify plan consistency from its embedded assessment."""
    _fs.validate_backend_dependency(plan.get("backend_dependency"))
    try:
        ev, req = plan["evaluation"], plan["evaluation"]["request"]
        _me.validate_evaluation_request(req)
        _me.validate_evaluation_result(ev["result"], req["cluster_id"])
        rev, chg, blk = review_server_defaults(req["model_specs"][0], ev)
        rs, ct, en = ev["result"], ev["context"], plan["environment"]
        pr, cid = plan["requested"], plan["cluster"]["id"]
        r_src = "modelscope" if (s0 := rev["source"]) == "model_scope" else s0
        rp = (pr.get("source"), pr.get("model"))
        ev_k = (ev.get("status"), ev.get("request_outcome"), rs.get("error") is True)
        pl_k = (rs["compatible"], plan.get("status"), plan.get("blockers"))
        bad = "revision" in pr or bool(blk) or bool(set(plan) - _DP_FIELDS)
        c_got = (ct["server_url"], ct.get(_K_RO), type(cid), cid)
        c_exp = (en["url"], en.get("organization_id"), int, req["cluster_id"])
        bad |= rp[0] != "catalog" and rp != (r_src, rev[_SRF[s0]])
        bad |= (plan.get("plan_kind"), *ev_k, *pl_k) != _HDR_K or c_got != c_exp
        if bad or rev != plan["reviewed_spec"] or chg != plan["default_changes"]:
            raise ValueError
    except (KeyError, TypeError, ValueError, _VE, _e.APIError) as err:
        raise _PI(_TBL["api"][2], details={"reason": _TBL["api"][1]}) from err


def recheck_deployment(client, plan):
    """Re-verify cluster identity, group schema, evaluation, and backend dependency before write."""
    validate_assessed_plan(plan)
    prev = plan["cluster"]
    try:
        curr = observe_cluster(client, prev["id"])
    except _VE as err:
        raise _PE(_TBL["cg"][2], details={"reason": _TBL["cg"][1]}) from err
    _chk(any(prev.get(k) != curr.get(k) for k in _CID_K), "cicg")
    spec = plan["reviewed_spec"]
    if spec.get("roles"):
        doc = adapt_client(client).get_openapi_json(refresh=True)
        try:
            rb = doc["paths"]["/v2/models"]["post"]["requestBody"]["content"]
            props = _mu.field_schema(rb[_AJ]["schema"], doc)["properties"]
        except (KeyError, TypeError):
            _chk(True, "gsu")
        _me.validate_group_properties(doc, spec, props)
    req = {"cluster_id": prev["id"], "model_specs": [deepcopy(spec)]}
    url = plan["environment"]["url"]
    res = _me.evaluate_model(client, request=req, server_url=url, **_EV_KW)
    rev, chg, blk = review_server_defaults(spec, res)
    if res["status"] != "compatible" or blk or rev != spec:
        det = {"reason": _R_SEC, **_p(7, True, chg, blk)}
        err, err.data = _UA(_TBL["sec"][2], details=det), _p(8, res, 1, False)
        raise err
    opid, bd = prev.get("owner_principal_id"), plan["backend_dependency"]
    try:
        _fs.recheck_backend_dependency(client, spec, bd, **{_K_OP: opid})
    except (_PE, _PI, _UA) as err:
        err.data = _p(8, res, 1, False) | {"request_outcome": "not_sent"}
        raise
    return res
