"""Route-level access info and scoped inference API key helpers."""

import json
import os
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core import errors as E
from ..core import file_input as FI
from ..core import redaction as RD
from ..core import value_utils as VU
from . import write_workflow as WW
from .route_management import resolve_route_identity

_gf, _sn, _in = WW.gf, WW.sn, WW.in_
_G1 = "llm embedding reranker decision image text_to_speech speech_to_text;;name scope allowed_model_names owner_principal_id created_at updated_at expires_at;;effective_name_source identity_verified identity_warning_code ready_targets target_count owner_principal_id"
_CAT_ORDER, _KEY_META_FIELDS, _RI_RAW = (WW.t(x) for x in _G1.split(";;"))
_EP_TBL = "llm:chat_completions:/chat/completions;embedding:embeddings:/embeddings;reranker:rerank:/rerank;decision:decision:/systemone;image:image:/images/generations;text_to_speech:text_to_speech:/audio/speech;speech_to_text:speech_to_text:/audio/transcriptions"
_EP_MAP = {r.split(":")[0]: tuple(r.split(":")[1:]) for r in _EP_TBL.split(";")}
_BM_J = '{"llm":{"messages":[{"role":"user","content":"Hello"}]},"embedding":{"input":"Hello"},"reranker":{"query":"Hello","documents":["Hello"]},"image":{"prompt":"A serene mountain landscape"},"text_to_speech":{"input":"Hello","voice":"alloy"},"speech_to_text":{"file":"@sample.wav"}}'
_BM = json.loads(_BM_J)
_E_S = "exp=API key expiry must be a non-negative, representable number of seconds.;;rec=Inspect metadata in the original server and credential context. No usable credential was delivered; do not automatically recreate, rename or revoke the key.;;once_rec=Inspect visible metadata in the original context. Names or masked values do not prove ownership; do not automatically recreate or revoke a key.;;unv=The selected route identity could not be verified; refusing to create an access key.;;cln=GPUStack API key creation did not return a usable scoped inference key; refusing to hand out an incomplete key.;;obs=API key creation was accepted, but its response could not be observed safely; the key exists and its one-time secret may be unavailable.;;ttl=API key creation was accepted, but the requested finite expiry was not verified.;;id=API key creation was accepted but returned no reliable identity.;;rst=API key creation was accepted but returned unverified permission or model restrictions.;;org=API key creation was accepted in a different organization scope than requested.;;val=GPUStack API key response did not include a usable secret value;;raw=Raw API key values are only available when the key is created; access show returns null unless an explicit API key value is provided.;;bind=GPUStack client does not expose route binding lookup capability; bound models remain unknown.;;mult=Route currently binds multiple models; using the raw route name for access scoping.;;unrs=GPUStack route did not expose an effective model name; using the raw route name for access snippets.;;k1=The API key's organization scope could not be verified; no write was sent.;;k2=API key ownership differs from the requested organization scope; no write was sent.;;cf=Fast general assistant with low latency and shorter reasoning.;;cd=Thorough analytical assistant with stronger reasoning and higher latency.;;ins=Select the candidate model best suited for the request.;;ds=Select the right candidate for a quick summary request.;;nf=GPUStack API key was not found; no write was sent.;;inv=API key inventory contains an unverified identity.;;zero=API key id must be greater than zero.;;hint=Choose another name with --key-name.;;desc=Scoped inference API key;;fail_r=GPUStack rejected API key creation.;;fail_u=API key creation outcome is unknown; the key may exist and its secret may be unavailable.;;fail_c=API key name {n!r} is already in use, so the server rejected the new key. Retry with a different --key-name.;;ak_l=gpustackctl api-keys list --output json;;rns=model route targets"
_E = WW.emap(_E_S)
_REQ_KS = ("requested_name", "requested_effective_name", "categories")


@dataclass(slots=True)
class AccessShowOptions:
    """Options controlling route access inspection."""

    route_name: str
    api_key_value: str | None = None


def _all_keys(adp):
    kw = {"resource_name": "api keys", "params": {"user_id": "*"}, "paginate": True}
    return adp.list_items_json("api_keys", **kw)


def _wi(warns, code, key):
    warns.append(VU.render_issue(code=code, message=_E[key]))


def _key_creation_failure_message(intent, *, rejected, conflicted):
    if not rejected:
        return _E["fail_u"]
    return _E["fail_c"].format(n=intent.get("name")) if conflicted else _E["fail_r"]


def validate_key_expiry(expires_in: Any) -> None:
    """Reject negative or unrepresentable key expiry durations."""
    max_s = (datetime.max.replace(tzinfo=UTC) - datetime.now(UTC)).total_seconds()
    bad = type(expires_in) is not int or expires_in < 0 or expires_in > max_s
    if expires_in is not None and bad:
        d = {"reason": "invalid_key_expiry", "expires_in": expires_in}
        raise E.ValidationError(_E["exp"], details=d)


def key_creation_error(resp_in: Any, *, reason: str, message: str) -> E.ValidationError:
    """Retain only safe observed creation fields; never expose a rejected secret."""
    resp = resp_in if isinstance(resp_in, dict) else {}
    kid, raw = WW.pos_id(resp.get("id")), resp.get("value")
    rm = {f: resp[f] for f in _KEY_META_FIELDS if f in resp}
    meta = RD.redact_sensitive_fields(rm, drop_fields={"value", "key", "token"})
    meta["id"] = kid
    err = E.ValidationError(message, details={"reason": reason})
    cmd = f"gpustackctl api-keys get --id {kid} --output json"
    d = {"resource": "api-keys", "id": kid, "phase": "response_validation"}
    d |= {"request_outcome": "succeeded", "metadata": meta, "recovery_note": _E["rec"]}
    d["observation"] = {"status": "unverified", "scope": "creation_response"}
    d["raw_key_available"] = isinstance(raw, str) and bool(raw.strip())
    d["recovery_command"] = cmd if kid is not None else _E["ak_l"]
    err.data = d
    return err


def _kce(resp, reason, msg_key):
    return key_creation_error(resp, reason=reason, message=_E[msg_key])


def validate_created_key(resp: Any, payload: dict, **opts: Any) -> str:
    """Check the one-time response before either entrypoint delivers its secret."""
    eorg = opts.get("expected_owner_principal_id")
    if not isinstance(resp, dict) or WW.pos_id(resp.get("id")) is None:
        raise _kce(resp, "api_key_identity_unverified", "id")
    for field in ("scope", "allowed_model_names"):
        exp, act = payload.get(field), resp.get(field)
        if field == "allowed_model_names" and exp is None:
            ok = field in resp and (act is None or act == [])
        else:
            ok_l = isinstance(act, list)
            ok_s = ok_l and all(isinstance(i, str) and i.strip() for i in act)
            ok = ok_s and isinstance(exp, list) and set(act) == set(exp)
        if not ok:
            raise _kce(resp, "api_key_restrictions_unverified", "rst")
    has_o = eorg is not None and "owner_principal_id" in resp
    if has_o and not WW.org_matches(eorg, resp.get("owner_principal_id")):
        raise _kce(resp, "api_key_organization_mismatch", "org")
    raw = resp.get("value")
    if not isinstance(raw, str) or not raw.strip():
        raise _kce(resp, "api_key_secret_unavailable", "val")
    return raw


def create_api_key_once(adapter: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Create an API key once, preserving safe intent if response observation fails."""
    validate_key_expiry(payload.get("expires_in"))
    fs = ("name", "scope", "allowed_model_names", "expires_in")
    intent, submitted = {f: payload.get(f) for f in fs}, datetime.now(UTC)
    try:
        resp = adapter.post_json("/v2/api-keys", payload)
    except (Exception, KeyboardInterrupt) as cause:
        err = WW.write_error(cause)
        out, st = err.details["request_outcome"], err.details.get("status_code")
        rej, conf = out == "failed", out == "failed" and st == 409
        rep: dict[str, Any] = {"resource": "api-keys", "id": None, "phase": "write"}
        rep |= {"request_outcome": out, "intent": intent}
        rep |= {"recovery_note": _E["once_rec"], "recovery_command": _E["ak_l"]}
        if conf:
            nm = intent["name"]
            c_d = {"field": "name", "requested_name": nm}
            rep["conflict"] = {**c_d, "reason": "name_in_use"}
            ed = {"reason": "key_name_conflict", "requested_name": nm}
            err.details.update(**ed, retry_hint=_E["hint"])
        if out == "succeeded":
            err.message = _E["obs"]
        elif out != "not_sent":
            kw = {"rejected": rej, "conflicted": conf}
            err.message = _key_creation_failure_message(intent, **kw)
        err.details["status_code"], err.data = st, rep
        raise err from None
    ttl = payload.get("expires_in")
    v = resp.get("value") if isinstance(resp, dict) else None
    if ttl and isinstance(v, str) and v.strip():
        try:
            exp = datetime.fromisoformat(resp["expires_at"].replace("Z", "+00:00"))
            now = datetime.now(UTC)
            # Allow 5s clock skew on the returned TTL.
            lo = (exp - submitted).total_seconds() >= ttl - 5
            hi = (exp - now).total_seconds() <= ttl + 5
            ok_ttl = exp.tzinfo is not None and exp > now and lo and hi
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
            ok_ttl = False
        if not ok_ttl:
            raise _kce(resp, "api_key_expiry_unverified", "ttl")
    return resp


def require_api_key_write_scope(adapter: Any, key_id: int) -> None:
    """Refuse an API key write when its owner disagrees with requested organization."""
    if (req := adapter.requested_organization_id()) is None:
        return
    key = next((i for i in _all_keys(adapter) if _in(i, "id") == key_id), None)
    if key is None:
        d = {"reason": "api_key_not_found", "id": key_id}
        d |= {"request_outcome": "not_sent", "requested_organization_id": req}
        raise E.ValidationError(_E["nf"], details=d)
    own, mk = _gf(key, "owner_principal_id"), "observed_owner_principal_id"
    WW.verify_org_scope(adapter, own, key_id, "api_key_id", mk, _E["k1"], _E["k2"])


def delete_api_key_once(adapter: Any, key_id: int, **opts: Any) -> dict[str, Any]:
    """Revoke one API key by ID and verify its disappearance in the same context."""

    def _observe():
        items = _all_keys(adapter)
        if any(WW.pos_id(i.get("id")) is None for i in items):
            raise E.DependencyError(_E["inv"])
        return {"deleted": not any(i["id"] == key_id for i in items)}

    kw: dict[str, Any] = {
        "resource": "api-keys",
        "item_id": key_id,
        "url": opts.get("url", ""),
    }
    if opts.get("verify_requested_scope", True):
        kw["before_write"] = lambda: require_api_key_write_scope(adapter, key_id)
    kw["write"] = lambda: adapter.request("DELETE", f"/v2/api-keys/{key_id}")
    return WW.run_delete(**kw, observe=_observe)


def revoke_api_key(client: Any, *, api_key_id: int) -> tuple[dict, list[dict]]:
    """Revoke one API key by explicit id without retrieving its secret value."""
    if api_key_id <= 0:
        raise E.ValidationError(_E["zero"], details={"api_key_id": api_key_id})
    res = delete_api_key_once(adapt_client(client), api_key_id)
    return {**res, "revoked": True, "api_key": {"id": api_key_id}}, []


def _resolve_route(client, route_name, *, require_effective_name=False):
    adp = adapt_client(client)
    ri, warns = resolve_route_identity(client, route_name, require_effective_name)
    rid, lkp = ri["id"], ri["lookup_name"]
    try:
        kw = {"resource_name": _E["rns"], "params": {"route_id": rid}, "paginate": True}
        targets = adp.list_items_json("model_route_targets", **kw)
    except E.DependencyError:
        _wi(warns, "route_binding_lookup_unavailable", "bind")
        targets = []
    mids = sorted({m for i in targets if (m := _in(i, "model_id"))})
    mods = [adp.get_item("models", mid, resource_name="model") for mid in mids]
    models = [{"id": _in(m, "id"), "name": _sn(m, "name")} for m in mods]
    pnames, seen_p, provs, mpr = {}, set(), [], "model provider"
    for i in targets:
        pid, ov = _in(i, "provider_id"), _sn(i, "overridden_model_name")
        if pid is None or (pid, ov) in seen_p:
            continue
        seen_p.add((pid, ov))
        if pid not in pnames:
            try:
                pv = adp.get_item_json("model_providers", pid, resource_name=mpr)
                pnames[pid] = _sn(pv, "name")
            except (E.APIError, E.DependencyError):
                pnames[pid] = None
        rw = {"provider_id": pid, "provider_name": pnames[pid]}
        provs.append({**rw, "overridden_model_name": ov})
    if len(models) > 1:
        _wi(warns, "effective_model_name_ambiguous", "mult")
    elif ri.get("effective_name") is None:
        _wi(warns, "effective_model_name_unresolved", "unrs")
    ap, princ = adp.get_json(f"/v2/model-routes/{rid}/access"), []
    if isinstance(ap, dict):
        p0, p1 = ap.get("principals"), ap.get("items")
        pk = p0 if isinstance(p0, list) else p1
        if isinstance(pk, list):
            princ = list(pk)
    pol, sc = ri["access_policy"] or _sn(ap, "access_policy"), WW.scrub_url
    out = {"id": rid, "name": sc(lkp), "effective_name": sc(ri["effective_name"])}
    out |= {"lookup_name": sc(lkp), "access_policy": sc(pol), "principals": sc(princ)}
    out |= {k: ri[k] for k in _RI_RAW} | {k: sc(ri.get(k)) for k in _REQ_KS}
    return {**out, "bound_models": sc(models), "bound_providers": sc(provs)}, warns


def _cleanup_created_key(adp: Any, api_key: Any) -> tuple[int | None, dict[str, Any]]:
    key = api_key if isinstance(api_key, dict) else {}
    kid = WW.pos_id(key.get("id"))
    cln: dict[str, Any] = {"attempted": kid is not None, "succeeded": None}
    cln |= {"api_key_id": kid, "request_outcome": "not_sent"}
    cln["verification"] = {"resource": "unknown", "scope": "current_context"}
    if kid is not None:
        try:
            cln.update(delete_api_key_once(adp, kid, verify_requested_scope=False))
            cln["succeeded"] = True
        except E.CLIError as exc:
            cln.update(exc.data)
            cln["succeeded"] = False if cln["request_outcome"] == "failed" else None
            cln["error"] = {"code": exc.code, "message": exc.message}
    return kid, cln


def _validate_or_cleanup(adp, api_key, scope, allowed):
    pl = {"scope": scope, "allowed_model_names": allowed}
    eorg = adp.requested_organization_id()
    try:
        return validate_created_key(api_key, pl, expected_owner_principal_id=eorg)
    except E.ValidationError as err:
        reason = err.details["reason"]
    key = api_key if isinstance(api_key, dict) else {}
    kid, cln = _cleanup_created_key(adp, key)

    def _sl(v):
        xs, fn = v if isinstance(v, list) else (), VU.string_or_none
        return [t for x in xs if (t := fn(x, coerce=True, allow_enum=True)) is not None]

    det = {"reason": reason, "request_outcome": "succeeded", "expected_scope": scope}
    det["actual_scope"] = _sl(key.get("scope"))
    det["expected_allowed_model_names"] = allowed
    det["actual_allowed_model_names"] = _sl(key.get("allowed_model_names"))
    det["api_key_id"], det["cleanup"] = kid, cln
    det["raw_key_available"] = _sn(key, "value") is not None
    if reason == "api_key_organization_mismatch":
        det["requested_organization_id"] = eorg
        det["observed_owner_principal_id"] = key.get("owner_principal_id")
    if cln["succeeded"] is not True:
        det["cleanup_required"] = True
    raise E.DependencyError(_E["cln"], details=det)


def _access_payload(*, route, access_url, api_key_value, api_key):
    m = route.get("effective_name") or route["name"]
    acc = {"access_url": access_url, "model": m, "allowed_model_names": [m]}
    acc["scope"], acc["api_key"] = ["inference"], api_key_value
    oa = {"base_url": access_url, "api_key": api_key_value, "model": m}
    oc = {"api_base_url": access_url, "api_key": api_key_value, "model_id": m}
    xs = route.get("categories")
    raw_c = xs if isinstance(xs, (list, tuple)) else ()
    norm = {i.strip().lower() for i in raw_c if isinstance(i, str)} - {""}
    cat = next((c for c in _CAT_ORDER if c in norm), "llm")
    proto, path = _EP_MAP[cat]
    cr = {"candidate-fast": _E["cf"], "candidate-deep": _E["cd"]}
    q = {"type": "choice", "instructions": _E["ins"], "criteria": cr}
    if cat == "decision":
        body = {"model": m, "state": _E["ds"], "questions": {"model_selection": q}}
    else:
        body = {"model": m, **_BM[cat]}
    is_mp = cat == "speech_to_text"
    ctype = "multipart/form-data" if is_mp else "application/json"
    url = f"{access_url.rstrip('/')}{path}"
    ee = {"protocol": proto, "method": "POST", "url": url, "content_type": ctype}
    ee["form_fields" if is_mp else "body"] = body
    snip = {"openai": oa, "openclaw": oc, "endpoint_example": ee}
    res = {"route": route, "access": acc, "snippets": snip}
    return res if api_key is None else {**res, "api_key": api_key}


def _validate_save_key_dry_run(path: Any) -> str:
    raw = str(path) if isinstance(path, (str, Path)) else ""
    st = raw.strip()
    if not st or st == "-" or any(c in raw for c in "\n\r\x00"):
        if st == "-":
            m = "inference API key destination must name a local file path, not stdout."
        elif any(c in raw for c in "\n\r\x00"):
            m = "inference API key destination must be a single-line file path."
        else:
            m = "inference API key destination cannot be empty."
        raise E.ValidationError(m, details={"reason": "invalid_output_path"})
    dest = Path(os.path.abspath(Path(st).expanduser()))
    if dest.exists() or os.path.lexists(dest):
        m = "inference API key destination already exists; choose a new path."
        raise E.ValidationError(
            m, details={"reason": "destination_exists", "path": str(dest)}
        )
    anc = next((p for p in dest.parents if os.path.lexists(p) or p.exists()), None)
    if anc is not None and not anc.is_dir():
        m = "Cannot create inference API key file; choose a writable path."
        raise E.ValidationError(
            m, details={"reason": "destination_unavailable", "path": str(dest)}
        )
    return str(dest)


def create_route_access(
    client: Any, *, management_base_url: str, route_name: str, **opts: Any
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Resolve a route and create a scoped inference API key."""
    key_name, desc = opts.get("key_name"), opts.get("description")
    exp, save_key_to = opts.get("expires_in"), opts.get("save_key_to")
    validate_key_expiry(exp)
    sk = _validate_save_key_dry_run(save_key_to) if save_key_to is not None else None
    route, warns = _resolve_route(client, route_name, require_effective_name=True)
    if not route.get("effective_name") or not route.get("identity_verified", False):
        raise E.ValidationError(_E["unv"], details={"route": route_name})
    access_url = VU.derive_inference_api_base(management_base_url)
    allowed = [route.get("effective_name") or route["name"]]
    default_name = f"gpustack-route-{route['name']}-{secrets.token_hex(3)}"
    body: dict[str, Any] = {"name": key_name or default_name}
    body |= {"description": desc or _E["desc"], "scope": ["inference"]}
    body |= {"allowed_model_names": allowed, "expires_in": exp}
    if opts.get("dry_run"):
        pv = WW.dry_p("create", "POST", "/v2/api-keys", body)
        out_dry = pv | {"route": route, "access_url": access_url}
        if sk is not None:
            out_dry["save_key_to"] = sk
            if isinstance(out_dry.get("planned_request"), dict):
                out_dry["planned_request"]["save_key_to"] = sk
        return out_dry, warns
    adp = adapt_client(client)
    if save_key_to is not None:
        rkw = {
            "mode": "w",
            "encoding": "utf-8",
            "label": "inference API key",
            "create_parents": True,
        }
        with FI.reserve_private_file(save_key_to, **rkw) as res:
            ak = create_api_key_once(adp, body)
            raw = _validate_or_cleanup(adp, ak, ["inference"], allowed)
            try:
                res.stream.write(f"{raw}\n")
                res.commit()
            except OSError as exc:
                kid, cln = _cleanup_created_key(adp, ak)
                m = "Unable to finish writing inference API key."
                kname = (
                    RD.public_text_or_none(_sn(ak, "name"))
                    if isinstance(ak, dict)
                    else None
                )
                det: dict[str, Any] = {
                    "reason": "destination_unavailable",
                    "path": os.path.abspath(res.dest),
                    "request_outcome": "succeeded",
                    "api_key_id": kid,
                    "api_key_name": kname,
                    "cleanup": cln,
                }
                if cln["succeeded"] is not True:
                    det["cleanup_required"] = True
                raise E.ValidationError(m, details=det) from exc
            saved_path = os.path.abspath(res.dest)
        safe = WW.scrub_url({k: v for k, v in ak.items() if k != "value"})
        safe["value"] = None
        safe["saved_to"] = saved_path
        safe["secret_redacted"] = True
        kw = {"route": route, "access_url": access_url, "api_key_value": None}
        out = _access_payload(**kw, api_key=safe)
        out["key_file"] = saved_path
        out["secret_redacted"] = True
        return out, warns
    ak = create_api_key_once(adp, body)
    raw = _validate_or_cleanup(adp, ak, ["inference"], allowed)
    safe = WW.scrub_url({k: v for k, v in ak.items() if k != "value"})
    safe["value"] = raw
    kw = {"route": route, "access_url": access_url, "api_key_value": raw}
    return _access_payload(**kw, api_key=safe), warns


def show_route_access(
    client: Any, *, management_base_url: str, options: AccessShowOptions
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Show the access shape for an existing route."""
    rname = options.route_name
    route, warns = _resolve_route(client, rname, require_effective_name=True)
    if "/" not in rname:
        warns = [w for w in warns if w.get("code") != "effective_route_name_unverified"]
    access_url = VU.derive_inference_api_base(management_base_url)
    akv = VU.string_or_none(options.api_key_value, coerce=True)
    if akv is None:
        _wi(warns, "api_key_value_unavailable", "raw")
    kw = {"route": route, "access_url": access_url, "api_key_value": akv}
    return _access_payload(**kw, api_key=None), warns
