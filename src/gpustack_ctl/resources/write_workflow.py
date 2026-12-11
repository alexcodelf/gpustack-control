"""Shared write workflow, selector lookup, and instance record redaction."""

import json
import re
import shlex
from enum import Enum
from functools import partial
from typing import Any, Literal

from ..clients.gpustack_adapter import adapt_client
from ..core import control_input as CI
from ..core import errors as E
from ..core import read_deadline as _DL
from ..core import redaction as RD
from ..core import value_utils as VU

ReadDeadlineExpired, bounded_read = _DL.ReadDeadlineExpired, _DL.bounded_read
validate_read_deadline_runtime = _DL.validate_read_deadline_runtime
Outcome = Literal["not_sent", "failed", "unknown", "succeeded"]
_BS_S = "token secret secrets password passwd pwd credential credentials apikey accesskey authkey passphrase netrc htpasswd"
_KS = (("signing", "key"), ("encryption", "key"), ("master", "key"))
_EP = tuple(frozenset(x) for x in _KS)
_BSEGS, _BEXT = frozenset(_BS_S.split()), (".pem", ".key", ".p12", ".pfx", ".jks")
_FLAG_RE, _WS_RE = re.compile(r"(--?[A-Za-z0-9_.-]+)"), re.compile(r"\s+")
_BARE_RE = re.compile(r"^\s*--([A-Za-z][A-Za-z0-9_.-]*)\s*$")
_KVP = r"^(\s*(?:-\s+)?(?:export\s+)?[\"']?([A-Za-z0-9_.-]+)[\"']?\s*(?:=|:(?=\s|$))\s*)(.*?)$"
_KV_RE = re.compile(_KVP)
_OS = ("failed", "not_sent", "succeeded", "unknown")
_E_S = "o_failed=GPUStack rejected the write request.;;o_not_sent=Write was not submitted to the transport.;;o_succeeded=Write succeeded but observation failed.;;o_unknown=Write outcome is unknown; observe the original target before any retry.;;c_not_sent=write_not_sent;;c_succeeded=write_observation_failed;;c_unknown=write_outcome_unknown;;del=Observe the original resource in the same server and credential context; never replay an unknown deletion. Visibility does not prove cascade completion.;;obs_cr=Creation was accepted but could not be verified; do not resubmit.;;pff=Creation preflight failed before any write was submitted.;;rid=GPUStack returned a different route identity than requested; no write was sent.;;r1=The route's organization scope could not be verified; no write was sent.;;r2=Route ownership differs from the requested organization scope; no write was sent.;;pf_to=Creation preflight exceeded its budget.;;wobs=Write succeeded but observation failed.;;cre_id=creation response has no reliable identity;;cre_mis=readback did not match creation intent;;rd_mis=readback did not match requested change;;n_emp={l} name must not be empty.;;id_emp={l} id or name must not be empty.;;id_pos={l} id must be a positive integer;;nf=GPUStack {l} {n!r} was not found.;;amb=Multiple {l}s matched exact name {n!r}; re-run with --id using one of {ids}.;;id_bad=GPUStack {l} record is missing a positive integer id."
_E = dict(p.split("=", 1) for p in _E_S.split(";;"))
_OUTS = {k: (_E[f"o_{k}"], _E.get(f"c_{k}")) for k in _OS}
_NCAP = {"scope": "current_context", "runtime": "not_checked"}
_NCAP["capacity_released"] = "not_checked"
gf, _SL = VU.get_field, RD.scrub_log_text
_rkv, _red = RD.redact_kv_or_comma_list, RD.redact_sensitive_fields
_SC = partial(RD.scrub_inline_secrets, preserve_url_locations=False)
_PUB = partial(RD.public_text_or_none, preserve_url_locations=False)
_span, _js = RD.scan_flag_rhs_span, VU.jsonable


def t(s: str) -> tuple[str, ...]:
    """Split whitespace-delimited words into a tuple."""
    return tuple(s.split())


def emap(s: str) -> dict[str, str]:
    """Parse 'key=msg;;...' specification into an error-message dictionary."""
    return dict(p.split("=", 1) for p in s.split(";;"))


def sn(v: Any, k: str, d: Any = None) -> Any:
    """Return stripped string field or default."""
    return VU.string_or_none(gf(v, k), coerce=True, allow_enum=True) or d


def in_(v: Any, k: str) -> int | None:
    """Return integer field or None."""
    return VU.int_or_none(gf(v, k), coerce=True)


def api(msg: str, code: str | None = None, d: dict | None = None, **kw) -> E.APIError:
    """Construct APIError with optional code and details."""
    det = dict(d or {}, **kw) or None
    return E.APIError(msg, details=det, **({} if code is None else {"code": code}))


def req(cond: Any, msg: str, ns: bool = False, d: dict | None = None, **kw) -> None:
    """Raise ValidationError when cond fails, attaching optional not_sent outcome."""
    if not cond:
        det = dict(d or {}, **kw)
        if ns:
            det["request_outcome"] = "not_sent"
        raise E.ValidationError(msg, details=det or None)


def errs(msgs: dict[str, str]):
    """Return (ar, vr) helpers raising APIError / ValidationError by table key."""

    def ar(k: str, code: str | None = None, d: dict | None = None, **kw):
        raise api(msgs.get(k, k), code, d, **kw)

    def vr(c: Any, k: str, ns: bool = False, d: dict | None = None, **kw):
        if not c:
            req(False, msgs.get(k, k), ns=ns, d=d, **kw)

    return ar, vr


def pos(val: Any, msg: str, ns: bool = False, d: dict | None = None, **kw) -> int:
    """Require a positive int and return it."""
    req(type(val) is int and val > 0, msg, ns=ns, d=d, **kw)
    return val


def pos_id(val: Any) -> int | None:
    """Return val if it is a positive int, else None."""
    return val if type(val) is int and val > 0 else None


def same_id(item: Any, iid: int) -> bool:
    """Check whether item's id matches iid."""
    return (
        (obs := pos_id(gf(item, "id"))) is not None and type(iid) is int and obs == iid
    )


def org_matches(req_o: Any, owner: Any) -> bool:
    """Compare requested org ID and resource owner_principal_id safely."""
    r, o = VU.normalize_positive_org_id(req_o), pos_id(owner)
    return r is not None and o is not None and r == o


def scrub_basic(val: Any) -> Any:
    """Redact sensitive fields, credentials, and inline secrets in data structures."""
    return _SC(RD.redact_url_credentials(_red(val), preserve_locations=True))


def scrub_url(val: Any) -> Any:
    """Redact URL credentials and sensitive fields in a payload."""
    return RD.redact_url_credentials(_red(val), preserve_locations=True)


def chk_yes(dry_run: Any, yes: Any, msg: str) -> None:
    """Require --yes confirmation before executing non-dry-run mutations."""
    if not dry_run and not yes:
        raise E.UserActionRequiredError(msg)


def dry_p(op: str, method: str, path: str, pl=None, iid=None) -> dict:
    """Assemble a redacted dry-run preview dictionary."""
    det, bkw = None if iid is None else {"id": iid}, dict(operation=op, method=method)
    return CI.build_dry_run_preview(**bkw, path=path, payload=pl, details=det)


def dry_upd(op, iid, br, ar, flds, pub, eq=None, pa=None) -> dict[str, Any]:
    """Build update dry-run preview with standardized inputs."""
    p_b, p_a = (pub(br), pub(ar)) if callable(pub) else (pub, pa)
    pl = {"operation": op, "item_id": iid, "fields": flds, "before_raw": br}
    pl |= {"after_raw": ar, "public_before": p_b, "public_after": p_a, "equal_fn": eq}
    return build_update_dry_run_preview(**pl)


def rw(op, res, iid, chg, wf, **kw) -> dict[str, Any]:
    """Dispatch run_write with concise positional defaults."""
    pl = dict(yes=kw.get("yes", True), url=kw.get("url", ""), operation=op)
    pl |= dict(resource=res, item_id=iid, changes=chg, write=wf, observe=kw.get("obs"))
    return run_write(**pl, verify=kw.get("ver"), before_write=kw.get("bw"))


def bread(br: Any, fn: Any, msg: str, **kw: Any) -> Any:
    """Run fn under 10s bounded read budget and raise APIError on timeout."""
    validate_read_deadline_runtime()
    try:
        return br(10.0, fn)
    except ReadDeadlineExpired:
        raise E.APIError(msg, **kw) from None


def _rec_cmd(url: str, res: str, iid: int) -> str:
    px = f"GPUSTACK_URL={shlex.quote(url)} " if url else ""
    act = "models status" if res == "models" else f"{res.replace('_', '-')} get"
    return f"{px}gpustackctl {act} --id {iid} --output json"


def write_outcome(error: Any) -> Outcome:
    """Classify a write error into not_sent, failed, unknown, or succeeded."""
    ed = error.details if isinstance(error, E.CLIError) else {}
    if type(st := ed.get("status_code")) is int and 400 <= st < 500 and st != 408:
        return "failed"
    if (o := ed.get("request_outcome")) in _OUTS:
        return o
    if getattr(error, "_gpustack_write_submitted", None) is False:
        return "not_sent"
    return "unknown"


def write_error(error: Any) -> E.APIError:
    """Wrap any write exception as APIError preserving request_outcome."""
    msg, code = _OUTS[out := write_outcome(error)]
    if out == "failed":
        code = error.code if isinstance(error, E.CLIError) else "api_error"
    det: dict[str, Any] = {"request_outcome": out}
    if isinstance(error, E.CLIError) and "status_code" in error.details:
        det["status_code"] = error.details["status_code"]
    return E.APIError(msg, code=code, details=det)


def run_creation(**kw: Any) -> dict[str, Any]:
    """Submit once; response identity, not a name search, binds the readback."""
    ev = {"operation": kw["operation"], "id": None, "phase": "preflight"}
    ev |= {"context": scrub_url(kw["context"]), "intent": scrub_url(kw["intent"])}
    ev |= {"request_outcome": "not_sent", "observation": {"status": "not_requested"}}
    if kw.get("observations") is not None:
        ev["completed_observations"] = kw["observations"]
    try:
        validate_read_deadline_runtime()
        if (pf := kw.get("preflight")) is not None:
            bounded_read(10.0, pf)
    except (Exception, KeyboardInterrupt, ReadDeadlineExpired) as exc:
        if isinstance(exc, ReadDeadlineExpired):
            err: E.CLIError = api(_E["pf_to"], reason="observation_timeout")
        elif isinstance(exc, E.CLIError):
            err = exc
        else:
            err = api(_E["pff"], "write_not_sent", reason="preflight_failed")
        err.details.update(phase="preflight", request_outcome="not_sent")
        err.data = scrub_url(ev)
        raise err from None
    ev.update(phase="write", request_outcome="not_sent")
    try:
        resp = kw["write"]()
    except (Exception, KeyboardInterrupt) as exc:
        err = write_error(exc)
        ev["request_outcome"] = err.details["request_outcome"]
        err.details["phase"], err.data = "write", scrub_url(ev)
        raise err from None
    # Create endpoints return 2xx after committing; observation errors report succeeded.
    ev |= {"phase": "observe", "request_outcome": "succeeded"}
    ev["observation"] = {"status": "incomplete"}
    try:
        created = kw["identify"](resp.json())
        if (iid := pos_id(created.get("id"))) is None:
            raise ValueError(_E["cre_id"])
        ev["id"], ev["resource"] = iid, scrub_url(created)
        obs = bounded_read(10.0, lambda: kw["observe"](iid))
        ev["observed_resource"] = scrub_url(obs)
        if not same_id(obs, iid) or not kw["verify"](obs, created):
            ev["observation"] = {"status": "mismatched"}
            raise ValueError(_E["cre_mis"])
    except (Exception, KeyboardInterrupt, ReadDeadlineExpired) as exc:
        is_to = isinstance(exc, ReadDeadlineExpired)
        rsn = "observation_timeout" if is_to else "creation_unverified"
        d = {"phase": "observe", "request_outcome": "succeeded", "id": ev["id"]}
        d["reason"] = rsn
        if isinstance(exc, E.CLIError):
            ed = exc.details
            d |= {k: ed[k] for k in ("status_code", "page") if k in ed}
        err = api(_E["obs_cr"], "write_observation_failed", d)
        err.data = scrub_url(ev)
        raise err from None
    ev.update(phase="complete", resource=scrub_url(obs))
    ev["observation"] = {"status": "verified"}
    return scrub_url(ev)


def observe_deleted(adapter: Any, *, resource: str, item_id: int) -> dict[str, Any]:
    """Observe the original resource address; 404 means absence."""
    try:
        adapter.request("GET", f"/v2/{resource}/{item_id}")
    except E.APIError as exc:
        if exc.details.get("status_code") != 404:
            raise
        return {"id": item_id, "deleted": True}
    return {"id": item_id, "deleted": False}


def run_write(**kw: Any) -> dict[str, Any]:
    """Confirm once, issue one write, then optionally verify the result."""
    yes, url, op = kw["yes"], kw["url"], kw["operation"]
    res, iid = kw["resource"], kw["item_id"]
    CI.confirm_change(yes=yes, url=url, operation=op, changes=kw["changes"])
    if (bw := kw.get("before_write")) is not None:
        bw()
    wrote, r = False, {"operation": op, "phase": "written"}
    r["request_outcome"] = "succeeded"
    try:
        written, wrote = kw["write"](), True
        if (obs_fn := kw.get("observe")) is None:
            r["resource"], r["observation"] = written, {"status": "not_requested"}
            return r
        obs = obs_fn()
        if (v_fn := kw.get("verify")) is not None and not v_fn(obs):
            raise ValueError(_E["rd_mis"])
    except (Exception, KeyboardInterrupt) as exc:
        if wrote:
            d = {"request_outcome": "succeeded"}
            if isinstance(exc, E.CLIError) and "status_code" in exc.details:
                d["status_code"] = exc.details["status_code"]
            err = api(_OUTS["succeeded"][0], _OUTS["succeeded"][1], d)
        else:
            err = write_error(exc)
        ph, rc = "observe" if wrote else "write", _rec_cmd(url, res, iid)
        err.details.update(url=url, resource=res, id=iid, phase=ph, recovery_command=rc)
        err.data = dict(err.details)
        raise err from None
    return {**r, "resource": obs, "observation": {"status": "verified"}}


def run_delete(**kw: Any) -> dict[str, Any]:
    """Submit once and check visibility after deletion."""
    res, iid = kw["resource"], kw["item_id"]
    allow_pend = kw.get("allow_pending_cleanup", False)
    vis, obs_res, bw_failed = "unknown", {}, False

    def _obs_once():
        nonlocal vis, obs_res
        d_f = (obs_res := kw["observe"]()).get("deleted")
        if d_f is True:
            vis = "not_visible"
        elif allow_pend and obs_res.get("cleanup_pending") is True:
            vis = "deletion_pending"
        elif d_f is False:
            vis = "visible"
        return obs_res

    def _pre_write():
        nonlocal bw_failed
        try:
            kw["before_write"]()
        except BaseException:
            bw_failed = True
            raise

    def _ver(r):
        ok_p = allow_pend and r.get("cleanup_pending") is True
        return r.get("deleted") is True or ok_p

    bw = _pre_write if kw.get("before_write") is not None else None
    url = kw.get("url") or ""
    try:
        rwk = {"obs": _obs_once, "bw": bw, "ver": _ver, "url": url}
        rw(f"{res} delete", res, iid, {"id": iid}, kw["write"], **rwk)
    except E.CLIError as err:
        if bw_failed:
            err.details.setdefault("phase", "preflight")
            err.details.setdefault("request_outcome", "not_sent")
        rep = {**err.details, "resource": res, "id": iid, "deleted": None}
        rep |= {"verification": {"resource": vis, **_NCAP}, "recovery_note": _E["del"]}
        rep.setdefault("recovery_command", _rec_cmd(url, res, iid))
        if kw.get("observed_before") is not None:
            rep["observed_before"] = kw["observed_before"]
        err.data = rep
        raise
    pend = allow_pend and obs_res.get("cleanup_pending") is True
    v_res = "deletion_pending" if pend else "not_visible"
    out = {"id": iid, "deleted": not pend, "request_outcome": "succeeded"}
    out |= {"phase": "cleanup_pending" if pend else "complete"}
    out["verification"] = {"resource": v_res, **_NCAP}
    if pend:
        out.update(cleanup_pending=True, deleted_at=obs_res.get("deleted_at"))
    return out


def verify_org_scope(adp, owner, iid, id_key, mis_key, miss_msg, mis_msg) -> None:
    """Refuse a write when owner_principal_id disagrees with requested organization."""
    if (req_o := adp.requested_organization_id()) is None:
        return
    d = {"requested_organization_id": req_o, id_key: iid}
    if type(owner) is not int or VU.normalize_positive_org_id(owner) is None:
        req(False, miss_msg, True, d=d, reason="organization_scope_unverified")
    if not org_matches(req_o, owner):
        d["reason"], d[mis_key] = "organization_mismatch", owner
        req(False, mis_msg, True, d=d)


def require_route_write_scope(adapter: Any, route: Any, *, route_id: int) -> None:
    """Refuse a write when the route owner does not match the requested org."""
    if adapter.requested_organization_id() is None:
        return
    if not same_id(route, route_id):
        d = {"reason": "route_identity_mismatch", "requested_route_id": route_id}
        req(False, _E["rid"], True, d=d, observed_route_id=gf(route, "id"))
    own, mk = gf(route, "owner_principal_id"), "observed_route_owner_principal_id"
    verify_org_scope(adapter, own, route_id, "route_id", mk, _E["r1"], _E["r2"])


def resolve_resource_id(client, args, **opts: Any) -> int:
    """Resolve an explicit ID, exact name, or positional selector to a positive int."""
    col, lbl, slug = opts["collection"], opts["resource_label"], opts["resource_slug"]
    id_dest, nf = opts.get("id_dest", "id"), opts.get("name_field", "name")
    if (eid := getattr(args, id_dest, None)) is not None:
        return pos(eid, _E["id_pos"].format(l=lbl), True, id=eid)
    if (sname := getattr(args, "selector_name", None)) is not None:
        if not (raw_name := sname.strip() if isinstance(sname, str) else ""):
            req(False, _E["n_emp"].format(l=lbl), True, reason=f"{slug}_name_empty")
    else:
        rs = getattr(args, "resource_selector", None)
        if not (raw := rs.strip() if isinstance(rs, str) else ""):
            req(False, _E["id_emp"].format(l=lbl), True)
        if CI.ASCII_INT_RE.fullmatch(raw):
            return pos(int(raw), _E["id_pos"].format(l=lbl), True, id=int(raw))
        raw_name = raw
    adp, base = adapt_client(client), dict(opts.get("list_params") or {})
    kw = {"resource_name": f"{lbl}s", "paginate": True}
    kw["params"] = {**base, "search": raw_name}
    items = adp.list_items_json(col, **kw)
    matches = [i for i in items if isinstance(i, dict) and i.get(nf) == raw_name]
    is_mr = not matches and col == "model_routes" and "/" in raw_name
    if is_mr and (sfx := raw_name.rsplit("/", 1)[-1]):
        kw["params"] = {**base, "search": sfx}
        si, ef = adp.list_items_json(col, **kw), "effective_name"
        matches = [i for i in si if isinstance(i, dict) and i.get(ef) == raw_name]
    if not matches:
        m_nf = _E["nf"].format(l=lbl, n=raw_name)
        req(False, m_nf, True, reason=f"{slug}_not_found", name=raw_name)
    if len(matches) > 1:
        ex = t(f"{nf} effective_name owner_principal_id cluster_id backend_source")
        rows = []
        for x in matches:
            rows.append(_red({"id": x.get("id")} | {k: x[k] for k in ex if k in x}))
        cands = sorted(rows, key=lambda e: e["id"] if type(e.get("id")) is int else 0)
        s_ids = sorted({x for i in matches if (x := pos_id(i.get("id"))) is not None})
        det = {"reason": f"{slug}_name_ambiguous", "name": raw_name}
        det |= {"candidates": cands, "candidate_ids": s_ids}
        det["request_outcome"] = "not_sent"
        msg = _E["amb"].format(l=lbl, n=raw_name, ids=s_ids)
        raise E.UserActionRequiredError(msg, details=det)
    if (mid := pos_id(matches[0].get("id"))) is None:
        m_b = _E["id_bad"].format(l=lbl)
        req(False, m_b, True, reason=f"{slug}_identity_invalid", name=raw_name)
    return mid


def redact_diff_value(value: Any, *, redact_urls: bool = False) -> Any:
    """Redact sensitive keys, inline secrets, and URLs for diff previews."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            ks = str(k)
            ok = _SL(ks, preserve_url_locations=True) if redact_urls else ks
            s_key = _red({ks: "probe"}) == {} or RD.is_sensitive_label_key(ks)
            if v is not None and s_key:
                out[ok] = "[REDACTED]"
            elif v is not None and _red({ks: v}) == {}:
                rv = redact_diff_value(v, redact_urls=redact_urls)
                out[ok] = rv if isinstance(v, dict) else "[REDACTED]"
            else:
                out[ok] = redact_diff_value(v, redact_urls=redact_urls)
        return out
    if isinstance(value, list):
        return [redact_diff_value(x, redact_urls=redact_urls) for x in value]
    if redact_urls and isinstance(value, str):
        return _SL(value, preserve_url_locations=True)
    return value


def build_update_dry_run_preview(**kw: Any) -> dict[str, Any]:
    """Construct the dry-run preview envelope for resource update commands."""
    eq, ru, diff = kw.get("equal_fn"), kw.get("redact_urls", False), []
    for f in kw["fields"]:
        rb, ra = kw["before_raw"].get(f), kw["after_raw"].get(f)
        if not (eq(f, rb, ra) if eq is not None else _js(rb) == _js(ra)):
            bf = redact_diff_value(_js(rb), redact_urls=ru)
            af = redact_diff_value(_js(ra), redact_urls=ru)
            diff.append({"field": f, "before": bf, "after": af})
    pv: dict[str, Any] = {"operation": kw["operation"], "id": kw["item_id"]}
    pv |= {"dry_run": True, "remote_write": False, "phase": "dry_run"}
    pv |= {"request_outcome": "not_sent", "has_changes": bool(diff)}
    pv["changed_fields"], pv["diff"] = [e["field"] for e in diff], diff
    pv |= {"before": kw["public_before"], "after": kw["public_after"]}
    if kw.get("planned_request") is not None:
        pv["planned_request"] = kw["planned_request"]
    return pv


def _is_skey(key):
    if not isinstance(key, str) or not key:
        return False
    if _red({key: "probe"}) == {}:
        return True
    for seg in key.split("."):
        low = RD.CAMEL_BOUNDARY_RE.sub("_", seg).lower()
        t_s = (seg.lower() if seg.isupper() else low).replace("-", "_")
        parts = {p for p in t_s.split("_") if p}
        if any(p <= parts for p in _EP):
            return True
    return False


def _scrub_extra(v):
    def _drop(x):
        if not isinstance(x, dict):
            return [_drop(y) for y in x] if isinstance(x, list) else x
        out: dict[str, Any] = {}
        for k, xv in x.items():
            if not _is_skey(str(k)):
                sub = _drop(xv)
                if not (isinstance(xv, dict) and xv and not sub):
                    out[k] = sub
        return out

    return _SC(_drop(_red(v)))


def _redact_argv_entry(entry):
    def _rv(s):
        return _rkv(s, is_sensitive_key=_is_skey)

    exp, mk, st = False, False, entry.strip()
    if st and not st.startswith("-"):
        end, _ = _span(st, 0)
        if RD.KV_ASSIGNMENT_RE.match(st) or end == len(st):
            whole, chg = _rv(entry)
            if chg:
                return _SL(whole), False
    parts, i, n = [], 0, len(entry)
    while i < n:
        if entry[i].isspace():
            parts.append(entry[i : (ne := _WS_RE.match(entry, i).end())])
            i = ne
        elif entry[i] == "-" and (fm := _FLAG_RE.match(entry, i)):
            tok, pe = fm.group(1), fm.end()
            s_long = tok.startswith("--") and _is_skey(tok.lstrip("-"))
            rhs, sep = (pe + 1, "=") if pe < n and entry[pe] == "=" else (None, "")
            if rhs is None and pe < n and entry[pe].isspace():
                vs = _WS_RE.match(entry, pe).end()
                if vs < n and (
                    entry[vs] in ('"', "'")
                    or not entry[vs : _span(entry, vs)[0]].startswith("-")
                ):
                    rhs, sep = vs, entry[pe:vs]
            if rhs is not None:
                ve = _span(entry, rhs)[0]
                nv, chg = ("[REDACTED]", True) if s_long else _rv(entry[rhs:ve])
                if s_long or chg or sep == "=":
                    parts.append(f"{tok}{sep}{nv}")
                    mk, i = mk or chg, ve
                    continue
            if s_long and _BARE_RE.match(entry):
                exp = True
            parts.append(tok)
            i = pe
        elif (te := _span(entry, i)[0]) <= i:
            parts.append(entry[i])
            i += 1
        else:
            nt, chg = _rv(entry[i:te])
            parts.append(nt)
            mk, i = mk or chg, te
    cur = _SL("".join(parts))
    need_r = not mk and not exp and RD.has_credential_arguments([cur])
    return ("[REDACTED]" if need_r else cur), exp


def redact_argv(value: Any) -> Any:
    """Scrub secret flags and assignments from argv lists or command strings."""
    if value is None or isinstance(value, str):
        return None if value is None else _redact_argv_entry(value)[0]
    if not isinstance(value, list):
        v = _js(value) if isinstance(value, dict) else value
        return value if isinstance(value, tuple) else _SC(v)
    out, skip = [], False
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            skip = False
            v = _js(item) if isinstance(item, (dict, list)) else item
            out.append(item if isinstance(item, tuple) else _SC(v))
        elif skip:
            skip = False
            out.append("[REDACTED]")
        else:
            red, exp = _redact_argv_entry(item)
            nxt = value[idx + 1] if idx + 1 < len(value) else None
            skip = bool(exp and isinstance(nxt, str) and not nxt.startswith("-"))
            out.append(red)
    return out


def _redact_file_body(content):
    if not isinstance(content, str):
        return _SC(content)
    if content.strip().startswith(("{", "[")):
        try:
            parsed = json.loads(content)
        except ValueError:
            parsed = None
        if isinstance(parsed, (dict, list)):
            return json.dumps(_scrub_extra(parsed), ensure_ascii=True)
    lines: list[str] = []
    for ln in content.splitlines(keepends=True):
        end = "\r\n" if ln.endswith("\r\n") else ln[-1] if ln[-1:] in "\n\r" else ""
        body = ln[: -len(end)] if end else ln
        kv = _KV_RE.match(body)
        if kv and kv.group(3).strip() and _is_skey(kv.group(2)):
            body = f"{kv.group(1)}[REDACTED]"
        lines.append(_SL(body) + end)
    return "".join(lines)


def _scrub_special(value, special, pub_key=None):
    if not isinstance(raw := _js(value), dict):
        return None if raw is None else _scrub_extra(raw)
    out = dict(raw)
    saved = {k: out.pop(k) for k in special if k in out}
    if pub_key == "reason" and out.get("reason") is not None:
        out["reason"] = _PUB(out["reason"])
    c = res if isinstance(res := _scrub_extra(out), dict) else {}
    c |= {k: fn(saved[k]) for k, fn in special.items() if k in saved}
    if pub_key == "state_message" and (msg := c.get("state_message")) is not None:
        if isinstance(msg, list):
            c["state_message"] = [_PUB(p) if isinstance(p, str) else p for p in msg]
        else:
            c["state_message"] = _PUB(msg)
    return c


def redact_instance_record(item: Any) -> dict[str, Any]:
    """Return a copy of one instance record with credentials and tokens scrubbed."""
    raw_map = _js(item)
    if not isinstance(raw_map, dict):
        skip_t = (str, bytes, int, float, bool, list, tuple, set, Enum)
        no_d = not hasattr(item, "__dict__")
        if item is None or isinstance(item, skip_t) or callable(item) or no_d:
            return {}
        raw_map = _js(vars(item))
    if not isinstance(raw_map, dict) or not raw_map:
        return {}

    def _renv(raw_env):
        if not isinstance(raw_env, dict):
            return _scrub_extra(raw_env)
        out = {}
        for k, v in raw_env.items():
            if not _is_skey(ks := str(k)):
                a = RD.KV_ASSIGNMENT_RE.match(v) if isinstance(v, str) else None
                b = a and _is_skey(a.group(1))
                out[_SL(ks)] = f"{a.group(1)}=[REDACTED]" if b else _SC(v)
        return out

    def _rfiles(raw_files):
        if not isinstance(raw_files, dict):
            return _SC(raw_files)
        extra = (*_EP, {"api", "key"}, {"access", "key"}, {"private", "key"})
        out = {}
        for k, v in raw_files.items():
            low = (ks := str(k)).lower().strip()
            se = {s for s in re.split(r"[/\\._-]+", low) if s}
            sens = (
                low.endswith(_BEXT) or bool(se & _BSEGS) or any(p <= se for p in extra)
            )
            out[_SL(ks)] = "[REDACTED]" if sens else _redact_file_body(v)
        return out

    def _ls(val):
        if isinstance(val, dict):
            val = {k: x for k, x in val.items() if str(k).lower() != "token"}
        return _scrub_extra(val)

    def _sw(val):
        if not isinstance(val, list):
            return _scrub_extra(val)
        sp_w, _s, sm = {"arguments": redact_argv}, _scrub_special, "state_message"
        return [_s(w, sp_w, sm) if isinstance(w, dict) else _SC(w) for w in val]

    sp_cc = {"env": _renv, "args": redact_argv, "files": _rfiles}
    sp_d = {"legacy_stop": _ls, "subordinate_workers": _sw}
    _s = _scrub_special
    sp = {"cache_config": lambda v: None if v is None else _s(v, sp_cc, "reason")}
    sp["distributed_servers"] = lambda v: None if v is None else _s(v, sp_d)
    res = _s(raw_map, sp, "state_message")
    return res if isinstance(res, dict) else {}
