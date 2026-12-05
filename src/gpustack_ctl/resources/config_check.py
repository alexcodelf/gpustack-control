"""Read-only configuration, TLS/proxy, probe, and tenant-scope health checks."""

import ipaddress
import os
import ssl
import stat
import time
from argparse import Namespace
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import urlsplit

from ..clients.gpustack_adapter import adapt_client
from ..clients.gpustack_client import tls_context, use_proxy_env_for_url
from ..core import config as CFG
from ..core import errors as E
from ..core import redaction as RD
from ..core import value_utils as VU
from ..core.context import CLIContext
from ..output import render_success
from . import write_workflow as WW
from .inventory import list_clusters

_sn, _in = VU.string_or_none, VU.int_or_none
_es, _ri = CFG.env_string, VU.render_issue
_pmw = VU.pinned_key_organization_mismatch_warning
_AE, _CE, _DE = E.APIError, E.ConfigError, E.DependencyError
_ru = partial(RD.redact_url_credentials, preserve_locations=True)
_G = "GPUSTACK_URL GPUSTACK_API_KEY GPUSTACK_ORGANIZATION_ID GPUSTACK_PROFILE GPUSTACKCTL_STATE_DIR;;HTTPS_PROXY HTTP_PROXY ALL_PROXY;;config_file tls_and_proxy server_openapi management_auth;;gpustackctl configure|gpustackctl config get"
_GP = _G.split(";;")
_ENV_OVR, _PROXY_VARS, _STAGES = (WW.t(_GP[i]) for i in (0, 1, 2))
_SUG_CMDS = tuple(_GP[3].split("|"))
_KEY_PER_PG, _KEY_MAX_PG = 100, 10
_E_S = "url=GPUSTACK_URL must be an absolute http(s) service URL with a valid host and port, without user information, query, fragment or whitespace. Supply credentials separately.;;ca=SSL_CERT_FILE/SSL_CERT_DIR must identify a readable CA bundle or certificate directory.;;priv=Credential configuration must be private (0600), owned by this user, with one link and a non-shared parent. Fix permissions before retrying. Run 'chmod 600 {path}' before retrying.;;sdir=Cannot prepare the private state directory; check GPUSTACKCTL_STATE_DIR and directory permissions.;;miss=Missing required connection setting {key}. Run 'gpustackctl configure', select a configured profile with '--profile NAME', or set {key}.;;http=GPUSTACK_URL uses cleartext HTTP on a non-loopback host; management credentials are sent without TLS.;;org=GPUSTACK_ORGANIZATION_ID must be a positive numeric string when provided.;;mem=Requested organization ID is not in the caller's visible organization memberships.;;trunc=API key scan reached the bounded limit of {lim} keys without observing a pinned-key mismatch; later keys were not scanned.;;nex=Unversioned server probes (/healthz, /readyz, /version) returned HTTP 404 (not exposed).;;who=Could not read /v2/users/me or /v2/users/me/organizations.;;ok=Configuration and GPUStack management connectivity verified.;;pskip=Skipped because management connectivity was not established.;;sk_res=Skipped because configuration resolution failed.;;sk_val=Skipped because configuration validation failed.;;sk_url=Skipped because GPUSTACK_URL is invalid.;;sk_tls=Skipped because TLS CA configuration is invalid.;;sk_cli=Skipped because client TLS setup failed.;;tls=TLS handshake with GPUStack Server failed.;;m_url=Missing required connection setting GPUSTACK_URL.;;sk_url2=Skipped because GPUSTACK_URL is not set.;;m_key=Missing required connection setting GPUSTACK_API_KEY.;;sk_key=Skipped because GPUSTACK_API_KEY is not set.;;sk_oa=Skipped because /openapi.json could not be reached.;;ed_y=; active environment overrides: {s}.;;ed_n=; no environment overrides.;;no_p=Could not read {eps} (insufficient permissions or unsupported endpoints).;;t_ok=Verified tenant scope (principal: {ul}, organizations: {oc}, requested_organization_id: {ro_s});;pdeg=Server probes degraded: /healthz ({hz}), /readyz ({rz}), /version ({vs}).;;pok=Probed /healthz ({hz}), /readyz ({rz}), /version ({vs}).;;vo_u=visible organizations unknown"
_E = WW.emap(_E_S)
_ERRS_T = (_AE, _DE, ValueError, TypeError, AttributeError, ssl.SSLError)
_BASE = {"read_only": True, "inference_request_count": 0}


def _chk(name, status, detail, **extra):
    return {"name": name, "status": status, "detail": detail, **extra}


def _ce(msg, reason, **det):
    return _CE(msg, details={"reason": reason, **det})


def _ae(msg, code="remote_unavailable", det=None):
    return _AE(msg, code=code, details=det or {})


def _url_err():
    return _ce(_E["url"], "server_url_invalid", field=_ENV_OVR[0])


def _miss_err(key, reason):
    return _CE(_E["miss"].format(key=key), details={"missing": key, "reason": reason})


def _wi(warns, code, msg, det=None):
    warns.append(_ri(code=code, message=msg, details=det or {}))


def _src(v, flg, ek, ev):
    if v is not None:
        return f"argument:{flg}"
    return f"environment:{ek}" if ev is not None else "unknown"


def _prof_view(sel, url, org, has_key, srcs):
    d = {"selected": sel, "url": VU.public_config_url(url), "organization_id": org}
    return {**d, "api_key_configured": has_key, "sources": srcs}


def _tls_err(path, exc):
    d = {"path": path, "exception_type": type(exc).__name__}
    return _ae(_E["tls"], det={**d, "reason": "tls_handshake_failed"})


def _is_auth_rej(err):
    sc = err.details.get("status_code")
    return err.code == "remote_access_denied" or sc in {401, 403}


def _desc_err(ep, err):
    sc = err.details.get("status_code")
    if _is_auth_rej(err):
        sfx = f" (HTTP {sc})" if sc is not None else ""
        return f"GPUStack Server rejected request to {ep}{sfx}."
    if err.code == "remote_unavailable" and sc is None:
        return f"Could not reach {ep} ({err.details.get('exception_type') or 'transport error'})."
    if sc is not None:
        return f"GPUStack Server returned HTTP {sc} for {ep}."
    return str(_ru(err.message))


def _norm_err(ep, err, *, auth_probe):
    sc, det = err.details.get("status_code"), _ru(dict(err.details))
    det.setdefault("path", ep)
    if _is_auth_rej(err):
        tgt = "management credentials" if auth_probe else f"{ep} request"
        sfx = f" (HTTP {sc})" if sc is not None else ""
        m = f"GPUStack Server rejected {tgt}{sfx}."
        return _ae(m, "remote_access_denied", det)
    return _ae(_desc_err(ep, err), err.code, det) if isinstance(err, _AE) else err


def _fail_report(err, *, prof, checks, warns, ct, cp) -> NoReturn:
    out = list(checks)
    for nm, flag in (("server_probes", cp), ("tenant_scope", ct)):
        if flag and all(c.get("name") != nm for c in out):
            out.append(_chk(nm, "skipped", _E["pskip"]))
    det = _ru(dict(err.details))
    cfg_bad = any(c["name"] == "config_file" and c["status"] == "failed" for c in out)
    pth = det.get("path")
    ok_p = isinstance(pth, str) and pth
    if det.get("reason") == "config_credentials_not_private" and ok_p:
        det.setdefault("suggested_commands", [f"chmod 600 {pth}", _SUG_CMDS[0]])
    elif cfg_bad:
        has_p = "default_profile" in err.message or det.get("profiles")
        cmds = ["gpustackctl configure", "gpustackctl config list"]
        det.setdefault("suggested_commands", cmds if has_p else [_SUG_CMDS[0]])
    else:
        det.setdefault("suggested_commands", list(_SUG_CMDS))
    err.details, err.warnings = det, list(warns)
    err.data = {"healthy": False, **_BASE, "profile": prof, "checks": out}
    raise err


def _verify_privacy(path):
    info: os.stat_result | None = None
    try:
        CFG.require_safe_config_parent(path.parent)
        info = path.lstat()
        bad = not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
        if bad or (info.st_mode & 0o077) or info.st_nlink != 1:
            raise ValueError("not private")
    except (OSError, ValueError, E.CLIError):
        det = {"reason": "config_credentials_not_private", "path": str(path)}
        if info is not None and info.st_mode & 0o077:
            det["mode"] = f"0{stat.S_IMODE(info.st_mode):03o}"
        raise _CE(_E["priv"].format(path=path), details=det) from None


def _verify_state_dir(src):
    if _es(src, "GPUSTACKCTL_STATE_DIR") is None:
        return
    root, rsn = CFG.default_state_dir(src), "state_directory_unavailable"
    try:
        info = root.lstat()
    except FileNotFoundError:
        anc = root.parent
        while not anc.exists() and anc != anc.parent:
            anc = anc.parent
        if not anc.is_dir() or not os.access(anc, os.W_OK | os.X_OK):
            raise _ce(_E["sdir"], rsn, path=str(root)) from None
        return
    except OSError as exc:
        raise _ce(_E["sdir"], rsn, path=str(root), os_error=str(exc)) from None
    bad = not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
    if bad or not os.access(root, os.R_OK | os.W_OK | os.X_OK):
        raise _ce(_E["sdir"], rsn, path=str(root))


def _verify_tls(src):
    cf, cd = _es(src, "SSL_CERT_FILE"), _es(src, "SSL_CERT_DIR")
    if cf is not None:
        try:
            fd = os.open(cf, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
            try:
                info = os.fstat(fd)
            finally:
                os.close(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("not regular")
        except (OSError, ValueError):
            raise _ce(_E["ca"], "tls_ca_invalid", field="SSL_CERT_FILE") from None
    if cd is not None and not Path(cd).is_dir():
        raise _ce(_E["ca"], "tls_ca_invalid", field="SSL_CERT_DIR")
    if cf is not None or cd is not None:
        try:
            ssl.create_default_context(cafile=cf, capath=cd)
        except (OSError, ValueError):
            raise _ce(_E["ca"], "tls_ca_invalid") from None
    elif src is os.environ:
        tls_context()


def _config_file_chk(doc, sel_p, raw_p, src, ovr, warns, fwarn):
    po = doc.profiles.get(sel_p) if sel_p is not None else None
    ps = zip(_ENV_OVR[:3], ("url", "api_key", "organization_id"), strict=True)
    shad = [k for k, a in ps if po is not None and _es(src, k) and getattr(po, a)]
    ep, dp = _es(src, "GPUSTACK_PROFILE"), doc.default_profile
    if doc.exists and dp and raw_p is None and ep and ep != dp:
        shad.append("GPUSTACK_PROFILE")
    st = "ok"
    if shad:
        st, sj = "warning", ", ".join(shad)
        m = f"Environment overrides ({sj}) take precedence over stored profile settings."
        _wi(warns, "environment_overrides_active", m, {"variables": shad})
    if fwarn is not None:
        st = "warning"
        wr = str(fwarn.details.get("reason") or "config_file_warning")
        wp = str(fwarn.details.get("path") or doc.path)
        wd = _ru(dict(fwarn.details))
        if wr == "config_credentials_not_private":
            wd.setdefault("suggested_commands", [f"chmod 600 {wp}"])
        warns.append({"code": wr, "message": fwarn.message, "details": wd})
        fdet = f"Config file warning at {wp}: {fwarn.message}"
    elif doc.exists:
        pt = f"profile '{sel_p}'" if sel_p is not None else "no profile selected"
        fdet = f"Verified {doc.path} (regular file, mode 0600, {pt})"
    else:
        fdet = f"No config file at {doc.path}"
    edet = _E["ed_y"].format(s=", ".join(ovr)) if ovr else _E["ed_n"]
    return _chk("config_file", st, fdet + edet)


def _tls_proxy_chk(url, src, warns):
    base = VU.derive_public_server_base(url)
    parsed = urlsplit(base)
    pvars = [n for n in _PROXY_VARS if _es(src, n) or _es(src, n.lower())]
    no_p, hn = bool(_es(src, "NO_PROXY") or _es(src, "no_proxy")), parsed.hostname
    try:
        is_lip = bool(hn) and ipaddress.ip_address(hn).is_loopback
    except ValueError:
        is_lip = False
    if parsed.scheme == "https":
        cav = [n for n in ("SSL_CERT_FILE", "SSL_CERT_DIR") if _es(src, n) is not None]
        sfx = f"({', '.join(cav)})" if cav else "(system trust store)"
        tdet, st = f"HTTPS TLS verification enabled {sfx}", "ok"
    elif bool(hn) and (hn.lower() == "localhost" or is_lip):
        tdet, st = "Cleartext HTTP on loopback host", "ok"
    else:
        tdet, st = "Cleartext HTTP without TLS on non-loopback host", "warning"
        _wi(warns, "cleartext_http_url", _E["http"])
    pj = ", ".join(pvars)
    if not use_proxy_env_for_url(base):
        m_ip = "literal IP host bypasses proxy env"
        pdet = f"proxy env ({pj}) bypassed for literal IP host" if pvars else m_ip
    elif pvars:
        pdet = f"proxy env active ({pj}{' with NO_PROXY' if no_p else ''})"
    else:
        pdet = f"direct connection ({'NO_PROXY' if no_p else 'no proxy env'} set)"
    return _chk("tls_and_proxy", st, f"{tdet}; {pdet}.")


def _fetch_keys(adp, req_org):
    col, seen, trunc = [], set(), False
    for page in range(1, _KEY_MAX_PG + 1):
        try:
            prm = {"page": page, "perPage": _KEY_PER_PG}
            pl = adp.get_json("/v2/api-keys", params=prm)
        except _DE:
            if page == 1:
                kw = {"resource_name": "api keys", "params": {"perPage": _KEY_PER_PG}}
                rs = adp.list_items_json("api_keys", **kw, paginate=False)
                return [i for i in rs if isinstance(i, dict)], False
            raise
        pitems = adp.extract_items(pl, "api keys")
        ditems = [i for i in pitems if isinstance(i, dict)]
        pids = {i["id"] for i in ditems if type(i.get("id")) in (int, str)}
        if page > 1 and (not ditems or (pids and pids <= seen)):
            break
        seen.update(pids)
        col.extend(ditems)
        if _pmw(ditems, requested_organization_id=req_org) is not None:
            break
        pag = pl.get("pagination") if isinstance(pl, dict) else None
        tp = _in(pag.get("totalPage"), coerce=True) if isinstance(pag, dict) else None
        if page >= tp if tp is not None else len(pitems) < _KEY_PER_PG:
            break
        if page == _KEY_MAX_PG and (tp is None or tp > _KEY_MAX_PG):
            trunc = True
    return col, trunc


def _collect_tenant(adp, *, req_org, warns):
    req_org = (str(req_org).strip() or None) if req_org is not None else None
    princ, orgs, me_err, orgs_err = None, None, None, None
    me_bad = orgs_bad = keys_bad = False
    try:
        if isinstance(mp := adp.get_json("/v2/users/me"), dict):
            ia = mp.get("is_admin")
            pi = _in(mp.get("id"), coerce=True)
            pn = _sn(mp.get("username"), coerce=True)
            ab = ia if isinstance(ia, bool) else None
            princ = {"id": pi, "username": pn, "is_admin": ab}
        else:
            me_bad = True
    except _ERRS_T as exc:
        me_err, me_bad = exc, True
    try:
        op = adp.request("GET", "/v2/users/me/organizations").json()
        if isinstance(op, list):
            orgs = []
            for e in op:
                if not isinstance(e, dict):
                    continue
                o = eo if isinstance(eo := e.get("organization"), dict) else e
                ip = o.get("is_personal")
                oid = _in(o.get("id"), coerce=True)
                onm = _sn(o.get("name"), coerce=True)
                rl = _sn(e.get("role"), coerce=True)
                ip_b = ip if isinstance(ip, bool) else None
                orgs.append({"id": oid, "name": onm, "is_personal": ip_b, "role": rl})
        else:
            orgs_bad = True
    except _ERRS_T as exc:
        orgs_err, orgs_bad = exc, True
    norg, st, reasons = VU.normalize_positive_org_id, "ok", []
    roi = norg(req_org)
    if req_org and orgs is not None and (princ or {}).get("is_admin") is False:
        vi = {oi for i in orgs if (oi := norg(i.get("id"))) is not None}
        v_ids = sorted(str(x) for x in vi)
        pi, pid = norg(princ.get("id")), princ.get("id")
        if roi is not None:
            in_m = roi in vi or (pi is not None and roi == pi)
        else:
            in_m = req_org in v_ids or (pid is not None and req_org == str(pid))
        if not in_m:
            st = "warning"
            reasons.append("not in visible memberships")
            kw = {"requested_organization_id": req_org}
            kw["visible_organization_ids"] = v_ids
            _wi(warns, "organization_scope_not_in_memberships", _E["mem"], kw)
    if req_org is not None:
        try:
            kitems, trunc = _fetch_keys(adp, req_org)
        except _ERRS_T:
            kitems, trunc, keys_bad = [], False, True
        if (mw := _pmw(kitems, requested_organization_id=req_org)) is not None:
            warns.append(mw)
            st = "warning"
            reasons.append("pinned API key ignores X-Organization-Id")
        elif trunc:
            st, lim = "warning", _KEY_MAX_PG * _KEY_PER_PG
            reasons.append(f"/v2/api-keys scan capped at {lim} keys")
            d = {"max_pages": _KEY_MAX_PG, "per_page": _KEY_PER_PG}
            d["scanned_keys"] = len(kitems)
            _wi(warns, "tenant_scope_probe_truncated", _E["trunc"].format(lim=lim), d)
    p1, p2, p3 = "/v2/users/me", "/v2/users/me/organizations", "/v2/api-keys"
    pairs = ((me_bad, p1), (orgs_bad, p2), (req_org is not None and keys_bad, p3))
    if failed_p := [p for f, p in pairs if f]:
        st = "warning"
        m = f"Tenant scope verification could not read {', '.join(failed_p)}."
        _wi(warns, "tenant_scope_probe_incomplete", m, {"failed_probes": failed_p})
    if princ is None and orgs is None:
        st = "warning"
        eps = f"{p1}, {p2}, or {p3}" if keys_bad else f"{p1} or {p2}"
        det_txt = _E["no_p"].format(eps=eps)
    else:
        if failed_p:
            reasons.append(f"incomplete tenant probe ({', '.join(failed_p)})")
        ul = (princ.get("username") or princ.get("id")) if princ else "unknown"
        oc = len(orgs) if orgs is not None else "unknown"
        det_txt = _E["t_ok"].format(ul=ul, oc=oc, ro_s=req_org or "none")
        det_txt += f"; warning: {', '.join(reasons)}." if reasons else "."
    res = {"status": st, "detail": det_txt, "principal": princ, "organizations": orgs}
    res |= {"requested_organization_id": req_org, "me_error": me_err}
    res["orgs_error"], res["failed_probes"] = orgs_err, failed_p
    return res


def _parse_probe_txt(resp):
    txt: str | None = None
    if callable(jf := getattr(resp, "json", None)):
        with suppress(Exception):
            dec = jf()
            if isinstance(dec, str):
                txt = dec.strip()
            elif isinstance(dec, dict):
                txt = _sn(dec.get("status"), coerce=True)
    if txt is None:
        rt, rc = getattr(resp, "text", None), getattr(resp, "content", None)
        if isinstance(rt, str):
            txt = rt.strip()
        elif isinstance(rc, (bytes, bytearray)):
            txt = bytes(rc).decode("utf-8", errors="replace").strip()
        else:
            txt = ""
    cln = str(_ru(" ".join(txt.split())))[:64]
    return (cln.lower() in {"", "ok", "healthy", "ready", "true"}), cln or "ok"


def _probe_servers(adp, warns):
    base = ""
    cb = getattr(getattr(adp, "_client", None), "base_url", None)
    if isinstance(cb, str) and cb.strip():
        base = VU.derive_public_server_base(cb)
    else:
        with suppress(_DE):
            tb = getattr(adp._get_httpx_client(), "base_url", None)
            if tb and urlsplit(str(tb)).scheme:
                base = VU.derive_public_server_base(str(tb))
    vals, failed, vv, gc = {}, [], None, None
    for ep in ("/healthz", "/readyz", "/version"):
        key = ep[1:]
        try:
            resp = adp.request("GET", f"{base}{ep}")
            if ep == "/version":
                try:
                    dec = resp.json()
                    if not isinstance(dec, dict):
                        raise ValueError("bad")
                    vv = _sn(dec.get("version"), coerce=True)
                    gc = _sn(dec.get("git_commit"), coerce=True)
                    vs_s = f"{vv}, commit {gc}" if vv and gc else (vv or gc)
                    ok, val = (True, vs_s) if vs_s else (False, "missing_version")
                except Exception:
                    ok, val = False, "invalid_response"
            else:
                ok, val = _parse_probe_txt(resp)
            vals[key] = val
        except _AE as exc:
            if (sc := exc.details.get("status_code")) == 404:
                vals[key] = "not_exposed"
                continue
            val = f"http_{sc}" if isinstance(sc, int) else "unavailable"
            vals[key], ok = val, False
        except (_DE, ssl.SSLError):
            vals[key], ok = "unavailable", False
        if not ok:
            failed.append(f"{ep} ({val})")
    hz, rz, vs = vals["healthz"], vals["readyz"], vals["version"]
    if failed:
        st, det = "degraded", _E["pdeg"].format(hz=hz, rz=rz, vs=vs)
        m = f"Server health probes reported degraded status ({', '.join(failed)})."
        d = {"healthz": hz, "readyz": rz, "version_status": vs, "failed_probes": failed}
        _wi(warns, "server_probes_degraded", m, d)
    elif all(v == "not_exposed" for v in vals.values()):
        st, det = "not_exposed", _E["nex"]
    else:
        st, det = "ok", _E["pok"].format(hz=hz, rz=rz, vs=vs)
    kw = {"healthz": hz, "readyz": rz, "version": vv, "git_commit": gc}
    return _chk("server_probes", st, det, **kw)


def _run_probe(stage, ep, fn, auth_probe):
    try:
        chk, next_ok = fn()
        return chk, None, next_ok
    except ssl.SSLError as exc:
        err = _tls_err(ep, exc)
        return _chk(stage, "failed", err.message), err, False
    except E.CLIError as exc:
        err = _norm_err(ep, exc, auth_probe=auth_probe)
        return _chk(stage, "failed", _desc_err(ep, err)), err, _is_auth_rej(err)


def run_config_check(
    args: Namespace,
    context: CLIContext,
    *,
    env: Mapping[str, str] | None = None,
    check_tenant: bool | None = None,
    check_probes: bool | None = None,
) -> dict[str, Any]:
    """Check local config, TLS/proxy settings, OpenAPI reachability, and /v2/clusters auth."""
    src, warns, ga = (os.environ if env is None else env), [], getattr
    ct = bool(ga(args, "check_tenant", False) if check_tenant is None else check_tenant)
    cp = bool(ga(args, "probes", False) if check_probes is None else check_probes)
    rp, ro = ga(args, "profile", None), ga(args, "organization_id", None)
    ovr = [n for n in _ENV_OVR if _es(src, n) is not None]
    ep, eu, ek, eo = (_es(src, k) for k in _ENV_OVR[:4])
    rp_s = rp.strip() if isinstance(rp, str) and rp.strip() else None
    oa = str(ro).strip() if ro is not None else None
    srcs_fb = {"profile": _src(rp, "--profile", "GPUSTACK_PROFILE", ep)}
    srcs_fb["url"] = _src(None, "", _ENV_OVR[0], eu)
    srcs_fb["api_key"] = _src(None, "", _ENV_OVR[1], ek)
    srcs_fb["organization_id"] = _src(ro, "--organization-id", _ENV_OVR[2], eo)
    e_org = oa if oa is not None else eo
    fb_p = _prof_view(rp_s or ep, eu, e_org, ek is not None, srcs_fb)

    def _fail_st(err, pre, stage, sk, msg=None) -> NoReturn:
        chks = [*pre, _chk(stage, "failed", err.message if msg is None else msg)]
        chks += [_chk(s, "skipped", sk) for s in _STAGES[_STAGES.index(stage) + 1 :]]
        _fail_report(err, prof=fb_p, checks=chks, warns=warns, ct=ct, cp=cp)

    pure, fwarn = CFG.is_pure_env_override(src, profile=rp_s), None
    try:
        _verify_state_dir(src)
        eff = CFG.load_settings(env=src, profile=None) if pure else None
        try:
            doc = CFG.load_config(env=src)
            if doc.exists:
                _verify_privacy(doc.path)
        except _CE as fexc:
            if not pure:
                raise
            fwarn, cpth = fexc, CFG.default_config_path(src)
            doc = CFG.ConfigDocument(cpth, os.path.lexists(cpth), None, {})
        if eff is None:
            eff = CFG.load_settings(env=src, profile=rp, document=doc)
        if ro is not None:
            srcs = {**eff.sources, "organization_id": "argument:--organization-id"}
            eff = replace(eff, gpustack_organization_id=oa or None, sources=srcs)
        bad_ro, oid_v = ro is not None and not oa, eff.gpustack_organization_id
        if bad_ro or (oid_v is not None and not CFG.ASCII_DIGITS_RE.fullmatch(oid_v)):
            raise _ce(_E["org"], "organization_id_invalid", field=_ENV_OVR[2])
    except ValueError:
        _fail_st(_url_err(), [], "config_file", _E["sk_res"], _E["url"])
    except _CE as exc:
        _fail_st(exc, [], "config_file", _E["sk_val"])
    hk = eff.gpustack_api_key is not None
    fb_p = _prof_view(eff.profile, eff.gpustack_url, oid_v, hk, dict(eff.sources))
    cc = _config_file_chk(doc, eff.profile, rp, src, ovr, warns, fwarn)
    if eff.gpustack_url is None:
        m_err = _miss_err("GPUSTACK_URL", "missing_url")
        _fail_st(m_err, [cc], "tls_and_proxy", _E["sk_url2"], _E["m_url"])
    try:
        VU.validate_server_url(eff.gpustack_url)
    except ValueError:
        _fail_st(_url_err(), [cc], "tls_and_proxy", _E["sk_url"], _E["url"])
    context.settings = eff
    try:
        _verify_tls(src)
    except _CE as exc:
        _fail_st(exc, [cc], "tls_and_proxy", _E["sk_tls"])
    tc = _tls_proxy_chk(eff.gpustack_url, src, warns)
    if eff.gpustack_api_key is None:
        err = _miss_err("GPUSTACK_API_KEY", "missing_api_key")
        so = _chk("server_openapi", "skipped", _E["sk_key"])
        chks = [cc, tc, so, _chk("management_auth", "failed", _E["m_key"])]
        _fail_report(err, prof=fb_p, checks=chks, warns=warns, ct=ct, cp=cp)
    try:
        adp = adapt_client(context.client_builder(eff))
    except _CE as exc:
        _fail_st(exc, [cc], "tls_and_proxy", _E["sk_cli"])

    def _p_oa():
        t0, djson = time.perf_counter(), adp.get_openapi_json(refresh=True)
        lms = round((time.perf_counter() - t0) * 1000.0, 1)
        info = djson.get("info") if isinstance(djson.get("info"), dict) else {}
        sver = _sn(info.get("version"))
        m = f"Fetched /openapi.json (server version: {sver or 'unknown'}, {lms} ms)."
        chk = _chk("server_openapi", "ok", m, server_version=sver, latency_ms=lms)
        return chk, True

    def _p_cl():
        vc = int(list_clusters(adp)["count"])
        m = f"Verified GET /v2/clusters ({vc} visible cluster(s))."
        return _chk("management_auth", "ok", m, visible_clusters=vc), True

    oc, o_err, probe_cl = _run_probe("server_openapi", "/openapi.json", _p_oa, False)
    if probe_cl:
        ac, a_err, _ = _run_probe("management_auth", "/v2/clusters", _p_cl, True)
    else:
        ac, a_err = _chk("management_auth", "skipped", _E["sk_oa"]), None
    checks = [cc, tc, oc, ac]
    if (pri := a_err or o_err) is not None:
        _fail_report(pri, prof=fb_p, checks=checks, warns=warns, ct=ct, cp=cp)
    if cp:
        checks.append(_probe_servers(adp, warns))
    if ct:
        req_o = oid_v or adp.requested_organization_id()
        col = _collect_tenant(adp, req_org=req_o, warns=warns)
        tc_c = _chk("tenant_scope", col["status"], col["detail"])
        pk = ("principal", "organizations", "requested_organization_id")
        checks.append(tc_c | {k: col[k] for k in pk})
    data = {"healthy": True, **_BASE, "profile": fb_p, "checks": checks}
    return render_success(summary=_E["ok"], data=data, warnings=warns)


def run_config_whoami(args: Namespace, context: CLIContext) -> dict[str, Any]:
    """Read caller identity, visible organizations, and effective scope without mutating Server."""
    s = context.settings
    adp = adapt_client(context.client_builder(s))
    ro = getattr(args, "organization_id", None)
    ro_s = str(ro).strip() if ro is not None else ""
    req_org = ro_s or s.gpustack_organization_id or adp.requested_organization_id()
    warns: list[dict[str, Any]] = []
    sc = _collect_tenant(adp, req_org=req_org, warns=warns)
    princ, orgs = sc["principal"], sc["organizations"]
    if princ is None and orgs is None:
        pe = sc["me_error"] or sc["orgs_error"]
        pp = "/v2/users/me" if sc["me_error"] is pe else "/v2/users/me/organizations"
        if isinstance(pe, ssl.SSLError):
            raise _tls_err(pp, pe)
        if isinstance(pe, E.CLIError):
            norm = _norm_err(pp, pe, auth_probe=True)
            if isinstance(norm, _AE):
                raise norm
            raise _ae(_desc_err(pp, norm), det=norm.details)
        raise _ae(_E["who"], det={"failed_probes": sc["failed_probes"]})
    oc = len(orgs) if orgs is not None else None
    p_ok = princ is not None
    ul = (princ.get("username") or princ.get("id")) if p_ok else "unknown"
    ct = f"{oc} visible organization(s)" if oc is not None else _E["vo_u"]
    surl = VU.public_config_url(s.gpustack_url)
    data = {**_BASE, "server_url": surl, "profile": s.profile, "principal": princ}
    data |= {"requested_organization_id": sc["requested_organization_id"]}
    data |= {"organizations": orgs, "organization_count": oc}
    m_ok = f"Observed GPUStack identity {ul} ({ct})."
    return render_success(summary=m_ok, data=data, warnings=warns or None)
