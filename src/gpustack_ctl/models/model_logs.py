"""Read-only model log selection, bounded fetch, follow streaming, grep, download."""

from __future__ import annotations

import re
import shlex
from contextlib import suppress
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import sleep

from ..clients.gpustack_adapter import GPUStackAdapter, adapt_client
from ..core import control_input as _ci
from ..core import errors as _er
from ..core import file_input as _fi
from ..core import value_utils as _vu
from ..core.log_scrubbing import log_fragments, scrub_log_fragments
from ..core.redaction import scrub_log_text
from ..runtime.runtime_evidence import analyze_runtime_evidence
from . import model_observation as _mo
from .configuration_identity import _errs, _t, _z, scrub_public

DEFAULT_LOG_DOWNLOAD_MAX_BYTES = 104_857_600
DEFAULT_LOG_RESPONSE_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_LOG_RANGE_LIMIT, MAX_LOG_RANGE_LIMIT = 1000, 10_000
MAX_GREP_PATTERN_LENGTH, MAX_GREP_CONTEXT = 500, 50
_U, _A = _er.UserActionRequiredError, _er.APIError
_gf, _in, _sn = _vu.get_field, _vu.int_or_none, _vu.string_or_none
_G = "error unreachable downloading starting initializing analyzing scheduled pending running;;tail offset limit previous worker_id source container_name;;offset line_count total_lines total_bytes has_more;;pattern context total_line_count matched_line_count selected_line_count text;;saved_to bytes_written content_type archive_format;;attempt max_attempts delay_seconds reason message;;state updated_at restart_count has_state_message"
_STATES, _LK, _WK, _FK, _DK, _RK, _BK = (_t(x) for x in _G.split(";;"))
LOG_ABNORMAL_STATE_PRIORITY = {s: i for i, s in enumerate(_STATES)}
_RETRY_CODES = frozenset({408, 429, 500, 502, 503, 504})
_RD_S = "explicit_instance_id=Used the explicitly requested model instance.;;single_instance=Only one model instance is available.;;failed_instance=Selected the highest-priority failed instance.;;abnormal_instance=Selected the highest-priority abnormal non-running instance."
_REASON_DETAILS = dict(p.split("=", 1) for p in _RD_S.split(";;"))
_E_S = "dl_cfl=--download-to cannot be combined with --follow, --grep, --grep-context, --previous, --container, --tail, --offset, or --limit.;;inst_nf=The requested model instance was not found under the selected model.;;inst_run=Multiple running model instances are available; choose one with --instance-id.;;inst_cand=Multiple model instances are equally suitable for log inspection; choose one with --instance-id.;;opt_404=Current GPUStack service does not expose model instance log-options; continuing with direct log fetch.;;opt_fail=Failed to fetch model instance log options; continuing with direct log fetch.;;src_wid=Specify --worker-id with --source when model instance log-options are unavailable.;;src_nf=The requested log source was not found in model instance log-options.;;cnt_bad=The requested container name is not valid for the selected model instance worker.;;prev_fol=--previous cannot be combined with --follow; GPUStack Server does not support live-following previous container logs.;;cont_unk=The log API has no resume cursor; reconnected logs may contain gaps or duplicates.;;dl_empty=--download-to cannot be empty.;;no_inst=The selected model does not have any model instances yet.;;opt_no=GPUStack client does not expose http_client; log option metadata is omitted.;;wid_bad=The requested worker_id is not valid for the selected model instance.;;src_bad=The requested log source is not valid for the selected worker.;;src_amb=Multiple workers expose this log source; specify --worker-id.;;src_unavail=The requested log source is currently unavailable.;;too_big=Model instance log response exceeds the size limit.;;fol_no=GPUStack does not support continuous logs at this endpoint.;;fol_long=GPUStack requested a longer retry delay; retry the log command later.;;inst_gone=The followed instance no longer exists; select a new log source.;;inst_chg=The followed instance is no longer associated with the selected model.;;rng_cfl=--offset and --limit cannot be combined with --tail or --follow.;;lim_off=--limit requires --offset.;;bad_off=Log offset must be a non-negative integer.;;src_cfl=--source cannot be combined with --container.;;src_prev_cfl=--source cannot be combined with --previous unless log options list that source under previous=true.;;src_emp=--source cannot be empty.;;dl_wsrc=Specify --source when --worker-id is used with --download-to.;;dl_wr=Failed to write the downloaded log file.;;dl_sv=Failed to save the downloaded log file.;;gp_neg=Grep context must be zero or greater.;;gp_max=Grep context is too large.;;gp_pat=Grep context requires a grep pattern.;;gp_emp=Grep pattern must not be empty.;;gp_len=Grep pattern is too long.;;comp=Compressed responses are unsupported for bounded streaming.;;gp_re=Grep pattern is not a valid regular expression.;;fol_rst=The fixed instance restarted; log continuity is not guaranteed.;;fol_st=Following model {mid}, instance {iid}; waiting for logs. Ctrl+C stops following.;;tr_tail=The sample returned {n} lines, at or above --tail {t}; earlier lines may be omitted. Use a larger --tail or -1 for the whole log.;;tr_more=Returned {c} of {t} total lines from offset {o}; pass --offset {n} to read subsequent lines.;;tr_unk=The range returned {c} lines, at or above --limit {l}, and log window headers were unavailable; later lines may remain. Pass --offset {n} to continue."
_E = dict(p.split("=", 1) for p in _E_S.split(";;"))
_RSN_S = "dl_cfl=conflicting_log_download_options;;dl_empty=invalid_log_download_path;;dl_wsrc=source_required_for_worker_download;;rng_cfl=conflicting_log_range_options;;lim_off=limit_requires_offset;;bad_off=invalid_log_offset;;src_cfl=conflicting_log_source_options;;src_prev_cfl=conflicting_log_source_options;;src_emp=invalid_log_source;;src_bad=invalid_log_source;;src_wid=worker_id_required_for_source;;src_nf=invalid_log_source;;src_amb=log_source_worker_ambiguous;;src_unavail=log_source_unavailable;;prev_fol=previous_follow_incompatible;;fol_no=log_follow_unsupported;;inst_gone=log_instance_disappeared;;inst_chg=log_instance_identity_changed;;inst_run=running_instances_are_equally_healthy"
_RSN = dict(p.split("=", 1) for p in _RSN_S.split(";;"))
_UNAV, _DLF = "download_destination_unavailable", "log_download_write_failed"
_TB, _ENC = "log_response_too_large", "log_download_encoding_unsupported"
_DL_S = f"mode=wb;;label=Log download;;exists_reason=download_destination_exists;;unavailable_reason={_UNAV};;unsafe_reason={_UNAV};;invalid_path_reason=invalid_log_download_path"
_DL_B = {"create_parents": True, "reject_stdio": True, "unlink_dest_on_abort": True}
_DL_RKW = dict(p.split("=") for p in _DL_S.split(";;")) | _DL_B
_err, _vr = _errs(_E, _RSN)


def _iss(c, m, **d):
    return _vu.render_issue(code=c, message=_E.get(m, m), details=d or None)


def _val_src(src, cnt):
    norm = _sn(src)
    _vr(src is not None and norm is None, "src_emp")
    _vr(norm is not None and cnt is not None, "src_cfl", source=norm)
    return norm


_obs_m, _ni, _sm = _mo.observe_model, _mo.normalize_instance, _mo._s


def _obs(client, sel):
    return _obs_m(client, selector=sel, include_route_targets=False)


def validate_log_range_options(*, offset, limit, tail=None, follow=False):
    """Validate and normalize --offset/--limit against --tail and --follow."""
    rng, tf = offset is not None or limit is not None, follow or tail is not None
    _vr(rng and tf, "rng_cfl", offset=offset, limit=limit, tail=tail, follow=follow)
    if offset is None:
        _vr(limit is not None, "lim_off", limit=limit)
        et = 200 if tail is None else tail
        _ci.validate_log_tail(et)
        return None, None, et
    _vr(type(offset) is not int or offset < 0, "bad_off", offset=offset)
    el = DEFAULT_LOG_RANGE_LIMIT if limit is None else limit
    bad_l = type(el) is not int or not 1 <= el <= MAX_LOG_RANGE_LIMIT
    m = f"Log limit must be an integer between 1 and {MAX_LOG_RANGE_LIMIT}."
    _vr(bad_l, m, "invalid_log_limit", limit=el)
    return offset, el, -1


def validate_log_download_options(*, download_to=None, source=None, **kw):
    """Validate --download-to preflight rules before opening or requesting files."""
    g = kw.get
    wid, cnt, prev = g("worker_id"), g("container_name"), g("previous", False)
    fol, grep, gctx = g("follow", False), g("grep"), g("grep_context", 0)
    off, lim, tail = g("offset"), g("limit"), g("tail")
    if download_to is None:
        ns = _val_src(source, cnt)
        validate_log_range_options(offset=off, limit=lim, tail=tail, follow=fol)
        return None, ns
    nsrc = _sn(source)
    _vr(source is not None and nsrc is None, "src_emp")
    _vr((npath := _sn(download_to)) is None, "dl_empty")
    cfl = fol or grep is not None or bool(gctx) or prev
    _vr(cfl or any(x is not None for x in (cnt, off, lim, tail)), "dl_cfl")
    _vr(wid is not None and nsrc is None, "dl_wsrc")
    return npath, nsrc


def _lenv(obs, sel_i, rsn, req_iid, lreq, lopts):
    nis = [_ni(i) for i in obs.instances]
    rt, rto = _mo.group_route_targets(obs.route_targets), obs.route_targets_observed
    ls = _mo.derive_lifecycle_state(obs.model, nis)
    okw = {"lifecycle_state": ls, "route_targets_observed": rto}
    c = _mo.build_observation_contract(obs.model, nis, rt, **okw)
    rd = _REASON_DETAILS.get(rsn, "Selected the best matching model instance.")
    sel = {"reason": rsn, "reason_detail": rd, "requested_instance_id": req_iid}
    sel["basis"] = selection_basis(sel_i)
    jl = None if lopts is None else _vu.jsonable(lopts)
    ro = None if jl is None else scrub_public(jl, preserve_locations=True)
    out = {"model": _mo.normalize_model_identity(obs.model), "selection": sel}
    out |= {"selected_instance": _ni(sel_i), "log_request": lreq, "log_options": ro}
    return out | c


def _rt(c, obs, iid, wid, cnt, ns, prev=False):
    if not obs.instances:
        nm = _mo._p(obs.model, "name")
        raise _err("no_inst", model_id=obs.model_id, model_name=nm)
    kw = {"instance_id": iid, "worker_id": wid, "container_name": cnt, "previous": prev}
    sel_i, rsn, lopts, log_w = select_log_source(c, obs, **kw)
    ewid = resolve_log_worker_and_source(lopts, worker_id=wid, source=ns, previous=prev)
    return sel_i, rsn, lopts, log_w, ewid


def get_model_logs(client, *, selector, **kw):
    """Fetch logs for the best matching model instance in one observation."""
    g = kw.get
    validate_log_range_options(offset=g("offset"), limit=g("limit"), tail=g("tail"))
    ns = _val_src(g("source"), g("container_name"))
    obs, warns = _obs(client, selector)
    return collect_model_log_evidence(
        client, obs, **(kw | {"source": ns, "warnings": warns})
    )


def collect_model_log_evidence(client, observation, **kw):
    """Collect bounded log evidence from an existing observation snapshot."""
    g, obs = kw.get, observation
    off, lim, tail = g("offset"), g("limit"), g("tail")
    eoff, elim, etail = validate_log_range_options(offset=off, limit=lim, tail=tail)
    cnt, prev = g("container_name"), g("previous", False)
    iid, wid = g("instance_id"), g("worker_id")
    ns = _val_src(g("source"), cnt)
    sel_i, rsn, lopts, log_w, ewid = _rt(client, obs, iid, wid, cnt, ns, prev)
    sel_id = _mo.required_int(sel_i, "id", "model instance")
    collected = [*(g("warnings") or []), *log_w]
    lreq = _z(_LK, None if eoff is not None else etail, eoff, elim, prev, ewid, ns, cnt)
    text, win = _fetch_logs_result(
        client,
        sel_id,
        lreq,
        lopts=lopts,
        model_id=obs.model_id,
        selected_instance=sel_i,
    )
    env = _lenv(obs, sel_i, rsn, iid, lreq, lopts)
    cnt_l, si = len(text.splitlines()) if text else 0, env["selected_instance"]
    an = analyze_runtime_evidence(log_text=text, selected_instance=si)
    res = env | {"log_window": win, "analysis": an}
    res["logs"] = {"text": text, "line_count": cnt_l}
    m, hm = None, (win or {}).get("has_more")
    if eoff is None and etail != -1 and cnt_l >= etail:
        m = _E["tr_tail"].format(n=cnt_l, t=etail)
    elif eoff is not None and hm is True:
        wo, wc = win["offset"], win["line_count"]
        m = _E["tr_more"].format(c=wc, t=win["total_lines"], o=wo, n=wo + wc)
    elif elim is not None and cnt_l >= elim and hm is not False:
        m = _E["tr_unk"].format(c=cnt_l, l=elim, n=eoff + cnt_l)
    if m:
        collected.append({"code": "log_sample_may_be_truncated", "message": m})
    if str(si.get("state") or "").lower() != "running" and (
        causes := an.get("probable_causes", [])
    ):
        res["reason"] = causes[0]["code"]
        res["evidence"].extend(causes[0].get("evidence", []))
    return res, collected


def download_model_logs(client, *, selector, download_to, **kw):
    """Download current logs or an instance log archive to a private local file."""
    g = kw.get
    wid, iid = g("worker_id"), g("instance_id")
    npath, nsrc = validate_log_download_options(download_to=download_to, **kw)
    _vr(npath is None, "dl_empty")
    mb = g("max_bytes", DEFAULT_LOG_DOWNLOAD_MAX_BYTES)
    with _fi.reserve_private_file(npath, **_DL_RKW) as rsv:
        dest, tmp = rsv.dest, rsv.stream
        obs, warns = _obs(client, selector)
        sel_i, rsn, lopts, log_w, ewid = _rt(client, obs, iid, wid, None, nsrc)
        collected = [*warns, *log_w]
        sel_id = _mo.required_int(sel_i, "id", "model instance")
        dlp = {"source": nsrc} if nsrc else None
        if dlp and ewid is not None:
            dlp["worker_id"] = ewid
        det = {"reason": _DLF, "path": str(dest)}

        def write_chunk(chunk):
            try:
                tmp.write(chunk)
            except OSError as exc:
                raise _A(_E["dl_wr"], code=_DLF, details=det) from exc

        ad = adapt_client(client)
        dkw = {"write_chunk": write_chunk, "params": dlp, "max_bytes": mb}
        info = ad.download_instance_logs(sel_id, **dkw)
        try:
            rsv.commit()
        except OSError as exc:
            raise _A(_E["dl_sv"], code=_DLF, details=det) from exc
    lreq = _z(_LK, None, None, None, False, ewid, nsrc, None)
    env = _lenv(obs, sel_i, rsn, iid, lreq, lopts)
    dl = _z(_DK, str(dest.absolute()), *(info[k] for k in _DK[1:]))
    return {**env, "download": dl, "analysis": None, "logs": None}, collected


def select_log_source(
    client, observation, *, instance_id, worker_id, container_name, previous=False
):
    _vr(not observation.instances, "no_inst", model_id=observation.model_id)
    rsn, sel_i, insts = None, None, observation.instances

    def _rank(it):
        upd = _mo.parse_timestamp(_gf(it, "updated_at"))
        rst = _in(_gf(it, "restart_count"), coerce=True) or 0
        hmsg = int(bool(_sm(it, "state_message")))
        pr = LOG_ABNORMAL_STATE_PRIORITY.get(_mo.state(it), 99)
        return pr, (-upd.timestamp() if upd is not None else 0.0), -rst, -hmsg

    def _cand(it):
        m = _mo.normalize_instance_identity(it)
        return m | {"selection_basis": selection_basis(it)}

    if instance_id is not None:
        iid = instance_id
        sel_i = next((x for x in insts if _in(_gf(x, "id"), coerce=True) == iid), None)
        _vr(sel_i is None, "inst_nf", instance_id=iid)
        rsn = "explicit_instance_id"
    elif len(insts) == 1:
        sel_i, rsn = insts[0], "single_instance"
    else:
        lfs = _mo.LOG_FAILURE_STATES
        c0 = ([x for x in insts if _mo.state(x) in lfs], "failed_instance")
        c1 = ([x for x in insts if _mo.state(x) != "running"], "abnormal_instance")
        for cands, cr in (c0, c1):
            if not cands:
                continue
            rk = sorted(cands, key=_rank)
            if len(rk) == 1 or _rank(rk[0]) != _rank(rk[1]):
                sel_i, rsn = rk[0], cr
                break
            cs = [_cand(x) for x in rk]
            cmds = [
                f"gpustackctl models logs --id {observation.model_id} --instance-id {c['id']}"
                for c in cs[:5]
                if c.get("id") is not None
            ]
            raise _err(
                "inst_cand",
                cls=_U,
                model_id=observation.model_id,
                instances=cs,
                selection_reason=cr,
                suggested_commands=cmds,
            )
        if sel_i is None:
            cands = [_cand(x) for x in sorted(insts, key=_rank)]
            sr = "running_instances_are_equally_healthy"
            cmds = [
                f"gpustackctl models logs --id {observation.model_id} --instance-id {c['id']}"
                for c in cands[:5]
                if c.get("id") is not None
            ]
            raise _err(
                "inst_run",
                sr,
                cls=_U,
                model_id=observation.model_id,
                instances=cands,
                selection_reason=sr,
                suggested_commands=cmds,
            )
    iid = _mo.required_int(sel_i, "id", "model instance")
    try:
        lopts = adapt_client(client).get_json(f"/model-instances/{iid}/log-options")
        log_w = []
    except _er.DependencyError:
        lopts, log_w = None, [_iss("log_options_unavailable", "opt_no")]
    except _er.APIError as exc:
        d = exc.details if isinstance(exc.details, dict) else {}
        if d.get("status_code") == 404:
            ec = "log_options_endpoint_unavailable"
            iss = _iss(ec, "opt_404", path=d.get("path"), status_code=404)
        else:
            rs = scrub_log_text(str(exc), preserve_url_locations=True)
            iss = _iss("log_options_lookup_failed", "opt_fail", reason=rs)
        lopts, log_w = None, [iss]
    if worker_id is not None:
        _vws(lopts, worker_id)
    if container_name is not None and (ws := _ws(lopts)):
        twid = worker_id or lopts.get("main_worker_id")
        if (w := next((x for x in ws if x.get("worker_id") == twid), None)) is not None:
            rs = [r for r in _mo.as_list(w.get("restarts")) if isinstance(r, dict)]
            fb = rs[0] if rs else None
            m = next((r for r in rs if bool(r.get("previous")) == previous), fb)
            if m is not None:
                cs = _mo.as_list(m.get("containers"))
                kw = {"container_name": container_name, "worker_id": twid}
                _vr(container_name not in cs, "cnt_bad", **kw, available_containers=cs)
    return sel_i, rsn, lopts, log_w


def selection_basis(item):
    rst = _in(_gf(item, "restart_count"), coerce=True) or 0
    upd = _mo.stringify(_gf(item, "updated_at"))
    return _z(_BK, _mo.state(item), upd, rst, bool(_sm(item, "state_message")))


def _ws(lo):
    return [w for w in _mo.as_list((lo or {}).get("workers")) if isinstance(w, dict)]


def _vws(lo, wid):
    if not lo:
        return
    wids = {w["worker_id"] for w in _ws(lo) if w.get("worker_id") is not None}
    _vr(wid not in wids, "wid_bad", worker_id=wid, available_worker_ids=sorted(wids))


def _wsrcs_prev(w):
    rs = [r for r in _mo.as_list(w.get("restarts")) if isinstance(r, dict)]
    out = []
    for r in rs:
        rp = r.get("previous") if isinstance(r.get("previous"), bool) else None
        for s in _mo.as_list(r.get("sources")):
            if isinstance(s, dict):
                sp = s.get("previous") if isinstance(s.get("previous"), bool) else rp
                out.append((s, sp))
    return out


def _scrub_sources(sources):
    return scrub_public(list(dict.fromkeys(sources)), preserve_locations=True)


def _match_prev_checks(checks, *, source, worker_id, avail_sources):
    prev_checks = [(s, sp) for s, sp in checks if sp is True]
    if prev_checks:
        return [s for s, _ in prev_checks]
    has_cur_only = any(sp is False for _, sp in checks)
    key = "src_prev_cfl" if has_cur_only else "src_nf"
    raise _err(
        key,
        source=source,
        worker_id=worker_id,
        available_sources=_scrub_sources(avail_sources),
    )


def resolve_log_worker_and_source(log_options, *, worker_id, source, previous=False):
    """Resolve and validate the target worker_id for an optional log source."""
    norm = _sn(source)
    _vr(source is not None and norm is None, "src_emp")
    if norm is None:
        return worker_id
    ws = _ws(log_options)
    if worker_id is not None:
        _vws(log_options, worker_id)
        if not log_options:
            _vr(previous, "src_prev_cfl", source=norm, worker_id=worker_id)
            return worker_id
        entry = next((w for w in ws if w.get("worker_id") == worker_id), None)
        msrcs = _wsrcs_prev(entry) if entry is not None else []
        if not msrcs:
            _vr(
                previous,
                "src_nf",
                source=norm,
                worker_id=worker_id,
                available_sources=[],
            )
            return worker_id
        checks = [(s, sp) for s, sp in msrcs if s.get("id") == norm]
        av = _scrub_sources(
            s.get("id")
            for s, sp in msrcs
            if isinstance(s.get("id"), str) and (not previous or sp is True)
        )
        kw = {"source": norm, "worker_id": worker_id, "available_sources": av}
        _vr(not checks, "src_bad", **kw)
        if previous:
            sel = _match_prev_checks(
                checks, source=norm, worker_id=worker_id, avail_sources=av
            )
        else:
            sel = [s for s, _ in checks]
        mwid = worker_id
    elif log_options is None:
        raise _err("src_wid", source=norm)
    else:
        matched, avail_s = {}, []
        for w in ws:
            cwid = _in(w.get("worker_id"), coerce=True)
            for src, sp in _wsrcs_prev(w):
                if isinstance(sid := src.get("id"), str) and (
                    not previous or sp is True
                ):
                    avail_s.append(sid)
                if sid == norm and cwid is not None:
                    matched.setdefault(cwid, []).append((src, sp))
        _vr(
            not matched,
            "src_nf",
            source=norm,
            available_sources=_scrub_sources(avail_s),
        )
        if previous:
            pm = {
                w: [(s, sp) for s, sp in ps if sp is True] for w, ps in matched.items()
            }
            pm = {w: ps for w, ps in pm.items() if ps}
            if not pm:
                has_cur_only = any(
                    sp is False for ps in matched.values() for _, sp in ps
                )
                key = "src_prev_cfl" if has_cur_only else "src_nf"
                raise _err(
                    key,
                    source=norm,
                    available_sources=_scrub_sources(avail_s),
                )
            matched_sel = {w: [s for s, _ in ps] for w, ps in pm.items()}
        else:
            matched_sel = {w: [s for s, _ in ps] for w, ps in matched.items()}
        kw = {"source": norm, "matching_worker_ids": sorted(matched_sel)}
        _vr(len(matched_sel) > 1, "src_amb", **kw)
        mwid, sel = next(iter(matched_sel.items()))
    bad_u = all(s.get("available") is False for s in sel)
    _vr(bad_u, "src_unavail", source=norm, worker_id=mwid)
    return mwid


def _hdr_int(headers, name):
    if (raw := _vu.header_value(headers, name)) is None:
        return None
    t = raw.strip()
    return int(t) if t and t.isascii() and t.isdigit() else None


def _win_hdrs(headers):
    ks = _t("Offset Line-Count Total-Lines Total-Bytes")
    vs = [_hdr_int(headers, f"X-Log-{h}") for h in ks]
    if all(v is None for v in vs):
        return None
    return _z(_WK, *vs, (vs[0] + vs[1]) < vs[2] if None not in vs[:3] else None)


def _fetch_params(req):
    off, lim, tail = req["offset"], req["limit"], req["tail"]
    rl = DEFAULT_LOG_RANGE_LIMIT if lim is None else lim
    dtail = 200 if tail is None else tail
    p = {"offset": off, "limit": rl} if off is not None else {"tail": dtail}
    for k in ("worker_id", "source"):
        if req[k] is not None:
            p[k] = req[k]
    if req["source"] is not None:
        if req.get("previous"):
            p["previous"] = "true"
        return p
    p["previous"] = str(req["previous"]).lower()
    if req["container_name"] is not None:
        p["container_name"] = req["container_name"]
    return p


def _attach_not_found_log_hints(
    exc: _er.APIError,
    *,
    instance_id: int,
    lopts: dict | None,
    model_id: int | None,
    selected_instance: dict | None,
    req: dict,
) -> None:
    if not isinstance(exc.details, dict):
        exc.details = {}
    avail: list[str] = []
    src_cmds: list[str] = []
    base = (
        f"gpustackctl models logs --id {model_id} --instance-id {instance_id}"
        if model_id is not None
        else None
    )
    if lopts is not None:
        rw_id = req.get("worker_id")
        src_prev_map: dict[str, set[bool | None]] = {}
        for w in _ws(lopts):
            if rw_id is not None and _in(w.get("worker_id"), coerce=True) != rw_id:
                continue
            for src, sp in _wsrcs_prev(w):
                sid = src.get("id")
                if not isinstance(sid, str) or not sid or src.get("available") is False:
                    continue
                if sid not in avail:
                    avail.append(sid)
                src_prev_map.setdefault(sid, set()).add(sp)
        exc.details["available_sources"] = _scrub_sources(avail)
        if base is not None:
            for sid, sps in src_prev_map.items():
                if sid == req.get("source"):
                    continue
                if True in sps and False not in sps and None not in sps:
                    src_cmds.append(f"{base} --source {shlex.quote(sid)} --previous")
                else:
                    src_cmds.append(f"{base} --source {shlex.quote(sid)}")
    rc = _in(_gf(selected_instance, "restart_count"), coerce=True) or 0
    cmds: list[str] = []
    if base is not None and rc > 0 and not req.get("previous"):
        cmds.append(f"{base} --previous")
    cmds.extend(src_cmds[:4])
    if cmds:
        existing = list(exc.details.get("suggested_commands") or [])
        for cmd in cmds:
            if cmd not in existing:
                existing.append(cmd)
        exc.details["suggested_commands"] = existing


def _fetch_logs_result(
    c,
    iid,
    req,
    max_b=DEFAULT_LOG_RESPONSE_MAX_BYTES,
    *,
    lopts=None,
    model_id=None,
    selected_instance=None,
):
    p, path, ad = _fetch_params(req), f"/model-instances/{iid}/logs", adapt_client(c)
    is_ga = isinstance(ad, GPUStackAdapter)
    same_r = is_ga and type(ad).request is GPUStackAdapter.request
    unp = not is_ga or (same_r and "request" not in ad.__dict__)
    try:
        if callable(getattr(ad, "stream_bounded_bytes", None)) and unp:
            kw = {"params": p, "max_bytes": max_b, "too_large_code": _TB}
            kw["too_large_message"] = _E["too_big"]
            raw_b, hdrs = ad.stream_bounded_bytes(path, **kw)
            return (
                scrub_log_text(raw_b.decode("utf-8", errors="replace")),
                _win_hdrs(hdrs),
            )
        resp = ad.request("GET", path, params=p)
    except _er.APIError as exc:
        sc = (
            (exc.details or {}).get("status_code")
            if isinstance(exc.details, dict)
            else None
        )
        if exc.code == "remote_not_found" or sc == 404:
            _attach_not_found_log_hints(
                exc,
                instance_id=iid,
                lopts=lopts,
                model_id=model_id,
                selected_instance=selected_instance,
                req=req,
            )
        raise
    hdrs = getattr(resp, "headers", None)
    enc = (_vu.header_value(hdrs, "Content-Encoding") or "identity").strip().lower()
    if enc not in {"", "identity"}:
        det = {"path": path, "content_encoding": enc, "reason": _ENC}
        raise _A(_E["comp"], code=_ENC, details=det)
    bd = {"path": path, "max_bytes": max_b, "reason": _TB}
    if (decl := _hdr_int(hdrs, "Content-Length")) is not None and decl > max_b:
        raise _A(_E["too_big"], code=_TB, details=bd | {"content_length": decl})
    content = getattr(resp, "content", None)
    if isinstance(content, (bytes, bytearray)):
        raw_b, text = bytes(content), None
    else:
        raw = getattr(resp, "text", None)
        text = raw if isinstance(raw, str) else str(raw or "")
        raw_b = text.encode("utf-8", errors="replace")
    if len(raw_b) > max_b:
        raise _A(_E["too_big"], code=_TB, details=bd | {"bytes_read": len(raw_b)})
    out = raw_b.decode("utf-8", errors="replace") if text is None else text
    return scrub_log_text(out), _win_hdrs(hdrs)


def fetch_logs(client, *, instance_id, worker_id=None, container_name=None, **kw):
    g = kw.get
    p, t = g("previous", False), g("tail", 200)
    vs = (t, g("offset"), g("limit"), p, worker_id, g("source"), container_name)
    return _fetch_logs_result(client, instance_id, _z(_LK, *vs))[0]


def follow_model_logs(client, *, selector, events, **kw):
    g = kw.get
    prev, tail = g("previous", False), kw["tail"]
    cnt, wid, iid = g("container_name"), g("worker_id"), g("instance_id")
    _vr(prev, "prev_fol", "previous_follow_incompatible")
    _ci.validate_log_tail(tail)
    ns = _val_src(g("source"), cnt)
    obs, warns = _obs(client, selector)
    inst, rsn, _, log_w, ewid = _rt(client, obs, iid, wid, cnt, ns)
    iid, mid = _mo.required_int(inst, "id", "model instance"), obs.model_id
    okw = {"lifecycle_state": "unknown", "route_targets_observed": False}
    c = _mo.build_observation_contract(obs.model, [_ni(inst)], [], **okw)
    events.identity.update(c["identity"], instance_id=iid)
    extra = (("worker_id", ewid), ("container_name", cnt), ("source", ns))
    events.identity.update({k: v for k, v in extra if v is not None})
    sp = {"message": _E["fol_st"].format(mid=mid, iid=iid), "tail": tail}
    events.emit("start", sp | {"selection_reason": rsn})
    for w in [*warns, *log_w]:
        events.emit("warning", w)
    params = _fetch_params(_z(_LK, tail, None, None, False, ewid, ns, cnt))
    ad, attempts = adapt_client(client), 0
    while True:
        try:
            if attempts:
                cur = _verify_instance(ad, iid, mid)
                pr, rs = _gf(inst, "restart_count"), _gf(cur, "restart_count")
                if pr is not None and rs is not None and pr != rs:
                    ev = {"code": "log_instance_restarted", "message": _E["fol_rst"]}
                    events.emit("warning", ev | {"details": {"restart_count": rs}})
                inst = cur
            with ad.stream_logs(iid, params=params) as response:
                response.encoding = "utf-8"
                frags = log_fragments(response)
                for text in scrub_log_fragments(frags, scrub_line=scrub_log_text):
                    events.emit("log", {"text": text})
            _verify_instance(ad, iid, mid)
            events.emit("end", {"reason": "stream_ended", "exit_code": 0})
            return
        except _er.APIError as exc:
            sc = exc.details.get("status_code")
            if sc == 404:
                _verify_instance(ad, iid, mid)
            if sc in {405, 501}:
                cmd = f"gpustackctl models logs --id {mid} --instance-id {iid} --tail {tail}"
                kw = {"suggested_commands": [cmd]}
                raise _err("fol_no", "log_follow_unsupported", cls=_U, **kw) from exc
            non_r = exc.code != "remote_unavailable" and sc not in _RETRY_CODES
            if non_r or attempts >= 3:
                exc.details["identity"] = events.identity
                exc.details["reconnect_attempts"] = attempts
                raise
            r_s = 0
            if ra := exc.details.get("retry_after"):
                try:
                    r_s = max(0, int(ra))
                except ValueError:
                    with suppress(ValueError, TypeError, OverflowError):
                        dt = parsedate_to_datetime(ra)
                        dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt
                        r_s = max(0, (dt - datetime.now(UTC)).total_seconds())
            delay = max(2**attempts, r_s)
            if delay > 30:
                det = exc.details | {"retry_after_seconds": delay}
                raise _A(_E["fol_long"], code=exc.code, details=det) from exc
            attempts += 1
            rm = f"Reconnecting to instance {iid} in {delay:g}s ({attempts}/3)."
            events.emit("reconnecting", _z(_RK, attempts, 3, delay, exc.code, rm))
            iss = _iss("log_continuity_unknown", "cont_unk", instance_id=iid)
            events.emit("warning", iss)
            sleep(delay)


def _verify_instance(ad, iid, mid):
    try:
        inst = ad.get_item_json("model_instances", iid, resource_name="model instance")
    except _er.APIError as exc:
        if exc.code != "remote_not_found":
            raise
        p = f"gpustackctl models status --id {mid}"
        f = f"gpustackctl --pretty models logs --id {mid} --follow"
        kw = {"model_id": mid, "instance_id": iid, "suggested_commands": [p, f]}
        raise _err("inst_gone", cls=_U, **kw) from exc
    if _gf(inst, "model_id") != mid:
        raise _err("inst_chg", cls=_U, model_id=mid, instance_id=iid)
    return inst


def validate_grep(pattern, context):
    """Reject a filter that cannot be reviewed or bounded."""
    _vr(context < 0, "gp_neg", grep_context=context)
    mx = MAX_GREP_CONTEXT
    _vr(context > mx, "gp_max", grep_context=context, max=mx)
    if pattern is None:
        _vr(bool(context), "gp_pat", grep_context=context)
        return
    _vr(not pattern.strip(), "gp_emp")
    mmax = MAX_GREP_PATTERN_LENGTH
    _vr(len(pattern) > mmax, "gp_len", length=len(pattern), max=mmax)
    _compile_grep(pattern)


def _compile_grep(pattern):
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise _err("gp_re", pattern=pattern, error=str(exc)) from exc


def filter_log_text(text, *, pattern, context=0):
    """Return matching lines with optional surrounding context in source order."""
    lines = text.splitlines()
    total = len(lines)
    if pattern is None:
        return _z(_FK, None, 0, total, total, total, text)
    regex, sel = _compile_grep(pattern), set()
    matched = [i for i, line in enumerate(lines) if regex.search(line)]
    for i in matched:
        sel.update(range(max(0, i - context), min(total, i + context + 1)))
    out = "\n".join(lines[i] for i in sorted(sel))
    return _z(_FK, pattern, context, total, len(matched), len(sel), out)
