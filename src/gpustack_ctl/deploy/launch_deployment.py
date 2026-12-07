"""Interactive deployment launch workflow and prompt output helpers."""

import io
import json
import shlex
import sys
from dataclasses import dataclass, replace
from functools import partial

from ..core import context, errors, file_input, read_deadline, structured_input
from ..core.control_input import build_dry_run_preview
from ..models.model_observation import WaitProgress
from ..models.model_resolution import resolve_model_candidates
from ..models.sources import fetch_model_metadata
from ..output import rendering as _or
from ..resources.inventory import list_clusters
from .deploy_executor import apply_deployment_plan
from .deployment_readiness import validate_wait_options
from .planner.deploy import DeploymentIntent, prepare_deployment

_ctx, _e, _fi, _rd, _si = context, errors, file_input, read_deadline, structured_input

_UA, _VE = _e.UserActionRequiredError, _e.ValidationError
_CONF_D = {"operation": "deploy", "remote_write": False}
_M_RAW = "spec_err:VE::Unable to read the deployment specification file.;;spec_type:VE::The deployment specification must be a JSON or YAML mapping object.;;non_tty:UA:non_tty:deploy requires an interactive terminal without --no-input; pass --spec-file or --model, or use deploy plan/apply for automation.;;confirm:UA:confirmation_required_before_dispatch:This deployment requires explicit --yes (or --confirm) in non-interactive mode; use --dry-run to preview or deploy plan -> deploy apply --confirm.;;no_cand:UA:no_candidate:No model candidate is available for deployment.;;ambig:UA:candidate_selection_required:Model reference did not resolve to a single exact match; narrow --sources, pass an exact model reference, or use deploy plan --candidate-id.;;blocked:UA:plan_blocked:Deployment plan is blocked; resolve blockers before deploying.;;cancel:UA:cancelled:Deployment was cancelled; no deployment was created.;;eof:UA:end_of_input:Interactive input ended before deployment was confirmed.;;nocl:UA:cluster_selection_required:No visible deployment cluster is available.;;mult_cl:UA:cluster_selection_required:Multiple deployment clusters are available; pass --cluster-id for non-interactive deployment.;;nocat:UA::No Catalog specification is available for selection.;;mult_cat:UA::Multiple Catalog specifications matched; pass --catalog-spec-index for non-interactive deployment.;;bad_cand:VE:invalid_candidate_shape:Model resolution returned an invalid candidate shape.;;both:VE::Choose a model reference or a native specification, not both.;;bad_src:VE::--sources cannot be combined with a native specification.;;inv_cl:VE::Cluster inventory contains an invalid identity.;;mis_cid:VE::The only matching candidate is missing candidate_id.;;mis_sel:VE::Selected resolution candidate is missing candidate_id.;;b0:VE::Dry-run preview mode: no GPUStack resources will change.;;b1:VE::Confirmed with --yes: GPUStack will deploy once the plan is ready.;;b2:VE::No GPUStack resources will change until you choose an action and confirm the plan.;;deploy apply --plan-file plan.json --confirm --wait;;catalog_spec_selection_required distributed-across-workers placement-strategy catalog-spec-index;;allow_stdin require_private require_private_if_secrets max_bytes error_message invalid_reason type_error_message;;candidate_id model_spec cluster backend replicas distributed_across_workers scheduling_preference catalog_spec_index;;raw_plan_payload wait wait_timeout_seconds wait_interval_seconds confirmed expected_url expected_organization_id;;query sources explicit_sources;;operation method path payload details;;pretty stream identity;;cmds query resolution warnings;;cmds candidate_id plan_id plan_hash;;environment_url environment_organization_id;;--backend --replicas --catalog-spec-index --distributed-across-workers --placement-strategy;;huggingface_repo_id model_scope_model_id local_path;;huggingface_filename model_scope_file_path;;license private gated context_window;;huggingface modelscope;;deploy POST /v2/models;;q quit cancel;;<ready_route_name> <candidate_id> <cluster_id> <model_reference>;;Model reference or search query, @PATH for a private specification (q to cancel): ;;Select a listed Catalog specification index (q to cancel): ;;Requesting Server assessment for the selected model...;;Refreshing GPUStack resources and rebuilding the plan...;;Applying the confirmed plan and waiting for route readiness...;;2. Request a new Server assessment and review it (Server may use cached results);;1. Apply reviewed plan and wait;;1. Apply unavailable ({s});;Using the only visible cluster: {n} (cluster ID {i}). Review it before confirming deployment.;;Using the only explicit model match: {c}. Review it before confirming deployment.;;Choose a listed specification index, or q to cancel.;;Choose a listed cluster number, or q to cancel.;;Select deployment cluster 1-{n} (q to cancel): "
_MP = _M_RAW.split(";;")
_TS = [x.split(":", 3) for x in _MP[:22]]
_TBL = {k: (_UA if c == "UA" else _VE, r, m) for k, c, r, m in _TS}
_P_APPLY, (_R_CAT, _F_DW, _F_PS, _F_CSI) = _MP[22].split(), _MP[23].split()
_KS = [tuple(x.split()) for x in _MP[24:39]]
_OPT_F, _SP_SR, _SP_FR, _META_KEYS, _SR, _DRY_B = _KS[9:]
_CANCEL = frozenset(_MP[39].split())
_PH_RN, _PH_CI, _PH_CL, _PH_MR = _MP[40].split()
_PM = _MP[41:]
_sc, _wl, _sfe = _or.stringify_scalar, _or.write_line, _ctx.scoped_follow_up_errors


def _p(idx, *vs):
    return dict(zip(_KS[idx], vs, strict=True))


_SE, _ST, _MB = _TBL["spec_err"][2], _TBL["spec_type"][2], _fi.MAX_RECORD_BYTES
_SPEC_KW = _p(0, True, False, True, _MB, _SE, "deploy_spec_invalid", _ST)


def _chk_m(bad, mk, *, rsn=None, cmds=None, raw=False, **det):
    if not bad:
        return
    cls, dr, msg = _TBL[mk]
    d = dict(det) if raw else ({"reason": rsn or dr, **det} if (rsn or dr) else det)
    if cmds is not None:
        d["continuation_commands"] = cmds
    raise cls(msg, details=d)


@dataclass(frozen=True, slots=True)
class LaunchRequest:
    """User-selected launch inputs carried through the interactive workflow."""

    query: str | None
    sources: tuple[str, ...]
    explicit_sources: bool
    cluster: str | int | None
    backend: str | None
    replicas: int
    replicas_overridden: bool
    distributed_across_workers: str
    scheduling_preference: str
    wait_timeout_seconds: float
    wait_interval_seconds: float
    show_wait_progress: bool = False
    progress_mode: str | None = None
    catalog_spec_index: int | None = None
    no_input: bool = False
    spec_file: str | None = None
    dry_run: bool = False
    confirmed: bool = False


def write_launch_candidates(resolution, *, stream):
    """Render a bounded, source-identifiable model candidate list."""
    rec = resolution.get("recommended_candidate_id")
    _wl(stream, "Model candidates:")
    for idx, cand in enumerate(_or.as_list(resolution.get("candidates")), 1):
        it = _or.as_dict(cand)
        cid, mdl = it.get("candidate_id"), it.get("model") or it.get("model_set_name")
        id_s = f"source={_sc(it.get('source'))}" + (f" model={_sc(mdl)}" if mdl else "")
        tag = " [recommended]" if cid == rec else ""
        _wl(stream, f"{idx}.{tag} {_sc(it.get('display_name') or cid)}")
        _wl(stream, f"   {id_s} candidate_id={_sc(cid)}")
        cf, rsn = _sc(it.get("confidence")), _sc(it.get("reason"))
        _wl(stream, f"   confidence={cf} reason={rsn}")
        meta = _or.as_dict(it.get("metadata"))
        ts = ", ".join(_or.as_list(meta.get("tasks")))
        rows = [(k, meta.get(k)) for k in _META_KEYS] + [("tasks", ts)]
        _or.write_key_values(stream, "   metadata", rows)


def write_launch_plan_review(plan, *, stream):
    """Render the active deployment plan before action selection."""
    _or.write_server_plan_review(stream, plan, interactive=True)


def write_launch_action_menu(plan, *, stream, apply_available):
    """Render explicit apply, refresh, or cancel choices."""
    a1 = _PM[6] if apply_available else _PM[7].format(s=plan.get("status"))
    _wl(stream, "\n".join(("Choose an action:", a1, _PM[5], "3. Cancel")))


def write_launch_progress(message, *, stream):
    """Write one launch progress line to stderr."""
    _wl(stream, message)


def write_launch_wait_progress(progress, *, stream):
    """Render one readiness progress line during an interactive launch."""
    parts = [f"[deploy] {_sc(progress.get('phase') or 'waiting')}"]
    dl, nxt = progress.get("download_progress"), progress.get("next_check_seconds")
    if isinstance(dl, (int, float)) and not isinstance(dl, bool):
        parts.append(f"{dl:.2f}%")
    if msg := progress.get("message"):
        parts.append(_sc(msg))
    if isinstance(nxt, (int, float)) and not isinstance(nxt, bool):
        s_t = f"{int(nxt)}s" if float(nxt).is_integer() else f"{nxt:.1f}s"
        parts.append(f"next check {s_t}")
    _wl(stream, " | ".join(parts))


def _dcc(r, pfx, cid=None):
    return deploy_continuation_commands(r, pfx, candidate_id=cid)


def _lch(r, cid, **kw):
    return {"query": r.query, "spec_file": r.spec_file, "candidate_id": cid, **kw}


def _review_loop(client, r, cid, ms, inp, msg_err, hd, pfx, u, o, ui_err=None):
    err = msg_err if ui_err is None else ui_err
    ev_kw = _p(8, u, o)
    while True:
        _wl(msg_err, _PM[2])
        try:
            rp = r.replicas if r.replicas_overridden else None
            dw, sp = r.distributed_across_workers, r.scheduling_preference
            cl, bk, ci = r.cluster, r.backend, r.catalog_spec_index
            it_kw = _p(1, cid, ms, cl, bk, rp, dw, sp, ci)
            plan, cw = prepare_deployment(client, DeploymentIntent(**it_kw), **ev_kw)
        except _UA as error:
            if error.details.get("reason") != _R_CAT:
                raise
            _chk_m(hd, "mult_cat", raw=True, **error.details)
            idx = _select_catalog_spec(error.details, inp, err)
            r = replace(r, catalog_spec_index=idx)
            continue
        pl = plan.to_dict()
        pid, ph, blks = pl.get("plan_id"), pl.get("plan_hash"), pl.get("blockers")
        if r.dry_run:
            det = {"plan": pl, "launch": _lch(r, cid, dry_run_plan_id=pid)}
            rs = pl.get("reviewed_spec")
            return pl, list(cw), build_dry_run_preview(**_p(4, *_DRY_B, rs, det))
        avail, cm = pl.get("status") == "ready" and not blks, _dcc(r, pfx, cid)
        review_stream = err if not hd and not (r.confirmed and avail) else msg_err
        write_launch_plan_review(pl, stream=review_stream)
        _chk_m(hd and not avail, "blocked", cmds=cm, plan=pl, blockers=blks)
        if not hd and not (r.confirmed and avail):
            if (act := _select_launch_action(pl, inp, err)) == "refresh":
                _wl(msg_err, _PM[3])
                continue
            _chk_m(act == "cancel", "cancel", **_p(7, cm, cid, pid, ph))
        return pl, list(cw), None


def run_launch_deployment(
    client,
    request,
    *,
    stdin=None,
    stderr=None,
    command_prefix=("gpustackctl",),
    progress_identity=None,
    environment_url=None,
    environment_organization_id=None,
):
    """Run confirm-before-write launch interactively or headlessly."""
    inp, err, r, pfx = stdin or sys.stdin, stderr or sys.stderr, request, command_prefix
    msg_err = io.StringIO() if r.progress_mode in {"quiet", "jsonl"} else err
    no_q = r.query is None and r.spec_file is None
    if (not inp.isatty() or r.no_input) and no_q:
        rs = "input_disabled" if r.no_input else "non_tty"
        _chk_m(True, "non_tty", cmds=_dcc(r, pfx), rsn=rs)
    hd = bool(r.no_input or not inp.isatty() or r.spec_file == "-")
    need_cf = hd and not r.dry_run and not r.confirmed
    _chk_m(need_cf, "confirm", cmds=_dcc(r, pfx), **_CONF_D)
    t, iv = r.wait_timeout_seconds, r.wait_interval_seconds
    validate_wait_options(wait_timeout_seconds=t, wait_interval_seconds=iv)
    _rd.validate_read_deadline_runtime()
    _chk_m(r.query is not None and r.spec_file is not None, "both")
    _wl(msg_err, _TBL["b0" if r.dry_run else ("b1" if r.confirmed else "b2")][2])
    tg = json.dumps(progress_identity or {}, ensure_ascii=True)
    _wl(msg_err, f"Effective target: {tg}")
    if no_q:
        r = _prompt_target(r, inp, err)
    sf = r.spec_file
    ms = _si.load_structured_file_or_stdin(sf, **_SPEC_KW) if sf is not None else None
    _chk_m(ms is not None and r.explicit_sources, "bad_src")
    if r.cluster is None:
        sc = ms.get("cluster_id") if isinstance(ms, dict) else None
        ok_sc = type(sc) is int and sc > 0
        cl = (
            sc
            if ok_sc
            else _select_cluster(client, inp, msg_err, hd, r, pfx, ui_err=err)
        )
        r = replace(r, cluster=cl)
    cid, res_w = None, []
    if ms is None:
        cid, res_w = _resolve_candidate(client, r, inp, msg_err, hd, pfx, ui_err=err)
    u, o = environment_url, environment_organization_id
    pl, plan_w, prev = _review_loop(
        client, r, cid, ms, inp, msg_err, hd, pfx, u, o, ui_err=err
    )
    if prev is not None:
        return prev, _dedupe_warnings([*res_w, *plan_w])
    _wl(msg_err, _PM[4])
    kw_w = _p(5, r.show_wait_progress, err, progress_identity)
    ak = _p(2, pl, True, t, iv, True, u, o)
    with WaitProgress(r.progress_mode, **kw_w) as prog, _sfe(pfx):
        res, app_w = apply_deployment_plan(client, **ak, progress_callback=prog)
    rt = res.get("route") if isinstance(res.get("route"), dict) else {}
    rn = rn_v if isinstance((rn_v := rt.get("name")), str) and rn_v else _PH_RN
    acc = shlex.join([*pfx, "access", "create", "--yes", "--route", rn])
    pid_, ph_ = pl.get("plan_id"), pl.get("plan_hash")
    res["launch"] = _lch(r, cid, confirmed_plan_id=pid_, confirmed_plan_hash=ph_)
    res["next_steps"] = {"access_create": acc}
    _wl(msg_err, f"Route is ready. Create scoped access separately with: {acc}")
    return res, _dedupe_warnings([*res_w, *plan_w, *app_w])


def _resolve_candidate(client, req, inp, msg_err, hd, pfx, ui_err=None):
    _wl(msg_err, "Resolving model candidates...")

    ft = {s: partial(fetch_model_metadata, source=s) for s in _SR}
    rk = _p(3, req.query, req.sources, req.explicit_sources)
    res, rw = resolve_model_candidates(client, **rk, remote_fetchers=ft)
    cands = res.get("candidates")
    if not isinstance(cands, list) or not cands:
        _chk_m(True, "no_cand", **_p(6, _dcc(req, pfx), req.query, res, rw))
    bad_c = any(not isinstance(c, dict) for c in cands)
    _chk_m(bad_c, "bad_cand", candidate_count=len(cands))
    return _select_candidate(res, inp, msg_err, hd, req, pfx, ui_err=ui_err), rw


def _ew(err, msg):
    err.write(f"{msg}\n")
    err.flush()


def _prompt_target(req, inp, err):
    while True:
        val = _prompt(inp, err, _PM[0])
        _chk_m(val.lower() in _CANCEL, "cancel")
        if val.startswith("@") and val[1:].strip():
            return replace(req, spec_file=val[1:].strip())
        if val and not val.startswith("@"):
            return replace(req, query=val)
        _ew(err, "Enter a model or @PATH, or q to cancel.")


def _select_cluster(client, inp, msg_err, hd, req, pfx, ui_err=None):
    clusters = list_clusters(client)["items"]
    _chk_m(not clusters, "nocl")
    for c in clusters:
        _chk_m(type(c.get("id")) is not int or c["id"] <= 0, "inv_cl")
    if len(clusters) == 1:
        c0 = clusters[0]
        _wl(msg_err, f"1. {c0.get('name', '(unnamed)')} (cluster ID {c0['id']})")
        _wl(msg_err, _PM[8].format(n=c0.get("name", "(unnamed)"), i=c0["id"]))
        return c0["id"]
    cl_d = [{"id": c["id"], "name": c.get("name")} for c in clusters]
    _chk_m(hd, "mult_cl", cmds=_dcc(req, pfx), clusters=cl_d)
    out = msg_err if ui_err is None else ui_err
    for idx, c in enumerate(clusters, start=1):
        _wl(out, f"{idx}. {c.get('name', '(unnamed)')} (cluster ID {c['id']})")
    n = len(clusters)
    sel = _ask_int(inp, out, _PM[12].format(n=n), _PM[11], set(range(1, n + 1)))
    return clusters[sel - 1]["id"]


def _format_catalog_spec(sp):
    if not isinstance(sp, dict) or not sp:
        return "unspecified"
    ps = [n] if isinstance((n := sp.get("name")), str) and n else []
    if b := sp.get("backend"):
        ps.append(f"{b} {bv}" if (bv := sp.get("backend_version")) else str(b))
    for k, fmt in (("size", "size={}"), ("quantization", "{}"), ("mode", "mode={}")):
        if (v := sp.get(k)) not in (None, ""):
            ps.append(fmt.format(v))
    src, sr = sp.get("source"), next((sp.get(k) for k in _SP_SR if sp.get(k)), None)
    fr = next((sp.get(k) for k in _SP_FR if sp.get(k)), None)
    if src and sr:
        ps.append(f"{src}={f'{sr}/{fr}' if fr else sr}")
    elif sr or src:
        ps.append(str(sr) if sr else f"source={src}")
    if sp.get("replicas") not in (None, ""):
        ps.append(f"replicas={sp['replicas']}")
    fb = [f"{k}={v}" for k, v in sp.items() if v is not None]
    return " | ".join(ps or fb) or "unspecified"


def _select_catalog_spec(details, stdin, stderr):
    _chk_m(not (choices := details.get("choices", [])), "nocat", raw=True, **details)
    for c in choices:
        sp_s = _format_catalog_spec(c.get("spec"))
        _wl(stderr, f"Catalog specification {c['index']}: {sp_s}")
    return _ask_int(stdin, stderr, _PM[1], _PM[10], {c["index"] for c in choices})


def _fold(v):
    return " ".join(v.casefold().split())


def _is_exact_candidate_match(cand, query):
    if not isinstance(query, str) or not query.strip():
        return False
    src = cand.get("source")
    if src == "catalog":
        nq, meta = _fold(query), cand.get("metadata")
        mx = meta.get("match") if isinstance(meta, dict) else {}
        mm = mx if isinstance(mx, dict) else {}
        ci, cn = cand.get("model_set_id"), cand.get("model_set_name")
        msid = ci if ci is not None else mm.get("model_set_id")
        if msid is not None and not isinstance(msid, bool) and nq == str(msid):
            return True
        msnm = cn if cn is not None else mm.get("model_set_name")
        return isinstance(msnm, str) and nq == _fold(msnm)
    mdl = cand.get("model")
    if not isinstance(mdl, str):
        return False
    return _fold(query) == _fold(mdl) if src in _SR else mdl == query


def _select_candidate(res, inp, msg_err, hd, req, pfx, ui_err=None):
    ui = msg_err if ui_err is None else ui_err
    cands, c0 = res["candidates"], res["candidates"][0]
    m_ok = _is_exact_candidate_match(c0, res.get("query"))
    if len(cands) == 1 and (m_ok or (not hd and c0.get("confidence") == "high")):
        _chk_m(not isinstance(cid := c0.get("candidate_id"), str) or not cid, "mis_cid")
        if msg_err is ui:
            write_launch_candidates(res, stream=msg_err)
        _wl(msg_err, _PM[9].format(c=cid))
        return cid
    if msg_err is ui and hd:
        write_launch_candidates(res, stream=msg_err)
    _chk_m(hd, "ambig", cmds=_dcc(req, pfx), candidates=cands)
    write_launch_candidates(res, stream=ui)
    rec, n = res.get("recommended_candidate_id"), len(cands)
    did = c0.get("candidate_id") if rec is None and n == 1 else rec
    cs = [x.get("candidate_id") for x in cands]
    didx = cs.index(did) + 1 if did in cs else None
    lbl = "recommended" if rec else "only candidate"
    dtxt = f" [{didx} {lbl}]" if didx is not None else ""
    pm = f"Select model candidate 1-{n}{dtxt} (q to cancel): "
    bad = f"Choose a number from 1 to {n}, or q to cancel."
    sel = _ask_int(inp, ui, pm, bad, set(range(1, n + 1)), default=didx)
    cid = cands[sel - 1].get("candidate_id")
    _chk_m(not isinstance(cid, str) or not cid, "mis_sel", selection=sel)
    return cid


def _select_launch_action(plan, inp, err):
    avail = plan.get("status") == "ready" and not plan.get("blockers")
    write_launch_action_menu(plan, stream=err, apply_available=avail)
    while True:
        val = _prompt(inp, err, "Choose an action [3 cancel]: ").lower()
        if not val or val in _CANCEL or val == "3":
            return "cancel"
        if val in {"1", "apply"} and avail:
            return "apply"
        if val in {"2", "refresh"}:
            return "refresh"
        _ew(err, "Choose 1, 2, or 3. Blocked plans cannot be applied.")


def _ask_int(inp, err, msg, bad_msg, valid, *, default=None):
    while True:
        val = _prompt(inp, err, msg)
        _chk_m(val.lower() in _CANCEL, "cancel")
        val = str(default) if not val and default is not None else val
        if val.isdigit() and int(val) in valid:
            return int(val)
        _ew(err, bad_msg)


def _prompt(stdin, stderr, message):
    stderr.write(message)
    stderr.flush()
    try:
        _chk_m((val := stdin.readline()) == "", "eof")
        return val.strip()
    except KeyboardInterrupt as exc:
        raise _UA(_TBL["cancel"][2], details={"reason": "cancelled"}) from exc


def deploy_continuation_commands(request, command_prefix, *, candidate_id=None):
    """Build staged deploy continuation commands for non-interactive recovery."""
    r, pfx, sf = request, command_prefix, request.spec_file
    cid_ = candidate_id or _PH_CI
    rf, rv = ("--spec-file", sf) if sf is not None else ("--candidate-id", cid_)
    cl = str(r.cluster) if r.cluster is not None else _PH_CL
    ext, da, sp = [], r.distributed_across_workers, r.scheduling_preference
    rp = r.replicas if r.replicas_overridden else None
    dw, ps = (None if da == "auto" else da), (None if sp == "auto" else sp)
    for f, v in zip(_OPT_F, (r.backend, rp, r.catalog_spec_index, dw, ps), strict=True):
        if v is not None:
            ext.extend((f, str(v)))
    p0 = [*pfx, "deploy", "plan", rf, rv, "--cluster-id", cl, "--save-to", "plan.json"]
    wt, wi = str(r.wait_timeout_seconds), str(r.wait_interval_seconds)
    apply = [*pfx, *_P_APPLY, "--wait-timeout", wt, "--wait-interval", wi]
    if r.progress_mode is not None:
        apply.extend(("--progress", r.progress_mode))
    cmds = [shlex.join([*p0, *ext]), shlex.join(apply)]
    if candidate_id is None and sf is None:
        ext_s = ["--sources", ",".join(r.sources)] if r.explicit_sources else []
        rcmd = [*pfx, "models", "resolve", r.query or _PH_MR, *ext_s]
        cmds.insert(0, shlex.join(rcmd))
        cmds.append(shlex.join([*pfx, "access", "create", "--yes", "--route", _PH_RN]))
    return cmds


_continuation_commands = deploy_continuation_commands


def _dedupe_warnings(items):
    seen, result = set(), []
    for item in items:
        if (key := repr(sorted(item.items()))) not in seen:
            seen.add(key)
            result.append(dict(item))
    return result
