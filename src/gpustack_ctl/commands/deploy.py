"""Deploy and deployment evaluation subcommands."""

from __future__ import annotations

import shlex
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any

from . import _helpers as _h

_CN = "source candidate_id spec_file model model_set_id model_set_name cluster catalog_spec_index name backend replicas distributed_across_workers scheduling_preference"
_DEPLOY_OPTS = "@grp Interactive deployment ;; Enter a model, then review and confirm. Extra choices appear only when the target is unclear. || @mx || --model ;; dest=deploy_model mv=QUERY ;; Model search query, exact reference or absolute Worker model path. || --spec-file -f ;; dest=deploy_spec_file mv=PATH ;; Native ModelSpec JSON or YAML file for advanced settings; reviewed before creation. || @mx0 || --cluster-id ;; dest=deploy_cluster_id mv=ID ;; Exact numeric cluster ID; omitted uses the only visible cluster, or prompts when several are visible. || @out --result-file ;; --output-file ;; deploy_result_file ;; Private success, cancellation or failure receipt; never overwrite. || --dry-run ;; dest=deploy_dry_run act=bool def=NONE ;; Preview the Server-assessed deployment plan without creating a model; no write is sent. || --yes --confirm ;; dest=deploy_yes act=bool def=NONE ;; Confirm deployment and skip the final action menu when the plan is ready (required in --no-input, non-TTY, or --spec-file - mode unless --dry-run is set). || @grp Model-reference options ;; Optional overrides for --model; put settings in the file when using --spec-file. || --sources ;; dest=deploy_sources mv=SOURCES ;; Comma-separated sources: catalog,huggingface,modelscope,local_path. || --backend ;; dest=deploy_backend mv=NAME ;; Explicit backend, assessed by Server. || --replicas ;; dest=deploy_replicas mv=COUNT t=int ;; New deployment replicas; at least 1. Omitted keeps the specification's value, or 1 if absent. || --catalog-spec-index ;; dest=deploy_catalog_spec_index mv=INDEX t=int ;; Zero-based Catalog specification index; omitted prompts when multiple choices remain. || --distributed-across-workers ;; dest=deploy_distributed_across_workers ch=auto,true,false ;; Allow inference across Workers; omitted preserves the specification or Server default. || --placement-strategy --scheduling-preference ;; dest=deploy_placement_strategy ch=auto,binpack,spread ;; Placement preference; omitted preserves the specification or Server default. || @grp Readiness wait || --wait-timeout ;; dest=deploy_wait_timeout mv=SECONDS t=float ;; Maximum readiness wait in seconds; omitted: 300. Timeout does not undo creation. || --wait-interval ;; dest=deploy_wait_interval mv=SECONDS t=float ;; Readiness polling interval in seconds; omitted: 2. || @prog deploy_progress"
_EVAL_OPTS = "--body-file -f ;; req=1 ;; JSON or YAML file with a positive cluster_id and 1-20 model_specs entries, or '-' for stdin. || --timeout --read-timeout ;; dest=timeout t=float def=60.0 || @out --result-file ;; --output-file ;; result_file ;; Save a private result without overwriting; failures retain evidence."
_TREE = "+ plan ;; Save a plan for a new deployment or existing-model changes. ;; handle_plan ;; usage=%(prog)s [OPTIONS] || @grp Plan input ;; New deployment: --source, --candidate-id or --spec-file. Existing-model change: --model-id or --baseline-snapshot. || --file -f ;; dest=plan_input_file mv=PATH ;; ModelSpec JSON or YAML file (or '-' for stdin); with --model-id or --baseline-snapshot, a change object instead. || @mx || --source ;; ch=catalog,huggingface,modelscope,local_path ;; New deployment: pair with --model, or with --model-set-id for catalog. || --candidate-id ;; ;; New deployment: full candidate_id from models resolve; replaces --source and model-reference fields. || --model-id --id ;; dest=model_id t=int ;; Existing-model change: exact model ID; supply --change-file, --change-json, or incremental change flags. || --spec-file ;; ;; New deployment: private native ModelSpec JSON for advanced settings; supply --cluster-id separately. || @grp New deployment ;; Always supply --cluster-id. With --spec-file, put backend, replicas and placement in the file. || --model ;; ;; Exact reference for huggingface/modelscope, or absolute Worker path for local_path; requires --source. || --model-set-id ;; ;; Positive Catalog model-set ID; use with --source catalog. || --model-set-name ;; ;; Optional Catalog name check for the selected model-set ID; does not select by name. || --cluster-id ;; dest=cluster ;; Required positive numeric cluster ID for a new deployment. || --catalog-spec-index ;; t=int ;; Zero-based index in the selected cluster/backend's Catalog specs; no inferred ranking. || --name ;; ;; New deployment and route name; must match any name already in --spec-file. || --backend ;; ;; Select an exact GPUStack backend, for example vllm or sglang. || --replicas ;; t=int ;; New deployment replicas; at least 1. Omitted: selected specification's value, or 1 if absent. || --distributed-across-workers ;; ch=auto,true,false ;; Allow inference across Workers; auto preserves the selected specification or Server default. || --placement-strategy --scheduling-preference ;; dest=scheduling_preference ch=auto,binpack,spread ;; Placement preference; auto preserves the selected specification or Server default. || @grp Existing-model change ;; Select --model-id or --baseline-snapshot and supply a change object or incremental flags; new-deployment options do not apply. || --route-id ;; t=int ;; Pin an existing model change to one of its routes; requires --model-id. || --change-json ;; ;; Existing-model changes as an allowlisted JSON object; requires --model-id. Choose this or --change-file. || --change-file ;; ;; File containing an allowlisted change object; requires --model-id. Choose this or --change-json. || --set-backend-parameter ;; dest=set_backend_parameters act=app mv=ENTRY ;; Add or replace one backend parameter while preserving others; repeat for multiple entries and use --set-backend-parameter=--flag for values starting with '--'. || --remove-backend-parameter ;; dest=remove_backend_parameters act=app mv=FLAG ;; Remove one backend parameter by flag name ('--flag') or exact entry ('--flag=VALUE'); repeat for multiple removals and use --remove-backend-parameter=--flag. || --set-env ;; dest=set_env act=app mv=KEY=VALUE ;; Set one environment variable as KEY=VALUE while preserving others; repeat for multiple keys. || --unset-env ;; dest=unset_env act=app mv=KEY ;; Remove one environment variable by KEY while preserving others; repeat for multiple keys. || --baseline-snapshot ;; ;; Bind a change to a recovery snapshot and require runtime preflight. Omitted model and route IDs come from this snapshot. || @grp Plan file and validity || --plan-ttl ;; t=int def=900 ;; Plan lifetime in seconds (1 to 86400). || @out --save-to ;; --output-file ;; save_to ;; Private plan file; never overwrite. Omit for a timestamped file under the state directory.\n+ apply ;; Execute a reviewed deployment, change, or restore plan. ;; handle_apply ;; req=_apply_req ;; usage=%(prog)s [OPTIONS] || @grp Reviewed plan ;; Choose one input; review the plan before confirming. || @mx! || --plan-file -f ;; ;; Saved successful plan JSON; use - to read it from stdin. || --plan-json ;; ;; Reviewed plan JSON supplied inline instead of --plan-file. || @grp Execution and receipt || @out --result-file ;; --output-file ;; result_file ;; Private JSON receipt, including failures. Omit for a timestamped file under the state directory. || --confirm --yes ;; dest=confirm act=bool ;; Confirm the exact reviewed deployment, change, or restore plan (--yes is accepted as an alias). || @dry || @grp Wait for readiness ;; Used with --wait; waiting sends no inference. || --wait ;; act=bool ;; Wait for readiness after applying the plan. || --wait-timeout --timeout ;; dest=wait_timeout t=float def=300.0 ;; Maximum readiness wait in seconds; timeout does not undo the write. || --wait-interval ;; t=float def=2.0 ;; Readiness polling interval in seconds. || @end || @prog"


def _apply_req(a: Namespace) -> bool:
    return not getattr(a, "dry_run", False)


_DOCS_S = "eval|1000000|Unable to read the evaluation request file.|evaluation_spec_invalid|Evaluation request must be a JSON or YAML mapping object. ;; spec|1000000|Unable to read the model specification file.|spec_input_invalid|Model specification must be a JSON or YAML mapping object. ;; chg||Existing-model changes must be bounded, unambiguous JSON or YAML.|change_input_invalid|Existing-model changes must be a JSON or YAML mapping object."
_DOCS = dict(x.split("|", 1) for x in _DOCS_S.split(" ;; "))


def register_evaluate(children: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    """Register deploy evaluate alongside deployment planning."""
    h = "Assess deployment feasibility on Server without creating a deployment."
    kw = {"handler": handle_evaluate, "opts": _EVAL_OPTS}
    _h.add_sub(children, "evaluate", h, parents=parents, **kw)


def _abs(p: str) -> str:
    return str(Path(p).expanduser().absolute())


def register(sp: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    u = "%(prog)s [OPTIONS]\n       %(prog)s {plan,apply,evaluate} ..."
    h = "Deploy a new model or review changes to an existing model."
    kw = {"handler": handle_launch, "requires_settings": _launch_requires_settings}
    p = _h.add_sub(sp, "deploy", h, parents=parents, usage=u, opts=_DEPLOY_OPTS, **kw)
    ckw = {"dest": "subcommand", "title": "Staged and assessment commands"}
    ch = p.add_subparsers(**ckw, prog=p.prog)
    register_evaluate(ch, parents=parents)
    _h.reg_tree(ch, _TREE, globals(), parents=parents)


def validate_arguments(a: Namespace) -> None:
    if a.subcommand is None:
        if a.deploy_model is not None and a.deploy_spec_file is not None:
            m_err = "Choose a model reference or a native specification, not both."
            _h.fail("V", m_err)
        if a.deploy_sources is not None:
            _h.imp("models.model_resolution").parse_resolve_sources(a.deploy_sources)
        wt, wi = a.deploy_wait_timeout, a.deploy_wait_interval
        if wt is not None or wi is not None:
            fn = _h.imp("deploy.deployment_readiness").validate_wait_options
            wt_v, wi_v = (300.0 if wt is None else wt), (2.0 if wi is None else wi)
            fn(wait_timeout_seconds=wt_v, wait_interval_seconds=wi_v)
        return
    m = []
    for k, v in vars(a).items():
        if k.startswith("deploy_") and v is not None:
            m.append("--" + k[7:].replace("_", "-"))
    if m:
        msg = "Interactive deployment options cannot precede a staged subcommand; place that subcommand's options after its name."
        _h.fail("A", msg, "deployment_input_mixed", details={"options": m})
    if a.subcommand == "plan" and getattr(a, "plan_input_file", None) is not None:
        chg = a.model_id is not None or a.baseline_snapshot is not None
        fs = ("spec_file", "change_file", "change_json")
        if not chg:
            fs += ("source", "candidate_id")
        cs = ["--" + f.replace("_", "-") for f in fs if getattr(a, f) is not None]
        if cs:
            msg = "-f cannot be combined with another specification or change input."
            _h.fail("A", msg, "plan_input_conflict", details={"options": cs})
        setattr(a, "change_file" if chg else "spec_file", a.plan_input_file)


def _load_doc(path: str, kind: str) -> dict[str, Any]:
    raw_mb, em, rsn, tm = _DOCS[kind].split("|", 3)
    mb = int(raw_mb) if raw_mb else _h.imp("core.file_input").MAX_RECORD_BYTES
    kw = {"max_bytes": mb, "require_private": False, "error_message": em}
    kw |= {"invalid_reason": rsn, "type_error_message": tm}
    return _h.load_structured_object(path, **kw)


def handle_evaluate(a: Namespace, ctx: Any) -> dict[str, Any]:
    req = _load_doc(a.body_file, "eval")

    def _run() -> dict[str, Any]:
        kw = {"request": req, "server_url": _h.url_of(ctx)}
        kw |= {"timeout_seconds": a.timeout, "allow_multiple_specs": True}
        d = _h.imp("models.model_evaluation").evaluate_model(_h.client_of(ctx), **kw)
        if "spec_count" in d:
            c, ic, er = d["compatible_count"], d["incompatible_count"], d["error_count"]
            msg = f"Server assessment across {d['spec_count']} model specs: {d['status']} ({c} compatible, {ic} incompatible, {er} failed); no deployment was created."
        else:
            msg = f"Server assessment: {d['status']}; no deployment was created."
        return _h.ok(msg, d)

    return _h.with_res(a.result_file, _run)


def _plan_meta(path: str, status: Any) -> dict[str, Any]:
    if status == "blocked":
        return {"plan_file": path}
    c = f"gpustackctl deploy apply -f {shlex.quote(path)} --confirm"
    return {"plan_file": path, "suggested_commands": [c]}


def handle_plan(a: Namespace, ctx: Any) -> dict[str, Any]:
    dc = _h.imp("deploy.deployment_change")
    rid, mid = getattr(a, "route_id", None), a.model_id
    bsnap = getattr(a, "baseline_snapshot", None)
    if bsnap is not None and (mid is None or rid is None):
        lr = _h.imp("runtime.operation_records").load_verification_record
        snap = lr(bsnap, require_private=True)
        _h.imp("models.configuration_snapshot").validate_snapshot(snap)
        mid = snap["identity"]["model_id"] if mid is None else mid
        rid = snap["identity"]["route_id"] if rid is None else rid
    if rid is not None and (mid is None or rid <= 0):
        m = "--route-id requires an existing model or baseline and a positive route id."
        _h.fail("V", m)
    sbp = getattr(a, "set_backend_parameters", None) or ()
    rbp = getattr(a, "remove_backend_parameters", None) or ()
    senv_raw = getattr(a, "set_env", None)
    uenv = getattr(a, "unset_env", None) or ()
    has_inc = bool(sbp or rbp or senv_raw or uenv)
    if (
        mid is not None
        or a.change_json is not None
        or a.change_file is not None
        or has_inc
    ):
        if mid is None:
            _h.fail("V", "Existing-model change plans require --model-id.")
        if opts := [
            "--cluster-id" if n == "cluster" else "--" + n.replace("_", "-")
            for n in _CN.split()
            if getattr(a, n) is not None
        ]:
            m = "Existing-model plans accept changes only through --change-json, --change-file, or incremental change flags; new-deployment options are not applicable."
            _h.fail("V", m, "change_options_conflict", details={"options": opts})
        sel = _h.imp("models.model_observation").ModelSelector(model_id=mid)
        senv = (
            _h.imp("models.model_update_payload").parse_set_env_entries(senv_raw)
            if senv_raw
            else {}
        )
        kw = {"selector": sel, "changes": _load_changes(a), "ttl_seconds": a.plan_ttl}
        kw |= _h.org_kw(ctx)
        if has_inc:
            kw |= {
                "set_backend_parameters": sbp,
                "remove_backend_parameters": rbp,
                "set_env": senv,
                "unset_env": uenv,
            }
        if rid is not None:
            kw["route_id"] = rid
        if bsnap is not None:
            kw["baseline_snapshot"] = bsnap
        plan, warns = dc.build_model_change_plan(_h.client_of(ctx), **kw)
        sp = _h.state_path(a.save_to, "plans", "change-plan")
        saved = dc.save_change_plan(plan, sp)
        m = f"Generated existing-model change plan {plan['plan_id']}."
        return _h.ok(m, plan, warns, meta=_plan_meta(saved, plan.get("status")))
    if not a.source and not a.candidate_id and not a.spec_file:
        m = "deploy plan requires a source, candidate id, --spec-file, or --model-id with changes."
        _h.fail("V", m)
    saved_path = _h.state_path(a.save_to, "plans", "deployment-plan")

    def _run() -> dict[str, Any]:
        spec = _load_doc(a.spec_file, "spec") if a.spec_file else None
        pd = _h.imp("deploy.planner.deploy")
        fs = "candidate_id source model model_set_id model_set_name cluster backend replicas catalog_spec_index name"
        ikw = _h.pick(a, fs) | {"model_spec": spec, "ttl_seconds": a.plan_ttl}
        ikw["distributed_across_workers"] = a.distributed_across_workers or "auto"
        ikw["scheduling_preference"] = a.scheduling_preference or "auto"
        kw = _h.org_kw(ctx, "environment_url", "environment_organization_id")
        intent = pd.DeploymentIntent(**ikw)
        plan, warns = pd.prepare_deployment(_h.client_of(ctx), intent, **kw)
        r = plan.requested.get("model") or plan.requested.get("model_set_name")
        pdict = plan.to_dict()
        m = f"Generated Server-assessed deployment plan for {_h.scr(r)}."
        meta = _plan_meta(_abs(saved_path), pdict.get("status"))
        return _h.ok(m, pdict, warns, meta=meta)

    return _h.with_res(saved_path, _run)


def _load_changes(a: Namespace) -> dict[str, Any]:
    if a.change_json is not None and a.change_file is not None:
        _h.fail("V", "Choose only one of --change-json or --change-file.")
    if a.change_file is not None:
        return _load_doc(a.change_file, "chg")
    try:
        raw = (a.change_json if a.change_json is not None else "{}").encode("utf-8")
        if len(raw) > _h.imp("core.file_input").MAX_RECORD_BYTES:
            raise ValueError("change input too large")
        ch = _h.imp("core.value_utils").strict_json_loads(raw)
    except (UnicodeError, ValueError, RecursionError):
        m = "Existing-model changes must be bounded, unambiguous JSON with finite numbers."
        _h.fail("V", m, "change_input_invalid")
    if not isinstance(ch, dict):
        _h.fail("V", "Existing-model changes must be a JSON object.")
    return ch


def launch_request(a, *, dry, confirmed, no_input, show_progress, raw_sources=False):
    """Build a LaunchRequest from parsed deploy arguments."""
    rp, wt = a.deploy_replicas, a.deploy_wait_timeout
    wi, rs = a.deploy_wait_interval, a.deploy_sources
    if raw_sources:
        srcs: tuple[str, ...] = ()
        if isinstance(rs, str):
            srcs = tuple(s for x in rs.split(",") if (s := x.strip()))
        exp_s = bool(srcs)
    else:
        srcs = tuple(_h.imp("models.model_resolution").parse_resolve_sources(rs))
        exp_s = rs is not None
    fs = "deploy_model:query deploy_spec_file:spec_file deploy_cluster_id:cluster deploy_backend:backend deploy_progress:progress_mode deploy_catalog_spec_index:catalog_spec_index"
    kw = _h.pick(a, fs) | {"sources": srcs, "explicit_sources": exp_s}
    kw |= {"replicas": 1 if rp is None else rp, "replicas_overridden": rp is not None}
    kw["distributed_across_workers"] = a.deploy_distributed_across_workers or "auto"
    kw["scheduling_preference"] = a.deploy_placement_strategy or "auto"
    kw["wait_timeout_seconds"] = 300.0 if wt is None else wt
    kw["wait_interval_seconds"] = 2.0 if wi is None else wi
    kw |= {"no_input": no_input, "show_wait_progress": show_progress}
    kw |= {"dry_run": dry, "confirmed": confirmed}
    return _h.imp("deploy.launch_deployment").LaunchRequest(**kw)


def handle_launch(a: Namespace, ctx: Any) -> dict[str, Any]:
    dry = bool(getattr(a, "deploy_dry_run", False))

    def _run() -> dict[str, Any]:
        c = _h.client_of(ctx) if _launch_requires_settings(a) else None
        yes = bool(getattr(a, "deploy_yes", False))
        lkw = {"dry": dry, "confirmed": yes, "no_input": getattr(a, "no_input", False)}
        req = launch_request(a, **lkw, show_progress=ctx.pretty)
        cx, s = _h.imp("core.context"), ctx.settings
        kw = {"stdin": sys.stdin, "stderr": sys.stderr}
        kw["command_prefix"] = cx.follow_up_prefix(a, s)
        kw["progress_identity"] = cx.environment_identity(s)
        kw |= _h.org_kw(ctx, "environment_url", "environment_organization_id")
        fn = _h.imp("deploy.launch_deployment").run_launch_deployment
        res, warns = fn(c, req, **kw)
        rt = res.get("route")
        rn = _h.scr(rt.get("name") if isinstance(rt, dict) else None)
        if res.get("dry_run") is True:
            return _h.ok(_h.dry_msg("deployment"), res, warns)
        return _h.ok(f"Deployment completed and route {rn} is ready.", res, warns)

    return _h.with_res(None if dry else a.deploy_result_file, _run)


def handle_apply(a: Namespace, ctx: Any) -> dict[str, Any]:
    cx, err = _h.imp("core.context"), _h.imp("core.errors")
    de = _h.imp("deploy.deploy_executor")
    dr, rec = _h.imp("deploy.deployment_readiness"), _h.imp("runtime.operation_records")
    stxt, pf, pj = _read_stdin_text(a), a.plan_file, a.plan_json
    raw_plan = de.load_plan_payload(plan_file=pf, plan_json=pj, stdin_text=stxt)
    if getattr(a, "dry_run", False):
        try:
            st = cx.load_required_settings(a)
        except err.ConfigError:
            st = None
        url = st.gpustack_url if st else None
        oid = st.gpustack_organization_id if st else None
        pkw = {"expected_url": url, "expected_organization_id": oid}
        m = "Dry-run preview for deployment plan; no changes were written."
        return _h.ok(m, de.preview_deployment_plan(raw_plan, **pkw))
    st = ctx.settings = ctx.settings or cx.load_required_settings(a)
    c = ctx.client_builder(st)
    spf = _abs(a.plan_file) if a.plan_file is not None and a.plan_file != "-" else None
    saved = _abs(_h.state_path(a.result_file, "receipts", "apply-result"))
    with rec.private_result_file(saved) as stream:
        pfx, eid = cx.follow_up_prefix(a, st), cx.environment_identity(st)
        wp = dr.WaitProgress(a.progress, pretty=ctx.pretty, identity=eid)
        with wp as prog, cx.scoped_follow_up_errors(pfx):
            try:
                fs = "wait wait_timeout:wait_timeout_seconds wait_interval:wait_interval_seconds confirm:confirmed"
                akw = {"raw_plan_payload": raw_plan, "progress_callback": prog}
                akw |= _h.pick(a, fs)
                akw |= _h.org_kw(ctx, "expected_url", "expected_organization_id")
                res, warns = de.apply_deployment_plan(c, **akw)
            except err.CLIError as exc:
                exc.details["result_file"] = saved
                if spf is not None:
                    exc.details["source_plan_file"] = spf
                if isinstance(exc.data, dict):
                    _apply_follow_ups(
                        exc.data, saved=saved, pfx=pfx, source_plan_file=spf
                    )
                raise
        _apply_follow_ups(res, saved=saved, pfx=pfx, source_plan_file=spf)
        pl = _h.ok(_apply_summary(res), res, warns, meta={"result_file": saved})
        rec.write_operation_result(stream, pl)
        return pl


def _apply_follow_ups(
    res: dict[str, Any],
    *,
    saved: str,
    pfx: tuple[str, ...],
    source_plan_file: str | None,
) -> None:
    is_rst = bool((res.get("verification") or {}).get("restore_verification_required"))
    rec_flag = ("--purpose", "recovery") if is_rst else ()
    if source_plan_file is not None:
        res["source_plan_file"] = source_plan_file
        c1 = (*pfx, "models", "rollout", "plan", *rec_flag, "-f", saved)
        c2 = (*pfx, "models", "runtime", "verify", "-f", saved)
        c3 = (*pfx, "models", "restore-verify", "-f", saved)
    else:
        c1 = (
            *pfx,
            "models",
            "rollout",
            "plan",
            *rec_flag,
            "--plan-file",
            "PLAN",
            "--apply-result-file",
            saved,
            "--save-to",
            "rollout.json",
        )
        c2 = (
            *pfx,
            "models",
            "runtime",
            "verify",
            "--plan-file",
            "PLAN",
            "--apply-result-file",
            saved,
            "--api-key-file",
            "KEYFILE",
        )
        c3 = (
            *pfx,
            "models",
            "restore-verify",
            "--plan-file",
            "PLAN",
            "--apply-result-file",
            saved,
            "--api-key-file",
            "KEYFILE",
        )
    cont = {"rollout_plan": c1, "runtime_verify": c2, "restore_verify": c3}
    if isinstance(raw_nas := res.get("next_actions"), list):
        res["next_actions"] = [
            {**act, "command": shlex.join(cmd)}
            if isinstance(act, dict) and (cmd := cont.get(act.get("action")))
            else act
            for act in raw_nas
        ]


def _read_stdin_text(a: Namespace) -> str:
    if a.plan_json or a.plan_file != "-":
        return ""
    mb = _h.imp("runtime.operation_records").MAX_RECORD_BYTES
    try:
        return _h.imp("core.file_input").read_stdin_bytes(max_bytes=mb).decode("utf-8")
    except (OSError, UnicodeError, ValueError):
        m = "Plan stdin must be piped UTF-8 within the operation record size limit."
        _h.fail("A", m, details={"source": "stdin", "reason": "plan_input_invalid"})


def _launch_requires_settings(a: Namespace) -> bool:
    ks = ("deploy_spec_file", "deploy_model")
    if any(getattr(a, k, None) is not None for k in ks):
        return True
    return sys.stdin.isatty() and not getattr(a, "no_input", False)


def _apply_summary(res: dict[str, Any]) -> str:
    pid, m = res["plan_id"], res.get("model") or res.get("identity") or {}
    mn = m.get("name") or m.get("model_name") or m.get("route_name")
    mn = mn or str(m.get("model_id", "unknown"))
    if res.get("phase") in {"written", "no_changes"} and "wait" not in res:
        return f"Applied existing-model plan {pid} for {mn}."
    tail = " and waited for readiness." if res.get("wait", {}).get("requested") else "."
    return f"Applied deployment plan {pid} as model {mn}{tail}"
