"""Model lifecycle, observation, inspection, snapshot, and benchmark commands."""

from __future__ import annotations

import inspect
import os
import shlex
import sys
import threading
from argparse import ArgumentParser, Namespace
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from time import monotonic, perf_counter
from typing import Any, NoReturn

from ..core import control_input as _ci
from ..core import errors as _e
from ..core.exit_codes import ExitCode
from . import _helpers as _h
from . import rollouts as _rollouts

_MOD_G = "WaitProgress download_model_logs follow_model_logs get_model_logs get_model_status load_inference_key load_plan_and_receipt load_verification_record resolve_model_selector restart_model run_benchmark run_trials validate_log_download_options wait_for_existing_model_readiness"
for _gn in _MOD_G.split():
    globals().setdefault(_gn, None)

_T1 = "+ benchmark ;; Run a bounded client-side /v1/chat/completions benchmark against a ready route. ;; handle_benchmark ;; usage=%(prog)s [ROUTE | --route ROUTE] -f PATH [OPTIONS] ;; desc=Run a bounded client-side /v1/chat/completions load test against a ready model route. || @route 0 || @grp Workload and limits ;; Route-only measurement needs no runtime evidence; it does not attribute performance to a configuration change. || --prompts-file -f ;; req=1 ;; Text file with benchmark prompts (one per line), or '-' for stdin. || --iterations ;; t=int def=1 || --concurrency ;; t=int def=1 || --warmup ;; t=int def=0 || --max-tokens ;; t=int def=32 ;; Positive output-token limit per request; no fixed CLI ceiling. || --temperature ;; t=float || --top-p ;; t=float || --seed ;; t=int || --extra-body-json || --cache-policy ;; ch=uncontrolled,bust_prefix || --cache-buster ;; act=bool || --timeout ;; t=float def=30.0 || --max-response-bytes ;; t=pint ;; Per-response byte budget, also applied to each SSE line; omission keeps the default limits. || --max-duration ;; t=float def=300.0 || @out --result-file ;; --output-file ;; result_file ;; Save private benchmark result evidence without overwriting. || --compare-to || @grp Runtime-attributed trials ;; Requires --snapshot-file, --runtime-plan-file/--plan-file with its receipt, or --runtime-receipt-file/--receipt-file. || @mx || --snapshot-file ;; ;; Complete baseline snapshot for runtime-attributed trials. || --runtime-plan-file --plan-file ;; dest=runtime_plan_file ;; Applied candidate/restore plan for runtime-attributed trials. || --runtime-receipt-file --receipt-file ;; dest=runtime_receipt_file ;; Successful apply receipt with a source plan reference; replaces the runtime plan/receipt pair and supplies an omitted route. || @mx0 || --apply-result-file || --rollout-file || --allow-sample-failures ;; act=bool ;; Use trials-v2: retain complete failed measurements separately from business objectives; requires runtime evidence. || --trials ;; t=int def=1 ;; Runtime-attributed measurement requires an explicit count from 2 to 10; route-only measurement uses 1. || --trial-seconds ;; t=float def=30.0 || @grp Workload and limits || --require-success ;; act=bool ;; Return nonzero unless every measurement and warmup request succeeds. Aborted or all-failed runs always return nonzero. || @grp Inference key || @mx || --api-key-stdin ;; act=bool || --api-key-file || @mx0 || @end || @prog"
_T2 = "+ catalog ;; List Server catalog model sets or specs for one model set. ;; handle_catalog ;; desc=List Server catalog model sets from /v2/model-sets or specs for one --id from /v2/model-sets/{id}/specs. Read-only GET query; no deployment is created. || --search ;; ;; Server search filter over catalog model sets. || --categories ;; act=app ;; Filter catalog model sets by category; repeatable. || --id ;; dest=model_set_id t=pid ;; Exact catalog model-set ID to read specs for; cannot combine with --search or --categories. || --cluster-id ;; t=pid ;; Filter model-set specs compatible with this positive cluster ID; requires --id. || @rt || + delete ;; Delete a model deployment. ;; handle_delete || @msel|@yes|@dry || + draft-models ;; List catalog draft models for speculative decoding. ;; handle_draft_models ;; desc=List catalog draft models from /v2/draft-models for speculative decoding. Read-only GET query. || --search ;; ;; Server search filter over draft model names. || --algorithm ;; ;; Exact speculative decoding algorithm filter (for example eagle3 or mtp). || @rt || + file-get ;; Inspect one GPUStack model-file record by ID. ;; handle_file_get || @rid|@rt || + file-reset ;; Reset a failed or stalled model-file download. ;; handle_file_reset ;; desc=Reset a failed or stalled model-file download after checking that the file is not already ready. || @rid|@yes|@dry"
_T3 = "+ files ;; List GPUStack model-file records for local_path selection. ;; handle_files || --ready-only ;; act=bool ;; Show only files reported ready by GPUStack. || --search ;; ;; Server-side search filter over model-file records. || --worker-id ;; t=pid ;; Server-side filter for files recorded on one Worker. || --limit ;; t=int ;; Maximum number of model-file records to return in list output (default: 200). || --sort-by ;; ;; Comma-separated sort fields with optional leading '-' (e.g. source, -created_at). || @watch|@rt || + inspect ;; Read optional source metadata, not deployment compatibility. ;; handle_inspect ;; req=inspect_requires_settings || @mx! || --candidate-id || --local-path || @mx0 || --include-source-response ;; act=bool ;; Include the complete redacted Hugging Face or ModelScope response. || --probe-remote ;; act=bool ;; Read /v2/model-files to check server and Worker path evidence. || @rt || + list ;; List deployed models. ;; handle_list || --search || --state ;; ch=ready,not_ready,stopped ;; Filter by model readiness: ready, not_ready, or stopped. || --cluster-id ;; t=int || --backend || --categories ;; act=app ;; Filter by model category; repeatable. || --limit ;; t=int || --sort-by || @watch|@rt || + logs ;; Fetch model instance logs. ;; handle_logs || @msel || --instance-id ;; t=int || --worker-id ;; t=int || --container || --source ;; ;; Exact log source ID from log-options for distributed or multi-component logs. || @out --download-to ;; --output-file --save-to ;; download_to ;; Save the full current log stream or archive (.log or .zip) to a new private file. || --tail ;; t=int ;; Lines from the end of the log (defaults to 200 without --offset); -1 reads the whole log. || --offset ;; t=int || --limit ;; t=int ;; Maximum lines to return with --offset (1..10000, default 1000). || --previous ;; act=bool || --grep ;; ;; Keep only lines matching this regular expression. Filtering runs on the fetched sample and sends no extra request. || --grep-context ;; t=int def=0 ;; Include N lines before and after each match; requires --grep. || --follow -f ;; act=bool ;; Follow one fixed instance; emits NDJSON under --output json/jsonl or text under --pretty. || @rt"
_T4 = "+ my-models ;; List model routes accessible to the current caller or inspect one by ID. ;; handle_my_models ;; desc=List accessible model routes from /v2/my-models or read one route from /v2/my-models/{id}. Read-only GET query. || --state ;; ch=ready,not_ready,stopped ;; Filter accessible routes by readiness: ready, not_ready, or stopped. || --search ;; ;; Server search filter over accessible route names. || --categories ;; act=app ;; Filter accessible routes by category; repeatable. || --id ;; dest=route_id t=pid ;; Exact accessible route ID; cannot combine with --state, --search, --categories, --sort-by, or --watch. || --sort-by ;; ;; Comma-separated sort fields with optional leading '-' (e.g. name, -created_at). || @watch|@rt || + pd-modes ;; List PD disaggregation recipes or resolve a recipe for a deployment. ;; handle_pd_modes ;; desc=List built-in PD disaggregation recipes from /v2/pd-modes or resolve eligibility with --resolve via /v2/pd-modes/resolve. Read-only GET query. || --search ;; ;; Server search filter over built-in PD modes; cannot combine with --resolve. || --resolve ;; act=bool || --cluster-id ;; t=pid ;; Exact positive cluster ID for accelerator discovery; requires --resolve. || --backend ;; ;; Inference backend name (for example vllm or sglang); requires --resolve. || --vendor ;; ;; Explicit accelerator vendor filter (for example nvidia or ascend); requires --resolve. || @rt || + resolve ;; Resolve read-only model candidates. ;; handle_resolve ;; req=_resolve_req || query || --sources ;; ;; Comma-separated sources to inspect. Supported values: catalog,huggingface,modelscope. || @rt || + restart ;; Restart a model and verify its replacement readiness. ;; handle_restart ;; desc=Use the native Server restart when its POST is declared by OpenAPI. Submit once and verify that old instances were replaced and the route is ready; role groups also require matching generation digests. A response reporting no instances is a no-op, not a restart. Older Server schemas retain the replica workflow for ordinary models only. No fallback follows a sent write. || @msel|@yes|@dry || --wait-timeout --timeout ;; dest=wait_timeout t=float def=600.0 ;; Bounded readiness observation after submission; timeout does not undo restart. || --wait-interval ;; t=float def=5.0 ;; Polling interval while waiting. || @prog || @out --result-file ;; --output-file ;; result_file ;; Save a private restart receipt; never overwrite."
_T5 = "+ restore-plan ;; Generate a restoration plan; no remote write or inference. ;; handle_restore || --snapshot-file -f ;; dest=snapshot req=1 ;; Private 0600 configuration snapshot JSON file. || --plan-ttl ;; t=int def=900 ;; Plan lifetime in seconds (1 to 86400). || @out --save-to ;; --output-file ;; save_to ;; Private restoration plan path; omitted writes a timestamped file under the state directory. || @rt || + restore-verify ;; Verify a restore receipt with fresh observations and one restricted inference request; never apply a plan. ;; handle_restore_verify || @evid || @out --result-file ;; --output-file ;; result_file ;; Reserve a private JSON verification receipt; preserve failures too. || --rollout-file ;; ;; Completed rollout required for engine/replica changes on running models; no-op, provenance-only, and non-role replicas 0 -> N cold-start changes use fresh current-runtime evidence. || --wait-timeout --timeout ;; dest=wait_timeout t=float def=300.0 || --wait-interval ;; t=float def=2.0 || --smoke-timeout ;; t=float def=30.0 || --smoke-max-tokens ;; t=int def=32 || @mx || --api-key-stdin ;; act=bool || --api-key-file || @mx0|@prog || + scale ;; Update the desired replica count. ;; handle_scale || @msel|@yes|@dry || --replicas ;; req=1 t=int || @grp Wait for convergence || --wait ;; act=bool || --wait-timeout --timeout ;; dest=wait_timeout t=float def=300.0 || --wait-interval ;; t=float def=2.0 || @end || @prog || + smoke ;; Run one bounded inference request against a ready route. ;; handle_smoke || @route || --prompt ;; def=Reply~with~OK. || --max-tokens ;; t=int def=32 || --timeout ;; t=float def=30.0 || --max-response-bytes ;; t=pint ;; Per-response byte budget, also applied to each SSE line; omission keeps the default limits. || --stream ;; act=bool || @mx || --api-key-stdin ;; act=bool || --api-key-file || @mx0"
_T6 = "+ snapshot ;; Create a private configuration snapshot or inspect a saved one. ;; ;; req=N ;; sub=snapshot_action:1 || ++ create ;; Observe a deployment and save a private snapshot; no remote write. ;; handle_snapshot_create || @route 0 || --model-id --id ;; dest=model_id t=pid || @out --save-to ;; --output-file ;; save_to ;; Private snapshot path. Omit for a timestamped file under the state directory. || --benchmark-result ;; ;; Optional local benchmark file reference; association is checked before tuning. || @rt || ++ show ;; Validate and inspect an existing local snapshot without connecting. ;; handle_snapshot_show ;; req=0 || @mx! || snapshot_file ;; nargs=? def=SUP ;; Private snapshot file path; -f/--snapshot-file accepts the same value. || --snapshot-file -f ;; dest=snapshot_file ;; Private 0600 configuration snapshot JSON file. || @mx0 || + status ;; Show model status. ;; handle_status || @msel || @rt || + stop ;; Scale a model to zero replicas. ;; handle_stop || @msel|@yes|@dry || @grp Wait for shutdown || --wait ;; act=bool || --wait-timeout --timeout ;; dest=wait_timeout t=float def=300.0 || --wait-interval ;; t=float def=2.0 || @end || @prog || + wait ;; Wait for an existing model route to become ready. ;; handle_wait || @msel || --wait-timeout --timeout ;; dest=wait_timeout t=float def=300.0 || --wait-interval ;; t=float def=2.0 || @prog"
_TREE = " || ".join((_T1, _T2, _T3, _T4, _T5, _T6))

_U1 = "@grp Metadata and access || @grp Model source || @grp Replicas and placement || @grp Runtime settings ;; Success verifies saved settings; instance replacement and runtime verification are separate operations. || @mx || --backend-parameters-json ;; def=SUP ;; Replace backend parameters with a JSON string array or null. || --backend-parameter ;; dest=backend_parameters act=app def=SUP ;; Replace backend parameters with one value. Repeat this option for multiple values; use --backend-parameter=--flag for values that start with '--'. || @mx0 || --set-backend-parameter ;; dest=set_backend_parameters act=app def=SUP mv=ENTRY ;; Add or replace one backend parameter while preserving others; repeat for multiple entries and use --set-backend-parameter=--flag for values starting with '--'. || --remove-backend-parameter ;; dest=remove_backend_parameters act=app def=SUP mv=FLAG ;; Remove one backend parameter by flag name ('--flag') or exact entry ('--flag=VALUE'); repeat for multiple removals and use --remove-backend-parameter=--flag."
_U2 = "@grp Metadata and access || --new-name ;; dest=update_name def=SUP || --description ;; def=SUP || --categories-json ;; def=SUP ;; Replace categories with a JSON list or null. || --meta-json ;; def=SUP ;; Replace meta with a JSON object or null. || --generic-proxy ;; def=SUP || --native-anthropic-api ;; def=SUP || --access-policy ;; def=SUP || @grp Model source || --source ;; def=SUP || --huggingface-repo-id ;; def=SUP || --huggingface-filename ;; def=SUP || --model-scope-model-id ;; def=SUP || --model-scope-file-path ;; def=SUP || --local-path ;; def=SUP || @grp Replicas and placement || --replicas ;; def=SUP || --cluster-id ;; def=SUP || --placement-strategy ;; def=SUP ;; Placement strategy: binpack or spread. Omission preserves the existing value. || --distributed-across-workers --distributed-inference-across-workers ;; dest=distributed_inference_across_workers def=SUP ;; Distribute inference across Workers: true, false, or null to clear. New deployments also accept auto. || --worker-selector-json ;; def=SUP ;; Replace worker_selector with a JSON object or null. || --gpu-selector-json ;; def=SUP ;; Replace gpu_selector with a JSON object or null. || --gpu-type-selector-json ;; def=SUP ;; Replace gpu_type_selector with a JSON object or null. || --distributable ;; def=SUP || --scaling-schedule-json ;; def=SUP ;; Replace scaling_schedule with a JSON object or null. || @grp Runtime settings || --cpu-offloading ;; def=SUP || --backend ;; def=SUP || --backend-version ;; def=SUP || --env-json ;; def=SUP ;; Replace env with a JSON object or null. || --set-env ;; dest=set_env act=app def=SUP mv=KEY=VALUE ;; Set one environment variable as KEY=VALUE while preserving others; repeat for multiple keys. || --unset-env ;; dest=unset_env act=app def=SUP mv=KEY ;; Remove one environment variable by KEY while preserving others; repeat for multiple keys. || --image-name ;; def=SUP || --run-command ;; def=SUP || --restart-on-error ;; def=SUP || --extended-kv-cache-json ;; def=SUP ;; Replace extended_kv_cache with a JSON object or null. || --speculative-config-json ;; def=SUP ;; Replace speculative_config with a JSON object or null. || --revision-history-limit ;; def=SUP || --lora-list-json ;; def=SUP ;; Replace lora_list with a JSON list or null."
_U3 = "@grp Patch input ;; Use a sparse JSON object for multiple fields; omission preserves a field and explicit null clears a nullable field. || @mx || --patch-json ;; def=SUP ;; Apply a sparse JSON object patch for fields supported by GPUStack. || --patch-file -f ;; def=SUP ;; Apply a sparse JSON or YAML object patch read from PATH, or '-' for stdin. || @mx0"
_UM_OPTS = " || ".join((_U1, _U2, _U3))
_UPD_TAIL = "@grp Wait for readiness ;; Optional readiness polling after saving; settings requiring restart still need models restart. || --wait ;; act=bool || --wait-timeout --timeout ;; dest=wait_timeout t=float def=300.0 || --wait-interval ;; t=float def=2.0 || @end || @prog"

_LOG_FM = "previous_follow_incompatible::--previous cannot be combined with --follow; GPUStack Server does not support live-following previous container logs.||conflicting_log_range_options::--offset and --limit cannot be combined with --follow.||grep_follow_incompatible::--grep applies to one fetched sample; it cannot be combined with --follow."
_BM_P = "observing runtime:observing|measuring runtime:measuring|verifying post-trial:post-trial|inspecting:inspecting|warmup:warmup|benchmarking:benchmarking|verifying:verifying"
_BM_PAIRS = tuple(x.split(":") for x in _BM_P.split("|"))


def _sym(name: str, mod: str) -> Any:
    return _h.resolve_symbol(globals()[name], f"..{mod}", name)


def candidate_source(cid: str | None) -> str | None:
    return cid.split(":", 1)[0].strip() or None if cid and ":" in cid else None


def inspect_requires_settings(a: Namespace) -> bool:
    c = candidate_source(getattr(a, "candidate_id", None)) == "catalog"
    return c or bool(getattr(a, "probe_remote", False))


def _resolve_req(a: Namespace) -> bool:
    srcs = _h.imp("models.model_resolution").parse_resolve_sources(a.sources)
    return "catalog" in srcs


add_selector = _h.add_selector


def register_model_update_options(parser: ArgumentParser) -> None:
    """Register mutable model update options without importing HTTP modules."""
    _h.add_opts(parser, _UM_OPTS)


def register_models_subcommands(ch: Any, *, parents: tuple) -> None:
    _h.reg_tree(ch, _TREE, globals(), parents=parents)
    h = "Update explicit settings on an existing model."
    u = "%(prog)s (ID_OR_NAME | --id ID | --name NAME | --route ROUTE) [OPTIONS]"
    kw = {"handler": handle_update, "usage": u, "opts": "@msel|@yes|@dry"}
    upd = _h.add_sub(ch, "update", h, parents=parents, **kw)
    register_model_update_options(upd)
    _h.add_opts(upd, _UPD_TAIL)
    _rollouts.register(ch, parents=parents)


def register(sp: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    u, fn = "%(prog)s [OPTIONS]\n       %(prog)s COMMAND ...", handle_interactive
    h = "Discover model sources, manage deployments and verify inference."
    kw = {"handler": fn, "usage": u, "requires_settings": lambda _: True}
    p = _h.add_sub(sp, "models", h, parents=parents, **kw)
    sub = p.add_subparsers(dest="subcommand", prog=p.prog)
    register_models_subcommands(sub, parents=parents)


def _selector(a: Namespace) -> Any:
    mo = _h.imp("models.model_observation")
    return mo.ModelSelector(**_h.pick(a, "model_id name route"))


def _add_runtime_identity(res: dict[str, Any], ctx: Any) -> None:
    ident = res.get("identity")
    if not isinstance(ident, dict) or ctx.settings is None:
        return
    if u := ctx.settings.gpustack_url:
        ident["server_url"] = _h.imp("core.value_utils").derive_public_server_base(u)
    if (oid := ctx.settings.gpustack_organization_id) is not None:
        ident.setdefault("requested_organization_id", str(oid))
        ident.setdefault("organization_id", str(oid))


def _wp(a: Namespace, ctx: Any, lbl: str = "wait") -> Any:
    cls = _sym("WaitProgress", "models.model_observation")
    id_d = _h.imp("core.context").environment_identity(ctx.settings)
    p = getattr(a, "progress", None)
    return cls(p, pretty=ctx.pretty, identity=id_d, label=lbl)


def validate_snapshot_create_arguments(a: Namespace) -> None:
    if not a.route and a.model_id is None:
        _h.fail("A", "Specify ROUTE, --route, or --model-id.")


def _bm_sampling_controls(a: Namespace) -> dict[str, Any]:
    bm = _h.imp("inference.benchmark")
    return bm.validate_sampling_controls(
        **_h.pick(a, "temperature top_p seed extra_body_json")
    )


def _bm_cache_policy(a: Namespace) -> str:
    return _h.imp("inference.benchmark").resolve_cache_policy(
        cache_policy=a.cache_policy, cache_buster=a.cache_buster
    )


def _bm_compare_to(a: Namespace, *, expect_trials: bool) -> None:
    if a.compare_to is not None:
        _h.imp("inference.benchmark").load_baseline_report(
            a.compare_to, expect_trials=expect_trials
        )


def validate_benchmark_arguments(a: Namespace) -> None:
    if a.prompts_file == "-" and a.api_key_stdin:
        m = "Cannot read both --prompts-file '-' and --api-key-stdin from standard input."
        _h.fail("A", m, "conflicting_stdin_inputs")
    ev = a.snapshot_file or a.runtime_plan_file or a.runtime_receipt_file
    ar, ro = a.apply_result_file, a.rollout_file
    checks: tuple[tuple[bool, str, str | None, str], ...] = (
        (
            bool(a.allow_sample_failures and not ev),
            "V",
            None,
            "--allow-sample-failures requires runtime evidence and repeated trials.",
        ),
        (
            bool(a.runtime_receipt_file and ar),
            "A",
            None,
            "--runtime-receipt-file cannot be combined with --apply-result-file.",
        ),
        (
            bool(a.runtime_plan_file) != bool(ar),
            "V",
            None,
            "A runtime plan requires its apply receipt; provide both --runtime-plan-file and --apply-result-file.",
        ),
        (
            bool(a.snapshot_file and ro),
            "V",
            None,
            "A snapshot takes no rollout; omit --rollout-file when using --snapshot-file.",
        ),
        (
            bool(ev and not 2 <= a.trials <= 10),
            "V",
            "trials_count_required",
            "Runtime-attributed measurement requires an explicit --trials count from 2 to 10; no requests were sent.",
        ),
        (
            bool(not ev and a.trials != 1),
            "V",
            None,
            "--trials requires --snapshot-file, --runtime-plan-file with its receipt, or --runtime-receipt-file.",
        ),
        (
            bool(not ev and ro),
            "V",
            None,
            "--rollout-file requires --runtime-plan-file with --apply-result-file, or --runtime-receipt-file.",
        ),
        (
            bool(not a.route and not ev),
            "A",
            None,
            "Specify ROUTE or --route for route-only measurement; runtime evidence can supply the route.",
        ),
    )
    for bad, kind, reason, message in checks:
        if bad:
            _h.fail(kind, message, reason)
    _bm_sampling_controls(a)
    _bm_cache_policy(a)
    _bm_compare_to(a, expect_trials=bool(ev))


def _bm_phase(msg: str) -> str:
    low, pfx = msg.strip().lower(), ""
    if low.startswith("trial ") and ":" in low:
        tp, _, rest = low.partition(":")
        if len(toks := tp.split()) > 1 and (tk := toks[1].split("/")[0]).isdigit():
            pfx, low = f"trial-{tk}-", rest.strip()
    for k, lbl in _BM_PAIRS:
        if low.startswith(k):
            return f"{pfx}{lbl}"
    return pfx + ("-".join(low.split()[:2]).strip(":") or "running")


def handle_interactive(a: Namespace, ctx: Any) -> dict | None:
    if not sys.stdin.isatty() or getattr(a, "no_input", False):
        return handle_list(a, ctx)
    cx, s = _h.imp("core.context"), ctx.settings
    kw = {"stdin": sys.stdin, "stderr": sys.stderr}
    kw["management_base_url"] = _h.url_of(ctx)
    kw["environment"] = cx.environment_identity(s)
    kw["command_prefix"] = cx.follow_up_prefix(a, s)
    fn = _h.imp("models.model_management").observe_interactively
    res, w = fn(_h.client_of(ctx), **kw)
    _add_runtime_identity(res, ctx)
    m = f"Observed {res['task']} for model ID {res['selection']['model_id']}."
    return _h.ok(m, res, w)


def handle_list(a: Namespace, ctx: Any) -> dict | None:
    wt, mo = _h.watch(a, ctx), _h.imp("models.model_observation")
    rsb, af = getattr(a, "sort_by", None), mo.MODEL_SORTABLE_FIELDS
    sb = _ci.validate_sort_by(rsb, allowed_fields=af, resource_label="models")
    c, kw = _h.client_of(ctx), _h.pick(a, "search state cluster_id backend categories")
    kw |= {"limit": getattr(a, "limit", None), "sort_by": sb}
    if wt:
        return _h.watch(a, ctx, c, mo.watch_models, kw)
    res, w = mo.list_deployed_models(c, **kw)
    return _h.ok(f"Listed {res['count']} deployed model(s).", res, w)


def handle_status(a: Namespace, ctx: Any) -> dict:
    fn = _sym("get_model_status", "models.model_observation")
    res, w = fn(_h.client_of(ctx), selector=_selector(a))
    _add_runtime_identity(res, ctx)
    m = res["model"]
    rep = f"{m.get('ready_replicas')}/{m.get('replicas')} ready replicas"
    msg = f"Model {_h.scr(m['name'])} is {res['lifecycle_state']} ({rep})."
    return _h.ok(msg, res, w)


def validate_log_args(a: Namespace, following: bool) -> tuple[str | None, str | None]:
    """Validate models logs flag combinations."""
    ml = _h.imp("models.model_logs")
    vld = _sym("validate_log_download_options", "models.model_logs")
    lkw = _h.pick(a, "source worker_id previous grep grep_context offset limit tail")
    lkw |= {"container_name": a.container, "follow": following}
    if (dl := getattr(a, "download_to", None)) is not None:
        return vld(download_to=dl, **lkw)
    if not following:
        res = vld(download_to=None, **lkw)
        ml.validate_grep(a.grep, a.grep_context)
        return res
    rng = a.offset is not None or a.limit is not None
    cs = (a.previous, rng, a.grep is not None or a.grep_context)
    for cond, entry in zip(cs, _LOG_FM.split("||"), strict=True):
        if cond:
            rsn, _, msg = entry.partition("::")
            _h.fail("A", msg, rsn)
    try:
        _, nsrc = vld(download_to=None, **lkw)
        _ci.validate_log_tail(200 if a.tail is None else a.tail)
    except _e.ValidationError as e:
        _h.fail("A", e.message, details=e.details)
    return None, nsrc


def handle_logs(a: Namespace, ctx: Any) -> dict | None:
    ml = _h.imp("models.model_logs")
    dl, nsrc = validate_log_args(a, bool(a.follow))
    c, kw = _h.client_of(ctx), _h.pick(a, "instance_id worker_id previous")
    kw |= {"selector": _selector(a), "container_name": a.container, "source": nsrc}
    dl_path = None
    if a.download_to is not None:
        if dl is None:
            m = "Log download destination path is required."
            _h.fail("V", m, "invalid_download_path")
        fn = _sym("download_model_logs", "models.model_logs")
        dkw = (
            kw
            | _h.pick(a, "grep grep_context follow offset limit tail")
            | {"download_to": dl}
        )
        res, w = fn(c, **dkw)
        dl_path = res["download"]["saved_to"]
    elif a.follow:
        fl = _sym("follow_model_logs", "models.model_logs")
        try:
            fl(c, events=a.log_events, tail=200 if a.tail is None else a.tail, **kw)
        except KeyboardInterrupt as exc:
            d = {"identity": a.log_events.identity}
            m = "Log following was interrupted; the deployment was not changed."
            _h.fail("U", m, "log_follow_interrupted", details=d, exc=exc)
        return None
    else:
        fn = _sym("get_model_logs", "models.model_logs")
        res, w = fn(c, **_h.pick(a, "tail offset limit"), **kw)
        if a.grep is not None or a.grep_context:
            ml.validate_grep(a.grep, a.grep_context)
            lg = res["logs"]
            ft = ml.filter_log_text(lg["text"], pattern=a.grep, context=a.grep_context)
            lg |= {"unfiltered_line_count": lg["line_count"], "text": ft["text"]}
            lg["line_count"], res["log_filter"] = ft["selected_line_count"], ft
            if isinstance(ana := res.get("analysis"), dict) and ana:
                nt = "Analysis covers the whole fetched sample, not only the lines the filter kept."
                tl = ft["total_line_count"]
                ana["scope"] = {"basis": "unfiltered_sample", "total_line_count": tl}
                ana["scope"]["note"] = nt
    mn, ins = _h.scr(res["model"]["name"]), _h.scr(res["selected_instance"]["name"])
    m = f"Fetched logs for model {mn} instance {ins}."
    if dl_path is not None:
        m = f"Downloaded logs for model {mn} instance {ins} to {_h.scr(dl_path)}."
    _add_runtime_identity(res, ctx)
    return _h.ok(m, res, w)


def _wait_ready(
    a: Namespace,
    ctx: Any,
    c: Any,
    model: dict,
    route: Any,
    *,
    timeout_seconds: float | None = None,
) -> tuple:
    wf = _sym("wait_for_existing_model_readiness", "deploy.deployment_readiness")
    rm = _h.imp("resources.route_management")
    erid = rm.resolve_route_identity(c, route)[0]["id"] if route else None
    with _wp(a, ctx, "wait") as prog:
        kw = _h.pick(a, "wait_timeout:timeout_seconds wait_interval:interval_seconds")
        if timeout_seconds is not None:
            kw["timeout_seconds"] = timeout_seconds
        kw |= {"initial_model": model, "default_route_name": route}
        kw |= {"expected_route_id": erid, "progress_callback": prog}
        return wf(c, **kw)


def _wait_guard(a: Namespace) -> None:
    _h.imp("core.read_deadline").validate_read_deadline_runtime()
    dr = _h.imp("deploy.deployment_readiness")
    wt, wi = a.wait_timeout, a.wait_interval
    dr.validate_wait_options(wait_timeout_seconds=wt, wait_interval_seconds=wi)


def handle_wait(a: Namespace, ctx: Any) -> dict:
    _wait_guard(a)
    sel, c = _selector(a), _h.client_of(ctx)
    try:
        model, sw = _sym("resolve_model_selector", "models.model_observation")(c, sel)
        res, ww = _wait_ready(a, ctx, c, model, sel.route)
    except KeyboardInterrupt as exc:
        sf, sv = ("--name", sel.name) if sel.name else ("--route", sel.route or "")
        if sel.model_id is not None:
            sf, sv = "--id", str(sel.model_id)
        seld = {"id": sel.model_id, "name": sel.name, "route": sel.route}
        cmds = [f"gpustackctl models {s} {sf} {sv}" for s in ("status", "logs")]
        det = {"selector": seld, "suggested_commands": cmds}
        m = "Model readiness wait was interrupted; the deployment was not changed."
        _h.fail("U", m, "wait_interrupted", details=det, exc=exc)
    _add_runtime_identity(res, ctx)
    nm = _h.scr(res["model"].get("name") or res["model"].get("id"))
    return _h.ok(f"Model {nm} is ready.", res, [*sw, *ww])


def _key(a: Namespace, ctx: Any = None) -> tuple[str, str]:
    fn = _sym("load_inference_key", "inference.inference_smoke")
    st = getattr(ctx, "settings", None)
    pkf = getattr(st, "gpustack_inference_api_key_file", None)
    return fn(use_stdin=a.api_key_stdin, key_file=a.api_key_file, profile_key_file=pkf)


def handle_smoke(a: Namespace, ctx: Any) -> dict:
    key, ksrc = _key(a, ctx)
    fs = "prompt max_tokens stream max_response_bytes timeout:timeout_seconds"
    kw = _h.pick(a, fs) | {"management_base_url": _h.url_of(ctx), "api_key": key}
    kw["route_name"] = a.route
    fn = _h.imp("inference.inference_smoke").run_inference_smoke
    res, w = fn(_h.client_of(ctx), **kw)
    res["credential_source"] = ksrc
    return _h.ok(f"Inference smoke succeeded for route {_h.scr(a.route)}.", res, w)


def handle_benchmark(a: Namespace, ctx: Any) -> dict:
    rec = _h.imp("runtime.operation_records")
    if a.result_file and Path(a.result_file).expanduser().exists():
        m = "Benchmark result already exists; choose a new result path."
        _h.fail("V", m, "result_exists")
    with rec.reserve_result_file(a.result_file, create_parents=True) as stream:
        try:
            pl = _run_benchmark_command(a, ctx)
        except _e.CLIError as exc:
            if exc.data:
                try:
                    ev, ws = exc.data, exc.warnings
                    rec.write_result_document(stream, ev, evidence=ev, warnings=ws)
                except _e.CLIError as se:
                    exc.details["result_file_error"] = se.details
            else:
                rq = exc.details.get("request_count")
                un = exc.details.get("remote_consumption_unknown", False)
                if stream is not None and not stream.replaced and not rq and not un:
                    with suppress(OSError):
                        os.unlink(stream.path)
            raise
        rep = pl["data"]
        rec.write_result_document(stream, rep, evidence=rep, warnings=pl["warnings"])
    if a.result_file:
        rep["result_file"] = str(Path(a.result_file).expanduser())
    return pl


def _bm_err(msg: str, res: Any, w: Any, cd: str, ec: ExitCode, det: dict) -> NoReturn:
    kw = {"code": cd, "message": msg, "exit_code": ec, "details": det}
    raise _e.CLIError(**kw, data=res, warnings=w)


def _run_benchmark_command(a: Namespace, ctx: Any) -> dict:
    sc = _bm_sampling_controls(a)
    cp = _bm_cache_policy(a)
    has_ev = bool(a.snapshot_file or a.runtime_plan_file or a.runtime_receipt_file)
    url = _h.url_of(ctx)
    if has_ev:
        lv = _sym("load_verification_record", "runtime.operation_records")
        lp = _sym("load_plan_and_receipt", "runtime.operation_records")
        fn, pkw = _sym("run_trials", "inference.benchmark"), {"require_private": True}
        snap = lv(a.snapshot_file, **pkw) if a.snapshot_file else None
        ep = _h.imp("deploy.planner.contracts").extract_plan_document
        er = _h.imp("runtime.operation_records").extract_apply_receipt
        plan = ep(lv(a.runtime_plan_file, **pkw)) if a.runtime_plan_file else None
        rcpt = er(lv(a.apply_result_file, **pkw)) if a.apply_result_file else None
        if a.runtime_receipt_file:
            plan, rcpt = lp(None, None, linked_receipt_file=a.runtime_receipt_file)
        if (rname := a.route) is None:
            if snap is not None:
                _h.imp("models.configuration_snapshot").validate_snapshot(snap)
            id_k = "identity" if snap is not None else "target_identity"
            ident = (snap if snap is not None else plan).get(id_k)
            if not isinstance(ident, dict):
                _h.fail("V", "Runtime evidence is missing its route identity.")
            rname = ident.get("effective_name") or ident.get("route_name")
            if not isinstance(rname, str) or not rname:
                _h.fail("V", "Runtime evidence is missing its route name.")
        xfs = "rollout_file trials trial_seconds allow_sample_failures"
        xkw = _h.pick(a, xfs) | {"snapshot": snap, "plan": plan}
        xkw |= {"receipt": rcpt, "route_name": rname}
    else:
        fn = _sym("run_benchmark", "inference.benchmark")
        xkw = {"route_name": a.route, "stop_event": threading.Event()}
    prompts, dig = _h.imp("inference.benchmark").load_prompts_file(a.prompts_file)
    key, ksrc = _key(a, ctx)
    with _wp(a, ctx, "benchmark") as prog:
        fs = "iterations concurrency warmup max_tokens max_response_bytes timeout:timeout_seconds max_duration:max_duration_seconds"
        kw = _h.pick(a, fs) | {"management_base_url": url, "api_key": key}
        kw |= {"prompts": prompts, "dataset_digest": dig, "cache_policy": cp}
        kw |= _h.pick(a, "temperature top_p seed compare_to", nn=True)
        if sc["extra_body"] is not None:
            kw["extra_body"] = sc["extra_body"]
        cb_kw: dict[str, Any] = {}
        with suppress(TypeError, ValueError):
            if "on_progress" in inspect.signature(fn).parameters:
                st = perf_counter()

                def _cb(m: str) -> None:
                    el = perf_counter() - st
                    prog({"phase": _bm_phase(m), "elapsed_seconds": el, "message": m})

                cb_kw["on_progress"] = _cb
        res, w = fn(_h.client_of(ctx), **kw, **xkw, **cb_kw)
    if has_ev:
        if not res["trial_success"]:
            if a.require_success:
                d = {"reason": "sample_failures", "report_available": True}
                m = "Measurement is complete but contains failed samples."
                _bm_err(m, res, w, "benchmark_failed", ExitCode.API_ERROR, d)
            wm = "Measurement is valid; failed requests still count against business objectives."
            w.append({"code": "measurement_contains_failures", "message": wm})
        m = "Repeated trials completed; attribution is not a performance improvement claim."
        return _h.ok(m, res, w)
    u = _h.imp("core.value_utils").derive_public_server_base(url)
    oid = ctx.settings.gpustack_organization_id
    res["credential_source"] = ksrc
    res["environment"] = {"server_url": u, "requested_organization_id": oid}
    cnt, rsn = res["counts"], res["termination_reason"]
    msg = f"Benchmark {res['run_status']} for route {_h.scr(a.route)}: {cnt['succeeded']}/{cnt['planned']} measurements succeeded."
    bad = res["run_status"] in {"aborted", "failed"}
    if bad or (a.require_success and not res["benchmark_success"]):
        ui = rsn in {"user_interrupted", "deadline_exceeded"}
        rsn_d = rsn if rsn != "completed" else "sample_failures"
        det = {"reason": rsn_d, "report_available": True, "counts": cnt}
        det |= {"require_success": a.require_success, "run_status": res["run_status"]}
        det["termination_reason"] = rsn
        det["sample_errors"] = (res.get("errors") or [])[:3]
        cd = "benchmark_incomplete" if ui else "benchmark_failed"
        ec = ExitCode.USER_ACTION_REQUIRED if ui else ExitCode.API_ERROR
        _bm_err(msg, res, w, cd, ec, det)
    if not res["benchmark_success"]:
        wm = "Report contains failed samples; use --require-success for a strict gate."
        w.append({"code": "benchmark_sample_failures", "message": wm})
    return _h.ok(msg, res, w)


_MM_T = "scale|scale_model|model_after|scaling model {nm} to replicas={rp}|Saved desired replicas={rp} for model {nm}; instance convergence is not verified. ;; stop|stop_model|model_after|stopping model {nm}|Saved replicas=0 for model {nm}; instance shutdown and memory release are not verified. ;; delete|delete_model|model|deleting model {nm}|Deleted model {nm}."


def _build_mm(row: str) -> Any:
    nm, fn, rk, dw, om = row.split("|")

    def _hnd(a: Namespace, ctx: Any) -> dict:
        ex: dict[str, Any] = {"replicas": a.replicas} if nm == "scale" else {}
        dry = bool(getattr(a, "dry_run", False))
        wait_req = nm in {"scale", "stop"} and bool(getattr(a, "wait", False))
        if dry and wait_req:
            m_dw = "--dry-run cannot be combined with --wait; no write is submitted."
            det_dw = {"request_outcome": "not_sent"}
            _h.fail("A", m_dw, "dry_run_conflicts_with_wait", details=det_dw)
        if wait_req:
            _wait_guard(a)
        f = getattr(_h.imp("models.model_management"), fn)
        if wait_req:
            with _wp(a, ctx, nm) as prog:
                ex |= {
                    "wait": True,
                    "wait_timeout_seconds": a.wait_timeout,
                    "wait_interval_seconds": a.wait_interval,
                    "progress_callback": prog,
                }
                res, w = f(_h.client_of(ctx), selector=_selector(a), dry_run=dry, **ex)
        else:
            res, w = f(_h.client_of(ctx), selector=_selector(a), dry_run=dry, **ex)
        sn, rp = _h.scr(res[rk]["name"]), str(res[rk].get("replicas", ""))
        sm = _h.scr(res.get("summary")) if nm == "delete" else ""
        m = _h.dry_msg(dw) if dry else sm or om
        if wait_req:
            if nm == "stop" or (nm == "scale" and a.replicas == 0):
                m = f"Stopped model {sn} and observed all instances stopped."
            else:
                m = f"Scaled model {sn} to replicas={rp} and observed readiness."
        elif dry or not sm:
            m = m.replace("{nm}", sn).replace("{rp}", rp)
        return _h.ok(m, res, w)

    return _hnd


for _mr in _MM_T.split(" ;; "):
    globals()[f"handle_{_mr.split('|', 1)[0]}"] = _build_mm(_mr)


def _wait_err(cls: type, m: str, det: dict, res: dict, w: list, exc=None) -> NoReturn:
    e = cls(m, details=det)
    e.data, e.warnings = res, list(w)
    raise e from exc


def handle_update(a: Namespace, ctx: Any) -> dict:
    dry, wait_req = bool(getattr(a, "dry_run", False)), bool(getattr(a, "wait", False))
    if dry and wait_req:
        m = "--dry-run cannot be combined with --wait; no write is submitted."
        det = {"request_outcome": "not_sent"}
        _h.fail("V", m, "dry_run_conflicts_with_wait", details=det)
    req = _h.imp("models.model_update_payload").build_model_update_request(a)
    if wait_req:
        _wait_guard(a)
        rep = req.all_values().get("replicas")
        if rep == 0 and not isinstance(rep, bool):
            m = "Cannot wait for readiness when desired replicas is 0."
            _h.fail("V", m, "wait_requires_positive_replicas")
    c, sel = _h.client_of(ctx), _selector(a)
    fn = _h.imp("models.model_management").update_model
    res, w = fn(c, selector=sel, request=req, dry_run=dry)
    if wait_req:
        wd, ww = _wait_for_updated_model(a, ctx, c, sel, res, w)
        w, res["wait"] = [*w, *ww], {"requested": True, "ready": True, "readiness": wd}
    cs, raw_d = res.get("change_summary"), ", ".join(res["changed_fields"])
    if cs is not None:
        raw_d = _h.imp("core.value_utils").describe_update_changes(cs)
    desc, mn = _h.scr(raw_d), _h.scr(res["model_after"]["name"])
    if dry:
        return _h.ok(_h.dry_msg(f"model {mn}"), res, w)
    if res.get("phase") == "no_changes":
        m = f"No changes required for model {mn} ({desc})."
        if wait_req:
            m = f"No changes required for model {mn} ({desc}); observed readiness."
        return _h.ok(m, res, w)
    m = f"Updated model {mn} ({desc})."
    if wait_req:
        m = f"Updated model {mn} ({desc}) and observed readiness; runtime activation is not verified."
    return _h.ok(m, res, w)


def _wait_read_timeout(mid: int, timeout_seconds: float) -> _e.WaitTimeoutError:
    det = {
        "reason": "readiness_read_timeout",
        "phase": "preflight",
        "model_id": mid,
        "complete": False,
        "wait_timeout_seconds": timeout_seconds,
        "suggested_commands": [f"gpustackctl models wait --id {mid}"],
    }
    msg = "Timed out reading the model before readiness observation; the deployment was not cancelled."
    return _e.WaitTimeoutError(msg, details=det)


def _refresh_wait_model(
    c: Any, model: Any, timeout_seconds: float
) -> tuple[Any, float | None]:
    if (
        isinstance(model, Mapping)
        and "roles" in model
        and "state" in model
        and (not model["roles"] or "role_status" in model)
    ):
        return model, None
    mo = _h.imp("models.model_observation")
    mid = mo.required_int(model, "id", "model")
    rd = _h.imp("core.read_deadline")
    dr = _h.imp("deploy.deployment_readiness")
    ad = _h.imp("clients.gpustack_adapter").adapt_client(c)
    st = monotonic()
    budget = timeout_seconds or dr.SINGLE_OBSERVATION_TIMEOUT_SECONDS
    try:
        raw = rd.bounded_read(
            budget, lambda: ad.get_item_json("models", mid, resource_name="model")
        )
    except rd.ReadDeadlineExpired:
        raise _wait_read_timeout(mid, timeout_seconds) from None
    if timeout_seconds <= 0:
        return raw, None
    rem = timeout_seconds - (monotonic() - st)
    if rem <= 0:
        raise _wait_read_timeout(mid, timeout_seconds)
    return raw, rem


def _wait_for_updated_model(a, ctx, c, sel, res, w) -> tuple[dict, list]:
    ar = res["model_after"].get("replicas")
    written = res.get("phase") != "no_changes"
    outcome = res.get("request_outcome") or ("succeeded" if written else "not_sent")
    ok_w = {"request_outcome": outcome, "write_performed": written}
    if not isinstance(ar, int) or isinstance(ar, bool) or ar <= 0:
        d = ok_w | {"reason": "wait_requires_positive_replicas"}
        m = "Cannot wait for readiness when desired replicas is 0."
        _wait_err(_e.ValidationError, m, d, res, w)
    try:
        wait_model, rem_to = _refresh_wait_model(c, res["model_after"], a.wait_timeout)
        return _wait_ready(a, ctx, c, wait_model, sel.route, timeout_seconds=rem_to)
    except KeyboardInterrupt as exc:
        mid = res["model_after"].get("id")
        det = ok_w | {"reason": "wait_interrupted", "phase": "readiness"}
        if mid is not None:
            cmds = [f"gpustackctl models {s} --id {mid}" for s in ("status", "wait")]
            det |= {"model_id": mid, "suggested_commands": cmds}
        m = (
            "Model update succeeded, but readiness wait was interrupted."
            if written
            else "No model update was written, and readiness wait was interrupted."
        )
        wres = {**res, "wait": {"requested": True, "ready": False}}
        _wait_err(_e.UserActionRequiredError, m, det, wres, w, exc)
    except _e.CLIError as exc:
        exc.data = {**res, "wait": {"requested": True, "ready": False}}
        if "phase" in exc.details and exc.details["phase"] != "readiness":
            exc.details["readiness_phase"] = exc.details["phase"]
        exc.details |= ok_w | {"phase": "readiness"}
        if w:
            exc.warnings = [*w, *exc.warnings]
        raise


def handle_restart(a: Namespace, ctx: Any) -> dict:
    dry = bool(getattr(a, "dry_run", False))

    def _run() -> dict[str, Any]:
        _wait_guard(a)
        rf, c = _sym("restart_model", "models.model_management"), _h.client_of(ctx)
        fs = "wait_timeout:wait_timeout_seconds wait_interval:wait_interval_seconds"
        kw = {"selector": _selector(a)} | _h.pick(a, fs)
        if dry:
            data, w = rf(c, **kw, progress_callback=None, dry_run=True)
        else:
            with _wp(a, ctx, "restart") as prog:
                data, w = rf(c, **kw, progress_callback=prog)
        rst = data["restart"]
        nm = _h.scr(rst.get("model_name") or rst.get("model_id"))
        if dry:
            m = _h.dry_msg(f"restarting model {nm}")
        elif rst.get("mode") == "native":
            m = f"Server reported no instances to restart for model {nm}; no restart performed."
            if rst["response"]["restarted"]:
                m = f"Restarted model {nm} and verified replacement readiness."
        else:
            rmn = _h.scr(rst["resumed"]["model_after"]["name"])
            m = f"Restarted model {rmn} to replicas={rst['previous_replicas']} and observed readiness."
        return _h.ok(m, data, w)

    return _h.with_res(None if dry else getattr(a, "result_file", None), _run)


def handle_inspect(a: Namespace, ctx: Any) -> dict:
    need = candidate_source(a.candidate_id) == "catalog" or a.probe_remote
    c = _h.client_of(ctx) if need else None
    kw = _h.pick(a, "candidate_id local_path include_source_response probe_remote")
    prof, w = _h.imp("models.model_inspection").inspect_model_profile(c, **kw)
    m = f"Inspected model reference {_h.scr(prof.get('candidate_id') or prof.get('model_id'))}."
    return _h.ok(m, prof, w)


def handle_resolve(a: Namespace, ctx: Any) -> dict:
    mr = _h.imp("models.model_resolution")
    srcs = mr.parse_resolve_sources(a.sources)
    c = _h.client_of(ctx) if "catalog" in srcs else None
    kw = {"query": a.query, "sources": srcs, "explicit_sources": a.sources is not None}
    res, w = mr.resolve_model_candidates(c, **kw)
    cnt, q = len(res["candidates"]), _h.scr(res["query"])
    m = f"No model candidates found for {q}."
    if cnt:
        m = f"Resolved {cnt} model candidate(s) for {q}."
    return _h.ok(m, res, w)


def handle_catalog(a: Namespace, ctx: Any) -> dict:
    md = _h.imp("models.model_discovery")
    kw = _h.pick(a, "model_set_id cluster_id search categories")
    md.validate_catalog_options(**kw)
    res = md.discover_catalog(_h.client_of(ctx), **kw)
    mid = kw["model_set_id"]
    m = f"Listed {res['count']} catalog model set(s)."
    if mid is not None:
        tail = f" on cluster {cid}." if (cid := kw["cluster_id"]) is not None else "."
        m = f"Listed {res['count']} model spec(s) for catalog model set {mid}{tail}"
    return _h.ok(m, res)


def handle_pd_modes(a: Namespace, ctx: Any) -> dict:
    md = _h.imp("models.model_discovery")
    kw = _h.pick(a, "search cluster_id backend vendor")
    kw["resolve"] = bool(getattr(a, "resolve", False))
    md.validate_pd_modes_options(**kw)
    res = md.discover_pd_modes(_h.client_of(ctx), **kw)
    if kw["resolve"]:
        mode = (res.get("resolution") or {}).get("mode")
        m = "No single PD mode was resolved; inspect resolution options."
        return _h.ok(f"Resolved PD mode {mode}." if mode else m, res)
    return _h.ok(f"Listed {res['count']} PD mode(s).", res)


def handle_draft_models(a: Namespace, ctx: Any) -> dict:
    md, kw = _h.imp("models.model_discovery"), _h.pick(a, "search algorithm")
    res = md.discover_draft_models(_h.client_of(ctx), **kw)
    return _h.ok(f"Listed {res['count']} catalog draft model(s).", res)


def handle_my_models(a: Namespace, ctx: Any) -> dict | None:
    wt, md = _h.watch(a, ctx), _h.imp("models.model_discovery")
    kw = _h.pick(a, "route_id state search categories")
    rsb = getattr(a, "sort_by", None)
    md.validate_my_models_options(**kw, sort_by=rsb, watch=wt)
    af, val = md.MY_MODELS_SORTABLE_FIELDS, _ci.validate_sort_by
    sb = val(rsb, allowed_fields=af, resource_label="accessible model routes")
    c = _h.client_of(ctx)
    if wt:
        wkw = {k: v for k, v in kw.items() if k != "route_id"} | {"sort_by": sb}
        return _h.watch(a, ctx, c, md.watch_my_models, wkw)
    res = md.discover_my_models(c, **kw, sort_by=sb)
    if (rid := kw["route_id"]) is not None:
        m = f"Fetched accessible model route {_h.scr((res.get('resource') or {}).get('name') or rid)}."
        return _h.ok(m, res)
    return _h.ok(f"Listed {res['count']} accessible model route(s).", res)


def handle_files(a: Namespace, ctx: Any) -> dict | None:
    wt, md = _h.watch(a, ctx), _h.imp("models.model_discovery")
    mm, mo = _h.imp("models.model_management"), _h.imp("models.model_observation")
    lim = 200 if (el := getattr(a, "limit", None)) is None else el
    if lim < 1:
        _h.fail("V", "--limit must be greater than zero.", details={"limit": lim})
    rsb, af = getattr(a, "sort_by", None), md.MODEL_FILE_SORTABLE_FIELDS
    sb = _ci.validate_sort_by(rsb, allowed_fields=af, resource_label="model files")
    q = (getattr(a, "search", None) or "").strip() or None
    wid = getattr(a, "worker_id", None)
    ps = (("search", q), ("worker_id", wid), ("sort_by", sb))
    p, c = {k: v for k, v in ps if v is not None}, _h.client_of(ctx)
    if wt:
        ign = ["ready_only"] if getattr(a, "ready_only", False) else []
        if el is not None:
            ign.append("limit")

        def _wrun(ev: Any) -> dict[str, Any]:
            if ign:
                opts = ", ".join("--" + n.replace("_", "-") for n in ign)
                wm = f"Client-side {opts} is not applied to server watch streams."
                pl = {"code": "watch_client_filter_ignored", "message": wm}
                ev.emit("warning", pl | {"details": {"client_side_filters": ign}})
            wkw = {"params": p or None, "resource_name": "model file", "events": ev}
            wkw["scrub_item"] = mo.model_file_record
            wkw["scrub_changed"] = mo.redact_model_file_changed_fields
            wkw |= _h.pick(a, "watch_timeout max_events")
            ws = _h.imp("clients.watch_stream")
            return ws.watch_collection(c, "/v2/model-files", **wkw)

        return _h.watch(a, ctx, runner=_wrun)
    ad = _h.imp("clients.gpustack_adapter").adapt_client(c)
    lkw = {"resource_name": "model_files", "params": p or None, "paginate": True}
    recs = [mo.model_file_record(i) for i in ad.list_items_json("model_files", **lkw)]
    if a.ready_only:
        recs = [i for i in recs if i.get("ready") is True]
    mc, recs, vmods, w = len(recs), recs[:lim], None, []
    if recs:
        rd = _h.imp("core.read_deadline")
        try:
            ms, w = (
                mm.list_deployed_models(c)
                if rd.is_deadline_active()
                else rd.bounded_read(5.0, lambda: mm.list_deployed_models(c))
            )
            vmods = ms["models"]
        except (_e.CLIError, rd.ReadDeadlineExpired):
            wm = "Could not load deployed models; file references are unknown."
            w = [{"code": "model_file_reference_lookup_failed", "message": wm}]
            w[0]["details"] = {"reference_status": "unknown"}
    ann = mm.summarise_file_usage(recs, vmods)
    fp = {"search": q, "worker_id": wid, "limit": lim}
    if sb is not None:
        fp["sort_by"] = sb
    d = {"items": ann, "count": len(ann), "ready_only": a.ready_only}
    d["matching_count"], d["truncated"] = mc, mc > len(recs)
    d["filters"], d["disk_use"] = fp, mm.summarise_disk_use(ann)
    m = f"Listed {len(recs)} GPUStack model file(s); references concern visible models only."
    return _h.ok(m, d, w)


def handle_file_reset(a: Namespace, ctx: Any) -> dict:
    dry, yes = _h.dy(a)
    fn = _h.imp("models.model_observation").reset_model_file
    res = fn(_h.client_of(ctx), file_id=a.id, yes=yes, dry_run=dry, url=_h.url_of(ctx))
    r_d = res.get("resource") if isinstance(res.get("resource"), dict) else {}
    st = r_d.get("state") or "unknown"
    m = f"Reset model file {a.id} (state={st})."
    if dry:
        m = _h.dry_msg(f"resetting model file {a.id} (state={st})")
    w = None
    if dry and res.get("preflight_blocker") == "model_file_already_ready":
        bm = f"Model file {a.id} is already ready; an actual reset would be refused."
        det, vu = {"id": a.id, "state": st}, _h.imp("core.value_utils")
        w = [vu.render_issue(code="model_file_already_ready", message=bm, details=det)]
    return _h.ok(m, res, w)


def handle_file_get(a: Namespace, ctx: Any) -> dict:
    fn = _h.imp("models.model_management").get_model_file
    return _h.ok(f"Retrieved model file {a.id}.", fn(_h.client_of(ctx), file_id=a.id))


def handle_snapshot_show(a: Namespace, _ctx: Any) -> dict:
    cs = _h.imp("models.configuration_snapshot")
    snap = cs.load_snapshot(a.snapshot_file)
    st = "can be planned." if snap["restoration_complete"] else "is blocked."
    d = {"snapshot": snap, "remote_write": False}
    d["restoration"] = cs.restoration_assessment(snap)
    return _h.ok(f"Snapshot validated; restoration {st}", d)


def handle_snapshot_create(a: Namespace, ctx: Any) -> dict:
    kw = _h.pick(a, "route:route_name model_id benchmark_result")
    kw |= {"path": _h.state_path(a.save_to, "snapshots", "baseline"), **_h.org_kw(ctx)}
    fn = _h.imp("models.configuration_snapshot").create_snapshot
    res, w = fn(_h.client_of(ctx), **kw)
    st = "is blocked by missing evidence."
    if res["snapshot"]["restoration_complete"]:
        st = "can be planned."
    cmd = f"gpustackctl models snapshot show {shlex.quote(str(res['snapshot_file']))}"
    m = f"Deployment configuration snapshot saved; restoration {st}"
    return _h.ok(m, res, w, meta={"suggested_commands": [cmd]})


def handle_restore(a: Namespace, ctx: Any) -> dict:
    dc = _h.imp("deploy.deployment_change")
    kw = {"snapshot_path": a.snapshot, "ttl_seconds": a.plan_ttl, **_h.org_kw(ctx)}
    plan, w = dc.build_restore_plan(_h.client_of(ctx), **kw)
    sp = dc.save_change_plan(plan, _h.state_path(a.save_to, "plans", "restore-plan"))
    cmds = [f"gpustackctl deploy apply -f {shlex.quote(sp)} --confirm"]
    rm: dict[str, Any] = {"plan_file": sp}
    if plan.get("status") != "blocked":
        rm["suggested_commands"] = cmds
    m = f"Generated restoration plan {plan['plan_id']}; no remote write was performed."
    return _h.ok(m, {"plan": plan, "remote_write": False, "plan_file": sp}, w, meta=rm)


def handle_restore_verify(a: Namespace, ctx: Any) -> dict:
    lp = _sym("load_plan_and_receipt", "runtime.operation_records")
    vf = _h.imp("models.restoration_verification").verify_restoration
    wp = _sym("WaitProgress", "models.model_observation")
    im = "Restoration verification was interrupted; no deployment write was performed."
    m = "Restoration verified: persisted configuration, replacement instances, explicit vLLM parameters and inference match."
    kw = {
        "lp": lp,
        "vf": vf,
        "wp": wp,
        "key": lambda: _key(a, ctx)[0],
        "lbl": "restore",
    }
    irq = ("restore_verification_interrupted", im)
    return _h.run_verify(a, ctx, **kw, irq=irq, ok_msg=m)
