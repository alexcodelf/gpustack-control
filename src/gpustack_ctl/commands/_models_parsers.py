"""Argparse registration for model subcommands."""

from __future__ import annotations

from argparse import SUPPRESS, ArgumentParser, Namespace
from collections.abc import Callable, Mapping
from typing import Any

from ..clients.watch_stream import register_watch_options
from ..core.control_input import (
    positive_id,
    positive_int,
    register_apply_evidence,
    register_dry_run_option,
    register_output_path_flag,
    register_resource_id,
    register_route_argument,
    register_write_confirmation,
)
from ..core.read_deadline import register_read_timeout
from ._helpers import register_progress_option
from ._model_update_options import register_model_update_options
from ._models_discovery import (
    handle_catalog,
    handle_draft_models,
    handle_my_models,
    handle_pd_modes,
)
from ._models_files import (
    candidate_source,
    handle_file_get,
    handle_file_reset,
    handle_files,
    handle_inspect,
    handle_resolve,
    handle_restore,
    handle_snapshot_create,
    handle_snapshot_show,
)


def register_models_subcommands(
    subparsers: Any,
    *,
    parents: tuple[ArgumentParser, ...],
    handlers: Mapping[str, Callable[..., Any]],
    interactive_requires_settings: Callable[[Namespace], bool],
) -> None:
    parser = subparsers.add_parser(
        "models",
        usage="%(prog)s [OPTIONS]\n       %(prog)s COMMAND ...",
        help="Discover model sources, manage deployments and verify inference.",
        parents=list(parents),
    )
    parser.set_defaults(
        handler=handlers["handle_interactive"],
        requires_settings=interactive_requires_settings,
    )

    children = parser.add_subparsers(dest="subcommand", prog=parser.prog)
    from . import rollouts

    rollouts.register(children, parents=parents)
    _register_snapshot_and_restore_parsers(children, parents=parents, handlers=handlers)
    _register_source_and_file_parsers(children, parents=parents)
    _register_discovery_parsers(children, parents=parents)
    _register_verification_parsers(children, parents=parents, handlers=handlers)
    _register_lifecycle_and_log_parsers(children, parents=parents, handlers=handlers)


def _register_snapshot_and_restore_parsers(
    children: Any,
    *,
    parents: tuple[ArgumentParser, ...],
    handlers: Mapping[str, Callable[..., Any]],
) -> None:
    snapshots = children.add_parser(
        "snapshot",
        help="Create a private configuration snapshot or inspect a saved one.",
        parents=list(parents),
    ).add_subparsers(dest="snapshot_action", required=True)
    create = snapshots.add_parser(
        "create",
        help="Observe a deployment and save a private snapshot; no remote write.",
        parents=list(parents),
    )
    register_route_argument(create, required=False)
    create.add_argument("--model-id", "--id", dest="model_id", type=positive_id)
    register_output_path_flag(
        create,
        primary="--save-to",
        aliases=("--output-file",),
        dest="save_to",
        help="Private snapshot path. Omit for a timestamped file under the state directory.",
    )
    create.add_argument(
        "--benchmark-result",
        help="Optional local benchmark file reference; association is checked before tuning.",
    )
    create.set_defaults(handler=handle_snapshot_create, requires_settings=True)
    show = snapshots.add_parser(
        "show",
        help="Validate and inspect an existing local snapshot without connecting.",
        parents=list(parents),
    )
    show_source = show.add_mutually_exclusive_group(required=True)
    show_source.add_argument(
        "snapshot_file",
        nargs="?",
        default=SUPPRESS,
        metavar="SNAPSHOT_FILE",
        help="Private snapshot file path; -f/--snapshot-file accepts the same value.",
    )
    show_source.add_argument(
        "--snapshot-file",
        "-f",
        dest="snapshot_file",
        help="Private 0600 configuration snapshot JSON file.",
    )
    show.set_defaults(handler=handle_snapshot_show, requires_settings=False)

    restore_parser = children.add_parser(
        "restore-plan",
        help="Generate a restoration plan; no remote write or inference.",
        parents=list(parents),
    )
    restore_parser.add_argument(
        "--snapshot-file",
        "-f",
        dest="snapshot",
        required=True,
        help="Private 0600 configuration snapshot JSON file.",
    )
    restore_parser.add_argument(
        "--plan-ttl",
        type=int,
        default=900,
        help="Plan lifetime in seconds (1 to 3600).",
    )
    register_output_path_flag(
        restore_parser,
        primary="--save-to",
        aliases=("--output-file",),
        dest="save_to",
        help="Private restoration plan path; omitted writes a timestamped file under the state directory.",
    )
    restore_parser.set_defaults(
        handler=handle_restore,
        requires_settings=True,
    )

    verify_parser = children.add_parser(
        "restore-verify",
        help="Verify a restore receipt with fresh observations and one restricted inference request; never apply a plan.",
        parents=list(parents),
    )
    register_apply_evidence(verify_parser)
    register_output_path_flag(
        verify_parser,
        primary="--result-file",
        aliases=("--output-file",),
        dest="result_file",
        help="Reserve a private JSON verification receipt; preserve failures too.",
    )
    verify_parser.add_argument(
        "--rollout-file",
        help="Completed rollout required for engine/replica changes; no-op and provenance-only changes use fresh current-runtime evidence.",
    )
    verify_parser.add_argument("--wait-timeout", type=float, default=300.0)
    verify_parser.add_argument("--wait-interval", type=float, default=2.0)
    verify_parser.add_argument("--smoke-timeout", type=float, default=30.0)
    verify_parser.add_argument("--smoke-max-tokens", type=int, default=32)
    verify_key = verify_parser.add_mutually_exclusive_group()
    verify_key.add_argument("--api-key-stdin", action="store_true")
    verify_key.add_argument("--api-key-file")
    register_progress_option(verify_parser)
    verify_parser.set_defaults(
        handler=handlers["handle_restore_verify"],
        requires_settings=True,
    )


def _register_source_and_file_parsers(
    children: Any,
    *,
    parents: tuple[ArgumentParser, ...],
) -> None:
    resolve_parser = children.add_parser(
        "resolve", help="Resolve read-only model candidates.", parents=list(parents)
    )
    resolve_parser.add_argument("query")
    resolve_parser.add_argument(
        "--sources",
        help=(
            "Comma-separated sources to inspect. Supported values: "
            "catalog,huggingface,modelscope."
        ),
    )
    resolve_parser.set_defaults(
        handler=handle_resolve,
        requires_settings=resolve_requires_settings,
    )

    inspect_parser = children.add_parser(
        "inspect",
        help="Read optional source metadata, not deployment compatibility.",
        parents=list(parents),
    )
    inspect_reference = inspect_parser.add_mutually_exclusive_group(required=True)
    inspect_reference.add_argument("--candidate-id")
    inspect_reference.add_argument("--local-path")
    inspect_parser.add_argument(
        "--include-source-response",
        action="store_true",
        help="Include the complete redacted Hugging Face or ModelScope response.",
    )
    inspect_parser.add_argument(
        "--probe-remote",
        action="store_true",
        help="Read /v2/model-files to check server and Worker path evidence.",
    )
    inspect_parser.set_defaults(
        handler=handle_inspect,
        requires_settings=inspect_requires_settings,
    )

    files_parser = children.add_parser(
        "files",
        help="List GPUStack model-file records for local_path selection.",
        parents=list(parents),
    )
    files_parser.add_argument(
        "--ready-only",
        action="store_true",
        help="Show only files reported ready by GPUStack.",
    )
    files_parser.add_argument(
        "--search",
        help="Server-side search filter over model-file records.",
    )
    files_parser.add_argument(
        "--worker-id",
        type=positive_id,
        help="Server-side filter for files recorded on one Worker.",
    )
    files_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of model-file records to return in list output (default: 200).",
    )
    files_parser.add_argument(
        "--sort-by",
        metavar="FIELDS",
        help="Comma-separated sort fields with optional leading '-' (e.g. source, -created_at).",
    )
    register_watch_options(files_parser)
    files_parser.set_defaults(
        handler=handle_files,
        requires_settings=True,
    )

    file_reset_parser = children.add_parser(
        "file-reset",
        help="Reset a failed or stalled model-file download.",
        description=(
            "Reset a failed or stalled model-file download after checking that the "
            "file is not already ready."
        ),
        parents=list(parents),
    )
    register_resource_id(file_reset_parser)
    register_write_confirmation(file_reset_parser)
    register_dry_run_option(file_reset_parser)
    file_reset_parser.set_defaults(
        handler=handle_file_reset,
        requires_settings=True,
    )

    file_get_parser = children.add_parser(
        "file-get",
        help="Inspect one GPUStack model-file record by ID.",
        parents=list(parents),
    )
    register_resource_id(file_get_parser)
    register_read_timeout(file_get_parser)
    file_get_parser.set_defaults(
        handler=handle_file_get,
        requires_settings=True,
    )


def _register_discovery_parsers(
    children: Any,
    *,
    parents: tuple[ArgumentParser, ...],
) -> None:
    catalog_parser = children.add_parser(
        "catalog",
        help="List Server catalog model sets or specs for one model set.",
        description=(
            "List Server catalog model sets from /v2/model-sets or specs for one --id from "
            "/v2/model-sets/{id}/specs. Read-only GET query; no deployment is created."
        ),
        parents=list(parents),
    )
    catalog_parser.add_argument(
        "--search",
        help="Server search filter over catalog model sets.",
    )
    catalog_parser.add_argument(
        "--categories",
        action="append",
        help="Filter catalog model sets by category; repeatable.",
    )
    catalog_parser.add_argument(
        "--id",
        dest="model_set_id",
        type=positive_id,
        metavar="SET_ID",
        help="Exact catalog model-set ID to read specs for; cannot combine with --search or --categories.",
    )
    catalog_parser.add_argument(
        "--cluster-id",
        type=positive_id,
        metavar="ID",
        help="Filter model-set specs compatible with this positive cluster ID; requires --id.",
    )
    register_read_timeout(catalog_parser)
    catalog_parser.set_defaults(
        handler=handle_catalog,
        requires_settings=True,
    )

    pd_modes_parser = children.add_parser(
        "pd-modes",
        help="List PD disaggregation recipes or resolve a recipe for a deployment.",
        description=(
            "List built-in PD disaggregation recipes from /v2/pd-modes or resolve eligibility "
            "with --resolve via /v2/pd-modes/resolve. Read-only GET query."
        ),
        parents=list(parents),
    )
    pd_modes_parser.add_argument(
        "--search",
        help="Server search filter over built-in PD modes; cannot combine with --resolve.",
    )
    pd_modes_parser.add_argument(
        "--resolve",
        action="store_true",
        help="Resolve an eligible PD recipe for the requested cluster, backend, or vendor.",
    )
    pd_modes_parser.add_argument(
        "--cluster-id",
        type=positive_id,
        metavar="ID",
        help="Exact positive cluster ID for accelerator discovery; requires --resolve.",
    )
    pd_modes_parser.add_argument(
        "--backend",
        metavar="NAME",
        help="Inference backend name (for example vllm or sglang); requires --resolve.",
    )
    pd_modes_parser.add_argument(
        "--vendor",
        metavar="NAME",
        help="Explicit accelerator vendor filter (for example nvidia or ascend); requires --resolve.",
    )
    register_read_timeout(pd_modes_parser)
    pd_modes_parser.set_defaults(
        handler=handle_pd_modes,
        requires_settings=True,
    )

    draft_models_parser = children.add_parser(
        "draft-models",
        help="List catalog draft models for speculative decoding.",
        description=(
            "List catalog draft models from /v2/draft-models for speculative decoding. "
            "Read-only GET query."
        ),
        parents=list(parents),
    )
    draft_models_parser.add_argument(
        "--search",
        help="Server search filter over draft model names.",
    )
    draft_models_parser.add_argument(
        "--algorithm",
        metavar="ALG",
        help="Exact speculative decoding algorithm filter (for example eagle3 or mtp).",
    )
    register_read_timeout(draft_models_parser)
    draft_models_parser.set_defaults(
        handler=handle_draft_models,
        requires_settings=True,
    )

    my_models_parser = children.add_parser(
        "my-models",
        help="List model routes accessible to the current caller or inspect one by ID.",
        description=(
            "List accessible model routes from /v2/my-models or read one route from "
            "/v2/my-models/{id}. Read-only GET query."
        ),
        parents=list(parents),
    )
    my_models_parser.add_argument(
        "--state",
        choices=("ready", "not_ready", "stopped"),
        help="Filter accessible routes by readiness: ready, not_ready, or stopped.",
    )
    my_models_parser.add_argument(
        "--search",
        help="Server search filter over accessible route names.",
    )
    my_models_parser.add_argument(
        "--categories",
        action="append",
        help="Filter accessible routes by category; repeatable.",
    )
    my_models_parser.add_argument(
        "--id",
        dest="route_id",
        type=positive_id,
        metavar="ROUTE_ID",
        help="Exact accessible route ID; cannot combine with --state, --search, --categories, --sort-by, or --watch.",
    )
    my_models_parser.add_argument(
        "--sort-by",
        metavar="FIELDS",
        help="Comma-separated sort fields with optional leading '-' (e.g. name, -created_at).",
    )
    register_watch_options(my_models_parser)
    register_read_timeout(my_models_parser)
    my_models_parser.set_defaults(
        handler=handle_my_models,
        requires_settings=True,
    )


def _register_verification_parsers(
    children: Any,
    *,
    parents: tuple[ArgumentParser, ...],
    handlers: Mapping[str, Callable[..., Any]],
) -> None:
    smoke_parser = children.add_parser(
        "smoke",
        help="Run one bounded inference request against a ready route.",
        parents=list(parents),
    )
    register_route_argument(smoke_parser)
    smoke_parser.add_argument("--prompt", default="Reply with OK.")
    smoke_parser.add_argument("--max-tokens", type=int, default=32)
    smoke_parser.add_argument("--timeout", type=float, default=30.0)
    smoke_parser.add_argument(
        "--max-response-bytes",
        type=positive_int,
        help="Per-response byte budget, also applied to each SSE line; omission keeps the default limits.",
    )
    smoke_parser.add_argument("--stream", action="store_true")
    smoke_key = smoke_parser.add_mutually_exclusive_group()
    smoke_key.add_argument("--api-key-stdin", action="store_true")
    smoke_key.add_argument("--api-key-file")
    smoke_parser.set_defaults(
        handler=handlers["handle_smoke"],
        requires_settings=True,
    )

    benchmark_parser = children.add_parser(
        "benchmark",
        usage="%(prog)s [ROUTE | --route ROUTE] -f PATH [OPTIONS]",
        help="Run a bounded client-side /v1/chat/completions benchmark against a ready route.",
        description=(
            "Run a bounded client-side /v1/chat/completions load test against a ready model route."
        ),
        parents=list(parents),
    )
    workload = benchmark_parser.add_argument_group(
        "Workload and limits",
        "Route-only measurement needs no runtime evidence; it does not attribute performance to a configuration change.",
    )
    trials = benchmark_parser.add_argument_group(
        "Runtime-attributed trials",
        "Requires --snapshot-file or --runtime-plan-file and the applicable execution evidence.",
    )
    credentials = benchmark_parser.add_argument_group("Inference key")
    register_route_argument(benchmark_parser, required=False)
    workload.add_argument(
        "--prompts-file",
        "-f",
        required=True,
        help="Text file with benchmark prompts (one per line), or '-' for stdin.",
    )
    workload.add_argument("--iterations", type=int, default=1)
    workload.add_argument("--concurrency", type=int, default=1)
    workload.add_argument("--warmup", type=int, default=0)
    workload.add_argument(
        "--max-tokens",
        type=int,
        default=32,
        help="Positive output-token limit per request; no fixed CLI ceiling.",
    )
    workload.add_argument("--timeout", type=float, default=30.0)
    workload.add_argument(
        "--max-response-bytes",
        type=positive_int,
        help="Per-response byte budget, also applied to each SSE line; omission keeps the default limits.",
    )
    workload.add_argument("--max-duration", type=float, default=300.0)
    register_output_path_flag(
        workload,
        primary="--result-file",
        aliases=("--output-file",),
        dest="result_file",
        help="Save private benchmark result evidence without overwriting.",
    )
    evidence = trials.add_mutually_exclusive_group()
    evidence.add_argument(
        "--snapshot-file",
        help="Complete baseline snapshot for runtime-attributed trials.",
    )
    evidence.add_argument(
        "--runtime-plan-file",
        help="Applied candidate/restore plan for runtime-attributed trials.",
    )
    evidence.add_argument(
        "--runtime-receipt-file",
        help="Successful apply receipt with a source plan reference; replaces the runtime plan/receipt pair and supplies an omitted route.",
    )
    trials.add_argument("--apply-result-file")
    trials.add_argument("--rollout-file")
    trials.add_argument(
        "--allow-sample-failures",
        action="store_true",
        help="Use trials-v2: retain complete failed measurements separately from business objectives; requires runtime evidence.",
    )
    trials.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Runtime-attributed measurement requires an explicit count from 2 to 10; route-only measurement uses 1.",
    )
    trials.add_argument("--trial-seconds", type=float, default=30.0)
    trials.add_argument(
        "--cache-policy", choices=("uncontrolled",), default="uncontrolled"
    )
    workload.add_argument(
        "--require-success",
        action="store_true",
        help="Return nonzero unless every measurement and warmup request succeeds. Aborted or all-failed runs always return nonzero.",
    )
    benchmark_key = credentials.add_mutually_exclusive_group()
    benchmark_key.add_argument("--api-key-stdin", action="store_true")
    benchmark_key.add_argument("--api-key-file")
    register_progress_option(benchmark_parser, dest="progress")
    benchmark_parser.set_defaults(
        handler=handlers["handle_benchmark"],
        requires_settings=True,
    )


def _register_lifecycle_and_log_parsers(
    children: Any,
    *,
    parents: tuple[ArgumentParser, ...],
    handlers: Mapping[str, Callable[..., Any]],
) -> None:
    list_parser = children.add_parser(
        "list", help="List deployed models.", parents=list(parents)
    )
    list_parser.add_argument("--search")
    list_parser.add_argument(
        "--state",
        choices=("ready", "not_ready", "stopped"),
        help="Filter by model readiness: ready, not_ready, or stopped.",
    )
    list_parser.add_argument("--cluster-id", type=int)
    list_parser.add_argument("--backend")
    list_parser.add_argument(
        "--categories",
        action="append",
        help="Filter by model category; repeatable.",
    )
    list_parser.add_argument("--limit", type=int)
    list_parser.add_argument(
        "--sort-by",
        metavar="FIELDS",
        help="Comma-separated sort fields with optional leading '-' for descending order.",
    )
    register_watch_options(list_parser)
    list_parser.set_defaults(handler=handlers["handle_list"], requires_settings=True)

    status_parser = children.add_parser(
        "status", help="Show model status.", parents=list(parents)
    )
    add_selector(status_parser)
    status_parser.set_defaults(
        handler=handlers["handle_status"], requires_settings=True
    )

    wait_parser = children.add_parser(
        "wait",
        help="Wait for an existing model route to become ready.",
        parents=list(parents),
    )
    add_selector(wait_parser)
    wait_parser.add_argument(
        "--wait-timeout", "--timeout", dest="wait_timeout", type=float, default=300.0
    )
    wait_parser.add_argument("--wait-interval", type=float, default=2.0)
    register_progress_option(wait_parser)
    wait_parser.set_defaults(handler=handlers["handle_wait"], requires_settings=True)

    scale_parser = children.add_parser(
        "scale", help="Update the desired replica count.", parents=list(parents)
    )
    add_selector(scale_parser)
    register_write_confirmation(scale_parser)
    register_dry_run_option(scale_parser)
    scale_parser.add_argument("--replicas", type=int, required=True)
    scale_parser.set_defaults(handler=handlers["handle_scale"], requires_settings=True)

    update_parser = children.add_parser(
        "update",
        usage="%(prog)s (ID_OR_NAME | --id ID | --name NAME | --route ROUTE) [OPTIONS]",
        help="Update explicit settings on an existing model.",
        parents=list(parents),
    )
    add_selector(update_parser)
    register_write_confirmation(update_parser)
    register_dry_run_option(update_parser)
    register_model_update_options(update_parser)
    update_wait = update_parser.add_argument_group(
        "Wait for readiness",
        "Optional readiness polling after saving; settings requiring restart still need models restart.",
    )
    update_wait.add_argument("--wait", action="store_true")
    update_wait.add_argument(
        "--wait-timeout",
        "--timeout",
        dest="wait_timeout",
        type=float,
        default=300.0,
    )
    update_wait.add_argument("--wait-interval", type=float, default=2.0)
    register_progress_option(update_parser)
    update_parser.set_defaults(
        handler=handlers["handle_update"], requires_settings=True
    )

    restart_parser = children.add_parser(
        "restart",
        help="Restart a model and verify its replacement readiness.",
        parents=list(parents),
        description=(
            "Use the native Server restart when its POST is declared by OpenAPI. "
            "Submit once and verify that old instances were replaced and the route is ready; "
            "role groups also require matching generation digests. A response reporting "
            "no instances is a no-op, not a restart. Older Server schemas retain the "
            "replica workflow for ordinary models only. No fallback follows a sent write."
        ),
    )
    add_selector(restart_parser)
    register_write_confirmation(restart_parser)
    register_dry_run_option(restart_parser)
    restart_parser.add_argument(
        "--wait-timeout",
        "--timeout",
        dest="wait_timeout",
        type=float,
        default=600.0,
        metavar="SECONDS",
        help="Bounded readiness observation after submission; timeout does not undo restart.",
    )
    restart_parser.add_argument(
        "--wait-interval",
        type=float,
        default=5.0,
        metavar="SECONDS",
        help="Polling interval while waiting.",
    )
    register_progress_option(restart_parser)
    register_output_path_flag(
        restart_parser,
        primary="--result-file",
        aliases=("--output-file",),
        dest="result_file",
        help="Save a private restart receipt; never overwrite.",
    )
    restart_parser.set_defaults(
        handler=handlers["handle_restart"], requires_settings=True
    )

    stop_parser = children.add_parser(
        "stop", help="Scale a model to zero replicas.", parents=list(parents)
    )
    add_selector(stop_parser)
    register_write_confirmation(stop_parser)
    register_dry_run_option(stop_parser)
    stop_parser.set_defaults(handler=handlers["handle_stop"], requires_settings=True)

    delete_parser = children.add_parser(
        "delete", help="Delete a model deployment.", parents=list(parents)
    )
    add_selector(delete_parser)
    register_write_confirmation(delete_parser)
    register_dry_run_option(delete_parser)
    delete_parser.set_defaults(
        handler=handlers["handle_delete"], requires_settings=True
    )

    logs_parser = children.add_parser(
        "logs", help="Fetch model instance logs.", parents=list(parents)
    )
    add_selector(logs_parser)
    logs_parser.add_argument("--instance-id", type=int)
    logs_parser.add_argument("--worker-id", type=int)
    logs_parser.add_argument("--container")
    logs_parser.add_argument(
        "--source",
        metavar="SOURCE_ID",
        help="Exact log source ID from log-options for distributed or multi-component logs.",
    )
    register_output_path_flag(
        logs_parser,
        primary="--download-to",
        aliases=("--output-file", "--save-to"),
        dest="download_to",
        help="Save the full current log stream or archive (.log or .zip) to a new private file.",
    )
    logs_parser.add_argument(
        "--tail",
        type=int,
        default=None,
        help="Lines from the end of the log (defaults to 200 without --offset); -1 reads the whole log.",
    )
    logs_parser.add_argument(
        "--offset",
        type=int,
        default=None,
        help="Zero-based starting line index from the start of the log stream.",
    )
    logs_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum lines to return with --offset (1..10000, default 1000).",
    )
    logs_parser.add_argument("--previous", action="store_true")
    logs_parser.add_argument(
        "--grep",
        metavar="PATTERN",
        help=(
            "Keep only lines matching this regular expression. Filtering runs on "
            "the fetched sample and sends no extra request."
        ),
    )
    logs_parser.add_argument(
        "--grep-context",
        type=int,
        default=0,
        metavar="N",
        help="Include N lines before and after each match; requires --grep.",
    )
    logs_parser.add_argument(
        "--follow",
        "-f",
        action="store_true",
        help="Follow one fixed instance; emits NDJSON under --output json/jsonl or text under --pretty.",
    )
    logs_parser.set_defaults(handler=handlers["handle_logs"], requires_settings=True)


def add_selector(parser: ArgumentParser) -> None:
    from ..core.control_input import make_positional_selector_action

    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument(
        "name",
        nargs="?",
        default=SUPPRESS,
        action=make_positional_selector_action("model_id"),
        metavar="ID_OR_NAME",
        help="Numeric deployment ID or exact deployment name; use --name for purely numeric names, or --route.",
    )
    selector.add_argument("--id", dest="model_id", type=positive_id)
    selector.add_argument("--name")
    selector.add_argument("--route")


def inspect_requires_settings(args: Namespace) -> bool:
    """Only catalog inspection needs a GPUStack client and runtime settings."""

    return candidate_source(getattr(args, "candidate_id", None)) == "catalog" or bool(
        getattr(args, "probe_remote", False)
    )


def resolve_requires_settings(args: Namespace) -> bool:
    """Only catalog resolution needs a GPUStack client and runtime settings."""
    from ..models.model_resolution import parse_resolve_sources

    return "catalog" in parse_resolve_sources(getattr(args, "sources", None))
