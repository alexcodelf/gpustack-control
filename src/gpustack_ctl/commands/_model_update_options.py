"""Lightweight parser registration for ``gpustackctl models update``."""

from __future__ import annotations

from argparse import SUPPRESS, ArgumentParser


def register_model_update_options(parser: ArgumentParser) -> None:
    """Register ``models update`` flags without importing JSON Schema or HTTP modules."""
    metadata = parser.add_argument_group("Metadata and access")
    source = parser.add_argument_group("Model source")
    placement = parser.add_argument_group("Replicas and placement")
    runtime = parser.add_argument_group(
        "Runtime settings",
        "Success verifies saved settings; instance replacement and runtime verification are separate operations.",
    )
    patch = parser.add_argument_group(
        "Patch input",
        "Use a sparse JSON object for multiple fields; omission preserves a field and explicit null clears a nullable field.",
    )

    runtime_parameters = runtime.add_mutually_exclusive_group()
    runtime_parameters.add_argument(
        "--backend-parameters-json",
        default=SUPPRESS,
        help="Replace backend parameters with a JSON string array or null.",
    )
    runtime_parameters.add_argument(
        "--backend-parameter",
        action="append",
        dest="backend_parameters",
        default=SUPPRESS,
        help=(
            "Replace backend parameters with one value. Repeat this option for "
            "multiple values; use --backend-parameter=--flag for values that "
            "start with '--'."
        ),
    )

    metadata.add_argument(
        "--new-name", dest="update_name", default=SUPPRESS, metavar="VALUE"
    )
    metadata.add_argument(
        "--description", dest="description", default=SUPPRESS, metavar="VALUE|null"
    )
    metadata.add_argument(
        "--categories-json",
        dest="categories_json",
        default=SUPPRESS,
        help="Replace categories with a JSON list or null.",
    )
    metadata.add_argument(
        "--meta-json",
        dest="meta_json",
        default=SUPPRESS,
        help="Replace meta with a JSON object or null.",
    )
    metadata.add_argument(
        "--generic-proxy",
        dest="generic_proxy",
        default=SUPPRESS,
        metavar="true|false|null",
    )
    metadata.add_argument(
        "--native-anthropic-api",
        dest="native_anthropic_api",
        default=SUPPRESS,
        metavar="true|false",
    )
    metadata.add_argument(
        "--access-policy", dest="access_policy", default=SUPPRESS, metavar="VALUE"
    )

    source.add_argument("--source", dest="source", default=SUPPRESS, metavar="VALUE")
    source.add_argument(
        "--huggingface-repo-id",
        dest="huggingface_repo_id",
        default=SUPPRESS,
        metavar="VALUE|null",
    )
    source.add_argument(
        "--huggingface-filename",
        dest="huggingface_filename",
        default=SUPPRESS,
        metavar="VALUE|null",
    )
    source.add_argument(
        "--model-scope-model-id",
        dest="model_scope_model_id",
        default=SUPPRESS,
        metavar="VALUE|null",
    )
    source.add_argument(
        "--model-scope-file-path",
        dest="model_scope_file_path",
        default=SUPPRESS,
        metavar="VALUE|null",
    )
    source.add_argument(
        "--local-path", dest="local_path", default=SUPPRESS, metavar="VALUE|null"
    )

    placement.add_argument(
        "--replicas", dest="replicas", default=SUPPRESS, metavar="INTEGER"
    )
    placement.add_argument(
        "--cluster-id", dest="cluster_id", default=SUPPRESS, metavar="INTEGER|null"
    )
    placement.add_argument(
        "--placement-strategy",
        dest="placement_strategy",
        default=SUPPRESS,
        metavar="VALUE",
        help="Placement strategy: binpack or spread. Omission preserves the existing value.",
    )
    placement.add_argument(
        "--distributed-across-workers",
        "--distributed-inference-across-workers",
        dest="distributed_inference_across_workers",
        default=SUPPRESS,
        metavar="true|false|null",
        help="Distribute inference across Workers: true, false, or null to clear. New deployments also accept auto.",
    )
    placement.add_argument(
        "--worker-selector-json",
        dest="worker_selector_json",
        default=SUPPRESS,
        help="Replace worker_selector with a JSON object or null.",
    )
    placement.add_argument(
        "--gpu-selector-json",
        dest="gpu_selector_json",
        default=SUPPRESS,
        help="Replace gpu_selector with a JSON object or null.",
    )
    placement.add_argument(
        "--gpu-type-selector-json",
        dest="gpu_type_selector_json",
        default=SUPPRESS,
        help="Replace gpu_type_selector with a JSON object or null.",
    )
    placement.add_argument(
        "--distributable",
        dest="distributable",
        default=SUPPRESS,
        metavar="true|false|null",
    )
    placement.add_argument(
        "--scaling-schedule-json",
        dest="scaling_schedule_json",
        default=SUPPRESS,
        help="Replace scaling_schedule with a JSON object or null.",
    )

    runtime.add_argument(
        "--cpu-offloading",
        dest="cpu_offloading",
        default=SUPPRESS,
        metavar="true|false|null",
    )
    runtime.add_argument(
        "--backend", dest="backend", default=SUPPRESS, metavar="VALUE|null"
    )
    runtime.add_argument(
        "--backend-version",
        dest="backend_version",
        default=SUPPRESS,
        metavar="VALUE|null",
    )
    runtime.add_argument(
        "--env-json",
        dest="env_json",
        default=SUPPRESS,
        help="Replace env with a JSON object or null.",
    )
    runtime.add_argument(
        "--image-name", dest="image_name", default=SUPPRESS, metavar="VALUE|null"
    )
    runtime.add_argument(
        "--run-command", dest="run_command", default=SUPPRESS, metavar="VALUE|null"
    )
    runtime.add_argument(
        "--restart-on-error",
        dest="restart_on_error",
        default=SUPPRESS,
        metavar="true|false|null",
    )
    runtime.add_argument(
        "--extended-kv-cache-json",
        dest="extended_kv_cache_json",
        default=SUPPRESS,
        help="Replace extended_kv_cache with a JSON object or null.",
    )
    runtime.add_argument(
        "--speculative-config-json",
        dest="speculative_config_json",
        default=SUPPRESS,
        help="Replace speculative_config with a JSON object or null.",
    )
    runtime.add_argument(
        "--revision-history-limit",
        dest="revision_history_limit",
        default=SUPPRESS,
        metavar="INTEGER",
    )
    runtime.add_argument(
        "--lora-list-json",
        dest="lora_list_json",
        default=SUPPRESS,
        help="Replace lora_list with a JSON list or null.",
    )

    patch_source = patch.add_mutually_exclusive_group()
    patch_source.add_argument(
        "--patch-json",
        default=SUPPRESS,
        help="Apply a sparse JSON object patch for fields supported by GPUStack.",
    )
    patch_source.add_argument(
        "--patch-file",
        "-f",
        default=SUPPRESS,
        help="Apply a sparse JSON or YAML object patch read from PATH, or '-' for stdin.",
    )
