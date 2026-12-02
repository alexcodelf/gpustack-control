# Layered architecture and canonical primitives

On 2026-11-28, `gpustackctl` moved duplicated cross-cutting helpers into single canonical owners, removed circular module imports and cross-package private imports across `src/gpustack_ctl/`, and added automated AST contract tests for module acyclicity and package layer boundaries.

## Context

Over multiple feature releases, cross-cutting logic accumulated duplicated helpers and upward dependency edges:

1. `core/file_input.py` (`__getattr__`) and `core/structured_input.py` formed a bidirectional cycle, while `core.watch_stream`, `models.log_follow`, `models.model_discovery`, `models.model_observation`, and `resources.instance_management` formed a five-module cycle.
2. `core/value_utils.py` mixed scalar parsing helpers with secret redaction, while 16 recursive `_scrub_*` wrappers, 4 `_redact_public_text` helpers, and duplicate issue builders (`render_issue`), label-key checks, header extractors, and regex constants appeared across `models/`, `output/`, `deploy/`, and `resources/`.
3. `core/config_check.py`, `core/watch_stream.py`, `output/wait_progress.py`, and `clients/__init__.py` crossed layer boundaries or imported internal helpers across packages, which pulled `httpx` and `rich` during `gpustackctl --help` and `gpustackctl completion`.
4. `commands/models.py`, `models/model_observation.py`, and `cli.py:_main` combined argument registration, log streaming, discovery handlers, and dispatch phases in single large blocks.

## Decision

Internal imports in `src/gpustack_ctl/` follow three structural rules:

1. Module imports form an acyclic graph. No module cycle is allowed anywhere in `src/gpustack_ctl/`.
2. Explicit package layer boundaries block upward dependencies from lower layers into higher layers. `core` stays independent of other subpackages, `clients` imports only from `core` and `clients`, and `output` imports only from `core` and `output`. Lower packages (`core`, `clients`, `output`, `resources`, `models`, `deploy`, `inference`, `runtime`) do not import `commands` or `cli`, and only allowlisted entrypoints import `cli`. Peer domain packages such as `models`, `deploy`, `inference`, `runtime`, and `resources` may collaborate as long as the module import graph stays acyclic.
3. Cross-package imports disallow non-dunder `_`-prefixed names in both imported symbols and module path segments, across both `import` and `from ... import` statements. Intra-package private imports (such as `commands/models.py` importing `commands/_models_parsers.py`) and dunder names (`__version__`, `__main__`) remain allowed.

```text
cli.py
  └── commands/ (argument parsing, discovery/lifecycle dispatch, progress and stream wiring)
        ├── output/ (envelope, projection, rendering, pretty formatters, event stream, terminal)
        ├── deploy/ (planning, change evaluation, readiness wait, creation checks, launch)
        ├── inference/ (smoke checks, benchmarks, trial execution and evidence)
        ├── runtime/ (instance rollout, operation records, rollout store, runtime evidence and config)
        ├── models/ (observation, log retrieval, log follow, discovery, updates, management, snapshots, sources)
        ├── resources/ (cluster, worker, route, target, provider, backend, access, key, config checks)
        ├── clients/ (NativeHTTPClient, GPUStackAdapter, pagination, transport policy, watch stream)
        └── core/ (errors, exit codes, config, CLI context, URLs, issues, scalar values, redaction, log scrubbing, input files, validators, deadlines, metadata schemas)
```

Two explicit seams remain documented and allowlisted:

- `core/context.py` lazily imports `clients/gpustack_client.py:build_client` so unit tests can patch `gpustack_ctl.core.context.build_client`.
- `commands/capabilities.py` and `commands/completion.py` inspect top-level parser metadata from `cli.py` alongside `gpustack_ctl.__main__`.

Each shared concern has one canonical owner:

| Responsibility | Canonical owner |
|---|---|
| Secret field, header, URL, label-key, and public-text redaction | `core/redaction.py` |
| Inline secret scrubbing and log fragment state tracking | `core/log_scrubbing.py` |
| Scalar parsing, dict/object field extraction, header lookup, and strict JSON loading | `core/value_utils.py` |
| Structured warning and error issue dictionaries (`render_issue`) | `core/issues.py` |
| CLI input validators (`validate_log_tail`, `ASCII_INT_RE`, `make_positional_selector_action`) | `core/control_input.py` |
| Update summary aggregation and description (`summarize_update_changes`, `describe_update_changes`) | `core/update_summary.py` |
| Streaming JSONL/pretty events (`EventStream`, `scrub_event_identity`) | `output/event_stream.py` |
| Shared command helpers (`register_progress_option`, `run_watch_stream`, `resolve_symbol`) | `commands/_helpers.py` |
| Watch stream validation and collection polling (`clients/watch_stream.py`); the `clients/__init__.py` package init has only a docstring and no imports | `clients/watch_stream.py` |
| Instance redaction helpers | `resources/instance_redaction.py` |
| Configuration and connectivity checks | `resources/config_check.py` |
| Model log selection, bounded retrieval, and file download | `models/model_logs.py` |
| Models parser registration, snapshot/file handlers, and discovery handlers | `commands/_models_parsers.py`, `commands/_models_files.py`, `commands/_models_discovery.py` |

External CLI commands, flags, exit codes, JSON response envelopes, warning and error shapes, and documented test patch points in `gpustack_ctl.cli` and `gpustack_ctl.commands.models` remain unchanged.

## Scope and consequences

`tests/unit/test_architecture_contracts.py` checks `src/gpustack_ctl/` in CI and local fast unit runs. Its AST and subprocess checks cover:

- Module-level acyclicity across all internal imports (`test_no_circular_module_imports`).
- Resolution of every internal `import` and `from ... import` target (`test_all_internal_imports_resolve`).
- Explicit package layer boundaries (`test_package_layer_boundaries`).
- Absence of cross-package non-dunder `_`-prefixed symbol names and module path segments (`test_no_cross_package_private_symbol_imports`).
- Absence of deleted shims and duplicate helpers (`test_canonical_implementations_and_deleted_shims`).
- Subprocess startup import hygiene for `cli`, `output`, and `clients.watch_stream` (`test_startup_import_hygiene`).

In-memory synthetic AST tests in the same file verify that broken plain `import` statements and cross-package imports referencing `_`-prefixed module path segments fail the corresponding contract helpers.

See [ADR-0013](0013-agent-led-tuning-and-cli-primitives.md) and [ADR-0027](0027-native-httpx-runtime-without-sdk.md).
