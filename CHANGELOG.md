# Changelog

This changelog follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Version `0.1.0` is released under the [MIT license](LICENSE). Build digests, hosted CI run records, and live test scope live in [the validation summary](docs/release/validation.md).

## [Unreleased]

### Added

- Added `backends catalog` (`GET /v2/inference-backends/list`) and `config whoami`; the CLI exposes `81` registered commands across `17` top-level groups and `148` runtime Python files under `src/gpustack_ctl/`.
- Added `--watch` streaming across all `6` dynamic collection list commands (`models list`, `models files`, `models my-models`, `instances list`, `workers list`, and `gpu-devices list`, supporting SSE and `PaginatedList` snapshots; `7` total `--output jsonl` streaming commands with `models logs --follow`), `--sort-by` across `10` list commands (all backed by upstream `uses_order_by=True` on paginated list snapshots; watch streams strip `sort_by` and emit `watch_sort_by_ignored`), `instances list --model NAME_OR_ID` (merging `models instances` into `instances list`), and collection filters (`clusters --gpu-instance-enabled`, `routes --name`, `route-targets --route-name/--model-id/--provider-id`, `model-providers --name`, `backends --include-deprecated/--community/--backend-source`, `models catalog --search/--categories`, `models my-models --state/--search/--categories`).
- Added `--yes`/`--confirm` aliasing across all `23` write-confirmation commands (`21` canonical `--yes` including `deploy`, `2` canonical `--confirm` on `deploy apply` and `models rollout apply`; interactive TTY `[y/N]` prompts on ordinary writes and interactive plan review on `deploy`), unified `--dry-run` support across `22` commands, added pure-Python YAML 1.2 `-f` input parsing and `--output-file`/`--save-to` aliases, added headless `deploy` (`--spec-file`/exact `--model` + `--cluster-id` + `--no-input` requiring `--yes`/`--confirm` or `--dry-run` and rejecting fuzzy or multi-candidate auto-selection), and extended `--jq` with `|`, `//`, `length`, `keys`, `values`, `type`, `first`, `last`, `map`, `select`, `?`, and `--pretty` compatibility.
- Added an exit-code summary (`0`, `2`, `3`, `4`, `5`, `6`, `130`) to `gpustackctl --help` and `capabilities --local`, plus compact default `capabilities --local --schema` output (`--full-schema` for complete option descriptions).
- Added dedicated pretty renderers across `79` commands (every command except `completion` and bare `models`, spanning `status`, `models`, `routes`, `route-targets`, `clusters`, `workers`, `gpu-devices`, `backends`, `api-keys`, `access`, `instances`, and `model-providers`) with semantic ANSI TTY colors (`NO_COLOR` respected).
- Added `--new-name` aliases alongside `--name` on `routes update` and `models update`, stdin `-` support for JSON/YAML record inputs and benchmark prompts, and `WaitProgress` heartbeats on `models benchmark`.
- Added [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), GitHub issue templates under `.github/ISSUE_TEMPLATE/`, a layered [docs/README.md](docs/README.md), and bilingual quickstarts ([docs/guides/quickstart.md](docs/guides/quickstart.md) and [docs/guides/quickstart.zh-CN.md](docs/guides/quickstart.zh-CN.md)).

### Removed

- Pruned low-value, UI-mirror, admin-CRUD, and redundant CLI surfaces down to `81` commands across `17` top-level groups: removed `dashboard` (`3` commands), `usage` (`14` commands), `cache-services` (`13` commands), server-side `benchmarks` (`10` commands including `list`, `get`, `results`, `profiles`, `logs`, `create`, `stop`, `delete`, `export`, and `update`; `capabilities` keeps its read-only `/v2/benchmarks` Server probe while client `models benchmark --trials` handles bounded `/v1/chat/completions` comparisons), `clusters {create,update,delete,set-default,topology-locations}` and `clusters topology --preview-file`, `backends {create,update,delete}` and `backends list --resolved` (use `backends catalog`), `model-providers {create,update,delete,get-models,test-model,test-decision-model}`, `workers {delete,label-options,labels,privatekey}`, `models {cache-metrics,spanning-roles,adapters,export,file-create,file-update,file-delete}`, and `route-targets create`, and merged `models instances` into `instances list --model` and `access revoke` into `api-keys delete`.
- Removed the `3` locally blocked command stubs (`route-targets create`, `workers delete`, `clusters delete`), leaving `execution_restrictions: {}` in `capabilities`.
- Removed `--sort-by` (and `server_sort_by_ignored` warnings) from the `5` upstream `uses_order_by=False` endpoints (`instances list`, `backends list`, `models {catalog,pd-modes,draft-models}`) and removed `--watch*` from static and admin list commands.

### Changed

- Narrowed `workers update` to `--maintenance {enabled,disabled}` and `--maintenance-message` only (dropping `--new-name` and `--labels-json`, and accepting `--name` as a Worker selector alongside positional `ID_OR_NAME` and `--id`).
- Changed bare non-TTY `models` to fall back to `models list`, changed `models` positional selectors to `ID_OR_NAME` (mapping numeric positionals to `--id`), and allowed pure env-var overrides (`GPUSTACK_URL` + `GPUSTACK_API_KEY`) in `config check`/`list`/`get` even when `config.toml` is `0644`.
- Deferred CLI subcommand module imports until dispatch so cold-start `--version`, `--help`, and `completion` execute in roughly 20 to 55 ms, wrapped `--help` text for 80-column terminals, and expanded `capabilities` probes to report full GPUStack `v2.3.x` endpoint coverage and `extended_api_docs_omitted`.
- Migrated source metadata probes (`huggingface`, `modelscope`) onto native `httpx` with bounded streaming (`stream_bounded_bytes`), upgraded GitHub Actions in [.github/workflows/ci.yml](.github/workflows/ci.yml) to Node.js 24 runners (`checkout@v6`, `upload-artifact@v6`, `setup-uv@v7`), and marked 91 heavy subprocess/HTTP unit test files with `pytestmark = pytest.mark.slow`.
- Improved live smoke reliability in `tests/live/test_cli_live_smoke.py` and `scripts/run_live_smoke.sh` by raising default `GPUSTACK_LIVE_WAIT_TIMEOUT` from `300` to `600` seconds, enforcing cluster selection on Catalog plan tests, and handling unresolved heterogeneous cluster backend defaults cleanly.
- Streamlined [README.md](README.md), [README.zh-CN.md](README.zh-CN.md), user guides, and [the CLI command contract](docs/contracts/cli-command-contract.md) to match GPUStack documentation conventions, updated runtime package metadata to Python `>=3.11` (keeping `[dependency-groups].upstream` pinned to `<3.13`), and simplified CLI `--help` headers.

### Fixed

- Permitted Server-synced `meta.max_model_len` updates during rollout receipt correlation (`allow_runtime_meta_sync=True`), emitted explicit `request_outcome` fields across `run_write` paths, clarified `workers get` summaries and `models status` route warnings, and refined `gpustack-model-ops` Skill references across tuning, access, logs, deployment, and execution guides.
- Redacted embedded credentials in remote error URLs and messages, verified `owner_principal_id` and bounded `/v2/api-keys` pagination in `config check --check-tenant`, and aligned `/v1/systemone` `"decision"` route smoke payloads.
- Added explicit `--json` -> `--output json` and `--jq '{...}'` unsupported object-literal error hints, tightened the `tests/unit/test_structured_input.py` YAML linear-time budget assertion to avoid CI runner jitter flakes, hardened `config.py` directory handling with `dir_fd` checks to close TOCTOU permission gaps, unified shared private `0600` file reservation (`reserve_private_file`) preserving explicit filenames, and removed remaining `S101` `assert` checks from runtime code.

## [0.1.0]

### Added

- Built the pure-Python `gpustackctl` CLI with 122 public leaf commands across 144 runtime modules under `src/gpustack_ctl/`.
- Added offline profile management (`configure`, `config`), shell `completion`, four-stage `config check`, read-only fleet `status`, and offline or OpenAPI `capabilities` introspection.
- Added Server-assessed `deploy evaluate`, `deploy plan`, and `deploy apply`, alongside interactive TTY `deploy` and `models` workflows.
- Added model lifecycle commands: `models resolve`, `inspect`, `list`, `status`, `wait`, `scale`, `stop`, `restart`, `update`, and `delete`.
- Added model observation and file commands: `models logs` (`--grep`, `--source`, `--offset`, `--limit`, `--download-to`, `--follow`), `models files` / `file-get` / `file-create` / `file-reset` / `file-delete`, `models export`, and `instances list/get`.
- Added `v2.3.1` read-only model discovery commands (`catalog`, `pd-modes`, `draft-models`, `adapters`, `cache-metrics`, `my-models`).
- Added infrastructure commands for `clusters` (`topology`), `workers` (`label-options`, `labels`), `gpu-devices`, and `backends`.
- Added routing and credential commands for `routes` (`--plugins-json`), `route-targets`, `model-providers`, `access`, and `api-keys`.
- Added Server `benchmarks` (`10` subcommands) and `cache-services` (`13` subcommands) management.
- Added bounded verification and tuning primitives: `models snapshot`, `restore-plan`, `restore-verify`, `rollout`, `runtime`, `smoke`, and `benchmark`.
- Added automation controls (`--no-input --output json`, `--compact`, `--jq PATH`, `--wide`, `meta.follow_up`) and write confirmation flags (`--yes`, `--confirm`, `--dry-run`).
- Added the [`gpustack-model-ops`](skills/gpustack-model-ops/SKILL.md) Skill (16 Markdown files and `.claude-plugin/plugin.json`), [`scripts/verify_skills.py`](scripts/verify_skills.py), and [`scripts/eval_agent_trajectories.py`](scripts/eval_agent_trajectories.py).

### Changed

- Decoupled runtime execution from the upstream `gpustack` package per [ADR-0027](docs/adr/0027-native-httpx-runtime-without-sdk.md); runtime depends only on `httpx`, `jsonschema`, and `truststore` in [`constraints/mvp.txt`](constraints/mvp.txt), while `gpustack==2.3.1` stays isolated in `[dependency-groups].upstream`.
- Adapted API handling for GPUStack Server `v2.3.0` and `v2.3.1`, including HTTP `202` stop-barrier receipts on `models restart` and `models delete`, `"decision"` routes, and multi-category `models smoke` (`llm`, `embedding`, `reranker`, `decision`).
- Kept excluded upstream surfaces (cluster-free `deploy evaluate`, `/v2/models/{id}/revisions`, `/dashboard` redirects, `SYSTEM` callbacks, and platform IAM/pools) outside this release per [the upstream support matrix](docs/contracts/upstream-support-matrix.md).
- Enforced single-call limits and timeouts per [ADR-0013](docs/adr/0013-agent-led-tuning-and-cli-primitives.md); cumulative tuning budgets require an external executor or Server quota.

### Security

- Kept management `GPUSTACK_API_KEY` credentials isolated from scoped inference keys (`scope=["inference"]`, `allowed_model_names`) and verified HTTPS certificates and hostnames by default.
- Enforced `0600` ownership and link checks on `config.toml` and `--api-key-file` (accepting private files, read-only mounts, and Kubernetes `Secret` `..data` paths).
- Blocked `route-targets create`, `workers delete`, and `clusters delete` locally before any network request (`request_outcome=not_sent`).
- Scrubbed plaintext secrets from `cache-services` responses, `config.parameters` argv values, and `benchmarks logs`, and enforced `0600` validation on `--payload-file` and export files.

### Fixed

- Protected read-only `ModelPublic.deleted_at` from `models update` inputs and verified masked `"**********"` cluster secret readback on `clusters update`.
- Preserved 8-asterisk `"********"` placeholders on `cache-services update` and guarded L2 positional reorders.
- Normalized positive-integer organization IDs across profiles and OpenAPI capability checks.
- Added `backend_dependency` drift checks before `deploy apply`, route-wide verification on `route-targets set-fallback`, and zero-byte `--result-file` cleanup when `models benchmark` fails preflight.
