# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Version `0.1.0` is under the [MIT license](LICENSE). Local, CI, and live verification scope are recorded in [the validation summary](docs/release/validation.md).

## [Unreleased]

### Added

- `81` commands across `17` top-level groups (`44` `api_surface` entries, `0` locally blocked stubs with `execution_restrictions: {}`), including `backends catalog`, `config whoami`, `models {catalog,pd-modes,draft-models,my-models,files,file-get,file-reset}`, and `instances {list,get,log-options}`.
- `--watch` streaming on `6` dynamic list commands (`7` total `--output jsonl` streaming commands with `models logs --follow`), `--sort-by` on `10` list commands (`uses_order_by=True`), `--dry-run` on `22` commands, `--yes`/`--confirm` aliasing across all `23` confirmation commands, and `79` dedicated `--pretty` renderers.
- Pure-Python YAML `-f` parsing, `--output-file`/`--save-to` aliases, headless `deploy` (`--spec-file` or exact `--model` + `--cluster-id`), extended `--jq` operators, and compact `capabilities --local --schema`.
- Multi-backend `generation_verified` runtime verification (`scope="configuration_and_instance_generation"`) across non-vLLM backends (`sglang`, `ascend_mindie`, `custom`, `lmdeploy`, `tgi`, `ollama`, `voxbox`, and community names), with expanded `unverified_runtime_fields` tracking and strict backend conflict checks.
- Safe single-line `run_command` support (`<= 4096` chars, shell-word and secret validation, `{{port}}` placeholders) across `v3` snapshots, change plans, and `models restore-plan`, projecting non-empty `run_command` to `{present, length, sha256}` in stdout while keeping the raw string in `0600` records.
- `models benchmark` sampling controls (`--temperature`, `--top-p`, `--seed`, `--extra-body-json` with reserved-key and secret guards), `--cache-policy`/`--cache-buster` prefix-cache controls, `--compare-to` baseline comparison with execution completeness checks, and opt-in `models {stop,scale} --wait` plus `models rollout apply --result-file`.
- Added [`skills/gpustack-model-ops/references/tuning-clues.md`](skills/gpustack-model-ops/references/tuning-clues.md) and offline [`skills/gpustack-model-ops/scripts/probe_agent_route.py`](skills/gpustack-model-ops/scripts/probe_agent_route.py) (tracked in `scripts/verify_skills.py` hashes).

### Changed and Removed

- Consolidated the pure-Python `gpustack_ctl` package to `80` runtime modules with zero `gpustack`, `pydantic`, or `kubernetes` imports ([ADR-0027](docs/adr/0027-native-httpx-runtime-without-sdk.md), [ADR-0028](docs/adr/0028-layered-architecture-and-canonical-primitives.md)).
- Raised single-command bounds: `--plan-ttl` and wait/rollout timeouts (`3600s -> 86400s`), `models benchmark` `MAX_REQUESTS` (`1000 -> 10000`), `models smoke` `--max-tokens` (`256 -> 4096`), and rollout replicas (`32 -> 256`).
- Upgraded `change_effect` to v2 cold-start semantics (`0 -> N` activations skip instance replacement while preserving `runtime_support` checks) with `0.1.0` v1 plan backward compatibility, and preserved legacy `--flag value` read compatibility on `backend_parameters`.
- Pruned UI-mirror and admin CRUD surfaces (`dashboard`, `usage`, `cache-services`, server `benchmarks`, `clusters`/`backends`/`model-providers` writes, `workers {delete,label-options,labels,privatekey}`, `route-targets create`, and auxiliary `models` commands), merged `models instances` into `instances list --model` and `access revoke` into `api-keys delete`, and narrowed `workers update` to maintenance mode.
- Consolidated and removed redundant zh-CN technical specs, historical standalone ADR files (`0001`–`0012`, `0014`–`0026`, summarized in [docs/adr/README.md](docs/adr/README.md)), and legacy unit test modules while preserving `tests/unit/test_write_outcome.py`.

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
