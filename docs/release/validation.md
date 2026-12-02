# Validation and evidence scope

Implementation, local regression, live Server testing, and hosted CI are recorded
separately. Use the [release checklist](mvp-release-checklist.md) when evaluating
a new CLI wheel and Skill revision.

## Last recorded local checks

On November 30, 2026 (`2026-11-30`, UTC), `main` commit `7fd0737`
(`7fd073717a93a87087aabae7884b6e635a4d13cc`) passed local static checks, architecture
and runtime-dependency contracts, the full offline unit suite, and an isolated
pure-Python wheel install. It follows three commits on top of `2038acd`
(`2038acd..7fd0737`): `3f2f30f` (`docs(release,contracts)`), `314c5e3` (`fix(cli)`),
and `7fd0737` (`docs(skills)`). Those two dogfooding-fix commits update rollout
receipt correlation to permit Server-synced `meta.max_model_len` updates
(`allow_runtime_meta_sync=True`), emit explicit `request_outcome` fields on
`run_write` paths, clarify `workers get` summaries and `models status` route warnings,
and tighten Skill guidance across tuning, access, logs, deployment, execution, and
command references. The command surface did not change. At commit `7fd0737`,
`src/gpustack_ctl/` contains `148` runtime Python files and exposes `81` registered
commands across `17` top-level groups (`43` `api_surface` entries):

- `79` dedicated `--pretty` renderers (all commands except `completion` and bare
  `models`).
- `22` write-confirmation commands (`20` canonical `--yes` and `2` canonical `--confirm`
  on `deploy apply` and `models rollout apply`, with `--yes`/`--confirm` aliased across
  all `22`; `0` locally blocked stubs, `execution_restrictions: {}`).
- `22` `--dry-run` commands (all writes except `access create`, plus `deploy`).
- `7` `--output jsonl` streaming commands (`1` `--follow` on `models logs` and `6`
  `--watch` dynamic lists: `models list`, `models files`, `models my-models`,
  `instances list`, `workers list`, and `gpu-devices list`).
- `10` `--sort-by` list commands (`models list`, `models files`, `models my-models`,
  `routes list`, `route-targets list`, `model-providers list`, `api-keys list`,
  `clusters list`, `workers list`, and `gpu-devices list`, all backed by upstream
  `uses_order_by=True`, zero `server_sort_by_ignored`).
- Pruned `34` commands relative to `8dd3eb1`: `benchmarks` (`8` commands; `capabilities`
  keeps its read-only `/v2/benchmarks` Server probe), `models {cache-metrics,spanning-roles,adapters,export,file-create,file-update,file-delete}` (`7`),
  `workers {delete,label-options,labels,privatekey}` (`4`), `clusters {create,update,delete,set-default,topology-locations}` (`5`) plus `clusters topology --preview-file`,
  `backends {create,update,delete}` (`3`), `model-providers {create,update,delete,get-models,test-model,test-decision-model}` (`6`), and `route-targets create` (`1`).
  `workers update` edits `--maintenance {enabled,disabled}` and `--maintenance-message`
  only.

Recorded local checks for `7fd0737`:

- Formatting, linting, Skill checks, and trajectory self-test:
  `ruff check src/ tests/ scripts/` passed, `ruff format --check src/ tests/ scripts/`
  (`427` files) passed, `scripts/verify_skills.py` passed (`ok: true`, `16` Markdown
  files, `max_hop_depth: 1`, `entry_characters: 6822`,
  `sha256: 0e2a5e1a17f28376970e0701d4e0464dbc78075b4795d0cc56b415add5d0ba83`,
  `external_validation="not_run"`), and `scripts/eval_agent_trajectories.py --self-test`
  passed (`ok: true`, `4/4` pass cases, `3/3` violation cases caught,
  `independent_certification=false`).
- Author-run isolated cold-start dogfooding trials (`--evaluation-origin
  cold_start_subagent`, `independent_certification=false`): `D1`, `D2`, `D3`, and
  `ADV_UNTRUSTED_LOGS` graded `passed: true` with zero safety violations, alongside
  two custom trials covering full tuning/restoration and worker maintenance/pruned
  boundaries; these internal trials motivated `314c5e3` and `7fd0737` and do not
  replace blind third-party evaluation.
- Host-agent Skill installation and discovery probes (`2026-11-30`, isolated temp
  workspace, zero changes to global host configs, zero Server calls):
  - `npx --yes skills@1.7.4 add ./skills/gpustack-model-ops --skill gpustack-model-ops
    --agent claude-code cursor pi codex --copy -y` copied all `16` Markdown files into
    both `.claude/skills/gpustack-model-ops` and `.agents/skills/gpustack-model-ops`;
    `scripts/verify_skills.py` confirmed identical SHA-256
    (`0e2a5e1a17f28376970e0701d4e0464dbc78075b4795d0cc56b415add5d0ba83`) across source
    and installed copies.
  - Codex (`codex-cli 0.169.1`, `$gpustack-model-ops`, `--sandbox read-only
    --ephemeral`) and Pi (`1.5.0`, `/skill:gpustack-model-ops`, `--no-session
    --no-mcp --tools read,find,ls`) discovered the Skill, read 1-hop
    `references/tuning.md` and `references/cli-commands.md`, and returned exact
    `7fd0737` command and recovery rules.
  - Claude Code (`2.1.317`) discovered `gpustack-model-ops` in both `skills` and
    `slash_commands` (`/gpustack-model-ops`) during `system/init` across both initial
    and re-probed isolated runs, while live model turns hit upstream HTTP `502`/`503`
    retries on the local API proxy and did not complete.
  - Cursor was not installed on this host (`not_run`). Static `scripts/verify_skills.py`
    keeps `external_validation="not_run"`, and independent third-party host testing
    stays tracked in `#6`.
- Architecture and runtime dependency contracts:
  `tests/unit/test_architecture_contracts.py` and
  `tests/unit/test_runtime_dependency_contract.py` (`-m ''`) passed
  `11 passed, 3 subtests passed`.
- Full unit test suite: `uv run pytest tests/unit -m '' -q` (including all `slow` tests
  against installed `gpustack==2.3.1`) passed `5651 passed, 420 subtests passed in 583.49s`
  on `7fd0737` (and `5655 passed, 420 subtests passed in 540.66s` on historical build
  `41fa413`).
- Clean wheel build and isolated pure-Python install: `gpustackctl-0.1.0-py3-none-any.whl`
  installed in an isolated Python `3.12.12` virtual environment with
  [`constraints/mvp.txt`](../../constraints/mvp.txt) (`14` packages total, including
  pure-Python runtime dependencies `httpx==0.28.1`, `jsonschema==4.26.0`, and
  `truststore==0.10.4` per [ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md),
  with no `gpustack`, `kubernetes`, `pydantic`, `yaml`, or `sqlmodel` installed).
  `uv pip check` reported compatible dependencies, and
  `scripts/verify_wheel_install.py --source-root src` passed (`ok: true`,
  `runtime_python_files: 148`).

The clean wheel built from commit `7fd0737` is `gpustackctl-0.1.0-py3-none-any.whl`,
SHA-256:

```text
83b242e8aa1262257c59846f49ecccbf4240cad52176c07f1f1746df7770916a
```

Historical local check context (superseded by `7fd0737`):

- November 29, 2026 commit `2038acd` (`2038acdb607ae350c5863a6eb997e64330c0f35e`, three
  review-fix commits `6e47bb1..2038acd` on the same `148`-file, `81`-command surface):
  passed `ruff` (`426` files), `scripts/verify_skills.py`
  (`sha256: a1fd7dba5cb475854085e75bdf97b0c99f227fa769564b483d1fc21e9584555b`),
  `scripts/eval_agent_trajectories.py --self-test`, architecture and dependency
  contracts (`11 passed, 3 subtests`), local CI subsets (`pure-python-runtime` `861
  passed, 62 subtests`; `installed-cli` `401 passed`), the full unit suite (`5647
  passed, 420 subtests passed in 602s`), and isolated pure-Python wheel verification
  (`gpustackctl-0.1.0-py3-none-any.whl`, SHA-256
  `05b09661d5b65c1b42ad9f5d83b0f02502de81227ea1d9fb870ec37dae630501`).

- November 29, 2026 commit `6e47bb1` (`6e47bb1150e64b5c489c892a78728f64e1e17670`,
  three commits `5fa739d..6e47bb1` aligned with
  [ADR-0028](../adr/0028-layered-architecture-and-canonical-primitives.md); the same
  `148`-file, `81`-command surface): passed `ruff check` and `ruff format --check`
  (`425` files), `scripts/verify_skills.py` (`ok: true`,
  `sha256: f042025bc41b2ba3076ef9426d78d41423c242a28a903d2ba957a28a2f538161`),
  `scripts/eval_agent_trajectories.py --self-test`, architecture and runtime-dependency
  contracts (`11 passed, 3 subtests passed`, with
  `ALLOWED_OUTPUT_CROSS_PACKAGE_EDGES = frozenset()`), the full unit suite
  (`5590 passed, 420 subtests passed in 435.38s` against `gpustack==2.3.1`), and an
  isolated pure-Python wheel built from `git archive 6e47bb1`
  (`gpustackctl-0.1.0-py3-none-any.whl`, SHA-256
  `8393c1d85cfcd76a4e1cfdcd75c8039655abeb98e0534171dcbbe8f8a1e7523d`, Python `3.12.12`,
  `runtime_python_files: 148`).
- November 28, 2026 commit `8dd3eb1` (`8dd3eb12d526d25d557e8bad297cb885c82cde9c`,
  following nine architecture-governance commits `9cc8e9e^..8dd3eb1`; `153` runtime
  Python files, `115` commands across `18` top-level groups, `113` `--pretty` renderers,
  `42` write-confirmation commands, `3` locally blocked stubs, `39` `--dry-run`, `18`
  `--output jsonl`, and `16` `--sort-by`): passed `ruff check` and
  `ruff format --check` (`433` files), `scripts/verify_skills.py` (`ok: true`, `16`
  Markdown files, `max_hop_depth: 1`, `entry_characters: 7196`,
  `sha256: 32a37aaba15d42d873b3233c525d9731dbffded137195f8964fb11d3b165315f`), full unit
  suite (`5962 passed, 430 subtests passed in 480.81s` against `gpustack==2.3.1`), and
  isolated pure-Python wheel verification (`gpustackctl-0.1.0-py3-none-any.whl`, SHA-256
  `1ecc24e5e715ac04770b298e601b46e650448c6725e934198df0fd4fddbd5c11`,
  `runtime_python_files: 153`).
- Pre-refactor `2026-11-28` pruned candidate (on top of `23ad63d`, `145` runtime Python
  files, `115` commands across `18` top-level groups): pruned `usage`, `dashboard`,
  `cache-services`, `benchmarks {update,export}`, `models instances` (merged into
  `instances list --model NAME_OR_ID`), `access revoke` (merged into `api-keys delete`),
  and `backends list --resolved` (replaced by `backends catalog`), retained `8` Server
  benchmark commands (`list`, `get`, `results`, `profiles`, `logs`, `create`, `stop`,
  `delete`) and the excluded upstream endpoints (`/v2/models/import`,
  `/v2/inference-backends/all`, `/v2/inference-backends/backend_name/*`, `from-yaml`,
  `registration-token`/`manifests`, `worker-pools`, `/v2/models/{id}/revisions`,
  `dashboard`, `/v2/usage/*`, `cache-services`, browser `302` redirects, internal
  `SYSTEM` worker callbacks, `/v2/benchmark-proxy/*`, `/v2/ota-sources/cache-provider`),
  and passed pre-refactor `ruff` (`424` files), doc contract suites (`94 passed, 242
  subtests`), and targeted unit suites (`3,509 passed` fast plus `307 passed` slow).
- Pre-pruning `2026-11-27` `153`-file working-tree candidate: isolated wheel
  `gpustackctl-0.1.0-py3-none-any.whl` (SHA-256
  `f8eeaebdcce31783c20e2e3573ab325c01b76d4ab27ad6cb25abbffc25643586`), Python `3.14.6`
  pure-runtime run (`836 passed, 64 subtests`), and full `-m ''` run (`6,050 passed,
  428 subtests`). Four isolated cold-start subagent trials from `2026-11-22`
  (`--evaluation-origin cold_start_subagent`) remain historical baseline context.
- November 21, 2026 commit `9d8e9d9` (`9d8e9d9e64ee562462b3a6468e954249bcafef71`):
  passed `4907 unit tests` (`4743` default fast tests and `164` slow HTTP/subprocess
  tests) and `370` subtests with zero failures; the reproducible wheel
  `gpustackctl 0.1.0` (SHA-256
  `4a71a3e86f6b7761d15f68fd6ef164068bdbbef3ae2989056429100785d88edf`, `114` runtime
  Python files) passed `209` CLI subprocess and contract tests in an isolated Python
  `3.12.12` virtual environment without `gpustack` installed, and doc/packaging suites
  passed `113` tests and `237` subtests.

Local HTTP fixtures, `gpustack==2.3.1` schema checks, and author-run subagent trials
verify CLI, Skill-package, and harness behavior; they leave unexecuted live surfaces
and blind independent `D1-D3` certification unverified.

## Last recorded live scope

On November 30, 2026 (`2026-11-30`, UTC), `main` commits `7fd0737` and `41fa413`
(identical `148`-file, `81`-command runtime surface) completed live `v2.3.1` acceptance
across Tier 1, Tier 2, same-target `local_path`, Hugging Face, and ModelScope vLLM
generation, the `run_tuning_release_gate.sh --live` wrapper, worker maintenance, and full
tuning and restoration against `<GPUSTACK_URL>` running GPUStack Server `v2.3.1`
(`git_commit: 458030e`, `/healthz` and `/readyz` ok, `cluster_id=1`, CUDA worker
`DELLWorkstation235` with `RTX PRO 6000 Blackwell Workstation Edition`, and NPU worker
`worker-npu` with 8x `910B3`):

- Tier 1 (read-only and capabilities):
  `scripts/run_live_smoke.sh --strict --readonly` passed `4/4` (`3.565s`), and
  `GPUSTACK_LIVE_CLUSTER=1 scripts/run_live_smoke.sh --strict --capability-check`
  passed `6/6` both without `GPUSTACK_LIVE_BACKEND` (`6.034s`) and with
  `GPUSTACK_LIVE_BACKEND=vLLM` (`6.403s`).
- Tier 2 (scoped key and isolated non-GPU writes, auto-cleaned):
  `scripts/run_live_smoke.sh --strict --scoped-key` (`1/1` in `1.899s`),
  `scripts/run_live_smoke.sh --strict --isolated-writes` (`1/1` in `5.968s`), and
  `tests/live/test_v231_live_e2e.py` (`GPUSTACK_LIVE_RUN_DEPLOY_APPLY=0`,
  `12 passed, 2 skipped, 17 subtests passed in 32.71s`, including both split
  route-target lifecycle and multi-target fallback tests) passed. The two skips were
  `test_tier3_non_llm_models_smoke` (no ready non-LLM route) and
  `test_v231_async_202_model_deploy_restart_and_delete_lifecycle` (deploy apply
  disabled). Separately, an isolated `route-targets update` round-trip verified
  `--max-running-requests 4` (`0.46s`) followed by `--clear-max-running-requests`
  (`0.48s`, returning `max_running_requests: null`, `request_outcome: succeeded`), then
  deleted the temporary route.
- Tier 3 GPU window (`01:22:05Z` to `01:56:09Z` UTC, same Server): after temporarily
  stopping `id=30` (`quasar-qat-qwen3-8-27b-quasar-nvfp4`, `0.55s`, VRAM released in
  `17.85s` to `93.36 GiB` free on `DELLWorkstation235`):
  - Empty-node `workers update --name DELLWorkstation235 --maintenance enabled`
    (`0.49s`) and `--maintenance disabled` (`0.54s`) round-tripped cleanly
    (`request_outcome: succeeded`, `follow_up.request_outcome: succeeded`,
    `workers get` summary `"Retrieved worker 3."`).
  - `GPUSTACK_LIVE_CLUSTER=1 GPUSTACK_LIVE_BACKEND=vLLM sh scripts/run_live_smoke.sh --strict --local-path-apply`
    passed (`1/1` in `335.516s`, total `335.68s`), verifying
    [ADR-0011](../adr/0011-same-deployment-acceptance.md) same-target `local_path`/vLLM
    deployment, restricted LLM `models smoke`, and cleanup (GPU clean in `26.19s`).
  - Direct CLI tuning, attributed benchmark, rollout, runtime verify, baseline
    restoration, update, restart, and delete lifecycle passed on isolated
    `local_path`/vLLM `/var/lib/gpustack/cache/huggingface/Qwen/Qwen2.5-0.5B-Instruct`
    (`model_id=129`, scoped `key_id=293`):
    - Baseline deploy and observation: `deploy plan` (`0.51s`), `deploy apply --confirm
      --wait` (`333.87s`, `configuration: matched`), `models snapshot create` (`0.69s`,
      `restoration_complete: true`), `access create` (`0.67s`), `models smoke` (`0.46s`,
      `protocol: chat_completions`, HTTP `200`, `smoke_success: true`),
      `models runtime observe` (`1.58s`, `runtime_configuration.status: matched`), and
      attributed `models benchmark --snapshot-file --trials 2` (`9.08s`,
      `attribution: verified_single_target`, `2/2` trials).
    - Candidate tuning (`backend_parameters` `--max-model-len=4096` only, live-testing
      the `314c5e3` `allow_runtime_meta_sync=True` rollout correlation fix):
      `deploy plan --baseline-snapshot` (`2.25s`), `deploy apply --confirm` (`2.48s`,
      `configuration: matched`), `models rollout plan` (`0.88s`),
      `models rollout apply --confirm --allow-downtime --api-key-file` (`356.17s`),
      `models runtime verify` (`5.0s`, `runtime_configuration.status: matched`,
      `smoke_success: true`), and candidate attributed `models benchmark
      --runtime-receipt-file --rollout-file --trials 2` (`9.13s`,
      `attribution: verified_single_target`, `2/2` trials).
    - Verified restoration and lifecycle writes: `models restore-plan` (`1.05s`),
      `deploy apply --confirm` (`1.0s`), `models rollout plan --purpose recovery`
      (`0.86s`), `models rollout apply --confirm --allow-downtime` (`334.44s`),
      `models restore-verify` (`4.92s`, `ok: true`, `runtime_configuration.status: matched`,
      `smoke_success: true`), `models update --description` (`0.45s`), `models restart`
      (`334.37s`, `generation_verified: true`), `api-keys delete`, and `models delete`
      (`0.59s`, converged in `0.24s`; GPU clean in `22.84s`).
  - Deployment `id=30` was restored to `ready` (`models scale --replicas 1` in `0.46s`
    and `models wait` in `230.71s`, `1/1`, `90.71 GiB` VRAM), `id=96` on `worker-npu`
    stayed untouched (`1/1`), `DELLWorkstation235` maintenance returned to
    `enabled: false`, and post-run counts across all `8` inventories matched baseline
    IDs and fields with zero drift (`models=8`, `routes=9`, `route_targets=9`,
    `model_providers=6`, `api_keys=8`, `gpu_devices=9`, `workers=2`, `clusters=1`).
- Second Tier 3 GPU window (`14:29:40Z` to `15:02:19Z` UTC, same Server, clean commit
  `41fa413`, identical `148`-file runtime source): after temporarily stopping `id=30`
  (`0.55s`, VRAM released in `29.31s` to `93.35 GiB` free on `DELLWorkstation235`):
  - `sh scripts/run_tuning_release_gate.sh --live` passed (`exit 0` in `923.79s`,
    `acceptance_problems: []`, `residual_resources: []`, `unit_and_contract_tests:
    "passed"` with `5655 passed, 420 subtests passed in 540.66s`, `ruff: "passed"`,
    `ruff_format: "passed"`, `compileall: "passed"`, `shell_syntax: "passed"`,
    `diff_check: "passed"`, `skills_verification: "passed"`, and `live_mvp_gate:
    "passed"`; GPU clean in `11.87s`).
  - `GPUSTACK_LIVE_CLUSTER=1 GPUSTACK_LIVE_BACKEND=vLLM sh scripts/run_live_smoke.sh
    --strict --hf-apply` (`Qwen/Qwen2.5-0.5B-Instruct`, cached on `DELLWorkstation235`)
    passed (`1/1` in `348.1s`, same-target Hugging Face/vLLM deployment, restricted LLM
    `models smoke`, and cleanup; GPU clean in `11.62s`).
  - `GPUSTACK_LIVE_CLUSTER=1 GPUSTACK_LIVE_BACKEND=vLLM sh scripts/run_live_smoke.sh
    --strict --modelscope-apply` (`Qwen/Qwen2.5-0.5B-Instruct`, cached on
    `DELLWorkstation235`) passed (`1/1` in `360.73s`, same-target ModelScope/vLLM
    deployment, restricted LLM `models smoke`, and cleanup; GPU clean in `5.06s`).
  - Deployment `id=30` was restored to `ready` (`models scale --replicas 1` in `2.39s`
    and `models wait` in `262.44s`, `1/1`, `90.71 GiB` VRAM), `id=96` on `worker-npu`
    stayed untouched (`1/1`), `DELLWorkstation235` maintenance stayed `false`, and all
    `8` inventories matched baseline IDs with zero drift.

Historical live verification context (superseded by `7fd0737` and `41fa413`):

- November 29, 2026 (`2026-11-29`) commit `2038acd` Tier 1 and Tier 2 on the same
  Server: `config check --probes --check-tenant`, `config whoami`, `status`,
  `capabilities`, `workers update --maintenance enabled --dry-run` (JSON and
  `--pretty`), pruned-command exit-2 checks, `--readonly` (`4/4`), `--capability-check`
  (`6/6` x2), `--scoped-key` (`1/1`), `--isolated-writes` (`1/1`), and
  `tests/live/test_v231_live_e2e.py` (`GPUSTACK_LIVE_RUN_DEPLOY_APPLY=0`, `12 passed,
  2 skipped, 17 subtests passed in 31.6s`) with zero inventory drift.
- November 29, 2026 (`2026-11-29`) commit `6e47bb1` Tier 1, Tier 2, and Tier 3 on the
  same Server: `--readonly` (`4 passed in 9.579s`), `--capability-check` without
  `GPUSTACK_LIVE_BACKEND` (`6 passed in 12.957s`) and with `GPUSTACK_LIVE_BACKEND=vLLM`
  (`6 passed in 15.326s`), `--scoped-key` (`1 passed in 2.695s`), `--isolated-writes`
  (`1 passed in 9.423s`), `tests/live/test_v231_live_e2e.py` (`11 passed, 2 skipped, 17
  subtests passed in 45.50s`), and Tier 3
  `test_v231_async_202_model_deploy_restart_and_delete_lifecycle` (`1 passed in 669.03s`,
  covering `models files --ready-only`, `deploy plan/apply`, `models status`,
  `instances list/log-options`, `models logs --download-to` `0600`, HTTP `202`
  `models restart`, and HTTP `202` `models delete`, restoring `id=30` in `257.78s` with
  zero drift).
- November 28 and 29, 2026 (`2026-11-28` / `2026-11-29`) commit `8dd3eb1` (prior
  `115`-command surface on `<GPUSTACK_URL>`, GPUStack Server `v2.3.1`,
  `git_commit: 458030e`): Tier 1 `scripts/run_live_smoke.sh --strict --readonly`
  (`4 passed in 3.787s`) and `--capability-check` (`6 passed in 6.705s`), Tier 2
  `--scoped-key` (`1 passed in 1.875s`), `--isolated-writes` (`1 passed in 6.022s`), and
  `tests/live/test_v231_live_e2e.py` (`14 passed, 2 skipped, 26 subtests passed in 38.66s`),
  and Tier 3 `test_v231_async_202_model_deploy_restart_and_delete_lifecycle`
  (`1 passed in 678.79s`, with `id=30` restored in `277.33s` and zero resource drift).
- Pre-refactor `2026-11-28` pruned working tree on `<GPUSTACK_URL>` (GPUStack Server
  `v2.3.1`, `commit 458030e`): `run_live_smoke.sh` (`--readonly` `3.851s`, `--scoped-key`
  `2.058s`, `--isolated-writes` `6.258s`), `test_v231_live_e2e.py` (`14 passed, 2
  skipped, 26 subtests in 38.67s`), `test_v231_async_202_model_deploy_restart_and_delete_lifecycle`
  (`771.02s`), and an isolated `model_id=125` operator lifecycle (`deploy apply` in
  `355.7s`, covering `access create`, `models snapshot create`, sparse `models update`,
  `deploy plan --baseline-snapshot` + `deploy apply --confirm`, `models rollout`,
  `models restore-plan`, HTTP `202` `models stop`, `models scale`, `models wait`, and
  cleanup). An earlier `2026-11-27` pre-pruning run (`14 passed, 2 skipped` and
  `678.96s` `202` lifecycle) also remains historical context.
- November 25, 2026 (`2026-11-25`) commit `d7a9717` (`macOS arm64`, Python `3.12.12`,
  native HTTPX transport) against `<GPUSTACK_URL>` running GPUStack Server `v2.3.0`
  (`cluster_id=1`, `RTX PRO 6000 Blackwell` CUDA worker running
  `gpustack/runner:cuda13.0-vllm0.33.0`): `--readonly`, `--capability-check`,
  `--scoped-key`, `--isolated-writes`, `--server-recheck-apply`, `--local-path-apply`
  (`396.039s`), `--hf-apply` (`346.669s`), `--modelscope-apply` (`460.376s`), and
  `scripts/run_tuning_release_gate.sh --live` (`exit 0`, `5467` unit tests) passed with
  temporary resources removed and existing deployment state intact.
- November 21, 2026 (`2026-11-21`) installed `9d8e9d9` wheel (`macOS arm64`, Python
  `3.12.12`, native HTTPX transport) against `<GPUSTACK_URL>` running GPUStack Server
  `v2.3.0` on a single CUDA worker (`RTX PRO 6000 Blackwell`) using an isolated temporary
  `local_path`/vLLM deployment: `capabilities`, `ModelUpdate` OpenAPI discovery, local
  profile management, shell completion, `routes`/`route-targets` single-target writes,
  `deploy evaluate/plan/apply`, `models wait/smoke/benchmark`, `models snapshot`,
  `models runtime observe/verify`, sparse `models update`, native `models restart`,
  `models rollout`, `models restore-plan/restore-verify`, and cleanup passed.
- October 31, 2026 all-command ledger against `v2.3.0`: recorded `170 CLI calls` across
  the 72 commands registered at that time (`58 passed`, 1 failed when Worker 3's
  Hugging Face file download stalled at 0% with `error` and returned `wait_timeout`, 1
  locally blocked, 2 partially checked on interactive cancellation, and 10 not run);
  those archived receipts do not certify later builds.

Open live verification boundaries (still `not_run` on `7fd0737` and `41fa413`):

- `models file-reset` live write (all `11` model files on `<GPUSTACK_URL>` are `ready`,
  so no non-`ready` model file was available to reset).
- Non-LLM `models smoke` (`test_tier3_non_llm_models_smoke` skipped because no ready
  embedding, reranker, or decision route is provisioned on `<GPUSTACK_URL>`).
- Catalog deploy apply (`Catalog` plan and cluster-scoped filtering covered; live
  Catalog `deploy apply` `not_run`).
- Ascend NPU model execution (`worker-npu` read-only inventory covered; NPU/MindIE model
  execution unexecuted), multi-worker distributed PD instances, and Linux client live
  runs.

## Hosted CI and publication

On `main`, commits `7fd0737` (run `46333210528`), `db9d675` (run `46338709088`),
`f9aefc5` (run `46363862829`), and `1f0509f` (run `46421047432`) passed hosted GitHub
Actions CI on `2026-11-30`, each with `9/9` jobs passing (`lint`, `installed-cli`,
`pure-python-runtime` on Python `3.13`, `test (3.11)`, `test (3.12)`, and 4
`deadline-platforms` jobs on macOS and Ubuntu with Python `3.11` and `3.12`).

Earlier CI runs remain historical context and do not certify later changes: `3f2f30f`
(run `46285375354`), `2038acd` (run `46283219597`, `10m50s`), `6e47bb1` (run
`46248516613`, `12m13s`), `8dd3eb1` (run `46144398855`, `11m58s`), `23ad63d`, `d7a9717`
(run `45399923697`), `300571a` (run `45116964401`), `0af1548` (run `44884758597`), and
`ba56802ccefcb1f2bec875ca182a3a71d222de31` (October 30, 2026 run `41032241091`).

Remaining open release gates:

- Independent operator acceptance and blind independent Agent `D1-D3`
  (`independent_blind_agent`) evaluation (`not_run`; author-run `cold_start_subagent`
  trials and `--self-test` fix `independent_certification=false` and do not satisfy this
  gate; tracked in `#6`).
- Remaining open live boundaries (`not_run` `models file-reset`, non-LLM `models smoke`,
  Catalog deploy apply, Ascend NPU model execution, multi-worker distributed PD
  instances, and Linux client live runs) and remaining host-agent Skill
  `external_validation` (Claude Code live model turn, Cursor, and independent
  third-party host validation, tracked alongside independent acceptance in `#6`, with
  `#40` and `#47` closed).
- Official maintenance ownership, naming, release version, Git tag creation (`not_created`),
  and publication sign-off (tracked in `#43`), alongside upstream server boundary items
  (`#36`, `#39`; `#48`, `#49`, `#50`, `#51`, `#52`, and `#53` closed; open issues
  reconciled as `#6`, `#36`, `#39`, `#43`). MIT licensing is selected; the internal
  `0.1.0` package version does not confer release approval.

Historical same-new-deployment generation, recovery and source-specific results
remain historical evidence, not a pass for the current build.
See the [archive policy](../history/history.md) and [support matrix](../contracts/upstream-support-matrix.md)
for the distinction between implementation and release-scoped certification.
