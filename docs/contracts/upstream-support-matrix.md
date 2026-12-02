# Upstream support matrix

Internal test addresses are redacted as `<GPUSTACK_URL>`; the original addresses remain in private acceptance receipts.

The matrix answers one operational question: when an Agent selects a CLI
command, which GPUStack contract has been verified for that command? The Agent
reads `gpustackctl capabilities --output json`; the CLI reports the observed
schema and operation evidence; the matrix limits release claims.

`route-targets create` is excluded from the CLI (`execution_restrictions: {}`, `0` locally blocked command stubs). The [command contract](cli-command-contract.md) explains the Server replacement semantics and concurrent-addition limit. `deploy apply` creates model targets, and appending arbitrary targets stays in the GPUStack Web UI or IaC.

## Server 2.3.0 observations

`backends {list,catalog,get}` is read-only in the CLI; creating, updating, or deleting custom inference backends stays in the GPUStack Web UI or IaC. Deployment dependencies select exact backend names before built-in aliases, resolve versions in pure Python (`built_in_version_configs` and sorted `built_in_frameworks` fallback without requiring the upstream SDK at runtime), disambiguate Admin all-organization views via `cluster.owner_principal_id` for Platform+Org merges, synthesize unseeded built-in `Custom` dependencies when no row is seeded, and do not case-fold custom names.

New-deployment plans bind the visible backend record and selected version configuration through `backend_dependency`; apply stops before model POST if that evidence changes or cannot be read. This local check does not establish image bytes, Runner catalog identity or runtime activation. Existing-model restore remains limited to its declared configuration comparison. See [ADR-0026](../adr/0026-bind-deployment-backend-dependencies.md).

The comparison omits `default_env` keys overridden by explicit model or role environment settings. Other defaults, unknown new keys and backend identity remain bound.

Evaluation accepts the 2.3.0 `ModelSpec` fields `gpu_type_selector` and `scaling_schedule`; Server determines feasibility. Model and role environments share structural checks.

Saved argv supports dot-separated option paths. Session capacity and timeout settings are preserved; session credentials and credential path segments are still excluded. Dotted options remain unverified runtime fields.

Restore planning and apply use the admitted snapshot field scope, including saved non-tuning settings. Ordinary tuning remains separate. Nullable model strings retain empty strings and null without rewriting. Native argv retains 128 entries and 8192 total characters; individual entries have no separate 512-character cap.

Native option and process-setting values do not depend on a CLI enum or numeric range list. Server and the engine decide validity; runtime use remains unverified until observed. Backend name/version policy also remains with Server. Credential-bearing injected parameters are withheld from public records and structured errors. Model update verification handles known Server-normalized fields without weakening explicit-value checks.

For `models files`, the 2.3.0 `ModelFilePublic` schema declares `worker_id` but not `worker_name`. The CLI does not resolve that Worker identity. A local-path match with insufficient Worker evidence remains `reference_status=unknown`; its size is not classified as unreferenced.

The device command remains `gpu-devices`; no `gpu` alias is introduced.

The October 24 working-tree wheel was installed in an isolated Python 3.12 environment and its runtime files matched the source. Read-only installed CLI queries observed Server and both Workers at 2.3.0. This is separate from the first release's historical write certification. Native restart is selected only from a declared POST, with one submission and instance replacement verification; group generations use the returned digest. Legacy replica restart still refuses groups and enabled schedules. Native group creation/observation has local CLI coverage; complete group tuning/restoration remains unsupported. Fresh live creation, two smoke calls and one native restart on test model 95 succeeded, and test models/keys were removed. Those results remain historical evidence, not certification of the current build.

The current `81`-command CLI surface retains null-only group tuning/restoration and read-only cluster topology inspection while pruning server-side `benchmarks` (`/v2/benchmarks`), infrastructure CRUD, auxiliary model discovery/export commands, and blocked stubs (`execution_restrictions: {}`); `capabilities` still probes Server `/v2/benchmarks` read-only. Revision listing remains unimplemented: the GPUStack 2.3.0 history GET can initialize and commit a baseline when history is absent, which does not meet the agreed read-only scope. No history request was sent for this check. See the [validation scope](../release/validation.md) and [archive policy](../history/history.md).

## Server 2.3.1 compatibility

Optional upstream schema and contract tests pin `gpustack==2.3.1` in `[dependency-groups].upstream` to check `gpustackctl` against GPUStack Server `v2.3.0` and `v2.3.1` over the pure-Python native HTTPX transport ([ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md)) and layered internal package boundaries ([ADR-0028](../adr/0028-layered-architecture-and-canonical-primitives.md)). On `2026-11-30`, `main` commit `7fd0737` (`81`-command surface across `17` top-level groups, `148` runtime Python files, `43` `api_surface` entries) completed live `v2.3.1` acceptance against `<GPUSTACK_URL>` (GPUStack Server `v2.3.1`, `git_commit: 458030e`, `cluster_id=1`, CUDA worker `DELLWorkstation235` with `RTX PRO 6000 Blackwell Workstation Edition`, and NPU worker `worker-npu` with 8x `910B3`) across Tier 1 (`--readonly` `4/4`, `--capability-check` `6/6` both without `GPUSTACK_LIVE_BACKEND` and with `vLLM`), Tier 2 (`--scoped-key` `1/1`, `--isolated-writes` `1/1`, `tests/live/test_v231_live_e2e.py` `12 passed, 2 skipped, 17 subtests passed`, plus isolated `route-targets update --max-running-requests` and `--clear-max-running-requests`), and a single Tier 3 GPU window on `DELLWorkstation235` covering empty-node `workers update --maintenance enabled/disabled`, `scripts/run_live_smoke.sh --strict --local-path-apply` (`335.68s`, same-target `local_path`/vLLM deploy, restricted LLM `models smoke`, and cleanup), and a full direct-CLI `local_path`/vLLM tuning, attributed `models benchmark --trials 2`, rollout, `runtime verify`, `restore-plan`/`restore-verify`, `models update`, `models restart` (`generation_verified=true`), and `models delete` lifecycle, restoring `id=30` to `ready` with zero inventory drift. On `7fd0737` itself, `scripts/run_tuning_release_gate.sh --live`, `--hf-apply`, and `--modelscope-apply` were not executed; later on `2026-11-30`, commit `41fa413` (identical `148`-file runtime source) passed `sh scripts/run_tuning_release_gate.sh --live` (`923.79s`, `exit 0`), `--hf-apply` (`348.1s`), and `--modelscope-apply` (`360.73s`) on `<GPUSTACK_URL>` (detailed in the First certification target table below). Across both `7fd0737` and `41fa413`, the following remain `not_run`: live `models file-reset`, non-LLM `models smoke`, Ascend NPU model execution, multi-worker distributed PD instances, Linux client live runs, independent blind operator `D1-D3` acceptance (`#6`), remaining host-agent `external_validation` (Claude Code live model turn, Cursor, and independent third-party host runs), and official version/tag release sign-off (`#43`). See [the validation summary](../release/validation.md) for the recorded `7fd0737` and `41fa413` runs, hosted CI run `46333210528` (`9/9` jobs passed), and superseded historical `2038acd` (CI run `46283219597`), `6e47bb1` (CI run `46248516613`), and `8dd3eb1` (CI run `46144398855`) records.

- `models restart` accepts `v2.3.1` HTTP `202` managed stop-barrier receipts (`completed: false`, `phase: "restarting"` or `"stopping"`, `restarted: true`, `deleted_instances: []`), preserves optional receipt fields (`accepted`, `completed`, `phase`, `observe_url`) when returned, and waits for replacement instance readiness and `spec_digest` convergence.
- `models delete` separates synchronous removal (`DELETE` followed by `GET` HTTP `404`, reporting `deleted: true` and `verification.resource: "not_visible"`) from `v2.3.1` HTTP `202` pending cleanup on managed stop-barrier models (`deleted_at` set on `ModelPublic`, reporting `deleted: false`, `cleanup_pending: true`, and `verification.resource: "deletion_pending"` while Server awaits Worker stop confirmation). If `GET /v2/models/{id}` returns HTTP `200` with `deleted_at: null` after a synchronous `200` or `204` delete, the CLI still fails with `write_observation_failed`.
- `routes create` and `routes update` accept the `"decision"` category added in `v2.3.1`. `models smoke` maps supported categories (`llm` or empty/`unknown` to `POST /v1/chat/completions`, `embedding` to `POST /v1/embeddings`, `reranker` to `POST /v1/rerank`, and `decision` to `POST /v1/systemone`), rejects `image`, `speech_to_text`, and `text_to_speech` at preflight (`unsupported_route_category`, `request_count=0`), restricts `--stream` to `chat_completions` (`stream_unsupported_for_category`), and shares protocol endpoint checks across `models rollout apply`, `models runtime verify`, and `models restore-verify`. `models benchmark` sends `POST /v1/chat/completions` and rejects explicit non-LLM routes at preflight (`unsupported_route_category`, `request_count=0`), while `access show` and `access create` return category-aware `snippets.endpoint_example` across all seven categories (`llm`, `embedding`, `reranker`, `decision`, `image`, `text_to_speech`, and `speech_to_text`).
- `models logs` supports `--source SOURCE_ID` for distributed or multi-component log sources and `--download-to PATH` (`GET /v2/model-instances/{id}/logs/download`, 100 MiB cap, mode-`0600` `.log` or `.zip` output), `models file-reset ID --yes` calls `POST /v2/model-files/{id}/reset` after verifying the file is not already `ready`, and `api-keys update` accepts repeatable `--clear` (`description`, `allowed_model_names`) alongside positive-integer organization ID normalization.
- `ModelPublic.deleted_at` is protected as read-only and excluded from `models update` inputs and normalized update projections. Host RAM and GPU memory claim overrides for CPU-offloaded PLE and Engram lookup tables pass through model `env` (`GPUSTACK_MODEL_RAM_CLAIM` and `GPUSTACK_MODEL_VRAM_CLAIM`) with unchanged `ModelSpec` and `ModelEvaluationRequest` schemas. `v2.3.1` bundles newer engine versions including `vLLM 0.33.0` and `SGLang 0.5.23`; check observed runtime versions before reusing engine startup or parameter assumptions.
- Fleet overview: top-level `status` provides a read-only `/v2` overview across `clusters`, `workers`, `gpu_devices`, `models`, and tenant-scoped `model_routes` with `403`/`404` partial degradation.
- Configuration, schema, and I/O: `configure --check`/`--check-tenant`, `config check --probes` (`/healthz`, `/readyz`, `/version`), `config whoami`, pure env-var overrides (`GPUSTACK_URL` + `GPUSTACK_API_KEY` without `--profile`) unblocked in `config {check,list,get}` alongside `chmod 600` warnings and valid follow-up commands, controlled read-only / Kubernetes `Secret` `..data` `--api-key-file` mounts, Tier 1 (`0600`) vs Tier 2 (`0644` unless secrets appear) `-f` checks with JSON/YAML/`-` stdin inputs, extended `--jq` operators (`|`, `//`, `length`, `keys`, `values`, `type`, `first`, `last`, `map`, `select`, `?`, with an explicit error hint on unsupported `{...}` object literals) compatible with `--pretty`, `--output jsonl` across all `7` streaming commands (`1` `--follow` on `models logs` + `6` `--watch` dynamic lists), `--output-file`/`--save-to` flag aliases, `--json` -> `--output json` error hints, and compact default `capabilities --local --schema` (`--full-schema` for complete descriptions, `--command` for exact or prefix filters).
- Confirmation, selectors, and headless workflows: `--yes` and `--confirm` aliased across all `23` confirmation commands (`21` canonical `--yes` including `deploy`, `2` canonical `--confirm` on `deploy apply` and `models rollout apply`), interactive TTY `[y/N]` prompt when `--no-input` is omitted (`deploy` uses its plan-review menu; non-TTY/`--no-input` missing confirmation exits `6` before `config_error`), `--dry-run` across `22` commands (all `23` confirmation commands except `access create`) without `--yes`, `0` locally blocked stubs (`execution_restrictions: {}`), `models` `ID_OR_NAME` positional selector mapping numeric IDs to `--id` (`--name` for numeric names), `instances list --model NAME_OR_ID` (merged `models instances`), `api-keys delete` (merged `access revoke`), `--new-name`/`--name` on `routes update` and `models update`, headless `deploy` (`--spec-file` including `-`, or exact `--model` + `--cluster-id` with `--yes`/`--confirm` or `--dry-run`, rejecting fuzzy or multi-candidate resolution), bare `models` non-TTY fallback to `models list`, and `native_anthropic_api: true` support on `ModelSpecBase`/`ModelUpdate`.
- Models, evaluation, and providers (`v2.3.1`): read-only `models` discovery commands (`catalog` with `--search`/`--categories`, `pd-modes` with `--resolve` 404 fallback, `draft-models`, `my-models` with `--state`/`--search`/`--categories`), `models {files,file-get,file-reset}`, `models logs --offset/--limit` and `--download-to`/`--output-file`/`--save-to` (`--worker-id` download requiring `--source`), `instances {list [--model NAME_OR_ID --model-id ID],get [--check-configuration],log-options}`, multi-spec `1..20` `deploy evaluate` on an explicit `cluster_id`, read-only `model-providers {list,get}` (hash-only `api_tokens`), `routes create/update --plugins-json` + `routes list --name`, and `route-targets list --route-name/--model-id/--provider-id` + `route-targets update --provider-id/--overridden-model-name/--max-running-requests`.
- Clusters, workers, and backends: read-only `clusters {list [--gpu-instance-enabled --mine --name],get,access,topology}`, `workers {list [--uuid --me --name --label],get,update}` (`--me` applies to paginated list snapshots and fails closed with `--watch` because GPUStack `v2.3.1` ignores `me=true` on `/v2/workers?watch=true`; `update` edits `--maintenance {enabled,disabled}` and `--maintenance-message` only), `gpu-devices {list,get}`, and read-only `backends {list [--include-deprecated --community --backend-source],catalog,get}`.
- Shared `--watch` (`6` dynamic list commands: `models list`, `models files`, `models my-models`, `instances list`, `workers list`, and `gpu-devices list`, supporting SSE and `PaginatedList` snapshots) and `--sort-by` (`10` list commands: `models list`, `models files`, `models my-models`, `routes list`, `route-targets list`, `model-providers list`, `api-keys list`, `clusters list`, `workers list`, and `gpu-devices list`, all backed by upstream `uses_order_by=True` for paginated list snapshots; combining `--sort-by` with `--watch` strips `sort_by` and emits `watch_sort_by_ignored` because GPUStack `v2.3.1` watch routes ignore `order_by`) are verified in local unit and HTTP mock suites; live `v2.3.1` Server checks on `7fd0737` (superseding `2038acd`, `6e47bb1`, and historical `8dd3eb1`) are recorded in [the validation summary](../release/validation.md).
- Intentionally excluded and pruned surfaces (`81` commands across `17` top-level groups) stay unexposed in the CLI (handled via the GPUStack Web UI or IaC, or covered by client-side `models benchmark --trials` and `models snapshot` + `models restore-plan`): server-side `benchmarks` (`/v2/benchmarks`, while `capabilities` keeps its read-only `/v2/benchmarks` Server probe), `clusters {create,update,delete,set-default,topology-locations}` and `clusters topology --preview-file`, `backends {create,update,delete}` and `backends list --resolved` (use `backends catalog`), `model-providers {create,update,delete,get-models,test-model,test-decision-model}`, `workers {delete,label-options,labels,privatekey}` and rename/label edits on `workers update`, `models {cache-metrics,spanning-roles,adapters,export,file-create,file-update,file-delete}`, `route-targets create`, `dashboard`, `usage`, `cache-services`, `deploy evaluate` with `cluster_id=None` (upstream `ClusterFilter`/PD cross-tenant bug), `/v2/models/import`, `/v2/inference-backends/all`, `/v2/inference-backends/backend_name/*`, `from-yaml`, `registration-token`/`manifests`, `worker-pools`, `/v2/models/{id}/revisions`, browser `302` `/dashboard` routes, internal `SYSTEM` callbacks (`POST /v2/benchmarks/{id}/metrics`, `/results`, `PUT /v2/cache-service-instances/{id}`), `/v2/benchmark-proxy/*`, and `/v2/ota-sources/cache-provider`.

## Current release baseline

The current runtime baseline is the native HTTP resolver combination in [`constraints/mvp.txt`](../../constraints/mvp.txt):

- `httpx==0.28.1`
- `jsonschema==4.26.0`
- `truststore==0.10.4`

Upstream schema and contract tests target `gpustack==2.3.1` in the optional `[dependency-groups].upstream` test group; the CLI runtime at commit `7fd0737` (`148` Python files under `src/gpustack_ctl/`, down from `153` in historical commit `8dd3eb1`) has zero `gpustack`, `pydantic`, or `kubernetes` imports. The upstream test pin moved from `2.1.2` to `2.3.0` on October 25, 2026 and to `2.3.1` alongside runtime SDK decoupling ([ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md)) and layered package governance ([ADR-0028](../adr/0028-layered-architecture-and-canonical-primitives.md)), supporting GPUStack Server `v2.3.0` and `v2.3.1`. The CLI remains at 0.1.0, with Python 3.11+ runtime support (while optional `[dependency-groups].upstream` SDK tests stay pinned to `<3.13`) and existing API safeguards. Current resolver and verification scope is in the [validation summary](../release/validation.md). Historical 2.1.2 results retain their original dependency versions.

The CLI artifact, the `gpustack-model-ops` Skill and its referenced command/workflow documents are recorded with each release artifact. A Server `info.version` is recorded in the acceptance evidence for the environment that was tested. It is not a blanket Server-version guarantee.

Deadline and sender-lifecycle behavior is covered by unit tests and the CI platform matrix. The new candidate still requires its own release acceptance, and local observations are not generalized to every POSIX platform.

## ADR-0019 contract repairs

The 2026-09-27 implementation added response-ID-bound readback and optional private receipts to `routes create`, verified fallback effects across the complete route, and introduced a [field-specific compatibility policy](reviewed-default-field-compatibility.md) (`route-targets create` was later excluded from the CLI). These repairs have local fault-injection coverage; the candidate's build and installation evidence belong to its own acceptance record. They do not certify all Server versions, multi-role deployment or complete restoration of arbitrary generic patches.

The native fallback/deletion HTTP 404 observations below are deferred as a Server-side issue until the test Server is upgraded and retested; they are not passes. Local repair tests do not supersede those live receipts. Independent-operator acceptance and authorized Server testing remain separate release requirements.

## First certification target

Worker deletion, cluster CRUD/deletion, backend CRUD, and external model-provider writes are excluded from the CLI (`execution_restrictions: {}`) and handled in the GPUStack Web UI or IaC. `workers update` is narrowed to `--maintenance {enabled,disabled}` and `--maintenance-message` only. Excluding infrastructure destruction commands does not certify safe infrastructure destruction elsewhere.

The first release targets local_path/vLLM deployment through plan/apply, observation, scoped access and separately authorized generation. Historical wheel results are archived locally and do not certify the current build. New artifacts follow the [release checklist](../release/mvp-release-checklist.md); this scope decision does not grant release approval or claim all-command certification.

| Source | Reference/inspection entrypoints | Server-assessed planning and creation | Current changed-candidate generation certification |
| --- | --- | --- | --- |
| local_path | Implemented; Worker-visible path | Implemented; requires Server acceptance | Commits `7fd0737` and `41fa413` (`2026-11-30`, identical `148`-file, `81`-command runtime surface) passed single-node CUDA live `v2.3.1` acceptance on `<GPUSTACK_URL>` across Tier 1-2, empty-node `workers update --maintenance`, `scripts/run_live_smoke.sh --strict --local-path-apply` (`335.68s`), the `sh scripts/run_tuning_release_gate.sh --live` wrapper (`923.79s`, `exit 0`, `acceptance_problems=[]`, `residual_resources=[]`), and a full direct-CLI `local_path`/vLLM tuning, attributed `models benchmark --trials 2`, rollout, `runtime verify`, `restore-plan`/`restore-verify`, `models update`, `models restart`, and `models delete` lifecycle with `id=30` restored and zero drift (superseding `2038acd`, `6e47bb1`, historical `8dd3eb1`, and `9d8e9d9` on `v2.3.0`). Independent blind `D1-D3` acceptance (`#6`), remaining host-agent `external_validation`, and official release sign-off (`#43`) remain open |
| Hugging Face | Implemented | Implemented; exact reference can skip inspection | Commit `41fa413` (`2026-11-30`) passed `sh scripts/run_live_smoke.sh --strict --hf-apply` (`348.1s`, `Qwen/Qwen2.5-0.5B-Instruct`, vLLM, same-target deploy, restricted LLM `models smoke`, and cleanup with zero drift) on `<GPUSTACK_URL>` (`v2.3.1`); scoped to that model and environment, while `#6` and `#43` remain open |
| ModelScope | Implemented | Implemented; exact reference can skip inspection | Commit `41fa413` (`2026-11-30`) passed `sh scripts/run_live_smoke.sh --strict --modelscope-apply` (`360.73s`, `Qwen/Qwen2.5-0.5B-Instruct`, vLLM, same-target deploy, restricted LLM `models smoke`, and cleanup with zero drift) on `<GPUSTACK_URL>` (`v2.3.1`); scoped to that model and environment, while `#6` and `#43` remain open |
| Catalog | Implemented | Selected native spec; unrepresentable constraints block | Not certified by another source's result |

On 2026-11-30, live `v2.3.1` acceptance on commits `7fd0737` and `41fa413` (identical `148`-file runtime source) ran against `<GPUSTACK_URL>` running GPUStack Server `v2.3.1` (`git_commit: 458030e`, `cluster_id=1`, CUDA worker `DELLWorkstation235` with `RTX PRO 6000 Blackwell Workstation Edition`, and NPU worker `worker-npu` with 8x `910B3`), covering Tier 1-2, empty-node worker maintenance, `--local-path-apply`, `run_tuning_release_gate.sh --live`, `--hf-apply`, `--modelscope-apply`, and the direct-CLI `local_path`/vLLM tuning and recovery lifecycle on `DELLWorkstation235`. Historical runs on 2026-11-29 (`2038acd`, `6e47bb1` on `v2.3.1`), 2026-11-28 and 2026-11-29 (`8dd3eb1` on `v2.3.1`), 2026-11-21 (`9d8e9d9` on `v2.3.0`), and 2026-11-25 (`d7a9717` on `v2.3.0`) ran on macOS arm64 with Python 3.12.12 over native HTTPX; earlier September records used Server `v2.2.3` and `vLLM v0.28.0-custom`. Python 3.11 and Linux are covered by hosted CI (runs `46333210528` through `46421047432`); Linux client live runs, Ascend NPU model execution, multi-worker distributed PD instances, native Windows, and embedded worker-thread execution are not certified. Runtime package metadata sets `requires-python = ">=3.11"`, while the optional `[dependency-groups].upstream` test dependency stays pinned to `<3.13`; installability alone does not establish runtime support.

The first release does not certify arbitrary restoration configurations, non-empty-node Worker maintenance writes, interactive `deploy` creation paths, or historical September 25 native target fallback/deletion failures. On `2026-11-30`, commits `7fd0737` and `41fa413` recorded single-node CUDA `v2.3.1` live runs for empty-node `workers update --maintenance`, direct-CLI `local_path`/vLLM rollout activation, and Tier 2 isolated multi-target fallback checks; existing commands keep their safeguards, and broader release claims require matching acceptance evidence.

Historical SGLang and small-model results cover only their recorded wheel, model and environment. Independent D1-D3 and current publication conditions are unchanged.

The historical all-command check does not certify the current candidate. The Oct 31 72-command live ledger and unexecuted cases are in the [validation summary](../release/validation.md), and the original ledger remains in the local archive. The current CLI exposes `81` registered commands across `17` top-level groups (`79` dedicated `--pretty` renderers; `23` write-confirmation commands: `21` canonical `--yes` including `deploy` and `2` canonical `--confirm` on `deploy apply` and `models rollout apply`, with `--yes`/`--confirm` aliased across all `23`; `0` locally blocked command stubs; `22` accepting `--dry-run`; `44` `api_surface` entries; `7` `--output jsonl` streaming commands combining `1` `--follow` and `6` `--watch`; and `10` `--sort-by` list commands).

## Statuses

| Status | Meaning | Agent action |
| --- | --- | --- |
| `supported` | The named schema or observation has the evidence stated alongside it. Release certification still requires the identified pair's acceptance record. | Use only evidence relevant to this command; schema support does not grant permission. |
| `unsupported` | The Server or the release pair does not expose the required contract. | Stop and report the missing capability. |
| `forbidden` | The endpoint exists but the selected credential or scope cannot use it. | Preserve the authorization result and request an authorized scope. |
| `unknown` | Evidence is missing, contradictory or stale for the requested operation. | Do not infer support or retry a write through another path. |

`cluster.observations` retains the cluster and Worker collection statuses and counts; unavailable counts are null. `cluster.complete=false` means its arrays contain only partial observations, not proof of empty resources. A missing or ambiguous visible selection is unknown, not proof of an unsupported Server. The aggregate environment status is not a universal authorization gate.

`server.scoped_key` checks the collection POST and its actual request schema, including bounded local references. Response-only fields cannot establish create support. `permissions.create_scoped_key` remains unknown because discovery does not perform a write probe. Read permissions remain independently visible.

## Capability rows

| Capability | CLI surface | Required evidence | Current boundary |
| --- | --- | --- | --- |
| Management API | `capabilities`, resource commands | `/v2` OpenAPI or the declared legacy path before a request | Supported only for paths and methods observed in the contract (`capabilities` still probes Server `/v2/benchmarks` read-only). |
| Model-file inspection & reset | `models {files,file-get,file-reset}`, `models inspect --probe-remote` | Readable `/v2/model-files` pagination (`--watch*`, `--sort-by`); non-`ready` reset check | Read-only file inspection and non-`ready` reset; model file creation, updates, deletion, and bulk YAML export stay in the GPUStack Web UI or IaC (`models snapshot` + `restore-plan` cover single-model baselines). |
| Model instance observation | `instances {list [--model NAME_OR_ID --model-id ID],get [--check-configuration],log-options}`, `models logs --offset/--limit` | `/v2/model-instances` pagination (`--model`, `--model-id`) and `--watch*` (no `--sort-by`), `/v2/model-instances/{id}/log-options`, HTTP `409` `configuration_stale` mapping, `X-Log-*` window parsing, `--download-to`/`--output-file`/`--save-to` (`--worker-id` requiring `--source`), and secret scrubbing across `state_message`, `cache_config`, `legacy_stop`, and subordinate `arguments` | Verified against `gpustack==2.3.1` schemas, local HTTP mocks, and `6e47bb1` live `v2.3.1` Tier 2/3 checks on `<GPUSTACK_URL>` (`instances list/get/log-options` and `models logs --download-to` `0600` passed). |
| Multi-spec evaluation | `deploy evaluate --body-file evaluation.json` | Explicit positive `cluster_id` with `1..20` JSON/YAML `model_specs` entries evaluated via `POST /v2/model-evaluations` | `cluster_id=None` remains excluded because of upstream `ClusterFilter`/PD cross-tenant bug. |
| Clusters, workers, GPU devices & backends | `clusters {list,get,access,topology}`, `workers {list,get,update}`, `gpu-devices {list,get}`, `backends {list,catalog,get}` | Read-only cluster access/topology, `/v2/inference-backends/list` catalog, `clusters list --gpu-instance-enabled --sort-by`, `workers/gpu-devices` `--watch*`/`--sort-by`, and `workers update --maintenance {enabled,disabled}` + `--maintenance-message` | Read-only cluster, worker, GPU device, and backend queries plus live empty-node `workers update --maintenance enabled/disabled` passed on `7fd0737` against `<GPUSTACK_URL>` (`v2.3.1`); `workers update` is narrowed to maintenance mode only; cluster/backend CRUD and worker deletion/labels/privatekey stay in the Web UI or IaC. |
| Model discovery (`v2.3.1`) | `models {catalog,pd-modes [--resolve],draft-models,my-models}` | Read-only `/v2` schema and endpoint responses plus `/v2/pd-modes/resolve` (with 404 fallback); `--sort-by`/`--watch*` on `my-models` only | Verified against `gpustack==2.3.1` schemas, local HTTP mocks, and `7fd0737` live `v2.3.1` Tier 2 read-only checks on `<GPUSTACK_URL>`; `cache-metrics`, `spanning-roles`, and `adapters` are excluded from the CLI. |
| External model providers | `model-providers {list,get}` | Read-only provider list (`--name`, `--search`, `--sort-by`) and get with SHA-256 `api_tokens` masking | Read-only in the CLI; creating, updating, deleting, or probing providers stays in the GPUStack Web UI or IaC. |
| Model routes | `routes ...` (`--plugins-json` on `create`/`update`) | Route endpoint methods, route-name schema, plugin allowlist (`least-load`, `session-affinity`, `decision-service`, plus `lb` on `update`), and readback for writes | Route names must start with a letter, end with a letter or number, and exclude `/`; `routes create` rejects `lb` until readback is exposed. |
| Route targets | `route-targets {list,get,update,delete,set-fallback}`, route replacement | Target schema, owner and relationship checks, write readback, and `gpustack-lb-typesafe` decision guard | Supports `--provider-id`, `--overridden-model-name`/`--clear-overridden-model-name`, `--max-running-requests`/`--clear-max-running-requests`, and `--weight`; `route-targets create` is excluded from the CLI. |
| Target concurrency limit | `route-targets update --max-running-requests` / `--clear-max-running-requests` | Server `v2.3.1` schema plus write and readback evidence for `max_running_requests` | Implemented with readback verification and clearing support; both `--max-running-requests` and `--clear-max-running-requests` passed on `7fd0737` against `<GPUSTACK_URL>` (`v2.3.1`). |
| Bounded inference | `models smoke`, `models benchmark`, runtime verification | Restricted credential, route attribution and bounded request evidence (`smoke` covers `llm`, `embedding`, `reranker`, `decision`; `benchmark` covers `/v1/chat/completions`) | Does not prove configuration activation or performance improvement by itself; non-LLM `models smoke` stays `not_run` on `<GPUSTACK_URL>` because no ready embedding, reranker, or decision route is provisioned. |
| Excluded CLI surfaces | None (server-side `benchmarks` `/v2/benchmarks`, infra CRUD on `clusters`/`backends`/`model-providers`/`workers`, `models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}`, `route-targets create`, `dashboard`, `usage`, `cache-services`, `deploy evaluate` `cluster_id=None`, `/v2/models/import`, `/v2/inference-backends/{all,backend_name/*}`, `from-yaml`, `registration-token`/`manifests`, `worker-pools`, `/v2/models/{id}/revisions`, `/dashboard` `302` routes, `SYSTEM` callbacks, `/v2/benchmark-proxy/*`, `/v2/ota-sources/cache-provider`) | Handled via GPUStack Web UI / IaC or replaced by client-side `models benchmark --trials` / `models snapshot` + `restore-plan` | Intentionally excluded from the `81`-command CLI surface (`execution_restrictions: {}`). |
| Full GPUStack feature parity | None | A separate command and lifecycle contract for each feature | Deferred; the CLI does not mirror the complete upstream control plane. |

## Known operation limitations

A historical 2026-09-25 run against `<GPUSTACK_URL>` (Server reported `v2.2.3`) returned HTTP 404 for native `route-targets set-fallback` and `route-targets delete` writes. Raw call records from that `v2.2.3` run are archived locally with the 2026-09-25 fresh-live receipts (wheel SHA-256 `e61bc18ea40d909135715600c0d90ca1b63b205ac7f191bd88ac10aa2e5e0988`). On 2026-11-21, an isolated single-target retest against `<GPUSTACK_URL>` after upgrading to GPUStack `v2.3.0` (wheel SHA-256 `a7f64c9e3f0a7c2a11cda9f5994143afad5bc8bcf3ab99610934f7e5d3e08444`) verified `route-targets set-fallback --status-code 5xx`, `route-targets set-fallback --clear`, and `route-targets delete` (`request_outcome=succeeded`, readback `verified` / `not_visible`). On 2026-11-30, commit `7fd0737` passed the two split tests on `<GPUSTACK_URL>` (`v2.3.1`): `test_v231_isolated_single_target_route_targets_lifecycle` covers `--max-running-requests`, fallback set and clear, and `route-targets delete` on one isolated target, and `test_v231_isolated_multi_target_fallback_exclusivity_and_partial_delete` covers dual-target fallback assignment, peer-clearing, `--clear`, and deleting one target while the other remains (an isolated round-trip also verified `--clear-max-running-requests`). They supersede the earlier 2026-11-29 `2038acd` and `6e47bb1` runs and historical `8dd3eb1` on 2026-11-28 and 2026-11-29; older `v2.2.x` deployments without upstream commit `060323ac3e83f8d00a23db8dbd28cf94b5d0750d` can still return HTTP 404.

The CLI preserves the native failures and does not silently replace a parent route's entire target set. Such a compatibility operation requires separate review of permission scope, complete target differences and concurrent writers; it is not a verified release capability. Independent deployment, recovery and other command checks do not depend on relabeling these failures as passes.

## Upgrade procedure

### Schema adaptation scope

`capabilities --local` lists installed CLI interfaces without loading connection
settings; it does not assess Server support. For model updates,
`capabilities --resource models --operation update [--field NAME]` reads only
OpenAPI and retains schema evidence. A missing declaration remains unknown;
registration and `patch=true` do not prove permission or runtime activation.

To use a model field from a newer Server, read the actual PUT request definition
with `capabilities`, then submit an exact value through an existing option or
`models update --patch-file`. Discovery reuses OpenAPI without generating commands
or inserting defaults. See the [CLI specification](../specs/gpustack-cli-mvp-spec.md)
for validation and output.

| Operation | Field support and limits |
| --- | --- |
| Read | Response fields provide observations; their presence does not establish writability. |
| Write | The actual request declares the field and the CLI permits it. Unknown patch values are schema-validated and independently read back after writing. Permission and runtime activation need separate evidence. |
| Deployment planning | Uses the reviewed ModelSpec inputs. A newly patchable field does not automatically enter deployment plans. |
| Snapshot and complete restoration | Uses reviewed field-preservation policies. Unmodeled writable fields block claims of complete restoration. |

OpenAPI can be disabled. Some source endpoints use `include_in_schema=False`, and
Server configuration controls whether extended endpoints appear in the schema.
Missing schema leaves support unknown; declared endpoints still require permission
and operation evidence. The array definition of `backend_parameters` does not
enumerate native backend options or prove activation or optimal performance.
Complete GPUStack API parity remains outside this adaptation.

### Native target 404: retest after the Server upgrade

On 2026-09-27, the user deferred the `route-targets set-fallback` and
`route-targets delete` failures as a Server-side issue. CLI repair work and live
retries for these failures are paused. The isolated-resource test from that day
remains failure evidence. Both operations remain uncertified; deferral is neither
a fix nor an acceptance pass.

The local upstream checkout contains commit
`060323ac3e83f8d00a23db8dbd28cf94b5d0750d`, which adds
`selectinload(ModelRouteTarget.model_route)` to both handlers. This fixes an
unloaded parent route being treated as missing by the visibility check. Whether
the test deployment contains that fix is unverified; source evidence does not
establish the deployed build or the cause of an individual failed request.

On 2026-11-21, after `<GPUSTACK_URL>` upgraded to GPUStack `v2.3.0`, isolated single-target CLI validation (`wheel_sha256=a7f64c9e3f0a7c2a11cda9f5994143afad5bc8bcf3ab99610934f7e5d3e08444`) confirmed native `route-targets set-fallback` (`5xx` and `--clear`) and `route-targets delete` succeeded with verified readback while leaving existing routes unchanged. When evaluating another upgraded Server or multi-target route:

1. Record the actual Server image digest or commit, check for this fix, and record the tested CLI build identity.
2. Use isolated route/target resources within a separately confirmed test scope; capture a baseline and leave existing business bindings unchanged.
3. Verify fallback assignment and effects on the other targets of the same route, then native deletion and its readback. Save request times and Server logs.
4. Clean up only resources created by this test, confirm original resources are unchanged, and update the matrix from observed results. If 404 persists, retain evidence without switching paths or replacing the parent's entire target set.

This decision does not authorize an immediate upgrade, restart or remote write,
and does not waive other acceptance gates.

### General upgrade checks

1. Record the target GPUStack Server version (and optional `[dependency-groups].upstream` test pin) with the CLI and Skill artifact.
2. Capture the relevant OpenAPI schemas and response fixtures without secrets.
3. Add or update contract tests for paths, fields, pagination, write outcomes and
   readback.
4. Run the focused unit and local HTTP suites, then perform the tagged live checks
   required by the release checklist.
5. Add a matrix row only for the evidence that passed. Keep other capabilities
   `unknown` or `unsupported`.

The matrix is a release boundary, not a tuning policy. Candidate selection,
measurement interpretation and adoption remain Agent and Skill responsibilities.
