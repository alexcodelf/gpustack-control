# Upstream Support Matrix

Internal server endpoints are redacted as `<GPUSTACK_URL>`. Agents inspect `gpustackctl capabilities --output json` for runtime schema/inventory state; this matrix bounds release support claims ([ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md), [ADR-0028](../adr/0028-layered-architecture-and-canonical-primitives.md)).

## Release Baseline and Status Definitions

Runtime dependencies (`constraints/mvp.txt`, `requires-python >= 3.11`) pin `httpx==0.28.1`, `jsonschema==4.26.0`, and `truststore==0.10.4` with zero runtime `gpustack`, `pydantic`, or `kubernetes` imports. Optional schema alignment tests pin `gpustack==2.3.1` (`python_version < '3.13'`) in `[dependency-groups].upstream`, targeting GPUStack Server `v2.3.0` and `v2.3.1`. The CLI exposes `81` commands across `17` groups (`44` `api_surface` entries, `79` `--pretty` renderers, `23` confirmation commands, `23` `--dry-run`, `7` `--output jsonl` streaming, `10` `--sort-by` list commands via `uses_order_by=True`, `execution_restrictions: {}`).

| Status | Meaning | Agent action |
| --- | --- | --- |
| `supported` | Schema or observation evidence exists for that scope (separate from release certification). | Use only matching evidence; schema never grants permission. |
| `unsupported` | Server or CLI pair does not expose the contract. | Stop and report the gap. |
| `forbidden` | Caller credential or scope lacks permission (`401`/`403`). | Preserve auth result; request authorized scope. |
| `unknown` | Missing, partial, or stale evidence (`complete=false` retains partial cluster/worker counts as non-zero absence). | Never infer support or replay writes blindly. |

## Capability Matrix (`v2.3.0` and `v2.3.1`)

| Capability | CLI surface | Verified scope and boundaries |
| --- | --- | --- |
| Management & capability probes | `capabilities`, `config {check,whoami}`, `status` | `--local --schema` offline; Server probe includes read-only `/v2/benchmarks`, `/v2/users/me`, `/healthz`, `/readyz`, `/version`. |
| Deployment planning & apply | `deploy`, `deploy {evaluate,plan,apply}` | Server-assessed `plan_version: 1` with `backend_dependency` checks; `deploy evaluate --body-file` requires positive `cluster_id` (`1..20` specs). `roles`/`disaggregation`/`gather` planning stays `null`-only; `native_anthropic_api` supports `true`/`false`. |
| Model discovery & files | `models {resolve,inspect,list,catalog,pd-modes,draft-models,my-models,files,file-get,file-reset}` | `ModelFilePublic` on `2.3.0`/`2.3.1` exposes `worker_id` without `worker_name` (`reference_status=unknown` when unmapped). `file-reset` resets non-`ready` files; file CRUD and bulk export stay in Web UI / IaC. |
| Instances & logs | `instances {list,get,log-options}`, `models {status,wait,logs}` | `instances list --model NAME_OR_ID`/`--watch*`; `get --check-configuration` (`409` -> `configuration_stale`); `logs` supports `--offset`/`--limit`, `--source`, `--download-to` (`0600`), `--follow`, and secret scrubbing. |
| Lifecycle & recovery | `models {scale,stop,restart,update,delete}`, `snapshot`, `restore-plan`, `rollout`, `runtime`, `restore-verify` | Supports `v2.3.1` HTTP `202` stop-barrier `restart`/`delete`; `ModelPublic.deleted_at` protected; `no_changes` never clears pending runtime recovery; `vllm` startup-log checks return `matched`, while `SGLang`, `ascend_mindie`, `custom`, and other non-vLLM backends verify configuration projection and running instance generations under `configuration_and_instance_generation` (`generation_verified`), listing unchecked flags in `unverified_runtime_fields` with direct `parse_startup` unimplemented; safe single-line `run_command` supported in snapshots and plans. |
| Inference & access | `access {create,show}`, `api-keys`, `models {smoke,benchmark}` | Restricted `scope=["inference"]` keys; `smoke` covers `llm`, `embedding`, `reranker`, `decision` (`/v1/systemone`); `benchmark` covers `/v1/chat/completions` (`--trials 2..10`). |
| Routes, targets & providers | `routes`, `routes policy`, `route-targets`, `model-providers {list,get}` | `routes` supports `"decision"` and `--plugins-json`; `route-targets update` supports `--provider-id`, `--overridden-model-name`, `--max-running-requests`, `--weight`, and `--clear-*`; `set-fallback` verified on `v2.3.0`/`v2.3.1`; `route-targets create` excluded; `model-providers` read-only with SHA-256 `api_tokens`. |
| Clusters, workers, GPUs & backends | `clusters {list,get,access,topology}`, `workers {list,get,update}`, `gpu-devices`, `backends {list,catalog,get}` | `clusters`, `gpu-devices`, and `backends` (`catalog` via `/v2/inference-backends/list`) are read-only. `workers update` edits `--maintenance` and `--maintenance-message` only; `workers list --me --watch` blocked locally. |
| Excluded surfaces | None | Server `/v2/benchmarks`, infra CRUD (`clusters`, `backends`, `model-providers`, `workers {delete,labels,label-options,privatekey}`), `models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}`, `route-targets create`, `dashboard`, `usage`, `cache-services`, `/v2/models/{id}/revisions`, `SYSTEM` callbacks. |

## First Certification Target and Known Limits

The first release does not certify full GPUStack feature parity, non-empty-node Worker maintenance, Ascend NPU or multi-worker distributed PD execution, Windows/worker-thread hosts, or independent blind `D1-D3` operator acceptance.

| Source | Planning and creation | Historical live scope (`2026-11-30` `7fd0737`/`41fa413`, `v2.3.1`, superseded) |
| --- | --- | --- |
| `local_path` | Worker-visible absolute path | Single-node CUDA `local_path`/vLLM deploy, smoke, `run_tuning_release_gate.sh --live`, tuning/rollout/restore lifecycle on `<GPUSTACK_URL>`. |
| `huggingface` | Exact repo ID or `models resolve` | `--hf-apply` (`Qwen/Qwen2.5-0.5B-Instruct`, vLLM) on `<GPUSTACK_URL>`. |
| `modelscope` | Exact ID or `models resolve` | `--modelscope-apply` (`Qwen/Qwen2.5-0.5B-Instruct`, vLLM) on `<GPUSTACK_URL>`. |
| `catalog` | Selected Catalog spec (`gpu_filters` block) | Cluster-scoped Catalog plan checks covered; live Catalog `deploy apply` `not_run`. |

- Historical target `404` note: September 2026 runs on Server `v2.2.3` returned HTTP `404` on `route-targets {set-fallback,delete}` (fixed upstream by `selectinload(ModelRouteTarget.model_route)` and verified on `v2.3.0`/`v2.3.1`); older `v2.2.x` builds stay uncertified.
- Schema adaptation and upgrade checks: `capabilities --resource models --operation update [--field NAME]` discovers writable `ModelUpdate` OpenAPI fields without granting permission or extending snapshot/plan policies (disabled OpenAPI leaves support `unknown`). Before certifying a new Server version: record Server build digest and CLI/Skill hashes, capture sanitized OpenAPI/response fixtures, update contract tests, run `tests/unit -m ''` and targeted live gates, and keep untested rows `unknown` or `unsupported`. See [validation.md](../release/validation.md).
