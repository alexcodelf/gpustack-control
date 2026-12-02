# CLI and API boundaries

See [cli-commands.md](cli-commands.md) for command lookup and [execution.md](execution.md) for JSON envelopes and errors.

```text
user goal -> Agent / Skill -> gpustackctl CLI -> GPUStack API
```

The Skill selects existing CLI commands and reads their outputs without building raw HTTP calls, guessing endpoints, adding internal approval layers, or patching Server or Worker components. Management uses `/v2` and inference uses `/v1`, resolved beneath any proxy mount in `GPUSTACK_URL` (such as `https://host/gpu`) without duplicating `/v2`. A `404` never authorizes retrying a mutation on another path or rewriting a parent route.

## Server, CLI, and Agent responsibilities

| Layer | Owns | Does not own |
| --- | --- | --- |
| GPUStack Server | Authentication, RBAC/tenancy (`TenantContext`), scheduling, compatibility evaluation, native parameter checks, resource state | Local CLI profiles or Agent candidate research |
| `gpustackctl` CLI | Input/schema validation, pure-Python HTTPX transport (`httpx`, `jsonschema`, `truststore`), drift checks, credential protection, single-call limits, deterministic multi-step operations (`deploy plan/apply`, `models rollout`, `snapshot`/`restore-plan`, `runtime observe/verify`), JSON envelopes | LLM calls, parameter-search loops, adoption policies, quality ranking, cumulative cross-call quotas, or Server patches |
| Agent and Skill | Goal interpretation, documentation research, candidate selection, measurement order, causal interpretation, retain/restore recommendations | Bypassing CLI guards, inventing cumulative hard budgets in prose, or turning log guesses into runtime proof |

## Inspect capabilities and schema scope

Run `gpustackctl capabilities --local --output json` offline for registered commands and `execution_restrictions` (`server`, `permissions`, and `runtime` stay `unknown`). Once configured, query Server inventory and OpenAPI support:

```bash
gpustackctl capabilities --output json
gpustackctl capabilities --resource models --operation update --output json
gpustackctl capabilities --resource models --operation update --field scaling_schedule --output json
```

Capability states stay distinct: `supported` means evidence confirms the contract; `unsupported` means the Server does not expose it; `forbidden` means access was denied; `unknown` means evidence is missing, stale, or excluded (including `model_update_field_not_declared`, `model_update_request_schema_unverified`, or disabled OpenAPI). `capabilities` reports `execution_restrictions: {}` (`0` locally blocked command stubs) and still probes Server `/v2/benchmarks` read-only when inspecting Server endpoints.

`ModelUpdate` writeability comes from `data.environment.capabilities.server.model_update_fields`, never `ModelPublic` response fields. `patch=true` confirms schema declaration and CLI input validation (`schema_value_invalid` on bad values), while newly patchable OpenAPI fields do not automatically enter `deploy plan` or `models snapshot`/`restore-plan` policies. Missing GPUStack endpoints remain `unsupported` or `unknown`.

## Command groups and Server extensions

Choose the smallest command family matching the task:

| Intent | Command family |
| --- | --- |
| Check local config, TLS/proxy, `/openapi.json`, `/v2/clusters` auth, or caller identity/orgs | `config check`, `config whoami` |
| Inspect commands, Server OpenAPI, or cluster inventory | `capabilities` |
| Inspect fleet overview (`status`) | `status` |
| Assess 1..20 `model_specs` on a positive `cluster_id` (no deployment created) | `deploy evaluate` |
| Create or execute a deployment or change plan | `deploy plan`, `deploy apply`, `deploy` (interactive or headless) |
| Discover catalog sets, PD modes, draft models, or accessible routes | `models {catalog,pd-modes,draft-models,my-models}` |
| Observe or manage deployments, instances, and model files | `models ...`, `instances ...` |
| Manage routes and targets, or inspect external model providers | `routes ...`, `route-targets ...`, `model-providers {list,get}` |
| Inspect clusters, GPUs, backends, or manage Worker maintenance state | `clusters ...`, `workers {list,get,update}`, `gpu-devices ...`, `backends ...` |
| Manage inference access, API keys, or run client probes/benchmarks | `access ...`, `api-keys ...`, `models smoke`, `models benchmark` |

- `deploy evaluate` reports `data.status` (`compatible`, `incompatible`, or `partial`), `data.request_outcome`, and `data.remote_execution_unknown` (`evaluation_failed` when all specs fail; `evaluation_response_invalid` on malformed replies). Evaluations never reserve capacity or feed `deploy apply`, and failed checks never justify local compatibility guesses.
- Routes and plugins: `routes create` and `routes update` support `"decision"` routes (`POST /v1/systemone`) and `--plugins-json` (`least-load`, `session-affinity`, `decision-service`, plus `lb` on `update`). `route-targets update` accepts `--provider-id`, `--overridden-model-name`, `--max-running-requests`, and `--clear-*` (no `--plugins-json`). `routes list`, `models list`, `models catalog`, and `models my-models` filter with repeatable `--categories`.
- Discovery, files, and logs: `models {files,file-get,file-reset}`, `models logs --offset`/`--limit` and `--download-to`/`--output-file`/`--save-to`, `instances list` (supports `--model NAME_OR_ID`, `--model-id ID`, `--worker-id`, `--cluster-id`, `--state`, `--watch*`), `instances {get,log-options}` (`?check_configuration=true` mapping `409` to `configuration_stale`), `native_anthropic_api: true` on `ModelSpecBase`/`ModelUpdate`, and `config check --check-tenant` (detecting `X-Organization-Id` overrides) support model observation and diagnostics.
- Infrastructure and providers: `clusters {list,get,access,topology}`, `backends {list,catalog,get}`, `gpu-devices {list,get}`, `model-providers {list,get}` (hash-only `api_tokens`), and `workers {list,get}` are read-only. `workers update` edits `--maintenance {enabled,disabled}` and `--maintenance-message` only.
- Inference and client benchmarks: `models smoke` supports `llm`, `embedding`, `reranker`, and `decision` (defaulting empty/`unknown` to `chat_completions`, rejecting image/audio routes at preflight with `unsupported_route_category`, and restricting `--stream` to `chat_completions`). `models benchmark` runs bounded `/v1/chat/completions` load tests (`--trials 2..10`) for attributed A/B comparisons.

## Excluded operations and boundaries

- Cluster ID check: `deploy evaluate` requires `cluster_id > 0` because Server cluster filtering does not safely accept omitted cluster IDs.
- Intentionally excluded from CLI (handled via GPUStack Web UI / IaC or replaced by client-side CLI commands):
  - Server-side `/v2/benchmarks` jobs (`benchmarks {list,get,results,profiles,logs,create,stop,delete}`): client `models benchmark --trials` covers bounded `/v1/chat/completions` comparisons, while `capabilities` still probes Server `/v2/benchmarks` read-only.
  - Infrastructure provisioning and admin writes: `clusters {create,update,delete,set-default,topology-locations}` and `clusters topology --preview-file`, `backends {create,update,delete}`, `model-providers {create,update,delete,get-models,test-model,test-decision-model}`, `workers {delete,label-options,labels,privatekey}`, and rename or label edits on `workers update`.
  - Model file CRUD and auxiliary reads: `models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}` (`deploy apply` downloads files automatically; `models snapshot create` + `models restore-plan` cover single-model baselines; `deploy evaluate` and `deploy plan --spec-file` cover multi-worker role evaluation).
  - Route target append: `route-targets create` (`deploy apply` creates model targets, and `routes update --targets-json` replaces the complete target set; never emulate target append by rewriting a route silently).
- Additional unexposed Server paths: `/v2/dashboard*`, `/v2/usage/*`, `/v2/cache-*`, `/v2/models/import`, `/v2/inference-backends/all`, `/v2/inference-backends/backend_name/*`, cluster `registration-token`/`manifests`, `worker-pools`, `GET /v2/models/{id}/revisions` (commits state on read), internal worker callbacks (`POST /v2/benchmarks/{id}/{metrics,results}`, `PUT /v2/cache-service-instances/{id}`), `/v2/benchmark-proxy/*`, and `/v2/ota-sources/cache-provider` stay unexposed. Keep [SKILL.md](../SKILL.md) rules active across all command families.
