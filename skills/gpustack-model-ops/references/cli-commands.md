# GPUStack CLI command reference

See [api-boundary.md](api-boundary.md) for API and ownership boundaries, and [execution.md](execution.md) for JSON envelopes and exit codes. Run `gpustackctl <command> --help` when exact flags matter.

## API surface map (`capabilities`)

This table mirrors `data.environment.capabilities.cli.api_surface` (`44` entries) from `gpustackctl capabilities --output json` (use `--compact` or a targeted `--jq` path to keep output short). Under `data.environment.capabilities.cli.api_surface`, `execution_restrictions` stays `{}` (`0` locally blocked command stubs). `release_certification.status` stays `unknown` (`reason=not_assessed_by_capabilities`), while Server schema and credential checks appear under `server` and `permissions` (including a read-only Server `/v2/benchmarks` capability probe). For offline schema discovery, run `gpustackctl capabilities --local --schema --no-input --output json --compact` (compact schema by default; add `--full-schema` for complete option descriptions, or `--command "deploy plan"` / `--command "deploy"` to filter by command or group prefix) to inspect `arguments_schema`, `flags` (or `options` with `--full-schema`), `side_effect`, and `cli.global_options`; unknown paths exit `2` (`unknown_cli_command`), and `--schema` or `--command` without `--local` returns `argument_error` (`capability_query_conflict`).

| Command family | Type | GPUStack resources |
| --- | --- | --- |
| `capabilities` | read | OpenAPI, clusters, workers, inference backends, models, model files, routes, API keys |
| `config check` | read | OpenAPI, clusters, users, organizations, API keys (`--check-tenant` checks tenant/key ownership; `--probes` checks `/healthz`, `/readyz`, `/version`) |
| `config whoami` | read | users, organizations, API keys (`GET /v2/users/me`, `/v2/users/me/organizations`, bounded `/v2/api-keys` check) |
| `status` | read | clusters, workers, GPU devices, models, model routes (`scope="tenant"`, `--cluster-id`) |
| `deploy` | mixed | clusters, model sets, model files, inference backends, model evaluations, models, routes, route targets |
| `deploy evaluate` | evaluation | model evaluations (`POST /v2/model-evaluations`, no deployment created) |
| `deploy plan` | mixed | clusters, inference backends, model sets, evaluations (new); models, routes, targets (changes) |
| `deploy apply` | write | models, routes, route targets, inference backends, cluster/evaluation rechecks |
| `models list/status/wait/logs` | read | models, model instances, routes, route targets |
| `models files` | read | model files |
| `models file-get` | read | model files |
| `models file-reset` | write | model files (`POST /v2/model-files/{id}/reset`; rejects `ready`) |
| `instances list/get` | read | model instances (`/v2/model-instances`, supports `--model NAME_OR_ID` / `--model-id ID` and `?check_configuration=true`) |
| `instances log-options` | read | model instance log workers and sources (`GET /v2/model-instances/{id}/log-options`) |
| `models resolve/inspect` | read | optional remote model sets/files; Hugging Face, ModelScope, and local inspection run offline |
| `models catalog/pd-modes/draft-models/my-models` | read | catalog sets, PD recipes (`--resolve`), draft models, accessible routes |
| `models scale/update/stop/restart/delete` | write | models, model instances, route targets |
| `routes list/get` | read | routes |
| `routes create/update/delete` | write | routes, route targets, model providers |
| `routes policy get` | read | route access policy and principal grants |
| `routes policy set` | write | route access policy and principal grants |
| `route-targets list/get` | read | route targets |
| `route-targets update/delete/set-fallback` | write | route targets |
| `model-providers list/get` | read | external model providers (hash-only `api_tokens`) |
| `api-keys list/get` | read | API keys |
| `api-keys create/update/delete` | write | API keys |
| `access create/show` | mixed | API keys, models, routes, route targets, model providers |
| `clusters list/get` | read | clusters |
| `clusters topology` | read | clusters (`/v2/clusters/{id}/topology`) |
| `clusters access` | read | cluster principal access grants (`GET /v2/clusters/{id}/access`) |
| `workers list/get/update` | mixed | workers (`update` sets `--maintenance` and `--maintenance-message` only) |
| `gpu-devices list/get` | read | GPU devices |
| `backends list/get` | read | inference backends |
| `backends catalog` | read | inference backends (`/v2/inference-backends/list`) |
| `models snapshot create` | read | OpenAPI, models, routes, route targets (saves private local file) |
| `models restore-plan` | read | OpenAPI, models, routes, route targets |
| `models rollout status` | read | rollout journal, models, instances, routes, route targets |
| `models rollout plan` | read | OpenAPI, models, instances, routes, route targets |
| `models rollout apply` | mixed | fixed instance deletions, observations, credential smoke preflight |
| `models runtime observe` | read | complete snapshot, current generations, bounded startup logs (optional `--result-file`) |
| `models runtime verify` | inference | instance generation, current startup logs, restricted inference |
| `models restore-verify` | inference | OpenAPI, models, routes, route targets, one restricted inference request |
| `models benchmark` | inference | OpenAPI, models, routes, route targets, bounded inference requests |
| `models smoke` | inference | `/v1/chat/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/systemone` |

## Command inventory (81 commands)

`gpustackctl` exposes `81` commands across `17` top-level groups (`23` write-confirmation commands: `21` canonical `--yes` and `2` canonical `--confirm`, with `--yes`/`--confirm` aliased across all `23`; `0` locally blocked command stubs; `22` accept `--dry-run`; `79` have dedicated `--pretty` renderers); local-only commands (`models snapshot show`, `configure`, `config {get,list,use,clear-key,delete}`, `completion`) stay outside `api_surface`:

| Group | Commands | Notes |
| --- | --- | --- |
| Config & discovery (10) | `configure`, `config {get,list,use,check,whoami,clear-key,delete}`, `capabilities`, `completion` | `clear-key`/`delete` support `--dry-run` and `--yes`; `config check`/`list`/`get` run under pure env-var overrides even if `config.toml` is `0644`; `config check` verifies TLS/auth (`--probes` checks `/healthz`, `/readyz`, `/version`); `config whoami` lists caller identity and visible orgs; `capabilities --local` runs offline (`--schema` compact, `--full-schema`, `--command` prefixes). |
| Fleet overview (1) | `status` | Read-only `/v2` overview (`--cluster-id`, `--read-timeout`); `403`/`404` sections degrade partially. |
| Deployment (4) | `deploy`, `deploy {evaluate,plan,apply}` | Bare `deploy` requires a TTY; headless `deploy --spec-file` (JSON/YAML/`-` stdin) or exact `--model` + `--cluster-id` requires `--yes`/`--confirm` (or `--dry-run`) under `--no-input`/non-TTY and rejects fuzzy or multi-candidate resolution; `evaluate` assesses 1..20 specs (JSON/YAML); `deploy` and `apply` support `--dry-run`, `deploy` takes `--yes`/`--confirm`, and `apply` takes `--confirm`/`--yes` (`--wait`, `--result-file`). |
| Models: read (13) | `models`, `models {resolve,inspect,catalog,pd-modes,draft-models,my-models,list,files,file-get,status,wait,logs}` | Bare `models` falls back to `models list` in non-TTY / `--no-input`. `list`, `files`, and `my-models` take `--sort-by` and `--watch*`; `catalog` (`--search`, `--categories`), `pd-modes` (`--resolve`), and `draft-models` take neither `--sort-by` nor `--watch*`; `my-models` filters by `--state`, `--search`, and `--categories`; `logs` takes `--offset`/`--limit`, `--source`, `--download-to`/`--output-file`/`--save-to` (`--worker-id` download requires `--source`), and `--follow`. |
| Models: write (6) | `models {file-reset,scale,update,stop,restart,delete}` | All 6 accept `--yes`/`--confirm` and `--dry-run`; `file-reset` resets non-`ready` model files; `update` accepts `--wait*`/`--progress` and `native_anthropic_api: true`. |
| Instances (3) | `instances {list,get,log-options}` | Read-only (`/v2/model-instances`, `--read-timeout`); `list` accepts `--model NAME_OR_ID`, `--model-id ID`, `--worker-id`, `--cluster-id`, `--state`, and `--watch*` (no `--sort-by`); `get --check-configuration` maps `409` to `configuration_stale`; `log-options` lists log workers and sources. |
| Models: inference (2) | `models {smoke,benchmark}` | Restricted inference keys. `smoke` covers `llm`/`embedding`/`reranker`/`decision`; `benchmark` calls `/v1/chat/completions`. |
| Snapshots & rollout (9) | `models snapshot {create,show}`, `models {restore-plan,restore-verify}`, `models rollout {plan,status,apply}`, `models runtime {observe,verify}` | `rollout apply` accepts `--confirm`/`--yes`, `--dry-run`, `--allow-downtime`, and `--observation-only`. `snapshot show` is local; `verify`/`observe` accept `--result-file`. |
| Routes (7) | `routes {list,get,create,update,delete}`, `routes policy {get,set}` | `list` takes `--name`, `--search`, `--categories`, and `--sort-by` (no `--watch*`); `create`/`update` take `--plugins-json`; writes take `--yes`/`--confirm` and `--dry-run` (`create`/`update`/`delete`/`policy set`). |
| Route targets (5) | `route-targets {list,get,update,delete,set-fallback}` | `list` takes `--name`, `--search`, `--route-name`, `--model-id`, `--provider-id`, and `--sort-by` (no `--watch*`); explicit IDs; `update`/`delete`/`set-fallback` take `--yes`/`--confirm` or `--dry-run`. |
| Model providers (2) | `model-providers {list,get}` | Read-only external provider inspection (`api_tokens` masked as SHA-256 hashes); `list` takes `--name`, `--search`, and `--sort-by` (no `--watch*`). |
| Access & keys (7) | `access {create,show}`, `api-keys {list,get,create,update,delete}` | `api-keys list` takes `--user-id`, `--search`, and `--sort-by` (no `--watch*`); `api-keys create`/`update`/`delete` support `--dry-run`; `api-keys update` takes `--clear`; writes take `--yes`/`--confirm` (use `api-keys delete` to remove a key). |
| Clusters (4) | `clusters {list,get,access,topology}` | Read-only cluster inspection; `list` takes `--name`, `--search`, `--mine`, `--gpu-instance-enabled`, and `--sort-by` (no `--watch*`); `access` reads `/v2/clusters/{id}/access`; `topology` reads `/v2/clusters/{id}/topology`. |
| Workers (3) | `workers {list,get,update}` | `list` takes `--cluster-id`, `--name`, `--uuid`, `--me` (paginated only; rejected locally with `--watch`), `--label`, `--sort-by`, and `--watch*`; `update` edits `--maintenance {enabled,disabled}` and `--maintenance-message` only (`--dry-run` or `--yes`/`--confirm`). |
| GPU devices (2) | `gpu-devices {list,get}` | Read-only (`--read-timeout`); `list` takes `--sort-by` and `--watch*`; `get` takes Server string `ID` or `--id ID`. |
| Backends (3) | `backends {list,catalog,get}` | Read-only backend inspection; `list` takes `--include-deprecated`, `--community`, `--backend-source`, and `--search` (no `--sort-by` or `--watch*`); `catalog` reads `/v2/inference-backends/list` (`--cluster-id`). |

## Selectors, short options, and confirmations

All `23` write-confirmation commands accept `--yes` and `--confirm` interchangeably (`21` default to `--yes`; `deploy apply` and `models rollout apply` default to `--confirm`). Interactive TTY runs without `--no-input` prompt `Proceed? [y/N]: ` on stderr (except `deploy`, which enters its plan-review menu), while `--no-input` and non-TTY runs require explicit `--yes` or `--confirm` (checked before config errors, exiting `6`). All `22` `--dry-run` commands (all `23` confirmation commands except `access create`) run preflight and redacted diff previews without `--yes` (`request_outcome="not_sent"`). Scripts must pass full option names (`--output`, `--yes`, `--confirm`, `--cluster-id`). `--compact` prints single-line JSON and conflicts with `pretty` or `jsonl`. `--jq` supports `.`, `[idx]`, `[]`, `?`, `|`, `//`, `length`, `keys`, `values`, `type`, `first`, `last`, `map(...)`, `select(...)` up to 500 characters (object-literal `{...}` construction is unsupported), and works with `--pretty`. `--output jsonl` works across all `7` streaming commands (`1` `--follow` log stream on `models logs` and `6` `--watch` list commands: `models list`, `models files`, `models my-models`, `instances list`, `workers list`, and `gpu-devices list`, including SSE and `PaginatedList` snapshots). All `10` `--sort-by` list commands (`models list`, `models files`, `models my-models`, `routes list`, `route-targets list`, `model-providers list`, `api-keys list`, `clusters list`, `workers list`, and `gpu-devices list`) map to Server endpoints with `uses_order_by=True`; combining `--sort-by` with `--watch` strips `sort_by` and emits `watch_sort_by_ignored`. `workers list --me --watch` is always rejected locally before connecting. `models update --wait` polls readiness (`--wait-timeout`, `--wait-interval`, `--progress`) and rejects `replicas=0`. `completion SHELL` generates offline completion scripts.

`-o FORMAT` sets `json`, `pretty`, or `jsonl`. `-f` accepts JSON or YAML (`-` for stdin where supported) and maps to `--spec-file` (`deploy`), `--file` (`deploy plan`), `--plan-file` (`deploy apply`), `--body-file` (`deploy evaluate`), `--patch-file` (`models update`), `--snapshot-file` (`models {snapshot show,restore-plan,runtime observe}`), `--rollout-file` (`models rollout {apply,status}`), `--receipt-file` (`models {rollout plan,runtime verify,restore-verify}`), `--prompts-file` (`models benchmark`), and `--follow` (`models logs`). `--output-file` works as an alias for `--save-to` (plan, snapshot, restore-plan, rollout plan, and `models logs` download) and `--result-file` (`deploy`, `deploy apply`, `deploy evaluate`, `models benchmark`, `models restart`, `models runtime {observe,verify}`, `models restore-verify`, and `routes create`).

| Command set | Selector rules (positional and flagged selectors are mutually exclusive) |
| --- | --- |
| `models {status,wait,logs,scale,stop,restart,update,delete}` | Positional `ID_OR_NAME` maps numeric values (`10`) to `--id` (`<= 0` fails locally) and non-numeric strings to `--name`; pass `--name 10` for numeric deployment names or `--route` for routes. |
| `access {create,show}`, `models {smoke,benchmark,snapshot create}` | Positional route name maps to `--route ROUTE`. |
| `routes {get,delete,policy get,policy set}`, `model-providers get`, `clusters {get,access,topology}`, `workers {get,update}`, `backends get`, `api-keys {get,delete}` | Accept positional `ID_OR_NAME`, `--id ID`, or `--name NAME`. Signed integers select IDs (`<= 0` fails locally); `--name` forces exact match; `routes` matches `effective_name` with `/`; ambiguous names return `user_action_required`. |
| `routes update`, `api-keys update` | Accept positional `ID_OR_NAME` or `--id ID` only (`--name`/`--new-name` renames routes on `routes update`; `api-keys update` rejects renaming). |
| ID-only and special selectors | Positive int `ID`/`--id ID`: `route-targets {get,update,delete,set-fallback}`, `instances {get,log-options}`, `models {file-get,file-reset}`; `instances list --model NAME_OR_ID` / `--model-id ID`; string ID: `gpu-devices get`. |

## Excluded operations and execution restrictions

`capabilities` returns `execution_restrictions: {}` (`0` locally blocked command stubs). The following operations are excluded from the CLI and handled in the GPUStack Web UI, IaC, or client-side commands (see [api-boundary.md](api-boundary.md) and [maintenance.md](maintenance.md)):

- Server-side `/v2/benchmarks` jobs (`benchmarks {list,get,results,profiles,logs,create,stop,delete}`); client `models benchmark --trials` covers bounded `/v1/chat/completions` comparisons, and `capabilities` still probes Server `/v2/benchmarks` read-only.
- Infrastructure writes: `clusters {create,update,delete,set-default,topology-locations}` and `clusters topology --preview-file`, `backends {create,update,delete}`, `model-providers {create,update,delete,get-models,test-model,test-decision-model}`, `workers {delete,label-options,labels,privatekey}`, and rename or label edits on `workers update`.
- Model file and auxiliary operations: `models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}` (use `models snapshot create` + `models restore-plan` for recovery baselines and `deploy evaluate` / `deploy plan --spec-file` for multi-worker role evaluation) and `route-targets create` (`deploy apply` creates model targets).
