# Execution and result reference

Shared guardrails and stop rules live in [SKILL.md](../SKILL.md); read the task reference linked there before acting, and run `<command> --help` for exact flags.

## Preconditions

Configure a local profile or set `GPUSTACK_URL` (management `/v2` and inference `/v1` resolved below any `/prefix` without duplicating `/v2`) and `GPUSTACK_API_KEY`:

```bash
gpustackctl configure --profile dev --url https://gpustack.example.com --api-key-file /private/path/management.key --no-input
gpustackctl --profile dev config get --no-input --output json
```

- Offline commands (no GPUStack settings required): `models resolve --sources huggingface,modelscope`, exact Hugging Face/ModelScope or `--local-path` `models inspect`, `models snapshot show`, `capabilities --local` (compact schema by default with `--schema`, full descriptions with `--full-schema`, and exact paths or group prefixes with `--command`), `completion`, `configure`, and `config {get,list,use,clear-key,delete}`.
- Optional settings and precedence: `GPUSTACK_PROFILE`, `GPUSTACK_ORGANIZATION_ID`, and `GPUSTACKCTL_STATE_DIR` follow `--profile` > `GPUSTACK_PROFILE` > `default_profile` > `"default"` > sole profile (`--organization-id` overrides `GPUSTACK_ORGANIZATION_ID` via `X-Organization-Id`, though a pinned API key may still resolve to its owner on Server). When both `GPUSTACK_URL` and `GPUSTACK_API_KEY` are set in the environment without `--profile` or `GPUSTACK_PROFILE`, `config check`, `config list`, `config get`, and all API commands succeed even when `config.toml` is `0644` or omits `default_profile` (`config check` still warns with `chmod 600 <path>` and valid follow-up commands). Partial env overrides or explicit profiles validate `config.toml` strictly.
- File security and formats: `config.toml` (`<= 1,000,000` bytes) and `--api-key-file` inputs (`<= 8,192` bytes) require safe ownership and permissions without symlinks, FIFOs, or extra hardlinks (`--api-key-stdin` reads piped stdin only). Tier 1 secret/state `-f` inputs (snapshots, plans, receipts, rollout journals) require `0600`; Tier 2 spec/eval/patch/prompt inputs allow `0644` unless secrets are present. Structured `-f` inputs accept JSON, YAML, or `-` stdin. Live checks only need `/v2` and `/v1` reachable at `GPUSTACK_URL`; a `404` never authorizes retrying a write on another path.

## Output contract and exit codes

Pass `--no-input --output json` on every automated call, including PTYs (`pretty` is TTY default). Bare `models` falls back to `models list` under `--no-input`/non-TTY, and headless `deploy` (`--spec-file` or exact `--model` + `--cluster-id`) requires `--yes`/`--confirm` unless `--dry-run` is passed (rejecting fuzzy or multi-candidate matches). `--jq` supports `.`, dotted names, `[idx]`, `[]`, `?`, `|`, `//`, `length`, `keys`, `values`, `type`, `first`, `last`, `map(...)`, `select(...)`, and works with `--pretty`. Streaming commands (`1` `--follow` log stream on `models logs` and `6` `--watch` list commands: `models list`, `models files`, `models my-models`, `instances list`, `workers list`, and `gpu-devices list`, including SSE and `PaginatedList` snapshots) accept `--output jsonl` or `--pretty`; single-snapshot commands reject `--output jsonl` with exit `2`. Plan, snapshot, restore-plan, rollout plan, and `models logs` download commands accept `--output-file` and `--save-to` interchangeably (`--output-file` also aliases `--result-file`). Top-level JSON returns `ok`, `summary`, `data` (kept on errors when observations exist), `warnings`, `errors` (`code`, `message`, `details`), and `meta` (`command`, `output`, `version`, artifact paths, and `follow_up` with `authorization="not_granted"`).

| Exit code | Common error codes | Meaning and caller action |
| --- | --- | --- |
| `0` | none | Success; read `data` and `warnings` (all `10` `--sort-by` commands apply server sorting to paginated list snapshots via `uses_order_by=True`; `--watch` streams strip `sort_by` and emit `watch_sort_by_ignored`) |
| `1` | `dependency_error`, `unexpected_error` | Upstream/client capability gap (such as unverified key scope) or internal failure; check cleanup details |
| `2` | `argument_error`, `validation_error` | Bad flags/input, schema rejections, or `capability_query_conflict` |
| `3` | `config_error` | Invalid `config.toml`, missing URL/key, invalid TLS CA (`tls_ca_invalid`), or `state_directory_unavailable` |
| `4` | `api_error`, `remote_not_found`, `remote_unavailable`, `remote_access_denied`, `read_timeout`, `unsupported_response`, `write_observation_failed`, `write_outcome_unknown`, `deployment_configuration_unverified` | Remote error, missing resource or endpoint (`404`; inspect `errors[0].details.status_code` and `path`), auth denial (`401`/`403`), schema error (`sdk_validation_failed`), read timeout (`complete=false`), or unconfirmed write; observe state without replaying mutations |
| `5` | `plan_invalid`, `plan_expired` | Unsupported plan version, expired TTL, or hash mismatch; regenerate and review a new plan |
| `6` | `user_action_required`, `wait_timeout` | Missing `--yes`/`--confirm` in `--no-input`/non-TTY mode (`confirmation_required*`, checked before `config_error`), declined TTY `[y/N]` prompt, ambiguous selector, readiness timeout, or `readiness_blocked` |
| `130` | `interrupted` | Unhandled `SIGINT`; inspect target state before retrying any write |

Always read `errors[0].code`, `errors[0].details.reason`, and `request_outcome` (`not_sent`, `failed`, `succeeded`, `unknown`); nonzero exit codes alone never prove nothing changed on Server.

## Read deadlines and private files

- `--read-timeout SECONDS` (default `30s`) bounds the full handler on read commands (`api-keys {list,get}`, `route-targets {list,get}`, `model-providers {list,get}`, `workers {list,get}`, `gpu-devices {list,get}`, `routes {list,get,policy get}`, `clusters {list,get,access,topology}`, `backends {list,catalog,get}`, `instances {list,get,log-options}`, `models {catalog,pd-modes,draft-models,my-models,file-get}`, `status`, `configure --check`, `config {check,whoami}`, remote `capabilities`, `access show`); expiry exits `4` with `read_timeout` and `complete=false`.
- `--watch-timeout SECONDS` (default `60s`) governs `--watch` streams while `--read-timeout` applies only to non-watch reads. Watch timeouts are checked on per-read idle timeouts and incoming chunk boundaries, so periodic server heartbeats can extend wall time until the next chunk check.
- Collection reads check `totalPage`, page stability, and unique IDs up to `1000` pages / `100000` items (`inventory_incomplete`).
- Default state files write mode `0600` under `GPUSTACKCTL_STATE_DIR` (`~/.gpustackctl/plans|snapshots|receipts/`, `0700`); private JSON inputs reject duplicate keys, non-finite numbers, and files over `8,000,000` bytes. Save errors (`result_file_write_failed` / `result_file_close_failed`) keep stdout `data`; never rerun a remote write to fix a missing local file.

## Core output fields

| Command | Input | Returned `data` fields |
| --- | --- | --- |
| `configure`, `config {get,check,whoami,list,delete}` | Profile/URL/`--api-key-file`/`--check`/`--check-tenant`/`--probes` or `PROFILE --yes` | `data.config_file`, `data.profile`, `data.values`, `data.sources`, `data.healthy`, `data.checks` (including `server_probes` for `/healthz`, `/readyz`, `/version`), `data.principal`, `data.organizations`, `data.profiles`, `data.deleted` |
| `models {resolve,inspect}` | Query or `--candidate-id`/`--local-path` | `data.candidates`, `data.recommended_candidate_id`, model profile, `data.missing_evidence` |
| `models {files,file-get,file-reset}` | Filters (`--sort-by`, `--watch*`) or file `ID` (`--dry-run`, `--yes` on `file-reset`) | `data.items[*]`, `data.resource`, `data.observation` |
| `models {catalog,pd-modes,draft-models,my-models}`, `instances {list,get,log-options}` | Filters (`--resolve`, `--sort-by`/`--watch*` on `my-models`, `--watch*` on `instances list`), `--model NAME_OR_ID` / `--model-id ID`, instance `ID`, `--check-configuration` | `data.items`, `data.count`, `data.instance`, `data.configuration_fresh` (`409` maps to `configuration_stale`), `data.instance_id`, `data.workers` |
| `models list` | Search, state, cluster, backend, `--categories`, `--sort-by`, `--watch*` | `data.models`, `data.count`, `data.filters` |
| `deploy plan` | Exact reference/spec, positive `--cluster-id`, optional `--save-to` | `data.plan_id`, `data.plan_hash`, `data.status`, `data.blockers`, `data.cluster`, `data.evaluation`, `data.default_changes`, `data.reviewed_spec` |
| `deploy apply` | Reviewed plan, `--confirm`, optional `--wait`, `--result-file` | `data.server_evaluation`, `data.model`, `data.verification`, `data.route`, `data.wait`, `data.progress` |
| `models {status,wait,logs}` | Model selector, wait bounds, or log/download options (`--follow`) | `data.model`, `data.instances`, `data.routes`, `data.lifecycle_state`, `data.wait`, `data.logs`, `data.log_window`, `data.analysis`, `data.download`, `data.identity` |
| `models {smoke,benchmark}` | Ready route (`llm`/`embedding`/`reranker`/`decision`), restricted key | `data.smoke_success`, `data.protocol`, `data.endpoint`, `data.request_count`, `data.finish_reason`, `data.counts`, `data.metrics`, `data.comparison` |
| `models {snapshot,restore-plan,rollout,runtime}` | Verified route, private snapshot/rollout/receipt paths (`--confirm` on `rollout apply`) | `data.snapshot_file`, `data.plan_file`, `data.rollout`, `data.runtime_configuration`, `data.change_effect`, `data.instance_replacement`, `unverified_runtime_fields` |
| `models {scale,update,stop,restart,delete}` | Model selector and explicit flags (`--yes`, optional `--dry-run`/`--wait` on `update`) | `data.changed_fields`, `data.model_before`, `data.model_after`, `data.restart_required`, `data.restart`, `data.deleted`, `data.route_cleanup` |
| `access {create,show}` | `--route NAME` (`--yes` on `create`) | `data.access`, `data.api_key`, `data.snippets` |
| `routes`, `route-targets`, `model-providers`, `api-keys`, `clusters`, `workers`, `gpu-devices`, `backends` | Selectors, list filters (`--mine`/`--uuid`/`--me`/`--name`), `--sort-by` (where supported), `--watch*` (`workers`/`gpu-devices`), `clusters {access,topology}`, `--maintenance`, `--dry-run`, `--yes` | Resource lists/items, `data.changed_fields`/`diff` (`--dry-run`), `data.operation`/`phase`/`request_outcome`/`observation`/`resource` (confirmed writes), `data.resource.api_tokens` / `data.items[*].api_tokens` SHA-256 hashes, `data.resource.deleted` |

`data.identity` reports `server_url`, effective `organization_id`, `requested_organization_id`, resource IDs, and `configuration_revision` (excluding readiness counters and timestamps).

## Key cleanup

- On `dependency_error` from `access create`, keep any raw key hidden and report that GPUStack did not confirm `scope=["inference"]`, `allowed_model_names`, or `expires_at` (`api_key_expiry_unverified`).
- Read `errors[0].details.cleanup.request_outcome` and `cleanup.verification.resource`: `cleanup.succeeded == true` means accepted deletion and absence in the current context, while `cleanup.succeeded == null` marks unverified completion.
- When `cleanup_required=true`, keep `api_key_id` for read-only inspection (`api-keys list` / `api-keys get`); do not automatically delete, recreate or retry an unknown write, and never match keys by name or masked prefix alone.
- `api-keys create` without a returned secret reports `api_key_secret_unavailable` (`raw_key_available=false`); `api-keys update --clear` clears optional fields (`description`, `allowed_model_names`); `api-keys delete --id <api-key-id> --yes` deletes once without guessing locally whether an ID is system-managed or user-managed.

## Common Mistakes

Wrong:

```bash
gpustackctl deploy apply --source huggingface --model Qwen/Qwen3-8B
```

Why: `deploy apply` runs a saved plan file (`-f PLAN --confirm`) and rejects high-level deployment flags.

- Wrong: return `GPUSTACK_API_KEY` as a user inference key. Management keys hold admin privileges; create a restricted inference key via `access create`.
- Wrong: insert unverified `org/route` names into snippets or `allowed_model_names`. Qualified `org/route` queries must match a verified `effective_name`.
- Wrong: retry writes after `remote_unavailable` or `write_outcome_unknown`. Retrying writes risks duplicate models or keys; inspect the original target and receipts first.
