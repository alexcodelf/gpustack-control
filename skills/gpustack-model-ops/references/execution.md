# Execution, Setup, Access, and Maintenance

Use this guide under [SKILL.md](../SKILL.md) (`gpustackctl CLI -> GPUStack`); run `<command> --help` when exact flags matter.

## Install, Profiles, and Boundaries

- Install Skill via `npx skills add alexcodelf/gpustack-control` (`--copy` retains guides; Claude Code `/plugin marketplace add alexcodelf/gpustack-control`) and CLI via `pip install -c constraints/mvp.txt .` (`httpx`, `jsonschema`, `truststore`; Python `3.11+`, no `gpustack` SDK at runtime).
- Configure profiles offline with `--api-key-file` (`0600`/`0400`, read-only mounts, or K8s `Secret` `..data` symlinks) or `--api-key-stdin`, bind a reusable inference key file via `--inference-api-key-file PATH` (`""` clears), or remove a saved organization scope via `--clear-organization-id` (keeping `inference_api_key_file`): `gpustackctl configure --profile dev --url https://gpustack.example.com --api-key-file /private/key --inference-api-key-file /private/inference.key --no-input`. Profile precedence: `--profile` > `GPUSTACK_PROFILE` > `default_profile` > `"default"` > sole profile; inference key precedence: `--api-key-stdin` > `--api-key-file` > `GPUSTACK_INFERENCE_API_KEY_FILE` > `GPUSTACK_INFERENCE_API_KEY` > profile `inference_api_key_file` (never inherited across different Server URLs).
- Offline commands: `capabilities --local` (`--schema` compact Draft 2020-12, `--full-schema`, `--command PATH`; `execution_restrictions: {}` across `81` commands in `17` groups, `44` `api_surface` entries), `completion`, `configure`, `config {get,list,use,clear-key,delete}`, `models snapshot show`, and HF/ModelScope/local `models {resolve,inspect}`. `capabilities --resource models --operation update [--field NAME]` queries OpenAPI (`model_update_field_not_declared`, `capability_query_conflict`).
- Management uses `/v2` and inference uses `/v1` beneath any proxy mount in `GPUSTACK_URL`; a `404` never authorizes retrying writes on another path. `status` (`--cluster-id`) degrades partially on `403`/`404`. `config check` accepts `--check-tenant` and `--probes` (`/healthz`, `/readyz`, `/version`); `config whoami` reads caller identity and orgs.

## JSON Envelope, Deadlines, and Exit Codes

- Automated calls pass `--no-input --output json` (`--compact` for single-line; `--jq` supports `.`, `[idx]`, `[]`, `?`, `|`, `//`, `length`, `keys`, `keys_unsorted`, `values`, `type`, `first`, `last`, `empty`, `map(...)`, `select(...)`, implying `--output json` and emitting indented JSON with `--pretty`; `--output jsonl` applies to `7` streaming commands: `models logs --follow` + `6` `--watch` lists `models {list,files,my-models}`, `instances list`, `workers list`, `gpu-devices list`). `10` list commands support `--sort-by` (`uses_order_by=True`; `--watch` strips `sort_by`).
- `--read-timeout SECONDS` (default `30s`) bounds read handlers across up to `1000` pages / `100000` items (`inventory_incomplete`, exit `4`); `--watch-timeout` defaults to `60s`. `--progress` covers `11` wait-capable commands (`deploy`, `deploy apply --wait`, `models wait`, `models benchmark`, `models restart`, `models scale --wait`, `models stop --wait`, `models update --wait`, `models rollout apply`, `models restore-verify`, `models runtime verify`). Default `0600` artifacts live under `GPUSTACKCTL_STATE_DIR` (`<= 8,000,000` bytes; Tier 1 state files require `0600`; Tier 2 specs/evals/patches/prompts allow `0644` unless secrets exist).
- Exit codes: `0` success; `1` `dependency_error`/`unexpected_error`; `2` `argument_error`/`validation_error`; `3` `config_error` (`tls_ca_invalid`, `state_directory_unavailable`); `4` remote/readback/timeout (`api_error`, `remote_not_found`, `remote_unavailable`, `remote_access_denied`, `read_timeout`, `unsupported_response`, `write_observation_failed`, `write_outcome_unknown`, `deployment_configuration_unverified`); `5` `plan_invalid`/`plan_expired`; `6` `user_action_required`/`wait_timeout`; `130` `interrupted`. Always inspect `errors[0].code`, `errors[0].details.reason`, and `request_outcome`.

## Quick JSON Paths and External jq

Envelope fields stay fixed per command. Use built-in `--jq` for simple path lookups and `map(...)`/`select(...)` within its `500`-character limit, and pipe `--no-input --output json` into external `jq` or Python for `{...}` object projections or cross-record aggregation.

| Command(s) | Path | Value |
| --- | --- | --- |
| `instances get` | `.data.instance` | Single instance record (not `.data.resource`) |
| `models list` | `.data.models` | Deployed model list |
| `models logs` | `.data.logs.text` | Log sample string |
| `deploy plan`, `models restore-plan` | `.meta.plan_file` | Saved `0600` plan path |
| `models rollout plan`, `models rollout apply` | `.data.rollout_file` | Saved `0600` rollout journal path |
| `deploy apply`, `models rollout apply --result-file`, verify/observe | `.meta.result_file` | Saved `0600` receipt path |
| `models snapshot create` | `.data.snapshot_file` | Saved `0600` snapshot path |

```bash
gpustackctl instances get 42 --no-input --output json --jq '.data.instance.state'
gpustackctl models list --no-input --output json | jq '[.data.models[] | {id, name, state}]'
```

## Scoped Access, Keys, Routes, and Infrastructure

```bash
gpustackctl access create --yes --route qwen-qwen3-8b --key-name agent-qwen3 --save-key-to /private/inference.key --expires-in 86400 --no-input --output json
gpustackctl access show --route qwen-qwen3-8b --api-key-stdin --no-input --output json < /private/inference.key
gpustackctl api-keys delete --id 123 --yes --no-input --output json
```

- Reuse a configured `--inference-api-key-file` / `GPUSTACK_INFERENCE_API_KEY_FILE` when possible instead of minting a new key per deployment. When minting via `access create`, pass `--save-key-to PATH` to write the secret atomically to a new `0600` file (`destination_exists` refuses overwrites before calling `/v2/api-keys`) and keep the secret (`value: null`) out of stdout and snippets. `access create` resolves `effective_name` (via `/v2/my-models/{id}` or org lookup; qualified `org/route` fails if unverified), submits one `POST /v2/api-keys` with `scope=["inference"]` and `allowed_model_names=[effective_name]`, and verifies ID, scope, secret, and `expires_at` (`5s` skew; `api_key_expiry_unverified` withholds secret without auto-revoking). Never return `GPUSTACK_API_KEY` as an inference key.
- On `dependency_error` (invalid scope or missing secret), `access create` attempts at most one `DELETE`, reporting `cleanup.request_outcome` and `cleanup.verification.resource`. Only `cleanup.succeeded == true` proves removal; `cleanup.succeeded == null` (`cleanup_required=true`) requires read-only `api-keys {list,get}` inspection without replaying `DELETE` or matching keys by name alone. `api-keys create` without a secret reports `api_key_secret_unavailable`; `api-keys update` takes `--clear {description,allowed_model_names}` and rejects renaming.
- `access show` prints OpenAI and OpenClaw snippets (`endpoint_example` covers `llm`, `embedding`, `reranker`, `decision`, `image`, `text_to_speech`, `speech_to_text`); use `--api-key-stdin` or `--api-key-file` to populate snippets without exposing secrets in argv.
- `routes {list,get,create,update,delete,policy get,policy set}` support `"decision"` routes and `--plugins-json` (`least-load`, `session-affinity`, `decision-service`, plus `lb` on `update`; `routes create` verifies positive ID + readback). `route-targets {list,get,update,delete,set-fallback}` edit single targets (`--provider-id`, `--overridden-model-name`, `--max-running-requests`, `--weight`, `--clear-*`; rejects `fallback_status_codes` and `gpustack-lb-typesafe`; `route-targets create` is excluded).
- `clusters {list,get,access,topology}`, `gpu-devices {list,get}`, `backends {list,catalog,get}`, and `model-providers {list,get}` (SHA-256 `api_tokens`) are read-only. `workers update` sets `--maintenance {enabled,disabled}` and `--maintenance-message` only (`workers list --me --watch` fails locally). All `23` confirmation commands accept `--dry-run` to preview diffs or planned requests without `--yes` (`access create --dry-run` validates `--save-key-to` and prints the planned `POST /v2/api-keys` without creating a file or sending a request).
