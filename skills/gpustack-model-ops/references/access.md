# Inference access and scoped API keys

Use this guide for `gpustackctl access` and `gpustackctl api-keys` workflows under [SKILL.md](../SKILL.md).

```bash
gpustackctl access create --yes --route qwen-qwen3-8b --key-name agent-qwen3 --expires-in 86400 --pretty
gpustackctl access show --route qwen-qwen3-8b --pretty
gpustackctl api-keys delete --id 123 --yes --no-input --output json
```

## Core principles

1. Target a GPUStack model route (`access_url` ends in `/v1`), keeping `/v2` management endpoints separate.
2. Create a scoped inference key (`scope=["inference"]`, restricted via `allowed_model_names`) only when explicitly authorized (`access create --yes`); use `access show` for read-only client snippets.
3. Never return `GPUSTACK_API_KEY` (the management credential) as an inference key or embed it in client snippets.
4. Print OpenAI Compatible and OpenClaw snippets to stdout without editing local user configuration files.

## `access create`

- **Inputs**: requires `--yes` (or `--confirm` alias) in `--no-input`/non-TTY mode, or interactive `[y/N]` confirmation on a TTY, plus `--route` (bare route name or verified `org/route`); optional `--key-name`, `--description`, and positive integer `--expires-in` seconds (`0` or omitted means no expiry; negatives fail locally with `argument_error`).
- **Creation flow**: resolves route `effective_name`, submits one `POST /v2/api-keys` with `scope=["inference"]` and `allowed_model_names=[effective_name]`, and verifies returned `id`, `scope=["inference"]`, `allowed_model_names`, raw secret value, and bounded `expires_at` (with 5s clock-skew tolerance) before printing the secret. For automated pipelines feeding `--api-key-file`, run under `umask 077`, capture stdout JSON to a private temporary file or pipe, extract `data.api_key.value` into a mode-`0600` key file, and remove the temporary JSON so the raw secret never prints to terminal logs.
- **Invalid scope or missing secret (`dependency_error`, exit `1`)**: attempts at most one `DELETE /v2/api-keys/{id}` when a positive ID was returned, withholds the raw key, and reports `errors[0].details.cleanup.request_outcome` and `cleanup.verification.resource`. Only `cleanup.succeeded == true` confirms accepted deletion and absence in the current context; `cleanup.succeeded == null` leaves completion unverified.
- **Failed cleanup (`cleanup_required=true`)**: retains `api_key_id` in error details. Inspect in the original context via read-only `api-keys list` or `api-keys get`; leave unknown writes unretried without recreating or claiming keys by name alone.
- **Expiry mismatch (`api_key_expiry_unverified`)**: returns accepted metadata without delivering the raw secret and without auto-revoking.
- **Lost response (`write_outcome_unknown`)**: `data.request_outcome=unknown` preserves `data.intent` with `id=null`; run read-only `data.recovery_command` in the original Server and organization context.

## Organization context and `effective_name` resolution

API key ownership and route visibility depend on GPUStack `TenantContext`:

- Management-key authentication pins the caller key's `owner_principal_id`. `--organization-id` or `GPUSTACK_ORGANIZATION_ID` sends `X-Organization-Id` as a requested context without overriding a pinned key owner.
- When `--organization-id` or `GPUSTACK_ORGANIZATION_ID` is set, `access create` and `api-keys` writes check `owner_principal_id` alignment (`organization_mismatch` or `organization_scope_unverified`, `request_outcome=not_sent`), accepting zero-padded positive integers (such as `"0012"` matching `12`). Upstream denials return `remote_access_denied` or `remote_unavailable`.
- When `/v2/model-routes` omits `effective_name`, the CLI resolves `effective_route_name` by checking `/v2/my-models/{id}` first and falling back to `/v2/users/me/organizations` or `/v2/organizations/{id}` (personal users and the platform organization use the bare route name; other organizations use `organization_name/route`).
- **Qualified `org/route` queries**: missing verified `effective_name` fails with `ValidationError` (`effective_route_name_unverified` or `effective_route_name_mismatch`, listing candidate routes). Only bare route names allow the read-only raw-name fallback in `access show`; unverified names never enter `allowed_model_names` or snippets.

## `access show`

```bash
gpustackctl access show --route qwen-qwen3-8b --pretty
gpustackctl access show --route qwen-qwen3-8b --api-key-stdin --pretty < /secure/path/to/inference-api-key
```

- GPUStack returns a plaintext API key only once at creation; `access show` cannot recover past secrets.
- Supports `--read-timeout` (default `30s`) and `--pretty` (renders `Route`, `Access`, `Snippets`, `Warnings`, and `Client examples`).
- To populate snippets with a known restricted key, pass `--api-key-stdin` (or `--api-key-value-stdin`) via stdin or `--api-key-file PATH` (private regular `0600`/`0400` file or safe mounted secret). Avoid `--api-key-value` so secrets stay out of shell history and process arguments.

## Output fields and client snippets

- **`data.route`**: `id`, `name`, `effective_name`, `effective_name_source`, `identity_verified`, `target_count`, `ready_targets`, `access_policy`, `owner_principal_id`, `categories`, `bound_models`, `bound_providers`, and `principals` (`user`, `org`, `group` grants).
- **`data.access`**: `access_url` (`/v1`), `model`, `allowed_model_names`, `api_key` (included on `access create` or explicit key input), and `scope`.
- **`data.snippets`**: `openai` (`base_url`, `api_key`, `model`), `openclaw` (`api_base_url`, `api_key`, `model_id`), and category-aware `endpoint_example` (`llm` `/v1/chat/completions`, `embedding` `/v1/embeddings`, `reranker` `/v1/rerank`, `decision` `/v1/systemone`, `image` `/v1/images/generations`, `text_to_speech` `/v1/audio/speech`, `speech_to_text` `/v1/audio/transcriptions` multipart form).
- **`data.api_key` (`access create` only)**: `id`, `name`, `description`, `value`, `scope`, `allowed_model_names`, `created_at`, `updated_at`, `expires_at`, and `expires_in` (when returned by Server).

### Client examples

```python
from openai import OpenAI

client = OpenAI(base_url="https://gpustack.example.com/v1", api_key="gsk_access_secret")
response = client.chat.completions.create(
    model="team-a/qwen-qwen3-8b",
    messages=[{"role": "user", "content": "hello"}],
)
```

```json
{
  "api_base_url": "https://gpustack.example.com/v1",
  "api_key": "gsk_access_secret",
  "model_id": "team-a/qwen-qwen3-8b"
}
```

```bash
curl https://gpustack.example.com/v1/chat/completions \
  -H 'Authorization: Bearer gsk_access_secret' \
  -H 'Content-Type: application/json' \
  -d '{"model":"team-a/qwen-qwen3-8b","messages":[{"role":"user","content":"hello"}]}'
```

## `api-keys` and `routes` administration

```bash
gpustackctl api-keys delete --id 123 --yes --no-input --output json
gpustackctl routes create --name demo --categories llm --plugins-json '{"least-load":{"enabled":true}}' --yes --no-input --output json
gpustackctl routes update 201 --plugins-json '{"session-affinity":{"sessionKeys":[{"header":"session-id"}],"weight":1}}' --dry-run --no-input --output json
gpustackctl route-targets update 301 --provider-id 12 --overridden-model-name gpt-4o --max-running-requests 8 --dry-run --no-input --output json
gpustackctl models my-models --state ready --categories llm --no-input --output json
gpustackctl model-providers list --no-input --output json
gpustackctl model-providers get 12 --no-input --output json
```

- **`api-keys list`, `get`, and `delete`**: `list` filters by `--user-id` (`ID` or `*`) and `--search` with `--sort-by` (no `--watch*`); `get` and `delete` accept positional `ID_OR_NAME`, `--id ID` (pass the saved `data.api_key.id` from `access create`), or `--name NAME` (`user_action_required` on duplicates), send one `DELETE /v2/api-keys/{id}` after scope checks and never guesses locally whether an arbitrary ID is a system or user key (GPUStack enforces authorization), confirm absence in the visible list (`data.resource`), and support `--dry-run`. Never replay `DELETE` on lost response.
- **`api-keys create` and `update`**: `create` supports `--dry-run` and reports `api_key_secret_unavailable` when no secret returns. `update` supports `--dry-run`, `description`, `scope`, `allowed_model_names`, and `--clear {description,allowed_model_names}` while keeping key names immutable.
- **`models my-models`**: queries `/v2/my-models` read-only (`--state`, `--search`, `--categories`, `--id`, `--sort-by`, `--watch*`) and preserves Server-projected effective names.
- **Route plugins and filters**: `routes list` filters by `--name`, `--search`, and `--categories` with `--sort-by` (no `--watch*`). `--plugins-json` supports `lb`, `least-load`, `session-affinity`, and `decision-service` (`routes create` rejects `lb` because new routes start without targets). `fallback` uses `route-targets set-fallback`; `--meta-json` rejects reserved plugin keys (`route_meta_reserved_plugin_keys`). `routes {create,update,delete,policy set}` all support `--dry-run`.
- **Route targets (`route-targets`)**: `list` filters by `--name`, `--search`, `--route-name`, `--model-id`, and `--provider-id` with `--sort-by` (no `--watch*`). `update` edits `--model-id` or `--provider-id`, `--overridden-model-name` (`--clear-overridden-model-name`), `--max-running-requests` (`0` removes cap; `--clear-max-running-requests`), and `--weight`, and rejects `gpustack-lb-typesafe` decision providers (`provider_decision_service_unsupported`). `update`, `delete`, and `set-fallback` support `--dry-run`. Appending arbitrary targets (`route-targets create`) is excluded from the CLI (`deploy apply` creates model targets, and `routes update --targets-json` replaces the complete target set).
- **External providers (`model-providers`)**: `model-providers` is read-only in the CLI (`list` with `--search`, `--name`, and `--sort-by`, plus `get`), masking `api_tokens` as SHA-256 hashes. Creating, updating, deleting, or probing external providers stays in the GPUStack Web UI or IaC; once a provider exists on Server, `route-targets update --provider-id` and `models smoke` cut traffic over normally.

## Common mistakes

- Passing `GPUSTACK_API_KEY` as an inference key or embedding it in snippets.
- Handing `/v2` base URLs to OpenAI or OpenClaw clients expecting `/v1`.
- Calling `access show` without stdin or file input and expecting a stored plaintext secret.
- Copying an unverified `org/route` string into `allowed_model_names` or snippets.
- Delivering an API key after `access create` failed with `dependency_error`.
