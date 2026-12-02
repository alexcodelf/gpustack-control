# CLI commands and interaction

Start with a concrete target: configure a connection, inspect a cluster, review one plan, apply it, and obtain access instructions. The CLI executes authorized operations; GPUStack Server owns authorization and scheduling. An Agent uses the Skill to select goals and interpret evidence, not to bypass CLI checks.

[简体中文](cli-command-contract.zh-CN.md)

`execution_restrictions` in `capabilities` is `{}` (`0` locally blocked command stubs). Server-side `benchmarks` (`/v2/benchmarks`), infrastructure CRUD (`clusters`, `backends`, and `model-providers` writes, plus `workers {delete,label-options,labels,privatekey}`), auxiliary model commands (`models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}`), and `route-targets create` are excluded from the CLI and handled in the GPUStack Web UI or IaC (client `models benchmark --trials` and `models snapshot` + `restore-plan` cover bounded tuning and recovery).
See [local maintenance](../specs/gpustack-cli-mvp-spec.md#local-maintenance-and-fallback-operations).

## Connect and choose the target

Install the candidate wheel with its accompanying `constraints/mvp.txt` in a fresh environment as described in the [release checklist](../release/mvp-release-checklist.md). A version label alone does not identify a candidate; keep the wheel and Skill hashes.

```sh
gpustackctl configure --profile dev --url https://gpustack.example.com \
  --api-key-file /private/path/management.key --no-input
gpustackctl --profile dev config get --pretty
gpustackctl --profile dev config check --pretty
gpustackctl --profile dev status --pretty
gpustackctl --profile dev clusters list --pretty
```

Replace example URLs, IDs, and paths before use.

### Credential files and local profiles

`--api-key-file` accepts three controlled layouts and refuses arbitrary or chained symlinks, writable secret files or directories, multi-hardlink files, and FIFOs (`credential_input_invalid`):

| Credential layout | Permission and ownership requirements |
| --- | --- |
| Private regular UTF-8 file | `0600` or `0400`, owned by the caller, single hard link |
| Controlled read-only mounted secret | `0444`, `0440`, or `0400`, owned by root or the caller inside a non-writable root/caller-owned directory |
| Kubernetes `Secret` volume mount | Exact `atomic_writer` `..data` symlink layout (validating `..data` sibling directory links, non-writable mount and backing directories via `lstat`, and nested subpaths) |

- `configure --api-key-stdin` reads piped input only, never a terminal. An explicit key must be a single nonempty token of at most 8192 UTF-8 bytes; `--api-key`, `--api-key-file`, and `--api-key-stdin` are mutually exclusive.
- Without complete inputs, an interactive terminal prompts for hidden key entry; `--no-input` returns an error. Complete explicit inputs never prompt for optional fields.
- Configuration is saved atomically with mode `0600`. `configure` (without `--check` or `--check-tenant`) and `config get` stay offline. Passing `--check` or `--check-tenant` (with optional `--read-timeout SECONDS`) saves the local profile first and runs read-only `config check` diagnostics (`data.check` on success; failed remote checks retain `saved_profile` in `exc.data`).
- A credential-bearing `config.toml` is read only from a regular `0600` file owned by this user, with one hard link, inside a non-writable parent directory (symlinked parents are refused). Unsafe permissions (`config_credentials_not_private`) record `mode`, suggest `chmod 600 <path>`, and are not changed silently.

### Connectivity diagnostics and fleet status

| Command | Scope | Behavior and error mapping |
| --- | --- | --- |
| `gpustackctl config check` | `config_file` (permissions/TOML), `tls_and_proxy` (URL, `SSL_CERT_FILE`, proxy), `server_openapi` (`/openapi.json` and `server_version`), `management_auth` (`/v2/clusters` and `visible_clusters`) | Read-only (`read_only=true`, `inference_request_count=0`), accepts `--read-timeout SECONDS`, never reveals keys, sends zero `/v1` requests. Unhealthy checks preserve structured `checks` in `data`, suggest `gpustackctl configure` and `gpustackctl config get`, and exit `3` (`config_error`) for local/TLS/missing-key issues or exit `4` for `remote_access_denied` (401/403) and `remote_unavailable` / `api_error` (transport/TLS/5xx). |
| `config check --check-tenant` | Appends `tenant_scope` (`/v2/users/me`, `/v2/users/me/organizations`, API key ownership) | Warns when `--organization-id` or `GPUSTACK_ORGANIZATION_ID` falls outside memberships (`organization_scope_not_in_memberships`) or is overridden by a pinned key (`organization_header_ignored_by_pinned_key`). |
| `config check --probes` | Appends `server_probes` (unversioned `GET /healthz`, `/readyz`, `/version`) | Reports `ok` on 200, `not_exposed` on 404 without failing `healthy`, or `degraded` with `server_probes_degraded` on 5xx, unready, or transport errors (`--pretty` shows `Server probes`). |
| `gpustackctl config whoami` | `/v2/users/me`, `/v2/users/me/organizations`, and pinned-key checks when an org ID is requested | Read-only (`read_only=true`, `inference_request_count=0`), accepts `--read-timeout SECONDS`; exits `4` if both identity endpoints fail. |
| `gpustackctl status [--cluster-id ID]` | `/v2` overview across `clusters`, `workers`, `gpu_devices`, `models`, and `model_routes` | Read-only, accepts `--read-timeout SECONDS`. `--cluster-id ID` filters clusters, workers, GPUs, and models (`cluster_not_found` if absent), while routes remain tenant-scoped (`scope="tenant"`, `filtered_by_cluster=false`); cluster-filtered `healthy` and `attention` exclude unfiltered tenant routes. Per-section `403`/`404` degrades partially (`observed=false`, `degraded_sections`, `status_section_unavailable`); `401`, transport errors, or all-section failures raise `APIError`. Aggregates `healthy`, `clusters.not_ready`, worker `WorkerStateEnum`, `maintenance.enabled`, GPU VRAM/utilization/vendors, model readiness, `routes.stopped` (zero-target non-invalid routes), and redacted `attention` items (`--pretty` prints `Overview`, GiB VRAM watermark, tenant route scope, `Clusters` table, up to 8 `Attention needed` entries, and `Warnings`). |

### Environment overrides and local profile management

- Environment variables override stored profile values; profile selection order is `--profile` > `GPUSTACK_PROFILE` > `default_profile` > `"default"` > sole configured profile.
- When both `GPUSTACK_URL` and `GPUSTACK_API_KEY` are set in the environment and neither `--profile` nor `GPUSTACK_PROFILE` is specified (`pure_env_override`), `config check`, `config list`, `config get`, and API commands proceed even when `config.toml` has `0644` permissions or lacks `default_profile` (`config check` still warns with `chmod 600 <path>` and valid follow-up commands); partial environment overrides or explicit profiles validate `config.toml` strictly.
- `--organization-id` overrides the requested organization from the environment or profile without establishing the effective tenant. `config get` displays effective values, stored values, and `data.sources`, never the management key value.
- Setting only `GPUSTACK_URL` to another server while inheriting another profile's key fails before connecting; supply that server's `GPUSTACK_API_KEY` or select its profile.
- `gpustackctl config clear-key production --yes --no-input` clears only the stored key (keeping URL, organization, and default selection); `gpustackctl config delete production --yes --no-input` removes the local profile and updates `default_profile` if needed. Both run offline without touching environment variables, other profiles, or remote keys; secrets saved earlier in Git, shell history, or backups need separate rotation.

Switch the local default with `gpustackctl config use production --no-input`; the named profile must already exist. This preserves every profile's settings and credentials, makes no remote request and requires no key re-entry. Run `config get` afterwards to inspect environment overrides. The CLI owns `config.toml`: it rewrites the file from the known profile fields, so hand-written comments and unknown keys are not preserved.

Configuration, inference and `access show` share the same explicit credential input checks. Key files reject FIFOs before waiting for a writer, as well as unsafe links and permissions. Piped keys reject invalid UTF-8, oversized input, empty or multiline tokens; terminal input is never treated as a credential pipe, even without `--no-input`. Inference keys from `GPUSTACK_INFERENCE_API_KEY` follow the same token validation. These checks do not grant inference permission. Use `access show --api-key-file inference.key` only when the secret should appear in the generated snippets.

Connection URLs must have a valid HTTP(S) host and port; embedded user information, query strings, fragments and whitespace are unsupported. New configuration and remote commands reject them without echoing the value. Inspecting older profiles or environment settings strips URL credentials from display while preserving the stored settings; an unparseable value is shown as `[invalid URL]`.

Configuration files are bounded to 1,000,000 bytes and must be regular UTF-8 TOML files. Prompts are regular UTF-8 files bounded to 8,000,000 bytes; neither input follows symbolic links or waits for FIFO writers. Invalid configuration returns `config_error`; invalid prompt or plan-stdin input returns an input error, not `unexpected_error`. Explicit stdin inputs have a byte limit and reject terminals. A pipe producer must close its output; byte limits do not impose a deadline on that producer.

## Find options by workflow

### Discover commands and request fields

List commands before configuring a connection:

```sh
gpustackctl capabilities --local --pretty
```

This mode does not load connection settings or create a client. The JSON result sets `data.scope.local=true`; `data.environment.capabilities.cli.commands` lists registered command paths, descriptions and `help_command`. `execution_restrictions` is currently `{}` (`0` locally blocked command stubs; the envelope keeps the field for schema stability). Command registration proves neither API availability nor permission; Server, permissions and runtime remain `unknown`. `cli.features_scope=summary` distinguishes the short feature list from the command inventory. `api_surface.entries` remains grouped by API workflow (`44` entries).

`--schema` extends `--local` for machine-readable argument discovery:

```sh
gpustackctl capabilities --local --schema --no-input --output json --compact
gpustackctl capabilities --local --schema --command "deploy plan" --pretty
```

This mode stays offline (`scope.local=true`, `scope.schema=true`) and emits a compact schema alongside `cli.global_options`:

- Default output is compact; pass `--full-schema` for complete option descriptions and explicit empty `required` arrays.
- Each entry in `cli.commands` includes Draft 2020-12 `arguments_schema`, `flags` (or `options` under `--full-schema`), optional `mutually_exclusive_groups`, a `side_effect` object (`effect` in `local`, `local_write`, `read`, `evaluation`, `inference`, `mixed`, or `write`; `confirmation` in `none`, `yes`, or `confirm`; `requires_settings` as `true`, `false`, or `"conditional"`), and optional `execution_restriction` (such as `status="blocked"`).
- `--command PATH` accepts one space-delimited command path or command-group prefix (such as `"deploy"` matching all `deploy *` subcommands, as well as `"deploy plan"`), setting `scope.command` and keeping `side_effect` on each matched entry even when `--schema` is omitted.
- Unknown command paths return `validation_error` (exit code `2`, `reason=unknown_cli_command`) with `suggested_commands`; passing `--schema`, `--full-schema`, or `--command` without `--local` (or passing a blank `--command`) returns `argument_error` (`reason=capability_query_conflict`).

After configuring a connection, inspect model update request fields:

```sh
gpustackctl capabilities --resource models --operation update --pretty
gpustackctl capabilities --resource models --operation update --field scaling_schedule --pretty
```

This query reads only `/openapi.json`, with no resource inventory or write probe.
It retains `observed_at`, Server version and schema evidence. Read
`data.environment.capabilities.server.model_update_fields`: `details.path` and
`details.method` identify the actual request, and `details.fields` contains
`name`, resolved `schema`, `cli_flag` and `patch`. `--field` selects one exact
top-level name and includes its nested structure, description and nullability;
it is not a dotted patch path. Defaults and examples are omitted.

A field absent from the request returns `status=unknown` and
`reason=model_update_field_not_declared`. An unreadable or unresolved request
schema remains unknown; HTTP permission denial remains forbidden. Response fields
cannot substitute for a request declaration. `patch=true` does not prove write
permission, deployment feasibility, runtime activation or complete restoration.
This query currently covers model updates only.

`--local`, field queries and inventory discovery are separate modes. `--resource`
and `--operation` are required together; `--field` requires both. Mixing these
modes or adding inventory selectors returns `argument_error` with
`reason=capability_query_conflict` before loading settings.
With no new mode selected, `capabilities` retains its inventory discovery behavior.

### Sparse input example

For a model update, a private patch file can contain:

```json
{"description": null, "backend_parameters": [], "env": {}}
```

This example clears the nullable description and replaces the model's explicit
parameter array and environment mapping with empty values. Omitted fields retain
their current values. An object or array replaces the whole field; it does not
merge entries. These values are an illustration, not recommended deployment
settings. Check the selected fields and review removals before writing:

```sh
gpustackctl capabilities --resource models --operation update --field description
gpustackctl models update demo --patch-file changes.json --yes
```

Use `--patch-json '{"description":null}'` for a single nullable value. Do not set the same field through a patch and an explicit option. No template generator inserts defaults or creates an executable plan.

Missing connection settings return `config_error` with the original
`details.missing` name. The message offers `gpustackctl configure`, selection
of an existing `--profile NAME`, and the corresponding environment variable.

### Deployment and tuning tasks

With a connection configured, start everyday terminal use with:

```sh
gpustackctl deploy
gpustackctl models
```

`deploy` guides creation of a new deployment. `models` lists visible deployments,
then asks which deployment and observation to select: status, up to 200 recent log
lines, or access snippets. The list shows model IDs and clusters. Duplicate names
remain distinct because subsequent reads use the selected ID. Multiple instances
require a log-source selection; multiple linked routes require an access-route
selection. A single linked route can be read directly without deriving an inference
name from the deployment name.

The menu only reads information. It performs no resource write, key creation or
inference. Prompts go to stderr and results to stdout. `meta.command` remains
`gpustackctl models`; `data.task` is `status`, `logs` or `access`, and
`data.selection` retains the selected `model_id` and applicable `instance_id` or
`route_id`. Pretty output uses the corresponding task renderer. A changed
deployment identity, removed route link or replaced same-named route stops the
observation. Inventory and subsequent reads are not an atomic Server snapshot.

The menu prints the matching direct command. For a known target, use `models status NAME`, `models logs NAME`, or `access show ROUTE` directly. On non-TTY stdin or with `--no-input`, bare `models` falls back to `models list` (passing an explicit subcommand is recommended for scripts).

Use the existing commands for a slow deployment:

| Task | Command and evidence |
| --- | --- |
| Create a deployment | `deploy` reviews the model and cluster. Enter `@PATH` for a private specification with native backend settings. |
| Investigate slowness or startup failure | Use `models` to select the deployment and inspect status or logs. Measuring inference speed is a separate operation. |
| Save the baseline | `models snapshot create ROUTE --save-to baseline.json`; inspect any reported restoration gaps. |
| Review parameter changes | `deploy plan --model-id ID --change-file changes.json`, then `deploy apply -f PLAN --confirm --result-file receipt.json` for the reviewed change. |
| Activate new settings | Where replacement is required, use `models rollout plan/apply/status`. `models runtime verify` checks the required runtime evidence and restricted inference. Saved settings do not prove that existing instances use them. |
| Compare speed | `models benchmark ROUTE --prompts-file prompts.txt --api-key-file inference.key` measures a fixed workload. Attributing a difference to a parameter change also requires runtime evidence and the applicable trial inputs. |
| Restore the baseline | `models restore-plan -f baseline.json` builds a fresh plan; follow the applicable apply, rollout and `models restore-verify` steps. |

Replace the example names, IDs, routes and paths. Inference, downtime and writes
retain their authorization requirements. The Agent follows the
[tuning Skill](../../skills/gpustack-model-ops/references/tuning.md), arranging operations and
retaining their native evidence. The CLI does not run later writes or tuning from
the observation menu. Each measurement command enforces its own invocation limits.

### Shorter tuning calls

Confirm the route and inference authorization, then save the baseline. Run each
command separately and inspect its result before continuing. These examples
assume a restricted key is available through `GPUSTACK_INFERENCE_API_KEY`;
`--api-key-file` and `--api-key-stdin` remain available.

```sh
gpustackctl models snapshot create ROUTE
gpustackctl deploy plan --baseline-snapshot BASELINE -f changes.json
gpustackctl deploy apply -f PLAN --confirm
gpustackctl models rollout plan -f RECEIPT
gpustackctl models rollout apply -f ROLLOUT --confirm --allow-downtime
gpustackctl models runtime verify -f RECEIPT --rollout-file ROLLOUT
gpustackctl models benchmark -f prompts.txt --runtime-receipt-file RECEIPT --rollout-file ROLLOUT --trials 2
```

Replace `ROUTE` with the actual route. `BASELINE`, `PLAN`, `RECEIPT` and `ROLLOUT`
refer to the returned `data.snapshot_file`, `meta.plan_file`, `meta.result_file`
and `data.rollout_file`, respectively. Changes still use the existing allowlist.
No backend-specific tuning defaults are added. Skip rollout when the change
requires no replacement; verification and trials retain their effect-specific
evidence requirements. Workload and time limits keep their existing defaults or
explicit values.

Each omitted argument comes from an explicit input:

- `deploy plan --baseline-snapshot` obtains omitted model and route IDs from the
  validated baseline. Server, organization, configuration and runtime checks
  remain in force. Explicit IDs cannot override a baseline mismatch.
- `deploy apply` reserves a private receipt automatically. A successful file-based
  apply records the original plan's absolute path in `data.source_plan_file`.
  Rollout planning, runtime verification and restore verification accept
  `-f RECEIPT`, read that plan and compare its content, ID and hash.
- Benchmark accepts `-f prompts.txt`. A snapshot or runtime evidence can supply
  an omitted route. `--runtime-receipt-file RECEIPT` replaces
  `--runtime-plan-file PLAN --apply-result-file RECEIPT`. Attributed measurement
  still requires explicit `--trials 2..10`; omission fails before configuration
  checks or requests and never increases the request count automatically.

For recovery, review a new `models restore-plan -f BASELINE`, then apply it.
When instance repair is needed,
`models rollout plan -f RESTORE_RECEIPT --purpose recovery` can use the restore
plan's recorded absolute snapshot path. Older plans or relative paths still
require `--snapshot-file BASELINE`. Finish with
`models restore-verify -f RESTORE_RECEIPT --rollout-file RECOVERY_ROLLOUT`.

Plans, snapshots and receipts remain separate native files. Retain the original
plan at its recorded location. After moving files, use the existing
`--plan-file PLAN --apply-result-file RECEIPT` pair. The same explicit pair
supports old receipts and receipts from stdin or inline plans without a source
file reference. The CLI never searches for a latest plan or continues from
failed or unknown writes.

### Find detailed options

With a connection configured, terminal users can select a model and review a deployment plan with:

```sh
gpustackctl deploy --model qwen3 --cluster-id 1
```

Replace the example cluster ID with the intended target. Agents and CI use `deploy plan`, review the saved plan, then run `deploy apply --confirm`.
Root help lists terminal deployment, automation, deployment observation and connection snippets. Subcommand help shows effects and examples before detailed options.

### Shell completion

`gpustackctl completion SHELL` (or `--shell SHELL`) prints a script for bash,
zsh, fish or PowerShell. The script completes registered command names, long options,
explicit option choices, and offline local profile names (for `--profile` and
`config use`, `config clear-key`, and `config delete`). Global options (including
`--wide` to disable pretty-table cell truncation on narrow terminals) and
positional targets preserve the selected command path. The scripts handle
`--option=value` assignments in bash and fall back to shell file completion for
path flags in zsh and fish. Completion sends no remote request and does not
query resource names. Load it once per shell session:

```sh
eval "$(gpustackctl completion --shell bash)"   # bash
eval "$(gpustackctl completion --shell zsh)"    # zsh
gpustackctl completion --shell fish | source    # fish
gpustackctl completion --shell powershell | Out-String | Invoke-Expression
```

The hidden `completion words` command (`--shell words` for inline testing or
script invocation) prints one candidate per line and is not a stable public
interface.
`deploy plan`, `models update` and `models benchmark` use a short usage line and list all options in the groups below it.

| Help entry | How to find options |
| --- | --- |
| `deploy plan --help` | Choose a source, candidate, native spec or existing model ID; then read the new-deployment or existing-change group. |
| `models update --help` | Find metadata, source, replicas and placement, runtime or patch inputs. Prefer `models scale/stop` for replica changes; use plan/apply for staged review. |
| `models benchmark --help` | Route-only measurement uses workload and limit options. Runtime-attributed trials additionally need a snapshot or plan, receipt and any required rollout evidence. |

`models files` preserves the Server's file identity and Worker fields. Reference annotations concern visible models; missing inventory or uncertain path/Worker evidence yields `reference_status=unknown` and null counts. `matching_count` precedes the response limit, `truncated` reports truncation, and `data.disk_use.scope=returned_records_only` limits sizes to returned records, with `unknown_reference_bytes` separate. These values are inventory totals, with no claim of reclaimable space or deletion permission. `models file-reset ID --yes` resets a failed or stalled model-file download (`POST /v2/model-files/{id}/reset`): it reads `/v2/model-files/{id}` first, refuses already-ready files (`ready=true` or `state="ready"`) with `validation_error` (`reason=model_file_already_ready`, `request_outcome=not_sent`), verifies readback `state` in `{"downloading", "ready"}`, and reports `recovery_command="gpustackctl models files --output json"` on error. `models smoke` sends one restricted inference request matched to the route category; `models benchmark` runs repeated `/v1/chat/completions` measurements.
`models restore-plan/restore-verify` generate and verify restoration plans. For runtime verification of general model changes, use `models runtime verify`. Read-only discovery on `v2.3.1` also includes `models catalog`, `models pd-modes` (`--resolve` queries `/v2/pd-modes/resolve` with 404 fallback), `models draft-models`, `models my-models`, and `instances list --model NAME_OR_ID`.

`models benchmark --max-tokens` accepts a positive integer and sends it unchanged. The CLI sets no fixed token ceiling; the default remains 32. Server and engine context limits still apply. Request count, concurrency, timeouts and `--max-duration` retain their own checks. A local timeout does not prove that remote generation stopped.

`models smoke` and `models benchmark` accept `--max-response-bytes N`, a positive
integer with no fixed CLI ceiling. Omission retains the defaults: 2,000,000 bytes
per response and 262,144 bytes per SSE line. An explicit value sets both limits to
N. The response budget includes SSE framing and reasoning content. Benchmark
`load` and smoke `request_limits` record the effective `max_response_bytes` and
`max_line_bytes`; trials also record `response_limits`. Exceeding either budget
returns `inference_response_too_large`, with `limit_kind=response_bytes` or
`sse_line_bytes` and the numeric limits. Increase the byte budget explicitly for
long responses; token and time limits remain separate.

Trial evidence checks require positive integer response budgets in top-level
`response_limits` and every trial's benchmark `load`, with matching values.
Partial or inconsistent budget fields make the evidence incomplete. Older records
that omit all budget fields retain their historical fixed limits of 2,000,000
response bytes and 262,144 SSE-line bytes; validation leaves the record unchanged.

`counts.truncated` counts successful measurement samples with `finish_reason=length`. `metrics.truncation_rate` divides that count by successful measurement samples, or is null when none succeeded. Warmups are excluded. These samples remain in `success_rate`, which measures request success. The `benchmark_samples_truncated` warning appears for route-only measurements and runtime-attributed trials. Check `final_text_present` separately: a length-limited response can already contain visible text, and throughput can include reasoning tokens.
When every successful sample in every trial ends at `finish_reason=length` (including runs using `--allow-sample-failures` under `trials-v2`), the trial report keeps `trial_success` but sets `attribution=inconclusive` and `attribution_reason=truncated_samples_only`. Request success and attribution are separate claims.

Smoke results and benchmark samples include `execution`: `request_sent` records a
send attempt that may have reached the Server, `http_status` records received
headers, and `response_complete` records normal EOF or the SSE `[DONE]` marker.
Output validation is separate: a complete response can still fail validation.
`response_cleanup` and `client_cleanup` record `completed` or `failed`; an absent
response uses `response_cleanup=not_required`. Cleanup failure stops further
scheduling and prevents command success. When reading and cleanup both fail, the
original error and its limit diagnostics remain available alongside cleanup status.

`remote_consumption_unknown` is true when a send was attempted but reading stopped
before completion, unless an HTTP 3xx/4xx response explicitly rejected the request
(`request_rejected=true`). Byte or line limits, mid-stream parsing failures,
transport loss and interrupted reads preserve unknown; closing the response does
not clear it. Unknown is false for unsent work, normal EOF and completed streams,
including complete responses that fail output validation. It is an observation
status, not a billing or remote cancellation guarantee. Trials retain previous
request counts and unknown status when a later measurement fails; local validation
before sending reports zero requests with unknown false.

Excluded infrastructure and admin writes (`clusters {create,update,delete,set-default,topology-locations}`, `clusters topology --preview-file`, `backends {create,update,delete}`, `model-providers {create,update,delete,get-models,test-model,test-decision-model}`, `workers {delete,label-options,labels,privatekey}`, server-side `benchmarks`, `models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}`, and `route-targets create`) are omitted from the `81`-command CLI surface and handled in the GPUStack Web UI or IaC. Cluster read output strips credentials embedded in configuration URLs while keeping the URL location.

### Short options and exact targets

Common operations accept an exact target after the action. Replace these example names and IDs with your deployments or resources:

```sh
gpustackctl models status demo
gpustackctl models logs demo -f -o jsonl
gpustackctl models scale demo --replicas 2 --yes
gpustackctl models restart demo --yes
gpustackctl models logs demo --grep 'cudagraph|moe_backend'
gpustackctl access show demo
gpustackctl routes get 201
gpustackctl deploy apply -f plan.json --confirm --wait
```

`models scale/stop` save only the desired replica count. They return
`restart_required=false`, `verification.replica_convergence=not_checked` and a
read-only status action; they do not require a follow-up restart.

Model `status/wait/logs/scale/stop/restart/update/delete` accept positional `ID_OR_NAME`: numeric positionals (`26`) map directly to `model_id=26` (`<= 0` fails locally before HTTP), while non-numeric positionals map to `--name NAME`; pass `--name 26` for a purely numeric deployment name, or `--id` / `--route` for explicit selectors.
`access create/show`, `models smoke/benchmark` and `models snapshot create` accept an exact route name, equivalent to `--route ROUTE`.
Resource selectors on `routes {get,delete,policy get,policy set}`, `model-providers get`, `clusters {get,access,topology}`, `workers {get,update}`, `backends get`, and `api-keys {get,delete}` accept positional `ID_OR_NAME`, `--id ID`, or `--name NAME` alongside numeric IDs; `routes update` and `api-keys update` accept positional `ID_OR_NAME` or `--id ID` without a selector `--name` flag (on `routes update`, `--name` or `--new-name` sets the new route name; `api-keys update` rejects `--name` because key names are immutable). Positional integer tokens (`[+-]?[0-9]+`) map directly to positive IDs without a list request (`<= 0` fails locally before HTTP), `--name NAME` forces exact-name matching even when numeric, `routes` also matches `effective_name` when `ID_OR_NAME` contains `/`, and ambiguous exact names return `user_action_required` (`<slug>_name_ambiguous`) with sorted `candidate_ids`.
`route-targets {get,update,delete,set-fallback}`, `models {file-get,file-reset}`, and `instances {get,log-options}` retain positive integer IDs only (`ID` or `--id ID` where positional IDs apply), and `gpu-devices get` retains Server string IDs. Positional and flag selectors are mutually exclusive. Local input validation and unconfirmed-write checks (`not yes and not dry_run`) run before any name-lookup HTTP call or missing-config error.

| Short option | Long option and scope |
| --- | --- |
| `-o FORMAT` | `--output FORMAT` at every command level. Also accepts `-o=json` and `-ojson`. |
| `deploy -f` | `--spec-file` (JSON, YAML, or `-` stdin) for interactive or headless native specifications. |
| `deploy plan -f` | `--file` (JSON or YAML): a native specification, or changes when an existing model or baseline is selected. Conflicts with other spec or change inputs. |
| `deploy apply -f` | `--plan-file` (`-` for stdin) |
| `deploy evaluate -f` | `--body-file` (JSON, YAML, or `-` stdin) |
| `models update -f` | `--patch-file` (JSON or YAML) |
| `models snapshot show -f`, `models restore-plan -f`, `models runtime observe -f` | `--snapshot-file` |
| `models rollout apply -f`, `models rollout status -f` | `--rollout-file` |
| `models rollout plan -f`, `models runtime verify -f`, `models restore-verify -f` | `--receipt-file`, a successful receipt linked to the original plan. |
| `models benchmark -f` | `--prompts-file`, UTF-8 text with one prompt per line. |
| `models logs -f` | `--follow` for live logs; this does not select a file. |

Structured `-f` inputs accept JSON and YAML 1.2 (`deploy evaluate -f eval.yaml` reports `yaml_parse_error` or `evaluation_spec_invalid` on bad input, never `restore_record_invalid`). Tier 1 secret/state `-f` files (snapshots, plans, receipts, rollout journals) require mode `0600`; Tier 2 spec/eval/patch/prompt files (`deploy*`, `models {update,benchmark}`) permit `0600` or `0644` unless secrets are present. `--output-file` works interchangeably with `--save-to` (plan, snapshot, restore-plan, rollout plan, and `models logs` download) and `--result-file` (`deploy`, `deploy apply`, `deploy evaluate`, `models benchmark`, `models restart`, `models runtime {observe,verify}`, `models restore-verify`, and `routes create`). `-f -` works where stdin is supported (`deploy`, `deploy apply`, `deploy evaluate`, `models update`). `--yes`, `--confirm` and any required `--allow-downtime` retain their meanings.

New deployments and updates use `--placement-strategy` and `--distributed-across-workers`.
New deployments accept `auto` to leave the choice to Server. The distributed update field accepts `true/false/null`;
`null` clears a nullable field and is not automatic selection. `--scheduling-preference` and
`--distributed-inference-across-workers` remain alternate spellings of their respective options.
`access show --api-key-stdin` uses the common credential-input name; `--api-key-value-stdin` still works.

These inputs use the existing handlers, identity checks and file or credential validation.
Existing JSON field meanings and remote effects remain in place; the new file-reference fields are described above.
Leaf commands reject unknown options before validating positional targets. Errors name the unknown option without its `=VALUE` or following value; tokens after `--` remain positional input.

Pretty syntax errors print the failing command's usage and its `--help` instruction on stderr.
JSON `errors[].details` and JSONL error-event `data.details` retain `usage` and include `help_command`.
The help command contains no user-supplied argument values. Error codes and exit codes stay the same, and the CLI refuses execution before connecting.
Root help includes the project's Issue URL for reporting problems.

## Review, apply and obtain access

```sh
gpustackctl --profile dev deploy plan --source local_path --model /models/demo \
  --cluster-id 1 --backend vllm --name demo --save-to plan.json
gpustackctl --profile dev deploy apply --plan-file plan.json --confirm --wait \
  --result-file receipt.json --no-input
gpustackctl --profile dev access show --route demo --pretty
```

The model path must be visible to the selected Worker, not merely to the control machine. Read the actual route name from the apply result; `demo` above is an example, not an assumed result. Planning a new deployment asks Server for an active assessment. It creates no deployment but can trigger metadata access, scheduling work and cache activity. It is not an offline dry run or capacity reservation.

Omitting `--save-to` on `deploy plan`, `models restore-plan` or `models rollout plan` writes the private JSON under `~/.gpustackctl/` (`plans/`) with a UTC-timestamped name, so repeat runs never collide. `GPUSTACKCTL_STATE_DIR` moves that directory, which keeps automated runs inside a chosen workspace. An explicit value, relative or absolute, is used exactly as given.

Omitting `--save-to` on `models snapshot create` uses `snapshots/`; omitting
`--result-file` on `deploy apply` uses `receipts/` under the same state directory.
Names contain timestamps. Default directories are mode 0700 and files are mode
0600; existing files are never overwritten. The receipt is reserved before
remote requests, so an unavailable directory prevents execution.
Success reports its path in `meta.result_file`; execution errors retain it in
`errors[].details.result_file`. Pretty output also shows the path. Plan parsing
or connection configuration may fail before reservation. A file's existence
does not establish remote success, and a save failure never permits a repeated write.

`deploy plan` reports the saved file's absolute path in `meta.plan_file` and in pretty output. The plan stays in `data` without a delivery path added to its hash-covered fields. Pass the reported file to `deploy apply --plan-file`. `models restore-plan` reports `data.plan_file`; `models rollout plan` reports `data.rollout_file`. If the default directory cannot be created or secured, the command returns `config_error` (exit code 3), with `reason=state_directory_unavailable`, `path` and `os_error` in the error details. Check `GPUSTACKCTL_STATE_DIR` and directory permissions before retrying.

Public deployment configuration shows URL origins and masks authorization-style
values. Success and failure responses set `meta.configuration_values_projected=true`
when configuration values are shortened or omitted. Error codes and write outcomes
retain their original meaning. Use the file at `meta.plan_file` for
execution; a redirected public response may contain shortened URLs and is not an
execution artifact. Server connection identities retain their path prefixes.
See [ADR-0025](../adr/0025-unreviewed-backend-options-are-preserved.md#public-output)
for projection and assessment omission rules.

A saved change plan whose content no longer matches `plan_hash` or whose `plan_id` no
longer matches the hash returns `plan_expired` with `reason=plan_hash_mismatch` and
`kind=integrity_failure`. The error code and exit status stay as written; treat the
file as altered and regenerate it instead of retrying the same bytes.

Apply confirms the exact reviewed plan and retains identity, drift and configuration checks. A saved configuration, readiness, generated content and effective runtime parameters are distinct results. If a new restricted key is authorized, run `access create --route ACTUAL_ROUTE --expires-in 3600 --yes`, store the one-time secret securely, then use `models smoke --route ACTUAL_ROUTE --api-key-file inference.key` only with separate inference authorization. Normal successful deployments are retained; only explicitly authorized test-owned resources are cleaned up.

New-deployment plans bind `backend_dependency` to the visible backend and selected
version configuration, including role overrides. Version resolution runs in pure
Python without importing the upstream SDK at runtime (combining `version_configs`
and `built_in_version_configs`, preserving sorted `built_in_frameworks` fallback,
and emitting an unseeded record when built-in `Custom` has no database row). In
Admin all-organization views, `cluster.owner_principal_id` disambiguates Platform
plus organization-override merges. Apply rechecks it after Server
evaluation and before model POST. Changed records return
`backend_dependency_changed`; unavailable evidence returns
`backend_dependency_unverified`. Both send zero model POSTs. Older plans without
this evidence require regeneration (`backend_dependency_missing`).
`image_identity=digest_unknown` does not establish running image bytes.
See [ADR-0026](../adr/0026-bind-deployment-backend-dependencies.md) for hash scope
and remaining external dependencies.

Backend defaults overridden by the model's explicit environment are excluded
from dependency comparison. Role environments use the same inheritance and
replacement rules as the reviewed specification; other default keys remain bound.
Remote `capabilities` also merges dict `version_configs` and
`built_in_version_configs` when listing backend versions and preserves normalized
`model_scope` sources.

Native option values have no CLI-owned enum or numeric-range list. Server and
the engine judge them; argv spelling remains unchanged, including auto values,
negative separate values and explicit boolean strings. Process environment
values use shared single-line checks on model, role and recovery paths.

Restoring `env` can complete scoped vLLM runtime verification after a correlated
rollout, configuration readback, startup checks, readiness and smoke. Process
values remain outside that scope and appear as `env.<name>` in
`unverified_runtime_fields`. Restoring `env` to null or `{}` does not prove that a
variable is absent from the process, even when that list is empty.

Restoring extended cache to null, `{}`, or `{"enabled":false}`, or LoRA to null
or `[]`, can use the same scoped checks. Active extended cache and nonempty LoRA
remain unsupported by this runtime probe. Other unknown effects still require
evidence beyond a configuration match.

Compilation JSON outside the current graph probe remains saved and is listed
in `unverified_runtime_fields`. Known credential/code-loading entries remain
excluded under [ADR-0025](../adr/0025-unreviewed-backend-options-are-preserved.md).
Dot-separated options such as `--compilation-config.cudagraph_mode=FULL` retain
their exact argv and remain unverified by the startup probe. Session sizing and
timeout options are ordinary settings; session credentials remain excluded.
Token timeout and latency settings are ordinary values too. Saved argv has
128-entry and 8192-total-character budgets, with no separate per-entry length cap.
Credential checks cover `injected_backend_parameters` in public records and
structured errors. Runtime diagnosis distinguishes `host_ram_exhausted`,
`insufficient_vram` and low-confidence `memory_pressure_unknown`; generic OOM
alone does not identify device memory. Hardware/library incompatibility and
startup program errors use `runtime_hardware_incompatible` and
`runtime_startup_exception`, with the original evidence lines.

Readiness waiting counts only targets belonging to the selected model and route. Without a supplied route ID, it resolves the expected route name from that model's targets and pins the first unambiguous route ID for the remainder of the wait. Missing targets, conflicting identities or a ready target on another route cannot satisfy the wait. Route-summary fallback remains diagnostic information: its aggregate ready count does not establish readiness for this model; an unavailable target lookup leaves `wait.route_lookup_observed=false` and `wait.route_ready=null`.

For group deployments, `Model.role_status` reports per-role `desired` and `ready`; the CLI sums them across every declared role, including the router, and reports the observed model-level `replicas` separately. Progress keeps the wait's original expected replica count for ordinary models, so an unrelated scale change cannot make an unfinished wait look complete. Terminal failure requires complete role counts and one failed instance per desired member; incomplete evidence keeps waiting.

Bare `deploy` (without `--spec-file` or `--model`) is interactive and requires a TTY, refusing `--no-input` before connecting. Headless `deploy --spec-file PATH` or an exact `deploy --model REF --cluster-id ID` requires `--yes`/`--confirm` under `--no-input` or non-TTY stdin (add `--dry-run` to preview without `--yes`), and rejects fuzzy or multi-candidate resolution. `--spec-file -` always runs headlessly and requires `--yes`/`--confirm` (or `--dry-run`) even on a TTY. Neither mode silently creates a key, sends inference, or deletes a deployment.

Run `gpustackctl deploy` to enter a model reference or `@PATH` private native
specification, then review and confirm the deployment. A single visible cluster
and one clearly matched candidate need no extra selection. Multiple clusters,
multiple candidates or Catalog specifications require a choice; even a single
fuzzy candidate still requires selection. `--model`, `--spec-file` and
`--cluster-id` supply those inputs in advance; model and specification are mutually
exclusive. A supplied specification uses the same validation and exact reviewed
request as `deploy plan --spec-file`. Multiple Catalog specifications can be
selected during review. The former `deploy launch QUERY` entry is removed.
With an exact reference already supplied and no ambiguous choice, only final
confirmation remains. The default final action is cancellation; an empty answer
never creates a deployment.
Put staged options after `plan`, `apply` or `evaluate`; preceding interactive
options are rejected. See [ADR-0021](../adr/0021-single-interactive-deployment-entry.md).

Request and receipt timestamps do not establish when Server computed an assessment. When computation time or cache age is unavailable, terminal review explicitly shows `server_computed_at: unknown` and `cache_age_seconds: unknown`; JSON retains null. Requesting another assessment may still use Server cache. The CLI continues to enforce the Server verdict.

`deploy`, `models runtime verify` and `models restore-verify` accept `--result-file PATH`. Before requests, the CLI exclusively creates a mode-0600 file for success or the evidence retained on command failure, including launch cancellation. The parent directory must exist; existing files are never overwritten. This option does not replace the `--apply-result-file` input or authorize additional remote operations or inference.

Choose `--output json` before execution when a complete structured handoff is needed. If saving fails, preserve this invocation's stdout result rather than repeating the operation to fill the file. With `--pretty`, human-readable errors go to stderr. A forcibly terminated process may leave an empty or partial file, which proves neither success nor lack of remote execution.

Smoke failures may include `errors[].details.remote_error.validation_reason`: `invalid_json`, `invalid_response_object`, `missing_choices`, `missing_text`, `invalid_text_type`, `empty_text`, `missing_finish_reason`, `invalid_finish_reason`, `invalid_stream_event`, `incomplete_stream`, `invalid_completion_usage`, `invalid_embedding_response`, `invalid_rerank_response`, or `invalid_decision_response`. Recognized `finish_reason` values are retained; other supplied values become `unknown`. Arbitrary response bodies and field names are not copied into these diagnostics. A reported `finish_reason=length` is evidence of the response's termination marker, not sufficient proof of the failure's root cause. Error codes, request counts and unknown-consumption semantics remain unchanged; collecting diagnostics never adds inference requests.

## What confirmation means

| Operation | Required interaction |
| --- | --- |
| Resource queries, logs, status and waiting | No write confirmation. Observation may contact remote services and has its own limits. |
| New-deployment planning and model evaluation | Active Server assessment, not deployment creation; no `--yes`. |
| Ordinary writes, including model scale/update/stop/delete, `access create`, and `api-keys delete` | `--yes` (or `--confirm` alias) in `--no-input`/non-TTY mode, or interactive `[y/N]` prompt on a TTY without `--no-input`; missing confirmation is rejected before remote calls and before `config_error`. |
| Execution of a saved deployment/change/restore plan | `deploy apply --confirm` (or `--yes` alias); confirmation applies only to the reviewed plan. |
| Instance rollout | `models rollout apply --confirm` (or `--yes` alias) and, where required, the separately authorized `--allow-downtime`. `models rollout status` is a separate read-only action and rejects execution or credential flags. |
| Smoke, benchmark, restore/runtime verification | Separate inference authorization and restricted credentials; never treat these as passive reads. |

`--yes` and `--confirm` work interchangeably across all `23` write-confirmation commands (`21` default to `--yes` including `deploy`, `2` default to `--confirm`). Neither approves unknown future changes, bypasses identity checks, grants server permissions, or authorizes replay after an unknown write. On an interactive TTY without `--no-input`, omitted confirmation prompts `Proceed? [y/N]: ` on stderr (except `deploy`, which enters its plan-review menu); in `--no-input` or non-TTY mode, omitted confirmation exits `6` with the effective environment and explicit target before remote calls. That report is not a remote feasibility assessment or a saved plan.

## Names follow the business action

Use `deploy evaluate --body-file evaluation.json` for active Server assessment of deployment feasibility across `1..20` `model_specs` entries on an explicit positive `cluster_id` (`cluster_id=None` stays excluded), not model quality. Its result is not an apply-ready deployment plan. The remote endpoint remains `/v2/model-evaluations`.

Evaluation accepts the GPUStack 2.3.0 and 2.3.1 `ModelSpec` fields `gpu_type_selector` and
`scaling_schedule` without inserting defaults or changing their values; independent host RAM
and GPU memory claim overrides for CPU-offloaded PLE and Engram lookup tables pass through
model `env` (`GPUSTACK_MODEL_RAM_CLAIM` and `GPUSTACK_MODEL_VRAM_CLAIM`). Server
decides cluster support and scheduling feasibility. This does not change the
separate OpenAPI checks before a model update.

Create a baseline with `models snapshot create --route NAME --save-to baseline.json`; inspect the saved file locally with `models snapshot show --snapshot-file baseline.json`. After applying a reviewed change, use `models rollout plan`, `models rollout apply` and `models rollout status` for their separate actions. `models runtime observe` sends no inference; `models runtime verify` requires separately authorized inference. Full command paths are retained in `meta.command`, including all three levels.

`models runtime observe --result-file PATH` reserves an exclusive 0600 result file before reads, preserving success and failure. The record binds current instance generations, configuration and field sources. Saved evidence does not authorize restart or replace fresh runtime verification. Persisted environment equality is not process-environment proof.

Log analysis reports `download_network_failed` only with network failure evidence
in a model-source or download context. A bare `timeout`, timeout configuration
or RPC setting recommendation cannot establish it. INFO records and running
instances are still inspected for real failures. `insufficient_evidence` means
no supported cause was established from the sample, not that the model is healthy.

Source-not-found diagnosis also requires model-source evidence; an upstream
missing-interface diagnosis is not a missing repository. Server-side path
absence followed by `Trying workers` is a fallback observation. Likewise,
`Matched 1/2 workers by READY status` is a filter result, not proof that no Worker
can run the model. Zero ready candidates or an explicit scheduling refusal can
support that diagnosis.

### Daily model operations, restart, delete, and logs

Use `models list/status/wait/logs` for daily operations; `models list` accepts `--sort-by` and `--watch`/`--watch-timeout`/`--max-events` (`--output jsonl` or `--pretty`).

| Command | Key options and semantics | Boundaries and receipt rules |
| --- | --- | --- |
| `models stop --yes` | Saves desired `replicas=0` | Does not prove shutdown or released memory; refuses models with an enabled `scaling_schedule` before PUT (`reason=replicas_managed_by_scaling_schedule`, `request_outcome=not_sent`, same for `models scale`). |
| `models restart --yes` | Accepts `--progress auto\|plain\|jsonl\|quiet` (default `quiet` in JSON mode, label `restart`) and `--result-file` | Reads Server OpenAPI first. With a declared native POST, submits once to the fixed model ID and verifies old-instance removal and replacement readiness (groups also check `spec_digest`). Accepts `v2.3.1` HTTP `202` stop-barrier receipts (`completed=false`, `phase="restarting"` or `"stopping"`, `restarted=true`, `deleted_instances=[]`), preserving optional `accepted`/`completed`/`phase`/`observe_url` while waiting for readiness. Tolerates Worker-resolved `backend_version` writeback when previously `None`. `restarted=false` reports no instances; 409, unknown response, or wait failure never switches to scale or replays. Enabled unpaused `scaling_schedule` owns `replicas`. Legacy schemas keep scale-to-zero/restore (refusing stopped models, groups, and enabled schedules). |
| `models delete --yes` | Deletes the model and verifies readback | Reports `deleted=true` and `verification.resource="not_visible"` on `GET` HTTP `404`; on `v2.3.1` HTTP `202` stop-barrier deletes with `ModelPublic.deleted_at` set, reports `deleted=false`, `cleanup_pending=true`, `deleted_at`, and `verification.resource="deletion_pending"` (returning `write_observation_failed` if `GET` returns `200` with `deleted_at=null` after a synchronous `200`/`204` delete). `ModelPublic.deleted_at` is read-only on `models update`. |
| `models update` | Reports `data.change_summary` with per-field `before`/`after`/`changed` and collection `added`/`removed` | Array and object fields replace the whole value; `scale`/`update` report saved configuration separately from runtime activation. |

One `models logs` call reads one instance and supports snapshot filtering, paginated windows, multi-component sources, and private downloads:

- Snapshot and filtering: `--tail` defaults to `200`, `--tail -1` reads the full log, and `0` or other negatives fail before any request (`--follow` returns `argument_error`, snapshot returns `validation_error`, exit code `2`). Reaching the requested tail warns with `log_sample_may_be_truncated`. `--grep` filters the fetched sample without extra requests.
- Paginated windows: `--offset N` (`>= 0`) and `--limit N` (`1..10000`, default `1000`; `--limit` requires `--offset`) populate `data.log_window` from `X-Log-*` headers and conflict with `--tail`, `--follow`, and `--download-to` (`conflicting_log_range_options`).
- Distributed/multi-component sources: `--source SOURCE_ID` selects an exact ID from `data.log_options` for reads, `--follow`, and `--download-to`. Omitting `--worker-id` resolves the unique worker (`worker_id_required_for_source`, `log_source_worker_ambiguous`, `invalid_log_source`, or `log_source_unavailable`); `--source` conflicts with `--container` and `--previous` (`conflicting_log_source_options`), omits those query params, and records `worker_id` and `source` in `data.log_request` and JSONL `events.identity`.
- Log downloads: `--download-to PATH` streams `GET /v2/model-instances/{id}/logs/download` (`Accept-Encoding: identity`, `follow_redirects=False`, `104,857,600`-byte cap) to a new mode-`0600` `.log` or `.zip` file (`data.download` records `saved_to`, `bytes_written`, `content_type`, `archive_format`; `analysis` and `logs` stay `null`). Reserves destination and temp file before network calls and unlinks on failure; rejects existing paths (`download_destination_exists`), compressed or oversized downloads (`log_download_encoding_unsupported`, `log_download_too_large`), `--worker-id` without `--source` (`source_required_for_worker_download`), and conflicting flags (`conflicting_log_download_options`).

Instance and model-file commands:

- `instances list` (`--model NAME_OR_ID`, `--model-id`, `--worker-id`, `--cluster-id`, `--state`, `--search`, `--watch*`, no `--sort-by`), `instances get [--check-configuration]` (HTTP `409` -> `configuration_stale`), and `instances log-options <ID>` scrub secrets across `state_message`, `cache_config`, `distributed_servers.legacy_stop.token`, and `subordinate_workers[*].arguments` (`redact_sensitive_fields` also scrubs `arguments`/`args`, `cache_config.files`, and `cache_config.env`).
- `models files` (`--sort-by`, `--watch*`), `models file-get`, and `models file-reset --yes` (non-`ready` reset); creating, updating, or deleting model files and bulk YAML export stay in the GPUStack Web UI or IaC.

For an existing deployment selected by name or ID, `models wait` prefers its observed same-name route. If none is reported, it accepts a single unambiguous linked route and pins its ID for later checks. Multiple remaining routes require an explicit `--route`; they never become a successful wait by selecting the first active target. Explicit route selectors and new-deployment waits retain their selected route identity.

Route ambiguity returns `user_action_required` with
`reason=route_target_identity_ambiguous`, candidate `route_ids`, `routes` and
`suggested_commands`; it does not consume the readiness timeout. Each suggestion
is the exact selector for one candidate under the original operation, so `wait`
suggests `wait` and a restart preflight suggests `restart` without `--yes`. Only
this model's targets participate
in the same-name preference. Restart checks known ambiguity before POST or replica
writes and pins a uniquely observed route ID. A readiness failure after accepted
restart writes retains `request_outcome=succeeded` and completed-stage evidence.
Selectors remain mutually exclusive; use an exact `--route` when choosing an alias.
All `23` write-confirmation commands accept `--yes` and `--confirm` interchangeably, prompting `[y/N]` on an interactive TTY without `--no-input` (except `deploy`, which enters its plan-review menu) and requiring explicit confirmation in `--no-input`/non-TTY mode. Two guards can refuse missing confirmation (both exit `6` before `config_error`): the dispatch gate reports `details.reason=confirmation_required_before_dispatch` before any handler runs, and the handler gate reports `details.reason=confirmation_required`. Neither sends a request.

A wait that never observed a linked route target adds `route_observation` to the
timeout details, with `reason=route_targets_not_observed` and
`gpustackctl routes list`. Only a completed route lookup can produce that claim,
because a failed lookup does not establish that a route is missing.

`models restore-plan --snapshot-file baseline.json --save-to restore-plan.json` only creates a restoration plan. Execute it through `deploy apply --confirm`; use the effect-appropriate rollout and `restore-verify` afterwards. Do not call plan generation a completed restoration.

Reviewed vLLM candidates accept changes to structured `speculative_config` through
the existing value validator: null or disabled speculation, or built-in MTP with
1..16 draft tokens and no separate draft model. This uses the same configuration
support checks for baseline, candidate and restoration. It still requires a
complete baseline, current startup evidence and effect-scoped runtime/inference
verification; accepting the change does not establish a performance gain.
`access show` returns connection instructions. `access create` creates a restricted key; `api-keys` (including `api-keys delete`) exposes explicit key administration. `routes policy get --id ID` reads access policy and the complete principal grant list. `routes policy set --id ID --policy POLICY --yes` changes that policy and verifies readback. Explicit `--principals-json` replaces the complete list; `[]` clears it, omission preserves the server's list. An inaccessible or mismatched readback fails while preserving the accepted-write fact. A lost write response is unknown and is never resent automatically.

Use `--cluster-id` for numeric cluster IDs. Capability discovery additionally supports the mutually exclusive `--cluster-name` for an exact name. Numeric names such as `1` or `01` are still names, never inferred IDs. File inputs use `--snapshot-file`; `--id` remains appropriate within one resource, while cross-resource selectors remain `--model-id` and `--route-id`. `--timeout` and `--wait-timeout` intentionally retain their different scope.

### Clusters, workers, routes, and route targets

- `route-targets update` requires at least one explicit change (`--weight`, `--provider-id`, `--overridden-model-name`/`--clear-overridden-model-name`, or `--max-running-requests`/`--clear-max-running-requests`) before any remote read, and rejects `fallback_status_codes` before requests (`reason=fallback_status_codes_use_set_fallback`, `request_outcome=not_sent`; use `route-targets set-fallback`). For decision providers (`gpustack-lb-typesafe`), preflight rejects unsupported bindings (`provider_decision_service_unsupported`). Same-value requests report `phase=no_changes` and `request_outcome=not_sent`; otherwise the CLI checks identity and drift, writes once, and verifies configuration in a separate read (10-second limit per observation), keeping the target under `data.resource`. `request_outcome=not_sent` with `write_not_sent` appears only when no request reached the transport; lost responses remain `unknown` and are not replayed.
- `workers update` accepts positional `ID_OR_NAME`, `--id`, or `--name`, and updates `--maintenance enabled|disabled` and `--maintenance-message TEXT` (pass `""` to clear) only; worker renaming, label editing, deletion, and SSH private key download stay in the GPUStack Web UI or IaC.
- Read-only fleet filters and sorting: `clusters {list,get,access,topology}` (`list` accepts `--name`, `--search`, `--mine`, `--gpu-instance-enabled`, `--sort-by`; no `--watch*`), `workers list` (`--cluster-id`, `--name`, `--uuid`, `--me`, `--label`, `--sort-by`, `--watch*`), `backends {list,catalog,get}` (`catalog` reads `GET /v2/inference-backends/list`, `list` filters with `--search`, `--include-deprecated`, `--community`, `--backend-source`; no `--sort-by`/`--watch*`), `routes list` (`--name`, `--search`, `--categories`, `--sort-by`), `route-targets list` (`--name`, `--search`, `--route-name`, `--model-id`, `--provider-id`, `--sort-by`), and read-only `model-providers {list,get}` (`list` takes `--name`, `--search`, `--sort-by`). All `10` `--sort-by` list commands (`models list`, `models files`, `models my-models`, `routes list`, `route-targets list`, `model-providers list`, `api-keys list`, `clusters list`, `workers list`, and `gpu-devices list`) map to upstream `uses_order_by=True` endpoints on paginated list snapshots; combining `--sort-by` with `--watch` strips `sort_by` and emits `watch_sort_by_ignored`, and `workers list --me --watch` fails closed before connecting.
- Organization ownership checks: when a management request names an organization, writes on existing routes (`routes update/delete/policy set`), route targets (`route-targets update/delete/set-fallback`), and API keys (`api-keys update/delete`) verify `owner_principal_id` belongs to that organization (normalizing zero-padded positive integers such as `"0012"` == `12` while keeping the strict `int` guard on `owner_principal_id`), failing pre-write with `organization_scope_unverified` or `organization_mismatch` on gaps or mismatches. `routes create`, `api-keys create`, `access create`, and `require_requested_model_scope` share the same positive-integer comparison.
- Qualified route selectors such as `team/qwen` are accepted only when the server exposes the full inference name through `/v2/my-models/{id}` or an observed organization owner (`/v2/users/me/organizations`, then `/v2/organizations/{id}`; personal and platform routes stay unprefixed).

Routes, category-aware smoke, and access snippets:

- `routes create` submits one POST and succeeds only after readback verifies the response ID and declared configuration. `routes create` and `routes update` support the `"decision"` category added in `v2.3.1` and `--plugins-json` (`least-load`, `session-affinity`, `decision-service`, plus `lb` on `routes update`; `routes create` rejects `lb` with `route_lb_plugin_readback_unavailable`, `plugins.lb` excludes `lb_mode`, `fallback` is rejected, and reserved plugin keys in `meta` fail with `route_meta_reserved_plugin_keys`). `routes list` and `models list` accept repeatable `--categories` filters validated locally.
- `models smoke` dispatches by route category (`llm`, empty, or `unknown` -> `chat_completions` on `POST /v1/chat/completions`, `embedding` -> `embeddings` on `POST /v1/embeddings`, `reranker` -> `rerank` on `POST /v1/rerank`, `decision` -> `decision` on `POST /v1/systemone`), rejects `image`, `speech_to_text`, and `text_to_speech` at preflight (`validation_error`, `reason=unsupported_route_category`, `request_count=0`, `remote_consumption_unknown=False`), restricts `--stream` to `chat_completions` (`reason=stream_unsupported_for_category`, `request_count=0`), reports `protocol`, redacted `protocol_summary`, and `request_limits.max_tokens=null` for non-chat protocols, and shares this check across `models rollout apply`, `models runtime verify`, and `models restore-verify` (checking `smoke.endpoint` against `SMOKE_ENDPOINT_PATHS[protocol]`).
- `models benchmark` sends `POST /v1/chat/completions`, rejects explicit non-LLM categories at preflight (`unsupported_route_category`, `request_count=0`), and unlinks an unreplaced 0-byte `--result-file` reservation when preflight fails before sending requests (`remote_consumption_unknown=False`).
- `access show` and `access create` populate `route.categories`, `route.bound_models`, `route.bound_providers`, and category-aware `snippets.endpoint_example` (`chat_completions`, `embeddings`, `rerank`, `decision` on `/v1/systemone`, `image` on `/v1/images/generations`, `text_to_speech` on `/v1/audio/speech`, `speech_to_text` on `/v1/audio/transcriptions` with `multipart/form-data` `form_fields`), which `--pretty` renders under `Client examples:`. `api-keys list` takes `--user-id` (`*` or positive integer), `--search`, and `--sort-by`; `model-providers {list,get}` is read-only with SHA-256 `api_tokens` masking.
- An accepted `routes create` response without a usable ID, or failed readback, returns `write_observation_failed` with `request_outcome=succeeded`; a lost response returns `write_outcome_unknown`. Neither permits resubmission or claiming a same-name resource, and configuration verification does not prove serving readiness.

> [!NOTE]
> Server-side `benchmarks` (`/v2/benchmarks`), infrastructure CRUD (`clusters {create,update,delete,set-default,topology-locations}` and `topology --preview-file`, `backends {create,update,delete}`, `model-providers {create,update,delete,get-models,test-model,test-decision-model}`, `workers {delete,label-options,labels,privatekey}`), auxiliary model commands (`models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}`), `route-targets create`, `dashboard`, `/v2/usage/*`, `cache-services`, browser `302` `/dashboard` routes, `SYSTEM` callbacks (`/metrics`, `/results`), `/v2/benchmark-proxy/*`, and `/v2/ota-sources/cache-provider` stay excluded from the CLI (`execution_restrictions: {}`). `capabilities` still probes `/v2/benchmarks` read-only, while client-side `models benchmark --trials` covers bounded `/v1/chat/completions` comparisons and `models snapshot` + `models restore-plan` cover single-model baselines.

Appending arbitrary route targets (`route-targets create`) is excluded from the CLI because the reviewed server `add-targets` endpoint replaces the complete target set and deletes omitted targets. `deploy apply` creates model targets, and `routes update --targets-json` replaces the complete set explicitly. `routes create` accepts `--result-file PATH`, reserving a new private file before remote requests: a preflight failure preserves redacted intent and context with `phase=preflight`, `request_outcome=not_sent`, and `observation.status=not_requested` while keeping the original error and exit code; a file's state after forced termination does not prove whether creation ran.

`route-targets set-fallback` reads the complete route target set, computes affected peers, checks drift before its single POST, and verifies the complete set afterwards (10-second deadline per observation stage). Setting a new fallback can clear peers; clearing affects only the selected target; identical assignments follow server early-return semantics. Failed pagination or mismatched peers retains completed observations and the write outcome. These reads are not an atomic lock.

### Configuration restoration, `--dry-run`, and `models update --wait`

Restore plans and apply share the snapshot field scope so complete snapshots restore admitted non-tuning fields while ordinary tuning plans keep their scope. Identity, capability, and configuration drift still stop apply, and source restoration explicitly clears previous source references.

`models update` preserves empty strings and null as distinct values for nullable fields such as `description`, `run_command`, `image_name`, and `backend_version`; required identity strings keep nonempty checks.

- Change summary: `data.change_summary.fields[].changed` compares original pre-write and verified post-write records before display projection. When env is omitted or a URL is narrowed, `values_projected=true` is set and `added`/`removed` are omitted; collection totals count only fields displayed in full, and same-value updates report `changed=false`. For unprojected collections, explicit null reports removed entries while replacing null reports additions.
- Readback verification: reuses creation field comparison, accepting `allowed_users` to `allowed_principals` normalization, LoRA prefix removal, and server defaults inside declared configuration objects while comparing explicit members, list order, and free-form maps strictly (`fields_not_persisted` with `request_outcome=succeeded` on real mismatches).
- Scaling schedule guard: an enabled `scaling_schedule` owns `replicas` (even when paused). `models update` changing replicas, `models scale`, and `models stop` refuse before PUT with `reason=replicas_managed_by_scaling_schedule` and `request_outcome=not_sent`.
- `--dry-run` previews: `models update --dry-run` runs without `--yes` (rejecting `--wait` with `dry_run_conflicts_with_wait`), stopping before `PUT` (`dry_run=true`, `remote_write=false`, `phase="dry_run"`, `request_outcome="not_sent"`, `verification={"configuration": "not_written", "runtime": "not_checked", "capacity_released": "not_checked"}`) and returning projected `model_before`/`model_after` and `change_summary`. All `22` `--dry-run` commands (all `23` confirmation commands except `access create`) preview redacted diffs or planned requests without `--yes`, printing `[DRY RUN] No changes written to Server.` in `--pretty` mode.
- `models update --wait`: accepts `--wait-timeout SECONDS` (alias `--timeout`, default 300), `--wait-interval SECONDS` (default 2), and `--progress auto|plain|jsonl|quiet` (default `quiet` in JSON, `auto` in pretty). Rejects `replicas=0` (`validation_error`, `reason=wait_requires_positive_replicas`) before `PUT` or after `PUT` if `model_after.replicas <= 0` while preserving write evidence. After configuration readback matches, polls existing replica and route readiness into `data.wait` (`requested=true`, `ready=true`, `readiness`) without replacing instances or running inference, keeping `restart_required=true` and `verification.runtime="not_checked"` when a restart is still needed. On wait failure, timeout (`wait_timeout`), or interrupt (`wait_interrupted`), preserves the full write receipt (`model_before`, `model_after`, `changed_fields`, `change_summary`, `wait.requested=true`, `wait.ready=false`, `request_outcome=succeeded`, `write_performed=true`, `phase=readiness`); inspect status instead of replaying `models update`.

## Backends and deployment dependencies

`backends {list,catalog,get}` are read-only in the CLI. Creating, updating, or deleting custom inference backend rows stays in the GPUStack Web UI or IaC. Once a custom backend exists on Server, `backends list`, `backends catalog`, `backends get`, and `deploy plan` read and bind it normally.

Deployment dependencies prefer an exact backend name. Only when no exact row exists do the established built-in aliases apply. Custom names with different case or spaces remain distinct; multiple exact rows remain ambiguous.

Public reads, write results and failure evidence omit opaque command, parameter and environment fields. Evaluation, deployment planning and snapshots share credential argument checks, including `--hf-token`, `--access-token` and `--openai-api-key` in attached, separated and combined forms. Public model records omit the entire credential-bearing `backend_parameters` field. Historical credential-bearing snapshots are rejected without rewriting the input file.

## Key delivery and failed cleanup

To delete a key created by `access create`, use its saved ID with `api-keys delete --id ID --yes`.
It enforces deletion and readback checks and deletes only an explicitly authorized key ID,
placing the deletion result under `data.resource`. Automation reads that contract.

`api-keys get --id ID`, and the readback after `api-keys update`, query the authorized collection with `user_id=*` and match the requested ID. A platform administrator in the cross-organization view can therefore verify a key it was allowed to update; the Server still filters the response to the caller's permitted scope, so this does not widen `api-keys list` or grant access to another scope. `api-keys update` accepts repeatable `--clear` (`description`, `allowed_model_names`) to send explicit `null` for cleared fields (readback accepts `null` or `""` for cleared `description`, and `null` or `[]` for cleared `allowed_model_names`), while `--description`, `--scope`, and `--allowed-model-name` take string values; setting and clearing the same field in one command fails before connecting with `ValidationError` (`reason="conflicting_clear_fields"`, `fields`, `request_outcome="not_sent"`).

Both `api-keys create` and `access create` check a positive integer response ID,
matching `scope` and `allowed_model_names`, and a usable one-time secret before
delivery. Omitted model restrictions allow an explicit null or empty response list;
a missing field is not evidence. Finite expiry retains its deadline check. These
creation-response checks do not prove inference works or prevent later policy changes.

Accepted but unverified `api-keys create` fails without delivering a secret or
automatically revoking/recreating a key. Safe evidence retains `request_outcome=succeeded`,
`observation.status=unverified` and a recovery command. `access create` retains its
existing cleanup on identity/restriction/secret validation failure, but only for a
reliable response ID. Finite-expiry failures retain metadata for operator recovery
without automatic cleanup.

Cleanup sends at most one DELETE and observes the complete visible inventory.
`cleanup.request_outcome` distinguishes `not_sent`, `failed`, `unknown`, `succeeded`;
`cleanup.verification.resource` separately reports `visible`, `not_visible`, or
`unknown` in the current context. `cleanup.succeeded=true` requires accepted deletion
and observed absence, false means rejection, and null means unverified completion.
A 204 alone is insufficient. `cleanup_required=true` calls for investigation, not
automatic deletion or recreation. Lost responses are not replayed; an unreliable
ID authorizes no cleanup.

## Read cost and deadlines

`list/get` under `api-keys`, `route-targets`, `model-providers`, `workers`, `gpu-devices`, `routes`, `clusters`, `instances`, and `backends`, as well as `models {catalog,pd-modes,draft-models,my-models,file-get}`, `instances log-options`, `clusters {access,topology}`, `backends catalog`, `status`, `configure --check`/`--check-tenant`, `config {check,whoami}`, remote `capabilities`, `access show`, and `routes policy get`, accept `--read-timeout SECONDS` (finite, positive; default 30). One deadline covers the read handler, including client construction and all pages, not a fresh budget per request (default offline `configure` bypasses read-timeout wrapping).
Expiry returns exit 4 with `read_timeout` and `complete=false`, never partial success.
Configuration loading and output rendering are outside this deadline. The POSIX
main-thread guard does not replace transport timeouts or guarantee immediate
interruption inside every native extension.

`workers get`, `gpu-devices get`, `instances get`, `routes get`, `routes policy get`, `clusters get`,
and `backends get` use their exact resource endpoints (`gpu-devices get` calls
`/v2/gpu-devices/{id}` with URL path-segment escaping, falling back to a paginated
list scan on HTTP 405 or `DependencyError`).
API key and target queries (`api-keys`, `route-targets`) retain
complete pagination because the reviewed Server has no single-object GET for them.
This option does not wrap `capabilities --local`, `--watch` streams, writes, write observations, inference,
or other command families; those retain their existing budget rules.

For `--watch` streams (`models list`, `models files`, `models my-models`, `instances list`, `workers list`, and `gpu-devices list`), `--watch-timeout SECONDS` (default 60) governs stream duration while `--read-timeout` applies only to non-watch reads. The watch deadline is checked on incoming chunk boundaries and per-read idle timeouts, so periodic server heartbeats can keep an open stream active until the next chunk check.

For models with roles, the preload and readiness polling share one wait deadline.
`--wait-timeout 0` requests at most one observation within that budget, with bounded
I/O. Diagnostic collection keeps its separate budget.

## Automation, output and failures

### Output formats and `--jq` filtering

| Output option | Default and scope | Contract behavior |
| --- | --- | --- |
| `--pretty` / `--output pretty` | Default when stdout is a TTY | Normal results write stdout and errors write stderr (including syntax errors in a pipe). Applies restrained ANSI styling on TTYs when neither `NO_COLOR` nor `TERM=dumb` is set, aligns CJK table widths while protecting `ID`, renders `Client examples:` on `access show` and `Download` metadata on `models logs --download-to`, and covers `79` dedicated views (every command except `completion` and bare `models`). |
| `--output json` | Default when redirected; required for scripts and agents | Emits one complete JSON response on stdout without prompts or progress; failures remain structured JSON on stdout with a nonzero exit code. Scripts and agents always pass `--no-input --output json` (even on pseudo-terminals). |
| `--compact` | Single-line JSON (`separators=(",", ":")`) | Switches default TTY output to JSON; rejects combinations with `--pretty`, `-o pretty`, or `--output jsonl` before execution. |
| `--jq PATH` | Projects a value from a successful response | Switches TTY output to JSON and works alongside `--pretty` (`--output jsonl` rejects `--jq`). Supports dotted names, numeric indexes, `[]` array fan-out (`not_a_list` on non-lists), `?`, `|`, `//`, `length`, `keys`, `keys_unsorted`, `values`, `type`, `first`, `last`, `empty`, `map(...)`, and `select(...)`. Present `null` prints an empty line; invalid syntax fails before dispatch. Missing fields discovered after completion preserve `operation_completed=true`, summary, original `data`, `warnings`, and `operation_meta`. |
| `--output jsonl` | `7` streaming commands (`models logs --follow` + `6` `--watch` lists) | Covers `models list`, `models files`, `models my-models`, `instances list`, `workers list`, and `gpu-devices list` (with `--watch-timeout`/`--max-events`, SSE and `PaginatedList` snapshots); single-snapshot commands exit `2` on `--output jsonl`. `--progress jsonl` writes stderr observation events only. |

- Syntax errors keep conventional usage on an interactive TTY unless a machine format or `--no-input` (without explicit pretty) requests structured output; parser errors suggest close command/option typos and cross-hint `--yes` vs `--confirm`.
- Scripts must use full long-option names: `--out`, `--y`, `--conf`, `--cluster`, and `--snapshot` are not aliases.

`--no-input` may be placed at the root, group or command level. It forbids prompts even on a pseudo-terminal; it does not supply missing inputs or imply `--yes`, `--confirm` or inference permission. Explicit piped credential/plan data remains allowed. `--help` and `--version` require no connection.

Read the exit status and structured error, including retained `data`, rather than treating every nonzero result as "nothing happened". A write response can be lost after the server accepted it. Preserve the native plan, receipt and journal, execute only authorized observation commands in the same context, and report unresolved resources. Never edit a saved plan/hash or replay a write to make an error disappear.

For an existing-model apply, a readiness error uses `errors[].details.phase=readiness`.
If the wait supplied an internal phase, `readiness_phase` retains it, such as `preflight`.
The error and saved receipt retain `request_outcome` and `write_performed`.

Adapter response-validation failures (even without the upstream SDK installed at runtime) return `unsupported_response`
with `reason=sdk_validation_failed` (exit 4). Validation input containing words such as
`timed out` does not turn that error into `remote_unavailable`.

An explicit `--output jsonl` also governs startup failures: invalid arguments, unsupported command/format combinations and configuration errors produce one `error` event followed by one `end` event. The same event schema and sequence fields apply, with an empty identity until the target is known. No normal JSON envelope or usage text is inserted into this stream. Explicit `--help` and `--version` remain plain informational output. Human-readable results, errors and log snapshots remove terminal control sequences from untrusted text; JSON retains the original escaped strings.

Private result files retain operation evidence through writing, flushing, `fsync` and closing. A storage failure returns `result_file_write_failed` with the available evidence and warnings; `details.reason=result_file_close_failed` identifies a closing failure. If the operation already failed, its error code, exit status and known or unknown outcome stay intact, with the storage failure recorded in `details.result_file_error`. Closing errors do not replace an earlier storage error. A failed save may leave an empty, partial or complete file; preserve the returned evidence and never repeat a remote operation merely to repair its result file.

Benchmark `--result-file` is exclusively reserved with mode 0600 before measurement, including repeated trials. An unwritable destination prevents measurement. The same storage-failure rules apply, with the available native report retained in `data`; the saved file schema remains the native report rather than a CLI envelope.

### Follow-up metadata

Every ordinary JSON envelope includes `meta.follow_up`. It projects known target fields, the error or blocked-plan reason, write outcome, retained native artifacts and registered CLI actions from existing result fields. It does not reinterpret logs or prose, grant authorization, execute a command or replace `data` and `errors`.

`target` contains only observed server/profile/model/cluster/route fields. `artifacts[].kind` is one of `plan`, `source_plan`, `snapshot`, `rollout` or `result`; each path also names its original field in `source`. `actions[]` contain a registered `command`, its CLI `effect` (`read`, `write`, `mixed`, `evaluation` or `inference`) and the field they came from. Suggested actions preserve the selected profile and organization context without exposing the key. Prose, shell pipelines, unknown commands and log text never become actions. An empty action list does not prove the objective complete; `authorization` is always `not_granted`.

The same view is saved with private result files. Existing fields keep their meaning, and consumers can continue reading them when `meta.follow_up` is absent in an older build.

### Machine-output compatibility

Ordinary JSON uses the command and `meta.version` (CLI software version) to identify
its documented contract; no separate envelope schema version is introduced. JSONL
continues to use `schema_version=1` for its events. Neither identifies the Server build.

Within a released minor line, patch releases preserve documented field names, types,
meanings and existing exit-code mappings. Optional fields and diagnostic codes may
be added; consumers ignore unknown fields and retain unknown diagnostics. New enum
values must not be interpreted as existing success or verified states: stop or hand
off if a decision value is unfamiliar. `summary` and human messages are not parsing contracts.

Field removal/renaming, type/nullability/meaning changes and remapping existing error
exit codes require migration notes and a compatibility boundary: a new minor line
during 0.x, a major version after 1.0. Fixing unsafe success claims may turn success
into failure; document the safety correction and caller impact instead of preserving
the bug. Unshipped candidate consumers pin artifact hashes and migrate together;
earlier 0.1.0 candidates are not all compatible with this working tree.

## Update callers of the unshipped candidate

This revision does not retain parallel compatibility commands for unshipped names. Use the following migration when updating scripts and Skills:

| Previous call | Current call |
| --- | --- |
| `model-evaluations evaluate` | `deploy evaluate` |
| `models rollout-plan` | `models rollout plan` |
| `models rollout ... --confirm` | `models rollout apply ... --confirm` |
| `models rollout ... --status` | `models rollout status ...` |
| `models runtime-observe` / `models runtime-verify` | `models runtime observe` / `models runtime verify` |
| `models snapshot --route ... --save-to ...` | `models snapshot create --route ... --save-to ...` |
| `models snapshot --snapshot-file ...` | `models snapshot show --snapshot-file ...` |
| `routes policy-get` / `routes policy-set` | `routes policy get` / `routes policy set` |

The earlier `models restore` becomes `models restore-plan`, `--snapshot` becomes `--snapshot-file`, and numeric `--cluster` becomes `--cluster-id`. For connection information, replace `routes access-get` with `access show --route NAME`; permission policy uses `routes policy get`. Replace `routes access-set` with `routes policy set`. `api-keys update --name` is removed because key names are immutable; it now fails at argument parsing. Add explicit `--yes` to previously unconfirmed ordinary writes. Use `--pretty` where terminal-oriented rendering is intended, and read human-readable errors from stderr.

Old historical reports retain their original commands and build scope. Do not replay them as current installation instructions. Each changed CLI/Skill combination needs its own source, installation, real-target and independent-operator evidence; this document grants no release or real-cluster authority.
