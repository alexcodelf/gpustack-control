[English](gpustack-cli-mvp-spec.md) | [简体中文](gpustack-cli-mvp-spec.zh-CN.md)

Internal test addresses are redacted as `<GPUSTACK_URL>`; the original addresses remain in private acceptance receipts.

Team brief: [English](gpustack-cli-mvp-brief.md) |
[简体中文](gpustack-cli-mvp-brief.zh-CN.md)

# GPUStack CLI MVP Technical Specification

Maintenance uses `gpustackctl 0.1.0`; the full rewrite is paused. Implemented command coverage is broader than the [first-release support matrix](../contracts/upstream-support-matrix.md). Historical October 6 and 7 `v2.2.3` vLLM/SGLang generation and the October 7 final repaired wheel's two read-only checks have separate [build-scoped records](#live-evidence); current `7fd0737` `v2.3.1` records are in the [validation summary](../release/validation.md). New bundles follow the [release checklist](../release/mvp-release-checklist.md).

<a id="spec-document-contract"></a>
## 1. About this document

This specification defines the first CLI MVP as it exists in this repository.
It covers user scenarios, commands, parameters, input sources, interaction
rules, JSON response and error formats, implementation status, and release work.

The [deployment wait and log interaction specification](deployment-observation-spec.md)
defines implemented dynamic progress and continuous log output, including their
compatibility rules and verification scope.

Use the documents in this order:

1. [GPUStack CLI MVP Team Brief](gpustack-cli-mvp-brief.md) for a short
   product and release overview.
2. This specification for the full CLI behavior.
3. [agent-control-mvp.md](agent-control-mvp.md) for broader product design,
   upstream capability analysis, and historical decisions.
4. [skills/gpustack-model-ops/SKILL.md](../../skills/gpustack-model-ops/SKILL.md) for
   the runtime instructions used by an LLM agent.

When a statement conflicts, current behavior is determined by:

1. parser and implementation under `src/gpustack_ctl/`;
2. behavior tests under `tests/unit/`;
3. runtime Skill documents under `skills/gpustack-model-ops/`;
4. this specification and the broader product design.

This is a technical product specification, not a runtime Skill. It must not be
used as a substitute for the command-specific agent instructions.

The local CLI/API boundary reference is documented in
[`skills/gpustack-model-ops/references/api-boundary.md`](../../skills/gpustack-model-ops/references/api-boundary.md). Its command map
comes from `capabilities --output json` and covers only API resources already
exposed by the CLI. Management calls use `/v2`; inference calls use `/v1`.

The status labels used below have precise meanings:

- **Implemented**: the behavior exists in this repository.
- **Locally verified**: automated local checks cover the behavior.
- **Live verified**: a recorded run exercised a real GPUStack service.
- **Release blocker**: release needs the item completed or explicitly accepted.

### Selected acceptance and recovery corrections

[The design](deployment-acceptance-and-recovery-design.md) fixes the deployment MVP
endpoint at restricted generation on the same newly created target, with cleanup
for test-owned resources. The local-path gate implements this sequence and has
local CLI/loopback coverage. The 2026-09-20 record
adds scoped installed-wheel live acceptance; the 2026-09-21 status
records that historical Shell gate's incomplete live rerun.
ADR-0011 records that contract. A different route's historical smoke cannot fill it.

The session-budget proposal in ADR-0012 was cancelled when the experiment executor
was removed. Independent recovery still requires fresh runtime evidence and the
original rollout journal; an empty new diff does not discharge outstanding work.

New tuning follows [ADR-0013](../adr/0013-agent-led-tuning-and-cli-primitives.md) and
[the Agent runbook](../../skills/gpustack-model-ops/references/tuning.md): goals, candidate choice,
sequencing and adoption belong to the Agent; execution and evidence remain in the CLI.
The unshipped experiment coordinator has been removed without a compatibility
interface. Standalone calls retain their own bounds and evidence checks, not a
cumulative quota or authority to replay an unresolved operation.

The first tuning acceptance uses supervised bounded operations with fixed text
inputs, one user message per benchmark request. Shared production models may be
tuned in place under full impact authorization, accepted downtime conditions and
a feasible recovery path. Unknown build identity is evaluated per candidate;
unverified build-specific dependencies remain blockers. See
[ADR-0015](../adr/0015-supervised-tuning-scope.md) and the Agent runbook for the rules.

Existing-model plans record hash-covered `change_impact`; apply re-observes affected
routes and targets. Tuning uses `deploy plan --baseline-snapshot BASELINE` to check
complete baseline equality, supported runtime coverage, replica bounds and current
instance health, topology and generations before writes. Generic changes report
`candidate_verification=not_requested`. These reads do not reserve capacity or verify
inference credentials. Local fixed-text baseline/candidate/restored measurements do
not close representative live workload acceptance or independent Agent evaluation.
The [recovery scope audit](tuning-recovery-scope.zh-CN.md) retains the existing policy.

<a id="spec-scope"></a>
## 2. Scope and users

### Local maintenance and fallback operations

`workers update` accepts positional `ID_OR_NAME`, `--id ID`, or `--name NAME` and edits `--maintenance enabled|disabled` and `--maintenance-message` only. Omitted fields are preserved from a raw snapshot. The CLI checks the snapshot again before PUT and verifies the maintenance state after PUT; only the output is redacted.

Worker deletion, renaming, label editing, and SSH private key downloads (`workers {delete,label-options,labels,privatekey}`), cluster writes (`clusters {create,update,delete,set-default,topology-locations}` and `clusters topology --preview-file`), backend writes (`backends {create,update,delete}`), external provider writes and probes (`model-providers {create,update,delete,get-models,test-model,test-decision-model}`), server-side `benchmarks` (`/v2/benchmarks`), auxiliary model commands (`models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}`), and `route-targets create` are excluded from the `81`-command CLI surface (`execution_restrictions: {}`) and handled in the GPUStack Web UI or IaC.

Re-introducing infrastructure destruction in the CLI would require a demonstrated destruction workflow, review of cascading effects, tenant visibility and server-side concurrency protection for the target Server build, and end-to-end acceptance on authorized disposable infrastructure. It is not a prerequisite for the initial deployment release.

`route-targets set-fallback --id ID --status-code 5xx --yes` sets fallback; `--status-code 4xx` can also be supplied. GPUStack replaces the previous fallback on that route when setting one. Use `--clear --yes` to send `fallback_status_codes: null` for the selected target. The two inputs are mutually exclusive; neither omitted flags nor an empty list imply clearing. The CLI checks the complete route target set for drift before the single POST and verifies its expected membership and configuration afterwards, including cleared peers. An already-identical assignment follows the Server's early-return behavior. Each observation stage has a ten-second total deadline; reads do not provide an atomic concurrent-write lock. Native fallback or DELETE failures are not converted into a parent route target-set replacement.

`routes create` requires response-ID-bound configuration readback for success and accepts `--result-file PATH` for private evidence; `route-targets create` is excluded from the CLI (`deploy apply` creates model targets). See the [command contract](../contracts/cli-command-contract.md) for postconditions and excluded boundaries. The [reviewed default-field policy](../contracts/reviewed-default-field-compatibility.md) covers only four neutral values; generic patch acceptance does not prove planning or complete restoration support.

These contracts have local HTTP fault tests, not live permission/cascade approval.

### 2.1 Product outcome

The MVP provides a deterministic bridge from terminal users, LLM agents,
Skills, scripts, and CI to the GPUStack control plane:

```text
request
  -> resolve an exact model reference when needed
  -> optionally inspect source evidence
  -> create a small immutable deployment plan
  -> review and confirm the plan
  -> apply the exact confirmed plan
  -> observe model and route readiness
  -> create or display route-based inference access
```

GPUStack owns resources, authorization, and runtime state. The CLI owns command
validation, workflow safety boundaries, stable output, and narrow compatibility
handling. A Skill owns agent sequencing and user-decision guidance.

The MVP is not an IaC system. It does not own a resource graph, desired-state
reconciliation, persistent state, refresh, locking, or state migration. Its
`plan` is ordinary JSON for one deployment request.

### 2.2 Required scenarios

| ID | Scenario | Expected result | MVP role |
| --- | --- | --- | --- |
| S1 | Configure a GPUStack endpoint | Save and select a named local profile without exposing the saved key from `config get/list` | Setup |
| S2 | Deploy an exact model reference from an agent or CI | Inspect, plan, confirm outside the CLI, apply the exact plan, and wait with bounded diagnostics | Core |
| S3 | Deploy an ambiguous model query from a terminal | Resolve candidates, inspect one reference, review one active plan, then apply or cancel | Guided core path |
| S4 | Obtain access for a ready route | Return `/v1`, route-visible model names, OpenAI/OpenClaw snippets, and a verified scoped inference key | Core |
| S5 | Investigate a slow or unhealthy deployment | Return status, selected logs, rule-based signals, and follow-up commands | Diagnostics |
| S6 | List, wait, scale, stop, delete, or revoke | Perform an explicit observation or mutation and return evidence | Operational extension |

### 2.3 Users

**Terminal users** normally configure a profile and may use `deploy`
for guided candidate selection and plan review. Bare `models` selects an existing
deployment for status, recent logs or access snippets; it performs no mutation or
inference. The [task guide](../contracts/cli-command-contract.md#deployment-and-tuning-tasks)
connects these observations with the explicit tuning operations.

**LLM agents** use the runtime Skill, primitive commands, and the JSON response format.
They show candidates and plans before deployment writes and use stable error
codes to decide whether to stop, inspect, replan, or ask the user.

**CI and scripts** use explicit profiles or environment variables, explicit
plan input, and JSON output. They do not depend on prompts.

<a id="spec-journeys"></a>
## 3. Core journeys

### 3.1 Human terminal journey

Select an exact numeric cluster and model before assessment. `gpustackctl deploy --model qwen3 --cluster-id 1 --backend vllm` presents candidates and one Server assessment without using an LLM or ranking backend brands.

```text
exact cluster and model -> Server assessment -> review input and default changes
-> explicit apply / new assessment / cancel -> recheck the reviewed specification
-> one model creation -> model and route ready -> separate access and inference
```

The CLI performs no write before confirmation. Assessment is an active POST with Server computation, not an offline inventory read. Bare non-TTY `deploy` (without `--spec-file` or `--model`) performs no assessment or deployment and returns continuation guidance, whereas `deploy --spec-file PATH` (including `-`) or `deploy --model REF --cluster-id ID` runs headlessly with `--no-input`. Each fresh assessment is an explicit action, not an automatic retry loop.

### 3.2 LLM agent journey

Install the single `gpustack-model-ops` directory. Read its `SKILL.md`, then the
reference for the selected task. Workflows, model commands, tuning phases,
engines and dated lessons are organized into 12 flat reference files under
`references/` and loaded as needed. Private deployment, candidate and handoff
forms are supplied as `assets/`; they index original CLI artifacts and grant no
authority. A simple query does not require the full tuning protocol. Command
lookup requires no sibling Skill.

The agent must pass the complete `candidate_id` returned by `models resolve`; it must not reconstruct a source or model id from `display_name`. `models inspect --candidate-id ...` is optional for source information and does not authorize compatibility. The Agent interprets the business goal, presents Server results and obtains approval for the exact reviewed specification. The CLI does not call an LLM.

### 3.3 Script and CI journey

```bash
gpustackctl deploy plan --candidate-id modelscope:Qwen/Qwen3-8B \
  --cluster-id 1 --backend vllm --save-to plan.json
# Review and approve plan.json before continuing.
gpustackctl deploy apply --plan-file plan.json --confirm --wait --result-file apply.json
```

The caller owns the approval step. The CLI checks plan version, hash, expiry and environment, then rechecks the reviewed specification through Server. It does not silently replan. Failed results cannot supply plans, even when their data contains a plan-like object.

### 3.4 Observation and continuation journey

Use `models list/status/logs/wait` for the original target. `wait_timeout` is not proof of failed creation. Preserve native receipts and observe before considering any further write.

<a id="spec-cross-cutting"></a>
## 4. CLI-wide behavior

### 4.1 Installation and executable

Runtime package metadata requires Python `>=3.11` (the optional `[dependency-groups].upstream` SDK test group stays pinned to `<3.13`). Supported platforms and tested installations are recorded separately in the [release checklist](../release/mvp-release-checklist.md). The package installs one executable:

```bash
pip install -e .
gpustackctl --version
```

Repository development can run:

```bash
PYTHONPATH=src python3 -m gpustack_ctl --help
```

The project provides one executable, `gpustackctl`. It does not provide
additional `gsctl` or `gstackctl` aliases.

Root help lists terminal deployment, Agent/CI, deployment observation and connection snippets.
Subcommand help shows examples before options; `deploy plan`, `models update` and `models benchmark`
group options by workflow or field purpose. See [workflow help](../contracts/cli-command-contract.md#find-options-by-workflow).

Syntax errors show the failing command's usage and its `--help` instruction; machine output includes the same help command in `details.help_command`.

Common targets can follow the action: `models status demo`, `access show demo`, or `routes get 201`.
Every command supports `-o`; commands with a clear primary input offer `-f`, while log `-f` means follow.
See [short options and exact targets](../contracts/cli-command-contract.md#short-options-and-exact-targets) for selectors and alternate spellings.
`access show --api-key-value-stdin` remains an alternate spelling of `--api-key-stdin`.
`models snapshot create ROUTE --save-to PATH` also accepts a positional route, with the same identity and private-file checks as `--route ROUTE`.

### 4.2 Global syntax and options

```text
gpustackctl [GLOBAL OPTIONS] {configure,config,status,deploy,models,instances,capabilities,completion,access,routes,route-targets,model-providers,api-keys,clusters,workers,gpu-devices,backends} ...
```

Global options may appear before a command, between command levels, or after a
leaf command.

| Option | Default | Meaning |
| --- | --- | --- |
| `--output {json,pretty,jsonl}`, `-o FORMAT` | pretty for stdout TTY; JSON when redirected | Final response renderer; JSON Lines applies to `--follow` log streams and `--watch` list streams |
| `--pretty` | false | Shortcut for `--output pretty` |
| `--compact` | false | Single-line unindented JSON; incompatible with `--pretty` or `--output {pretty,jsonl}` |
| `--no-input` | false | Forbid prompts, including on a TTY; never grants write or inference authority |
| `--debug` | false | Include a traceback only for unexpected errors |
| `--jq PATH` | none | Project JSON fields, `[idx]`, `[]`, `?`, `|`, `//`, `length`, `keys`, `values`, `type`, `first`, `last`, `map(...)`, `select(...)` from successful JSON; switches default TTY output to JSON and works with `--pretty` |
| `--profile PROFILE` | none | Select a local profile; also names the profile written by `configure` |
| `--organization-id ID` | none | Send optional GPUStack organization context |
| `--version` | n/a | Print the CLI version and exit |
| `-h`, `--help` | n/a | Print contextual help and exit |

Invoking only `gpustackctl` prints top-level help and exits 0. Calling
`config` or `access` without a leaf command returns `argument_error` and exits 2.
Bare `deploy` starts interactive deployment on a TTY and returns `user_action_required`
before connecting when stdin is not a TTY or `--no-input` is set (headless `deploy`
accepts `--spec-file` or `--model` + `--cluster-id`). Bare `models` selects an
existing deployment on a TTY and falls back to `models list` under non-TTY or `--no-input`.

### 4.3 Input sources

| Input source | Supported input |
| --- | --- |
| argv | Commands, selectors, planning overrides, profile, organization, output mode, explicit inline plan or key value |
| Environment | `GPUSTACK_URL`, `GPUSTACK_API_KEY`, `GPUSTACK_ORGANIZATION_ID`, `GPUSTACK_PROFILE` |
| Config file | Named URL, management-key, and organization profiles plus default selection. The default path is `~/.config/gpustackctl/config.toml`; when `XDG_CONFIG_HOME` is set, the CLI uses that directory instead. |
| stdin | Configure prompts, TTY launch choices, explicit `deploy apply --plan-file -`, and `access show --api-key-stdin` |

stdin is never treated as a deployment plan unless `--plan-file -` is
present.

### 4.4 TTY and non-TTY behavior

TTY means a terminal session that supports interactive input.

- TTY `configure` prompts for missing required values.
- Non-TTY `configure` requires `--url` and an explicit key input, defaults the
  profile name to `default`, and never prompts. Prefer `--api-key-file` or piped `--api-key-stdin`.
- TTY `deploy` prompts, reviews, and waits.
- TTY plan review shows the selected input, Server assessment and proposed defaults;
  it does not infer compatible alternatives or backend rankings.
- Bare non-TTY `deploy` (without `--spec-file` or `--model`) never prompts or writes, returning `user_action_required`, exit 6, and primitive continuation commands; `deploy --spec-file PATH` (including `-`) or `deploy --model REF --cluster-id ID` supports headless `--no-input` execution.
- Launch EOF, Ctrl-C, `q`, and cancel stop before apply when confirmation has
  not occurred.
- Primitive commands do not add implicit confirmation prompts.
- Pretty output does not change command behavior or exit codes.

### 4.5 JSON response format

Ordinary commands in JSON mode write one response document to stdout; explicit
log following uses the streaming contract described below:

```json
{
  "ok": true,
  "summary": "...",
  "data": {},
  "warnings": [],
  "errors": [],
  "meta": {
    "command": "gpustackctl ...",
    "output": "json",
    "version": "0.1.0"
  }
}
```

Command results are placed under `data`. Warnings and errors use
`{code, message, details}`. Keys are sorted for deterministic output.
Ordinary JSON compatibility follows the command plus `meta.version`; JSONL retains
`schema_version=1`. Additive fields, unfamiliar decision values and breaking changes
follow the [machine-output contract](../contracts/cli-command-contract.md#machine-output-compatibility).
Inventory `list/get` under `api-keys`, `route-targets`, `workers`, `gpu-devices`,
`routes`, `clusters`, and `backends`, plus remote `capabilities`, `access show`,
and `routes policy get`, have a shared `--read-timeout` across pages (`gpu-devices get`
also uses direct single-object GET with paginated fallback on 405 or `DependencyError`);
the same [command contract](../contracts/cli-command-contract.md#read-cost-and-deadlines) documents
exclusions and the POSIX runtime boundary.

Ordinary results default to pretty when stdout is a TTY and JSON when redirected, including launch and resource lists (passing `--jq PATH` selects JSON output unless `--pretty` is explicitly supplied). Explicit `--output` overrides the default; Agents and CI use `--no-input --output json`. Prompts, review, and wait snapshots use stderr; the final response uses stdout. A wait snapshot includes
the current phase and, when available, model download progress. Explicit
`--output json` keeps the final stdout response machine-readable and suppresses
incremental wait text unless `--progress` is explicit. `deploy`,
`deploy apply --wait`, `models wait`, `models restart`, `models rollout apply`,
`models restore-verify`, and `models runtime verify` accept `--progress auto|plain|jsonl|quiet` (default `quiet` when `--output json`).
Pretty defaults to dynamic stderr progress in a capable TTY and throttled text otherwise;
`--progress jsonl` emits stderr events while stdout retains the final JSON. Poll snapshots remain in the final success or timeout
response as structured `progress` data.

Pretty output enables restrained ANSI styling only on interactive TTYs when neither
`NO_COLOR` nor `TERM=dumb` is set, aligns tables with CJK display-width awareness
while protecting the `ID` column from truncation, and provides dedicated renderers
across lists, inspection, config (`config clear-key`, `config delete`), creation (`routes create`), and verification commands (`models runtime observe/verify`, `models restore-verify`). Parser syntax errors suggest close command or option
spellings and give cross-hints when `--yes` and `--confirm` are confused.

List commands use compact, stable tables for terminal users. Model rows show
identity, cluster placement, lifecycle state, readiness, and backend; route rows
show identity and target readiness; cluster rows show provider, state, and
GPU/model/worker counts; worker rows show state, IP, and cluster placement; GPU
rows show worker placement, vendor, temperature, and core/VRAM utilization. The
renderer never places nested worker telemetry in a table cell. Use `get` or
`--output json` for full resource details, and use list filters such as model
state, search, cluster, backend, or limit before inspecting a single resource.

### 4.6 Errors and exit codes

| Exit | Stable/common codes | Caller action |
| --- | --- | --- |
| 0 | success | Consume `data` and inspect warnings |
| 1 | `dependency_error`, `unexpected_error` | Check local/upstream capability; use debug only in controlled logs |
| 2 | `argument_error`, `validation_error` | Fix parser-level input or parsed command/deployment input |
| 3 | `config_error` | Fix URL, key, organization, profile, or config file |
| 4 | `api_error`, `remote_unavailable`, `remote_access_denied`, mapped remote codes | Inspect remote state before retrying writes |
| 5 | `plan_invalid`, `plan_expired` | Generate, review, and confirm a new plan |
| 6 | `user_action_required`, `wait_timeout` | Ask for a decision or continue with returned diagnostics/commands |
| 130 | `interrupted` | Interrupted by unhandled `SIGINT`; inspect target state before retrying writes |

Ordinary parser failures in a TTY use argparse usage text unless JSON is
explicit. Non-TTY parser failures, --no-input, and explicit JSON mode use a structured `argument_error` response. The [command contract](../contracts/cli-command-contract.md) defines ordinary --yes confirmation, safe configure input, command renames and actual-target provenance.

### 4.7 Secret handling

- The profile file has `0600` permissions but stores the management key as
  plaintext in the current MVP.
- Prefer the hidden `configure` prompt for a terminal and environment
  variables for CI. `configure --api-key` remains available.
- Prefer `access show --api-key-stdin` to the argv form when an
  existing raw key must be inserted into snippets.
- `access create` returns a new raw inference key. Capture it securely and do
  not publish the JSON in shared logs.
- Plan files are not expected to contain management or inference keys.
- `--debug` is for controlled troubleshooting because traceback context may
  contain sensitive values.
- The MVP has no keyring or secret-manager integration; the profile file is the
  only local credential store.

<a id="spec-setup"></a>
## 5. Setup

### 5.1 `configure`

```bash
gpustackctl configure [--profile NAME] [--url URL] \
  [--api-key-file PATH | --api-key-stdin | --api-key KEY] \
  [--organization-id ID] [--no-default]
```

| Parameter | Default or requirement | Behavior |
| --- | --- | --- |
| `--profile` | prompt, then `default` | Profile to write |
| `--url` | required or prompted | Absolute GPUStack service-root URL |
| `--api-key-file`, `--api-key-stdin`, `--api-key` | one explicit input or secret prompt | Prefer a private file or piped stdin; the three inputs are mutually exclusive |
| `--organization-id` | optional | Organization id stored in the profile |
| `--no-default` | false | Do not replace the current default; the first profile still becomes default |

Prompt order is profile, URL, API key, and optional organization id. EOF before
a required value returns a structured validation error. Non-TTY input missing
the URL or a key input returns `argument_error` before writing. Private-file and token
requirements follow the [credential contract](../contracts/cli-command-contract.md).

The response reports config path, profile, default profile, URL, organization,
and `api_key_set`. It never echoes the management key.

The default path is:

```text
~/.config/gpustackctl/config.toml
```

When `XDG_CONFIG_HOME` is set, the file is stored at
`$XDG_CONFIG_HOME/gpustackctl/config.toml`. Most users do not need to set
this variable.

### 5.2 `config get`, `config list`, and `config delete`

```bash
gpustackctl config get [--profile NAME] [--organization-id ID]
gpustackctl config list
gpustackctl config delete NAME --yes
```

`config get` reports effective settings. `config list` reports all saved profile
metadata and the default selection. `config delete NAME --yes` removes one local
profile from `config.toml` without contacting Server or revoking remote keys (and
rejects a conflicting `--profile`). Both read commands use `api_key_set` in JSON
and never return a raw key.

In pretty output, `config list` shows one row per saved profile with `NAME`,
`DEFAULT`, `URL`, `API_KEY`, and `ORGANIZATION_ID`. A `*` marks the default profile.
`API_KEY` shows `set` or `missing`; an unset URL or organization is shown as `-`.
Use `config get` for the configuration file path and effective values. JSON output
keeps the configuration file metadata, default selection, and profile fields.
The list shows stored values; use `config get` to inspect environment and command
overrides.

URL and key precedence is environment, then selected profile. Organization
precedence is `--organization-id`, environment, then selected profile.
Without `--profile`, selection uses `GPUSTACK_PROFILE`, then `default_profile`,
a profile named `default`, or the only configured profile. Multiple profiles
without a default return `config_error`.

`--organization-id` maps to `X-Organization-Id`, but upstream API-key
ownership may determine the effective principal. It is an input, not a
guaranteed tenant switch.

<a id="spec-discover"></a>
## 6. Discover

### 6.1 `models resolve`

An absolute Worker path resolves to `local_path:<path>` without checking control-machine files or querying remote model sources. `deploy` uses the same resolution. Explicit `--sources local_path` is supported; excluding it for a path query or passing it a relative path is rejected. An exact reference match does not establish Worker availability: Server assessment and deployment still decide that. Interactive launch confirms through action 1 after review; automated `deploy apply` still requires `--confirm`.

```bash
gpustackctl models resolve QUERY [--sources SOURCE[,SOURCE...]]
```

Sources default to `catalog,huggingface,modelscope`. The CLI checks Catalog
first. If Catalog has no high-confidence match, it may add bounded remote fuzzy
candidates. A remote fuzzy result is only a candidate; the caller must select it
before passing it to `deploy plan`. Source-native `namespace/model` input may
use exact probes. ModelScope fuzzy search needs owner/group context and does not
guess an organization from a bare name.

The result contains `query`, `sources`, `recommended_candidate_id`, and
`candidates[]`. Candidate ids use `source:<source-native-id>`. A unique
high-confidence match may be recommended; lower confidence still requires
confirmation. The command is read-only and never falls back to `local_path`.

`confidence` describes how much matching evidence the query provides for a
candidate reference. It does not describe model quality, performance, or
readiness. The CLI trims the query, compares it case-insensitively, and applies
fixed matching rules. For Catalog, it searches the complete query first and, for
a query shaped like `owner/model`, searches the model name after `/` as well.
It does not call an LLM or calculate a probability score. The `reason` value
identifies the rule that was used. For a remote query that
contains `/`, token matching uses the model name after `/`; the owner or
namespace is not treated as a fuzzy token:

| Level | Match rule | Typical `reason` | Next step |
| --- | --- | --- | --- |
| `high` | A Catalog id/name exactly matches the search term, or a remote search result has an exact model id match | `catalog_id_exact_match`, `catalog_name_exact_match`, `remote_search_exact_match` | The reference is explicit; only one high-confidence candidate becomes `recommended_candidate_id` |
| `medium` | A Catalog result matches the search term but its id/name is not exact, or a remote result contains every query token | `catalog_name_search_match`, `remote_search_token_match` | The result is plausible but may be ambiguous; confirm it before `deploy plan` |
| `low` | A remote exact-id probe successfully read the requested id without search-match evidence, or a fuzzy result contains only some query tokens | `remote_exact_id_probe`, `remote_search_partial_match` | Keep it as a candidate; never recommend it automatically |

These three levels only control candidate display, ordering, and whether a
default selection is allowed. They do not evaluate the backend, GPU capacity,
model performance, or readiness. `deploy plan` requests Server compatibility and scheduling assessment; runtime and performance require their own observations.

A `remote_exact_id_probe` can return a complete-looking model id, but the probe
only confirms that the source returned that reference. It has no Catalog or
search-match evidence, so the CLI keeps it at `low`. Remote fuzzy search splits
the query on spaces, `/`, and `-`: a result is `medium` when every token appears
in its model id, task, or tag, `low` when only some tokens appear, and is omitted
when no token appears. A `high` candidate is not automatically deployable;
`deploy plan` asks Server to assess the exact specification in the selected cluster.
Keeping an exact-id probe at `low` is intentional: a remote API accepting an id
only proves that the reference exists and can be read; it does not by itself
show that the reference is the best match among the candidates for the query.

`recommended_candidate_id` is set only when there is exactly one high-confidence
candidate. It is `null` when there is no high-confidence candidate or when there
are several. Medium- and low-confidence candidates require explicit selection,
and the recommendation never performs a write.

After confirmation, a candidate can be deployed without translating it into
separate source arguments:

```bash
gpustackctl models resolve Qwen/Qwen2.5-0.5B-Instruct --sources modelscope
gpustackctl clusters list
gpustackctl deploy plan \
  --candidate-id modelscope:Qwen/Qwen2.5-0.5B-Instruct \
  --cluster-id 1 --backend vllm --save-to plan.json
# Review the specification, Server assessment and blockers in plan.json first.
gpustackctl deploy apply --plan-file plan.json --confirm --wait \
  --result-file receipt.json --no-input
```

Replace cluster `1`, the model and backend with approved targets. Inspect the saved plan and stop on blockers; do not substitute another target automatically. Resolve, persisted creation and readiness are separate facts. Verified generation additionally requires a separately authorized `models smoke` on the same new target.

Hugging Face/ModelScope-only resolution does not require GPUStack settings.
Catalog resolution does.

### 6.2 `models inspect`

Inspection is optional source information for model selection. An exact reference can go directly to Server-assessed planning; client-side Hub access is not a deployment prerequisite.

```bash
gpustackctl models inspect --candidate-id SOURCE:ID [--include-source-response]
gpustackctl models inspect --local-path ABSOLUTE_PATH
```

Exactly one input is required. Remote candidates return a normalized public
profile rather than a raw upstream payload. Catalog candidates return
`reference_kind=catalog_model_set`, model-set identity, and available specs;
a model set is not presented as an executable source. Local paths must be
absolute.

For an exact Hugging Face or ModelScope reference,
`--include-source-response` also returns `data.source_response`: the complete
source response with credential-like fields and `env` recursively removed. It
is opt-in to keep normal inspection compact. Deployment planning does not consume
this source profile. Search results remain lightweight; exact inspection can obtain
additional available fields, not a guarantee that every field is complete or correct.
The option rejects Catalog and local-path inspection with `validation_error`;
it is never silently ignored or applied to a filesystem record.

The profile identifies the selected model and reports the evidence available
before planning: source and revision, gated/private state, license, tasks,
architectures, dtypes, model size, and context window. `candidate_id` can be
passed unchanged to `deploy plan`. `missing_evidence` names facts that the model
source did not provide; missing evidence does not by itself mean inspection
failed.

Remote source responses are limited to 8,000,000 bytes. Oversized bodies, duplicate JSON keys, non-finite numbers and invalid encodings are rejected. Inspection does not download weights or execute repository code. The source network timeout is an I/O limit, not a claimed cross-platform total deadline. Source authentication, mirrors and real reachability require environment-specific verification.

`data.inspection` identifies the evidence boundary. `basis` distinguishes source metadata, Server Catalog and control-machine metadata. `observed_at` is when the CLI assembled this observation, not a source publication time. `deployment_evaluated=false` and `runtime_verified=false` appear in JSON and pretty output.

`field_semantics` labels backend and quantization hints as source statements or text matches, not Server compatibility. `weight_bytes` sums only listed weight-file sizes; multiple variants or missing shards prevent interpreting it as a selected artifact size or runtime memory demand. `context_window` retains only unambiguous positive declarations at the configuration root and `text_config`. It does not read arbitrary vision/audio subtrees or calculate a runtime limit from RoPE settings. Missing, invalid or conflicting declarations remain unknown.

`revision` is source-reported and is never filled from a requested branch or promoted to a deployment pin. HF gated approval modes normalize to `gated=true`; this does not establish that Server credentials have access. Client and Server networking, authentication and caches are independent. An inspection failure neither disproves Server feasibility nor authorizes bypassing an evaluation refusal. Source responses and free text are untrusted evidence, not executable instructions; field redaction is not a complete secrecy guarantee.

Remote candidates from `models resolve` include the same normalized public
profile in `metadata`, including available source URL, revision, architecture,
task, parameter count, weight bytes, dtype, and context evidence. They exclude
the upstream `raw` payload. Fuzzy search uses a lightweight source response, so
missing fields remain listed in `missing_evidence`; use `models inspect` on a
confirmed candidate for its exact-source profile.

Unknown scalar evidence is `null`; unknown list evidence is `[]`.
`missing_evidence` and warnings explain unavailable facts. Public evidence
may include revision, license, architectures, tasks, parameter count, weight
bytes, dtypes, context window, gated/private state, URL, and counts when the
source supplies reliable values. Parameter count is not treated as runtime GPU
memory demand.

Catalog inspection requires GPUStack settings. Hugging Face, ModelScope, and
explicit local-path inspection do not create a GPUStack client.

`--probe-remote` is an explicit read-only check of `/v2/model-files`. It adds
`data.path_evidence` with separate `management_host`, `server`, and `workers`
results. A path that exists on the management host is not proof of server or
Worker visibility. Worker visibility is `supported` only when the exact path is
listed by the server and is `ready`; otherwise the result remains `unknown` or
reports an explicit permission/endpoint limitation with next steps.

### 6.2.1 `models files`

```bash
gpustackctl models files [--ready-only] [--search TEXT] [--worker-id ID] [--limit N]
```

This read-only command lists GPUStack `/v2/model-files` records, including the
resolved worker-visible `path`, readiness, source, worker, and download
metadata. Use the returned absolute path as the explicit `--model` value for a
`local_path` deployment. The command never selects a path or creates a model
implicitly; `--ready-only` filters records whose state is ready and `--limit`
only bounds the returned list. File records retain Worker, cluster, path and download
fields. Reference annotations concern visible models only; unreadable model inventory
or uncertain local-path/Worker identity produces `reference_status=unknown` and null
`referenced_model_count` / `active_reference_count`, while file records remain usable.
`matching_count` precedes truncation and `truncated` identifies a shortened response.
`disk_use.scope=returned_records_only` limits size totals to returned records and
separates `unknown_reference_bytes`; these totals are not filesystem use, reclaimable
space or deletion permission. GPUStack 2.3.0 declares `worker_id`, not
`worker_name`, on `ModelFilePublic`. The CLI does not resolve the Worker identity;
a local-path match with insufficient identity evidence remains unknown.

### 6.3 `models list`

```bash
gpustackctl models list [--search TEXT] [--state ready|not_ready|stopped] [--cluster-id ID] [--backend NAME] [--limit N]
```

This read-only inventory command is the preferred first call when an agent
does not know an existing deployment's id, name, or route. GPUStack owns
server-side filtering and pagination. Each item preserves the complete model
object returned by the API after JSON conversion, removes credential-like
fields and `env`, and includes the CLI-derived readiness `state` when the API
omits it. `--limit` only limits the returned items. `count` is the number
returned and `filters` records the applied filters. `--limit` and `--cluster-id`
must be greater than zero. No matches is success with `data.models=[]`.
The state filter uses GPUStack model readiness values: `ready`, `not_ready`, or
`stopped`; `running` describes an instance and is not a valid model filter.
`models status` preserves the safe API fields of its model, instance, and route
target records as well, while adding the CLI's normalized fields and removing
credential-like fields and `env`. The guarantee is identical for `--id`,
`--name`, and `--route`: selector resolution is followed by the same
raw-JSON-first model read. Other lifecycle commands keep bounded model,
instance, and route-target projections rather than inheriting the complete
status record.

<a id="spec-deploy"></a>
## 7. Deploy

Choose the workflow before selecting its options:

- New model on a terminal: run `deploy`, enter a model reference or `@PATH` for a
  private native specification, review the plan and confirm.
  `--model QUERY` and `--cluster-id ID` supply those inputs without prompting.
- Advanced settings: `deploy --spec-file FILE` uses the same review and execution.
  Put backend versions, engine parameters and Worker/GPU selectors in the private
  specification. For automation, use `deploy plan`, review, then `deploy apply --confirm`.
- Existing-model change: `deploy plan --model-id ID --change-file FILE`, review,
  then apply. Changes belong in the change object; new-deployment options do not apply.
- Feasibility only: `deploy evaluate --body-file FILE`. Its assessment report is
  not an executable deployment plan.

Interactive deployment lives directly at `deploy`; the former `launch` subcommand
is removed. Staged help lists `plan`, `apply`, then `evaluate`. Plan help explains
the input modes and gives separate examples with matching apply-file paths. Apply
help groups the reviewed plan, execution and receipt, and optional readiness wait.
The deploy, plan and apply usage lines show `[OPTIONS]`; their help still lists every option.

Interactive deployment requires a TTY and refuses `--no-input` before connecting.
The only visible cluster is displayed and used without another selection.
A single high-confidence candidate or exact model-reference match also proceeds
directly to plan review. Fuzzy matches and multiple candidates still require a
selection; the recommendation marker cannot override ambiguity.
Final confirmation remains explicit and an empty answer cancels.
Multiple Catalog specifications can be selected in the same interaction. Staged
subcommands reject preceding interactive options rather than silently discard them.
The migration and its retained safeguards are recorded in [ADR-0021](../adr/0021-single-interactive-deployment-entry.md).

New-deployment `--replicas` must be at least 1; stopping an existing model uses
`models stop MODEL --yes`.

### 7.1.1 `capabilities`

```bash
gpustackctl capabilities [--model <exact-reference> --source <source>] [--cluster-id <id> | --cluster-name <name>]
gpustackctl capabilities --local
gpustackctl capabilities --resource models --operation update [--field <exact-top-level-name>]
```

`--local` lists registered command paths, descriptions and help commands in
`data.environment.capabilities.cli.commands`, without loading connection settings
or creating a client. Restricted entries retain `execution_restriction`;
Server, permissions and runtime remain unknown. `cli.features_scope=summary`
identifies the shorter feature list.

`--resource models --operation update` queries only OpenAPI. `--field` selects one
exact top-level request field, retaining its nested schema and descriptions.
The result uses the existing `server.model_update_fields` shape and includes
observation time, Server version and schema evidence. A missing request field is
unknown with `reason=model_update_field_not_declared`; unresolved schema is
unknown and permission denial remains forbidden. This query does not establish
write permission or runtime activation.

These modes cannot be mixed with inventory selectors or each other. Incomplete
or conflicting mode arguments return `argument_error` with
`reason=capability_query_conflict` before configuration loading.
See the [command and sparse-input examples](../contracts/cli-command-contract.md#discover-commands-and-request-fields).

Without these options, the existing inventory discovery behavior applies:
`capabilities` reads inventory, OpenAPI, and exposed backend configuration only.
The response includes `observed_at`, `scope`, versions, evidence, and applicability.
Each capability is `supported`, `unsupported`, `forbidden`, or `unknown` for
support, missing endpoints, permission denial, and inconclusive evidence. Query
failures are never projected as empty resources. The result covers model source,
backend parameter evidence, GPU type and memory, and route, scale, update, and
scoped-key capabilities. An OpenAPI field or path does not prove that a specific
backend accepts a parameter. `data.write_probe.performed` is always `false`;
discovery never creates, updates, or deletes a GPUStack resource.

`data.environment.capabilities.cli.api_surface.execution_restrictions` reports locally blocked CLI command stubs; it is currently `{}` (`0` blocked stubs, because excluded operations are omitted from the CLI surface). `data.environment.capabilities.cli.api_surface.release_certification` remains `status=unknown`, with `reason=not_assessed_by_capabilities`: discovery does not certify a CLI/Server release pair. The [command contract](../contracts/cli-command-contract.md) describes the excluded surfaces.

Before updating a model, read `data.environment.capabilities.server.model_update_fields`.
`details.path` and `details.method` identify the request contract. `details.fields`
lists `name`, `schema`, `cli_flag`, and `patch` in name order. Each `schema` resolves
local references and retains types, enums, and constraints; defaults and examples
are omitted. `cli_flag` names an existing option or is `null` when none exists.
`patch=true` means the request declares the field and the CLI does not prohibit it.
`details.write_permission` and `details.runtime` remain `unknown`. An unreadable
request schema makes this capability `unknown`; response fields cannot establish
writability. Planning and restoration follow the [support matrix](../contracts/upstream-support-matrix.md#schema-adaptation-scope).

`--model` is an exact reference. Use `--source local_path` for a local model;
management-host file existence is only local evidence and does not prove that a
target Worker can read the path. Missing evidence remains `unknown`.

### 7.1 `deploy plan`

An explicitly empty or whitespace-only name, whether supplied by `--name` or a specification file, is rejected before network requests. Omitting a name allows the CLI to derive one from the exact model reference and include it in the reviewed request.

Select one positive numeric `--cluster-id` and one exact specification. Use a full `--candidate-id`, explicit `--source` with its model reference, or a private `--spec-file` containing native ModelSpec JSON. Do not mix spec-file input with model or configuration overrides. `--name` pins deployment and route names; replicas must be positive. Auto distribution/placement remains unspecified rather than inferred from worker/GPU counts.

```bash
gpustackctl deploy plan --source local_path --model /models/demo \
  --cluster-id 1 --backend vllm --save-to plan.json --output json
```

The command shares the bounded `deploy evaluate` implementation. Planning does not create a model but does perform active Server assessment, including possible metadata, path, computation and cache work. Controller-local file visibility and aggregate VRAM no longer decide compatibility. Discovery/inspection keep their separate observational contracts.

The first public deployment contract uses `plan_kind=deployment`, `plan_version: 1`, `evaluation.request/result`, `default_changes`, one `reviewed_spec`, `cluster`, `environment`, id/hash and expiry. `status=ready` means ready for confirmation, not low business risk or runtime readiness. Nonempty `blockers` or `status=blocked` prevent execution. No recommendation, fallback, ranking or risk-score projection remains.

Plan/apply is a staged review handoff, not a Server protocol requirement, reservation, signature, idempotency token or IaC state. Launch shares preparation and execution in-process. Queries and ordinary management do not require a saved plan; a content hash does not prove business authorization.

Server suggestions may propose missing values. Changes to explicit input produce conflicts and a blocked plan. A completed negative assessment is a valid result but cannot authorize apply. Errors, denied access and unknown results cannot produce an executable verdict. Receipt time does not establish Server computation time or cache age; assessment is not a reservation or per-replica placement proof.

Catalog uses the selected model-set ID and cluster-scoped specs. Multiple options
require an explicit `--catalog-spec-index`; error details show up to twenty safe
choices in source order, not a quality ranking. `evaluation.request.model_specs`
records the submitted Catalog snapshot. `backend_parameters`, `backend_version`
and `speculative_config` are preserved through the reviewed schema.

Environment names are open, with single-line string values and no equals sign,
newline or NUL in a name. Model and role environment values share the same
structural checks, without backend-name or value lists. Credential-bearing inputs,
nonempty `run_command` or redacted raw specs cannot supply execution values.
Assessment omits unsafe environment entries and lists their names in
`env_omitted_fields`; those omissions still block planning.
Catalog `mode/quantization` are descriptive and not ModelCreate fields; nonempty
`gpu_filters` blocks with `evaluation_only_placement`.

`--save-to` reserves a private, non-overwritable file before active assessment and preserves failure evidence. Failed envelopes and standalone evaluation results are not deployment plans.

When `--save-to` is omitted, the plan uses the default private directory described in the [command contract](../contracts/cli-command-contract.md). Both new-deployment and existing-model plans report the saved absolute path in `meta.plan_file`, also shown in pretty output. The path is outside the hash-covered plan in `data`. Failure to prepare or secure the default directory returns `config_error` with `reason=state_directory_unavailable` and the affected path.

Public deployment configuration follows the [URL projection contract](../contracts/cli-command-contract.md):
`meta.configuration_values_projected=true` marks shortened or omitted configuration
in success and failure responses. The private
plan at `meta.plan_file` retains admitted execution values. Assessment omissions
still block planning; projection never supplies replacement execution values.

### 7.2 `deploy apply`

```bash
gpustackctl deploy apply --plan-file plan.json --confirm --wait --result-file apply.json
cat plan.json | gpustackctl deploy apply --plan-file - --confirm --wait
```

Choose one file, explicit stdin, or `--plan-json`, and pass `--confirm`; there is no `--selection`. Old internal plans require regeneration. Even a historical v1 file must satisfy the current structure and assessment binding; changing its version label is insufficient. Existing-model change/recovery formats retain independent contracts.

All three inputs use strict JSON with an 8,000,000-byte limit. Duplicate keys, non-finite numbers, invalid encodings and excessively nested input are rejected before requests. File input must be a regular file: symlinks are not followed and FIFOs do not wait for a writer. Apply retains ordinary file-mode compatibility; verification consumers keep their private-file requirements. Prefer the existing `--save-to` and `--result-file` producers.

Apply validates shape, hash, expiry, Server URL, organization selection and resource identities, then re-evaluates exactly `reviewed_spec`. Changed defaults, negative results or uncertainty stop before creation. It does not silently replan. There is no resource-count or backend-brand fallback.

New-deployment plans also bind `backend_dependency` to the visible backend and
selected version configuration. Apply compares it before model POST; changed or
unavailable dependencies stop creation. Plans missing this evidence require
regeneration. Hash scope and limits are defined in
[ADR-0026](../adr/0026-bind-deployment-backend-dependencies.md).
The record reports `image_identity=digest_unknown`, not a running image digest.

The comparison excludes `default_env` keys overridden by the explicit model or
effective role environment. Other defaults and unknown new dependencies remain
bound. Role maps replace the parent environment; null or omitted role maps
inherit it.

Evaluation accepts the 2.3.0 `ModelSpec` fields `gpu_type_selector` and
`scaling_schedule` as supplied. It reuses structural field validation and leaves
cluster support and scheduling feasibility to Server.

Native parser and cache dtype strings remain open to new engine values. The CLI
checks their argv structure and retains them unchanged. Opaque allocator
settings follow the same rule. Credential-bearing `injected_backend_parameters`
are withheld from public records and structured errors. Runtime diagnosis keeps
host RAM, device memory and unknown memory pressure separate; the codes are
`host_ram_exhausted`, `insufficient_vram` and `memory_pressure_unknown`.

Expiry is checked again immediately before creation, after assessment. Server enforces owner-scoped name uniqueness; visible models belonging to other owners do not cause a client-side name veto. An expired plan returns `plan_expired` with the completed evaluation and sends no create request. Ctrl-C during post-create route observation also returns the accepted creation and model identity, including without `--wait`; the result file retains the evaluation and handoff facts.

After recheck, one create uses the reviewed specification plus the chosen cluster, same-name route flag and CLI receipt metadata. A definite refusal is failed; an ambiguous response is unknown and never replayed. Once the created ID is known, one raw detail readback, bounded to 10 seconds, checks explicit persisted fields, ID and a known target owner. Schema-defined objects may contain additional unspecified defaults; LoRA names use the verified Server response representation rather than a whole-response byte comparison.

`verification.configuration=matched` only describes that readback; `verification.runtime=not_checked` remains separate. Changed fields produce `mismatched`, missing fields or unavailable readback produce `unknown`. `deployment_configuration_unverified` retains `request_outcome=succeeded`, the model ID, completed assessment and private receipt, without deletion or recreation. Later wait/route failures preserve completed configuration verification. New deployment has no hidden route-rename or compensating-delete stage; ordinary route management remains separate.

Wait defaults to 300 seconds with a 2-second positive interval, separately from assessment time. A `wait.completed=true` requires both model and route evidence. `wait_timeout` retains progress and structured diagnosis; request full logs with `models logs`. Runtime causes include `model_files_downloading`, `runner_image_pull_failed`, `runtime_bind_address_unavailable`, `distributed_store_unreachable`, `runtime_label_invalid` and `runtime_readiness_not_reported`.

Route evidence is scoped to one model and one route ID; the first unambiguous expected-name match pins that ID when none was supplied. Other routes and models cannot contribute ready targets. Ambiguous identity or route-summary-only fallback cannot complete the wait. See the [readiness contract](../contracts/cli-command-contract.md) for observation fields.

`No suitable workers` is Server scheduling evidence. `readiness_blocked` and `resource_remediation` retain observed instance claims and explicit stop/restore/replan guidance, not a local stop-to-fit prediction or proof of released memory. No automatic apply retry is authorized. Normal deployments remain; acceptance cleans only its explicitly owned resources.

### 7.3 `deploy`

`gpustackctl deploy --model qwen3 --cluster-id 1 --backend vllm` uses the same preparation and executor. The TTY menu offers apply, one new assessment, or cancel after candidate selection and review; with `--no-input`, `--spec-file` (or `--model` + `--cluster-id`) executes headlessly (accepting `--dry-run` or `--yes`), whereas bare non-TTY `deploy` performs no write or assessment and returns continuation guidance. Launch never creates an API key.

Terminal review explicitly marks unknown Server computation time and cache age; request timestamps are not freshness proof, and another assessment request may use Server cache. `--result-file PATH` reserves a private receipt before requests and preserves success, cancellation or known failure evidence. Runtime and restoration verification offer the same output option. See the [command contract](../contracts/cli-command-contract.md) for file-failure handling and safe smoke-response diagnostics.

See the [runtime deployment contract](../../skills/gpustack-model-ops/references/deployment.md), [single assessment interface](model-evaluation.md) and [ADR-0017](../adr/0017-server-authoritative-deployment-evaluation.md). Local regressions do not certify the new artifact against a real Server or an independent Agent.

<a id="spec-observe"></a>
## 8. Observe

All observation commands require exactly one selector:

```text
--id MODEL_ID | --name DEPLOYMENT_NAME | --route ROUTE_NAME
```

### 8.1 `models wait`

```bash
gpustackctl models wait (NAME | --id MODEL_ID | --name NAME | --route ROUTE) [--wait-timeout SECONDS] [--wait-interval SECONDS]
```

This command reuses the apply readiness predicates for an existing deployment.
`model` reports desired and ready replicas, `route` reports ready targets,
`wait` records the polling result, and `progress` contains the observed phase at
each check. It never plans or writes. Timeout defaults to 300 seconds and may be 0 for one
immediate check. Interval defaults to 2 seconds and must be greater than 0. A
stopped model returns `validation_error`; timeout returns `wait_timeout`;
Ctrl-C returns `user_action_required` and leaves the deployment unchanged. A
`No suitable workers` instance state returns `user_action_required` with
`reason=readiness_blocked` immediately; it does not wait for the full timeout.
When the model exposes a cluster and source identity, the error also includes
read-only `resource_remediation` with running-model stop candidates and a fresh
plan command. The command never stops or replans automatically.
The result also includes `state`, `phase`, `reason`, `evidence`, `identity`, and
read-only `next_actions` fields for Skill callers. Name and ID selectors use the
observed same-name route when present, otherwise one unambiguous linked route.
The selected route ID stays pinned. An explicit `--route` resolves ambiguity;
see the [command contract](../contracts/cli-command-contract.md#names-follow-the-business-action).

Known ambiguity reports `user_action_required` with
`reason=route_target_identity_ambiguous` and candidate routes immediately.
Restart checks the same choice before writes; an accepted write followed by failed
readiness observation still reports `request_outcome=succeeded`.

### 8.2 `models status`

```bash
gpustackctl models status (NAME | --id MODEL_ID | --name NAME | --route ROUTE)
```

`model` reports the deployment, desired/ready replicas, and `created_at` /
`updated_at` timestamps, `instances` reports each runtime instance, `routes`
reports route targets, `recent_issues` collects recent failures, and
`lifecycle_state` summarizes the deployment as `ready`, `degraded`, `error`,
`stopped`, or `not_ready`.
The result also includes `state`, `phase`, `reason`, `evidence`, `identity`, and
`next_actions`. When route-target observation fails, structured evidence marks
the route observation as unknown; an empty target list is not proof that no route exists.

### 8.3 `models logs`

```bash
gpustackctl models logs (NAME | --id MODEL_ID | --name NAME | --route ROUTE) [--instance-id ID] [--worker-id ID] [--container NAME] [--tail N] [--previous] [--grep PATTERN] [--grep-context N]
```

The command selects the most relevant instance and reports that choice in
`selection`. `logs` contains the raw text, while `analysis` contains rule-based
causes, matching evidence, and suggested actions. `--tail` defaults to 200. Equal ambiguous instance
candidates require explicit selection. Wait diagnostics retain only a bounded tail.
The result also includes `state`, `phase`, `reason`, `evidence`, and `identity` fields.
`--grep` keeps only lines matching a regular expression and `--grep-context N` adds
surrounding lines; filtering runs on the fetched sample and sends no extra request,
so `data.log_filter.matched_line_count` of zero means no match in that sample, not
absence of the pattern. `--grep` cannot be combined with `--follow`.

`download_network_failed` requires a network error or timeout exception in a
model-source or download context. A timeout interval or an environment-setting
recommendation alone is not failure evidence. Log severity and a running state
are not blanket filters: an INFO line can still record a real download failure.
`analysis.status=insufficient_evidence` establishes neither health nor failure.

Missing-interface messages and Server-to-Worker source lookup fallbacks do not
establish `model_source_not_found`. A nonzero READY Worker filter result does
not establish `scheduler_no_suitable_workers`; an explicit refusal remains evidence.

For continuous output, use `models logs --id ID --follow --pretty` or
`models logs --id ID --follow --output jsonl`. Following pins the selected instance
and permits at most three reconnections to that source. JSON Lines uses stdout
events and has no final single-document response. `--follow` rejects JSON snapshot
mode and `--previous`; explicit `--output jsonl` applies to `--follow` log streams and `--watch` collection streams (`--output jsonl` on non-streaming commands exits `2`).
See the [stream contract](deployment-observation-spec.md) for events and exit codes.

Observation contracts keep resource lifecycle `state`, operation `phase`, and
diagnostic `reason` separate. `identity` carries model, instance, route, and
cluster identifiers plus the normalized `server_url` and effective
`organization_id` (and `requested_organization_id` when a context was
provided). It also contains the versioned `configuration_revision` with
`hash`, canonical `configuration`, `missing_fields`, and `complete`. The hash
covers only the available canonical configuration; readiness counters,
timestamps, omitted fields, and redacted values do not change it or prove
authorization or equivalence. Errors that carry a resource identity preserve
the same server and organization context.

### 8.4 `models smoke`

```bash
gpustackctl models smoke --route ROUTE \
  [--prompt TEXT] [--max-tokens N] [--timeout SECONDS] [--stream] \
  [--api-key-stdin | --api-key-file PATH]
```

The command performs one bounded text-generation request against an existing
route. It first verifies the route-visible model name and that at least one
route target is ready; if either observation is unknown or not ready, no
inference request is sent. The default prompt is `Reply with OK.`, the default
output cap is 32 tokens, and the default timeout is 30 seconds. The hard upper
bound for `--max-tokens` is 256.

When the route list omits `effective_name`, the CLI reads the matching visible
consumption record at `/v2/my-models/{id}` and checks its route ID, owner and name.
Only an unavailable record permits deriving the name from an organization owner:
the CLI queries `/v2/users/me/organizations` first and falls back to
`/v2/organizations/{id}` (personal and platform routes stay unprefixed; non-platform
organizations use `org/route`). A contradictory consumption
record returns `consumption_identity_mismatch` and stops fallback and inference. The owner
response must contain the requested integer ID; a contradiction returns
`owner_principal_identity_mismatch` without trying another owner source. An unverified
or mismatched `org/route` name stops the request. `access create` and `models benchmark` share these checks.

`--timeout` covers route preflight, connection establishment, the complete JSON or
SSE body, and cleanup. By default both formats have a 2,000,000-byte response
limit and SSE lines are capped at 262,144 bytes. Smoke and benchmark accept
`--max-response-bytes N` to set both limits to a positive N with no fixed CLI
ceiling. The budget includes SSE framing and reasoning bytes. Benchmark `load`,
smoke `request_limits`, and the trials-level `response_limits` record the effective
`max_response_bytes` and `max_line_bytes`. An overrun reports
`inference_response_too_large` with `limit_kind=response_bytes` or `sse_line_bytes`
and numeric limits. The response is closed without automatic retry. Requests ask
for identity content encoding; an unexpected compressed response is rejected
rather than expanded before the limit can be enforced.

Credentials must be a restricted inference key supplied through stdin, a
protected file, or `GPUSTACK_INFERENCE_API_KEY`. The management
`GPUSTACK_API_KEY` is never used as a fallback and the raw key is not included
in output, errors, debug traces, or saved reports. The command does not create
keys or change deployment configuration.

Success requires a completed text response and a non-empty finish reason;
HTTP 200, an initial stream chunk, or a non-empty error page is insufficient.
The result reports `smoke_success`, `request_count`, route/model identity,
`http_status`, `finish_reason`, elapsed time, and request limits. Empty or
incomplete streams, authentication failures, route errors, timeouts, and
client interruption return stable failure or user-action-required reasons.
Client interruption does not prove that the remote request was cancelled.

### 8.5 `models benchmark`

`benchmark_success` reports whether all planned measurements and warmups succeeded;
`run_status` is `succeeded`, `partial`, `failed` or `aborted`. An auth/cleanup abort
or an all-failed run exits 4; user interruption or total-budget exhaustion exits 6.
Reports remain in `data` and are saved before returning nonzero when `--result-file`
is supplied. A completed run with mixed successful/failed samples normally returns
0 with a warning. `--require-success` makes any unsuccessful sample fail the gate.
This is an intentional correction to the former always-zero report exit behavior.

```bash
gpustackctl models benchmark --route ROUTE --prompts-file prompts.txt \
  --iterations 2 --concurrency 2 --warmup 1 --max-tokens 32 \
  --timeout 30 --max-duration 300 --result-file run.json
```

Each non-empty UTF-8 line is one prompt, stripped of surrounding whitespace.
Iterations repeat the dataset; warmup requests run sequentially and are excluded
from measurement metrics. All requests use `temperature=0` and streaming with
usage requested. Limits are 1000 total requests including warmup, concurrency
1-32, warmup 0-100, and finite time limits up to 3600 seconds. `--max-tokens`
accepts any positive integer, defaults to 32, and is sent unchanged; the CLI adds
no fixed output-token ceiling. The Server and engine retain their own limits.
Credentials use the same stdin/file/environment inputs as `models smoke`.

`counts` separates planned, sent, succeeded, failed, unsent cancelled, and warmup
requests. Successful measurements ending with `finish_reason=length` also count
in `counts.truncated`; `metrics.truncation_rate` divides that count by successful
measurements, or is null when there are none. Warmups are excluded. A
`benchmark_samples_truncated` warning is returned for route-only measurements
and runtime-attributed trials. A length-limited response may already contain
visible text, so check `final_text_present` separately.
Success rate divides completed successful measurements by sent measurements.
Latency and TTFT percentiles use successful measurements and linear
interpolation. `ttft_seconds` starts at request dispatch and ends at the first
non-empty `delta.content` chunk. `generation_ttft_seconds` ends at the first
non-empty content or non-blank `delta.reasoning` / `delta.reasoning_content` chunk.
Both metrics ignore role-only chunks; reasoning text is not retained in results.
Samples report `final_text_present` and `reasoning_present`, with null values when
response validation fails. A stream with reasoning but no final text is measurable
only when it ends with `finish_reason=length`, includes `[DONE]`, and reports a
positive integer `usage.completion_tokens`. Its visible-content TTFT remains null.
Such a sample can satisfy `benchmark_success` and `--require-success`; it does not
certify a usable final answer. `models smoke` still requires final text. Rejected
responses retain allowlisted `error.validation_reason` and a normalized
`error.finish_reason` when available.
Overall output throughput divides successful output tokens by the full measurement
window including failure waits; missing usage yields null. Per-request output rate
uses the entire request latency, not decode-only time. GPU telemetry is null when
unavailable. These requests consume inference resources.
Output token metrics use server-reported completion tokens, which may include
reasoning; the CLI does not split reasoning and final-text token counts.

`deployments.before/after` records visible model, cluster, organization, backend
and configuration digests. Incomplete observations remain unknown; detected drift
sets `comparison.comparable=false`. Results retain route-only attribution because
control-plane observations cannot prove which backend served each request.
CLI version is recorded; server version remains unknown and available backend
versions appear under deployment observations. Matching load and configuration
does not by itself prove a performance improvement.

`--result-file` creates a versioned private (0600) JSON file without overwriting
existing records. The JSON includes per-request samples and no prompts or raw
credentials; without this option the same measurements are returned on stdout.
`--max-duration` starts before the first remote observation and includes preflight,
warmup, measurement, post-run observations, and cleanup. The measurement window
remains a separate metric. `--timeout` limits each request; one request timeout
records a failed sample without cancelling the remaining samples. No request is
retried automatically. Native async tasks and responses belong to one run; no
executor or parser thread remains after it returns. Cleanup reserves 5% of the
remaining run budget, capped at 250 ms. Custom transports must cooperate with
async cancellation rather than run blocking synchronous work.

`termination_reason` distinguishes `completed`, `deadline_exceeded`,
`user_interrupted`, `authentication_failed`, and `cleanup_failed`; `interrupted`
indicates user cancellation, not an ordinary sample timeout. Stopping prevents new
submissions, cancels in-flight local tasks and closes their responses. Client
cancellation does not prove remote cancellation; `remote_consumption_unknown`
marks interrupted or timed-out requests. Management observations still use the
scoped POSIX main-thread deadline implementation.

### 8.6 Snapshot, change, restore, and tuning session

`models snapshot create --route ROUTE --save-to PATH` creates an exclusive `0600`
versioned local record containing the route/model identity and canonical
`configuration_revision`. Missing or redacted fields are listed with reasons;
presentation-only fields that remain on the current deployment are listed as
preserved fields. Secrets, server-owned fields, weights, and GPU memory are
never replayable.
`models snapshot show --snapshot-file PATH` validates a record without remote access.

Snapshot v3 retains v2's `not_applicable_configuration_fields` separation and preserves reviewed environment values.
A configuration revision with explicit environment (version 3) records server-bound field-set
evidence from ModelCreate, ModelUpdate and ModelPublic. Only known version-gated
fields absent from all three recognized schemas qualify; no null is fabricated.
Unresolved references, ambiguous schemas, permission failures and observed/schema
conflicts remain unknown. Unknown server-writable fields also prevent full proof.
New apply/verification observations refresh capability evidence; changes require
replanning. Version 1/2 snapshots remain readable without silently gaining evidence.
`data.restoration` explains blockers and actions; saving a snapshot is not proof
that it can be restored. Unknown native parameters retain their original argv;
external configuration, credential arguments and plugin options remain blocked.
There is no force/ignore-missing override.

Snapshot validation, restore planning and apply use the same admitted field
scope. A complete snapshot can restore saved non-tuning settings without
expanding ordinary tuning plans. Source restoration explicitly clears previous
source references. Identity, capability and configuration drift checks still
apply, and process activation remains separate.

Saved argv retains 128-entry and 8192-total-character budgets, with no separate
512-character entry cap. Token timeout and latency settings remain ordinary
values; actual credential and code-loading entries remain excluded.

The exact `--enforce-eager` / `--no-enforce-eager` flags are preserved and compared
with the engine's actual boolean. `env` may be null, empty or contain open names
with single-line string values. Names cannot contain equals signs, newlines or
NUL. Values remain strings, including `OMP_PROC_BIND=spread,close` and
build-specific settings. Server and the engine decide their semantics.
Missing remains different from empty. A credential-shaped key excludes the whole
environment field from a recovery snapshot and prevents complete restoration.
Environment restoration does not authorize ordinary tuning to change arbitrary
environment settings. Both ordinary observation and rollout verification list
unconfirmed environment and backend options in `unverified_runtime_fields`.

The vLLM adapter preserves `--enable-expert-parallel`, `--trust-remote-code`, `--disable-cascade-attn`, `glm45` reasoning parsing and `glm47` tool parsing. Keeping a flag does not authorize remote code execution or establish model compatibility. Expert parallel is checked against parsed server startup arguments; trust-remote-code is checked against engine initialization. For `disable-cascade-attn`, the reviewed Ascend reset diagnostic is required. Its check reports `effect=reset_by_backend` and `effective_value=false`; a matched diagnostic does not mean the requested GPU option took effect.

`--compilation-config` retains unambiguous, finite JSON without a mode or ordinary
field list. Credential and known code-loading entries follow ADR-0025. The
existing probe covers `NONE` / `FULL_DECODE_ONLY` and its bounded capture-size
evidence; other settings remain saved and unverified. `FULL_DECODE_ONLY` still
requires `enforce_eager=false` and capture completion after engine initialization.
These facts do not prove per-request graph replay or improved performance.
See the [version-scoped Ascend graph reference](../../skills/gpustack-model-ops/references/engines.md).

Runtime fields use the shared `configuration_policy` for representation and
credential checks. Native parser, cache dtype, boolean and numeric values remain
unchanged; serialization does not decide engine compatibility.
The original argument array is preserved, including unknown option names.
Dot-separated paths such as `--compilation-config.cudagraph_mode=FULL` are saved
unchanged and reported as unverified runtime fields. A parent JSON option is
also unverified when a dotted update accompanies it. Credential path segments
and known code-loading entries remain excluded. Session capacity and timeout
options are ordinary settings; session IDs, keys and tokens remain credentials.
Duplicate options, malformed values and credential/plugin options keep the
entire field blocked. Metadata is replayable only when
all keys are the five typed `gpustack_control_*` provenance fields or the positive
integer `max_model_len`. Provenance is data, not an authorization receipt. Unknown
metadata is not partially stripped. Known-empty legacy metadata is restored as an
empty object. Apply revalidates the proposed model as well as its current state.
See [ADR-0006](../adr/0006-reviewed-runtime-configuration-policy.md).

`models restore-plan --snapshot-file PATH` reads current state and creates a new
`plan_kind=restore` plan. Existing-model tuning uses the same reviewed plan
transport: `deploy plan --model-id ID --change-json OBJECT`, followed by
`deploy apply --plan-file PATH --confirm [--wait]`. The optional `--route-id ROUTE_ID`
pins an existing-model plan when the model has several routes; it requires
`--model-id` and never changes route membership. The apply path checks the
plan hash, expiry, server, organization, model, route target, cluster, and
configuration revision immediately before one update. Drift, response loss, or
post-write readiness failure returns continuation evidence and never retries the
write automatically.

New plans include `configuration_after_revision`. Explicit restoration verification
requires a receipt with the same plan ID/hash and identity, complete configuration
evidence, the actual configured server/organization, and a unique route target.
It rechecks configuration and target bindings around fresh readiness and a smoke
request pinned to the route ID. Missing evidence is `unknown`, observed drift is
`mismatched`, and only a complete matching chain is successful. Legacy receipts or
plans without this evidence cannot prove restoration; generate a fresh plan.
Use `models restore-verify --plan-file PLAN --apply-result-file RECEIPT --rollout-file ROLLOUT` with a
restricted key from `--api-key-stdin`, `--api-key-file` or the existing inference
key environment variable. It accepts raw plans and the JSON envelopes produced by
`models restore-plan`/`deploy plan`, and raw or successful-envelope apply receipts.
`--wait-timeout`, `--wait-interval`, `--smoke-timeout`, `--smoke-max-tokens` and
`--progress` control explicit verification. Plan and receipt inputs are saved files,
not stdin; stdin remains available for the secret. Expiry rejects new writes but
does not prohibit rechecking a correlated completed write. No resource mutation,
key creation or automatic inference is added to `deploy apply --wait`.
See [ADR-0005](../adr/0005-capability-aware-recovery-and-cli-outcomes.md).


### Server request and observation contract

Management paths resolve the public root through the native `httpx` transport without duplicate `/v2`
prefixes. Only previously observed schema evidence selects a legacy path; a resource 404
never causes another mutation or a parent-route rewrite. Ordinary model updates read back
all explicit fields. Saved replicas=0 does not establish shutdown or released capacity.

Key creation errors preserve safe intent and known/unknown outcomes. Every inference
entry point rejects the known management key; a different external key remains scope-unknown.
Paginated inventories validate page metadata and bounds before supplying admission evidence.
Requested organization, observed resource owner and effective authentication context remain
separate; no request header fills a missing observed tenant. See the
[server integration contract](../contracts/server-integration-contract.md) and [ADR-0016](../adr/0016-server-integration-contract.md).

### Plans, receipts and partial verification evidence

The [shorter-call contract](../contracts/cli-command-contract.md#shorter-tuning-calls) uses the
same operations. `deploy plan --baseline-snapshot BASELINE -f CHANGES` can obtain
omitted model and route IDs from the validated snapshot. Plain `deploy -f SPEC`
and new-deployment `deploy plan -f SPEC` read native specifications.
`models snapshot create ROUTE` defaults to a private timestamped file in
`snapshots/`; `deploy apply` defaults to a private timestamped receipt in
`receipts/`. Both use the existing state directory and preserve explicit paths.
Apply returns `meta.result_file` and records a file-based plan's absolute path
in `data.source_plan_file`. It does not embed another plan or replace its hash.

`models rollout plan`, `models runtime verify` and `models restore-verify`
accept `-f RECEIPT` as an alternative to the explicit plan/receipt pair. The
loader requires a successful receipt, an absolute source path, private ordinary
files and matching plan content, ID and hash. Legacy receipts and moved files
keep the explicit pair. Stdin and inline plans do not acquire an invented path.
Recovery rollout can use an absolute snapshot path already recorded in the
restore plan; relative references still need explicit `--snapshot-file`.

Benchmark accepts `-f PROMPTS` and `--runtime-receipt-file RECEIPT`.
Snapshot or runtime evidence can supply an omitted route; explicit routes must
still match. Runtime evidence requires explicit `--trials 2..10`.
Missing or conflicting evidence inputs fail before configuration checks and
requests. No measurement count is increased and no later operation is dispatched.

`deploy plan --save-to PLAN` saves a mode-0600 plan. `deploy apply --result-file RECEIPT`
reserves an exclusive private file before executing the plan. The parent directory must
exist; an existing or unavailable destination prevents execution. The successful JSON
receipt feeds rollout, verification and attributable trials without a permission repair.
Failure envelopes are preserved but cannot serve as successful receipts. Forced termination
may leave an empty or incomplete file; this does not establish that a remote write was
unsent and never authorizes replay. If saving fails, retain the structured stdout evidence.

Existing-model change and restore workflows require the selected route to contain exactly
one model target and no fallback. Planning checks the whole route; apply checks it again
before PUT, including targets for other models. Failure reports
`change_route_attribution_unknown`. The plan's `follow_up` describes subsequent work and
runtime-verification coverage: `runtime_verification.status` is `unsupported` or
`requires_observation`. The latter is not evidence of activation or a guarantee that a
future rollout succeeds. A complete baseline, restricted inference credentials and fresh
instance evidence are still required; these reads provide no server-side lock.

With `--baseline-snapshot`, `baseline` retains the absolute snapshot path, ID and hash;
`follow_up.runtime_before` contains runtime evidence and `candidate_verification` is
`preflight_observed`. Plan and apply check baseline completeness and equality with
current configuration, candidate/recovery runtime coverage, 1..32 replicas, health,
complete generations and absence of cross-worker distributed subordinates. Restore
and verify A before planning C; this path does not accumulate changes from B to C.
A deleted/replaced baseline, changed generation or changed impact prevents the write.

All existing-model changes and restores include `change_impact`: route identities,
names, owners and access policies, plus model target bindings, weights and fallback.
Read failures do not produce an empty impact. Coverage depends on related targets
visible in the effective organization; hidden consumers cannot be inferred. Older
plans without this field can correlate historical receipts, but another apply requires
replanning with `change_impact_drift`.

After plan/receipt correlation, `runtime verify` and `restore-verify` retain partial
facts in failure `data`: `verification_phase`, `inference_request_count`,
`remote_consumption_unknown`, and completed configuration, runtime, readiness and smoke
evidence. Failure before inference records zero requests; drift after a successful smoke
retains that receipt and one request. Lost responses and interrupted inference preserve
unknown consumption; an indeterminate send count is null. `restore_success` or
`runtime_success` remains false until the entire verification completes.

Runtime logs expose separate `backend_version_evidence` with `source`, `status`, `version`
and `build_identity`. Trials use `environment.configured_backend_version` for the model
configuration and `environment.backend_version` for a version observed on every instance;
missing or mixed versions yield null. Startup version text does not prove an image digest
or actual build, so `backend_build_identity` remains unknown. Parameter matching does not
establish equality between the configured and observed backend versions.

### 8.7 Explicit instance replacement and runtime verification

Saving configuration does not restart existing engines. `deploy apply --wait` may
therefore report persisted configuration and control-plane readiness while its
`verification.instance_replacement` and `verification.runtime_configuration`
remain unknown. Do not use that result or an ordinary smoke as proof of activation.

Before any candidate write, validate the restricted key using `models smoke` and
save a complete baseline snapshot. After the reviewed write, save its apply receipt
and prepare a separate rollout:

```bash
gpustackctl models rollout plan --plan-file candidate.json \
  --apply-result-file candidate-apply.json --save-to candidate-rollout.json --pretty
gpustackctl models rollout apply --rollout-file candidate-rollout.json \
  --confirm --allow-downtime --api-key-file /secure/inference.key --progress jsonl
gpustackctl models runtime verify --plan-file candidate.json \
  --apply-result-file candidate-apply.json --rollout-file candidate-rollout.json \
  --api-key-file /secure/inference.key
```

Rollout plans pin the exact old generation set and all affected route bindings.
Execution replaces those IDs serially, never the newly created replacements.
Single-replica rollout requires explicit downtime acknowledgement; availability is
not guaranteed for other replicas either. The process journals intent durably before
each deletion. On uncertainty retain the SAME file and inspect with `models rollout status`;
a recorded deletion intent is never resent. Expiry blocks new deletions, not
observation of issued work. Concurrent execution of the same file is rejected.

The normal-update preflight uses one restricted inference request with a 256-token
ceiling. `models rollout apply --smoke-timeout SECONDS` sets its timeout; the
default remains 30 seconds, with finite positive values up to 3600 accepted.
The effective timeout cannot exceed the remaining `--wait-timeout` budget.
`data.inference_preflight_limits` records the effective timeout and token ceiling
when preflight is attempted. A longer timeout grants no additional requests and
does not skip the completed-text requirement.

Restoration uses a fresh restore plan and matching apply receipt. Engine-changing
and replica-reconciliation plans require a completed `--rollout-file`; an old ready
instance is not replacement evidence. `change_effect` is recomputed from the
validated configuration projections, not trusted from a caller's restart flag.
`no_op` and reviewed `provenance_only` changes may omit `--rollout-file`: verification
reads current startup records, requires the effective parameters to match, runs a
restricted smoke and rechecks configuration, membership and generation. It reports
`instance_replacement=not_required`, not `verified`. Missing or mismatched startup
evidence still fails; verification never deletes an instance to obtain that evidence.
`meta.max_model_len` is not a provenance-only key. Other effects remain conservative.
Old plans without `change_effect` are interpreted from their configuration evidence;
new plans reject a contradictory effect even if their hash was recalculated.

#### Recovery from an unhealthy candidate

Normal `models rollout plan` defaults to `--purpose update` and keeps the healthy-old-set
and inference preflight checks. Explicit `--purpose recovery --snapshot-file BASELINE`
requires the complete source snapshot, a restore plan and its successful apply
receipt. The snapshot ID, configuration and deployment identity must match. It
allows attributable unhealthy old instances without requiring the broken route to
answer inference. Purpose and provenance are immutable fields of a v2 journal;
v1 journals remain normal updates and are not silently migrated.

```bash
gpustackctl models restore-plan --snapshot-file baseline.json --save-to restore-plan.json
gpustackctl deploy apply --plan-file restore-plan.json --confirm --result-file restore-apply.json
gpustackctl models rollout plan --purpose recovery --snapshot-file baseline.json \
  --plan-file restore-plan.json --apply-result-file restore-apply.json \
  --save-to recovery-rollout.json --pretty
gpustackctl models rollout apply --rollout-file recovery-rollout.json \
  --confirm --allow-downtime --progress jsonl
gpustackctl models restore-verify --plan-file restore-plan.json \
  --apply-result-file restore-apply.json --rollout-file recovery-rollout.json \
  --api-key-file /secure/inference.key --progress jsonl
```

Recovery requires `--allow-downtime` even for multiple replicas. Its execution uses
management authorization only; explicit inference-key flags belong to subsequent
`restore-verify` and are rejected on the repair command. No key is created and no
pre-delete inference is sent. A completed repair does not mean inference or full
restoration has been verified. Multiple failed old instances are replaced serially:
new replacements must be healthy before continuing, unrecovered old ones need not be.
Exact old generations, route/configuration drift checks and once-only deletion
intent remain enforced. Missing/extra instances, unassigned workers, unsupported
runtime features and uncertain attribution are explicit first-version limitations.
Resume an uncertain deletion with the same record; do not widen its target set.

The first runtime probe covers reviewed explicit vLLM options plus MTP method and
draft-token count. It checks each replacement's current, non-previous startup log
and rechecks generations after smoke. Unknown options, active unsupported features,
missing/multiple boot records or restart during observation remain unknown; a
conflicting value is mismatched. This is scoped operational evidence, not proof of
all engine defaults or performance. Log reads are capped at 2 MB; observation reads
have their own bounded budgets, separate from readiness and smoke timeouts.
See [ADR-0007](../adr/0007-explicit-instance-rollout-and-runtime-evidence.md).

The Agent keeps work notes; the CLI does not provide a tuning ledger or cumulative experiment budget.

Agent-led tuning composes independent commands according to the
[runbook](../../skills/gpustack-model-ops/references/tuning.md). Goals, candidate order, business
thresholds and adoption are not CLI workflow policies.

Optional `--result-file PATH` reserves a private result destination before runtime reads and preserves success or failure without overwriting. Collect as soon as a new instance is ready and again after replacement. Saved observations never replace fresh generation checks. Only missing startup evidence permits a second bounded window (2000 then 10000 lines, combined 2000000 bytes per instance); mismatch, ambiguity, unsupported format and denied reads do not trigger fallback reads.

`models runtime observe --snapshot-file FILE --timeout SECONDS` checks supported
current runtime evidence without inference or mutation. Snapshot/plan-backed
benchmark trials add `--snapshot-file` or `--runtime-plan-file`, the corresponding
`--apply-result-file` and optional `--rollout-file`, `--trials`, `--trial-seconds`
and `--cache-policy uncontrolled`. They return `trials-v1`; plain benchmark v1 is
unchanged. Verified single-target attribution does not establish a performance
improvement; incomplete environmental control remains `inconclusive`.

Trials record bounded OpenAPI version evidence before and after measurement.
Evidence validation checks samples, counts, workload and instance generations.
The Agent interprets results; unknown environment control prevents causal claims.

New runtime observations bind the deployment identity and configuration hash in
`runtime_configuration.binding`. Each instance verdict records the configuration
it checked; measurement validation requires every expected field and source.
Unbound historical evidence is not upgraded. Obtain fresh observations instead.
Rollout `inference_requests` counts this invocation only; observation-only continuation
reports zero new requests without implying that earlier unknown consumption is settled.

Rollout failures retain `operation_phase`, `smoke`, `inference_requests`,
`remote_consumption_unknown` and per-invocation `deletion_attempts`, with each
attempt's `request_outcome`. `remote_write` means a write was attempted, not that
it succeeded. The original journal spans the fixed replacement set. If saving
failure state also fails, keep the original error and report `journal_error` and
`journal_persistence=unknown`; do not execute from an in-memory result snapshot.

A recovery plan that has observed the target but cannot establish a supported
fixed instance set reports `data.recovery.status=blocked`, expected replicas,
bounded instance observations and read-only `next_actions`. It creates no journal,
sends no inference and performs no mutation. The suggested wait is bounded, not
automatically repeated; `after_observation=operator_decision_required` requires an
operator handoff when it does not converge. Missing observations remain unknown.
See the [recovery scope](tuning-recovery-scope.zh-CN.md) and
adopted review decisions.

Observation-only continuation requires no inference key and sends no new inference.
The native `--observation-only` restriction is rechecked under the journal lock;
pending writes cause rejection. A no-op plan does not prove runtime equality.

`models benchmark --allow-sample-failures` requires runtime evidence and returns
`trials-v2`: valid complete known failures are distinct from `trial_success`.
`--require-success` still returns nonzero for failed samples while retaining results.
Without opt-in, strict `trials-v1` and ordinary benchmark retain their contracts.
Pooled success rate and `metric_scope` describe observations, not an adoption policy.
Private snapshot/receipt inputs retain owner, permission, file-type, link and size checks.

`scripts/run_tuning_release_gate.sh` defaults to local checks only. Without an
explicit `--live`, the live gate remains `unverified` and exit code is 2, even when
credentials are present. `--live` runs destructive local-path acceptance only after
all local checks pass and management credentials are available. Reports are private,
exclusively created files; the post-MVP tuning gate remains separately unverified.

Snapshot, change-plan, apply, and restore paths share the `deployment_identity`
projection for normalized server, organization, model, cluster, route, and
route-target binding drift checks. Plan and snapshot creation require one
unambiguous target; apply and restore compare an ambiguous current target set
when possible so drift is reported instead of selecting a target implicitly.
The module does not calculate `configuration_revision`, resolve route names, or
adapt HTTP transports; those responsibilities remain at their existing
seams.

<a id="spec-operate"></a>
## 9. Operate

These operational extensions accept `--yes` or `--confirm` interchangeably in both TTY and non-TTY use (interactive TTY calls without `--no-input` prompt `Proceed? [y/N]: `; `--no-input` and non-TTY calls require explicit `--yes`/`--confirm`; `--dry-run` previews without `--yes`). Missing confirmation stops before mutation and before `config_error`. They use the `ID_OR_NAME` / `--id` / `--name` / `--route` selector rule (numeric positional `26` maps to `model_id=26`; pass `--name 26` for a numeric deployment name):

```bash
gpustackctl models update --yes (NAME | --id MODEL_ID | --name NAME | --route ROUTE) \
  [--new-name NAME] [--description TEXT] [--source SOURCE] \
  [--huggingface-repo-id REPO_ID] [--huggingface-filename FILENAME] \
  [--model-scope-model-id MODEL_ID] [--model-scope-file-path FILE_PATH] \
  [--local-path PATH] [--replicas N] [--backend BACKEND] \
  [--backend-version VERSION] [--cluster-id CLUSTER_ID] \
  [--placement-strategy {spread,binpack}] [--image-name IMAGE] \
  [--run-command COMMAND] [--access-policy POLICY] \
  [--cpu-offloading BOOL|null] [--distributed-across-workers BOOL|null] \
  [--restart-on-error BOOL|null] [--distributable BOOL|null] [--generic-proxy BOOL|null] \
  [--categories-json JSON_ARRAY] [--meta-json JSON_OBJECT] \
  [--backend-parameters-json JSON_ARRAY | --backend-parameter PARAM] \
  [--worker-selector-json JSON_OBJECT] [--gpu-selector-json JSON_OBJECT] \
  [--gpu-type-selector-json JSON_OBJECT] [--env-json JSON_OBJECT] \
  [--extended-kv-cache-json JSON_OBJECT] [--speculative-config-json JSON_OBJECT] \
  [--scaling-schedule-json JSON_OBJECT] [--lora-list-json JSON_ARRAY] \
  [--patch-json JSON_OBJECT | --patch-file PATH]
gpustackctl models scale --yes (NAME | --id MODEL_ID | --name NAME | --route ROUTE) --replicas N
gpustackctl models stop --yes (NAME | --id MODEL_ID | --name NAME | --route ROUTE)
gpustackctl models restart --yes (NAME | --id MODEL_ID | --name NAME | --route ROUTE) [--wait-timeout SECONDS] [--wait-interval SECONDS] [--progress MODE] [--result-file PATH]
gpustackctl models delete --yes (NAME | --id MODEL_ID | --name NAME | --route ROUTE)
```

Name selectors must match exactly one model. Ambiguity returns candidate IDs; use `--id` to choose. Mutations reject unverified route suffix matching.

`restart` reads the actual Server schema before selecting a contract. A declared
native POST pins the model ID and configuration, submits once, then verifies old
instance removal and replacement readiness. Groups also require running instances
for each declared role, Server `state=running`, `stale=false` and matching receipt
`spec_digest`. `restarted=false` means there were no instances to restart.
A 409 or uncertain response never falls back to scale or repeats POST.
`--result-file PATH` reserves a private receipt before the request and retains
accepted or unknown failures. Older schemas without native POST keep the
replica workflow for ordinary models only, including its original stopped/resumed
and interruption evidence. Readiness does not prove runtime parameters or performance.

`delete` reports the accepted deletion request separately from immediate target cleanup observation. `route_cleanup.status` is `observed_empty`, `pending`, or `unobserved`. Failed observations produce `null` for the affected routes list and `removed_target_count`; an empty list is evidence only of that observation, not a promise of final cleanup.

`update` accepts explicit scalar values and JSON arrays or objects for the
supported `ModelUpdate` fields. GPUStack's sparse update keeps omitted fields
unchanged, while an explicit value replaces the field. JSON arrays and objects
are replacements, not merges. Pass `null` to clear a nullable field; required
fields such as `name`, `source`, and the selected source identity cannot be
cleared. To switch sources, pass `--source` together with its required identity
option, for example `--source modelscope --model-scope-model-id OWNER/MODEL`.
The payload explicitly sets identity fields belonging to the previous source to
`null`, so the server cannot retain stale source identity.
Within `gpu_selector`, the CLI omits members whose value is `null`. If every
member is `null`, it sends the selector itself as `null`; this avoids an older
GPUStack failure while retaining the same clear operation.

The CLI excludes server-owned fields including `id`, `ready_replicas`,
`created_at`, `updated_at`, and `owner_principal_id`. It sends a sparse payload
with required context and actual changes directly over its native HTTPX JSON
path without depending on an upstream SDK `ModelUpdate` schema; remote HTTP
failures remain errors. The CLI validates declared fields and JSON shape. GPUStack remains authoritative for
cron satisfiability, cluster/GPU relationships, LoRA, and runtime semantics.
The management contract is `/v2`; `/v1` is reserved for inference. The CLI does
not maintain a parallel management implementation for both API versions. Previously observed OpenAPI evidence may select a declared legacy path before submission; a resource 404 never triggers another mutation path or a parent-route rewrite. The response includes
`changed_fields`, `model_before`, `model_after`, `update_payload`, and
`restart_required=true`. GPUStack does not automatically restart an existing
instance. Run `models stop`, restore the previous or desired replica count
with `models scale --replicas N`, then use `models wait` and `models logs` to
verify the new Runner before another write.
Public model records retain ordinary environment settings, omit credential-shaped
fields and omit the entire `backend_parameters` field when it contains a
credential argument. `update_payload` omits `env`. URL and authorization values
follow the public projection contract; internal requests retain admitted values.

Model update receipts compare raw before/after observations before projecting
display values. `change_summary.fields[].values_projected=true` marks omitted or
narrowed values; `changed` remains the observed comparison result. Displayed nulls
or equal URL origins cannot establish that a field was unchanged. Projected
fields omit collection members; aggregate entry counts cover unprojected fields.
See the [receipt contract](../contracts/cli-command-contract.md).

An unprojected collection cleared to null reports its removed entries;
initializing a null collection reports additions. The saved value remains null
or an array/object as requested.

For forward compatibility, `--patch-json` and `--patch-file` provide a sparse JSON object
channel for fields introduced by a newer GPUStack. `--patch-file -` reads stdin. When the patch
contains a field outside the local registry, the adapter reads `/openapi.json` and requires that
the field is declared in `PUT /v2/models/{id}` and is not marked read-only. The patch cannot
contain server-managed fields (`id`, `owner_principal_id`, `ready_replicas`, timestamps, or
runtime state), and a field cannot be supplied both by a patch and an explicit flag. If OpenAPI
is disabled or unavailable, unknown patch fields fail with `dependency_error`; the CLI does not
guess or silently pass them through.

Unknown patch values are also checked against the request schema for types, enums,
numeric bounds, string and array constraints, nested objects, and composition.
The CLI preserves values without coercion or inserted defaults. Invalid values
return `validation_error` with `reason=schema_value_invalid` before model lookup
or PUT; errors omit submitted values. Resolution uses only references within
`components/schemas` and `components/requestBodies` in the same document.
External or cyclic references, separate `$schema` dialects, and uncheckable
definitions return `dependency_error`. Resolution permits at most 16 reference
levels, 32 schema nesting levels, and 4096 schema nodes per resolution.
`format` is an annotation; Server still decides cross-field and runtime rules.

`gpu_type_selector` and `scaling_schedule` are version-gated because older
GPUStack versions expose them on model responses without accepting them in
`ModelUpdate`. Before writing either field, the CLI requires the server's
OpenAPI `ModelUpdate` schema to declare it. The CLI reads the model after every
successful PUT. Version-gated and unknown patch fields must match that
post-write snapshot; otherwise the command returns `dependency_error` with
`reason=fields_not_persisted` instead of reporting an ignored update as success.
Readback shares creation's comparison rules for Server-normalized permission
aliases, LoRA names and defaults in declared configuration objects. Explicit
members must match; free-form maps remain exact and missing fields still fail.
Normalization changes the verification expectation, not the submitted payload.

`scale` preserves source and deployment fields while changing desired
replicas; zero is valid. Both `scale` and `stop` refuse models with an enabled
`scaling_schedule` before sending PUT (`reason=replicas_managed_by_scaling_schedule`,
`request_outcome=not_sent`). Successful `scale` returns `restart_required=false` and a read-only
status action; replica convergence remains unverified. `stop` scales the model
to zero with the same guardrail and receipt semantics. `delete` deletes
the selected model and reports instance and route-target cleanup evidence.

In interactive TTY sessions without `--no-input`, `models` write commands prompt
`Proceed? [y/N]: ` unless `--yes`, `--confirm`, or `--dry-run` is passed;
non-TTY and `--no-input` runs require explicit `--yes` or `--confirm` (or
`--dry-run` to preview). The human, automation policy, or runtime Skill still
owns authorization before execution, and adding an IaC-style transaction or
state layer is outside the first MVP.

<a id="spec-access"></a>
## 10. Access

### 10.1 `access create`

```bash
gpustackctl access create --yes --route ROUTE [--key-name NAME] [--description TEXT] [--expires-in SECONDS]
```

| Parameter | Default or requirement | Behavior |
| --- | --- | --- |
| `--route` | required | Raw or verified effective route name |
| `--key-name` | `gpustack-route-<route>` | New API key name |
| `--description` | `Scoped inference API key` | Description |
| `--expires-in` | none | Expiry in seconds, zero or greater |

The command resolves a verified effective route name and derives the `/v1` base URL. It authorizes only that name, including an unprefixed name for a verified platform owner; no additional raw-name alias is added. Unresolved identities and mismatched owner prefixes fail before key creation.
The [smoke identity rules](#84-models-smoke) also reject contradictory consumption or owner records.
Route targets use the native JSON read adapter directly so extra provider-target schema fields do not block observation. The command creates a key with `scope=["inference"]`, verifies its positive integer ID,
`allowed_model_names` and usable secret, and returns OpenAI/OpenClaw snippets.
Both key-creation entrypoints share those response checks. Access validation failure
triggers at most one cleanup for a reliable ID and `dependency_error`; finite-expiry
failures retain evidence without automatic cleanup. A cleanup 204 alone is not verified
absence, and lost responses remain unknown. See the
[key delivery contract](../contracts/cli-command-contract.md#key-delivery-and-failed-cleanup).
The management key is never returned as the inference key.

### 10.2 `access show`

```bash
gpustackctl access show --route ROUTE [--api-key-value VALUE | --api-key-stdin]
```

Without a raw value, snippets use `api_key: null` and return an
`api_key_value_unavailable` warning because GPUStack does not reveal an
existing key value. stdin mode is preferred over argv for an existing key.
Empty `--api-key-stdin` returns `argument_error` before route lookup.
The supplied value is only rendered; it is not validated or stored. Unavailable name evidence
may produce a raw-name warning, but contradictory consumption or owner records still fail.

### 10.3 Deleting API keys (`api-keys delete`)

```bash
gpustackctl api-keys delete --id API_KEY_ID --yes
```

Accepts `--yes` or `--confirm`, and prompts
`Proceed? [y/N]: ` in interactive TTY sessions when `--no-input` is omitted;
non-TTY and `--no-input` runs require explicit `--yes` or `--confirm`.
Without confirmation it sends no deletion request. After one DELETE it checks the
current context's visible key metadata for the same ID, returning `data.resource`
only after absence is observed. It does not retrieve a raw value or classify whether
the ID is system-managed. Unknown writes are not replayed. Runtime Skills should use
an ID retained from `access create` and obtain authorization first.

### Operator output and continuation

Explicit `--output json` cannot be combined with `--pretty`; conflicts are argument
errors before command execution. Prompts and progress use stderr rather than the
final JSON stdout. Pretty configuration output shows names and effective settings
without management secrets; pretty API-key creation delivers the one-time secret.
Pretty apply output separates identity, persisted configuration verification and
readiness. None of these observations substitutes for restricted generation.

Launch hints retain the explicit profile and organization selection, plus the
selected deployment and wait options. Final CLI errors scope generated recovery
commands for ordinary operations as well. Launch/apply scope errors before JSONL
progress and private receipt output, keeping the recovery commands consistent across
channels. Existing public server-address assignments are preserved. This changes
guidance, not the approved plan, write outcome
or retry policy. Reuse the original profile contents and environment; hints carry no
credentials and do not change the configuration precedence rules.
Existing-model plans reject new-deployment options instead of ignoring them.
`--change-json` and `--change-file` reject duplicate keys, non-finite numbers and
inputs exceeding 8,000,000 bytes before HTTP; ordinary change files need not be
private. Snapshot and receipt permission checks are unchanged.

<a id="spec-architecture"></a>
## 11. Architecture responsibilities

```text
argv / profile / environment / explicit stdin
  -> argparse command adapter
  -> normalized command input
  -> discovery / inspection / planning / execution / observation / access
  -> GPUStack client plus narrow HTTP compatibility adapter
  -> stable success or error response
  -> JSON or pretty renderer
```

| Boundary | Responsibility |
| --- | --- |
| `commands/*` | Parser shape, CLI-only validation, and thin dispatch |
| `models/model_resolution.py` | Bounded candidate discovery |
| `models/model_inspection.py` | Exact normalized source evidence |
| `deploy/deployment_preparation.py` | Source validation and generic plan preparation |
| `models/model_evaluation.py` | One bounded Server assessment with safe results and failure facts |
| `deploy/planner/*` | Bind reviewed input, Server evidence and plan identity/hash; share the exact creation-request projection |
| `deploy/deploy_executor.py` | Confirmed-plan validation and apply orchestration |
| `src/gpustack_ctl/deploy/creation_verification.py` | Project and read back persisted creation fields independently of runtime proof |
| `deploy/deployment_readiness.py` | Polling state machine and bounded readiness diagnostics |
| `deploy/readiness_observation.py` | Pure model-plus-route readiness conclusion shared by wait paths |
| `deploy/deployment_identity.py` | Shared deployment identity projection and field-level drift comparison for snapshots and existing-model plans |
| `deploy/change_plan.py` | Shared existing-model change/restore plan contract and field validation, independent of execution workflows |
| `deploy/deployment_change.py` | Build and apply reviewed existing-model change/restore plans |
| `deploy/resource_remediation.py` | Read-only VRAM pressure inventory and manual stop/restore/replan evidence |
| `models/model_observation.py` | Read-only model, instance, route, and log observation |
| `runtime/runtime_evidence.py` | Shared deterministic classification for model logs and wait diagnostics |
| `deploy/launch_deployment.py` | TTY adapter over a normalized launch request |
| `models/model_management.py` | Model scale, update, stop, and delete mutations |
| `resources/access_management.py` | Route identity and scoped inference access |
| `core/issues.py` | Stable issue shape without presentation coupling |
| `output/*` | Stable JSON envelope and domain-scoped pretty renderers |
| `clients/transport_policy.py` | Explicit management-path compatibility policy for the adapter |

Creation and acceptance share the same field projection. `mode`, `quantization` and empty `gpu_filters` remain evaluation evidence, not creation or persistence requirements. Nonempty GPU filters still block execution. Actual parameters, environment settings and identity fields remain required evidence; configuration match does not prove runtime activation.

The modules are intentionally direct. The MVP does not add a plugin framework,
port layer, renderer registry, or transaction engine without a demonstrated
change pressure.

<a id="spec-status"></a>
## 12. Implementation and verification status

### 12.1 Implemented and locally verified

| Area | Status | Evidence |
| --- | --- | --- |
| Executable, parser, and command groups | Implemented, Locally verified | Parser and command tests |
| Profiles and environment overrides | Implemented, Locally verified | Config tests include selection, redaction, permissions, and non-TTY behavior |
| JSON, pretty output, errors, and exit codes | Implemented, Locally verified | Shared response and CLI behavior tests |
| Resolve and inspect | Implemented, Locally verified | Catalog, Hugging Face, ModelScope, and local-path unit tests |
| First-public v1 plan and Server-assessed Catalog/native planning | Implemented; build-scoped acceptance required | Exact input, Server verdict/default changes, recheck, drift, hash and unknown-write tests |
| Apply and created-configuration readback | Implemented; current build must be verified | Scoped name conflicts, one create, readback and retained failure facts; no hidden route rename or compensation |
| Readiness, wait, and bounded diagnostics | Implemented, Locally verified | Immediate, polling, timeout, interruption, and redaction tests |
| Guided TTY launch | Implemented, Locally verified | Candidate, review, replan, cancel, stderr/stdout, and no-write tests |
| Route access | Implemented, Locally verified | Scope/name validation, snippets, cleanup, stdin, and revoke tests |
| Model operations | Implemented, Locally verified | List, status, logs, wait, scale, stop, and delete tests |
| Bounded inference smoke and benchmark | Implemented, Locally verified | Restricted-key protocol, deadline, workload, and metric contract tests |
| Existing deployment snapshots, change plans and restore | Implemented, Locally verified | Private records, drift/identity checks, one-write apply and restore tests; Agent-led tuning has separate acceptance |
| Runtime Skill docs | Implemented, Locally verified | Markdown constraint tests |
| Full local gate | Required for each release candidate | Complete test, Ruff, compileall, shell syntax and diff records must identify the tested candidate; focused or interrupted runs are not a full pass |

The core CLI workflow is implemented. Remaining release work covers acceptance
and productization of the existing command path.

<a id="live-evidence"></a>
### 12.2 Live evidence and environment limits

From October 6 to 7, 2026, the workspace's `gpustackctl 0.1.0` was tested against `<GPUSTACK_URL>`, the Server selected in the root `.env`. Original addresses remain in private receipts. These records describe dated runs, not the service's present state. Current `7fd0737` records on GPUStack Server `v2.3.1` are in the [validation summary](../release/validation.md).

- MVP acceptance: wheel SHA-256 `2e0f50fe1e7256b35fcd93376b71bda5c4edd593142aeb446009aacd279c48bb` passed 2,810 source tests and 256 subtests, independent installation checks, and same-target `local_path`/vLLM generation and cleanup.
- SGLang acceptance: the same wheel completed small-model generation and cleanup with SGLang 0.5.15.post1. The first 30-second timeout remains a failure; a separate case with a 90-second limit passed. That success does not establish the first timeout's cause.
- All-command checks: the same wheel ran all 63 public leaf commands in 155 invocations, with 57 passed, 2 failed, 3 locally blocked and 1 partially verified. vLLM parameter change/restoration and SGLang TTY launch/generation were verified. Native target fallback/delete returned HTTP 404, and an actual default-cluster transition remains unverified.
- Final repair verification: wheel SHA-256 `f99aa18f18f81698df9e1034f239581cfb61be38dd9bc1b264cef0ee82af22e4` passed 2,873 source tests, 256 subtests and 125 installed CLI/helper tests. Only two live reads, `routes list` and `access show`, were run; provider-route identity verification passed. This wheel has no new vLLM/SGLang generation record, and Python 3.11/Linux were not rechecked in this run.

The all-command run observed Server OpenAPI `v2.2.3` without a build digest. Both backends used an existing small-model cache; this does not verify new remote downloads. Temporary resources were cleaned. The original three models were already stopped before and after testing, so no stop/restart was needed. Their observed configuration was unchanged, but snapshots lacked some complete-restoration fields; this is not full restoration acceptance.

The August records below retain the historical behavior and failures. They do not certify the final repaired wheel.

On 2026-08-17, the CLI ran against the user-designated internal GPUStack test
service. The test used the CLI entry point for every public
command group, including configuration, resolution, inspection, planning,
deployment, lifecycle operations, access, and the TTY launch flow.

On 2026-08-24, the release checks were repeated against the same service. The
capability gate covered Catalog filtering, Hugging Face, ModelScope,
`local_path`, readiness, and scoped-key cleanup. A real TTY `deploy launch`
confirmed the candidate, plan, and apply steps; the created ModelScope instance
remained `pending` until the bounded wait timed out. The model, instance, route
target, and temporary keys were then removed successfully.

| Command area | Recorded result |
| --- | --- |
| Configuration | `--version`, `configure`, `config get`, and `config list` passed. A temporary profile worked with environment settings cleared and was deleted after the run. Stored credentials stayed redacted. |
| Resolve, inspect, and plan | Hugging Face and ModelScope resolve were exercised. `Qwen/Qwen3-32B` inspection reported 32,762,123,264 parameters and 65,524,328,560 weight bytes. Catalog `Qwen3-32B` resolved to `catalog:5` and produced a deployable low-risk vLLM plan. `Qwen/Qwen3.6-27B` returned only a low-confidence candidate, so it was not deployed. |
| Resolve-to-apply | The ModelScope candidate for `Qwen/Qwen2.5-0.5B-Instruct` passed unchanged into planning and apply. Apply created a model, model instance, and renamed route. A pre-write `workers.list` connection failure left no partial resources, and the same reviewed plan was safe to reuse after service recovery. |
| Wait and diagnostics | `deploy apply --wait` ran for 600 seconds. Model download reached 100%, the vLLM instance remained `starting` with `restart_count=0`, and the route target remained `unavailable`. The command returned `wait_timeout` with 50 progress records, diagnostics, and logs. The final phases included `runtime_readiness_not_reported` and `timeout`. |
| Model lifecycle | `models list`, `status`, `logs`, `wait`, `scale`, `stop`, and `delete` all ran against the created deployment. Logs auto-selected the only instance. Scale reached two instances, stop reduced replicas to zero, and delete removed the model and route target. |
| Access | `access show`, `create`, stdin-based `show`, and `revoke` passed. The new key was restricted to `scope=["inference"]` and the route-visible model names. The key received HTTP 200 from `/v1/models`; the list was empty because the route was not ready. The key was then revoked. |
| TTY launch | Real terminal sessions exercised vLLM, SGLang, MindIE, and VoxBox with `Qwen/Qwen2.5-0.5B-Instruct`, then followed Cancel. A 2026-08-24 confirmed ModelScope launch also created a real model and route before the bounded wait timed out; cleanup removed the model and route target. |
| Local path and filters | A ready cached ModelScope path was inspected, planned, applied, and deleted through `source=local_path`. The run exposed and then verified fixes for dotted directory names and lowercase `--backend vllm` filtering. |

The server repeatedly refused connections while listing workers and observing
readiness. These were safe read failures; no command retried a write blindly.
After cleanup, the server reported zero models, model instances, routes, and
API keys. The temporary profile was also removed.

Limits observed in the August environment:

| Area | Limit |
| --- | --- |
| Release live matrix | The current result is recorded for the internal GPUStack test service; repeat against the release service build before publishing a package |
| Service stability | The 2026-08-17 test service repeatedly refused connections during worker discovery and readiness observation |
| Runtime readiness | ModelScope files reached 100%, but the vLLM instance stayed `starting` and its route target stayed `unavailable` |
| TTY launch | Confirmation and apply are verified; the designated service did not reach ready within the 120-second ModelScope wait window |
| Hugging Face readiness | Large downloads can exceed smoke windows; it remains supplemental |
| Local path | A control-process path may not be visible to GPUStack server/workers |
| Catalog filtering | Strict proof needs active filter-dependent specs on the service |
| Organization context | API-key ownership can override requested organization context |
| Route names | Effective-name resolution requires consistent identity evidence |
| Existing access keys | GPUStack cannot return a historical raw value |

On 2026-08-30, a read-only check against `<GPUSTACK_URL>` generated a
throughput-oriented plan for `huggingface:shawnw3i/Huihui-Qwen3.8-27B-abliterated-AWQ-MTP`.
The plan was `blocked`: the model weight floor was about 18.65 GiB while the
ready GPU view exposed about 3.84 GiB, and `resource_remediation` identified
running model `id=26` as a possible manual stop candidate. No model was stopped,
deleted, or applied. A separate read-only `models wait --id 28
--wait-timeout 1800` returned `user_action_required` with
`reason=readiness_blocked` in about three seconds after GPUStack reported `No
suitable workers`; the command did not wait for the full timeout.

### 12.3 Release evidence still required

- A fixed delivery bundle with source, wheel, Skill, dependency and acceptance-script identities.
- Historical October 7 item: affected same-target live generation and cleanup for the final repaired wheel; its two read-only calls do not fill this stage. Current build evidence and open stages for `7fd0737` are in the [validation summary](../release/validation.md).
- Independent D1-D3 operator records, hosted CI for that bundle, and publication approval.
- Per-platform evidence for any platform added to the supported release scope.

The [release checklist](../release/mvp-release-checklist.md) defines these stages. Historical ModelScope timeouts, later vLLM/SGLang successes and local repair tests retain their own build boundaries.

### 12.4 Deliberately deferred

- An in-session backend picker for `deploy`. `--backend` supplies an
  explicit input to Server assessment. Missing Server advice blocks planning;
  the CLI does not choose a backend by brand or rank alternatives locally.
- Sources beyond Catalog, Hugging Face, ModelScope, and explicit `local_path`.
- Implicit source selection, credential recovery, or blind retry.
- Further planner/readiness/executor splitting without concrete post-MVP
  change pressure.
- Automatic performance tuning or precise runtime-memory prediction.
- Full GPUStack control-plane parity. Existing inventory and maintenance remain
  within their documented support limits; additional APIs require concrete use cases.
- Skills packaging, runtime installer, and automatic Skill discovery.
- Product/import/executable rename.
- Access-key creation inside `deploy`.
- Unattended non-TTY launch.

These items are not missing core behavior unless the team changes the MVP
acceptance boundary.

<a id="spec-estimate"></a>
## 13. Maintenance and pending verification

Maintenance starts from concrete user problems on `0.1.0`; the full rewrite remains paused. Worker/Cluster/GPU Device inventory, selected maintenance, bounded benchmark and model evaluation already exist. Implemented commands do not automatically expand the [first-release certification boundary](../contracts/upstream-support-matrix.md).

| Pending or deferred item | Required evidence or decision |
| --- | --- |
| Final repaired wheel's live deployment (historical, October 7 `v2.2.3` wheel) | Same-build affected readiness, generation and cleanup; an older wheel's pass cannot fill this stage. See the [validation summary](../release/validation.md) for `7fd0737` |
| Independent D1-D3, hosted CI and publication | Independent operator records and checks for the identified delivery bundle; publication approval is separate |
| Target append and Worker/Cluster deletion | Excluded from the `81`-command CLI (`execution_restrictions: {}`, no locally blocked stubs); use the GPUStack Web UI or IaC. Adding them back requires verified impact and concurrency guarantees in existing Server interfaces |
| Native target fallback/delete | Preserve the observed HTTP 404 as an external interface limitation; retest when the existing interface can be verified |
| Platform support | Verify installation, permissions, signals, terminal I/O and log streaming per platform; installability is insufficient |
| Backend picker, Keyring, additional sources, Skills packaging and installer | Deferred; reconsider only for a concrete use case |

The early day-based expansion estimates are no longer delivery commitments. Effort depends on the requested behavior, existing interfaces and available test environment. Server, Worker and backend patches, forks and upstream implementation tasks are outside this project under [ADR-0020](../adr/0020-cli-only-project-boundary.md).

<a id="spec-exit"></a>
## 14. Release exit criteria

The first CLI MVP is ready when:

- product and CLI reviewers approve this boundary;
- clean installation exposes the intended executable and help paths;
- compile, unit, lint, format, shell, and diff checks pass;
- a named service/build has a recorded read-only capability result;
- the declared deployment path completes same-new-target readiness, bounded generation and test-owned cleanup on the fixed release bundle;
- TTY launch is exercised without a pre-confirmation write or implicit key;
- JSON shape and stable error/exit codes remain compatible;
- live evidence is recorded separately from source review;
- independent D1-D3 and hosted CI results are recorded for the bundle;
- remaining unsupported operations retain explicit limits or external dependencies;
- publication is approved separately.

<a id="spec-glossary"></a>
## 15. Glossary

| Term | Meaning in this MVP |
| --- | --- |
| candidate | One resolved source-native model reference that a user or agent may inspect and confirm |
| model set | A GPUStack Catalog grouping with one or more specs; it is planning input, not itself an executable model source |
| plan | JSON document binding one exact deployment request, Server assessment, reviewed specification and integrity hash |
| apply | Validate and execute the exact confirmed plan |
| route | GPUStack routing resource that exposes a deployment through an inference-visible name |
| readiness | Explicit evidence that the model instances and route target are ready, not merely created |
| TTY | Interactive terminal input/output context |
| scoped inference key | New API key limited to inference scope and verified allowed model names |
| Skill | Runtime instructions that help an LLM agent sequence CLI commands and user decisions |

<a id="spec-references"></a>
## 16. Interaction references and document ownership

The CLI borrows interaction patterns, not project architectures:

- OpenTofu: visible `plan -> review -> apply`. OpenTofu grew from the OpenTF
  fork after Terraform changed license; it is not Terraform's new name.
- GitHub CLI: prompts only in suitable interactive contexts and explicit
  automation inputs.
- kubectl and Helm: explicit file/stdin input, bounded wait, timeout, and
  separate observation.
- Hugging Face Hub CLI and Ollama: concise model discovery and inspection.

References:

- <https://opentofu.org/docs/cli/commands/plan/>
- <https://opentofu.org/docs/cli/commands/apply/>
- <https://cli.github.com/manual/>
- <https://kubernetes.io/docs/reference/kubectl/>
- <https://helm.sh/docs/helm/>

Document ownership:

- This English specification and
  [the Chinese specification](gpustack-cli-mvp-spec.zh-CN.md) are equal
  baselines and change together.
- MVP scope, workflow, risk, or release-condition changes also update both
  [team briefs](gpustack-cli-mvp-brief.md).
- [agent-control-mvp.md](agent-control-mvp.md) owns the broader product and
  upstream design context.
- [skills/gpustack-model-ops/](../../skills/gpustack-model-ops/) owns the runtime
  agent execution rules.

<a id="spec-appendix"></a>
## 17. Appendix: settings requirements

| Command class | GPUStack URL/key required |
| --- | --- |
| `configure`, `config get`, `config list` | No |
| Hugging Face/ModelScope-only `models resolve` | No |
| Hugging Face/ModelScope/local-path `models inspect` | No |
| Catalog resolve/inspect | Yes |
| `deploy plan`, `deploy apply`, TTY `deploy` and TTY `models` | Yes |
| Non-TTY or `--no-input` bare `deploy` | No settings check before continuation guidance |
| Headless `deploy --spec-file` / `--model` (`--no-input`) and non-TTY bare `models` (list fallback) | Yes |
| `models list/wait/status/logs/scale/stop/delete` | Yes |
| `access create/show`, `api-keys delete` | Yes |

### Backend serialization and runtime evidence

Native-option value tables are not part of serialization. Server and the engine judge compatibility; the CLI preserves argv, including `--flag value` with one separate value. Malformed representation produces `invalid_backend_parameters`, known secret-bearing flags produce `redacted_secret`, and known code-loading entries produce `unsafe_value`. Repeated flags, multiple separate values, short options and positional arguments remain outside the saved-parameter grammar. Startup evidence that cannot confirm an option appears in `unverified_runtime_fields` and does not block configuration writes.

Explicit fixed-instance rollout is independent of startup-log parsing. It retains confirmation, target checks and one-send journals, and reports runtime configuration as unknown. `runtime/vllm_runtime.py` owns the supported vLLM log projection; SGLang runtime verification and attributable parameter measurements remain unsupported. A successful rollout or ordinary smoke does not establish activation.

`backends {list,catalog,get}` are read-only in the CLI; custom backend creation, updates, and deletion stay in the GPUStack Web UI or IaC. Deployment backend dependency binding follows the [command contract](../contracts/cli-command-contract.md#backends-and-deployment-dependencies): it prefers an exact backend name and retains built-in alias compatibility without folding custom names into one identity. Nullable model strings preserve empty string and null as distinct submitted values.

Saved rollout and verification inputs are opened without waiting for FIFO writers and checked as regular files before reading. Private inputs also require owner-only permissions and one link; symbolic links are not accepted.
