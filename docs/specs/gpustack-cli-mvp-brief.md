[English](gpustack-cli-mvp-brief.md) | [简体中文](gpustack-cli-mvp-brief.zh-CN.md)

# GPUStack CLI MVP Team Brief

<a id="brief-purpose"></a>
## Why this CLI exists

GPUStack exposes the control-plane APIs needed to discover, deploy, observe,
and access models, but the main project does not provide a CLI for the workflow
targeted by this MVP. Calling those APIs directly also leaves every user,
script, and LLM agent to rebuild validation, error handling, and output parsing.

The [first-release matrix](../contracts/upstream-support-matrix.md) certifies the deployment workflow; existing commands retain their own support limits. Maintenance uses `0.1.0`, and the full rewrite remains paused. Licensing, ownership and publication decisions follow the handoff.

Historical October 6 and 7 checks on Server `v2.2.3` verified small-model vLLM/SGLang generation and cleanup for one fixed wheel. The 63-command result was 57 passed, 2 failed, 3 locally blocked and 1 partially verified. The October 7 final repaired wheel had separate source/installation checks and two live reads, with no new generation run. Results remain scoped to each wheel and `<GPUSTACK_URL>`. Current `7fd0737` records on `v2.3.1` are in the [validation summary](../release/validation.md). Independent D1-D3, hosted CI and publication approval still require evidence under the [release checklist](../release/mvp-release-checklist.md).

`gpustackctl` provides one deterministic bridge:

```text
human / agent / CI
        |
        v
GPUStack runtime Skill -> gpustackctl -> GPUStack client / HTTP API
```

The CLI owns exact inputs, validation, writes, and structured results. A
runtime Skill tells an LLM agent when to call a command and when to ask the
user for a decision. GPUStack remains the control plane and authorization
boundary.

This is not an infrastructure-as-code product. The `plan` is a small JSON
deployment request that can be reviewed and passed to `apply`. The MVP has no
persistent state backend, resource graph, refresh, locking, or reconciliation
loop.

Deployment acceptance requires a separately authorized `models smoke` on the new
deployment, plus cleanup for temporary test-owned resources. The access steps below
remain separate commands; `deploy` does not implicitly send inference.
The local-path gate implements same-target generation and cleanup with local
CLI/loopback coverage. The 2026-09-20 installed-wheel acceptance
is scoped to its recorded build and target. The 2026-09-21 status
is historical; new builds follow the [current release checklist](../release/mvp-release-checklist.md).
See the [acceptance design](deployment-acceptance-and-recovery-design.md).

[ADR-0017](../adr/0017-server-authoritative-deployment-evaluation.md) is implemented in the new-deployment path: interactive deployment and staged plan/apply share Server evaluation and first-public version 1 binds one reviewed input, default differences and explicit blockers. No local compatibility or capacity-ranking fallback remains. [ADR-0021](../adr/0021-single-interactive-deployment-entry.md) records the single human entry. Real-server and artifact acceptance remain separate.

<a id="brief-workflows"></a>
## Three workflows that matter

### Human terminal workflow

```text
deploy
  -> enter a model reference or @PATH native specification
  -> explicitly select a cluster
  -> choose a candidate
  -> obtain Server assessment on the selected cluster
  -> review one plan
  -> review exact input, apply, reassess or cancel
  -> wait for model and route readiness
  -> run access create separately
  -> run an explicitly authorized bounded models smoke
```

Run `gpustackctl deploy` to enter a model or `@PATH` native specification and select
a visible cluster. Supplying `--model` or `--cluster-id` skips those prompts.
The CLI requires an explicit cluster choice rather than selecting automatically.

With a connection configured, the short terminal entry is `gpustackctl deploy --model qwen3 --cluster-id 1`.
Replace the ID with the intended cluster. Root help separates terminal and automation entries; commands with many options group them by workflow. See [workflow help](../contracts/cli-command-contract.md#find-options-by-workflow).

Observe deployments with `models status demo` or `models logs demo`; use `access show demo` for client configuration.
Save a configuration snapshot with `models snapshot create demo --save-to baseline.json`; `demo` here is the route name.
`-o json` selects machine output; `deploy apply -f plan.json --confirm` executes the reviewed plan.
See [short options and exact targets](../contracts/cli-command-contract.md#short-options-and-exact-targets) for names, IDs and file inputs.

Bare `deploy` (without `--spec-file` or `--model`) is the guided path for a terminal with interactive input, also called a TTY. It performs no write before confirmation; if interactive input is unavailable, bare `deploy` returns continuation commands and does not deploy. Headless `deploy --spec-file PATH` (including `-`, which is always headless even on a TTY) or exact-match `deploy --model REF --cluster-id ID` runs under `--no-input` or non-TTY stdin only with explicit `--yes`/`--confirm` (or `--dry-run` to preview) and rejects fuzzy or multi-candidate resolution.

### Agent or CI workflow

```text
models resolve
  -> optional models inspect
  -> deploy plan
  -> user or policy confirms the saved plan
  -> deploy apply --confirm --wait
  -> access create/show
  -> explicitly authorized bounded models smoke
```

Agents and scripts use the JSON response format and primitive commands. The CLI does
not embed an LLM, infer approval, or silently choose a different model after a
plan has been reviewed.

### Failure and continuation workflow

```text
wait_timeout or interrupted wait
  -> models status
  -> models logs
  -> models wait
```

A timeout does not mean that creation failed. It means readiness was not
confirmed within the requested window. The CLI returns model identity,
structured diagnostic signals, and follow-up commands. The caller checks
remote state before attempting another write.

<a id="brief-scope"></a>
## MVP boundary

| In the first MVP | Deliberately outside the first MVP |
| --- | --- |
| Named local profiles and environment overrides | Keyring or secret-manager integration |
| Catalog, Hugging Face, ModelScope, and explicit `local_path` discovery/inspection | Additional model sources |
| Small JSON `plan -> confirm -> apply` workflow | IaC state, locking, refresh, reconciliation, or transactional recovery |
| Guided TTY launch and non-interactive primitive commands | Unattended `deploy` or an embedded agent loop |
| Model/route readiness, status, logs, bounded diagnostics and explicit `--progress jsonl` | Automatic performance tuning |
| Route-based scoped inference access | Generic GPUStack administration or full API parity |
| Scale, stop, delete, list, wait, and key revoke as operational extensions | Skills packaging and automatic installation |

The first release requires same-target readiness, bounded generation and
test-owned cleanup for the declared deployment workflow.

`route-targets create`, `workers delete`, `clusters delete` (along with cluster, backend, and provider writes, auxiliary model commands, and server-side `benchmarks`) are excluded from the CLI (`execution_restrictions: {}`) and handled in the GPUStack Web UI or IaC. The historical live HTTP 404 results on `v2.2.3` for native target fallback/delete remain failures for that build; the CLI does not bypass them with parent route target-set replacement.

Before a model update, `capabilities` can list the Server's request fields and
existing CLI options. New fields can use `models update --patch-file` after value
validation. Planning and complete restoration retain their separate
[support limits](../contracts/upstream-support-matrix.md#schema-adaptation-scope).

The post-MVP tuning acceptance starts with supervised fixed-text workloads under
[ADR-0015](../adr/0015-supervised-tuning-scope.md). It permits shared-model tuning under
full impact, downtime and recovery conditions, and assesses unknown builds by the
evidence needed for each candidate. This is an accepted scope, not a completed
tuning acceptance or a new prerequisite for the deployment MVP.

<a id="brief-safety"></a>
## Safety and interaction rules

- Discovery, inspection, status, logs, list and wait observe state. New-deployment planning performs active Server assessment without creating a deployment.
- Deployment uses an exact reviewed plan. `apply` does not silently replan.
- TTY launch writes only after an explicit selection. Bare non-TTY `deploy` never prompts or writes. Headless `deploy` requires `--spec-file` (with `-` always headless) or an exact-match `--model` + `--cluster-id`, plus explicit `--yes`/`--confirm` (or `--dry-run` to preview), and rejects fuzzy or multi-candidate resolution.
- Plan version, hash, expiry, reviewed specification, source and target identity
  are validated before model creation.
- Readiness needs both model and route evidence. A created model is not
  reported as ready merely because the create request succeeded.
- Remote write failures are not blindly retried. Callers inspect remote state
  first.
- Access names require consistent route/consumption/owner identity evidence.
  Contradictions stop key creation and inference; see the [access specification](gpustack-cli-mvp-spec.md#spec-access).
- `access create` returns a newly created inference-scoped key, never the
  management key. That raw value is sensitive and may be shown only once.
- The current profile file uses user-only `0600` permissions but stores the
  management key as plaintext. Keyring support is intentionally deferred.
- JSON on stdout is the automation contract. Prompts and launch progress use
  stderr.
- `api-keys delete --id ID --yes` requires explicit confirmation in both TTY and
  non-TTY use. Output and continuation details follow
  the [CLI specification](gpustack-cli-mvp-spec.md#operator-output-and-continuation).

<a id="brief-status"></a>
## Verification scope

Implementation, local tests, installed-package checks, live runs and publication
are separate stages. A pass applies to the recorded bundle and environment.
Historical records cannot fill an unexecuted stage for another build. Full results
and pending checks are in the [technical specification](gpustack-cli-mvp-spec.md#spec-status).

<a id="brief-estimate"></a>
## Maintenance planning

Work starts from a concrete problem on `0.1.0`. The old expansion estimates are
historical; they do not authorize restarting the paused rewrite. New effort depends
on the requested behavior, verified existing interfaces and test environment.
Server, Worker and backend implementation remain outside this project.

<a id="brief-review"></a>
## What each reviewer should decide

### Product

- Do the three workflows cover the first release's actual users?
- Is the boundary between core workflow and operational extensions acceptable?
- Are the explicitly deferred items still outside the MVP?

### CLI maintainers

- Do command names, defaults, input sources, exit codes, and stdout/stderr
  behavior match the implementation?
- Are the plan and confirmation boundaries simple enough for the MVP?
- Are any GPUStack API assumptions missing from the detailed specification?

### QA

- Can every release blocker be tied to a repeatable local or live check?
- Is the named service/build recorded with the live result?
- Are timeout, cancellation, no-write-before-confirmation, and cleanup paths
  covered?

### Agent and Skill integration

- Can an agent choose the next command using only `ok`, error codes,
  `details`, and runtime Skill guidance?
- Does every write have an explicit user or policy authorization boundary?
- Are raw keys and logs kept out of shared prompts and CI logs?

<a id="brief-reading"></a>
## Where to go next

- Read the [English technical specification](gpustack-cli-mvp-spec.md) or
  [Chinese technical specification](gpustack-cli-mvp-spec.zh-CN.md) for
  command and output contracts.
- Read [agent-control-mvp.md](agent-control-mvp.md) for the wider product
  design, upstream baseline, and historical decisions.
- Agents executing commands must use the runtime contract in
  [skills/gpustack-model-ops/SKILL.md](../../skills/gpustack-model-ops/SKILL.md) and
  its command-specific subcontracts. This brief is for review, not execution.
