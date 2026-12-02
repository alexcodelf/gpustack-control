# GPUStack Model Operations Guide

This file is the human-readable index for the single `gpustack-model-ops` Skill. It is not the runtime contract.

For command lookup, read the [CLI command map](../../skills/gpustack-model-ops/references/cli-commands.md). For agent execution, follow [`skills/gpustack-model-ops/SKILL.md`](../../skills/gpustack-model-ops/SKILL.md) as the runtime contract, which defines the hard rules, stop conditions, and required JSON fields.

## Overview

`gpustackctl` gives operators and AI agents structured access to the GPUStack `/v2` control plane and `/v1` inference snippets:

- Save and inspect connection profiles and verify server health with `config check` and `status`.
- Resolve and inspect model references across GPUStack Catalog, Hugging Face, ModelScope, and `local_path`.
- Evaluate specifications with `deploy evaluate` and run staged deployments with `deploy plan` and `deploy apply`.
- Guide interactive TTY users through model selection, plan review, and confirmation without creating keys automatically.
- Observe model deployments with `models list`, `models wait`, and `models status`, and collect `models logs` with deterministic failure diagnostics.
- Manage operational extensions (`models update`, `models scale`, `models restart`, `models stop`, `models delete`, `models file-reset`), model routes, route targets, and worker maintenance mode, and inspect clusters, GPUs, backends, and external model providers.
- Issue scoped inference API keys (`scope=["inference"]` and `allowed_model_names`) with OpenAI and curl snippets, and run bounded `models smoke` or `models benchmark` checks.

The core write path is `deploy plan -> deploy apply --confirm --wait -> access create/show`. Verifying text generation on a new target requires a separately authorized `models smoke` run, and operational extensions leave normal user deployments running unless the user asks to scale, stop, or delete them. See the [acceptance and recovery design](../specs/deployment-acceptance-and-recovery-design.md) for same-target verification and recovery rules.

## Execution Chain

```text
agent -> SKILL.md / reference guides -> gpustackctl CLI -> GPUStack
```

`gpustackctl` is a thin automation layer over the GPUStack HTTP API. It does not replace GPUStack Server or invoke the upstream `gpustack` CLI.

## Task Index

| Task or topic | Read | Main commands |
| --- | --- | --- |
| Agent runtime rules | [`SKILL.md`](../../skills/gpustack-model-ops/SKILL.md) | All workflows |
| Install Skill and CLI | [`installation.md`](../../skills/gpustack-model-ops/references/installation.md) | `configure`, `config check`, `status` |
| Look up all CLI commands | [`cli-commands.md`](../../skills/gpustack-model-ops/references/cli-commands.md) | `capabilities --local` |
| Command contract and error codes | [`cli-command-contract.md`](../contracts/cli-command-contract.md) | `--no-input --output json` |
| Deploy a model safely | [`deployment.md`](../../skills/gpustack-model-ops/references/deployment.md) | `deploy`, `deploy plan`, `deploy apply`, `deploy evaluate` |
| Inspect models, files, and logs | [`models-and-logs.md`](../../skills/gpustack-model-ops/references/models-and-logs.md) | `models resolve/inspect/list/wait/status/logs/smoke`, `instances list` |
| Create or delete inference API keys | [`access.md`](../../skills/gpustack-model-ops/references/access.md) | `access create`, `access show`, `api-keys delete` |
| Measure, tune, or verify changes | [`tuning.md`](../../skills/gpustack-model-ops/references/tuning.md), [`engines.md`](../../skills/gpustack-model-ops/references/engines.md) | `models snapshot/benchmark/rollout/restore-verify` |
| Maintain routes, targets, and worker maintenance | [`maintenance.md`](../../skills/gpustack-model-ops/references/maintenance.md) | `routes`, `route-targets`, `workers update`, `backends` |
| Record candidate or handoff state | [`deployment-record.md`](../../skills/gpustack-model-ops/assets/deployment-record.md), [`candidate-record.md`](../../skills/gpustack-model-ops/assets/candidate-record.md), [`handoff-record.md`](../../skills/gpustack-model-ops/assets/handoff-record.md) | Private task records only |

## Configuration

Save a local profile and verify connectivity, or override the profile with environment variables in CI and containers:

```bash
gpustackctl configure --profile dev
gpustackctl --profile dev config get
gpustackctl --profile dev config check --pretty
```

```bash
export GPUSTACK_URL="https://gpustack.example.com"
export GPUSTACK_API_KEY="..."
export GPUSTACK_ORGANIZATION_ID="42"
export SSL_CERT_FILE="/path/to/ca-bundle.pem"
```

> [!NOTE]
> `GPUSTACK_URL` points to the GPUStack server root. The CLI appends `/v2` for management requests and `/v1` for inference snippets, and verifies HTTPS certificates and hostnames by default (set `SSL_CERT_FILE` for a private CA bundle). For non-interactive credential input, pass `--api-key-file` or `--api-key-stdin` to keep secrets out of command arguments.

Full inference-key isolation requires GPUStack API key creation responses to preserve `scope` and `allowed_model_names`. If a server ignores those scoping fields, `access create` attempts cleanup, returns `dependency_error`, and withholds the key.

The pure-Python HTTPX client preserves server fields directly without an external SDK schema at runtime. Unknown outcomes keep the original target identity and require observation before any new write. See the [Server integration contract](../contracts/server-integration-contract.md) for endpoint selection, TLS trust, and request-result semantics.

## Safe Deployment Workflow

For staged agent execution, follow [deployment.md](../../skills/gpustack-model-ops/references/deployment.md):

1. Select an exact model reference and cluster, then request a Server-assessed plan (`models inspect` is optional):

   ```bash
   gpustackctl deploy plan --source huggingface --model Qwen/Qwen3-8B --cluster-id 1 --backend vllm --save-to /tmp/plan.json
   ```

2. Read `data.status`, `data.blockers`, `data.cluster`, `data.evaluation`, `data.default_changes`, and `data.reviewed_spec`.
3. Proceed only when `data.status` is ready for confirmation and `data.blockers` is empty; exit code `0` can still carry a blocked assessment.
4. Store the plan in a private path and get explicit confirmation for that exact specification without editing the JSON. Changing cluster, backend, or replicas requires a fresh `deploy plan`.
5. Apply the confirmed plan:

   ```bash
   gpustackctl deploy apply --plan-file <confirmed-plan.json> --confirm --wait --result-file <private-receipt.json>
   ```

6. Check `verification.configuration`, created identity, and wait status separately, then request scoped access and `models smoke` only within approved scope.

## Troubleshooting a Model That Did Not Start

Inspect model deployment status first, then fetch recent logs:

```bash
gpustackctl models status --route qwen-qwen3-8b
gpustackctl models logs --route qwen-qwen3-8b --tail 200
```

When `deploy apply --wait` times out, read `errors[0].details.progress` and `errors[0].details.diagnostics` for observed phases (`downloading`, `starting`, `runtime_readiness_not_reported`, `blocked`, `timeout`), the selected instance, `analysis.probable_causes[*].code`, evidence lines, and suggested actions. For example, `model_files_downloading` shows that the model and route exist while instance weights are still downloading.

## Safety Rules

- Review the Server-assessed specification before applying; never apply a blocked plan or infer permission from missing blocker fields.
- Never retry write commands blindly after `remote_unavailable`; inspect remote state first.
- Never return `GPUSTACK_API_KEY` as an inference credential; create scoped API keys (`scope=["inference"]` and `allowed_model_names`) through `access create`.
- Scope inference keys and snippets to the verified `allowed_model_names` route name; never guess unverified `org/route` prefixes.
- Run `models smoke` only with separate user authorization; route readiness alone does not prove text generation.
- Verify `local_path` visibility on workers with `gpustackctl models inspect --local-path PATH --probe-remote` when needed; control-host path access does not prove worker access.

## Scope and Validation

Source support beyond GPUStack Catalog, Hugging Face, ModelScope, and `local_path` remains out of scope for current deployment planning. For tested platforms, API exclusions, and release gates, see the [validation summary](../release/validation.md), the [MVP release checklist](../release/mvp-release-checklist.md), and the [upstream support matrix](../contracts/upstream-support-matrix.md).
