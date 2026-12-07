# GPUStack Model Operations Guide

This guide is the human-readable index for `gpustack-model-ops`. It is not the runtime contract; agents follow [`skills/gpustack-model-ops/SKILL.md`](../../skills/gpustack-model-ops/SKILL.md) and its linked guides.

```text
agent -> SKILL.md / references -> gpustackctl CLI -> GPUStack Server
```

`gpustackctl` connects over native HTTPX to GPUStack `/v2` management endpoints and generates `/v1` inference snippets without replacing GPUStack Server or calling an LLM.

## Task Index

| Task or topic | Read | Main commands |
| --- | --- | --- |
| Agent runtime rules | [`SKILL.md`](../../skills/gpustack-model-ops/SKILL.md) | All workflows |
| Setup, JSON envelope, exit codes, access & maintenance | [`execution.md`](../../skills/gpustack-model-ops/references/execution.md) | `configure`, `config check`, `capabilities --local`, `access`, `api-keys`, `routes`, `workers` |
| Full CLI options, contracts & error rules | [`cli-command-contract.md`](../contracts/cli-command-contract.md) | `--no-input --output json` |
| Deploy a model and diagnose startup | [`deployment.md`](../../skills/gpustack-model-ops/references/deployment.md) | `deploy`, `deploy plan`, `deploy apply`, `deploy evaluate` |
| Inspect models, files, logs, and lifecycle | [`models-and-logs.md`](../../skills/gpustack-model-ops/references/models-and-logs.md) | `models {resolve,inspect,list,status,wait,logs,smoke}`, `instances` |
| Measure, tune, verify, or recover | [`tuning.md`](../../skills/gpustack-model-ops/references/tuning.md) | `models {snapshot,restore-plan,rollout,runtime,benchmark,restore-verify}` |
| Gather Server clues, HF metadata, and backend knobs | [`tuning-clues.md`](../../skills/gpustack-model-ops/references/tuning-clues.md) | `backends catalog`, `models {catalog,draft-models,pd-modes}`, `deploy evaluate`, `clusters topology`, `route-targets list` |

## Safe Deployment Workflow

The core deployment path is `deploy plan -> deploy apply --confirm --wait -> access create/show`. Operational extensions (`models {scale,update,stop,restart,delete,smoke,benchmark}`) and `deploy evaluate` leave existing user deployments running unless changes are confirmed.

```bash
gpustackctl deploy plan --source huggingface --model Qwen/Qwen3-8B --cluster-id 1 --backend vllm --save-to /tmp/plan.json --no-input --output json
gpustackctl deploy apply --plan-file /tmp/plan.json --confirm --wait --result-file /tmp/apply-result.json --no-input --output json
```

1. Require `data.status == "ready"` and empty `data.blockers` before confirming (`exit 0` can still hold a blocked plan).
2. Never edit a saved plan or hash; changing cluster, backend, or replicas requires a fresh `deploy plan`.
3. Inspect `verification.configuration`, `data.model`/`data.route`, and `data.wait` separately. Only run `models smoke` with separate user authorization.

## Troubleshooting and Rules

- Inspect stalled models with `gpustackctl models status --route qwen-qwen3-8b` and `gpustackctl models logs --route qwen-qwen3-8b --tail 200` (or read `errors[0].details.diagnostics` on `wait_timeout`).
- Never return `GPUSTACK_API_KEY` as an inference key; issue scoped keys (`scope=["inference"]`, `allowed_model_names`) via `access create`.
- Never replay writes after `remote_unavailable` or `write_outcome_unknown`; inspect the target and receipt first.
- Use `gpustackctl models inspect --local-path /data/models/Qwen3-8B --probe-remote` when checking Worker paths; control-host paths never prove Worker visibility.
- Source support beyond GPUStack Catalog, Hugging Face, ModelScope, and `local_path` stays out of scope. See the [Server integration contract](../contracts/server-integration-contract.md), [upstream support matrix](../contracts/upstream-support-matrix.md), [validation summary](../release/validation.md), and [release checklist](../release/mvp-release-checklist.md).
