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
| Offline probe payload generation & result analysis (`not_run` outside CLI) | [`probe_agent_route.py`](../../skills/gpustack-model-ops/scripts/probe_agent_route.py) | `generate-needle`, `generate-vision-image`, `compare-logprobs`, `evaluate-vision`, `--self-test` |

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
- Lock repeatable `models benchmark` runs with `--temperature`, `--top-p`, `--seed`, and `--extra-body-json` (`chat_template_kwargs`), mark remote checks not exposed by `gpustackctl` (`needle`, `trajectory`, `canary`, `kl-spot`, multimodal `vision`) as `not_run`, and use [`probe_agent_route.py`](../../skills/gpustack-model-ops/scripts/probe_agent_route.py) strictly offline for payload generation and saved response parsing.
- Source support beyond GPUStack Catalog, Hugging Face, ModelScope, and `local_path` stays out of scope. See the [Server integration contract](../contracts/server-integration-contract.md), [upstream support matrix](../contracts/upstream-support-matrix.md), [validation summary](../release/validation.md), and [release checklist](../release/mvp-release-checklist.md).

## Measure cold prefill

Run `models benchmark` with `--cache-buster` (equivalent to `--cache-policy bust_prefix`) to measure repeated prompts without reusing their prefix. Each warmup and measurement request gets a fresh `[cb:<hex>] ` tag. The default `uncontrolled` policy sends the prompts as supplied. Both runs report the same `dataset_digest` for the same source prompts. In trials, `bust_prefix` removes `cache_state_uncontrolled` from `comparison.reasons`. Background load remains uncontrolled (`background_load_uncontrolled`), so the comparison stays `inconclusive`.

Read `input_tokens_per_second` for the distribution of prompt tokens divided by time to first generation per request. Read `overall_input_tokens_per_second` for total prompt tokens per second of measurement time, and `prompt_tokens_per_request` for the input lengths. If a successful request lacks `usage.prompt_tokens`, the CLI excludes it from the rate distribution and reports `null` for both whole-run input metrics.

For decoding, `tpot_seconds` averages time after first generation over the remaining output tokens. A sample needs at least two output tokens and latency at least as long as generation TTFT. For streaming, `itl_seconds` measures gaps between consecutive non-empty SSE content or reasoning chunks. A stream with fewer than two such chunks contributes no interval. Either summary is `null` when no samples qualify.

Pass `--compare-to BASELINE_REPORT.json` (`0600` private `v1` report for single-run or `trials-v1`/`trials-v2` report for `--trials`) to validate mode and finite-number parity before sending inference and attach `comparison.baseline_diff` (`delta`, `pct_change`, multi-trial `range_overlap`, three-state `workload_matched` including `timeout_seconds`/`trial_seconds`, `workload_unknown_fields`, `execution_complete`, `execution_mismatches`, and warnings: `workload_matched: false` emits `benchmark_baseline_workload_mismatch` on workload mismatch and `benchmark_comparison_incomplete` on incomplete execution, while missing required timing fields emit `benchmark_baseline_workload_unknown`).
