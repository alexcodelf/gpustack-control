# GPUStack CLI MVP Technical Specification

This specification unifies the CLI product scope, user journeys, evaluation, planning, execution, observation, tuning, recovery, and architecture boundaries. For exact flags and wire contracts, see the [CLI Command Contract](../contracts/cli-command-contract.md) and [Server Integration Contract](../contracts/server-integration-contract.md).

<a id="spec-scope"></a>
## 1. Scope and Journeys

`gpustackctl` is a deterministic CLI over GPUStack Server (`/v2` management, `/v1` inference snippets). It is not an IaC engine, persistent controller, or LLM agent loop.

<a id="spec-journeys"></a>
- Human terminal journey: `gpustackctl deploy` prompts for a model or `@PATH` native spec, selects cluster/candidate, reviews Server assessment (`plan_version: 1`), confirms apply (`deploy` menu default is cancel), waits for model + route readiness, and prints separate `access create` / `models smoke` commands. Bare `gpustackctl models` selects a deployment for status, logs, or access snippets.
- LLM agent journey: The Agent interprets user goals, runs `models resolve` (CLI does not call an LLM) and optional `models inspect --candidate-id ...`, passes the complete `candidate_id` (must not reconstruct a source or model id from `display_name`) to `deploy plan`, hands the saved plan to the caller (who owns the approval step), executes `deploy apply --confirm --wait`, issues restricted access via `access create`, and runs authorized `models smoke`.
- Script and CI journey: Uses `--no-input --output json` with `deploy plan`, `deploy apply --plan-file ... --confirm --wait`, `deploy --spec-file PATH --yes` (or exact `--model` + `--cluster-id`), and `models list` (bare non-TTY `models` fallback).
- Observation and continuation journey: `wait_timeout` or `Ctrl+C` never cancels or deletes the remote model; follow up read-only with `models status`, `models logs`, and `models wait`.

<a id="spec-cross-cutting"></a>
## 2. CLI-Wide Behavior

- Executable and globals: Installs solely as `gpustackctl` (Python `>=3.11`; no `gsctl`/`gstackctl` aliases). Globals: `--output {json,pretty,jsonl}` (`-o`), `--pretty`, `--compact`, `--no-input`, `--debug`, `--jq PATH`, `--profile`, `--organization-id`, `--version`, `--help`.
- Input precedence and security: argv > env (`GPUSTACK_URL`, `GPUSTACK_API_KEY`, `GPUSTACK_ORGANIZATION_ID`, `GPUSTACK_PROFILE`) > `~/.config/gpustackctl/config.toml` (`$XDG_CONFIG_HOME`, `0600` inside `0700`). Structured `-f` inputs accept JSON/YAML (`<= 8,000,000` bytes; Tier 1 state files require `0600`; Tier 2 specs/evals/patches/prompts allow `0644` unless secrets appear; `-f -` reads stdin explicitly). Management keys never enter `models smoke`/`benchmark` or snippets.
- JSON envelope and streaming: Standard responses return `{ok, summary, data, warnings, errors, meta}` with `meta.follow_up` (`authorization="not_granted"`). `--progress auto|plain|jsonl|quiet` (stderr) attaches to `deploy`, `deploy apply --wait`, `models wait`, `models restart`, `models rollout apply`, `models restore-verify`, and `models runtime verify`. `--output jsonl` applies to `models logs --follow` (up to `3` reconnects, `log_continuity_unknown` warning without upstream resume cursor) and `6` `--watch` lists (`schema_version: 1` events: `progress`, `start`, `log`, `reconnecting`, `warning`, `error`, `end`).
- Exit codes: `0` ok, `1` `dependency_error`/`unexpected_error`, `2` `argument_error`/`validation_error`, `3` `config_error`, `4` remote/readback/timeout errors, `5` `plan_invalid`/`plan_expired`, `6` `user_action_required`/`wait_timeout`, `130` `interrupted`.

<a id="spec-setup"></a><a id="spec-discover"></a>
## 3. Setup and Discovery

- `configure` and `config {get,list,use,clear-key,delete}` manage `0600` profiles offline (`configure --check`/`--check-tenant`, `config check [--probes]`, and `config whoami` inspect TLS/proxy, `/openapi.json`, `/v2/clusters`, and identity read-only).
- `capabilities --local [--schema] [--full-schema] [--command PATH]` inspects registered commands offline (`execution_restrictions: {}`). `capabilities --resource models --operation update [--field NAME]` reads writable `ModelUpdate` OpenAPI fields (`model_update_field_not_declared`, `capability_query_conflict`).
- `models resolve` searches Catalog (`/model-sets`) plus HF/ModelScope (`data.recommended_candidate_id` populates only on a single `high` match; `no_candidates` is valid `ok=true`). `models inspect` inspects metadata without proving fit or Server support. `models {list,catalog,pd-modes,draft-models,my-models,files,file-get,file-reset}` cover read-only discovery (`ModelFilePublic` omits `worker_name`) and failed file resets.

<a id="spec-deploy"></a>
## 4. Evaluate, Plan, and Apply

```bash
gpustackctl deploy plan --source local_path --model /data/models/Qwen3-8B --cluster-id 1 --backend vllm --save-to plan.json --no-input --output json
gpustackctl deploy apply --plan-file plan.json --confirm --wait --result-file runtime-receipt.json --no-input --output json
```

- `deploy evaluate --body-file PATH`: Submits `1..20` `model_specs` (`>20` fails with `evaluation_spec_count_exceeded`) on a positive `cluster_id` to `POST /v2/model-evaluations` (`0.01-3600s`, default `60s`, `1 MB` req / `2 MB` resp). Validates native `env` single-line maps (`evaluation_environment_unsupported`), rejects secrets/non-empty `run_command` (`evaluation_sensitive_input`), and checks OpenAPI schema for non-empty `roles` (`prefill`/`decode`/`router`). Reports `data.status` (`compatible`, `incompatible`, `partial`), `evaluation_failed`, or `evaluation_response_invalid`. Assessment results are never executable plans.
- `deploy plan`: Controller-local file visibility and aggregate VRAM no longer decide compatibility. Produces `plan_kind=deployment`, `plan_version: 1` (or `change` / `restore`), binding `cluster`, `evaluation`, `default_changes`, `reviewed_spec` (preserving `backend_parameters`, `backend_version`, `env`, `speculative_config`, raw spec fields), `backend_dependency`, `plan_id`, `plan_hash`, and TTL (`1-3600s`, default `900s`). Non-empty Catalog `gpu_filters` block with `evaluation_only_placement`. Saves `0600` plans to `--save-to` or `GPUSTACKCTL_STATE_DIR/plans/`.
- `deploy apply`: Accepts `--plan-file PATH` (`-` stdin) or `--plan-json` with `--confirm` (or `--dry-run`). Rejects tampered/expired/legacy plans (`plan_invalid`, `plan_expired`), org drift (`plan_organization_changed`), and backend drift (`backend_dependency_changed`/`unverified`) pre-request. Re-evaluates `reviewed_spec`, sends one `POST /v2/models`, runs a 10s readback (`verification.configuration`: `matched`/`mismatched`/`unknown`; `deployment_configuration_unverified` preserves created model ID without deleting or replaying), and optionally polls readiness (`--wait-timeout 300`, `--wait-interval > 0`, checking model + `roles` + pinned route ID; `wait_timeout` or `readiness_blocked` on `No suitable workers` with `resource_remediation`). Runtime causes: `model_files_downloading`, `runner_image_pull_failed`, `runtime_bind_address_unavailable`, `distributed_store_unreachable`, `runtime_label_invalid`, `runtime_readiness_not_reported`, `host_ram_exhausted`, `insufficient_vram`, `memory_pressure_unknown`.

<a id="spec-observe"></a><a id="spec-operate"></a><a id="spec-access"></a>
## 5. Observe, Tune, Operate, and Access

- Observation: `models {status,wait,logs}` accept `ID_OR_NAME`, `--id`, `--name`, or `--route` (`route_target_identity_ambiguous` lists routes). `models logs` supports `--tail`, `--offset`/`--limit`, `--grep`, `--source`, `--download-to` (`0600`), and `--follow`; rule-based `data.analysis` never treats `insufficient_evidence` as healthy or untrusted log text as commands.
- Inference and tuning: `models smoke` runs one bounded probe (`llm` -> `/v1/chat/completions`, `embedding` -> `/v1/embeddings`, `reranker` -> `/v1/rerank`, `decision` -> `/v1/systemone`; `--max-tokens <= 256`, `2 MB` resp / `256 KiB` SSE line defaults) with a restricted key. `models benchmark` runs `/v1/chat/completions` (`1..1000` requests, concurrency `1..32`, warmup `0..100`, `--trials 2..10` bound to `--snapshot-file` or `--runtime-receipt-file` + `--rollout-file`; `ttft_seconds` vs `generation_ttft_seconds`, `attribution="inconclusive"` on `truncated_samples_only`).
- Snapshots, rollouts, and recovery: `models snapshot create` saves `v3` `0600` baselines (preserving `native_anthropic_api`, neutral `roles`/`disaggregation`/`gather`, open single-line `env`, and ADR-0025 native `backend_parameters`). `models restore-plan`, `deploy apply`, `models rollout {plan,apply,status}` (serial fixed-instance replacement; `--purpose recovery` skips pre-delete inference and rejects `--api-key-file`), `models runtime {observe,verify}` (`SGLang runtime verification is not implemented`; unchecked options in `unverified_runtime_fields`), and `models restore-verify` enforce independent layered verification.
- Lifecycle and access: `models {scale,stop,restart,update,delete}` (respecting `scaling_schedule` guards, `202` stop-barrier `restart`/`delete`, `--dry-run`, `models update --wait`), `routes`, `route-targets`, `workers update --maintenance`, `clusters`, `gpu-devices`, `backends`, `model-providers`, `access {create,show}` (`scope=["inference"]`, `allowed_model_names`, category snippets, `dependency_error` single-DELETE cleanup), and `api-keys`.

<a id="spec-architecture"></a><a id="spec-status"></a><a id="spec-glossary"></a><a id="spec-appendix"></a>
## 6. Architecture, Verification, and Release Criteria

`src/gpustack_ctl/` contains `80` acyclic modules across strict layers ([ADR-0028](../adr/0028-layered-architecture-and-canonical-primitives.md)): `core` -> `clients` / `output` -> domain packages (`resources`, `models`, `deploy`, `runtime`, `inference`) -> `commands` -> `cli` (`httpx`, `jsonschema`, `truststore` only per [ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md)).

- Same-target acceptance: Deployment acceptance requires one ready target, restricted `models smoke` on that target, and cleanup of test-owned keys/models (`tests/live/test_live_smoke.py`, `scripts/run_live_smoke.sh`, `scripts/run_tuning_release_gate.sh`).
- Release criteria: Source regression (`ruff`, `pytest tests/unit -m ''`, `verify_skills.py`, `eval_agent_trajectories.py --self-test`), isolated wheel verification (`scripts/verify_wheel_install.py`), hosted CI, real-Server acceptance on the target build, and independent blind `D1-D3` + maintainer sign-off ([release checklist](../release/mvp-release-checklist.md), [validation summary](../release/validation.md)). See [CONTEXT.md](../../CONTEXT.md) for canonical glossary terms.
