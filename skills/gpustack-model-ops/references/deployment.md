# Plan, Apply, and Diagnose a Deployment

Use this guide under [SKILL.md](../SKILL.md) for `plan_version: 1` deployments (`plan_kind=deployment`), hardware/network assessment, and startup diagnosis.

## 1. Scope, Network Paths, and TLS

- Separate Agent host (public docs/hubs), Server (assessment and APIs), and Worker (weight pulls and runner images) paths; keep unobserved private artifact access `unknown`. Never copy parameter sets from another accelerator or engine build; `models resolve`/`inspect` never prove Worker visibility or GPU memory fit (summed free card memory never proves fit).
- Management (`/v2`) and inference (`/v1`) verify TLS via `truststore` (`SSL_CERT_FILE`/`SSL_CERT_DIR`; unreadable paths fail with `tls_ca_invalid`, exit `3`); literal IPs bypass proxy variables.
- Prefer single replicas per card before TP/PP/EP; cross-worker placement requires verified Worker-to-Worker networking.

## 2. Evaluate and Plan (`deploy evaluate`, `deploy plan`)

```bash
gpustackctl deploy plan --source huggingface --model Qwen/Qwen3-8B \
  --cluster-id 1 --backend vllm --save-to /tmp/confirmed-plan.json --no-input --output json
gpustackctl deploy plan --spec-file spec.json --cluster-id 1 --save-to plan.json --no-input --output json
```

- `deploy evaluate --body-file PATH` assesses `1..20` `model_specs` with a positive `cluster_id` in each spec or the JSON request body via `POST /v2/model-evaluations` without reserving capacity or creating models (`data.status`: `compatible`, `incompatible`, `partial`).
- Pass an exact `candidate_id` from `models resolve`, explicit `--source` + model ref, or JSON/YAML `--spec-file` (do not mix `--spec-file` with `--source`/`--candidate-id`/Catalog flags). Require positive `--cluster-id`; `--name` cannot be blank; `--plan-ttl` is `1..86400` seconds (default `900s`). `local_path` requires an absolute Worker-visible path and is never an automatic fallback for HF/ModelScope failures.
- Read `data.plan_id`, `data.plan_hash`, `data.status`, `data.evaluation`, `data.default_changes`, `data.reviewed_spec`, `data.cluster`, `data.blockers`, and `data.backend_dependency` (`meta.plan_file` stores `0600` path when `--save-to` is omitted). Existing-model change plans (`--model-id` or `--baseline-snapshot`) accept `-f`/`--change-file`/`--change-json` or incremental edits (`--set-backend-parameter`, `--remove-backend-parameter` accepting `--flag` or `--flag=VALUE`, `--set-env`, `--unset-env`; cannot mix with new-deployment options or duplicate collection keys), with `ALLOWED_CHANGE_FIELDS` covering `run_command` (a single-line `shlex`-tokenizable syntax and secret check up to `4096` chars allowing placeholders like `{{port}}` and rejecting newlines, control chars, shell chaining/redirection operators, or redacted/inline credentials — this is not a shell sandbox boundary; terminal stdout projects non-empty `run_command` as `{present, length, sha256}` while `0600` local plan and snapshot records retain the raw string), `distributed_inference_across_workers`, `env`, `image_name`, `extended_kv_cache`, and `lora_list`. Non-empty Catalog `gpu_filters` block with `evaluation_only_placement`. Single-line `env` entries (`GPUSTACK_MODEL_RAM_CLAIM`, `GPUSTACK_MODEL_VRAM_CLAIM`) pass through `deploy evaluate`, while credentials, sensitive URLs, and non-empty `run_command` fail new-deployment evaluation (`evaluation_sensitive_input`). Non-empty `roles` accept `prefill`, `decode`, `router`. To re-evaluate a blocked plan, pipe its `data.evaluation.request` JSON into `deploy evaluate -f -`.

## 3. Confirm, Apply, and Verify (`deploy apply`, `deploy`)

```bash
gpustackctl deploy apply --plan-file /tmp/confirmed-plan.json --confirm --wait \
  --result-file /tmp/apply-result.json --no-input --output json
```

- `deploy apply` takes `--confirm` (or `--yes`) plus `--plan-file PATH` (`-` stdin) or `--plan-json` (add `--dry-run` to preview without creating). It validates `plan_version`, `plan_hash` (`plan_expired`/`plan_hash_mismatch`, `unsupported_plan_version`), TTL, Server URL, organization (`plan_organization_changed`), and `backend_dependency` (`backend_dependency_changed`/`unverified`), re-evaluates `reviewed_spec`, and sends one `POST /v2/models`. Never edit a saved plan or hash, and never automatically retry `deploy apply`.
- Read `data.server_evaluation`, `data.model`, `data.verification`, `data.route`, `data.wait`, and `data.progress`. Saved plan files retain `source_plan_file` in error and timeout receipts as well as success receipts, and restore plans emit `models rollout plan --purpose recovery` and `models restore-verify` in `next_actions`. A 10s readback checks persisted fields (`verification.configuration`: `matched`, `mismatched`, `unknown`), returning `deployment_configuration_unverified` on mismatch while keeping the created model ID. On `write_outcome_unknown`, preserve the plan/receipt and run read-only `models status`/`logs` before deciding next steps.
- TTY `gpustackctl deploy` prompts interactively (`Choose an action [3 cancel]`: `1` apply, `2` reassess, `3` cancel) without creating API keys. Under `--no-input` or non-TTY stdin, bare `deploy` fails with `user_action_required`, whereas headless `deploy --spec-file PATH` (or `-`, always headless) or exact `deploy --model REF --cluster-id ID` requires `--yes`/`--confirm` (or `--dry-run`) and rejects fuzzy/multi-candidate matches.

## 4. Readiness Wait and Diagnosis

`--wait-timeout` defaults to `300s` (`--wait-interval` defaults to `2s`, `> 0` to avoid busy-poll; `--progress` defaults to `auto`, writing throttled `plain` progress on non-TTY/JSON `stderr` across `11` wait-capable commands including `models stop --wait` and `models scale --wait`, or pass `jsonl`/`quiet`). Wait checks model readiness (including all `roles`) and pinned target route (`route_lookup_observed=false` fails with `wait_timeout`; active `scaling_schedule` with `0` replicas stops with `scheduled_replicas_zero`), aggregates numeric `instances[].download_progress` (`min`) when model-level `download_progress` is null, and runs one bounded `--previous` log fallback plus `/v2/workers/{id}` summary on `restart_count > 0` timeouts. Inspect stalled targets with `models status` and `models logs --tail 300`:

| Code / symptom | Meaning and next observation |
| --- | --- |
| `model_files_downloading` | Weights downloading; wait within bounds, check Worker mirror, credentials, and disk. |
| `runner_image_pull_failed` | Runner image pull failed (`manifest unknown`, `ErrImagePull`, `ImagePullBackOff`, `failed to resolve reference`); check Worker registry reachability, tag, credentials, and disk. |
| `runtime_hardware_incompatible` | CUDA/driver/PTX/`sm_*`, `NCCL`, or `/dev/shm` failure; check Worker GPU driver, runtime image CUDA build, and shared memory. |
| `insufficient_vram` | Genuine GPU/NPU/HBM out-of-memory error (preventive `avoid CUDA OOM` log advice is excluded); reduce length/concurrency or resize target. |
| `runtime_bind_address_unavailable` | Bind address unusable in Runner container network namespace; check Worker advertised IP and networking. |
| `distributed_store_unreachable` | TCPStore / rendezvous unreachable; check Worker-to-Worker connectivity and rendezvous ports. |
| `runtime_label_invalid` | Workload label rejected by Server; replan with a valid base model name. |
| `runtime_readiness_not_reported` | Startup log shows `Started model instance`, Server did not mark ready; compare startup logs, health path, instance state, and route target. |
| `readiness_blocked` (`No suitable workers`) | Insufficient capacity; read `resource_remediation` (`automatic_stop=false`), confirm any stop separately, then request a new Server assessment (`replan`, never reuse old plan). |

These diagnostics reflect Server/Worker paths and do not mean the CLI `GPUSTACK_URL` is misconfigured.
