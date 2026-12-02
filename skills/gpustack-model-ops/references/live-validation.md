# Live validation gates

Run these active gates only for an authorized validation task; routine deployment and observation skip live smoke scripts.

## Live smoke environment gates

Run the smallest gate matching the check under test:

```bash
GPUSTACK_LIVE_ROUTE=<ready-route> sh scripts/run_live_smoke.sh --strict --capability-check
GPUSTACK_LIVE_ROUTE=<ready-route> sh scripts/run_live_smoke.sh --strict --catalog-capability
GPUSTACK_LIVE_ROUTE=<ready-route> sh scripts/run_live_smoke.sh --strict --readiness-check
GPUSTACK_LIVE_ROUTE=<ready-route> sh scripts/run_live_smoke.sh --strict --scoped-key
sh scripts/run_live_smoke.sh --strict --modelscope-apply
sh scripts/run_live_smoke.sh --strict --server-recheck-apply
sh scripts/run_live_smoke.sh --strict --hf-apply
```

- Run `--modelscope-apply` or `--hf-apply` when the corresponding source runtime is under test; each creates and cleans up a temporary deployment, requiring both model and route ready.
- Run `--capability-check` after switching or upgrading a Server (no deployment apply), or `--catalog-capability` for read-only Catalog filtering checks.
- Scoped key verification requires `scope=["inference"]` and matching `allowed_model_names`, failing with `dependency_error` when missing; run against a discoverable route or an apply gate.
- Run `--readiness-check` before destructive Hugging Face or `local_path` apply gates; Hugging Face and `local_path` ready-state passes are supplemental gates requiring both instance and route ready before timeout.
- Set `GPUSTACK_LIVE_LOCAL_PATH_MODEL=auto` (or `/abs/path`) for `local_path` discovery; treat `model_files_downloading` timeouts as network/mirror/cache blockers.
- On `runtime_readiness_not_reported`, `runner_image_pull_failed`, `runtime_bind_address_unavailable`, or `distributed_store_unreachable`, inspect Server/Worker logs and stop without auto-rerunning `deploy apply`; on `readiness_blocked` or `scheduler_no_suitable_workers`, stop polling and report `resource_remediation`.

## Verification boundaries (`not_run`)

- Local checks (`pytest`, `ruff`, `scripts/verify_skills.py`, `scripts/verify_wheel_install.py`, `scripts/eval_agent_trajectories.py --self-test`, and OpenAPI/Pydantic schema checks) validate the CLI and local fixtures only.
- Live tuning gates (`scripts/run_tuning_release_gate.sh --live`), untested GPUStack Server versions, independent operator runs, and hosted CI remain `not_run` until explicitly executed against the target build.
