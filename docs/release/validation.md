# Validation and Evidence Scope

Implementation, local regression, hosted CI, and live Server acceptance are tracked separately. Every recorded pass below is historical evidence for its named commit or wheel, not a pass for the current build. Follow the [release checklist](mvp-release-checklist.md) when certifying a new build.

## Recorded Local and CI Evidence (Historical)

- 2026-11-30 (`7fd0737` / `41fa413`, `v2.3.1` era, superseded): Recorded on the prior `148`-file `src/gpustack_ctl/` layout (`81` commands across `17` groups, `79` pretty renderers, `22` `--dry-run`, `7` JSONL streaming, `10` `--sort-by`). Passed `ruff`, `scripts/verify_skills.py` (`16` files, `max_hop_depth: 1`), `scripts/eval_agent_trajectories.py --self-test` (`4/4` pass, `3/3` violations caught, `independent_certification=false`), isolated cold-start author trials, `npx skills@1.7.4` copy install + Codex `0.169.1` / Pi `1.5.0` discovery (Claude Code `2.1.317` discovered `/gpustack-model-ops` while live model turn hit local proxy 502/503; Cursor `not_run`), `pytest tests/unit -m ''` (`5651` / `5655` tests passed against `gpustack==2.3.1`), isolated Python `3.12.12` wheel verification (`gpustackctl-0.1.0-py3-none-any.whl`, SHA-256 `83b242e8aa1262257c59846f49ecccbf4240cad52176c07f1f1746df7770916a`, `httpx==0.28.1`, `jsonschema==4.26.0`, `truststore==0.10.4`), and hosted GitHub Actions CI (`9/9` jobs on runs `46333210528` to `46421047432`).
- 2026-11-21 (`9d8e9d9`, `v2.3.0` era, superseded): Passed `4907` unit tests (`4743` fast + `164` slow) and `209` isolated CLI wheel tests.
- 2026-10-31 (`v2.3.0` 72-command ledger, superseded): Recorded `170` CLI calls (`58` passed, `1` HF download timeout, `1` blocked, `2` partial, `10` not run).

## Recorded Live Server Scope (Historical)

On `2026-11-30`, commits `7fd0737` and `41fa413` ran against `<GPUSTACK_URL>` (GPUStack Server `v2.3.1`, `git_commit: 458030e`, `cluster_id=1`, CUDA worker `DELLWorkstation235` with `RTX PRO 6000 Blackwell`, NPU worker `worker-npu` with 8x `910B3`):

- Tier 1 and Tier 2: `scripts/run_live_smoke.sh --strict --readonly` (`4/4`), `--capability-check` (`6/6`), `--scoped-key` (`1/1`), `--isolated-writes` (`1/1`), `tests/live/test_v231_live_e2e.py` (`12` passed, `2` skipped), and `route-targets update` `--max-running-requests` / `--clear-max-running-requests`.
- Tier 3 GPU window (`DELLWorkstation235`): Empty-node `workers update --maintenance enabled/disabled`, `--local-path-apply` (`335.68s`), `sh scripts/run_tuning_release_gate.sh --live` (`923.79s`, `exit 0`), `--hf-apply` (`348.1s`), `--modelscope-apply` (`360.73s`) on `Qwen/Qwen2.5-0.5B-Instruct`, and a direct-CLI `local_path`/vLLM tuning, attributed `models benchmark --trials 2`, rollout, `runtime verify`, `restore-plan`/`restore-verify`, `models update`, `models restart`, and `models delete` lifecycle with existing deployment `id=30` restored and zero drift.

## Open Gates (`not_run`)

- Current consolidated `80`-module `src/` build: fresh wheel build, hosted CI, and live Server re-acceptance stay unexecuted until tagged and verified.
- Unexecuted live surfaces: `models file-reset`, non-LLM `models smoke`, Catalog `deploy apply`, Ascend NPU model execution, multi-worker distributed PD instances, and Linux client live runs.
- Independent verification and ownership: Independent blind `D1-D3` (`independent_blind_agent`, `#6`), remaining host-agent `external_validation` (Claude Code live turn, Cursor, third-party hosts), and official maintainer/release-tag sign-off (`#43`). See the [upstream support matrix](../contracts/upstream-support-matrix.md).
