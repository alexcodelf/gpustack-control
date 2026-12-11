# Deployment MVP Release Checklist

Evaluate one identified `gpustackctl` wheel and `gpustack-model-ops` Skill pair against [the validation summary](validation.md), [the MVP specification](../specs/gpustack-cli-mvp-spec.md), and [the Server integration contract](../contracts/server-integration-contract.md). Redact all internal URLs as `<GPUSTACK_URL>`.

## Candidate Stages

Freeze source digest, wheel SHA-256, `constraints/mvp.txt`, Skill file SHA-256 hashes, and acceptance scripts before running checks. Unexecuted stages stay `not_run`; historical passes never carry over to a new artifact.

| Stage | Required candidate evidence |
| --- | --- |
| Source regression | Full `ruff check`, `ruff format --check`, `compileall`, `scripts/verify_skills.py`, `scripts/eval_agent_trajectories.py --self-test`, and `uv run pytest tests/unit -m ''` (covering `plan_version: 1`, `verification.configuration`, `deployment_configuration_unverified`, `access create`/cleanup, read deadlines, `truststore` TLS). |
| Clean wheel artifact | Build `gpustackctl-*.whl`, install with `pip install --constraint constraints/mvp.txt` in a fresh venv without `PYTHONPATH`, run `scripts/verify_wheel_install.py` and `pip check`. |
| Installed CLI loopback | Exercise installed `gpustackctl` against local HTTP (plans `.plan.json`, receipts `.apply-result.json`, POSIX signal/deadline cleanup, unknown write handoff). |
| Real Server acceptance | Run `scripts/run_live_smoke.sh --strict --readonly`, `--capability-check`, `--scoped-key`, `--isolated-writes`, `--local-path-apply` (or `scripts/run_tuning_release_gate.sh --live`) on `<GPUSTACK_URL>`, proving same-target readiness, restricted `models smoke`, and zero test-owned residuals while keeping normal deployments untouched. |
| Agent & publication | Record blind third-party `D1–D3` (`independent_blind_agent`) evaluation, host-agent `external_validation`, hosted CI pass for the commit, MIT license, and maintainer sign-off. |

## Install and Run Gate

```bash
python3 -m venv .venv-mvp
.venv-mvp/bin/python -m pip install --constraint constraints/mvp.txt ./dist/gpustackctl-0.1.0-py3-none-any.whl
.venv-mvp/bin/python -m pip check
.venv-mvp/bin/gpustackctl --help
GPUSTACK_LIVE_CLI_BIN=.venv-mvp/bin/gpustackctl GPUSTACK_RELEASE_EVIDENCE_FILE=/private/path/release.json GPUSTACK_LIVE_LOCAL_PATH_MODEL=/worker/model/path sh scripts/run_tuning_release_gate.sh --live
```

Pass `GPUSTACK_LIVE_CLI_BIN=.venv-mvp/bin/gpustackctl` so `--live` exercises the installed wheel binary; source-tree checks (`pytest`, `ruff`, `compileall`, and `scripts/verify_skills.py`) use `.venv/bin` by default or `GPUSTACK_GATE_VENV_BIN` when overridden.

## Revalidation After Any Freeze

| Change | Required revalidation |
| --- | --- |
| Code, dependencies, or deployment rules | New wheel identity, full source tests, clean install check, affected live gates |
| Skill commands, authority, or output rules | New Skill SHA-256, doc contract tests, `verify_skills.py`, affected Agent trials |
| Prose-only doc edits | Record diff and hashes; run doc contract checks and `verify_skills.py` |
| Acceptance script changes | Validate verifier independently without rewriting old raw evidence |

The current `81`-command surface removes locally blocked stubs (`execution_restrictions: {}`) and keeps cluster/Worker destruction in the GPUStack Web UI or IaC. Bounded synchronous reads require a POSIX main thread (`signal.SIGALRM`).
