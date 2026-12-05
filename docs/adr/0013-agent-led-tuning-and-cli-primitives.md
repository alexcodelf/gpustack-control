# ADR-0013: Agent-led tuning and deterministic CLI operations

Users set goals and authorize targets and bounds. An Agent, guided by [tuning.md](../../skills/gpustack-model-ops/references/tuning.md), researches the backend/build, proposes candidates, sequences measurements, and decides whether to keep a change. The CLI executes deterministic operations and reports verifiable facts.

## Decisions

- Keep `deploy plan`/`apply`, identity and drift checks, fixed-instance `models rollout`, `0600` artifacts, bounded `models smoke`/`benchmark`, statistics, and runtime evidence in `gpustackctl`. Never add parameter-search loops, adoption policies, quality rankings, or a tuning coordinator.
- Under `ADR-0017` (see [ADR index](README.md)), new-deployment planning uses `POST /v2/model-evaluations` and explicit reviewed inputs, dropping local capacity ranking and backend preference heuristics.
- Remove the unshipped `models experiment` and `models tuning-session` commands (along with their coordinator, cumulative session ledger, and compatibility shims) permanently.
- Bound single invocations via CLI flags (`--timeout`, `--max-duration`, `--trials`). Agent notes record intent and outcomes without enforcing a cross-call quota; unattended multi-step tuning needing a hard cumulative limit requires an external deterministic executor or Server-side quota.
- Keep scope limits explicit: SGLang runtime startup verification stays unimplemented (`unverified_runtime_fields` records unchecked options), and a `no_changes` plan never proves earlier runtime changes took effect.

## Validation

Verify via CLI unit and subprocess checks that removed experiment commands fail parser validation (`argument_error`), `capabilities` omits them, preference flags never pick a backend brand as a performance winner, and `snapshot`/`restore-plan`/`rollout`/`runtime verify` preserve independent evidence chains.
