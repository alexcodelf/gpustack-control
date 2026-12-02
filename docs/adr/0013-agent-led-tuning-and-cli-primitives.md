# Agent-led tuning and deterministic CLI operations

Users choose a business goal and authorize a target and bounded work. An Agent, guided by the runtime Skill, researches the selected backend/build, proposes candidates, schedules measurements and explains whether to retain a configuration. The CLI executes exact operations and reports evidence. This boundary takes precedence over the earlier proposal to expand a dual-backend optimizer inside `models experiment`.

## Responsibilities

Keep plan/apply, identity and drift checks, explicit instance replacement, private artifacts, bounded inference, deterministic statistics and runtime evidence in the CLI. These are useful without an Agent. A deterministic multi-step operation such as rollout remains appropriate when it owns a fixed target and explicit effect; a thin CLI need not be a raw HTTP wrapper.

Do not add parameter-search loops, adoption policies, model-quality judgments, branded performance rankings or a second tuning coordinator. Backend adapters may interpret supported native configuration and collect version-scoped evidence; they must not select optimization goals. Unknown observations remain unknown, and Agent interpretation cannot become a verified CLI fact.

The `throughput` planning preference can select an upstream Catalog mode and rank declared resource capacity. Without that source evidence it uses the existing compatibility default rather than assuming SGLang is faster. Explicit backend selection remains authoritative. This does not assert that vLLM is faster or change an already saved plan.

[ADR-0017](0017-server-authoritative-deployment-evaluation.md) supersedes the preceding local-ranking/default policy. New-deployment plan/apply/launch now use Server assessment and exact reviewed inputs rather than local ranking. User/Catalog selection and the execution protections in this ADR remain; new artifact and real-server evidence are recorded separately.

## Remove the unshipped experiment command

The user confirmed that `models experiment` was introduced in this change set and needs no compatibility layer. Remove its registration, six actions, coordinator, cumulative budgets, policy constraints, process supervisor, session store and business recommendations. Do not add aliases, a replacement executable or a read-only legacy loader. The equally unshipped `models tuning-session` ledger is also removed; its goals, candidate admission helpers and cumulative notes do not belong to the CLI.

Retain bounded benchmark, complete sample accounting, runtime evidence binding, snapshot/plan/apply, rollout journals and restoration verification. Shared input protection belongs to verification and measurement, not to a deleted session store. The existing `skills/gpustack-model-ops/references/tuning.md` composes these operations; no coordinator is moved into a Skill script.

Historical evidence files remain unchanged as records of tests, not executable workflows. An outstanding write requires fresh target observations and the original native receipt/journal before any further action. Removal neither resolves unknown outcomes nor authorizes replay.

## Enforcement is not a prompt

CLI commands retain their per-invocation time, request, concurrency and effect bounds. Agent notes record goals, evidence references, attempted operations and known/unknown consumption, but are not an enforceable cross-call quota. A hard cumulative budget requires a deterministic executor that mediates every relevant call, or an applicable server-side quota. This project does not assume the Agent host has one and will not build another platform to supply it.

Until that enforcement exists, use supervised work with explicit bounded operations. Removing the command does not expand a user's existing limits or settle unknown consumption. Further execution requires sufficient explicit authorization; Agent notes are not a quota or a proof of recovery.

## Narrow delivery scope

Task 18 now uses the same-target generation/cleanup acceptance module. New-build real-server acceptance remains unverified. Task 19's session-budget implementation is cancelled because that executor is removed; it is not recorded as a bug fix or successful acceptance. Its general safety rule remains: a new no-op plan does not prove that previous engine changes were activated. Independent runtime verification and original rollout journals continue to enforce the corresponding evidence requirements.

SGLang runtime verification and broader snapshot replay policies are still limited by current implementation. Do not claim parity or turn unsupported operations into an unchecked raw update. Add only the adapters necessary for accurate execution and observation, with explicit version and test scope.

## Validation

Exercise backend selection through the public CLI: preference alone cannot select a brand as a performance winner; explicit vLLM/SGLang and upstream Catalog choices remain usable. Check that the removed actions fail at argument parsing without touching historical files, and that capability output no longer lists them. Exercise independent measurement, private input guards, unknown-deletion observation and configuration restoration through real CLI subprocesses. Keep local tests, real-server evidence and deployment acceptance separate.

References consulted on 2026-09-20: [CLI composability](https://clig.dev/#simple-parts-that-work-together), [grilling](https://github.com/mattpocock/skills/blob/main/skills/productivity/grilling/SKILL.md), and [TDD](https://github.com/mattpocock/skills/blob/main/skills/engineering/tdd/SKILL.md).
