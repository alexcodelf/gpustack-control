# Preserve recovery obligations across replacement plans

> Superseded: Task 19 is cancelled after removal of the unshipped experiment executor and its compatibility layer under [ADR-0013](0013-agent-led-tuning-and-cli-primitives.md). The proposal below records historical reasoning, not an implemented fix or a current command contract. Independent runtime verification and original rollout journals remain required; unknown outcomes are not erased.

A no-op plan describes the next configuration write; it does not prove that a previous engine-changing operation has been activated or repaired. The user selected deepening the Restoration module after deployment acceptance on 2026-09-20. The module will derive remaining recovery work from correlated operation history and observation evidence, instead of treating the newest `active_apply` as the entire recovery context.

The observed failure is a candidate running at 131072, a restore PUT saving 262144 with a lost response, and a subsequent no-op plan. Replacing `active_apply` reduces protected time from 140 to 40 seconds even though the engine still uses 131072. Final runtime verification correctly rejects success; the defect is loss of protection for the remaining activation work.

We considered a mutable `restart_required` flag, a new recovery coordinator with its own journal, and a shared history-derived assessment. Choose the assessment, implemented within the existing experiment requirements module. A flag can become stale, while a coordinator duplicates execution and persistence rules. `run`, `reconcile`, `resume` and historical summaries should consume the same assessment. Existing rollout and verification modules continue to perform remote operations and collect observations.

Recovery obligations are scoped to a baseline and deployment identity. Replanning, control-plane equality and changing `active_apply` cannot discharge an obligation. Correlated execution evidence may complete a physical step; fresh bound runtime evidence may prove no replacement is needed; inference validation remains separate. Repeated plans for the same unsatisfied work do not multiply the minimum reservation. Unknown remote consumption remains in the original accounting bucket even after physical recovery is verified.

Keep the session format and older policy contracts readable without inventing historical evidence or a new mutable state machine. Missing chronology or ambiguous references are unknown, never proof that repair is complete. This refines ADR-0008 and ADR-0010: effect-scoped no-op verification remains valid, but effect classification alone cannot erase work inherited from an earlier operation.

[ADR-0013](0013-agent-led-tuning-and-cli-primitives.md) places new tuning decisions
with the Agent and freezes CLI optimizer expansion. This remains a compatibility
correctness repair for outstanding work, not a new experiment platform. Removing
a command later must not erase unresolved writes or the ability to complete repair.

Task 19's session-budget implementation is no longer planned. The historical 140-to-40-second protection defect belonged to the removed executor; cancellation is not a successful repair. The general no-op/runtime-equality distinction remains in the [independent recovery design](../specs/deployment-acceptance-and-recovery-design.md#cross-plan-recovery).