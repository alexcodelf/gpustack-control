# Experiment continuation and business outcomes

> Superseded in part by [ADR-0013](0013-agent-led-tuning-and-cli-primitives.md): experiment policies, business recommendations and cumulative recovery budgets were removed with the unshipped command. Independent `trials-v2` sample validity and observation-only rollout restrictions remain implemented. The session-specific text below is a historical design, not a compatibility contract.

Users need to distinguish an operation that could not start, a measurement that completed with failures, and a deployment that actually requires repair. Keep the existing commands, explicit confirmation and runtime evidence binding. Do not add automatic retries or a second orchestration engine.

## Continue from observed effects

Persist apply intent before work, and record `write_started` immediately before dispatching the native apply command. A failed read-only preflight invalidates the baseline without installing an unexecuted candidate as `active_apply`. A new baseline operation reads the original snapshot's current state again; an old ID still returns its historical result.

A known credential failure in candidate measurement may be followed by a new read-only measurement. The original result must identify authentication failure with known consumption and stable runtime evidence. Missing results, unobserved writes and runtime/configuration drift still block this path. The new measurement rechecks the target before inference.

For rollout continuation, derive remaining work from the validated journal. With no pending deletion, admit zero inference requests and pass `--observation-only` to the native command. The executor rechecks this restriction under the journal lock and refuses any pending mutation. A changed journal cannot turn a zero-request admission into a new write. History retains the admission snapshot for budget validation; old records keep their former maximum costs.

## Separate measurement validity and objectives

Plain benchmark and strict `trials-v1` retain their contracts. Explicit `--allow-sample-failures` selects `trials-v2`: `measurement_valid` describes complete, correctly attributed observations, while `trial_success` still means all requests succeeded. Known failed samples are retained and counted. Authentication, cancellation, incomplete request coverage, unknown consumption and runtime drift still stop execution. Warmup must complete successfully.

Policy v3 opts session-bound measurements into this contract. A completed valid measurement is a successful operation even when it misses the candidate's objective. Success rate uses pooled request counts, not the median of per-trial percentages. Latency statistics explicitly describe successful requests; they never hide failure counts. Comparison reports validity, observed objectives and a non-executing recommendation. Uncontrolled cache/background load keeps the performance conclusion inconclusive, and no result automatically adopts or restores a candidate.

## Business constraints and recovery planning

Policy v3 explicitly declares minimum context tokens and whether reviewed tool-calling settings must be preserved. Candidate admission checks the complete target configuration against those constraints before writing. These are configuration constraints, not proof of long-context quality or functional tool-call correctness. Unknown or unsupported constraints are rejected rather than silently skipped.

The policy also declares apply, rollout, verification and reconciliation time allowances. Their sum must fit the protected recovery reserve. Each explicit command still selects its timeout, but a recovery apply or rollout reservation must leave the allowance for following activation/verification steps. Optional observation cannot consume that remaining repair allowance. An uncertain restore retains activation funding; control-plane equality alone does not establish engine activation. These local execution budgets neither reserve GPU resources nor guarantee recovery within a chosen duration.

V1/v2 policy and session files remain readable without rewriting. New policy fields require version 3. Observing an existing speculative configuration does not authorize changing it: session initialization rejects an unsupported adjustable field before spending baseline requests.

## Selected cross-plan refinement

[ADR-0012](0012-recovery-obligations-survive-replanning.md) records a pending repair to
this protection: a replacement no-op plan must not erase activation work inherited
from earlier operations. A shared history-derived assessment is selected instead of
a second journal or mutable restart flag. The accepted direction is not yet implemented;
task 19 supplies the compound CLI regression and validation.

## Historical state summary

Derive a summary for `show` and operation results from linked records: last verified deployment state and time, unresolved mutations, retained unknown allowance, and the next safe action. Do not persist another mutable state machine or query the server from `show`. A restored deployment and historical unknown consumption may coexist.

## Validation

Exercise public CLI commands against local HTTP services. Include preflight-only rejection, known authentication failure, unknown response refusal, observation-only resume without inference budget/key, changed-journal refusal, mixed outcomes, malformed evidence, incompatible constraints and protected recovery allowances. Historical live evidence is not a new acceptance run for these changes.

References consulted on 2026-09-20:
- [kubectl rollout status](https://kubernetes.io/docs/reference/kubectl/generated/kubectl_rollout/kubectl_rollout_status/): stopping observation does not undo a deployment.
- [mattpocock TDD](https://github.com/mattpocock/skills/blob/main/skills/engineering/tdd/SKILL.md): test behavior through public interfaces in small implementation slices.
