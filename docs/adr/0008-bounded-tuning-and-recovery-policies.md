# Bounded tuning, recovery policies, and effect-scoped verification

The historical tuning-session accounting proposal below is retired under [ADR-0013](0013-agent-led-tuning-and-cli-primitives.md); neither tuning command is shipped.

> Historical scope: session execution and policy clauses below were superseded by removal of the unshipped experiment command under [ADR-0013](0013-agent-led-tuning-and-cli-primitives.md). Independent recovery, effect-scoped runtime verification and bounded measurement remain. This record does not advertise a compatibility executor.

A tuning run must be able to recover when a candidate never becomes healthy. It
must also distinguish persisted settings from effective runtime settings without
restarting a healthy engine merely to produce a success flag. The user approved
revising the design and implementing the following slices on 2026-09-20.

## Workflow

Keep the existing independent CLI commands. Inspect and save the baseline before
writing a candidate. Review a new plan, apply it once, establish its runtime
activation, measure a fixed workload, and decide whether to keep or restore it.
A failed candidate stops further experiments, not an explicitly authorized recovery.
Unknown writes must first be reconciled; recovery is not permission to resend them.

Normal replacement and incident recovery use the SAME rollout journal and executor.
Normal replacement retains healthy-old-set and restricted-smoke preflight. Recovery
requires a restore plan, its successful configuration receipt, and the complete
source snapshot. It may replace a fixed, attributable unhealthy set without asking
the broken route to serve a successful inference first. Management credentials
still authorize deletion. Restricted inference credentials are used only in the
subsequent verification; lack of them leaves inference unverified, not falsely
successful and not an obstacle to authorized physical recovery.

## CLI contract and compatibility

Add `models rollout-plan --purpose recovery --snapshot BASELINE` to the existing
plan command; `update` remains the default. Purpose is saved in a versioned record,
not switched on resume. Recovery always requires `--allow-downtime` on execution,
even with multiple replicas. Do not add `--force`, a skip-identity flag, or an
unrestricted deletion shortcut. Version 1 records retain their original update
semantics; new records carry explicit purpose and recovery provenance.

A recovery plan cannot widen the old instance set, change replicas, recreate a
model, repair missing identities, or invent capacity. Missing/extra instances,
unknown generations, unsupported runtime settings, configuration/route drift, and
an unassigned instance remain explicit blockers in the first slice. Previously
completed replacements must remain healthy; remaining reviewed old instances may
be unhealthy. Wait for each new replacement before advancing, not for all the
still-unrecovered old instances to become healthy. Accepted or uncertain deletions
are observation-only on resume.

Preserve `--output json`, the existing envelope and exit codes, `--pretty`, and
stderr progress. `--status` has no inference or remote mutation. Help and failures
explain the next command and remaining verification; successful deletion is never
reported as `restore_success`. Do not rename established commands just to mimic a
different tool's hierarchy.

## Verification policy

A shared, versioned effect assessment separates no-op, reviewed provenance-only
metadata, replica reconciliation, engine activation, and unknown effects.
Recompute it from validated before/after configuration; never trust a caller's
boolean restart flag. Only the known `gpustack_control_*` provenance keys qualify
as metadata-only. `meta.max_model_len` is not assumed harmless.

Engine-changing plans continue to require a completed, correlated rollout.
A no-op or proven metadata-only operation may instead verify the current generation
using fresh startup evidence before and after a restricted smoke. Configuration
hash equality alone is insufficient. No logs or ambiguous/mismatched runtime
records remain unknown/mismatched; verification never restarts to obtain evidence.
Replica reconciliation and unsupported effects remain conservative until their own
behavioral slice is tested. Report configuration, replacement, effective runtime,
inference and performance independently. Runtime proof has a declared backend scope,
not a claim to know every default or to cryptographically attest a process.

The subsequent session and trial slices are now implemented for the limited scope
and process-lifetime contract documented in [ADR-0009](0009-session-execution-and-attributable-trials.md).
The design below remains the rationale; tested implementation and live status are
recorded separately in tasks 15–17.

## Optional session execution (subsequent slice)

Keep `tuning-session create/show/reserve/record` compatible as accounting. Its
presence is not an enforcement claim. Add session-bound execution only as a
separate tested public path: one exact operation and a stable operation ID, not an
arbitrary shell command or autonomous search loop. The CLI validates baseline
artifact contents and identities, reserves maximum request/time cost, persists
intent, invokes existing apply/rollout/inference operations, then settles known
results. No LLM is called inside CLI. Standalone maintenance commands remain usable
without a session and are explicitly outside the session's accounting guarantee.

Reservations distinguish reserved, known spent, and unknown remote consumption.
They include warmup/preflight/smoke and reserve a separate recovery allowance before
candidate writes. Unknown outcome does not refund budget or schedule another write.
Use bounded private-file reads, nonblocking locks, fsync before effect, atomic
replacement plus directory fsync, schema validation, and explicit resume/reconcile.
A file lock is local, not a distributed lease. GPU-seconds are observed or explicitly
estimated, never invented server quotas. Approval, background scheduling, and
cross-client admission stay outside the CLI.

## Candidate measurements (subsequent slice)

Admission checks that the current starting configuration matches the reviewed plan.
Performance comparison permits exactly the declared candidate differences. These
are different contracts. Start with one model, one unambiguous target, effective
runtime/generation evidence around each trial, fixed dataset/generation options,
repeat trials, cache/warmup policy and predeclared regression thresholds. Do not
upgrade `route_only` attribution by changing a label. Keep inconclusive evidence
inconclusive; no distributed load generator or general optimization controller.

## Architecture and delivery

The existing adapter owns HTTP; the rollout module owns intent and replacement;
a pure effect policy owns verification requirements; the verifier owns fresh
runtime evidence. The optional session module will own operation admission and
budgets, reusing those modules instead of duplicating them. Public CLI-to-HTTP is
the agreed behavioral test seam. Real subprocess tests complement transport fakes;
assert exact remote mutation counts for the no-resend contract.

Delivery order: (13) failed-candidate recovery; (14) effect-scoped verification;
(15) bounded session execution; (16) attributable repeated measurements; (17)
CLI-only integrated release evidence. Each has separate design, implementation,
local validation and live validation status in the task tracker. Record limitations
before declaring a slice complete. Never infer current live status from old reports.

This decision narrows ADR-0003's prohibition to autonomous policy/control planes,
not deterministic bounded steps. It supersedes ADR-0007's universal healthy/smoke
precondition for recovery and its universal replacement requirement for no-op and
proven provenance-only changes. All identity, unknown-write, byte/time and credential
boundaries in earlier decisions remain in force.

## Community references and deliberate differences

Reviewed on 2026-09-20:

- [CLI Guidelines](https://clig.dev/): composability, discoverability, explicit dangerous actions, stable output and failure handling. Keep this CLI's existing JSON error envelope; do not silently move its machine errors to another stream.
- [Terraform plan](https://developer.hashicorp.com/terraform/cli/commands/plan): a saved reviewable plan and explicit replacement of degraded resources. Do not copy state ownership, conditional-write guarantees or exit-code meanings that GPUStack lacks.
- [kubectl rollout status](https://kubernetes.io/docs/reference/kubectl/generated/kubectl_rollout/kubectl_rollout_status/): pin an intended revision rather than silently follow an unrelated one. Here exact instance generations and configuration evidence provide the pin.
- [kubectl rollout undo](https://kubernetes.io/docs/reference/kubectl/generated/kubectl_rollout/kubectl_rollout_undo/): explicit recovery operation distinct from status. Here recovery is freshly planned from a validated snapshot, not server revision history.
- [GitHub CLI formatting](https://cli.github.com/manual/gh_help_formatting): machine output is a supported interface, not terminal text scraping. Do not add jq/template flags solely for parity.
- [GPUStack deployment management](https://docs.gpustack.ai/latest/user-guide/model-deployment-management/): saved model settings require instance replacement to affect existing runtimes.
- [codebase-design](https://github.com/mattpocock/skills/blob/main/skills/engineering/codebase-design/SKILL.md) and [tdd](https://github.com/mattpocock/skills/blob/main/skills/engineering/tdd/SKILL.md): concentrate behavior behind a small tested interface and implement vertical slices. Project rules prohibit sub-agents.
