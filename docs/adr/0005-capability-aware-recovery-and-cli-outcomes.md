# Capability-aware recovery and explicit CLI outcomes

A user saves a deployment snapshot, reviews a new restore plan, applies it once,
and verifies the result. Live testing showed two gaps in that workflow: absent
version-gated fields prevented otherwise valid snapshots from being restorable,
and the evidence verifier was inaccessible through the CLI. Benchmark also returned
success when authentication had stopped the run before useful measurements.

## Workflow and interaction

Keep planning, mutation and verification separate. `models restore` remains a
read-only plan operation; `deploy apply --confirm` remains the sole confirmed
mutation path. `models restore-verify --plan-file PLAN --apply-result-file RECEIPT`
performs fresh control-plane reads, readiness and one restricted inference request.
It never applies a plan, creates a key, pauses another model or introduces approval
or release orchestration. The CLI consumes JSON artifacts, not natural-language
intent; a Skill chooses and invokes these existing commands.

Raw plans and successful CLI envelopes are accepted, including the `data.plan`
shape from `models restore`. The verifier correlates a successful receipt before
using its evidence. Files and inference-key stdin have separate roles. Expiry
limits authorization for a new mutation; it does not prevent observation of an
already applied plan. An uncorrelated, incomplete or stale-state receipt cannot
become success by ignoring its expiry.

The snapshot's route ID remains pinned during restore planning, waiting and smoke.
A model may have multiple routes; an unrelated ready route or a same-name fallback
with a different ID cannot satisfy this verification. Configuration or identity
movement between the two planning observations requires a fresh plan.

## Schema evidence boundary

`configuration_schema` owns recognition of the three GPUStack model schemas and
local reference/composition resolution. It produces deterministic, server-scoped
field-set evidence with an integrity fingerprint. It never uses a server-version
string as a substitute for actual evidence, follows external schema URLs, or
infers null from an omitted field.

Only the CLI's already known version-gated fields may be classified not applicable,
and only when absent from ModelCreate, ModelUpdate and ModelPublic together. A
partial/ambiguous schema, unreadable OpenAPI, observed/schema contradiction or
unknown server-writable field cannot authorize complete restoration. Capability
proof affects comparison only; field validation and sparse update construction
retain their existing write boundary.

`configuration_identity` remains the pure policy/projection and comparison layer.
Snapshot creation, change planning, apply readback, benchmark observations and
restoration verification consume its decisions. Apply and verification refresh
schema evidence instead of trusting a saved fingerprint. A changed field contract
requires fresh planning, not a silent migration. These sequential observations do
not provide server-side compare-and-swap or an atomic lock.

Snapshot v2 and schema-aware revision v2 separate not-applicable fields, known
empty external settings, preserved presentation fields and genuine missing values.
Legacy v1 records remain readable without synthesizing new capability evidence.
`restoration_assessment` supplies stable blocker reasons and actions for both JSON
and pretty output. Unsafe backend parameters and external secrets/configuration
remain blocked; adding a policy is a reviewed code change, not a force flag.

## Reports and exit status

`benchmark_success` covers every planned measurement and warmup; `run_status`
describes succeeded, partial, failed or aborted execution. Authentication/cleanup
aborts and all-failed measurements exit 4. Total-budget or user cancellation exits
6. A completed mixed-result report returns 0 with a warning unless
`--require-success` requests an all-samples gate. No mode retries submitted work.

A CLI error may carry already observed `data` and `warnings` separately from error
details. The benchmark saves its requested result file before returning a failed
outcome, so CI has both a truthful exit status and the diagnostic measurements.
There is no global success override based on whether a report file exists.

## Verification and limits

Tests cover unknown/old/new schema shapes, local references and ambiguous unions,
capability drift before writes, private snapshot round trips, unsupported fields,
no-op recovery, expired but correlated verification, real CLI subprocess recovery,
negative inference credentials, partial reports and strict benchmark gates.
Live acceptance must use CLI subprocesses and separately record resource cleanup.
Local fixtures do not establish production recovery, TLS/proxy behavior or atomic
remote cancellation. The explicit CLI entry supersedes ADR-0004's former internal-
only verifier restriction; its inference execution and evidence invariants remain.
