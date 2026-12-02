# Explicit instance replacement and runtime evidence

The normal-update policy below is retained. [ADR-0008](0008-bounded-tuning-and-recovery-policies.md)
supersedes its universal healthy-old-set/smoke precondition for explicit incident
recovery and defines effect-scoped verification. Its delivery tracker distinguishes
accepted design from implemented behavior; old records are not silently upgraded.

A configuration experiment is useful only after the engine has loaded its candidate
settings. The earlier workflow could write and restore a model record while the
same old instance stayed ready throughout. Neither control-plane readiness nor a
short successful inference establishes which runtime configuration served it.

## Workflow and command boundaries

Verify the restricted inference credential with `models smoke` and save a baseline
snapshot before the first candidate write. Apply the candidate once, save its
receipt, prepare a rollout, review its old instance IDs and all affected routes,
then explicitly execute the replacement. Verify the candidate runtime before any
benchmark. Restore from the baseline using a new plan, and repeat replacement and
verification for that restore. Missing credentials stop the experiment before a
candidate write; they are never replaced by the management key.

`models rollout-plan --plan-file PLAN --apply-result-file RECEIPT --save-to FILE`
reads current state and writes a private local plan/journal. `models rollout
--rollout-file FILE --confirm` performs only the reviewed instance deletions.
Single-replica execution additionally requires `--allow-downtime`. `--status` is
observation-only, without an inference key. Resumption uses the same file.

`models runtime-verify` verifies a candidate; `models restore-verify` verifies a
restore. Both require the plan, apply receipt, completed `--rollout-file`, a
restricted inference key, current startup evidence, readiness and one fresh smoke.
They recheck generation and configuration after smoke. Neither verification nor
`deploy apply --wait` performs an implicit replacement. A no-op restore is not
accepted as evidence that a previously changed runtime has been reloaded.

## Replacement ownership and recovery

`instance_rollout` owns the workflow. `rollout_store` owns its durable record and
non-blocking file lock. The immutable specification binds the server, organization,
model, plan/receipt IDs and hash, complete configuration, affected route bindings,
replica count and exact old generations. The mutable journal records each old ID
as pending, intent, accepted, gone or rejected. Spec and record hashes detect
accidental edits; they are not signatures or remote authorization.

Persist and fsync intent before submitting a deletion. A timeout or lost response
leaves intent uncertain; resumption only observes that ID and never resends its
DELETE. Observe old resource disappearance and a healthy replacement set before
deleting the next reviewed old ID. Replacement IDs are never added to deletion
targets. Each next mutation rechecks configuration, membership and generations.
Explicit rejection blocks continuation; a new plan is a new review, not an
automatic retry. Expiry prevents new deletions, but observation of issued intents
remains possible. File ownership, mode 0600, exclusive creation, atomic replacement
and locking prevent common accidental clobber/concurrent execution failures.

The ten-second ceiling for one state observation is separate from the overall
rollout deadline. A timed-out read or transient transport failure retries the
complete read-only observation within that original budget, with a bounded pause
and stale-observation progress. Incomplete evidence cannot authorize a deletion.
Permission failures, missing resources, identity changes and configuration drift
still stop immediately. Only exhaustion of the overall budget is reported as
`rollout_wait_timeout`; observing an accepted deletion never resends it.

The adapter uses one native-async DELETE with a deadline and cleanup reserve. It
does not follow redirects, fall back to another endpoint, or retry. Already-running
remote deletion/reconciliation cannot be cancelled merely by exiting the client.
No model is scaled, recreated or modified by rollout. Serial replacement uses at
most one CLI-initiated unavailable replica; unrelated failures may still cause
outage. A new ready record is not proof that an old OS process or GPU allocation
has already disappeared. This is not a zero-downtime guarantee or a server lock.

## Runtime evidence

`runtime_configuration` is a bounded, pure parser; the adapter owns log access.
The initial implementation supports explicit reviewed vLLM numeric/parser/tool/cache
options and MTP speculation without an external draft model. It checks MTP method
and draft-token count from the engine initialization record, including disabled
speculation. Unknown methods, active extended cache, LoRA and distributed-worker
configurations do not silently receive full proof.

Read current, non-following, non-previous logs from each replacement instance.
Interpret recognized API-server parsed-argument records and engine initialization
records, not arbitrary text containing a parameter name. There must be exactly one
engine initialization in the bounded window. Keep instance ID, creation time,
worker, PID, restart count and last-restart marker stable across reads and smoke.
Missing/truncated startup records, unsupported syntax, multiple boots or changed
generations produce unknown; observed conflicting values produce mismatched.

Log reads accept at most 2 MB, reject unexpected compression and have bounded I/O.
Parser output contains allowlisted field names, match status and source, not raw
logs, paths or credentials. The scope is
`explicit_vllm_backend_parameters_and_speculation`; it does not claim validation
of all engine defaults, model quality, every custom engine build or performance.
Metadata remains persisted-configuration evidence, not engine evidence. Startup
logs are operational evidence supplied by the server, not cryptographic attestation.

## Decisions and compatibility

Use explicit confirmed replacement instead of restarting inside wait. Use a fixed
serial set instead of deleting every instance returned by repeated polling. Use a
write-ahead journal rather than interpreting timeouts as failed mutations. Keep
configuration, replacement, runtime options and inference as separate outcomes.
Keep backend parsing isolated from the command and state-machine layers.

Old configuration/apply artifacts remain inspectable. They cannot claim complete
runtime restoration without new replacement and startup evidence. Unsupported
runtime settings fail closed before preparing a destructive rollout. Existing
snapshot policies, capability checks and sparse model writes remain unchanged.
This decision supersedes the former readiness-plus-smoke success criterion in
ADR-0004/0005, without weakening their identity or configuration checks.

## Validation and limitations

Regression coverage includes old-ready false positives, serial replacement,
uncertain deletion and observation-only resume, rejection, deadline, journal failure,
locking, stale configuration and target membership, restart during log observation,
MTP mismatch, missing startup logs and credential failures. A local HTTP service
exercises real CLI subprocesses for both candidate and restore replacements.
Live acceptance is separately recorded and must never invent a successful restart
or inference when credentials or tool authorization prevented execution.

Sources: GPUStack v2.2.3 model-instance deletion API and official deployment
management semantics; vLLM engine initialization and parsed-argument log contracts.
https://github.com/gpustack/gpustack/blob/v2.2.3/gpustack/routes/model_instances.py
https://docs.gpustack.ai/latest/user-guide/model-deployment-management/
https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/core.py
