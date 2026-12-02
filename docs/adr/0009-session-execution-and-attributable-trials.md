# Session-bound CLI execution and attributable trials

The historical tuning-session accounting proposal below is retired under [ADR-0013](0013-agent-led-tuning-and-cli-primitives.md); neither tuning command is shipped.

> Superseded: the experiment command, session store, cumulative budgets and process coordinator were removed before release under [ADR-0013](0013-agent-led-tuning-and-cli-primitives.md). The former interface below is historical, not callable. Independent repeated measurements and bound runtime evidence remain available through benchmark and verification commands.

The v1 tuning record accounts for caller-reported work. It cannot constrain a
separate apply or benchmark. The optional `models experiment` path now owns the
admission, maximum cost, execution intent and result of each selected operation.
Independent commands remain independent; no daemon, optimizer or approval service
is introduced.

## Workflow and public interface

`init` binds a validated complete snapshot, a fixed prompt dataset and policy.
The session measures its own baseline through the existing CLI; an arbitrary
historical benchmark ID cannot stand in for that measurement. Candidate admission
checks its plan's starting revision against the baseline, then reads current
runtime/generation evidence again before the write. Restore plans must target the
embedded baseline and the same deployment. The first scope is reviewed vLLM
runtime parameters and metadata, not source/backend/topology changes.

`run` accepts one kind (`baseline`, `apply`, `rollout`, `verify`, `measure`), one
operation ID and explicit inputs. It does not accept an arbitrary command string.
Apply and rollout require confirmation. Repeating an ID returns its historical
result; it never executes again. Conflicting inputs are rejected. Each apply
receipt and plan are stored privately, and subsequent steps reference the exact
apply operation, not a caller-invented success flag.

`reconcile` reserves a bounded recovery observation and reads the prior write's
current configuration or the same rollout journal. It cannot recreate a lost
receipt, declare that an unknown request failed, or refund unknown consumption.
`resume` explicitly admits a new bounded operation against the SAME reconciled
rollout. The original journal decides whether an old deletion has already been
sent. There is no apply replay shortcut. Recovery remains a freshly reviewed plan.

## Durable admission and process lifetime

The session lock is nonblocking and held through result persistence. Version 2
files have bounded reads, ownership/private-mode checks, no symlink following,
exclusive creation, schema and integrity checks, file fsync and directory fsync.
The record owns immutable artifact references and an append-only operation history;
budgets are derived from entries rather than caller-maintained totals. Hashes are
integrity checks, not signatures or authorization. Same-user edits, other sessions
and direct maintenance commands are outside a distributed locking guarantee.

The executor compiles a fixed argv for the already implemented native CLI. A
supervised child process is used because the operation may include synchronous
management I/O as well as asynchronous inference. This avoids wrapping writes in
read-only signal deadlines or returning while an unowned worker thread continues.
The child receives the exact resolved connection and organization, preserves
transport-related environment, and does not inherit another default CLI profile.
Credentials are not command arguments, records or progress values.

The parent reserves cost and fsyncs intent before starting the child. A child
watchdog enforces the selected process lifetime, including when the parent dies;
an inherited lock descriptor keeps the session locked while that child remains
alive. Normal cancellation escalates from interrupt to termination and kill.
Missing/truncated output or a lost parent leaves intent/unknown evidence, not a
license to replay. Local termination cannot cancel a request already running on
GPUStack. Kernel/filesystem stalls are not a hard-real-time guarantee.

## Budget semantics

Experiment and recovery pools are separate. A step reserves the maximum inference
request count (including warmup and preflight), its bounded CLI-child time and,
for a candidate apply, one attempted round. Successful completion settles known
request counts and elapsed child time. Pending work retains its reservation;
unknown remote consumption retains the maximum. Unknown charges are not silently
released on reconcile or resume. Persistence failure stops admission.

`seconds` is cumulative admitted child-operation time, including its remote
preflight and cleanup, not wall-clock time spent by a human between commands or
filesystem journaling latency. The policy does not enforce remote GPU seconds,
external traffic, tokens generated after cancellation, or work issued outside this
session. A separate recovery pool is protection from experiments consuming that
allowance, not a guarantee that an undersized allowance can repair every failure.

### Admission refinement for tasks 15–16

Policy v2 adds an explicit `recovery_reserve` request/time floor, checked before
each candidate write against unspent recovery funds. V1 files remain unchanged;
their fallback minimum is one inference request and three five-second operation
budgets. This minimum is not a realistic model-startup estimate. Leave four history
slots for recovery rather than allowing experiments to consume every record slot.
Neither protection promises enough resources for arbitrary recovery failures.

A known failed baseline can be remeasured with a new ID before any apply, provided
no outcome or consumption is unknown. A failed baseline is not a damaged deployment
that requires a synthetic restore. Unknown outcomes still stop this continuation.

## Runtime-attributed repeated trials

Plain `models benchmark` retains its v1 route-only behavior. Snapshot-backed or
plan/receipt/rollout-backed benchmark trials produce `trials-v1`. Every trial checks
actual supported startup parameters and instance generations before and after
fixed-load measurement. Generation, configuration or route drift prevents verified
attribution while preserving completed samples. A unique model target, no fallback,
and complete supported configuration evidence are required.

Comparison binds the original baseline operation to the candidate's plan. Starting
configuration must match before a write; comparison then permits exactly the
plan-declared configuration differences. Ratios use medians across trial throughput
and latency-p50 observations. Dataset/options must match. Missing usage remains
null. Trial-local OpenAPI `info.version` observations now provide source-scoped
server versions when available; each read has a two-second cap within the trial
budget. Version changes or lost previously available evidence stop subsequent trials.
Initial unknown evidence stays unknown, and legacy records are not rewritten.

One pure trial-evidence rule is shared by session admission and historical comparison:
check workload, target, per-trial generations, successful samples and request totals.
Inconsistent success flags do not establish a comparable baseline. Descriptive
trial count/minimum/median/maximum statistics expose spread, not confidence or
statistical significance. Cache/background load remain uncontrolled, so comparisons
still report `inconclusive`, never automatic adoption or causal improvement.

### Configuration-bound runtime evidence

Every new runtime result carries `binding.version=1`, the exact deployment identity
and `configuration_revision_hash`. Each instance's startup verdict separately
records `configuration_hash`, computed from the configuration actually checked.
Consumers recompute the required fields and sources from that configuration and
require complete coverage, the expected replica count and consistent generations.
Successful flags or a field-name list cannot substitute for this association.
One matcher serves recorded trial admission, comparison and verification receipts.

Unbound historical records remain readable, without rewriting their bytes. They
cannot qualify as a fresh baseline or comparable runtime evidence; obtain a new
observation instead. The hashes detect mismatched artifacts, not malicious same-user
edits, signatures or server attestation. Current state still requires fresh reads.

Rollout reports `inference_requests` for this invocation only. Observation-only
resume reports zero and `inference_preflight=not_repeated`; an earlier unknown
reservation remains retained. Successful historic preflight is not a new charge.

## Business-policy refinement

[ADR-0010](0010-experiment-business-outcomes.md) refines continuation by actual effects,
observation-only admission, explicit policy-v3 business requirements and recovery
steps, and opt-in trials-v2 complete-outcome measurement. Earlier policy versions
retain their strict contracts. This refinement adds no automatic retries, adoption,
background controller or remote quota guarantee.

## Compatibility and validation

V1 `tuning-session` remains accounting and is never silently migrated to execution.
New commands keep the existing JSON envelope and stderr progress. A successful
`show`, `reconcile` or `compare` means the requested report was produced, not that
all experiment objectives were met. Non-success operations return nonzero with
recorded evidence. Public CLI subprocesses against a local HTTP service exercise
baseline, candidate, activation, trials, comparison and recovery; filesystem faults,
parent termination and lost responses test admission and non-replay separately.
Live acceptance is recorded separately for the actual server and build tested.

References consulted on 2026-09-20:
- [GPUStack v2.2.3 app](https://github.com/gpustack/gpustack/blob/v2.2.3/gpustack/server/app.py): OpenAPI info.version uses the application's version, not the API prefix or an inferred backend capability.
- [Python subprocess](https://docs.python.org/3/library/subprocess.html): process groups, inherited descriptors and bounded cleanup.
- [Python os.fsync](https://docs.python.org/3/library/os.html#os.fsync): flush before durable writes; local durability is not a remote transaction.
- [mattpocock TDD](https://github.com/mattpocock/skills/blob/main/skills/engineering/tdd/SKILL.md): test behavior through public interfaces.
- [mattpocock codebase-design](https://github.com/mattpocock/skills/blob/main/skills/engineering/codebase-design/SKILL.md): centralize lifecycle knowledge rather than spreading it across callers.
