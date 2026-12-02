# Bounded inference and correlated restoration evidence

Smoke and benchmark must stop locally within a documented budget and return facts
that can safely support a deployment decision. The previous executor and parser
thread arrangement split ownership of a request from ownership of its result.
Restoration similarly combined success flags without proving their relationship.

## Inference lifecycle

`inference_execution.InferenceRun` owns a fresh async HTTP client, a bounded set
of tasks, response reading, cancellation and cleanup. Smoke supplies one request;
benchmark supplies sequential warmup followed by fixed-concurrency measurements.
Benchmark owns metric projection, not network lifetime. The old threaded parser,
thread-pool dispatch and unused synchronous inference adapter entry are removed.

The SDK's immutable HTTP builder preserves TLS, proxy, headers, cookies and the
management base path when constructing the async client. Integrations replacing
transport provide `inference_client_factory`, which must return a fresh
`httpx.AsyncClient`; synchronous/blocking transports are not silently wrapped in
threads. Restricted inference authorization replaces management authorization on
each POST. Redirects are disabled.

The run deadline starts before remote preflight. Synchronous control-plane reads
use the existing scoped POSIX main-thread deadline; async inference uses task
cancellation. Warmup, measurement, post-run observation and cleanup share the run
budget, while the measurement window remains a separate metric. Before inference,
5% of the remaining budget, capped at 250 ms, is reserved for cleanup. Response
closure also has a bounded await. An ordinary request timeout fails that sample;
user interruption, total budget exhaustion, authentication failure or cleanup
failure stop further scheduling. No submitted request is retried automatically.

Each sample carries `execution` facts recorded by `InferenceRun`: send attempt,
HTTP status and rejection, response completion, and response/client cleanup.
Smoke, benchmark and trials use these facts rather than inferring remote
consumption from an error code. Normal EOF or SSE `[DONE]` completes the read;
output validation can still fail afterward. An early read failure after sending
retains unknown consumption unless HTTP 3xx/4xx explicitly rejected the request.
Successful cleanup does not prove remote cancellation. A cleanup failure stops
scheduling while preserving any earlier read error and its safe diagnostics.
Sending is recorded before awaiting the transport, so request counts mean attempts
that may have reached the Server. Local preflight errors report zero requests;
trials preserve counts from earlier measurements if a later invocation fails.

The synchronous deadline uses a cancellable notification thread that sends
`SIGALRM` to the main thread, not an `ITIMER_REAL` callout. The sender performs
no SDK or network work. Cleanup joins it before discarding pending delivery
and restoring the original handler and signal mask, so notification cannot
outlive the scope. During sender startup and cleanup, a temporary Python
`SIGINT` handler defers callbacks until state restoration; masking only the
main thread cannot prevent Python dispatch triggered by another thread.
The observation body keeps the caller's interrupt behavior. Nested deadlines
and active external timers are rejected.

The execution module limits raw response bytes before JSON accumulation or SSE
line buffering: 2,000,000 bytes total and 262,144 bytes per SSE line. It requests
identity encoding and rejects unexpected compression instead of allowing a
compressed chunk to inflate before the size check. The protocol parser consumes
bounded bytes and does not mutate run cancellation state.

Cancellation is cooperative, not a mechanism for killing arbitrary blocking
Python/native code. Custom async transports must honor it. Local cancellation
also cannot prove that the service cancelled a submitted inference. Results keep
unknown remote consumption distinct from unsent work. OS/DNS stalls and external
process termination are not server-side cancellation guarantees.

## Restoration evidence

`configuration_revision` and `deployment_identity` retain separate meanings.
The shared configuration comparison returns `matched`, `mismatched` or `unknown`;
equal partial hashes do not prove equivalence. Presentation-only preserved fields
do not prevent comparison, but missing runtime settings or external dependencies
do. Mismatch reports expose field names, not secret values.

New change plans include the hash-covered `configuration_after_revision`.
`restoration_verification` requires the receipt to match the plan ID/hash, target
identity, configuration evidence and operation phase before remote verification.
It checks the actual client's server and organization context, not just a supplied
URL label. Fresh checks require a unique route target, matching model/cluster,
target bindings and all known lifecycle/ownership fields. It then verifies
readiness, sends smoke with the expected route ID, and rechecks configuration and
identity after inference. These reads are evidence, not an atomic server lock.

Legacy plans and receipts lacking complete evidence can still follow their normal
apply compatibility rules, but cannot be used to claim verified restoration;
generate a fresh plan. The verifier remains internal and read-only apart from the
explicit restricted smoke request. This change adds no public restoration command,
approval service, deployment mutation or automatic inference to `deploy apply`.

## Runtime admission and tests

Synchronous wait capability is checked at the command boundary and before an
operation that writes and then waits. Non-waiting writes do not require ownership
of the POSIX deadline signal. Existing active timers are never replaced.

Regression tests cover async cancellation, per-request isolation, raw-byte limits,
response closure, real SDK configuration, local HTTP silence/trickling, subprocess
exit, SIGINT, correlated restore receipts and drift between verification stages.
Existing log-follow, snapshot and wait tests remain. Local tests do not constitute
production GPUStack deployment, inference or restoration acceptance.

## Addendum (2026-11-21)

Trial evidence classification under `--allow-sample-failures` (`trials-v2`) sets
`attribution=inconclusive` with `attribution_reason=truncated_samples_only` when every
successful sample ends with `finish_reason=length`, and `InferenceRun` tears down hung
tasks with HTTP `408` and explicit `response_complete` tracking.
