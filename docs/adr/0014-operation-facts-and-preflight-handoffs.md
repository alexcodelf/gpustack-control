# Preserve operation facts and preflight follow-up work

The CLI must tell an Agent what already happened even when a later verification
stage prevents a success conclusion. It must also reject a known impossible
continuation before a model write. This decision covers single-command evidence
and plan handoffs. It does not add a tuning coordinator or change configuration
restoration completeness rules.

## Decisions

`runtime-verify` and `restore-verify` accumulate phase, configuration, runtime,
readiness, smoke, request count and unknown-consumption facts. A failed command
keeps those facts in its `data` envelope. A successful smoke followed by drift
records one completed request and a failed final conclusion. A lost response or
interrupted request remains unknown. The CLI never turns partial evidence into
`restore_success` or `runtime_success`.

The same rule applies to `rollout`: its per-invocation result retains
`operation_phase`, `smoke`, `inference_requests`, `remote_consumption_unknown`
and `deletion_attempts` alongside the original journal. A lost DELETE result
cannot erase a completed inference request. `remote_write` means this invocation
attempted a deployment write, not that the write succeeded; individual attempts
carry their own `request_outcome`. Journal state describes the whole replacement
operation, whereas request counts and attempts describe this invocation only.

If saving failure state also fails, preserve the original error and operation
facts and report the journal persistence problem separately. The returned report
is not a substitute execution journal. A hard-killed process may return no report;
absence of output must not be interpreted as zero requests or permission to retry.

Recovery planning still requires a fixed attributable instance set. When fresh
observations establish a missing, pending, incomplete or unsupported set, return
those bounded facts and read-only diagnostic suggestions without creating a
journal or scheduling a deletion. Diagnostic suggestions do not authorize scaling,
restart, indefinite waiting or repair of another deployment. The responsible
operator decides any additional repair after reviewing the observations.

Existing-model change plans require a route with one target model and no fallback.
Planning and apply both check the whole route, including targets belonging to
other models. A plan exposes `follow_up` with route attribution, replacement,
runtime verification and recovery requirements. A failed preflight sends no PUT.
This is a conservative first slice; it does not claim support for multi-target
traffic splitting or a server-side lock.

The plan producer can save a private, non-overwriting plan with `--save-to`.
`deploy apply --result-file` reserves a private result path before the remote
operation and saves both successful and failed envelopes. A partial or empty file
does not authorize replay. Consumers accept the same successful envelope and raw
receipt through one extraction rule.

Runtime evidence reports `backend_version_evidence` from startup logs separately
from the configured model version. A measured environment uses an observed version
only when every instance agrees. A version string is not an image digest or build
attestation.

## Consequences

Agents can account for known and unknown consumption without scraping error text.
The user sees a blocked continuation before a known unsafe write. Plan and receipt
files compose through the documented CLI commands under ordinary `umask` values.
The route restriction may reject a valid operational change until a separate
multi-target attribution design exists.

Configuration projection and restoration policy remain unchanged in this ADR. The
scope of incomplete or external fields requires a separate review.

## Validation

Public CLI tests cover post-smoke generation drift, failed and unknown smoke,
shared-route preflight, private plan/receipt handoff, lost write responses and
observed versus configured backend versions. Local unit tests do not establish
current GPUStack live acceptance.
