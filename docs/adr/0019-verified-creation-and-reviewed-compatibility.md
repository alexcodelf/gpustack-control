# Verified creation and reviewed compatibility as release requirements

A caller needs to distinguish an accepted write from a verified result, and a
new Server field from a reviewed extension of CLI support. We require verified
creation, field-specific compatibility review and enforcement of known contract
violations before release. This refines [ADR-0016](0016-server-integration-contract.md)
and [ADR-0018](0018-release-pair-and-upstream-support-contract.md).

## Creation success

For `routes create` and `route-targets create`, command success requires a
reliable resource identity and bounded readback matching the declared creation
intent in the intended context. It does not promise workload readiness or runtime
activation. A successful HTTP response or a same-named resource is insufficient.

When a write is known to have been accepted but readback fails, preserve that
write outcome and report the failed verification separately. A lost response
retains an unknown outcome unless sufficient evidence resolves it; do not resubmit
the POST to find out. Submission phase, write outcome and observation remain
separate facts rather than a single combined state enumeration.

Reject the operation before submission when its required verification is already
known to be impossible. An untested permission is not evidence that verification
is authorized or forbidden.

## Creation evidence retention

Extend the existing explicit `--result-file` mechanism to these two creation
commands rather than introduce an automatic recovery database. When a result file
is requested, confirm that a private file can be created before submitting the
write. Whenever the command can produce a result, retain the known or unknown
write outcome, verification evidence, original invocation context without
credentials, and redacted creation intent. Leave the resource identity unset
when no reliable ID was obtained.

File-write and close failures follow the existing
[CLI command contract](../contracts/cli-command-contract.md): retain available remote
evidence and any earlier operation error rather than reinterpret the remote
outcome as a storage failure.

Agent workflows must retain the result file and use existing read-only commands
to investigate uncertain creation. Candidate resources found during investigation
do not establish ownership of the attempted creation merely by matching its name.
The unknown-outcome rule in Creation success still applies.

This is explicit evidence retention, not a durable execution journal or automatic
recovery guarantee. A force-killed process may leave an empty or partial file;
missing or incomplete evidence proves neither that submission did not occur nor
that another create is safe. Without `--result-file`, the CLI makes no promise of
cross-process evidence retention.

## Field-specific compatibility

Review each new field's upstream meaning, admitted values, defaults and operation
semantics before extending support. A policy may recognize a proven neutral
default for a specific field and operation; it must not infer neutrality from
`false` or `null` alone. Missing fields, null and empty objects remain distinct
unless a reviewed field policy establishes equivalence.

Unreviewed fields continue to block affected guarantees without disabling
otherwise supported read-only diagnostics. Generic patch validation does not
establish deployment, activation or restoration support. Preserve the meaning of
`restoration_complete`; compatibility work must not turn incomplete recovery
evidence into a complete recovery claim. This retains the reviewed-policy approach
of [ADR-0006](0006-reviewed-runtime-configuration-policy.md).

## Route-wide fallback verification

For the first release, fallback changes are intended for a controlled change
window and do not promise atomic protection against concurrent writers. Show the
route-wide affected target set, check for observed drift before submission, and
verify the complete route-wide result after the write. Verifying only the chosen
target is insufficient when the Server can clear fallback on other targets.

If verification fails, preserve the write and observation facts without automatic
rollback or another overwrite. A verified result means the declared conditions
held at observation time; it does not mean that the CLI held a resource lock. A
controlled window is an operating constraint, not an enforced concurrency lock.

Another writer may change fallback after the pre-write read and before submission.
An additional GET cannot close that race. A guarantee against overwriting an
unreviewed concurrent change requires a Server-side atomic conditional write,
such as checking an expected revision inside the mutation transaction. We retain
this explicit limit rather than claim concurrency protection from readback.

## Release enforcement

An unvalidated capability and a known contract violation are different release
facts. A preview label does not excuse a write path that misreports its outcome or
omits affected resources. Fix such a path, or prevent the affected write before
submission, before distributing the release candidate.

Unvalidated capabilities retain their explicit evidence limits and existing
safeguards. Release certification, schema support, permission and observation
are separate facts. A local release restriction must not be represented as proof
that the Server lacks the operation.

## Consequences

A resource can exist remotely even though its creation command cannot claim
success. Some new defaults remain blocked until reviewed, and a release may expose
fewer write operations. We accept these costs rather than give callers a success
or recovery guarantee that the evidence does not establish.

These are approved requirements, not evidence that the affected implementations
have been repaired or live-certified. Implementation and acceptance evidence must
respect the evidence-retention and concurrency limits recorded here. Candidate
validation and evidence reuse continue to follow the existing
[release checklist](../release/mvp-release-checklist.md); this decision does not replace
its installed-artifact, real-Server or independent-operator requirements.

The companion specification
defines the user stories, command behavior and acceptance cases for this decision.
