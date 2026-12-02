# Reuse native artifacts to shorten deployment and tuning calls

On October 17, 2026, the maintainer asked to simplify the full CLI workflow while
retaining its capabilities. The observation menu in ADR-0022 did not address
repeated model IDs, plan/receipt pairs and output paths in tuning operations.

The CLI obtains omitted arguments from explicitly supplied native artifacts.
`deploy plan --baseline-snapshot` can use the validated snapshot's model and
route IDs. Plan, Server, ownership, configuration and runtime checks remain with
their existing implementations. `-f` supplies a native specification for new
deployments and a change object when a model or baseline explicitly selects
the existing-deployment mode. Conflicting inputs are rejected.

Snapshot creation defaults to the existing state directory's `snapshots/`.
Apply always reserves a receipt, defaulting to `receipts/`. The default
directories are private and filenames contain UTC timestamps. Explicit paths
remain supported. An unavailable receipt destination stops apply before remote
requests. Successful output reports `meta.result_file`; execution and persistence
errors retain the path with their original outcome facts.

A successful file-based apply adds `source_plan_file`, the original plan's
absolute path, to its native receipt. It does not embed a duplicate plan, change
the plan hash or add a session format. Rollout planning and verification accept
`-f RECEIPT`. The loader requires a successful receipt and compares the private
source plan's content hash and identity before the existing consumers perform
their operation-specific association and live checks.

References reduce command length but require retaining the original plan.
Embedding the plan would duplicate potentially large private artifacts; searching
the state directory for a latest or matching file would hide input selection.
Old receipts, moved files and receipts produced from stdin or inline plans use
the existing explicit plan/receipt pair. Missing or unsafe references stop
without searching elsewhere.

Benchmark accepts `-f PROMPTS` and a linked runtime receipt. Snapshot or runtime
evidence can supply an omitted route. Explicit routes must still match.
Attributed measurement requires an explicit trial count from 2 to 10; the
previous default of 1 is never raised silently. Syntax and conditional-input
checks run before configuration and requests.

Each command still performs one declared operation. Receipt references do not
approve another write, replace an unknown outcome, prove runtime activation or
enforce a cross-command budget. Agent and Skill responsibilities from ADR-0013
remain in force. Local loopback tests cover the shorter candidate and recovery
paths alongside the legacy inputs; production acceptance is a separate gate.
