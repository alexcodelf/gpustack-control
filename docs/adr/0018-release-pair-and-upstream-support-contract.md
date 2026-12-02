# Release pairs and the upstream support contract

The CLI review found that the dependency range, installed SDK, observed Server
version and command surface could be read as one compatibility promise even when
only part of that combination had evidence. This decision defines the release
boundary before adding more upstream features.

## Decisions

`gpustackctl` is an Agent-first control primitive. It provides deterministic
operations, bounded inference and observable outcomes for the Skills layer. It
does not promise feature parity with every GPUStack Server release.

Each release publishes one **upstream support contract**. The contract binds the
CLI artifact and Skill revision to the SDK resolver result, the management API
prefix, the observed Server schema and the fields and side effects that were
actually validated. The current resolver baseline is the combination recorded in
`constraints/mvp.txt`, currently `gpustack==2.3.0`. The package metadata uses the
same exact SDK version; a wider dependency range is not a compatibility claim.

Server versions are recorded as observed evidence for each acceptance run. A
Server version string alone does not extend the contract. The CLI must use
OpenAPI or an equivalent declared source to establish endpoint and field support;
missing schema evidence remains `unknown`.

The support matrix uses four statuses: `supported`, `unsupported`, `forbidden`
and `unknown`. A command may run only when the status and evidence meet that
command's contract. A missing field is not silently omitted, and a new field is
not sent because the installed SDK happens to accept a generic JSON body.

The public command names remain stable during this release. Future domain-oriented
names may be introduced as aliases with the same JSON contract. Removing or
renaming an existing command requires a versioned migration entry and updated
Skill documentation.

The approved first certification target is local_path/vLLM on the named Server,
SDK and platform combination. Other source entrypoints remain available with
stage-specific evidence, not a blanket readiness or generation promise. D1-D3
remain independent acceptance cases; publication is a separate decision.

Ordinary output is pretty on stdout TTYs and JSON when redirected. Explicit
`--output` always wins; Agents and CI specify `--no-input --output json` even on
PTYs. This replaces the unshipped all-JSON default description without changing
command names or the JSON envelope. The alternative, JSON everywhere, would
avoid terminal detection but make ordinary human use less readable. Explicit
machine output preserves automation while keeping that human default.

Schema support, observed permission and observation completeness are separate
facts. Capability aggregation preserves partial evidence and never acts as a
universal command gate. A successful GET does not authorize POST. Each operation
checks only its required evidence; unavailable unrelated inventory does not
forbid an otherwise authorized operation.

Command success means its declared postconditions were established. A completed
negative evaluation can succeed as an assessment; an accepted update whose
configuration cannot be verified cannot claim a verified update. Ordinary
updates reuse the existing one-write/readback mechanism. Observation checks do
not supply a Server transaction or eliminate concurrent races.

Freeze a candidate after related fixes, then validate that pair. Record the
wheel, complete Skill reference set, constraints, resolver result and scripts.
Never replace an already distributed candidate identity with different bytes;
use a new candidate identifier and digest. The release checklist defines
impact-scoped evidence reuse; no separate release-management service is added.

## Consequences

The first release can decline newer upstream features without presenting them as
bugs in the Agent workflow. For example, `max_running_requests` is a deferred
route-target capability until its Server schema and write/readback behavior are
covered by a release contract. The route-name validator and `models files`
capability map must follow the declared upstream schema rather than a local guess.

Upgrading GPUStack requires a new matrix row, contract fixtures and focused live
or local HTTP evidence. It is a separate change from observation-module cleanup
or command renaming. This keeps an upstream change from silently changing the
meaning of an existing plan, receipt or Skill instruction.

## Evidence

- [Upstream support matrix](../contracts/upstream-support-matrix.md)
- [Server integration contract](0016-server-integration-contract.md)
- [Agent-led tuning and CLI primitives](0013-agent-led-tuning-and-cli-primitives.md)

## Addendum (2026-11-21)

See [ADR-0027](0027-native-httpx-runtime-without-sdk.md): `gpustack==2.3.0` moved
from `[project].dependencies` and `constraints/mvp.txt` into
`[dependency-groups].upstream` for offline schema checks while keeping `2.3.0` as the
aligned upstream Server target and enforcing direct runtime wheel dependencies (`httpx`,
`jsonschema`, `truststore`).
