# Bind new-deployment plans to backend configuration

On 2026-10-28 a local plan/apply reproduction showed that model configuration
matching did not detect a changed custom backend image or command. The model
still named the same backend and version. GPUStack resolved those references
from a backend record that could change after plan review.

## Decision

New-deployment plans record `backend_dependency` under the existing
`plan_kind=deployment`, `plan_version=1` contract. The field is covered by the
plan hash. Plans created before this field was introduced require regeneration;
apply reports `backend_dependency_missing` before remote reads or model creation.

Planning reads the paginated `/v2/inference-backends` response in the selected
connection context. It requires one matching visible backend for the model and
each role. The Server supplies the visible backend configuration; the CLI does
not reconstruct organization/platform merges. A missing backend record stops
planning. An explicit per-model image remains part of `reviewed_spec`; it does
not remove the dependency on backend settings.

Matching prefers the exact visible backend name. The established built-in alias
mapping is used only when no exact row exists. Custom names retain case and
spacing; multiple exact rows still require verified scope rather than selecting
one or rebuilding Server merges.

The installed GPUStack SDK resolves the selected version. The CLI hashes raw
Server values so SDK normalization cannot drop new runtime fields. It records
identity, resolved version, a configuration hash and field hashes. It includes
default commands, entrypoints, environment, parameter format, the selected
version configuration and other non-display fields. It excludes display
metadata, update timestamps, unselected versions and the framework index.
A fixed version does not depend on a different default version.
The selected exposed built-in version entry is also hashed. That entry does
not establish which Runner a Worker will select.

The comparison excludes known values that the reviewed specification overrides:
the version image when the model supplies an image, the version command when
the model supplies a command, and default commands/entrypoints replaced by the
selected version. New or unresolved dependencies remain covered. This follows
the inspected 2.3.0 precedence rules without implementing the Worker's complete
image or template resolver.

Keys in `default_env` that the effective model environment explicitly overrides
are excluded from comparison. A role inherits the parent environment when its
`env` is absent or null; an explicit role map replaces that environment. Removing
or changing an overridden default does not invalidate the plan. Other defaults,
new unoverridden keys and the selected version's environment remain bound.

Apply repeats Server evaluation, then reads and compares the backend dependency
before model POST. A changed identity or configuration returns
`backend_dependency_changed` with safe `changed_fields`. An unavailable read
returns `backend_dependency_unverified`. Both stop before model creation.
The CLI keeps the reviewed plan and requires the operator to plan again.
It never refreshes the approved hash or retries model POST.

The public dependency record contains hashes and identity, not backend commands,
environment values or images. `image_identity=digest_unknown` means this check
does not establish running image bytes, including when a tag is unchanged.
`resolved_version=null` retains an unresolved version. Missing owner declarations
are marked `identity.scope_status=unknown`; a requested organization is not proof
of effective tenant scope.

## Scope and limits

This check covers new deployments and their role specifications. Existing-model
change and restore plans retain their configuration checks; they do not acquire
this backend dependency record. Their configuration equality still does not
establish external image or runtime identity.

The check does not lock the backend record. A concurrent change after the last
read remains possible. Runner catalog selection, image tag contents, worker
caches and actual process behavior require separate evidence. This change does
not add a registry lookup, Worker query or Server patch.

## Sources and verification

The inspected interface is GPUStack 2.3.0, checked on 2026-10-28 through the
installed SDK and the official tagged schema:

- [Backend schema and version resolver](https://github.com/gpustack/gpustack/blob/v2.3.0/gpustack/schemas/inference_backend.py).
- [Worker image and command selection](https://github.com/gpustack/gpustack/blob/v2.3.0/gpustack/worker/backends/base.py).
- [Backend list endpoint](https://github.com/gpustack/gpustack/blob/v2.3.0/gpustack/routes/inference_backend.py).

The adjacent upstream worktree contains conflicts and is not a release checkout.
Local HTTP fixtures exercise unchanged records, image/command/environment/
entrypoint changes, new raw fields, scope changes and failed reads. These tests
establish CLI behavior; they do not certify a new live deployment.

## Addendum (2026-11-21)

See [ADR-0027](0027-native-httpx-runtime-without-sdk.md): version resolution moved from
the installed SDK to pure-Python `resolve_target_version`, with Admin all-organization
Platform+Org merge disambiguation via `cluster.owner_principal_id`, `built_in_version_configs`
and sorted `built_in_frameworks` handling, and unseeded built-in `Custom` binding.
