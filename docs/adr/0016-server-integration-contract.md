# Consistent server integration across CLI entry points

The integration review found that SDK URL composition, response-driven API fallbacks,
ordinary writes and incomplete inventories could contradict the guarantees of plan/apply
and rollout. Fix these boundaries inside the existing operations, not in a tuning
coordinator. This decision refines ADR-0014 without expanding backend or recovery scope.

## Decisions

Resolve management paths against the configured public root, preserving a proxy mount
and adding the API prefix once. An observed OpenAPI document may select a declared legacy
path before submission. A resource 404 is not version negotiation. Never switch mutation
paths or rewrite a parent route because a child operation returned 404. SDK fallback is
allowed only when transport capability is absent before submission, not after a request.

Ordinary model updates verify every explicit field against readback. A successful HTTP
response and persisted desired replicas do not prove stopped instances or freed capacity.
Errors retain whether the write was rejected, uncertain or accepted before observation
failed. Existing status/wait/log commands provide subsequent observations.

Both API-key creation entry points preserve a safe creation intent on an uncertain
response. A missing ID remains null; lost one-time secret values are not reconstructed.
The operator inspects visible metadata in the original context before authorizing any
further mutation. Names and masked values do not establish unique ownership.

All inference entry points reject reuse of the known management credential. A different
key string is not permission introspection; externally supplied scope remains unknown.
The caller retains its original restricted-key creation evidence and required validation.

Paginated reads require a valid totalPage and validate supplied page/count metadata,
stability and unique IDs. Missing, contradictory or oversized inventories stop admission.
Limits bound the collection to 1000 pages and 100000 items. Incomplete cluster metadata
must not fall back to synthesized worker inventory to authorize a deployment. Existing command read budgets
remain independent; these limits are not a new wall-clock deadline or server snapshot lock.

Requested organization, returned resource ownership and effective authentication context
are separate facts. Never fill a missing observed organization from a request header.
When an organization is explicitly selected, existing-model planning, snapshots, updates
and deletion require evidence
that the target belongs to that scope. owner_principal_id can establish a target principal,
not that the principal is an organization or that it authenticated the request. Absent
server authentication evidence, tenant_context remains unknown. Other shared resources
keep their own authorization semantics; the model-scope check is not a universal ACL.

## Connection trust

Verify certificate chains and hostnames for every HTTPS target, including loopback. Preserve system trust by default and use the existing `SSL_CERT_FILE`/`SSL_CERT_DIR` convention for explicit CA roots. No insecure toggle or HTTP downgrade is added. The reviewed SDK lacks a public TLS setter, so its shared lazy builder is configured once before any connection; fresh inference clients retain that policy. An unsupported or already-initialized transport fails explicitly. Real local TLS handshakes cover unknown CA, expiry, hostname mismatch, explicit CA and restricted inference; configuration-only assertions are not sufficient.

## Compatibility and validation

Canonical v2 operations remain available without changing credentials or flags. Old
plans whose inferred identity disagrees with fresh evidence need replanning; history is
not rewritten. Servers lacking a declared/known operation fail explicitly instead of
using a write to discover alternatives. A same-target legacy path requires prior schema
evidence; this does not promise compatibility with every pre-v2 server.

Tests use the real installed SDK and public CLI against a local HTTP server, counting
wire requests before any test routing. Cover mount prefixes, denial/404, one-write
outcomes, readback mismatch, key response loss, credential separation and malformed
pagination. Local tests and tagged source analysis are not current live acceptance.

## Upstream evidence

The GPUStack v2.2.3 tenant resolver gives an API key's non-null owner precedence over
X-Organization-Id and can hide invisible resources behind 404. The pagination schema
declares totalPage. Route-target operations exist independently of parent-route update.
These are tagged source semantics, not assertions about an unobserved running server.

- https://github.com/gpustack/gpustack/blob/v2.2.3/gpustack/api/tenant.py
- https://github.com/gpustack/gpustack/blob/v2.2.3/gpustack/schemas/common.py
- https://github.com/gpustack/gpustack/blob/v2.2.3/gpustack/routes/model_routes.py
- https://github.com/gpustack/gpustack/blob/v2.2.3/gpustack/routes/api_keys.py

## Addendum (2026-11-21)

See [ADR-0027](0027-native-httpx-runtime-without-sdk.md): CLI runtime transport now
uses native `httpx.Client` / `httpx.AsyncClient` with per-client `truststore` SSL
contexts, retiring runtime SDK fallback and `sdk_tls_configuration_unsupported`.
Requested-organization `owner_principal_id` checks apply across `routes`,
`route-targets`, `api-keys`, and `access` mutations and creation verification.
