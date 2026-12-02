# CLI handoffs with GPUStack Server

Choose the server, credentials and target before each explicit operation. This contract
covers management requests, ordinary model writes, inference credentials and inventory.
It does not expand tuning policy, the recovery allowlist or fixed-instance journals.

## Connect and identify the target

A public root may include a proxy mount such as `https://host/gpu`. The native HTTPX
transport resolves management calls under `/v2` and inference under `/v1` below
that mount without duplicating the `/v2` prefix.
Previously observed OpenAPI evidence can select a declared legacy path before submission.
A resource 404 never triggers another mutation path or a parent-route rewrite.

`GPUSTACK_ORGANIZATION_ID` expresses the requested scope. An API key can pin a different
owner. Identity records keep requested_organization_id, returned organization_id and
resource owner_principal_id separate; tenant_context.status stays unknown without
server authentication evidence. Explicitly scoped existing-model plans, snapshots,
updates and deletion require matching target-organization or owner evidence. The same
requested-organization ownership check (`owner_principal_id`) applies before writes on
existing routes (`routes update/delete/policy set`), targets
(`route-targets update/delete/set-fallback`), and API keys
(`api-keys update/delete`), and during creation readback/validation
on `routes create`, `api-keys create`, and `access create`. Contradictory ownership
returns organization_mismatch; missing evidence returns organization_scope_unverified.
A matching owner establishes a resource principal, not its type or the caller's effective
authentication context. Other shared resources retain their own server-side ACLs.

For route consumption identity (`models smoke/benchmark`, `access create/show`), when a
route omits `effective_name`, the CLI reads `/v2/my-models/{id}` first and falls back to
`/v2/users/me/organizations` and then `/v2/organizations/{id}` using upstream
organization-prefix semantics (personal and platform-owned routes remain unprefixed;
qualified `org/route` is rejected when organization identity is unverified or mismatched).

Re-observe and replan when an old inferred identity disagrees with current evidence.
Do not edit hashes, silently drop the requested scope or use broader credentials to
bypass rejection. Target and credential changes require the user's actual intent.

New-deployment plans pin the requested organization selection, including an omitted
selection. Null is not a wildcard. Null-to-organization, organization-to-null and
organization-to-organization changes return `plan_organization_changed` before any
server request. Replan after changing context. New-deployment receipts report
`requested_organization_id`; `tenant_context.status=unknown` still means that effective
authentication context was not established.

## HTTPS certificate trust

Management and inference verify HTTPS certificates and hostnames, including `https://127.0.0.1`. System certificate trust is the default. For a private CA, use the standard HTTPX environment setting:

```bash
SSL_CERT_FILE=/absolute/path/approved-ca-bundle.pem gpustackctl models list
```

`SSL_CERT_DIR` accepts an OpenSSL-format certificate directory. Explicit settings select the supplied trust roots; provide a complete approved bundle when multiple CAs are needed. Unreadable or malformed bundles and missing directories return `tls_ca_invalid` before network activity. Unknown CAs, expired certificates and hostname mismatches fail the connection without disabling verification, downgrading to HTTP or retrying writes. An explicit `http://` URL remains an unencrypted connection.

These variables configure the CLI process, not the model's `env`, and are not persisted in profiles. Each client created by `build_client` (`NativeHTTPClient`) configures its own `ssl.SSLContext` via `truststore` and standard OpenSSL CA settings before creating its `httpx.Client` and `httpx.AsyncClient` transports, so management and fresh asynchronous inference clients share one verified TLS policy without requiring an external SDK builder at runtime. See [HTTPX SSL](https://www.python-httpx.org/advanced/ssl/) and [ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md).

## Read a saved plan

Consumers accept native plans and plans in successful `data` or `data.plan` envelopes.
When an `ok` field is present, it must be boolean `true`. Failure, null, numeric and
string markers return `plan_result_not_successful` before server requests. A success
marker does not replace plan-hash, identity, receipt or runtime-evidence verification.

## Verify a newly created model

After obtaining the model ID, deployment reads it once to check explicit configuration and known target identity. The readback has a ten-second total deadline. Deadline expiry, interruption, mismatches or inaccessible data return `deployment_configuration_unverified`, retaining the created ID, `request_outcome=succeeded`, completed Server assessment and private receipt. Unverified configuration stays unknown. The command does not delete, recreate or replay creation. Configuration matching does not establish runtime activation.

## Verify route creation and report target restrictions

`routes create` submits once, verifies the strictly positive integer ID from the POST response, and never claims a resource by searching its name. `routes create` and `routes update` accept the `"decision"` category added in GPUStack `v2.3.1` alongside existing route categories (`models smoke` supports `llm` via `POST /v1/chat/completions`, `embedding` via `POST /v1/embeddings`, `reranker` via `POST /v1/rerank`, and `decision` via `POST /v1/systemone` while rejecting `image`, `speech_to_text`, and `text_to_speech` at preflight with `unsupported_route_category` and `request_count=0`, whereas `models benchmark` sends `POST /v1/chat/completions` only and rejects explicit non-LLM routes at preflight). A received successful response establishes `request_outcome=succeeded`, separately from JSON decoding and observation. Invalid response identity, read failure or configuration mismatch returns `write_observation_failed`; transport loss and ambiguous server failure remain `write_outcome_unknown`. Definitive 4xx rejection except 408 is `failed`. No path retries or rolls back creation.

`route-targets create` is excluded from the CLI (`execution_restrictions: {}`). Safe append is not verified because the reviewed `add-targets` operation replaces the complete target set; `deploy apply` creates model targets, and appending arbitrary targets stays in the GPUStack Web UI or IaC. See the [command contract](cli-command-contract.md). Creation configuration checks do not establish runtime readiness.

## Verify route-wide fallback effects

The CLI reads all targets in the selected route before setting fallback, checks the same membership and configuration again before submission, and verifies every expected target afterwards. A new non-null assignment clears peers; clearing changes only the selected target; an identical assignment follows the upstream early return. Read deadlines apply to each complete observation stage, not separately to each page. Missing targets, incomplete pages or unexpected preserved-field changes fail verification without undoing the accepted write.

This is observed drift detection, not concurrent-write exclusion. A competing write between the last check and POST may be overwritten without detection. Strict protection requires a Server-side atomic conditional mutation; a controlled maintenance window is an operating assumption, not a CLI lock.

## Reviewed default-field compatibility

Planning admits `native_anthropic_api` (`boolean`, `true` or `false`, default `false`) and `roles`, `disaggregation`, `gather` set to `null` under the [reviewed field policy](reviewed-default-field-compatibility.md). Complete snapshots additionally require approved ModelCreate/ModelUpdate/ModelPublic schema evidence and actual observed values. Missing values are not filled from defaults. Unknown fields or non-neutral values for the three role-related fields retain restoration gaps. Ordinary OpenAPI-validated patch support stays separate from planning, runtime activation, and complete restoration.

## Verify an ordinary model update

`models stop`, `models scale` and `models update` read back every explicitly changed
field. An HTTP 200 with a mismatched value returns fields_not_persisted. A lost response
keeps request_outcome=unknown; an accepted write followed by failed observation keeps
request_outcome=succeeded and phase=post_write_observation.

A successful verification.configuration=matched proves desired configuration persistence
only. Runtime and capacity_released remain not_checked. Saved replicas=0 does not prove
instance shutdown or released VRAM. Observe instances and workers before planning the
next deployment. Ordinary scaling is not runtime restoration verification.

`ModelPublic.deleted_at` is protected as read-only and excluded from `models update` patches and normalized update projections. For `models restart`, GPUStack `v2.3.1` managed stop-barrier deployments can return HTTP `202` with `completed=false`, `phase="restarting"` (or `"stopping"`), `restarted=true`, and `deleted_instances=[]`; the CLI accepts that stop-barrier receipt, preserves optional `accepted`, `completed`, `phase`, and `observe_url` fields, and waits for replacement generation readiness.

## Interpret deletion results

Model, route, target and API key deletion each submit once. Lost responses or interruption
retain `request_outcome=unknown`; a definitive HTTP rejection is `failed`. An accepted
delete followed by failed readback retains `succeeded` and the observation phase. Never
replay an unknown delete to replace observation.

Successful `deleted=true` reports `verification.resource=not_visible` within
`scope=current_context`, not global absence, cascade completion or released VRAM.
When `DELETE /v2/models/{id}` returns HTTP `202` for a managed stop-barrier model (or
subsequent `GET /v2/models/{id}` returns HTTP `200` with a non-empty `deleted_at`
after an accepted `202` delete), `models delete` reports `deleted=false`,
`cleanup_pending=true`, `deleted_at`, and `verification.resource=deletion_pending`
while the Server awaits Worker stop confirmation. If `GET /v2/models/{id}` returns
HTTP `200` with `deleted_at=null` after a synchronous `200` or `204` delete, the CLI
still fails with `write_observation_failed`. Non-model deletions keep synchronous
`not_visible` checks. Runtime and capacity_released remain not_checked. Model target
cleanup stays separate; a later interruption retains accepted deletion and already
acquired facts.

## Create and use inference credentials

Both creation entrances require a representable non-negative integer TTL. Omission or
explicit zero requests no expiry; negative values fail before requests. The returned
secret must be a non-empty, non-whitespace string, never a coerced scalar or object.

A positive TTL requires a timezone-aware, still-live `expires_at` within the requested
lifetime bounded by submission and response times, with five seconds of clock-skew
tolerance. Too-short, too-long, missing or malformed expiry returns
`api_key_expiry_unverified`, retaining the accepted outcome and safe known metadata.
The secret is withheld without automatically recreating or revoking the key. This
check does not guarantee credential validity throughout later workflow steps.

`access create` and `api-keys create` submit once. Lost or interrupted responses retain
safe name/scope/allowed-model/expiry intent and an unknown outcome, with id=null when
unavailable. Follow the read-only key-list suggestion in the original context. Visibility
can be filtered; absence from a list is not proof that creation never occurred.

When `api-keys create` receives a successful response without the secret, it reports
`api_key_secret_unavailable` with `request_outcome=succeeded`,
`phase=response_validation` and `raw_key_available=false`. `data.metadata` retains
safe observed metadata; a known ID supplies a read-only `api-keys get` suggestion.
Without a valid ID it stays null and the suggestion lists visible keys instead.
Acceptance does not prove key usability or authorize recreation or revocation.
The separate scoped-key validation and cleanup in `access create` remain unchanged.

The raw key is a one-time response. A name or masked prefix does not authorize automatic
recreation, renaming or revocation. Keep successful scoped creation evidence and private
key references. Existing known-ID cleanup rules for invalid returned scope remain intact.

Smoke, benchmark, rollout preflight and restoration verification reject the known
management credential. A different external string is not scope introspection:
credential_evidence.scope_status remains unknown. Do not identify a credential by its
masked prefix or send unauthorized requests to test its permissions.

## Update key restrictions

The reviewed Server contract supports description, scope and allowed_model_names.
`api-keys update --name` returns `api_key_update_unsupported_fields` without a request;
deletion/recreation is not an alternative rename implementation. Supported updates
submit one PUT and read visible metadata back, checking every explicit field. A
mismatch or failed readback is an error that retains the accepted write outcome.
Filtered visibility is not proof that the update never happened.

## Read complete inventories

Paginated reads require a valid totalPage and validate supplied page/total/perPage,
stable pagination, unique IDs and bounds. Incomplete data returns inventory_incomplete;
it cannot establish a single target, absence of dependencies or complete change impact.
Incomplete cluster inventory also blocks deployment admission; synthesizing metadata
from workers cannot replace a rejected completeness check.
A collection is limited to 1000 pages and 100000 items. This is not a cumulative quota
or a new wall-clock deadline; existing command budgets still apply.

A complete visible listing can still exclude hidden consumers. Pagination is neither a
server lock nor an atomic snapshot. Existing identity and pre-write drift checks remain.

## Evidence and compatibility

Regression tests run the public CLI (`httpx` native runtime) against local HTTP,
counting requests at the wire boundary, while optional `[dependency-groups].upstream`
tests cross-check schemas against the pinned `gpustack==2.3.1` package (supporting
GPUStack Server `v2.3.0` and `v2.3.1`). Source tests, installed artifacts and live
acceptance are separate; local `2.3.1` schema alignment does not establish live
`v2.3.1` Server acceptance. A dependency version range is not a tested server matrix,
and a new build does not inherit a historical wheel's live result. See
[ADR-0016](../adr/0016-server-integration-contract.md) and
[ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md).
No optimizer, automatic retry or broader tuning authorization is added.
