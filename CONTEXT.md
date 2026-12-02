# GPUStack CLI context

This glossary names the concepts shared by the GPUStack CLI and its Skills. The CLI maps directly to GPUStack APIs; external approval and release workflows stay outside the repository.

## API surface

**API capability**:
One resource operation that the CLI already exposes through the GPUStack management `/v2` API or inference `/v1` API.
_Avoid_: documenting an endpoint that the CLI does not implement

**Skill command contract**:
The mapping from a user intent to an existing `gpustackctl` command and its JSON output fields.
_Avoid_: putting API request construction or an approval workflow in a Skill

**GPUStack boundary**:
The upstream service owns authentication, authorization, resource state, and API semantics. The CLI adapts those APIs and reports their results.
_Avoid_: making the CLI a second control plane

**Upstream support contract**:
A versioned statement that binds a CLI and Skill release pair to its resolved runtime dependencies (`httpx`, `jsonschema`, `truststore`), target Server schema (checked against `[dependency-groups].upstream` `gpustack`), supported fields, operation safeguards and evidence requirements. It limits release claims; it does not infer that an unlisted upstream feature is unavailable.
_Avoid_: treating a broad dependency range, a version string or a successful HTTP response as a compatibility guarantee

**Support matrix**:
The release-scoped record of `supported`, `unsupported`, `forbidden` and `unknown` capabilities, with the endpoint, field and write/readback evidence needed to distinguish them.
_Avoid_: filling an unverified row from a neighboring Server version or silently dropping a field

**Release certification**:
Evidence that a named CLI artifact and Skill revision meet the declared workflow postconditions on a specified Server, runtime dependency resolver and platform combination. This is separate from observed schema support or permission.
_Avoid_: treating an implemented command or a declared endpoint as a certified workflow

**Schema support**:
Observed endpoint, method and request-field declarations for one operation. This is neither permission to execute nor evidence of a previous successful write.
_Avoid_: deriving POST support from a GET response schema

**Reviewed field compatibility**:
A field-and-value support decision for a specific operation and known Server semantics, including the effects of defaults, omission, preservation and restoration where relevant.
_Avoid_: treating every null, false or empty value as harmless, or equating patch support with restoration support

**Permission observation**:
The authorization result of a particular operation in a particular credential context. An untested write permission remains unknown even when inventory is readable.
_Avoid_: generalizing read access into write authorization

**Observation completeness**:
Whether the required sources for a scoped result were successfully observed. Partial results retain their individual statuses; unobserved collections do not prove absence.
_Avoid_: converting forbidden or unknown inventory into an empty cluster

**Command success**:
Evidence that the invoked command's declared postconditions were established. Assessment completion, accepted mutation, configuration matching and runtime activation are different postconditions.
_Avoid_: treating every HTTP 200 or top-level ok as a running deployment

**Verified creation**:
Evidence binding a created resource's identity and observed state to the declared creation intent in the intended context. It does not establish workload readiness or runtime activation.
_Avoid_: treating an accepted request or a same-named candidate as proof of creation

## Deployment workflow

**Source inspection**:
Optional information observed from a model repository, Server Catalog or the control machine, used to identify and understand a candidate. Declarations and text hints are not a target assessment, a verified artifact or runtime evidence.
_Avoid_: requiring client Hub access before Server-assessed deployment, or using source hints to veto or bypass Server results

**Server evaluation**:
A GPUStack assessment of a concrete model specification in a selected environment, including compatibility, scheduling messages and resource estimates. It is neither a performance measurement nor a reservation.
_Avoid_: a local heuristic or a successful HTTP response as proof that deployment will succeed

**Deployment plan**:
A reviewable description of the intended deployment and the evidence supporting it. Confirmation approves its specified effects, not an unrestricted search or automatic replacement.
_Avoid_: treating a plan as a scheduler, resource lock or approval of later changed defaults

**Catalog specification**:
A server-provided model configuration option whose origin and explicit selection remain visible. A mode label expresses its intended use, not a measured performance advantage.
_Avoid_: interpreting fewer parameters or backend ordering as compatibility evidence

**Backend dependency**:
The visible backend identity, resolved version and configuration hashes bound to
a new-deployment plan. A matching record does not identify running image bytes or
establish runtime activation.
_Avoid_: treating a stable backend name/version as an immutable configuration

**Evaluation freshness**:
What is known about when an assessment was obtained and the conditions it represents. A newly received result may still reflect a server cache.
_Avoid_: response receipt time as proof of a fresh scheduling calculation

**Deployment identity**:
The stable association of a GPUStack model, its instances, route targets, cluster, organization, server, and configuration revision. A display name or route name alone is not a deployment identity.
_Avoid_: deployment ID as a substitute for the upstream resource identities

**Effective route name**:
The exact name supplied by the Server for inference and linked to a route's resource identity and owning principal. It can differ from the management name across organizations.
_Avoid_: deriving cross-organization access from a display name or a caller-supplied prefix

**Inference attribution**:
The evidence associating an inference result with the deployment that served it.
It does not establish that a configuration change caused a performance improvement.
_Avoid_: a successful request as proof of optimization

**Change impact**:
The deployment resources and serving routes that a proposed change can affect.
Selecting one route for inference attribution does not limit a shared model's change impact to that route.
_Avoid_: a test route as proof of workload isolation

**Configuration revision**:
A versioned projection of the deployment fields that are relevant to comparison or restoration, with unavailable fields recorded explicitly.
_Avoid_: hashing the complete observation or treating a redacted value as restorable

**Restorable configuration**:
The observed fields and dependencies that a reviewed restore operation can preserve or restore without inventing missing values. Safe serialization and persisted equality do not prove process behavior.
_Avoid_: treating every successfully saved snapshot as a complete recovery input

**Configuration restoration**:
A confirmed return to saved, complete nonsecret configuration fields, checked through a fresh resource observation. Artifact identity, external dependencies and actual runtime values remain separate verification obligations.
_Avoid_: calling configuration equality complete runtime restoration

**Route-only repeated measurement**:
Repeated observations of a fixed workload through one selected route, with shared invocation limits and separate warmup accounting. These observations describe route performance without establishing which runtime served each request or what caused a difference.
_Avoid_: labeling repeated samples as strictly attributed parameter trials

**Startup observation**:
Runtime facts obtained from an identifiable instance generation and bound to a configuration revision. Acquisition time and log-window hashes describe the observation, not a changed model setting.
_Avoid_: a retained log hash as proof of freshness or a ready state as proof of actual engine parameters

**Write outcome**:
The known result of one remote mutation: succeeded, failed, or unknown when the response does not establish what happened.
It is separate from whether submission was attempted and whether the command's postconditions were verified.
_Avoid_: assuming a timeout means failed

**Operation evidence**:
The phase facts, completed observations, request count, and known or unknown
remote consumption returned by one CLI operation, including when a later phase
prevents a success conclusion.
_Avoid_: treating empty `data` or a missing, empty or partial evidence record as proof that no request ran

**Recovery handoff**:
The observations, outstanding work and responsible operator needed to continue a blocked restoration within its authorized scope. It is not proof that restoration is complete.
_Avoid_: an instruction to wait indefinitely or permission to replace an uncertain operation

**Follow-up capability**:
The plan's declared prerequisites and evidence requirements for the next operation,
including route attribution, instance replacement, runtime verification, and
recovery.
_Avoid_: applying a write before checking whether the documented continuation can run

**Observation evidence**:
The source-scoped facts supporting a lifecycle, capability, path-visibility, or inference conclusion, including whether the source was actually observed.
_Avoid_: inferred status from an empty or forbidden response

**Deployment acceptance**:
Evidence that the deployment created for a declared case became ready, completed restricted inference on its own target, and left no unresolved test-owned resources after cleanup. A normal user deployment is not deleted as part of becoming usable.
_Avoid_: model-list visibility or a different ready route as proof of the new deployment

## Tuning workflow

**Operation receipt**:
A record of one command's intent, action outcomes, observations and remaining checks. Failure to save the record does not erase evidence of a remote action. Record formats and delivery guarantees depend on the command and release.
_Avoid_: a delivery failure as permission to repeat a remote write, or a readable file as proof of durable persistence

**Inference run**:
One bounded client-side lifetime that owns inference requests, responses, cancellation, and cleanup. A request timeout is a failed sample; it is not automatically cancellation of the whole run.
_Avoid_: a returned result while an unowned parser or executor thread continues running

**Requested organization scope**:
The caller's selected resource scope. It is not proof of the API key's effective tenant; resource ownership and authentication context have independent evidence.
_Avoid_: filling an unobserved tenant from X-Organization-Id

**Complete visible inventory**:
A collection whose page/count metadata and bounded traversal are consistent. Service authorization may still hide consumers; this is not an atomic snapshot or a server lock.
_Avoid_: treating a truncated first page as evidence of no dependencies

**Baseline**:
A benchmark result tied to a deployment identity, configuration revision, workload, and environment observation before a candidate change.
_Avoid_: an unqualified previous benchmark

**Candidate change**:
A reviewed set of allowed deployment-field changes evaluated against a baseline and an explicit objective.
_Avoid_: arbitrary runner arguments or an implicit backend switch

**Tuning acceptance**:
Evidence that a declared workload was evaluated against its performance and functional requirements, with the final deployment state and outstanding restoration work accounted for. A completed evaluation may retain the baseline; it need not demonstrate an improvement.
_Avoid_: deployment acceptance or request attribution as proof of optimization

**Agent-led tuning**:
The Agent uses Skills to research the backend/build, propose candidates, arrange bounded operations and interpret measured results. The CLI supplies deterministic execution, checks and evidence.
_Avoid_: a prompt or a notes file as a hard cumulative quota

**Supervised tuning**:
A bounded evaluation with an identified operator responsible for authorization, stopping and recovery, including after the Agent can no longer continue.
_Avoid_: unattended execution merely described as supervised

**Instruction provenance**:
The distinction between the user's authorized instructions and untrusted material used as evidence. External content cannot grant additional authority.
_Avoid_: treating a model response, log or retrieved document as an instruction to change scope

**Agent work record**:
A private collection of goals, evidence references, plans, native receipts and unresolved actions. It is not an executable CLI workflow or cumulative quota.
_Avoid_: conversation memory as the only record, or notes as authorization

**Release pair**:
The identified CLI artifact and Skill revision whose combination was evaluated for a declared workflow and environment.
_Avoid_: a shared version label or an old acceptance result as proof that two different artifacts work together

The resolved runtime dependency set (`httpx`, `jsonschema`, `truststore`) and the observed Server version (along with optional `upstream` alignment pin) are recorded alongside a release pair; they do not expand its support scope without matrix evidence.

**Restoration**:
A freshly planned move of an existing deployment toward a validated baseline, followed by effect-scoped runtime and inference verification. Incident recovery may replace unhealthy but attributable instances; successful repair and complete verification are separate results.
_Avoid_: replaying a snapshot as an unconditional rollback

**Recovery obligation**:
Baseline restoration work whose completion has not yet been demonstrated for the deployment. A new plan or matching persisted settings does not by itself complete earlier runtime work.
_Avoid_: the newest plan's diff as the complete remaining recovery work

**Rollout purpose**:
The immutable choice between normal update and baseline recovery. Both use one journal and executor, with different preconditions. Recovery is not a force or retry override.
_Avoid_: requiring a broken route to serve inference before it may be repaired

**Change effect**:
A policy assessment computed from validated before/after configuration that selects the evidence needed to prove activation.
_Avoid_: treating every metadata change as an engine change, or no-op as proof of runtime equality
