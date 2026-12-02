# Server-authoritative deployment evaluation

Compatibility and scheduling estimates belong to GPUStack Server. The CLI binds the selected input to the returned assessment, presents it without inventing compatibility or performance conclusions, and retains its operation-safety guarantees. This implements the user's clarified product direction, rather than adding another local planning engine.

The bounded public evaluation operation is shared by new-deployment plan/apply/launch. The first public deployment plan uses version 1 and binds explicit cluster, submitted specification, safe Server proposals and one reviewed request. `ready` means ready for confirmation; `blockers` explain why execution cannot proceed. Ranked options and local risk scores are absent. Internal unpublished formats are not migrated. Artifact, real-Server and independent Agent acceptance remain separate from implementation.

## Ownership

Server owns backend/model/hardware compatibility, scheduling estimates, deployment state and authorization. Agent/Skills own user goals, explicit candidate selection, workload interpretation and whether to adopt or restore. CLI owns exact input validation, bounded transport, provenance, differences, confirmation, resource identity, private receipts, safe credential handling and unknown-operation outcomes. Retain fixed-instance rollout and runtime verification where Server has no equivalent proof; do not treat deterministic safety work as an optimizer.

This supersedes the future use of local backend ordering, parameter-count penalties and capacity ranking as planning authority allowed by the preference paragraph of ADR-0013. Preserve its other responsibilities and ADR-0014/0015/0016 protections. The model-evaluation part of the previously deferred PRD-CRUD-3 becomes a required replacement of the deployment-planning decision source. Server benchmark jobs and other deferred resource families do not become deployment-MVP requirements.

## One assessment path

Use the existing transport adapter for POST /v2/model-evaluations. The standalone command and new-deployment plan/apply share one implementation; no local optimizer, evaluator registry, cache or fallback decision engine is retained. Existing-model changes and recovery keep their own operation-specific evidence.

Start with one explicit cluster and one concrete specification. Do not enumerate environments or choose another backend implicitly. Retain server fields and their provenance; missing, contradictory, failed or forbidden evidence never falls back to a local compatible verdict. Preserve negative compatibility as a valid assessment rather than conflating it with a transport failure. A valid assessment is not permission to create.

`default_spec` is a proposal, not a trusted executable replacement. Review defaults against explicit user intent, preserve secrets through established secure inputs, and bind the exact reviewed request and accepted defaults in the plan. No silent backend, model, owner, GPU-selector or parameter changes. Unknown effective choices require clarification or a new plan; an old approval cannot authorize them.

Apply rechecks the same selected assessment and relevant identity before a new deployment write. Changed defaults or incompatible/unknown evidence stop before creation. Rechecking does not bypass Server caching or promise atomicity. Never resend a model creation because its response was lost.

## Review and execution are separate facts

Plan/apply is a CLI handoff for supervised or staged execution, not a Server requirement, resource reservation, signature, idempotency token or IaC state. Launch shares the same preparation and execution without serializing a temporary plan. Existing-model changes and recovery retain operation-specific evidence; their guarantees do not become prerequisites for every query or management command.

Name uniqueness is enforced by Server in its owner context. The CLI does not veto creation merely because another visible owner uses the same name. An accepted create is followed by one bounded raw model readback: verify the returned ID, known target owner and explicit persisted fields, allowing only documented representational defaults. Configuration match does not certify runtime parameters. Missing, contradictory or inaccessible readback preserves the accepted write and known model ID, returns a failure, and never deletes or recreates the model. Later observation failures retain completed verification facts.

New deployment creates the model and its same-name Server route through the create request; it has no hidden route-rename/compensating-delete stage. Ordinary route management is unchanged. Environment support is deliberately limited to reviewed non-secret process settings: positive decimal `OMP_NUM_THREADS`/`MKL_NUM_THREADS` and boolean-string `TOKENIZERS_PARALLELISM`. Unsupported environment content is not described as a Server incompatibility or automatically exposed. Opaque credentials and nonempty run commands remain outside this contract.

## Optional source inspection

`models inspect` supports model selection and source diagnostics. It is not required for an exact new-deployment request. Source declarations, backend/quantization hints, listed file sizes and revision labels retain their provenance without becoming Server compatibility or runtime proof. Server evaluates using its own access and caches; client metadata failures neither invalidate a valid assessment nor authorize bypassing a refusal. Local filesystem inspection describes the control machine, not Worker visibility. No second model loader or resource predictor is introduced.

## Deliberate limits

Evaluation is a POST that can cause metadata access, worker filesystem queries, scheduling computation and cache activity. It is not a deployment creation, but neither is it an offline or zero-cost inventory read. Request limits and errors must reflect that distinction.

The reviewed Server caches results and does not issue a reservation or complete placement proof. Do not turn its aggregate resource claim into a GPU assignment, a guarantee for every requested replica, or evidence that capacity is still free. A server timestamp or cache age not returned remains unknown. No cache-busting or retry loop is added.

The first migration concerns new-deployment planning. The evaluator does not expose an existing-deployment exclusion or mutation-delta contract in its request schema; do not invent one or subtract existing allocation locally to assess tuning in place. Existing candidate/recovery checks retain their limited scope until this use is independently validated.

## Rejected alternatives

Keeping two decision engines makes behavior depend on fallback order and sustains duplicate backend knowledge. Blind JSON forwarding loses user intent and failure facts. Deleting all checks because Server authorizes writes would discard CLI guarantees unrelated to compatibility. All three alternatives are rejected.

## Sources and scope

Reviewed against GPUStack v2.2.3 tagged [route](https://github.com/gpustack/gpustack/blob/v2.2.3/gpustack/routes/model_evaluations.py), [result schema](https://github.com/gpustack/gpustack/blob/v2.2.3/gpustack/schemas/model_evaluations.py), [evaluator](https://github.com/gpustack/gpustack/blob/v2.2.3/gpustack/scheduler/evaluator.py) and [model creation](https://github.com/gpustack/gpustack/blob/v2.2.3/gpustack/routes/models.py). These establish source semantics, not the present state of an unobserved server. No license decision, Server modification or deployment is authorized by this ADR.
