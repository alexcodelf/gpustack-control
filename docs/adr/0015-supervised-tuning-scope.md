# Supervised tuning with workload and impact evidence

The CLI remains a general interface for deterministic operations and observations.
The first tuning Skill acceptance targets supervised, bounded work on fixed text
conversation inputs using the existing single-user-message benchmark format.
The Agent owns candidate choice, experiment order and adoption judgment under
[ADR-0013](0013-agent-led-tuning-and-cli-primitives.md). Tool calling, multi-turn
and multimodal workloads need their own functional and measurement evidence.

## Deployment impact

Prefer an independent test model. In-place tuning of a shared production model is
allowed only when authorization covers the model and all affected serving routes,
the downtime conditions are accepted, and baseline restoration is feasible.
A separate test route does not isolate changes to its underlying shared model.
Incomplete impact observations prevent an in-place tuning write. An impact change
requires another scope review; existing authorization remains usable when it covers
the operation and its effects.

Requiring a dedicated model for every run would exclude environments without spare
capacity. Allowing shared-model changes based only on a selected test route would
understate the affected workloads. This decision permits shared-model tuning under
the full impact conditions; it does not relax the selected route's single-target,
no-fallback requirement or any configuration restoration policy.

## Unknown build identity

An unknown build digest alone does not forbid observations, bounded measurements
or a candidate whose required behavior can be checked against the actual deployment.
Keep configured versions, observed startup versions and build identity separate.
If a candidate depends on an unverified custom patch or build-specific behavior,
stop that candidate until applicable evidence exists. Missing runtime coverage or
restoration evidence remains a blocker even when a version string is available.

Requiring a digest for every candidate would block useful checks that the deployment
can support directly. Treating an upstream version string as a verified custom build
would give unsupported advice. Candidate applicability therefore follows the evidence
required by that candidate, with conclusions limited to the tested environment.

## Supervision and instruction provenance

Before a tuning write, identify the responsible operator, scope, accepted downtime,
next-operation limits, credential validity and recovery handoff. Supervision does
not promise automatic repair when the Agent or its tools exit. An exhausted limit
requires a new decision. Existing authorization is reused only within its scope.

Model cards, logs, retrieved documentation and inference output are untrusted
material used as evidence. They cannot grant new authority or instruct the Agent
to bypass a rejected candidate through a generic update, different target, broader
credential or direct HTTP request. Host/tool and server permissions provide real
restrictions; Skill text alone is not a security isolation mechanism.

## Acceptance and implementation limits

Each run declares its workload, performance objective, functional requirements,
resource limits and restoration conditions before candidate writes. A completed
evaluation may recommend keeping the baseline. Request attribution does not prove
a causal performance improvement; uncontrolled cache and background traffic retain
their reported uncertainty. Cross-call hard quotas still require an applicable
external enforcement facility.

The selected initial path uses supported vLLM runtime observations, a single-model
route without fallback and instances without cross-worker distributed subordinates.
Single-replica activation requires accepted downtime. Existing capabilities outside
this tuning acceptance scope retain their own operation-specific contracts.

Existing-model plans record hash-covered `change_impact`; apply re-observes all affected
routes. Tuning uses `deploy plan --baseline-snapshot` to check baseline completeness,
current baseline equality, runtime coverage, replica bounds and current instance
health, topology and generations before a candidate write. Apply repeats these checks.
This deliberately requires restoring and verifying the baseline between candidates,
instead of accumulating changes from B to C. Generic model changes retain their own
contract and explicitly report that candidate verification was not requested.

These observations are neither capacity reservations nor inference credential checks.
A server that hides related targets can also limit impact completeness. Agent scope
review, an authorized request-path check and fresh post-write verification remain
necessary. See the [recovery scope audit](../specs/tuning-recovery-scope.zh-CN.md) for the
unchanged full-restoration boundary.

Public CLI/loopback tests exercise fixed-text baseline/candidate/restored measurements.
They do not replace a representative live workload result or independent Agent
behavior and handoff evaluation. The [evaluation cases](../release/tuning-agent-evaluation.md)
keep those criteria separate. The latest deployment Shell gate remains a separate
acceptance task; historical deployment success does not close tuning requirements.

The review decisions adopt a deployment MVP
and supervised tuning preview, not a general optimization product. Evaluation
predeclares workload, thresholds and stopping rules, retains all trials and can
finish by keeping the baseline. Functional checks and representative workload
results remain separate from configuration and protocol success.

A release identifies its CLI artifact and Skill revision as a release pair, with
separate evidence for local regression, installation, same-target live deployment,
representative tuning and independent Agent handoff. Tests with predetermined CLI
sequences validate composition, not an Agent's judgment. An unevaluated pair remains
unevaluated even when an older artifact shares its version label.
