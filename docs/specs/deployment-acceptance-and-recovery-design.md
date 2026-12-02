# Deployment acceptance and cross-plan recovery design

After deploying a local model, the user needs evidence that this deployment can generate a response. After restoring a candidate, the user needs evidence that the running engine no longer uses the candidate settings. Both workflows connect control-plane results with runtime observations.

Task 18 has a same-target CLI generation and independent cleanup implementation. The 2026-09-20 installed-wheel acceptance records a successful new local-path deployment and restoration of the paused original model; other builds and sources need separate evidence. Task 19's session-budget work is cancelled after removal of the unshipped coordinator. The cross-plan section below is retained as a historical proposal, not an implemented repair or required new orchestration. Independent runtime verification remains in scope.

[简体中文](deployment-acceptance-and-recovery-design.zh-CN.md). Trade-offs are recorded in [ADR-0011](../adr/0011-same-deployment-acceptance.md) and [ADR-0012](../adr/0012-recovery-obligations-survive-replanning.md).

[ADR-0013](../adr/0013-agent-led-tuning-and-cli-primitives.md) removes the experiment
coordinator and compatibility layer. Agent/Skills own tuning choices and sequencing.
Same-target deployment acceptance remains required independently of optimization.

## Scope and decisions

Deployment MVP ends with a ready model/route and one bounded text-generation request using restricted credentials on that same new deployment. `access show` and `/v1/models` visibility do not prove generation. A normal deployment retains the user's resources; an acceptance fixture additionally cleans up resources that it created.

Cross-plan recovery covers the existing single-target reviewed vLLM scope. Recovery still requires a freshly reviewed plan and explicit confirmation. A no-op describes a control-plane write, not an already running engine. A genuinely verified no-op may still avoid replacement.

No new CLI command group, database, resident coordinator, automatic search, budget expansion or deliberate fault injection into the shared server is introduced. Existing protocol parsing, configuration revisions, deployment identity, credentials and one-time deletion mechanisms stay in place.

| Decision | Selected | Alternatives rejected |
| --- | --- | --- |
| Who owns deployment acceptance | Deepen the existing CLI acceptance module; shell aggregates evidence | A shell-only smoke distributes identity and cleanup rules; a generic framework adds unnecessary scope |
| How remaining repair survives plans | Retain original plans, receipts and rollout journals; independently verify current runtime | Task 19's session-budget assessment is cancelled; a new coordinator would duplicate execution |
| Public commands | Existing deterministic deployment, measurement and recovery commands | No experiment compatibility layer or replacement optimizer |
| Record format | Reuse existing plan, operation and observation associations | No event bus or second state ledger; missing evidence remains unknown |
| Completion | Separate design, implementation, local, live and installed-artifact evidence | Do not combine old builds or unrelated targets into a new pass |

## Deployment acceptance

### Workflow

```text
Pin tested build, authorized environment, exact local path and resource scope
  -> create and review a plan
  -> apply once and record new model/route/target identity
  -> wait for this deployment and observe ownership
  -> obtain restricted credentials for this route
  -> models smoke completes generation; recheck target association
  -> clean up test-owned credentials and deployment, observe residual resources
  -> aggregate stage evidence
```

The automated case currently creates a 120-second restricted key in a separately authorized `access create` step, passes its value to `models smoke --api-key-stdin`, and cleans up only that case-owned key. Raw credentials are not placed in arguments, logs or evidence. Existing-key mode is not implemented by this case; independent smoke commands still support private key files. A lost creation response does not justify another creation or an assumption that no key exists.

Use the exact source, cluster and backend. Insufficient capacity blocks the case; do not change models or stop unrelated deployments. Using existing model capacity requires separate target-specific authorization and restoration responsibility. A preexisting name collision must not be mistaken for a new test-owned deployment.

### Module and interface

The acceptance module exposes one deterministic case input and one evidence output. Inputs describe the tested executable/build, connection references, exact model reference, authorized scope, stage budgets and private output directory. Raw credentials are not serializable case fields.

The implementation owns plan extraction, target association, smoke validation, cleanup inventory and partial failure handling. The shell must not infer success by scraping prose. The existing subprocess CLI adapter is the seam; the same adapter can reach loopback HTTP or an authorized real server. Do not add a test-only plugin registry or bypass the public CLI with domain helpers.

This concentrates success rules for locality and reuses the workflow in local/live checks for leverage. Deleting the module would distribute those rules back into callers rather than remove their complexity.

### Evidence and failures

Associate the build digest, dependency/backend version observations, redacted environment, plan ID/hash, new model/route/target, stage observation times, scoped credential metadata, smoke request count/completion and cleanup results. Missing observations remain unknown.

`current_build` binds both the imported CLI source and the acceptance module/runner scripts, and records installed `gpustack`, `httpx`, `jsonschema`, `pydantic` and `truststore` versions. Missing distribution metadata stays null; this is not a complete dependency lock or backend-version attestation. Changes to the acceptance implementation invalidate build equality even if product source is unchanged.

A failed smoke retains the CLI's bounded request count, route identity and HTTP rejection status when available. A lost CLI response records an unknown count rather than zero. Transport uncertainty remains explicitly unknown, and no generated text or raw failure payload is copied into the report. Cleanup still runs independently.

Before each CLI call the case saves its intent; on response it atomically saves safe
identity and request facts. Verified ownership is recorded separately in `owned_resources`.
Unfinished execution has `handoff_required=true`; names never fill unknown IDs. Neither
stdin, raw keys nor generated text is copied into the stage report.

Apply also writes an independent private receipt through the existing `--result-file`.
The shell retains `${GPUSTACK_RELEASE_EVIDENCE_FILE}.stages.json` and its appended
`.apply-result.json` outside the temporary-log cleanup. Existing paths are not reused.
A persistence failure stops new remote operations, including cleanup; the operator
uses retained facts and the original context for read-only reconciliation.

Forced termination does not automatically restore or resume. The last intent may
already have reached the server, so inspect original resources instead of replaying
the whole case. Saved acknowledged stages can be handed off; local persistence is
not atomic with remote mutations and supplies no server-side exactly-once guarantee.

Use the existing smoke protocol completion rules, not an exact `OK` text assertion. HTTP 200 or the first SSE fragment alone is insufficient. Observe model/route/target before and after inference; a different ready route or fallback cannot stand in for the created target.

Keep stage results separate from overall acceptance. After a deployment or inference failure, attempt independently authorized cleanup for identified test-owned resources. A cleanup failure must not erase the primary error or prevent recording other independent cleanup attempts. Unknown writes permit bounded observation, not implicit retry.

A pass requires all mandatory stages to be associated and successful, with no unresolved test-owned residual resources. A normal deployment is not automatically deleted. Acceptance grants no commit, push or release authority.

Preserve script exit semantics: 0 for pass, 1 for failure, 2 when required live acceptance was not run. Version expanded evidence semantics explicitly. Old records keep their original scope; do not fabricate historic smoke. Skipped or unexecuted work is not passed. Release evidence must also identify the installed artifact/build; source tests do not prove wheel installation.

### Required cases

| Case | Expected |
| --- | --- |
| New deployment ready, generation and cleanup complete | Pass, all evidence on the same new target |
| `/v1/models` visible but generation fails | Fail; retain visibility success separately |
| Another route responds, or target membership drifts | Reject attribution |
| Empty/truncated stream, timeout or unsupported model task | Existing smoke failure semantics and consumption accounting |
| Lost model/key creation response | No resend or name-based ownership assumption; unknown residual state |
| Inference succeeds but key/model cleanup fails | Overall non-pass; independent cleanup results retained |
| An accepted write outlasts local waiting | Observe the same resource; no replacement creation |
| Source-only/old evidence, skipped live or mismatched installed artifact | Do not pass the corresponding release scope |

Negative scenarios primarily use native CLI subprocesses and loopback HTTP. Isolated script aggregation tests may substitute the executor, but are not CLI or live acceptance evidence.

## Cross-plan recovery

> Historical proposal, superseded by ADR-0013: no session-budget assessment or compatibility executor will be implemented. Task 19 is cancelled, not passed. The no-op/runtime distinction and independent journal/verification checks still apply.

### Independent command workflow

After a restore PUT response is lost, read the same deployment and generate a new restore plan only after reviewing those facts. An explicit no-op apply can produce a new receipt without repeating the PUT; it does not repair the old receipt. Run `models restore-verify` against that plan/receipt. If current engine parameters still differ, keep the baseline and original records, then review `models rollout plan --purpose recovery --snapshot-file BASELINE` for the remaining instance replacement. Do not substitute ordinary smoke for this runtime check.

An uncertain instance DELETE remains tied to its original rollout file. Use `models rollout status` followed by confirmed `--observation-only` when there are no pending deletions; never create another journal to resend the uncertain DELETE. Once replacement and fresh bound runtime/inference verification succeed, a further no-op verification may omit rollout without causing a restart. No cumulative budget guarantee is provided by these standalone calls.

The public CLI/loopback regression is `tests/unit/test_replanned_restore_cli.py`; it preserves the lost receipt, observes the same journal, and checks the exact PUT/DELETE counts. This is local evidence, not a new shared-server run.

### Recovery obligations

A Recovery obligation is baseline restoration work not yet demonstrated complete. It belongs to the original baseline, deployment identity and relevant executed or uncertain operations, not only the newest plan.

The regression is a candidate engine at 131072, a restore PUT persisting 262144 with a lost response, and a fresh no-op plan after reconciliation. No repeat configuration write is needed, but activation and verification remain. In the fixture with 20/80/40-second step allowances, protection must not fall from 140 to 40 seconds. Once no-op confirms that another write is unnecessary, at least 80 + 40 = 120 seconds remain protected.

### Module and interface

Deepen a shared recovery assessment in `experiment_requirements.py` for `run`, `reconcile`, `resume` and historical summaries. Its conceptual interface takes a validated session plus an optional proposed step, and returns remaining work, evidence references, unknown reasons and protected admission allowance. It computes only; it neither reads the network, mutates the record nor executes recovery.

The existing admission code constructs the proposed step; a caller-provided restart boolean is not evidence. Separate this invocation's maximum cost from allowance required after it, avoiding double reservation of the same stage. `budget_view` continues to own spent/reserved/unknown accounting, and the existing locks/journals own effects.

Keep interface field names internal during implementation. This design introduces no public JSON schema or callable command. Explanatory output may extend the derived summary, using the same assessment rather than recomputing rules in presentation code.

### Derivation rules

Use operations associated with the active baseline, plan differences, `write_started`, receipts, reconciliation, rollout and bound runtime evidence. A known prewrite rejection introduces no new obligation. Known or possibly dispatched engine-changing effects retain the corresponding recovery work.

Multiple plans for the same baseline and target are attempts, not multiplied work. A new no-op, replacement of `active_apply`, or control-plane equality cannot discharge inherited obligations. Correlate identity and configuration; never infer chronology from operation-ID ordering. Missing reliable chronology, timestamps or references remain unknown with conservative protection.

A completed correlated rollout can finish a physical replacement step without proving every parameter or inference result. Fresh runtime evidence bound to the baseline can demonstrate that no replacement is needed. The final restricted inference remains a separate validation. Drift, stale logs or another target's evidence cannot discharge the obligation.

Verified restoration does not refund unknown historical consumption or relabel the original operation succeeded. Recovery work and consumption settlement remain distinct. A new baseline still requires checks for unresolved writes and fresh state.

### Admission and compatibility

Policy v3 supplies explicit stage allowances. A restore apply must leave activation and verification funding; a rollout must leave verification funding; optional reconcile cannot consume necessary physical-repair funds. A known no-op receipt may remove a needless write allowance, not unproven activation allowance.

Policies v1/v2 stay readable and cannot acquire invented per-step limits. Missing legacy evidence stays unknown without silent format/hash migration. Prefer derivation from existing associations. If implementation proves an essential association cannot be expressed, address it through an explicit versioned contract rather than an unplanned mutable flag.

Exhausted budgets still block. Do not automatically exceed them or bypass the session through standalone commands. Return saved identity and the blocking reason for a separate user decision.

### Required cases

| Case | Expected |
| --- | --- |
| Candidate active, restore PUT response lost, then no-op replan | Persisted baseline with candidate engine still protects activation and validation |
| Repeated new no-op plans | Neither discharge nor multiply the same inherited work |
| Optional observation would consume activation funds | Reject before effect; session unchanged |
| Fresh baseline runtime and stable generation verified | No replacement required; no deletion merely to clear an obligation |
| Replacement completed but parameters mismatch, or smoke alone passes | No full restoration success |
| Wrong target, old logs, missing time or generation drift | No discharge from incomplete evidence |
| Final restoration verified with historical consumption unknown | Recovery may finish; unknown allowance stays retained |
| V1/v2 records, repeated IDs and observation-only resume | Preserve compatibility and no-resend behavior |

## Delivery and validation

Task 18 uses `tests/live/deployment_acceptance.py` through native CLI subprocesses. The release script validates per-stage evidence and tested source identity from the same run, not merely exit zero. Task 19 is cancelled with the session executor; result-storage restructuring is not a prerequisite.

Record design, implementation, focused/full local checks, current-build live evidence and installed-artifact evidence separately. Deployment MVP need not wait for the entire tuning extension. The removed policy-v3 session executor is not part of the release scope.

The existing 1078-test result and historical 94→95→96 roundtrip retain their original scope. This design work did not access the server or validate the new rules. This document and ADRs own success criteria; `.scratch` holds task progress and raw evidence references.

## Design references

The selected process follows [improve-codebase-architecture](https://github.com/mattpocock/skills/blob/main/skills/engineering/improve-codebase-architecture/SKILL.md). [Codebase-design](https://github.com/mattpocock/skills/blob/main/skills/engineering/codebase-design/SKILL.md) defines module, interface, seam, adapter, depth, locality and leverage. Compare caller complexity, not file or line counts.
