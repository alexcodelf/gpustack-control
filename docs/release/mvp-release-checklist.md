# Deployment MVP candidate handoff

Internal test addresses are redacted as `<GPUSTACK_URL>`; the original addresses remain in private acceptance receipts.

Evaluate one identified CLI and Skill pair: plan an exact model reference, execute explicitly, verify readiness and restricted text generation on that same new deployment, then remove acceptance-owned resources. Normal user deployments are retained. Tuning benefit, independent Agent behavior and other source/backend combinations have separate acceptance requirements.

[简体中文](mvp-release-checklist.zh-CN.md). See the [deployment acceptance design](../specs/deployment-acceptance-and-recovery-design.md) and [Server integration contract](../contracts/server-integration-contract.md). Historical upstream handoffs and private task records do not approve this candidate for release.

New deployment uses [Server-authoritative evaluation](../adr/0017-server-authoritative-deployment-evaluation.md), a first-public version 1 plan with one reviewed specification, and post-create configuration readback. Full source regression, installed-artifact identity and real same-target generation/cleanup for a fixed wheel are recorded in the 2026-09-22 acceptance. That result applies to its named build and environment. The Shell wrapper, independent Agent behavior and publication approval remain separate.

The October 6 main-workspace 0.1.0 acceptance records full source regression, clean installation, installed-entrypoint testing and same-target `local_path`/vLLM generation and cleanup for a new fixed wheel. Existing models retained their observed configuration, replica counts and instance identity. Independent D1-D3, hosted CI for this uncommitted build and publication approval remain unexecuted.

The October 7 SGLang small-model acceptance reused the October 6 wheel and completed same-target `local_path`/SGLang 0.5.15.post1 generation and cleanup on the `.env` Server. The initial 30-second timeout remains failed; a separate case passed with a 90-second limit. Scope is limited to the named model and environment, with independent D1-D3 and publication conditions unchanged.

The October 7 all-command live check recorded actual invocations of all 63 commands on the same fixed wheel: 57 passed, 2 failed, 3 locally blocked, 1 partial. It added evidence for normal vLLM configuration change and recovery, SGLang launch and generation, and restoration after Worker label and cluster name changes. Both native target HTTP 404 results and the default transition gap remain. Temporary resources were removed; results cover the listed scenarios without all-command or release certification.

## Requirements for a new candidate

The September 27 follow-up
confirms four successful hosted CI jobs for the current Git HEAD, not the
uncommitted candidate. Read-only Server preflight, additional installed-entrypoint
regressions and repeated timeout sampling have separate evidence. The subsequent
safe-cluster acceptance
completed generation, cleanup and original-deployment restoration for its named
wheel, not for later runtime changes. Independent D1-D3 and publication approval
remain open.

The first-release promise follows the [support matrix](../contracts/upstream-support-matrix.md),
not the number of implemented commands. The September 25 acceptance
adds fixed-artifact deployment and failure-recovery evidence; the 256 candidate
and all-command audit remain unsuccessful. It does not replace complete local
regression, installed-entry checks or independent D1-D3.

The September 26 acceptance records four-source deployment and successful normal-candidate, recovery and real-terminal workflows for a newer fixed wheel. Its separate command ledger has 56 passed, 2 failed and 5 blocked. The 256-context failure was not retested; independent D1-D3 and hosted CI remain unverified.

The project uses MIT. Before publication, confirm the maintenance owner, official
naming, release version and distribution permissions in the handoff.
D1-D3 remain `not_run` until an
independent authorized operator supplies their records; hosted CI and publication
approval cannot be inferred from local checks. Deliver the wheel, constraints,
the `gpustack-model-ops` Skill, referenced documents, hashes and sanitized evidence together.

Freeze the source, Skills, constraints and acceptance scripts and record their hashes. Collect each stage below for the same candidate. Unexecuted stages remain unverified; the historical passes later on this page cannot fill those gaps.

| Stage | Required candidate evidence |
| --- | --- |
| Source regression | Full tests, static checks and file hashes, including v1 plans, failed creation readback, key identity/restriction rejection, cleanup unknown/retained-key cases, cross-page read deadlines, TLS and limited environment settings |
| Artifact | New wheel hash and source-content comparison; clean install, resolver report and module origins |
| CLI composition | Actual installed entrypoint and wire trace, with assessment, creation, readback, same-target generation and cleanup separated |
| Real Server | Current artifact, target and permission/capacity admission; real generation, temporary cleanup and original-deployment state |
| Agent/publication | Independent Agent outcomes and publication approval, neither inferred from source tests |

This checklist defines completion criteria. Results belong to the corresponding artifact receipts; incomplete current evidence does not approve an MVP release.

## September 27 local timeout investigation

The local candidate investigation
adds actual exit/signal diagnostics and installed-entry coverage, and repairs
deterministic alarm teardown cases. It does not close the historical evaluation
failure: that record lacks the actual exit code. That candidate's source exits
with `SIGALRM` in an isolated 10-microsecond repeated-deadline probe. This is a
separate reproducible release blocker, not proof of the historical cause.

Wheel `cf717bc075b85f8ca0129ad1dd92aa7e5153421ddcfc6dc4aac21f74b2e8a0b6`
has matching source/wheel/installed runtime contents and local validation evidence,
but is not release-ready. No live Server operations, hosted CI run, independent
D1-D3 or publication were performed for this build. Historical passes and repeated
successful timeout samples cannot override the retained signal failure.

The sender-lifecycle follow-up
replaces the kernel timer with a cancellable sender that is joined before signal
state is restored. It records a deterministic failure/pass comparison and
source/installed evidence for wheel
`e9a0cc0d753ed5c469734ea5acf7826b49d9f3d318d3a7b72727834f625bf387`.
The historical evaluation event remains `cause_unconfirmed`; its missing exit
code cannot be reconstructed from successful replays. Hosted CI, independent
D1-D3 and real-Server acceptance for this new artifact remain unexecuted.

## September 27 query-budget candidate

The query-budget follow-up adds
command-wide deadlines to `routes list/get` and `clusters list/get`. Candidate
`19683e7312f3a08250aa45e3e83105732ec805d2e4580c6a4f5234c11c9a7ced`
also excludes 49 legacy `gpustack_control` files found in the local build cache.
The installation verifier now rejects unexpected Python packages instead of only
comparing the two expected packages. The earlier candidate's package-identity
check did not cover those extra files; its historical test results remain scoped
to that artifact. See the new record for completed local checks and unexecuted
hosted CI, real-Server, independent D1-D3 and publication gates.

## September 27 ADR-0019 candidate

The ADR-0019 implementation record
tracks verified route/target creation, route-wide fallback observation and four
reviewed neutral configuration values. Its wheel SHA-256 is
`e78602e831b442b0b156952d238fa381cbb9c9f3d9fb795885f7fe45c46aae61`.
Source regression, clean-install identity, installed CLI loopback tests and
companion-material hashes are recorded separately for this candidate.

No real Server or independent D1-D3 acceptance was performed for this wheel.
The two historical native HTTP 404 failures and five unexecuted infrastructure
writes remain open acceptance gaps. Local repairs do not clear these release
gates; the implementation remains uncommitted and no release is approved.
The complete confirmation run passed, but an earlier intermittent evaluation
timeout test failure remains undiagnosed and is retained in the candidate record.

Follow-up decision on 2026-09-27: defer the two native target 404 failures as a
Server-side issue until the test Server is upgraded, then retest under the
[support matrix](../contracts/upstream-support-matrix.md). They are no longer active CLI repair
tasks but remain uncertified. This decision does not change historical
acceptance results or other release conditions.

## Freeze and reuse evidence by impact

The later source safety follow-up
blocks Worker deletion even with an empty model inventory. It changes runtime
behavior and companion guidance; the ADR-0019 wheel above does not contain this
restriction. Its frozen hashes and results remain historical. Local regression
of the follow-up does not replace a new wheel, clean install or live acceptance.

Cluster deletion was also deferred and locally blocked in that September 27 cycle (`reason=cluster_deletion_scope_unverified`). The current `81`-command CLI surface removes those blocked stubs (`execution_restrictions: {}`) and leaves cluster and Worker destruction in the GPUStack Web UI or IaC. Safe cluster destruction remains outside the initial deployment release.

Close related behavior fixes before freezing a candidate. Preserve the complete
CLI/Skill reference set, source and wheel hashes, lockfile, constraints, resolved
dependencies, acceptance scripts and intended Server/platform scope. A new
candidate identity must not overwrite the bytes of an earlier delivered pair.

| Change after a freeze | Required revalidation |
| --- | --- |
| Runtime, dependencies or deployment behavior | New artifact identity; full source regression, clean installation and affected installed/live cases |
| Skill command order, authority or result interpretation | New pair identity; relevant documentation/command tests and affected independent Agent cases; unchanged wheel evidence remains identifiable separately |
| Prose-only correction with no command or semantic change | Record reviewed diff and hashes, run documentation checks; byte-identical wheel evidence may be referenced with its original scope |
| Acceptance implementation | Validate the changed verifier and record its result separately; do not rewrite old raw evidence |

One execution may supply multiple stages only when it independently satisfies
each stage's requirements. A loopback generation cannot become a real GPU pass.
D1 uses the selected real certification environment; D2/D3 may use isolated,
verifiable refusal/lost-response records. All remain independent-operator tasks,
not a rerun by the implementation author. This reuse policy cannot fill missing
stages, broaden supported environments or grant publication approval.

## Supported scope and release pairing

Record the wheel/hash, source digest, Skill file hashes, acceptance implementation, dependency resolution and platform separately. Runtime package metadata declares only pure-Python `httpx`, `jsonschema`, and `truststore` ([ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md), zero runtime `gpustack` or `pydantic` imports, with `gpustack==2.3.1` isolated to `[dependency-groups].upstream` for schema-alignment tests supporting GPUStack Server `v2.3.0` and `v2.3.1`). Installable dependency ranges are not a tested compatibility matrix.

| Scope | Evidence boundary |
| --- | --- |
| Existing installation/live evidence | macOS arm64, Python 3.12.12, pure-Python native HTTPX runtime (`httpx==0.28.1`, `jsonschema==4.26.0`, `truststore==0.10.4`), plus optional upstream schema pin `gpustack==2.3.1`. On `2026-11-30`, `main` commits `7fd0737` and `41fa413` (identical `148`-file, `81`-command runtime surface across `17` top-level groups, `79` dedicated `--pretty` renderers, `22` write-confirmation commands with `20` canonical `--yes` and `2` canonical `--confirm` aliased across all `22`, `0` locally blocked stubs with `execution_restrictions: {}`, `22` `--dry-run` commands, `7` `--output jsonl` streaming commands combining `1` `--follow` and `6` `--watch`, `10` `--sort-by` list commands all backed by upstream `uses_order_by=True`, `43` `api_surface` entries, and `workers update` narrowed to `--maintenance`/`--maintenance-message`) passed local regression (`5651` unit tests and `420` subtests on `7fd0737`; `5655` unit tests and `420` subtests on `41fa413` against `gpustack==2.3.1`), isolated pure-Python wheel verification (`gpustackctl-0.1.0-py3-none-any.whl`, SHA-256 `83b242e8aa1262257c59846f49ecccbf4240cad52176c07f1f1746df7770916a` on `7fd0737`), hosted GitHub Actions CI (`9/9` across runs `46333210528` through `46421047432`), and live `v2.3.1` acceptance on `<GPUSTACK_URL>` ([validation summary](validation.md)). That live pass covered Tier 1-2 (`--readonly` `4/4`, `--capability-check` `6/6` x2, `--scoped-key` `1/1`, `--isolated-writes` `1/1`, `test_v231_live_e2e.py` `12 passed, 2 skipped, 17 subtests`, plus `route-targets update --max-running-requests` and `--clear-max-running-requests`), empty-node `workers update --maintenance enabled/disabled`, `scripts/run_live_smoke.sh --strict --local-path-apply` (`335.68s`), `sh scripts/run_tuning_release_gate.sh --live` (`923.79s`, `exit 0`, `acceptance_problems=[]`, `residual_resources=[]`), `--hf-apply` (`348.1s`) and `--modelscope-apply` (`360.73s`) on `Qwen/Qwen2.5-0.5B-Instruct`, and a full direct-CLI `local_path`/vLLM tuning, attributed `models benchmark --trials 2`, rollout, `runtime verify`, `restore-plan`/`restore-verify`, `models update`, `models restart`, and `models delete` lifecycle with `id=30` restored and zero drift. Live `models file-reset`, non-LLM `models smoke`, Catalog apply, Ascend NPU model execution, multi-worker distributed PD instances, Linux client live runs, independent third-party blind `D1-D3` (`independent_blind_agent`, `#6`), remaining host-agent `external_validation` (Claude Code live model turn, Cursor, and independent third-party host runs; `npx skills@1.7.4`, Codex `0.169.1`, Pi `1.5.0`, and Claude Code `2.1.317` startup discovery passed locally on `2026-11-30`), and official version/tag/ownership sign-off (`#43`) remain `not_run`. Historical `2038acd` (CI run `46283219597`), `6e47bb1` (CI run `46248516613`), `8dd3eb1` (`115`-command surface, CI run `46144398855`), and September `v2.2.3` candidate records appear in [validation.md](validation.md) and below as historical context. |
| Bounded synchronous operations | Require a POSIX main thread and an available timer. Installation does not establish native Windows or embedded worker-thread support; other platforms need separate acceptance. |
| Assessment and runtime | Evaluate Server assessment, persisted configuration, readiness, smoke and parameter activation separately. A startup version is not a build digest. |
| Existing deployments | Ordinary observations and explicit operations do not share a universal full-restoration gate. Supervised changes and attributed repeated measurements retain their own completeness requirements; customer configuration coverage remains unmeasured. |
| Independent operator | [D1-D3 task cards](tuning-agent-evaluation.md) cover completion, refusal and unknown-write handoff. Unexecuted cases remain `not_run`. |

Synchronous reads combine transport I/O limits, a timer signal and a monotonic check before accepting the result. A callback swallowing the interrupt cannot turn a late result into success. This is not a process watchdog capable of forcibly interrupting arbitrary C extensions; see [Python signal rules](https://docs.python.org/3.12/library/signal.html). Per-operation waits are not cross-call hard budgets.

## Q1–Q6 revision candidate: 2026-09-22

The revised wheel SHA-256 is `153f65441ae1dab775c92206049cc1dc45c927ca3f815beb56a2cf3b98207b7a`; all 96 packaged Python files match the runtime source. It includes explicit HTTPX/truststore dependencies and rejection of late synchronous observations. The preceding complete log and JUnit record contain 1433 passed, 103 subtests passed and two dependency deprecation warnings. All 288 recorded hashes matched when work resumed; an unfinished summary still saying running was not treated as the test outcome.

This continuation tightened integer evidence checks and added four fault cases. Q1–Q6, release rechecking, file handoff, dependency and documentation coverage passed 159 tests and 44 subtests, without runtime changes. This is a complete baseline plus targeted change validation, not another final full-suite run. The installed entrypoint also completed 27 local CLI calls with private plan, receipt and stage-report cross-checking.

At 21:32:40–21:36:54 UTC on 2026-09-22, that same revised installation completed local_path/vLLM acceptance on `<GPUSTACK_URL>`, cluster 1, Worker 3. Model 41, route 66, target 59 and temporary restricted key 65 passed configuration readback, readiness, one streaming generation and cleanup, leaving no case-owned residuals. The case and original-deployment before/after observations used 25 CLI calls; admission, planning and supplementary diagnostics are separate. Model 30 was not modified, and instance 100 and the observed configuration hash were unchanged. This does not prove original-model restoration or absence of performance impact.

The complete Shell `--live` wrapper and independent Agent evaluation were not run. D1–D3 remain `not_run`; representative existing-configuration coverage and tuning benefit retain their separate milestones. Earlier candidate results below retain their own build identities and scopes rather than approving this revision.

## Verified candidate: 2026-09-22

Wheel SHA-256 is `e689692a65c6f3a7891e4e88f046e65cf2be4565b91dce470873cc475c5e462d`; all 96 Python files match tested source. Complete regression produced 1398 passed and 103 subtests passed. Subsequent changes only corrected Skill documentation and added six documentation cases; the related suite passed 40 tests and 44 subtests.

The installed live case passed: model 40, route 65, target 58 and temporary restricted key 64 completed one streaming generation and cleanup with no case-owned residuals. Original model 30 and instance 100 had unchanged observed state. See the dated record for commands and build boundaries. This is not a complete Shell `--live` wrapper pass, independent Agent result or publication approval.

## Historical candidate: 2026-09-21

The 2026-09-21 candidate retains internal version `0.1.0`. Its wheel SHA-256, not that shared version string, identifies the uncommitted build. No runtime source, Git tag, commit or publication was changed in that historical closeout.

- Wheel: `gpustackctl-0.1.0-py3-none-any.whl`
- SHA-256: `5a61103d4989a86d742ac76900d0a5835e32b95889d2079a628f08daa92a2ff7`
- All 98 packaged Python files match the tested runtime source.
- Companion material: version constraints, dependency installation report, Skill file hashes, acceptance implementation hashes and this checklist.

The installation combination is macOS arm64, Python 3.12.12, GPUStack SDK 2.1.2, HTTPX 0.28.1 and Pydantic 2.13.4. Other dependencies were resolved in a new environment. The declared dependency range is not an all-version or all-platform support claim.

## Install and exercise the artifact

For a new candidate, run from the repository root with the actual wheel in `dist` and ship [constraints/mvp.txt](../../constraints/mvp.txt). A standalone release directory must supply those same relative paths:

```bash
python3.12 -m venv .venv-mvp
.venv-mvp/bin/python -m pip install --constraint constraints/mvp.txt ./dist/gpustackctl-0.1.0-py3-none-any.whl
.venv-mvp/bin/python -m pip check
.venv-mvp/bin/gpustackctl --help
```

`constraints/mvp.txt` pins the selected integration and certificate-trust dependencies, not a universal dependency lock. The full resolution is retained in the installation report. Do not add the development source to `PYTHONPATH` or reuse its environment through a `.pth` file.

For the historical 2026-09-21 candidate, clean installation, package-origin verification and `pip check` passed. The installed console entry completed 36 CLI subprocess calls against local HTTP: failed-plan rejection, known key metadata retention, valid restoration and same-new-deployment readiness, one restricted streaming generation and cleanup. The case left no test resources. This proves the artifact workflow, not live GPUStack generation or independent Agent performance.

## Admit and finish the live gate

Before executing the complete Shell gate, use the CLI to check the server, exact worker-visible path, capacity, baseline and restricted credentials needed to verify restoration of any existing model. The execution environment must permit the authorized operations. Never pause the original deployment before these prerequisites are established; do not bypass tool rejection with direct HTTP, broader credentials or another tool.

Once the prerequisites and authorization are in place, use the existing entry point:

```bash
GPUSTACK_RELEASE_EVIDENCE_FILE=/absolute/private/path/release.json \
GPUSTACK_LIVE_LOCAL_PATH_MODEL=/absolute/worker/model/path \
sh scripts/run_tuning_release_gate.sh --live
```

Server, management credentials, backend and cluster in the environment must match the reviewed selection. The paths above are placeholders, not configured targets. The case creates its own short-lived restricted key; a separately usable inference key does not supply the case's create/cleanup permissions.

The wrapper runs local checks before the live case. Source-interpreter execution and installed-artifact testing are recorded separately; an installed case is not a wrapper pass. Keep `.stages.json` and the independent `.apply-result.json` after interruption, inspect original resources and uncertain requests, and never replay the whole workflow. Verify temporary resources and any authorized original deployment at the end. No creation or pause means no restoration was performed by this run.

Preflight executes `clusters list` through the selected CLI. Route and model-file discovery also use public commands and inherit the product's addressing, TLS and error rules. An explicit `GPUSTACK_LIVE_CLI_BIN` selects only that executable; a missing binary fails instead of falling back, and its child environment excludes development `PYTHONPATH`/`PYTHONHOME` overrides. Source gates and custom-installation checks remain distinct.

Release rechecking reads private `.plan.json` and `.apply-result.json` siblings of the explicitly selected evidence path, never arbitrary paths inside a report. The original plan is saved before the first remote operation; the CLI writes its existing `--result-file`. Existing destinations are not overwritten. Recheck the plan/hash, Server reassessment input, created target and observed configuration fields. Missing, mismatched or unknown evidence cannot pass on a summary flag. An expired plan may be inspected historically, never replayed.

The evidence version, inference request count, HTTP status and response content length are integer facts. Boolean values cannot substitute for numbers, and equality alone does not validate the field type.

This establishes local record consistency, not signatures, Server transactions or tamper-proofing against a malicious operator. Preserve dated evidence and never manufacture missing native files; new-verifier results are recorded separately from historical acceptance.

Temporary key cleanup uses one `api-keys delete --yes` invocation. An unknown deletion remains a failure and is not replayed. Supplementary Catalog-filter and `/v1/models` visibility probes are separate read-only Server capability checks, not evidence of the complete CLI deployment workflow or actual generation.

## Historical decision: 2026-09-21 candidate

| Historical check | Historical evidence | Decision at that time |
| --- | --- | --- |
| Five strict-review repairs | Existing full result: 1283 passed, 110 subtests passed; all 258 recorded file hashes matched at the start of this closeout | Prior complete evidence, not rerun here |
| Public fallback descriptions | README and production plan aligned with ADR-0016; targeted doc counterexample failed before correction and passed afterward | Corrected |
| Historical wheel clean installation | New environment, package origin and dependency consistency on the named combination | Passed |
| Installed CLI composition | 36 actual subprocess calls with local HTTP | Passed for that scope |
| That complete Shell `--live` | Server reads completed; supplementary prerequisite inspection was blocked by the tool safety check | Not executed; unverified |
| Historical artifact live generation/cleanup | No real model creation or inference in this closeout | Unverified |
| Publication | Not authorized by tests or this checklist | Not approved |

At 14:46 UTC on 2026-09-21 the installed CLI read `<GPUSTACK_URL>`: model 30 was 1/1 ready and instance 100 running. At 14:47 UTC the target snapshot and model-file, Worker and key-metadata reads completed. The subsequent summary inspection was blocked, so historical credential lifetime and VRAM figures were not promoted into current admission evidence. No real key creation, pause, deployment or inference was attempted.

This table records only the 2026-09-21 result. Fixed-artifact evidence for version 1 plans, creation readback and connection trust is in the 2026-09-22 record. Further source or companion-material changes require validation appropriate to their scope under Requirements for a new candidate; never rewrite historical results or extend them automatically to another build.
