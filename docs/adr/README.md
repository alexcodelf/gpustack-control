# Architecture Decision Records (ADR 0001-0028)

Detailed standalone ADRs remain for active structural contracts ([ADR-0013](0013-agent-led-tuning-and-cli-primitives.md), [ADR-0027](0027-native-httpx-runtime-without-sdk.md), [ADR-0028](0028-layered-architecture-and-canonical-primitives.md)). Earlier decisions are consolidated below.

| ADR | Topic and Core Decision | Status |
| --- | --- | --- |
| `0001` | Canonical configuration revision: Versioned projection (`version`, `hash`, `configuration`, `missing_fields`, `complete`) for tuning/restore checks, excluding secrets, timestamps, and replica counters. | Consolidated (v0.1.0) |
| `0002` | Centralized deployment identity: Shared identity projection (`server_url`, org, model, cluster, route, targets) across plans, snapshots, and restore checks via `deploy/deployment_identity.py`. | Consolidated (v0.1.0) |
| `0003` | GPUStack API and Skill boundary: `gpustackctl` adapts `/v2` and `/v1`; Skills map intent to CLI commands and never build raw HTTP requests or approval loops. | Consolidated (v0.1.0); refined by ADR-0013 |
| `0004` | Bounded inference and restoration evidence: `InferenceRun` owns fresh async HTTP clients, request caps, and cancellation; restoration correlates config, rollout, and smoke evidence. | Consolidated (v0.1.0) |
| `0005` | Capability-aware recovery and CLI outcomes: Keeps `restore-plan` read-only, `deploy apply --confirm` explicit, and missing version-gated fields separate from broken runs. | Consolidated (v0.1.0) |
| `0006` | Reviewed runtime configuration policy: Preserves reviewed vLLM options, open single-line `env`, and provenance metadata in `v3` snapshots without fabricating missing values. | Consolidated (v0.1.0); narrowed by ADR-0025 |
| `0007` | Explicit instance rollout and runtime evidence: Journals fixed old-generation instance deletions serially without replaying uncertain `DELETE`s. | Consolidated (v0.1.0); extended by ADR-0008 |
| `0008` | Bounded tuning and recovery policies: Adds `--purpose recovery` rollouts for unhealthy instances and `change_effect`-scoped runtime verification. | Consolidated (v0.1.0); session clauses retired by ADR-0013 |
| `0009` | Session execution and attributable trials: Requires `--trials 2..10` and consistent backend versions for attributed comparisons. | Consolidated (v0.1.0); session store retired by ADR-0013 |
| `0010` | Experiment business outcomes: `trials-v2` truncation checks (`attribution="inconclusive"` on `truncated_samples_only`). | Consolidated (v0.1.0); experiment layer retired by ADR-0013 |
| `0011` | Same-deployment acceptance: Requires ready model/route, restricted `models smoke` on the created target, and cleanup of test-owned resources. | Consolidated (v0.1.0) |
| `0012` | Recovery obligations across replanning: Original baseline, receipts, and rollout journals stay authoritative; a no-op plan never proves runtime activation. | Consolidated (v0.1.0); Task 19 executor cancelled by ADR-0013 |
| `0013` | [Agent-led tuning and deterministic CLI](0013-agent-led-tuning-and-cli-primitives.md): Removes `models experiment`/`tuning-session`; Agents own tuning choices, CLI owns deterministic ops, multi-backend generation checks, and safe `run_command`. | Active (local ranking superseded by ADR-0017) |
| `0014` | Operation facts and preflight handoffs: `runtime verify` and `restore-verify` retain partial phase, request count, and `remote_consumption_unknown` facts on error. | Consolidated (v0.1.0) |
| `0015` | Supervised tuning scope: Targets fixed single-turn text benchmarks under an identified operator with explicit impact and recovery scope. | Consolidated (v0.1.0) |
| `0016` | Consistent server integration: Preserves proxy mounts without duplicating `/v2`, separates `requested_organization_id` from `owner_principal_id`, and avoids 404 fallback writes. | Consolidated (v0.1.0) |
| `0017` | Server-authoritative deployment evaluation: Replaces local capacity/brand ranking with `POST /v2/model-evaluations` (`plan_version: 1`) across `deploy`, `deploy plan`, and `deploy apply`. | Consolidated (v0.1.0) |
| `0018` | Release pairs and upstream support contract: Binds CLI/Skill releases to tested dependencies, Server schemas, and acceptance records without claiming full API parity. | Consolidated (v0.1.0) |
| `0019` | Verified creation and reviewed compatibility: Requires ID-bound readback on `routes create`, route-wide fallback checks, and reviewed default fields (`native_anthropic_api`, `roles`, `disaggregation`, `gather`). | Consolidated (v0.1.0) |
| `0020` | CLI-only project boundary: Restricts code changes to `gpustackctl` and its Skills; Server, Worker, and engine fixes stay upstream. | Consolidated (v0.1.0) |
| `0021` | Single interactive deployment entry: Moves interactive launch to `deploy`, using a single visible cluster and exact match automatically before final confirmation. | Consolidated (v0.1.0) |
| `0022` | Interactive existing deployment observation: Bare TTY `models` lists models, requires explicit selection, and routes to status, logs, or access snippets. | Consolidated (v0.1.0) |
| `0023` | Native artifact inputs and default receipts: Lets `-f` and `--baseline-snapshot` derive IDs/source plans and writes timestamped mode-`0600` artifacts under `GPUSTACKCTL_STATE_DIR`. | Consolidated (v0.1.0) |
| `0024` | Credential storage scope: Retains `0600` `config.toml` and `GPUSTACK_API_KEY` without keyring integration; rejects cross-server key reuse when `GPUSTACK_URL` overrides profile URLs. | Consolidated (v0.1.0) |
| `0025` | Unreviewed backend options preserved: Passes through caller `backend_parameters` and single-line `env` (excluding secrets and unsafe flags) while tracking unchecked options in `unverified_runtime_fields`. | Consolidated (v0.1.0) |
| `0026` | Bind deployment plans to backend dependencies: Records `backend_dependency` inside `plan_version: 1` hashes and halts `deploy apply` on drift before `POST /v2/models`. | Consolidated (v0.1.0) |
| `0027` | [Native HTTPX runtime without SDK](0027-native-httpx-runtime-without-sdk.md): Isolates `gpustack==2.3.1` to `[dependency-groups].upstream`; runtime uses only `httpx`, `jsonschema`, and `truststore`. | Active |
| `0028` | [Layered architecture and canonical primitives](0028-layered-architecture-and-canonical-primitives.md): Enforces acyclic imports, strict package layers, and zero cross-package `_private` imports across the 80-file `src/gpustack_ctl/` layout. | Active |
