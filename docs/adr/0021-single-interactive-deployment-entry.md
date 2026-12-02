# One interactive deployment entry

On 2026-10-16, the maintainer chose to reduce the commands a human must learn while retaining supported capabilities. Interactive deployment moves from `deploy launch QUERY` to `deploy`: an omitted model prompts for a reference or private native specification, and an omitted cluster initially required an explicit selection. Native specifications use the same preparation, Server assessment, review, confirmation and executor as model-reference input.

On 2026-10-18, the maintainer approved reducing ordinary deployment to model input
and final plan confirmation. This supersedes the preceding requirement to select
a cluster when only one is visible. The TTY path uses the single visible cluster
and a single high-confidence candidate or a candidate whose model reference
exactly matches the input. It displays those choices before final review.
Multiple clusters, multiple candidates and multiple Catalog specifications still
require selection. A lone fuzzy candidate is not promoted to an exact match.

The default final action remains cancellation, including an empty answer.
Unique inputs never approve creation themselves. Server assessment, exact plan
review, recheck and known/unknown write handling are unchanged. Non-TTY and
`--no-input` calls still refuse before connecting; staged commands do not gain
automatic cluster or model selection.

On 2026-12-02, the maintainer added `--yes`/`--confirm` confirmation gating for
headless `deploy` (`--spec-file` including `-` stdin, or an exact `--model`
match with `--cluster-id`). Headless `deploy` without `--dry-run` requires
explicit `--yes`/`--confirm` before configuration checks or remote requests
(exiting `6`), rejects single fuzzy candidates and multi-candidate resolution in
headless mode, and keeps interactive TTY `deploy` entering the plan-review menu
without a prior `[y/N]` prompt (skipping the final action menu only when
`--yes`/`--confirm` is passed and the plan is ready).

`deploy plan`, `deploy apply` and `deploy evaluate` remain deterministic operations for Agents and staged automation. Interactive options cannot precede one of those subcommands and be silently discarded. Non-TTY or `--no-input` invocation returns continuation guidance before configuration checks or remote requests.

The old `launch` subcommand is removed rather than retained as another human entry. Current documentation and repository callers migrate; dated evidence retains the original command name and applies only to its recorded build. This is a public CLI migration, not evidence that external callers have migrated.

This decision changes the human interface described in [ADR-0017](0017-server-authoritative-deployment-evaluation.md). It preserves that decision's exact-input and Server-assessment guarantees, [ADR-0013](0013-agent-led-tuning-and-cli-primitives.md)'s CLI/Agent responsibilities and [ADR-0020](0020-cli-only-project-boundary.md)'s project scope. Model ranking, automatic tuning, implicit key creation, inference and replay of unknown writes remain outside this workflow.
