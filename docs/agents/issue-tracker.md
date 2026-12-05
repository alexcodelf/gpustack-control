# Issue tracker: GitHub

Track issues and specs in `alexcodelf/gpustack-control` via `gh` (`--repo alexcodelf/gpustack-control` for `gh issue`, `repos/alexcodelf/gpustack-control/...` for `gh api`). Pull requests are not a request surface; disambiguate shared issue/PR numbers.

## Conventions and Wayfinding

- Create (`gh issue create --body-file -`), read (`gh issue view <n> --json number,title,body,labels,comments`), list, comment, label (`gh issue edit`), and close via `gh`.
- Wayfinding maps carry `wayfinder:map` with `Notes`, `Decisions-so-far`, and `Fog` sections. Link children as sub-issues (or `Part of #<map>`) labeled `wayfinder:{research,prototype,grilling,task}` and record blockers (`blocked_by` DB ID or `Blocked by: #<n>`).
- Frontier issues are open, unblocked, and unassigned; claim with `--add-assignee @me`, close with results, and record decisions on the map. Execution remains bound by root `AGENTS.md`.
