# Issue tracker: GitHub

Track issues and publish specs as GitHub issues in
`alexcodelf/gpustack-control`. Use the `gh` CLI.

Pass `--repo alexcodelf/gpustack-control` to `gh issue` commands.
Use `repos/alexcodelf/gpustack-control/...` for `gh api`.

## Conventions

- Create: `gh issue create --repo alexcodelf/gpustack-control --title "..." --body-file -`.
  Supply multiline bodies through a quoted heredoc.
- Read: `gh issue view <number> --repo alexcodelf/gpustack-control --json number,title,body,labels,comments`.
- List: `gh issue list --repo alexcodelf/gpustack-control --state open --json number,title,body,labels`.
  Apply filters for the task and fetch comments for relevant issues.
- Comment: `gh issue comment <number> --repo alexcodelf/gpustack-control --body "..."`.
- Add or remove labels: `gh issue edit <number> --repo alexcodelf/gpustack-control --add-label "..."`
  or `--remove-label "..."`.
- Close: `gh issue close <number> --repo alexcodelf/gpustack-control --comment "..."`.

When a skill says "publish to the issue tracker", create a GitHub issue.
When it says "fetch the relevant ticket", read the issue, labels, and comments.

## Pull requests as a triage surface

**PRs as a request surface: no.**

GitHub issues and pull requests share a number space. Resolve the resource
type when a reference is ambiguous.

## Wayfinding operations

The map is one issue labelled `wayfinder:map`, with Notes,
Decisions-so-far, and Fog sections.

- Link child tickets as GitHub sub-issues. If unavailable, use a task list
  in the map and put `Part of #<map>` at the top of each child.
- Label children with `wayfinder:research`, `wayfinder:prototype`,
  `wayfinder:grilling`, or `wayfinder:task`.
- Record blockers using native issue dependencies when available.
  The `blocked_by` endpoint takes the blocker's numeric database ID,
  not its issue number or node ID. If unavailable, put
  `Blocked by: #<number>` at the top of the child.
- The frontier consists of open children with no open blockers and no
  assignee. Select the first eligible child in map order.
- Claim a ticket with `gh issue edit <number> --repo alexcodelf/gpustack-control --add-assignee @me`.
- Resolve by commenting with the result, closing the ticket, and adding
  the decision and evidence link to the map's Decisions-so-far section.

All execution remains subject to root `AGENTS.md`: subagents require parent
coordination within project boundaries, and Git commits require explicit user authorization.
