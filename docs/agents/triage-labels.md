# Triage Labels

Map the engineering skills' canonical triage roles to these GitHub labels.

| Canonical role | Tracker label | Meaning |
| --- | --- | --- |
| needs-triage | needs-triage | Maintainer needs to evaluate the issue |
| needs-info | needs-info | Waiting on the reporter for more information |
| ready-for-agent | ready-for-agent | Fully specified for agent implementation |
| ready-for-human | ready-for-human | Requires human implementation |
| wontfix | wontfix | Will not be actioned |

When a skill refers to a canonical role, use its tracker label.
Edit the Tracker label column to change the mapping.

`ready-for-agent` describes issue readiness. It does not waive root
`AGENTS.md` coordination rules, authorize Git commits, or expand the task's execution scope.

This file configures label names; it does not establish that the labels
already exist on GitHub.
