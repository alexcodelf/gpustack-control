# Domain Docs

Before exploring an implementation, read the root `CONTEXT.md` and
the ADRs in `docs/adr/` relevant to the task.

## Layout

This repository uses one domain context:

- `CONTEXT.md`: domain vocabulary and context.
- `docs/adr/`: architectural decisions.

If a referenced domain document is absent, proceed without scaffolding
it solely for setup. Use the domain-modeling skill when a terminology
gap or architectural decision needs to be recorded.

## Use canonical terms

Use the vocabulary defined in `CONTEXT.md` when naming concepts in
issues, proposals, hypotheses, and tests. Avoid synonyms that the
glossary explicitly excludes.

If a needed concept is missing, reconsider the terminology or identify
the gap for domain-modeling rather than inventing a competing term.

## Surface ADR conflicts

If a proposal contradicts an ADR, identify the decision and explain
why it should be reconsidered. Do not silently override it.

Follow root `AGENTS.md` for the CLI/Agent responsibility boundary,
documentation conventions, and execution constraints.
