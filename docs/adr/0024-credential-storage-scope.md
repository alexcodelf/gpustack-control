# Keep file and environment credentials for the current CLI

The maintainer confirmed on 2026-10-24 that the current CLI will keep its existing
credential inputs: a private local profile file or `GPUSTACK_API_KEY`. System
credential stores, exec credential helpers and automatic credential migration
are outside this iteration.

The file path already has ownership, permission and parent-directory checks.
The CLI also rejects implicit reuse of a profile key when `GPUSTACK_URL` selects
a different Server. These safeguards address the reviewed problems without a
new storage dependency. Local macOS validation does not establish Linux Secret
Service or Windows Credential Manager support; neither integration is implemented.

An exec helper would make configuration select a program to execute. No current
workflow requires that extra execution path. An approved caller can obtain a key
outside the CLI and supply it through the existing environment input.

Revisit storage when a concrete workflow cannot use the existing inputs or when
evidence shows that their safeguards are insufficient on a supported platform.
That review must cover the affected platform and how old secret copies would be
handled. This decision does not prescribe a future storage default or migration
command.

`config clear-key` removes the saved profile key locally. Remote revocation
remains a separate `api-keys delete` or `access revoke` operation. Removing a local
key does not remove copies from history or backups.

## Addendum (2026-11-21)

`config delete PROFILE --yes` removes a saved local profile from `config.toml` without
remote requests or key revocation, and `GPUSTACK_PROFILE` selects a profile between
`--profile` and `default_profile`.
