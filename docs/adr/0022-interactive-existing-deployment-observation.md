# Select an existing deployment before choosing an observation

On October 17, 2026, the maintainer asked to reduce CLI complexity while retaining
the deployment and tuning capabilities used for an existing GLM deployment.
The selected architecture review candidate concentrated everyday target selection.

Bare `models` provides a TTY observation path alongside ADR-0021's interactive
`deploy`. It lists visible deployments, requires a numbered selection even when
only one is visible, then offers status, recent logs or access snippets. Multiple
log instances and multiple linked access routes require explicit selection. It
reuses the current observation and access functions, pins the selected model ID,
checks observed identity changes and checks the chosen route's link and ID.
It prints a direct command with the applicable profile and organization.

This keeps the existing resource/action/target grammar for known targets and
automation. Adding short aliases for every daily task would increase the names
to document and maintain. Replacing all resource commands with one interactive
workflow would make deterministic calls depend on prompts. The TTY path adds
target-selection behavior without either migration.

The menu performs no writes, key creation or inference. It returns one native
observation result with `data.task` and `data.selection`; it does not retain a
session or change the default target for later commands. Non-TTY and `--no-input`
calls stop before configuration checks or requests. Status, logs and access
rendering remain shared with the explicit commands.

Parameter research, measurement order and recovery decisions remain with the
Agent and Skills under ADR-0013. Planning, receipts, rollout and runtime
verification retain their existing contracts. Neither a ready state nor a saved
setting proves that an updated engine is running. The menu does not coordinate
tuning or provide a cumulative request budget.

Official references consulted on October 17, 2026:

- [kubectl syntax](https://kubernetes.io/docs/reference/kubectl/#syntax)
  describes operation, resource and target arguments, and file inputs.
- [Docker CLI reference](https://docs.docker.com/reference/cli/docker/)
  documents command-specific help and object management commands.
- [Docker logs](https://docs.docker.com/reference/cli/docker/container/logs/)
  separates a log snapshot from explicit `--follow` streaming.

The interactive selection is this project's design choice. These references
support consistent command grammar and explicit effects; they do not establish
GPUStack compatibility or live acceptance.
