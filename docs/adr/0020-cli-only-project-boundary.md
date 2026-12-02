# Keep product changes inside this CLI project

The maintainer limits product changes to this project's CLI. GPUStack Server,
Worker, backends and other projects remain external dependencies. We do not modify
their code, prepare patches for them, maintain forks or create upstream
implementation tasks. This makes the project boundary explicit alongside
[ADR-0013](0013-agent-led-tuning-and-cli-primitives.md).

The CLI adapts existing interfaces only after their behavior is verified. APPEND-V1
and RUNTIME-V1 remain descriptions of required guarantees and proposed wire shapes,
not claims that those endpoints exist or instructions to build them. Issues #32
and #36 track external capability evidence and limitations; they no longer assign
Server implementation.

When an existing build cannot provide a required guarantee, record the capability
as unsupported or unknown according to the evidence. Do not send requests to
invented endpoints, substitute unsafe mutations, or count a protective refusal as
successful creation or strict attribution. Recording a limitation does not satisfy
the positive acceptance requirement or unblock a dependent full-workflow claim.

Existing ordinary-management and route-only work may proceed under its declared
dependencies and authorization. If an external project later supplies a suitable
interface, review and adapt it within this CLI before extending the support claim.
