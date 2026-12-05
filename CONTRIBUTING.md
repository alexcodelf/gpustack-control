# Contributing

Thank you for contributing to `gpustackctl` and `gpustack-model-ops`.

## Scope and Boundaries

`gpustack-control` maintains only the `gpustackctl` CLI, the `gpustack-model-ops` Skill, and their tests and documentation; changes to GPUStack Server, Worker, or inference engines belong upstream in `gpustack/gpustack` ([ADR index](docs/adr/README.md)).

- Runtime code under `src/gpustack_ctl/` depends only on `httpx`, `jsonschema`, and `truststore`, with zero imports of `gpustack`, `pydantic`, or `kubernetes` ([ADR-0027](docs/adr/0027-native-httpx-runtime-without-sdk.md)).
- Keep `src/gpustack_ctl/` acyclic without cross-package `_private` imports ([ADR-0028](docs/adr/0028-layered-architecture-and-canonical-primitives.md)); keep parameter search and multi-step heuristics in `skills/gpustack-model-ops/` ([ADR-0013](docs/adr/0013-agent-led-tuning-and-cli-primitives.md)), and check [the support matrix](docs/contracts/upstream-support-matrix.md) before claiming server compatibility.

## Setup and Checks

```bash
uv sync --only-dev                    # Optional upstream schema tests (Python <3.13): uv sync --group upstream
uv run ruff check src/ tests/ scripts/
uv run ruff format --check src/ tests/ scripts/
uv run pytest tests/unit -m '' -q     # Default pytest omits @pytest.mark.slow subprocess/HTTP tests
uv run python scripts/verify_skills.py
```

Documentation examples must parse with `gpustack_ctl.cli.build_parser()`. Files under `skills/gpustack-model-ops/` must remain English-only without relative links to `docs/`. Redact all keys, tokens, internal hostnames, and private IPs (`10.*`, `172.16-31.*`, `192.168.*`), never link `.scratch/` paths, and follow [SECURITY.md](SECURITY.md) for security reports.
