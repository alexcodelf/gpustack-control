# Contributing

Thank you for contributing to `gpustackctl` and the `gpustack-model-ops` Skill.

## Project Scope

`gpustack-control` maintains only the `gpustackctl` CLI, the `gpustack-model-ops` Skill, and their tests and documentation ([ADR-0020](docs/adr/0020-cli-only-project-boundary.md)). Changes to GPUStack Server, Worker, or inference backends belong upstream in `gpustack/gpustack`. When an upstream API lacks a needed guarantee, document the boundary and exclude unsafe client operations from the CLI (`execution_restrictions: {}`).

Three architecture boundaries apply to every pull request:

- Pure-Python runtime ([ADR-0027](docs/adr/0027-native-httpx-runtime-without-sdk.md)): runtime modules under `src/gpustack_ctl/` depend only on `httpx`, `jsonschema`, and `truststore`. Never import `gpustack`, `pydantic`, or `kubernetes` in runtime code.
- Deterministic CLI and Skill orchestration ([ADR-0013](docs/adr/0013-agent-led-tuning-and-cli-primitives.md)): the CLI executes known API operations, schema validation, bounded single-call timeouts, and readback checks. Parameter search, tuning heuristics, and multi-step orchestration live in `skills/gpustack-model-ops/`.
- Support boundaries: check [the upstream support matrix](docs/contracts/upstream-support-matrix.md) before exposing new endpoints or claiming live verification.

## Development Setup

Install development dependencies with `uv` (requires Python `3.11+`):

```bash
uv sync --only-dev
```

Optional upstream schema alignment tests pin `gpustack==2.3.1` under `[dependency-groups].upstream`, which is restricted to Python `<3.13` (on Linux, install `libxmlsec1-dev` and `pkg-config` first):

```bash
uv sync --group upstream
```

## Checks and Tests

Run linting, formatting, fast unit tests, and Skill checks locally before opening a pull request:

```bash
uv run ruff check src/ tests/ scripts/
uv run ruff format --check src/ tests/ scripts/
uv run pytest tests/unit -q
python3 scripts/verify_skills.py
```

By default, `pyproject.toml` excludes slow subprocess and local HTTP tests (`-m 'not slow'`). Run the full unit suite with:

```bash
uv run pytest tests/unit -m '' -q
```

If you edit documentation or Skill files, also run the documentation contract suites:

```bash
uv run pytest tests/unit/test_documented_cli_workflows.py tests/unit/test_public_documentation_privacy.py tests/unit/test_skill_installation.py tests/unit/test_readme_release_contract.py tests/unit/test_skill_docs_contract.py -m '' -q
```

Every runnable `gpustackctl` example in documentation must parse with `gpustack_ctl.cli.build_parser()`. Files under `skills/gpustack-model-ops/` must remain English-only and contain no relative links to `docs/`.

## Pull Request Hygiene

- Redact all API keys, bearer tokens, private IP addresses (`10.*`, `172.16-31.*`, `192.168.*`), internal hostnames, and test cluster logs. Use `https://gpustack.example.com` or RFC 5737 test addresses (`http://192.0.2.10:8080`) in examples and fixtures.
- Do not add links to `.scratch/` paths.
- Keep commits focused and wait for maintainer review before merging. For suspected security issues, follow [SECURITY.md](SECURITY.md) instead of opening a public pull request or issue.
