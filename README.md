# GPUStack CLI

English | [简体中文](README.zh-CN.md)

[![CI](https://github.com/alexcodelf/gpustack-control/actions/workflows/ci.yml/badge.svg)](https://github.com/alexcodelf/gpustack-control/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![GPUStack v2.3+](https://img.shields.io/badge/GPUStack-v2.3%2B-green.svg)](docs/contracts/upstream-support-matrix.md)

`gpustackctl` is a command-line client and `gpustack-model-ops` Skill for [GPUStack](https://github.com/gpustack/gpustack) (`v2.3.0` and `v2.3.1`). It formats readable tables (`--pretty`) on interactive terminals and structured JSON (`--output json`) for scripts and AI agents.

## Overview

- Pure-Python runtime (`>=3.11`): installs only `httpx`, `jsonschema`, and `truststore`. It does not install `gsctl` or the `gpustack` server SDK.
- Fleet and model operations: manage profiles, inspect clusters, workers, GPUs, backends, models, instances, logs, routes, and external providers (`81` commands across `17` groups).
- Staged deployments: run Server-assessed plans (`deploy plan`), preview diffs (`--dry-run`), and apply changes only with explicit confirmation (`deploy apply --confirm`).
- Verification and tuning primitives: create scoped inference keys (`access create`), save configuration snapshots, run `models smoke` or `models benchmark --trials`, and verify rollouts.
- Agent-ready discovery: includes the `gpustack-model-ops` Skill and offline schema introspection (`capabilities --local --schema`).

## Installation

Requires Python `3.11+` on macOS or Linux, a reachable GPUStack server (`v2.3.0` or `v2.3.1`), a management API key, and optionally Node.js `22.20+` for `npx`.

```bash
uv tool install git+https://github.com/alexcodelf/gpustack-control.git
```

You can also use `pipx install git+https://github.com/alexcodelf/gpustack-control.git`, or clone this repository and run `pip install -c constraints/mvp.txt .`. Verify installation with `gpustackctl --version`.

Install the `gpustack-model-ops` Skill interactively:

```bash
npx skills add alexcodelf/gpustack-control
```

Without Node.js, run `python3 scripts/install_skill.py` from a local checkout, or in Claude Code run `/plugin marketplace add alexcodelf/gpustack-control` and `/plugin install gpustack-model-ops@gpustack-control`. See [Quickstart](docs/guides/quickstart.md) for CI flags and manual copy paths.

Optional companion setup for online tuning: connect the official Hugging Face MCP (`https://huggingface.co/mcp`) / `huggingface/skills` (`hf-cli`), or `modelscope/modelscope-skills` (`ms-hub`) / local ModelScope MCP (`modelscope-mcp-server`) on China or international networks (set `MODELSCOPE_ENDPOINT=https://www.modelscope.ai` for international ModelScope endpoints). Even without any external MCP, built-in `models inspect --include-source-response` (hydrating `config.json` on both Hugging Face and ModelScope), GPUStack Server catalog clues (`backends catalog`, `models catalog`, `deploy evaluate`), and [tuning-clues.md](skills/gpustack-model-ops/references/tuning-clues.md) work out of the box.

## Quickstart

1. Save a connection profile (or set `GPUSTACK_URL` and `GPUSTACK_API_KEY`) and inspect the fleet:

```bash
gpustackctl configure --url https://gpustack.example.com
gpustackctl status
```

2. Plan a deployment (`plan_version: 1`), inspect the Server assessment, and apply with explicit confirmation:

```bash
gpustackctl deploy plan --source huggingface --model Qwen/Qwen3-8B --cluster-id 1 --save-to /tmp/qwen3-plan.json --no-input --output json
gpustackctl deploy apply --plan-file /tmp/qwen3-plan.json --confirm --wait --result-file /tmp/qwen3-apply.json --no-input --output json
```

## Documentation

Run `gpustackctl --help` or `gpustackctl COMMAND --help` for full options.

- [Quickstart (English)](docs/guides/quickstart.md) | [快速上手（简体中文）](docs/guides/quickstart.zh-CN.md)
- [Model Ops Guide](docs/guides/model-ops-guide.md) | [Skill Entry](skills/gpustack-model-ops/SKILL.md)
- [Docs Index](docs/README.md) | [Support Matrix](docs/contracts/upstream-support-matrix.md)
- [Contributing](CONTRIBUTING.md) | [Security](SECURITY.md) | [Changelog](CHANGELOG.md) | [MIT License](LICENSE)
