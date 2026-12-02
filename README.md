# GPUStack CLI

English | [简体中文](README.zh-CN.md)

[![CI](https://github.com/alexcodelf/gpustack-control/actions/workflows/ci.yml/badge.svg)](https://github.com/alexcodelf/gpustack-control/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![GPUStack v2.3+](https://img.shields.io/badge/GPUStack-v2.3%2B-green.svg)](docs/contracts/upstream-support-matrix.md)

`gpustackctl` is a command-line client and `gpustack-model-ops` Skill for [GPUStack](https://github.com/gpustack/gpustack) (`v2.3.0` and `v2.3.1`). It prints readable tables (`--pretty`) in interactive terminals and structured JSON (`--output json`) for scripts and AI agents.

## Overview

- Pure-Python client: requires Python `3.11+` and installs only `httpx`, `jsonschema`, and `truststore`. It does not install `gsctl` or the `gpustack` server SDK.
- Fleet and model operations: inspect clusters, workers, GPUs, backends, model deployments, instances, logs, routes, and external model providers from one CLI.
- Staged deployments and safety checks: request Server-assessed plans (`deploy plan`), preview writes (`--dry-run`), and apply changes only with explicit confirmation (`deploy apply --confirm`).
- Bounded verification and tuning primitives: create scoped inference API keys (`access create`), capture configuration snapshots, run `models smoke` or `models benchmark --trials`, and verify rollouts or restorations.
- Built for AI agents: ships the `gpustack-model-ops` Skill and offline schema discovery (`capabilities --local --schema`).

## Prerequisites

- Python `3.11+` on macOS or Linux.
- A reachable GPUStack server (`v2.3.0` or `v2.3.1`) and a management API key.
- Optional: Node.js `22.20+` (`npx`) to install the Skill automatically.

## Installation

Install `gpustackctl` from GitHub:

```bash
uv tool install git+https://github.com/alexcodelf/gpustack-control.git
```

You can also run `pipx install git+https://github.com/alexcodelf/gpustack-control.git`, or clone this repository and install into a virtual environment with `pip install -c constraints/mvp.txt .` (`pip install -e .` for development). Verify with `gpustackctl --version`.

Install the `gpustack-model-ops` Skill interactively and press Space to choose your coding agents (supports Claude Code, Cursor, Codex, OpenCode, Antigravity, Pi, Qoder, and other Agent Skills clients):

```bash
npx skills add alexcodelf/gpustack-control
```

In Claude Code without Node.js, install directly as a plugin with `/plugin marketplace add alexcodelf/gpustack-control` and `/plugin install gpustack-model-ops@gpustack-control`. See [Quickstart](docs/guides/quickstart.md) for non-interactive CI flags and manual directory copy instructions.

## Quickstart

1. Save a connection profile (or set `GPUSTACK_URL` and `GPUSTACK_API_KEY`) and check fleet status:

```bash
gpustackctl configure --url https://gpustack.example.com
gpustackctl status
```

```text
✓ Fleet healthy (https://gpustack.example.com)

Overview:
  health: healthy
  clusters: 1/1 ready
  workers: 2/2 ready
  gpus: 8 total (nvidia=8) · VRAM 142.0/640.0 GiB (22.2%), 160.0 GiB allocated · avg util 18.5%
  models: 2/2 ready
  routes: 2/2 ready

Clusters:
ID  NAME      STATE  PROVIDER  WORKERS  GPUS  MODELS
1   prod-gpu  ready  Docker    2/2      8     2
```

2. Plan a model deployment, review the Server assessment, and apply with explicit confirmation:

```bash
gpustackctl deploy plan --source huggingface --model Qwen/Qwen3-8B --cluster-id 1 --save-to /tmp/qwen3-plan.json --no-input --output json
gpustackctl deploy apply --plan-file /tmp/qwen3-plan.json --confirm --wait --result-file /tmp/qwen3-apply.json --no-input --output json
```

3. Use `gpustack-model-ops` inside Claude Code, Codex, Pi, Cursor, or Antigravity with a bounded task prompt:

> Use `gpustack-model-ops` to check any pending models on cluster `1`, plan a `Qwen/Qwen3-8B` deployment, wait for my approval before applying, and run `models smoke` once the route is ready.

## Documentation

Run `gpustackctl --help` or `gpustackctl COMMAND --help` for full flags and examples.

- [Quickstart (English)](docs/guides/quickstart.md) | [快速上手（简体中文）](docs/guides/quickstart.zh-CN.md)
- [Model Ops Guide](docs/guides/model-ops-guide.md) | [Skill Entry](skills/gpustack-model-ops/SKILL.md)
- [Docs Index](docs/README.md) | [Support Matrix](docs/contracts/upstream-support-matrix.md)
- [Contributing](CONTRIBUTING.md) | [Security](SECURITY.md) | [Changelog](CHANGELOG.md) | [MIT License](LICENSE)
