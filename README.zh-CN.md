# GPUStack CLI

[English](README.md) | 简体中文

[![CI](https://github.com/alexcodelf/gpustack-control/actions/workflows/ci.yml/badge.svg)](https://github.com/alexcodelf/gpustack-control/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![GPUStack v2.3+](https://img.shields.io/badge/GPUStack-v2.3%2B-green.svg)](docs/contracts/upstream-support-matrix.md)

`gpustackctl` 是面向 [GPUStack](https://github.com/gpustack/gpustack)（`v2.3.0` 与 `v2.3.1`）的命令行客户端，并配套 `gpustack-model-ops` Agent Skill。交互式终端下输出表格（`--pretty`），脚本与 AI Agent 下输出结构化 JSON（`--output json`）。

## 概述

- 纯 Python 运行时（`>=3.11`）：仅安装 `httpx`、`jsonschema` 与 `truststore`，不安装 `gsctl` 或上游 `gpustack` 服务端 SDK。
- 集群与模型运维：支持连接配置、集群、Worker、GPU、引擎、模型部署、实例、日志、路由与外部模型供应商查询与管理（`17` 个顶层命令组，共 `81` 个子命令）。
- 分阶段部署：先经 GPUStack 服务器评估生成计划（`deploy plan`），支持写前预演（`--dry-run`），再经显式确认应用变更（`deploy apply --confirm`）。
- 核验与调优基元：签发受限推理密钥（`access create`）、保存配置快照、运行 `models smoke` 或 `models benchmark --trials`，并核验 rollout 与配置恢复。
- 面向 AI Agent：提供 `gpustack-model-ops` Skill 与离线 Schema 自省（`capabilities --local --schema`）。

## 安装

需要 macOS 或 Linux 上的 Python `3.11+`、可访问的 GPUStack 服务器（`v2.3.0` 或 `v2.3.1`）与管理 API 密钥；自动安装 Skill 可选 Node.js `22.20+`。

```bash
uv tool install git+https://github.com/alexcodelf/gpustack-control.git
```

也可用 `pipx install git+https://github.com/alexcodelf/gpustack-control.git`，或克隆仓库后执行 `pip install -c constraints/mvp.txt .`。安装后运行 `gpustackctl --version` 验证。

交互式安装 `gpustack-model-ops` Skill：

```bash
npx skills add alexcodelf/gpustack-control
```

在未安装 Node.js 的环境中，可在本地克隆仓库后执行 `python3 scripts/install_skill.py`；Claude Code 用户也可执行 `/plugin marketplace add alexcodelf/gpustack-control` 与 `/plugin install gpustack-model-ops@gpustack-control`。非交互参数与手动复制路径见[快速上手](docs/guides/quickstart.zh-CN.md)。

可选在线调优增强：配置官方 Hugging Face MCP（`https://huggingface.co/mcp`）/ `huggingface/skills`（`hf-cli`），或 `modelscope/modelscope-skills`（`ms-hub`）/ 本地 ModelScope MCP（`modelscope-mcp-server`；访问国际站可设置 `MODELSCOPE_ENDPOINT=https://www.modelscope.ai`）。未安装外部 MCP 时，内置 `models inspect --include-source-response`（同步拉取 Hugging Face 与 ModelScope 的 `config.json`）、支持离线的 GPUStack Server 线索（`backends catalog`、`models catalog`、`deploy evaluate`）和 [tuning-clues.md](skills/gpustack-model-ops/references/tuning-clues.md) 仍可开箱使用。

## 快速开始

1. 保存连接配置（或设置 `GPUSTACK_URL` 与 `GPUSTACK_API_KEY`）并查看集群概览：

```bash
gpustackctl configure --url https://gpustack.example.com
gpustackctl status
```

2. 生成部署计划（`plan_version: 1`）并审阅服务器评估结果，确认后再应用：

```bash
gpustackctl deploy plan --source huggingface --model Qwen/Qwen3-8B --cluster-id 1 --save-to /tmp/qwen3-plan.json --no-input --output json
gpustackctl deploy apply --plan-file /tmp/qwen3-plan.json --confirm --wait --result-file /tmp/qwen3-apply.json --no-input --output json
```

## 文档导航

运行 `gpustackctl --help` 或 `gpustackctl COMMAND --help` 查看完整参数。

- [快速上手（简体中文）](docs/guides/quickstart.zh-CN.md) | [Quickstart (English)](docs/guides/quickstart.md)
- [模型运维指南](docs/guides/model-ops-guide.md) | [Skill 入口](skills/gpustack-model-ops/SKILL.md)
- [文档索引](docs/README.md) | [上游支持矩阵](docs/contracts/upstream-support-matrix.md)
- [贡献指南](CONTRIBUTING.md) | [安全说明](SECURITY.md) | [变更日志](CHANGELOG.md) | [MIT 许可证](LICENSE)
