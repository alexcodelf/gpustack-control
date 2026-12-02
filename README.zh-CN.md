# GPUStack CLI

[English](README.md) | 简体中文

[![CI](https://github.com/alexcodelf/gpustack-control/actions/workflows/ci.yml/badge.svg)](https://github.com/alexcodelf/gpustack-control/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![GPUStack v2.3+](https://img.shields.io/badge/GPUStack-v2.3%2B-green.svg)](docs/contracts/upstream-support-matrix.zh-CN.md)

`gpustackctl` 是面向 [GPUStack](https://github.com/gpustack/gpustack)（`v2.3.0` 与 `v2.3.1`）的命令行客户端，并配套 `gpustack-model-ops` Agent Skill。它在交互式终端输出易读表格（`--pretty`），在脚本与 AI Agent 中返回结构化 JSON（`--output json`）。

## 概述

- 纯 Python 客户端：需要 Python `3.11+`，运行时仅依赖 `httpx`、`jsonschema` 与 `truststore`，不安装 `gsctl` 或上游 `gpustack` 服务端 SDK。
- 集群与模型运维：通过统一 CLI 查询集群、Worker、GPU、推理引擎、模型部署、实例、日志、模型路由与外部模型供应商，并支持节点维护模式切换。
- 分阶段部署与安全校验：先由 GPUStack 服务器评估并生成计划（`deploy plan`），支持写前预演（`--dry-run`），再经显式确认执行（`deploy apply --confirm`）。
- 有界核验与调优基元：签发受限推理 API 密钥（`access create`）、保存配置快照、运行 `models smoke` 或 `models benchmark --trials`，并核验 rollout 与基线恢复。
- 面向 AI Agent 设计：配套 `gpustack-model-ops` Skill 与离线命令 Schema 自省（`capabilities --local --schema`）。

## 前置条件

- macOS 或 Linux 环境，已安装 Python `3.11+`。
- 可访问的 GPUStack 服务器（`v2.3.0` 或 `v2.3.1`）及管理 API 密钥。
- 可选：Node.js `22.20+`（`npx`），用于自动安装 Skill。

## 安装

从 GitHub 安装 `gpustackctl`：

```bash
uv tool install git+https://github.com/alexcodelf/gpustack-control.git
```

也可以使用 `pipx install git+https://github.com/alexcodelf/gpustack-control.git`，或克隆本仓库并在虚拟环境中运行 `pip install -c constraints/mvp.txt .`（开发调试可用 `pip install -e .`）。安装后运行 `gpustackctl --version` 验证。

交互式安装 `gpustack-model-ops` Skill，按空格勾选正在使用的 Agent（支持 Claude Code、Cursor、Codex、OpenCode、Antigravity、Pi、Qoder 等兼容 Agent Skills 的客户端）：

```bash
npx skills add alexcodelf/gpustack-control
```

在 Claude Code 中若未安装 Node.js，也可直接以插件方式安装：先运行 `/plugin marketplace add alexcodelf/gpustack-control`，再运行 `/plugin install gpustack-model-ops@gpustack-control`。非交互脚本参数与手动复制步骤见[快速上手](docs/guides/quickstart.zh-CN.md)。

## 快速开始

1. 保存连接配置（或设置 `GPUSTACK_URL` 与 `GPUSTACK_API_KEY` 环境变量）并查看集群状态：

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

2. 生成模型部署计划并审阅服务器评估结果，确认后再应用：

```bash
gpustackctl deploy plan --source huggingface --model Qwen/Qwen3-8B --cluster-id 1 --save-to /tmp/qwen3-plan.json --no-input --output json
gpustackctl deploy apply --plan-file /tmp/qwen3-plan.json --confirm --wait --result-file /tmp/qwen3-apply.json --no-input --output json
```

3. 在 Claude Code、Codex、Pi、Cursor 或 Antigravity 中给出明确边界的任务提示：

> 使用 `gpustack-model-ops` 查看集群 `1` 上是否有待处理模型，为 `Qwen/Qwen3-8B` 生成部署计划并在我确认后执行，路由就绪后运行一次 `models smoke`。

## 文档导航

运行 `gpustackctl --help` 或 `gpustackctl COMMAND --help` 查看完整参数与示例。

- [快速上手（简体中文）](docs/guides/quickstart.zh-CN.md) | [Quickstart (English)](docs/guides/quickstart.md)
- [模型运维指南](docs/guides/model-ops-guide.md) | [Skill 入口](skills/gpustack-model-ops/SKILL.md)
- [文档索引](docs/README.md) | [上游支持矩阵](docs/contracts/upstream-support-matrix.zh-CN.md)
- [贡献指南](CONTRIBUTING.md) | [安全说明](SECURITY.md) | [变更日志](CHANGELOG.md) | [MIT 许可证](LICENSE)
