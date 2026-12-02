# 快速上手

[English](quickstart.md) | 简体中文

本指南介绍如何安装 `gpustack-model-ops` Skill 与 `gpustackctl` 命令行工具，并完成首次只读连接检查。

> [!NOTE]
> **前置条件**
>
> 1. macOS 或 Linux 环境，已安装 Python `3.11+`。
> 2. 已部署可访问的 GPUStack 服务器（`v2.3.0` 或 `v2.3.1`），并准备好存放在 `0600` 私有文件中的管理 API 密钥。
> 3. 可选：Node.js `22.20+`（`npx`），用于自动安装 Skill。

## 第 1 步：安装 Skill

具备 Node.js `22.20+` 时，在项目目录下运行交互式安装命令：

```bash
npx skills add alexcodelf/gpustack-control
```

不传 `--agent` 和 `-y` 时，`skills` 会弹出交互界面：用空格勾选任意支持的 Agent（如 Claude Code、Cursor、Codex、OpenCode、Antigravity、Pi、Qoder 等），并选择安装到当前项目或用户目录，以及 symlink 或 copy 方式。若已克隆本仓库，可在仓库根目录执行 `npx skills add .`。

需要用于 CI 或批处理脚本时，显式传入参数（`--copy` 保留参考指南与记录模板；`-g` 安装到用户目录，省略 `-g` 则装入当前项目）：

```bash
npx skills add alexcodelf/gpustack-control --skill gpustack-model-ops --agent claude-code codex cursor pi -g --copy -y
npx skills add . --skill gpustack-model-ops --agent claude-code codex cursor pi --copy -y
```

未安装 Node.js 时，Claude Code 用户可直接在对话中作为插件安装：

```text
/plugin marketplace add alexcodelf/gpustack-control
/plugin install gpustack-model-ops@gpustack-control
```

或者直接把完整目录复制到目标 Agent 的 Skill 目录（以项目级 Claude Code 为例）：

```bash
mkdir -p .claude/skills
cp -R skills/gpustack-model-ops .claude/skills/
```

| Agent | 项目目录 | 用户目录 | 对话调用方式 |
| --- | --- | --- | --- |
| Claude Code | `.claude/skills/gpustack-model-ops/` | `~/.claude/skills/gpustack-model-ops/` | 输入 `/gpustack-model-ops` |
| Cursor | `.agents/skills/gpustack-model-ops/` 或 `.cursor/skills/gpustack-model-ops/` | `~/.cursor/skills/gpustack-model-ops/` | 输入 `/` 选择 `gpustack-model-ops` |
| Pi | `.agents/skills/gpustack-model-ops/` | `~/.agents/skills/gpustack-model-ops/` | 输入 `/skill:gpustack-model-ops`（未加载时执行 `/reload`） |
| Codex | `.agents/skills/gpustack-model-ops/` | `~/.agents/skills/gpustack-model-ops/` | 输入 `$gpustack-model-ops` 或从 `/skills` 选择 |
| Antigravity | `.agents/skills/gpustack-model-ops/` | `~/.gemini/config/skills/gpustack-model-ops/` | 在提示词中指定使用 `gpustack-model-ops` |

更新已安装的 Skill 时请整目录替换，并把私人操作记录保存在安装目录之外。若新装的 Skill 未出现在列表里，重启或刷新 Agent 会话即可。更多路径细节见[安装参考](../../skills/gpustack-model-ops/references/installation.md)。

## 第 2 步：安装 gpustackctl

先区分文档中常见的三个名称：

| 名称 | 含义 |
| --- | --- |
| `gpustack-model-ops` | 装入 Agent 的 Skill 目录，包含操作规则与任务指南 |
| `gpustackctl` | 本项目 Python 包与命令行工具（纯 Python 依赖：`httpx`、`jsonschema`、`truststore`） |
| `gpustack-control` | GitHub 仓库名称，与命令行命令名无关 |

克隆仓库并创建独立虚拟环境安装（可选的 `[dependency-groups].upstream` 测试组限定 Python `<3.13`）：

```bash
git clone https://github.com/alexcodelf/gpustack-control.git
cd gpustack-control
python3 -m venv .venv-cli
.venv-cli/bin/python -m pip install --constraint constraints/mvp.txt .
.venv-cli/bin/python -m pip check
. .venv-cli/bin/activate
gpustackctl --version
gpustackctl capabilities --local --no-input --output json
```

> [!TIP]
> 桌面端或后台启动的 Agent 可能未继承当前 shell 的虚拟环境 `PATH`。请在 Agent 工具中检查 `command -v gpustackctl`，找不到时改为直接传入 `.venv-cli/bin/gpustackctl` 的绝对路径。

已有本地源码目录时可跳过 `git clone` 直接安装；开发调试可改用 `pip install -e .`。`capabilities --local` 离线列出支持的子命令，不连接 GPUStack 服务器；需要参数 Schema 时追加 `--schema`。

## 第 3 步：配置连接并执行只读检查

把管理 API 密钥存放在权限受控的本地文件（或通过 `--api-key-stdin` 传入），避免直接粘贴到 Agent 对话中。保存连接配置并执行只读查询：

```bash
gpustackctl configure --profile dev --url https://gpustack.example.com --api-key-file /private/path/management.key --no-input
gpustackctl --profile dev config list --no-input --output json
gpustackctl --profile dev config get --no-input --output json
gpustackctl --profile dev config check --no-input --output json
gpustackctl --profile dev status --no-input --output json
gpustackctl --profile dev models list --no-input --output json
```

请把示例地址和密钥路径替换为你的实际环境。在 CI 或容器环境中，也可直接设置 `GPUSTACK_URL` 和 `GPUSTACK_API_KEY` 环境变量（存在多个 Profile 时用 `--profile` 或 `GPUSTACK_PROFILE` 指定）。

- `configure`、`config list` 与 `config get` 全程离线执行，不连接 GPUStack 服务器。
- `config check` 只读核查配置文件权限、TLS 与代理设置、`/openapi.json` 以及 `/v2/clusters` 鉴权，不输出密钥原文，也不调用 `/v1` 推理端点。
- `status` 返回集群、Worker、GPU、模型部署与模型路由的整体概览，适合作为连接后的首次全量查看。

确认连接正常后，可先用以下只读提示词在 Agent 中体验：

> 使用 `gpustack-model-ops`，通过 `dev` profile 列出现有模型部署。我选定模型后，只解释它的状态和最近日志，不要部署、重启、创建 API 密钥或发起推理。

## 后续步骤

- 部署新模型时按 `deploy plan`、审阅评估结果与 `deploy apply --confirm` 的顺序执行，详见[模型运维指南](model-ops-guide.md)与 [Skill 入口](../../skills/gpustack-model-ops/SKILL.md)。
- 查看完整命令标志、输出结构与错误码，请参阅[CLI 命令与交互约定](../contracts/cli-command-contract.zh-CN.md)。
