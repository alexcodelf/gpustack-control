# 快速上手

[English](quickstart.md) | 简体中文

本指南说明如何安装 `gpustack-model-ops` Skill 与 `gpustackctl`，并完成首次只读连接检查。需准备 macOS 或 Linux 上的 Python `3.11+`、GPUStack 服务器（`v2.3.0` 或 `v2.3.1`）、存放在 `0600` 私有文件中的管理 API 密钥，以及可选的 Node.js `22.20+`（`npx`）。

## 1. 安装 Skill

在项目目录下运行交互式安装（本地源码目录可用 `npx skills add .`）：

```bash
npx skills add alexcodelf/gpustack-control
npx skills add alexcodelf/gpustack-control --skill gpustack-model-ops --agent claude-code codex cursor pi -g --copy -y
```

在已克隆的本地仓库目录中（见第 2 步 `git clone`），若未安装 Node.js，可直接用 Python 3.11+ 校验并安装 Skill（默认装入 `~/.agents/skills/gpustack-model-ops`，可用 `--agent` 指定多个宿主）：

```bash
python3 scripts/install_skill.py --agent claude-code cursor codex antigravity
```

Claude Code 用户也可执行 `/plugin marketplace add alexcodelf/gpustack-control` 与 `/plugin install gpustack-model-ops@gpustack-control`，或手动复制 `skills/gpustack-model-ops` 到对应目录：

| Agent | 项目目录 | 用户目录 | 调用方式 |
| --- | --- | --- | --- |
| Claude Code | `.claude/skills/gpustack-model-ops/` | `~/.claude/skills/gpustack-model-ops/` | 输入 `/gpustack-model-ops` |
| Cursor | `.agents/skills/gpustack-model-ops/` | `~/.cursor/skills/gpustack-model-ops/` | 输入 `/` 选择 `gpustack-model-ops` |
| Pi / Codex | `.agents/skills/gpustack-model-ops/` | `~/.agents/skills/gpustack-model-ops/` | `/skill:gpustack-model-ops` 或 `$gpustack-model-ops` |
| Antigravity | `.agents/skills/gpustack-model-ops/` | `~/.gemini/config/skills/gpustack-model-ops/` | 在提示词中指定 `gpustack-model-ops` |

升级时整目录替换，私人操作记录保存在目录外。宿主校验细节见 [execution.md](../../skills/gpustack-model-ops/references/execution.md)。

联网环境下做部署与调优时，可选配置官方 Hugging Face MCP（`https://huggingface.co/mcp`）/ `huggingface/skills`（`hf-cli`），或 `modelscope/modelscope-skills`（`ms-hub`）/ 本地 `modelscope-mcp-server` 读取 Model Card 与仓库细节（访问 ModelScope 国际站可设置 `MODELSCOPE_ENDPOINT=https://www.modelscope.ai`）。未安装外部 MCP 时，内置 `gpustackctl models inspect --include-source-response` 同样会拉取 Hugging Face 与 ModelScope 的 `config.json`，并结合支持离线的 GPUStack Server 线索使用（见 [tuning-clues.md](../../skills/gpustack-model-ops/references/tuning-clues.md)）。

## 2. 安装 `gpustackctl`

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

后台或桌面 Agent 未继承虚拟环境 `PATH` 时，直接传入 `.venv-cli/bin/gpustackctl` 绝对路径。

## 3. 配置连接并只读检查

```bash
gpustackctl configure --profile dev --url https://gpustack.example.com --api-key-file /private/path/management.key --no-input
gpustackctl --profile dev config list --no-input --output json
gpustackctl --profile dev config get --no-input --output json
gpustackctl --profile dev config check --no-input --output json
gpustackctl --profile dev status --no-input --output json
gpustackctl --profile dev models list --no-input --output json
```

CI 环境可直接设置 `GPUSTACK_URL` 与 `GPUSTACK_API_KEY`。`configure`、`config list`、`config get` 离线运行；`config check` 只读核查文件权限、TLS/代理、`/openapi.json` 与 `/v2/clusters` 鉴权，不调用 `/v1`。

## 后续步骤

- 部署流程见[模型运维指南](model-ops-guide.md)与 [Skill 入口](../../skills/gpustack-model-ops/SKILL.md)。
- 完整标志、选择器与错误码见 [CLI 命令契约](../contracts/cli-command-contract.md)。
