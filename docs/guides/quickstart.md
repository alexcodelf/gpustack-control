# Quickstart

English | [简体中文](quickstart.zh-CN.md)

Install `gpustack-model-ops` into your AI agent, install `gpustackctl`, and run a read-only check against GPUStack (`v2.3.0` or `v2.3.1`). Requires Python `3.11+` on macOS or Linux, a management API key in a private `0600` file, and optionally Node.js `22.20+` (`npx`).

## 1. Install the Skill

Run the interactive installer (or `npx skills add .` from a local checkout):

```bash
npx skills add alexcodelf/gpustack-control
npx skills add alexcodelf/gpustack-control --skill gpustack-model-ops --agent claude-code codex cursor pi -g --copy -y
```

From a local repository checkout (after cloning in Step 2) without Node.js, verify and install the Skill directly with Python 3.11+ (defaults to `~/.agents/skills/gpustack-model-ops`, or pass `--agent`):

```bash
python3 scripts/install_skill.py --agent claude-code cursor codex antigravity
```

In Claude Code without Node.js, you can also run `/plugin marketplace add alexcodelf/gpustack-control` then `/plugin install gpustack-model-ops@gpustack-control`, or copy `skills/gpustack-model-ops` into your agent directory:

| Agent | Project directory | User directory | Invocation |
| --- | --- | --- | --- |
| Claude Code | `.claude/skills/gpustack-model-ops/` | `~/.claude/skills/gpustack-model-ops/` | `/gpustack-model-ops` |
| Cursor | `.agents/skills/gpustack-model-ops/` | `~/.cursor/skills/gpustack-model-ops/` | `/` -> `gpustack-model-ops` |
| Pi / Codex | `.agents/skills/gpustack-model-ops/` | `~/.agents/skills/gpustack-model-ops/` | `/skill:gpustack-model-ops` or `$gpustack-model-ops` |
| Antigravity | `.agents/skills/gpustack-model-ops/` | `~/.gemini/config/skills/gpustack-model-ops/` | Name `gpustack-model-ops` in prompt |

Replace the entire directory on upgrade and store private task records outside it. See [execution.md](../../skills/gpustack-model-ops/references/execution.md) for host checks.

For online model-card and `config.json` inspection during tuning, users can optionally enable the official Hugging Face MCP server (`https://huggingface.co/mcp`) / `huggingface/skills` (`hf-cli`), or `modelscope/modelscope-skills` (`ms-hub`) / local `modelscope-mcp-server` on China or international networks (set `MODELSCOPE_ENDPOINT=https://www.modelscope.ai` for international ModelScope endpoints). Without any external MCP, built-in `gpustackctl models inspect --include-source-response` hydrates `config.json` on both Hugging Face and ModelScope alongside offline GPUStack Server catalog clues (see [tuning-clues.md](../../skills/gpustack-model-ops/references/tuning-clues.md)).

## 2. Install `gpustackctl`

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

If a desktop or background agent lacks the activated `PATH`, pass the absolute path `.venv-cli/bin/gpustackctl`.

## 3. Configure and Run Read-Only Checks

```bash
gpustackctl configure --profile dev --url https://gpustack.example.com --api-key-file /private/path/management.key --no-input
gpustackctl --profile dev config list --no-input --output json
gpustackctl --profile dev config get --no-input --output json
gpustackctl --profile dev config check --no-input --output json
gpustackctl --profile dev status --no-input --output json
gpustackctl --profile dev models list --no-input --output json
```

In CI, set `GPUSTACK_URL` and `GPUSTACK_API_KEY` instead of saving a profile. `configure`, `config list`, and `config get` run offline; `config check` verifies file permissions, TLS/proxy settings, `/openapi.json`, and `/v2/clusters` auth without calling `/v1`.

## Next Steps

- Review deployment workflows in the [Model Ops Guide](model-ops-guide.md) and [Skill Entry](../../skills/gpustack-model-ops/SKILL.md).
- Read full flags, selectors, and error codes in the [CLI Command Contract](../contracts/cli-command-contract.md).
