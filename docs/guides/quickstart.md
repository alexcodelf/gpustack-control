# Quickstart

English | [简体中文](quickstart.zh-CN.md)

This guide walks you through installing `gpustackctl`, adding the `gpustack-model-ops` Skill to your AI agent, and running your first read-only health check against a GPUStack server.

> [!NOTE]
> **Prerequisites**
>
> 1. Python `3.11+` on macOS or Linux.
> 2. A running GPUStack server (`v2.3.0` or `v2.3.1`) and a management API key stored in a private file (`0600` permissions).
> 3. Optional: Node.js `22.20+` (`npx`) to install the Skill automatically.

## Step 1: Install the Skill

With Node.js `22.20+`, run the interactive installer from your project directory:

```bash
npx skills add alexcodelf/gpustack-control
```

Because this command omits `--agent` and `-y`, `skills` opens an interactive prompt where you press Space to select any supported agent (such as Claude Code, Cursor, Codex, OpenCode, Antigravity, Pi, or Qoder), choose project or user scope, and pick symlink or copy. From a local clone, run `npx skills add .`.

For CI or scripted setups, pass explicit flags (`--copy` retains reference guides and templates; `-g` installs globally):

```bash
npx skills add alexcodelf/gpustack-control --skill gpustack-model-ops --agent claude-code codex cursor pi -g --copy -y
npx skills add . --skill gpustack-model-ops --agent claude-code codex cursor pi --copy -y
```

Without Node.js, Claude Code users can install the repository directly as a plugin:

```text
/plugin marketplace add alexcodelf/gpustack-control
/plugin install gpustack-model-ops@gpustack-control
```

Or copy the full Skill directory directly into your agent's Skill folder (Claude Code project example):

```bash
mkdir -p .claude/skills
cp -R skills/gpustack-model-ops .claude/skills/
```

| Agent | Project directory | User directory | Invocation |
| --- | --- | --- | --- |
| Claude Code | `.claude/skills/gpustack-model-ops/` | `~/.claude/skills/gpustack-model-ops/` | Type `/gpustack-model-ops` |
| Cursor | `.agents/skills/gpustack-model-ops/` or `.cursor/skills/gpustack-model-ops/` | `~/.cursor/skills/gpustack-model-ops/` | Open `/` and select `gpustack-model-ops` |
| Pi | `.agents/skills/gpustack-model-ops/` | `~/.agents/skills/gpustack-model-ops/` | Type `/skill:gpustack-model-ops` (run `/reload` if needed) |
| Codex | `.agents/skills/gpustack-model-ops/` | `~/.agents/skills/gpustack-model-ops/` | Type `$gpustack-model-ops` or pick from `/skills` |
| Antigravity | `.agents/skills/gpustack-model-ops/` | `~/.gemini/config/skills/gpustack-model-ops/` | Mention `gpustack-model-ops` in your prompt |

When upgrading the Skill, replace the entire directory and keep private task records outside it. See [installation.md](../../skills/gpustack-model-ops/references/installation.md) for host-specific details.

## Step 2: Install gpustackctl

The three names used across this project refer to distinct pieces:

| Name | Role |
| --- | --- |
| `gpustack-model-ops` | Skill directory installed into your AI agent |
| `gpustackctl` | Python package and CLI binary (`httpx`, `jsonschema`, `truststore`) |
| `gpustack-control` | GitHub repository name |

Clone the repository and install into an isolated Python virtual environment:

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
> Desktop or background agents may not inherit an activated virtual environment `PATH`. Run `command -v gpustackctl` inside the agent shell; if it is missing, pass the absolute path `.venv-cli/bin/gpustackctl`.

`capabilities --local` lists registered commands offline without connecting to a GPUStack server. Append `--schema` to export argument schemas.

## Step 3: Configure Connection and Verify Access

Store your management API key in a private `0600` file (or pass it via `--api-key-stdin`) instead of pasting it into agent chat. Save a profile and run a read-only check:

```bash
gpustackctl configure --profile dev --url https://gpustack.example.com --api-key-file /private/path/management.key --no-input
gpustackctl --profile dev config list --no-input --output json
gpustackctl --profile dev config get --no-input --output json
gpustackctl --profile dev config check --no-input --output json
gpustackctl --profile dev status --no-input --output json
gpustackctl --profile dev models list --no-input --output json
```

Replace the example URL and key path with your own environment. In CI or containers, you can set `GPUSTACK_URL` and `GPUSTACK_API_KEY` environment variables instead (select a profile with `--profile` or `GPUSTACK_PROFILE`).

- `configure`, `config list`, and `config get` run offline without contacting the server.
- `config check` runs read-only checks on file permissions, TLS and proxy settings, `/openapi.json`, and `/v2/clusters` auth without echoing secrets or calling `/v1` inference endpoints.
- `status` returns a fleet overview across clusters, workers, GPUs, model deployments, and model routes.

Once connectivity passes, start with a read-only prompt in your agent:

> Use `gpustack-model-ops` with the `dev` profile to list existing model deployments. After I pick one, summarize its status and recent logs without deploying, restarting, creating keys, or running inference.

## Next Steps

- Deploy models using staged `deploy plan`, review, and `deploy apply --confirm`. See the [Model Ops Guide](model-ops-guide.md) and [Skill Entry](../../skills/gpustack-model-ops/SKILL.md).
- Review full flags, output envelopes, and error codes in the [CLI Command Contract](../contracts/cli-command-contract.md).
