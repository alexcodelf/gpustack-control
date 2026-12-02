# Install the Skill and CLI

Install the `gpustack-model-ops` Skill into an Agent Skills-compatible client and install `gpustackctl` into a Python 3.11+ environment (optional `[dependency-groups].upstream` SDK contract tests stay pinned to `<3.13`). `gpustackctl` talks to GPUStack over native HTTPX (`httpx`, `jsonschema`, and `truststore`) without installing the `gpustack` package.

## Install the Skill

With Node.js 22.20 or later, run the interactive installer from your project root (or pass `.` from a local checkout):

```bash
npx skills add alexcodelf/gpustack-control
npx skills add .
```

Omitting `--agent` and `-y` lets you select target Agents with Space, pick project or user scope, and choose symlink or copy mode. For scripted or CI installs, pass explicit flags (`-g` installs globally and `--copy` copies references and assets):

```bash
npx skills add alexcodelf/gpustack-control --skill gpustack-model-ops --agent claude-code codex -g --copy -y
npx skills add ./skills/gpustack-model-ops --skill gpustack-model-ops --agent claude-code cursor pi --copy -y
```

For Claude Code without Node.js, add the repository marketplace and install the plugin:

```text
/plugin marketplace add alexcodelf/gpustack-control
/plugin install gpustack-model-ops@gpustack-control
```

Or copy `skills/gpustack-model-ops/` directly to the target Agent directory (reinstalling replaces the directory as a whole, leaving private work records outside it):

| Agent | Project directory | User directory | Explicit invocation |
| --- | --- | --- | --- |
| Claude Code | `.claude/skills/gpustack-model-ops/` | `~/.claude/skills/gpustack-model-ops/` | `/gpustack-model-ops` |
| Cursor | `.agents/skills/gpustack-model-ops/` or `.cursor/skills/gpustack-model-ops/` | `~/.cursor/skills/gpustack-model-ops/` | Type `/` and select `gpustack-model-ops` |
| Pi | `.agents/skills/gpustack-model-ops/` | `~/.agents/skills/gpustack-model-ops/` | `/skill:gpustack-model-ops` |
| Codex | `.agents/skills/gpustack-model-ops/` | `~/.agents/skills/gpustack-model-ops/` | `$gpustack-model-ops` |
| Antigravity | `.agents/skills/gpustack-model-ops/` | `~/.gemini/config/skills/gpustack-model-ops/` | Reference `gpustack-model-ops` |

`.claude-plugin/plugin.json` declares `"skills": "./skills/"` and `.claude-plugin/marketplace.json` registers the `gpustack-control` plugin marketplace, so Claude Code discovers the canonical directory without root `SKILL.md` duplicates. Restart or reload Agent discovery after installation (`Pi` supports `/reload`); explicit invocation loads instructions only and grants no write or inference permission.

In a source checkout, `python3 scripts/verify_skills.py --directory PATH` checks YAML frontmatter, local reference closure, and content digests offline (`external_validation="not_run"` until tested in host agents).

## Install `gpustackctl`

From a source checkout (or replace `.` with a supplied wheel path such as `./gpustackctl-0.1.0-py3-none-any.whl`):

```bash
python3 -m venv .venv-cli
.venv-cli/bin/python -m pip install --constraint constraints/mvp.txt .
.venv-cli/bin/python -m pip check
.venv-cli/bin/gpustackctl --version
```

Expose `gpustackctl` in the Agent's execution environment, or pass the full `.venv-cli/bin/gpustackctl` path when a GUI-launched Agent lacks venv activation:

```bash
. .venv-cli/bin/activate
command -v gpustackctl
gpustackctl capabilities --local --no-input --output json
```

## Configure and verify access

Create a local profile using `--api-key-file` (or `--api-key-stdin`) so keys stay out of Agent prompts and shell history, then verify configuration and fleet state:

```bash
gpustackctl configure --profile dev --url https://gpustack.example.com --api-key-file /private/path/management.key --no-input
gpustackctl configure --profile dev --url https://gpustack.example.com --api-key-file /private/path/management.key --no-input --check --check-tenant
gpustackctl --profile dev config get --no-input --output json
gpustackctl --profile dev config check --no-input --output json
gpustackctl --profile dev status --no-input --output json
gpustackctl --profile dev models list --no-input --output json
```

- `configure` (without `--check` or `--check-tenant`) and `config get`, `config list`, `config use`, `config clear-key`, and `config delete` stay 100% offline. Adding `--check` or `--check-tenant` (with optional `--read-timeout SECONDS`) saves the profile first and runs read-only diagnostics.
- `--api-key-file` accepts regular UTF-8 private files (`0600`/`0400`), read-only mounted secret files (`0444`/`0440`/`0400` in a non-writable directory), and Kubernetes `..data` Secret symlinks; symlinks elsewhere, writable files or parent directories, extra hardlinks, and FIFOs fail with `credential_input_invalid`.
- `config check` inspects four read-only stages without sending `/v1` inference requests (`inference_request_count=0`): `config_file`, `tls_and_proxy`, `server_openapi` (`GET /openapi.json`), and `management_auth` (`GET /v2/clusters`, plus `/v2/users/me`, `/v2/users/me/organizations`, and key ownership with `--check-tenant`). When both `GPUSTACK_URL` and `GPUSTACK_API_KEY` are set without `--profile` or `GPUSTACK_PROFILE`, `config check`, `config list`, and `config get` still succeed even if `config.toml` has `0644` permissions or lacks `default_profile`, while `config check` warns with `chmod 600 <path>` and valid follow-up commands. Run `config whoami` to list the caller identity and visible `--organization-id` memberships directly. Local config failures exit `3` (`config_error`); remote auth or transport failures exit `4`.
- `status` (`--cluster-id ID`) returns a read-only `/v2` overview of clusters, workers, GPU devices, models, and tenant routes (`403`/`404` section errors degrade partially with `degraded_sections` and `status_section_unavailable` warnings).
