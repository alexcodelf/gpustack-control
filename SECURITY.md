# Security Policy

| Version | Python | Target GPUStack Server | Status |
| --- | --- | --- | --- |
| `0.1.x` (`main`) | `3.11+` | `v2.3.0`, `v2.3.1` | Supported |

Report vulnerabilities, credential leaks, or safety-gate bypasses privately via [GitHub Security Advisories](https://github.com/alexcodelf/gpustack-control/security/advisories/new). Never post real keys, bearer tokens, private IPs, or unredacted cluster logs in public issues.

## Credential and Safety Rules

- `gpustackctl configure` stores profiles in `~/.config/gpustackctl/config.toml` (`$XDG_CONFIG_HOME/gpustackctl/config.toml`) with `0600` permissions inside a `0700` directory; plans, receipts, and snapshots live under `~/.gpustackctl` (`$GPUSTACKCTL_STATE_DIR`).
- Pass credentials via `--api-key-file` (`0600`/`0400` files, non-writable mounts, or Kubernetes `Secret` `..data` paths), `--api-key-stdin`, or env vars (`GPUSTACK_URL`, `GPUSTACK_API_KEY`) instead of shell argv.
- Keep management `GPUSTACK_API_KEY` separate from inference credentials (`gpustackctl access create` issues `scope=["inference"]`, `allowed_model_names` keys).
- HTTPS verifies certificates and hostnames via `truststore` by default (use `SSL_CERT_FILE` or `SSL_CERT_DIR` for private CAs).
- All `23` confirmation commands accept `--yes` and `--confirm` (TTY prompts `[y/N]`; `22` accept `--dry-run`; `execution_restrictions: {}`). On `write_outcome_unknown`, `gpustackctl` preserves the receipt and never replays automatically.
