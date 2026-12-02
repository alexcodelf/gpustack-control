# Security Policy

## Supported Versions

| Version | Python | Target GPUStack Server | Status |
| --- | --- | --- | --- |
| `0.1.x` (`main`) | `3.11+` | `v2.3.0`, `v2.3.1` | Supported |

## Reporting a Vulnerability

Please report suspected security vulnerabilities, credential leaks, or safety-gate bypasses privately using [GitHub Security Advisories](https://github.com/alexcodelf/gpustack-control/security/advisories/new).

Do not open public GitHub issues for security problems, and never include real API keys, bearer tokens, private cluster IP addresses, or unredacted server logs in bug reports.

## Credential Handling and Safety Boundaries

- Local storage: connection profiles and saved keys created by `gpustackctl configure` live in `~/.config/gpustackctl/config.toml` (or `$XDG_CONFIG_HOME/gpustackctl/config.toml`) with mode `0600` permissions inside a `0700` directory. Saved deployment plans, receipts, and snapshots live under `~/.gpustackctl` (or `$GPUSTACKCTL_STATE_DIR`).
- Secret inputs: prefer `--api-key-file` (accepting private `0600`/`0400` files, controlled read-only secret mounts, and Kubernetes `Secret` `..data` paths), `--api-key-stdin`, or environment variables (`GPUSTACK_URL`, `GPUSTACK_API_KEY`) so secrets do not enter shell history or process arguments.
- Key isolation: keep management credentials (`GPUSTACK_API_KEY`) separate from inference credentials. Use `gpustackctl access create` to issue scoped inference keys (`scope=["inference"]` and `allowed_model_names`).
- Transport security: HTTPS verifies server certificates and hostnames by default, including localhost. Set `SSL_CERT_FILE` for a private CA bundle.
- Explicit write confirmation: all 22 confirmation commands accept `--yes` and `--confirm` interchangeably (interactive TTY runs prompt `[y/N]` when `--no-input` is omitted), and 22 write and deploy commands support `--dry-run` previews without `--yes`. `route-targets create`, `workers delete`, and `clusters delete` are not part of the 81-command CLI, which has no locally blocked commands (`execution_restrictions: {}`); use the GPUStack Web UI or IaC for those operations.
- Uncertain write outcomes: when a remote mutation ends with `write_outcome_unknown`, `gpustackctl` preserves the receipt and does not retry automatically.
