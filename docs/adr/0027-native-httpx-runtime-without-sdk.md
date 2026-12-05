# ADR-0027: Native HTTPX runtime without upstream SDK dependency

Runtime `gpustack` was decoupled from `gpustackctl` into the optional `[dependency-groups].upstream` test group while keeping full `v2.3.0` and `v2.3.1` API and schema alignment.

## Context and Decision

Shipping `gpustack` inside `[project].dependencies` pulled Server/Worker packages (`gpustack_runtime`, `kubernetes`, `pydantic`, and Linux XML/auth build tools) into every CLI environment, triggered `KubernetesDeployer()` on import, slowed cold startup to ~1.3 seconds, and coupled TLS handling to an unpublicized SDK builder.

- Move `gpustack==2.3.1` (`python_version < '3.13'`) into `[dependency-groups].upstream` for offline schema-alignment tests only.
- Depend at runtime solely on `httpx>=0.28.1,<0.29`, `jsonschema>=4.23,<5`, and `truststore>=0.10.4,<1` (`constraints/mvp.txt`), with zero runtime imports of `gpustack`, `pydantic`, or `kubernetes`.
- Build management and async inference transports directly in `NativeHTTPClient` / `GPUStackClient` (`src/gpustack_ctl/clients/gpustack_client.py`), configuring an isolated `ssl.SSLContext` via `truststore` and explicit `SSL_CERT_FILE`/`SSL_CERT_DIR` checks per client.
- Resolve backend dependency versions (`resolve_target_version` in `src/gpustack_ctl/resources/fleet_status.py`) in pure Python.

## Consequences

Cold CLI startup runs in ~170 ms without loading `gpustack` or `kubernetes`, wheel verification (`scripts/verify_wheel_install.py`) checks only the three direct runtime dependencies, and architecture/runtime-dependency tests enforce zero forbidden imports across `src/gpustack_ctl/`.
