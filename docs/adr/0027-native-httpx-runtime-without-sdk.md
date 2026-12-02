# Native HTTPX runtime without upstream SDK dependency

On 2026-11-21, runtime `gpustack==2.3.0` was decoupled from `gpustackctl` into the
optional `[dependency-groups].upstream` test group while retaining full `v2.3.0`
API and schema alignment.

## Context

Shipping `gpustack==2.3.0` as a runtime `[project].dependencies` requirement pulled
the upstream server/worker dependency graph (`gpustack_runtime`, `kubernetes`,
`pydantic`, XML/auth build packages such as `libxmlsec1-dev` on Linux) into
every CLI environment. Importing `gpustack` eagerly triggered `KubernetesDeployer()`
initialization (causing kubeconfig permission errors when `~/.kube/config` is
inaccessible), inflated cold CLI startup to ~1.3 seconds, and forced TLS
configuration through an unpublicized lazy SDK builder (`sdk_tls_configuration_unsupported`).

## Decision

Move `gpustack==2.3.0` out of `[project].dependencies` and `constraints/mvp.txt`
into `[dependency-groups].upstream` for offline schema and alignment tests only.
At runtime, `gpustackctl` depends solely on `httpx>=0.28.1,<0.29`,
`jsonschema>=4.23,<5`, and `truststore>=0.10.4,<1`, with zero runtime imports of
`gpustack`, `pydantic`, or `kubernetes`.

Management and inference transports use `NativeHTTPClient` / `GPUStackClient`
(`src/gpustack_ctl/clients/gpustack_client.py`) built directly on `httpx.Client`
and `httpx.AsyncClient`. Each client configures its own `ssl.SSLContext` via
`truststore` and explicit `SSL_CERT_FILE`/`SSL_CERT_DIR` validation before
connecting, always verifying certificates and hostnames without runtime SDK
fallback or `sdk_tls_configuration_unsupported`. Backend version resolution for
deployment planning (`resolve_target_version` in `resources/backend_dependency.py`) runs in
pure Python without importing upstream backend modules.

## Scope and consequences

Runtime startup is reduced (~173 ms measured cleanly without `gpustack` or
`kubernetes` in `sys.modules`), wheel verification (`scripts/verify_wheel_install.py`)
checks only the three direct runtime packages, and TLS contexts stay isolated per
client instance. Regression coverage (`tests/unit/test_runtime_dependency_contract.py`,
`tests/unit/test_native_http_client.py`) enforces AST/subprocess absence of
`gpustack`/`kubernetes` imports at runtime, while upstream schema/route/model
alignment suites continue running against `gpustack==2.3.0` via the `upstream`
dependency group (with `KUBECONFIG=/dev/null` when tests import upstream packages).
See [ADR-0016](0016-server-integration-contract.md),
[ADR-0018](0018-release-pair-and-upstream-support-contract.md), and
[ADR-0026](0026-bind-deployment-backend-dependencies.md).
