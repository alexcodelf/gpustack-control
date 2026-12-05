# ADR-0028: Layered architecture and canonical primitives

`src/gpustack_ctl/` organizes all CLI code into 80 modules across strict acyclic layers with canonical owners for cross-cutting helpers and zero cross-package private imports.

## Rules

1. **Acyclic module graph**: Zero import cycles anywhere in `src/gpustack_ctl/`.
2. **Package layer boundaries**:
   - `core` imports no other subpackage.
   - `clients` imports only `core` and `clients`.
   - `output` imports only `core` and `output`.
   - Domain packages (`resources`, `models`, `deploy`, `runtime`, `inference`) never import `commands` or `cli`.
   - Only `cli`, `__main__`, `commands/capabilities.py`, and `commands/completion.py` import `cli` metadata (`core/context.py` lazily imports `clients/gpustack_client.py:build_client`).
3. **No cross-package `_private` imports**: Non-dunder `_`-prefixed symbol or module path segments are forbidden across package boundaries (`commands/_helpers.py` stays intra-package).
4. **Startup import hygiene**: Importing `gpustack_ctl.cli` or running `--version`, `--help`, or `completion` never loads `httpx`, `jsonschema`, or `gpustack_ctl.output`.

## Package Layout and Canonical Owners

```text
cli.py / cli_help.py -> commands/ (9 modules)
  ├── output/ (envelope, event_stream, follow_up, pretty, projection, rendering, terminal)
  ├── deploy/ (planner/{contracts,deploy}, creation_verification, deploy_executor, deployment_{change,identity,readiness}, launch_deployment)
  ├── inference/ (benchmark, inference_execution, inference_smoke)
  ├── runtime/ (instance_rollout, operation_records, runtime_evidence)
  ├── models/ (configuration_{identity,snapshot}, model_{discovery,evaluation,inspection,logs,management,observation,resolution,update_payload}, restoration_verification, sources/base)
  ├── resources/ (access_management, capability_management, config_check, fleet_status, inventory, route_management, route_target_management, write_workflow)
  ├── clients/ (gpustack_adapter, gpustack_client, watch_stream)
  └── core/ (api_surface, cli_schema, config, context, control_input, errors, exit_codes, file_input, log_scrubbing, read_deadline, redaction, structured_input, value_utils)
```

`tests/unit/test_architecture_contracts.py` enforces acyclicity, import resolution, layer boundaries, private-import bans, and startup hygiene via AST and subprocess checks. See [ADR-0013](0013-agent-led-tuning-and-cli-primitives.md) and [ADR-0027](0027-native-httpx-runtime-without-sdk.md).
