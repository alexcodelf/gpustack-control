# Resource maintenance

Use this guide for explicitly authorized fleet status, Worker maintenance, read-only cluster or backend inspection, route, or route-target operations under [SKILL.md](../SKILL.md). Check `--help` on any command before executing.

## Fleet status, selectors, and `--dry-run`

```bash
gpustackctl status --cluster-id 1 --no-input --output json
gpustackctl backends list --backend-source custom --no-input --output json
gpustackctl clusters topology 1 --no-input --output json
gpustackctl workers update 1 --maintenance enabled --maintenance-message "GPU drain" --dry-run --no-input --output json
gpustackctl route-targets set-fallback 301 --status-code 5xx --yes --no-input --output json
```

- **`gpustackctl status`**: read-only `/v2` overview across clusters, Workers, GPU devices, models, and tenant routes (`--cluster-id ID` scopes cluster-bound sections; `--read-timeout SECONDS` caps request time).
- **Partial status reads**: `403` or `404` on individual sections records `degraded_sections` and `status_section_unavailable` warnings without failing the remaining sections.
- **Read, delete, and Worker maintenance selectors**: `get`, `delete`, `access`, `topology`, `policy`, and `workers update` accept `ID_OR_NAME`, `--id ID`, or `--name NAME`. Numeric positional arguments resolve directly to IDs; `routes` also matches `effective_name` containing `/`; ambiguous exact names return `user_action_required` with `candidate_ids`.
- **Update and strict-ID selectors**: `routes update` and `api-keys update` take `ID_OR_NAME` or `--id ID` (`--new-name`/`--name` renames routes; `api-keys update` rejects renaming; `models update` takes `ID_OR_NAME` with `--new-name`). `route-targets`, `instances {get,log-options}`, and `models {file-get,file-reset}` take positive integer IDs.
- **`--dry-run` previews**: all `22` `--dry-run` commands (all `23` confirmation commands except `access create`) run local validation, scope checks, and redacted `before`/`after`/`diff` or planned-request previews without `--yes` (`request_outcome="not_sent"`).

## Backends and deployment dependencies

- **`backends list`, `backends catalog`, and `backends get`**: all `backends` CLI commands are read-only. `backends list` filters visible backends with `--search`, `--backend-source {built_in,community,custom}`, `--community`, and `--include-deprecated` (no `--sort-by` or `--watch*`). `backends catalog` reads the resolved catalog at `GET /v2/inference-backends/list` (`--cluster-id` optional).
- **Custom backend administration**: creating, updating, or deleting custom inference backend rows stays in the GPUStack Web UI or IaC. After a custom backend exists on Server, `backends list`/`catalog`/`get` and `deploy plan` use it normally.
- **Dependency binding**: new plans bind visible backend and version configs; apply halts on `backend_dependency_changed` or `backend_dependency_unverified` (inspect `changed_fields` and replan).

## Workers and clusters

- **`workers list` and `workers get`**: `list` filters Workers by `--cluster-id`, `--name`, `--uuid`, `--me`, and repeatable `--label KEY=VALUE`, and supports `--sort-by` and `--watch*`. `--me --watch` is always rejected locally before connecting, and `--sort-by` with `--watch` strips `sort_by` with warning `watch_sort_by_ignored`. `get` reads one Worker by ID or exact name.
- **`workers update`**: accepts positional `ID_OR_NAME`, `--id ID`, or `--name NAME`, and updates `--maintenance enabled|disabled` and `--maintenance-message` only (`--dry-run` or `--yes`/`--confirm`). Use this for day-2 Worker drain and cordon operations.
- **`clusters {list,get,access,topology}`**: all `clusters` CLI commands are read-only. `list` filters with `--name`, `--search`, `--mine`, `--gpu-instance-enabled`, and `--sort-by` (no `--watch*`). `access` reads `/v2/clusters/{id}/access`; `topology` reads `/v2/clusters/{id}/topology`.
- **Excluded cluster and Worker administration**: Worker deletion, Worker renaming, Worker label editing, SSH private key downloads, cluster CRUD (`create`, `update`, `delete`, `set-default`), `topology-locations`, and `topology --preview-file` are excluded from the CLI and handled in the GPUStack Web UI or IaC.

## Routes and route targets

- **`routes list` and `routes create`**: `list` filters by `--name`, `--search`, and `--categories` with `--sort-by` (no `--watch*`); `create` accepts `--yes` or `--dry-run`, `"decision"` alongside `llm` and earlier categories, `--plugins-json` ([access.md](access.md)), and `--result-file PATH`.
- **Uncertain route creation**: success requires an integer ID from the single `POST`. Without a reliable response ID, name matches are candidates and never confirm ownership; a missing, empty, partial, or complete-looking file after forced termination proves neither submission nor completion.
- **`routes update --targets-json`**: replaces the complete route target set and deletes omitted targets; use `route-targets update` for single-target edits (`--model-id`, `--provider-id`, `--overridden-model-name`, `--max-running-requests`, `--weight`, `--clear-*`).
- **`route-targets list`, `update`, and `delete`**: `list` filters by `--name`, `--search`, `--route-name`, `--model-id`, and `--provider-id` with `--sort-by` (no `--watch*`). `update` rejects `fallback_status_codes` (`fallback_status_codes_use_set_fallback`) and `gpustack-lb-typesafe` providers (`provider_decision_service_unsupported`), exits with `phase=no_changes` when equal, and verifies within 10s. Appending arbitrary targets (`route-targets create`) is excluded from the CLI because Server `add-targets` replaces the complete route target set (`deploy apply` creates model targets); never emulate append via parent-route replacement.
- **`route-targets set-fallback`**: pass `--status-code 5xx`/`4xx` or `--clear --yes` (or `--dry-run`); reads the complete route target set before and after `POST`. Pre-write drift checks are not an atomic lock; inspect targets before acting on unknown outcomes.
- **Organization alignment**: when `--organization-id` or `GPUSTACK_ORGANIZATION_ID` is set, writes on existing routes, targets, and API keys verify `owner_principal_id` (`organization_mismatch` or `organization_scope_unverified`, `request_outcome=not_sent`).

## Partial success on `deploy apply`

On create-time `write_outcome_unknown`, `deploy apply` retains plan identity, environment context, and read-only `models status`/`models logs` commands while running at most one read-only lookup by planned name. When creation succeeded while route binding or readiness stayed incomplete, the receipt reports `request_outcome=succeeded`, `partial_success=true`, `created_resources`, and `incomplete_steps`.

Local HTTP fixture tests cover these commands and never substitute for live Server permission or cascade checks.
