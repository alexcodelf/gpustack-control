# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Version `0.1.0` is under the [MIT license](LICENSE). Local, CI, and live verification scope are recorded in [the validation summary](docs/release/validation.md).

## [Unreleased]

### Added

- `81` commands across `17` top-level groups (`44` `api_surface` entries, `0` locally blocked stubs with `execution_restrictions: {}`), including `backends catalog`, `config whoami`, `models {catalog,pd-modes,draft-models,my-models,files,file-get,file-reset}`, and `instances {list,get,log-options}`.
- `--watch` streaming on `6` dynamic list commands (`7` total `--output jsonl` streaming commands with `models logs --follow`), `--sort-by` on `10` list commands (`uses_order_by=True`), `--dry-run` on `22` commands, `--yes`/`--confirm` aliasing across all `23` confirmation commands, and `79` dedicated `--pretty` renderers.
- Pure-Python YAML `-f` parsing, `--output-file`/`--save-to` aliases, headless `deploy` (`--spec-file` or exact `--model` + `--cluster-id`), extended `--jq` operators, and compact `capabilities --local --schema`.

### Changed and Removed

- Consolidated the pure-Python `gpustack_ctl` package to `80` runtime modules with zero `gpustack`, `pydantic`, or `kubernetes` imports ([ADR-0027](docs/adr/0027-native-httpx-runtime-without-sdk.md), [ADR-0028](docs/adr/0028-layered-architecture-and-canonical-primitives.md)).
- Pruned UI-mirror and admin CRUD surfaces (`dashboard`, `usage`, `cache-services`, server `benchmarks`, `clusters`/`backends`/`model-providers` writes, `workers {delete,label-options,labels,privatekey}`, `route-targets create`, and auxiliary `models` commands), merged `models instances` into `instances list --model` and `access revoke` into `api-keys delete`, and narrowed `workers update` to maintenance mode.

## [0.1.0]

- Initial `gpustackctl` pure-Python CLI (`httpx`, `jsonschema`, `truststore`) supporting GPUStack `v2.3.0` and `v2.3.1` (`202` stop-barrier restart/delete, `decision` routes), `models smoke`/`benchmark`, snapshots, rollouts, runtime evidence, and the `gpustack-model-ops` Skill ([ADR-0013](docs/adr/0013-agent-led-tuning-and-cli-primitives.md)).
