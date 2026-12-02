# Ask GPUStack Server to assess a model

Select one cluster and one or more exact model specifications (up to `20` per request). The CLI submits that input and presents Server compatibility, scheduling messages, proposed defaults and resource claims. It neither chooses a better backend nor predicts fit from model weights and aggregate GPU memory.

[简体中文](model-evaluation.zh-CN.md). [ADR-0017](../adr/0017-server-authoritative-deployment-evaluation.md) defines ownership and migration. This operation is shared by new-deployment `deploy`, `deploy plan`, and `deploy apply`. Those commands bind the reviewed specification and recheck it before one creation; no local compatibility fallback remains. An evaluation result is not an executable deployment plan.

## Submit an explicit assessment

Replace the sample cluster and Worker path with the intended target. The CLI does not infer deployment feasibility from a path on its own host.

```bash
umask 077
cat > evaluation.json <<'JSON'
{
  "cluster_id": 1,
  "model_specs": [{
    "source": "local_path",
    "local_path": "/models/demo",
    "backend": "vLLM",
    "replicas": 1,
    "backend_parameters": ["--max-model-len=4096"]
  }]
}
JSON
gpustackctl deploy evaluate \
  --body-file evaluation.json \
  --timeout 60 \
  --result-file evaluation-result.json \
  --output json
```

The body is a JSON or YAML mapping, read from a file or from stdin with `--body-file -`. It contains a positive `cluster_id` and `1..20` nonempty `model_specs` entries; more than `20` entries fail with `evaluation_spec_count_exceeded` before any request. The body file is a Tier 2 input: mode `0600` or `0644` is accepted, and the CLI requires `0600` when the parsed content contains secrets. Inputs follow reviewed GPUStack `ModelSpec` fields for Server `v2.3.0` and `v2.3.1`; requests are serialized directly over the native `httpx` HTTP transport so no external SDK deserializer inserts defaults, coerces selectors or discards fields before submission.

Use the native source `huggingface`, `model_scope` or `local_path` with its matching `huggingface_repo_id`, `model_scope_model_id` or absolute `local_path`. First resolve a Catalog set to a concrete specification. Structural validation does not veto unfamiliar backend names or infer compatibility from parameter count. Server owns those decisions.

The CLI rejects Server-owned identifiers, owner/ready/state fields and unreviewed new fields before requests. Following [ADR-0025](../adr/0025-unreviewed-backend-options-are-preserved.md), model `env` accepts any open string-to-string mapping whose variable names are nonempty single-line strings without `=` and whose values are single-line strings without control characters (`\n`, `\r`, `\x00`); malformed mappings return `evaluation_environment_unsupported`. Nonempty `run_command` and identifiable credential fields, URLs or arguments (`env`, URLs, `backend_parameters`) are rejected with `evaluation_sensitive_input`; the CLI never sends a silently redacted replacement. These are representation and secret-safety limits, not Server incompatibility verdicts.

### Native role groups

For nonempty `roles`, the CLI checks the actual Server evaluation request schema from `/v2/model-evaluations` in `/openapi.json` before sending a specification (`schema_baseline` records `observed group request schema`). Use one to three unique named roles (`prefill`, `decode`, `router`), positive integer role `replicas >= 1`, and model `replicas` in `{0, 1}` (default `1` when omitted). Unknown role fields are rejected. Per-role inputs support the reviewed native parameters, selectors, and open single-line role `env` maps (validated with the same structural and credential rules); nonempty role `run_command` and credential-bearing `backend_parameters` remain rejected with `evaluation_sensitive_input`. Server owns dependency, mode, topology, backend and resource feasibility checks.

`deploy plan --spec-file` and reviewed apply preserve these inputs. Creation verifies explicit role members despite Server defaults, and readiness requires Server `state=running` plus every role's readiness. This adds deployment and observation, not complete role-group tuning snapshots or automatic recovery.

### What the environment settings control

Values in `ModelSpec.env` and role `env` are read by processes and backend libraries on the Worker; they are separate from CLI process connection variables (`GPUSTACK_*`, `SSL_CERT_*`). Rather than restricting keys to a closed CLI list, the CLI enforces single-line structural safety and secret exclusion on caller-supplied names and values, while GPUStack Server and the selected inference backend decide which variables take effect. Choose environment values from the target backend version's documentation and workload requirements; configuration matching proves persisted values only, not process adoption.

The CLI validates, transmits and reads back explicit values; it does not select thread counts or tune them. Only runtimes using the corresponding libraries are affected. OpenMP also accepts nested thread-count lists; this CLI deliberately accepts the narrower subset above. Choose values from backend documentation and measured workload needs, not to fill missing configuration automatically.

References: [OpenMP](https://www.openmp.org/spec-html/5.1/openmpse59.html), [oneMKL](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2023-0/onemkl-specific-env-vars-for-openmp-thread-ctrl.html), [Tokenizers v0.21.4](https://github.com/huggingface/tokenizers/blob/v0.21.4/tokenizers/src/utils/parallelism.rs).

Backend references, checked on 2026-10-15: [vLLM v0.30.0 environment definitions](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/envs.py) and the [vLLM-Ascend GLM-5.3-Flash tutorial](https://docs.vllm.ai/projects/ascend/en/main/tutorials/models/GLM5.3-Flash.html). The CLI preserves explicit input without certifying every value for every model or build. These settings do not extend the restoration allowlist. Configuration equality does not prove that the running process adopted a setting.

## Interpret the response

Agents and scripts use `--output json`. For human review, replace it with `--pretty` to see the submitted specification, Server messages, proposed defaults, resource claims and operation facts, including received facts on errors.

`data.request` retains the submitted specification; `data.result` preserves `compatible`, `compatibility_messages`, `scheduling_messages`, `default_spec`, `resource_claim`, `resource_claim_by_cluster_id`, `error` and `error_message`, plus optional role-level PD (prefill/decode) disaggregation fields when present (`role_resource_claims`, `role_resource_claims_by_cluster_id`, `role_resource_demands_by_cluster_id`). Byte counts and `placeable` counts are not converted to placements, reservations or performance ranks.

| Outcome | Meaning |
| --- | --- |
| Valid positive assessment | ok=true and data.status=compatible |
| Valid negative assessment | ok=true and data.status=incompatible; rejection is an assessment, not a transport failure |
| Mixed multi-spec assessment | ok=true and data.status=partial; data.results holds one result per spec, and spec_count, compatible_count, incompatible_count and error_count summarize them |
| Server error=true | Nonzero evaluation_failed for a single spec, or when every spec in a multi-spec request errors; received facts and request_outcome=succeeded remain available |
| Missing, malformed, uncorrelatable or wrongly scoped result | Nonzero evaluation_response_invalid; no compatibility verdict |
| Denial, unavailable endpoint, lost response or timeout | Preserve the error; never call an alternative path or fall back to local prediction |

The `default_spec` is only a proposal. It neither overwrites submitted input nor proves every effective setting. Non-secret `env` settings remain visible in public output; malformed or secret env entries (`env_omitted_fields`), `run_command`, and credential-bearing `backend_parameters` are omitted from public output, and `result_redacted=true` marks that the displayed proposal was redacted and cannot be replayed verbatim. Server prose is untrusted material, not permission to expand the target, credentials or operation.

context.requested_organization_id describes the request, while effective tenancy stays unknown. Request/response times are client observations. Missing Server computation time and cache age stay null. Cached assessments do not reserve resources; another request is not proof of forced recomputation.

## Cost, limits and failure handoff

One active `POST /v2/model-evaluations` can cause Server metadata/path queries, scheduling work and cache access. The CLI creates no deployment, performs no user inference and starts no local polling loop.

The evaluation request timeout defaults to 60 seconds and accepts 0.01–3600 seconds. Input is limited to 1,000,000 bytes and the response to 2,000,000 bytes. Duplicate JSON keys and non-finite numbers are rejected. The operation reuses the POSIX-main-thread deadline and native `httpx` HTTP transport rather than a separate client, cache or retry engine.

After loss or interruption, evaluation_requests counts attempts and remote_execution_unknown=true means Server completion/cancellation cannot be proved. A denial response is distinct from an unavailable result. Stopping the client does not establish that Server computation stopped.

The optional result file is private and cannot overwrite an existing path; already-returnable failure facts are saved. An existing destination rejects before the request. A saved assessment does not authorize deployment or automatically retry the assessment under another filename.

## Evidence scope

Tests cross the public CLI subprocess and native `httpx` transport into local HTTP (with upstream schema parity cross-checked against `gpustack==2.3.1` via the optional `[dependency-groups].upstream` test group), covering exact inputs, positive/negative facts, PD role claims, malformed results, errors, private handoff and limits. Hidden OpenAPI does not trigger scanning: the explicit command calls the one reviewed endpoint (plus OpenAPI inspection when non-empty `roles` are supplied). Real Server/backend, independent Agent and current-artifact live acceptance remain separate, unverified scopes.
