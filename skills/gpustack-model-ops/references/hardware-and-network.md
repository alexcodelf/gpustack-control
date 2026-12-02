# Hardware assessment, network paths, and TLS/proxy

Use this guide for GPU, NPU, CPU, or multi-worker deployments when the target hardware or backend is not already proven in this environment. The Agent gathers observed facts, `gpustackctl` runs explicit commands, and GPUStack Server decides scheduling and compatibility.

```text
user goal -> Agent research and decisions -> gpustackctl -> GPUStack
```

Do not start from a copied parameter set. Match the model, accelerator, engine build, container image, and workload before reusing any configuration. A version-scoped record from one Ascend 910B3 machine is evidence for that environment, not defaults for other accelerators.

## Start from required capabilities

Record task type, tool or vision needs, language, context length, concurrency, and acceptable quality trade-offs. Shortlist exact model repositories and revisions using publisher model cards and matching engine documentation, and keep required capabilities intact when sizing memory.

For each candidate, record the source, weight format, revision, engine build requirement, selection reason, memory evidence, and open questions. `models resolve` finds references and `models inspect` reads optional source metadata; neither ranks quality nor confirms deployment feasibility.

## Separate three kinds of evidence

| Evidence | Use | Limit |
| --- | --- | --- |
| Theoretical weight estimate | Parameter count times bits per weight divided by eight gives raw weight bytes | Excludes quantization metadata, runtime buffers, KV cache, activations, and loading peaks |
| Server assessment | `deploy evaluate` or `deploy plan` runs Server resource estimation for one cluster and specification | Leaves capacity reservation, startup behavior, and runtime speed unverified; may read cached results |
| Runtime and benchmark | Observed allocations, engine startup logs, same-target generation, and bounded samples | Applies only to the recorded model, build, hardware, workload, and concurrency |

Verify supported sharding, per-device allocations, accelerator architecture, interconnect, and engine loading peaks; free memory summed across cards never establishes a fit. MoE active parameters differ from total resident weights, and KV cache scales with architecture, dtype, context length, and concurrency; read `GPU KV cache size` from engine startup logs when available.

## Review one hardware specification

Write a private native specification (`0600`), then run `deploy plan --spec-file PATH --cluster-id ID --no-input --output json`. Save the submitted specification and returned Server defaults separately. A Server default or Catalog mode proposes a compatible baseline without guaranteeing optimal speed.

| Situation | Candidate to research | Evidence before adoption |
| --- | --- | --- |
| Fits one accelerator | One replica on that device | Server admission, startup logs, and workload checks |
| Weights exceed one device | Supported tensor or pipeline parallelism, or compatible quantization | Backend support for the layout and kernels, plus per-device fit and interconnect checks |
| Several Workers | Explicit cross-Worker placement | Server assessment, network topology, and Worker-to-Worker runtime connectivity |
| High concurrent load | Context, cache, or batching trade-offs, or additional replicas | Required capabilities intact; compare latency, throughput, errors, and memory on fixed inputs |
| RAM fallback | Engine-specific CPU offload or CPU execution | Verified backend support, host RAM headroom, and measured throughput |

`cpu_offloading` enables a Server scheduling option, while exact offload execution depends on the backend (the GPUStack CPU inference tutorial uses a Custom backend). On GPUStack `2.3.1` (bundling `vLLM 0.33.0` and `SGLang 0.5.23`), Server estimation for CPU-offloaded PLE and Engram lookup tables deducts offloaded bytes from GPU memory and reserves host RAM, and `GPUSTACK_MODEL_RAM_CLAIM` / `GPUSTACK_MODEL_VRAM_CLAIM` pass through model `env`. See GPUStack scheduler documentation and `docs/performance-lab/` (summarized in [engines.md](engines.md)).

## Observe network paths: Agent host, Server, and Worker

Check reachability across all three paths before choosing a model source:

| Path | Question | Evidence |
| --- | --- | --- |
| Agent host | Can the Agent read public documentation and model hubs? | Successful fetch of the target page |
| Server | Can Server reach dependencies needed for evaluation and deployment? | CLI observations and Server messages |
| Worker | Can the selected Worker pull weights and runner images? | Worker-scoped file records (`models files`) and instance download or image-pull evidence |

A connected control host proves nothing about Workers. Keep unobserved paths `unknown` and avoid planning weight downloads on unverified Worker links. Failure to reach public docs alone does not block a deployment whose weights and assessment are available internally.

```bash
gpustackctl config get --no-input --output json
gpustackctl config check --no-input --output json
gpustackctl capabilities --cluster-id CLUSTER_ID --no-input --output json
gpustackctl models files --no-input --output json
gpustackctl backends list --no-input --output json
```

`config get` stays offline to identify active configuration sources; `config check` checks local config, TLS/proxy, `/openapi.json`, and `/v2/clusters` auth without sending inference requests. `capabilities` reports Server observations and `path_visibility`. `models files` lists Worker-scoped file inventory (`ModelFilePublic` exposes `worker_id` without `worker_name`), and `backends list` reports configured images; registration does not prove that a Worker can pull or cache an image.

- **Isolated environments**: Prefer a verified `local_path` on the selected Worker, an internal mirror, or an existing entry in `models files` (recording repository or path, revision, byte size, and digest when present). The control host filesystem never proves Worker visibility. Do not claim a source works because the control host can reach it. If required weights or runner images are absent on Workers, stop and name the missing artifacts; never substitute another model. Use saved publisher cards, installed Skills, and local documentation when offline.
- **Connected research**: As read-only preparation (with zero authority for inference, downloads, code execution, or writes), research public sources automatically when connected: record model, accelerator, engine build, and goal from CLI inventory; inspect matching `GPUStack Performance Lab` (`docs/performance-lab/`) studies and version-matched engine docs ([engines.md](engines.md)); read publisher cards, `config.json`, and release notes on `Hugging Face` or `ModelScope`; and note URL, authorship, retrieval date, applicable version, claim, and conditions. A search snippet is a lead; read the original source before repeating it. `models inspect` fetches optional structured metadata (`cardData`, revision-pinned `config.json`) and does not fetch or interpret README prose, execute repository code, or prove runtime fit. Without observation, treat private artifact access as unknown.

## TLS, private CAs, and proxy bypass

Management (`/v2`) and inference (`/v1`) requests verify HTTPS certificates and hostnames via `truststore` using system trust roots by default.

- **Private CAs**: pass `SSL_CERT_FILE=/abs/path/ca-bundle.pem` or `SSL_CERT_DIR=/abs/path/ca-dir` in the CLI process environment only. Unreadable paths fail locally before network I/O (`tls_ca_invalid`, exit `3`), and certificate checks never fall back to insecure TLS or HTTP.
- **Proxy bypass**: `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`, and `NO_PROXY` apply to hostname URLs, while literal IPv4 or IPv6 `GPUSTACK_URL` targets automatically bypass proxy variables (`config check` reports active `tls_and_proxy` state without leaking secrets).

## Invariants across hardware workflows

- Deployment workflow order is `deploy plan -> deploy apply --confirm --wait`, followed by separately authorized `access create` and `models smoke`. Require `data.status == "ready"` and empty `data.blockers` before apply.
- On `write_outcome_unknown` or interrupted writes, keep the original target and receipt and observe within bounds; never replay an uncertain write.
- Configuration match does not prove runtime behavior. Separate persisted fields, readiness, runtime activation, and inference results.
- Never use the management key as the inference key.
- See [deployment.md](deployment.md) for planning and apply rules, [models-and-logs.md](models-and-logs.md) for status and logs, [tuning.md](tuning.md) for parameter changes and measurement, and [../assets/deployment-record.md](../assets/deployment-record.md) when recording a deployment.
