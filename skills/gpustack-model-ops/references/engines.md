# Engine tuning references and version-scoped records

Read only the section matching the observed engine and hardware under [SKILL.md](../SKILL.md). The Agent proposes candidate settings from primary sources; `gpustackctl` passes native options through without a parameter allowlist, and Server plus the engine decide runtime validity.

Version-scoped findings apply only to one build and machine. Confirm the deployment's actual engine version (`models status` and `models logs`) before reusing any option below. GPUStack `2.3.1` bundles newer engine builds including `vLLM 0.33.0` and `SGLang 0.5.23`.

## Source selection hierarchy

| Source | Establishes | Leaves unverified |
| --- | --- | --- |
| GPUStack Performance Lab (`docs/performance-lab/`) | Measured comparisons for one model, accelerator, engine, and workload | Performance on another setup |
| Versioned engine docs and release notes | Mechanism, option syntax, changed defaults | Site throughput or custom-image parity |
| Publisher model card and `config.json` | Capabilities, weight format, tokenizer, usage flags | Engine compatibility or Worker memory fit |
| Project version-scoped records | What was measured once with its exact artifacts | Unmatched versions or hardware |

When connected, read primary pages before repeating snippet claims, recording URL, authorship, retrieval date, applicable version, claim, and conditions. When offline, rely on saved references and local artifacts.

## GPUStack Performance Lab studies (`docs/performance-lab/`)

GPUStack publishes per-model, per-accelerator studies (`overview.md`, `qwen3-8b/910b.md`, `qwen3-8b/h100-latency.md`, `deepseek-v3.2/h200.md`, `glm-5.2/h200.md`, quantization, and LMCache prefill reports):

- **Pruned local optimum**: each study tests a pruned search space, yielding a local optimum for that environment.
- **Engine isolation**: MindIE or custom-image gains do not transfer to stock vLLM or SGLang builds.
- **Check individual trials**: summary tables can hide crashed or mislinked entries (for example, Ascend 910B `Qwen3-8B` MindIE `2.1RC1` vs `Qwen3-30B-A3B` prefix-caching crashes). Read the full trial section before quoting percentages.

## vLLM (`docs.vllm.ai`)

Reference: [optimization guide](https://docs.vllm.ai/en/latest/configuration/optimization/) (`configuration/optimization`) and [conserving memory](https://docs.vllm.ai/en/latest/configuration/conserving_memory/):

- **KV preemption**: preemption warnings indicate memory pressure; test raising `gpu_memory_utilization`, lowering `max_num_seqs` or `max_num_batched_tokens`, or adjusting `tensor_parallel_size` / `pipeline_parallel_size`.
- **`max_num_batched_tokens`**: smaller values (~2048) favor inter-token latency; larger values (`> 8192` on small models with large GPUs) favor TTFT and throughput.
- **Chunked prefill and compile level**: chunked prefill is on by default where supported (disabling it requires `max_num_batched_tokens > max_model_len`); default compile level is `-O2`; `--enforce-eager` speeds startup at the cost of decode speed.
- **Parallelism**: TP shards layers (interconnect-sensitive), PP splits stages, EP targets MoE, DP replicates instances.

Treat these as directions to test, not as values to apply.

### vLLM 0.28.0 hybrid KV cache (version-scoped)

In vLLM `v0.28.0` [Hybrid KV Cache Manager Case 4](https://docs.vllm.ai/en/v0.28.0/design/hybrid_kv_cache_manager/#case-4-different-kv_hidden_size-mainly-hybrid-mamba-models) (`458e74`), physical page alignment across cache groups enlarges attention `block_size` to fit Mamba state pages and pads state pages. Read `GPU KV cache size`, `Maximum concurrency`, and block size from target startup logs via `models logs`.

## SGLang (`docs.sglang.io`)

Reference: [hyperparameter tuning](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning) (`hyperparameter_tuning`) and [server arguments](https://docs.sglang.io/docs/advanced_features/server_arguments):

- **Startup and runtime metrics**: check `#running-req`, `token usage` (`> 0.9` shows high KV pressure), `#queue-req`, and `cuda graph`.
- **Memory and scheduling**: `--mem-fraction-static` sizes weights plus KV pool (leave 5-8 GB headroom for activations and CUDA graphs via `available_gpu_mem`); lower `--schedule-conservativeness` when queues grow at low token usage, or raise it on `"KV cache pool is full"` retractions.
- **OOM and CUDA graphs**: tune `--chunked-prefill-size`, `--mem-fraction-static`, `--max-running-requests`, and `--cuda-graph-max-bs-decode`.

Keep vLLM and SGLang flags separate; matching names have distinct semantics, and SGLang runtime verification is not implemented in `gpustackctl`.

## vLLM-Ascend and graph mode (`docs.vllm.ai/projects/ascend`)

Reference: [Ascend optimization](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/optimization_and_tuning.html) and [graph mode](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/graph_mode.html):

- **Allocator and process env**: single-line `ModelSpec.env` options (TCMalloc `LD_PRELOAD`, `PYTORCH_NPU_ALLOC_CONF`, `TASK_QUEUE_ENABLE=2`, `CPU_AFFINITY_CONF=1`, `HCCL_OP_EXPANSION_MODE=AIV`) pass through to Server and the runner image.
- **`cudagraph_mode`**: `FULL_AND_PIECEWISE` (default), `FULL` / `FULL_DECODE_ONLY`, `PIECEWISE`, or `NONE` (eager).
- **vLLM 0.30.0 Ascend graph verification (`8x 910B3`, `vLLM-Ascend 0.19.1rc2`)**: `platform.py` resets `disable_cascade_attn=True` to `False` (`effect=reset_by_backend`). Graph probes check `cudagraph_mode=NONE` or `FULL_DECODE_ONLY` (up to 32 unique `cudagraph_capture_sizes` in `1..2048`, `enforce_eager=false` for `FULL_DECODE_ONLY`, and runner capture completion).

## MindIE (`ascend_mindie`)

GPUStack's `ascend_mindie` backend maps CLI flags to `mindieservice_daemon` JSON (`ModelDeployConfig`, `ScheduleConfig`) and env defaults:

| GPUStack flag | MindIE field / env | Documented effect |
| --- | --- | --- |
| `--max-seq-len` / `--max-input-token-len` | `maxSeqLen` / `maxInputTokenLen` | Context length and input token cap |
| `--npu-memory-fraction` | `NPU_MEMORY_FRACTION` (default `0.8`) | Executor NPU memory fraction (`0-1`) |
| `--cpu-mem-size` / `--cache-block-size` | `cpuMemSize` / `cacheBlockSize` | CPU swap GiB and KV block size (power of two) |
| `--max-batch-size` / `--max-prefill-batch-size` | `maxBatchSize` / `maxPrefillBatchSize` | Max decode and prefill batch sizes |
| `--max-prefill-tokens` / `--max-iter-times` | `maxPrefillTokens` / `maxIterTimes` | Prefill token budget and decode iteration cap |
| `--max-preempt-count` / `--support-select-batch` | `maxPreemptCount` / `supportSelectBatch` | Allowed decode preemptions and batch selection |
| `--enforce-eager` | env flags (`0`/`1`) | Sets `MINDIE_ASYNC_SCHEDULING_ENABLE=0`, `TASK_QUEUE_ENABLE=0`, `ATB_OPERATION_EXECUTE_ASYNC=0`, `ASCEND_LAUNCH_BLOCKING=1` |

MindIE measurements apply only to MindIE and never transfer to vLLM-Ascend or SGLang.

## Version-scoped Ascend 910B3 findings (`vLLM-Ascend v0.30.0rc1`)

These observations were measured once on one `8x Ascend 910B3 64 GiB` host (`vLLM-Ascend v0.30.0rc1` / `SGLang 0.5.15.post1`). Re-verify on any image, weight, hardware (`A2`/`A3`), or engine change:

- **DeepSeek-V4-Flash W8A8 (`vLLM-Ascend v0.30.0rc1`)**: measured once at `35.6 tok/s` single-request, `62.1 tok/s` aggregate at concurrency 5 (`243,104` KV tokens) with `--gpu-memory-utilization=0.9`, `--tensor-parallel-size=8`, `--enable-expert-parallel`, `--max-model-len=131072`, `--async-scheduling`, `FULL_DECODE_ONLY`, and `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`. `--enforce-eager` ran ~10x slower.
- **Qwen3.8-27B W8A8 (`SGLang 0.5.15.post1`)**: measured once at `34.7 tok/s` single-request (`65.5 tok/s` aggregate at concurrency 5). Prefer smaller replicas (`tensor-parallel-size=1`) over `TP8` when a model fits one card.
- **Operational prerequisites**: `gpu_selector` needs `--cluster-id`; register custom backend rows in the GPUStack Web UI or IaC and leave `built_in` rows unmodified (`backends {list,catalog,get}` in the CLI are read-only); inspect `models logs --id ID --tail 800 --grep 'envs\('` for launch env values.

| Disproved change (910B3 + DeepSeek-V4-Flash) | Observed evidence | Re-check condition |
| --- | --- | --- |
| MTP speculative decoding | `35.6 -> 28.2 tok/s` (`=1`), `27.1 tok/s` (`=3`); KV pool halved; disabled cascade attention | Upstream MTP loader/acceptance fixes |
| MegaMoe (`enable_fused_mc2=2`) | `34.2 tok/s` (-3.9%); `ascend_config.py` resets `enable_fused_mc2 = 1` | Upstream removes rollback branch |
| Disabling `--async-scheduling` or `multistream_overlap_shared_expert` | `35.0` / `34.2 tok/s` vs `35.6 tok/s` baseline | Engine upgrade or model change |
| Explicit `cudagraph_capture_sizes` `[1, 2, 4, 8, 16]` | Matches built-in defaults | Default capture sizes change |
| FP8 weights or `256K`/`512K` context on `910B3` | `customize_dtype` unsupported (`W4A8 MXFP4` worked); KV pool `243K` tokens | Ascend A3 hardware or smaller quantization |
| Hybrid `linear_attention` on `vLLM-Ascend v0.30.0rc1` | Missing `causal_conv1d_update_npu` forced PyTorch fallback (`Qwen3.8-27B` `0.5 tok/s`, `GLM-5.3-Flash` crashed at concurrency 3; pure MLA `DeepSeek-V4` unaffected) | Upstream `causal_conv1d_update_npu` restoration |
