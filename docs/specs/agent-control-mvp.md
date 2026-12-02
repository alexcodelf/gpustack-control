# GPUStack Agent Skills MVP 方案

## 概述

GPUStack 已经提供模型部署、实例管理、Model Route、API Key 和
OpenAI-compatible inference API。这个 MVP 在现有控制面之上增加一个供用户、
agent 和 CI 调用的 CLI，以及一套运行时文档。

```text
GPUStack agent-friendly control CLI + runtime skill docs
```

调用链中的职责如下：

- CLI 负责按明确参数执行 GPUStack 控制面操作。
- runtime skill docs 负责约束 agent 行为，包括执行顺序、确认点、停止条件和错误处理。
- GPUStack 继续负责真实控制面能力，包括 model、instance、route、API key 和调度。

关联依据：

- [gpustack/gpustack#4850](https://github.com/gpustack/gpustack/issues/4850)：面向 AI agents 的 GPUStack model management skills。
- [gpustack/gpustack#5186](https://github.com/gpustack/gpustack/issues/5186)：agent-friendly automation CLI / SDK、official `skill.md` example、structured JSON 和 `--wait` 支持。

日常维护以 `gpustackctl 0.1.0` 为基线。2026-10-03 已暂停整套重构；后续从具体使用问题出发，优先复用已有命令。候选重构及其证据保留在独立 worktree，见筛选记录。

CLI 专项规格见
[`docs/specs/gpustack-cli-mvp-spec.md`](gpustack-cli-mvp-spec.md)。该文档以当前
parser、源码和测试为准，集中整理需求场景、使用方式、命令参数、输入输出、
终端和脚本/CI 交互、已实现能力、支持限制和待验证事项；本文继续作为更宽的 MVP
产品与安全基准。

## 部署 MVP 的交付终点

同一新部署完成 model/route 就绪并通过受限的 `models smoke`，才能说明模型已可用于推理。`access show` 和 `/v1/models` 可见只说明接入信息，不能替代生成。自动验收还需清理本次创建的临时资源；普通用户部署不会因此被自动删除。

成功条件见 [ADR-0011](../adr/0011-same-deployment-acceptance.md)和[部署验收与恢复设计](deployment-acceptance-and-recovery-design.zh-CN.md)。10 月 6 日至 7 日固定 wheel 的 vLLM、SGLang 生成与清理，以及最终修复版的验证边界见本文[测试](#测试)。新产物按[发布清单](../release/mvp-release-checklist.zh-CN.md)分别取得源码、安装包、实机和独立操作者证据；历史通过不授予新产物发布资格。快照、有限调优和自动优化不作为基础部署 MVP 的全部前提。

调优按 [ADR-0013](../adr/0013-agent-led-tuning-and-cli-primitives.md) 交给 Agent/Skills。
未发布的实验编排命令已删除，CLI 保留确定的执行与证据。跨调用硬预算与权限不能由提示词替代，
没有覆盖全部调用的执行约束时，只进行明确授权、有单次上限的受监督操作。

首个调优工作流采用固定文本负载。共享生产模型的操作范围与构建未知时的候选准入见
[ADR-0015](../adr/0015-supervised-tuning-scope.md)，Agent 按
[tuning.md](../../skills/gpustack-model-ops/references/tuning.md)执行。CLI 继续提供通用操作；该决策不把
完整影响检查、调优收益或 Agent 接手能力写成已实现、已验收。

## 需求

1. 明确的模型来源和模型 id 可以直接生成部署计划。
2. 模糊模型名先解析为候选项。用户确认后，CLI 必须能把返回的
   `candidate_id` 原样交给 `deploy plan --candidate-id`。
3. 新部署写入遵循 `plan -> confirm -> apply`。确认前不创建 GPUStack 资源。
4. Apply 创建 model 和 route，并可在限定时间内等待 readiness。模型下载慢、
   网络中断或 runtime 状态未回写时，CLI 返回可继续排查的状态和日志命令。
5. 推理接入以 Model Route 为中心，并使用新建且验证过权限范围的 inference
   key，不复用管理 key。
6. CLI 的 stdout 连接 TTY 时默认 pretty，重定向时默认输出 JSON；Agent 和 CI 显式使用 `--no-input --output json`。单元测试和 live smoke 必须覆盖 resolve、plan、apply、
   route、状态、日志、access 和 cleanup 的交接边界。

不作为当前 MVP 成功标准：

- 自动选择并直接部署未确认的模型来源。
- 完整 GPUStack 控制面覆盖和基础设施生命周期管理。已有模型运维命令按各自支持范围维护。
- MCP server。
- runtime-specific installer。
- Worker 安装、cluster registration、Kubernetes manifests，以及尚未列入 CRUD 专项的控制面资源。
- 自动性能调参。
- 无限等待、自动重复创建资源、自动换模型或自动换 backend。

## 解决方案

提供一个独立的 agent-friendly control CLI 和一套 runtime skill docs。

```text
agent -> /gpustack-model-ops -> gpustackctl -> GPUStack management API -> GPUStack
```

CLI 不占用 GPUStack 主项目已有命令名，避免在同一控制机或同一 Python 环境中与 GPUStack 主项目 CLI 冲突。

命名设计：

- 产品名：GPUStack CLI
- 正式命令名：`gpustackctl`
- Python 包名：`gpustack_ctl`

命名考虑：

- `gpustackctl` 表达这是 GPUStack 控制面自动化工具。
- 不安装 `gsctl`；该命令已由 GraphScope 使用，避免同一控制机上的命令冲突。
- 不使用 `gpustack`，避免和 GPUStack 主项目 CLI 产生安装、升级和使用冲突。

MVP 主流程：

```text
Agent interprets a natural-language request or user supplies CLI arguments
  -> models resolve when source/model is not explicit
  -> user confirms one returned candidate_id
  -> models inspect when exact source evidence should be shown separately
  -> deploy plan --candidate-id <confirmed-candidate-id> --cluster-id <approved-cluster-id>
  -> user confirms the generated plan
  -> deploy apply --plan-file <confirmed-plan> --confirm --wait
  -> periodic status/log diagnostics
  -> access create/show
  -> OpenAI/OpenClaw config + scoped inference key
  -> separately authorized models smoke on the same new route
  -> cleanup test-owned resources during acceptance
```

自然语言由 Agent 解析为 CLI 参数；纯 CLI 不调用 LLM。

如果用户已经给出明确的 `source + model`，可以跳过 `models resolve`，直接进入 `deploy plan`。
后续 agent 会话如果不知道已有 deployment selector，先用 `models list`；若只需继续等待已有 deployment，使用 `models wait`，不重复 apply。

Resolve 与部署之间只有一个交接字段：`candidate_id`。CLI 不要求调用方重新拆解
candidate，也不允许 agent 根据展示名重建 source/model。调用示例：

```bash
gpustackctl models resolve Qwen/Qwen2.5-0.5B-Instruct --sources modelscope
gpustackctl clusters list
gpustackctl deploy plan \
  --candidate-id modelscope:Qwen/Qwen2.5-0.5B-Instruct \
  --cluster-id 1 --backend vllm --save-to plan.json
# 审阅 plan.json 中的规格、服务端评估与阻断原因后再执行。
gpustackctl deploy apply --plan-file plan.json --confirm --wait \
  --result-file receipt.json --no-input
```

集群 `1`、模型和后端都是示例，需要替换成获准的目标。用户在 resolve 后确认 candidate，在 apply 前审阅 plan；有 blockers 时停止，不自动换模型或集群。创建回查、就绪和真实生成分别判断；只有同一新目标上的受限 `models smoke` 通过，才说明已验证推理生成。

人工终端也可以使用 `deploy --model <query>`。它复用同一套 resolve、plan 和
apply 流程，确认后等待 route ready，然后只打印独立的 `access create`
后续命令；不会在 launch 内创建 API key。agent/CI 仍以 primitive workflow
作为权威接口。

自动部署从用户确认 plan 后开始，包括 apply、状态检查、日志诊断和接入配置。
自然语言请求本身不能作为写入 GPUStack 的授权。

## 实现细节

### 架构

```mermaid
flowchart LR
  Agent["AI Agent / User"] --> Skill["/gpustack-model-ops"]
  Skill --> CLI["gpustackctl"]
  CLI --> Adapter["Native HTTPX Client / Adapter"]
  Adapter --> API["GPUStack /v2 Management API"]
  API --> Model["Models / Instances"]
  API --> Route["Model Routes"]
  API --> Key["API Keys"]
  Route --> Inference["OpenAI-compatible /v1 Inference"]
  Key --> Inference
```

图中的 `/gpustack-model-ops` 是 agent runtime 里显式调用的 skill 入口。它背后由 `SKILL.md`、`deployment.md`、`access.md` 和 `models-and-logs.md` 承载具体执行规则。

`access create/show` 返回的 `/v1` base URL、route-visible model id 和 scoped inference key 交给最终用户或下游客户端使用。

### CLI 命令设计

配置：

```bash
gpustackctl configure
gpustackctl configure --profile dev
gpustackctl config get
gpustackctl config list
gpustackctl config delete dev --yes
```

模型解析：

```bash
gpustackctl models resolve Qwen3-8B --sources catalog
gpustackctl models resolve "qwen3 8b" --sources catalog,huggingface,modelscope
gpustackctl models inspect --candidate-id huggingface:Qwen/Qwen3-8B
gpustackctl models inspect --local-path /models/Qwen3-8B
```

部署：

```bash
gpustackctl deploy plan --source catalog --model-set-id 2 --model-set-name Qwen3-8B --cluster-id 1 --backend vllm
gpustackctl deploy plan --source huggingface --model Qwen/Qwen3-8B --cluster-id 1 --backend vllm
gpustackctl deploy plan --candidate-id huggingface:Qwen/Qwen3-8B --cluster-id 1 --backend vllm
gpustackctl deploy --model "qwen3 8b" --sources huggingface --cluster-id 1 --backend vllm
gpustackctl deploy apply \
  --plan-file /tmp/plan.json \
  --confirm \
  --wait \
  --wait-interval 30 \
  --wait-timeout 3600
```

接入：

```bash
gpustackctl access create --yes --route qwen-qwen3-8b --key-name agent-qwen3
gpustackctl access show --route qwen-qwen3-8b
gpustackctl api-keys delete --id 701 --yes
```

运维扩展：

```bash
gpustackctl models list --state ready
gpustackctl models wait --route qwen-qwen3-8b --wait-timeout 300
gpustackctl models status --route qwen-qwen3-8b
gpustackctl models logs --route qwen-qwen3-8b --tail 200
gpustackctl models update --yes --id 26 --backend-parameters-json '["--reasoning-parser=qwen3","--enable-auto-tool-choice","--tool-call-parser=qwen3_coder"]'
gpustackctl models scale --yes --route qwen-qwen3-8b --replicas 2
gpustackctl models stop --yes --route qwen-qwen3-8b
gpustackctl models delete --yes --name qwen-qwen3-8b
```

`models list / wait / status / logs / scale / update / stop / delete` 可以用于 discovery、readiness、smoke、排障和清理，但不改变 plan/apply 主链路。`models update` 修改 runtime 字段后不会自动重启已有 instance；需要显式 stop，再 scale 回原副本数。

### 运行时配置

CLI 需要让用户方便地保存 GPUStack 管理面连接信息，不应该要求每次都手动 export 环境变量。

MVP 提供配置命令：

```bash
gpustackctl configure
```

交互内容：

```text
GPUStack URL: https://gpustack.example.com
API Key: ********
Organization ID (optional): 42
Save as profile [default]: dev
```

配置文件：

```text
~/.config/gpustackctl/config.toml
```

示例：

```toml
default_profile = "dev"

[profiles.dev]
url = "https://gpustack.example.com"
organization_id = 42
api_key = "gpustack-..."
```

profile 配置文件使用 `0600` 权限，只允许当前用户读写。管理 API key 仍以明文保存；不希望落盘的用户可以使用环境变量覆盖。Keyring 尚未实现，不属于 MVP 交付范围。

读取优先级：

1. 命令行参数，例如 `--profile`、`--organization-id`。
2. 环境变量。
3. 配置文件中的 profile。

环境变量保留给 CI、容器和一次性调试使用：

- `GPUSTACK_URL`
- `GPUSTACK_API_KEY`
- `GPUSTACK_ORGANIZATION_ID`
- `GPUSTACK_PROFILE`（选择默认 profile，优先级低于 `--profile`，高于配置文件中的 `default_profile`）
- `--organization-id <id>`

`GPUSTACK_URL` 是 GPUStack 服务根地址。CLI 派生管理请求到 `/v2`；推理客户端使用的 `/v1` 地址由 `access create/show` 返回，不要求 agent 自己拼接。

只读的 Hugging Face / ModelScope-only `models resolve`、exact
`models inspect` 和显式 `models inspect --local-path` 不访问 GPUStack，因而
不要求上述 URL/API key。Catalog discovery/inspection、`deploy plan`、
`deploy apply`、readiness、access 和 lifecycle commands 仍需要完整配置。

### 模型解析和模型引用

终端用户通常不会直接提供完整的 Hugging Face 或 ModelScope id，而是说：

```text
我要部署 qwen3 模型
```

对 agent 来说，流程应该分两步：

1. 先把自然语言里的模型名解析成候选 model reference。
2. 再让用户确认具体选择，进入 `deploy plan -> apply`。

model reference 指：

- `source=catalog` + GPUStack server 返回的 model set。Catalog model set 不是最终模型来源，里面可能包含多个 spec。
- `source=huggingface` + Hugging Face model id
- `source=modelscope` + ModelScope model id
- `source=local_path` + absolute worker-visible path

MVP 提供模型解析命令：

```bash
gpustackctl models resolve qwen3
```

返回候选结果：

```json
{
  "ok": true,
  "data": {
    "query": "Qwen3-8B",
    "sources": ["catalog"],
    "recommended_candidate_id": "catalog:2",
    "candidates": [
      {
        "candidate_id": "catalog:2",
        "source": "catalog",
        "model_set_id": 2,
        "model_set_name": "Qwen3-8B",
        "display_name": "Qwen3-8B",
        "reason": "catalog_name_exact_match",
        "confidence": "high",
        "metadata": {
          "match": {
            "query": "Qwen3-8B",
            "search_term": "Qwen3-8B",
            "model_set_id": 2,
            "model_set_name": "Qwen3-8B"
          }
        }
      }
    ]
  },
  "warnings": [],
  "errors": []
}
```

agent 展示候选项：

```text
我找到一个高置信度候选：GPUStack Catalog model set Qwen3-8B
（candidate_id=catalog:2）。确认后我会检查该 model set 的 specs，并根据
当前 GPUStack 资源生成部署计划。
```

用户确认后，agent 再调用：

```bash
gpustackctl models inspect --candidate-id catalog:2
gpustackctl deploy plan --candidate-id catalog:2 --cluster-id 1 --backend vllm
```

`models inspect` 只 hydrate 一个精确 reference。Hugging Face / ModelScope
profile 会返回 source URL、revision、architecture/tasks、license、
gated/private、parameter count、weight bytes、dtype 和 context window 等
有证据字段。未知标量使用 `null`，未知列表使用空数组，并通过
`missing_evidence` 与结构化 `warnings` 说明；不做静默估算，也不能把
`parameter_count` 等同于运行时 GPU memory。公开 profile 和 plan 的
`model_metadata` 都不包含上游 `raw` payload。

Hugging Face exact inspection 使用 `blobs=true` 获取完整文件大小证据；如果
model-info 中缺少 architecture、model type 或 context window，则只读取响应
SHA 对应的 `config.json`。该补充请求失败时保留已有 profile，并返回
`huggingface_config_unavailable` warning，不把部分取证失败伪装成完整证据。
ModelScope 只使用 exact metadata 中的结构化字段：safetensor `model_size`
作为参数量，完整权重文件 manifest 用于 `weight_bytes`，`Revision`、`Stars`
和 `Tasks` 分别用于 revision、like count 和任务。`StorageSize` 不是
`weight_bytes`，README 文本也不用于推断参数量或 context window。

Catalog inspection 返回 `reference_kind=catalog_model_set`、
`catalog_model_set` 和 `available_specs`，不会声称 model set 自身就是
executable source。显式 local path 使用 `models inspect --local-path
/absolute/worker/path`，不参与候选搜索。

`models resolve` 只解决模型引用。Catalog 的 `deploy plan` 读取明确 cluster 的 specs，多项时要求 `--catalog-spec-index`，不按本地资源或偏好选择。选定规格和 Server 评估进入计划；`DeploymentPlan.model_metadata` 只保留来源身份，不再 hydrate profile 来判断兼容性。

`selected_catalog_spec`、`resolved_model_reference`、准确请求、`default_changes`、`reviewed_spec` 和 Server 上下文参与 plan hash。`backend_parameters`、`backend_version`、`speculative_config` 保留原生含义；未知 raw spec 字段不会透传。非空 `env/run_command` 和敏感配置受评估输入范围限制。`gpu_filters` 无法作为 ModelCreate 放置条件时明确阻塞，不静默删除或改写。

解析策略：

- 优先使用 team policy 中配置的默认来源。
- 如果没有默认来源，优先查询 GPUStack Catalog，再查询 Hugging Face 和 ModelScope。
- 返回多个候选时必须让用户确认。
- 低置信度候选只能作为候选返回，不进入 `recommended_candidate_id`，也不能直接进入
  `deploy apply`。
- `local_path` 不做自动猜测，必须由用户提供绝对路径或由 GPUStack 可观测缓存返回。

这里的置信度只表示 query 与候选引用的匹配程度，不表示模型质量或部署成功率。完全匹配时
为 `high`；Catalog 的非完全搜索命中或远程结果包含全部关键词时为 `medium`；直接查询完整
模型 id 但没有搜索匹配证据，或只匹配部分关键词时为 `low`。只有唯一的 `high` 候选会放入
`recommended_candidate_id`，`medium` 和 `low` 必须由用户明确选择。`reason` 记录具体规则。

当前实现中的远程关键词搜索需要限制返回数量，并且结果要能解释：Hugging Face
使用公开 model search API；ModelScope 使用其 SDK 同源的 owner-scoped
`PUT /api/v1/models` 列表接口，只在 query 包含 owner/group 上下文时搜索
（例如 `Qwen/qwen3`），不从裸 `qwen3` 静默猜测 ModelScope organization。
如果远端搜索不可用，默认 mixed-source resolve 返回 warning 或空远端候选，
不能把远端失败转成 `local_path` fallback。
如果完整模型 id 查询已经为某个 source 得到候选，不再要求该 source 的
关键词搜索成功。远程搜索只匹配模型名称最后一段的结果不能升级成 `high`，也不能自动进入
`recommended_candidate_id`；用户仍需确认
具体 candidate 后才能进入 `deploy plan`。

模型解析由 `/gpustack-model-ops` skill 触发，并通过 `gpustackctl models
resolve` 返回候选项。`candidate_id` 是 source-qualified 的明确 model
reference，可直接传给 `models inspect` 和 `deploy plan --candidate-id`。
对 catalog 来说，它绑定 GPUStack server 当前返回的 model set id，并在规划时
重新校验 model set name。原有结构化 source-specific 参数继续兼容。

候选项不是最终部署计划，也不是最终 spec。它只解决“用户说的 qwen3 到底指哪个模型集合”。

这里要区分两种入口。纯 CLI 场景由用户直接运行 `models resolve qwen3` 或
`deploy --model qwen3`，CLI 查询候选并通过 TTY 让用户选择，不需要 LLM。LLM
集成场景由 LLM Agent 理解“部署 qwen3”，再调用 `models resolve qwen3`；CLI
只按明确参数查询和部署，不理解自然语言，也不调用 LLM。

用户可先运行 `models inspect` 查看 source evidence。新部署本身不抓取模型大小或用控制机文件推断可行性，兼容性与资源估算来自 Server。

### 部署规划

```bash
gpustackctl deploy plan --candidate-id modelscope:Qwen/Qwen3-8B \
  --cluster-id 1 --backend vllm --save-to plan.json
gpustackctl deploy apply --plan-file plan.json --confirm --wait --result-file apply.json
```

首版新部署计划为 `plan_version: 1`。用户明确 cluster、model 和已知配置，Server 返回 assessment 和默认建议。CLI 保存一份 `reviewed_spec`，展示缺省项新增与冲突；`status=ready` 表示待确认，`blockers` 解释执行阻塞，不产生风险评分或方案排名。

`--spec-file` 接受私有原生 ModelSpec；不与模型或配置覆盖参数混用。`--name` 固定目标名称；`--replicas` 正整数；auto placement/distribution 保持未指定。Server 缺少 backend 建议时阻塞，不回到品牌默认。评估 POST 有成本、会缓存，不代表资源已预留。

`deploy` 复用相同逻辑。TTY 用户选择 candidate，审阅 Server 结果与准确配置，选择 apply、一次新评估或 cancel。脚本或 CI 调用返回 `user_action_required`，不发评估或写入；launch 不创建 key。

`--save-to` 在主动请求前预留私有、不可覆盖文件。成功和失败均可交接；失败 envelope 不构成计划。旧内部计划必须重新生成，历史未知回执和 rollout journal 不改写。详细参数及限制统一见 [部署契约](../../skills/gpustack-model-ops/references/deployment.md) 与 [双语规格](gpustack-cli-mvp-spec.zh-CN.md#spec-deploy)。

### 部署执行

`deploy apply` 只消费已确认 plan，不重新规划。

实现流程：

```text
load plan
  -> validate plan_version / plan_id / plan_hash / expiry
  -> validate one reviewed_spec and its original Server assessment
  -> recheck the exact reviewed specification through Server
  -> create GPUStack model
  -> Server creates same-name route from the create flag
  -> read back explicit persisted configuration; retain model on failure
  -> wait model readiness
  -> verify route readiness when observable
  -> return success or structured diagnostics
```

约束：

- 不静默修改用户已确认的 backend、replicas、cluster、调度偏好等字段。
- Catalog apply 不重新查 catalog，不重新选择 spec；计划内的 `selected_catalog_spec` 和 `resolved_model_reference` 会随确认后的 plan 一起保存，apply 直接使用这些值。
- Catalog apply 在读取当前资源或写入前校验 `backend_parameters`、可选
  `backend_version`、`env` 和 `speculative_config`，再把 hash 覆盖的值写入
  model-create payload；未知 raw spec 字段不会透传。
- 写操作不做 blind retry。
- 网络错误或 timeout 后先观察远端状态。结果未知时保留 unknown，不把超时当作未写入，也不自动补偿删除。
- `--wait` 同时关注 model readiness 和可观测的 route readiness。
- readiness 不收敛时返回 `wait_timeout`，诊断信息放在 `errors[0].details.diagnostics`。
- 超时诊断保留结构化 evidence、下一步动作和受限日志尾部；日志最多 200 行、64 KiB，pretty 最多展示 50 行、16 KiB。更多日志通过 `models logs` 获取。

### 自动部署和诊断循环

用户确认 plan 后，CLI 在单次等待上限内观察部署。Agent 读取结果，按授权范围决定继续等待、查看日志或停止。CLI 不内置多轮修复和调优策略。

自动部署循环：

```text
apply confirmed plan
  -> check model status every positive wait interval
  -> check route readiness when route is observable
  -> collect logs for failed or abnormal instances
  -> classify current state
  -> report progress to user
  -> continue until ready, timeout, blocker, or user cancellation
```

常见阶段与诊断原因：

- `creating`：GPUStack model / route 正在创建。
- `downloading`：模型文件正在下载，常见于 Hugging Face / ModelScope 网络较慢。
- `starting`：runtime 已开始启动，但模型实例还未 ready。
- `runner_image_pull_failed`：worker 无法取得 Runner 镜像；检查 registry、代理、
  DNS、认证、磁盘和预拉取能力。
- `runtime_bind_address_unavailable`：runtime 绑定了 Runner network namespace
  中不存在的地址；检查 worker advertised address 和容器网络。
- `distributed_store_unreachable`：分布式 runtime 无法连接 TCPStore /
  rendezvous；检查 worker-to-worker 网络和对应端口。
- `runtime_readiness_not_reported`：日志或状态显示 runtime 有进展，但 GPUStack 未回写 ready。
- `ready`：model instance 和 route target 都有明确 ready evidence。
- `blocked`：资源不足、plan 过期、schema 不兼容、scope 无法确认等用户或环境需要处理的问题。
- `timeout`：等待窗口结束，但未达到 ready。

用户反馈示例：

```text
模型已经创建，当前处于 downloading。GPUStack 显示模型文件仍在下载，可能是网络较慢导致。下一次将在 30 秒后检查模型状态和实例日志。
```

约束：用户确认、等待上限和停止条件始终有效。失败后先观察已有资源，不自动
重复创建 deployment、route 或 API key。下载仍在推进时报告当前阶段；状态长期
不变时返回结构化诊断和建议动作。Runner/runtime 内部网络错误不等于 CLI
management host 配错；应先运行 `models status` 和 `models logs`，再由用户决定
是否执行新的写操作。

### 接入信息

接入信息以 Model Route 为中心生成，而不是直接绑定 deployment name。

实现流程：

```text
resolve route
  -> derive /v1 inference base URL from GPUSTACK_URL
  -> determine the model name clients should use
  -> create a new inference API key limited to route-visible model names
  -> verify the key permission range
  -> return OpenAI / OpenClaw snippets
```

接入信息包括：

- 推理地址。
- 客户端请求时使用的模型名。
- 新创建的推理 API key。
- OpenAI / OpenClaw 配置片段。

实现规则：

- `deploy apply` 默认创建或启用 Model Route。
- `access create/show` 返回 route 对应的模型名，不直接返回内部 deployment 名称给客户端使用。
- 后续模型升级、切流或回滚时，只需要调整 route 后面的目标，客户端仍然使用同一个模型名。

API key 的权限需要限制在这次 route 对应的模型名范围内，避免把管理用 key 或可访问所有模型的 key 交给用户。

多组织场景下，GPUStack 可能同时使用 raw route name 和 effective route name，例如 `route` 与 `org/route`。`access create` 只把已验证的 effective name 写入 `allowed_model_names`，客户端配置使用同一个名称。平台默认 owner 的 effective name 可以是 raw name，不额外授权其他别名。

CLI 优先使用管理视图的 `effective_name`。缺少该字段时，先读取同一 route 的 `/v2/my-models/{id}` 消费视图，即推理用户可见的模型记录，并核对 route ID、owner 和名称。消费视图不可用时，再按组织归属推导：先查 `/v2/users/me/organizations`，不可用或未命中时回退 `/v2/organizations/{id}`；个人与平台默认路由保持无前缀（raw route name），非平台 organization 使用 `organization_name/route`。

消费视图与管理视图矛盾时，返回 `consumption_identity_mismatch`，停止名称回退、创建 key 和推理。owner 响应的 ID 必须是与请求相同的整数；矛盾时返回 `owner_principal_identity_mismatch`，不再尝试另一组织来源。`access create`、`models smoke` 和 `models benchmark` 共用这套校验。名称证据不可用时，`access show` 可带警告展示 raw name；矛盾响应仍失败。route targets 直接通过原生 JSON 查询接口读取，不因外部 schema 对 provider target 的额外字段要求阻断接入观察。

如果 GPUStack 没有明确返回这个 key 的权限范围，CLI 不应把它交给用户，而是返回明确的依赖能力错误。

如果只是查看已有 route 的接入方式，`access show` 只能展示推理地址和模型名。已有 API key 的明文通常只能在创建时看到，之后不能再从服务端查询回来。

### JSON 输出

CLI 的 stdout 连接 TTY 时默认 pretty，重定向时默认输出 JSON；显式 `--output` 覆盖该选择。

顶层结构：

```json
{
  "ok": true,
  "summary": "...",
  "data": {},
  "warnings": [],
  "errors": [],
  "meta": {}
}
```

约束：

- Human-readable 输出只用于终端交互，不作为 agent 接口。
- 不新增第二套顶层 `status` 字段。
- 成功路径中的命令结果放在 `data`，例如计划的 `data.status` 和部署的 `data.wait`。新部署计划不产生风险评分。
- 失败路径中的诊断信息放在 `errors[0].details`。
- `dependency_error`、`wait_timeout` 等错误码需要能支持 agent 做下一步判断。

需要向用户反馈等待过程时，JSON 模式仍返回一个完整结果，过程事件单独写入 stderr。成功路径的进度记录放在 `data.progress` 中；`wait_timeout` 的进度记录放在 `errors[0].details.progress` 中。

等待成功由 `data.wait.completed`、`data.wait.model_ready` 和 `data.wait.route_ready` 共同说明。创建回查、就绪、生成分别记录；字段与错误详情见[命令契约](../contracts/cli-command-contract.zh-CN.md)。

TTY 在 apply 前显示候选、plan 和确认提示；apply 开始后会在 stderr 显示模型下载、
实例启动和 route readiness 的阶段进度。结构化状态来自 model instance 和 route
target API。下载百分比可用时直接显示；Runner 镜像拉取进度如果只能从 worker 日志
获得，只展示脱敏摘要。完整日志仍通过 `models logs` 获取。

显式 `--output json`、脚本和 CI 场景不输出增量文本，最终结果仍保持一个完整
JSON，等待历史放在 `data.progress` 或超时错误的 `details.progress`。

需要机器可读进度时，使用已有的 `--progress jsonl`。进度以独立 JSON event 写到
stderr，stdout 保留最终 JSON 文档，供 Agent 和 CI 解析。

### 代码模块设计

相关 Python 模块：

```text
gpustack_ctl/
  cli.py                    # 命令入口、运行上下文、统一输出、退出码
  commands/                 # 子命令参数和 handler
    deploy.py               # deploy / deploy plan / deploy apply / deploy evaluate argparse adapter
    access.py               # access create / show / revoke
    models.py               # models resolve / inspect / list / wait / status / logs / scale / stop / delete
  core/                     # config、context、errors、issues、输入校验与通用工具
  clients/
    gpustack_client.py      # 原生 HTTPX 客户端
    gpustack_adapter.py     # GPUStack client / HTTP API 兼容适配
  resources/                # clusters、workers、backends、routes、catalog_reference、access_management
  models/                   # 模型解析、检查、评估、观察、更新、删除与源码来源
    model_inspection.py     # exact reference -> normalized public profile
    model_resolution.py     # 模糊模型名到候选模型引用
    model_evaluation.py     # 单次 Server 评估、限额和事实
    model_observation.py    # 只读 model/instance/route/log observation
    model_management.py     # scale / update / stop / delete 写操作
    sources/                # 外部或本地模型元数据解析 (huggingface, modelscope, local_path)
  deploy/                   # 规划、执行、回查、就绪观察与资源补救
    deployment_preparation.py # 明确来源与配置 -> 可审阅 DeploymentPlan
    launch_deployment.py    # TTY prompts over resolve / prepare / apply
    launch_output.py        # TTY launch review、菜单和进度输出
    planner/                # deploy plan 生成逻辑 (deploy.py, contracts.py)
    deploy_executor.py      # confirmed plan 校验和 deploy apply 编排
    creation_verification.py  # 创建请求到持久化字段的投影及配置回查
    deployment_readiness.py # model/route readiness、进度和 timeout diagnostics
  runtime/                  # rollout、runtime_evidence.py、vllm_runtime.py
  inference/                # inference_protocol.py、inference_smoke.py、benchmark.py
  output/                   # JSON envelope、分域 pretty 渲染与共享渲染原语
```

`deploy/deploy_executor.py` 消费已确认的 plan，通过共享创建投影提交一次模型请求，
由 Server 同时建立同名 route，不执行隐藏改名或补偿删除。
`src/gpustack_ctl/deploy/creation_verification.py` 回查实际持久化字段；验收复用相同投影，评估专用描述不作为持久化要求。

`models/model_observation.py` 负责读取并归一化 model、instance、route 和日志证据；
`deploy/deployment_readiness.py` 负责轮询和进度；`runtime/runtime_evidence.py` 负责按固定规则分类已收集的状态和日志，
不执行修复、重试或重新部署。`models status`、`models logs`、`models wait` 和
apply timeout diagnostics 使用同一个 observation seam 和 cause code，避免同一条
runtime 错误在不同命令中得到不同解释。`models/model_management.py` 只负责 scale、update、
stop、delete 等写操作。

### Runtime Skill Docs 设计

对外 skill 入口命名为 `/gpustack-model-ops`。

现有运行时文档：

```text
skills/gpustack-model-ops/
  SKILL.md                          # 任务选择、执行边界和停止条件
  references/
    installation.md                 # CLI 与 Skill 安装、config check
    cli-commands.md                 # CLI 命令与资源映射
    api-boundary.md                 # /v2 管理与 /v1 推理边界
    execution.md                    # JSON envelope、follow_up 与错误码
    hardware-and-network.md         # 硬件约束、网络拓扑与 TLS
    deployment.md                   # 规划、部署与常见部署排障经验
    models-and-logs.md              # 模型生命周期、日志观察与运维经验
    access.md                       # 推理接入信息与 scoped API key
    maintenance.md                  # 集群/节点/路由/后端维护
    tuning.md                       # 调优预检、执行、测量、恢复与记录规范
    engines.md                      # 按实际引擎和版本选择的资料与已证伪路径
    live-validation.md              # 实机冒烟与验收边界
  assets/                           # 私有部署、候选和交接记录模板
```

RFC / design doc 记录设计理由和风险；runtime skill docs 记录 agent 的执行规则，二者不要混用。
只安装 `gpustack-model-ops`。硬件部署和命令映射在同一目录按需读取，不再依赖其他 Skill。确定性操作继续由 `gpustackctl` 执行，不新增执行脚本。

### GPUStack 依赖边界

CLI 运行时通过原生 HTTPX 客户端直接调用 GPUStack HTTP API，不导入上游 `gpustack` 包或 `gpustack` CLI。

上游兼容基线：

- 核对日期：2026-08-05。
- 历史源码核对基线：[`gpustack/gpustack@05e5d6886fa467c7ec8e00549e45307b585be87a`](https://github.com/gpustack/gpustack/commit/05e5d6886fa467c7ec8e00549e45307b585be87a)。
- 当时最新稳定版：[`v2.2.3`](https://github.com/gpustack/gpustack/releases/tag/v2.2.3)，发布于 2026-07-31。
- 2026-10-25 将上游对照基线升级为 `gpustack==2.3.0`，随后移入可选 `[dependency-groups].upstream` 测试组；该组现固定 `gpustack==2.3.1`，仅供离线 schema 与契约对照测试使用，不再作为 CLI 运行时依赖；CLI 运行时只声明 `httpx>=0.28.1,<0.29`、`jsonschema>=4.23,<5` 和 `truststore>=0.10.4,<1`（见 [ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md)）。已审查的运行时集成依赖版本见 `constraints/mvp.txt`，开发锁定见 `uv.lock`；完整安装组合以实际解析记录为准。Python package 版本不证明 Server 版本，也不能替代接口与字段检查。

CLI 已提供有界 `models benchmark`、`deploy evaluate`、Worker／Cluster／GPU Device 查询和部分维护操作。实现范围比首版部署承诺更广，仍不承诺 full GPUStack API parity。新增接口先核实上游现有行为；Server、Worker 和 backend 的修改不属于本项目，见 [ADR-0020](../adr/0020-cli-only-project-boundary.md)。

已核对的上游能力：

- GPUStack model source schema 使用 `huggingface`、`model_scope`、`local_path`；CLI 对外使用 `modelscope`，执行前映射为上游的 `model_scope`。
- GPUStack server 内置 catalog 可作为模型解析的优先来源；catalog model set 必须在 plan 阶段选择具体 spec，并展开为 `huggingface`、`modelscope` 或 `local_path` 后才能进入 apply。
- GPUStack API key schema 支持 `scope`、`allowed_model_names`、`expires_in`。
- 多组织场景下可以传递 `X-Organization-Id` / `--organization-id` 请求 organization context，但上游 API-key auth 会先使用 API key 的 owner principal；因此 header 是能力输入，不是对所有 API-key 请求都生效的强制切换。

MVP capability matrix：前五行保留 2026-08-17 历史证据，后续结果按固定 wheel 记录。字段声明不证明写权限、参数生效或完整恢复。

| Capability | Upstream baseline | Local command | Safety fallback | Test evidence | Live evidence | MVP status |
| --- | --- | --- | --- | --- | --- | --- |
| Model reference resolution and inspection | `/model-sets` 和 `/model-sets/{id}/specs`；Hugging Face / ModelScope exact metadata；model create sources 为 `huggingface`、`model_scope`、`local_path` | `models resolve`、`models inspect`；`local_path` 只接受显式绝对路径 | 不暴露 raw payload；未知 evidence 保持 null/empty，不把远端失败转成 `local_path` | `test_model_resolution.py`、`test_model_inspection.py`、`test_model_sources.py`、resolve-to-apply CLI behavior | 2026-08-17 已验证 Hugging Face、ModelScope、Catalog 和 `local_path`；ModelScope candidate 已进入真实 plan/apply | Core |
| Explainable deploy and readiness | models、instances、routes、route targets、inference backends | `deploy plan`（支持 `--candidate-id`）；`deploy apply --confirm --wait`；交互式终端 `deploy` | blocked、脚本/CI、未确认、expired、hash mismatch、resource drift 或无 route-ready evidence 时停止；launch 不创建 key | `test_cli_contracts.py`、`test_deploy_planner.py`、`test_deploy_apply.py` | 2026-08-17 ModelScope candidate 创建 model、instance 和 route；下载达到 100%，但 vLLM instance 保持 `starting`，route 未 ready，600 秒后返回 `wait_timeout` | Core |
| Cluster-scoped Catalog filtering | `/model-sets/{id}/specs?cluster_id=<id>`（如服务支持）及 spec `gpu_filters` | `sh scripts/run_live_smoke.sh --catalog-capability`（只读） | 无 active `gpu_filters`、过滤器未因 impossible `cluster_id` 消失或接口不可用时 strict 失败/diagnostic skip；不生成 `gpu_selector` | `test_deploy_planner.py`、`test_live_smoke_helpers.py`、`test_live_smoke_script.py` | 未针对 `main@05e5d688` 或 `v2.2.3` 重新运行；gate 仅在配置服务时执行 | Supporting evidence |
| Route access and scoped inference key | model routes；API key `scope`、`allowed_model_names`、`expires_in` | `access create/show`；撤销使用 `api-keys delete` | 未确认 scope 时删除临时 key；不返回 management key；`api-keys delete` 只接受显式 key 选择 | `test_access_management.py` | 2026-08-17 历史记录：当时的 `access` show/create/stdin show/revoke 已 live 验证；scoped key 请求 `/v1/models` 返回 HTTP 200，随后撤销。`access revoke` 现已并入 `api-keys delete` | Core |
| Model lifecycle operations | models、instances、route targets、logs | `models list/wait/status/logs/scale/stop/delete` | list/wait 只读；保留结构化错误和 cleanup evidence，不盲重试 | `test_model_management.py`、`test_model_wait.py` | 2026-08-17 已 live 验证 list/wait/status/logs/scale/stop/delete，包括双副本和最终 cleanup | Operational extension |
| Bounded generation and measurement | `/v1/chat/completions` 与已核验 route | `models smoke`、`models benchmark` | 受限 key、请求数、响应体和时间限制；未知远端消耗保持 unknown | 协议、样本统计、期限及身份反例测试 | 10 月 6 日至 7 日固定 wheel 的 vLLM／SGLang 生成和单样本 benchmark；不构成性能比较 | Smoke 为部署验收；benchmark 为扩展 |
| Inventory and maintenance | Worker、Cluster、GPU Device 的已核实接口 | 查询；`workers update` 仅切换 `--maintenance {enabled,disabled}` 与 `--maintenance-message` | Worker 删除、Worker 名称与标签修改、Cluster 增删改与默认切换不属于 `81` 命令 CLI（`execution_restrictions: {}`），在 GPUStack Web UI 或 IaC 中处理 | 依赖、漂移、回查和拒绝测试 | 10 月 7 日历史记录：标签及名称修改后恢复（相关参数现已移除）；2026-11-30 提交 `7fd0737` 在 `v2.3.1` 空节点上通过 `workers update --maintenance enabled/disabled` 往返实机验证 | Operational extension |
| Model schema adaptation | OpenAPI 请求 schema | `capabilities` 的 `server.model_update_fields`；`models update --patch-file` | 校验声明字段和值；权限、runtime 和完整恢复能力分别判断 | 字段、类型、enum、约束和本地引用测试 | 最终修复版未执行新的实机 patch | Supporting evidence |
| Execution restrictions and release certification | Server 接口观察与 CLI 本地约束分别报告 | `capabilities` 的 `cli.api_surface.execution_restrictions` 与 `release_certification` | `81` 命令 CLI 没有本地阻塞存根（`execution_restrictions: {}`）；未纳入的操作不注册命令；`release_certification.status=unknown` | API surface 契约测试 | 能力查询不认证发布组合 | Supporting evidence |
| Full control-plane parity | benchmark、model provider/evaluation、worker/cluster、GPU instance 等上游管理面 | 只暴露已实现命令，无通用透传 | 不用不安全替代绕过未核实能力 | Not applicable | Not run | Out of scope |

Source review 和 live evidence 是两类证据。2026-08-17 的测试服务证明了
cluster-scoped Catalog endpoint 会过滤不符合条件的 spec，但没有记录该服务的
build，因此不能据此宣称 `main@05e5d688` 或 `v2.2.3` 已完成 live acceptance。
针对发布基线仍需运行 `sh scripts/run_live_smoke.sh --catalog-capability` 并记录
service/build。

同一次测试还执行了 `--version`、profile 配置、完整 model lifecycle、scoped
access、TTY launch Cancel 和 `local_path` apply。ModelScope 的
`Qwen/Qwen2.5-0.5B-Instruct` 下载达到 100%，但 vLLM instance 与 route target
在 600 秒内没有 ready。服务多次拒绝连接；CLI 只重试或重跑安全读操作，没有
盲目重复写入。TTY 还分别复测了 vLLM、SGLang、MindIE 和 VoxBox：前两者为
低风险可部署，MindIE 因缺少 Ascend 被阻止，VoxBox 因 LLM category 被阻止；
历史 planner 的两条 blocked 路径都保留 vLLM fallback；现行新部署由 Server 评估，不沿用这套品牌回退。清理后 model、model instance、route
和 API key 均为零。

adapter 层只处理兼容和错误映射，不承载部署、模型管理和 access 的领域规则。

### 控制面维护与写入限制

本地资源维护包括 Worker 维护态切换：`workers update` 只接受 `--maintenance {enabled,disabled}` 与 `--maintenance-message`。
Worker 删除、Worker 名称与标签修改、Cluster 增删改与默认切换不属于 `81` 命令 CLI（`execution_restrictions: {}`），在 GPUStack Web UI 或 IaC 中处理；Cluster 查询、`clusters access` 与 `clusters topology` 保留。
Route Target fallback 已实现设置和显式清除。2026-10-07 在 Server `v2.2.3` 上原生接口返回 HTTP 404；2026-11-30 提交 `7fd0737` 在 `v2.3.1` 上通过拆分后的单 target 与双 target fallback 设置、清除与删除实机验证（并另验 `--clear-max-running-requests`，替代 2026-11-29 的 `2038acd` 与 `6e47bb1` 记录），适用范围见[支持矩阵](../contracts/upstream-support-matrix.zh-CN.md)。具体输入和失败语义见
[本地节点维护与 fallback](gpustack-cli-mvp-spec.zh-CN.md#本地节点维护与-fallback)。
这些控制面命令的本地测试不替代真实环境权限验收。

`routes create` 按响应 ID 回查配置，核验通过才报告创建成功，并支持 `--result-file` 保存私有回执。`route-targets create` 不属于 `81` 命令 CLI：已审查的 add-targets 操作会替换完整集合，即使查询时集合为空，也不能证明追加期间没有并发写入。CLI 不用父 route 的全量替换绕过这项限制；新部署的 target 由 `deploy apply` 创建，追加任意 target 在 GPUStack Web UI 或 IaC 中处理。详见[命令契约](../contracts/cli-command-contract.zh-CN.md)。

fallback 操作核验整条 route 的预期副作用。默认字段兼容只覆盖[四个已审查的中性值](../contracts/reviewed-default-field-compatibility.md)，通用 patch 不构成完整恢复承诺。

### 安全规则

- 新部署使用已审核 plan 和用户确认。
- route、API key 及其他维护写入按各自命令要求显式确认，不把 plan 当成所有写操作的统一前置条件。
- `deploy apply` 必须校验 plan hash 和 expiry。
- catalog plan 必须包含可校验的 `selected_catalog_spec` 和 `resolved_model_reference`，否则不得 apply。
- `deploy apply` 不重新规划，不静默修改用户已确认字段。
- 写操作不做 blind retry。
- `access create` 默认创建新的 scoped inference key，不复用管理用 `GPUSTACK_API_KEY`。
- API key 创建后必须确认 `scope=["inference"]` 和 `allowed_model_names`。
- Route readiness 需要明确 ready evidence，不把“有 target 但无 ready 状态”误判为 ready。
- Worker-originated logs 只能作为 diagnostics evidence，不作为 CLI 直接采集 worker logs 的声明。
- 自动部署循环必须有 timeout、blocker 和用户取消条件。

## 测试

自动测试覆盖：

- `deploy plan` 的原输入、Server 评估、准确规格、建议差异、hash、漂移和 blockers。
- `deploy apply` 的 plan 校验、wait timeout diagnostics、no blind retry。
- 自动部署循环的状态分类、周期检查、下载慢提示和日志诊断。
- `access create/show` 的 scoped key 校验、route-visible model names、dependency error。
- `models status/logs/delete` 的选择器、诊断和 cleanup 安全逻辑。
- Runtime skill docs 的 Markdown 约束。

### 固定构建验证

公开证据使用 `<GPUSTACK_URL>`；实际地址保存在根目录 `.env` 指定服务的私有回执中。以下结果分别对应记录中的构建，不代表当前服务状态。

| 日期与记录 | 构建和验证范围 | 结论边界 |
| --- | --- | --- |
| 2026-10-06 MVP 验收 | `0.1.0` wheel SHA-256 `2e0f50fe1e7256b35fcd93376b71bda5c4edd593142aeb446009aacd279c48bb`；2,810 项源码测试、256 项子测试及安装验证；`local_path`／vLLM 同目标生成与清理 | 仅限记录中的小模型、平台和服务 |
| 2026-10-07 SGLang 验收 | 同一 wheel；`local_path`／SGLang 0.5.15.post1 生成与清理 | 首个 30 秒超时仍为失败；独立 90 秒用例通过 |
| 2026-10-07 全命令检查 | 同一 wheel；63 个命令、155 次调用；57 通过、2 失败、3 本地拒绝、1 部分验证 | native target fallback／delete 为 HTTP 404；实际默认 cluster 切换未验证，不构成全命令认证 |
| 2026-10-07 最终修复核验 | `0.1.0` wheel SHA-256 `f99aa18f18f81698df9e1034f239581cfb61be38dd9bc1b264cef0ee82af22e4`；2,873 项源码测试、256 项子测试，125 项安装入口及辅助测试；实机 `routes list`、`access show` | 仅两次实机只读调用，未重跑 vLLM/SGLang 生成；本轮未复验 Python 3.11／Linux |

全命令检查观察到 Server OpenAPI `v2.2.3`，未取得 build digest。两个后端均使用 Worker 已缓存的小模型；这不证明新的 Hugging Face／ModelScope 下载通过。原有三个模型测试前后均已停止，无需启停；已观察字段未变，但其快照缺少部分完整恢复字段，不能宣称完整恢复已验证。临时资源已清理。

核心部署流程已实现。最终修复版的实机生成、独立 D1-D3、对应组合的托管 CI 与发布批准仍缺少证据，详见[发布清单](../release/mvp-release-checklist.zh-CN.md)。

### 验收脚本范围

历史 source 测试与脚本范围如下：

- P0/P1 使用显式 ready route 检查能力、就绪、受限 key、生成、有界 benchmark 和清理。历史 ModelScope / Hugging Face 写入与清理通过，但当时的来源部署未取得运行就绪证据。
- 默认及 `--readonly` 只运行接入信息、状态、日志和就绪观察，并清除继承的写入开关；不能与评估或写入模式混用。
- `--assess` 明确开启自定义 Server 评估用例；`--capability-check` 包含 Catalog 集群过滤与部署评估，不创建 model、route 或 API key。评估是主动工作，不算纯观察。
- 独立 key 创建／清理需 `--scoped-key`；直接使用 Python 运行该用例需 `GPUSTACK_LIVE_RUN_SCOPED_KEY=1`。部署验收内部临时 key 由 `--apply` 的独立执行范围覆盖。
- `--isolated-writes` 在新建空路由上验证路由、权限策略和短期受限 key 的创建、更新、回查及清理；需指定新的私有 `GPUSTACK_LIVE_CONTROL_EVIDENCE_FILE`。该用例不改既有部署，也不发送推理请求。
- 就绪检查补充观察已有 route 的 ready 状态。
- 受限 key 检查覆盖已有 route 和 apply 创建的 route。
- apply 检查覆盖资源变化。
- Hugging Face 就绪验收作为补充项，用于诊断慢下载和镜像／缓存环境。
- `local_path` 就绪验收作为环境补充项，用于核实 Worker 可见的本地模型路径。

测试不覆盖：

- LLM 是否一定按文档行动。
- MCP wrapper 行为。
- GPUStack worker 安装、cluster registration token 或 Kubernetes manifests。
- 性能最优调参。

## 风险

- GPUStack Catalog、Hugging Face、ModelScope 元数据可能缺失或不稳定，低置信度时需要显式风险提示和用户确认。
- GPUStack Catalog model set 如果没有匹配当前资源和偏好的可执行 spec，不能作为可执行 plan，只能作为候选提示或 blocked reason。
- GPUStack 资源状态会变化，plan 过期是预期安全机制，不应被静默绕过。
- `local_path` 通常缺少远程模型元数据，且控制机可见路径不等于 GPUStack server / worker 一定可见。
- 真实 live apply 的 ready 状态受模型下载、后端冷启动、GPU 资源和 GPUStack worker readiness propagation 影响。
- API key scope 行为可能随 GPUStack 版本不同而变化，需要 capability check 和 dependency error。
- 自动部署需要平衡反馈频率和服务压力，状态和日志检查不能过于频繁。

## 其它方案

- Agent 直接操作 GPUStack REST API：实现快，但 agent 需要自行处理部署参数、route、API key scope、readiness 和错误语义，行为不可控。
- Agent 直接操作 UI：不适合 CI 和自动化测试，也难以形成稳定的 JSON 返回结构。
- 先做 MCP server：MCP wrapper 本身不能替代稳定的命令约定，应该建立在稳定 CLI / SDK 接口之上。
- 直接改 GPUStack 主项目 CLI：过早把未收敛的 agent 交互面固化到主项目，迭代成本更高。
- 自动选择并直接部署模型来源：会绕过用户确认，容易造成不可解释部署。正确做法是先返回候选项，再让用户确认。
- 把完整模型生命周期管理放进 MVP：范围过大，容易稀释当前最关键的 deploy / route / access 主链路。

## 维护与待验证事项

新工作以 `0.1.0` 的具体使用问题为起点，先比较可靠性、操作步骤和维护成本，再决定最小改动。暂停的整套重构不因历史任务表重新启动。

- 最终修复版尚需取得受影响的同目标生成和清理证据。安装、本地回归、独立操作者与发布结果分别记录。
- target 追加、Worker 删除和 Cluster 删除保留本地限制。native target fallback／delete 的 HTTP 404 记录为外部接口限制，不安排服务端补丁或 fork。
- 跨平台安装、权限、信号、终端与日志流按实际支持环境验证，不能从 Python 可安装性推导 Windows 或所有架构都受支持。
- Keyring、Skills 打包和安装器保持延期。Catalog、Hugging Face、ModelScope 和显式 `local_path` 之外的模型来源尚未支持。调优决策按 ADR-0013 由 Agent／Skills 负责；CLI 不增加自动参数搜索或采用策略。

早期研发计划按脚手架、规划、执行、接入、运维、Skill 和实机验证分阶段实施。原始串行估算为 18-30 个工作日，仅作为历史估算保留，不代表现在的剩余投入。

历史 Phase 8 上游化准备使用 `docs/upstreamization-prep.md`和 `docs/upstream-review-handoff.md`，按 generated clients、compatibility test harness 和 runtime rules docs 整理本地交接材料。该阶段曾记录本地产物完成；真实 upstream PR/review/merge 是外部边界。现在的维护范围和发布条件分别由 AGENTS.md、ADR-0020 与发布清单约束，历史交接不授权上游实现，也不替代新构建验收。

## 变更记录

2026-05-28

- 初版。
- 调整为团队技术方案文档风格。
- 改成不依赖本地仓库上下文的实现方案描述。

2026-06-06

- 收敛 live smoke 验收口径：ModelScope apply / route / access / cleanup 作为 primary live apply acceptance；Hugging Face 慢下载和 `local_path` worker-visible path 作为 supplemental gates。
- 增加 Phase 8 upstream review handoff：历史记录保存本地 upstream commit queue、review lanes、validation commands 和外部 review 边界。

2026-10-07

- 按 `0.1.0` 维护基线更新命令限制、Server 评估、接入身份校验和依赖版本。
- 补充固定 wheel 的 vLLM／SGLang 验收与最终修复版的独立验证范围；历史证据保持原构建身份。
- 将旧研发工期和上游交接改为历史说明，列出实际待验证事项。
