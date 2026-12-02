# GPUStack Agent Control 功能设计

当前安装和操作入口见 [docs/README.md](../README.md)，验证范围见 [docs/release/validation.md](../release/validation.md)。本文保留内部设计、实现历史和已知限制；早期 MVP RFC 仅作历史参考。

该文档用于团队内部对齐 GPUStack skills / CLI 的背景、需求、设计路线、实现细节和已知限制。文档可随设计演进持续更新；canonical skill pack 位于 `skills/gpustack-model-ops/`（插件声明见 `.claude-plugin/plugin.json`）。运行时给 agent 使用的操作说明以 `skills/gpustack-model-ops/SKILL.md`、`skills/gpustack-model-ops/references/deployment.md`、`skills/gpustack-model-ops/references/models-and-logs.md` 和 `skills/gpustack-model-ops/references/access.md` 为准。

## 1. 功能概述

### 1.1 背景

GPUStack 目前已经提供模型部署、模型实例管理、OpenAI 兼容推理接口、model route、API key 等控制面能力。当前缺口是：AI agent 很难直接、安全、可验证地组合这些 API 完成模型部署、接入信息生成和问题排查。

本项目面向两个主要场景：

- 帮助用户在 GPUStack 控制机上通过 AI agent 快速部署模型，并拿到可直接使用的推理接入信息。
- 辅助 GPUStack 主项目做 smoke / regression 测试，验证模型部署、route、scoped API key、模型状态和日志链路是否可用。

关联 issue：

- 主目标：[gpustack/gpustack#4850](https://github.com/gpustack/gpustack/issues/4850)
- 长期参考：[gpustack/gpustack#5186](https://github.com/gpustack/gpustack/issues/5186)

### 1.2 目标

- 提供 agent-friendly 的 GPUStack 控制 CLI 和 runtime skill docs，优先覆盖“模型名到可用推理接入配置”的 MVP 主流程。
- 支持 `plan -> confirm -> apply` 的安全部署流程，避免 agent 直接执行不可解释的部署动作。
- 默认输出结构化 JSON，便于 agent、测试脚本和 CI 断言。
- 默认围绕 model route 生成稳定接入信息，并创建新的 scoped inference key；当前授权收窄通过 GPUStack `allowed_model_names` 绑定 route-visible model names。
- 不依赖 GPUStack 主项目的 `gpustack` CLI，避免和主项目命令面、安装环境产生冲突。

### 1.3 适用范围说明

| 场景 | 支持状态 | 说明 |
| --- | --- | --- |
| AI agent 快速部署模型 | 支持 | 通过 `gpustackctl deploy plan/apply` 完成规划与执行 |
| 模型状态、日志、扩缩容、停止、删除 | 已实现 / Post-MVP | 可用于 smoke、排障和后续 operational extensions，不作为当前 MVP 成功标准 |
| route 接入信息与 scoped API key | 支持 | 默认围绕 model route 生成接入信息，不复用管理用 API key 作为推理 key |
| GPUStack 主项目 smoke / regression | 支持 | 提供 unit tests 与 live smoke 脚手架 |
| 自动性能最优调参 | 不支持 | 首版只承诺安全可部署，不承诺性能最优 |
| 集群注册、worker 安装、Kubernetes manifests 管理 | 不支持 | 继续由 GPUStack 主项目负责 |
| Skills 打包和安装器 | 后续评估 | 当前先稳定 CLI 与 skill 文档，再评估安装和 runtime 集成 |

### 1.4 术语定义

| 术语 | 定义 |
| --- | --- |
| skill | 给 AI agent 使用的运行时说明，负责自然语言交互、风险解释和用户确认 |
| `gpustackctl` | 本项目提供的正式 CLI，按明确参数执行 GPUStack 控制面操作 |
| GPUStack CLI | 产品名；不对应额外安装的命令 |
| deployment model name | GPUStack 中真实创建的 model / deployment 标识 |
| route name | 给 agent 和用户绑定的稳定访问入口 |
| inference-visible model id | OpenAI / OpenClaw 等客户端实际请求的模型名 |
| scoped API key | 通过 GPUStack `allowed_model_names` 收窄到 route-visible model names 的推理 API key |
| plan | `deploy plan` 生成的结构化部署合同，包含候选方案、风险、`plan_id` 和 `plan_hash` |

## 2. 用户故事

### 2.1 终端用户 / AI agent 视角

1. 作为模型使用者，我希望告诉 agent 一个模型名后，agent 能给出推荐部署方案和风险说明。
2. 作为模型使用者，我希望在确认方案后，agent 能完成部署并返回 OpenAI / OpenClaw 可用的接入配置。
3. 作为模型使用者，我希望后续模型升级或切流时，客户端配置尽量保持稳定。
4. 作为模型使用者，我希望 agent 不要复用管理员 API key 作为推理 key。

### 2.2 GPUStack 研发 / 测试视角

1. 作为 GPUStack 研发，我希望用稳定 CLI 覆盖部署、route、API key、状态和日志链路的 smoke 测试。
2. 作为测试维护者，我希望命令默认输出 JSON，方便在单测、live smoke 和 CI 中断言。
3. 作为问题排查者，我希望部署失败时能看到结构化错误、资源不足原因和相关实例日志。
4. 作为维护者，我希望该项目复用 GPUStack Python client / HTTP API，而不是自建平行控制面。

## 3. 功能需求

### FR-001: 部署规划

提供 `deploy plan` 命令，根据模型来源、模型元数据、GPUStack 资源视图和 backend 能力生成部署计划。

要求：

- 支持 Hugging Face 和 ModelScope 远程模型来源。
- 支持 `local_path` 的有边界规划：要求绝对路径；控制机可观察时尽量读取 `config.json`；不可观察时返回高风险 plan。
- 输出 1 个推荐方案和 1 个备选方案。
- 输出资源摘要、风险分级、可修改的高层字段、`plan_id` 和 `plan_hash`。
- 不把 GPUStack Catalog 作为唯一真值；Catalog 只作为补充信号。

### FR-002: 部署执行

提供 `deploy apply` 命令，消费已确认 plan 并执行真实 GPUStack model 创建。

要求：

- `apply` 必须校验 `plan_id` / `plan_hash`，确认 plan 未被篡改。
- `apply` 必须校验 plan 未过期，且关键部署约束仍成立。
- `apply` 不重新规划，不静默修改用户已确认的 backend、replicas、cluster、调度偏好等字段。
- 默认启用或创建 model route。
- 支持 `--wait` 等待 model readiness，并在可观测时验证 route readiness。
- 写操作不自动重试，避免网络抖动时重复创建 deployment、route 或 API key。

### FR-003: 模型状态与运维扩展

提供模型状态和运维命令。当前这些命令已经实现，可用于 smoke、排障和清理；但在团队版 MVP 定义中，`scale / stop / delete / logs` 属于 Post-MVP / Operational Extensions，不作为当前 MVP 主流程验收项。

- `models status`
- `models scale`
- `models stop`
- `models delete`
- `models logs`

要求：

- 支持按 deployment name、route name 或 model id 定位模型。
- `status` 返回模型、实例、route、生命周期状态和 readiness 信息。
- `logs` 优先定位失败或异常实例日志。
- `logs` 返回按固定规则生成的结构化诊断提示，包括匹配到的失败信号、证据和建议动作；诊断只做解释，不自动修复或重新部署。
- `delete` 同步处理本项目创建的 route target 清理，避免测试残留。

### FR-004: 接入信息生成

提供 `access show` 和 `access create`。

要求：

- 默认围绕 model route 输出接入信息。
- `access create` 默认创建新的 scoped inference key，并通过 `allowed_model_names` 收窄推理模型名。
- 返回 OpenAI / OpenClaw 兼容配置片段。
- 不默认返回或复用管理用 `GPUSTACK_API_KEY`。
- 多组织环境下支持 `GPUSTACK_ORGANIZATION_ID` 和 `--organization-id`。

### FR-005: 输出与错误合同

CLI 默认输出 JSON，顶层结构固定为：

- `ok`
- `summary`
- `data`
- `warnings`
- `errors`
- `meta`

要求：

- `--pretty` 只用于人类阅读，不作为 agent 或测试断言的主合同。
- skills 面向用户展示的风险、建议和下一步动作必须来自结构化字段。
- GPUStack transport error、schema 兼容问题和用户可修复错误需要映射为明确错误码。

### FR-006: 测试与回归验证

要求：

- 单元测试覆盖 planner、plan/apply 合同、adapter、route/access identity、model management 和 live helper 安全逻辑。
- 静态 Markdown 合同测试覆盖 `skills/gpustack-model-ops/SKILL.md`、`skills/gpustack-model-ops/references/deployment.md`、`skills/gpustack-model-ops/references/models-and-logs.md`、`skills/gpustack-model-ops/references/access.md` 与 `docs/guides/model-ops-guide.md` 的必需 runtime contract / runtime subcontract 文本、命令名、关键字段、错误码和安全规则。
- Markdown 合同测试只验证文档中存在可执行合同，不测试 LLM 或 agent 是否实际遵循这些说明。
- live smoke 默认 readonly，真实 `deploy apply --wait` 需要显式开启。
- live smoke 使用小模型，避免默认压垮真实 GPUStack 服务。
- cleanup 必须优先按明确观察到的 model id 清理，避免误删外部已有模型。

## 4. 解决方案

### 4.1 总体架构

当前方案不是先做独立 MCP server 或平行控制面，而是在本仓库内提供一个基于 GPUStack 的 agent-friendly CLI：

```text
skills/docs -> gpustackctl CLI -> GPUStack Python client / HTTP API -> GPUStack
```

职责划分：

- skills 负责自然语言交互、风险解释和用户确认。
- CLI 负责按明确参数执行、JSON 输出、错误语义和测试可断言性。
- GPUStack 继续负责真实控制面能力，包括模型、实例、route、API key 和调度。

当前命名：

- 正式 CLI：`gpustackctl`
- 产品名：GPUStack CLI
- 不安装 `gsctl`，避免与 GraphScope 已有命令冲突
- Python 包：`gpustack_ctl`

项目明确不占用 `gpustack` 命令名，避免和 GPUStack 主项目 CLI 在同一控制机或同一 Python 环境中冲突。

### 4.1.1 文档合同分层

文档面分为四类，不能混用：

- `docs/guides/model-ops-guide.md` 是 human-readable index，只负责导航、阶段状态和简要安全提醒，不是 runtime contract。
- `skills/gpustack-model-ops/SKILL.md` 是 agent runtime contract，负责定义 agent 必须遵守的执行链、JSON 字段、停止条件和全局安全规则。
- `skills/gpustack-model-ops/references/deployment.md`、`skills/gpustack-model-ops/references/models-and-logs.md`、`skills/gpustack-model-ops/references/access.md` 是 command-specific runtime subcontracts，负责细化各命令族的执行顺序、确认点、失败分支和输出字段。
- `docs/history/dev-design.zh-CN.md` 是内部实现历史、取舍和已知限制记录，不作为 agent 执行时的主合同。

测试策略也按这个边界拆分：CLI 和 Python 代码通过单元测试、live smoke 验证真实行为；skill 文档通过静态 Markdown 合同测试验证必需合同是否存在。不要用单元测试断言 LLM 行为或自然语言执行质量。

### 4.2 模块分层

- `cli.py` / `commands/*`：命令解析、统一输出、退出码映射。
- `core/*`：配置、运行上下文、输入校验、错误码和通用工具。
- `deploy/planner/*`：生成 `deploy plan`、候选方案、风险和 plan 合同。
- `deploy/deploy_executor.py`：编排 `deploy apply`，校验 plan 身份、有效期和当前部署约束。
- `deploy/creation_verification.py`：负责 model create 后的持久化配置回查与字段核验。
- `deploy/deployment_readiness.py`：负责 model/route readiness、轮询进度和 timeout diagnostics。
- `deploy/launch_deployment.py` / `deploy/launch_output.py`：分别负责 TTY 流程编排和确认前展示。
- `output/*`：分别负责公共输出 envelope、各域 pretty output 和共享渲染原语。
- `models/model_management.py`：实现 `status / scale / stop / delete / logs`。
- `models/sources/*`：解析 Hugging Face、ModelScope、`local_path` 等来源的模型元数据。
- `resources/access_management.py`：实现 route 级 access info 和 scoped key 创建。
- `runtime/*` 与 `inference/*`：分别负责实例 rollout、运行时证据核验与受限推理测量。
- `clients/gpustack_adapter.py`：收口 GPUStack client / HTTP API 的 collection 访问、分页、items 提取、transport error 映射和兼容逻辑。

创建配置核验、wait readiness 和 timeout diagnostics 已从
`deploy/deploy_executor.py` 拆出。后续修改必须保持这些边界：executor 只编排已确认
plan，creation verification 只做创建后配置回查，readiness 只观察状态和生成诊断。

### 4.3 GPUStack 依赖边界

本项目依赖上游 Python package / client，不依赖上游 `gpustack` CLI。

已核对的上游当前代码事实：

- `gpustack.client.ClientSet` 暴露 `workers`、`models`、`model_instances`、`inference_backends`、`model_route_targets` 等 collection client。
- GPUStack model source schema 使用 `huggingface`、`model_scope`、`local_path`；本项目 CLI 对外使用 `modelscope`，执行前映射为上游的 `model_scope`。
- GPUStack raw route name 当前不允许 `/`；多组织场景下的客户端可见名称在概念上是 `org/route`，但当前管理 API 的 `effective_name` 可能为空，所以只有上游返回或能验证时才当作已确认名称。
- GPUStack API key schema 支持 `scope`、`allowed_model_names`、`expires_in`。因此 scoped inference key 是基于上游能力的默认策略，但当前语义是按 route-visible model names 收窄，不是 route id 级授权。

运行时配置来自环境变量和全局参数：

- `GPUSTACK_URL`
- `GPUSTACK_API_KEY`
- `GPUSTACK_ORGANIZATION_ID`
- `--organization-id <id>`

adapter 层只做兼容和错误收口，不承载部署、模型管理和 access 的领域规则。

### 4.4 部署合同

部署分为两步：

```bash
gpustackctl deploy plan --source huggingface --model Qwen/Qwen3-8B
gpustackctl deploy apply --plan-file confirmed-plan.json --selection recommended --wait
```

`deploy plan` 负责：

- 解析模型来源与模型标识。
- 获取模型元数据。
- 获取 GPUStack cluster / worker / GPU / backend 可用性。
- 生成推荐方案和一个备选方案。
- 输出风险、资源摘要、可修改的高层字段、`plan_id` 和 `plan_hash`。

`deploy apply` 负责：

- 校验 `plan_id` / `plan_hash`。
- 校验 plan 未过期。
- 校验当前部署约束仍满足该 plan。
- 按已确认方案创建 GPUStack model。
- 默认启用或创建 model route。
- 在 `--wait` 模式下等待 model readiness，并在可观测时验证 route readiness。

### 4.5 标识模型

实现中区分三类标识：

- deployment model name：GPUStack 中真实创建的 model / deployment 标识。
- route name：给 agent 和用户绑定的稳定访问入口。
- inference-visible model id：OpenAI / OpenClaw 等客户端实际请求的模型名。

默认接入目标是 model route，而不是直接绑定 deployment name。这样模型升级、切流或替换后，agent 侧配置可以保持稳定。

多组织环境下，用户或 agent 可能看到 `org/route` 形式的 effective route name。CLI 会优先按输入的 route name 原样查询；若没有命中且输入包含 `/`，再按后缀 raw route name 查询并校验 `effective_name`，避免把字符串裁剪作为第一选择。

## 5. 用户交互

### 5.1 agent 快速部署

推荐流程：

1. 用户提出自然语言部署请求。
2. skill 调用 `gpustackctl deploy plan`。
3. skill 展示推荐方案、备选方案、风险和可修改高层字段。
4. 用户确认，或修改高层字段后重新生成 plan。
5. skill 调用 `gpustackctl deploy apply --wait`。
6. 部署成功后，skill 调用 `access create` / `access show`。
7. skill 返回 route、模型名、scoped inference key 和 OpenAI / OpenClaw 接入片段。

用户可修改的字段应保持在高层：

- `backend`
- `replicas`
- `cluster`
- 性能偏好
- 是否跨 worker 分布式
- 调度偏好

首版不直接让用户自由编辑完整 `backend_parameters`，避免把 GPUStack 内部 schema 复杂度暴露给 agent 和终端用户。

### 5.2 GPUStack 测试和排障

推荐流程：

1. 用 `models status` 获取模型、实例和 route 状态。
2. 异常时用 `models logs` 优先抓失败实例日志。
3. 需要验证接入链路时用 `access show` 或 `access create`。
4. 需要端到端验证时执行 `deploy plan -> deploy apply --wait -> access create/show -> models delete`。

这类场景关注稳定 JSON 字段、可预测错误码和安全 cleanup，而不是自然语言体验。

## 6. 演进边界

### Phase 0: Prototype command surface

当前 prototype 已实现的命令边界：

- `deploy plan`
- `deploy apply`
- `models status / scale / stop / delete / logs`
- `access create / show`
- JSON 输出合同
- plan hash / plan expiry / apply 约束校验
- deployment / route / access identity 拆分
- GPUStack adapter 兼容层

其中 `deploy plan`、`deploy apply --wait`、`access create / show` 构成当前 MVP 主流程；`models status / scale / stop / delete / logs` 保留为 smoke、排障和后续 operational extensions 的验证基础。

### Phase 1: 诊断、文档和真实环境验证

当前边界：

- 规划器 backend 排序、风险分级和资源不足解释已完成。
- 日志定位、错误映射和 transport error 收口已完成。
- 命令文档、README 示例和 skill 文档已补齐。
- readonly live smoke 已通过。
- ModelScope 真实 `deploy apply --wait` 已有成功证据，并覆盖 route、scoped inference key 和 cleanup 路径。
- 资源轻微波动下的真实 `deploy apply` 合同已通过 targeted live gate。
- Hugging Face 真实 apply 已分成两个未完成分支：默认 HF 模型仍卡在下载阶段；cached/small HF 复验已越过下载并进入 runtime startup，但当前 live 服务仍未把 runtime readiness 回写为 ready。
- `local_path` smoke 可用 `GPUSTACK_LIVE_LOCAL_PATH_MODEL=auto` 从 `/v2/model-files` 自动选择 ready worker cache path；ready-state 成功仍受 runtime readiness propagation 阻塞。
- Scoped inference key 已在 dev GPUStack service 的 apply-created route 场景验证。Dedicated route-only scoped-key preflight 仍依赖 management key 可见 route；旧服务只返回 `allowed_model_names` 而不返回 `scope=["inference"]` 时，本项目会删除临时 key 并拒绝交付。

当前任务矩阵：

| Track | 当前状态 | 后续动作 |
| --- | --- | --- |
| P0 command surface / safety contracts | 已完成 | 只做 bugfix 和合同漂移修正 |
| P1 planner / diagnostics / docs | 已完成 | 保持单元测试、doc contract 和 runtime docs 同步 |
| P1 live readiness gates | 未完成 | 补 Hugging Face ready-state success 和 `local_path` ready-state success |
| P1 scoped-key live gate | 已完成 | 保留 capability check；route-only preflight 无可见 route 时继续 skip |
| P2 Skills packaging / installer / broader source expansion | 延后 | 等 P1 live readiness 收敛后再评估，不进入当前默认任务 |

当前审计结论：

- 截至上游 `gpustack/gpustack` `origin/main@27911d6`，本项目不是在补 GPUStack 缺失的底层控制面原语，而是在补 agent-safe workflow、结构化诊断和 smoke / regression harness。
- 已修正的绕路设计包括：
  - `plan` 合同中的旧 `resource_fingerprint` 残留已经移除。
  - route / deployment / access identity 已拆分，不再靠 `/v1/models` suffix 或 route name 字符串反推绑定模型。
  - `replan_fields` 是 canonical 字段，`editable_fields` 只保留为 deprecated alias。
  - revision-pinned plan 现在是 blocked，不再伪装成可执行 best-effort apply。
  - `deploy apply --wait` 超时会带日志与实例诊断；下载卡住时会返回 `model_files_downloading`，不再只让用户看到“起不来”。
- 仍保留的 workaround 是显式且有补偿的：
  - 上游 `ModelCreate` 只有 `enable_model_route`，没有 create-time route name override，所以 plan 中的 route name 需要 post-create `route_mutation` 阶段对齐。
  - 上游 API key 按 `scope=["inference"]` + `allowed_model_names` 收窄推理访问，没有 route-id scoped key；当前 live 旧服务未返回 `scope` 时必须视为能力缺口。
  - 上游 `ModelRoutePublic.effective_name` 目前是预留/可缺失字段；本项目继续把未验证的 `org/route` 排除在 snippets 和 `allowed_model_names` 外。
- 当前阶段不是 P2 扩展期；仍处于 Phase 1 live validation。P0-A、P0-B、P1-1、P1-2、P1-3 已完成，P1-4 只剩 Hugging Face ready-state success 和 `local_path` ready-state success。

### Phase 2: 范围扩展

当前边界：

- `local_path` 规划与 apply 支持已在 CLI 内实现。
- 更多模型来源、镜像源或 Catalog 深度融合继续评估。
- CLI 拆包、独立仓库、上游沉淀、Skills 打包继续评估。
- Runtime-specific 自动安装器和更深层 agent 客户端适配继续评估；基础接入边界沿用历史 MVP RFC 记录的 Agent 接入方式，历史范围见[归档说明](history.md)。

## 7. 已知问题和限制

- 自动推断只承诺安全可部署，不承诺性能最优。
- Hugging Face / ModelScope 元数据可能缺失或不稳定，低置信度时需要显式风险提示和用户确认。
- GPUStack 资源会变化，plan 过期是预期安全机制，不应被静默绕过。
- `local_path` 元数据通常更稀疏，且控制机可见路径不等于 GPUStack server / worker 一定可见。
- 真实写操作不能自动重试，避免网络抖动时重复创建 deployment、route 或 API key；读路径可以保留短重试吸收管理 API 抖动。
- 多 cluster 或 synthetic cluster 信息不足时，规划器宁可阻断或标高风险，也不应自动选择不可靠 cluster。
- 多组织环境必须显式透传 organization context，否则 API key 所属 org 和目标资源可能不一致。
- 真实 live apply 的模型最终 ready 仍受模型下载、后端冷启动、GPU 资源和 GPUStack 服务稳定性影响。
- 当前 CLI 仍在 `0.1.0` 阶段，JSON 合同已经按稳定方向设计，但在正式发布前仍可能因 review 发现的边界问题发生小幅非兼容调整。
