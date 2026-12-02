# GPUStack CLI MVP 实现

内部测试地址以 `<GPUSTACK_URL>` 脱敏；实际地址保留在私有验收回执中。

<a id="spec-scope"></a>
## 概述

动态进度和持续日志已接入 CLI，输出约定与验证范围见[部署等待与日志交互规格](deployment-observation-spec.zh-CN.md)。

日常维护以 `gpustackctl 0.1.0` 为基线，整套重构已暂停。已实现命令比[首版支持范围](../contracts/upstream-support-matrix.zh-CN.md)更广。历史上 10 月 6 日至 7 日的 `v2.2.3` vLLM／SGLang 生成记录与 10 月 7 日最终修复版的两次只读复验分别见[测试](#测试)；`7fd0737` 在 `v2.3.1` 上的当前记录见[验证摘要](../release/validation.md)。新产物按[发布清单](../release/mvp-release-checklist.zh-CN.md)独立验收。

### 目标

GPUStack 已经提供模型部署、模型实例、Model Route、API Key 和 OpenAI-compatible
inference API。CLI 不重新实现这些控制面能力，而是提供一套供用户、Agent、脚本
和 CI 使用的统一命令。

```text
请求
  -> 解析模型引用
  -> 可选 inspect，然后请求 Server 评估并生成 plan
  -> 用户确认
  -> apply 已确认的 plan
  -> 限时等待和诊断
  -> 创建或显示 route 的访问配置
  -> 按授权单独运行受限 smoke
```

CLI 负责参数校验、plan 校验、状态观察、稳定输出和必要的兼容处理。GPUStack 负责
资源、权限、调度和 runtime 状态。运行时 Skill 负责 Agent 的调用顺序和确认点。

CLI 与 API 的职责边界见[本地参考](../../skills/gpustack-model-ops/references/api-boundary.md)。
它使用 `capabilities --output json` 返回的命令清单，只覆盖 CLI 已经暴露的 GPUStack
资源。管理请求使用 `/v2`，推理请求使用 `/v1`。CLI 只维护一套 `/v2` 管理契约；`/v1`
是推理接口，不为管理面再维护一套语义不同的旧实现。适配层允许已验证的未带版本旧路径
回退，但这只是路径布局兼容，不是 API 版本降级。

### 已选定的验收与恢复修正

[正式设计](deployment-acceptance-and-recovery-design.zh-CN.md)将部署 MVP 的终点统一为同一新目标
完成受限生成，验收创建的临时资源还需清理。local_path gate 已实现这条流程并有本地
CLI/回环 HTTP 覆盖。2026-09-20 记录补充了
限定安装包的线上验收；2026-09-21 状态单独记录
当时 Shell gate 尚未完成的 live 复验。契约见 ADR-0011，其他 route 的历史 smoke 不能
补足同目标证据。

ADR-0012 中的会话预算方案随实验执行器删除而撤销。独立恢复仍依据新的运行证据和
原始 rollout 记录判断完成情况；新计划的空 diff 不能证明以前的实例激活工作已经完成。

调优职责见 [ADR-0013](../adr/0013-agent-led-tuning-and-cli-primitives.md)：Agent/Skills 负责目标、
候选、执行顺序和采用建议，CLI 提供确定的操作与证据。新流程使用 [tuning.md](../../skills/gpustack-model-ops/references/tuning.md)。
未发布的 experiment 及兼容入口已删除；独立命令保留单次限制、回执与运行证据。
单次命令限额不等于跨调用硬预算，也不能绕过旧会话的未知写入或额度保护。

首个调优验收采用有人监督的有界操作与固定文本输入，每个 benchmark 请求只含一条 user
message。共享生产模型可以在完整影响范围已授权、停机条件已接受且恢复路径可行时原地
调优。构建身份未知时按候选所需证据判断，依赖未核实构建特性的候选保持阻塞。具体规则见
[ADR-0015](../adr/0015-supervised-tuning-scope.md)和调优操作说明。

已有模型计划在 `change_impact` 中记录受影响的 route 与 target，apply 重新读取并检查漂移。
调优使用 `deploy plan --baseline-snapshot BASELINE`，在写前检查完整基线、配置相等、运行核验
覆盖、副本范围、实例健康、拓扑与代次。它要求每次候选从已核验的基线开始；不带基线的普通
计划标为 `candidate_verification=not_requested`。这些观察不预留容量，也不验证推理凭据。
本地固定文本流程有基线、候选和恢复后复测；代表性负载的线上验收及独立 Agent 评测仍待完成。
配置恢复范围见[专项审查](tuning-recovery-scope.zh-CN.md)。

### 需求场景

1. 纯 CLI 场景：用户提供明确的模型来源和模型 ID，CLI 直接生成部署计划；只有模型名时，
   用户运行 `models resolve <query>` 或 `deploy --model <query>` 选择候选。
2. LLM 集成场景：LLM Agent 收到“部署 qwen3”这类自然语言请求后，调用
   `models resolve qwen3`。CLI 只查询模型并返回候选；Agent 让用户确认候选，再调用
   `deploy plan --candidate-id ...`。CLI 不理解自然语言，也不调用 LLM。
3. 新部署或计划式配置变更先生成 plan，确认后才执行 apply。其他维护写入使用各自命令的显式确认；CLI 不把 plan 作为所有资源写操作的共同前置条件。
4. 执行 `deploy apply --wait` 时，CLI 会定期查看模型实例、Model Route 和相关日志，直到模型可用、明确失败或超时。
5. 下载缓慢、Runner 启动失败或 GPUStack 没有回写 ready 状态时，CLI 会说明当前阶段、已有证据和下一步命令，不会盲目重试写操作。
6. 客户端使用 Model Route 提供的模型名和地址，不直接依赖内部 deployment name。后续切换部署时，客户端配置可以保持不变。
7. `access create` 会创建一个只用于推理、且限制在当前模型范围内的新 key，不复用管理 GPUStack 的 key。
8. stdout 连接 TTY 时默认 pretty，连接管道或文件时默认输出 JSON；显式 `--output` 覆盖默认选择。Agent、脚本和 CI 使用 `--no-input --output json`。
   `--pretty` 的资源列表采用接近 `docker ps`、`kubectl get` 的紧凑表格：模型显示身份、所属
   cluster、状态、ready 副本和 backend，route 显示 target 数量和 ready 数，cluster 显示
   provider、状态和 GPU/模型/Worker 数量，Worker 显示状态、IP 和所属 cluster，GPU 显示所属
   Worker、厂商、温度和核心/显存利用率。
   Worker 的嵌套 telemetry 不会塞进表格；需要完整字段时使用对应的 `get` 或 `--output json`。

### 本地节点维护与 fallback

用户通过 `workers update`（支持位置参数 `ID_OR_NAME`、`--id ID` 或 `--name NAME`）修改 `--maintenance enabled|disabled` 与 `--maintenance-message`。CLI 保留未指定字段，在确认后复查快照，写入后核验维护状态；脱敏仅用于输出，不用于构造写入快照。

节点删除、重命名、标签编辑与 SSH 私钥下载（`workers {delete,label-options,labels,privatekey}`）、集群写入（`clusters {create,update,delete,set-default,topology-locations}` 与 `clusters topology --preview-file`）、后端写入（`backends {create,update,delete}`）、外部供应商写入与探测（`model-providers {create,update,delete,get-models,test-model,test-decision-model}`）、服务端 `benchmarks`（`/v2/benchmarks`）、辅助模型命令（`models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}`）与 `route-targets create` 已从 `81` 命令 CLI 面中排除（`execution_restrictions: {}`），改由 GPUStack Web UI 或 IaC 管理。

若未来在 CLI 重新引入基础设施销毁命令，需要明确销毁需求，针对目标 Server 构建审查级联影响、租户可见范围和服务端并发保护，并在获授权的可销毁环境完成端到端验收。这项能力不作为首发部署的前置条件。

用户执行 `route-targets set-fallback --id ID --status-code 5xx --yes` 设置 fallback，也可以重复提供 `--status-code 4xx`。设置会按 GPUStack 规则替换同一路由的原 fallback。清除指定 target 使用 `--clear --yes`，请求发送 `fallback_status_codes: null`。`--clear` 与 `--status-code` 互斥；不提供任何一种时拒绝执行，空数组不作为清除输入。CLI 在单次 POST 前检查整条 route 的 target 集合是否漂移，写后核验成员和配置，包括被清除的同级 target。相同赋值遵循 Server 提前返回的语义。每个观察阶段有十秒总限时；这些读取不构成并发写锁。专用 fallback 或 DELETE 接口失败时，CLI 保留原生失败，不改写为父 route 的 `targets` 整组替换。

`routes create` 按响应 ID 回查配置，核验通过才报告创建成功，并支持 `--result-file PATH` 保存私有回执；`route-targets create` 已排除出 CLI（`deploy apply` 正常创建新模型 target）。核验与排除边界见[命令契约](../contracts/cli-command-contract.zh-CN.md)。[默认字段兼容策略](../contracts/reviewed-default-field-compatibility.md)只覆盖四个已审查的中性值；通用 patch 能写入某字段，不代表部署规划或完整恢复也支持它。

这些行为已有本地 HTTP 故障测试，尚不代表目标 GPUStack 环境的权限或级联验收通过。

### 暂不支持

- 模型来源有歧义时自动选择，或替用户决定 backend 和部署参数。
- 完整 GPUStack 控制面覆盖；已有查询与维护按支持矩阵维护。
- Skills 打包、安装器、Worker 安装、集群注册和 Kubernetes manifests。
- 自动性能调优、无限等待、自动换模型、自动换 backend 或盲目重复创建资源。

<a id="spec-journeys"></a>
## 核心流程

### 纯 CLI

用户提供模型，CLI 在目标明确时直接展示部署方案，有歧义时再要求选择。
`gpustackctl deploy --model qwen3 --cluster-id 1 --backend vllm` 不调用 LLM；
CLI 展示候选，向 Server 请求一次评估，再让用户审阅配置和结果。
CLI 不理解自然语言中的业务目标，也不根据显存或品牌排名。

```text
准确 cluster + candidate
  -> Server 评估
  -> 审阅原输入、建议差异和最终规格
  -> 明确 apply / 再评估 / cancel
  -> 同一规格复查，再单次创建
  -> model 与 route 就绪
  -> 单独 access create 和受限 smoke
```

### 交互式终端完整示例

先用 `clusters list` 查询获准目标，再提供 `--cluster-id`。以下模型、集群 ID 和结果是示例；实际终端会展示完整评估请求、Server 结果、准确规格和阻断原因。

```text
gpustackctl deploy --model qwen3 --sources huggingface --cluster-id 1 --backend vllm
No GPUStack resources will change until you choose an action and confirm the plan.
Select model candidate 1-2 (q to cancel): 1
Server-assessed deployment; not a reservation or performance ranking.
Submitted assessment: ...
Server result: ...
Exact reviewed specification: ...
Choose an action:
1. Apply reviewed plan and wait
2. Request a new Server assessment and review it (Server may use cached results)
3. Cancel
Choose an action [3 cancel]: 1
Route is ready. Create scoped access separately with:
gpustackctl access create --yes --route qwen-qwen3-8b
```

取消不会创建 model、route 或 key；已有评估可能消耗 Server 计算。重新评估是用户明确选择，不自动循环。未传 `--spec-file` 或 `--model` 的裸 `deploy` 在非 TTY 下不请求评估、不等待交互、不写入资源，只返回基础命令指引；传 `--spec-file PATH`（含 `-`）或 `--model REF --cluster-id ID` 时支持配合 `--no-input` 无终端执行。

### LLM Agent

只安装 `gpustack-model-ops` 这一个目录。先读 `SKILL.md`，再按任务选择本地参考。
工作流、模型命令、调优阶段、引擎资料和有日期的经验记录按需加载；
`assets/` 提供可复制的私有部署、候选和交接模板，只索引原生 CLI 文件，不授予执行权限。
简单查询不要求读取完整调优协议，命令查询也不依赖另一个 Skill。

Agent 必须使用 `models resolve` 返回的完整 `candidate_id`，不能根据 `display_name` 自己拼接 source 或 model id。需要展示来源元数据时，可调用 `models inspect --candidate-id ...`。这一步是可选的，不代替 Server 评估。

Agent 展示 `evaluation.request`、`evaluation.result`、`default_changes` 和 `reviewed_spec`，用户批准后调用 `deploy apply --confirm`。字段冲突、Server 否决或结果未知时停止，不换一个宽泛写入命令绕过。

### 脚本和 CI

```bash
gpustackctl deploy plan --candidate-id modelscope:Qwen/Qwen3-8B \
  --cluster-id 1 --backend vllm --save-to plan.json
# 由用户或流水线审批准确的 plan.json。
gpustackctl deploy apply --plan-file plan.json --confirm --wait --result-file apply.json
```

调用方负责在执行 `deploy apply` 前完成确认；CLI 负责校验 plan 的版本、hash 和有效期，并复查原规格和上下文。计划文件在评估前预留，失败回执不构成可执行计划。

### 观察已有部署

`models list/status/logs/wait` 继续读取已有部署。`wait_timeout` 只表示未在期限内确认就绪，不证明创建失败。先观察原资源，再决定后续动作，不盲目重发写入。

终端用户也可直接运行 `models`，按编号选择已有部署，再查看状态、最近日志或接入示例。
这条入口只读取信息；在非 TTY 或 `--no-input` 下运行裸 `models` 会回退执行 `models list`。
输出字段、目标变化检查及后续调优步骤见[任务指引](../contracts/cli-command-contract.zh-CN.md#部署和调优任务)。

<a id="spec-cross-cutting"></a>
## CLI 基本用法

### 安装和入口

运行时包元数据要求 Python `>=3.11`（可选的 `[dependency-groups].upstream` 测试组仍限定 `<3.13`）。实际验证的平台和安装组合见[发布清单](../release/mvp-release-checklist.zh-CN.md)。

```bash
pip install -e .
gpustackctl --version
```

开发时可以运行：

```bash
PYTHONPATH=src python3 -m gpustack_ctl --help
```

本项目只提供 `gpustackctl` 这个命令，不额外提供 `gsctl` 或 `gstackctl` 别名。

根帮助分别列出人工部署、Agent/CI、已有部署观察和接入信息入口。
子命令帮助先给示例，再列参数；`deploy plan`、`models update` 和 `models benchmark`
按工作流或字段用途分组。具体选择见[按工作流查看帮助](../contracts/cli-command-contract.zh-CN.md#按工作流查看帮助)。

常用目标可直接放在动作后，例如 `models status demo`、`access show demo` 和 `routes get 201`。
所有命令支持 `-o`；只有输入含义明确的命令提供 `-f`，日志中的 `-f` 表示 follow。
位置目标、短参数和另一种拼写的范围见[简短参数和明确目标](../contracts/cli-command-contract.zh-CN.md#简短参数和明确目标)。

语法错误显示出错命令的用法和对应的 `--help` 指引；机器输出的 `details.help_command` 提供同一帮助命令。
`access show --api-key-value-stdin` 仍是 `--api-key-stdin` 的另一种拼写。
`models snapshot create ROUTE --save-to PATH` 也接受位置 route 名称，身份核对和私有文件规则与 `--route ROUTE` 相同。

### 全局参数

```text
gpustackctl [GLOBAL OPTIONS] {configure,config,status,deploy,models,instances,capabilities,completion,access,routes,route-targets,model-providers,api-keys,clusters,workers,gpu-devices,backends} ...
```

| 参数 | 作用 |
| --- | --- |
| `--output {json,pretty,jsonl}`, `-o FORMAT` | 省略时 stdout TTY 为 pretty，重定向为 JSON；`jsonl` 用于 `--follow` 日志流与 `--watch` 列表流 |
| `--pretty` | `--output pretty` 的简写 |
| `--compact` | 单行无缩进 JSON；与 `--pretty` 或 `--output {pretty,jsonl}` 互斥 |
| `--no-input` | 在终端和伪终端中禁止提示，不授予写入或推理权限 |
| `--debug` | 在 unexpected error 中附加 traceback |
| `--jq PATH` | 从成功 JSON 中按点分字段名、`[idx]`、`[]`、`?`、`\|`、`//`、`length`、`keys`、`values`、`type`、`first`、`last`、`map(...)`、`select(...)` 投影取值；TTY 下默认切为 JSON 并兼容 `--pretty` |
| `--profile PROFILE` | 选择本地 profile |
| `--organization-id ID` | 发送可选的 GPUStack organization context |
| `--version` | 输出版本并退出 |

### 输入和输出

输入方式：

- argv：命令、selector、规划参数和输出模式。
- 环境变量：`GPUSTACK_URL`、`GPUSTACK_API_KEY`、`GPUSTACK_ORGANIZATION_ID` 和 `GPUSTACK_PROFILE`。
- 配置文件：URL、管理 key、organization 和默认 profile。默认路径为
  `~/.config/gpustackctl/config.toml`；如果系统设置了 `XDG_CONFIG_HOME`，
  CLI 会改用该目录。
- stdin：允许交互时的终端提示、`deploy apply --plan-file -`、`configure --api-key-stdin` 和 `access show --api-key-stdin`。configure 的密钥标准输入必须来自管道，文件输入另用 `--api-key-file`。

`api-keys`、`route-targets`、`workers`、`gpu-devices`、`routes`、`clusters`、`backends` 的
`list/get`，以及远端 `capabilities`、`access show`、`routes policy get`
通过 `--read-timeout` 共用一个跨分页读取时限（`gpu-devices get` 同时使用 `/v2/gpu-devices/{id}`
直接单对象查询，并在 HTTP 405 或 `DependencyError` 时回退分页扫描）；适用范围和 POSIX 限制见
[读取成本与总时限](../contracts/cli-command-contract.zh-CN.md#读取成本与总时限)。

普通命令根据 stdout 选择终端 pretty 或重定向 JSON（传入 `--jq PATH` 时自动切为 JSON，除非显式 `--pretty`）；自动化显式使用 `--no-input --output json`。普通写入的 `--yes`、安全配置输入、命名调整和生效目标来源见[命令与交互约定](../contracts/cli-command-contract.zh-CN.md)。输出结构为：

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

命令接收 argv、环境变量、配置文件或 stdin 输入；命令成功时，返回数据放在 `data` 中。
成功时重点查看 `data.candidates`、`data.plan_id`、`data.wait`、`data.analysis` 和
`data.snippets`。部署状态、风险、等待结果和进度分别放在对应的
`data` 子字段中。`warnings` 保存非阻断提示，`errors` 保存错误和诊断信息。Pretty
模式仅在交互终端且未设置 `NO_COLOR`、`TERM!=dumb` 时启用克制 ANSI 样式，表格按 CJK 显示宽度对齐并保护 `ID` 列不被截断，同时为 `config clear-key`/`delete`、`routes create`、`models runtime observe/verify`、`models restore-verify` 提供专用终端视图，不改变返回数据和退出码。语法解析错误对近似命令/选项提供纠错建议，并在误用 `--yes`/`--confirm` 时给出互指提示。`deploy` 的提示、审核信息和进度
显示在终端，命令最后再输出一份 JSON 或 pretty 结果。`deploy`、`deploy apply --wait`、
`models wait`、`models restart`、`models rollout apply`、`models restore-verify` 与
`models runtime verify` 支持 `--progress auto|plain|jsonl|quiet`（`--output json` 下默认 `quiet`）。Pretty 在可刷新的 TTY 中显示动态
进度，在其他环境追加节流文本；显式 `--progress jsonl` 向 stderr 输出进度事件，stdout
保留最终结果。等待期间不自动滚动原始日志。

### 退出码

| 退出码 | 常见错误码 | 处理方式 |
| --- | --- | --- |
| 0 | `success` | 读取 `data`，同时处理 warnings |
| 1 | `dependency_error`、`unexpected_error` | 检查本地或上游能力 |
| 2 | `argument_error`、`validation_error` | 修正命令参数或部署参数 |
| 3 | `config_error` | 修正 URL、key、organization 或 profile |
| 4 | `api_error`、`remote_unavailable`、`remote_access_denied` | 先检查远端状态，再决定是否重试 |
| 5 | `plan_invalid`、`plan_expired` | 重新生成、审核和确认 plan |
| 6 | `user_action_required`、`wait_timeout` | 根据诊断继续观察，或请求用户决定 |
| 130 | `interrupted` | 被未捕获的 `SIGINT` 中断；先检查远端状态再决定是否重试写入 |

### 凭据

- Profile 文件权限为 `0600`，MVP 仍然明文保存管理 key。
- 交互式配置优先使用隐藏输入，CI 使用环境变量。
- 已有 inference key 需要放入 snippet 时，优先使用 `access show --api-key-stdin`。
- `access create` 返回一次性的 raw inference key，调用方应安全保存。
- Plan 文件不包含管理 key 或 inference key。
- `--debug` 只用于受控排错，因为 traceback 可能包含敏感值。

<a id="spec-setup"></a>
## 配置

### `configure`

保存 GPUStack 服务根地址和管理 key：

```bash
gpustackctl configure \
  --profile dev \
  --url "$GPUSTACK_URL" \
  --api-key-file management.key \
  --organization-id 1 --no-input
```

人工调用缺少必需参数时，CLI 才在终端中询问。脚本和 CI 显式提供 URL 及凭据，并使用
`--no-input`。凭据优先从 `--api-key-file` 或管道中的 `--api-key-stdin` 读取；两者与
`--api-key` 互斥。文件权限和输入规则见[命令契约](../contracts/cli-command-contract.zh-CN.md)。

默认配置文件：

```text
~/.config/gpustackctl/config.toml
```

如果系统设置了 `XDG_CONFIG_HOME`，配置文件保存在
`$XDG_CONFIG_HOME/gpustackctl/config.toml`。普通用户通常不需要设置它。
保存后显示文件路径、profile、URL、organization 和 key 是否已设置，不显示 key 内容。参数
缺失返回 `argument_error`，配置无法使用返回 `config_error`。

### `config get`

```bash
gpustackctl --profile dev config get
```

使用可选的 `--profile` 和 `--organization-id` 查看当前生效的 URL、profile、默认 profile
和 key 是否已设置，不返回 key 内容。需要查看参数是否覆盖 profile 时，使用 `config list`。

URL 和 key 按环境变量、所选 profile 的顺序取值。organization id 按 `--organization-id`、
环境变量、所选 profile 的顺序取值。未传 `--profile` 时依次按 `GPUSTACK_PROFILE`、
`default_profile`、`default` 或唯一已有 profile 选择；多个 profile 无默认时返回 `config_error`。

### `config list` 与 `config delete`

```bash
gpustackctl config list
gpustackctl config delete NAME --yes
```

`config delete NAME --yes` 从本地 `config.toml` 移除指定 profile（不访问 Server，也不撤销远端密钥；若与显式 `--profile` 冲突则在参数阶段拒绝）。

终端中的 pretty 输出采用表格，每个已保存的 profile 占一行，列为 `NAME`、`DEFAULT`、`URL`、
`API_KEY` 和 `ORGANIZATION_ID`。`DEFAULT` 中的 `*` 标记默认 profile；`API_KEY` 用 `set` 或
`missing` 表示 key 是否已设置，不显示 key 内容。未设置的 URL 和 organization 显示为 `-`。

使用 `config get` 查看配置文件路径和生效值。`config list --output json` 保留配置文件信息、
默认 profile 和各 profile 的字段，其中 `api_key_set` 为布尔值。列表展示配置文件中保存的值；
命令行和环境变量覆盖后的生效值见 `config get`。

<a id="spec-discover"></a>
## 模型解析

### `models resolve`

输入 Worker 绝对路径时，CLI 返回 `local_path:<path>` 候选，不检查控制机文件，也不查询远程模型源。`deploy` 复用这条解析路径。可显式指定 `--sources local_path`；显式排除该来源或给它传相对路径会报错。精确匹配不代表 Worker 路径可用，仍以 Server 评估和部署结果为准。交互部署在审阅后选择动作 1 确认，自动化 `deploy apply` 仍要求 `--confirm`。

当上层 Agent 或终端用户没有提供完整 source 和 model id 时使用：

```bash
gpustackctl models resolve qwen3
```

默认顺序是 Catalog、Hugging Face、ModelScope。也可以限制来源：

```bash
gpustackctl models resolve "qwen3 8b" \
  --sources catalog,huggingface,modelscope
```

输出包含 `recommended_candidate_id` 和 `candidates[]`。candidate id 的格式是：

```text
source:<source-native-id>
```

返回值使用同一 JSON 格式。下面是字段示例，具体候选数量和 metadata 会随查询结果变化：

```json
{
  "ok": true,
  "summary": "Resolved 2 model candidate(s) for qwen3.",
  "data": {
    "query": "qwen3",
    "sources": ["catalog", "huggingface", "modelscope"],
    "recommended_candidate_id": null,
    "candidates": [
      {
        "candidate_id": "catalog:2",
        "source": "catalog",
        "display_name": "Qwen3-8B",
        "confidence": "medium",
        "reason": "catalog_name_search_match",
        "model_set_id": 2,
        "model_set_name": "Qwen3-8B",
        "metadata": {
          "match": {
            "query": "qwen3",
            "search_term": "qwen3",
            "model_set_id": 2,
            "model_set_name": "Qwen3-8B"
          }
        }
      },
      {
        "candidate_id": "huggingface:Qwen/Qwen3-8B",
        "source": "huggingface",
        "display_name": "Qwen/Qwen3-8B",
        "confidence": "medium",
        "reason": "remote_search_token_match",
        "model": "Qwen/Qwen3-8B",
        "revision": "abc123",
        "metadata": {
          "canonical_model_id": "Qwen/Qwen3-8B",
          "pipeline_tag": "text-generation",
          "tasks": ["text-generation"]
        }
      }
    ]
  },
  "warnings": [],
  "errors": [],
  "meta": {
    "command": "gpustackctl models resolve",
    "output": "json",
    "version": "0.1.0"
  }
}
```

`models resolve` 先查询 GPUStack Catalog。Catalog 没有 `high` 匹配时，CLI 再搜索 Hugging
Face 和 ModelScope。这个命令只查找候选模型，不会创建 model、route 或 API key。

`confidence` 表示候选模型与查询词的匹配程度，不表示模型质量、性能或能否部署。CLI 不会
调用 LLM，也不会计算概率。比较时会忽略首尾空格和大小写。Catalog 先搜索完整查询词；如果
查询词是 `owner/model`，还会搜索 `/` 后面的模型名。远程搜索也只用 `/` 后面的模型名做
关键词匹配。`reason` 记录本次匹配使用的规则：

匹配等级如下：

- `high`：Catalog 的 id/name 与查询词完全一致，或远程搜索返回了完全相同的模型 id。常见
  `reason` 是 `catalog_id_exact_match`、`catalog_name_exact_match` 和
  `remote_search_exact_match`。只有一个 `high` 候选时，CLI 才会把它作为默认候选。
- `medium`：Catalog 返回了相关结果但没有完全匹配，或远程结果包含查询词的全部关键词。
  常见 `reason` 是 `catalog_name_search_match` 和 `remote_search_token_match`。候选仍需
  用户选择。
- `low`：远程模型源能够读取用户提供的完整模型 id，但没有搜索匹配证据，或只匹配了部分
  关键词。常见 `reason` 是 `remote_exact_id_probe` 和 `remote_search_partial_match`。
  证据不足，不能作为默认候选。

这三个等级只用于排列候选和设置默认选项，不代表模型质量，也不代表模型一定能部署。
`deploy plan` 向 Server 请求评估选定集群中的准确规格，不在本地裁决模型兼容性或资源是否足够。

下面两个规则容易混淆：

- CLI 直接用完整模型 id 查询远程模型源时，成功只表示这个 id 存在且可以读取。因为没有
  搜索结果可以对比，所以 `reason=remote_exact_id_probe` 的候选固定为 `low`。
- 远程模糊搜索会按空格、`/` 和 `-` 拆分关键词。结果包含全部关键词时是 `medium`，只包含
  部分关键词时是 `low`，一个关键词都不匹配时不会返回该结果。

`recommended_candidate_id` 只有在恰好找到一个 `high` 候选时才有值。没有 `high` 候选或有
多个 `high` 候选时，它是 `null`。`medium` 和 `low` 候选必须由用户选择。这个字段只是默认
选择提示，不会自动创建模型或路由。

每个候选至少包含 `candidate_id`、`source`、`display_name`、`confidence` 和 `reason`。找不到
候选仍然是一次成功查询，返回 `ok: true` 和空的 `data.candidates`。某个远程模型源查询失败
时，失败原因写入 `warnings`，其他来源的结果仍会返回。

`models resolve` 不理解自然语言，也不调用 LLM。它只根据查询词读取 Catalog、Hugging Face
和 ModelScope 并返回 JSON。上层 Agent 负责把“部署 qwen3”转换为命令、展示候选并取得确认。
不使用 Agent 时，用户可以直接运行 `models resolve`，也可以用 `deploy` 完成选择。

确认候选后，把完整 `candidate_id` 交给后续命令：

```bash
gpustackctl models inspect \
  --candidate-id modelscope:Qwen/Qwen3-8B

gpustackctl clusters list
gpustackctl deploy plan \
  --candidate-id modelscope:Qwen/Qwen3-8B \
  --cluster-id 1 --backend vllm --save-to plan.json
# 将集群、模型和后端换成获准目标；审阅计划，有 blockers 时停止。
gpustackctl deploy apply --plan-file plan.json --confirm --wait \
  --result-file receipt.json --no-input
```

### `models inspect`

按需读取精确引用的来源信息，不进行关键词搜索。用户已经知道准确模型引用时，可以直接请求 Server 评估并生成部署计划，无需先完成 `inspect`：

```bash
gpustackctl models inspect \
  --candidate-id huggingface:Qwen/Qwen3-8B

gpustackctl models inspect --include-source-response \
  --candidate-id modelscope:Qwen/Qwen3-8B

gpustackctl models inspect \
  --candidate-id catalog:2

gpustackctl models inspect \
  --local-path /models/Qwen3-8B

gpustackctl models inspect \
  --local-path /models/Qwen3-8B \
  --probe-remote
```

使用一个精确的 `candidate_id` 或 worker 可见的绝对路径，二者只能选一个。命令只检查模型
引用，不搜索模型，也不创建资源。返回模型来源、版本和可取得的元数据，例如：

```json
{
  "ok": true,
  "summary": "Inspected model reference huggingface:Qwen/Qwen3-8B.",
  "data": {
    "candidate_id": "huggingface:Qwen/Qwen3-8B",
    "reference_kind": "model",
    "source": "huggingface",
    "model_id": "Qwen/Qwen3-8B",
    "revision": null,
    "gated": false,
    "license": "apache-2.0",
    "tasks": ["text-generation"],
    "architectures": ["Qwen3ForCausalLM"],
    "dtypes": ["BF16"],
    "context_window": 32768,
    "weight_bytes": null,
    "missing_evidence": ["revision", "weight_bytes"]
  },
  "warnings": [],
  "errors": []
}
```

远端来源响应最多读取 8,000,000 字节，超限或包含重复 JSON 键、非有限数值、无效编码时拒绝；不会下载权重或执行模型仓库代码。网络 timeout 仍是来源请求的 I/O 约束，不宣称整个 inspect 有跨平台硬总时限。来源鉴权、镜像端点与真实可达性按各环境验证。

`data.inspection` 标明信息范围：`basis` 区分来源 API、Server Catalog 与控制机元数据；`observed_at` 是 CLI 组装观察结果的时间，不是来源内容更新时间。`deployment_evaluated=false`、`runtime_verified=false` 表示此命令没有执行目标部署评估或运行验收。JSON 和 pretty 都显示这一边界。

`field_semantics` 解释容易误读的字段：`backend_candidates` 和 `quantizations` 是来源声明或文本提示；`weight_bytes` 只合计返回清单中的权重文件大小，可能包含多个变体，不证明所需分片齐全或显存需求；`context_window` 只保留根配置与 `text_config` 中无冲突的正整数声明，不使用视觉配置、任意嵌套字段或 RoPE 公式推算运行容量。缺失、无效或冲突时保持未知。

`revision` 只使用来源返回的版本，不能用请求分支补造已观察版本，更不代表部署锁定。HF 的 `gated=auto/manual` 规范化为 `true`，仅说明仓库有访问审批，不证明 Server 凭据已获准。客户端与 Server 的网络、鉴权和缓存条件相互独立，客户端 inspect 失败既不授权绕过 Server 评估，也不能否决 Server 的有效评估。

`candidate_id` 可以原样传给 `deploy plan`。`missing_evidence` 表示模型源没有提供相应信息，
不是检查失败。`local_path` 必须是绝对路径，并且对 GPUStack worker 可见；检查 Catalog
引用时需要 GPUStack 配置。

`--probe-remote` 是显式的只读远端检查。它查询 `/v2/model-files`，在
`data.path_evidence` 中分别返回 `management_host`、`server` 和 `workers` 状态。管理机存在
路径不代表 server 或 Worker 可见；只有精确路径被服务端列出且状态为 ready 时，Worker 可见性
才报告 `supported`，否则保留 `unknown` 或权限/端点错误，并给出继续检查步骤。

对精确的 Hugging Face 或 ModelScope 引用，加上 `--include-source-response` 后，
`data.source_response` 会保留来源接口的完整响应，只会递归移除凭据类字段和 `env`。默认
profile 保持紧凑，供模型选择与信息展示，不作为部署计划的必要输入。关键词搜索仍使用来源提供的轻量结果；
需要逐字段核对时，应对确认过的候选运行带该选项的精确检查。Catalog 和 `local_path`
不提供来源响应；传入该选项会返回 `validation_error`，不会静默忽略，也不会返回文件系统记录。

`models resolve` 的远程候选在 `metadata` 中使用同一份公开 profile，包含已有证据的
source URL、revision、架构、任务、参数量、权重大小、dtype 和 context window 等字段，
不包含来源的 `raw` 原始响应。关键词搜索只读取轻量结果，缺失字段会列在
`missing_evidence`；需要更多信息时，按需运行 `models inspect` 或用
`--include-source-response` 核对可取得的来源响应。来源文本仍可能不准确或包含敏感信息，字段脱敏不等于任意自由文本已完成安全审计。

### `models files`

```bash
gpustackctl models files [--ready-only] [--search TEXT] [--worker-id ID] [--limit N]
```

这是只读的 GPUStack 模型文件清单命令，查询 `/v2/model-files` 并返回服务端记录中的
`path`、状态、来源、Worker 和下载信息。将返回的绝对路径显式传给
`deploy plan --source local_path --model PATH`；CLI 不会自动选择路径或隐式创建部署。
`--ready-only` 只保留状态为 ready 的记录，`--limit` 只限制返回数量。

每个条目保留原有路径、Worker、集群和下载状态，并补充 `referenced_by` 与 `reference_status`。
引用计数只涉及可见模型；模型清单不可读、路径或 Worker 身份不足时，`reference_status=unknown`，
`referenced_model_count`、`active_reference_count` 为 null，文件记录仍可返回。本地路径只在路径与
Worker 选择相符时关联。`matching_count` 是过滤后、截断前的数量，`truncated` 标记返回列表是否截断。
`data.disk_use.scope=returned_records_only`，大小只汇总返回的记录，并单列 `unknown_reference_bytes`。
这些值不是文件系统占用或可回收空间，也不构成删除授权。
GPUStack 2.3.0 的 `ModelFilePublic` 声明了 `worker_id`，未声明 `worker_name`。
CLI 不补查 Worker 身份；本地路径匹配但身份不足时保持 unknown。

### `models list`

不知道已有部署的 id、name 或 route 时，先调用：

```bash
gpustackctl models list \
  [--search TEXT] [--state ready|not_ready|stopped] [--cluster-id ID] \
  [--backend NAME] [--limit N]
```

可以按搜索词、状态、cluster、backend 和数量限制筛选。每个列表项包含部署名称、状态、副本
数、backend 和 cluster，例如：

```json
{
  "ok": true,
  "summary": "Listed 1 deployed model(s).",
  "data": {
    "models": [
      {
        "id": 26,
        "name": "qwen3.8",
        "state": "ready",
        "source": "huggingface",
        "replicas": 1,
        "ready_replicas": 1,
        "backend": "vLLM",
        "cluster_id": 1
      }
    ],
    "count": 1,
    "filters": {
      "search": null,
      "state": "ready",
      "cluster_id": null,
      "backend": null,
      "limit": null
    }
  },
  "warnings": [],
  "errors": []
}
```

`data.models` 保留 GPUStack API 返回的完整模型字段，并补充 CLI 推导的 `state`；凭据类
字段和 `env` 会被移除。`data.count` 是数量，`data.filters` 是实际使用的筛选条件。
没有匹配项时返回空数组，不是错误。`--state` 只接受 `ready`、`not_ready` 和 `stopped`；
`running` 是 instance 状态，不能用于这里的筛选。`--limit` 和 `--cluster-id` 必须大于 0。
这是只读命令；选定模型后，用 `models status` 查看 route 和 instance 详情。
`models status` 的 `model`、`instances[]` 和 `routes[].targets[]` 也保留对应 API
记录的安全字段，补充 CLI 规范化字段，并移除凭据类字段和 `env`。`--id`、`--name` 和
`--route` 在解析 selector 后都会经过同一个 raw-JSON-first 读取流程。其他生命周期命令
继续使用有界的 model、instance 和 route-target 字段，不继承 status 的完整记录。

<a id="spec-deploy"></a>
## 部署

先按任务选择工作流，再填写对应参数：

- 在终端部署新模型：运行 `deploy`，输入模型引用或 `@PATH` 私有原生规格路径，再审阅计划并确认。目标不明确时补充选择；也可用 `--model QUERY` 和 `--cluster-id ID` 提前提供输入。
- 需要高级设置：`deploy --spec-file FILE` 使用同一审阅和执行流程。后端版本、引擎参数和 Worker/GPU 选择器写入私有规格。自动化仍用 `deploy plan` 保存计划，审阅后执行 `deploy apply --confirm`。
- 修改已有模型：用 `deploy plan --model-id ID --change-file FILE` 保存变更计划，审阅后执行。修改内容写入变更对象，不混用新部署参数。
- 只查可行性：用 `deploy evaluate --body-file FILE` 请求评估。评估报告不能作为部署计划执行。

交互部署直接使用 `deploy`，旧 `launch` 子命令移除。分步命令按 `plan`、`apply`、`evaluate` 排列。Plan 帮助分别提供计划与执行文件路径相匹配的示例。Apply 帮助按已审阅计划、执行与回执、可选就绪等待分组。Deploy、plan 和 apply 的用法摘要以 `[OPTIONS]` 表示选项，后文仍列出完整参数。

交互部署要求 TTY，并在 `--no-input` 或非 TTY 下于连接前停止。只有一个可见集群时直接使用；
只有一个高置信度候选或候选模型引用与输入准确相同时，直接进入审阅。模糊匹配和多个候选仍需选择，
推荐标记不能代替消除歧义。多项 Catalog 规格可在同一交互中选择。最终仍需确认，回车默认取消。
分步子命令拒绝放在名称前的交互参数，避免静默忽略输入。迁移及保留的保障见
[ADR-0021](../adr/0021-single-interactive-deployment-entry.md)。

新部署的 `--replicas` 至少为 1；停止已有模型使用 `models stop MODEL --yes`。

### `capabilities`

```bash
gpustackctl capabilities [--model <exact-reference> --source <source>] [--cluster-id <id> | --cluster-name <name>]
gpustackctl capabilities --local
gpustackctl capabilities --resource models --operation update [--field <exact-top-level-name>]
```

`--local` 不加载连接设置或建立客户端，在
`data.environment.capabilities.cli.commands` 列出命令、说明和帮助入口。
受限命令保留 `execution_restriction`；Server、permissions 和 runtime 保持 unknown。
`cli.features_scope=summary` 标明简短功能列表的粒度。

`--resource models --operation update` 只查询 OpenAPI。`--field` 按准确的顶层请求字段名
筛选，保留嵌套 schema 和描述。结果沿用 `server.model_update_fields` 结构，并保留
观察时间、Server 版本和 schema 证据。请求未声明字段时为 unknown，
原因为 `model_update_field_not_declared`；schema 无法解析时保持 unknown，权限拒绝保留
forbidden。字段声明不证明写权限或运行中生效。

这两种模式不能互相混用，也不能附加资源筛选。模式参数不完整或冲突时，在加载配置前
返回 `argument_error` 和 `reason=capability_query_conflict`。
命令和稀疏输入示例见[命令契约](../contracts/cli-command-contract.zh-CN.md#查找命令和请求字段)。

未选择这些选项时保留原有行为：
`capabilities` 只读取 inventory、OpenAPI 和已暴露的 backend 配置，返回带
`observed_at`、`scope`、版本、证据和适用范围的结构化结果。每项能力使用
`supported`、`unsupported`、`forbidden` 或 `unknown`，分别表达支持、端点缺失、权限拒绝
和无法确认；权限或查询错误不得被转换成空资源。结果覆盖 model source、backend 参数证据、
GPU 类型与显存，以及 route、scale、update 和 scoped-key 能力。OpenAPI schema 只说明服务端
字段和路径存在，不证明特定 backend 接受参数。探测过程不创建、修改或删除 GPUStack 资源，
`data.write_probe.performed` 固定为 `false`。

`data.environment.capabilities.cli.api_surface.execution_restrictions` 记录 CLI 本地禁止执行的命令存根；当前为空对象 `{}`（`0` 个本地阻塞存根，已排除的操作直接从 CLI 移除，不以阻塞存根注册）。`data.environment.capabilities.cli.api_surface.release_certification` 保持 `status=unknown`，原因是 `reason=not_assessed_by_capabilities`：能力查询不认证 CLI/Server 发布组合。排除边界见[命令契约](../contracts/cli-command-contract.zh-CN.md)。

更新模型前，可读取 `data.environment.capabilities.server.model_update_fields`。
`details.path` 和 `details.method` 标明实际请求契约；`details.fields` 按字段名称列出
`name`、`schema`、`cli_flag` 和 `patch`。`schema` 解析本地引用，保留类型、枚举和约束，
省略默认值和示例；`cli_flag` 是已有显式选项，`null` 表示没有该选项。
`patch=true` 表示字段已声明且未被 CLI 禁止，不证明当前身份有写权限。
`details.write_permission` 和 `details.runtime` 保持 `unknown`。请求 schema 无法解析时，
该能力为 `unknown`；不能用响应字段补出可写参数。规划与恢复支持见[支持矩阵](../contracts/upstream-support-matrix.zh-CN.md#schema-适配范围)。

`--model` 必须是准确引用；本地路径使用 `--source local_path`，管理机上的文件存在只是一条
本地证据，不能证明目标 Worker 已挂载。没有足够证据时保留 `unknown`。

### `deploy plan`

通过 `--name` 或规格文件提供的显式空字符串、纯空白名称会在请求前拒绝。省略名称时，CLI 从准确模型引用生成名称，并将它放入待审阅请求。

新部署固定一个正整数 `--cluster-id` 和一份准确规格。使用完整 `--candidate-id`，或 `--source huggingface|modelscope|local_path --model ...`。Catalog 使用 `--candidate-id catalog:ID` 或 `--source catalog --model-set-id ID`；可选名字用于核对。多项规格通过 `--catalog-spec-index` 明确选择，不按品牌、mode 或参数数目排名。

```bash
gpustackctl deploy plan --source local_path --model /models/demo \
  --cluster-id 1 --backend vllm --save-to plan.json --output json
```

高级输入使用私有 `--spec-file`，包含一份原生 ModelSpec，不与模型引用和配置覆盖参数混用。`--name` 固定模型和 route 名称，`--replicas` 为正整数。`--distributed-across-workers` 和 `--placement-strategy` 的 auto 保持未指定，默认项来自 Server 建议；不在 CLI 内按 Worker/GPU 数量推断。未解决 backend 则阻塞。

CLI 通过同一个 `deploy evaluate` 实现取得结果，默认有界等待 60 秒。plan 不创建资源，但会发主动评估 POST，可能产生元数据、路径、计算和缓存活动。控制机是否能访问 local_path 不再影响新计划；路径适配由 Server 评估。`models inspect` 仍可以独立展示本地信息。

首版新部署计划使用 `plan_kind=deployment`、`plan_version: 1`。`evaluation.request/result` 分别记录原请求与 Server 评估，`default_changes` 展示建议差异，`reviewed_spec` 是唯一待执行配置，`cluster` 和 `environment` 绑定目标。`status=ready` 表示可以交给用户确认，不表示模型就绪或业务风险低；`blockers` 非空或 `status=blocked` 时拒绝执行。计划没有推荐、备选、排名或风险评分结构。

Plan/Apply 用于分阶段审阅和执行，不是 Server 强制协议，也不承担资源预留、持续对账或审批签名。TTY launch 在同一进程内复用这套能力；查询和普通运维不要求先保存计划。内容 hash 用于完整性与关联，不能证明用户已授权。

显式模型、backend、版本、selector、副本或参数被 Server 建议改变时，原输入保留，计划阻塞。完整否定评估可得到 `ok=true`、`status=blocked`；传输、权限、畸形响应等失败不能降级成本地判断。Server 计算时间和缓存年龄未知就保持未知；评估不是资源预留或每个副本的放置保证。

`backend_parameters`、`backend_version`、`speculative_config` 按受审查的原生字段保留，
不通过旧 SDK 丢弃字段或填默认值。环境变量名称开放，值需为单行字符串，名称不能含 `=`、
换行或 NUL。模型和角色环境值共用结构检查，不按后端名称或变量名称设置取值名单。
凭据输入、非空 `run_command` 或脱敏 raw spec 不供执行。评估省略不安全的环境项，
在 `env_omitted_fields` 列出名称，计划仍因这些省略而阻塞。
Catalog `mode/quantization` 是描述字段，不进入 ModelCreate；非空 `gpu_filters` 以
`evaluation_only_placement` 阻塞。

`--save-to` 在评估前预留 `0600` 不可覆盖文件，成功和失败均有回执。已有文件不可覆盖。成功 envelope 与原生计划都可交给 apply，失败报告不能。

省略 `--save-to` 时，计划保存到[命令契约](../contracts/cli-command-contract.zh-CN.md)说明的默认私有目录。新部署和已有模型修改计划都在 `meta.plan_file` 报告保存文件的绝对路径，pretty 输出也显示该路径。路径不进入 `data` 中计划的哈希。默认目录无法创建或无法设置私有权限时，返回 `config_error`，详情包含 `reason=state_directory_unavailable` 和受影响路径。

部署配置的公开显示遵循[URL 投影约定](../contracts/cli-command-contract.zh-CN.md)。
`meta.configuration_values_projected=true` 表示成功或失败输出中的配置值已收窄或省略；`meta.plan_file`
指向的私有计划保留可执行原值。评估省略字段时仍阻断计划，公开投影不提供替代执行值。

### `deploy apply`

```bash
gpustackctl deploy apply --plan-file plan.json --confirm --wait --result-file apply.json
cat plan.json | gpustackctl deploy apply --plan-file - --confirm --wait
```

`--plan-file PATH`、`--plan-file -`、`--plan-json JSON` 选一，并要求 `--confirm`。不提供 `--selection`。旧内部格式需要重新生成；即使旧文件写着 v1，也必须满足现行结构与 Server 证据关联检查，不能只改版本号使用。已有模型修改和恢复的独立契约保持原约定。

三种输入共用严格 JSON 语法，最多 8,000,000 字节；重复键、非有限数值、无效编码和过深结构在请求前拒绝。文件读取只接受普通文件，不跟随符号链接，也不等待 FIFO 写入者。Apply 保留普通文件模式兼容性；核验命令的私有文件要求不变。保存入口仍建议使用 `--save-to`／`--result-file`。

CLI 核对结构、id/hash、有效期、Server URL、组织选择、集群与模型身份，以及评估和审阅规格的关联。随后向同一 Server 重新评估 `reviewed_spec`。否定、未知或建议变化均在创建前停止，不会静默 replan，也不会转到本地兼容性规则。

新部署计划还用 `backend_dependency` 绑定可见后端和所选版本配置。apply 在 model POST
前复查依赖，变化或不可观察时停止。旧计划缺少这组证据时需重新生成；摘要范围和限制见
[ADR-0026](../adr/0026-bind-deployment-backend-dependencies.md)。
`image_identity=digest_unknown` 不表示已取得运行镜像摘要。

依赖比较排除模型或角色显式环境已覆盖的 `default_env` 项，其他默认项和未知新增依赖继续
参与比较。角色环境为 null 或未提供时继承模型环境，显式映射则整体替换模型环境。
评估接受 2.3.0 的 `gpu_type_selector` 和 `scaling_schedule`，复用已有结构检查并原样发送；
集群支持和调度可行性由 Server 判断。

parser 和 cache dtype 的字符串取值开放，CLI 检查参数结构并保留原值，由引擎判断支持情况。
不透明的 allocator 配置也按单行原值保存。公开记录和结构化错误省略含凭据的
`injected_backend_parameters`。诊断区分主机 RAM、设备内存和来源未知的内存压力，
分别使用 `host_ram_exhausted`、`insufficient_vram`、`memory_pressure_unknown`。

评估结束后，CLI 在发出创建请求前再次检查有效期。名称唯一性由 Server 按所属主体判断；其他可见组织的同名模型不构成客户端否决依据。计划已经到期时返回 `plan_expired`，保留已完成评估，不发送创建请求。创建后的路由观察遇到 Ctrl-C 时，即使未指定 `--wait`，也返回已接受的创建和模型身份，并在结果文件中保留评估与交接事实。

复查通过后只创建一次模型，使用审阅规格，附加选定 cluster、同名 route 开关和 CLI 回执 metadata。Server 明确拒绝时保留失败；响应丢失时保留未知，不自动重发。成功响应取得 model ID 后，执行一次最长 10 秒的详情回查，核对显式持久化字段、ID 以及已观察的目标 owner。GPU selector 等结构化对象允许 Server 补充未指定的默认属性，LoRA 名称按已验证的响应表示核对；不逐字比较整个响应。

`verification.configuration=matched` 只证明这次回查匹配，`verification.runtime=not_checked` 保留运行核验边界。字段不同为 `mismatched`，缺失或回查失败为 `unknown`，命令返回 `deployment_configuration_unverified`，同时保留 `request_outcome=succeeded`、model ID、已完成评估和私有回执。不会自动撤销或重建。后续等待或路由观察失败，也保留已完成的配置核验。

`--wait-timeout` 默认 300 秒，`--wait-interval` 默认 2 秒且大于 0。它们不包括评估时限。`wait.completed=true` 需要 model 和 route 同时有就绪证据；`wait_timeout` 返回 `data.progress` 或错误详情中的进度与诊断，完整日志另行调用 `models logs`。JSON 模式保持一个完整结果，`--progress jsonl` 的过程事件写 stderr。

路由证据限定于同一个 model 和 route ID；未提供 ID 时，首次唯一匹配预期名称后锁定 ID。其他路由或模型的 ready targets 不计入结果。身份存在歧义或只能取得路由摘要时，等待不能成功。观察字段见[就绪契约](../contracts/cli-command-contract.zh-CN.md)。

按名称或 ID 等待已有部署时，优先采用实际观察到的同名路由；没有同名路由时采用唯一且明确关联的路由。
后续检查固定其 ID。多个候选保留歧义，调用方需显式提供 `--route`，规则见[命令约定](../contracts/cli-command-contract.zh-CN.md#用名称区分实际动作)。

诊断区分 `model_files_downloading`、`runner_image_pull_failed`、`runtime_bind_address_unavailable`、`distributed_store_unreachable`、`runtime_label_invalid`、`runtime_readiness_not_reported`。Server 的 `No suitable workers` 产生 `readiness_blocked` 和 `scheduler_no_suitable_workers` 证据；`resource_remediation` 仅展示实例 claims 与人工 stop/restore/replan 指引，不计算“停谁就够”，也不承诺显存已释放。未知或不支持的结果停止，不自动重试 apply。

新部署没有隐式路由改名或补偿删除。普通路由管理仍是独立命令。正常部署保留已创建资源，验收只清理自己明确创建的资源。

### `deploy`

`gpustackctl deploy --model qwen3 --cluster-id 1 --backend vllm` 复用同一准备和执行路径。TTY 用户选择 candidate 后查看 Server 结果和准确规格，菜单为 apply、请求一次新评估、cancel；没有偏好排名或隐式 fallback。非 TTY 返回 `user_action_required`，不评估、不创建。

终端明确标出未知的 Server 计算时间和缓存年龄；请求时间不证明结果新鲜，重新评估仍可能使用 Server 缓存。`--result-file PATH` 在请求前预留私有回执文件，保存成功、取消或失败时已知的证据。运行核验和恢复核验也支持此输出选项。文件保存失败的处理与受控 smoke 响应诊断见[命令交互契约](../contracts/cli-command-contract.zh-CN.md)。

launch 不创建 API key，成功后输出独立 `access create --route <ready-route-name>` 命令。详细交互、字段和失败处理见 [部署执行契约](../../skills/gpustack-model-ops/references/deployment.md)；单次评估接口见 [模型评估](model-evaluation.zh-CN.md)。实现依据为 [ADR-0017](../adr/0017-server-authoritative-deployment-evaluation.md)，本地回归不替代新产物的真实服务与 Agent 验收。

<a id="spec-observe"></a>
## 状态和日志

状态、日志和 wait 命令使用同一套 selector：

```text
DEPLOYMENT_NAME | --id MODEL_ID | --name DEPLOYMENT_NAME | --route ROUTE_NAME
```

### `models wait`

按 ID 或名称发现多个候选路由且无法唯一选择时，立即返回 `user_action_required`、
`reason=route_target_identity_ambiguous` 和候选路由，不将它伪装成就绪超时。
restart 在写入前做相同检查。写入已接受但就绪观察失败时，仍保留
`request_outcome=succeeded`；不能因此重复重启。

```bash
gpustackctl models wait \
  --route qwen-qwen3-8b \
  --wait-timeout 300 \
  --wait-interval 2
```

`models wait` 用来等待已有模型就绪，不会创建或修改资源。

使用一个 selector 定位模型：`--id`、`--name` 或 `--route`，三选一。`--wait-timeout` 默认
300 秒，设为 `0` 表示只检查一次。`--wait-interval` 默认 2 秒，必须大于 0。

返回结果中：

- `model`：当前副本数和 ready 副本数。
- `route`：可用 target 数量。
- `wait`：是否完成以及检查次数。
- `progress`：每次检查时看到的阶段。
- `state`、`phase`、`reason`：供 Agent 判断当前观察结论和阶段；`reason` 可能为 null。
- `evidence`：模型、实例、route target 和 wait 的结构化证据；证据未观察到时保留 unknown。
- `identity`：model、instance、route、cluster、组织上下文和配置摘要，用于后续 status、logs 和 wait 关联。
- `next_actions`：可执行的只读观察命令；它们不代表 CLI 已获得写入授权。

观察契约把资源生命周期 `state`、本次操作 `phase` 和诊断 `reason` 分开。
`identity` 包含 model、instance、route、cluster 标识、规范化的 `server_url`、有效的
`organization_id`；如果命令指定了组织上下文，还会保留 `requested_organization_id`。
其中 `configuration_revision` 是带版本的共享配置投影，包含 `hash`、规范化的
`configuration`、`missing_fields` 和 `complete`。hash 只覆盖当前可用的规范配置；ready
计数、时间戳、未返回字段和脱敏字段不会改变 hash，hash 也不能证明授权或被省略字段相等。
带资源身份的错误同样保留服务地址和组织上下文。

model 和 route 都 ready 时返回 `ok=true`。等待超时返回 `wait_timeout`，按 Ctrl-C 中断
返回 `user_action_required`，模型已停止返回 `validation_error`。如果 instance 状态信息包含
`No suitable workers`，立即返回 `user_action_required` 和 `reason=readiness_blocked`，不会等满
整个 timeout。如果 model 能提供 cluster 和 source identity，错误详情还会包含当前资源状态下的只读
`resource_remediation`，列出可人工停止的运行中 model 以及新的 plan 命令；CLI 不会自动停止或重新
生成 plan。

### `models status`

```bash
gpustackctl models status \
  --route qwen-qwen3-8b \
  --pretty
```

使用 `--id`、`--name` 或 `--route` 其中一个参数定位部署。返回：

- `model`：副本总数、ready 副本数和 `created_at`/`updated_at` 时间戳。
- `instances`：每个实例的状态。
- `routes`：route target 是否可用。
- `recent_issues`：最近的异常。
- `lifecycle_state`：整体状态，例如 `ready`、`degraded`、`error`、`stopped` 或 `not_ready`。
- `state`、`phase`、`reason`、`evidence`、`identity` 和 `next_actions`：供 Skill 使用的稳定观察契约。

副本数为 0 时是 `stopped`，全部副本 ready 时是 `ready`，有错误时是 `error`，部分 ready
时是 `degraded`，其余情况是 `not_ready`。如果 route target 查询失败，`evidence` 会标记
route 观察未知，不能把空 targets 当成已确认没有 route。

### `models logs`

```bash
gpustackctl models logs \
  --route qwen-qwen3-8b \
  --tail 200 \
  --pretty
```

使用一个 selector 定位部署，也可以补充 `--instance-id`、`--worker-id`、`--container`、
`--tail`、`--previous`、`--grep` 和 `--grep-context`。

`--grep` 只保留匹配正则的行，`--grep-context N` 附带前后各 N 行。过滤在已取得的
日志样本上执行，不追加请求，因此 `data.log_filter.matched_line_count` 为零只表示该样本
没有匹配，不表示日志里不存在该行为。`--grep` 不能与 `--follow` 组合。返回：

- `selection`：实际读取的 instance、worker 和 container。
- `logs`：原始日志。
- `analysis`：根据固定规则匹配出的原因、证据和建议，不是 LLM 生成的结论。
- `state`、`phase`、`reason`、`evidence` 和 `identity`：把日志观察与对应部署身份关联。

只有多个实例无法区分时，才需要补充 `--instance-id`。分布式实例还可以继续指定 worker：

```bash
gpustackctl models logs \
  --route qwen-qwen3-8b \
  --instance-id 202 \
  --worker-id 17 \
  --container main \
  --previous
```

`models logs` 和 `models wait` 超时诊断使用同一套日志分类规则。超时诊断保留最多
200 行、64 KiB 的日志尾部；pretty 失败诊断最多展示 50 行、16 KiB。

持续日志使用 `models logs --id ID --follow --pretty`，Agent 使用
`models logs --id ID --follow --output jsonl`。日志跟踪固定到选中的实例，最多自动重连
3 次；实例消失后结束，不自动切换。`--follow` 与 `--output json` 或 `--previous`
不兼容；`--output jsonl` 用于 `--follow` 日志跟踪与 `--watch` 列表流，向 stdout 输出事件，不追加单份最终结果。

### `models smoke`

```bash
gpustackctl models smoke \
  --route ROUTE \
  [--prompt TEXT] [--max-tokens N] [--timeout SECONDS] [--stream] \
  [--api-key-stdin | --api-key-file PATH]
```

该命令先只读确认 route-visible model name 和至少一个 ready target，再发送一次有界的文本
生成请求。默认 prompt 为 `Reply with OK.`，默认最多生成 32 个 token，默认超时 30 秒，
`--max-tokens` 最大为 256。route identity 或 ready 状态未知、没有 ready target 时不会发送
推理请求。

如果 route 列表没有返回 `effective_name`，CLI 会读取同一 route 的可见消费记录，并核对
route ID、owner 和名称，再使用其中的模型名。消费记录不可用时，才按组织 owner 推导：
先查 `/v2/users/me/organizations`，不可用或未命中时再查 `/v2/organizations/{id}`
（个人路由与平台路由保持无前缀，非平台组织使用 `org/route`）。消费记录矛盾返回 `consumption_identity_mismatch`，停止回退与推理。
owner 响应必须包含与请求相同的整数 ID；矛盾返回 `owner_principal_identity_mismatch`，不尝试另一种 owner。
名称无法核实或 `org/route` 前缀不匹配时停止请求。`access create` 和 `models benchmark` 共用这套名称校验。

凭据只能来自受限 inference key：标准输入、受保护文件或
`GPUSTACK_INFERENCE_API_KEY`。不会使用管理用的 `GPUSTACK_API_KEY` 兜底，也不会隐式创建
key。原始 key 不进入 stdout、错误、debug 或结果；smoke 不修改部署配置。

只有收到完整文本和非空完成原因才判定成功。HTTP 200、首个流式片段或非空错误页都不足以
判定成功。结果包含 `smoke_success`、`request_count`、route/model identity、
`http_status`、`finish_reason`、耗时和请求限制。鉴权失败、route 错误、超时、空流、流式
中断和不完整响应返回稳定失败或需要用户处理的原因。客户端中断不等于远端请求已经取消。

`--timeout` 包含 route 预检、建立连接、读取完整响应和清理。默认 JSON 与 SSE 响应预算为
2,000,000 字节，SSE 单行为 262,144 字节。smoke 与 benchmark 的
`--max-response-bytes N` 可将两项额度都设为正整数 N，CLI 不另设固定最大值。
预算包含 SSE 协议开销与思考内容。benchmark 的 `load`、smoke 的 `request_limits`、
trials 顶层的 `response_limits` 记录实际 `max_response_bytes` 和 `max_line_bytes`。
超额返回 `inference_response_too_large`，保留数值并用 `limit_kind=response_bytes` 或
`sse_line_bytes` 区分预算；关闭响应且不自动重试。请求要求 identity 编码；服务端仍返回
压缩内容时明确拒绝，避免解压后才检查大小。

### `models benchmark`

`benchmark_success` 表示计划中的测量和预热是否全部成功；`run_status` 区分 `succeeded`、
`partial`、`failed`、`aborted`。鉴权失败、清理失败或测量全部失败返回退出码 4；用户中断或整轮
超时返回 6。已经采集的报告保留在 `data`；指定 `--result-file` 时先保存，再返回非零退出码。
正常完成但部分样本失败时，默认返回 0 并警告；`--require-success` 将任意样本失败变成失败门禁。
这是对旧版“生成报告一律退出 0”的修正，脚本应同时读取报告状态。

用户提供固定 prompt 文件，CLI 对 ready route 执行有界负载，并返回逐请求结果及汇总指标：

```bash
gpustackctl models benchmark --route ROUTE --prompts-file prompts.txt \
  --iterations 2 --concurrency 2 --warmup 1 --max-tokens 32 \
  --timeout 30 --max-duration 300 --result-file run.json
```

UTF-8 文件每个非空行作为一个 prompt，去除首尾空白。`iterations` 表示重复整个数据集的
次数；预热按顺序运行，不计入测量指标。请求固定 `temperature=0`，使用 SSE 并请求 usage。
包含预热在内最多 1000 个请求；并发范围为 1-32，预热为 0-100。
`--max-tokens` 接受任意正整数并原样发送，默认值为 32；CLI 不另设固定输出 token 上限，
Server 和引擎保留各自的限制。请求超时和总时限必须为有限正数，最大 3600 秒。
凭据入口沿用 `models smoke`。

`counts` 区分计划、已发、成功、失败、未发即取消和预热请求。
`counts.truncated` 另计 `finish_reason=length` 的成功测量样本；
`metrics.truncation_rate` 用该数量除以成功测量样本数，没有成功样本时为 null，预热不参与统计。
普通 route 测量和运行时关联试验都会给出 `benchmark_samples_truncated` 警告。
长度受限的响应可能已有正文，需另查 `final_text_present`。成功率以已发测量请求为分母，
延迟与 TTFT 只统计成功样本，分位数使用线性插值。`ttft_seconds` 从请求发出计时，
到首个非空 `delta.content` 片段结束。`generation_ttft_seconds` 到首个非空正文或非空白的
`delta.reasoning` / `delta.reasoning_content` 片段结束。两者都忽略只有 role 的片段；
结果不保存思考原文。样本用 `final_text_present` 和 `reasoning_present` 标记正文与思考是否存在，
响应验证失败时这两个字段为 `null`。

只有思考、没有正文的流需要同时满足三个条件才可计入测速：`finish_reason=length`、
收到 `[DONE]`、`usage.completion_tokens` 为正整数。该样本的正文 TTFT 保持 `null`，
可以满足 `benchmark_success` 和 `--require-success`，但不能证明模型已返回可用答案。
`models smoke` 仍要求正文。响应被拒绝时，错误保留白名单内的 `error.validation_reason`，
并在可用时保留归一化的 `error.finish_reason`。

整体输出吞吐使用完整测量窗口，包含失败等待；缺少 usage 时为 `null`。
单请求输出速率以请求总时长为分母，不等于纯解码速率。缺少 GPU 遥测时保留 `null`。
输出 token 指标使用服务端报告的 completion token 数，可能包含思考 token；
CLI 不拆分思考与正文的 token 数。

`deployments.before/after` 记录可见模型、cluster、组织、backend 和配置摘要。
观察不完整时保留未知；检测到配置变化时标记 `comparison.comparable=false`。
控制面观察无法证明每次请求的实际命中目标，因此结果归属于 route 整体。
版本记录包含 CLI；服务端版本未知时为 `null`，可见 backend 版本记录在部署观察中。

`--result-file` 创建权限为 0600 的版本化 JSON 文件，已有记录不覆盖。文件和 stdout 都包含
逐请求样本，不保存 prompt 原文和原始凭据。`--max-duration` 从首次远端观察前开始计时，覆盖
预检、预热、测量、结束复核和清理；测量窗口单独统计。`--timeout` 约束单个请求，一次超时记为
失败样本，在剩余预算内继续测量，不自动重发请求。

一次运行统一管理异步任务和响应，结束时取消本地在途任务并关闭连接，不遗留 executor 或解析
线程。运行预算预留剩余时间的 5% 用于清理，上限为 250 ms；自定义 transport 需要支持异步取消，
不能用阻塞的同步函数冒充异步请求。管理面观察仍受 POSIX 主线程定时器限制。

`termination_reason` 区分 `completed`、`deadline_exceeded`、`user_interrupted`、
`authentication_failed` 和 `cleanup_failed`。`interrupted` 只表示用户取消，不再把普通请求超时
算作中断；超时或取消后的未知远端消耗保留在 `remote_consumption_unknown`。

### 快照、修改计划、恢复与实验会话

`models snapshot create --route ROUTE --save-to PATH` 只读取并保存 `0600` 的版本化脱敏快照。
快照绑定 server、组织、model、route、cluster、target 和 canonical
`configuration_revision`；缺失或脱敏字段记录在 `missing_configuration_fields` 与
`missing_field_reasons`；只用于展示的字段会单独列为保留当前值，不会阻塞恢复。不会写入可回放占位值。`models snapshot show --snapshot-file PATH`
只做本地结构、版本和完整性检查。

快照 v3 延续 v2 的 `not_applicable_configuration_fields`，并完整保留受控环境配置。已知版本门控字段只有在服务端的
ModelCreate、ModelUpdate、ModelPublic 三个 schema 均不声明时，才标为不适用，不用 `null`
补齐。无法解析 schema、权限不足、响应与 schema 冲突仍属于证据不足；新增且 CLI 尚未支持的
可写字段也会阻止完整恢复。保留 `env` 的配置 revision 使用 v3，执行和验证前重新读取 schema。
服务能力变化要求重新规划，旧快照 v1/v2 可以继续读取，但不会自动取得新的恢复证据。
`data.restoration` 列出真正的阻断字段和处理建议；不提供忽略秘密或缺失字段的强制开关。

`configuration_policy` 集中校验可恢复的运行配置。vLLM 的 `qwen3` 推理解析器、
`qwen3_coder` 工具解析器、自动工具选择开关、缓存精度和数值字符串都按原样保存，
不设置引擎取值名单。
参数数组保留原顺序和写法，包括未知参数名；重复选项、格式错误和凭据或插件参数阻塞整个字段。
`--compilation-config.cudagraph_mode=FULL` 等点号路径按原样保存，并列为运行时未核实字段。
同时提供父 JSON 和点号更新时，父选项也列为未核实。凭据路径段和已知代码加载入口继续
排除。会话长度、超时等普通设置保留，session ID、key 和 token 仍按凭据处理。
`--enforce-eager` / `--no-enforce-eager` 按互斥布尔开关保留，并与实际引擎 `enforce_eager` 比较。
恢复快照允许 `env` 为 `null`、空对象或包含开放名称的单行字符串映射，名称不能含 `=`、
换行或 NUL。`OMP_PROC_BIND=spread,close` 和构建专属配置都保留原字符串，
由 Server 和引擎判断取值是否适用。
缺失、空值和具体值保持区别。凭据形键使整个 `env` 不进入恢复
快照，并阻止完整恢复。普通调优计划不因此获得修改任意环境变量的能力。普通观察和 rollout
验证均通过 `unverified_runtime_fields` 列出未核实的环境和后端参数。

vLLM 适配器保留 `--enable-expert-parallel`、`--trust-remote-code`、`--disable-cascade-attn`，以及 `glm45` 思考解析器和 `glm47` 工具解析器。保留开关不代表授权执行远端代码，也不认证模型兼容性。expert parallel 从服务启动参数核对，trust-remote-code 从引擎初始化记录核对。`disable-cascade-attn` 要求明确的 Ascend 重置日志，检查结果报告 `effect=reset_by_backend` 和 `effective_value=false`；匹配这条日志不代表请求的 GPU 参数已经生效。

`--compilation-config` 保留没有歧义且数值有限的 JSON，不设置图模式或普通字段名单。
凭据和已知代码加载入口按 ADR-0025 处理。现有探针仍只核验 `NONE` /
`FULL_DECODE_ONLY` 及其有界捕获尺寸证据；其他配置保存后列为未核实。
`FULL_DECODE_ONLY` 仍要求 `enforce_eager=false`，且引擎初始化后出现捕获完成记录。
这些启动事实不证明每次请求重放了图或性能已提高。适用构建及证据范围见
[Ascend 图执行参考](../../skills/gpustack-model-ops/references/engines.md)。
`meta` 只有在全部键属于五个已知 `gpustack_control_*` 部署来源字段或正整数
`max_model_len` 时才可重放；来源标记不代表授权，不代替执行回执。未知元数据不会被局部删除。
旧快照明确记录为空的 `meta` 可恢复为空对象，缺失字段不能推断为空。执行前同时校验现状和
拟写入配置。设计见 [ADR-0006](../adr/0006-reviewed-runtime-configuration-policy.md)。

`models restore-plan --snapshot-file PATH` 先回查当前 model，再生成新的 `plan_kind=restore` 计划，
不直接回放历史 JSON。

快照校验、恢复规划和 apply 使用同一组已接纳字段。完整快照中的非调优设置可按基线恢复，
普通调优范围不因此扩大。恢复来源时显式清除旧来源引用；身份、schema 与配置漂移检查继续
执行，进程生效仍单独核验。

已有部署调优沿用 `deploy plan/apply`。模型绑定多个路由时，用
`deploy plan --model-id ID --route-id ROUTE_ID` 明确目标；
`--route-id` 仅用于已有模型计划，不会修改路由归属。

```bash
gpustackctl deploy plan --model-id 10 \
  --change-json '{"replicas":2,"backend_parameters":["--max-num-seqs=8"]}' \
  --save-to change-plan.json
gpustackctl deploy apply --plan-file change-plan.json --confirm --wait
```

apply 前重新验证 plan hash、过期时间、server、组织、model、route target、cluster 和
configuration revision；发生漂移、响应丢失或写后 ready 失败时返回只读继续观察命令，不会
自动重发。恢复验证必须分别回查配置、等待 ready 并使用受限 inference key 执行 smoke，
历史 benchmark 不自动复用为新性能结论。

新计划保存 `configuration_after_revision`。显式恢复验证要求执行回执关联同一 plan ID/hash 和
身份，并核对真实客户端的 server/组织、完整配置及唯一 route target。就绪验证与绑定 route ID
的 smoke 前后都会重新读取配置和 target，缺少证据返回 `unknown`，观察到漂移返回 `mismatched`。
旧计划或回执缺少这些证据时，不能直接证明恢复成功。通过公开命令完成验证：

```bash
gpustackctl models restore-plan --snapshot-file snapshot.json --save-to restore-plan.json
gpustackctl deploy apply --plan-file restore-plan.json --confirm --result-file restore-apply.json
gpustackctl models rollout plan --plan-file restore-plan.json \
  --apply-result-file restore-apply.json --save-to restore-rollout.json --pretty
gpustackctl models rollout apply --rollout-file restore-rollout.json \
  --confirm --allow-downtime --api-key-file /secure/inference.key
gpustackctl models restore-verify --plan-file restore-plan.json \
  --apply-result-file restore-apply.json --rollout-file restore-rollout.json \
  --api-key-file /secure/inference.key
```

验证只读控制面并显式发送一次受限 smoke，不执行计划或创建密钥。`--wait-timeout`、
`--wait-interval`、`--smoke-timeout`、`--smoke-max-tokens` 和 `--progress` 控制验证过程；
计划及回执使用文件，stdin 留给密钥。过期计划不能用于新写入，但已有成功回执仍可重新验证。
`deploy apply --wait` 不会因此自动推理。设计依据见
[ADR-0005](../adr/0005-capability-aware-recovery-and-cli-outcomes.md)。


### Server 请求与观察契约

管理请求通过原生 `httpx` 客户端统一处理服务根地址，版本前缀只拼一次。只有已有 schema 证据
能在发送前选择旧接口；资源 404 不触发另一路径写入或父路由替换。普通模型更新核对所有
显式修改字段，保存 replicas=0 不等于实例退出和显存释放。

密钥创建错误保留安全意图与已知/未知结果。所有推理入口拒绝已知管理 key；外部不同 key
仍保留权限未知。分页清单先核对页元数据与容量，才能参与准入。请求组织、资源 owner 和
实际认证上下文分别记录，不用 header 填补未知租户。详见[Server 集成交接](../contracts/server-integration-contract.zh-CN.md)
与 [ADR-0016](../adr/0016-server-integration-contract.md)。

### 计划、回执与失败证据

用户为 `deploy plan` 指定 `--save-to PLAN`，CLI 以 `0600` 权限保存计划；为 `deploy apply`
指定 `--result-file RECEIPT` 时先预留私有回执文件。完整调优的[简短调用](../contracts/cli-command-contract.zh-CN.md#缩短完整调优流程)继续使用原有操作。
`deploy plan --baseline-snapshot BASELINE -f CHANGES` 从已验证的基线读取省略的模型和路由 ID。
`deploy -f SPEC` 和新部署的 `deploy plan -f SPEC` 读取原生规格。
`models snapshot create ROUTE` 默认保存到状态目录的 `snapshots/`；
`deploy apply` 默认保存到 `receipts/`，使用带时间戳的私有文件，显式路径仍可使用。
Apply 的 `meta.result_file` 返回回执位置，文件输入成功后通过 `data.source_plan_file`
记录原计划的绝对路径；不复制计划，也不改写计划哈希。

`models rollout plan`、`models runtime verify` 和 `models restore-verify` 的
`-f RECEIPT` 替代显式计划与回执二元组。读取时要求成功回执、绝对计划路径、私有普通文件，
并核对计划内容、ID 和哈希。旧回执、移动后的文件以及 stdin 或内联计划仍使用显式二元组。
恢复 rollout 可读取原恢复计划中的绝对快照路径；相对路径仍需显式 `--snapshot-file`。

测速支持 `-f PROMPTS` 和 `--runtime-receipt-file RECEIPT`。快照或运行证据可提供省略的
路由，显式路由仍需匹配。运行时测量要求显式 `--trials 2..10`；条件缺失或输入冲突在配置检查
和请求前停止，不增加测量数，也不自动执行后续操作。

指定 `--result-file RECEIPT`，CLI 先独占创建私有结果文件，再执行计划。目标目录须已存在，
文件已存在或不能创建时不执行远端操作。成功回执可直接交给 rollout、核验和带证据的重复测量。
失败文件保留错误 envelope，不能充当成功回执。进程被强行终止可能留下空或不完整文件；
它不证明远端未执行，不能据此重发写入。保存失败时以 stdout 的结构化结果保留已知事实。

已有模型的修改和恢复只支持单模型且无 fallback 的选定路由。CLI 在规划时检查整条路由，
apply 在 PUT 前重新检查；其他模型的 target 同样参与判断，不满足时报告
`change_route_attribution_unknown`。计划的 `follow_up` 描述后续动作与运行核验支持范围：
`runtime_verification.status` 为 `unsupported` 或 `requires_observation`，后者不证明引擎已经
启动，也不保证未来 rollout 成功。还需完整基线、受限推理凭据和新鲜实例证据；并发变化没有服务端锁保护。

调优计划绑定基线时，`baseline` 保存快照绝对路径、ID 和 hash，`follow_up.runtime_before`
保存运行证据，`follow_up.candidate_verification` 为 `preflight_observed`。plan/apply 都检查
基线完整且与当前配置相等、基线和候选运行核验受支持、副本数为 1..32、实例健康与代次完整，
并拒绝跨 Worker 分布式从节点。基线文件删除或被替换、代次变化、影响范围变化均阻止写入。
必须先恢复并核验 A，才能从 A 规划下一个候选 C；不直接从 B 累积修改到 C。

所有已有模型修改和恢复计划都包含 `change_impact`，其 route 身份、名称、owner、权限及
model target 的绑定、权重、fallback 参与 hash 和写前比较。读取失败不表示影响为空。
它覆盖有效组织中服务端可见的关联关系；不能据此声称发现隐藏消费者。没有该字段的旧计划
可继续关联历史回执，但再次 apply 需重新规划，错误原因为 `change_impact_drift`。

`runtime verify` 和 `restore-verify` 通过计划/回执关联后，遇到后续错误仍在 `data` 中保留
`verification_phase`、`inference_request_count`、`remote_consumption_unknown` 以及已经取得的
配置、运行、readiness 和 smoke 证据。推理前的观察失败计数为 0；成功推理后再发生漂移计数为 1，
并保留 smoke 回执。响应丢失或推理中断保留未知消耗；无法确定发送次数时使用 null。
`restore_success` / `runtime_success` 保持 false，局部成功不能替代最终核验。

运行日志中的 `backend_version_evidence` 单独记录 `source`、`status`、`version` 和
`build_identity`。重复测量的 `environment.configured_backend_version` 来自模型配置；
`environment.backend_version` 只有在所有实例都观察到同一版本时才填入，否则为 null。
版本文字来自启动日志，不等于镜像摘要或实际构建证明，`backend_build_identity` 保持 unknown。
参数 matched 只覆盖声明的参数范围，不能证明配置版本与实际版本一致。

`rollout` 在失败结果中保留 `operation_phase`、已经完成的 `smoke`、`inference_requests`、
`remote_consumption_unknown` 与本次 `deletion_attempts`。每项删除独立记录 `request_outcome`；
`remote_write` 说明尝试过写入，不证明已成功。原 journal 保存固定集合的跨调用状态。
保存错误状态也失败时，原错误和事实继续返回，另列 `journal_error` 及 `journal_persistence=unknown`；
内存报告不能替代原执行 journal。

恢复规划已观察目标，但固定集合或拓扑条件不满足时，`data.recovery.status=blocked` 返回期望副本、
安全实例投影、来源和时间，`next_actions` 仅含只读诊断。不创建 journal，不发送推理或部署写入。
建议的 wait 是有限观察，不自动重复；`after_observation=operator_decision_required` 表示无法收敛时
需交接负责人。未取得的观察不补造。详见[恢复范围](tuning-recovery-scope.zh-CN.md)。

### 实例更新与运行配置验证

用户要测试候选配置时，先用受限密钥执行 `models smoke`，确认推理可用并保存完整基线快照，
再执行候选计划。凭据不可用时不进入写入实验。配置写回成功后，CLI 不会在 `wait` 中偷偷重启；
`verification.instance_replacement` 和 `verification.runtime_configuration` 仍标为未知。

实例更新分为审阅、执行和验证：`models rollout plan` 读取配置计划与成功回执，保存固定的旧实例
集合、完整配置和所有受影响路由。`--pretty` 展示删除目标、副本数和停机影响。
`models rollout apply --confirm` 才逐个删除已审阅的旧实例；单副本还要求 `--allow-downtime`。
每次删除前校验配置、路由和实例代次，将删除意图持久化后才发送请求。新实例不会进入删除集合。

普通更新的前置检查使用一次受限推理，输出上限为 256 token。`models rollout apply
--smoke-timeout SECONDS` 设置该检查的超时；默认仍为 30 秒，可选值为不超过 3600 的有限正数。
实际超时不能超过 `--wait-timeout` 的剩余预算。尝试前置检查时，
`data.inference_preflight_limits` 记录实际超时和 token 上限。延长超时不增加请求次数，
也不跳过完整正文检查。

删除响应丢失、进程中断或等待超时时，保留同一个 rollout 文件。重新执行只观察已发出的删除，
不盲目重发；`models rollout status --rollout-file PATH` 无须推理密钥，只读取状态。
新删除受计划时限约束，已发出操作仍可继续观察。文件锁阻止同一记录被并发执行。
多副本按顺序替换，但不承诺零停机，也不根据一个新记录推断旧进程已释放全部显存。

候选实例就绪后，用 `models runtime verify --plan-file PLAN --apply-result-file RECEIPT
--rollout-file ROLLOUT` 核验实例代次、启动参数并执行一次受限 smoke。取得候选运行证据后才进入
性能测试；故障恢复本身不依赖候选验证成功。引擎参数变更及副本协调仍要求完成的相关 rollout。

计划和回执的 `change_effect` 来自配置前后差异。`no_op` 和 `provenance_only` 可以省略
`--rollout-file`：验证器新读取当前实例启动参数，确认匹配后执行 smoke，并再次检查配置、路由和
实例代次，输出 `instance_replacement=not_required`。缺日志、参数不符或期间重启仍然失败，不会
自动重启来获得成功。只有已审查的 `gpustack_control_*` 来源键属于纯元数据，`meta.max_model_len`
不在此列。旧计划可按已有配置证据计算影响，新计划中的影响字段与配置不符时拒绝执行。

#### 故障恢复

正常更新默认使用 `--purpose update`，保留旧实例健康检查和推理预检。候选持续失败时，先从
完整基线生成恢复计划、确认写回配置，再用 `--purpose recovery --snapshot-file BASELINE` 生成
恢复 rollout。基线 ID、配置、部署身份和成功回执需要相互匹配，不能将任意候选当作恢复计划。

```bash
gpustackctl models rollout plan --purpose recovery --snapshot-file baseline.json \
  --plan-file restore-plan.json --apply-result-file restore-apply.json \
  --save-to recovery-rollout.json --pretty
gpustackctl models rollout apply --rollout-file recovery-rollout.json \
  --confirm --allow-downtime --progress jsonl
gpustackctl models restore-verify --plan-file restore-plan.json \
  --apply-result-file restore-apply.json --rollout-file recovery-rollout.json \
  --api-key-file /secure/inference.key --progress jsonl
```

恢复执行始终要求 `--allow-downtime`，多副本也一样。删除操作使用管理凭据，不要求损坏路由先
推理成功，也不读取推理环境变量；显式推理密钥参数应交给最后的验证命令。实例重建完成后，
推理和运行参数仍待核验，不直接输出 `restore_success`。

新记录使用 v2 固定 purpose 和基线来源，旧 v1 仍按正常更新处理，不静默升级。恢复逐个处理
已审阅的实例，新替代实例健康后才能继续，尚未处理的旧实例可以处于失败状态。缺少或多出实例、
未分配 Worker、代次不明、分布式或不支持的运行设置仍会阻塞。未知删除只从原记录继续观察，
不会重发或扩大删除集合。

首批运行证据支持已审查的 vLLM 显式参数及 MTP 算法、草稿 token 数。检查每个替代实例的当前
启动日志，smoke 后再次核对配置和代次。日志缺失、多个启动记录、读取期间重启和不支持的配置
保留未知，观察到值不同则报告不匹配。日志最多读取 2 MB；观察、就绪和 smoke 各有有限预算。
此范围不包含所有引擎默认值、模型质量或性能证明。设计见
[ADR-0007](../adr/0007-explicit-instance-rollout-and-runtime-evidence.md)。

工作记录由 Agent 保存，CLI 不再提供调优账本或累计实验预算。

Agent 按[调优操作说明](../../skills/gpustack-model-ops/references/tuning.md)选择目标、候选和下一步，组合独立命令。
CLI 不提供实验会话编排、累计预算或采用建议。历史文件保留原值，未知写入先核实，不自动重发。

`models runtime observe --snapshot-file FILE --timeout SECONDS` 只读取当前运行证据，不发送推理。可用 `--result-file PATH` 在请求前预留私有文件，保存本次成功或失败；已存在文件拒绝覆盖。新实例就绪后应立即采集，并在替换实例后重新采集，保存文件不替代新的代次和配置核对。日志最多读取 2000/10000 行两个窗口，每个实例两次合计上限 2,000,000 字节；只有记录缺失才扩大窗口，歧义、格式不支持、权限失败和不匹配不重试掩盖。
带证据的 benchmark 使用 `--snapshot-file`，或 `--runtime-plan-file` 配合 `--apply-result-file`
和所需的 `--rollout-file`；`--trials`、`--trial-seconds` 和 `--cache-policy uncontrolled`
控制重复测量并返回 `trials-v1`。普通 benchmark 的 v1 行为不变。可归因于单一 target 不代表
性能更优；缓存、背景负载或版本证据不足时，比较保持 `inconclusive`。

重复测量前后读取有界的 OpenAPI 版本证据，并核对样本、计数、负载和实例代次。
观测结果不等于统计显著性或性能收益；业务门槛和后续判断由 Agent 处理。

新的 `runtime_configuration.binding` 关联部署身份与配置摘要，每个实例的启动检查也记录
被核验的配置。验证测量时检查全部字段及来源，历史记录缺少绑定时重新取得证据，不补造字段。
`rollout` 的 `inference_requests` 只计本次调用，纯观察续行返回 0，不表示旧未知消耗已结算。

纯观察续行不发送新推理、无需推理密钥，`--observation-only` 在 journal 锁内复查，
发现 pending 写入即拒绝。空 diff 不能证明引擎已经使用目标配置。

`models benchmark --allow-sample-failures` 要求运行证据并返回 `trials-v2`，将完整测量与
全部请求成功分开。叠加 `--require-success` 时，失败样本导致非零退出，报告仍保留。
未选该模式时沿用严格的 `trials-v1`。按全部测量请求计算成功率，`metric_scope` 说明延迟范围。
快照和回执的私有读取保留归属、权限、文件类型、链接数和大小校验，不依赖已删除的会话存储。

快照、修改计划、apply 和恢复共享 `deployment_identity` 投影，统一比较规范化的 server、组织、
model、cluster、route 和 route target binding。计划和快照创建要求唯一 target；apply 和恢复在
可能时比较多个当前 target 并报告漂移，不隐式选择一个 target。该模块不计算
`configuration_revision`、不解析 route 名称，也不适配 HTTP transport；这些职责保持在
各自边界。

### 测试服务器上的只读交互


下面的输出来自 2026-08-26 对测试服务器的只读检查，不代表当前服务状态。当时的 model 名称是
`qwen3.8`，route 名称是
`sakamakismile-huihui-qwen3-8-27b-abliterated-nvf`。

先查看部署状态：

```text
$ gpustackctl models status \
    --route sakamakismile-huihui-qwen3-8-27b-abliterated-nvf \
    --pretty
Model qwen3.8 is ready (1/1 ready replicas).

Model:
- name: qwen3.8
- id: 26
- lifecycle_state: ready
- replicas: 1/1 ready
- instance_count: 1
- created_at: 2026-05-01T10:00:00Z
- updated_at: 2026-05-17T12:30:00Z
Instance states:
- running: 1
Routes:
- sakamakismile-huihui-qwen3-8-27b-abliterated-nvf (targets=1, ready=1)
```

状态确认后，可以用同一个 route 等待一次：

```text
$ gpustackctl models wait \
    --route sakamakismile-huihui-qwen3-8-27b-abliterated-nvf \
    --wait-timeout 0 \
    --wait-interval 1 \
    --pretty
Model qwen3.8 is ready.
Model:
- id: 26
- name: qwen3.8
- ready_replicas: 1/1
Route:
- name: sakamakismile-huihui-qwen3-8-27b-abliterated-nvf
- ready_targets: 1
Wait:
- completed: true
- attempts: 1
- timeout_seconds: 0.0
```

`--wait-timeout 0` 只检查一次，不会持续等待。需要等待模型从
`starting` 进入 `ready` 时，改成例如 `--wait-timeout 300 --wait-interval 2`。

最后查看实例日志：

```text
$ gpustackctl models logs \
    --route sakamakismile-huihui-qwen3-8-27b-abliterated-nvf \
    --tail 20 \
    --pretty
Fetched logs for model qwen3.8 instance qwen3.8-bjut4.

Selection:
- instance: qwen3.8-bjut4 (id=66)
- reason: single_instance
- worker_id: 3
Analysis:
- status: insufficient_evidence
Suggested actions:
- Fetch more log lines with --tail 1000.
- If the instance restarted, rerun logs with --previous.
- Run gpustackctl models status to inspect instance state and route targets.
Logs:
2026-08-26 09:59:43.502226+08:00 - ... - Preparing model files...
2026-08-26 09:59:43.510052+08:00 - ... - Model files are ready.
2026-08-26 09:59:43.510308+08:00 - ... - Starting vLLM model instance: qwen3.8-bjut4
```

这里 `insufficient_evidence` 只表示最近 20 行没有匹配到明确的故障规则，不表示
模型没有运行。需要分析启动失败、下载失败或 readiness 问题时，先按命令给出的建议
增加 `--tail`，再根据 `data.analysis.probable_causes` 和日志证据判断下一步。

`download_network_failed` 需要模型来源或下载语境中的网络错误、超时异常。
超时间隔或环境变量设置建议本身不构成故障证据。日志级别和 running 状态也不作为
统一忽略条件：INFO 行仍可能记录真实下载失败。
`analysis.status=insufficient_evidence` 不证明健康，也不证明故障。

网卡缺失说明和 Server 转查 Workers 的回退信息不足以确立 `model_source_not_found`。
READY 筛选数量非零也不能确立 `scheduler_no_suitable_workers`；
明确的调度拒绝仍保留为证据。

<a id="spec-operate"></a>
## 运维操作

这些命令会直接修改资源，统一接受 `--yes` 或 `--confirm`（未传 `--no-input` 的交互终端会提示 `Proceed? [y/N]: `；`--no-input` 与非 TTY 调用需显式传入 `--yes`/`--confirm`；`--dry-run` 可在不传 `--yes` 时预览）。缺少确认时先于 `config_error` 停止，不发送变更。用户或自动化策略需要在调用前取得授权（纯数字位置参数映射至 `--id`，纯数字名称使用 `--name`）。

### `models scale`

```bash
gpustackctl models scale --yes \
  --route qwen-qwen3-8b \
  --replicas 2
```

命令把指定模型的副本数改为目标值，并先检查当前 `scaling_schedule`：若计划已启用，
`models scale` 在 PUT 前以 `reason=replicas_managed_by_scaling_schedule`、
`request_outcome=not_sent` 拒绝（需先禁用计划）。否则只修改 `replicas`，不改变 source、backend、route
或 distributed inference 设置，`replicas` 可以设为 0。返回修改前后的状态和更新内容；
`restart_required=false`，并提供只读 status 入口。扩缩容后的实例是否 ready，
使用 `models wait` 或 `models status` 查看；`replica_convergence=not_checked` 表示尚未证明收敛。

### `models update`

这个命令修改已经部署模型的显式 `ModelUpdate` 字段，不会重新生成 plan，也不会改变
route。至少指定一个更新选项：

```bash
gpustackctl models update --yes \
  --id 26 \
  --source modelscope \
  --model-scope-model-id Qwen/Qwen3-8B \
  --backend-version 0.11.2 \
  --env-json '{"CUDA_VISIBLE_DEVICES":"0"}'
```

更新参数按字段形态分为三组。每次调用至少提供一个更新选项。

- **单值字段**：使用显式选项设置名称、描述、来源和部署属性，包括
  `--new-name`、`--description`、`--source`、`--replicas`、`--backend`、
  `--backend-version`、`--cluster-id`、`--placement-strategy`、`--image-name`、
  `--run-command` 和 `--access-policy`。来源身份也使用显式选项：Hugging Face 使用
  `--huggingface-repo-id` 和 `--huggingface-filename`，ModelScope 使用
  `--model-scope-model-id` 和 `--model-scope-file-path`，本地模型使用 `--local-path`。
- **布尔字段**：使用 `--cpu-offloading`、`--distributed-across-workers`、
  `--restart-on-error`、`--distributable`、`--generic-proxy` 和 `--native-anthropic-api`，值为 `true`、`false` 或
  `null`。
- **数组和对象**：使用对应的 `-json` 选项。数组字段是 `--categories-json`、
  `--backend-parameters-json` 和 `--lora-list-json`；对象字段是 `--meta-json`、
  `--worker-selector-json`、`--gpu-selector-json`、`--gpu-type-selector-json`、
  `--env-json`、`--extended-kv-cache-json`、`--speculative-config-json` 和
  `--scaling-schedule-json`。`--backend-parameter` 可以重复传入多个值，但不能与
  `--backend-parameters-json` 同时使用。

GPUStack 的稀疏更新会保留未提供字段的当前值。显式值会替换字段；JSON 数组和对象整体
替换，不与旧值合并。对允许为空的字段传入 `null` 会清除该字段；`name`、`source` 和当前 source
所需的身份字段不能清除。切换来源时，同时传入 `--source` 和新来源的身份参数，例如
`--source modelscope --model-scope-model-id OWNER/MODEL`，CLI 会将旧来源的身份字段显式设为
`null`，避免服务端保留旧 identity。
`gpu_selector` 对象中的 `null` 成员不会发送；所有成员均为 `null` 时，CLI 将整个
`gpu_selector` 设为 `null`。这样仍表示清除 selector，同时避开旧版 GPUStack 的 500 错误。

CLI 不会发送 `id`、`ready_replicas`、`created_at`、`updated_at`、`owner_principal_id` 等
服务端维护字段，直接通过原生 HTTPX JSON 路径发送包含必要上下文和实际变更字段的稀疏
payload，不依赖上游 SDK 的 `ModelUpdate` schema；远端 HTTP 错误仍按错误返回。CLI 校验声明字段和
JSON 结构，cron 是否可执行、cluster 与 GPU 的关联、LoRA 和运行时语义仍由 GPUStack 判断。
如果目标 GPUStack 版本的读取使用 `/v2`、模型或 API key 写入仍使用未带版本的旧路径，
管理请求在发送前选择已审查路径。模型、API key 或评估请求的 404 不授权换路径重试，也不授权修改父资源。

如果 GPUStack 新版本增加了本地未登记的字段，可以使用 `--patch-json JSON_OBJECT` 或
`--patch-file PATH`（`PATH` 为 `-` 时从 stdin 读取）发送稀疏 JSON patch。patch 中的未知字段
会先读取 `/openapi.json`，只有 `PUT /v2/models/{id}` schema 声明该字段且未标记为只读时
才会发送。`id`、`owner_principal_id`、`ready_replicas`、时间戳和运行状态等服务端字段始终
拒绝；同一字段不能同时出现在 patch 和显式 flag 中。OpenAPI 被关闭或不可用时，未知 patch
字段返回 `dependency_error`，CLI 不会猜测或静默透传。

未知 patch 字段还会按请求 schema 校验类型、枚举、数值范围、字符串与数组约束、
嵌套对象和组合条件。CLI 保留原值，不转换类型，也不补入默认值。错误值在查询模型和
发送 PUT 前返回 `validation_error`，`reason=schema_value_invalid`；错误信息不含输入值。
解析只使用文档内的 `components/schemas` 和 `components/requestBodies` 引用。
外部引用、循环引用、独立 `$schema` 方言和无法校验的定义返回 `dependency_error`。
解析限于 16 层引用链、32 层 schema 嵌套和每次 4096 个 schema 节点。
`format` 是描述信息；跨字段关系及运行时规则仍由 Server 判断。
`gpu_type_selector` 和 `scaling_schedule` 需要按服务端版本检查。部分旧版 GPUStack 会在模型
响应中返回这两个字段，但 `ModelUpdate` 并不支持写入。发送前，CLI 会确认服务端 OpenAPI 的
`ModelUpdate` schema 已声明对应字段；没有声明时不会执行 PUT，并返回 `dependency_error`。
每次 PUT 成功后，CLI 都会重新读取模型。版本敏感字段和未知 patch 字段没有出现在写后快照中时，
命令返回 `reason=fields_not_persisted`，不会把服务端忽略的更新报告为成功。
写后核验复用创建比较规则，识别 Server 规范化后的权限别名、LoRA 名称和声明对象的默认字段。
显式成员仍需一致，自由映射完整比较，字段缺失仍失败。规范化只影响核验预期，不改写提交载荷。
返回 `data.changed_fields`、`data.model_before`、`data.model_after`、`data.update_payload` 和
`data.restart_required=true`。GPUStack 不会自动重启运行中的 instance；先执行
`models stop`，再用 `models scale --replicas <原副本数>` 恢复 Runner，最后运行
`models wait` 和 `models logs` 验证结果。
面向用户的模型快照和更新回显会移除 `env` 及凭据类字段。它们只在构造内部请求时短暂保留，
不会在正常命令输出中回显。

模型更新回执先比较原始写前、写后观察，再投影公开显示值。
`change_summary.fields[].values_projected=true` 标明字段值被省略或收窄，
`changed` 仍保留原始比较结果。不能依据显示值均为 null 或 URL origin 相同判断未变。
这类字段不输出集合条目，汇总条目数量只统计未收窄的字段。
完整说明见[回执契约](../contracts/cli-command-contract.zh-CN.md)。

未收窄集合被显式清空为 null 时统计移除条目；从 null 初始化集合时统计新增条目。
保存值仍保持请求中的 null、数组或对象。

更新后运行：

```bash
gpustackctl models status --id 26

gpustackctl models logs --id 26 --tail 200

gpustackctl models wait --id 26 --wait-timeout 600 --wait-interval 15
```

### `models restart`

```bash
gpustackctl models restart --yes --route qwen-qwen3-8b
```

CLI 先读目标 Server schema，并支持 `--progress auto|plain|jsonl|quiet`（JSON 模式下默认 `quiet`）。声明原生 POST 时固定 model ID 和配置、只提交一次，
再核验旧实例消失与替换实例就绪。角色组还要求每个角色有运行实例、Server
`state=running`、`stale=false`，且实例 `spec_digest` 与回执一致。
`restarted=false` 表示没有实例可重启；409 或未知响应不转成 scale，也不重发 POST。
`--result-file PATH` 在请求前预留私有回执，保存成功、已接受或未知失败。
旧 schema 未声明原生接口时，普通模型保留原副本流程及 stopped/resumed、中断证据。
就绪不证明运行参数生效或性能改善。

### `models stop`

```bash
gpustackctl models stop --yes --route qwen-qwen3-8b
```

命令检查 `scaling_schedule` 后将模型的副本数设为 0；若定时扩缩容已启用，则在 PUT 前以
`reason=replicas_managed_by_scaling_schedule`、`request_outcome=not_sent` 拒绝。未启用时返回停止前后的状态，`model_after.replicas=0`。它等价于
`models scale --replicas 0`，不会删除 model 或 route。该命令不要求再执行 restart；
实例是否结束、显存是否释放仍需单独观察。

### `models delete`

```bash
gpustackctl models delete --yes \
  --name qwen-qwen3-8b
```

使用一个明确的 selector 删除对应 model。返回被删除的模型、删除前的 instances 和 route
target 清理观察；`deleted=true` 表示删除请求成功，不证明异步清理结束。
`route_cleanup.status` 为 `observed_empty`（已观察到无 target）、`pending`（仍有 target）或
`unobserved`（查询失败）。未能观察时相应的 routes 列表为 `null`；任一侧观察失败时，
`removed_target_count` 为 `null`。CLI 不会删除其他资源，需要保留的数据应在执行前保存。

<a id="spec-access"></a>
## 接入信息

### `access create`

```bash
gpustackctl access create --yes \
  --route qwen-qwen3-8b \
  --key-name agent-qwen3 \
  --expires-in 86400 \
  --pretty
```

effective name 是客户端实际使用的模型名。`access create` 只授权已验证的 effective name；
平台默认 owner 可使用 raw name。名称解析与矛盾响应处理见 [`models smoke`](#models-smoke)。无法验证身份或 owner 前缀不符时，CLI 在创建 key 前失败。route targets 直接通过原生 JSON 查询接口读取，避免额外字段约束阻断接入观察。

使用 route 名称，以及可选的 key 名称、描述和过期时间。命令会创建只允许推理、且只能访问
该 route 模型名的 key，并返回 `/v1` URL、模型名、一次性的 raw key 和客户端配置片段。
raw key 只在本次结果中返回，GPUStack 之后不能再次提供，所以 `access show` 默认不包含它。

两个密钥创建入口共用响应 ID、scope、允许模型名和可用 raw value 的核验。`access create`
未核验通过时返回 `dependency_error`，只对可靠响应 ID 尝试一次清理。仅收到 204 不代表
清理完成，响应丢失保留 unknown；`cleanup_required=true` 表示需要调查，不授权自动重试。
有限有效期核验失败保留证据，不自动清理。管理 key 不作为 inference key 返回。
详细的密钥交付、读取总时限及机器输出兼容规则见[命令契约](../contracts/cli-command-contract.zh-CN.md)。

### `access show`

```bash
gpustackctl access show \
  --route qwen-qwen3-8b \
  --pretty
```

使用 route 名称查看推理地址、客户端使用的 model name 和配置片段。历史 raw key 不会从
GPUStack 返回。名称证据不可用时可带警告展示 raw name；消费视图或 owner 响应矛盾仍失败。需要把已有 key 写入片段时，通过 `--api-key-stdin` 从 stdin 传入。

需要把已有 key 放进 snippet 时，优先从 stdin 传入：

```bash
printf '%s' "$INFERENCE_API_KEY" | \
gpustackctl access show \
  --route qwen-qwen3-8b \
  --api-key-stdin \
  --pretty
```

也支持 `--api-key-value VALUE`，但明文可能出现在 shell history 和进程参数中。

### 删除 API key（`api-keys delete`）

```bash
gpustackctl api-keys delete --id API_KEY_ID --yes
```

接受 `--yes` 或 `--confirm`，未传 `--no-input` 的交互终端会提示 `Proceed? [y/N]: `，非 TTY 与 `--no-input` 调用必须显式传入 `--yes` 或 `--confirm`。缺少确认时不发送删除请求。
取得确认后，CLI 对显式 ID 提交一次删除，再通过当前上下文的可见 key 元数据清单核实
该 ID 不再出现。核验通过才返回 `data.resource`，不返回 raw value；结果未知时不重发删除。
调用方应先取得授权，并使用 `access create` 保存的 id。

### 终端输出与后续操作

显式 `--output json` 与 `--pretty` 同时出现时，CLI 在执行前报告参数冲突。
配置提示和部署进度写入 stderr，最终 JSON 的 stdout 不混入交互文字。
Pretty 配置视图展示 profile 名称、连接设置及密钥是否已配置，不展示管理密钥；
`api-keys create --pretty` 交付新建密钥的一次性原文。Pretty apply 分别展示资源身份、
持久化配置核验与就绪结果，不能用这些结果代替受限生成验收。

Launch 的后续命令保留显式 profile、组织选择和已选部署、等待参数。普通操作最终错误
中的恢复命令也保留这些环境选择。Launch/apply 在输出 JSONL 错误事件和保存私密回执前
完成处理，使两者与最终结果中的恢复命令一致；原有公开服务器地址不变。这只调整操作
指引，不修改已批准计划、写入结果或重试规则。继续操作时仍应
使用原 profile 内容和环境变量；指引不携带凭据，也不改变配置的覆盖顺序。
已有模型变更计划拒绝新部署专用选项，不再静默忽略。`--change-json` 与 `--change-file`
在 HTTP 请求前拒绝重复键、非有限数值及超过 8,000,000 字节的输入；普通变更文件不要求
私密权限。快照和回执的私密文件校验保持不变。

<a id="spec-architecture"></a>
## 结构设计

现有模块按领域子包组织如下：

```text
gpustackctl (src/gpustack_ctl/)
├── 输入
│   ├── argv                               命令和参数
│   ├── profile                            保存的 GPUStack 连接配置
│   ├── environment                        环境变量
│   └── stdin                              标准输入
│
├── 命令入口
│   ├── commands/*                         解析命令并校验 CLI 参数
│   └── deploy/launch_deployment.py        处理 deploy 的终端交互
│
├── 模型解析与来源
│   ├── models/model_resolution.py         查找模型候选
│   ├── models/model_inspection.py         读取精确模型引用的信息
│   └── models/sources/*                   Hugging Face / ModelScope / local_path 解析
│
├── 部署规划
│   ├── deploy/deployment_preparation.py   校验模型来源并准备 plan
│   ├── models/model_evaluation.py         准确请求和呈现 Server 评估
│   └── deploy/planner/*                   绑定审阅规格、评估、plan hash 与创建请求投影
│
├── 部署执行
│   ├── deploy/deploy_executor.py          校验已确认的 plan 并执行 apply
│   ├── deploy/creation_verification.py    投影并回查创建后的持久化配置
│   ├── deploy/deployment_readiness.py     轮询 model 和 route，返回超时诊断
│   └── deploy/readiness_observation.py    集中判断 model 与 route 的 ready 结论
│
├── 状态与运维
│   ├── models/model_observation.py        读取 model、instance、route 和日志
│   ├── runtime/runtime_evidence.py        使用同一组规则分析日志和等待结果
│   └── models/model_management.py         执行 scale、update、stop 和 delete
│
├── 推理接入与测量
│   ├── resources/access_management.py     生成推理接入信息，并管理受限的 API key
│   ├── inference/inference_protocol.py    共享有界响应解析和完成语义
│   ├── inference/inference_smoke.py       执行一次受限推理验证
│   └── inference/benchmark.py             执行固定负载的有界基准测试
│
├── 调优记录
│   ├── models/configuration_snapshot.py   保存版本化脱敏配置快照
│   ├── deploy/change_plan.py              定义已有部署变更/恢复计划契约和字段校验
│   ├── deploy/deployment_change.py        生成和执行已有部署变更/恢复计划
│   └── deploy/deployment_identity.py      统一部署身份投影和 target 漂移比较
│
├── GPUStack 通信
│   └── clients/*                          GPUStack API 客户端和 HTTP 请求
│
└── 核心与输出
    ├── core/errors.py                     错误码和异常映射
    └── output/*                           输出 JSON envelope 或分域终端可读格式
```

创建与验收复用同一份字段投影：`mode`、`quantization` 和空 `gpu_filters` 留在评估记录，不进入创建请求或持久化核验。非空 `gpu_filters` 仍阻塞执行，实际参数、环境设置和身份字段仍需核验。配置匹配不代表运行参数已生效。

## 测试

### 自动化测试

- 当前全量本地测试、Ruff、compileall、shell 语法和差异检查由
  `scripts/run_tuning_release_gate.sh` 统一执行，并写入私有、不可覆盖的版本化 evidence JSON。
  默认仅检查本地，live 为 `unverified` 并退出 2；即使环境中存在凭据，也不会启动线上测试。
  显式传入 `--live`、本地检查全部通过且管理凭据可用时，才执行破坏性的 local_path 验收。
  post-MVP 调优验收单独保持未验证，不因 MVP 测试通过而自动通过。
- 静态检查结果按所测构建保存在对应证据中；历史通过不代表后续改动自动通过。
- 文档契约测试覆盖命令、参数、错误码和运行时 Skill 内容。

### 真实环境测试

2026-10-06 至 2026-10-07，主工作区 `gpustackctl 0.1.0` 在根目录 `.env` 指定的 `<GPUSTACK_URL>` 上取得了新的固定构建证据。实际地址保存在私有回执中；历史运行不代表当前服务状态。`7fd0737` 在 GPUStack Server `v2.3.1` 上的当前记录见[验证摘要](../release/validation.md)。

- MVP 验收：wheel SHA-256 `2e0f50fe1e7256b35fcd93376b71bda5c4edd593142aeb446009aacd279c48bb` 完成 2,810 项源码测试、256 项子测试及独立安装验证，`local_path`／vLLM 同目标生成与临时资源清理通过。
- SGLang 小模型验收：同一 wheel 验证 SGLang 0.5.15.post1 的生成与清理。首个 30 秒超时仍为失败；另一个 90 秒上限用例通过，不能据此判定首轮超时根因。
- 全命令检查：同一 wheel 执行 63 个公开叶子命令、155 次调用，结果为 57 通过、2 失败、3 本地拒绝、1 部分验证。vLLM 参数变更后恢复、SGLang 终端 launch 与生成取得证据；native target fallback／delete 为 HTTP 404，跨 cluster 默认切换未验证。
- 最终修复核验：wheel SHA-256 `f99aa18f18f81698df9e1034f239581cfb61be38dd9bc1b264cef0ee82af22e4` 完成 2,873 项源码测试、256 项子测试和 125 项安装入口及辅助测试。实机仅执行 `routes list`、`access show` 两次只读调用，provider route 名称核验通过；该 wheel 未重跑 vLLM／SGLang 生成，本轮也未复验 Python 3.11／Linux。

全命令检查的 Server OpenAPI 为 `v2.2.3`，build digest 未取得。两个后端使用已有小模型缓存，不覆盖新的远端模型下载。临时资源已清理；原有三个模型测试前后已停止，未执行启停。已观察配置不变，但原模型快照缺少部分完整恢复字段，不能据此宣称完整恢复通过。

以下为 2026 年 8 月历史记录，保留当时的行为和失败，不作为最终修复版的验收。

2026-08-17，CLI 在内网测试 GPUStack 服务上验证了配置、resolve、inspect、plan、apply、
生命周期、access 和交互式终端 launch。验证结果如下：

- Hugging Face、ModelScope、Catalog 的 resolve/inspect/plan，以及 local_path 的 inspect/plan 通过。
- ModelScope candidate 成功进入真实 plan/apply；model、instance 和 route 都被创建。
- `models list/status/logs/wait/scale/stop/delete` 真实执行，最后完成清理。
- `access create/show/revoke` 真实执行，scope 和 allowed model names 得到验证。
- 交互式终端 launch 的 review 和 cancel 路径通过，确认前没有写入 GPUStack。
- VRAM 压力计划会返回 `resource_remediation`，列出可人工停止、恢复和重新 plan 的命令；CLI 不会自动停止已有模型。
- vLLM 和 SGLang 对测试 LLM 可部署；MindIE 因 NVIDIA 硬件被阻止，VoxBox 因模型类型被阻止，并保留 vLLM fallback。

当时的 ModelScope apply 在 600 秒内没有 ready：模型文件达到 100%，vLLM instance
仍为 `starting`，route target 为 `unavailable`。服务也出现过 read connection refused。
CLI 只重跑安全的读操作，没有盲目重试写操作。

2026-08-19 的只读复核继续使用现有部署，没有创建测试模型。`models logs` 和
`models wait --wait-timeout 0` 都正确报告 `model_files_downloading`；临时管理 key
已撤销，服务端没有留下测试 key。

2026-08-24 又在同一服务上执行发布检查。能力检查、ready 状态检查、ModelScope、
Hugging Face、`local_path` 规划和 scoped key 清理均通过。交互式终端 `deploy launch` 完成了
候选选择、计划确认和真实 apply，创建的 ModelScope 实例在等待窗口内仍为 pending，
随后返回超时诊断。CLI 删除了测试模型和 route target，并撤销了临时 key。

2026-08-30 在 `<GPUSTACK_URL>` 上进行了只读复核。针对
`huggingface:shawnw3i/Huihui-Qwen3.8-27B-abliterated-AWQ-MTP` 的 throughput plan 返回
`blocked`：已知权重下限约 18.65 GiB，ready GPU 当前可分配约 3.84 GiB，
`resource_remediation` 识别出正在运行的 model `id=26`，并提供了停止、恢复和重新 plan 命令。
本次没有停止、删除或 apply 任何模型。随后只读执行
`models wait --id 28 --wait-timeout 1800`，GPUStack 返回 `No suitable workers` 后约 3 秒即得到
`user_action_required`，详情为 `reason=readiness_blocked`，没有等待完整 timeout。

受环境影响的事项：

- Runner 镜像拉取和 worker readiness 仍可能让首次部署超时。
- Hugging Face 大模型下载时间可能超过 smoke 窗口。
- 控制机可见的 local path 不一定对 worker 可见。
- Catalog filtering、organization context 和 effective route name 仍依赖上游服务能力。
- 交互式终端 launch 的确认和 apply 已验证；ready 结果仍受 Runner 拉取和 worker readiness 影响。

### 已知限制

- `deploy` 会话内的 backend picker。
- 隐式选择来源、凭据恢复或盲目重试。
- Skills 打包和完整 GPUStack 控制面覆盖；已有查询与维护按支持矩阵维护。

除非调整 MVP 范围，否则这些能力暂不实现。

### 维护与待验证事项

维护以 `0.1.0` 和具体用户问题为起点，整套重构仍暂停。已有 Worker／Cluster／GPU Device 查询、部分维护、有界 benchmark 和模型评估不再列为“待接入”。实现命令不自动扩大首版认证范围，详见[支持矩阵](../contracts/upstream-support-matrix.zh-CN.md)。

| 待验证或延期事项 | 完成条件 |
| --- | --- |
| 最终修复版的实机部署（历史项，10 月 7 日 `v2.2.3` wheel） | 为同一固定构建取得受影响的就绪、生成和清理证据；不沿用旧 wheel 的通过结论。`7fd0737` 的记录见[验证摘要](../release/validation.md) |
| 独立 D1-D3、托管 CI 与发布 | 独立操作者和对应交付组合分别记录结果；发布批准单独记录 |
| target 追加、Worker／Cluster 删除 | 不属于 `81` 命令 CLI（`execution_restrictions: {}`，没有本地阻塞存根），在 GPUStack Web UI 或 IaC 中处理；重新纳入前需核实现有 Server 的影响与并发保障 |
| native target fallback／delete | 现有 Server 返回 HTTP 404；作为外部接口限制保留，待接口可核实时复验 |
| 跨平台支持 | 分别验证安装、配置权限、信号、终端和日志流；可安装性不证明所有平台受支持 |
| backend picker、Keyring、更多来源、Skills 打包与安装器 | 保持延期，只按具体需求重新评估，不纳入自动开工计划 |

不再沿用早期按天数估算的扩展路线。后续投入取决于具体需求、现有接口和可用验证环境。Server、Worker、backend 的补丁、fork 和上游实现任务不属于本项目，见 [ADR-0020](../adr/0020-cli-only-project-boundary.md)。

<a id="spec-glossary"></a>
## 术语

| 术语 | 含义 |
| --- | --- |
| candidate | `models resolve` 返回、由用户选定后交给 plan 的模型引用 |
| model set | Catalog 中的一组模型规格，plan 需要从中选择可执行 spec |
| plan | 绑定一次准确部署请求、Server 评估、审阅规格和校验 hash 的 JSON 文件 |
| apply | 校验并执行已确认的 plan |
| route | GPUStack 暴露推理访问的路由 |
| readiness | model instance 和 route target 都报告 ready 的状态 |
| 交互式终端 | 可以显示提示并读取用户输入的终端 |
| scoped inference key | 限制为 inference scope 和指定 model names 的 API key |
| Skill | Agent 调用 CLI 时使用的运行时说明 |

<a id="spec-appendix"></a>
## 配置需求

| 命令类型 | 是否需要 GPUStack URL/key |
| --- | --- |
| `configure`、`config get`、`config list` | 否 |
| 只查询 Hugging Face/ModelScope 的 `models resolve` | 否 |
| Hugging Face/ModelScope/local-path `models inspect` | 否 |
| Catalog resolve/inspect | 是 |
| `deploy plan`、`deploy apply`、交互式终端 `deploy` | 是 |
| 脚本或 CI 中的裸 `deploy` | 返回后续命令，不执行 GPUStack 配置检查 |
| 无终端 `deploy --spec-file`／`--model`（`--no-input`）与非 TTY 裸 `models`（回退 `models list`） | 是 |
| `models list/wait/status/logs/scale/stop/delete` | 是 |
| `access create/show`、`api-keys delete` | 是 |

### 后端保存与运行证据

原生参数的取值由 Server 和引擎判断。CLI 保存原 argv，支持一个分离值的 `--flag value` 和点号选项路径，不按后端名称设置类型或取值名单。格式错误报告 `invalid_backend_parameters`，凭据参数报告 `redacted_secret`，已知代码加载入口报告 `unsafe_value`。重复参数、一个选项的多个分离值、短选项和位置参数仍不在保存语法内。启动日志无法确认的选项列在 `unverified_runtime_fields`，不因此阻断配置写入。

固定实例的 rollout 与启动日志解析分开。操作保留确认、目标校验和一次性写入记录，完成后运行配置仍为 unknown。`runtime/vllm_runtime.py` 封装已有 vLLM 日志证据；SGLang 的运行参数核验和相关归因测量仍未支持。rollout 或普通 smoke 成功不能代替生效证明。

`backends {list,catalog,get}` 在 CLI 中保持只读，自定义推理后端的创建、更新和删除由 GPUStack Web UI 或 IaC 管理。部署依赖绑定遵守[命令契约](../contracts/cli-command-contract.zh-CN.md#后端与部署依赖)：优先精确匹配名称，保留内置别名兼容，不把大小写不同的自定义名称合并成同一身份。模型可空字符串字段区分空字符串与 null，不暗中替换。

rollout 与验证记录先以非阻塞方式打开，再检查普通文件，避免等待 FIFO 写入方。私有输入还核对所有者、权限和单一硬链接；符号链接不作为记录输入。
