# GPUStack CLI MVP 概览

<a id="brief-purpose"></a>
## 为什么需要这个 CLI

GPUStack 已经提供模型发现、部署、观察和访问所需的控制面 API，但主项目
目前没有覆盖本 MVP 工作流的 CLI。直接调用 API 还会让每个用户、脚本和
大模型 Agent 分别实现参数校验、错误处理和输出解析。

首版按[支持矩阵](../contracts/upstream-support-matrix.zh-CN.md)认证部署流程，已有命令按各自支持范围维护。日常基线为 `0.1.0`，整套重构已暂停。许可证、维护归属和发布决定见交接清单。

历史上 10 月 6 日至 7 日固定构建在 Server `v2.2.3` 上完成 vLLM／SGLang 小模型生成与清理；63 个命令检查为 57 通过、2 失败、3 本地拒绝、1 部分验证。10 月 7 日的最终修复版另有源码、安装验证及两次实机只读复验，未重跑生成。这些记录限于各自 wheel 和 `<GPUSTACK_URL>`，不授予新组合发布资格；`7fd0737` 在 `v2.3.1` 上的当前记录见[验证摘要](../release/validation.md)。独立 D1-D3、托管 CI 和发布批准仍需按[发布清单](../release/mvp-release-checklist.zh-CN.md)取得证据。

`gpustackctl` 提供一条确定的调用路径：

```text
用户 / Agent / CI
        |
        v
GPUStack 运行时 Skill -> gpustackctl -> GPUStack client / HTTP API
```

CLI 负责准确输入、校验、写操作和结构化结果。Skill 是给大模型 Agent
使用的操作说明，负责告诉 Agent 何时调用命令、何时请用户决策。GPUStack
仍然是控制面和权限边界。

它不是基础设施即代码工具。`plan` 是一份可审核、可交给 `apply` 执行的 JSON
部署计划。MVP 不保存资源状态，也不做持续对账。

部署验收还要求在同一新部署上明确执行受限的 `models smoke`，并清理验收创建的临时资源。
下方 access 步骤仍是独立命令，`deploy` 不隐式发送推理。local_path gate 已实现
同目标生成与清理，并有本地 CLI/回环 HTTP 覆盖；2026-09-20 安装包验收
限定于记录中的构建和目标。2026-09-21 状态
是历史观察；新构建按[交付清单](../release/mvp-release-checklist.zh-CN.md)独立验收。契约见
[验收设计](deployment-acceptance-and-recovery-design.zh-CN.md)。

[ADR-0017](../adr/0017-server-authoritative-deployment-evaluation.md) 的新部署迁移已进入实现：交互部署与分步 plan/apply 共用 Server 评估，首版计划 v1 保留原输入、建议差异、一份准确规格及具体阻塞原因，不再执行本地兼容性与资源排名。[ADR-0021](../adr/0021-single-interactive-deployment-entry.md) 记录单一人工入口，新产物的真实服务验收独立记录。

<a id="brief-workflows"></a>
## 三条核心流程

### 终端用户流程

```text
deploy
  -> 输入模型引用或 @PATH 原生规格路径
  -> 明确选择集群
  -> 选择 candidate
  -> 在所选集群上取得 Server 评估
  -> 检查一份 plan
  -> 审阅准确规格后执行、再次评估，或者取消
  -> 等待模型和 route ready
  -> 单独执行 access create
  -> 按授权运行受限 models smoke
```

运行 `gpustackctl deploy` 后输入模型引用或 `@PATH` 原生规格路径，再选择可见集群。也可用 `--model` 或 `--cluster-id` 提前提供输入。CLI 要求明确选择集群，不自动选择。

连接配置可用后，人工部署的简短入口是 `gpustackctl deploy --model qwen3 --cluster-id 1`。
把示例 ID 换成实际集群。根帮助分别列出人工和自动化入口；参数较多的命令按工作流分组，见[按工作流查看帮助](../contracts/cli-command-contract.zh-CN.md#按工作流查看帮助)。

观察部署可使用 `models status demo`、`models logs demo`；接入配置使用 `access show demo`。
保存配置快照可使用 `models snapshot create demo --save-to baseline.json`，这里的 `demo` 是 route 名称。
`-o json` 选择机器输出，`deploy apply -f plan.json --confirm` 执行已审阅的计划。
名称、ID 和文件短参数的范围见[简短参数和明确目标](../contracts/cli-command-contract.zh-CN.md#简短参数和明确目标)。

`candidate` 是模型解析得到的候选引用，`route` 是 GPUStack 对外提供推理访问的路由。裸 `deploy` 会在终端中显示提示并读取用户输入，只在确认后写入资源；没有交互输入时，裸 `deploy` 只返回后续命令，不会部署。无终端场景下，`deploy --spec-file PATH`（含始终按无终端执行的 `-`）或精确匹配的 `deploy --model REF --cluster-id ID` 需提供 `--yes`/`--confirm`（或 `--dry-run` 预览），并拒绝模糊或多候选解析。纯 CLI 场景不需要 LLM。

### Agent 或 CI 流程

```text
models resolve
  -> 按需 models inspect
  -> deploy plan
  -> 用户或策略确认保存的 plan
  -> deploy apply --confirm --wait
  -> access create/show
  -> 按授权运行受限 models smoke
```

Agent 和脚本使用 JSON 格式和基础命令。CLI 不内置
大模型，不推断用户已经批准，也不会在 plan 审核后静默换用另一个模型。

当用户说“部署 qwen3”时，LLM Agent 负责理解这句话，并调用
`gpustackctl models resolve qwen3`。CLI 查询候选模型并返回 JSON，
不调用 LLM。用户确认候选后，Agent 再调用 `deploy plan --candidate-id ...`。

### 故障和继续处理流程

```text
wait_timeout 或等待被中断
  -> models status
  -> models logs
  -> models wait
```

超时不等于创建失败，只表示没有在指定时间内确认 readiness（就绪状态）。
CLI 会返回模型标识、结构化诊断信号和后续命令。调用方应先检查远端状态，
再决定是否执行新的写操作。

<a id="brief-scope"></a>
## MVP 边界

| 第一版包含 | 第一版明确不做 |
| --- | --- |
| 命名本地 profile 和环境变量覆盖 | Keyring 或 secret manager 集成 |
| Catalog、Hugging Face、ModelScope 和显式 `local_path` 的发现与检查 | 更多模型来源 |
| 简单 JSON `plan -> confirm -> apply` 流程 | IaC 状态、锁、refresh、持续对账或事务恢复 |
| 交互式终端引导式 launch 和非交互基础命令 | 无人值守的 `deploy` 或内置 Agent 循环 |
| 模型/route readiness、status、logs、限时诊断与显式 `--progress jsonl` | 自动性能调优 |
| 基于 route 的 scoped inference key（限定模型范围的推理密钥） | GPUStack 通用管理或完整 API 覆盖 |
| scale、stop、delete、list、wait 和 key revoke 作为运维扩展 | Skills 打包和自动安装 |

第一版要求已声明的部署流程完成同目标就绪、受限生成和验收资源清理。

`route-targets create`、`workers delete`、`clusters delete`（以及集群、后端、外部供应商写入、辅助模型命令与服务端 `benchmarks`）已从 CLI 中排除（`execution_restrictions: {}`），改由 GPUStack Web UI 或 IaC 管理。历史 `v2.2.3` 上 native target fallback／delete 的实机 HTTP 404 保留为该构建的失败记录；CLI 不通过父 route 全量替换绕过限制。

更新模型前，`capabilities` 可列出 Server 实际请求的字段定义和已有 CLI 选项。
新增字段通过 `models update --patch-file` 校验后写入；这项适配不自动扩展部署规划或
完整恢复范围，详见[支持矩阵](../contracts/upstream-support-matrix.zh-CN.md#schema-适配范围)。

部署 MVP 之后的调优验收按 [ADR-0015](../adr/0015-supervised-tuning-scope.md)从有人监督的
固定文本负载开始。共享模型调优需满足完整影响、停机和恢复条件；构建未知时按候选所需
证据判断。这是已确定的范围，调优验收仍需完成，不增加基础部署 MVP 的发布前提。

<a id="brief-safety"></a>
## 安全和交互规则

- discovery、inspect、status、logs、list 和 wait 读取状态；新部署 plan 执行主动 Server 评估，不创建部署。
- 部署必须使用已经审核的准确 plan，`apply` 不会静默重新规划。
- 交互式终端中的 launch 只在用户明确选择后写入；脚本、管道和 CI 中的裸 `deploy` 不等待输入也不写入。无终端部署需提供 `--spec-file`（`-` 始终按无终端执行）或精确匹配的 `--model` + `--cluster-id`，并附带 `--yes`/`--confirm`（或 `--dry-run` 预览），同时拒绝模糊或多候选解析。
- 创建模型前会校验 plan 版本、hash、过期时间、审阅规格、来源和目标身份。
- readiness 必须同时有模型和 route 证据。创建请求成功不等于模型已经 ready。
- 远端写入结果不明确时不能盲目重试，应先查询远端状态。
- 接入名称需通过一致的 route／消费视图／owner 证据核验；矛盾响应停止创建 key 与推理，详见[接入规格](gpustack-cli-mvp-spec.zh-CN.md#spec-access)。
- `access create` 返回新建的 inference scope key，不会返回管理 key。这个
  原始值属于敏感信息，并且可能只显示一次。
- 当前 profile 文件权限为仅用户可读写的 `0600`，但管理 key 仍以明文
  保存。Keyring 支持明确延期。
- 自动化读取 stdout 的最终 JSON；配置提示和 launch 进度写入 stderr。
- `api-keys delete --id ID --yes` 在终端和非交互调用中都要求显式确认。输出和后续操作规则见[CLI 规格](gpustack-cli-mvp-spec.zh-CN.md#终端输出与后续操作)。
