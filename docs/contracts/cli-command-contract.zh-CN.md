# CLI 命令与交互约定

先配置连接并确认实际目标，再审阅计划、执行部署和取得访问方式。CLI 执行明确获授权的操作；GPUStack Server 负责鉴权、调度和资源状态。Agent 按 Skill 理解目标、研究参数并解释结果，不绕过 CLI 的校验。

[English](cli-command-contract.md)

`capabilities` 中的 `execution_restrictions` 当前为空对象 `{}`（`0` 个本地阻塞存根）。服务端 `benchmarks`（`/v2/benchmarks`）、基础设施增删改（`clusters`、`backends` 与 `model-providers` 写入，以及 `workers {delete,label-options,labels,privatekey}`）、辅助模型命令（`models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}`）与 `route-targets create` 已排除在 CLI 之外，由 GPUStack Web UI 或 IaC 负责（有界调优与基线恢复使用客户端 `models benchmark --trials` 与 `models snapshot` + `restore-plan`）。
详见[本地节点维护](../specs/gpustack-cli-mvp-spec.zh-CN.md#本地节点维护与-fallback)。

## 连接并确认目标

在全新环境中，用候选 wheel 和配套的 `constraints/mvp.txt` 安装，步骤见[交付清单](../release/mvp-release-checklist.zh-CN.md)。版本号不唯一标识候选，交接时应保留 wheel 与 Skill 的摘要。

```sh
gpustackctl configure --profile dev --url https://gpustack.example.com \
  --api-key-file /private/path/management.key --no-input
gpustackctl --profile dev config get --pretty
gpustackctl --profile dev config check --pretty
gpustackctl --profile dev status --pretty
gpustackctl --profile dev clusters list --pretty
```

示例地址、ID 和文件路径都需要替换为实际环境。

### 凭据文件与本地 Profile

`--api-key-file` 接受三类受控凭据布局，同时拒绝任意或链式符号链接、可写密钥文件或目录、多硬链接与 FIFO（返回 `credential_input_invalid`）：

| 凭据布局 | 权限与属主要求 |
| --- | --- |
| 私有普通 UTF-8 文件 | `0600` 或 `0400`，当前用户拥有，单硬链接 |
| 只读挂载密文文件 | `0444`、`0440` 或 `0400`，位于不可写且属主为 `root` 或当前用户的目录 |
| Kubernetes `Secret` 卷挂载 | `atomic_writer` 标准 `..data` 符号链接结构（通过 `lstat` 核验 `..data` 同级目录链接、不可写挂载目录与支持嵌套子路径的后备目录） |

- `configure --api-key-stdin` 仅从管道读取，不从终端读取；显式密钥限制为不超过 8192 字节的单个非空 UTF-8 token（不含内部空白或控制字符）；`--api-key`、`--api-key-file`、`--api-key-stdin` 互斥。
- 交互终端缺项时通过隐藏输入填写密钥，`--no-input` 直接返回缺项错误；已提供完整输入时不再追问可选的 profile 和组织 ID。
- 配置以 `0600` 权限原子保存。默认 `configure`（未传 `--check` 或 `--check-tenant`）与 `config get` 全程离线；传入 `--check` 或 `--check-tenant`（可选 `--read-timeout SECONDS`）时先保存本地 profile，再执行只读 `config check` 诊断（成功返回 `data.check` 与核验摘要，远端检查失败时在 `exc.data` 中保留 `saved_profile`）。
- 含密钥的 `config.toml` 只从 `0600`、当前用户所有、单硬链接且父目录不可被组或其他用户写入的普通文件读取（父目录为符号链接同样拒绝）；权限不符返回 `config_credentials_not_private`，记录当前 `mode` 并给出 `chmod 600 <path>` 指引，不静默修改。

### 连通性诊断与集群概览

| 命令 | 检查范围 | 关键行为与错误码 |
| --- | --- | --- |
| `gpustackctl config check` | `config_file`（权限与 TOML）、`tls_and_proxy`（URL、`SSL_CERT_FILE`、代理）、`server_openapi`（`/openapi.json` 与 `server_version`）、`management_auth`（`/v2/clusters` 与 `visible_clusters`） | 只读（`read_only=true`、`inference_request_count=0`），支持 `--read-timeout SECONDS`，不回显密钥且不发 `/v1` 请求。失败时保留 `data` 分项报告并给出 `gpustackctl configure` / `gpustackctl config get` 指引；本地配置问题退出码 3（`config_error`），HTTP `401`/`403` 返回退出码 4（`remote_access_denied`），传输/TLS/5xx 返回退出码 4（`remote_unavailable` 或 `api_error`）。 |
| `config check --check-tenant` | 追加 `tenant_scope`（`/v2/users/me`、`/v2/users/me/organizations` 与 API 密钥归属） | `--organization-id` 或 `GPUSTACK_ORGANIZATION_ID` 不在成员列表时警告 `organization_scope_not_in_memberships`，被固定租户密钥覆盖时警告 `organization_header_ignored_by_pinned_key`。 |
| `config check --probes` | 追加 `server_probes`（未带版本前缀的 `GET /healthz`、`/readyz`、`/version`） | `200` 记为 `ok`，`404` 记为 `not_exposed`（不影响 `healthy`），5xx/未就绪/传输故障记为 `degraded` 并警告 `server_probes_degraded`；`--pretty` 输出 `Server probes` 区块。 |
| `gpustackctl config whoami` | `/v2/users/me`、`/v2/users/me/organizations` 及指定组织 ID 时的密钥归属 | 只读（`read_only=true`、`inference_request_count=0`），支持 `--read-timeout SECONDS`；两个身份端点均失败时返回退出码 4。 |
| `gpustackctl status [--cluster-id ID]` | `/v2` 下的 `clusters`、`workers`、`gpu_devices`、`models` 与 `model_routes` | 只读概览，支持 `--read-timeout SECONDS`。`--cluster-id ID` 过滤集群、Worker、GPU 与模型（不存在报 `cluster_not_found`），路由保持租户全局范围（`scope="tenant"`、`filtered_by_cluster=false`），此时 `healthy` 与 `attention` 不计入未按集群过滤的租户路由。单个分段 `403`/`404` 局部降级（`observed=false`、`degraded_sections`、`status_section_unavailable`）；`401`、传输错误或全部失败返回 `APIError`。输出汇总 `healthy`、`clusters.not_ready`、`WorkerStateEnum`、`maintenance.enabled`、显存与利用率、模型就绪数、`routes.stopped`（零目标且非 `invalid` 的路由）和脱敏 `attention` 项（`--pretty` 输出 `Overview`、GiB 显存水位、租户路由范围、`Clusters` 表格、最多 8 条 `Attention needed` 与 `Warnings`）。 |

### 环境变量覆盖与本地 Profile 管理

- 环境变量优先于 profile 中的值；默认 profile 选择顺序为 `--profile` > `GPUSTACK_PROFILE` > 配置中的 `default_profile` > `"default"` > 唯一已配置 profile。
- 当环境变量同时提供 `GPUSTACK_URL` 与 `GPUSTACK_API_KEY` 且未指定 `--profile` 或 `GPUSTACK_PROFILE`（`pure_env_override`）时，`config check`、`config list`、`config get` 与 API 命令跳过 `0644` 或缺少 `default_profile` 的 `config.toml` 阻断（`config check` 仍给出 `chmod 600 <path>` 警告与有效后续命令）；部分环境变量覆盖或显式指定 profile 时继续严格校验 `config.toml`。
- `--organization-id` 优先于环境或 profile 中请求的组织范围，仅表示请求范围，不证明密钥实际所属租户。`config get` 同时显示生效值、保存值与 `data.sources`，管理密钥只显示来源或是否存在，不输出原文。
- 只设置 `GPUSTACK_URL` 而沿用另一个服务器的 profile 密钥时，CLI 在连接前拒绝；切换服务器应同时提供对应 `GPUSTACK_API_KEY` 或选择对应 profile。
- `gpustackctl config clear-key production --yes --no-input` 清除本地保存的密钥（保留地址、组织和默认选择）；`gpustackctl config delete production --yes --no-input` 删除整项本地 profile 并在需要时更新默认选择。两者均离线执行，不影响环境变量、其他 profile 或远端密钥；历史上保存过的旧密钥若留在 Git、终端历史或备份中需单独清理与轮换。

切换本地默认配置使用 `gpustackctl config use production --no-input`，目标 profile 需要事先存在。切换只修改默认选择，保留所有 profile 的设置和凭据，不访问服务器，也不需要重新输入密钥。随后执行 `config get` 核对环境变量覆盖。

配置、推理和 `access show` 共用显式凭据输入校验。密钥文件遇到 FIFO 会直接拒绝，不等待写入端；不安全的链接和权限同样被拒绝。管道输入中的无效 UTF-8、超长、空白或多行 token 返回输入错误。即使没有 `--no-input`，也不把交互终端当成密钥管道。`GPUSTACK_INFERENCE_API_KEY` 中的推理密钥遵守相同 token 校验，但通过校验不代表取得推理授权。只有确实要把密钥原文放入接入示例时，才给 `access show` 提供 `--api-key-file inference.key`。

连接 URL 需要有效的 HTTP(S) 主机与端口，不接受内嵌用户信息、查询参数、片段或空白。新配置和远程命令遇到这些形式时拒绝执行，错误不回显原地址。查询旧 profile 或环境变量时，展示会去掉 URL 中的凭据；无法解析的地址显示为 `[invalid URL]`，不改写保存值。

配置文件限定为不超过 1,000,000 字节的普通 UTF-8 TOML 文件，prompts 文件限定为不超过 8,000,000 字节的普通 UTF-8 文件。两者不跟随符号链接，也不等待 FIFO 写入端。坏配置返回 `config_error`，坏 prompts 或计划 stdin 返回输入错误，不再报内部异常。显式 stdin 输入按字节限量并拒绝终端；管道生产者仍需关闭输出，字节上限不代表限制了生产者的等待时间。

## 按工作流查看帮助

### 查找命令和请求字段

连接配置尚未完成时，可以先列出 CLI 命令：

```sh
gpustackctl capabilities --local --pretty
```

本地模式不加载连接设置，也不建立客户端。JSON 的 `data.scope.local=true`；`data.environment.capabilities.cli.commands` 列出已注册的命令、说明和 `help_command`。`execution_restrictions` 当前为空对象 `{}`（`0` 个本地阻塞存根，响应仍保留该字段以稳定结构）。命令存在不能证明 API 可用或账号有权限；Server、permissions 和 runtime 保持 `unknown`。`cli.features_scope=summary` 说明简短功能列表的粒度，`api_surface.entries` 仍按 API 工作流分组（`44` 项）。

传入 `--schema` 可离线导出参数结构：

```sh
gpustackctl capabilities --local --schema --no-input --output json --compact
gpustackctl capabilities --local --schema --command "deploy plan" --pretty
```

该模式保持离线（`scope.local=true`、`scope.schema=true`），默认输出精简 schema，同时在 `cli.global_options` 中提供全局选项结构：

- 默认输出精简定义；传入 `--full-schema` 时输出完整参数说明与显式空 `required` 数组。
- `cli.commands` 中的每条命令包含 Draft 2020-12 `arguments_schema`、`flags`（或 `--full-schema` 下的 `options`）、可选的 `mutually_exclusive_groups`、`side_effect` 对象（`effect` 取值为 `local`、`local_write`、`read`、`evaluation`、`inference`、`mixed` 或 `write`；`confirmation` 取值为 `none`、`yes` 或 `confirm`；`requires_settings` 为 `true`、`false` 或 `"conditional"`）以及可选的 `execution_restriction`（例如 `status="blocked"`）。
- `--command PATH` 接受空格分隔的命令路径或命令组前缀（例如 `"deploy"` 匹配全部 `deploy *` 子命令，也支持 `"deploy plan"`），设置 `scope.command`，且省略 `--schema` 时仍在匹配条目上保留 `side_effect`。
- 未识别的命令路径返回 `validation_error`（退出码 `2`、`reason=unknown_cli_command`）并附带 `suggested_commands`；未配合 `--local` 使用 `--schema`、`--full-schema` 或 `--command`（或传入空白 `--command`）返回 `argument_error`（`reason=capability_query_conflict`）。

配置连接后，只查询模型更新请求的字段：

```sh
gpustackctl capabilities --resource models --operation update --pretty
gpustackctl capabilities --resource models --operation update --field scaling_schedule --pretty
```

该模式只读取 `/openapi.json`，不遍历资源清单或探测写权限。结果保留 `observed_at`、
Server 版本和 schema 证据。读取 `data.environment.capabilities.server.model_update_fields`：
`details.path`、`details.method` 标明实际请求；`details.fields` 包含 `name`、解析后的
`schema`、`cli_flag` 和 `patch`。`--field` 按准确的顶层字段名筛选，并保留嵌套结构、
描述和可空性；它不表示点号 patch 路径。默认值和示例不进入结果。

请求未声明字段时，返回 `status=unknown`、`reason=model_update_field_not_declared`。
请求 schema 不可读或无法解析时保持 unknown，HTTP 权限拒绝保留 forbidden。
不能用响应字段推断可写性。`patch=true` 不证明写权限、部署可行、运行中生效或完整恢复。
这条定向查询目前只覆盖模型更新。

`--local`、字段查询和资源发现各自使用。`--resource` 与 `--operation` 需要同时提供，
`--field` 依赖二者。混用模式或附加资源筛选时，在加载配置前返回 `argument_error`，
原因为 `capability_query_conflict`。未选择新模式时，`capabilities` 保留原有资源发现行为。

### 稀疏输入示例

模型更新的私有 patch 文件可以包含：

```json
{"description": null, "backend_parameters": [], "env": {}}
```

这个示例清除可空的 description，并用空值整体替换模型的显式参数数组和环境变量映射。
省略字段保留现值。对象和数组整体替换，不合并内部条目。
这些值只说明输入含义，不是部署推荐。写入前查询字段并审阅被删除的设置：

```sh
gpustackctl capabilities --resource models --operation update --field description
gpustackctl models update demo --patch-file changes.json --yes
```

单个可空值也可以使用 `--patch-json '{"description":null}'`。同一字段不能同时由 patch 和显式选项提供。CLI 不提供自动补入默认值的模板生成器，输入示例也不代替可执行计划。

缺少连接配置仍返回 `config_error` 和原有 `details.missing` 字段。
提示同时给出 `gpustackctl configure`、选择已有 `--profile NAME` 和设置对应环境变量的入口。

### 部署和调优任务

已有连接配置时，日常使用从两个入口开始：

```sh
gpustackctl deploy
gpustackctl models
```

`deploy` 引导用户创建新部署。`models` 列出可见部署，用户按编号选择部署和观察任务：
查看状态、读取最近最多 200 行日志，或查看接入示例。部署列表同时显示 model ID 和集群，
同名部署按所选 ID 读取。多个实例需要选择日志来源；多个关联路由需要选择接入路由。
唯一关联路由可直接读取，不用把部署名称猜成推理名称。

菜单只读取信息。它不修改资源、创建密钥或发送推理。提示写入 stderr，结果写入 stdout；
`meta.command` 为 `gpustackctl models`，`data.task` 为 `status`、`logs` 或 `access`，
`data.selection` 保留所选 `model_id` 以及适用的 `instance_id` 或 `route_id`。
Pretty 输出复用对应任务的显示格式。选定部署的身份发生变化、路由关联消失或同名路由换了 ID 时，
本次观察停止。清单和后续读取不是 Server 原子快照。

菜单结束前显示相应的直接命令。熟悉目标后，可以直接执行 `models status NAME`、`models logs NAME` 或 `access show ROUTE`。非 TTY 或 `--no-input` 下的裸 `models` 会直接回退执行 `models list`（脚本调用建议显式传入子命令）。

部署后发现速度慢时，按以下任务使用已有命令：

| 要完成的事情 | 使用方式和判断依据 |
| --- | --- |
| 创建部署 | `deploy` 审阅模型和集群。后端原生参数较多时，输入 `@PATH` 私有规格文件。 |
| 判断为何慢或启动失败 | `models` 选择同一个部署，读取状态和日志。推理是否慢仍需单独测量。 |
| 保存调优前状态 | `models snapshot create ROUTE --save-to baseline.json`。检查快照报告的恢复缺项。 |
| 审阅参数变化 | `deploy plan --model-id ID --change-file changes.json`，随后用 `deploy apply -f PLAN --confirm --result-file receipt.json` 执行已审阅变更。 |
| 让新参数生效 | 变更需要替换实例时，使用 `models rollout plan/apply/status`；用 `models runtime verify` 核验所需运行证据和受限推理。配置保存成功不证明旧实例已使用新参数。 |
| 对比速度 | `models benchmark ROUTE --prompts-file prompts.txt --api-key-file inference.key` 测量固定负载。证明某次参数变化的效果还需运行时证据和对应试验参数。 |
| 恢复基线 | `models restore-plan -f baseline.json` 生成新计划，再按适用的执行、实例替换和 `models restore-verify` 流程验证。 |

表中的名称、ID、路由和路径需要换成实际值。推理、停机和写入仍需相应授权。
Agent 按 [调优 Skill](../../skills/gpustack-model-ops/references/tuning.md) 安排步骤并保存各命令的原生证据；
CLI 不从观察菜单自动执行后续写入或调优。每次测量的限额由相应命令检查。

### 缩短完整调优流程

先确认目标路由和推理授权，再保存基线。下面每条命令单独执行；读取结果后再决定下一步。
示例假设受限推理密钥已通过 `GPUSTACK_INFERENCE_API_KEY` 提供；也可继续使用
`--api-key-file` 或 `--api-key-stdin`。

```sh
gpustackctl models snapshot create ROUTE
gpustackctl deploy plan --baseline-snapshot BASELINE -f changes.json
gpustackctl deploy apply -f PLAN --confirm
gpustackctl models rollout plan -f RECEIPT
gpustackctl models rollout apply -f ROLLOUT --confirm --allow-downtime
gpustackctl models runtime verify -f RECEIPT --rollout-file ROLLOUT
gpustackctl models benchmark -f prompts.txt --runtime-receipt-file RECEIPT --rollout-file ROLLOUT --trials 2
```

`ROUTE` 是实际路由；`BASELINE`、`PLAN`、`RECEIPT`、`ROLLOUT` 分别替换为上一步返回的
`data.snapshot_file`、`meta.plan_file`、`meta.result_file`、`data.rollout_file`。
变更文件继续使用原有允许字段，不增加后端专属默认参数。无需替换实例的变更跳过 rollout，
运行核验和测速按变更影响决定是否需要该证据。负载和时限仍使用命令原有默认值或显式参数。

省去的参数有明确来源：

- `deploy plan --baseline-snapshot` 从已验证的基线读取省略的模型和路由 ID，
  并继续核对当前 Server、组织、配置与运行时。显式 ID 仍可提供，冲突不能覆盖基线检查。
- `deploy apply` 自动预留私有回执。文件输入成功后，回执的 `data.source_plan_file`
  保存原计划的绝对路径。实例替换规划、运行核验和恢复核验的 `-f RECEIPT`
  读取该计划，并核对计划内容、ID 和哈希；不需要再同时传两个文件名。
- 测速接受 `-f prompts.txt`。`--snapshot-file` 或运行证据可以提供省略的路由。
  `--runtime-receipt-file RECEIPT` 替代
  `--runtime-plan-file PLAN --apply-result-file RECEIPT`。运行时测量仍需显式设置
  `--trials 2..10`；省略时在配置检查和请求前报错，不自动增加请求数。

恢复时运行 `models restore-plan -f BASELINE`，审阅后执行新计划。
需要修复实例时，`models rollout plan -f RESTORE_RECEIPT --purpose recovery`
可使用恢复计划中记录的绝对快照路径；旧计划或相对路径仍需显式 `--snapshot-file BASELINE`。
修复后用 `models restore-verify -f RESTORE_RECEIPT --rollout-file RECOVERY_ROLLOUT` 核验。

计划、快照和回执仍是独立的原生文件。保留原计划及其位置；移动文件后使用原来的
`--plan-file PLAN --apply-result-file RECEIPT` 明确指定。旧回执、stdin 或内联计划产生的
回执没有文件关联时，也使用这组参数。CLI 不查找“最新计划”，不从失败或未知写入回执继续执行。

### 查找详细参数

连接配置可用后，终端用户可以运行以下命令选择模型并审阅部署计划。示例集群 ID 需要替换为实际目标：

```sh
gpustackctl deploy --model qwen3 --cluster-id 1
```

Agent 和 CI 使用 `deploy plan` 与 `deploy apply --confirm`，在两次调用之间审阅计划。
根帮助分别列出人工部署、自动化部署、已有部署观察和接入信息入口。子命令帮助先给出操作含义及示例，再列详细参数。
`deploy plan`、`models update` 和 `models benchmark` 使用简短的用法摘要，完整参数放在下面的分组中。

### Shell 补全

运行 `gpustackctl completion SHELL`（或 `--shell SHELL`）输出补全脚本，支持 bash、zsh、fish 和
PowerShell。候选来自已注册的命令名、长选项、明确的选项枚举值以及本地离线 profile
名称（用于 `--profile`、`config use`、`config clear-key` 和 `config delete`）。全局选项
（含禁用窄终端表格截断的 `--wide`）与位置目标保留所选命令层级；脚本在 bash 中支持 `--option=value` 写法，在 zsh 与 fish 中
对文件路径参数回退到 shell 文件补全。补全不发送远端请求，也不查询资源名称。每个 shell
会话加载一次：

```sh
eval "$(gpustackctl completion --shell bash)"   # bash
eval "$(gpustackctl completion --shell zsh)"    # zsh
gpustackctl completion --shell fish | source    # fish
gpustackctl completion --shell powershell | Out-String | Invoke-Expression
```

隐藏的 `completion words` 辅助子命令（或测试用的 `--shell words`）是上述脚本调用的
内部入口，每行输出一个候选，不属于稳定公开接口。

| 帮助入口 | 如何查找参数 |
| --- | --- |
| `deploy plan --help` | 先选模型来源、候选引用（candidate）、原生模型规格（spec）或已有 model ID，再阅读新部署或已有变更的参数组。 |
| `models update --help` | 按元数据、模型来源、副本和调度、运行时设置或部分字段变更（patch）输入查找字段。普通副本变更优先使用 `models scale/stop`；需要分阶段审核时使用 plan/apply。 |
| `models benchmark --help` | 普通 route 测量使用负载和时限参数；需要将测量关联到运行时配置时，再提供快照或 plan、回执及必要的实例替换（rollout）证据。 |

`models files` 保留文件身份和 Worker 字段；引用只涉及可见模型，模型清单、路径或 Worker 证据不足时使用 `reference_status=unknown` 和 null 计数。`matching_count` 是截断前数量，`truncated` 标记清单截断，`data.disk_use.scope=returned_records_only` 限定大小只覆盖返回记录，并单列 `unknown_reference_bytes`；这些值用作清单汇总，不表示可回收空间或删除权限。`models file-reset ID --yes` 重置失败或停滞的模型文件下载（`POST /v2/model-files/{id}/reset`）：写入前先读取 `/v2/model-files/{id}`，已就绪文件（`ready=true` 或 `state="ready"`）返回 `validation_error`（`reason=model_file_already_ready`、`request_outcome=not_sent`）；写入后核验回读 `state` 为 `"downloading"` 或 `"ready"`，失败时返回 `recovery_command="gpustackctl models files --output json"`。`models smoke` 按路由类别发送一次受限推理请求，`models benchmark` 对 `/v1/chat/completions` 执行重复测量。
`models restore-plan/restore-verify` 分别生成和核验恢复计划；已有模型变更的生效核验使用 `models runtime verify`。`v2.3.1` 只读发现命令还包括 `models catalog`、`models pd-modes`（`--resolve` 查询 `/v2/pd-modes/resolve` 并在 404 时优雅回退）、`models draft-models`、`models my-models` 与 `instances list --model NAME_OR_ID`。

`models benchmark --max-tokens` 接受正整数并原样发送。CLI 不设置固定 token 上限，默认值仍为 32；Server 和引擎的上下文限制继续生效。请求数、并发、超时和 `--max-duration` 保留各自的检查。本地超时不证明远端生成已经停止。

`models smoke` 和 `models benchmark` 接受 `--max-response-bytes N`，N 为正整数，
CLI 不另设固定最大值。省略时保留默认值：每个响应 2,000,000 字节，SSE 单行 262,144 字节；
显式传值时，两项额度均为 N。响应预算包含 SSE 协议开销与思考内容。
benchmark 的 `load` 和 smoke 的 `request_limits` 记录实际 `max_response_bytes`、
`max_line_bytes`，trials 另在顶层记录 `response_limits`。超额返回
`inference_response_too_large`，用 `limit_kind=response_bytes` 或 `sse_line_bytes`
区分触及的预算，并保留数值。长响应可显式提高字节预算，token 和时限仍单独设置。

trial 证据校验要求顶层 `response_limits` 与每轮 benchmark 的 `load` 预算均为正整数，
且逐项一致。字段部分缺失或数值不一致时，证据不完整。所有预算字段都缺失的旧记录按历史
固定值处理：每响应 2,000,000 字节、SSE 单行 262,144 字节；校验不回填或修改原记录。

`counts.truncated` 统计 `finish_reason=length` 的成功测量样本。`metrics.truncation_rate` 用该数量除以成功测量样本数；没有成功样本时为 null，预热不参与统计。这些样本继续计入 `success_rate`，该指标描述请求成功。普通 route 测量和运行时关联试验都会给出 `benchmark_samples_truncated` 警告。需另查 `final_text_present`：达到长度限制时可能已经有可见文本，吞吐也可能包含思考 token。

当每个 trial 的成功样本都以 `finish_reason=length` 结束时（包含 `--allow-sample-failures` 下的 `trials-v2` 运行），报告保留 `trial_success`，但把 `attribution` 设为 `inconclusive`，并给出 `attribution_reason=truncated_samples_only`。请求成功与归因结论是两个独立判断。

smoke 结果和 benchmark 样本包含 `execution`。`request_sent` 表示已尝试发送、请求可能已到达
Server；`http_status` 记录已收到的状态码；`response_complete` 表示正常读到 EOF 或 SSE 的
`[DONE]`。输出校验单独判断，完整响应仍可能校验失败。`response_cleanup` 和 `client_cleanup`
用 `completed` 或 `failed` 记录关闭结果；没有响应时使用 `response_cleanup=not_required`。
清理失败停止后续调度，命令不能报告成功。读取和清理同时失败时，保留原错误及其限制诊断，
同时返回清理状态。

尝试发送后，若读取在完成前退出，`remote_consumption_unknown=true`；明确拒绝请求的
HTTP 3xx/4xx 响应除外，此时 `request_rejected=true`。字节或单行超限、流中解析失败、
传输中断和读取被取消均保留 unknown，关闭响应不能清除它。未发送、正常 EOF 和流已完成时
unknown 为 false，包括已读完但未通过输出校验的响应。这个状态不证明计费结果，也不证明
远端已取消生成。后一次测量失败时，trials 保留此前请求数和 unknown；发送前的本地校验失败
报告零请求且 unknown 为 false。

基础设施与管理写入命令（`clusters {create,update,delete,set-default,topology-locations}`、`clusters topology --preview-file`、`backends {create,update,delete}`、`model-providers {create,update,delete,get-models,test-model,test-decision-model}`、`workers {delete,label-options,labels,privatekey}`、服务端 `benchmarks`、`models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}` 以及 `route-targets create`）已从 `81` 命令 CLI 面中排除，交由 GPUStack Web UI 或 IaC 管理。cluster 只读输出仍会去掉配置 URL 中的凭据，同时保留 URL 位置。

### 简短参数和明确目标

常用操作可以把准确目标放在动作后。以下名称和 ID 都是示例，应替换成自己的部署或资源：

```sh
gpustackctl models status demo
gpustackctl models logs demo -f -o jsonl
gpustackctl models scale demo --replicas 2 --yes
gpustackctl models restart demo --yes
gpustackctl models logs demo --grep 'cudagraph|moe_backend'
gpustackctl access show demo
gpustackctl routes get 201
gpustackctl deploy apply -f plan.json --confirm --wait
```

模型的 `status/wait/logs/scale/stop/restart/update/delete` 接受位置参数 `ID_OR_NAME`：纯数字位置参数（如 `26`）直接映射为 `model_id=26`（`<= 0` 在发起请求前本地拒绝），非数字字符串映射为 `--name NAME`；纯数字部署名称需使用 `--name 26`，或显式使用 `--id`／`--route`。
`access create/show`、`models smoke/benchmark` 与 `models snapshot create` 接受准确 route 名称，等同于 `--route ROUTE`。
`routes {get,delete,policy get,policy set}`、`model-providers get`、`clusters {get,access,topology}`、`workers {get,update}`、`backends get` 与 `api-keys {get,delete}` 支持位置参数 `ID_OR_NAME`、`--id ID` 或 `--name NAME`；`routes update` 与 `api-keys update` 支持位置参数 `ID_OR_NAME` 或 `--id ID`，不提供用于选择的 `--name` 选项（其中 `routes update` 的 `--name` 或 `--new-name` 用于设置新名称，`api-keys update` 因密钥名称不可变继续在解析阶段拒绝 `--name`）。位置参数中的纯整数形式（`[+-]?[0-9]+`）直接映射为正整数 ID 且不发起列表查询（`<= 0` 在发起请求前本地拒绝），`--name NAME` 即使遇到纯数字名称也强制按准确名称查询，`routes` 在输入含 `/` 时还会按 `effective_name` 回退匹配，重名时以 `user_action_required`（`<slug>_name_ambiguous`）列出排序后的 `candidate_ids`。
`route-targets {get,update,delete,set-fallback}`、`models {file-get,file-reset}` 与 `instances {get,log-options}` 仅接受正整数 ID（适用位置 ID 的命令支持 `ID` 或 `--id ID`）；`gpu-devices get` 保持服务端字符串形式。位置目标与显式 selector 互斥；本地校验与未确认写入检查（`not yes and not dry_run`）先于名称列表查询与缺少配置错误执行。

| 短参数 | 完整参数及范围 |
| --- | --- |
| `-o FORMAT` | 所有命令的 `--output FORMAT`，可放在命令的各个层级。也支持 `-o=json` 和 `-ojson`。 |
| `deploy -f` | `--spec-file`（JSON、YAML 或 `-` stdin），用于交互或无终端部署的私有原生规格。 |
| `deploy plan -f` | `--file`（JSON 或 YAML）；新部署读取原生规格，已指定模型或基线时读取变更对象。与其他规格或变更输入互斥。 |
| `deploy apply -f` | `--plan-file`（`-` 表示 stdin） |
| `deploy evaluate -f` | `--body-file`（JSON、YAML 或 `-` stdin） |
| `models update -f` | `--patch-file`（JSON 或 YAML） |
| `models snapshot show -f`、`models restore-plan -f`、`models runtime observe -f` | `--snapshot-file` |
| `models rollout apply -f`、`models rollout status -f` | `--rollout-file` |
| `models rollout plan -f`、`models runtime verify -f`、`models restore-verify -f` | `--receipt-file`，成功回执关联原计划。 |
| `models benchmark -f` | `--prompts-file`，UTF-8 文本，每行一个 prompt。 |
| `models logs -f` | `--follow`，持续读取日志；此处不表示文件输入。 |

结构化 `-f` 输入同时支持 JSON 与 YAML 1.2（`deploy evaluate -f eval.yaml` 在输入错误时返回 `yaml_parse_error` 或 `evaluation_spec_invalid`，不再误报 `restore_record_invalid`）。Tier 1 含密文或状态文件的 `-f` 输入（快照、计划、回执、rollout journal）要求 `0600`；Tier 2 规格、评估、patch 或 prompt 文件（`deploy*`、`models {update,benchmark}`）在无密文时允许 `0600` 或 `0644`。`--output-file` 与 `--save-to`（计划、快照、恢复计划、rollout 计划及 `models logs` 下载）和 `--result-file`（`deploy`、`deploy apply`、`deploy evaluate`、`models benchmark`、`models restart`、`models runtime {observe,verify}`、`models restore-verify` 与 `routes create`）互通。支持 stdin 的入口（`deploy`、`deploy apply`、`deploy evaluate`、`models update`）均接受 `-f -`。`--yes`、`--confirm` 和必要的 `--allow-downtime` 保持原来的含义。

新部署和更新都使用 `--placement-strategy` 与 `--distributed-across-workers`。
新部署接受 `auto`，表示留给 Server 决定；已有模型的分布式字段接受 `true/false/null`，
`null` 表示清空可空字段，不等于自动选择。原 `--scheduling-preference` 和
`--distributed-inference-across-workers` 分别保留为同一个参数的另一种拼写。
`access show --api-key-stdin` 与其他推理凭据输入采用相同名称，原 `--api-key-value-stdin` 仍可使用。

这些输入进入原有 handler、身份核对和文件或凭据校验。原有 JSON 字段含义和远端操作范围保留，
新增文件关联字段见前文。
末端命令先拒绝未知参数，再校验位置目标。错误提示只列未知参数名，不包含其 `=VALUE` 或后续值；`--` 后的内容仍按位置输入处理。

语法错误的 pretty 输出在 stderr 显示出错命令的用法和对应的 `--help` 指引。
JSON 的 `errors[].details` 与 JSONL error 事件的 `data.details` 保留 `usage`，并提供 `help_command`；
该字段是帮助命令，不包含用户输入的参数值。错误码和退出码不变，CLI 在连接前拒绝执行。
根帮助提供项目 Issue 地址，便于报告问题。

## 审阅、部署与取得访问方式

```sh
gpustackctl --profile dev deploy plan --source local_path --model /models/demo \
  --cluster-id 1 --backend vllm --name demo --save-to plan.json
gpustackctl --profile dev deploy apply --plan-file plan.json --confirm --wait \
  --result-file receipt.json --no-input
gpustackctl --profile dev access show --route demo --pretty
```

模型路径应对选定 Worker 可见,不是仅对本机可见。后续路由名应读取 apply 的实际结果,示例 `demo` 不是对执行结果的假定。新部署计划会请求 Server 主动评估,可能访问元数据、计算调度和使用缓存;它不创建部署,也不等于离线预演或预留容量。

`deploy plan`、`models restore-plan` 和 `models rollout plan` 省略 `--save-to` 时,把私有 JSON 写入 `~/.gpustackctl/` 下的 `plans/`,文件名带 UTC 时间戳,重复运行不会互相覆盖。`GPUSTACKCTL_STATE_DIR` 可以改指这个目录,便于把自动化运行限制在指定工作区内。显式给出的路径(相对或绝对)按原样使用。

`models snapshot create` 省略 `--save-to` 时写入 `snapshots/`；
`deploy apply` 省略 `--result-file` 时写入 `receipts/`。两者使用同一状态目录和带时间戳的
文件名。默认目录为 0700，文件为 0600；已有文件不覆盖。默认回执在远端请求前预留，
目录不可用时停止执行。成功结果通过 `meta.result_file` 返回回执路径，执行错误通过
`errors[].details.result_file` 保留路径；Pretty 输出也显示位置。计划解析或连接配置失败
可能发生在预留前。文件存在不证明远端操作成功，保存失败也不能成为重发写入的理由。

`deploy plan` 在 `meta.plan_file` 和 pretty 输出中报告保存文件的绝对路径。计划仍放在 `data` 中,文件路径不进入计划哈希。后续把这个文件交给 `deploy apply --plan-file`。`models restore-plan` 使用 `data.plan_file`,`models rollout plan` 使用 `data.rollout_file`。默认目录无法创建或无法设置私有权限时,命令返回 `config_error`(退出码 3),错误详情保留 `reason=state_directory_unavailable`、`path` 和 `os_error`。检查 `GPUSTACKCTL_STATE_DIR` 和目录权限后再重试。

已保存的变更计划如果内容与 `plan_hash` 不一致，或 `plan_id` 与哈希不匹配，返回
`plan_expired`，并带 `reason=plan_hash_mismatch` 和 `kind=integrity_failure`。错误码和退出码保持原样；
把文件视为已被改动并重新生成，不要重试同一份内容。

部署配置的公开输出只显示 URL 的协议和主机，并掩码授权值。成功或失败响应中的配置值被收窄或省略时，
标记 `meta.configuration_values_projected=true`，错误码和写入结果的含义保持不变。执行时使用 `meta.plan_file` 指向的文件；
重定向保存的公开响应可能含截短 URL，不能代替可执行计划。Server 连接身份保留地址的路径前缀。
投影和评估字段省略规则见 [ADR-0025](../adr/0025-unreviewed-backend-options-are-preserved.md#public-output)。

新部署计划用 `backend_dependency` 绑定可见后端和所选版本配置，也检查角色覆盖。
版本解析以纯 Python 完成，不在运行时导入上游 SDK（合并 `version_configs` 与
`built_in_version_configs`，保留排序后的 `built_in_frameworks` 回退，内置 `Custom`
未落表时按未落表记录绑定）；在管理员跨组织全部视图中通过 `cluster.owner_principal_id`
消歧平台行与组织覆盖行合并。
apply 在 Server 重新评估后、model POST 前比较依赖。配置变化返回
`backend_dependency_changed`，无法取得证据返回 `backend_dependency_unverified`；
两者都不提交模型。旧计划缺少依赖证据时需重新生成，原因是 `backend_dependency_missing`。
`image_identity=digest_unknown` 不证明实际镜像字节。摘要范围及外部依赖限制见
[ADR-0026](../adr/0026-bind-deployment-backend-dependencies.md)。

依赖比较排除模型显式环境已覆盖的后端默认值。角色环境按规格声明继承或整体替换模型环境，
其他默认项继续参与比较。远端 `capabilities` 列举后端版本时也合并 dict 形式的
`version_configs` 与 `built_in_version_configs`，并保留规范化后的 `model_scope` 来源。

原生参数不受 CLI 枚举或数值范围名单限制，由 Server 和引擎判断；自动值、分离的负数值、
显式布尔字符串都按原 argv 保存。模型、角色和恢复入口共用环境变量的单行结构检查。

恢复 `env` 后，vLLM 运行核验仍要求关联的 rollout、配置回读、启动检查、就绪和 smoke。
进程内环境变量值不在核验范围内，按 `env.<name>` 列入 `unverified_runtime_fields`。
恢复为 null 或 `{}` 时，即使该列表为空，也不能证明变量已从进程中移除。

扩展缓存恢复为 null、`{}` 或 `{"enabled":false}`，LoRA 恢复为 null 或 `[]` 时，
可以进入相同范围的核验。启用扩展缓存、非空 LoRA 仍不在探针支持范围内；其他未知效果
也不能仅凭配置回读宣称已生效。

现有图探针不能确认的编译 JSON 仍保存，并列入 `unverified_runtime_fields`。
凭据和已知代码加载入口继续按 ADR-0025 处理。
`--compilation-config.cudagraph_mode=FULL` 等点号选项保留原 argv，启动探针将其列为未核实。
会话长度、超时等普通参数可以保存；session ID、key 和 token 仍按凭据处理。
token 超时和延迟设置同样属于普通值。保存的 argv 保留 128 项、总长 8192 字符预算，
不再对单项另设长度上限。
公开记录和结构化错误中的 `injected_backend_parameters` 也执行凭据过滤。
诊断分别报告 `host_ram_exhausted`、`insufficient_vram` 和低置信度的
`memory_pressure_unknown`；单独出现 OOM 不足以认定显存不足。硬件或运行库不兼容、
启动程序异常分别使用 `runtime_hardware_incompatible`、`runtime_startup_exception`，
并保留原证据行。

执行只确认已经审阅的计划，身份、配置漂移和写后回查仍然有效。配置保存、就绪、真实生成和运行参数生效分别判断。需要新建受限 key 时，先取得授权，再执行 `access create --route 实际路由名 --expires-in 3600 --yes` 并妥善保存一次性原文。只有另外获准推理后，才使用 `models smoke --route 实际路由名 --api-key-file inference.key` 验证生成。正常部署保留用户资源；只有获准清理的临时验收资源才删除。

等待就绪只统计同时属于目标模型和目标路由的 targets。未提供 route ID 时，CLI 从该模型的 targets 中匹配预期路由名，首次确认唯一 ID 后，在余下等待中锁定这个 ID。目标缺失、身份冲突或其他路由已 ready，都不能满足等待条件。target 查询不可用时，路由摘要仅供诊断，其汇总 ready 数不证明该模型就绪；此时 `wait.route_lookup_observed=false`、`wait.route_ready=null`。

角色组部署中，`Model.role_status` 按角色给出 `desired` 和 `ready`。CLI 对每个已声明角色（包括 router）求和，并把观察到的模型级 `replicas` 单独报告。普通模型继续使用等待开始时的预期副本数，因此中途被其他操作改动的副本数不会让未完成的等待看起来已完成。终止失败需要完整角色计数和每个预期成员的失败实例；证据不完整时继续等待。

裸 `deploy`（未传 `--spec-file` 或 `--model`）需要交互式终端，在无终端或 `--no-input` 时先于连接返回引导信息。无终端 `deploy --spec-file PATH` 或精确匹配的 `deploy --model REF --cluster-id ID` 在 `--no-input` 或非 TTY 下需要显式 `--yes`/`--confirm`（附加 `--dry-run` 可在无 `--yes` 时预览），并拒绝模糊或多候选自动选择。`--spec-file -` 始终按无终端模式执行，即使在 TTY 下也需提供 `--yes`/`--confirm`（或 `--dry-run`）。两种模式都不会隐式创建 key、发送推理或删除部署。

运行 `gpustackctl deploy` 后输入模型引用或 `@PATH` 私有原生规格路径，再审阅并确认部署。
只有一个可见集群和一个明确匹配时，CLI 展示所用目标并直接进入审阅；多集群、多候选、
多项 Catalog 规格时再要求选择。模糊匹配即使只有一个候选，也仍需选择。
已用 `--model` 提供准确引用且目标没有歧义时，只剩最终确认；回车默认取消，不创建部署。

`--model`、`--spec-file` 和 `--cluster-id` 可提前提供输入，模型引用与规格文件互斥。
规格文件使用与 `deploy plan --spec-file` 相同的校验和准确请求。
旧 `deploy launch QUERY` 入口移除；分步选项须放在 `plan`、`apply` 或 `evaluate` 后，
放在名称前的交互参数会被拒绝。迁移和选择规则见
[ADR-0021](../adr/0021-single-interactive-deployment-entry.md)。

审阅中的请求时间和接收时间不代表 Server 的计算时间。Server 未提供计算时间或缓存年龄时，终端明确显示 `server_computed_at: unknown`、`cache_age_seconds: unknown`，JSON 保留 null。菜单中的重新评估会重新发起请求，但 Server 仍可能使用缓存；CLI 继续遵守其阻塞结论。

`deploy`、`models runtime verify` 和 `models restore-verify` 均可指定 `--result-file PATH`。CLI 在请求前独占创建 0600 文件，保存成功结果或命令失败时已知的证据；launch 的取消也会保存。目标目录须已存在，已有文件不覆盖。该选项不替代 `--apply-result-file` 输入，也不增加远端操作或推理授权。

需要完整的结构化接手证据时，请预先指定 `--output json`。保存失败后先从本次 stdout 保留结果，不为补写文件重跑操作；`--pretty` 的人读错误输出在 stderr。进程被强行终止可能留下空文件或部分内容，文件存在不代表操作成功或远端未执行。

smoke 失败时，`errors[].details.remote_error.validation_reason` 可区分无效 JSON、响应对象不符、缺少 choices、缺失或空文本、文本类型不符、缺失或无效结束标记、无效流事件、未完成流、无效 completion usage，以及非对话响应校验失败（`invalid_embedding_response`、`invalid_rerank_response`、`invalid_decision_response`）。可安全展示的 `finish_reason` 一并保留，未识别值显示为 `unknown`；不输出响应正文或任意字段名。`finish_reason=length` 是服务端提供的结束标记，不足以单独判定失败根因。错误码、请求计数和未知消耗的含义不变，CLI 不会为补充诊断自动追加推理。

## 确认参数的边界

| 操作 | 交互约定 |
| --- | --- |
| 资源查询、日志、状态和等待 | 不要求写入确认；可能访问远端，仍遵守观察范围和时限。 |
| 新部署规划、模型评估 | 请求 Server 主动评估，不创建部署，不使用 `--yes`。 |
| 普通写入，包括模型 scale/update/stop/delete、`access create` 与 `api-keys delete` | `--no-input`/非 TTY 下需要 `--yes`（或 `--confirm` 别名），交互式 TTY 未传 `--no-input` 时提示 `[y/N]`；缺少确认时先于远端调用与 `config_error` 拒绝。 |
| 执行已保存的部署、变更或恢复计划 | 使用 `deploy apply --confirm`（或 `--yes` 别名），只确认该份已审阅计划。 |
| 实例 rollout | 执行使用 `models rollout apply --confirm`（或 `--yes` 别名），涉及停机时还需单独获准的 `--allow-downtime`。`models rollout status` 是独立只读命令，不接受执行或凭据参数。 |
| smoke、benchmark、restore/runtime verification | 单独取得推理授权并提供受限凭据，不把它们当作被动查询。 |

`--yes` 与 `--confirm` 在全部 `23` 个写确认命令中互通（`21` 个默认 `--yes` 含 `deploy`，`2` 个默认 `--confirm`）。两者都不授权未知的后续变更，不跳过身份核对，也不允许重放未知写入。交互式 TTY 未传 `--no-input` 时在 stderr 提示 `Proceed? [y/N]: `（`deploy` 直接进入计划审阅菜单）；在 `--no-input` 或非 TTY 下缺少确认则先返回退出码 6，列出实际环境和显式目标供调用方核对。这份提示不是远程可执行性评估，也不是保存的计划。

## 用名称区分实际动作

`deploy evaluate --body-file evaluation.json` 请求服务端在明确指定的正整数 `cluster_id` 下评估 `1..20` 个 `model_specs` 的部署可行性（继续排除 `cluster_id=None`），不评测模型回答质量，也不生成可直接 apply 的部署计划。远端接口仍是 `/v2/model-evaluations`。

评估接受 GPUStack 2.3.0 与 2.3.1 的 `gpu_type_selector` 和 `scaling_schedule`，保留原值，不补默认值；针对 CPU 卸载 PLE／Engram 查找表的宿主机内存与显存声明覆盖通过模型 `env`（`GPUSTACK_MODEL_RAM_CLAIM`、`GPUSTACK_MODEL_VRAM_CLAIM`）传递。
集群是否支持、调度是否可行由 Server 判断；模型更新前的 OpenAPI 检查仍单独执行。

通过 `models snapshot create --route NAME --save-to baseline.json` 保存基线；通过 `models snapshot show --snapshot-file baseline.json` 在本地读取和校验已有快照。执行已审阅的变更后，使用 `models rollout plan`、`models rollout apply`、`models rollout status` 分别规划、执行和观察实例替换。`models runtime observe` 不发起推理；`models runtime verify` 则需要独立的推理授权。`meta.command` 保留完整命令路径，包括全部三级名称。

`models runtime observe --result-file PATH` 在观察前独占创建 0600 结果文件，保存成功和失败，不覆盖已有文件。记录绑定当前实例代次、配置和字段来源；保存文件不授权重启，不替代新鲜运行核验。环境配置回查与进程环境生效分别报告。

日志分析只有在模型来源或下载语境中取得网络故障证据，才报告 `download_network_failed`。
裸 `timeout`、超时配置或 RPC 设置建议不足以确立该原因。
INFO 日志和 running 实例仍会检查真实故障。`insufficient_evidence` 表示当前样本
未确立受支持的故障原因，不表示模型健康。

来源不存在的诊断还需要模型来源证据，不能把上游网卡缺失说明改成仓库不存在。
Server 路径缺失后转查 Workers 是回退观察；
`Matched 1/2 workers by READY status` 也是筛选结果，不能据此认定没有可用 Worker。
零就绪候选或明确的调度拒绝才可以支持该诊断。

### 模型日常操作、重启、删除与日志

日常操作从 `models list/status/wait/logs` 开始，`models list` 支持 `--sort-by` 与 `--watch`/`--watch-timeout`/`--max-events`（`--output jsonl` 或 `--pretty`）。

| 命令 | 关键选项与语义 | 边界与回执说明 |
| --- | --- | --- |
| `models stop --yes` | 保存目标副本数为 `0` | 不证明实例已退出或显存已释放；存在已启用 `scaling_schedule` 时在 PUT 前拒绝（`reason=replicas_managed_by_scaling_schedule`、`request_outcome=not_sent`，`models scale` 同理）。 |
| `models restart --yes` | 支持 `--progress auto\|plain\|jsonl\|quiet`（JSON 下默认 `quiet`，进度标签 `restart`）与 `--result-file` | 先读 OpenAPI：声明原生 POST 时固定 model ID 提交一次，核验旧实例消失与替换实例就绪（角色组还校验 `spec_digest`）；`v2.3.1` 受管停止屏障返回 HTTP `202`（`completed=false`、`phase="restarting"` 或 `"stopping"`、`restarted=true`、`deleted_instances=[]`）时保留可选 `accepted`/`completed`/`phase`/`observe_url` 并继续等待就绪。`backend_version=None` 时容忍 Worker 写回版本字符串；`restarted=false` 表示无可重启实例；409、未知响应或等待失败不切换 scale 也不重发。启用未暂停 `scaling_schedule` 时仅 `replicas` 变化不算漂移。旧 schema 保留缩容到零再恢复的副本流程（拒绝停止状态、角色组及启用定时扩缩容）。 |
| `models delete --yes` | 删除模型并回读验证 | `GET /v2/models/{id}` 返回 `404` 时报 `deleted=true`、`verification.resource="not_visible"`；`v2.3.1` 受管停止屏障返回 HTTP `202` 且 `ModelPublic.deleted_at` 非空时报 `deleted=false`、`cleanup_pending=true`、`deleted_at` 与 `verification.resource="deletion_pending"`；同步 `200`/`204` 删除后 `GET` 仍返回 `deleted_at=null` 的 `200` 报 `write_observation_failed`。`ModelPublic.deleted_at` 在 `models update` 中为只读保护字段。 |
| `models update` | 输出 `data.change_summary`（逐字段 `before`/`after`/`changed`，集合另给 `added`/`removed`） | 数组和对象整体替换，`removed` 列出被删条目；`scale`/`update` 均区分配置已保存与运行已生效。 |

`models logs` 每次调用只读取一个实例，支持快照过滤、分页窗口、多组件日志源与完整下载：

- 快照与过滤：`--tail` 默认 `200` 行，`--tail -1` 读完整日志，`0` 及其他负数在发请求前拒绝（`--follow` 保留 `argument_error`，快照返回 `validation_error`，退出码均为 `2`）；返回行数触及 tail 时警告 `log_sample_may_be_truncated`。`--grep` 只过滤已取得样本，不追加请求。
- 分页窗口：`--offset N`（`>= 0`）与 `--limit N`（`1..10000`，默认 `1000`，`--limit` 需配合 `--offset`）解析 `X-Log-*` 响应头写入 `data.log_window`，与 `--tail`、`--follow`、`--download-to` 互斥（`conflicting_log_range_options`）。
- 分布式/多组件来源：`--source SOURCE_ID` 按 `data.log_options` 选择准确 source ID，适用于单次读取、`--follow` 与 `--download-to`。省略 `--worker-id` 时自动匹配唯一 Worker（缺少 `log_options` 报 `worker_id_required_for_source`，重名报 `log_source_worker_ambiguous`，不存在或不可用分别报 `invalid_log_source` 与 `log_source_unavailable`）；与 `--container`、`--previous` 互斥（`conflicting_log_source_options`），省略对应查询参数并在 `data.log_request` 与 JSONL `events.identity` 记录 `worker_id` 与 `source`。
- 日志下载：`--download-to PATH` 通过 `GET /v2/model-instances/{id}/logs/download`（`Accept-Encoding: identity`、`follow_redirects=False`、上限 `104,857,600` 字节即 100 MiB）写入新建 `0600` 文件（`data.download` 记录 `saved_to`、`bytes_written`、`content_type`、`archive_format`，`analysis` 与 `logs` 保持 `null`）。网络请求前独占预留目标与临时文件并在失败时清理；已存在报 `download_destination_exists`，压缩响应报 `log_download_encoding_unsupported`，超限报 `log_download_too_large`，带 `--worker-id` 缺 `--source` 报 `source_required_for_worker_download`，与 `--follow`/`--grep`/`--grep-context`/`--previous`/`--container`/`--offset`/`--limit` 混用报 `conflicting_log_download_options`。

实例与模型文件观察命令：

- `instances list`（`GET /v2/model-instances`，支持 `--model NAME_OR_ID`、`--model-id`、`--worker-id`、`--cluster-id`、`--state`、`--search` 与 `--watch*`，无 `--sort-by`）、`instances get [--check-configuration]`（HTTP `409` 映射为 `configuration_stale`）与 `instances log-options <ID>`（返回脱敏 `instance_id`、`main_worker_id` 与 `workers`）均对 `state_message`、`cache_config`、`distributed_servers.legacy_stop.token` 与从属 Worker `arguments` 做凭据脱敏（底层 `redact_sensitive_fields` 同步处理 `arguments`/`args`、`cache_config.files` 与 `cache_config.env`）。
- `models files`（`--sort-by`、`--watch*`）、`models file-get` 与 `models file-reset --yes`（非 `ready` 重置）；模型文件创建、更新、删除与批量 YAML 导出交由 GPUStack Web UI 或 IaC。

`models scale/stop` 只修改期望副本数，返回 `restart_required=false`、`verification.replica_convergence=not_checked` 和只读 status 入口；它们不要求再执行 restart。

按名称或 ID 等待已有部署时，`models wait` 优先使用实际观察到的同名路由。没有同名路由时，只接受唯一且明确关联的路由，并在后续检查中固定其 ID。剩余路由不唯一时，需要显式 `--route`，不能选择第一个 active target 报告成功。显式路由选择和新部署等待继续核对所选路由身份。

路由歧义返回 `user_action_required` 和 `reason=route_target_identity_ambiguous`，
在 `route_ids`、`routes` 中列出候选，不消耗就绪等待时限。
同名优先只考虑该模型的 targets。restart 在 POST 或副本写入前检查已知歧义，
并固定唯一观察到的 route ID。`suggested_commands` 给出该路由在原操作下的准确命令：wait 给出 wait，restart 给出不带 `--yes` 的 restart 选择命令。
写入已接受而就绪核验失败时，保留
`request_outcome=succeeded` 和已完成阶段。selector 继续互斥；选择别名时使用准确的 `--route`。
全部 `23` 个写确认命令互通 `--yes` 与 `--confirm`，在未传 `--no-input` 的交互终端提示 `[y/N]`（`deploy` 进入计划审阅菜单），在 `--no-input` 或非 TTY 下要求显式确认。有两处检查会先于 `config_error` 拒绝并退出码 6：命令分发前的检查返回 `details.reason=confirmation_required_before_dispatch`，处理函数内的检查返回 `details.reason=confirmation_required`；两者都不发送远端请求。

等待期间从未观察到关联路由 target 时，超时详情额外给出 `route_observation`，
其中 `reason=route_targets_not_observed`，建议命令为 `gpustackctl routes list`。
只有完成的路由查询才能得出这条判断；查询失败不能说明没有路由。

`models restore-plan --snapshot-file baseline.json --save-to restore-plan.json` 只生成恢复计划。真正恢复沿用 `deploy apply --confirm`，之后按变更影响执行必要的 rollout 和 `restore-verify`。生成计划不能表述成恢复完成。

vLLM 调优候选可通过已有值校验修改结构化 `speculative_config`：null、关闭，或不带独立
草稿模型且草稿 token 数为 1..16 的内置 MTP。基线、候选和恢复使用同一配置支持检查，
仍需完整基线、当前启动证据及按变更范围进行的运行和推理核验；接受修改不代表性能提升。
`access show` 显示接入信息，`access create` 创建受限 key，`api-keys`（含 `api-keys delete`）提供更直接的密钥管理。`routes policy get --id ID` 查询访问策略和完整 principal 授权列表；`routes policy set --id ID --policy POLICY --yes` 修改策略并回查。显式 `--principals-json` 替换整个列表，`[]` 清空，省略则保留服务端列表。写入已接受而回查失败或不符时，返回失败并保留已接受的事实；写响应丢失时报告 unknown，不自动重发。

数字集群 ID 使用 `--cluster-id`。能力发现另外提供互斥的 `--cluster-name` 精确名称选择；`1`、`01` 这样的纯数字名称也始终按名称匹配，不推断为 ID。快照文件使用 `--snapshot-file`；单资源内的 `--id` 与跨资源的 `--model-id`、`--route-id` 保留各自含义。`--timeout` 和 `--wait-timeout` 的作用范围不同，不为了名字整齐而合并。

### 集群、节点、路由与目标管理

- `route-targets update` 至少需要一个明确修改字段（`--weight`、`--provider-id`、`--overridden-model-name`/`--clear-overridden-model-name` 或 `--max-running-requests`/`--clear-max-running-requests`），缺项在远程读取前拒绝；载荷含 `fallback_status_codes` 时在请求前拒绝（`reason=fallback_status_codes_use_set_fallback`、`request_outcome=not_sent`，请改用 `route-targets set-fallback`）。针对 decision 类型 provider（`gpustack-lb-typesafe`），预检阶段拒绝不受支持的 target 绑定（`provider_decision_service_unsupported`）。字段已相同时返回 `phase=no_changes`、`request_outcome=not_sent`；其余请求核对身份和漂移，写入一次后单独回查（每次观察限时 10 秒），`data.resource` 保留 target 内容。回查不符或不可读时保留已接受写入，响应丢失保持 `unknown` 且不重发；配置匹配不证明运行生效。
- `workers update` 接受位置参数 `ID_OR_NAME`、`--id` 或 `--name`，仅更新 `--maintenance enabled|disabled` 与 `--maintenance-message TEXT`（传入空字符串 `""` 清空）；Worker 重命名、标签编辑、删除与 SSH 私钥下载交由 GPUStack Web UI 或 IaC。
- 只读库存过滤与排序：`clusters {list,get,access,topology}`（`list` 支持 `--name`、`--search`、`--mine`、`--gpu-instance-enabled`、`--sort-by`，无 `--watch*`）、`workers list`（`--cluster-id`、`--name`、`--uuid`、`--me`、`--label`、`--sort-by`、`--watch*`）、`backends {list,catalog,get}`（`catalog` 读 `GET /v2/inference-backends/list`，`list` 支持 `--search`、`--include-deprecated`、`--community`、`--backend-source`，无 `--sort-by`/`--watch*`）、`routes list`（`--name`、`--search`、`--categories`、`--sort-by`）、`route-targets list`（`--name`、`--search`、`--route-name`、`--model-id`、`--provider-id`、`--sort-by`）与只读 `model-providers {list,get}`（`list` 支持 `--name`、`--search`、`--sort-by`）。全部 `10` 个 `--sort-by` 列表命令（`models list`、`models files`、`models my-models`、`routes list`、`route-targets list`、`model-providers list`、`api-keys list`、`clusters list`、`workers list` 与 `gpu-devices list`）在分页列表快照上均对应上游 `uses_order_by=True` 端点；与 `--watch` 联用时会剥离 `sort_by` 并输出 `watch_sort_by_ignored`，`workers list --me --watch` 在建立连接前直接拒绝。
- 显式指定组织时，已有路由（`routes update/delete/policy set`）、route target（`route-targets update/delete/set-fallback`）和 API 密钥（`api-keys update/delete`）写入先核对资源的 `owner_principal_id` 是否属于该组织，并对正整数形式做规范化比较（例如 `"0012"` 匹配 `12`、`"0013"` 不匹配，同时保持 `owner_principal_id` 必须为整数）；缺少归属证据或 owner 不同时在写入前失败（`organization_scope_unverified` 或 `organization_mismatch`）。`routes create`、`api-keys create`、`access create` 及 `require_requested_model_scope` 使用相同的正整数比较逻辑。Server 按 API 密钥自身范围执行，CLI 不能把跨范围写入报告为已核验。
- 带组织前缀的路由选择器（如 `team/qwen`）只有在 Server 通过消费视图 `/v2/my-models/{id}` 或已验证的组织 owner（先查 `/v2/users/me/organizations`，再回退 `/v2/organizations/{id}`；个人与平台路由保持无前缀）给出完整推理名时才接受；裸名保留原有流程。

`routes`、按类别协议分派与接入示例约定：

- `routes create` 只发送一次 POST，并在读回核验响应 ID 与声明配置后才视为成功。`routes create` 与 `routes update` 支持 `v2.3.1` 新增的 `"decision"` 类别以及 `--plugins-json`（支持 `least-load`、`session-affinity`、`decision-service`，`routes update` 另支持 `lb`；`routes create` 因无写后回查依据拒绝 `lb` 并返回 `route_lb_plugin_readback_unavailable`，`plugins.lb` 不接收 `lb_mode`，拒绝 `fallback`，`meta` 含插件保留键在预检返回 `route_meta_reserved_plugin_keys`）。`routes list` 与 `models list` 支持可重复 `--categories` 过滤并在发请求前本地校验。
- `models smoke` 按路由类别映射协议与端点：`llm`/空类别/`unknown` -> `chat_completions`（`POST /v1/chat/completions`）、`embedding` -> `embeddings`（`POST /v1/embeddings`）、`reranker` -> `rerank`（`POST /v1/rerank`）、`decision` -> `decision`（`POST /v1/systemone`）；预检拒绝 `image`、`speech_to_text`、`text_to_speech`（`validation_error`、`reason=unsupported_route_category`、`request_count=0`、`remote_consumption_unknown=False`），并将 `--stream` 限定在 `chat_completions`（`reason=stream_unsupported_for_category`、`request_count=0`）。非对话协议返回 `protocol`、脱敏 `protocol_summary` 与 `request_limits.max_tokens=null`；`models rollout apply`、`models runtime verify` 与 `models restore-verify` 复用上述逻辑并校验 `smoke.endpoint` 与 `SMOKE_ENDPOINT_PATHS[protocol]` 一致。
- `models benchmark` 发送 `POST /v1/chat/completions`，预检拒绝显式非 LLM 类别（`unsupported_route_category`、`request_count=0`），在未发请求且 `remote_consumption_unknown=False` 的预检失败时清理未替换的 0 字节 `--result-file` 预留文件。
- `access show` 与 `access create` 返回 `route.categories`、`route.bound_models` 与 `route.bound_providers`（非空时显示于 `--pretty` 的 `Route` 区块），并生成按类别匹配的 `snippets.endpoint_example`（覆盖 `chat_completions`、`embeddings`、`rerank`、`/v1/systemone` 的 `decision`、`/v1/images/generations` 的 `image`、`/v1/audio/speech` 的 `text_to_speech` 与 `/v1/audio/transcriptions` `multipart/form-data` `form_fields` 的 `speech_to_text`），`--pretty` 输出对应的 `Client examples:` curl 命令。`api-keys list` 支持 `--user-id`（`*` 或正整数）、`--search` 与 `--sort-by`；`model-providers {list,get}` 保持只读并将 `api_tokens` 脱敏为 SHA-256 摘要。
- 创建路由响应缺少可靠 ID 或回查未通过时返回 `write_observation_failed` 并保留 `request_outcome=succeeded`；响应丢失返回 `write_outcome_unknown`。只有适配器记录请求未到达传输层时才返回 `request_outcome=not_sent` 和 `write_not_sent`；其余失败均报告 `unknown`，两种情况都不能重发创建或按同名认领。配置核验通过不代表已可提供推理服务。

> [!NOTE]
> 服务端 `benchmarks`（`/v2/benchmarks`）、基础设施增删改（`clusters {create,update,delete,set-default,topology-locations}` 与 `topology --preview-file`、`backends {create,update,delete}`、`model-providers {create,update,delete,get-models,test-model,test-decision-model}`、`workers {delete,label-options,labels,privatekey}`）、辅助模型命令（`models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}`）、`route-targets create`、`dashboard`、`/v2/usage/*`、`cache-services`、浏览器 `302` `/dashboard` 重定向、`SYSTEM` 内部回调（`/metrics`、`/results`）、`/v2/benchmark-proxy/*` 与 `/v2/ota-sources/cache-provider` 均排除在 CLI 之外（`execution_restrictions: {}`）。`capabilities` 仍只读探测 `/v2/benchmarks`，客户端 `models benchmark --trials` 负责有界 `/v1/chat/completions` 对比，`models snapshot` + `models restore-plan` 负责单模型基线与恢复。

向既有路由追加任意 target（`route-targets create`）已从 CLI 中排除，因为 Server `add-targets` 会替换完整 target 集合并删除未列出的 target；`deploy apply` 正常创建新模型 target，`routes update --targets-json` 显式替换完整 target 集合。`routes create` 支持 `--result-file PATH` 在远端请求前独占预留私有文件：预检失败时保留脱敏意图与上下文，标记 `phase=preflight`、`request_outcome=not_sent`、`observation.status=not_requested`，原错误码与退出码不变；进程被强制终止后，文件状态不能单独证明创建是否执行。

`route-targets set-fallback` 先完整读取所属 route 的 targets，计算受影响的同级 target，写前检查漂移，再发送一次 POST 并核验整个集合（每个观察阶段限时 10 秒）。设置新 fallback 可能清除同级配置；清除只影响选中 target；相同赋值遵循 Server 提前返回语义。分页失败或同级不符时保留写入事实和已读证据；这些读取不构成原子锁，其他管理员的并发写入仍可能被覆盖。

### 配置恢复、`--dry-run` 与 `models update --wait`

恢复计划与 apply 使用快照已声明的字段范围，可以恢复完整快照中已接纳的非调优字段。普通调优计划仍使用原范围；身份、schema 或配置漂移继续阻止执行。恢复模型来源时，显式 null 清除旧来源引用，其他来源的非空引用仍被拒绝。

`models update` 保留 `description`、`run_command`、`image_name`、`backend_version` 等可空字段的空字符串与 null，不互换二者；必要身份字段仍要求非空字符串。

- 变更摘要：`data.change_summary.fields[].changed` 比较写前原记录与核验后的写后记录后再生成显示值；env 省略或 URL 收窄时标记 `values_projected=true`，不输出 `added`/`removed`，集合汇总只统计完整显示字段，同值更新报告 `changed=false`。未收窄集合设为 `null` 统计移除条目，从 `null` 设为集合统计新增条目；空数组与 `null` 保持区分。
- 写后核验：复用创建时字段比较，容忍 `allowed_users` -> `allowed_principals` 规范化、LoRA 名称前缀移除及声明对象中的默认补齐；显式成员、列表顺序与自由映射仍严格比对，缺失或真实值不符返回 `fields_not_persisted` 并保留 `request_outcome=succeeded`。
- 定时扩缩容保护：启用 `scaling_schedule` 时（含暂停状态），Server 拥有 `replicas`；`models update` 修改冲突副本以及 `models scale` / `models stop` 在 PUT 前拒绝（`reason=replicas_managed_by_scaling_schedule`、`request_outcome=not_sent`）。
- `--dry-run` 预演：`models update --dry-run` 无需 `--yes`（与 `--wait` 互斥，返回 `dry_run_conflicts_with_wait`），在 `PUT` 前停止（`dry_run=true`、`remote_write=false`、`phase="dry_run"`、`request_outcome="not_sent"`、`verification={"configuration": "not_written", "runtime": "not_checked", "capacity_released": "not_checked"}`），返回脱敏后的 `model_before`/`model_after` 与 `change_summary`。其余 `21` 个 `--dry-run` 命令（除 `access create` 外的全部 `23` 个写确认命令，共 `22` 个）均无需 `--yes` 返回脱敏预览，`--pretty` 输出 `[DRY RUN] No changes written to Server.`。
- `models update --wait`：支持 `--wait-timeout SECONDS`（别名 `--timeout`，默认 300）、`--wait-interval SECONDS`（默认 2）和 `--progress auto|plain|jsonl|quiet`（JSON 默认 `quiet`，pretty 默认 `auto`）。设置 `replicas=0` 时在 PUT 前拒绝（`validation_error`、`reason=wait_requires_positive_replicas`）；若写后 `model_after.replicas <= 0` 同样停止并保留写入证据。配置回查后轮询既有副本与路由就绪并写入 `data.wait`（`requested=true`、`ready=true`、`readiness`），不替换实例也不发推理；仍需重启时保留 `restart_required=true` 与 `verification.runtime="not_checked"`。等待失败、超时（`wait_timeout`）或中断（`wait_interrupted`）时保留完整写入回执（`model_before`、`model_after`、`changed_fields`、`change_summary`、`wait.requested=true`、`wait.ready=false`、`request_outcome=succeeded`、`write_performed=true`、`phase=readiness`），调用方先检查状态，不要重放 `models update`。

## 后端与部署依赖

`backends {list,catalog,get}` 在 CLI 中保持只读。创建、更新或删除自定义推理后端交由 GPUStack Web UI 或 IaC 管理；服务端已有自定义后端后，`backends list`、`backends catalog`、`backends get` 与 `deploy plan` 均可正常读取和绑定。

部署依赖优先匹配完整后端名称，没有精确匹配时才使用既有内置别名。自定义名称的大小写和空格保持区别；存在多个同名行时仍因作用域不明确而停止。

公开读取、写入结果和失败证据省略不透明命令、参数及环境字段。评估、部署规划和快照共用凭据参数检查，覆盖 `--hf-token`、`--access-token`、`--openai-api-key` 的附加值、分离值和组合字符串。公开模型记录省略含凭据参数的整个 `backend_parameters`；历史含凭据快照在读取或恢复时拒绝，不修改原文件。

## 密钥交付与失败清理

删除 `access create` 创建的 key 时，使用保存的 ID 运行 `api-keys delete --id ID --yes`。
它执行删除及回读检查，并仅删除明确获授权的 key ID，
把删除结果放在 `data.resource`。自动化按该契约读取结果。

`api-keys get --id ID` 和 `api-keys update` 之后的回读，会在授权集合内带 `user_id=*` 查询并精确匹配 ID。`api-keys list` 同时支持可选的 `--user-id`（正整数或 `*`）与 `--search` 过滤；平台管理员使用 `--user-id *` 时能列出授权范围内他人的 key 元数据，Server 仍按调用者权限过滤返回结果。`api-keys update` 支持可重复的 `--clear`（`description`、`allowed_model_names`）将可选字段置为显式 `null`（回读对清空的 `description` 接受 `null` 或 `""`，对清空的 `allowed_model_names` 接受 `null` 或 `[]`），而 `--description`、`--scope`、`--allowed-model-name` 继续接收字符串输入；同一更新中同时设置并清空同一字段会在连接前返回 `ValidationError`（`reason="conflicting_clear_fields"`、`fields`、`request_outcome="not_sent"`）。

创建密钥后，`api-keys create` 和 `access create` 都先检查响应中的正整数 ID、`scope`、
`allowed_model_names` 和可用的一次性 secret，再交付凭据。请求未指定模型限制时，响应可以
明确返回 null 或空数组；缺失字段不能当作核验依据。有限有效期继续检查返回的到期时间。
这些检查针对创建响应，不代表实际推理通过，也不能保证权限以后不会改变。

`api-keys create` 已被接受但未通过核验时，不交付 secret，不自动撤销或重建。安全证据保留
`request_outcome=succeeded`、`observation.status=unverified` 和恢复命令。`access create`
保留身份、权限或 secret 校验失败后的既有清理行为，但只使用可靠的响应 ID。有限有效期
核验失败仍保留元数据供操作者接手，不自动清理。

清理最多发送一次 DELETE，再观察完整的可见清单。`cleanup.request_outcome` 区分
`not_sent`、`failed`、`unknown`、`succeeded`；`cleanup.verification.resource` 分别说明
当前上下文中资源为 `visible`、`not_visible` 或 `unknown`。`cleanup.succeeded=true` 要求
删除请求成功且观察到 ID 不再可见；false 表示请求被拒绝，null 表示未确认完成。仅收到 204
不能宣称清理完成。`cleanup_required=true` 表示需要调查，不是自动删除或重建的指令。
响应丢失不重发；缺少可靠 ID 时不执行清理。

## 读取成本与总时限

`api-keys`、`route-targets`、`model-providers`、`workers`、`gpu-devices`、`routes`、`clusters`、`instances`、`backends` 的 `list/get` 以及 `models {catalog,pd-modes,draft-models,my-models,file-get}`、`instances log-options`、`clusters {access,topology}`、`backends catalog`、`status`、`configure --check`/`--check-tenant`、`config {check,whoami}`、远端 `capabilities`、`access show`、`routes policy get` 均支持 `--read-timeout SECONDS`，接受有限正数，默认 30 秒（默认离线 `configure` 跳过计时包装）。计时覆盖读取 handler 中的客户端构建和所有分页，不会逐请求重置。超时返回退出码 4、`read_timeout`、`complete=false`，不把部分库存当作成功结果。配置加载和结果渲染不在计时范围内。该保护依赖 POSIX 主线程，不能替代传输超时，也不保证立即中断所有原生扩展。

`workers get`、`gpu-devices get`、`instances get`、`routes get`、`routes policy get`、`clusters get`、
`backends get` 使用各自准确的单对象接口（其中 `gpu-devices get` 对路径段做转义并直连
`/v2/gpu-devices/{id}`，遇到 HTTP 405 或 `DependencyError` 时回退到分页清单扫描）。已审查的 Server
没有 API key 和 target 的单对象 GET，`api-keys` 与 `route-targets` 继续完成分页检查。
`capabilities --local`、`--watch` 流式监听、写入、写后观察、推理和其他命令族仍遵守各自的预算规则，不使用这个选项。

对于 `--watch` 流式列表（`models list`、`models files`、`models my-models`、`instances list`、`workers list` 与 `gpu-devices list`），流式时限由 `--watch-timeout SECONDS`（默认 60 秒）控制，`--read-timeout` 仅用于非 watch 读取。watch 超时按单次读取空闲超时与数据块边界检查；服务端周期性发送心跳时，连接会保持到下一次数据块检查才退出。

角色模型的预读和就绪轮询共用一个等待截止时间。`--wait-timeout 0` 表示在该预算内最多尝试一次观察，
每次 I/O 有界；诊断收集使用单独的预算。

## 自动化、输出与失败接手

### 输出模式与 `--jq` 过滤

| 输出选项 | 默认与适用范围 | 行为约定 |
| --- | --- | --- |
| `--pretty` / `--output pretty` | stdout 连接 TTY 时默认启用 | 正常结果写 stdout、错误写 stderr（含管道语法错误）；未设 `NO_COLOR` 且 `TERM != dumb` 时启用克制 ANSI 样式，表格按 CJK 显示宽度对齐并保护窄终端 `ID` 列；覆盖 `79` 个专用视图（除 `completion` 与裸 `models` 外的全部命令）。 |
| `--output json` | 重定向到管道/文件或脚本/Agent 场景 | stdout 输出完整单份 JSON，不混入提示或进度，失败时同样输出结构化结果并以非零状态退出。Agent 和脚本统一使用 `--no-input --output json`（包括伪终端）。 |
| `--compact` | 单行无缩进 JSON（`separators=(",", ":")`） | 交互终端下自动切到 JSON；与 `--pretty`、`-o pretty` 或 `--output jsonl` 同时传入时在执行前报错拒绝。 |
| `--jq PATH` | 投影成功响应中的字段 | 交互终端下自动切到 JSON，兼容 `--pretty`（`--output jsonl` 拒绝 `--jq`）。支持点分字段、数字索引、`[]` 展开（非列表返回 `not_a_list`）、`?`、`|`、`//`、`length`、`keys`、`keys_unsorted`、`values`、`type`、`first`、`last`、`empty`、`map(...)` 与 `select(...)`；null 输出空行，语法错误执行前拒绝。执行后缺失字段保留 `operation_completed=true`、摘要、原 `data`、`warnings` 与 `operation_meta`。 |
| `--output jsonl` | `7` 个流式命令（`models logs --follow` + `6` 个 `--watch` 列表） | 覆盖 `models list`、`models files`、`models my-models`、`instances list`、`workers list` 与 `gpu-devices list`（配合 `--watch-timeout`/`--max-events`，兼容 SSE 与 `PaginatedList` 快照）；单次快照命令传 `--output jsonl` 返回退出码 `2`。`--progress jsonl` 仅写 stderr 观察事件。 |

- 解析错误在未显式指定机器格式时按终端惯例输出 usage，显式 JSON 或未选 pretty 的 `--no-input` 返回结构化结果；解析错误对近似命令/参数给出拼写纠错建议，混用 `--yes` 与 `--confirm` 时给出互指提示。
- 长参数需完整拼写：`--out`、`--y`、`--conf`、`--cluster`、`--snapshot` 均不作为当前参数的隐式别名。

`--no-input` 可以放在根命令、命令组或具体子命令后，在伪终端中同样禁止提示。它不会补齐缺失输入，不等于 `--yes`、`--confirm` 或推理授权；显式指定的管道密钥、计划数据仍可读取。`--help` 与 `--version` 不需要连接。

非零退出码不等于什么都没执行。应同时检查结构化错误及保留的 `data`；服务器可能已接收写入，只是响应没有返回。保存原计划、回执和 journal，只在同一上下文中做获准的观察，交代未知结果和剩余资源。不能修改计划/hash 或重放写入来消除报错。

已有模型 apply 后的就绪错误使用 `errors[].details.phase=readiness`。等待过程提供内部阶段时，
`readiness_phase` 保留该值，例如 `preflight`。错误响应和保存的回执继续保留
`request_outcome`、`write_performed`。

适配器识别到响应校验失败时（即便运行时未安装上游 SDK），仍返回 `unsupported_response`、`reason=sdk_validation_failed`，退出码为 4。校验输入中含有 `timed out` 等文本，也不会把该错误改判为 `remote_unavailable`。

显式 `--output jsonl` 同时约束启动失败：参数错误、不支持的命令/格式组合和配置错误都输出一个 `error` 事件，再输出一个 `end` 事件。事件结构和序号保持一致；尚未确定目标时 `identity` 为空，不猜测运行环境，也不混入普通 JSON envelope 或 usage 文本。显式 `--help`、`--version` 仍输出普通说明。pretty 结果、错误和日志快照会去掉不可信文本中的终端控制序列；JSON 保留原始字符串的转义形式。

CLI 在私有结果文件写入、刷新、`fsync` 和关闭期间保留操作证据。保存失败时返回 `result_file_write_failed`，同时保留已取得的证据和警告；关闭失败的 `details.reason` 为 `result_file_close_failed`。若操作本身已失败，CLI 保留原错误码、退出码及已知或未知结果，在 `details.result_file_error` 记录文件失败。关闭错误也不覆盖更早的保存错误。保存失败后，文件可能为空、只有部分内容，也可能完整；应保留返回证据，不能仅为补写文件重做远端操作。

benchmark 的 `--result-file` 在测量前以 0600 权限独占预留，repeated trials 也一样。目标路径不可写时不开始测量。保存失败遵守上述规则，已取得的原生报告保留在 `data`；结果文件仍是原生报告格式，不改成 CLI envelope。

### 后续操作元数据

普通 JSON 响应增加 `meta.follow_up`。它从已有结果字段中汇总已知目标、错误或阻塞计划原因、写入结果、保留的原生文件和已注册 CLI 操作。它不解析日志或自由文本，不授予授权，不执行命令，也不替代 `data` 和 `errors`。

`target` 只包含已观察的 Server、profile、模型、集群和路由字段。`artifacts[].kind` 为 `plan`、`source_plan`、`snapshot`、`rollout` 或 `result`，`source` 标明原始字段。`actions[]` 给出已注册 `command`、CLI `effect`（`read`、`write`、`mixed`、`evaluation` 或 `inference`）和来源字段。建议命令保留所选 profile 和组织范围，不暴露密钥。普通文字、shell 管道、未知命令和日志内容不会变成动作。动作列表为空不代表目标已完成；`authorization` 始终为 `not_granted`。

私有结果文件保存同一份视图。原有字段含义不变；旧版本没有 `meta.follow_up` 时，调用者仍按原有字段处理。

### 机器输出的兼容规则

普通 JSON 按命令和 `meta.version` 所标识的 CLI 软件版本查阅契约，不新增独立 envelope
版本字段。JSONL 继续以 `schema_version=1` 标识事件结构。两者都不代表 Server 构建版本。

已发布的同一 minor 版本线内，patch 更新保留已记录字段的名称、类型、含义和既有退出码映射。
可以增加可选字段和诊断码；调用者忽略未知字段，保留未知诊断。枚举新增值不能当作已有的成功
或已核验状态，自动化遇到无法判断的值时应停下或交给操作者。`summary` 和面向人的消息
不作为解析契约。

删改字段、改变类型或可空性、改变字段含义、重新映射已有错误的退出码，都需要迁移说明和明确的
兼容边界：0.x 阶段使用新的 minor 版本线，1.0 之后使用 major 版本。修正不安全的成功判断可能
让原来的成功变成失败，应说明安全修复及调用影响，不为兼容保留错误行为。未发布候选的调用者
固定产物及摘要，一起迁移；不能假定所有标为 0.1.0 的历史候选都与此工作区兼容。

## 更新未发布候选的调用方式

本次不为尚未发布的旧名称保留并行兼容命令。脚本和 Skill 按下表迁移：

| 原调用 | 当前调用 |
| --- | --- |
| `model-evaluations evaluate` | `deploy evaluate` |
| `models rollout-plan` | `models rollout plan` |
| `models rollout ... --confirm` | `models rollout apply ... --confirm` |
| `models rollout ... --status` | `models rollout status ...` |
| `models runtime-observe` / `models runtime-verify` | `models runtime observe` / `models runtime verify` |
| `models snapshot --route ... --save-to ...` | `models snapshot create --route ... --save-to ...` |
| `models snapshot --snapshot-file ...` | `models snapshot show --snapshot-file ...` |
| `routes policy-get` / `routes policy-set` | `routes policy get` / `routes policy set` |

更早的 `models restore` 改为 `models restore-plan`，`--snapshot` 改为 `--snapshot-file`，数字集群的 `--cluster` 改为 `--cluster-id`。原 `routes access-get` 用于接入信息时改用 `access show --route NAME`；权限策略使用 `routes policy get`。`routes access-set` 改为 `routes policy set`。`api-keys update --name` 因名称不可修改而移除，现会在参数解析阶段拒绝。此前未要求确认的普通写入补上 `--yes`；需要终端视图的调用补上 `--pretty`，并从 stderr 读取人类可读错误。

历史报告保留原命令和构建范围，不作为当前安装操作指南重放。变化后的 CLI 与 Skill 组合需要新的源码、安装包、真实目标和独立操作者证据；本文不授予正式发布或真实集群操作权限。
