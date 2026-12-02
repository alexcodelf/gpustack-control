# 上游支持矩阵

Worker 删除、Cluster 增删改、自定义后端增删改与外部模型供应商写入已从 CLI 中排除（`execution_restrictions: {}`，`0` 个本地阻塞存根），改由 GPUStack Web UI 或 IaC 管理；`workers update` 收窄为仅调整 `--maintenance` 与 `--maintenance-message`。排除基础设施销毁命令不代表基础设施销毁已在其他路径通过安全验收。

内部测试地址以 `<GPUSTACK_URL>` 脱敏；实际地址保留在私有验收回执中。

矩阵回答一个执行问题：Agent 选择命令时，哪一组 GPUStack 契约已经被验证？Agent 读取 `gpustackctl capabilities --output json`，CLI 返回实际观察到的 schema 和操作证据，发布声明只覆盖矩阵中的范围。

`route-targets create` 已从 CLI 中排除。[命令契约](cli-command-contract.zh-CN.md)说明 Server 的整组替换语义与并发新增限制；`deploy apply` 正常创建新模型 target，向既有路由追加任意 target 交由 GPUStack Web UI 或 IaC 处理。

## Server 2.3.0 观察

`backends {list,catalog,get}` 在 CLI 中保持只读，自定义推理后端的创建、更新和删除由 GPUStack Web UI 或 IaC 负责。部署依赖先按完整名称匹配，再使用内置别名，以纯 Python 解析目标版本（兼容 `built_in_version_configs` 与排序后的 `built_in_frameworks` 回退，无需在运行时导入上游 SDK），在管理员全部组织视图中通过 `cluster.owner_principal_id` 消歧平台行与组织覆盖行合并，在内置 `Custom` 未落表时按未落表记录绑定，且不对自定义名称做大小写合并。

新部署计划通过 `backend_dependency` 绑定可见后端及所选版本配置。证据变化或无法读取时，apply 在 model POST 前停止。这项本地检查不证明镜像字节、Runner Catalog 身份或进程已采用配置；现有模型恢复仍按已声明的配置比较范围执行。详见 [ADR-0026](../adr/0026-bind-deployment-backend-dependencies.md)。

比较排除模型或角色显式环境已覆盖的 `default_env` 项，其他默认项、未知新增项和后端身份继续绑定。评估接受 2.3.0 的 `gpu_type_selector`、`scaling_schedule`，可行性由 Server 判断。模型与角色环境共用结构检查。

保存的 argv 支持点号选项路径。会话长度和超时等普通设置保留，session 凭据及路径中的凭据段继续排除。点号选项列为运行时未核实字段。

恢复规划和 apply 使用快照已接纳的字段范围，包括已保存的非调优设置；普通调优范围保持独立。模型可空字符串保留空字符串、null 与原拼写。原生 argv 保留 128 项和总长 8192 字符预算，不再对单项设 512 字符上限。

原生参数和进程环境值不受 CLI 枚举或数值范围名单限制，由 Server 和引擎判断合法性；后端名称和版本规则也由 Server 判断。运行时是否采用仍需观察。公开记录和结构化错误省略含凭据的注入参数。模型更新核验识别已核实的 Server 规范化，同时保留显式值比较。

`models files` 对照的 2.3.0 `ModelFilePublic` 声明了 `worker_id`，未声明 `worker_name`。CLI 不补查 Worker 身份；本地路径匹配但 Worker 证据不足时保持 `reference_status=unknown`，文件大小不计入无引用空间。

设备命令保持 `gpu-devices`，不增加 `gpu` 别名。

10 月 24 日的工作区 wheel 在独立 Python 3.12 环境安装，运行文件与源码一致。安装包只读查询确认 Server 和两台 Worker 均为 2.3.0。原生重启按明确声明的 POST 选择，提交一次并核验实例替换；角色组使用回执 digest 核验代次。旧副本式流程仍拒绝角色组和启用的定时扩缩容。角色组创建与观察已获本地 CLI 覆盖，完整角色组调优恢复仍不支持。历史模型和密钥的实机结果保留在本机归档，不作为当前构建的认证。历史资料和适用范围见[归档说明](../history/history.md)。

当前 `81` 命令 CLI 面维持角色组调优恢复的 null-only 范围与只读集群拓扑查询，并将服务端 `benchmarks`（`/v2/benchmarks`）、基础设施增删改、辅助模型发现与导出命令以及本地阻塞存根精简移除（`execution_restrictions: {}`）；`capabilities` 仍保留对 Server `/v2/benchmarks` 的只读能力探测。版本历史查询仍未实现：GPUStack 2.3.0 的历史 GET 在没有记录时可能提交初始基线，不满足已确认的只读范围。本次核对没有调用历史接口。当前依据见[验证摘要](../release/validation.md)。

## Server 2.3.1 兼容适配

可选测试组 `[dependency-groups].upstream` 固定 `gpustack==2.3.1`，基于纯 Python 原生 HTTPX 传输层（[ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md)）与分层包边界（[ADR-0028](../adr/0028-layered-architecture-and-canonical-primitives.md)）适配 GPUStack Server `v2.3.0` 与 `v2.3.1`。2026-11-30，`main` 提交 `7fd0737`（`17` 个顶层组下 `81` 个命令、`148` 个运行时 Python 文件、`43` 项 `api_surface` 条目）在 `<GPUSTACK_URL>`（GPUStack Server `v2.3.1`，`git_commit: 458030e`，`cluster_id=1`，CUDA Worker `DELLWorkstation235` 配备 `RTX PRO 6000 Blackwell Workstation Edition`，NPU Worker `worker-npu` 配备 8 张 `910B3`）完成实机验收：Tier 1（`--readonly` `4/4`，`--capability-check` 在未设 `GPUSTACK_LIVE_BACKEND` 与设为 `vLLM` 下均 `6/6`）、Tier 2（`--scoped-key` `1/1`、`--isolated-writes` `1/1`、`tests/live/test_v231_live_e2e.py` `12 passed, 2 skipped, 17 subtests passed`，以及隔离 `route-targets update --max-running-requests` 与 `--clear-max-running-requests` 往返），并在 `DELLWorkstation235` 单窗口内完成空节点 `workers update --maintenance enabled/disabled`、`scripts/run_live_smoke.sh --strict --local-path-apply`（`335.68s`，同目标 `local_path`/vLLM 部署、受限 LLM `models smoke` 与清理），以及直接经 CLI 执行的完整 `local_path`/vLLM 调优、归因 `models benchmark --trials 2`、rollout、`runtime verify`、`restore-plan`/`restore-verify`、`models update`、`models restart`（`generation_verified=true`）与 `models delete` 生命周期，原部署 `id=30` 已恢复 `ready` 且 8 类资源清单零漂移。提交 `7fd0737` 本次未运行 `scripts/run_tuning_release_gate.sh --live`、`--hf-apply` 与 `--modelscope-apply`；同日（2026-11-30）提交 `41fa413`（相同的 `148` 文件运行时源码）在 `<GPUSTACK_URL>` 通过了 `sh scripts/run_tuning_release_gate.sh --live`（`923.79s`，`exit 0`）、`--hf-apply`（`348.1s`）与 `--modelscope-apply`（`360.73s`），结果见下文“首个认证目标”表。跨 `7fd0737` 与 `41fa413` 仍为 `not_run` 的边界包括：实机 `models file-reset`、非 LLM `models smoke`（测试环境未预置就绪的 embedding、reranker 或 decision 路由）、Ascend NPU 模型执行、多节点分布式 PD 实例、Linux 客户端实机运行、独立盲测 `D1-D3` 验收（`#6`）、剩余宿主 Agent `external_validation`（Claude Code 模型调用、Cursor 与第三方独立宿主验证）以及正式发布版本与 tag 签收（`#43`）。`7fd0737` 与 `41fa413` 的完整实测、托管 CI 运行 `46333210528`（`9/9` 通过），以及已替代的历史 `2038acd`（CI 运行 `46283219597`）、`6e47bb1`（CI 运行 `46248516613`）与 `8dd3eb1`（CI 运行 `46144398855`）记录见[验证摘要](../release/validation.md)。

- `models restart` 接受 `v2.3.1` 受管停止屏障（stop-barrier）部署返回的 HTTP `202` 回执（`completed: false`、`phase: "restarting"` 或 `"stopping"`、`restarted: true`、`deleted_instances: []`），按原样保留可选回执字段（`accepted`、`completed`、`phase`、`observe_url`），并继续等待替换实例就绪与 `spec_digest` 收敛。
- `models delete` 区分同步删除（`DELETE` 后 `GET` 返回 HTTP `404`，报告 `deleted: true`、`verification.resource: "not_visible"`）与 `v2.3.1` 受管停止屏障下的 HTTP `202` 待清理状态（`ModelPublic.deleted_at` 非空，Server 等待 Worker 停止确认期间报告 `deleted: false`、`cleanup_pending: true`、`verification.resource: "deletion_pending"`）。同步 `200` 或 `204` 删除后若 `GET /v2/models/{id}` 仍返回 `deleted_at: null` 的 `200` 记录，CLI 仍报 `write_observation_failed`。
- `routes create` 与 `routes update` 支持 `v2.3.1` 新增的 `"decision"` 类别。`models smoke` 按类别分派受支持的协议与端点（`llm` 与空类别或 `unknown` 走 `POST /v1/chat/completions`、`embedding` 走 `POST /v1/embeddings`、`reranker` 走 `POST /v1/rerank`、`decision` 走 `POST /v1/systemone`），预检阶段拒绝 `image`、`speech_to_text` 与 `text_to_speech`（`unsupported_route_category`、`request_count=0`），并将 `--stream` 限定为 `chat_completions`（`stream_unsupported_for_category`），`models rollout apply`、`models runtime verify` 与 `models restore-verify` 共享协议端点校验；`models benchmark` 继续发送 `POST /v1/chat/completions` 并在预检阶段拒绝显式非 LLM 路由（`unsupported_route_category`、`request_count=0`），`access show` 与 `access create` 返回覆盖全部 7 种类别的 `snippets.endpoint_example`。
- `models logs` 支持面向分布式或多组件日志的 `--source SOURCE_ID` 以及下载完整日志或 `.zip` 归档的 `--download-to PATH`（`GET /v2/model-instances/{id}/logs/download`，100 MiB 上限、0600 私有文件）；`models file-reset ID --yes` 在核验文件尚未就绪后调用 `POST /v2/model-files/{id}/reset`；`api-keys update` 支持可重复 `--clear`（`description`、`allowed_model_names`）与正整数形式组织 ID 规范化核对。
- `ModelPublic.deleted_at` 作为只读保护字段，从 `models update` 输入与更新规范化投影中排除。针对 CPU 卸载 PLE／Engram 查找表的宿主机内存与显存声明覆盖，通过模型 `env`（`GPUSTACK_MODEL_RAM_CLAIM`、`GPUSTACK_MODEL_VRAM_CLAIM`）传递，`ModelSpec` 与 `ModelEvaluationRequest` 字段保持不变。`v2.3.1` 内置了 `vLLM 0.33.0` 与 `SGLang 0.5.23` 等新版本引擎，复用启动日志或参数经验前应先核对目标部署的实际运行版本。
- 概览：顶层只读总览命令 `status`（汇总 `clusters`、`workers`、`gpu_devices`、`models` 与租户级 `model_routes`，支持 `403`/`404` 局部降级）。
- 配置、Schema 与输入输出格式：`configure --check`／`--check-tenant`、`config check --probes`（`/healthz`、`/readyz`、`/version`）、`config whoami`、纯环境变量覆盖（仅设 `GPUSTACK_URL` + `GPUSTACK_API_KEY` 且不指定 `--profile` 时，`config check/list/get` 与 API 命令跳过 `0644` 或缺少 `default_profile` 的 `config.toml` 阻断，同时 `config check` 仍给出 `chmod 600` 警告与有效后续命令）、`--api-key-file` 对受控只读挂载与 Kubernetes `Secret` `..data` 的支持、Tier 1（`0600`）与 Tier 2（无密文时允许 `0644`）`-f` 文件检查、JSON/YAML/`-` stdin 输入、增强 `--jq` 表达式（`|`、`//`、`length`、`keys`、`values`、`type`、`first`、`last`、`map`、`select`、`?`，且兼容 `--pretty`；不支持的 `{...}` 对象字面量给出明确错误提示）、`--json` -> `--output json` 错误提示、全部 `7` 个流式命令（`1` 个 `--follow` 即 `models logs` + `6` 个 `--watch` 动态列表）上的 `--output jsonl`、`--output-file`/`--save-to` 别名统一，以及 `capabilities --local --schema` 默认精简输出（支持 `--full-schema` 与 `--command` 前缀过滤）。
- 确认语义、选择器与无终端执行：全部 `23` 个写确认命令互通 `--yes` 与 `--confirm` 别名（`21` 个默认 `--yes` 含 `deploy`、`2` 个默认 `--confirm` 即 `deploy apply` 与 `models rollout apply`）、交互式 TTY 未传 `--no-input` 时提示 `[y/N]`（`deploy` 进入计划审阅菜单；`--no-input`/非 TTY 缺少确认先于 `config_error` 以退出码 `6` 拒绝）、`22` 个命令支持无需 `--yes` 的 `--dry-run` 预演（除 `access create` 外的全部 `23` 个写确认命令）、`0` 个本地阻塞存根（`execution_restrictions: {}`）、`models` 位置参数采用 `ID_OR_NAME`（纯数字直接映射 `--id`，纯数字名称使用 `--name`）、`instances list --model NAME_OR_ID`（合并原 `models instances`）、`api-keys delete`（合并原 `access revoke`）、`routes update` 与 `models update` 支持 `--new-name`/`--name`、无终端 `deploy`（`--spec-file` 含 `-` 或精确匹配的 `--model` + `--cluster-id` 需配合 `--yes`/`--confirm` 或 `--dry-run`，拒绝模糊与多候选自动选择）、裸 `models` 在非 TTY/`--no-input` 下回退至 `models list`，以及 `ModelSpecBase`/`ModelUpdate` 支持 `native_anthropic_api: true`。
- 模型、评估与外部供应商：只读 `models` 发现命令（`catalog` 支持 `--search`/`--categories`、`pd-modes` 含 `--resolve` 404 回退、`draft-models`、`my-models` 支持 `--state`/`--search`/`--categories`）、`models {files,file-get,file-reset}`、`models logs --offset/--limit` 与 `--download-to`/`--output-file`/`--save-to`（`--worker-id` 下载须指定 `--source`）、`instances {list [--model NAME_OR_ID --model-id ID],get [--check-configuration],log-options}`、显式正整数 `cluster_id` 下 `1..20` 个 `model_specs` 的 `deploy evaluate`、只读 `model-providers {list,get}`（`api_tokens` 仅返回 SHA-256 哈希）、`routes create/update --plugins-json` 与 `routes list --name`，以及 `route-targets list --route-name/--model-id/--provider-id` 与 `route-targets update --provider-id/--overridden-model-name/--max-running-requests`。
- 集群、节点与后端：只读 `clusters {list [--gpu-instance-enabled --mine --name],get,access,topology}`、`workers {list [--uuid --me --name --label],get,update}`（`--me` 仅用于分页列表，与 `--watch` 联用时本地拒绝，因为 GPUStack `v2.3.1` 在 `/v2/workers?watch=true` 上忽略 `me=true`；`update` 仅支持 `--maintenance {enabled,disabled}` 与 `--maintenance-message`）、`gpu-devices {list,get}`，以及只读 `backends {list [--include-deprecated --community --backend-source],catalog,get}`。
- 全部 `6` 个 `--watch` 动态列表命令（`models list`、`models files`、`models my-models`、`instances list`、`workers list`、`gpu-devices list`，支持 SSE 与 `PaginatedList` 快照）与 `10` 个列表 `--sort-by` 命令（`models list`、`models files`、`models my-models`、`routes list`、`route-targets list`、`model-providers list`、`api-keys list`、`clusters list`、`workers list`、`gpu-devices list`，分页快照均对应上游 `uses_order_by=True`；与 `--watch` 联用时会剥离 `sort_by` 并输出 `watch_sort_by_ignored` 警告，因为 GPUStack `v2.3.1` watch 路由忽略 `order_by`）已由本地单测与 HTTP mock 测试核验；`7fd0737` 在真实 `v2.3.1` Server 上的实测结果（替代 `2038acd`、`6e47bb1` 与历史 `8dd3eb1` 记录）见[验证摘要](../release/validation.md)。
- 精简与排除面（当前保留 `81` 个命令、`17` 个顶级命令组）：服务端 `benchmarks`（`/v2/benchmarks`；客户端 `models benchmark --trials` 负责有界 `/v1/chat/completions` 对比，`capabilities` 仍只读探测 Server `/v2/benchmarks`）、`clusters {create,update,delete,set-default,topology-locations}` 与 `clusters topology --preview-file`、`backends {create,update,delete}` 与 `backends list --resolved`（改用 `backends catalog`）、`model-providers {create,update,delete,get-models,test-model,test-decision-model}`、`workers {delete,label-options,labels,privatekey}` 及 `workers update` 的重命名与标签参数、`models {cache-metrics,spanning-roles,adapters,export,file-create,file-update,file-delete}`、`route-targets create`、`dashboard`、`usage`、`cache-services`、无 `cluster_id`（`cluster_id=None`）的 `deploy evaluate`（受上游 `ClusterFilter`/PD 跨租户缺陷影响）、`/v2/models/import`、`/v2/inference-backends/all` 与 `/v2/inference-backends/backend_name/*`、`from-yaml`、集群/节点 `registration-token` 与 `manifests`、`worker-pools`、`/v2/models/{id}/revisions`、浏览器 `302` `/dashboard` 跳转端点、`SYSTEM` 内部回调（`POST /v2/benchmarks/{id}/metrics`、`/results`、`PUT /v2/cache-service-instances/{id}`）、`/v2/benchmark-proxy/*`，以及 `/v2/ota-sources/cache-provider` 均由 GPUStack Web UI／IaC 或客户端替代命令处理，不在 CLI 中暴露。

## 当前发布基线

当前运行时基线使用 [`constraints/mvp.txt`](../../constraints/mvp.txt) 中的纯 HTTP 客户端解析组合：

- `httpx==0.28.1`
- `jsonschema==4.26.0`
- `truststore==0.10.4`

上游 schema 与契约对齐测试针对可选 `[dependency-groups].upstream` 测试组中的 `gpustack==2.3.1`；提交 `7fd0737` 的 `src/gpustack_ctl/` 包含 `148` 个运行时 Python 文件（较历史提交 `8dd3eb1` 的 `153` 个进一步精简），不导入 `gpustack`、`pydantic` 或 `kubernetes`。上游对照目标在 2026-10-25 从 `2.1.2` 升至 `2.3.0`，并随原生 HTTPX 运行时解耦 SDK（[ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md)）与分层架构治理（[ADR-0028](../adr/0028-layered-architecture-and-canonical-primitives.md)）升至 `2.3.1`，支持 GPUStack Server `v2.3.0` 与 `v2.3.1`。CLI 保持 0.1.0，运行时支持 Python 3.11 及以上版本（可选的 `[dependency-groups].upstream` 测试组仍限定 `<3.13`），接口检查与操作保障继续生效。当前解析组合和验证范围见[验证摘要](../release/validation.md)。历史 2.1.2 结果不适用于当前依赖组合。

每个发布产物同时记录 CLI、`gpustack-model-ops` Skill，以及它引用的命令契约和工作流文档。验收记录会保存被测环境的 Server `info.version`，它不扩展成对所有 Server 版本的承诺。

截止期限和发送器生命周期由单元测试及平台矩阵覆盖。历史事件仍在 Git 历史中，新候选仍需取得自己的发布验收；本地结果不泛化成所有 POSIX 平台的表现。

## ADR-0019 契约修复

2026-09-27 的实现为 `routes create` 增加按响应 ID 读回核验及可选私有回执，核验整条 route 的 fallback 影响，并引入[逐字段兼容策略](reviewed-default-field-compatibility.md)（`route-targets create` 随后从 CLI 中排除）。本地故障注入已覆盖这些修复。这些结果不证明所有 Server 版本、多角色部署或任意通用 patch 的完整恢复都受支持。

下文 native fallback／删除的 HTTP 404 按 Server 侧问题暂缓处理，等待测试 Server 升级后复测；不计为已通过。本地修复测试不替代原有真实环境回执。获准 Server 和独立操作者验收仍是单独的发布要求。

## 首个认证目标

首版认证目标为 local_path/vLLM 的 plan/apply 部署、状态观察、受限访问及单独获准的真实生成。历史 wheel 的实机结果保留在本机归档，不能证明当前构建。后续产物按[发布清单](../release/mvp-release-checklist.zh-CN.md)验收；支持范围的确定不等于发布批准，也不代表全命令认证。

| 来源 | 引用与检查入口 | Server 评估与创建 | 当前变更候选的生成认证 |
| --- | --- | --- | --- |
| local_path | 已实现，使用 Worker 可见路径 | 已实现，需 Server 接受 | 提交 `7fd0737` 与 `41fa413`（2026-11-30，相同的 `148` 文件、`81` 命令运行时源码）已在 `<GPUSTACK_URL>` 通过单节点 CUDA 的 `v2.3.1` 实机验收，覆盖 Tier 1-2、空节点 `workers update --maintenance`、`scripts/run_live_smoke.sh --strict --local-path-apply`（`335.68s`）、`sh scripts/run_tuning_release_gate.sh --live` 包装脚本（`923.79s`，`exit 0`，`acceptance_problems=[]`，`residual_resources=[]`），以及直接经 CLI 执行的完整 `local_path`/vLLM 调优、归因 `models benchmark --trials 2`、rollout、`runtime verify`、`restore-plan`/`restore-verify`、`models update`、`models restart` 与 `models delete` 生命周期，原部署 `id=30` 已恢复 `ready` 且零漂移（替代 `2038acd`、`6e47bb1`、历史 `8dd3eb1` 及 `v2.3.0` 上的 `9d8e9d9`）。独立盲测 `D1-D3` 验收（`#6`）、剩余宿主 Agent `external_validation` 与正式发布签收（`#43`）仍待完成 |
| Hugging Face | 已实现 | 已实现，准确引用可跳过 inspect | 提交 `41fa413`（2026-11-30）已在 `<GPUSTACK_URL>`（`v2.3.1`）通过 `sh scripts/run_live_smoke.sh --strict --hf-apply`（`348.1s`，`Qwen/Qwen2.5-0.5B-Instruct`，vLLM，同目标部署、受限 LLM `models smoke` 与清理且零漂移），结论限定于所测模型与环境，`#6` 与 `#43` 仍待完成 |
| ModelScope | 已实现 | 已实现，准确引用可跳过 inspect | 提交 `41fa413`（2026-11-30）已在 `<GPUSTACK_URL>`（`v2.3.1`）通过 `sh scripts/run_live_smoke.sh --strict --modelscope-apply`（`360.73s`，`Qwen/Qwen2.5-0.5B-Instruct`，vLLM，同目标部署、受限 LLM `models smoke` 与清理且零漂移），结论限定于所测模型与环境，`#6` 与 `#43` 仍待完成 |
| Catalog | 已实现 | 使用选定原生规格，无法表达的约束阻塞 | 不能由其他来源的结果代替 |

2026-11-30，提交 `7fd0737` 与 `41fa413`（相同的 `148` 文件运行时源码）在 `<GPUSTACK_URL>`（GPUStack Server `v2.3.1`，`git_commit: 458030e`，`cluster_id=1`，CUDA Worker `DELLWorkstation235` 配备 `RTX PRO 6000 Blackwell Workstation Edition`，NPU Worker `worker-npu` 配备 8 张 `910B3`）完成了 Tier 1-2、空节点维护态、`--local-path-apply`、`run_tuning_release_gate.sh --live`、`--hf-apply`、`--modelscope-apply` 以及 `DELLWorkstation235` 上的直接 CLI `local_path`/vLLM 调优与恢复生命周期验收。2026-11-29（`2038acd`、`6e47bb1` 于 `v2.3.1`）、2026-11-28 与 2026-11-29（`8dd3eb1` 于 `v2.3.1`）、2026-11-21（`9d8e9d9` 于 `v2.3.0`）以及 2026-11-25（`d7a9717` 于 `v2.3.0`）的历史实测运行于 macOS arm64／Python 3.12.12（原生 HTTPX 运行时）；9 月历史记录使用 Server `v2.2.3` 与 `vLLM v0.28.0-custom`。Python 3.11 与 Linux 由托管 CI（运行 `46333210528` 至 `46421047432`）覆盖；Linux 客户端实机运行、Ascend NPU 模型执行、多节点分布式 PD 实例、Windows 原生与嵌入式工作线程尚未认证。运行时包元数据要求 Python `>=3.11`（可选的 `[dependency-groups].upstream` 测试组仍限定 `<3.13`），可安装不等于运行支持已验证。

首版不认证任意恢复配置、非空节点 Worker 维护态写入、交互式 `deploy` 成功路径，以及 9 月 25 日记录中未重测通过的原生 target fallback／删除失败项。2026-11-30 在提交 `7fd0737` 与 `41fa413` 上已完成单节点 CUDA `v2.3.1` 的空节点 `workers update --maintenance`、直接经 CLI 执行的 `local_path`/vLLM rollout 激活，以及 Tier 2 隔离多目标 fallback 实测；现有命令保留原有安全检查，扩大认证范围需补齐对应场景的实测证据。

历史 SGLang 和小模型结果只覆盖当时的 wheel、模型与环境。独立 D1-D3 和当前发布条件没有因此改变。

全命令历史检查不构成本候选的发布认证。10 月 31 日 72 个公开叶命令的实机结果和未执行项见[验证摘要](../release/validation.md)，原文和逐命令回执在本机归档。当前 CLI 共注册 `81` 个命令，分布在 `17` 个顶级命令组（`79` 个专用 `--pretty` 渲染器；`23` 个写确认命令：21 个默认 `--yes` 含 `deploy` 与 2 个默认 `--confirm` 即 `deploy apply` 和 `models rollout apply`，全部 `23` 个互通 `--yes`/`--confirm` 别名；`0` 个本地阻塞存根；`22` 个支持 `--dry-run`；`44` 项 `api_surface` 条目；`7` 个 `--output jsonl` 流式命令，含 `1` 个 `--follow` 与 `6` 个 `--watch`；以及 `10` 个 `--sort-by` 列表命令）。

## 状态

| 状态 | 含义 | Agent 行为 |
| --- | --- | --- |
| `supported` | 所指接口契约或观察取得了随附证据；发布认证另需对应 release pair 的验收记录。 | 只使用该命令需要的证据，接口支持不授予权限。 |
| `unsupported` | Server 或 release pair 没有所需契约。 | 停止并报告缺少的能力。 |
| `forbidden` | 端点存在，但当前凭据或范围不能使用。 | 保留授权结果，请求合适的权限范围。 |
| `unknown` | 操作所需证据缺失、矛盾或已过期。 | 不推断兼容性，也不通过另一条路径重发写入。 |

`cluster.observations` 分别保留集群和 Worker 清单的状态及数量，不可读时数量为 null。`cluster.complete=false` 表示数组只包含已取得的部分观察，不证明资源为空。目标不可见或存在多个匹配时保持 unknown，不据此宣称 Server 不支持。环境汇总状态不作为所有命令共用的授权门槛。

`server.scoped_key` 检查集合的 POST 及其实际请求 schema，并有界解析本地引用；只出现在响应中的字段不能证明创建能力。发现流程不发送写探针，因此 `permissions.create_scoped_key` 保持 unknown，读取权限单独记录。

## 能力条目

| 能力 | CLI 入口 | 所需证据 | 当前边界 |
| --- | --- | --- | --- |
| 管理 API | `capabilities` 和资源命令 | `/v2` OpenAPI，或请求前已声明的 legacy path | 只支持契约中观察到的路径和方法（`capabilities` 仍只读探测 Server `/v2/benchmarks`）。 |
| 模型文件查询与重置 | `models {files,file-get,file-reset}`、`models inspect --probe-remote` | 可读取且分页有效的 `/v2/model-files` 响应（`--watch*`、`--sort-by`）与非 `ready` 重置校验 | 仅保留只读查询与非 `ready` 重置；文件创建、更新、删除及 YAML 导出交由 GPUStack Web UI 或 IaC（单模型基线由 `models snapshot` + `restore-plan` 覆盖）。 |
| 模型实例观察 | `instances {list [--model NAME_OR_ID --model-id ID],get [--check-configuration],log-options}`、`models logs --offset/--limit` | `/v2/model-instances` 分页（`--model`、`--model-id`）与 `--watch*`（无 `--sort-by`）、`/v2/model-instances/{id}/log-options`、HTTP `409` `configuration_stale` 映射、`X-Log-*` 响应头解析、`--download-to`/`--output-file`/`--save-to`（`--worker-id` 下载须带 `--source`），以及 `state_message`/`cache_config`/`legacy_stop`/从属 `arguments` 脱敏 | 已由 `gpustack==2.3.1` schema、本地 HTTP mock 与 `6e47bb1` 在 `<GPUSTACK_URL>` 的 `v2.3.1` Tier 2/3 实机测试核验（`instances list/get/log-options` 与 `models logs --download-to` `0600` 通过）。 |
| 多规格部署评估 | `deploy evaluate --body-file evaluation.json` | 在显式正整数 `cluster_id` 下经 `POST /v2/model-evaluations` 评估 `1..20` 个 JSON/YAML `model_specs` | `cluster_id=None` 因上游 `ClusterFilter`/PD 跨租户缺陷继续排除。 |
| 集群、节点、GPU 设备与后端 | `clusters {list,get,access,topology}`、`workers {list,get,update}`、`gpu-devices {list,get}`、`backends {list,catalog,get}` | 只读集群访问与拓扑、`/v2/inference-backends/list` 目录、`clusters list --gpu-instance-enabled --sort-by`、`workers`/`gpu-devices` `--watch*`/`--sort-by`，以及 `workers update --maintenance {enabled,disabled}` 与 `--maintenance-message` | 只读集群、节点、GPU 设备与后端查询以及空节点 `workers update --maintenance enabled/disabled` 实机写入已在 `7fd0737` 对 `<GPUSTACK_URL>`（`v2.3.1`）实测通过；`workers update` 收窄为维护态切换；集群/后端增删改及节点删除/标签/私钥交由 Web UI 或 IaC。 |
| `v2.3.1` 模型发现 | `models {catalog,pd-modes [--resolve],draft-models,my-models}` | `/v2` 只读端点与 schema 核对及 `/v2/pd-modes/resolve`（404 回退）；仅 `my-models` 支持 `--sort-by`/`--watch*` | 已由 `gpustack==2.3.1` schema、本地 HTTP mock 与 `7fd0737` 在 `<GPUSTACK_URL>` 的 `v2.3.1` Tier 2 只读实测核验；`cache-metrics`、`spanning-roles` 与 `adapters` 已排除出 CLI。 |
| 外部模型供应商 | `model-providers {list,get}` | 只读供应商列表（`--name`、`--search`、`--sort-by`）与详情查询（`api_tokens` 仅返回 SHA-256 哈希） | 在 CLI 中保持只读；创建、更新、删除与上游探测交由 GPUStack Web UI 或 IaC。 |
| Model Route | `routes ...`（`create`/`update` 支持 `--plugins-json`） | 路由方法、名称 schema、插件白名单（`least-load`、`session-affinity`、`decision-service`，`update` 另含 `lb`）与写入回读 | 名称以字母开头、以字母或数字结尾，不能包含 `/`；`routes create` 暂拒绝 `lb`（缺少创建回读证据）。 |
| Route Target | `route-targets {list,get,update,delete,set-fallback}`、路由替换 | target schema、归属关系、写入回读与 `gpustack-lb-typesafe` 守卫 | 支持 `--provider-id`、`--overridden-model-name`/`--clear-overridden-model-name`、`--max-running-requests`/`--clear-max-running-requests` 与 `--weight`；`route-targets create` 已排除出 CLI。 |
| Target 并发上限 | `route-targets update --max-running-requests` / `--clear-max-running-requests` | `v2.3.1` schema 与 `max_running_requests` 写入、清空及回读证据 | 已实现写入、清空与回读核验；`--max-running-requests` 与 `--clear-max-running-requests` 均已在 `7fd0737` 对 `<GPUSTACK_URL>`（`v2.3.1`）实测通过。 |
| 有界推理 | `models smoke`、`models benchmark`、运行时核验 | 受限凭据、路由归因和有界请求证据（`smoke` 覆盖 `llm`、`embedding`、`reranker`、`decision`；`benchmark` 覆盖 `/v1/chat/completions`） | 单次成功不证明参数已生效，也不证明性能提升；非 LLM `models smoke` 因 `<GPUSTACK_URL>` 未预置就绪的 embedding、reranker 或 decision 路由而保持 `not_run`。 |
| 排除出 CLI 的接口 | 无（服务端 `benchmarks` `/v2/benchmarks`、`clusters`/`backends`/`model-providers`/`workers` 管理写入、`models {file-create,file-update,file-delete,cache-metrics,spanning-roles,adapters,export}`、`route-targets create`、`dashboard`、`usage`、`cache-services`、无 `cluster_id` 的 `deploy evaluate`、`/v2/models/import`、`/v2/inference-backends/{all,backend_name/*}`、`from-yaml`、`registration-token`/`manifests`、`worker-pools`、`/v2/models/{id}/revisions`、`/dashboard` 302、`SYSTEM` 内部回调、`/v2/benchmark-proxy/*`、`/v2/ota-sources/cache-provider`） | 由 GPUStack Web UI／IaC 或客户端 `models benchmark --trials`、`models snapshot` + `restore-plan` 覆盖 | 明确排除在 `81` 命令 CLI 面之外（`execution_restrictions: {}`）。 |
| 完整 GPUStack 功能平行 | 无 | 每项功能都需要单独的命令和生命周期契约 | 暂缓，CLI 不复制完整上游控制平面。 |

## 已知操作限制

2026-09-25 在 `<GPUSTACK_URL>`（Server 报告 `v2.2.3`）的历史实测中，`route-targets set-fallback` 和 `route-targets delete` 的原生写请求曾返回 HTTP 404（原始调用记录仅在 2026-09-25 fresh-live 回执中本地归档，wheel SHA-256 为 `e61bc18ea40d909135715600c0d90ca1b63b205ac7f191bd88ac10aa2e5e0988`）。2026-11-21 在 `<GPUSTACK_URL>` 升级至 GPUStack `v2.3.0` 后，使用隔离临时路由与单 target（wheel SHA-256 为 `a7f64c9e3f0a7c2a11cda9f5994143afad5bc8bcf3ab99610934f7e5d3e08444`）复测 `route-targets set-fallback --status-code 5xx`、`route-targets set-fallback --clear` 与 `route-targets delete`，三项均返回 `request_outcome=succeeded` 并通过写后回查（`verified` / `not_visible`）。2026-11-30，提交 `7fd0737` 在 `<GPUSTACK_URL>`（`v2.3.1`）通过了拆分后的两项测试：`test_v231_isolated_single_target_route_targets_lifecycle` 在单个隔离 target 上验证 `--max-running-requests`、fallback 设置与清除及 `route-targets delete`；`test_v231_isolated_multi_target_fallback_exclusivity_and_partial_delete` 验证双 target 下的 fallback 设置、同级清除、`--clear`，以及删除一个 target 后另一个保留（另以隔离往返验证了 `--clear-max-running-requests`）。这两项替代了 2026-11-29 的 `2038acd` 与 `6e47bb1` 运行，以及 2026-11-28 与 2026-11-29 的历史 `8dd3eb1` 记录；未包含上游提交 `060323ac3e83f8d00a23db8dbd28cf94b5d0750d` 的旧版 `v2.2.x` 部署仍可能返回 HTTP 404。

CLI 保留原生失败，不自动改用父路由的全量 target 替换。父路由兼容操作需要单独审阅权限、完整 target 差异和并发边界，尚未作为本发布的已验证能力。实际部署、参数恢复和其他独立命令的验证不依赖把这两个失败改写成成功。

## 升级流程

### Schema 适配范围

`capabilities --local` 不加载连接设置，只列出 CLI 接口，不评估 Server 支持范围。
模型更新字段使用 `capabilities --resource models --operation update [--field NAME]`
定向查询，只读 OpenAPI 并保留 schema 证据。缺少声明保持 unknown；
命令存在和 `patch=true` 都不能证明权限或运行中生效。

需要使用新版 Server 的模型字段时，先运行 `capabilities` 查看实际 PUT 请求定义，
再用已有显式选项或 `models update --patch-file` 提交准确值。字段发现复用 OpenAPI，
不生成新命令，也不自动补入默认值。完整校验与输出见[CLI 规格](../specs/gpustack-cli-mvp-spec.zh-CN.md)。

| 操作 | 字段支持的依据与边界 |
| --- | --- |
| 读取 | 响应可用于观察；响应字段存在不能证明可写。 |
| 写入 | 实际请求 schema 声明且 CLI 未禁止；未知 patch 按字段 schema 校验，写后独立回查。写权限和 runtime 生效需另取证据。 |
| 部署规划 | 继续使用已审查的 ModelSpec 输入；可 patch 写入的新字段不自动进入部署计划。 |
| 快照与完整恢复 | 继续使用已审查的字段保存策略；未支持的新增可写字段阻止完整恢复声明。 |

OpenAPI 可以被关闭。源码中的部分接口使用 `include_in_schema=False`，扩展接口是否
出现在 schema 中也受 Server 配置控制。Schema 缺失只表示证据不足；已声明接口仍需
验证权限和实际行为。`backend_parameters` 的数组定义不枚举各后端原生参数，也不提供
参数生效或性能最优证明。完整 GPUStack API 覆盖继续不在本次适配范围内。

### native target 404：等待 Server 升级后复测

2026-09-27，用户决定将 `route-targets set-fallback` 和 `route-targets delete` 的
404 留作 Server 侧待升级复测项，暂停当前 CLI 修复和实机重试。
当天隔离资源测试仍作为失败证据保留在 Git 历史中，
两个操作继续保留在未认证范围内；暂缓不等于修复或验收通过。

本地上游已包含提交 `060323ac3e83f8d00a23db8dbd28cf94b5d0750d`。该提交为两个
handler 增加 `selectinload(ModelRouteTarget.model_route)`，修复父路由未加载而被
可见性检查判为不存在的问题。测试环境是否包含这一修复尚未核实，本记录不将源码
结论当作部署身份或同次请求的根因证明。

2026-11-21，`<GPUSTACK_URL>` 升级至 GPUStack `v2.3.0` 后，在隔离单 target 范围内（`wheel_sha256=a7f64c9e3f0a7c2a11cda9f5994143afad5bc8bcf3ab99610934f7e5d3e08444`）已实机验证原生 `route-targets set-fallback`（`5xx` 与 `--clear`）及 `route-targets delete` 写入和回查通过，现有业务路由未受影响。后续在其他新环境或多 target 路由复验时，仍按以下步骤执行：

1. 记录实际 Server 镜像摘要或 commit，核对上述修复，同时记录被测 CLI 构建身份。
2. 在另行确认的测试范围内使用隔离 route/target，保存基线，不修改现有业务绑定。
3. 分别验证 fallback 设置及同 route 其他 targets 的变化、原生删除及删除后的查询结果，保存请求时间与服务端日志。
4. 只清理本轮创建的资源，核对原资源未变；按实际结果更新支持矩阵。若仍返回 404，保留证据，不换路径或用父路由全量替换绕过。

本次决定不授权立即升级、重启或执行远端写入，也不改变其他验收门槛。

### 通用升级检查

1. 随 CLI 和 Skill 产物记录目标 Server 版本（以及可选 `upstream` 测试依赖目标）。
2. 保存相关 OpenAPI schema 和脱敏响应样本。
3. 为路径、字段、分页、写入结果和回读增加或更新契约测试。
4. 运行重点单元测试和本地 HTTP 测试，再执行发布清单要求的 live 检查。
5. 只为通过证据的能力新增矩阵行，其余能力保留 `unknown` 或 `unsupported`。

矩阵定义发布边界，不定义调优策略。候选选择、测量解释、采用或恢复建议仍由 Agent 和
Skill 负责。
