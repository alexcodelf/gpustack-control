# CLI 与 GPUStack Server 的操作交接

用户先选择服务器、凭据和目标，再执行明确的 CLI 操作。本说明覆盖管理请求、模型更新、推理凭据及清单观察；不改变调优职责、恢复白名单或固定实例 journal。

## 连接和选择目标

服务根地址可以带反向代理前缀，例如 `https://host/gpu`。CLI 通过原生 HTTPX 客户端请求服务，管理操作使用前缀下的 `/v2`，推理使用 `/v1`，不会重复拼接 `/v2` 前缀。已有 OpenAPI 证据可以在请求前选择声明的旧接口；单项资源返回 404 后，不换地址重发，也不改写父路由来代替被拒绝的 target 操作。

`GPUSTACK_ORGANIZATION_ID` 表示请求范围。GPUStack 的 API key 可能固定自己的 owner，因此发送 header 不证明服务端采用了该组织。身份记录分别保留 `requested_organization_id`、服务端返回的 `organization_id` 和资源 `owner_principal_id`。没有认证上下文证据时，`tenant_context.status=unknown`。

显式选择组织后，已有模型的计划、快照、更新和删除会核对目标模型的组织或 owner。同样的 `owner_principal_id` 组织范围核对也在写入前保护已有路由（`routes update/delete/policy set`）、route target（`route-targets update/delete/set-fallback`）和 API key（`api-keys update/delete`），并在 `routes create`、`api-keys create`、`access create` 的写后回查或响应校验中核对归属。归属矛盾返回 `organization_mismatch`，无法核实返回 `organization_scope_unverified`，都不能继续写入。匹配 owner 只证明目标属于该 principal，不证明当前 key 的有效租户，也不把个人 principal 改称组织。共享路由及其他资源的服务端权限仍独立生效。

对于推理和接入使用的路由消费身份（`models smoke/benchmark`、`access create/show`），当路由缺少 `effective_name` 时，CLI 先读取 `/v2/my-models/{id}`，不可用时再依次查询 `/v2/users/me/organizations` 与 `/v2/organizations/{id}` 按组织归属推导：个人和平台默认路由保持无前缀，未验证或归属不符的 `org/route` 在执行前拒绝。

旧计划若依赖请求 header 推测身份，应重新观察并规划。不要编辑旧 hash、删除组织选择或换宽权限凭据绕过拒绝；需要由用户明确选择适当的目标与凭据。

新建部署的计划固定当时的组织选择。未指定组织表示继续使用原来的未指定上下文，不是允许任意组织的通配符；从空值切换到组织、从组织切换到空值或更换组织，apply 都以 `plan_organization_changed` 在服务请求前拒绝。重新选择后应生成新计划。新建部署回执中的 `requested_organization_id` 仍只是请求选择，`tenant_context.status=unknown` 不因此变成已核实。

## HTTPS 证书信任

GPUStack 的管理请求和推理请求都验证 HTTPS 证书及主机名，包括 `https://127.0.0.1`。默认使用系统证书信任；部署在自建 CA 后时，复用 HTTPX 的标准环境设置：

```bash
SSL_CERT_FILE=/absolute/path/approved-ca-bundle.pem gpustackctl models list
```

也支持 `SSL_CERT_DIR` 指定 OpenSSL 格式的证书目录。显式设置时使用所指定的 CA 集合；需要多个 CA 时提供完整的已批准 bundle。无法读取或解析的 bundle、不存在的目录返回 `tls_ca_invalid`，在网络请求前停止。主机名不匹配、证书过期或 CA 不受信任时连接失败，不自动降级 HTTP、不关闭验证、不重试写入。明文 `http://` 仍表示用户显式选择的未加密连接。

这些环境设置作用于运行 CLI 的进程，不写入模型的 `env`，也不保存在 profile 中。`build_client`（`NativeHTTPClient`）在创建每个 `httpx.Client` 和 `httpx.AsyncClient` 实例前，结合 `truststore` 与标准 OpenSSL CA 设置构建独立的 `ssl.SSLContext`，使管理连接和新建的异步推理连接采用一致的证书校验，不再在运行时依赖外部 SDK 的 HTTP builder。契约依据：[HTTPX SSL](https://www.python-httpx.org/advanced/ssl/) 与 [ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md)。

## 读取已保存的计划

原生计划和成功结果中的 `data`／`data.plan` 都可交给后续命令。记录出现 `ok` 时，其值只能是布尔值 `true`；明确失败、null、数字和字符串状态均以 `plan_result_not_successful` 拒绝，且在服务请求前停止。成功标志不代替计划 hash、身份、执行回执和运行证据的核验。

## 新建模型的配置回查

新部署取得 model ID 后，用一次有界 GET 核对显式配置及已知目标身份。配置回查总时限为 10 秒；超过时限、用户中断、字段不符或不可读取时，返回 `deployment_configuration_unverified`，保留已创建 ID、`request_outcome=succeeded`、已完成的 Server 评估和私有回执。没有核实的配置保持 unknown，不自动删除、重建或重发创建。配置匹配仍不代表运行参数生效。

## 创建 route 与报告 target 限制

`routes create` 发送一次 POST，以响应中的严格正整数 ID 回查，不按名称认领资源。`routes create` 与 `routes update` 支持 GPUStack `v2.3.1` 新增的 `"decision"` 类别；`models smoke` 支持 `llm`（`POST /v1/chat/completions`）、`embedding`（`POST /v1/embeddings`）、`reranker`（`POST /v1/rerank`）与 `decision`（`POST /v1/systemone`），并在预检阶段拒绝 `image`、`speech_to_text` 与 `text_to_speech`（`unsupported_route_category`、`request_count=0`），而 `models benchmark` 仅发送 `POST /v1/chat/completions` 并在预检阶段拒绝显式非 LLM 路由。
收到成功响应后保留 `request_outcome=succeeded`，JSON 解析和后续观察分别判断。
响应身份无效、读回失败或配置不匹配时返回 `write_observation_failed`；传输丢失或
无法确定结果的服务端故障保留 `write_outcome_unknown`。明确的 4xx 拒绝（408 除外）
记为 `failed`，不重发或回滚创建。

`route-targets create` 已从 CLI 中排除（`execution_restrictions: {}`）。安全追加尚未验证，已核对的 `add-targets` 会替换完整 target 集合；`deploy apply` 正常创建新模型 target，向既有路由追加任意 target 交由 GPUStack Web UI 或 IaC 处理。边界说明见[命令契约](cli-command-contract.zh-CN.md)。配置核验不证明运行就绪。

## 核验整条 route 的 fallback 影响

设置 fallback 前先读取所属 route 的全部 target，提交前复查成员与配置，写后核验完整
预期集合。新的非 null 设置会清除同级 fallback；清除操作只改变选中项；相同设置遵循
上游提前返回的语义。每个完整观察阶段共用自己的限时，不为每页重置。缺项、分页不完整
或应保留的配置发生变化都会导致核验失败，不撤销已接受的写入。

漂移检查不能排除并发写入。最后一次检查与 POST 之间的其他写入可能被覆盖且无法察觉。
严格保护需要 Server 原子条件写支持，受控维护窗口只是操作前提，不是 CLI 提供的锁。

## 已审查的默认字段兼容

部署规划按[字段策略](reviewed-default-field-compatibility.md)接纳 `native_anthropic_api`（布尔值 `true` 或 `false`，默认 `false`），以及 `roles`、`disaggregation`、`gather` 的 `null` 值。完整快照还要求 ModelCreate、ModelUpdate、ModelPublic 的 schema 证据和实际观测值都通过审查。缺失值不补默认值，上述三个角色相关字段的未知字段或非 null 值继续报告恢复缺口。普通 OpenAPI 通用 patch 的写入支持与规划、运行时生效和完整恢复分别判断。

## 修改模型后检查什么

`models stop`、`models scale` 和 `models update` 在 PUT 后核对所有显式修改字段。HTTP 200 后读到的值不符，会返回 `fields_not_persisted`，而不是成功文案。响应丢失时保留 `request_outcome=unknown`；写入已接受而回查失败时保留 `request_outcome=succeeded` 与 `phase=post_write_observation`。

成功结果的 `verification.configuration=matched` 只表示期望配置已经保存。`runtime` 和 `capacity_released` 仍为 `not_checked`。保存 `replicas=0` 不证明实例退出或显存释放，后续应观察实例和 Worker，再为下一部署重新规划。普通副本操作不能替代已有的运行参数恢复验证。

`ModelPublic.deleted_at` 作为只读保护字段，从 `models update` 补丁输入与更新规范化投影中排除。`models restart` 在 GPUStack `v2.3.1` 受管停止屏障部署下可收到 HTTP `202` 回执（`completed=false`、`phase="restarting"` 或 `"stopping"`、`restarted=true`、`deleted_instances=[]`），CLI 接受该回执、保留可选的 `accepted`、`completed`、`phase` 与 `observe_url` 字段，并继续等待替换实例就绪。

## 删除后的结果

模型、route、target 和 API key 的删除各提交一次。响应丢失或中断保留 `request_outcome=unknown`；明确的 HTTP 拒绝为 `failed`。已接受的删除随后回查失败，保留 `succeeded` 与观察阶段，不能重发删除来替代核实。

成功结果的 `deleted=true` 同时带有 `verification.resource=not_visible` 和 `scope=current_context`。这是当前凭据下的不可见性观察，不证明全局不存在、级联清理完成或显存已释放。当受管停止屏障模型的 `DELETE /v2/models/{id}` 返回 HTTP `202`（或已接受 `202` 删除后 `GET /v2/models/{id}` 返回带非空 `deleted_at` 的 `200` 记录）时，`models delete` 报告 `deleted=false`、`cleanup_pending=true`、`deleted_at` 与 `verification.resource=deletion_pending`，表示 Server 正在等待 Worker 停止确认；同步 `200` 或 `204` 删除后若 `GET /v2/models/{id}` 仍返回 `deleted_at=null` 的 `200` 记录，CLI 仍报 `write_observation_failed`。非模型资源删除继续使用同步 `not_visible` 核验。`runtime`、`capacity_released` 保持 `not_checked`。模型删除继续分别报告 target 清理，后续中断也保留已接受删除和已取得的事实。

## 创建和使用推理凭据

两个创建入口都只接受可表示的非负整数有效期。省略或显式 `0` 请求不设置到期时间；负数在请求前拒绝。原值必须是非空、非纯空白的字符串，不将数字、布尔或对象强转为密钥。

指定正有效期时，返回的 `expires_at` 必须带时区、尚未过期，并落在请求发送与返回时间所界定的有效期范围内。检查允许 5 秒时钟偏差，过短、过长、缺失或无法解析均返回 `api_key_expiry_unverified`；保留已知 ID、安全元数据和已接受请求，不交付原值，不因此自动重建或撤销。此检查不是凭据在整个后续流程中持续有效的保证。

`access create` 与 `api-keys create` 各发送一次创建请求。响应丢失或被中断时，`data` 保留名称、scope、允许模型名、期限要求和未知结果，未取得的 key ID 保持 null。使用原服务器与上下文执行返回的只读 `api-keys list` 指引；列表可能受权限过滤，未见记录不等于未创建。

`api-keys create` 收到成功响应但缺少原值时，以 `api_key_secret_unavailable` 报错，保留 `request_outcome=succeeded`、`phase=response_validation` 和 `raw_key_available=false`。`data.metadata` 仅包含安全元数据；已知 ID 可用于返回的只读 `api-keys get` 指引，缺少合法 ID 时保持 null 并建议列出可见记录。它说明创建请求已被接受，不说明密钥可用，也不触发重建或撤销。原有 `access create` 的受限 key 校验及清理规则保持独立。

原始 key 只在创建响应中可用。不能凭同名或遮罩记录自动重建、撤销，也不能自动换名重试。成功取得且通过 scope 校验的既有路径保持不变；需要保存原生创建证据和私有密钥引用。

smoke、benchmark、rollout 预检及恢复验证都拒绝复用已知管理 key。外部 key 与管理 key 不同，只排除这一种误用；`credential_evidence.scope_status=unknown` 不应被解释为已证明最小权限。命令不会通过遮罩前缀猜测 key 身份，也不会为验证权限而发送越权请求。

## 更新密钥限制

已审查的 Server 更新字段为 `description`、`scope`、`allowed_model_names`。`api-keys update --name` 明确返回 `api_key_update_unsupported_fields`，不发送请求，也不以删除再创建模拟重命名。其他字段通过后，只发一次 PUT，再读取可见元数据并核对每个显式修改；不一致或无法读取会报错，已接受的写入事实仍保留。列表受权限过滤时，不能把不可读解释为服务端未更新。

## 清单完整性

请求完整分页列表时，缺少或非法的 `totalPage`、矛盾的 page/total/perPage、重复 ID、变化的分页信息和容量超限都会返回 `inventory_incomplete`。部分结果不能证明单 target、没有依赖或影响范围完整。集群清单的完整性错误也会中止部署准入，不能降级为 Worker 推测结果继续创建。单次清单最多读取 1000 页、累计 100000 项；这不是跨调用配额，也不是独立的总时限。

服务端过滤后的可见清单仍可能不包含隐藏消费者。分页检查没有增加服务端锁，也不承诺并发读取的原子快照。已有操作继续使用各自的时限和写前漂移检查。

## 验证与支持范围

集成回归使用公开 CLI（原生 HTTPX 运行时）连接本地 HTTP 服务，直接统计网络入口的每次请求，另由可选测试组 `[dependency-groups].upstream` 对照固定版本 `gpustack==2.3.1` 包验证上游 schema（支持 GPUStack Server `v2.3.0` 与 `v2.3.1`）。源码检查、安装包验证和真实服务验收分别记录；本地 `2.3.1` schema 对齐不代表 `v2.3.1` Server 实机验收已完成。可选测试组或运行时依赖版本范围不等于所有 Server 版本均通过；新增构建不能继承旧 wheel 的 live 结论。

设计依据见 [ADR-0016](../adr/0016-server-integration-contract.md) 与 [ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md)。恢复条件和后端运行证据继续遵循原规格。没有新增优化协调器、自动重试或更宽的调优权限。
