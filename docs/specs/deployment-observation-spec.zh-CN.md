# 部署等待与日志交互规格

内部测试地址以 `<GPUSTACK_URL>` 脱敏；实际地址保留在私有验收回执中。

用户等待模型部署时，需要看到下载和启动阶段，并能查看对应实例的日志。CLI 已实现动态进度和固定实例日志跟踪。本规格补充 [CLI 规格](gpustack-cli-mvp-spec.zh-CN.md) 中的观察与输出约定。[English](deployment-observation-spec.md)

## 等待时查看进度

用户以 pretty 模式在终端等待部署时，CLI 自动显示动态进度。用户显式选择 `--output json` 时，CLI 保持已有行为：等待过程不输出实时进度，结束后向 stdout 输出一份 JSON 结果。

需要同时保存结果和观察进度时，用户显式添加 `--progress`。进度写入 stderr，最终结果仍写入 stdout。此选项只控制等待进度，不改变 `deploy` 已有的提示和审核流程。

## 等待时查看日志

首版等待界面显示阶段和下载进度，并提供对应模型的日志命令。需要持续观察启动日志时，用户在另一个终端运行 `models logs --follow`。部署等待和日志跟踪是独立操作。

部署明确失败时，CLI 自动展示相关实例的有限日志尾部，并标明实例身份。读取不到日志时说明原因，保留原始部署失败信息。JSON 输出中的日志诊断放入最终结构化结果，遵守下文的输出约定。

首版不增加部署命令的 `--logs` 选项，也不提供按键展开日志或全屏交互。等待超时与部署失败分别处理；超时期间模型仍可能继续下载或启动。

### 固定日志来源

`models logs --follow` 启动时沿用现有日志快照的实例选择规则：优先使用显式 `--instance-id`；未指定时复用已有失败或异常实例选择逻辑。候选无法唯一确定时，列出实例并要求显式选择。

选定后，跟踪固定的模型和实例身份，并向用户说明日志来源。实例状态变化不触发重新选择。确认实例消失后结束跟踪，说明原因并提供重新查询实例、重新选择日志来源的命令；即使同一模型出现新实例，也不自动切换。

连接中断或日志读取失败本身不能证明实例已消失。重连只能继续访问原实例；实例重建后的日志需要用户重新执行命令选择。

### 断线后重连

网络中断等临时故障触发有限次数的自动重连，等待期间显示重连状态。鉴权或权限失败、确认实例已消失、参数错误和不支持的日志接口直接结束跟踪。重试耗尽后以非零退出码结束，保留模型、实例身份和下一步命令。

上游未提供可验证的续传位置时，重连后提示日志可能存在缺口或重复，JSON Lines 同样包含这一提示。CLI 不根据相同文本删除日志，因为重复文本可能来自不同的真实事件。

## 等待到期后继续观察

`deploy apply --wait` 和交互式 launch 在部署写入前检查同步等待的运行条件；`models wait` 在查询远端资源前检查。不要求等待的调用不需要占用信号定时器。

`--wait-timeout` 保留总等待时限语义，下载和启动都计入时限，默认值继续使用 300 秒。下载进度变化不重置计时，也不自动延长等待。预计下载较久时，用户可以显式设置更长的时限。

同步读取共用这一截止时间；模型与路由已就绪时，不再等待辅助实例查询。时限为 0 时只观察一次，读取上限为 5 秒，不继续轮询。失败或超时后的日志和资源建议共用额外最多 5 秒的诊断预算，通过 `diagnostics.budget_seconds` 报告；诊断失败不覆盖原始结果。

到期时，可取消的通知线程向 POSIX 主线程发送 `SIGALRM`。CLI 先等待发送线程退出，再丢弃待处理信号、恢复调用者的处理器和信号屏蔽状态。通知线程不执行 HTTP 客户端调用或远端请求。在工作线程中嵌入调用、嵌套 deadline 或已有 `SIGALRM` 定时器运行时，会明确报错，不静默取消时限。

等待到期后，CLI 沿用 `wait_timeout` 及已有退出码，展示最后观察到的阶段和进度，提示“本地等待已超时，CLI 未取消部署”，并提供针对已有模型的状态、日志和继续等待命令。只有观察证据支持时，才说明模型仍在下载或启动；状态无法更新时标明这一限制。

用户通过 `models wait` 开始新一轮观察，无需重复执行部署写入。例如，模型 ID 为 123 时：

```bash
gpustackctl --pretty models wait --id 123 --wait-timeout 1800
```

按 Ctrl+C 沿用已有中断规则，停止本地等待并保留远端资源。此次交互改进不改变取消或删除部署的方式。

## 命令设计

等待时同时输出进度和最终 JSON：

```bash
gpustackctl deploy apply --plan-file plan.json --confirm --wait --output json --progress auto
```

`--progress` 应用于 `deploy`、`deploy apply --wait`、`models wait`、`models restart`、`models rollout apply`、`models restore-verify` 和 `models runtime verify`（各自对应 `WaitProgress` 标签：`deploy`、`wait`、`restart`、`rollout`、`restore`、`verify`）。已确定的模式为 `auto`、`plain` 和 `jsonl`；工程默认方案补充 `quiet`，用于关闭进度（`--output json` 时默认选用）。`auto` 根据 stderr 的终端能力选择展示方式；`plain` 追加纯文本事件；`jsonl` 每行输出一个 JSON 进度事件。显式 `--progress` 优先于输出格式带来的进度默认值。

持续日志入口：

```bash
gpustackctl --pretty models logs --id 123 --follow
gpustackctl models logs --id 123 --follow --output jsonl
```

现有 `models logs --tail` 快照用法保留。跟踪先输出 `--tail` 指定的最近日志，再接收新日志。`--previous` 保留为快照用途，与 `--follow` 组合时在请求前报参数错误。

## 输出与兼容性

### 部署等待

| 用户选择 | 等待进度 | 最终结果 |
| --- | --- | --- |
| TTY pretty，未指定 `--progress` | 动态进度 | stdout pretty |
| 非 TTY pretty，未指定 `--progress` | stderr 节流纯文本事件 | stdout pretty |
| 显式 `--output json`，未指定 `--progress` | 关闭 | stdout 单份 JSON |
| `--output json --progress auto` | stderr 按终端能力展示 | stdout 单份 JSON |
| `--output json --progress plain` | stderr 纯文本事件 | stdout 单份 JSON |
| `--output json --progress jsonl` | stderr JSON Lines | stdout 单份 JSON |
| `--progress quiet` | 关闭 | stdout 按所选格式输出 |

未显式选择输出格式时，沿用现有命令的 JSON/pretty 默认值，再按此表决定进度。`quiet` 只关闭过程进度，最终错误和诊断仍保留。首版不增加强制 `tty` 模式；stderr 不支持刷新或 `TERM=dumb` 时，`auto` 使用 plain。

### 持续日志

`models logs --follow --output pretty`（或 `--pretty`）向 stdout 持续写入文本日志；显式 `--output jsonl` 覆盖 `7` 个流式命令：`models logs` 的 `--follow` 与 `6` 个动态列表命令的 `--watch` 列表流，向 stdout 逐行写入结构化事件，而单次快照命令拒绝 `--output jsonl` 并退出码 `2`。部署等待的 `--progress jsonl` 仍是 stderr 进度事件，两者的用途和输出通道分别定义。

| 日志命令组合 | 输出契约 |
| --- | --- |
| `--follow --pretty` | stdout 文本日志流 |
| `--follow --output jsonl` | stdout JSON Lines 日志事件流 |
| `--follow --output json` | 参数错误，提示改用 `--output jsonl` 或 `--pretty` |
| 未指定 `--follow`，使用 `--output json` | 保留现有单份 JSON 快照 |
| 未指定 `--follow` / `--watch`，使用 `--output jsonl` | 参数错误，说明该格式仅支持 `--follow` 或 `--watch` 流 |

无效组合在打开日志流之前拒绝，沿用参数错误的非零退出语义。显式 JSON 模式的参数错误保留现有结构化错误格式。JSON Lines 中不混入普通文本或多行格式化 JSON；流开始后的结束和错误也应使用该流的事件格式，不追加普通命令的最终结果文档。

`--follow` 未指定输出格式时，stdout TTY 默认采用 pretty 跟踪；重定向 stdout 的默认单份 JSON 无法表示持续跟踪，因此要求显式选择 `--pretty` 或 `--output jsonl`。Agent 和脚本跟踪日志时使用 `--output jsonl`，`--no-input` 不决定流格式。`--pretty` 与显式 `--output jsonl` 属于无效组合。

## 工程默认值

以下细节按已确定的交互和现有命令契约收敛，作为实现与验收的默认方案。

### 进度与刷新

读取状态沿用 `--wait-interval`，默认 2 秒；终端动画不触发额外请求。TTY 保留已完成阶段，只刷新正在进行的状态区域；退出、错误和中断后恢复光标并保留最后状态。

plain 在首次观察、阶段或就绪副本变化、下载跨过 5 个百分点、错误及结束时输出。其余时间每 30 秒输出一次心跳；阶段变化重置百分比比较基准。JSON Lines 每次轮询输出一条观察事件，动画帧不进入事件流。长时间无变化时显示距上次进度变化的时长；读取失败时标明最后一次成功观察的时间，避免把旧状态当成新进度。

下载百分比只来自有效的服务端字段。缺失、非有限数或超出 0–100 的值显示为未知；缓存命中、实例替换或重新下载导致的数值变化按观察结果展示。100% 只表示下载完成，部署成功仍以已有 model 和 route readiness 规则判定。服务端没有字节数、速度或预计剩余时间时，不生成这些指标。

多实例以就绪副本数为摘要，有实例级证据时按实例列出阶段和下载百分比。只取得模型级百分比时注明其来源，不复制到每个实例或计算无依据的总体平均值。TTY 最多展示 5 个实例，优先显示异常实例，剩余数量和完整状态命令放在摘要中；结构化事件不受终端行数限制。

### 日志边界与重试预算

单次跟踪最多自动重连 3 次，依次等待 1、2、4 秒，收到新日志不重置整次命令的重试预算。连接建立设置有限超时；安静但仍有效的日志连接不因为没有新日志而触发重连。认证失败不进入重试；限流响应有 `Retry-After` 时遵守服务端要求，超过 30 秒则退出并提示稍后重试。

同一实例内的容器重启遵循相同的固定来源约束。只有证据足以确认重启时才显示重启提示；重连后无法确认连续性时仍报告可能的缺口。正常流结束不自动宣布部署成功，也不无条件重新连接。

失败诊断复用已有实例选择和日志读取逻辑，pretty 最多展示 50 行、16 KiB，并注明截断。实例选择有歧义时列出候选和显式日志命令，保留原失败原因。结构化诊断沿用已有有限日志快照，不把持续日志积累到最终部署结果中。

### 事件与退出

进度和日志事件统一包含 `schema_version: 1`、`type`、`sequence`、`observed_at`、`identity` 和 `data`。`sequence` 是本次命令发出的递增序号，不是上游日志游标；`observed_at` 是 CLI 观察时间，上游日志时间仅在确有来源时另行记录。`identity` 复用现有部署身份结构，未解析到的身份不伪造。

| 事件类型 | `data` 内容 |
| --- | --- |
| `progress` | 已有 wait snapshot 字段，例如 `phase`、`elapsed_seconds`、`ready_replicas`、`expected_replicas`、可用时的 `download_progress` |
| `start` | 固定日志来源、选择依据和 `tail` |
| `log` | `text`，以及可用时的上游 `timestamp` |
| `reconnecting` | `attempt`、`max_attempts`、`delay_seconds`、`reason` |
| `warning` | `code`、`message`、`details`；不能确认连续性时使用 `log_continuity_unknown` |
| `error` | 复用现有 `code`、`message`、`details` 错误结构 |
| `end` | `reason` 和 `exit_code` |

日志 JSON Lines 在开始跟踪时输出 `start`，可控退出时输出 `end`；失败先输出 `error`。成功解析为合法 JSON Lines 模式后的配置、身份选择或连接错误也使用事件格式，即使尚未产生 `start`。解析器无法识别命令或格式时保留已有参数错误行为。

日志流正常结束退出 0，参数错误退出 2，配置错误退出 3，API 错误或重连耗尽退出 4，实例消失或 Ctrl+C 退出 6。关闭输出管道时释放连接，不向已关闭的 stdout 再写事件或打印 traceback。进度渲染和日志跟踪共用已有退出码定义。

## 架构边界与上游验证

等待观察、日志读取和终端展示分别负责获取证据、消费固定来源的日志和渲染输出。复用现有身份选择、就绪判断及错误分类。TTY、plain 和 JSON Lines 消费同一份观察结果，展示层不修改远端状态。

日志快照使用 `get_text`，持续日志使用管理面的 GET 流，复用管理请求的鉴权和路径处理。推理请求由 `inference_execution` 管理独立的异步连接，不复用管理日志流。

2026-09-18 核对了本地安装的 GPUStack 2.1.2 和上游 `v2.1.2` 源码，范围为静态接口行为，未连接真实服务：

- [`model_instances.py`](https://github.com/gpustack/gpustack/blob/v2.1.2/gpustack/routes/model_instances.py) 的日志路由支持 `follow=true`，代理 Worker 字节流；客户端需要增量解码，不能把 HTTP chunk 当成完整日志行。
- [`worker/logs.py`](https://github.com/gpustack/gpustack/blob/v2.1.2/gpustack/worker/logs.py) 的 `LogOptions` 提供 `tail` 和 `follow`，未提供续传游标。因此重连连续性提示适用于这一版本。
- [`api/responses.py`](https://github.com/gpustack/gpustack/blob/v2.1.2/gpustack/api/responses.py) 等待首个 body chunk 后才发送响应头。TCP 连接建立和等待首段日志需分别处理；没有首段日志不能直接判为连接故障。等待期间允许中断，并显示尚未收到日志的状态。

该版本在开始流式响应后忽略后续 chunk 携带的状态码，代理错误可能表现为日志文本或流结束。CLI 不仅凭正文关键词推断部署故障；需要保留原文，并区分可识别的传输错误与来源不明的结束。实例是否消失也要复查实例资源，日志接口的 404 还可能意味着未分配 Worker，不能一律解释为实例已删除。

上游不支持持续日志时，明确报告能力不支持并给出快照命令。首版不以循环读取日志尾部冒充无遗漏的日志流，也不承诺重连后日志恰好输出一次。文档中的重连和事件要求是目标行为，不是现有服务验证结果。

## 实现边界

1. 等待与替换/核验入口（`deploy`、`deploy apply --wait`、`models wait`、`models restart`、`models rollout apply`、`models restore-verify`、`models runtime verify`）共用进度输出：支持 `--progress`、TTY 刷新、plain 节流和 JSON Lines，保持最终 JSON 与等待时限兼容。先用现有 wait snapshot 提供模型级进度；实例级展示仅使用可取得的真实证据。
2. 管理面 GET 日志流复用实例选择，提供固定来源、增量解码、文本和 JSON Lines 输出，以及参数组合校验。
3. 有界重连、失败日志尾部和终端恢复通过本地故障测试。真实服务的静默日志、容器重启、权限和代理超时仍需按实际 GPUStack 版本验证。

测试使用伪终端、HTTP 故障注入，以及原生 HTTPX CLI 运行时连接本地 HTTP 服务，验证管理路径、鉴权、分块解码和连接释放。

## 验收与已知限制

验收时覆盖上述组合，检查进度不会混入最终 JSON，且显式 `--progress` 能开启 JSON 模式下的实时观察。进度显示方式不改变部署操作和退出码。

日志验收覆盖独立跟踪、失败时显示相关实例的有限日志尾部，以及日志读取失败时保留部署错误。普通等待期间不自动滚动原始日志。

实例跟踪验收覆盖显式选择、复用已有自动选择规则、候选歧义、实例消失和模型出现替代实例。确认跟踪期间不会自动切换实例，连接错误也不会被误报为实例消失。

输出验收覆盖日志格式组合、无效组合在打开日志流前失败，以及单次非流式命令和日志快照拒绝 `--output jsonl`（同时允许 `--follow` 与 `--watch` 使用 `--output jsonl`）。对 JSON Lines 逐行解析，确认日志中的换行被 JSON 编码，且流末尾没有混入单份最终结果。

超时验收覆盖下载持续推进但达到总时限、最后状态无法刷新，以及对已有模型重新执行 `models wait`。确认进度变化不延长时限，超时和中断均不触发部署删除或重复创建。

重连验收模拟临时断线、连续失败、鉴权失败、实例消失及无续传位置的恢复；确认重试预算有限、来源固定、连续性提示可由 Agent 读取。使用伪终端和管道分别验证刷新、节流、光标恢复、Ctrl+C 和下游提前关闭。

动态进度和日志跟踪已实现并通过本地测试。GPUStack 2.1.2 的持续日志接口已通过源码核验，但没有续传游标。2026-09-18 对 `<GPUSTACK_URL>` 的只读模型列表请求在 20 秒内未完成，TCP 连接检查也超时，未验证该服务的日志流，未执行部署写入（原始只读检查记录已留在本地归档中）。真实服务的版本、鉴权、容器重启和流结束仍需实测，本地测试不能替代这些验证。
