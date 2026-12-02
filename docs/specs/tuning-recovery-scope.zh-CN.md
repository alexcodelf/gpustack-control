# 调优配置恢复范围审查

这份审查只回答配置恢复能覆盖哪些操作，不把它扩展为新的执行流程。恢复计划仍通过 `models restore-plan`、`deploy apply`、rollout 和 `models restore-verify` 完成。

| 配置或证据 | 自动恢复范围 | 阻塞条件 |
| --- | --- | --- |
| `SNAPSHOT_CONFIGURATION_FIELDS` 中通过 schema 和 `configuration_policy` 校验的字段 | 快照、恢复规划和 apply 使用同一范围，写入原值 | 当前身份、schema 或配置 revision 漂移 |
| 已接纳 argv 结构的原生参数 | 按原数组、顺序和拼写保存与重放，不依赖参数名或取值名单 | 超出总预算、重复参数、表示错误、凭据或已核实代码加载入口 |
| `meta` 中已定义的 CLI provenance 和 `max_model_len` | 可作为配置证据重放 | 未知 key、秘密或外部依赖 |
| `description` 等展示字段 | 保留当前值并记录 `preserved_current` | 不把它们伪造为已恢复 |
| 不含凭据的 `env` | 保存单行字符串映射并按基线恢复 | 名称或值不能表示为进程变量；凭据形键使整个字段不进入恢复快照 |
| `run_command`、秘密、权重、GPU 内存、外部挂载 | 不自动恢复 | 需要受保护原始来源和人工决定 |
| schema 暴露但 CLI 未知的可写字段 | 不进入快照恢复 payload | 先补字段策略和回归证据 |
| 实例代次、启动日志和运行参数 | 通过 rollout 与 runtime verification 单独核验 | 配置持久化不等于实例已替换或参数已生效 |

完整恢复要求快照 `restoration_complete`，目标身份和 schema 一致，并能重新观察配置、实例运行证据及受限推理。候选调优还要求从已核验 baseline 开始；异常候选的修复可以使用新的 recovery plan，但不能用空 diff 删除原有未完成的 rollout 工作。

恢复已保存的非调优字段不扩大普通候选调优范围。来源恢复可显式清除旧引用，不能混用其他
来源的非空身份字段。原生参数保留 128 项和总长 8192 字符预算，不另设单项 512 字符限制。
token 超时或延迟设置不按认证凭据处理；实际 token、key 和密码仍受保护。

当前策略刻意没有把“字段可序列化”升级为“后端兼容”，也没有把标量 `backend_version` 当成镜像 digest。扩大恢复范围前，需要为每个字段定义来源、秘密处理、服务端语义、运行时核验和失败后的人工动作，并补充故障注入与真实环境记录。

## 故障恢复如何结束

首次候选写入前确定负责恢复的人、停机条件、可用凭据及下一步观察限额。CLI 返回单次事实，不承诺 Agent 退出后自动修复。下表说明已有命令的选择条件，不是自动执行流程。

| 已观察状态 | 允许的下一步 | 停止与接手条件 |
| --- | --- | --- |
| 归属明确、完整固定集合中的 error/failed/starting/unreachable | 已确认的 recovery rollout；新替代实例仍须健康 | 配置、路由或代次漂移时停止，核实原 journal |
| pending、集合为空或数量不齐 | 在批准时限内读取 `models status`、`models wait` 和相关日志，检查调度与 Worker 条件 | 不收敛时交由负责人决定环境修复或另行授权的副本协调，不自动 scale/stop/delete |
| 分布式从节点、实例身份或代次不完整 | 保存观察及不支持原因，人工审查相应环境 | 不伪造身份，不生成可执行删除集合 |
| DELETE 响应未知 | 使用原 journal 只读观察；符合条件时显式纯观察续行 | 无法读取 journal 或仍未核实则停止，不能重新生成记录重发 |
| 配置已恢复，但当前运行参数不符 | 审阅明确的实例激活，再核验 | no-op 计划不消除尚未证明完成的运行恢复 |
| 实例修复完成但推理凭据不可用 | 保留已完成修复事实，解决凭据后再做受限验证 | 不用管理 key 替代；没有推理结果就不报告完整恢复成功 |
| 当前服务无法观察 | 保留 unknown 与已有原始回执，交接恢复条件 | 不猜测实例集合，不把连接失败当作资源不存在 |

规划已成功读取目标，但固定集合或拓扑检查失败时，`data.recovery` 保留期望副本数、安全投影的 `observed_instances`、来源和观察时间，并设置 `after_observation=operator_decision_required`。`next_actions` 仅是只读建议；未核实配置时不制造这份观察。该失败不创建 journal，也不执行推理或部署写入。

`rollout` 结果中的 `operation_phase` 和 `deletion_attempts` 描述本次调用；原 journal 记录跨续行的删除意图。`inference_requests` 与 `remote_consumption_unknown` 只描述本次推理，删除未知不使已完成推理变为未知。journal 保存失败时单列 `journal_error`；内存报告不替代执行记录。上述约定不增加故障恢复的删除权限。
