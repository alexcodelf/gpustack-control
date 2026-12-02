# GPUStack API 与 Skill 边界

`gpustackctl` 是 GPUStack API 的薄 CLI。Skill 把用户意图映射为已实现的 CLI 命令，CLI 负责请求、错误映射和 JSON 输出。管理请求使用 `/v2`，推理请求使用 `/v1`。

CLI 不实现审批、通知、常驻控制器或自主选择候选的调优循环。它可以在用户明确选择的有限操作中执行预算检查、持久化意图和结果核验；这不构成发布授权。`--yes` 只确认当前 CLI 调用；审批和发布策略由 CI/CD 平台负责。Skill 不声明 CLI 未实现的 GPUStack endpoint，也不绕过 CLI 直接拼接远程请求。

调优职责以 [ADR-0013](0013-agent-led-tuning-and-cli-primitives.md) 为准：Agent/Skills 负责目标、候选、多轮安排与采用建议，CLI 保留确定的操作和证据。未发布的 experiment 及兼容层已删除，独立命令不提供跨调用累计预算；[ADR-0008](0008-bounded-tuning-and-recovery-policies.md) 的旧会话保护仍然有效。累计硬预算需要覆盖全部调用的确定性执行层，不能由 Skill 提示词保证。

`capabilities` 输出的 API surface manifest 是 Skill 的能力索引。它描述命令族、资源和读写类型，不复制 adapter 的请求实现。新增 API 能力时，先更新 manifest、CLI contract 和 Skill 文档，再添加对应回归测试。
