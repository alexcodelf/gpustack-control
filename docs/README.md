# 文档索引

首次使用请先阅读项目概览（[English](../README.md) / [简体中文](../README.zh-CN.md)），再按[快速上手](guides/quickstart.zh-CN.md)（[English](guides/quickstart.md)）安装 `gpustack-model-ops` Skill 与 `gpustackctl`，完成首次只读连接检查。

## 用户指南

| 目标 | 文档 |
| --- | --- |
| 项目概览与快速开始 | [README](../README.md) / [中文 README](../README.zh-CN.md) |
| 安装 Skill、安装 CLI、配置连接 | [中文快速上手](guides/quickstart.zh-CN.md) / [English Quickstart](guides/quickstart.md) |
| 查看 Agent 任务索引与模型运维流程 | [模型运维指南](guides/model-ops-guide.md) |
| 读取 Agent 运行时规则入口 | [Skill 入口 (`SKILL.md`)](../skills/gpustack-model-ops/SKILL.md) |
| 参与开发与提交代码 | [贡献指南](../CONTRIBUTING.md) |
| 漏洞报告与凭据安全约定 | [安全说明](../SECURITY.md) |

## 命令契约与技术规格

| 主题 | 文档 |
| --- | --- |
| 命令用法、参数、确认标志与错误码 | [命令与交互约定](contracts/cli-command-contract.zh-CN.md) / [English](contracts/cli-command-contract.md) |
| 支持范围、已知限制与排除端点 | [上游支持矩阵](contracts/upstream-support-matrix.zh-CN.md) / [English](contracts/upstream-support-matrix.md) |
| GPUStack 服务器集成、TLS 与写回执语义 | [服务端集成契约](contracts/server-integration-contract.zh-CN.md) / [English](contracts/server-integration-contract.md) |
| 默认字段逐项兼容策略 | [默认字段兼容策略](contracts/reviewed-default-field-compatibility.md) |
| 产品目标与首轮范围概览 | [CLI MVP 团队概览](specs/gpustack-cli-mvp-brief.zh-CN.md) / [English](specs/gpustack-cli-mvp-brief.md) |
| CLI 技术规格与命令边界 | [技术规格](specs/gpustack-cli-mvp-spec.zh-CN.md) / [English](specs/gpustack-cli-mvp-spec.md) |
| 现行 MVP 职责与历史基线 | [现行 MVP 基准](specs/agent-control-mvp.md) |
| 部署前规格评估与就绪观察 | [模型评估](specs/model-evaluation.zh-CN.md) / [English](specs/model-evaluation.md)、[部署观察](specs/deployment-observation-spec.zh-CN.md) / [English](specs/deployment-observation-spec.md) |
| 验收、证据归因与恢复边界 | [验收与恢复设计](specs/deployment-acceptance-and-recovery-design.zh-CN.md) / [English](specs/deployment-acceptance-and-recovery-design.md)、[恢复范围](specs/tuning-recovery-scope.zh-CN.md) |

<details>
<summary>维护者、发布验收与架构记录</summary>

### 发布清单与测试记录

- [验证摘要](release/validation.md)：本地回归、实机验收范围、宿主验证与托管 CI 记录
- [发布清单](release/mvp-release-checklist.zh-CN.md) / [English](release/mvp-release-checklist.md)：新候选产物验收条件
- [新构建实机测试说明](release/fresh-cli-real-machine-testing.zh-CN.md) / [English](release/fresh-cli-real-machine-testing.md)
- [独立 Agent 评测](release/tuning-agent-evaluation.md)：`D1-D3` 盲测与独立评测约定

### 架构决策与维护历史

- [领域术语表](../CONTEXT.md)：项目核心术语与边界
- [架构决策记录 (`ADR`)](adr/)：设计决策与适用范围
- [Agent 协作约定](agents/domain.md)：文档布局、[Issue 跟踪](agents/issue-tracker.md)与[分类标签](agents/triage-labels.md)
- [开发与维护历史](history/dev-design.zh-CN.md)：已有实现与维护脉络
- [归档政策](history/history.md)：历史 RFC 与早期报告的归档位置及恢复方式

</details>
