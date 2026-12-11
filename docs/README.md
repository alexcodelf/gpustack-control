# 文档索引

首次使用请先阅读项目概览（[English](../README.md) / [简体中文](../README.zh-CN.md)），再按[快速上手](guides/quickstart.zh-CN.md)（[English](guides/quickstart.md)）安装 `gpustack-model-ops` Skill 与 `gpustackctl`，完成只读连接检查。

## 用户指南与运行规范

| 目标 | 文档 |
| --- | --- |
| 安装 Skill、安装 CLI、配置连接 | [中文快速上手](guides/quickstart.zh-CN.md) / [English Quickstart](guides/quickstart.md) |
| Agent 任务索引与部署运维流程 | [模型运维指南](guides/model-ops-guide.md) |
| Agent 运行时契约入口 | [Skill 入口 (`SKILL.md`)](../skills/gpustack-model-ops/SKILL.md)（英文） |
| 参与开发与安全说明 | [贡献指南](../CONTRIBUTING.md)（英文） / [安全说明](../SECURITY.md)（英文） |

## 命令契约、技术规格与发布验证

| 主题 | 文档 |
| --- | --- |
| 命令用法、确认标志、读取限额与输出格式 | [CLI 命令契约](contracts/cli-command-contract.md)（英文） |
| GPUStack `/v2` 与 `/v1` 集成、TLS 与写回执语义 | [服务端集成契约](contracts/server-integration-contract.md)（英文） |
| GPUStack `v2.3.0` / `v2.3.1` 支持范围与限制 | [上游支持矩阵](contracts/upstream-support-matrix.md)（英文） |
| 产品边界、评估、部署、观测、恢复与架构规格 | [CLI MVP 技术规格](specs/gpustack-cli-mvp-spec.md)（英文） |
| 候选产物验收清单与验证边界 | [发布清单](release/mvp-release-checklist.md)（英文） / [验证摘要](release/validation.md)（英文） |

## 架构与协作约定

- [领域术语表](../CONTEXT.md)（英文）：CLI 与 Skill 共享概念与排除同义词
- [架构决策索引 (`ADR`)](adr/README.md)（英文）：ADR 0001-0028 摘要与保留决策（[ADR-0013](adr/0013-agent-led-tuning-and-cli-primitives.md)、[ADR-0027](adr/0027-native-httpx-runtime-without-sdk.md)、[ADR-0028](adr/0028-layered-architecture-and-canonical-primitives.md)）
- [Agent 协作约定](agents/domain.md)（英文）：单一上下文布局、[Issue 跟踪](agents/issue-tracker.md)与[分类标签](agents/triage-labels.md)
