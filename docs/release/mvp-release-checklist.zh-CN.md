# 部署 MVP 候选版交付清单

内部测试地址以 `<GPUSTACK_URL>` 脱敏；实际地址保留在私有验收回执中。

验收一份固定的 CLI 与 Skill 组合：从准确的模型引用生成计划，明确执行，在同一新部署上完成就绪与受限文本生成，再清理验收创建的资源。正常用户部署不自动清理。调优收益、独立 Agent 表现和其他来源／后端组合分别验收，不用部署通过代替。

[English](mvp-release-checklist.md)。成功条件见[部署验收设计](../specs/deployment-acceptance-and-recovery-design.zh-CN.md)，服务端交接规则见[Server 集成契约](../contracts/server-integration-contract.zh-CN.md)。历史 upstream handoff 和 `.scratch` 过程记录不授予本候选版发布资格。

新部署采用 [Server 主导评估设计](../adr/0017-server-authoritative-deployment-evaluation.md)、首版 v1 单一规格计划及创建后配置回查。固定 wheel 的完整源码回归、安装来源复核和真实同目标生成／清理结果见 2026-09-22 验收。该结果限定于所列构建和环境；Shell 包装器、独立 Agent 与发布审批分别记录。

10 月 6 日主工作区 0.1.0 验收记录了新固定 wheel 的完整源码回归、独立安装、安装入口测试及 `local_path`/vLLM 同目标生成与清理。原有模型的已观察配置、副本和实例身份未变。独立 D1-D3、该未提交构建的托管 CI 与发布批准仍未执行。

10 月 7 日 SGLang 小模型验收复用 10 月 6 日固定 wheel，在 `.env` 指定的 Server 上完成 `local_path`/SGLang 0.5.15.post1 同目标生成与清理。首个 30 秒超时保留为失败；独立后续用例采用 90 秒上限并通过。该结果仅覆盖所列小模型与环境，独立 D1-D3 和发布条件未改变。

10 月 7 日全命令实机检查为同一固定 wheel 保存了 63 个命令的实际调用：57 通过、2 失败、3 本地拒绝、1 部分验证。正常 vLLM 配置变更与恢复、SGLang launch 及生成、Worker 标签和 cluster 名称修改与恢复取得本轮证据。两个 native target HTTP 404 和 default 切换缺口仍保留；临时资源已清理，结果仅限所列场景，不构成全命令或发布认证。

## 新候选的验收要求

首版承诺按[支持矩阵](../contracts/upstream-support-matrix.zh-CN.md)确定，不按已实现命令数量扩展。9 月 25 日验收补充了固定产物的部署和故障恢复证据；256 候选和全命令 audit 仍未通过。这份记录不替代完整本地回归、安装入口检查或独立 D1-D3。

9 月 26 日验收记录另一固定 wheel 的四来源部署、正常候选、恢复和真实终端成功路径。独立命令账本为 56 通过、2 失败、5 阻塞；256 上下文故障未复验，独立 D1-D3 和托管 CI 仍未验证。

项目采用 MIT 许可证。发布前仍按交接清单确认维护归属、官方命名、发布版本和分发权限。独立获授权的操作者提供记录前，D1-D3 保持 `not_run`；本地检查不代表托管 CI 或发布审批通过。交付包一起提供 wheel、约束、`gpustack-model-ops` Skill、引用文档、文件摘要和脱敏证据。

先冻结源码、Skill、约束文件和验收脚本，保存各自摘要，再为同一个构建记录下表结果。某项未执行就标为未验证，不能用后文的历史通过记录补齐。

| 阶段 | 新候选需要的证据 |
| --- | --- |
| 源码回归 | 完整测试、静态检查及所测文件摘要；覆盖 v1 计划、创建回查失败、密钥身份与权限拒绝、清理未知或密钥仍在、跨页读取总时限、TLS 与有限环境设置 |
| 安装包 | 新 wheel 的摘要及包内源码一致性；干净环境安装、依赖解析报告和模块加载路径 |
| CLI 组合 | 实际安装入口的请求轨迹；评估、创建、配置回查、同目标生成及清理分别记录 |
| 真实 Server | 当前构建、目标、权限与容量前置条件；真实生成、临时资源清理及原部署状态 |
| Agent／发布 | 独立 Agent 结果与发布审批各自记录，不由源码测试代替 |

这份清单描述完成条件；本轮执行结果以对应构建的回执为准。没有完整的当前证据时，不判定 MVP 已获发布批准。

## 9 月 27 日本地超时诊断

前一份本地候选调查补充了实际退出码、信号诊断和安装入口覆盖，修补了几个可确定复现的信号清理场景。历史 evaluation 失败没有保存实际退出码，仍不能认定根因。那份候选的源码在隔离的 10 微秒重复期限探测中仍被 `SIGALRM` 终止；这是独立的可复现发布阻塞项，不能直接当作历史失败的原因。

wheel `cf717bc075b85f8ca0129ad1dd92aa7e5153421ddcfc6dc4aac21f74b2e8a0b6` 的源码、包内运行代码和独立安装内容一致，也有本地验证证据，但不能标记为可发布。这个构建没有执行真实 Server 操作、托管 CI、独立 D1–D3 或发布。历史通过记录和连续成功的超时采样不能覆盖已经保存的信号失败。

后续生命周期修复改用可取消、可等待退出的信号发送方，先结束发送，再恢复调用者的信号状态。新 wheel `e9a0cc0d753ed5c469734ea5acf7826b49d9f3d318d3a7b72727834f625bf387` 的失败／通过对照及源码、安装入口验证分别记录。历史 evaluation 事件保留 `cause_unconfirmed`：成功重放不能补回当时缺失的退出码。新构建的托管 CI、独立 D1–D3 和实机验收尚未执行。

## 9 月 27 日查询预算候选

查询预算复核为 `routes list/get` 和
`clusters list/get` 补齐总读取时限。候选
`19683e7312f3a08250aa45e3e83105732ec805d2e4580c6a4f5234c11c9a7ced`
同时去掉本地构建缓存混入的 49 个 `gpustack_control` 旧文件，验包器改为拒绝额外 Python 包。
上一候选的包一致性检查未覆盖这些多余文件，其历史测试结果仍限定于原产物。新记录分别列出
本地检查和未执行的托管 CI、实机、独立 D1–D3、发布门槛。

## 9 月 27 日 ADR-0019 候选

本轮实现记录涵盖 route／target
创建核验、整条 route 的 fallback 核验，以及四个已审查的中性配置值。wheel SHA-256 为
`e78602e831b442b0b156952d238fa381cbb9c9f3d9fb795885f7fe45c46aae61`。
源码回归、干净安装身份、安装入口的 loopback 测试和配套文件摘要分别记录。

这个 wheel 尚未通过真实 Server 或独立 D1-D3 验收。历史两个 native HTTP 404 和五个
未执行的基础设施写操作仍是验收缺口，本地修复不能将其标为通过。实现保留为未提交改动，
本轮不授予发布资格。完整确认回归已通过，前一轮 evaluation 超时用例的偶发失败仍未定位，
原始失败证据保留在候选记录中。

## 冻结候选与按影响复用证据

2026-09-27 后续决定：两个 native target 404 按 Server 侧问题暂缓处理，等待测试
Server 升级后按[支持矩阵](../contracts/upstream-support-matrix.zh-CN.md)复测。它们不再作为当前
CLI 修复任务推进，但仍未认证；本决定不改变历史验收结果或其他发布条件。

9 月 27 日剩余项复核确认当前
HEAD 的四个托管 CI job 已通过，但不覆盖未提交候选。新 wheel 的只读 Server 预检、
安装入口补充回归和超时重复采样另有记录。随后单集群实机验收已为所列 wheel 完成真实生成、清理和原部署恢复，但不覆盖后续运行代码变更；独立 D1–D3 与发布批准仍未完成。

后续源码安全收口已阻止 Worker 删除，
即使模型实例列表为空也不发送请求。它改变了运行行为和配套指导，前述 ADR-0019 wheel
不包含这项限制。旧摘要和结果仍按历史候选保留；本地回归不能替代新 wheel、干净安装和实机验收。

Cluster 删除也在该轮 9 月 27 日收口中暂缓交付并在本地阻塞（`reason=cluster_deletion_scope_unverified`）。当前 `81` 命令 CLI 面已移除这些阻塞存根（`execution_restrictions: {}`），将集群与节点销毁交由 GPUStack Web UI 或 IaC 管理。安全销毁集群仍不作为首发部署的前置条件。

同一批行为修复完成后再冻结候选，保存完整 CLI／Skill 引用集合、源码和 wheel 摘要、锁文件、约束、实际依赖解析、验收脚本及目标 Server／平台范围。新的候选身份不能覆盖已经交付的旧组合字节。

| 冻结后的变化 | 需要重新取得的证据 |
| --- | --- |
| 运行代码、依赖或部署行为 | 新产物身份；完整源码回归、干净安装及受影响的安装入口／真实服务用例 |
| Skill 的命令顺序、授权规则或结果判断 | 新组合身份；相关文档和命令测试、受影响的独立 Agent 用例；未变 wheel 的证据单独保留身份 |
| 不改变命令和语义的纯文字修正 | 记录审阅差异和摘要，运行文档检查；字节未变的 wheel 证据可按原范围引用 |
| 验收实现 | 验证新复核器并单独记录结果，不改写历史原始证据 |

一次执行只有分别满足各阶段条件时才能同时提供证据，回环服务的文本不能当作真实 GPU 生成。D1 使用选定的真实认证环境；D2／D3 可使用隔离且可核验的拒绝、丢响应记录，三项仍由无原对话的独立操作者执行，不由作者演练替代。复用规则不能补齐未执行阶段、扩大环境范围或代替发布批准。

## 支持范围与交付组合

新候选分别记录 wheel/hash、源码摘要、Skill 文件清单/hash、验收脚本摘要、依赖解析和平台。CLI 运行时只在包元数据中声明纯 Python 依赖 `httpx`、`jsonschema` 和 `truststore`（见 [ADR-0027](../adr/0027-native-httpx-runtime-without-sdk.md)，运行时不导入 `gpustack` 或 `pydantic`，`gpustack==2.3.1` 仅留在 `[dependency-groups].upstream` 用于兼容 GPUStack Server `v2.3.0` 与 `v2.3.1` 的 schema 对齐测试）。依赖声明可安装的版本范围不等于测试过的组合。

| 范围 | 能作出的结论 |
| --- | --- |
| 已有安装与线上证据 | macOS arm64、Python 3.12.12、纯 Python 原生 HTTPX 运行时（`httpx==0.28.1`、`jsonschema==4.26.0`、`truststore==0.10.4`），以及可选上游 schema 对照基线 `gpustack==2.3.1`。2026-11-30，`main` 提交 `7fd0737` 与 `41fa413`（相同的 `148` 个运行时 Python 文件、`17` 个顶层组下 `81` 个注册命令、`79` 个专用 `--pretty` 渲染器、`22` 个写确认命令含 `20` 个默认 `--yes` 与 `2` 个默认 `--confirm` 且全部 `22` 个互通 `--yes`/`--confirm`、`0` 个本地阻塞存根且 `execution_restrictions: {}`、`22` 个 `--dry-run` 命令、`7` 个 `--output jsonl` 流式命令含 `1` 个 `--follow` 与 `6` 个 `--watch`、`10` 个 `--sort-by` 列表命令且全部对应上游 `uses_order_by=True`、`43` 项 `api_surface` 条目，且 `workers update` 收窄为仅调整 `--maintenance`/`--maintenance-message`）通过了本地全量回归（针对 `gpustack==2.3.1`，`7fd0737` 共 `5651` 项单测与 `420` 项子测试，`41fa413` 共 `5655` 项单测与 `420` 项子测试）、干净 wheel 独立安装（`gpustackctl-0.1.0-py3-none-any.whl`，`7fd0737` SHA-256 `83b242e8aa1262257c59846f49ecccbf4240cad52176c07f1f1746df7770916a`）、托管 GitHub Actions CI（运行 `46333210528` 至 `46421047432` 均 `9/9`）以及 `<GPUSTACK_URL>` 上的 `v2.3.1` 实机验收（见[验证摘要](validation.md)）。实机通过覆盖 Tier 1-2（`--readonly` `4/4`、`--capability-check` 两组均 `6/6`、`--scoped-key` `1/1`、`--isolated-writes` `1/1`、`test_v231_live_e2e.py` `12 passed, 2 skipped, 17 subtests`，以及 `route-targets update --max-running-requests` 与 `--clear-max-running-requests`）、空节点 `workers update --maintenance enabled/disabled`、`scripts/run_live_smoke.sh --strict --local-path-apply`（`335.68s`）、`sh scripts/run_tuning_release_gate.sh --live`（`923.79s`，`exit 0`，`acceptance_problems=[]`，`residual_resources=[]`）、`Qwen/Qwen2.5-0.5B-Instruct` 上的 `--hf-apply`（`348.1s`）与 `--modelscope-apply`（`360.73s`），以及直接经 CLI 执行的完整 `local_path`/vLLM 调优、归因 `models benchmark --trials 2`、rollout、`runtime verify`、`restore-plan`/`restore-verify`、`models update`、`models restart` 与 `models delete` 生命周期，原模型 `id=30` 已恢复 `ready` 且零漂移。实机 `models file-reset`、非 LLM `models smoke`、Catalog 部署 apply、Ascend NPU 模型执行、多节点分布式 PD 实例、Linux 客户端实机运行、第三方独立盲测 `D1-D3`（`independent_blind_agent`，`#6`）、剩余宿主 Agent `external_validation`（Claude Code 模型调用、Cursor 与第三方独立宿主验证；`2026-11-30` 已本机实测 `npx skills@1.7.4` 安装、`Codex 0.169.1` 与 `Pi 1.5.0` 只读调用及 `Claude Code 2.1.317` 启动发现）以及正式版本／tag／归属签字（`#43`）仍为 `not_run`。历史提交 `2038acd`（CI 运行 `46283219597`）、`6e47bb1`（CI 运行 `46248516613`）、`8dd3eb1`（`115` 命令面，CI 运行 `46144398855`）及 9 月 `v2.2.3` 记录保留于[验证摘要](validation.md)与下文作为历史对照。 |
| 有界同步操作 | 依赖 POSIX 主线程与可用的信号能力；Windows 原生或嵌入式工作线程不由可安装性推导支持。其他平台分别验收。 |
| 评估与运行 | Server 评估、持久化配置、ready、smoke 与参数生效分别判定；启动日志版本不证明 build digest。 |
| 既有部署 | 普通观察和明确运维不共用完整恢复总门槛；监督式变更与归因重复测量仍有各自完整性要求，客户配置覆盖率尚未测得。 |
| 独立操作者 | [D1-D3 任务卡](tuning-agent-evaluation.md)分别验证正常、拒绝和未知写入接手；未执行保留 `not_run`。 |

同步读取采用 I/O 超时、计时信号和返回前的单调时钟检查。回调吞掉超时异常时，迟到结果仍被拒绝；这不是可在任意 C 扩展内部强制终止的进程看门狗。[Python 信号规则](https://docs.python.org/3.12/library/signal.html)说明了信号分发限制，不能将一项命令的等待参数解释成跨调用硬预算。

## Q1–Q6 修订候选：2026-09-22

修订候选 wheel SHA-256 为 `153f65441ae1dab775c92206049cc1dc45c927ca3f815beb56a2cf3b98207b7a`，96 个包内 Python 文件与运行源码一致。它包含显式 HTTPX/truststore 依赖，以及同步观察迟到结果的拒绝规则。前次完整测试日志与 JUnit 记录为 1433 passed、103 subtests passed、两条依赖弃用警告；续做开始时，288 项摘要与该次冻结记录一致，没有把遗留的“运行中”汇总状态当成测试结果。

本次随后收紧验收报告的整数类型检查，增加四项故障回归。Q1–Q6、发布复核、记录交接、依赖及文档专项为 159 passed、44 subtests passed，运行源码未变。这个结果是完整基线加定向变更验证，不是又一次最终全量运行。安装入口另完成 27 次本地 CLI 调用，私有 plan、回执与阶段报告通过交叉复核。

2026-09-22 21:32:40–21:36:54 UTC，安装后的同一修订包在 `<GPUSTACK_URL>`、集群 1、Worker 3 上完成 `local_path`/vLLM 验收。模型 41、route 66、target 59 和临时受限 key 65 完成配置回查、就绪、一次流式生成及清理，残留为空。验收及原部署前后观察共 25 次 CLI 调用，准入、计划和附加诊断另计；原模型 30 未被修改，实例 100 与已观察配置摘要保持不变。它不构成原模型恢复或业务性能无影响的证明。

本次没有运行整段 Shell `--live`，也没有独立 Agent 评测。D1–D3 保持 `not_run`；代表性既有配置覆盖和调优收益仍按各自里程碑验收。以下较早候选记录保留原来的构建和范围，不覆盖本修订。

## 已验证候选：2026-09-22

wheel SHA-256 为 `e689692a65c6f3a7891e4e88f046e65cf2be4565b91dce470873cc475c5e462d`，96 个 Python 文件与所测源码一致。完整源码回归为 1398 passed、103 subtests passed；随后仅修正 Skill 文档并增加 6 项文档回归，相关 40 项测试及 44 个 subtests 通过。

安装后的同目标真实验收通过：模型 40、route 65、target 58、临时受限 key 64 完成 1 次流式生成并清理，残留为空。原模型 30 和实例 100 的观察状态未变。完整命令与构建边界见当日记录。这不是整段 Shell `--live` 或独立 Agent 的通过结论，也不自动授权发布。

## 历史候选产物：2026-09-21

2026-09-21 的候选包使用内部版本 `0.1.0`，以 wheel SHA-256 区分尚未提交的候选构建，不将版本字符串当成唯一身份。当次收尾没有修改运行源码，也没有创建 tag、提交或发布。

- wheel：`gpustackctl-0.1.0-py3-none-any.whl`
- SHA-256：`5a61103d4989a86d742ac76900d0a5835e32b95889d2079a628f08daa92a2ff7`
- 包内 98 个 Python 文件与所测运行源码一致。
- 配套交付物：版本约束、完整依赖安装记录、Skill 文件摘要、验收实现摘要和本清单。

安装验证组合为 macOS arm64、Python 3.12.12、GPUStack SDK 2.1.2、HTTPX 0.28.1、Pydantic 2.13.4。其余依赖在新环境解析；依赖声明范围不代表所有版本或平台通过。

## 安装和命令交接

以下是新候选的可复现安装方式。在仓库根目录执行，并将 `dist` 下文件替换为实际构建产物；同时交付 [constraints/mvp.txt](../../constraints/mvp.txt)。独立发布目录也应包含同样的相对路径。

```bash
python3.12 -m venv .venv-mvp
.venv-mvp/bin/python -m pip install --constraint constraints/mvp.txt ./dist/gpustackctl-0.1.0-py3-none-any.whl
.venv-mvp/bin/python -m pip check
.venv-mvp/bin/gpustackctl --help
```

`constraints/mvp.txt` 固定用于复现的集成与证书信任依赖版本，不是全平台依赖锁。完整解析结果另存于安装报告；不要将开发目录加入 `PYTHONPATH`，也不要用开发虚拟环境的 `.pth` 代替干净安装。

2026-09-21 的历史候选完成了干净安装、包来源检查和 `pip check`。安装后的 36 次 CLI 调用连接本地替代 HTTP 服务，验证失败计划的写前拒绝、已知 key 元数据保留、合法恢复，以及同一新部署的就绪、1 次受限流式生成和清理。该验收的资源残留为空。这是安装包组合证据，不是真实 GPUStack 生成或独立 Agent 评测。

## 线上 gate 的准入和收尾

执行完整 Shell gate 前，先用 CLI 复核服务器、准确模型路径、资源容量、基线和原模型恢复所需的受限凭据。所有相关操作还必须被执行环境允许。不能先暂停原模型，再处理凭据问题；也不能因为工具拒绝而改发 HTTP、替换管理 key 或换工具绕过。

具备条件并获得对应授权后，使用现有入口：

```bash
GPUSTACK_RELEASE_EVIDENCE_FILE=/absolute/private/path/release.json \
GPUSTACK_LIVE_LOCAL_PATH_MODEL=/absolute/worker/model/path \
sh scripts/run_tuning_release_gate.sh --live
```

环境中的服务器、管理凭据、后端和 cluster 必须来自本次已审阅选择。路径示例不是可直接执行的服务器配置。自动 case 会创建自己的短期受限 key；仅持有另一个可用推理 key，并不足以满足这个 case 的创建与清理权限。

该 Shell gate 先跑本地检查，再进入同目标线上 case。源码解释器路径与安装包验证分开记录；安装包通过不等于 Shell wrapper 通过。中断后保留 `.stages.json` 和独立 `.apply-result.json`，先核实原资源和未知请求，不重跑整个流程。最后复核临时资源及获准借用容量的原部署；没有新建或暂停就没有本轮恢复操作。

验收预检通过所选 CLI 执行 `clusters list`，路由和模型文件发现也使用公开命令，共用产品的地址、证书信任及错误规则。显式设置 `GPUSTACK_LIVE_CLI_BIN` 时，只使用该可执行文件；找不到就停止，子进程不继承开发环境的 `PYTHONPATH`／`PYTHONHOME`。源码 gate 与自定义安装验证仍分别记录，不能互相冒充。

发布复核读取指定证据位置的 `.plan.json` 和 `.apply-result.json` 同级私有文件，不跟随报告中任意路径。原生计划在首个远端动作前保存，回执沿用 CLI 的 `--result-file`；三份文件都不能覆盖。汇总阶段重新核对计划内容/hash、Server 复核输入、创建目标及配置回查字段，缺失、错配或未知均不能靠 `passed=true` 放行。历史计划过期不妨碍只读审查既有执行证据，也不允许再次执行该计划。

证据版本、推理请求数、HTTP 状态码和响应内容长度按整数字段校验。布尔值不能代替数值，错误类型也不能仅因比较结果相等而通过。

这项复核证明本地记录之间的关联，不是签名、服务端事务或对恶意操作者的防伪系统。历史验收保持原始范围，不能补造缺失文件；新验收实现与旧报告的复核结果另行记录。

临时 key 清理通过 `api-keys delete --yes` 单次执行，未知结果保留失败，不自动重发。Catalog 过滤和 `/v1/models` 可见性的补充 Server API 探针仍是单独的只读能力检查，不计入完整 CLI 部署闭环或真实生成证据。

## 历史判定：2026-09-21 候选

| 当次检查 | 历史证据 | 当次判定 |
| --- | --- | --- |
| 五类严格审查修复 | 1283 passed、110 subtests passed 的完整记录；本轮开始时 258 项所测文件摘要与记录一致 | 已有全量证据，非本轮重跑 |
| 公开回退说明 | README 和生产计划已对齐 ADR-0016；定向文档反例先失败、修正后通过 | 已修正 |
| 该历史 wheel 干净安装 | 指定组合的新虚拟环境、来源检查及依赖检查 | 通过 |
| 安装后 CLI 组合 | 36 次实际 CLI 子进程调用，本地 HTTP | 通过限定范围 |
| 该次完整 Shell `--live` | 只读服务器检查已执行；补充前置条件核查被工具安全检查拦截 | 未执行，`unverified` |
| 该历史安装包真实新目标生成与清理 | 没有在本轮创建真实部署或发送真实推理 | 未验证 |
| 正式发布 | 不由测试输出或本清单授予 | 未批准 |

2026-09-21 14:46 UTC，安装后的 CLI 读取 `<GPUSTACK_URL>`，模型 30 为 1/1 ready、实例 100 running。14:47 UTC 完成该目标快照及模型文件、Worker、key 元数据的只读调用。后续摘要核查被工具拦截，因此没有把历史密钥有效性或历史显存数值当作当前准入结果。本轮未尝试创建真实 key、暂停模型、部署模型或执行真实推理。

上表只记录 2026-09-21 的结果。后续 v1 计划、创建回查和连接信任的固定包证据见 2026-09-22 记录。继续变更源码或配套材料时，按“新候选的验收要求”确定需要重验的范围；不要改写历史结果或把它们直接延续到另一构建。
