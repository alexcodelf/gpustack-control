# 从零逐项验证 CLI

示例使用占位地址；执行前将其替换为 `.env` 中的实际 `GPUSTACK_URL`。

一次实机验证使用新的运行目录、固定安装包和当前服务器资源。历史记录只帮助找到命令和安装路径，不提供本轮通过结论。先读取 `.env` 中的测试服务器，保存当前基线，再按依赖顺序执行明确的测试阶段。

## 选择安装包和新目录

测试控制程序在仓库环境中运行，实际请求由 `--cli-bin` 指定的安装入口发出。子进程清除开发目录的 `PYTHONPATH`，并使用私有配置目录。每个阶段重新核对源码、wheel 和安装目录的运行时文件；同一轮不能混用不同 wheel。

在仓库根目录设置以下变量，将安装入口和 wheel 替换为本次选择的实际路径：

```sh
CLI=/absolute/path/to/candidate-venv/bin/gpustackctl
WHEEL=/absolute/path/to/gpustackctl-0.1.0-py3-none-any.whl
RUN="$PWD/.scratch/fresh-cli-$(date +%Y%m%d-%H%M%S)"
SERVER=http://gpustack.example.invalid/

fresh_phase() {
  PYTHONPATH="$PWD/src:$PWD" .venv/bin/python -B -m tests.live.run_fresh_cli \
    --run-dir "$RUN" --cli-bin "$CLI" --wheel "$WHEEL" \
    --expected-server "$SERVER" "$@"
}

fresh_phase --phase local
fresh_phase --phase inventory
```

每次从零验证都创建新目录。沿用同一个 `RUN` 只表示继续该轮，不能覆盖基线或把另一轮的结果合并进来。`.env` 只按文字读取连接值，不作为 Shell 执行；凭据不打印到结果文件。`--expected-server` 与 `.env` 不一致时拒绝执行。

## 按阶段逐个执行

每行只运行该阶段，不会自动开始下一阶段。检查本阶段结果后再继续；不要把下表改成遇错仍无限推进的循环。

| 阶段 | 前置条件与检查内容 | 显式效果选项 |
| --- | --- | --- |
| `local` | 在私有目录保存、列出、切换和读取测试 profile | 无远端写入 |
| `inventory` | 当前集群、Worker、GPU、模型、路由、key 清单与详情；日志和就绪观察 | 无 |
| `route-key` | 新建唯一命名空路由，修改描述和权限，创建及更新短期受限 key | `--allow-writes` |
| `prepare-model` | 实际模型来源检查、当前缓存文件、Server 评估和新计划 | `--allow-assessment` |
| `deploy-model` | 同一新计划、显存余量、一次创建、配置回查及真实就绪 | `--allow-assessment --allow-writes` |
| `snapshot-runtime`（部署就绪后立即执行） | 原始配置快照、带实例代次的启动观察、私有结果文件；不要等其他测试刷掉启动日志 | 无 |
| `model-ops` | 新模型专用 key、真实生成、单请求 benchmark、独立 target 修改和清理、模型描述更新 | `--allow-writes --allow-inference` |
| `readonly-runtime` | 从已有模型取得新的只读快照；观察运行记录和无变化恢复计划，不执行恢复 | 无 |
| `runtime-change` | 完整可恢复基线、已支持的原生参数、实际实例替换和恢复核验 | `--allow-writes --allow-inference` |
| `scale` | 仅新模型执行 `1→0→1` 并等待重新就绪 | `--allow-writes` |
| `incident-recovery` | 明确选择恢复本轮失败候选的原始基线；保留原失败，不重放原实例删除 | `--allow-writes --allow-inference` |
| `launch-cancel` | 真终端选择、Server 评估、审阅、明确取消；仅部分覆盖 | `--allow-assessment` |
| `cleanup-model` | 停止并删除已确认由本轮创建的模型，核对 target 清理 | `--allow-writes` |
| `cleanup-control` | 撤销本轮 key、删除本轮空路由、核对缺失状态 | `--allow-writes` |
| `infrastructure` | 没有可销毁的 Worker/集群时记录阻塞，不改动共有基础设施 | 无 |
| `postflight` | 重新比较资源 ID、原有模型配置摘要、副本数和实例 ID；清理本轮本地凭据文件 | 无远端写入 |
| `audit` | 核对原始回执并生成全部命令的 JSON/JUnit 结果 | 无远端请求 |

例如：

```sh
fresh_phase --phase route-key --allow-writes
fresh_phase --phase prepare-model --allow-assessment
fresh_phase --phase deploy-model --allow-assessment --allow-writes
fresh_phase --phase snapshot-runtime
fresh_phase --phase model-ops --allow-writes --allow-inference
```

小模型、Worker 3、集群 1、本地缓存路径及原生参数定义在 `tests/live/fresh_model_cases.py`。它们是当前测试环境的明确输入，不是自动选择算法或性能建议。更换环境时先审阅这些输入；文件或集群不可见、Server 拒绝、GPU 余量不足时停止该部署路径。不会自动寻找更大配额、修改旧计划 hash 或停止已有模型。

恢复测试在请求 Server 评估前先检查本地参数和环境回放范围，保留原规格的 `--enforce-eager` 和 `OMP_NUM_THREADS=1`。新快照 v3 区分环境空值与缺失。运行时证据中的环境项保持进程级未验证；只在同一临时模型上改变上下文长度并恢复原值。每次替换后立即读取当前代次启动证据，不导入旧的成功记录，也不自动重启已有业务实例补日志。

候选引擎启动失败时，可单独审阅并调用 `incident-recovery`。它只接受本轮已拥有模型的完整原始基线，先读取原 journal 并确认原删除已被接受且旧实例已不在当前集合，再为观察到的失败代次生成独立恢复计划。原 journal 保持不变；未知或仍待执行的原删除不能通过新计划绕过。恢复后仍需实际参数和受限推理证明，候选失败不会因恢复成功而被改写为通过。

`plan-only` 和 `benchmark-only` 用于修正测试夹具后进行新的有界复测。新输出使用新文件名，保留旧失败及其实际请求数。计划保存文件为 JSON 响应 envelope；benchmark 文件按一行一个非空 UTF-8 提示词读取，不能把格式化 JSON 数组当作一个提示词。

## 逐项用例和结果判定

`tests/live/fresh_case_catalog.py` 为每个公共叶子命令提供前置条件、执行阶段和预期证据；单元测试将该集合与实际 parser 比较，避免新增命令被漏记。实际命令和回查断言位于 `fresh_cli_cases.py`、`fresh_model_cases.py`、`fresh_runtime_cases.py` 等测试模块。

`run.json` 在请求发出前记录意图，`calls/NNN.json` 保存实际参数、退出码、脱敏响应和时间。配置写入须回查字段，生成须验证真实响应，删除须重新观察缺失状态。未知写入不自动重放；用例不能用相邻的查询、帮助或假 ID 错误替代其目标命令。

`passed` 只说明该轮用例的明确范围通过。`failed` 保留实际调用或断言失败。`blocked` 表示安全前置条件不满足，未执行目标命令。`partial` 表示只覆盖部分路径，或另一场景仍有未解决失败。后一次成功不能抹掉另一个失败场景；只有写明测试夹具修正原因且有新的对应通过执行，才可关联关闭夹具失败。

`models snapshot create` 可以正确保存一个不可完整恢复的快照；这不证明恢复能力通过。已有模型上的 `restore-plan` 无变化结果，不是执行恢复。交互取消不是成功部署。模型删除使其自动路由消失，不是 `routes delete` 或 `route-targets delete` 的显式执行证据。

## 清理及交接

```sh
fresh_phase --phase cleanup-model --allow-writes
fresh_phase --phase cleanup-control --allow-writes
fresh_phase --phase postflight
fresh_phase --phase audit
```

只清理成功创建回执确证拥有的资源。自动级联后已消失的路由记录为缺失观察，不伪造删除通过。写入结果未知、身份漂移或清理失败时保存原记录，交接剩余资源，不能按同名推断归属。

`verified-results.json` 是回执核对后的报告，`command-coverage.json` 是完整命令矩阵，`fresh-command-results.xml` 供测试系统读取。阻塞和部分覆盖在 JUnit 中不计为通过。存在未通过命令或收尾未通过时，最终 `audit` 返回非零。

导出证据时排除 `.env`、`config/`、`secrets/` 和所有真实凭据。原有资源前后摘要一致只证明观察范围一致，不证明共享硬件没有经历瞬时负载或延迟变化。此套测试也不代替独立 Agent 的 D1–D3 验收。
