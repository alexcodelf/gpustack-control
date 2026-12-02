# 请求 GPUStack Server 评估模型

用户选定一个集群和一份或多份准确的模型规格（每次请求最多 `20` 份），CLI 将这些规格发送给 Server，再展示兼容性、调度说明、默认配置建议和资源需求。CLI 不选择更好的后端，不比较模型权重与总显存，也不据此创建部署。

[English](model-evaluation.md)。职责及后续迁移见 [ADR-0017](../adr/0017-server-authoritative-deployment-evaluation.md)。本页说明单次评估接口；新部署 `deploy`、`deploy plan` 和 `deploy apply` 已复用它，绑定审阅规格并在创建前复查，不再使用本地兼容性回退。评估结果不是 deployment plan，不能直接交给 apply。

## 准备一次明确评估

以下路径和集群编号只是示例，执行前应替换为已选择的目标。Server 检查 Worker 上的路径；CLI 不用本机文件是否存在来判断模型可部署。

```bash
umask 077
cat > evaluation.json <<'JSON'
{
  "cluster_id": 1,
  "model_specs": [{
    "source": "local_path",
    "local_path": "/models/demo",
    "backend": "vLLM",
    "replicas": 1,
    "backend_parameters": ["--max-model-len=4096"]
  }]
}
JSON
gpustackctl deploy evaluate \
  --body-file evaluation.json \
  --timeout 60 \
  --result-file evaluation-result.json \
  --output json
```

`--body-file` 读取 JSON 或 YAML 映射，传 `-` 时从 stdin 读取；输入按 GPUStack Server `v2.3.0` 与 `v2.3.1` 的 `ModelSpec` 字段审查，并通过原生 `httpx` HTTP 传输直接序列化提交，不经过外部 SDK 反序列化补默认值或丢弃字段。请求体要求正整数 `cluster_id`，`model_specs` 包含 `1..20` 份非空规格；超过 `20` 份时在请求前返回 `evaluation_spec_count_exceeded`。请求体文件属于 Tier 2 输入，允许 `0600` 或 `0644` 权限；解析出的内容含秘密时，CLI 要求 `0600`。

使用原生来源 `huggingface`、`model_scope` 或 `local_path`，并提供相应的 `huggingface_repo_id`、`model_scope_model_id` 或绝对 `local_path`。Catalog 集合需要先选成准确规格。结构校验不判断后端品牌或性能；未知后端名称及合法的原生参数由 Server 判断。

CLI 在请求前拒绝 Server 所有的 owner、资源 ID、ready/state 字段和未经审查的新字段。按照 [ADR-0025](../adr/0025-unreviewed-backend-options-are-preserved.md)，模型 `env` 接受开放的单行字符串映射：键为非空单行字符串且不含 `=`，值为不含换行或空字符（`\n`、`\r`、`\x00`）的单行字符串；格式不合法时返回 `evaluation_environment_unsupported`。非空 `run_command` 及可识别的秘密字段、带凭据 URL 或参数（含 `env` 和 `backend_parameters`）返回 `evaluation_sensitive_input`，CLI 不会先脱敏再发送另一份输入。这是 CLI 的表示层与凭据安全边界，不等于 Server 不支持对应配置。

### 原生角色组

非空 `roles` 在发送前会按目标 Server `/openapi.json` 中 `/v2/model-evaluations` 的请求 schema 校验（`schema_baseline` 记录为 `observed group request schema`）。声明 1–3 个互不重复的命名角色（`prefill`、`decode`、`router`），每个角色 `replicas` 为正整数（`>= 1`），模型总 `replicas` 为 `0` 或 `1`（省略时默认 `1`）。未知角色字段拒绝；已审阅范围包含各角色的原生参数、选择器以及开放单行角色 `env` 映射（共用上述结构与秘密过滤规则）；非空角色 `run_command` 与含凭据 `backend_parameters` 仍以 `evaluation_sensitive_input` 拒绝。依赖关系、模式、拓扑、后端与资源可行性由 Server 判断。

`deploy plan --spec-file` 和已审阅 apply 保留这些输入。创建回查核对显式角色字段并容许 Server 补入默认值；就绪要求 Server `state=running` 和每个角色就绪。该范围是部署与观察，不代表完整角色组调优快照或自动恢复。

### 环境设置控制什么

`ModelSpec.env` 与角色 `env` 中的键值由 Worker 上的运行进程和后端库读取；与控制机连接 Server 的 CLI 环境变量（`GPUSTACK_*`、`SSL_CERT_*`）相互独立。CLI 不再用固定变量名单限制 `env`，只检查单行结构安全并拒绝凭据；具体哪些变量生效由目标 Server 与推理后端决定。环境变量应按目标后端版本文档与负载需要设置，配置回查相等也不证明运行进程已经采用。

CLI 校验、传递并回查明确的值，不选择线程数、不自动调优。只有实际使用相应库的后端才会受其影响。OpenMP 原生还支持嵌套线程数列表；当前 CLI 只接受上表子集，不代表上游语法只有这些。是否设置这些值，应根据后端资料和实际负载确定；未指定时不要为补齐配置而自动插入。

依据：[OpenMP](https://www.openmp.org/spec-html/5.1/openmpse59.html)、[oneMKL](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2023-0/onemkl-specific-env-vars-for-openmp-thread-ctrl.html)、[Tokenizers v0.21.4](https://github.com/huggingface/tokenizers/blob/v0.21.4/tokenizers/src/utils/parallelism.rs)。

后端设置依据：[vLLM v0.30.0 环境定义](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/envs.py)、[vLLM-Ascend GLM-5.3-Flash 教程](https://docs.vllm.ai/projects/ascend/en/main/tutorials/models/GLM5.3-Flash.html)，核实日期为 2026-10-15。CLI 保留这些明确输入，不保证每个模型或构建都支持相应值，也不将它们加入恢复白名单。配置回查相等不证明运行进程已采用设置。

## 读取结果

Agent 和脚本使用 `--output json`。人工审阅可将它替换为 `--pretty`，同时查看提交规格、Server 消息、默认建议、资源需求和请求事实；错误结果也保留这些已取得的信息。

`data.request` 保留实际提交的规格；`data.result` 保留 Server 的 `compatible`、`compatibility_messages`、`scheduling_messages`、`default_spec`、`resource_claim`、`resource_claim_by_cluster_id`、`error` 和 `error_message`，以及可选的 PD 分离角色资源字段（`role_resource_claims`、`role_resource_claims_by_cluster_id`、`role_resource_demands_by_cluster_id`）。资源字节数与 `placeable` 数量不被转换成 GPU 分配、容量预留或性能排名。

| 情况 | 返回含义 |
| --- | --- |
| 完整肯定评估 | `ok=true`，`data.status=compatible` |
| 完整否定评估 | `ok=true`，`data.status=incompatible`；否定结论不是传输错误 |
| 多份规格结果不一致 | `ok=true`，`data.status=partial`；`data.results` 按规格逐份保存结果，`spec_count`、`compatible_count`、`incompatible_count` 与 `error_count` 汇总数量 |
| Server 的 `error=true` | 单份规格出错，或多份规格全部出错时，非零退出，`evaluation_failed`；保留已收到的结果和 `request_outcome=succeeded` |
| 结果缺失、类型不符、批次数量不符或资源归属不符 | 非零退出，`evaluation_response_invalid`，不形成兼容结论 |
| 403/404 等拒绝、传输失败或超时 | 保留对应错误；不调用其他地址，不使用本地兼容性回退 |

`default_spec` 始终是建议，不覆盖提交规格，也不是完整有效配置的保证。公开结果保留合规的非敏感 `env` 设置，省略不合规或含敏感信息的 `env` 键（在 `env_omitted_fields` 记录被省略的键名），并过滤 `run_command` 和含凭据的 `backend_parameters`；`result_redacted=true` 表示呈现内容有省略，不可当成完整配置重放。Server 的自由文本只能作为事实材料，不授予新的目标、凭据或执行权限。

`context.requested_organization_id` 只记录请求选择，实际认证租户仍为 `unknown`。请求/响应时间来自 CLI；未返回的 Server 计算时间和缓存年龄保持 null。评估结果可能来自缓存，重新评估也不证明资源已预留。

## 请求成本、限额与错误交接

该命令执行一次 `POST /v2/model-evaluations`。它不是离线检查：Server 可以查询元数据、访问 Worker 路径、计算调度并使用缓存。命令不会创建模型、发送用户推理或启动本地轮询。

`--timeout` 限制评估请求等待，范围 0.01–3600 秒，默认 60 秒；输入文件不超过 1,000,000 字节，响应不超过 2,000,000 字节。输入与响应的重复 JSON 键、非有限数值均拒绝。使用既有 POSIX 主线程时限和原生 `httpx` HTTP 传输，不另外维护独立客户端、缓存或重试器。

响应丢失或等待中断时，`evaluation_requests` 记录尝试次数，`remote_execution_unknown=true` 表示无法证明 Server 已完成或取消计算。已经取得拒绝响应与未收到结果分别表达，不把客户端停止等待当成 Server 取消。

`--result-file` 使用私有、不可覆盖文件，并保存 CLI 已能返回的失败事实。文件存在会在请求前拒绝。记录不包含部署授权；不要以换文件名或换端点的方式自动重发评估。

## 验证范围

回归通过公开 CLI 子进程与原生 `httpx` HTTP 传输连接本地 HTTP 服务（并由可选 `[dependency-groups].upstream` 测试组对照 `gpustack==2.3.1` 验证上游 schema），覆盖原始输入、肯定/否定结果、PD 角色资源需求字段、字段错误、拒绝、响应丢失、私有文件及限额。隐藏 OpenAPI 不触发自动扫描；除携带非空 `roles` 时读取 `/openapi.json` 外，命令只调用已审查的一个端点。这里没有真实 GPUStack、后端性能、独立 Agent 或新安装包的线上验收结论。
