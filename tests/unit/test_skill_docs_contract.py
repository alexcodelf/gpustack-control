from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = "skills/gpustack-model-ops"


def read_doc(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def read_models_contract() -> str:
    return read_doc(f"{SKILL_DIR}/references/models-and-logs.md")


def normalize(text: str) -> str:
    return " ".join(text.replace("`", "").lower().split())


def anchor_ids(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r'<a id="([^"]+)"></a>', text))


class SkillDocsContractTests(unittest.TestCase):
    def test_discovery_docs_keep_local_and_schema_query_boundaries(self):
        for path in (
            "docs/contracts/cli-command-contract.md",
            "docs/contracts/cli-command-contract.zh-CN.md",
            "docs/specs/gpustack-cli-mvp-spec.md",
            "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
        ):
            with self.subTest(path=path):
                self.assert_contains_all(
                    read_doc(path),
                    [
                        "capabilities --local",
                        "--resource models --operation update",
                        "--field",
                        "model_update_field_not_declared",
                        "capability_query_conflict",
                        "unknown",
                    ],
                )

    def test_tuning_references_link_the_shared_policy_without_an_environment_allowlist(
        self,
    ):
        for path in (
            f"{SKILL_DIR}/references/engines.md",
            f"{SKILL_DIR}/references/tuning.md",
        ):
            with self.subTest(path=path):
                doc = read_doc(path)
                self.assertIn("native", doc.lower())
                self.assert_contains_none(
                    doc,
                    [
                        "allowlist currently accepts",
                        "rejected as unreviewed",
                        "expandable_segments` only",
                        "未知键或非法值拒绝整个映射",
                    ],
                )

    def test_current_parameter_docs_do_not_restore_the_unknown_name_blocklist(self):
        for path in (
            "README.md",
            "docs/specs/gpustack-cli-mvp-spec.md",
            "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
            f"{SKILL_DIR}/references/models-and-logs.md",
            f"{SKILL_DIR}/references/tuning.md",
            f"{SKILL_DIR}/references/engines.md",
        ):
            with self.subTest(path=path):
                self.assert_contains_none(
                    read_doc(path),
                    [
                        "Unknown keys block the whole mapping",
                        "unreviewed options keep the entire field blocked",
                        "unknown values and unreviewed options",
                        "unreviewed_backend_parameters",
                        "未知或敏感键阻塞整个映射",
                        "未知键拒绝整个映射",
                        "未审查选项会阻塞整个字段",
                        "一个引擎已审查的参数在另一引擎上仍被拒绝",
                    ],
                )

    def test_projection_and_file_identity_limits_are_documented(self):
        self.assert_contains_all(
            read_doc("docs/contracts/cli-command-contract.md"),
            [
                "Success and failure responses",
                "configuration_values_projected",
                "Historical credential-bearing snapshots are rejected",
            ],
        )
        self.assert_contains_all(
            read_models_contract(),
            ["ModelFilePublic", "worker_id", "worker_name", "unknown"],
        )

    def assert_contains_all(self, text: str, required: list[str]) -> None:
        haystack = normalize(text)
        for item in required:
            self.assertIn(normalize(item), haystack)

    def assert_contains_none(self, text: str, disallowed: list[str]) -> None:
        haystack = normalize(text)
        for item in disallowed:
            self.assertNotIn(normalize(item), haystack)

    def test_public_transport_docs_do_not_authorize_response_driven_writes(
        self,
    ) -> None:
        for path in (
            "README.md",
            "docs/specs/gpustack-cli-mvp-spec.md",
            "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
        ):
            with self.subTest(path=path):
                self.assert_contains_none(
                    read_doc(path),
                    [
                        "after a `/v2` 404",
                        "the CLI updates the owning route's target",
                    ],
                )
        self.assertIn(
            "server-integration-contract.md",
            read_doc("docs/README.md"),
        )
        self.assertIn(
            "server-integration-contract.md",
            read_doc("docs/guides/model-ops-guide.md"),
        )
        self.assertIn(
            "server-integration-contract.md",
            read_doc("docs/specs/gpustack-cli-mvp-spec.md"),
        )
        self.assertIn(
            "server-integration-contract.zh-CN.md",
            read_doc("docs/specs/gpustack-cli-mvp-spec.zh-CN.md"),
        )

    def test_skill_md_declares_agent_runtime_contract(self) -> None:
        self.assert_contains_all(
            read_doc(f"{SKILL_DIR}/SKILL.md"),
            [
                "agent runtime contract",
                "gpustackctl CLI -> GPUStack",
                "JSON",
                "ok",
                "data",
                "warnings",
                "errors",
                "deploy plan",
                "deploy apply",
                "models resolve",
                "access create",
                "wait_timeout",
                "dependency_error",
                "cleanup_required",
                "models-and-logs.md",
                "references/execution.md",
                "Read one guide",
                "meta.follow_up",
            ],
        )

    def test_readme_and_specs_share_runtime_diagnosis_contract(self) -> None:
        for name in (
            "docs/specs/gpustack-cli-mvp-spec.md",
            "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
            f"{SKILL_DIR}/references/deployment.md",
            f"{SKILL_DIR}/references/models-and-logs.md",
        ):
            with self.subTest(name=name):
                self.assert_contains_all(
                    read_doc(name),
                    [
                        "runner_image_pull_failed",
                        "runtime_bind_address_unavailable",
                        "distributed_store_unreachable",
                        "runtime_label_invalid",
                        "runtime_readiness_not_reported",
                    ],
                )

    def test_resource_pressure_contract_is_documented_across_surfaces(self) -> None:
        for name in (
            "docs/specs/gpustack-cli-mvp-spec.md",
            "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
            f"{SKILL_DIR}/SKILL.md",
            f"{SKILL_DIR}/references/deployment.md",
        ):
            with self.subTest(name=name):
                self.assert_contains_all(
                    read_doc(name),
                    [
                        "resource_remediation",
                        "No suitable workers",
                        "replan",
                    ],
                )
        self.assert_contains_all(
            read_doc(f"{SKILL_DIR}/SKILL.md"),
            [
                "automatic_stop",
                "No suitable workers",
                "readiness_blocked",
            ],
        )
        self.assert_contains_all(
            read_doc(f"{SKILL_DIR}/references/deployment.md"),
            [
                "Request a new Server assessment",
                "stopping existing models requires separate confirmation",
                "never reuse old plan",
            ],
        )

    def test_command_docs_declare_runtime_subcontracts(self) -> None:
        for name in ("deployment.md", "models-and-logs.md", "access.md"):
            with self.subTest(name=name):
                self.assert_contains_all(
                    read_doc(f"{SKILL_DIR}/references/{name}"),
                    [
                        "Use this guide",
                        "SKILL.md",
                        "gpustackctl",
                    ],
                )

    def test_command_docs_show_input_and_output_examples(self) -> None:
        spec = read_doc("docs/specs/gpustack-cli-mvp-spec.zh-CN.md")
        self.assert_contains_all(
            spec,
            [
                "命令接收",
                "成功时重点查看",
                "gpustackctl models resolve qwen3",
                "gpustackctl deploy plan",
                "gpustackctl deploy apply",
                "gpustackctl models status",
                "gpustackctl models logs",
                "gpustackctl access create",
                "gpustackctl access show",
                "gpustackctl api-keys delete",
                "data.candidates",
                "data.plan_id",
                "data.wait",
                "data.analysis",
                "data.snippets",
            ],
        )
        self.assert_contains_all(
            read_models_contract(),
            [
                "gpustackctl models resolve qwen3",
                "gpustackctl models status --route qwen-qwen3-8b",
                "`data.model_before`",
                "`data.route_cleanup`",
            ],
        )
        self.assert_contains_all(
            read_doc(f"{SKILL_DIR}/references/deployment.md"),
            [
                "deploy plan --source huggingface --model Qwen/Qwen3-8B",
                "deploy apply --plan-file /tmp/confirmed-plan.json --confirm --wait",
                "`data.plan_id`",
                "`data.progress`",
            ],
        )
        self.assert_contains_all(
            read_doc(f"{SKILL_DIR}/references/access.md"),
            [
                "access create --yes --route qwen-qwen3-8b",
                "access show --route qwen-qwen3-8b",
                "api-keys delete --id 123",
                "`data.api_key`",
                "`data.resource`",
            ],
        )

    def test_tty_docs_show_a_concrete_confirm_before_write_flow(self) -> None:
        spec = read_doc("docs/specs/gpustack-cli-mvp-spec.zh-CN.md")
        self.assert_contains_all(
            spec,
            [
                "交互式终端完整示例",
                "gpustackctl deploy --model qwen3",
                "No GPUStack resources will change until you choose an action",
                "Select model candidate",
                "Server-assessed deployment",
                "Choose an action",
                "Route is ready. Create scoped access separately",
                "不会创建 model、route 或 key",
            ],
        )
        self.assertNotIn("[stderr]", spec)
        self.assert_contains_all(
            read_doc(f"{SKILL_DIR}/references/deployment.md"),
            [
                "## 7. Interactive `deploy` (human TTY only)",
                "Choose an action [3 cancel]: 1",
                "No GPUStack resources will change until you choose an action and confirm the plan.",
                "--output json",
            ],
        )

    def test_product_name_and_command_contract_are_consistent(self) -> None:
        self.assert_contains_all(
            read_doc("README.md"),
            [
                "GPUStack CLI",
                "does not install `gsctl`",
                "gpustackctl",
            ],
        )
        for name in (
            "README.md",
            "docs/history/dev-design.zh-CN.md",
            "docs/specs/agent-control-mvp.md",
            f"{SKILL_DIR}/SKILL.md",
        ):
            with self.subTest(name=name):
                doc = read_doc(name)
                self.assertNotIn("GSCTL", doc)
                self.assert_contains_none(doc, ["gstackctl"])

    def test_deploy_subcontract_preserves_confirmation_and_wait_rules(self) -> None:
        deploy_doc = read_doc(f"{SKILL_DIR}/references/deployment.md")
        self.assert_contains_all(
            deploy_doc,
            [
                "deploy plan",
                "deploy apply",
                "--wait",
                "plan_id",
                "plan_hash",
                "plan_version",
                "reviewed_spec",
                "evaluation.request.model_specs",
                "unsupported_plan_version",
                "status=ready",
                "wait_timeout",
                "--wait-interval",
                "must be `> 0`",
                "busy-poll",
                "model_files_downloading",
                "runner_image_pull_failed",
                "runtime_bind_address_unavailable",
                "distributed_store_unreachable",
                "runtime_label_invalid",
                "runtime_readiness_not_reported",
                "diagnostics",
                "Started model instance",
                "Runner container network namespace",
                "TCPStore / rendezvous",
                "do not mean the CLI `GPUSTACK_URL` is misconfigured",
                "never automatically retry `deploy apply`",
                "deployment_configuration_unverified",
            ],
        )
        self.assert_contains_all(
            deploy_doc,
            [
                "Unverified route lookup leaves `route_lookup_observed=false`",
                "wait_timeout",
                "route_lookup_observed",
                "never downgrade model readiness into full success",
            ],
        )
        self.assertNotIn("成功摘要", deploy_doc)

    def test_runtime_docs_require_explicit_deploy_source(self) -> None:
        self.assert_contains_all(
            read_doc(f"{SKILL_DIR}/references/deployment.md"),
            [
                "team policy",
                "source-native",
                "explicit `--source`",
                "models resolve",
                "Never guess a source or reconstruct an ID from `display_name`",
                "never an automatic fallback after Hugging Face or ModelScope failures",
            ],
        )

    def test_natural_language_boundary_keeps_llm_above_cli(self) -> None:
        self.assert_contains_all(
            read_doc("docs/specs/gpustack-cli-mvp-spec.zh-CN.md"),
            [
                "LLM Agent",
                "models resolve qwen3",
                "CLI 不理解自然语言",
                "不调用 LLM",
                "deploy --model qwen3",
                "models inspect --candidate-id ...。这一步是可选的",
                "Agent 必须使用 models resolve 返回的完整 candidate_id",
                "不能根据 display_name 自己拼接 source 或 model id",
                "调用方负责在执行 deploy apply 前完成确认",
                "CLI 负责校验 plan 的版本、hash 和有效期",
            ],
        )
        self.assert_contains_all(
            read_doc("docs/specs/gpustack-cli-mvp-spec.md"),
            [
                "LLM agent journey",
                "Script and CI journey",
                "models inspect --candidate-id ... is optional",
                "must pass the complete candidate_id returned by models resolve",
                "must not reconstruct a source or model id from display_name",
                "The caller owns the approval step",
            ],
        )
        self.assert_contains_all(
            read_doc(f"{SKILL_DIR}/SKILL.md"),
            [
                "The Agent interprets the user's goal",
                "CLI does not call an LLM",
                "deployment.md",
            ],
        )
        self.assert_contains_all(
            read_models_contract(),
            [
                "models resolve` does not call an LLM",
                "The Agent converts the user's request into a query",
            ],
        )

    def test_access_subcontract_preserves_scoped_key_safety(self) -> None:
        self.assert_contains_all(
            read_doc(f"{SKILL_DIR}/references/access.md"),
            [
                "scope",
                '["inference"]',
                "allowed_model_names",
                "dependency_error",
                "cleanup_required=true",
                "GPUSTACK_API_KEY",
                "access create",
                "access show",
                "TenantContext",
                "owner_principal_id",
                "X-Organization-Id",
                "remote_access_denied",
                "Never return `GPUSTACK_API_KEY` (the management credential) as an inference key",
                "--api-key-value-stdin",
                "--api-key-stdin",
                "shell history",
                "process arguments",
                "api-keys delete",
                "data.api_key.id",
                "never guesses locally whether an arbitrary ID is a system or user key",
            ],
        )

    def test_models_subcontract_preserves_status_logs_cleanup_contract(self) -> None:
        models_doc = read_models_contract()
        self.assert_contains_all(
            models_doc,
            [
                "models resolve",
                "recommended_candidate_id",
                "candidate_id",
                "no_candidates",
                "models status",
                "models logs",
                "models delete",
                "models list",
                "models wait",
                "lifecycle_state",
                "single_instance",
                "data.analysis",
                "runner_image_pull_failed",
                "runtime_bind_address_unavailable",
                "distributed_store_unreachable",
                "runtime_label_invalid",
                "runtime_readiness_not_reported",
                "Never replay `deploy apply` or `models restart` on timeout",
                "user_action_required",
                "instance_id",
                "validation_error` on `stopped` models",
            ],
        )
        self.assert_contains_all(
            models_doc,
            [
                "Remote fuzzy search returns candidates only",
                "exact-id probe already found a candidate for a source",
                "later keyword search failure does not block it",
                "basename-only fuzzy hits, which cap at `medium`",
                "never enter `recommended_candidate_id` automatically",
            ],
        )

    def test_runtime_evidence_docs_separate_scope_from_missing_values(self) -> None:
        for path in (
            f"{SKILL_DIR}/SKILL.md",
            f"{SKILL_DIR}/references/models-and-logs.md",
            f"{SKILL_DIR}/references/tuning.md",
        ):
            with self.subTest(path=path):
                self.assert_contains_all(
                    read_doc(path),
                    [
                        "unverified_runtime_fields",
                        "unknown_fields",
                        "status",
                        "reason",
                    ],
                )
        self.assert_contains_none(
            read_doc(f"{SKILL_DIR}/SKILL.md"),
            ["Missing activation appears in `unverified_runtime_fields`"],
        )

    def test_docs_cover_model_inspection_candidate_planning_and_launch_boundary(
        self,
    ) -> None:
        for name in (
            "docs/specs/agent-control-mvp.md",
            "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
            "docs/specs/gpustack-cli-mvp-spec.md",
            f"{SKILL_DIR}/references/deployment.md",
        ):
            with self.subTest(name=name):
                self.assert_contains_all(
                    read_doc(name),
                    [
                        "candidate_id",
                        "models inspect",
                        "plan_version",
                        "default_changes",
                        "reviewed_spec",
                        "--cluster-id",
                        "--confirm",
                        "Server",
                    ],
                )
        self.assert_contains_all(
            read_doc(f"{SKILL_DIR}/references/deployment.md"),
            [
                "non-TTY",
                "never creates API keys",
                "evaluation_only_placement",
                "blockers",
            ],
        )
        self.assert_contains_none(
            read_doc(f"{SKILL_DIR}/references/deployment.md"),
            [
                "Choose deployment preference",
                "Apply fallback and wait",
                "只精确 hydrate 该 spec",
            ],
        )

    def test_docs_separate_mvp_path_from_operational_extensions(self) -> None:
        self.assert_contains_all(
            read_doc("README.md"),
            [
                "deploy plan",
                "deploy apply",
                "--confirm --wait",
                "models smoke",
            ],
        )
        for name in (
            f"{SKILL_DIR}/SKILL.md",
            "docs/guides/model-ops-guide.md",
            f"{SKILL_DIR}/references/models-and-logs.md",
        ):
            with self.subTest(name=name):
                self.assert_contains_all(
                    read_doc(name),
                    [
                        "deploy plan -> deploy apply --confirm --wait -> access create/show",
                        "operational extensions",
                        "models smoke",
                    ],
                )

        self.assertIn(
            "deployment-acceptance-and-recovery-design",
            read_doc("docs/guides/model-ops-guide.md"),
        )

    def test_docs_report_current_live_acceptance_boundary(self) -> None:
        self.assert_contains_all(
            read_doc("docs/release/validation.md"),
            [
                "historical evidence, not a pass for the current build",
                "9d8e9d9",
                "local_path",
            ],
        )
        self.assert_contains_none(
            read_doc("README.md"),
            [
                "Current stage: ModelScope-first live acceptance and hardening",
            ],
        )
        self.assert_contains_all(
            read_doc("docs/specs/agent-control-mvp.md"),
            [
                "P0/P1 使用显式 ready route",
                "历史 ModelScope / Hugging Face 写入与清理通过",
                "Hugging Face 就绪验收作为补充项",
                "`local_path` 就绪验收作为环境补充项",
                "2026-10-07 最终修复核验",
                "未重跑 vLLM/SGLang 生成",
                "57 通过、2 失败、3 本地拒绝、1 部分验证",
            ],
        )
        self.assert_contains_all(
            read_doc("docs/specs/agent-control-mvp.md"),
            [
                "docs/upstreamization-prep.md",
                "docs/upstream-review-handoff.md",
                "generated clients",
                "compatibility test harness",
                "runtime rules docs",
                "上游化准备",
                "历史 Phase 8 上游化准备",
                "该阶段曾记录本地产物完成",
                "真实 upstream PR/review/merge 是外部边界",
                "Catalog、Hugging Face、ModelScope 和显式 `local_path` 之外的模型来源尚未支持",
                "CLI 不增加自动参数搜索或采用策略",
                "历史交接不授权上游实现",
                "也不替代新构建验收",
            ],
        )
        self.assert_contains_none(
            read_doc("docs/specs/agent-control-mvp.md"),
            [
                "评估迁移或贡献到 GPUStack 官方仓库",
                "按 generated clients、contract harness 和 runtime contract docs 三条 lane 推进本地 upstream commits",
                "当前 MVP 串行估算约 18-30 个工作日",
            ],
        )
        self.assert_contains_all(
            read_doc(f"{SKILL_DIR}/references/live-validation.md"),
            [
                "corresponding source runtime is under test",
                "--hf-apply",
                "Hugging Face",
                "supplemental gates",
                "local_path",
            ],
        )
        self.assert_contains_all(
            read_doc("docs/guides/model-ops-guide.md"),
            [
                "validation.md",
                "mvp-release-checklist.md",
                "upstream-support-matrix.md",
            ],
        )
        self.assert_contains_none(
            read_doc("docs/guides/model-ops-guide.md"),
            [
                "The project is in ModelScope-first live acceptance and hardening",
            ],
        )

    def test_selected_designs_keep_requirements_separate_from_implementation(
        self,
    ) -> None:
        for name in (
            "docs/specs/deployment-acceptance-and-recovery-design.md",
            "docs/specs/deployment-acceptance-and-recovery-design.zh-CN.md",
        ):
            with self.subTest(name=name):
                self.assert_contains_all(
                    read_doc(name),
                    [
                        "models smoke",
                        "active_apply",
                        "Recovery obligation",
                        "120",
                        "v1/v2",
                        "ADR-0011",
                        "ADR-0012",
                        "module",
                        "interface",
                    ],
                )
        self.assert_contains_all(
            read_doc("docs/adr/0011-same-deployment-acceptance.md"),
            [
                "Task 18 implementation",
                "Live acceptance is recorded per tested build",
                "newly created target",
                "cleanup",
            ],
        )
        self.assert_contains_all(
            read_doc("docs/adr/0012-recovery-obligations-survive-replanning.md"),
            [
                "Task 19 is cancelled",
                "Superseded",
                "Unknown remote consumption",
            ],
        )

    def test_agent_tuning_boundary_preserves_deterministic_operations(self) -> None:
        skill = read_doc(f"{SKILL_DIR}/SKILL.md")
        self.assert_contains_all(
            skill,
            [
                "tuning.md",
                "Agent owns goals",
                "Per-call limits are not a cumulative hard budget",
                "deterministic standalone operations",
            ],
        )
        self.assert_contains_none(
            skill, ["Use `models experiment` for admitted, budget-bound operations"]
        )
        guide = read_doc(f"{SKILL_DIR}/references/tuning.md")
        self.assert_contains_all(
            guide,
            [
                "deploy plan",
                "models smoke",
                "models benchmark",
                "models restore-verify",
                "SGLang runtime verification is not implemented",
                "Historical work records do not grant new execution authority",
                "no_changes",
                "does not select SGLang",
            ],
        )
        self.assert_contains_all(
            read_doc("docs/adr/0013-agent-led-tuning-and-cli-primitives.md"),
            [
                "Remove the unshipped experiment command",
                "no compatibility layer",
                "Task 19",
                "cancelled",
            ],
        )
        for name in (
            f"{SKILL_DIR}/SKILL.md",
            "docs/guides/model-ops-guide.md",
            "skills/gpustack-model-ops/references/cli-commands.md",
        ):
            self.assert_contains_none(
                read_doc(name),
                [
                    "models experiment",
                    "models tuning-session",
                    "experiment_legacy_workflow",
                ],
            )
        self.assert_contains_none(
            read_models_contract(),
            [
                "models experiment",
                "models tuning-session",
                "experiment_legacy_workflow",
            ],
        )
        self.assertFalse((ROOT / "docs/experiment-workflow.md").exists())
        self.assertFalse((ROOT / "docs/experiment-workflow.zh-CN.md").exists())
        self.assertFalse((ROOT / "docs/specs/experiment-workflow.md").exists())
        self.assertFalse((ROOT / "docs/specs/experiment-workflow.zh-CN.md").exists())

    def test_skills_index_is_not_the_runtime_contract(self) -> None:
        self.assert_contains_all(
            read_doc("docs/guides/model-ops-guide.md"),
            [
                "human-readable index",
                "not the runtime contract",
                "SKILL.md",
            ],
        )

    def test_navigation_docs_keep_design_and_history_boundaries(self) -> None:
        docs_readme = read_doc("docs/README.md")
        self.assert_contains_all(
            docs_readme,
            [
                "首次使用",
                "quickstart.zh-CN.md",
                "cli-command-contract.zh-CN.md",
                "model-ops-guide.md",
                "upstream-support-matrix.zh-CN.md",
                "validation.md",
                "history.md",
                "adr/",
            ],
        )
        self.assert_contains_all(
            read_doc("docs/history/history.md"),
            [
                "未进入公开 Git 历史",
                ".scratch/docs-archive/2026-10-31/",
                "manifest.json",
                "Git 历史",
            ],
        )
        self.assert_contains_all(
            read_doc("docs/release/validation.md"),
            [
                "4907 unit tests",
                "9d8e9d9",
                "RTX PRO 6000 Blackwell",
                "gpustack==2.3.1",
                "44884758597",
                "170 CLI calls",
                "58 passed",
                "41032241091",
                "Independent operator",
            ],
        )

    def test_historical_records_are_not_part_of_the_current_docs_tree(self) -> None:
        for path in (
            "docs/reviews",
            "docs/evidence",
            "docs/upstreamization-prep.md",
            "docs/upstream-review-handoff.md",
            "docs/agent-control-mvp-rfc.md",
            "docs/deployment-acceptance-2026-09-20.md",
            "SKILL.md",
            "skills.md",
            "dev.md",
            "workflows",
        ):
            with self.subTest(path=path):
                self.assertFalse((ROOT / path).exists())

    def test_cli_mvp_bilingual_docs_share_structure_and_contracts(self) -> None:
        paths = (
            "docs/specs/gpustack-cli-mvp-brief.md",
            "docs/specs/gpustack-cli-mvp-brief.zh-CN.md",
            "docs/specs/gpustack-cli-mvp-spec.md",
            "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
        )
        docs = {path: read_doc(path) for path in paths}

        brief_core_anchors = (
            "brief-purpose",
            "brief-workflows",
            "brief-scope",
            "brief-safety",
        )
        spec_core_anchors = (
            "spec-scope",
            "spec-journeys",
            "spec-cross-cutting",
            "spec-setup",
            "spec-discover",
            "spec-deploy",
            "spec-observe",
            "spec-operate",
            "spec-access",
            "spec-architecture",
            "spec-glossary",
            "spec-appendix",
        )
        for path in paths[:2]:
            with self.subTest(path=path, contract="brief core structure"):
                self.assertEqual(
                    anchor_ids(docs[path])[: len(brief_core_anchors)],
                    brief_core_anchors,
                )
        for path in paths[2:]:
            with self.subTest(path=path, contract="spec core structure"):
                actual = anchor_ids(docs[path])
                self.assertTrue(
                    all(anchor in actual for anchor in spec_core_anchors),
                    actual,
                )

        for path in paths[2:]:
            with self.subTest(path=path, contract="catalog model-create fields"):
                self.assert_contains_all(
                    docs[path],
                    [
                        "backend_parameters",
                        "backend_version",
                        "env",
                        "speculative_config",
                        "raw spec",
                    ],
                )

        for path, doc in docs.items():
            with self.subTest(path=path):
                self.assert_contains_all(
                    doc,
                    ["gpustackctl", "plan", "apply", "wait_timeout"],
                )

        commands_and_codes = [
            "gpustackctl configure",
            "config get",
            "config list",
            "config delete",
            "models resolve",
            "models inspect",
            "models list",
            "models wait",
            "models status",
            "models logs",
            "models scale",
            "models update",
            "models stop",
            "models delete",
            "deploy plan",
            "deploy",
            "deploy apply",
            "access create",
            "access show",
            "api-keys delete",
            "--api-key-value-stdin",
            "--plan-file -",
            "argument_error",
            "validation_error",
            "user_action_required",
            "wait_timeout",
            "plan_invalid",
            "plan_expired",
        ]
        for path in paths[2:]:
            with self.subTest(path=path):
                self.assert_contains_all(docs[path], commands_and_codes)
                self.assert_contains_none(
                    docs[path],
                    [
                        "deploy guided",
                        "launch creates an API key",
                    ],
                )

        self.assert_contains_all(
            docs[paths[0]],
            [
                "performs no write before confirmation",
                "does not silently replan",
                "runtime contract",
                "This brief is for review, not execution",
            ],
        )
        self.assert_contains_all(
            docs[paths[1]],
            [
                "只在确认后写入资源",
                "不会静默重新规划",
                "结构化结果",
            ],
        )
        self.assert_contains_all(
            docs[paths[2]],
            [
                "technical product specification, not a runtime Skill",
                "does not silently replan",
                "performs no write",
            ],
        )
        self.assert_contains_all(
            docs[paths[3]],
            [
                "不会静默 replan",
                "不写入",
                "默认输出 JSON",
            ],
        )

    def test_chinese_mvp_docs_keep_user_facing_content_only(self) -> None:
        for name in (
            "docs/specs/gpustack-cli-mvp-brief.zh-CN.md",
            "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
        ):
            with self.subTest(name=name):
                doc = read_doc(name)
                self.assert_contains_none(
                    doc,
                    [
                        "| 项目 | 内容 |",
                        "读者",
                        "文档分工如下",
                        "当前状态",
                        "Implemented",
                        "Locally verified",
                        "Live verified",
                        "Release blocker",
                        "剩余工期",
                        "后续阅读",
                    ],
                )

    def test_docs_pin_upstream_baseline_without_claiming_full_api_parity(self) -> None:
        design_doc = read_doc("docs/specs/agent-control-mvp.md")
        self.assert_contains_all(
            design_doc,
            [
                "上游兼容基线",
                "05e5d6886fa467c7ec8e00549e45307b585be87a",
                "v2.2.3",
                "gpustack==2.3.0",
                "jsonschema>=4.23,<5",
                "MVP capability matrix",
                "Capability | Upstream baseline | Local command | Safety fallback | Test evidence | Live evidence | MVP status",
                "full GPUStack API parity",
                "benchmark、model provider/evaluation、worker/cluster、GPU instance",
                "Out of scope",
                "2026-08-17 已验证 Hugging Face、ModelScope、Catalog 和 `local_path`",
                "ModelScope candidate 已进入真实 plan/apply",
                "vLLM instance 保持 `starting`",
                "600 秒后返回 `wait_timeout`",
                "show/create/stdin show/revoke",
                "list/wait/status/logs/scale/stop/delete",
                "--catalog-capability",
                "没有记录该服务的 build",
                "不能据此宣称 `main@05e5d688` 或 `v2.2.3` 已完成 live acceptance",
            ],
        )
        self.assertIn(
            "docs/contracts/upstream-support-matrix.md", read_doc("README.md")
        )
        self.assert_contains_all(
            read_doc("docs/contracts/upstream-support-matrix.md"),
            [
                "full GPUStack feature parity",
                "benchmarks",
            ],
        )

    def test_docs_define_additional_source_expansion_explicitly(self) -> None:
        self.assert_contains_all(
            read_doc("docs/specs/agent-control-mvp.md"),
            [
                "Catalog、Hugging Face、ModelScope 和显式 `local_path` 之外的模型来源尚未支持",
            ],
        )
        self.assert_contains_all(
            read_doc("docs/guides/model-ops-guide.md"),
            [
                "source support beyond GPUStack Catalog, Hugging Face, ModelScope, and local_path",
            ],
        )
        for name in (
            "README.md",
            "README.zh-CN.md",
            "docs/specs/agent-control-mvp.md",
            "docs/guides/model-ops-guide.md",
        ):
            with self.subTest(name=name):
                self.assert_contains_none(
                    read_doc(name),
                    ["broader source expansion", "更广 source expansion"],
                )

    def test_dev_md_scopes_markdown_contract_tests_to_docs(self) -> None:
        self.assert_contains_all(
            read_doc("docs/history/dev-design.zh-CN.md"),
            [
                "Markdown",
                "LLM",
                "agent",
                "skills/gpustack-model-ops/SKILL.md 是 agent runtime contract",
                "command-specific runtime subcontracts",
                "docs/guides/model-ops-guide.md 是 human-readable index",
                "内部实现历史、取舍和已知限制记录",
            ],
        )

    def test_plugin_manifest_points_to_canonical_skill_without_root_shims(
        self,
    ) -> None:
        import json

        self.assertFalse((ROOT / "SKILL.md").exists())
        self.assertFalse((ROOT / "skills.md").exists())
        manifest = json.loads(read_doc(".claude-plugin/plugin.json"))
        self.assertEqual(manifest["name"], "gpustack-model-ops")
        self.assertEqual(manifest["skills"], "./skills/")
        self.assertTrue(
            read_doc("skills/gpustack-model-ops/SKILL.md").startswith(
                "---\nname: gpustack-model-ops\n"
            )
        )
        self.assert_contains_all(
            read_doc("docs/guides/model-ops-guide.md"),
            [
                "human-readable index",
                "skills/gpustack-model-ops/SKILL.md",
            ],
        )

    def test_synced_docs_do_not_restore_retired_sdk_and_allowlist_claims(self) -> None:
        for path in (
            "README.md",
            "docs/contracts/server-integration-contract.md",
            "docs/contracts/server-integration-contract.zh-CN.md",
            "docs/specs/gpustack-cli-mvp-spec.md",
            "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
            "docs/contracts/upstream-support-matrix.md",
            "docs/contracts/upstream-support-matrix.zh-CN.md",
        ):
            with self.subTest(path=path):
                self.assertNotIn("sdk_tls_configuration_unsupported", read_doc(path))
        for path in (
            "README.md",
            "docs/specs/agent-control-mvp.md",
            "docs/specs/gpustack-cli-mvp-spec.md",
            "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
        ):
            with self.subTest(path=path):
                self.assertNotIn("username/route", read_doc(path))
        for path in (
            "docs/specs/model-evaluation.md",
            "docs/specs/model-evaluation.zh-CN.md",
        ):
            with self.subTest(path=path):
                self.assert_contains_none(
                    read_doc(path),
                    [
                        "CLI input subset",
                        "当前 CLI 接受的值",
                        "PYTORCH_NPU_ALLOC_CONF",
                    ],
                )
        self.assertTrue(
            (ROOT / "docs/adr/0027-native-httpx-runtime-without-sdk.md").is_file()
        )
        for path in (
            "docs/contracts/server-integration-contract.md",
            "docs/contracts/server-integration-contract.zh-CN.md",
            "docs/contracts/upstream-support-matrix.md",
            "docs/contracts/upstream-support-matrix.zh-CN.md",
            "docs/specs/agent-control-mvp.md",
        ):
            with self.subTest(path=path):
                self.assertIn("0027", read_doc(path))

    def test_m5_v231_and_usability_doc_alignment(self) -> None:
        cli_help_text = read_doc("src/gpustack_ctl/cli_help.py")
        self.assert_contains_none(
            cli_help_text,
            [
                "diagnostic reads only",
                "permits diagnostic reads only",
                "Confirm diagnostic checks only",
            ],
        )

        for path in (
            f"{SKILL_DIR}/references/cli-commands.md",
            f"{SKILL_DIR}/references/maintenance.md",
            "docs/contracts/upstream-support-matrix.md",
            "docs/contracts/cli-command-contract.md",
        ):
            with self.subTest(path=path):
                text = read_doc(path)
                self.assert_contains_none(
                    text,
                    [
                        "Diagnostic reads only; sends no DELETE",
                        "runs diagnostic dependency reads only",
                        "blocked locally after diagnostic reads",
                        "retains model-dependency diagnostics",
                        "retains dependency diagnostics",
                        "perform diagnostic reads only",
                    ],
                )
                required_tokens = ["backends catalog"]
                if path != f"{SKILL_DIR}/references/maintenance.md":
                    required_tokens.append("file-reset")
                self.assert_contains_all(text, required_tokens)
        self.assertIn(
            "file-reset",
            read_doc(f"{SKILL_DIR}/references/models-and-logs.md"),
        )

        self.assertNotIn(
            "Planning admits only `native_anthropic_api: false`",
            read_doc("docs/contracts/server-integration-contract.md"),
        )
        self.assertNotIn(
            "仅按[字段策略](reviewed-default-field-compatibility.md)接纳\n`native_anthropic_api: false`",
            read_doc("docs/contracts/server-integration-contract.zh-CN.md"),
        )
        self.assertIn(
            "true` or `false",
            read_doc("docs/contracts/reviewed-default-field-compatibility.md"),
        )


if __name__ == "__main__":
    unittest.main()
