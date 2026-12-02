from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tests.live import test_cli_live_smoke as live_smoke


class LiveSmokeHelperTests(unittest.TestCase):
    def test_active_assessment_and_mutations_are_never_retried(self) -> None:
        case = live_smoke.LiveCLISmokeTests(methodName="runTest")
        case.cli_command = ["gpustackctl"]
        failed = Mock(returncode=4, stdout="{}", stderr="")
        payload = {"ok": False, "errors": [{"code": "remote_unavailable"}]}
        for arguments in (
            ("deploy", "plan"),
            ("deploy", "apply"),
            ("deploy", "evaluate"),
            ("models", "delete"),
        ):
            with (
                self.subTest(arguments=arguments),
                patch.object(
                    live_smoke,
                    "_skip_or_fail",
                    side_effect=AssertionError("active request was retried"),
                ),
                patch.object(
                    case,
                    "_invoke_cli",
                    return_value=(["gpustackctl", *arguments], failed, payload),
                ) as invoke,
            ):
                observed = case._invoke_cli_with_retries(*arguments, retries=2)
                self.assertIs(observed[2], payload)
                self.assertEqual(invoke.call_count, 1)

    def test_skip_or_fail_skips_in_default_live_mode(self) -> None:
        with patch.dict(os.environ, {"GPUSTACK_LIVE_STRICT": "0"}, clear=False):
            with self.assertRaises(unittest.SkipTest):
                live_smoke._skip_or_fail("service unavailable")

    def test_skip_or_fail_fails_in_strict_live_mode(self) -> None:
        with patch.dict(os.environ, {"GPUSTACK_LIVE_STRICT": "1"}, clear=False):
            with self.assertRaises(AssertionError):
                live_smoke._skip_or_fail("service unavailable")

    def test_skip_or_fail_preserves_cause_in_strict_live_mode(self) -> None:
        cause = RuntimeError("connection refused")
        with patch.dict(os.environ, {"GPUSTACK_LIVE_STRICT": "1"}, clear=False):
            with self.assertRaises(AssertionError) as raised:
                live_smoke._skip_or_fail("service unavailable", cause=cause)
        self.assertIs(raised.exception.__cause__, cause)

    def test_retryable_failure_accepts_remote_unavailable(self) -> None:
        self.assertTrue(
            live_smoke._is_retryable_failure(
                {
                    "errors": [
                        {
                            "code": "remote_unavailable",
                            "details": {"reason": "connection reset by peer"},
                        }
                    ]
                }
            )
        )

    def test_catalog_specs_prove_cluster_filtering_when_filtered_spec_disappears(
        self,
    ) -> None:
        filtered_spec = {
            "source": "huggingface",
            "huggingface_repo_id": "Qwen/Qwen3-8B-FP8",
            "mode": "throughput",
            "backend": "vLLM",
            "gpu_filters": {"compute_capability": ">=8.9"},
        }

        self.assertTrue(
            live_smoke._catalog_specs_prove_cluster_filtering(
                [filtered_spec],
                [],
            )
        )

    def test_catalog_specs_do_not_prove_filtering_without_active_filters(
        self,
    ) -> None:
        unfiltered_spec = {
            "source": "huggingface",
            "huggingface_repo_id": "Qwen/Qwen3-8B",
            "mode": "standard",
            "backend": "vLLM",
            "gpu_filters": {"vendor": [], "compute_capability": None},
        }

        self.assertFalse(
            live_smoke._catalog_specs_prove_cluster_filtering(
                [unfiltered_spec],
                [],
            )
        )

    def test_catalog_specs_do_not_prove_filtering_when_server_ignores_cluster(
        self,
    ) -> None:
        filtered_spec = {
            "source": "model_scope",
            "model_scope_model_id": "Qwen/Qwen3-8B-FP8",
            "mode": "throughput",
            "backend": "SGLang",
            "gpu_filters": {"vendor": ["nvidia"]},
        }

        self.assertFalse(
            live_smoke._catalog_specs_prove_cluster_filtering(
                [filtered_spec],
                [filtered_spec],
            )
        )

    def test_catalog_capability_accepts_unfiltered_planner_recommendation(
        self,
    ) -> None:
        case = live_smoke.LiveCLISmokeTests(
            methodName="test_catalog_cluster_scoped_specs_capability"
        )
        case.cluster_selector = "1"
        payload = {
            "data": {
                "requested": {"source": "catalog", "model_set_id": 23},
                "evaluation": {
                    "request": {
                        "model_specs": [
                            {
                                "source": "huggingface",
                                "huggingface_repo_id": "zai-org/GLM-5.2-FP8",
                                "gpu_filters": {
                                    "vendor": [],
                                    "compute_capability": None,
                                },
                            }
                        ]
                    }
                },
            }
        }

        with patch.object(
            case,
            "_discover_catalog_filter_capability_model_set",
            return_value=23,
        ):
            with patch.object(case, "_run_cli_json", return_value=payload):
                case.test_catalog_cluster_scoped_specs_capability()

    def test_set_up_class_allows_route_less_plan_smoke(self) -> None:
        class RouteLessLiveSuite(live_smoke.LiveCLISmokeTests):
            pass

        env = {
            "RUN_GPUSTACK_LIVE": "1",
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "secret",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch.object(RouteLessLiveSuite, "_assert_python_ready"):
                with patch.object(
                    RouteLessLiveSuite,
                    "_resolve_cli_command",
                    return_value=["python", "-m", "gpustack_ctl"],
                ):
                    with patch.object(RouteLessLiveSuite, "_assert_service_reachable"):
                        with patch.object(
                            RouteLessLiveSuite,
                            "_discover_live_route",
                            return_value=None,
                        ):
                            RouteLessLiveSuite.setUpClass()

        self.assertIsNone(RouteLessLiveSuite.route_name)
        self.assertEqual(
            RouteLessLiveSuite.cli_command, ["python", "-m", "gpustack_ctl"]
        )

    def test_set_up_class_defers_local_path_auto_discovery(self) -> None:
        class LazyLocalPathLiveSuite(live_smoke.LiveCLISmokeTests):
            pass

        env = {
            "RUN_GPUSTACK_LIVE": "1",
            "GPUSTACK_URL": "https://gpustack.example.com",
            "GPUSTACK_API_KEY": "secret",
            "GPUSTACK_LIVE_LOCAL_PATH_MODEL": "auto",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch.object(LazyLocalPathLiveSuite, "_assert_python_ready"):
                with patch.object(
                    LazyLocalPathLiveSuite,
                    "_resolve_cli_command",
                    return_value=["python", "-m", "gpustack_ctl"],
                ):
                    with patch.object(
                        LazyLocalPathLiveSuite, "_assert_service_reachable"
                    ):
                        with patch.object(
                            LazyLocalPathLiveSuite,
                            "_discover_live_route",
                            return_value=None,
                        ):
                            with patch.object(
                                LazyLocalPathLiveSuite,
                                "_discover_live_local_path_model",
                                return_value="/models/ready-model",
                            ) as discover:
                                LazyLocalPathLiveSuite.setUpClass()

        discover.assert_not_called()
        self.assertEqual(LazyLocalPathLiveSuite.local_path_model, "auto")

    def test_local_path_plan_discovers_auto_value_lazily(self) -> None:
        case = live_smoke.LiveCLISmokeTests(methodName="test_deploy_plan_local_path")
        case.local_path_model = "auto"
        case.default_backend = None
        case.hf_backend = None
        case.modelscope_backend = None
        case.local_path_backend = None
        case.cluster_selector = "1"
        payload = {
            "meta": {"command": "gpustackctl deploy plan"},
            "data": {
                "requested": {
                    "source": "local_path",
                    "model": "/models/ready-model",
                },
                "reviewed_spec": {"backend": "vLLM"},
            },
        }

        with patch.object(
            case,
            "_discover_live_local_path_model",
            return_value="/models/ready-model",
        ) as discover:
            with patch.object(case, "_run_cli_json", return_value=payload) as run:
                case.test_deploy_plan_local_path()

        discover.assert_called_once_with()
        self.assertEqual(
            run.call_args.args,
            (
                "deploy",
                "plan",
                "--source",
                "local_path",
                "--model",
                "/models/ready-model",
                "--cluster-id",
                "1",
            ),
        )

    def test_live_remote_apply_uses_candidate_returned_by_resolve(self) -> None:
        case = live_smoke.LiveCLISmokeTests(methodName="runTest")
        resolution = {
            "data": {
                "candidates": [
                    {
                        "candidate_id": ("modelscope:Qwen/Qwen2.5-0.5B-Instruct"),
                        "source": "modelscope",
                        "model": "Qwen/Qwen2.5-0.5B-Instruct",
                    }
                ]
            }
        }

        with patch.object(case, "_run_cli_json", return_value=resolution) as run:
            candidate_id = case._resolve_live_candidate(
                source="modelscope",
                model="Qwen/Qwen2.5-0.5B-Instruct",
            )

        self.assertEqual(
            candidate_id,
            "modelscope:Qwen/Qwen2.5-0.5B-Instruct",
        )
        self.assertEqual(
            run.call_args.args,
            (
                "models",
                "resolve",
                "Qwen/Qwen2.5-0.5B-Instruct",
                "--sources",
                "modelscope",
            ),
        )

        case.default_backend = None
        case.hf_backend = None
        case.modelscope_backend = None
        case.local_path_backend = None
        case.cluster_selector = "1"
        self.assertEqual(
            case._build_deploy_plan_args(
                source="modelscope",
                model="Qwen/Qwen2.5-0.5B-Instruct",
                candidate_id=candidate_id,
            ),
            ["deploy", "plan", "--candidate-id", candidate_id, "--cluster-id", "1"],
        )

    def test_server_recheck_apply_transports_original_plan_over_stdin(self) -> None:
        case = live_smoke.LiveCLISmokeTests(methodName="runTest")
        case.modelscope_model = "Qwen/Qwen2.5-0.5B-Instruct"
        plan = {
            "plan_kind": "deployment",
            "plan_version": 1,
            "plan_id": "plan-original",
            "plan_hash": "original",
            "reviewed_spec": {"name": "ready-route"},
        }
        completed = Mock(returncode=0, stdout="{}", stderr="")

        def invoke_apply(
            *args: str, stdin_text: str | None = None
        ) -> tuple[list[str], Mock, dict[str, object]]:
            assert stdin_text is not None
            transported_plan = json.loads(stdin_text)
            payload = {
                "ok": True,
                "meta": {"command": "gpustackctl deploy apply"},
                "data": {
                    "wait": {"requested": False},
                    "resource_validation": {"validation_mode": "server_assessment"},
                    "plan_hash": transported_plan["plan_hash"],
                    "evaluation_requests": 1,
                    "verification": {"configuration": "matched"},
                },
            }
            return ["gpustackctl", *args], completed, payload

        with patch.object(
            case,
            "_build_deploy_plan_args",
            return_value=["deploy", "plan"],
        ):
            with patch.object(case, "_run_cli_json", return_value={"data": plan}):
                with patch.object(
                    case, "_invoke_cli", side_effect=invoke_apply
                ) as invoke:
                    with patch.object(
                        case, "_delete_model_if_present", return_value=None
                    ):
                        case._exercise_server_recheck_apply()

        apply_call = invoke.call_args
        self.assertIn("--plan-file", apply_call.args)
        plan_file_index = apply_call.args.index("--plan-file")
        self.assertEqual(apply_call.args[plan_file_index + 1], "-")
        transported_plan = json.loads(apply_call.kwargs["stdin_text"])
        self.assertEqual(transported_plan, plan)
        self.assertNotIn("--selection", apply_call.args)

    def test_missing_model_delete_detection_uses_validation_details(self) -> None:
        self.assertTrue(
            live_smoke._is_missing_model_delete(
                {
                    "errors": [
                        {
                            "code": "validation_error",
                            "details": {
                                "name": "qwen-qwen2-5-0-5b-instruct-deployment"
                            },
                        }
                    ]
                },
                model_name="qwen-qwen2-5-0-5b-instruct-deployment",
                model_id=None,
            )
        )

    def test_missing_model_delete_detection_accepts_remote_not_found_for_id_cleanup(
        self,
    ) -> None:
        self.assertTrue(
            live_smoke._is_missing_model_delete(
                {
                    "errors": [
                        {
                            "code": "remote_not_found",
                            "details": {"path": "/v2/models/16", "status_code": 404},
                        }
                    ]
                },
                model_name="qwen-qwen2-5-0-5b-instruct-deployment",
                model_id=16,
            )
        )

    def test_extract_cleanup_model_identity_uses_success_payload(self) -> None:
        self.assertEqual(
            live_smoke._extract_cleanup_model_identity(
                {
                    "ok": True,
                    "data": {
                        "model": {
                            "id": 16,
                            "name": "qwen-qwen2-5-0-5b-instruct-deployment",
                        }
                    },
                }
            ),
            (16, "qwen-qwen2-5-0-5b-instruct-deployment"),
        )

    def test_extract_cleanup_model_identity_uses_wait_timeout_details(self) -> None:
        self.assertEqual(
            live_smoke._extract_cleanup_model_identity(
                {
                    "ok": False,
                    "errors": [
                        {
                            "code": "wait_timeout",
                            "details": {
                                "model": {
                                    "id": 16,
                                    "name": "qwen-qwen2-5-0-5b-instruct-deployment",
                                }
                            },
                        }
                    ],
                }
            ),
            (16, "qwen-qwen2-5-0-5b-instruct-deployment"),
        )

    def test_extract_cleanup_model_identity_uses_post_create_error_identity(
        self,
    ) -> None:
        self.assertEqual(
            live_smoke._extract_cleanup_model_identity(
                {
                    "ok": False,
                    "errors": [
                        {
                            "code": "api_error",
                            "details": {
                                "model_id": 16,
                                "model_name": "qwen-qwen2-5-0-5b-instruct-deployment",
                            },
                        }
                    ],
                }
            ),
            (16, "qwen-qwen2-5-0-5b-instruct-deployment"),
        )

    def test_extract_cleanup_model_identity_ignores_pre_create_name_collision(
        self,
    ) -> None:
        self.assertEqual(
            live_smoke._extract_cleanup_model_identity(
                {
                    "ok": False,
                    "errors": [
                        {
                            "code": "validation_error",
                            "details": {
                                "model_name": "qwen-qwen2-5-0-5b-instruct-deployment"
                            },
                        }
                    ],
                }
            ),
            (None, None),
        )

    def test_wait_timeout_detection_uses_first_error_code(self) -> None:
        self.assertTrue(
            live_smoke._is_wait_timeout(
                {
                    "errors": [
                        {
                            "code": "wait_timeout",
                            "details": {},
                        }
                    ]
                }
            )
        )

    def test_scoped_key_scope_gap_detection_requires_allowed_names_and_cleanup(
        self,
    ) -> None:
        payload = {
            "errors": [
                {
                    "code": "dependency_error",
                    "details": {
                        "actual_scope": [],
                        "actual_allowed_model_names": ["qwen"],
                        "expected_allowed_model_names": ["qwen"],
                        "api_key_id": 41,
                        "cleanup": {"attempted": True, "succeeded": True},
                    },
                }
            ]
        }

        self.assertTrue(live_smoke._is_scoped_key_scope_unsupported(payload))
        self.assertIn(
            "api_key_id=41", live_smoke._scoped_key_scope_unsupported_message(payload)
        )

    def test_scoped_key_scope_gap_detection_rejects_cleanup_failure(self) -> None:
        payload = {
            "errors": [
                {
                    "code": "dependency_error",
                    "details": {
                        "actual_scope": [],
                        "actual_allowed_model_names": ["qwen"],
                        "expected_allowed_model_names": ["qwen"],
                        "cleanup": {"attempted": True, "succeeded": False},
                    },
                }
            ]
        }

        self.assertFalse(live_smoke._is_scoped_key_scope_unsupported(payload))

    def test_discovery_ignores_ready_provider_routes(self) -> None:
        routes = {
            "items": [
                {"id": 1, "name": "provider", "ready_targets": 1, "targets": 1},
                {"id": 2, "name": "local", "ready_targets": 0, "targets": 1},
            ]
        }
        targets = {
            "items": [
                {"route_id": 1, "provider_id": 7},
                {"route_id": 2, "model_id": 30},
            ]
        }
        with patch.object(
            live_smoke.LiveCLISmokeTests, "_read_cli", side_effect=[routes, targets]
        ) as read:
            self.assertEqual(
                live_smoke.LiveCLISmokeTests._discover_live_route(), "local"
            )
        self.assertEqual(read.call_args_list[1].args, ("route-targets", "list"))
        with patch.object(
            live_smoke.LiveCLISmokeTests,
            "_read_cli",
            side_effect=[routes, {"items": targets["items"][:1]}],
        ):
            self.assertIsNone(live_smoke.LiveCLISmokeTests._discover_live_route())

    def test_select_route_name_prefers_ready_route(self) -> None:
        self.assertEqual(
            live_smoke._select_route_name(
                [
                    {"name": "idle-route", "targets": 1, "ready_targets": 0},
                    {"name": "ready-route", "targets": 1, "ready_targets": 1},
                ]
            ),
            "ready-route",
        )

    def test_select_route_name_falls_back_to_idle_route_with_targets(self) -> None:
        self.assertEqual(
            live_smoke._select_route_name(
                [
                    {"name": "idle-route", "targets": 1, "ready_targets": 0},
                    {"name": "empty-route", "targets": 0, "ready_targets": 0},
                ]
            ),
            "idle-route",
        )

    def test_route_payload_has_ready_target_requires_ready_target_count(self) -> None:
        self.assertTrue(
            live_smoke._route_payload_has_ready_target(
                {"name": "ready-route", "targets": 1, "ready_targets": 1}
            )
        )
        self.assertFalse(
            live_smoke._route_payload_has_ready_target(
                {"name": "starting-route", "targets": 1, "ready_targets": 0}
            )
        )

    def test_route_payload_has_targets_allows_status_diagnostics(self) -> None:
        self.assertTrue(
            live_smoke._route_payload_has_targets(
                {"name": "starting-route", "targets": 1, "ready_targets": 0}
            )
        )
        self.assertFalse(
            live_smoke._route_payload_has_targets(
                {"name": "empty-route", "targets": 0, "ready_targets": 0}
            )
        )

    def test_model_status_payload_is_ready_requires_model_and_route_readiness(
        self,
    ) -> None:
        self.assertTrue(
            live_smoke._model_status_payload_is_ready(
                {
                    "lifecycle_state": "ready",
                    "model": {"name": "qwen", "replicas": 1, "ready_replicas": 1},
                    "routes": [
                        {
                            "active_target_count": 1,
                            "targets": [{"state": "active"}],
                        }
                    ],
                }
            )
        )

    def test_model_status_payload_is_ready_rejects_unavailable_route_target(
        self,
    ) -> None:
        self.assertFalse(
            live_smoke._model_status_payload_is_ready(
                {
                    "lifecycle_state": "ready",
                    "model": {"name": "qwen", "replicas": 1, "ready_replicas": 1},
                    "routes": [
                        {
                            "active_target_count": 0,
                            "targets": [{"state": "unavailable"}],
                        }
                    ],
                }
            )
        )

    def test_model_status_payload_is_ready_rejects_unready_replicas(self) -> None:
        self.assertFalse(
            live_smoke._model_status_payload_is_ready(
                {
                    "lifecycle_state": "not_ready",
                    "model": {"name": "qwen", "replicas": 1, "ready_replicas": 0},
                    "routes": [
                        {
                            "active_target_count": 1,
                            "targets": [{"state": "active"}],
                        }
                    ],
                }
            )
        )

    def test_readiness_status_gap_message_reports_observed_states(self) -> None:
        message = live_smoke._readiness_status_gap_message(
            {"name": "qwen-route", "targets": 1, "ready_targets": 0},
            {
                "lifecycle_state": "not_ready",
                "model": {"name": "qwen", "replicas": 1, "ready_replicas": 0},
                "instances": [{"state": "starting"}],
                "routes": [
                    {
                        "targets": [{"state": "unavailable"}],
                    }
                ],
            },
        )

        self.assertIn("route='qwen-route' targets=1 ready_targets=0", message)
        self.assertIn("instance_states=['starting']", message)
        self.assertIn("route_target_states=['unavailable']", message)

    def test_select_local_path_model_prefers_small_ready_path(self) -> None:
        self.assertEqual(
            live_smoke._select_local_path_model(
                [
                    {
                        "source": "model_scope",
                        "state": "ready",
                        "download_progress": 100.0,
                        "size": 999_000_000,
                        "resolved_paths": [
                            "/var/lib/gpustack/cache/model_scope/Qwen/Qwen2.5"
                        ],
                    },
                    {
                        "source": "huggingface",
                        "state": "ready",
                        "download_progress": "100",
                        "size": 4_000_000,
                        "resolved_paths": [
                            "/var/lib/gpustack/cache/huggingface/sshleifer/tiny-gpt2"
                        ],
                    },
                ]
            ),
            "/var/lib/gpustack/cache/huggingface/sshleifer/tiny-gpt2",
        )

    def test_select_local_path_model_skips_unready_and_incomplete_downloads(
        self,
    ) -> None:
        self.assertEqual(
            live_smoke._select_local_path_model(
                [
                    {
                        "source": "huggingface",
                        "state": "ready",
                        "download_progress": 40.0,
                        "size": 10,
                        "resolved_paths": ["/cache/incomplete"],
                    },
                    {
                        "source": "huggingface",
                        "state": "downloading",
                        "download_progress": 100.0,
                        "size": 1,
                        "resolved_paths": ["/cache/downloading"],
                    },
                    {
                        "source": "local_path",
                        "state": "ready",
                        "download_progress": 100.0,
                        "local_path": "/models/ready",
                    },
                ]
            ),
            "/models/ready",
        )

    def test_select_local_path_model_returns_none_without_absolute_path(self) -> None:
        self.assertIsNone(
            live_smoke._select_local_path_model(
                [
                    {
                        "source": "huggingface",
                        "state": "ready",
                        "download_progress": 100.0,
                        "size": 1,
                        "resolved_paths": ["relative/path"],
                    }
                ]
            )
        )

    def test_resolve_live_backend_override_prefers_source_specific_value(self) -> None:
        self.assertEqual(
            live_smoke._resolve_live_backend_override(
                "modelscope",
                default_backend="sglang",
                huggingface_backend=None,
                modelscope_backend="vllm",
                local_path_backend=None,
            ),
            "vllm",
        )

    def test_resolve_live_backend_override_falls_back_to_global_value(self) -> None:
        self.assertEqual(
            live_smoke._resolve_live_backend_override(
                "huggingface",
                default_backend="vllm",
                huggingface_backend=None,
                modelscope_backend=None,
                local_path_backend=None,
            ),
            "vllm",
        )

    def test_catalog_capability_skips_or_fails_without_cluster_selector(self) -> None:
        case = live_smoke.LiveCLISmokeTests(
            methodName="test_catalog_cluster_scoped_specs_capability"
        )
        case.cluster_selector = None
        with patch.dict(os.environ, {"GPUSTACK_LIVE_STRICT": "0"}, clear=False):
            with self.assertRaises(unittest.SkipTest):
                case.test_catalog_cluster_scoped_specs_capability()

    def test_local_path_plan_skips_unresolved_heterogeneous_backend_without_override(
        self,
    ) -> None:
        case = live_smoke.LiveCLISmokeTests(methodName="test_deploy_plan_local_path")
        case.local_path_model = "/models/ready-model"
        case.default_backend = None
        case.hf_backend = None
        case.modelscope_backend = None
        case.local_path_backend = None
        case.cluster_selector = "1"
        failure = AssertionError(
            'CLI command failed: gpustackctl deploy plan\nexit=5\nstdout={"ok": false, "errors": [{"code": "plan_invalid", "details": {"reason": "deployment_backend_unresolved"}}]}\nstderr='
        )
        with (
            patch.dict(os.environ, {"GPUSTACK_LIVE_STRICT": "0"}, clear=False),
            patch.object(case, "_run_cli_json", side_effect=failure),
        ):
            with self.assertRaises(unittest.SkipTest):
                case.test_deploy_plan_local_path()


if __name__ == "__main__":
    unittest.main()
