from __future__ import annotations

import sys
import unittest
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.output import emit


class PrettyOutputTests(unittest.TestCase):
    def test_config_list_shows_aligned_rows_and_only_public_fields(self) -> None:
        payload = {
            "ok": True,
            "summary": "Found 2 gpustackctl profile(s).",
            "data": {
                "config_file": "/private/config.toml",
                "config_exists": True,
                "default_profile": "default",
                "profiles": [
                    {
                        "name": "default",
                        "default": True,
                        "url": "http://10.126.126.254",
                        "api_key_set": True,
                        "api_key": "gsk-secret",
                        "organization_id": None,
                    },
                    {
                        "name": "development-long-name",
                        "default": False,
                        "url": "http://172.22.0.254",
                        "api_key_set": False,
                        "organization_id": "42",
                    },
                ],
            },
            "meta": {"command": "gpustackctl config list"},
        }

        output = self._render(payload)
        lines = output.splitlines()

        self.assertEqual(len(lines), 3)
        self.assertEqual(
            lines[0].split(), ["NAME", "DEFAULT", "URL", "API_KEY", "ORGANIZATION_ID"]
        )
        self.assertEqual(
            lines[1].split(), ["default", "*", "http://10.126.126.254", "set", "-"]
        )
        self.assertEqual(
            lines[2].split(),
            ["development-long-name", "-", "http://172.22.0.254", "missing", "42"],
        )
        self.assertEqual(lines[1].index("*"), lines[0].index("DEFAULT"))
        self.assertEqual(lines[2].index("http://"), lines[0].index("URL"))
        self.assertNotIn("gsk-secret", output)
        self.assertNotIn("config.toml", output)

    def test_config_list_keeps_warnings_after_the_table(self) -> None:
        output = self._render(
            {
                "ok": True,
                "data": {"profiles": []},
                "meta": {"command": "gpustackctl config list"},
                "warnings": [{"code": "example", "message": "Example warning."}],
            }
        )

        self.assertTrue(
            output.startswith("NAME  DEFAULT  URL  API_KEY  ORGANIZATION_ID\n")
        )
        self.assertIn("No configured profiles.\nWarnings:\n", output)
        self.assertIn("[example] Example warning.", output)

    def test_deploy_plan_pretty_template_shows_the_reviewed_request_and_blockers(
        self,
    ) -> None:
        payload = {
            "ok": True,
            "data": {
                "plan_kind": "deployment",
                "plan_version": 1,
                "status": "blocked",
                "plan_id": "plan-example",
                "reviewed_spec": {"name": "qwen-main", "backend": "vLLM"},
                "evaluation": {
                    "request": {"cluster_id": 1},
                    "result": {
                        "compatible": False,
                        "scheduling_messages": ["No suitable workers"],
                    },
                },
                "blockers": [
                    {
                        "code": "server_evaluation_incompatible",
                        "message": "No suitable workers",
                    }
                ],
            },
            "meta": {"command": "gpustackctl deploy plan"},
        }
        output = self._render(payload)
        self.assertIn("Submitted assessment:", output)
        self.assertIn("Server result:", output)
        self.assertIn("Exact reviewed specification:", output)
        self.assertIn("Execution blockers:", output)
        self.assertIn("No suitable workers", output)
        self.assertIn("plan_id: plan-example", output)
        self.assertNotIn("Plan risk", output)
        self.assertNotIn("Fallback:", output)
        self.assertNotIn("models stop", output)

    def test_access_show_pretty_template_includes_access_and_snippets(self) -> None:
        payload = {
            "ok": True,
            "summary": "Generated access info for route gemma-4-31b-it.",
            "data": {
                "route": {
                    "name": "gemma-4-31b-it",
                    "id": 8,
                    "effective_name": "gemma-4-31b-it",
                    "access_policy": "authed",
                    "ready_targets": 1,
                },
                "access": {
                    "access_url": "http://172.22.0.254/v1",
                    "model": "gemma-4-31b-it",
                    "scope": ["inference"],
                    "api_key": None,
                },
                "snippets": {
                    "openai": {
                        "base_url": "http://172.22.0.254/v1",
                        "model": "gemma-4-31b-it",
                    },
                    "openclaw": {
                        "api_base_url": "http://172.22.0.254/v1",
                        "model_id": "gemma-4-31b-it",
                    },
                },
            },
            "warnings": [
                {
                    "code": "api_key_value_unavailable",
                    "message": "Raw API key values are only available when the key is created; access show returns null unless --api-key-value is provided.",
                }
            ],
            "errors": [],
            "meta": {"command": "gpustackctl access show"},
        }

        output = self._render(payload)

        self.assertIn("Route:", output)
        self.assertIn("Access:", output)
        self.assertIn("Snippets:", output)
        self.assertIn("api_key: not included", output)
        self.assertIn("[api_key_value_unavailable]", output)

    def test_model_logs_pretty_template_includes_selection_and_log_body(self) -> None:
        payload = {
            "ok": True,
            "summary": "Fetched logs for model qwen-main instance qwen-main-2.",
            "data": {
                "selection": {
                    "reason": "failed_instance",
                    "reason_detail": "Selected the highest-priority failed instance.",
                },
                "selected_instance": {
                    "id": 102,
                    "name": "qwen-main-2",
                    "worker_id": 12,
                    "worker_name": "worker-b",
                },
                "log_request": {
                    "tail": 50,
                    "previous": False,
                    "worker_id": None,
                    "container": None,
                },
                "analysis": {
                    "status": "matched",
                    "probable_causes": [
                        {
                            "code": "insufficient_vram",
                            "confidence": "high",
                            "evidence": [
                                {"source": "logs", "text": "CUDA out of memory"}
                            ],
                        }
                    ],
                    "suggested_actions": [
                        "Use a smaller model, lower replicas, or a larger GPU."
                    ],
                },
                "logs": {"text": "boom\ntraceback", "line_count": 2},
            },
            "warnings": [
                {
                    "code": "log_options_endpoint_unavailable",
                    "message": "Log options endpoint is unavailable.",
                }
            ],
            "errors": [],
            "meta": {"command": "gpustackctl models logs"},
        }

        output = self._render(payload)

        self.assertIn("Selection:", output)
        self.assertIn("reason: failed_instance", output)
        self.assertIn(
            "reason_detail: Selected the highest-priority failed instance.", output
        )
        self.assertIn("Analysis:", output)
        self.assertIn("insufficient_vram (confidence=high)", output)
        self.assertIn("evidence[logs]: CUDA out of memory", output)
        self.assertIn("Suggested actions:", output)
        self.assertIn("Warnings:", output)
        self.assertIn("Logs:\nboom\ntraceback", output)

    def test_model_status_pretty_template_includes_routes_and_recent_issues(
        self,
    ) -> None:
        payload = {
            "ok": True,
            "summary": "Model qwen-main is error (0/1 ready replicas).",
            "data": {
                "model": {
                    "id": 1,
                    "name": "qwen-main",
                    "replicas": 1,
                    "ready_replicas": 0,
                    "created_at": "2026-05-01T10:00:00Z",
                    "updated_at": "2026-05-17T12:30:00Z",
                },
                "lifecycle_state": "error",
                "instance_summary": {
                    "count": 2,
                    "state_counts": {"running": 1, "error": 1},
                },
                "routes": [
                    {
                        "route_name": "qwen-main",
                        "target_count": 1,
                        "active_target_count": 1,
                    }
                ],
                "recent_issues": [
                    {
                        "instance_id": 102,
                        "instance_name": "qwen-main-2",
                        "state_message": "OOM during startup",
                    }
                ],
            },
            "warnings": [],
            "errors": [],
            "meta": {"command": "gpustackctl models status"},
        }

        output = self._render(payload)

        self.assertIn("Model:", output)
        self.assertIn("Instance states:", output)
        self.assertIn("Routes:", output)
        self.assertIn("qwen-main (targets=1, ready=1)", output)
        self.assertIn("Recent issues:", output)
        self.assertIn("instance 102 (qwen-main-2): OOM during startup", output)
        self.assertIn("- created_at: 2026-05-01T10:00:00Z", output)
        self.assertIn("- updated_at: 2026-05-17T12:30:00Z", output)

    def test_pretty_error_for_log_ambiguity_lists_candidate_instances(self) -> None:
        payload = {
            "ok": False,
            "summary": "Multiple running model instances are available; choose one with --instance-id.",
            "data": {},
            "warnings": [],
            "errors": [
                {
                    "code": "user_action_required",
                    "message": "Multiple running model instances are available; choose one with --instance-id.",
                    "details": {
                        "selection_reason": "running_instances_are_equally_healthy",
                        "instances": [
                            {
                                "id": 201,
                                "name": "qwen-main-1",
                                "state": "running",
                                "worker_name": "worker-a",
                                "updated_at": "2026-05-17T10:00:00Z",
                                "restart_count": 0,
                            },
                            {
                                "id": 202,
                                "name": "qwen-main-2",
                                "state": "running",
                                "worker_name": "worker-b",
                                "updated_at": "2026-05-17T10:00:00Z",
                                "restart_count": 0,
                            },
                        ],
                    },
                }
            ],
            "meta": {"command": "gpustackctl models logs"},
        }

        output = self._render(payload)

        self.assertIn("Selection rule: running_instances_are_equally_healthy", output)
        self.assertIn("Candidate instances:", output)
        self.assertIn(
            "id=201 name=qwen-main-1 state=running worker=worker-a updated_at=", output
        )
        self.assertIn("Next: rerun with --instance-id <id>.", output)

    def test_pretty_wait_timeout_summarizes_progress_and_diagnostics(self) -> None:
        payload = {
            "ok": False,
            "summary": "Timed out waiting for deploy apply readiness.",
            "data": {},
            "warnings": [],
            "errors": [
                {
                    "code": "wait_timeout",
                    "message": "Timed out waiting for deploy apply readiness.",
                    "details": {
                        "model": {
                            "id": 16,
                            "name": "qwen-test-deployment",
                            "backend": "SGLang",
                            "ready_replicas": 0,
                            "replicas": 1,
                        },
                        "route": {
                            "name": "qwen-test",
                            "ready_target_count": 0,
                            "target_count": 1,
                        },
                        "wait": {
                            "attempts": 1,
                            "timeout_seconds": 0.0,
                            "model_ready": False,
                            "route_ready": False,
                        },
                        "diagnostics": {
                            "status": "available",
                            "selected_instance": {
                                "id": 19,
                                "name": "qwen-test-deployment-hykb6",
                                "state": "starting",
                                "restart_count": 0,
                                "download_progress": 100.0,
                                "worker_name": "worker-a",
                            },
                            "analysis": {
                                "status": "insufficient_evidence",
                                "probable_causes": [],
                                "suggested_actions": [
                                    "Fetch more log lines with --tail 1000."
                                ],
                            },
                        },
                        "progress": [
                            {
                                "phase": "starting",
                                "message": "Model runtime is starting.",
                            },
                            {
                                "phase": "timeout",
                                "message": "Wait timeout elapsed before readiness was fully verified.",
                            },
                        ],
                        "resource_remediation": {
                            "available_vram_bytes": 10 * 1024**3,
                            "required_vram_floor_bytes": 24 * 1024**3,
                            "shortfall_vram_floor_bytes": 14 * 1024**3,
                            "automatic_stop": False,
                            "stop_candidates": [
                                {
                                    "model_id": 26,
                                    "model_name": "qwen3.8",
                                    "reclaimable_vram_bytes": 92 * 1024**3,
                                    "stop_command": "gpustackctl models stop --id 26",
                                    "restore_command": "gpustackctl models scale --id 26 --replicas 1",
                                }
                            ],
                            "replan_command": (
                                "gpustackctl deploy plan --source huggingface "
                                "--model Qwen/Qwen3-8B"
                            ),
                        },
                    },
                }
            ],
            "meta": {"command": "gpustackctl deploy"},
        }

        output = self._render(payload)

        self.assertIn("Model:", output)
        self.assertIn("name: qwen-test-deployment", output)
        self.assertIn("Route:", output)
        self.assertIn("Wait:", output)
        self.assertIn("Progress:", output)
        self.assertIn("starting: Model runtime is starting.", output)
        self.assertIn("Diagnostics:", output)
        self.assertIn("download_progress: 100.0", output)
        self.assertIn("Suggested actions:", output)
        self.assertIn("gpustackctl models status --id 16", output)
        self.assertIn("gpustackctl models logs --instance-id 19", output)
        self.assertIn("Resource actions (manual confirmation required):", output)
        self.assertIn("gpustackctl models stop --id 26", output)
        self.assertNotIn("{'id': 16", output)
        self.assertNotIn("'selected_instance':", output)

    def test_model_status_pretty_template_accepts_recent_issue_message_field(
        self,
    ) -> None:
        payload = {
            "ok": True,
            "summary": "Model qwen-main is error (0/1 ready replicas).",
            "data": {
                "model": {
                    "id": 1,
                    "name": "qwen-main",
                    "replicas": 1,
                    "ready_replicas": 0,
                },
                "lifecycle_state": "error",
                "instance_summary": {
                    "count": 2,
                    "state_counts": {"running": 1, "error": 1},
                },
                "routes": [
                    {
                        "route_name": "qwen-main",
                        "target_count": 1,
                        "ready_target_count": 1,
                    }
                ],
                "recent_issues": [
                    {
                        "instance_id": 102,
                        "instance_name": "qwen-main-2",
                        "message": "OOM during startup",
                    }
                ],
            },
            "warnings": [],
            "errors": [],
            "meta": {"command": "gpustackctl models status"},
        }

        output = self._render(payload)

        self.assertIn("instance 102 (qwen-main-2): OOM during startup", output)

    def test_model_list_pretty_template_includes_compact_inventory(self) -> None:
        payload = {
            "ok": True,
            "summary": "Listed 1 deployed model(s).",
            "data": {
                "models": [
                    {
                        "id": 1,
                        "name": "qwen-main",
                        "state": "running",
                        "replicas": 1,
                        "ready_replicas": 1,
                        "backend": "vLLM",
                        "cluster_id": 1,
                    }
                ],
                "count": 1,
            },
            "warnings": [],
            "errors": [],
            "meta": {"command": "gpustackctl models list"},
        }

        output = self._render(payload)

        self.assertIn("ID  NAME", output)
        self.assertIn("1   qwen-main", output)
        self.assertIn("1/1", output)

    def test_worker_list_pretty_template_compacts_nested_status(self) -> None:
        payload = {
            "ok": True,
            "summary": "Listed workers.",
            "data": {
                "items": [
                    {
                        "id": 3,
                        "name": "worker-3",
                        "state": "ready",
                        "cluster_id": 1,
                        "status": {"cpu": {"utilization_rate": 0.5}},
                    }
                ]
            },
            "warnings": [],
            "errors": [],
            "meta": {"command": "gpustackctl workers list"},
        }

        output = self._render(payload)

        self.assertIn("ID  NAME      STATE  CLUSTER_ID", output)
        self.assertIn("3   worker-3  ready  1", output)
        self.assertNotIn("utilization_rate", output)

    def test_model_wait_pretty_template_includes_model_route_and_wait(self) -> None:
        payload = {
            "ok": True,
            "summary": "Model qwen-main is ready.",
            "data": {
                "model": {
                    "id": 1,
                    "name": "qwen-main",
                    "replicas": 1,
                    "ready_replicas": 1,
                },
                "route": {"name": "qwen-main", "ready_target_count": 1},
                "wait": {"completed": True, "attempts": 2, "timeout_seconds": 30},
            },
            "warnings": [],
            "errors": [],
            "meta": {"command": "gpustackctl models wait"},
        }

        output = self._render(payload)

        self.assertIn("Model:", output)
        self.assertIn("Route:", output)
        self.assertIn("Wait:", output)
        self.assertIn("completed: true", output)

    def test_model_files_show_reference_state_and_disk_use(self) -> None:
        payload = {
            "ok": True,
            "summary": "Listed 2 GPUStack model file(s).",
            "meta": {"command": "gpustackctl models files"},
            "data": {
                "items": [
                    {
                        "id": 18,
                        "path": "/var/lib/gpustack/cache/model_scope/org/live",
                        "size": 291 * 1024**3,
                        "active_reference_count": 1,
                        "referenced_model_count": 1,
                        "referenced_by": [{"name": "live-model"}],
                        "source": "model_scope",
                    },
                    {
                        "id": 19,
                        "path": "/var/lib/gpustack/cache/model_scope/org/orphan",
                        "size": 155 * 1024**3,
                        "active_reference_count": 0,
                        "referenced_model_count": 0,
                        "referenced_by": [],
                        "source": "model_scope",
                    },
                ],
                "count": 2,
                "ready_only": False,
                "disk_use": {
                    "total_bytes": 446 * 1024**3,
                    "unreferenced_bytes": 155 * 1024**3,
                    "inactive_reference_bytes": 0,
                    "note": "An unreferenced file is not authorisation to delete it.",
                },
            },
            "warnings": [],
        }

        output = self._render(payload)

        self.assertIn("IN USE", output)
        self.assertIn("active:live-model", output)
        self.assertIn("unreferenced", output)
        self.assertIn("291.0 GiB", output)
        self.assertIn("not authorisation to delete", output)

    def test_model_update_lists_changed_fields_and_removed_entries(self) -> None:
        payload = {
            "ok": True,
            "summary": "Updated model demo (backend_parameters; removed 1 collection entry).",
            "meta": {"command": "gpustackctl models update"},
            "data": {
                "change_summary": {
                    "fields": [
                        {
                            "field": "backend_parameters",
                            "before": ["--a=1", "--b=2"],
                            "after": ["--a=1"],
                            "added": [],
                            "removed": ["--b=2"],
                            "changed": True,
                        },
                        {
                            "field": "description",
                            "before": "same",
                            "after": "same",
                            "changed": False,
                        },
                    ],
                },
                "verification": {
                    "configuration": "matched",
                    "runtime": "not_checked",
                    "capacity_released": "not_checked",
                },
            },
            "warnings": [],
        }

        output = self._render(payload)

        self.assertIn("Changes:", output)
        self.assertIn("removed: --b=2", output)
        self.assertIn("replaced (1 entries), 1 removed", output)
        self.assertIn("description: unchanged", output)
        self.assertIn("runtime: not_checked", output)

    def test_logs_report_filter_counts_and_analysis_scope(self) -> None:
        payload = {
            "ok": True,
            "summary": "Fetched logs for model demo instance demo-1.",
            "meta": {"command": "gpustackctl models logs"},
            "data": {
                "selected_instance": {"name": "demo-1", "id": 1},
                "selection": {"reason": "single_instance"},
                "log_request": {"tail": 500},
                "log_filter": {
                    "pattern": "moe_backend",
                    "context": 0,
                    "matched_line_count": 0,
                    "selected_line_count": 0,
                    "total_line_count": 1136,
                },
                "logs": {"text": ""},
                "analysis": {
                    "status": "matched",
                    "scope": {
                        "basis": "unfiltered_sample",
                        "total_line_count": 1136,
                    },
                },
            },
            "warnings": [],
        }

        output = self._render(payload)

        self.assertIn("Filter:", output)
        self.assertIn("sample: 1136", output)
        self.assertIn("not only the filtered lines", output)
        self.assertIn("no line in this sample matched the filter", output)

    def test_model_smoke_shows_request_usage_and_response(self) -> None:
        payload = {
            "ok": True,
            "summary": "Inference smoke succeeded for route demo.",
            "meta": {"command": "gpustackctl models smoke"},
            "data": {
                "model": "demo",
                "endpoint": "http://server/v1/chat/completions",
                "http_status": 200,
                "finish_reason": "stop",
                "elapsed_seconds": 2.1761442499700934,
                "usage": {
                    "prompt_tokens": 15,
                    "completion_tokens": 1,
                    "total_tokens": 16,
                },
                "response_excerpt": "OK",
            },
            "warnings": [],
        }

        output = self._render(payload)

        self.assertIn("http_status: 200", output)
        self.assertIn("elapsed_seconds: 2.18s", output)
        self.assertNotIn("2.1761442499700934", output)
        self.assertIn("completion_tokens: 1", output)
        self.assertIn("Response:", output)
        self.assertIn("  OK", output)

    def test_capabilities_list_backends_versions_and_collections(self) -> None:
        payload = {
            "ok": True,
            "summary": "Discovered GPUStack capabilities.",
            "meta": {"command": "gpustackctl capabilities"},
            "data": {
                "versions": {"cli": "0.1.0", "server": "v2.2.3"},
                "backends": {
                    "items": [
                        {
                            "name": "vLLM",
                            "version": "0.25.1",
                            "source": "built_in",
                            "enabled": True,
                        },
                        {
                            "name": "custom-a2",
                            "version": "v0.30.0",
                            "source": None,
                            "enabled": True,
                        },
                    ]
                },
                "collections": {
                    "models": {"status": "supported", "count": 7},
                },
            },
            "warnings": [],
        }

        output = self._render(payload)

        self.assertIn("server: v2.2.3", output)
        self.assertIn("vLLM 0.25.1 (built_in, enabled)", output)
        self.assertIn("custom-a2 v0.30.0 (-, enabled)", output)
        self.assertIn("models: supported (7)", output)
        self.assertNotIn("null", output)

    def test_model_resolve_marks_the_recommended_candidate(self) -> None:
        payload = {
            "ok": True,
            "summary": "Resolved 2 model candidate(s) for qwen.",
            "meta": {"command": "gpustackctl models resolve"},
            "data": {
                "query": "qwen",
                "sources": ["catalog", "huggingface"],
                "recommended_candidate_id": "catalog:2",
                "candidates": [
                    {
                        "candidate_id": "catalog:2",
                        "display_name": "Qwen3-8B",
                        "source": "catalog",
                        "confidence": "high",
                    },
                    {
                        "candidate_id": "hf:9",
                        "display_name": "Qwen3-8B-alt",
                        "source": "huggingface",
                        "confidence": "medium",
                    },
                ],
            },
            "warnings": [],
        }

        output = self._render(payload)

        self.assertIn("[catalog:2]", output)
        self.assertIn("(recommended)", output)
        self.assertIn("[hf:9]", output)
        self.assertIn("confidence=medium", output)
        self.assertIn("Searched: catalog, huggingface", output)

    def _render(self, payload: dict) -> str:
        stream = StringIO()
        emit(payload, pretty=True, stream=stream)
        return stream.getvalue()


if __name__ == "__main__":
    unittest.main()


def test_normalized_follow_up_is_rendered_only_for_pretty_output():
    from gpustack_ctl.output import emit, render_success

    payload = render_success(
        data={"next_actions": [{"command": "gpustackctl models status --id 10"}]}
    )
    stream = StringIO()
    emit(payload, pretty=True, stream=stream)
    output = stream.getvalue()
    assert "Next actions:" in output
    assert "[read] gpustackctl models status --id 10" in output
    assert "do not grant authorization" in output
    machine = StringIO()
    emit(payload, pretty=False, stream=machine)
    assert "Next actions:" not in machine.getvalue()


def test_retained_added_renderers_registered_and_handle_minimal_fixtures():
    from gpustack_ctl.output import emit
    from gpustack_ctl.output.envelope import _PRETTY_RENDERERS

    expected_commands = (
        "deploy evaluate",
        "models benchmark",
        "models scale",
        "models stop",
        "models delete",
        "routes delete",
        "route-targets delete",
        "route-targets set-fallback",
        "api-keys delete",
    )
    for command in expected_commands:
        assert command in _PRETTY_RENDERERS
        for ok in (True, False):
            stream = StringIO()
            emit(
                {
                    "ok": ok,
                    "data": {},
                    "meta": {"command": f"gpustackctl {command}"},
                    "errors": [{"code": "blocked", "message": "Blocked."}],
                },
                pretty=True,
                stream=stream,
            )
            assert stream.getvalue().strip()


def test_fallback_clear_and_minimal_trials_render_cleanly():
    from gpustack_ctl.output import emit

    cleared = StringIO()
    emit(
        {
            "ok": True,
            "data": {"id": 5, "resource": {"id": 5, "fallback_status_codes": None}},
            "meta": {"command": "gpustackctl route-targets set-fallback"},
        },
        pretty=True,
        stream=cleared,
    )
    assert "- fallback_status_codes: none (cleared)" in cleared.getvalue()

    minimal_trials = StringIO()
    emit(
        {
            "ok": True,
            "data": {
                "trial_success": True,
                "trials": [{"counts": {"planned": 1, "succeeded": 1}}],
            },
            "meta": {"command": "gpustackctl models benchmark"},
        },
        pretty=True,
        stream=minimal_trials,
    )
    trials_text = minimal_trials.getvalue()
    assert "Trial metrics:" in trials_text
    assert "1/1" in trials_text


def test_v231_pretty_renderers_cover_new_commands_and_79_of_81_commands():
    from gpustack_ctl.cli import build_parser
    from gpustack_ctl.output import emit
    from gpustack_ctl.output.envelope import _PRETTY_RENDERERS
    from tests.unit.test_cli_interaction_contract import leaves

    registered_leaf_commands = {
        leaf.prog.removeprefix("gpustackctl ") for leaf in leaves(build_parser())
    }
    assert len(registered_leaf_commands) == 81
    uncovered = registered_leaf_commands - set(_PRETTY_RENDERERS)
    assert uncovered == {"completion", "models"}
    assert len(registered_leaf_commands - uncovered) == 79

    cases = [
        (
            "instances log-options",
            {
                "summary": "Retrieved log options for model instance 7.",
                "data": {
                    "instance_id": 7,
                    "main_worker_id": 11,
                    "workers": [
                        {
                            "worker_id": 11,
                            "name": "worker-main",
                            "restarts": [
                                {
                                    "previous": False,
                                    "containers": ["default"],
                                    "sources": [
                                        {
                                            "id": "workload-main",
                                            "kind": "workload",
                                            "available": True,
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                },
            },
            ("Log options:", "instance_id: 7", "main_worker_id: 11", "workload-main"),
        ),
        (
            "clusters access",
            {
                "summary": "Listed 1 access grant(s) for cluster 1.",
                "data": {
                    "cluster_id": 1,
                    "count": 1,
                    "items": [
                        {
                            "principal_id": 22,
                            "principal_type": "org",
                            "principal_name": "acme",
                            "principal_display_name": "Acme Org",
                            "granted_by": 1,
                            "created_at": "2026-11-25T00:00:00Z",
                        }
                    ],
                },
            },
            ("Cluster:", "cluster_id: 1", "acme", "Acme Org"),
        ),
        (
            "clusters topology",
            {
                "summary": "Retrieved topology for cluster 1.",
                "data": {
                    "total_workers": 1,
                    "unclassified_workers": 0,
                    "layers": [],
                    "workers": [],
                },
            },
            ("Overview:", "total_workers: 1"),
        ),
    ]
    for command, envelope_fields, expected_tokens in cases:
        stream = StringIO()
        emit(
            {
                "ok": True,
                **envelope_fields,
                "meta": {"command": f"gpustackctl {command}"},
            },
            pretty=True,
            stream=stream,
        )
        rendered = stream.getvalue()
        for token in expected_tokens:
            assert token in rendered

        # Minimal empty payload still renders cleanly without errors.
        empty_stream = StringIO()
        emit(
            {"ok": True, "data": {}, "meta": {"command": f"gpustackctl {command}"}},
            pretty=True,
            stream=empty_stream,
        )
        assert empty_stream.getvalue().strip()
