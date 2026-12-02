from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

import pytest

from tests.unit.deployment_cli_support import _build_backends, _build_workers

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.cli import main
from gpustack_ctl.core.errors import UserActionRequiredError
from gpustack_ctl.core.exit_codes import ExitCode
from gpustack_ctl.deploy.planner.contracts import compute_plan_hash
from gpustack_ctl.models.sources.base import ModelMetadata
from tests.unit.server_assessment_support import evaluation_stream


class CLIContractTests(unittest.TestCase):
    def test_tty_argument_error_uses_conventional_usage_by_default(self) -> None:
        stdout = TTYStringIO()
        stderr = StringIO()

        with (
            patch("sys.stdin", TTYStringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            exit_code = main(["invalid-command"])

        self.assertEqual(exit_code, int(ExitCode.ARGUMENT_ERROR))
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("usage: gpustackctl", stderr.getvalue())
        self.assertIn("gpustackctl: error:", stderr.getvalue())

    def test_tty_argument_error_respects_explicit_pretty_output(self) -> None:
        stdout = TTYStringIO()
        stderr = StringIO()

        with (
            patch("sys.stdin", TTYStringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            exit_code = main(["--output", "pretty", "invalid-command"])

        self.assertEqual(exit_code, int(ExitCode.ARGUMENT_ERROR))
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("usage: gpustackctl", stderr.getvalue())
        self.assertIn("gpustackctl: error:", stderr.getvalue())

    def test_tty_argument_error_respects_explicit_json_output(self) -> None:
        captured: dict[str, object] = {}
        stderr = StringIO()

        with (
            patch("sys.stdout", TTYStringIO()),
            patch("sys.stdin", TTYStringIO()),
            patch("sys.stderr", stderr),
            patch(
                "gpustack_ctl.cli.emit",
                side_effect=lambda payload, pretty=False: captured.update(
                    payload=payload, pretty=pretty
                ),
            ),
        ):
            exit_code = main(["--output", "json", "invalid-command"])

        self.assertEqual(exit_code, int(ExitCode.ARGUMENT_ERROR))
        self.assertEqual(stderr.getvalue(), "")
        payload = captured["payload"]
        self.assertIsInstance(payload, dict)
        self.assertEqual(payload["errors"][0]["code"], "argument_error")
        self.assertEqual(payload["meta"]["output"], "json")
        self.assertFalse(captured["pretty"])

    def test_deploy_plan_success_payload_contract(self) -> None:
        client = IntegratedFakeClient()

        exit_code, payload = invoke_cli(
            [
                "deploy",
                "plan",
                "--source",
                "huggingface",
                "--model",
                "Qwen/Qwen3-8B",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
            client=client,
            metadata=_build_model_metadata(),
        )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(
            payload["summary"],
            "Generated Server-assessed deployment plan for Qwen/Qwen3-8B.",
        )
        self.assertEqual(payload["meta"]["command"], "gpustackctl deploy plan")
        self.assertEqual(payload["meta"]["output"], "json")
        self.assertIn("plan_id", payload["data"])
        self.assertIn("plan_hash", payload["data"])
        self.assertEqual(payload["data"]["plan_version"], 1)
        self.assertEqual(payload["data"]["status"], "ready")
        self.assertEqual(payload["data"]["blockers"], [])
        self.assertNotIn("risk", payload["data"])
        self.assertNotIn("recommended", payload["data"])
        self.assertEqual(payload["data"]["reviewed_spec"]["backend"], "vLLM")
        self.assertEqual(payload["errors"], [])
        self.assertIsInstance(payload["warnings"], list)
        self.assertNotIn("model_metadata", payload["data"])

    def test_deploy_plan_candidate_id_matches_explicit_reference_contract(
        self,
    ) -> None:
        client = IntegratedFakeClient()
        explicit_exit, explicit_payload = invoke_cli(
            [
                "deploy",
                "plan",
                "--source",
                "huggingface",
                "--model",
                "Qwen/Qwen3-8B",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
            client=client,
            metadata=_build_model_metadata(),
        )
        candidate_exit, candidate_payload = invoke_cli(
            [
                "deploy",
                "plan",
                "--candidate-id",
                "huggingface:Qwen/Qwen3-8B",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
            client=client,
            metadata=_build_model_metadata(),
        )

        self.assertEqual(explicit_exit, 0)
        self.assertEqual(candidate_exit, 0)
        self.assertEqual(
            _plan_without_identity(candidate_payload["data"]),
            _plan_without_identity(explicit_payload["data"]),
        )
        self.assertEqual(client.created_models, [])
        self.assertEqual(client.api_keys_data, [])

    def test_resolved_candidate_drives_plan_and_apply_chain(self) -> None:
        client = IntegratedFakeClient()
        metadata = _build_model_metadata()
        with patch(
            "gpustack_ctl.models.model_resolution.fetch_huggingface_metadata",
            return_value=metadata,
        ):
            resolve_exit, resolve_payload = invoke_cli(
                [
                    "models",
                    "resolve",
                    "Qwen/Qwen3-8B",
                    "--sources",
                    "huggingface",
                ],
                client=client,
            )

        self.assertEqual(resolve_exit, 0)
        candidate_id = resolve_payload["data"]["candidates"][0]["candidate_id"]

        plan_exit, plan_payload = invoke_cli(
            [
                "deploy",
                "plan",
                "--candidate-id",
                candidate_id,
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
            client=client,
            metadata=metadata,
        )
        self.assertEqual(plan_exit, 0)
        self.assertEqual(plan_payload["data"]["requested"]["source"], "huggingface")
        self.assertEqual(plan_payload["data"]["requested"]["model"], "Qwen/Qwen3-8B")

        apply_exit, apply_payload = invoke_cli(
            [
                "deploy",
                "apply",
                "--plan-json",
                json.dumps(plan_payload["data"]),
                "--confirm",
            ],
            client=client,
        )

        self.assertEqual(apply_exit, 0)
        self.assertTrue(apply_payload["ok"])
        self.assertEqual(len(client.created_models), 1)
        self.assertEqual(client.created_models[0]["source"], "huggingface")
        self.assertEqual(
            apply_payload["data"]["model_create_payload"]["huggingface_repo_id"],
            "Qwen/Qwen3-8B",
        )
        self.assertEqual(
            apply_payload["data"]["verification"]["configuration"], "matched"
        )

    def test_cli_workflow_covers_plan_apply_and_access_chain(self) -> None:
        client = IntegratedFakeClient()

        plan_exit, plan_payload = invoke_cli(
            [
                "deploy",
                "plan",
                "--source",
                "huggingface",
                "--model",
                "Qwen/Qwen3-8B",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
            client=client,
            metadata=_build_model_metadata(),
        )
        self.assertEqual(plan_exit, 0)

        apply_exit, apply_payload = invoke_cli(
            [
                "deploy",
                "apply",
                "--plan-json",
                json.dumps(plan_payload["data"]),
                "--confirm",
            ],
            client=client,
        )
        self.assertEqual(apply_exit, 0)
        self.assertTrue(apply_payload["ok"])
        self.assertEqual(apply_payload["meta"]["command"], "gpustackctl deploy apply")

        route_name = apply_payload["data"]["route"]["name"]
        access_create_exit, access_create_payload = invoke_cli(
            [
                "access",
                "create",
                "--yes",
                "--route",
                route_name,
                "--key-name",
                "agent-scope-key",
            ],
            client=client,
        )
        self.assertEqual(access_create_exit, 0)
        self.assertTrue(access_create_payload["ok"])
        self.assertEqual(
            access_create_payload["data"]["access"]["access_url"],
            "https://gpustack.example.com/v1",
        )
        self.assertEqual(
            access_create_payload["data"]["route"]["effective_name"],
            f"team-a/{route_name}",
        )

        raw_key = access_create_payload["data"]["api_key"]["value"]
        access_show_exit, access_show_payload = invoke_cli(
            [
                "access",
                "show",
                "--route",
                route_name,
                "--api-key-value",
                raw_key,
            ],
            client=client,
        )
        self.assertEqual(access_show_exit, 0)
        self.assertTrue(access_show_payload["ok"])
        self.assertEqual(
            access_show_payload["meta"]["command"], "gpustackctl access show"
        )
        self.assertEqual(access_show_payload["data"]["access"]["api_key"], raw_key)
        self.assertEqual(
            access_show_payload["data"]["snippets"]["openai"]["model"],
            f"team-a/{route_name}",
        )
        self.assertEqual(access_show_payload["errors"], [])

    def test_models_list_returns_machine_readable_deployment_inventory(self) -> None:
        client = IntegratedFakeClient()
        client.created_models.append(
            {
                "id": 901,
                "name": "qwen-main",
                "source": "huggingface",
                "replicas": 1,
                "ready_replicas": 1,
                "state": "ready",
                "backend": "vLLM",
                "cluster_id": 1,
                "created_at": "2026-05-18T10:00:00Z",
                "updated_at": "2026-05-18T10:00:01Z",
            }
        )

        exit_code, payload = invoke_cli(
            [
                "models",
                "list",
                "--search",
                "qwen",
                "--state",
                "ready",
                "--cluster-id",
                "1",
                "--backend",
                "vLLM",
                "--limit",
                "10",
            ],
            client=client,
        )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["meta"]["command"], "gpustackctl models list")
        self.assertEqual(payload["data"]["count"], 1)
        self.assertEqual(payload["data"]["models"][0]["name"], "qwen-main")
        self.assertEqual(payload["data"]["models"][0]["state"], "ready")

    def test_models_update_replaces_runtime_parameters(self) -> None:
        client = IntegratedFakeClient()
        client.created_models.append(
            {
                "id": 901,
                "name": "qwen-main",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "replicas": 1,
                "ready_replicas": 1,
                "state": "running",
                "backend": "vLLM",
                "cluster_id": 1,
            }
        )

        exit_code, payload = invoke_cli(
            [
                "models",
                "update",
                "--yes",
                "--id",
                "901",
                "--backend-parameters-json",
                json.dumps(["--reasoning-parser=qwen3", "--enable-auto-tool-choice"]),
                "--speculative-config-json",
                json.dumps(
                    {"enabled": True, "algorithm": "mtp", "num_draft_tokens": 3}
                ),
            ],
            client=client,
        )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["meta"]["command"], "gpustackctl models update")
        self.assertEqual(
            payload["data"]["model_after"]["backend_parameters"],
            ["--reasoning-parser=qwen3", "--enable-auto-tool-choice"],
        )
        self.assertTrue(payload["data"]["restart_required"])
        self.assertEqual(
            client.created_models[0]["speculative_config"]["num_draft_tokens"], 3
        )

    def test_models_update_wires_non_runtime_fields_and_source_switch(self) -> None:
        client = IntegratedFakeClient()
        client.created_models.append(
            {
                "id": 901,
                "name": "qwen-main",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "description": "old",
                "replicas": 1,
                "ready_replicas": 1,
                "backend": "vLLM",
                "cluster_id": 1,
            }
        )

        exit_code, payload = invoke_cli(
            [
                "models",
                "update",
                "--yes",
                "--id",
                "901",
                "--new-name",
                "qwen-renamed",
                "--source",
                "modelscope",
                "--model-scope-model-id",
                "Qwen/Qwen3-8B-Instruct",
                "--description",
                "new",
                "--backend-version",
                "0.11.2",
                "--env-json",
                '{"CUDA_VISIBLE_DEVICES":"0"}',
                "--replicas",
                "2",
            ],
            client=client,
        )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(
            payload["data"]["changed_fields"],
            [
                "backend_version",
                "description",
                "env",
                "model_scope_model_id",
                "name",
                "replicas",
                "source",
            ],
        )
        self.assertEqual(payload["data"]["model_after"]["name"], "qwen-renamed")
        self.assertEqual(payload["data"]["model_after"]["source"], "model_scope")
        self.assertEqual(
            client.models.last_update_payload["model_scope_model_id"],
            "Qwen/Qwen3-8B-Instruct",
        )
        self.assertIsNone(client.models.last_update_payload["huggingface_repo_id"])
        self.assertEqual(
            client.models.last_update_payload["env"], {"CUDA_VISIBLE_DEVICES": "0"}
        )

    def test_models_update_requires_valid_json_before_remote_lookup(self) -> None:
        client = IntegratedFakeClient()

        exit_code, payload = invoke_cli(
            [
                "models",
                "update",
                "--yes",
                "--id",
                "901",
                "--backend-parameters-json",
                "not-json",
            ],
            client=client,
        )

        self.assertEqual(exit_code, 2)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["errors"][0]["code"], "validation_error")

    def test_models_update_accepts_route_selector_for_single_target(self) -> None:
        client = IntegratedFakeClient()
        client.created_models.append(
            {
                "id": 901,
                "name": "qwen-main",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "replicas": 0,
                "ready_replicas": 0,
                "backend": "vLLM",
            }
        )
        client.routes_data.append(
            {
                "id": 301,
                "name": "qwen-route",
                "effective_name": None,
                "targets": 1,
                "ready_targets": 0,
                "access_policy": "authed",
                "owner_principal_id": 1,
            }
        )
        client.route_targets_data.append(
            {
                "id": 501,
                "route_id": 301,
                "route_name": "qwen-route",
                "model_id": 901,
                "state": "unavailable",
            }
        )

        exit_code, payload = invoke_cli(
            [
                "models",
                "update",
                "--yes",
                "--route",
                "qwen-route",
                "--description",
                "updated-by-route",
            ],
            client=client,
        )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(
            payload["data"]["model_after"]["description"], "updated-by-route"
        )
        self.assertEqual(
            client.models.last_update_payload["description"], "updated-by-route"
        )

    def test_models_update_applies_future_field_patch_from_openapi(self) -> None:
        client = IntegratedFakeClient()
        client.created_models.append(
            {
                "id": 901,
                "name": "qwen-main",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "replicas": 1,
                "backend": "vLLM",
            }
        )

        exit_code, payload = invoke_cli(
            [
                "models",
                "update",
                "--yes",
                "--id",
                "901",
                "--patch-json",
                '{"future_setting":true}',
            ],
            client=client,
        )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["data"]["model_after"]["future_setting"])
        self.assertEqual(client.models.last_update_payload["future_setting"], True)
        self.assertIn(("GET", "/openapi.json", {}), client.http_requests)

    def test_models_update_patch_file_reads_stdin_and_rejects_explicit_conflict(
        self,
    ) -> None:
        client = IntegratedFakeClient()
        client.created_models.append(
            {
                "id": 901,
                "name": "qwen-main",
                "source": "huggingface",
                "huggingface_repo_id": "Qwen/Qwen3-8B",
                "replicas": 1,
                "backend": "vLLM",
            }
        )
        with patch("sys.stdin", StringIO('{"future_setting":true}')):
            exit_code, payload = invoke_cli(
                [
                    "models",
                    "update",
                    "--yes",
                    "--id",
                    "901",
                    "--patch-file",
                    "-",
                ],
                client=client,
            )
        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertTrue(client.models.last_update_payload["future_setting"])

        openapi_requests_before_conflict = [
            item for item in client.http_requests if item[1] == "/openapi.json"
        ]
        conflict_exit, conflict_payload = invoke_cli(
            [
                "models",
                "update",
                "--yes",
                "--id",
                "901",
                "--description",
                "explicit",
                "--patch-json",
                '{"description":"patch"}',
            ],
            client=client,
        )
        self.assertEqual(conflict_exit, 2)
        self.assertEqual(conflict_payload["errors"][0]["code"], "validation_error")
        self.assertEqual(
            [item for item in client.http_requests if item[1] == "/openapi.json"],
            openapi_requests_before_conflict,
        )

    def test_models_wait_exposes_existing_model_readiness_without_replanning(
        self,
    ) -> None:
        result = {
            "model": {"id": 901, "name": "qwen-main", "ready_replicas": 1},
            "route": {"name": "qwen-main", "ready_target_count": 1},
            "wait": {"requested": True, "completed": True, "attempts": 1},
            "progress": [{"phase": "ready"}],
        }
        client = IntegratedFakeClient()

        with (
            patch(
                "gpustack_ctl.commands.models.resolve_model_selector",
                return_value=(
                    {"id": 901, "name": "qwen-main", "replicas": 1},
                    [],
                ),
            ),
            patch(
                "gpustack_ctl.commands.models.wait_for_existing_model_readiness",
                return_value=(result, []),
            ),
        ):
            exit_code, payload = invoke_cli(
                [
                    "models",
                    "wait",
                    "--id",
                    "901",
                    "--wait-timeout",
                    "30",
                    "--wait-interval",
                    "2",
                ],
                client=client,
            )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["meta"]["command"], "gpustackctl models wait")
        self.assertTrue(payload["data"]["wait"]["completed"])

    def test_models_wait_non_tty_preserves_resource_remediation_error(self) -> None:
        remediation = {
            "status": "action_required",
            "automatic_stop": False,
            "stop_candidates": [
                {
                    "model_id": 26,
                    "stop_command": "gpustackctl models stop --id 26",
                    "restore_command": "gpustackctl models scale --id 26 --replicas 1",
                }
            ],
            "replan_command": "gpustackctl deploy plan --source huggingface --model Qwen/Qwen3-8B",
        }
        client = IntegratedFakeClient()

        with (
            patch(
                "gpustack_ctl.commands.models.resolve_model_selector",
                return_value=({"id": 28, "name": "huihui-qwen", "replicas": 1}, []),
            ),
            patch(
                "gpustack_ctl.commands.models.wait_for_existing_model_readiness",
                side_effect=UserActionRequiredError(
                    "readiness blocked",
                    details={
                        "reason": "readiness_blocked",
                        "resource_remediation": remediation,
                    },
                ),
            ),
        ):
            exit_code, payload = invoke_cli(
                ["models", "wait", "--id", "28"],
                client=client,
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        error = payload["errors"][0]
        self.assertEqual(error["code"], "user_action_required")
        self.assertEqual(
            error["details"]["resource_remediation"]["stop_candidates"][0]["model_id"],
            26,
        )
        self.assertFalse(error["details"]["resource_remediation"]["automatic_stop"])

    def test_models_wait_rejects_invalid_timing_before_remote_lookup(self) -> None:
        client = IntegratedFakeClient()

        with patch("gpustack_ctl.commands.models.resolve_model_selector") as resolve:
            exit_code, payload = invoke_cli(
                ["models", "wait", "--id", "901", "--wait-timeout", "-1"],
                client=client,
            )

        self.assertEqual(exit_code, 2)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["errors"][0]["code"], "validation_error")
        resolve.assert_not_called()

    def test_wait_and_launch_reject_nonfinite_timing_before_resolution(self) -> None:
        for command in (
            ["models", "wait", "--id", "901"],
            ["deploy", "--model", "qwen", "--cluster-id", "1", "--backend", "vllm"],
        ):
            for option in ("--wait-timeout", "--wait-interval"):
                for value in ("nan", "inf", "-inf"):
                    with self.subTest(command=command, option=option, value=value):
                        client = IntegratedFakeClient()
                        with (
                            patch(
                                "gpustack_ctl.deploy.launch_deployment.sys.stdin",
                                TTYStringIO(""),
                            ),
                            patch(
                                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates"
                            ) as candidates,
                            patch(
                                "gpustack_ctl.commands.models.resolve_model_selector"
                            ) as resolve,
                        ):
                            exit_code, payload = invoke_cli(
                                [*command, f"{option}={value}"], client=client
                            )
                        self.assertEqual(exit_code, 2)
                        self.assertEqual(
                            payload["errors"][0]["code"], "validation_error"
                        )
                        json.dumps(payload, allow_nan=False)
                        resolve.assert_not_called()
                        candidates.assert_not_called()
                        self.assertFalse(client.created_models)

    def test_access_show_reads_api_key_value_from_explicit_stdin(self) -> None:
        client = IntegratedFakeClient()
        client.routes_data.append(
            {
                "id": 301,
                "name": "qwen-main",
                "effective_name": "team-a/qwen-main",
                "targets": 1,
                "ready_targets": 1,
                "access_policy": "authed",
                "owner_principal_id": 9,
            }
        )

        with patch("sys.stdin", StringIO("gsk_from_stdin\n")):
            exit_code, payload = invoke_cli(
                [
                    "access",
                    "show",
                    "--route",
                    "qwen-main",
                    "--api-key-value-stdin",
                ],
                client=client,
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["data"]["access"]["api_key"], "gsk_from_stdin")
        self.assertEqual(
            payload["data"]["snippets"]["openai"]["api_key"], "gsk_from_stdin"
        )
        self.assertEqual(payload["warnings"], [])

    def test_access_show_rejects_empty_explicit_api_key_stdin(self) -> None:
        with patch("sys.stdin", StringIO("  \n")):
            exit_code, payload = invoke_cli(
                [
                    "access",
                    "show",
                    "--route",
                    "qwen-main",
                    "--api-key-value-stdin",
                ],
                client=IntegratedFakeClient(),
            )

        self.assertEqual(exit_code, int(ExitCode.ARGUMENT_ERROR))
        self.assertEqual(payload["errors"][0]["code"], "argument_error")
        self.assertIn("nonempty token", payload["summary"])
        self.assertEqual(
            payload["errors"][0]["details"]["reason"], "credential_input_invalid"
        )

    def test_access_create_rejects_negative_expiry_before_client_calls(self) -> None:
        client = IntegratedFakeClient()

        exit_code, payload = invoke_cli(
            [
                "access",
                "create",
                "--yes",
                "--route",
                "qwen-main",
                "--expires-in",
                "-1",
            ],
            client=client,
        )

        self.assertEqual(exit_code, int(ExitCode.ARGUMENT_ERROR))
        self.assertEqual(payload["errors"][0]["code"], "argument_error")
        self.assertEqual(payload["errors"][0]["details"]["expires_in"], -1)
        self.assertEqual(client.http_requests, [])
        self.assertEqual(client.created_models, [])
        self.assertEqual(client.api_keys_data, [])

    def test_deploy_apply_wait_success_payload_contract(self) -> None:
        client = IntegratedFakeClient(
            deploy_wait_ready_after_gets=1,
            deploy_wait_route_after_lists=2,
        )

        plan_exit, plan_payload = invoke_cli(
            [
                "deploy",
                "plan",
                "--source",
                "huggingface",
                "--model",
                "Qwen/Qwen3-8B",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
            client=client,
            metadata=_build_model_metadata(),
        )
        self.assertEqual(plan_exit, 0)

        apply_exit, apply_payload = invoke_cli(
            [
                "deploy",
                "apply",
                "--wait",
                "--wait-timeout",
                "30",
                "--wait-interval",
                "0.001",
                "--plan-json",
                json.dumps(plan_payload["data"]),
                "--confirm",
            ],
            client=client,
        )

        self.assertEqual(apply_exit, 0)
        self.assertTrue(apply_payload["ok"])
        self.assertEqual(
            apply_payload["summary"],
            f"Applied deployment plan {plan_payload['data']['plan_id']} as model qwen-qwen3-8b and waited for readiness.",
        )
        self.assertTrue(apply_payload["data"]["wait"]["requested"])
        self.assertTrue(apply_payload["data"]["wait"]["completed"])
        self.assertEqual(apply_payload["data"]["wait"]["attempts"], 2)
        self.assertEqual(apply_payload["data"]["model"]["ready_replicas"], 1)
        self.assertEqual(apply_payload["data"]["route"]["target_count"], 1)
        self.assertEqual(apply_payload["data"]["progress"][-1]["phase"], "ready")
        self.assertEqual(apply_payload["warnings"], [])

    def test_deploy_launch_non_tty_returns_canonical_continuation_without_writes(
        self,
    ) -> None:
        client = IntegratedFakeClient()
        stdin = StringIO("")
        stderr = StringIO()

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
        ):
            exit_code, payload = invoke_cli(
                [
                    "deploy",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=client,
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        self.assertEqual(payload["errors"][0]["code"], "user_action_required")
        details = payload["errors"][0]["details"]
        self.assertEqual(details["reason"], "non_tty")
        self.assertEqual(
            details["continuation_commands"][0],
            "gpustackctl models resolve '<model_reference>'",
        )
        self.assertEqual(client.created_models, [])
        self.assertEqual(client.api_keys_data, [])
        self.assertEqual(stderr.getvalue(), "")

        # Headless --model with ambiguous matches stops at candidate selection without writes.
        exit_code2, payload2 = invoke_cli(
            [
                "deploy",
                "--model",
                "qwen3 8b",
                "--sources",
                "huggingface",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
                "--yes",
            ],
            client=client,
        )
        self.assertEqual(exit_code2, int(ExitCode.USER_ACTION_REQUIRED))
        details2 = payload2["errors"][0]["details"]
        self.assertEqual(details2["reason"], "candidate_selection_required")
        self.assertTrue(
            details2["continuation_commands"][0].startswith(
                "gpustackctl models resolve 'qwen3 8b' --sources huggingface"
            )
        )
        self.assertEqual(client.created_models, [])

    def test_deploy_launch_worker_path_continuation_preserves_auto_source(self) -> None:
        client = IntegratedFakeClient()
        with patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", StringIO("")):
            code, payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "/worker-only/model",
                    "--cluster-id",
                    "1",
                    "--yes",
                ],
                client=client,
            )
        self.assertEqual(code, int(ExitCode.USER_ACTION_REQUIRED))
        self.assertEqual(
            payload["errors"][0]["details"]["reason"],
            "plan_blocked",
        )
        self.assertEqual(
            payload["errors"][0]["details"]["continuation_commands"][0],
            "gpustackctl deploy plan --candidate-id local_path:/worker-only/model --cluster-id 1 --save-to plan.json",
        )
        self.assertEqual(client.created_models, [])

    def test_deploy_launch_non_tty_rejects_before_config_validation(self) -> None:
        stdin = StringIO("")
        stderr = StringIO()

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
        ):
            exit_code, payload = invoke_cli(
                [
                    "deploy",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=IntegratedFakeClient(),
                env={"XDG_CONFIG_HOME": "/__missing_gpustack_config__"},
                clear_env=True,
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        self.assertEqual(payload["errors"][0]["code"], "user_action_required")
        self.assertEqual(payload["errors"][0]["details"]["reason"], "non_tty")

    def test_deploy_launch_decline_performs_no_writes(self) -> None:
        client = IntegratedFakeClient()
        stdin = TTYStringIO("1\n\n")
        stderr = StringIO()

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_resolution(), []),
            ),
            patch(
                "gpustack_ctl.deploy.launch_deployment.fetch_model_metadata",
                return_value=_build_model_metadata(),
            ),
        ):
            exit_code, payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "huggingface",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=client,
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        self.assertIn("cancelled", payload["summary"])
        self.assertEqual(client.created_models, [])
        self.assertEqual(client.api_keys_data, [])
        review = stderr.getvalue()
        self.assertIn("Server-assessed deployment", review)
        self.assertIn("Submitted assessment:", review)
        self.assertIn("Server result:", review)
        self.assertIn("backend: vLLM", review)
        self.assertNotIn("Derived deployment choices:", review)

    def test_deploy_launch_empty_candidate_and_preference_use_defaults(self) -> None:
        client = IntegratedFakeClient()
        stdin = TTYStringIO("\n3\n")
        stderr = StringIO()

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_resolution(), []),
            ),
            patch(
                "gpustack_ctl.deploy.launch_deployment.fetch_model_metadata",
                return_value=_build_model_metadata(),
            ),
        ):
            exit_code, payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "huggingface",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=client,
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        self.assertEqual(payload["errors"][0]["details"]["reason"], "cancelled")
        self.assertEqual(client.created_models, [])
        self.assertIn(
            "Select model candidate 1-1 [1 only candidate]", stderr.getvalue()
        )
        self.assertNotIn("Select deployment preference", stderr.getvalue())

    def test_deploy_launch_invalid_candidate_selection_reprompts_before_planning(
        self,
    ) -> None:
        client = IntegratedFakeClient()
        stdin = TTYStringIO("9\n1\nq\n")
        stderr = StringIO()

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_resolution(), []),
            ),
        ):
            exit_code, payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "huggingface",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=client,
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        self.assertEqual(payload["errors"][0]["code"], "user_action_required")
        self.assertEqual(client.created_models, [])
        self.assertIn("Choose a number", stderr.getvalue())

    def test_deploy_launch_rejects_malformed_resolution_candidate(self) -> None:
        client = IntegratedFakeClient()
        stdin = TTYStringIO("")
        stderr = StringIO()

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=({"candidates": [None]}, []),
            ),
        ):
            exit_code, payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "huggingface",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=client,
            )

        self.assertEqual(exit_code, int(ExitCode.ARGUMENT_ERROR))
        self.assertEqual(
            payload["errors"][0]["details"]["reason"],
            "invalid_candidate_shape",
        )
        self.assertEqual(client.created_models, [])

    def test_deploy_launch_rejects_zero_replicas_before_planning(self) -> None:
        client = IntegratedFakeClient()
        stdin = TTYStringIO("1\n1\n")
        stderr = StringIO()

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_resolution(), []),
            ),
        ):
            exit_code, payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "huggingface",
                    "--replicas",
                    "0",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=client,
            )

        self.assertEqual(exit_code, int(ExitCode.ARGUMENT_ERROR))
        self.assertEqual(payload["errors"][0]["details"]["replicas"], 0)
        self.assertEqual(client.created_models, [])

    def test_deploy_launch_refreshes_resource_plan_without_writes(self) -> None:
        client = IntegratedFakeClient()
        stdin = TTYStringIO("1\n2\n3\n")
        stderr = StringIO()
        blocked_payload = _build_expired_plan_payload()
        blocked_payload["expires_at"] = "2099-01-01T00:00:00Z"
        blocked_payload["status"] = "blocked"
        blocked_payload["blockers"] = [{"code": "blocked", "message": "blocked"}]
        blocked_payload["plan_hash"] = compute_plan_hash(blocked_payload)
        blocked_payload["plan_id"] = f"plan-{blocked_payload['plan_hash'][:12]}"
        plan = SimpleNamespace(to_dict=lambda: deepcopy(blocked_payload))

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_resolution(), []),
            ),
            patch(
                "gpustack_ctl.deploy.launch_deployment.prepare_deployment",
                side_effect=[(plan, []), (plan, [])],
            ) as prepare,
        ):
            exit_code, _payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "huggingface",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=client,
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        self.assertEqual(prepare.call_count, 2)
        self.assertEqual(client.created_models, [])
        self.assertIn("Request a new Server assessment", stderr.getvalue())

    def test_deploy_launch_catalog_replan_refreshes_one_identity_snapshot_per_plan(
        self,
    ) -> None:
        client = IntegratedFakeClient(
            catalog_model_sets=[{"id": 8, "name": "Qwen3-8B"}],
            catalog_specs={
                (8, 1): [
                    {
                        "source": "huggingface",
                        "huggingface_repo_id": "Qwen/Qwen3-8B",
                        "mode": "standard",
                        "backend": "vLLM",
                    }
                ]
            },
        )
        stdin = TTYStringIO("2\n3\n")

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", StringIO()),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_catalog_resolution(), []),
            ),
            patch(
                "gpustack_ctl.deploy.launch_deployment.fetch_model_metadata",
                return_value=_build_model_metadata(),
            ),
        ):
            exit_code, _ = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "catalog",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=client,
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        model_set_requests = [
            params
            for method, path, params in client.http_requests
            if method == "GET" and path == "/model-sets"
        ]
        self.assertEqual(
            model_set_requests,
            [
                {"page": 1, "perPage": 200},
                {"page": 1, "perPage": 200},
            ],
        )
        self.assertEqual(client.created_models, [])

    def test_deploy_launch_uses_json_with_terminal_stdin_and_captured_stdout(
        self,
    ) -> None:
        client = IntegratedFakeClient()
        stdin = TTYStringIO("1\n3\n")
        stderr = StringIO()
        stdout = StringIO()
        captured: dict[str, object] = {}

        with (
            patch("sys.stdout", stdout),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_resolution(), []),
            ),
            patch(
                "gpustack_ctl.deploy.launch_deployment.fetch_model_metadata",
                return_value=_build_model_metadata(),
            ),
            patch.dict(
                os.environ,
                {
                    "GPUSTACK_URL": "https://gpustack.example.com",
                    "GPUSTACK_API_KEY": "gsk-admin",
                },
                clear=True,
            ),
            patch(
                "gpustack_ctl.core.context.build_client",
                return_value=client,
            ),
            patch(
                "gpustack_ctl.cli.emit",
                side_effect=lambda payload, pretty=False: captured.update(
                    payload=payload, pretty=pretty
                ),
            ),
        ):
            exit_code = main(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "huggingface",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ]
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        self.assertFalse(captured["pretty"])

    def test_deploy_launch_explicit_json_keeps_machine_output_on_tty(self) -> None:
        client = IntegratedFakeClient()
        stdin = TTYStringIO("1\n3\n")
        stderr = StringIO()
        captured: dict[str, object] = {}

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_resolution(), []),
            ),
            patch(
                "gpustack_ctl.deploy.launch_deployment.fetch_model_metadata",
                return_value=_build_model_metadata(),
            ),
            patch.dict(
                os.environ,
                {
                    "GPUSTACK_URL": "https://gpustack.example.com",
                    "GPUSTACK_API_KEY": "gsk-admin",
                },
                clear=True,
            ),
            patch(
                "gpustack_ctl.core.context.build_client",
                return_value=client,
            ),
            patch(
                "gpustack_ctl.cli.emit",
                side_effect=lambda payload, pretty=False: captured.update(
                    payload=payload, pretty=pretty
                ),
            ),
        ):
            exit_code = main(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "huggingface",
                    "--output",
                    "json",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ]
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        self.assertFalse(captured["pretty"])

    def test_deploy_launch_input_eof_stops_before_apply(self) -> None:
        client = IntegratedFakeClient()
        stdin = TTYStringIO("1\n")
        stderr = StringIO()

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_resolution(), []),
            ),
            patch(
                "gpustack_ctl.deploy.launch_deployment.fetch_model_metadata",
                return_value=_build_model_metadata(),
            ),
        ):
            exit_code, payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "huggingface",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=client,
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        self.assertIn("input ended", payload["summary"])
        self.assertEqual(client.created_models, [])

    def test_deploy_launch_keyboard_interrupt_cancels_before_apply(self) -> None:
        client = IntegratedFakeClient()
        stdin = InterruptingTTY()
        stderr = StringIO()

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_resolution(), []),
            ),
        ):
            exit_code, payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "huggingface",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=client,
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        self.assertEqual(payload["errors"][0]["details"]["reason"], "cancelled")
        self.assertEqual(client.created_models, [])

    def test_deploy_launch_applies_confirmed_plan_and_stops_before_access_key(
        self,
    ) -> None:
        client = IntegratedFakeClient(deploy_wait_ready_after_gets=1)
        stdin = TTYStringIO("1\n2\n1\n")
        stderr = StringIO()
        metadata_fetches: list[str] = []

        def fetch_metadata(**kwargs: object) -> ModelMetadata:
            metadata_fetches.append(str(kwargs["model"]))
            return _build_model_metadata()

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_resolution(), []),
            ),
            patch(
                "gpustack_ctl.deploy.launch_deployment.fetch_model_metadata",
                side_effect=fetch_metadata,
            ),
        ):
            exit_code, payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "huggingface",
                    "--wait-interval",
                    "0.001",
                    "--progress",
                    "plain",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=client,
            )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["meta"]["command"], "gpustackctl deploy")
        self.assertEqual(metadata_fetches, [])
        self.assertEqual(len(client.created_models), 1)
        self.assertEqual(client.api_keys_data, [])
        self.assertTrue(payload["data"]["wait"]["completed"])
        self.assertNotIn("deployment_preference", payload["data"]["launch"])
        route_name = payload["data"]["route"]["name"]
        self.assertEqual(
            payload["data"]["next_steps"]["access_create"],
            f"gpustackctl access create --yes --route {route_name}",
        )
        transcript = stderr.getvalue()
        self.assertLess(
            transcript.index("Select model candidate"),
            transcript.index("Server-assessed deployment"),
        )
        self.assertIn("Exact reviewed specification:", transcript)
        self.assertIn("Choose an action:", transcript)
        self.assertIn("[deploy] starting", transcript)
        self.assertIn("[deploy] ready", transcript)
        self.assertIn("Create scoped access separately", transcript)

    def test_deploy_launch_worker_path_uses_server_assessment_and_confirmation(
        self,
    ) -> None:
        client = IntegratedFakeClient(deploy_wait_ready_after_gets=1)
        stderr = StringIO()
        with (
            patch(
                "gpustack_ctl.deploy.launch_deployment.sys.stdin", TTYStringIO("1\n1\n")
            ),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.fetch_model_metadata"
            ) as metadata,
        ):
            code, payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "/worker-only/models/demo",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                    "--wait-interval",
                    "0.001",
                ],
                client=client,
            )
        self.assertEqual(code, 0, payload)
        self.assertTrue(payload["data"]["wait"]["completed"])
        self.assertEqual(len(client.created_models), 1)
        self.assertIn("Server-assessed deployment", stderr.getvalue())
        self.assertIn("local_path", stderr.getvalue())
        self.assertNotIn("requires --confirm", stderr.getvalue())
        metadata.assert_not_called()

    def test_deploy_launch_reuses_exact_metadata_for_remote_id_query(self) -> None:
        client = IntegratedFakeClient(deploy_wait_ready_after_gets=1)
        stdin = TTYStringIO("1\n1\n")
        stderr = StringIO()
        metadata_fetches: list[str] = []

        def fetch_metadata(**kwargs: object) -> ModelMetadata:
            metadata_fetches.append(str(kwargs["model"]))
            return _build_model_metadata()

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.fetch_model_metadata",
                side_effect=fetch_metadata,
            ),
        ):
            exit_code, payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "Qwen/Qwen3-8B",
                    "--sources",
                    "huggingface",
                    "--wait-interval",
                    "0.001",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "vllm",
                ],
                client=client,
            )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(metadata_fetches, ["Qwen/Qwen3-8B"])

    def test_deploy_launch_catalog_review_shows_selected_spec_evidence(self) -> None:
        client = IntegratedFakeClient(
            catalog_model_sets=[{"id": 8, "name": "Qwen3-8B"}],
            catalog_specs={
                (8, 1): [
                    {
                        "source": "model_scope",
                        "model_scope_model_id": "Qwen/Qwen3-8B",
                        "mode": "throughput",
                        "quantization": "BF16",
                        "backend": "SGLang",
                        "backend_version": "0.5.9",
                        "backend_parameters": ["--max-model-len=32768"],
                        "speculative_config": {
                            "enabled": True,
                            "algorithm": "mtp",
                            "num_draft_tokens": 1,
                        },
                        "gpu_filters": {
                            "vendor": ["nvidia"],
                            "compute_capability": ">=8.9",
                        },
                    }
                ]
            },
        )
        stdin = TTYStringIO("3\n")
        stderr = StringIO()
        metadata_fetches: list[dict[str, object]] = []

        def fetch_metadata(**kwargs: object) -> ModelMetadata:
            metadata_fetches.append(dict(kwargs))
            return _build_modelscope_metadata()

        with (
            patch("gpustack_ctl.deploy.launch_deployment.sys.stdin", stdin),
            patch("gpustack_ctl.deploy.launch_deployment.sys.stderr", stderr),
            patch(
                "gpustack_ctl.deploy.launch_deployment.resolve_model_candidates",
                return_value=(_launch_catalog_resolution(), []),
            ),
            patch(
                "gpustack_ctl.deploy.launch_deployment.fetch_model_metadata",
                side_effect=fetch_metadata,
            ),
        ):
            exit_code, payload = invoke_cli(
                [
                    "deploy",
                    "--model",
                    "qwen3 8b",
                    "--sources",
                    "catalog",
                    "--cluster-id",
                    "1",
                    "--backend",
                    "sglang",
                ],
                client=client,
            )

        self.assertEqual(exit_code, int(ExitCode.USER_ACTION_REQUIRED))
        self.assertIn("cancelled", payload["summary"])
        self.assertEqual(metadata_fetches, [])
        review = stderr.getvalue()
        self.assertIn("Exact reviewed specification:", review)
        self.assertIn("source: model_scope", review)
        self.assertIn("model_scope_model_id: Qwen/Qwen3-8B", review)
        self.assertIn("backend: SGLang", review)
        self.assertIn("backend_version: 0.5.9", review)
        self.assertIn("--max-model-len=32768", review)
        self.assertIn("evaluation_only_placement", review)
        self.assertEqual(client.created_models, [])

    def test_deploy_apply_times_out_when_route_readiness_cannot_be_observed(
        self,
    ) -> None:
        client = IntegratedFakeClient(
            deploy_wait_ready_after_gets=1,
            expose_route_targets=False,
            expose_route_summary=False,
        )

        plan_exit, plan_payload = invoke_cli(
            [
                "deploy",
                "plan",
                "--source",
                "huggingface",
                "--model",
                "Qwen/Qwen3-8B",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
            client=client,
            metadata=_build_model_metadata(),
        )
        self.assertEqual(plan_exit, 0)
        plan_payload["data"]["plan_hash"] = compute_plan_hash(plan_payload["data"])
        plan_payload["data"]["plan_id"] = (
            f"plan-{plan_payload['data']['plan_hash'][:12]}"
        )

        apply_exit, apply_payload = invoke_cli(
            [
                "deploy",
                "apply",
                "--wait",
                "--wait-timeout",
                "0.1",
                "--wait-interval",
                "0.001",
                "--plan-json",
                json.dumps(plan_payload["data"]),
                "--confirm",
            ],
            client=client,
        )

        self.assertEqual(apply_exit, 6)
        self.assertFalse(apply_payload["ok"])
        self.assertEqual(apply_payload["errors"][0]["code"], "wait_timeout")
        details = apply_payload["errors"][0]["details"]
        self.assertFalse(details["wait"]["completed"])
        self.assertTrue(details["wait"]["model_ready"])
        self.assertFalse(details["wait"]["route_lookup_observed"])
        self.assertIsNone(details["wait"]["route_ready"])
        self.assertEqual(
            details["progress"][-2]["phase"], "runtime_readiness_not_reported"
        )
        self.assertEqual(details["progress"][-1]["phase"], "timeout")

    def test_deploy_plan_catalog_success_payload_contract(self) -> None:
        client = IntegratedFakeClient(
            catalog_model_sets=[{"id": 8, "name": "Qwen3-8B"}],
            catalog_specs={
                (8, 1): [
                    {
                        "source": "model_scope",
                        "model_scope_model_id": "Qwen/Qwen3-8B",
                        "mode": "standard",
                        "quantization": "BF16",
                        "backend": "vLLM",
                        "backend_parameters": ["--max-model-len=32768"],
                    }
                ]
            },
        )

        exit_code, payload = invoke_cli(
            [
                "deploy",
                "plan",
                "--source",
                "catalog",
                "--model-set-id",
                "8",
                "--model-set-name",
                "Qwen3-8B",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
            client=client,
            metadata=_build_modelscope_metadata(),
        )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(
            payload["summary"],
            "Generated Server-assessed deployment plan for Qwen3-8B.",
        )
        self.assertEqual(payload["data"]["requested"]["source"], "catalog")
        self.assertEqual(payload["data"]["plan_version"], 1)
        self.assertEqual(payload["data"]["requested"]["model_set_id"], 8)
        self.assertEqual(payload["data"]["requested"]["model_set_name"], "Qwen3-8B")
        self.assertEqual(
            payload["data"]["reviewed_spec"]["model_scope_model_id"], "Qwen/Qwen3-8B"
        )
        self.assertEqual(
            payload["data"]["evaluation"]["request"]["model_specs"][0]["source"],
            "model_scope",
        )
        self.assertNotIn("model_metadata", payload["data"])
        self.assertEqual(
            payload["data"]["plan_hash"],
            compute_plan_hash(payload["data"]),
        )
        changed = deepcopy(payload["data"])
        changed["reviewed_spec"]["replicas"] = 2
        self.assertNotEqual(
            payload["data"]["plan_hash"],
            compute_plan_hash(changed),
        )
        changed = deepcopy(payload["data"])
        changed["evaluation"]["result"]["compatible"] = False
        self.assertNotEqual(
            payload["data"]["plan_hash"],
            compute_plan_hash(changed),
        )
        self.assertEqual(payload["errors"], [])

    def test_deploy_plan_catalog_candidate_binds_current_model_set_name(self) -> None:
        client = IntegratedFakeClient(
            catalog_model_sets=[{"id": 2, "name": "Qwen3-8B"}],
            catalog_specs={
                (2, 1): [
                    {
                        "source": "huggingface",
                        "huggingface_repo_id": "Qwen/Qwen3-8B",
                        "mode": "standard",
                        "backend": "vLLM",
                    }
                ]
            },
        )

        exit_code, payload = invoke_cli(
            [
                "deploy",
                "plan",
                "--candidate-id",
                "catalog:2",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
            client=client,
            metadata=_build_model_metadata(),
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["data"]["requested"]["model_set_id"], 2)
        self.assertEqual(payload["data"]["requested"]["model_set_name"], "Qwen3-8B")
        self.assertEqual(
            [
                params
                for method, path, params in client.http_requests
                if method == "GET" and path == "/model-sets"
            ],
            [{"page": 1, "perPage": 200}],
        )
        self.assertEqual(client.created_models, [])

    def test_deploy_plan_catalog_mismatch_rejects_before_assessment(self) -> None:
        client = IntegratedFakeClient(
            catalog_model_sets=[{"id": 8, "name": "OtherModel"}],
        )

        exit_code, payload = invoke_cli(
            [
                "deploy",
                "plan",
                "--source",
                "catalog",
                "--model-set-id",
                "8",
                "--model-set-name",
                "Qwen3-8B",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
            client=client,
        )

        self.assertEqual(exit_code, int(ExitCode.ARGUMENT_ERROR))
        self.assertFalse(payload["ok"])
        self.assertEqual(
            payload["errors"][0]["details"]["reason"], "catalog_model_set_mismatch"
        )

    def test_deploy_plan_explicit_missing_catalog_id_rejects_before_assessment(
        self,
    ) -> None:
        exit_code, payload = invoke_cli(
            [
                "deploy",
                "plan",
                "--source",
                "catalog",
                "--model-set-id",
                "8",
                "--model-set-name",
                "Qwen3-8B",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
            client=IntegratedFakeClient(),
        )

        self.assertEqual(exit_code, int(ExitCode.ARGUMENT_ERROR))
        self.assertFalse(payload["ok"])
        self.assertEqual(
            payload["errors"][0]["details"]["reason"], "catalog_model_set_not_found"
        )

    def test_deploy_plan_catalog_candidate_requires_current_identity(self) -> None:
        exit_code, payload = invoke_cli(
            [
                "deploy",
                "plan",
                "--candidate-id",
                "catalog:2",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
            client=IntegratedFakeClient(),
        )

        self.assertEqual(exit_code, int(ExitCode.ARGUMENT_ERROR))
        self.assertEqual(payload["errors"][0]["code"], "validation_error")
        self.assertEqual(payload["errors"][0]["details"]["model_set_id"], 2)

    def test_models_resolve_success_payload_contract(self) -> None:
        client = IntegratedFakeClient(
            catalog_model_sets=[
                {"id": 2, "name": "Qwen3-8B"},
                {"id": 3, "name": "Qwen3-14B"},
            ],
        )

        exit_code, payload = invoke_cli(
            ["models", "resolve", "Qwen3-8B"],
            client=client,
        )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(
            payload["summary"], "Resolved 1 model candidate(s) for Qwen3-8B."
        )
        self.assertEqual(payload["meta"]["command"], "gpustackctl models resolve")
        self.assertEqual(payload["data"]["query"], "Qwen3-8B")
        self.assertEqual(
            payload["data"]["sources"], ["catalog", "huggingface", "modelscope"]
        )
        self.assertEqual(payload["data"]["recommended_candidate_id"], "catalog:2")
        self.assertEqual(payload["data"]["candidates"][0]["source"], "catalog")
        self.assertEqual(payload["data"]["candidates"][0]["model_set_id"], 2)
        self.assertEqual(payload["errors"], [])
        self.assertEqual(payload["warnings"], [])

    def test_models_resolve_remote_only_does_not_require_gpu_stack_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch(
                "gpustack_ctl.models.model_resolution.fetch_huggingface_metadata",
                return_value=_build_model_metadata(),
            ):
                exit_code, payload = invoke_cli(
                    [
                        "models",
                        "resolve",
                        "Qwen/Qwen3-8B",
                        "--sources",
                        "huggingface",
                    ],
                    client=IntegratedFakeClient(),
                    env={"XDG_CONFIG_HOME": tmpdir},
                    clear_env=True,
                )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(
            payload["data"]["candidates"][0]["candidate_id"],
            "huggingface:Qwen/Qwen3-8B",
        )

    def test_models_inspect_success_payload_excludes_raw_upstream_data(self) -> None:
        exit_code, payload = invoke_cli(
            [
                "models",
                "inspect",
                "--candidate-id",
                "huggingface:Qwen/Qwen3-8B",
            ],
            client=IntegratedFakeClient(),
            metadata=_build_model_metadata(),
        )

        self.assertEqual(exit_code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["meta"]["command"], "gpustackctl models inspect")
        self.assertEqual(payload["data"]["candidate_id"], "huggingface:Qwen/Qwen3-8B")
        self.assertEqual(payload["data"]["reference_kind"], "model")
        self.assertNotIn("raw", payload["data"])

    def test_models_inspect_can_include_a_redacted_source_response(self) -> None:
        metadata = _build_model_metadata()
        metadata.raw = {
            "id": "Qwen/Qwen3-8B",
            "new_upstream_field": {"value": 1},
            "api_key": "not-for-output",
        }
        exit_code, payload = invoke_cli(
            [
                "models",
                "inspect",
                "--candidate-id",
                "huggingface:Qwen/Qwen3-8B",
                "--include-source-response",
            ],
            client=IntegratedFakeClient(),
            metadata=metadata,
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(
            payload["data"]["source_response"]["new_upstream_field"], {"value": 1}
        )
        self.assertNotIn("api_key", payload["data"]["source_response"])

    def test_models_inspect_rejects_source_response_for_local_path(self) -> None:
        exit_code, payload = invoke_cli(
            [
                "models",
                "inspect",
                "--local-path",
                "/models/Qwen3-8B",
                "--include-source-response",
            ],
            client=IntegratedFakeClient(),
            metadata=_build_model_metadata(),
        )

        self.assertEqual(exit_code, 2)
        self.assertEqual(payload["errors"][0]["code"], "validation_error")
        self.assertEqual(payload["errors"][0]["details"]["source"], "local_path")

    def test_models_inspect_remote_and_local_path_are_read_only_without_gpu_stack_config(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = {"XDG_CONFIG_HOME": tmpdir}
            remote_exit, remote_payload = invoke_cli(
                [
                    "models",
                    "inspect",
                    "--candidate-id",
                    "huggingface:Qwen/Qwen3-8B",
                ],
                client=IntegratedFakeClient(),
                metadata=_build_model_metadata(),
                env=env,
                clear_env=True,
            )
            local_exit, local_payload = invoke_cli(
                [
                    "models",
                    "inspect",
                    "--local-path",
                    "/models/Qwen3-8B",
                ],
                client=IntegratedFakeClient(),
                metadata=_build_model_metadata(),
                env=env,
                clear_env=True,
            )

        self.assertEqual(remote_exit, 0)
        self.assertTrue(remote_payload["ok"])
        self.assertEqual(local_exit, 0)
        self.assertTrue(local_payload["ok"])
        self.assertEqual(local_payload["data"]["reference_kind"], "local_path")

    def test_deploy_apply_expired_plan_returns_standard_error_payload(self) -> None:
        expired_plan = _build_expired_plan_payload()

        exit_code, payload = invoke_cli(
            ["deploy", "apply", "--plan-json", json.dumps(expired_plan), "--confirm"],
            client=IntegratedFakeClient(),
        )

        self.assertEqual(exit_code, int(ExitCode.PLAN_INVALID))
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["errors"][0]["code"], "plan_expired")
        self.assertEqual(
            payload["summary"],
            "Deployment plan has expired and must be regenerated.",
        )
        self.assertEqual(payload["meta"]["command"], "gpustackctl deploy apply")

        self.assertEqual(payload["meta"]["output"], "json")

    def test_deploy_apply_reads_plan_before_config_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_plan = str(Path(temp_dir) / "missing-plan.json")
            exit_code, payload = invoke_cli(
                ["deploy", "apply", "--plan-file", missing_plan, "--confirm"],
                client=IntegratedFakeClient(),
                env={"GPUSTACK_TEST_SENTINEL": "1"},
                clear_env=True,
            )

        self.assertEqual(exit_code, int(ExitCode.ARGUMENT_ERROR))
        self.assertEqual(payload["errors"][0]["code"], "argument_error")
        self.assertEqual(payload["errors"][0]["details"]["path"], missing_plan)

    def test_deploy_apply_rejects_unsupported_plan_version_payload(self) -> None:
        plan = _build_expired_plan_payload()
        plan["expires_at"] = "2099-01-01T00:00:00Z"
        plan["plan_version"] = 4
        plan["plan_hash"] = compute_plan_hash(plan)
        plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"

        exit_code, payload = invoke_cli(
            ["deploy", "apply", "--plan-json", json.dumps(plan), "--confirm"],
            client=IntegratedFakeClient(),
        )

        self.assertEqual(exit_code, int(ExitCode.PLAN_INVALID))
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["errors"][0]["code"], "plan_invalid")
        self.assertEqual(
            payload["errors"][0]["details"]["reason"],
            "unsupported_plan_version",
        )
        self.assertEqual(
            payload["summary"],
            "Deployment plan version is unsupported; regenerate the plan with gpustackctl deploy plan.",
        )

    def test_configure_and_config_commands_manage_profiles_without_revealing_key(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = {"XDG_CONFIG_HOME": tmpdir}

            configure_exit, configure_payload = invoke_cli(
                [
                    "configure",
                    "--profile",
                    "dev",
                    "--url",
                    "https://gpustack.example.com",
                    "--api-key",
                    "gsk-secret",
                    "--organization-id",
                    "42",
                ],
                client=IntegratedFakeClient(),
                env=env,
                clear_env=True,
            )

            self.assertEqual(configure_exit, 0)
            self.assertTrue(configure_payload["ok"])
            self.assertEqual(configure_payload["data"]["profile"], "dev")
            self.assertTrue(configure_payload["data"]["values"]["api_key_set"])
            config_file = Path(configure_payload["data"]["config_file"])
            self.assertTrue(config_file.exists())

            list_exit, list_payload = invoke_cli(
                ["config", "list"],
                client=IntegratedFakeClient(),
                env=env,
                clear_env=True,
            )
            self.assertEqual(list_exit, 0)
            self.assertEqual(list_payload["data"]["profiles"][0]["name"], "dev")
            self.assertNotIn("gsk-secret", json.dumps(list_payload))

            get_exit, get_payload = invoke_cli(
                ["config", "get", "--profile", "dev"],
                client=IntegratedFakeClient(),
                env=env,
                clear_env=True,
            )
            self.assertEqual(get_exit, 0)
            self.assertEqual(get_payload["data"]["values"]["organization_id"], "42")
            self.assertTrue(get_payload["data"]["values"]["api_key_set"])
            self.assertNotIn("gsk-secret", json.dumps(get_payload))

            override_exit, override_payload = invoke_cli(
                [
                    "--organization-id",
                    "99",
                    "config",
                    "get",
                    "--profile",
                    "dev",
                ],
                client=IntegratedFakeClient(),
                env=env,
                clear_env=True,
            )
            self.assertEqual(override_exit, 0)
            self.assertEqual(
                override_payload["data"]["values"]["organization_id"], "99"
            )
            self.assertNotIn("gsk-secret", json.dumps(override_payload))

    def test_configure_non_tty_requires_flags_without_prompting(self) -> None:
        with (
            patch("sys.stdin", StringIO()),
            patch("builtins.input") as prompt,
            patch("getpass.getpass") as secret_prompt,
        ):
            exit_code, payload = invoke_cli(
                ["configure", "--profile", "dev"],
                client=IntegratedFakeClient(),
                env={"GPUSTACK_TEST_SENTINEL": "1"},
                clear_env=True,
            )

        self.assertEqual(exit_code, int(ExitCode.ARGUMENT_ERROR))
        self.assertEqual(payload["errors"][0]["code"], "argument_error")
        self.assertEqual(
            payload["errors"][0]["details"]["missing"],
            ["--url", "--api-key"],
        )
        prompt.assert_not_called()
        secret_prompt.assert_not_called()


def invoke_cli(
    args: list[str],
    *,
    client: IntegratedFakeClient,
    metadata: ModelMetadata | None = None,
    env: dict[str, str] | None = None,
    clear_env: bool = False,
) -> tuple[int, dict]:
    captured: dict[str, object] = {}
    env_payload = env or {
        "GPUSTACK_URL": "https://gpustack.example.com",
        "GPUSTACK_API_KEY": "gsk-admin",
    }
    patches = [
        patch.dict(os.environ, env_payload, clear=clear_env),
        patch("gpustack_ctl.core.context.build_client", return_value=client),
        patch(
            "gpustack_ctl.cli.emit",
            side_effect=lambda payload, pretty=False: captured.update(
                payload=payload, pretty=pretty
            ),
        ),
    ]
    if metadata is not None:
        patches.extend(
            [
                patch(
                    "gpustack_ctl.models.model_inspection.fetch_model_metadata",
                    return_value=metadata,
                ),
                patch(
                    "gpustack_ctl.deploy.launch_deployment.fetch_model_metadata",
                    return_value=metadata,
                ),
            ]
        )

    with ExitStack() as stack:
        for item in patches:
            stack.enter_context(item)
        exit_code = main(args)

    payload = captured.get("payload")
    if not isinstance(payload, dict):
        raise AssertionError("CLI invocation did not capture a payload.")
    return exit_code, payload


class IntegratedFakeClient:
    def __init__(
        self,
        *,
        catalog_model_sets: list[dict] | None = None,
        catalog_specs: dict[tuple[int, int | None], list[dict]] | None = None,
        deploy_wait_ready_after_gets: int | None = None,
        deploy_wait_route_after_lists: int | None = None,
        expose_route_targets: bool = True,
        expose_route_summary: bool = True,
        initial_models: list[dict] | None = None,
        model_instances: list[dict] | None = None,
    ) -> None:
        self.created_models: list[dict] = deepcopy(initial_models or [])
        self.route_targets_data: list[dict] = []
        self.routes_data: list[dict] = []
        self.api_keys_data: list[dict] = []
        self.catalog_model_sets = deepcopy(catalog_model_sets or [])
        self.catalog_specs = deepcopy(catalog_specs or {})
        self.http_requests: list[tuple[str, str, dict]] = []
        self.deploy_wait_ready_after_gets = deploy_wait_ready_after_gets
        self.deploy_wait_route_after_lists = deploy_wait_route_after_lists
        self.expose_route_targets = expose_route_targets
        self.expose_route_summary = expose_route_summary
        self.route_access_payload = {
            "access_policy": "org",
            "items": [{"id": 88, "username": "alex", "full_name": "Alex"}],
        }
        self.cluster_payload = {
            "items": [
                {
                    "id": 1,
                    "name": "prod",
                    "state": "ready",
                    "provider": "Docker",
                }
            ],
            "pagination": {"totalPage": 1, "total": 1},
        }
        self.openapi_document = {
            "paths": {
                "/v2/models/{id}": {
                    "put": {
                        "requestBody": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "properties": {
                                            "future_setting": {"type": "boolean"}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        self.models = IntegratedFakeModelsClient(self)
        self.model_instances = StaticListClient(model_instances or [])
        if expose_route_targets:
            self.model_route_targets = IntegratedFakeRouteTargetsClient(self)
        self.workers = StaticListClient(_build_workers())
        self.inference_backends = StaticListClient(_build_backends())
        self.http = IntegratedFakeHTTPXClient(self)
        self.http_client = IntegratedFakeHTTPClient(self.http)


class IntegratedFakeModelsClient:
    def __init__(self, owner: IntegratedFakeClient) -> None:
        self.owner = owner
        self.get_counts: dict[int, int] = {}
        self.last_update_payload: dict | None = None

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        items = deepcopy(self.owner.created_models)
        params = params or {}
        search = params.get("search")
        if isinstance(search, str) and search:
            items = [item for item in items if search.lower() in item["name"].lower()]
        state = params.get("state")
        if state:
            items = [item for item in items if item.get("state") == state]
        cluster_id = params.get("cluster_id")
        if cluster_id is not None:
            items = [
                item for item in items if item.get("cluster_id") == int(cluster_id)
            ]
        backend = params.get("backend")
        if backend:
            items = [item for item in items if item.get("backend") == backend]
        return {"items": items, "pagination": {"totalPage": 1, "total": len(items)}}

    def get(self, item_id: int, use_cache: bool = False) -> dict:
        for item in self.owner.created_models:
            if item["id"] == item_id:
                count = self.get_counts.get(item_id, 0) + 1
                self.get_counts[item_id] = count
                ready_after_gets = self.owner.deploy_wait_ready_after_gets
                if ready_after_gets is not None and count >= ready_after_gets:
                    item["ready_replicas"] = item["replicas"]
                    item["updated_at"] = "2026-05-18T10:00:01Z"
                return deepcopy(item)
        raise AssertionError(item_id)

    def create(self, payload: object) -> dict:
        content = json.loads(payload.model_dump_json())
        model_id = 100 + len(self.owner.created_models)
        model_name = content["name"]
        created = {
            **content,
            "id": model_id,
            "name": model_name,
            "source": content["source"],
            "cluster_id": content["cluster_id"],
            "replicas": content["replicas"],
            "ready_replicas": 0,
            "backend": content["backend"],
            "created_at": "2026-05-18T10:00:00Z",
            "updated_at": "2026-05-18T10:00:00Z",
        }
        route_name = model_name
        route_id = 300 + len(self.owner.routes_data) + 1
        self.owner.created_models.append(created)
        self.owner.route_targets_data.append(
            {
                "id": 500 + len(self.owner.route_targets_data) + 1,
                "name": f"{model_name}-deployment",
                "route_id": route_id,
                "route_name": route_name,
                "model_id": model_id,
                "weight": 100,
                "state": "active",
                "fallback_status_codes": None,
            }
        )
        self.owner.routes_data.append(
            {
                "id": route_id,
                "name": route_name,
                "effective_name": f"team-a/{route_name}",
                "targets": 1,
                "ready_targets": 1,
                "access_policy": "org",
                "owner_principal_id": 9,
            }
        )
        return deepcopy(created)

    def update(self, item_id: int, payload: object) -> dict:
        content = json.loads(payload.model_dump_json())
        self.last_update_payload = deepcopy(content)
        for item in self.owner.created_models:
            if item["id"] == item_id:
                item.update(content)
                return deepcopy(item)
        raise AssertionError(item_id)


class IntegratedFakeRouteTargetsClient:
    def __init__(self, owner: IntegratedFakeClient) -> None:
        self.owner = owner
        self.list_calls = 0

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        self.list_calls += 1
        items = deepcopy(self.owner.route_targets_data)
        ready_after_lists = self.owner.deploy_wait_route_after_lists
        if ready_after_lists is not None and self.list_calls < ready_after_lists:
            items = []
        if params and params.get("model_id") is not None:
            items = [item for item in items if item["model_id"] == params["model_id"]]
        if params and params.get("route_name") is not None:
            items = [
                item for item in items if item["route_name"] == params["route_name"]
            ]
        return {"items": items, "pagination": {"totalPage": 1, "total": len(items)}}


class StaticListClient:
    def __init__(self, items: list[dict]) -> None:
        self._items = deepcopy(items)

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        return {
            "items": deepcopy(self._items),
            "pagination": {"totalPage": 1, "total": len(self._items)},
        }


class IntegratedFakeHTTPClient:
    def __init__(self, client: IntegratedFakeHTTPXClient) -> None:
        self._client = client

    def get_httpx_client(self) -> IntegratedFakeHTTPXClient:
        return self._client


class IntegratedFakeHTTPXClient:
    def stream(self, method, url, **kwargs):
        if method == "GET":
            return nullcontext(self.get(str(url), params=kwargs.get("params")))
        self.owner.http_requests.append((method, str(url), {}))
        return evaluation_stream(method, url, **kwargs)

    def __init__(self, owner: IntegratedFakeClient) -> None:
        self.owner = owner

    def get(self, path: str, params: dict | None = None) -> FakeHTTPResponse:
        return self.request("GET", path, params=params or {})

    def request(self, method: str, path: str, **kwargs: object) -> FakeHTTPResponse:
        normalized_path = urlsplit(path).path if "://" in path else path
        self.owner.http_requests.append(
            (method, normalized_path, deepcopy(kwargs.get("params") or {}))
        )
        if method == "GET":
            params = kwargs.get("params") or {}
            if normalized_path == "/v2/inference-backends":
                return FakeHTTPResponse(
                    self.owner.inference_backends.list(params=params, use_cache=False)
                )
            if normalized_path == "/v2/api-keys":
                items = [
                    {key: value for key, value in item.items() if key != "value"}
                    for item in self.owner.api_keys_data
                ]
                return FakeHTTPResponse(
                    {
                        "items": items,
                        "pagination": {"totalPage": 1, "total": len(items)},
                    }
                )
            if normalized_path == "/v2/models":
                items = deepcopy(self.owner.created_models)
                search = params.get("search")
                if isinstance(search, str) and search:
                    items = [
                        item for item in items if search.lower() in item["name"].lower()
                    ]
                state = params.get("state")
                if state:
                    items = [item for item in items if item.get("state") == state]
                cluster_id = params.get("cluster_id")
                if cluster_id is not None:
                    items = [
                        item
                        for item in items
                        if item.get("cluster_id") == int(cluster_id)
                    ]
                backend = params.get("backend")
                if backend:
                    items = [item for item in items if item.get("backend") == backend]
                return FakeHTTPResponse(
                    {
                        "items": items,
                        "pagination": {"totalPage": 1, "total": len(items)},
                    }
                )
            if normalized_path in {"/clusters", "/v2/clusters"}:
                return FakeHTTPResponse(self.owner.cluster_payload)
            if normalized_path == "/openapi.json":
                return FakeHTTPResponse(self.owner.openapi_document)
            if normalized_path == "/model-sets":
                search = str(params.get("search") or "").lower()
                items = deepcopy(self.owner.catalog_model_sets)
                if search:
                    items = [
                        item
                        for item in items
                        if search in str(item.get("name", "")).lower()
                    ]
                return FakeHTTPResponse(
                    {
                        "items": items,
                        "pagination": {"totalPage": 1, "total": len(items)},
                    }
                )
            if normalized_path.startswith("/model-sets/") and normalized_path.endswith(
                "/specs"
            ):
                model_set_id = int(normalized_path.split("/")[2])
                cluster_id = params.get("cluster_id")
                cluster_key = cluster_id if isinstance(cluster_id, int) else None
                items = deepcopy(
                    self.owner.catalog_specs.get((model_set_id, cluster_key), [])
                )
                return FakeHTTPResponse(
                    {
                        "items": items,
                        "pagination": {"totalPage": 1, "total": len(items)},
                    }
                )
            if normalized_path == "/v2/model-routes":
                if not self.owner.expose_route_summary:
                    return FakeHTTPResponse(
                        {"items": [], "pagination": {"totalPage": 0, "total": 0}}
                    )
                route_name = params.get("name")
                items = [
                    item
                    for item in self.owner.routes_data
                    if item["name"] == route_name
                ]
                return FakeHTTPResponse(
                    {
                        "items": items,
                        "pagination": {"totalPage": 1, "total": len(items)},
                    }
                )
            if normalized_path == "/v2/model-instances":
                return FakeHTTPResponse(
                    self.owner.model_instances.list(params=params, use_cache=False)
                )
            if normalized_path == "/v2/model-route-targets":
                if not self.owner.expose_route_targets:
                    return FakeHTTPResponse({"detail": "Not Found"}, status_code=404)
                route_name = params.get("route_name")
                route_id = params.get("route_id")
                model_id = params.get("model_id")
                items = deepcopy(self.owner.route_targets_data)
                if isinstance(route_name, str) and route_name:
                    items = [item for item in items if item["route_name"] == route_name]
                if route_id is not None:
                    items = [
                        item for item in items if item["route_id"] == int(route_id)
                    ]
                if model_id is not None:
                    items = [
                        item for item in items if item["model_id"] == int(model_id)
                    ]
                return FakeHTTPResponse(
                    {
                        "items": items,
                        "pagination": {"totalPage": 1, "total": len(items)},
                    }
                )
            if normalized_path.startswith("/v2/models/"):
                model_id = int(normalized_path.rsplit("/", 1)[-1])
                try:
                    return FakeHTTPResponse(
                        self.owner.models.get(model_id, use_cache=False)
                    )
                except AssertionError:
                    return FakeHTTPResponse({"detail": "Not Found"}, status_code=404)
            if normalized_path == "/model-route-targets":
                return FakeHTTPResponse({"detail": "Not Found"}, status_code=404)
            if normalized_path.startswith(
                "/v2/model-routes/"
            ) and normalized_path.endswith("/access"):
                return FakeHTTPResponse(self.owner.route_access_payload)
            if normalized_path.endswith("/v1/models"):
                data = [
                    {
                        "id": f"team-a/{route['name']}",
                        "object": "model",
                    }
                    for route in self.owner.routes_data
                ]
                return FakeHTTPResponse({"object": "list", "data": data})
            raise AssertionError(path)

        if method == "PUT":
            if normalized_path.startswith("/v2/models/"):
                content = kwargs.get("content")
                if not isinstance(content, str):
                    raise AssertionError("PUT content missing")
                payload = json.loads(content)
                model_id = int(normalized_path.rsplit("/", 1)[-1])
                self.owner.models.last_update_payload = deepcopy(payload)
                for item in self.owner.created_models:
                    if item["id"] == model_id:
                        item.update(payload)
                        return FakeHTTPResponse(item)
                return FakeHTTPResponse({"detail": "Not Found"}, status_code=404)
            if not normalized_path.startswith("/v2/model-routes/"):
                raise AssertionError(path)
            content = kwargs.get("content")
            if not isinstance(content, str):
                raise AssertionError("PUT content missing")
            payload = json.loads(content)
            route_id = int(normalized_path.rsplit("/", 1)[-1])
            route_name = payload["name"]
            for route in self.owner.routes_data:
                if route["id"] == route_id:
                    route["name"] = route_name
                    route["effective_name"] = f"team-a/{route_name}"
            for target in self.owner.route_targets_data:
                if target["route_id"] == route_id:
                    target["route_name"] = route_name
            return FakeHTTPResponse({"id": route_id, "name": route_name})

        if method == "POST":
            if normalized_path != "/v2/api-keys":
                raise AssertionError(path)
            content = kwargs.get("content")
            if not isinstance(content, str):
                raise AssertionError("POST content missing")
            payload = json.loads(content)
            api_key = {
                "id": 700 + len(self.owner.api_keys_data) + 1,
                "name": payload["name"],
                "description": payload.get("description"),
                "value": f"gsk_access_{len(self.owner.api_keys_data) + 1}",
                "masked_value": "gsk_****",
                "scope": payload["scope"],
                "allowed_model_names": payload["allowed_model_names"],
                "created_at": "2026-05-18T10:00:00Z",
                "updated_at": "2026-05-18T10:00:00Z",
                "expires_at": None,
            }
            self.owner.api_keys_data.append(api_key)
            return FakeHTTPResponse(api_key)

        if method == "DELETE":
            if not normalized_path.startswith("/v2/api-keys/"):
                raise AssertionError(path)
            key_id = int(normalized_path.rsplit("/", 1)[-1])
            self.owner.api_keys_data = [
                item for item in self.owner.api_keys_data if item["id"] != key_id
            ]
            return FakeHTTPResponse({})

        raise AssertionError(method)


class FakeHTTPResponse:
    def __init__(self, payload: dict, *, status_code: int = 200) -> None:
        self.status_code = status_code
        self._payload = deepcopy(payload)
        self.text = json.dumps(payload)
        self.headers: dict[str, str] = {}
        self.content = self.text.encode("utf-8")

    def iter_bytes(self):
        return iter([self.content])

    def json(self) -> dict:
        return deepcopy(self._payload)


class TTYStringIO(StringIO):
    def isatty(self) -> bool:
        return True


class InterruptingTTY(TTYStringIO):
    def readline(self, *args: object, **kwargs: object) -> str:
        raise KeyboardInterrupt


def _build_model_metadata() -> ModelMetadata:
    return ModelMetadata(
        source="huggingface",
        model_id="Qwen/Qwen3-8B",
        canonical_model_id="Qwen/Qwen3-8B",
        revision="main",
        private=False,
        gated=False,
        license="apache-2.0",
        pipeline_tag="text-generation",
        tasks=["text-generation"],
        architectures=["Qwen3ForCausalLM"],
        model_types=["qwen3"],
        libraries=["transformers"],
        backend_candidates=["vllm"],
        tensor_types=["BF16"],
        quantizations=[],
        context_window=32768,
        file_count=8,
        download_count=1000,
        like_count=100,
        tags=["text-generation"],
        warnings=[],
        raw={},
    )


def _build_modelscope_metadata() -> ModelMetadata:
    return ModelMetadata(
        source="modelscope",
        model_id="Qwen/Qwen3-8B",
        canonical_model_id="Qwen/Qwen3-8B",
        revision="catalog-resolved-sha",
        private=None,
        gated=None,
        license="apache-2.0",
        pipeline_tag="text-generation",
        source_url="https://modelscope.cn/models/Qwen/Qwen3-8B",
        parameter_count=8_000_000_000,
        weight_bytes=16_000_000_000,
        dtypes=["BF16"],
        tasks=["text-generation"],
        architectures=["Qwen3ForCausalLM"],
        model_types=["qwen3"],
        libraries=["transformers"],
        backend_candidates=["vllm", "sglang"],
        tensor_types=["BF16"],
        quantizations=[],
        context_window=32768,
        file_count=8,
        download_count=1000,
        like_count=100,
        tags=["text-generation"],
        warnings=[],
        raw={"upstream": "excluded"},
    )


def _launch_resolution() -> dict:
    return {
        "query": "qwen3 8b",
        "sources": ["huggingface"],
        "recommended_candidate_id": None,
        "candidates": [
            {
                "candidate_id": "huggingface:Qwen/Qwen3-8B",
                "source": "huggingface",
                "display_name": "Qwen/Qwen3-8B",
                "confidence": "medium",
                "reason": "remote_search_token_match",
            }
        ],
    }


def _launch_catalog_resolution() -> dict:
    return {
        "query": "qwen3 8b",
        "sources": ["catalog"],
        "recommended_candidate_id": "catalog:8",
        "candidates": [
            {
                "candidate_id": "catalog:8",
                "source": "catalog",
                "display_name": "Qwen3-8B",
                "confidence": "high",
                "reason": "catalog_model_set_match",
            }
        ],
    }


def _plan_without_identity(plan: dict) -> dict:
    payload = deepcopy(plan)
    for field in ("created_at", "expires_at", "plan_hash", "plan_id"):
        payload.pop(field, None)
    payload.get("evaluation", {}).pop("freshness", None)
    return payload


def _build_expired_plan_payload() -> dict:
    from tests.unit.test_deploy_apply import _build_plan

    payload = _build_plan(expires_at="2020-01-01T00:00:00Z")
    payload["environment"]["url"] = "https://gpustack.example.com"
    payload["evaluation"]["context"]["server_url"] = "https://gpustack.example.com"
    payload["plan_hash"] = compute_plan_hash(payload)
    payload["plan_id"] = f"plan-{payload['plan_hash'][:12]}"
    return payload


if __name__ == "__main__":
    unittest.main()
