from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as tmpdir:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC)
        env["XDG_CONFIG_HOME"] = tmpdir
        env.pop("GPUSTACK_URL", None)
        env.pop("GPUSTACK_API_KEY", None)
        env.pop("GPUSTACK_ORGANIZATION_ID", None)
        return subprocess.run(
            [sys.executable, "-m", "gpustack_ctl", *args],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )


class CLIHelpTests(unittest.TestCase):
    def test_clusters_help_documents_read_only_scope(self) -> None:
        result = run_cli("clusters", "--help")
        self.assertEqual(result.returncode, 0)
        normalized = " ".join(result.stdout.split())
        self.assertIn("Read-only cluster inspection", normalized)
        for subcommand in ("list", "get", "access", "topology"):
            self.assertIn(subcommand, result.stdout)
        for removed in (
            "create",
            "update",
            "delete",
            "set-default",
            "topology-locations",
        ):
            self.assertNotIn(f"\n    {removed} ", result.stdout)
        removed_help = run_cli("clusters", "delete", "--help")
        self.assertEqual(removed_help.returncode, 2)

    def test_revision_is_not_a_deployment_option(self) -> None:
        result = run_cli("deploy", "plan", "--help")
        self.assertNotIn("--revision", result.stdout)
        result = run_cli(
            "deploy",
            "plan",
            "--source",
            "huggingface",
            "--model",
            "Qwen/Qwen3-8B",
            "--revision",
            "main",
        )
        self.assertEqual(result.returncode, 2)
        self.assertEqual(
            json.loads(result.stdout)["errors"][0]["code"], "argument_error"
        )

    def test_package_installs_only_the_canonical_non_conflicting_command(self) -> None:
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        scripts = pyproject["project"]["scripts"]

        self.assertEqual(
            scripts,
            {"gpustackctl": "gpustack_ctl.__main__:main"},
        )
        self.assertNotIn("gstackctl", scripts)
        self.assertNotIn("gsctl", scripts)

    def test_top_level_help(self) -> None:
        result = run_cli("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("usage: gpustackctl", result.stdout)
        self.assertIn("Deploy models and manage GPUStack resources.", result.stdout)
        self.assertIn("--organization-id", result.stdout)
        self.assertIn("--profile", result.stdout)
        self.assertIn("configure", result.stdout)
        self.assertIn("config", result.stdout)
        self.assertIn("deploy", result.stdout)
        self.assertIn("models", result.stdout)
        self.assertIn("access", result.stdout)

    def test_top_level_without_command_keeps_conventional_help(self) -> None:
        result = run_cli()

        self.assertEqual(result.returncode, 0)
        self.assertIn("usage: gpustackctl", result.stdout)
        self.assertEqual(result.stderr, "")

    def test_command_groups_require_a_leaf_subcommand(self) -> None:
        for command in ("config", "access"):
            with self.subTest(command=command):
                result = run_cli(command)

                self.assertEqual(result.returncode, 2)
                payload = json.loads(result.stdout)
                self.assertFalse(payload["ok"])
                self.assertEqual(payload["errors"][0]["code"], "argument_error")
                self.assertIn("required", payload["summary"])
                self.assertNotIn("GPUSTACK_URL", result.stdout + result.stderr)

    def test_configure_help(self) -> None:
        result = run_cli("configure", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--url", result.stdout)
        self.assertIn("--api-key", result.stdout)
        self.assertIn("--profile", result.stdout)

    def test_config_help(self) -> None:
        result = run_cli("config", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("get", result.stdout)
        self.assertIn("list", result.stdout)
        check_help = run_cli("config", "check", "--help")
        self.assertEqual(check_help.returncode, 0)
        self.assertIn("--probes", check_help.stdout)

    def test_deploy_help(self) -> None:
        result = run_cli("deploy", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("{plan,apply,evaluate}", result.stdout)
        for workflow in (
            "New model on a terminal:",
            "Advanced settings:",
            "Automation:",
            "Existing-model change:",
            "Feasibility only:",
        ):
            with self.subTest(workflow=workflow):
                self.assertIn(workflow, result.stdout)
        self.assertIn("--spec-file", result.stdout)
        self.assertIn(
            "assessment report cannot be passed to deploy apply", result.stdout
        )
        self.assertNotIn("guided", result.stdout)

    def test_deploy_guided_is_not_a_compatibility_alias(self) -> None:
        result = run_cli("deploy", "guided", "qwen3 8b")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(
            json.loads(result.stdout)["errors"][0]["code"], "argument_error"
        )
        self.assertNotIn("GPUSTACK_URL", result.stdout + result.stderr)

    def test_deploy_plan_help_lists_local_path_source(self) -> None:
        result = run_cli("deploy", "plan", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("catalog", result.stdout)
        self.assertIn("local_path", result.stdout)
        self.assertIn("--model-set-id", result.stdout)
        self.assertIn("--model-set-name", result.stdout)

    def test_deploy_plan_help_exposes_exact_inputs_not_local_ranking(self) -> None:
        result = run_cli("deploy", "plan", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--spec-file", result.stdout)
        self.assertIn("--catalog-spec-index", result.stdout)
        self.assertIn("--cluster-id", result.stdout)
        self.assertNotIn("--deployment-preference", result.stdout)
        self.assertNotIn("--performance-preference", result.stdout)
        self.assertNotIn("orders deployment options", result.stdout)

    def test_deploy_plan_help_explains_task_inputs_and_matching_apply_files(
        self,
    ) -> None:
        result = run_cli("deploy", "plan", "--help")
        self.assertEqual(result.returncode, 0)
        text = " ".join(result.stdout.split())
        for instruction in (
            "New deployment: --source with a model reference, --candidate-id, or --spec-file.",
            "Existing-model change: --model-id with --change-file or --change-json.",
            "new-deployment settings do not apply",
            "does not select by name",
            "deploy plan --spec-file spec.json --cluster-id 1 --save-to plan.json",
            "deploy apply --plan-file plan.json --confirm --wait",
            "deploy plan --model-id 10 --change-file changes.json --save-to change-plan.json",
            "deploy apply --plan-file change-plan.json --confirm",
        ):
            with self.subTest(instruction=instruction):
                self.assertIn(instruction, text)

    def test_new_deployment_replica_help_does_not_offer_stop(self) -> None:
        for command in (("deploy", "plan"), ("deploy",)):
            with self.subTest(command=command):
                result = run_cli(*command, "--help")
                self.assertEqual(result.returncode, 0)
                self.assertIn("at least 1", result.stdout)
                self.assertNotIn("zero stops serving", result.stdout)
        result = run_cli("models", "scale", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("zero stops serving", result.stdout)

    def test_deploy_help_accepts_advanced_settings_from_spec_file(self) -> None:
        result = run_cli("deploy", "--help")
        self.assertEqual(result.returncode, 0)
        text = " ".join(result.stdout.split())
        self.assertIn(
            "backend versions, engine parameters and Worker/GPU selectors", text
        )
        self.assertIn("deploy --spec-file", text)
        self.assertIn("deploy apply --confirm", text)
        self.assertIn("requires a TTY", text)

    def test_deploy_plan_rejects_old_performance_preference_name(self) -> None:
        result = run_cli(
            "deploy",
            "plan",
            "--source",
            "huggingface",
            "--model",
            "Qwen/Qwen3-8B",
            "--performance-preference",
            "balanced",
        )
        self.assertEqual(result.returncode, 2)
        self.assertEqual(
            json.loads(result.stdout)["errors"][0]["code"], "argument_error"
        )

    def test_deploy_apply_help_lists_wait_options(self) -> None:
        result = run_cli("deploy", "apply", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--wait", result.stdout)
        self.assertIn("--wait-timeout", result.stdout)
        self.assertIn("--wait-interval", result.stdout)
        self.assertIn("Reviewed plan:", result.stdout)
        self.assertIn("Execution and receipt:", result.stdout)
        self.assertIn("Wait for readiness:", result.stdout)
        self.assertIn(
            "timeout does not undo the write", " ".join(result.stdout.split())
        )

    def test_models_help(self) -> None:
        result = run_cli("models", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("resolve", result.stdout)
        self.assertIn("status", result.stdout)
        self.assertIn("logs", result.stdout)
        self.assertIn("Observation:", result.stdout)
        self.assertIn("Lifecycle:", result.stdout)

    def test_models_resolve_help_lists_sources_option(self) -> None:
        result = run_cli("models", "resolve", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--sources", result.stdout)
        self.assertIn("catalog,huggingface,modelscope", result.stdout)

    def test_models_list_help_lists_inventory_filters(self) -> None:
        result = run_cli("models", "list", "--help")
        self.assertEqual(result.returncode, 0)
        for option in ("--search", "--state", "--cluster-id", "--backend", "--limit"):
            with self.subTest(option=option):
                self.assertIn(option, result.stdout)

    def test_models_wait_help_lists_selector_and_wait_options(self) -> None:
        result = run_cli("models", "wait", "--help")
        self.assertEqual(result.returncode, 0)
        for option in (
            "--id",
            "--name",
            "--route",
            "--wait-timeout",
            "--wait-interval",
        ):
            with self.subTest(option=option):
                self.assertIn(option, result.stdout)

    def test_access_help(self) -> None:
        result = run_cli("access", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("create", result.stdout)
        self.assertIn("show", result.stdout)
        self.assertIn("gpustackctl api-keys", result.stdout)

    def test_api_keys_help(self) -> None:
        result = run_cli("api-keys", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("list", result.stdout)
        self.assertIn("gpustackctl access", result.stdout)

    def test_yes_accepted_as_confirm_alias_on_apply_commands(self) -> None:
        missing = run_cli("deploy", "apply", "--plan-json", "{}", "--no-input")
        self.assertEqual(missing.returncode, 6)

        result = run_cli("deploy", "apply", "--plan-json", "{}", "--yes", "--no-input")
        # Confirmed locally (past Exit 6 user_action_required); reaches Exit 3 missing config.
        self.assertEqual(result.returncode, 3)

    def test_confirm_accepted_as_yes_alias_on_write_commands(self) -> None:
        result = run_cli(
            "models", "scale", "demo", "--replicas", "2", "--confirm", "--no-input"
        )
        # Confirmed locally (past Exit 6 user_action_required); fails on missing config (Exit 3).
        self.assertEqual(result.returncode, 3)

    def test_access_show_help_lists_safe_api_key_input(self) -> None:
        result = run_cli("access", "show", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--api-key-value", result.stdout)
        self.assertIn("--api-key-value-stdin", result.stdout)

    def test_api_keys_delete_help_and_pruned_access_revoke(self) -> None:
        result = run_cli("api-keys", "delete", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--id", result.stdout)
        pruned = run_cli("access", "revoke", "--help")
        self.assertEqual(pruned.returncode, 2)

    def test_access_show_rejects_multiple_api_key_inputs(self) -> None:
        result = run_cli(
            "access",
            "show",
            "--route",
            "demo",
            "--api-key-value",
            "gsk_inline",
            "--api-key-value-stdin",
        )
        self.assertEqual(result.returncode, 2)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["errors"][0]["code"], "argument_error")
        self.assertNotIn("gsk_inline", result.stdout + result.stderr)

    def test_access_show_requires_standard_config_contract(self) -> None:
        result = run_cli("access", "show", "--route", "demo")
        self.assertEqual(result.returncode, 3)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["ok"])
        self.assertIn(
            "Missing required connection setting GPUSTACK_URL.", payload["summary"]
        )
        self.assertIn("gpustackctl configure", payload["summary"])
        self.assertIn("--profile NAME", payload["summary"])
        self.assertIn("or set GPUSTACK_URL", payload["summary"])
        self.assertEqual(payload["errors"][0]["details"]["missing"], "GPUSTACK_URL")
        self.assertEqual(payload["errors"][0]["code"], "config_error")
        self.assertEqual(payload["meta"]["command"], "gpustackctl access show")
        self.assertEqual(payload["meta"]["output"], "json")

    def test_models_status_requires_standard_config_contract(self) -> None:
        result = run_cli("models", "status", "--name", "demo")
        self.assertEqual(result.returncode, 3)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["ok"])
        self.assertIn(
            "Missing required connection setting GPUSTACK_URL.", payload["summary"]
        )
        self.assertIn("gpustackctl configure", payload["summary"])
        self.assertIn("--profile NAME", payload["summary"])
        self.assertEqual(payload["errors"][0]["details"]["missing"], "GPUSTACK_URL")
        self.assertEqual(payload["errors"][0]["code"], "config_error")
        self.assertEqual(payload["meta"]["command"], "gpustackctl models status")
        self.assertEqual(payload["meta"]["output"], "json")

    def test_global_json_output_option_is_accepted_after_leaf_command(self) -> None:
        result = run_cli("access", "show", "--route", "demo", "--output", "json")
        self.assertEqual(result.returncode, 3)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["errors"][0]["code"], "config_error")
        self.assertEqual(payload["meta"]["command"], "gpustackctl access show")
        self.assertEqual(payload["meta"]["output"], "json")

    def test_global_json_output_option_is_accepted_before_command(self) -> None:
        result = run_cli("--output", "json", "access", "show", "--route", "demo")
        self.assertEqual(result.returncode, 3)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["errors"][0]["code"], "config_error")
        self.assertEqual(payload["meta"]["command"], "gpustackctl access show")
        self.assertEqual(payload["meta"]["output"], "json")

    def test_global_json_output_option_is_accepted_between_command_levels(
        self,
    ) -> None:
        result = run_cli("access", "--output", "json", "show", "--route", "demo")
        self.assertEqual(result.returncode, 3)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["errors"][0]["code"], "config_error")
        self.assertEqual(payload["meta"]["command"], "gpustackctl access show")
        self.assertEqual(payload["meta"]["output"], "json")

    def test_global_pretty_option_is_accepted_after_leaf_command(self) -> None:
        result = run_cli("models", "status", "--name", "demo", "--pretty")
        self.assertEqual(result.returncode, 3)
        self.assertEqual(result.stdout, "")
        self.assertIn(
            "error: Missing required connection setting GPUSTACK_URL.", result.stderr
        )
        self.assertIn("missing: GPUSTACK_URL", result.stderr)

    def test_global_pretty_option_is_accepted_between_command_levels(self) -> None:
        result = run_cli("models", "--pretty", "status", "--name", "demo")
        self.assertEqual(result.returncode, 3)
        self.assertEqual(result.stdout, "")
        self.assertIn(
            "error: Missing required connection setting GPUSTACK_URL.", result.stderr
        )
        self.assertIn("missing: GPUSTACK_URL", result.stderr)

    def test_help_formatter_wraps_prose_at_80_columns_and_preserves_examples(
        self,
    ) -> None:
        commands = (
            ("--help",),
            ("models", "update", "--help"),
            ("deploy", "plan", "--help"),
            ("models", "benchmark", "--help"),
            ("models", "logs", "--help"),
            ("clusters", "--help"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(SRC)
            env["XDG_CONFIG_HOME"] = tmpdir
            env["COLUMNS"] = "80"
            for cmd in commands:
                with self.subTest(cmd=cmd):
                    proc = subprocess.run(
                        [sys.executable, "-m", "gpustack_ctl", *cmd],
                        cwd=ROOT,
                        env=env,
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    lines = proc.stdout.splitlines()
                    for line in lines:
                        if (
                            line
                            and not line[0].isspace()
                            and not line.startswith("usage: ")
                        ):
                            self.assertLessEqual(
                                len(line),
                                80,
                                f"Unindented prose exceeded 80 chars in {cmd}: {line!r}",
                            )
                        self.assertLess(len(line), 250, f"Huge overflow line: {line!r}")

    def test_lazy_cli_startup_avoids_heavy_imports_for_version_help_and_completion(
        self,
    ) -> None:
        heavy = (
            "httpx",
            "jsonschema",
            "asyncio",
            "rich",
            "pydantic",
            "gpustack_ctl.output",
        )
        scenarios = (
            ("import_only", "import gpustack_ctl.cli"),
            (
                "version",
                "from gpustack_ctl.cli import main; rc = main(['--version']); assert rc == 0",
            ),
            ("help", "from gpustack_ctl.cli import main; main(['--help'])"),
            (
                "completion",
                "from gpustack_ctl.cli import main; rc = main(['completion', '--shell', 'words', '--', 'models', 'lo']); assert rc == 0",
            ),
        )
        for name, stmt in scenarios:
            with self.subTest(scenario=name):
                code = (
                    "import contextlib, io, json, sys\n"
                    "buf = io.StringIO()\n"
                    "with contextlib.redirect_stdout(buf):\n"
                    "    try:\n"
                    f"        {stmt}\n"
                    "    except SystemExit as exc:\n"
                    "        assert exc.code in (0, None)\n"
                    f"loaded = sorted(m for m in sys.modules if any(m.startswith(p) for p in {heavy!r}))\n"
                    "print(json.dumps({'stdout': buf.getvalue(), 'heavy': loaded}))\n"
                )
                env = os.environ.copy()
                env["PYTHONPATH"] = str(SRC)
                proc = subprocess.run(
                    [sys.executable, "-c", code],
                    cwd=ROOT,
                    env=env,
                    text=True,
                    capture_output=True,
                    check=True,
                )
                result = json.loads(proc.stdout)
                self.assertEqual(result["heavy"], [], proc.stdout)
                if name == "version":
                    self.assertRegex(
                        result["stdout"].strip(), r"^gpustackctl \d+\.\d+\.\d+"
                    )
                elif name == "completion":
                    self.assertIn("logs", result["stdout"].split())

    def test_deploy_progress_group_and_update_new_name_aliases(self) -> None:
        import argparse

        from gpustack_ctl.cli import build_parser

        parser = build_parser()
        cmd_choices = next(
            a.choices
            for a in parser._actions
            if isinstance(a, argparse._SubParsersAction)
        )
        deploy_parser = cmd_choices["deploy"]
        wait_group = next(
            g for g in deploy_parser._action_groups if g.title == "Readiness wait"
        )
        self.assertIn("deploy_progress", {a.dest for a in wait_group._group_actions})

        for group_name in ("routes",):
            with self.subTest(group=group_name):
                sub_choices = next(
                    a.choices
                    for a in cmd_choices[group_name]._actions
                    if isinstance(a, argparse._SubParsersAction)
                )
                update_parser = sub_choices["update"]
                name_action = update_parser._option_string_actions["--new-name"]
                self.assertIs(
                    update_parser._option_string_actions["--name"], name_action
                )
                self.assertEqual(name_action.dest, "name")
                self.assertEqual(name_action.metavar, "NEW_NAME")
                self.assertNotEqual(name_action.help, "Exact resource name.")

                parsed_new = parser.parse_args(
                    [
                        group_name,
                        "update",
                        "--id",
                        "1",
                        "--new-name",
                        "renamed",
                        "--yes",
                    ]
                )
                parsed_old = parser.parse_args(
                    [group_name, "update", "--id", "1", "--name", "renamed", "--yes"]
                )
                self.assertEqual(parsed_new.name, "renamed")
                self.assertEqual(parsed_old.name, "renamed")

        workers_sub = next(
            a.choices
            for a in cmd_choices["workers"]._actions
            if isinstance(a, argparse._SubParsersAction)
        )
        worker_update_opts = workers_sub["update"]._option_string_actions
        self.assertIn("--maintenance", worker_update_opts)
        self.assertIn("--maintenance-message", worker_update_opts)
        self.assertNotIn("--new-name", worker_update_opts)
        self.assertNotIn("--labels-json", worker_update_opts)

    def test_lazy_parser_options_and_constants_match_domain_sources(self) -> None:
        import argparse

        from gpustack_ctl.commands import instances as cmd_instances
        from gpustack_ctl.commands._model_update_options import (
            register_model_update_options as register_lazy_update_options,
        )
        from gpustack_ctl.models.model_update_cli import (
            register_model_update_options as register_domain_update_options,
        )
        from gpustack_ctl.resources.instance_management import MODEL_INSTANCE_STATES

        self.assertEqual(cmd_instances._MODEL_INSTANCE_STATES, MODEL_INSTANCE_STATES)

        lazy_p = argparse.ArgumentParser(add_help=False)
        domain_p = argparse.ArgumentParser(add_help=False)
        register_lazy_update_options(lazy_p)
        register_domain_update_options(domain_p)

        def _signature(p: argparse.ArgumentParser) -> list[tuple[object, ...]]:
            return sorted(
                (
                    tuple(a.option_strings),
                    a.dest,
                    a.metavar,
                    tuple(a.choices) if a.choices else None,
                    a.help,
                )
                for a in p._actions
            )

        def _groups(p: argparse.ArgumentParser) -> dict[str, list[tuple[str, ...]]]:
            return {
                g.title: sorted(tuple(a.option_strings) for a in g._group_actions)
                for g in p._action_groups
                if g._group_actions
            }

        self.assertEqual(_signature(lazy_p), _signature(domain_p))
        self.assertEqual(_groups(lazy_p), _groups(domain_p))
        self.assertTrue(all(a.default is argparse.SUPPRESS for a in lazy_p._actions))
        self.assertEqual(
            [g.title for g in lazy_p._action_groups],
            [g.title for g in domain_p._action_groups],
        )
