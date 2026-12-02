from __future__ import annotations

import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path
from typing import Any, NoReturn
from urllib import parse

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.core.urls import derive_public_server_base
from gpustack_ctl.models.model_file_observation import (
    absolute_model_file_path,
    model_file_ready,
)


def _live_enabled() -> bool:
    return os.environ.get("RUN_GPUSTACK_LIVE") == "1"


def _live_apply_enabled() -> bool:
    return os.environ.get("GPUSTACK_LIVE_RUN_DEPLOY_APPLY") == "1"


def _strict_live_enabled() -> bool:
    return os.environ.get("GPUSTACK_LIVE_STRICT") == "1"


def _skip_or_fail(message: str, *, cause: BaseException | None = None) -> NoReturn:
    if _strict_live_enabled():
        if cause is not None:
            raise AssertionError(message) from cause
        raise AssertionError(message)
    if cause is not None:
        raise unittest.SkipTest(message) from cause
    raise unittest.SkipTest(message)


def _float_env(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    text = value.strip()
    if not text:
        return default
    return float(text)


def _is_unresolved_backend_failure(message: str) -> bool:
    if "\nstdout=" not in message:
        return False
    stdout_block = message.split("\nstdout=", 1)[1].rsplit("\nstderr=", 1)[0].strip()
    try:
        payload = json.loads(stdout_block)
    except json.JSONDecodeError:
        return '"deployment_backend_unresolved"' in stdout_block
    errors = payload.get("errors") if isinstance(payload, dict) else None
    if not isinstance(errors, list):
        return False
    return any(
        isinstance(err, dict)
        and isinstance(err.get("details"), dict)
        and err["details"].get("reason") == "deployment_backend_unresolved"
        for err in errors
    )


@unittest.skipUnless(
    _live_enabled(), "Set RUN_GPUSTACK_LIVE=1 to run live GPUStack smoke tests."
)
class LiveCLISmokeTests(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.python = os.environ.get("GPUSTACK_LIVE_PYTHON", sys.executable)
        cls.gpustack_url = _required_env("GPUSTACK_URL")
        cls.gpustack_api_key = _required_env("GPUSTACK_API_KEY")
        cls.organization_id = os.environ.get("GPUSTACK_ORGANIZATION_ID")
        cls.cluster_selector = os.environ.get("GPUSTACK_LIVE_CLUSTER")
        cls.public_base = derive_public_server_base(cls.gpustack_url)
        cls.hf_model = os.environ.get(
            "GPUSTACK_LIVE_HF_MODEL",
            "Qwen/Qwen2.5-0.5B-Instruct",
        )
        cls.modelscope_model = os.environ.get(
            "GPUSTACK_LIVE_MODELSCOPE_MODEL",
            "Qwen/Qwen2.5-0.5B-Instruct",
        )
        cls.local_path_model = os.environ.get("GPUSTACK_LIVE_LOCAL_PATH_MODEL")
        cls.default_backend = os.environ.get("GPUSTACK_LIVE_BACKEND")
        cls.hf_backend = os.environ.get("GPUSTACK_LIVE_HF_BACKEND")
        cls.modelscope_backend = os.environ.get("GPUSTACK_LIVE_MODELSCOPE_BACKEND")
        cls.local_path_backend = os.environ.get("GPUSTACK_LIVE_LOCAL_PATH_BACKEND")
        cls.wait_timeout_seconds = _float_env("GPUSTACK_LIVE_WAIT_TIMEOUT", 600.0)
        cls.wait_interval_seconds = _float_env("GPUSTACK_LIVE_WAIT_INTERVAL", 2.0)
        cls._assert_python_ready()
        cls.cli_command = cls._resolve_cli_command()
        cls._assert_service_reachable()
        cls.route_name = (
            os.environ.get("GPUSTACK_LIVE_ROUTE") or cls._discover_live_route()
        )

    @classmethod
    def _assert_python_ready(cls) -> None:
        env = cls._cli_env()
        result = subprocess.run(
            [cls.python, "-c", "import gpustack_ctl"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            _skip_or_fail(
                "Live smoke requires a Python environment that can import gpustack_ctl "
                "and its runtime dependencies. It does not invoke the upstream gpustack CLI. "
                "Set GPUSTACK_LIVE_PYTHON to a compatible interpreter or venv."
            )

    @classmethod
    def _resolve_cli_command(cls) -> list[str]:
        configured = os.environ.get("GPUSTACK_LIVE_CLI_BIN")
        if os.environ.get("GPUSTACK_ACCEPTANCE_BUILD"):
            if configured:
                raise AssertionError(
                    "Unset GPUSTACK_LIVE_CLI_BIN for source acceptance; validate custom installations separately."
                )
            return [cls.python, "-m", "gpustack_ctl"]
        if _live_apply_enabled() and not configured:
            return [cls.python, "-m", "gpustack_ctl"]
        if configured:
            executable = shutil.which(configured)
            if executable is None:
                raise AssertionError(
                    "GPUSTACK_LIVE_CLI_BIN must name an executable; no alternative installation will be used."
                )
            return [str(Path(executable).absolute())]
        candidates: list[str] = []

        sibling_gpustack_ctl = str(Path(cls.python).resolve().with_name("gpustackctl"))
        candidates.append(sibling_gpustack_ctl)

        discovered = shutil.which("gpustackctl")
        if discovered:
            candidates.append(discovered)

        for candidate in candidates:
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return [candidate]

        return [cls.python, "-m", "gpustack_ctl"]

    @classmethod
    def _assert_service_reachable(cls) -> None:
        cls._read_cli("clusters", "list")

    @classmethod
    def _read_cli(cls, *args: str) -> dict[str, Any]:
        """Use one bounded public CLI observation, preserving its trust policy."""
        try:
            _, completed, payload = cls(methodName="runTest")._invoke_cli(
                *args, "--output", "json", timeout=30.0
            )
        except subprocess.TimeoutExpired:
            _skip_or_fail(
                "CLI preflight observation timed out; no alternate transport was attempted."
            )
        data = payload.get("data")
        if (
            completed.returncode != 0
            or payload.get("ok") is not True
            or not isinstance(data, dict)
        ):
            errors = payload.get("errors") or [{}]
            code = errors[0].get("code", "invalid_result")
            _skip_or_fail(
                f"CLI observation {' '.join(args)} failed: {code}; exit={completed.returncode}."
            )
        return data

    @classmethod
    def _cli_env(cls) -> dict[str, str]:
        env = os.environ.copy()
        if os.environ.get("GPUSTACK_LIVE_CLI_BIN"):
            # An explicitly selected installation must not load the worktree.
            env.pop("PYTHONPATH", None)
            env.pop("PYTHONHOME", None)
        else:
            pythonpath = env.get("PYTHONPATH")
            env["PYTHONPATH"] = (
                str(SRC) if not pythonpath else f"{SRC}{os.pathsep}{pythonpath}"
            )
        env["GPUSTACK_URL"] = cls.gpustack_url
        env["GPUSTACK_API_KEY"] = cls.gpustack_api_key
        if cls.organization_id:
            env["GPUSTACK_ORGANIZATION_ID"] = cls.organization_id
        else:
            env.pop("GPUSTACK_ORGANIZATION_ID", None)
        return env

    @classmethod
    def _discover_live_route(cls) -> str | None:
        payload = cls._read_cli("routes", "list")
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise unittest.SkipTest(
                "GPUStack /v2/model-routes did not return an items list."
            )
        targets = cls._read_cli("route-targets", "list").get("items")
        if not isinstance(targets, list):
            _skip_or_fail("GPUStack route target observation lacks an items list.")
        model_route_ids = {
            target.get("route_id")
            for target in targets
            if isinstance(target, dict)
            and (_int_value(target.get("model_id")) or 0) > 0
            and target.get("provider_id") is None
        }
        return _select_route_name(
            [
                item
                for item in items
                if isinstance(item, dict) and item.get("id") in model_route_ids
            ]
        )

    @classmethod
    def _discover_live_local_path_model(cls) -> str:
        payload = cls._read_cli("models", "files", "--ready-only", "--limit", "200")
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            _skip_or_fail(
                "GPUStack /v2/model-files did not return an items list for local_path auto-discovery."
            )
        selected = _select_local_path_model(items)
        if selected is None:
            _skip_or_fail(
                "No ready GPUStack model-file path was available for local_path live smoke auto-discovery. "
                "Set GPUSTACK_LIVE_LOCAL_PATH_MODEL to an absolute path visible to GPUStack workers."
            )
        print(f"Auto-discovered local_path live model: {selected}", file=sys.stderr)
        return selected

    @classmethod
    def _discover_catalog_filter_capability_model_set(cls) -> int:
        """Find a Catalog model set whose GPU-filtered spec honors cluster scope."""

        try:
            model_sets_payload = _request_json(
                f"{cls.public_base}/v2/model-sets?page=1&perPage=200",
                token=cls.gpustack_api_key,
                organization_id=cls.organization_id,
            )
        except Exception as exc:
            _skip_or_fail(
                "GPUStack Catalog model-set discovery is unavailable for the read-only cluster-filter capability gate.",
                cause=exc,
            )
        model_sets = (
            model_sets_payload.get("items")
            if isinstance(model_sets_payload, dict)
            else None
        )
        if not isinstance(model_sets, list):
            _skip_or_fail(
                "GPUStack /v2/model-sets did not return an items list for the Catalog capability gate."
            )

        for model_set in model_sets:
            if not isinstance(model_set, dict):
                continue
            model_set_id = _int_value(model_set.get("id"))
            if model_set_id is None:
                continue
            try:
                unscoped_payload = _request_json(
                    f"{cls.public_base}/v2/model-sets/{model_set_id}/specs?page=1&perPage=200",
                    token=cls.gpustack_api_key,
                    organization_id=cls.organization_id,
                )
                impossible_payload = _request_json(
                    f"{cls.public_base}/v2/model-sets/{model_set_id}/specs?cluster_id=2147483647&page=1&perPage=200",
                    token=cls.gpustack_api_key,
                    organization_id=cls.organization_id,
                )
            except Exception as exc:
                _skip_or_fail(
                    f"GPUStack Catalog specs are unavailable for model_set_id={model_set_id} during the read-only cluster-filter capability gate.",
                    cause=exc,
                )
            unscoped_specs = (
                unscoped_payload.get("items")
                if isinstance(unscoped_payload, dict)
                else None
            )
            impossible_specs = (
                impossible_payload.get("items")
                if isinstance(impossible_payload, dict)
                else None
            )
            if not isinstance(unscoped_specs, list) or not isinstance(
                impossible_specs, list
            ):
                continue
            if _catalog_specs_prove_cluster_filtering(unscoped_specs, impossible_specs):
                return model_set_id

        _skip_or_fail(
            "No GPUStack Catalog model set exposed an active gpu_filters spec that disappeared under an impossible cluster_id; cluster-scoped Catalog filtering is unverified."
        )

    def test_catalog_cluster_scoped_specs_capability(self) -> None:
        """Prove Catalog eligibility filtering before exercising a read-only plan."""

        if (
            not self.cluster_selector
            or not str(self.cluster_selector).isdigit()
            or int(self.cluster_selector) <= 0
        ):
            _skip_or_fail(
                "Set GPUSTACK_LIVE_CLUSTER to an explicitly approved positive cluster ID before Catalog deploy plan assessment."
            )
        model_set_id = self._discover_catalog_filter_capability_model_set()
        args = [
            "deploy",
            "plan",
            "--candidate-id",
            f"catalog:{model_set_id}",
            "--cluster-id",
            str(self.cluster_selector),
        ]
        payload = self._run_cli_json(*args)
        data = payload.get("data")
        self.assertIsInstance(data, dict)
        assert isinstance(data, dict)
        requested = data.get("requested")
        self.assertIsInstance(requested, dict)
        assert isinstance(requested, dict)
        self.assertEqual(requested.get("source"), "catalog")
        self.assertEqual(requested.get("model_set_id"), model_set_id)
        selected_spec = data["evaluation"]["request"]["model_specs"][0]
        self.assertIsInstance(selected_spec, dict)

    def _run_cli_json(
        self,
        *args: str,
        retries: int = 2,
        stdin_text: str | None = None,
    ) -> dict[str, Any]:
        command, result, payload = self._invoke_cli_with_retries(
            *args,
            retries=retries,
            stdin_text=stdin_text,
        )
        if result.returncode == 0 and payload.get("ok") is True:
            return payload
        self.fail(
            f"CLI command failed: {' '.join(command)}\n"
            f"exit={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
        )
        return {}

    def _invoke_cli(
        self,
        *args: str,
        stdin_text: str | None = None,
        timeout: float | None = None,
    ) -> tuple[list[str], subprocess.CompletedProcess[str], dict[str, Any]]:
        if os.environ.get("GPUSTACK_LIVE_READONLY") == "1" and not (
            args[:1] == ("capabilities",)
            or args[:2]
            in {
                ("access", "show"),
                ("backends", "list"),
                ("backends", "get"),
                ("config", "check"),
                ("config", "whoami"),
                ("models", "list"),
                ("models", "files"),
                ("models", "status"),
                ("models", "logs"),
                ("models", "wait"),
                ("routes", "list"),
                ("routes", "get"),
                ("route-targets", "list"),
                ("route-targets", "get"),
                ("api-keys", "list"),
                ("api-keys", "get"),
                ("clusters", "list"),
                ("clusters", "get"),
                ("workers", "list"),
                ("workers", "get"),
                ("gpu-devices", "list"),
                ("gpu-devices", "get"),
            }
            or args[:3]
            in {
                ("routes", "policy", "get"),
                ("models", "snapshot", "show"),
                ("models", "runtime", "observe"),
            }
        ):
            _skip_or_fail("Readonly live mode permits observation commands only.")
        command = [*self.cli_command, *args]
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=self._cli_env(),
            text=True,
            capture_output=True,
            input=stdin_text,
            check=False,
            timeout=timeout,
        )
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            raise AssertionError(
                f"CLI did not return JSON for {' '.join(args)}; exit={result.returncode}."
            ) from None
        if not isinstance(payload, dict):
            raise AssertionError("CLI result must be a JSON object.")
        return command, result, payload

    def _invoke_cli_with_retries(
        self,
        *args: str,
        retries: int = 2,
        stdin_text: str | None = None,
    ) -> tuple[list[str], subprocess.CompletedProcess[str], dict[str, Any]]:
        # Only known inventory observations may be retried by this test driver.
        # Assessment is active work even though it creates no deployment.
        if not args or not (
            args[0] == "capabilities"
            or (
                len(args) >= 2
                and args[1]
                in {
                    "list",
                    "get",
                    "status",
                    "logs",
                    "files",
                    "resolve",
                    "inspect",
                    "show",
                }
            )
        ):
            return self._invoke_cli(*args, stdin_text=stdin_text)
        last_payload: dict[str, Any] | None = None
        last_stderr = ""
        last_command: list[str] = [*self.cli_command, *args]
        for attempt in range(retries + 1):
            command, result, payload = self._invoke_cli(*args, stdin_text=stdin_text)
            last_command = command
            last_payload = payload
            last_stderr = result.stderr
            if result.returncode == 0 and payload.get("ok") is True:
                return command, result, payload
            if not _is_retryable_failure(payload):
                return command, result, payload
            if attempt < retries:
                time.sleep(1.0)

        _skip_or_fail(
            "GPUStack service became unavailable during live smoke tests.\n"
            f"command={' '.join(last_command)}\n"
            f"payload={json.dumps(last_payload, ensure_ascii=True, indent=2)}\nstderr={last_stderr}"
        )

    def _live_backend_override(self, source: str) -> str | None:
        return _resolve_live_backend_override(
            source,
            default_backend=self.default_backend,
            huggingface_backend=self.hf_backend,
            modelscope_backend=self.modelscope_backend,
            local_path_backend=self.local_path_backend,
        )

    def _build_deploy_plan_args(
        self,
        *,
        source: str,
        model: str,
        candidate_id: str | None = None,
    ) -> list[str]:
        args = (
            ["deploy", "plan", "--candidate-id", candidate_id]
            if candidate_id
            else ["deploy", "plan", "--source", source, "--model", model]
        )
        if (
            not self.cluster_selector
            or not str(self.cluster_selector).isdigit()
            or int(self.cluster_selector) <= 0
        ):
            raise AssertionError(
                "Set GPUSTACK_LIVE_CLUSTER to an explicitly approved positive cluster ID before Server assessment."
            )
        backend = self._live_backend_override(source)
        if backend:
            args.extend(["--backend", backend])
        if self.cluster_selector:
            args.extend(["--cluster-id", self.cluster_selector])
        return args

    def _run_deploy_plan_smoke(
        self,
        *,
        source: str,
        model: str,
    ) -> dict[str, Any]:
        args = self._build_deploy_plan_args(source=source, model=model)
        backend_override = self._live_backend_override(source)
        try:
            return self._run_cli_json(*args)
        except AssertionError as exc:
            if backend_override is None and _is_unresolved_backend_failure(str(exc)):
                _skip_or_fail(
                    "GPUStack Server returned no single default backend for this heterogeneous cluster; "
                    "set GPUSTACK_LIVE_BACKEND (or source-specific GPUSTACK_LIVE_*_BACKEND) to run deploy plan smoke.",
                    cause=exc,
                )
            raise

    def _assert_deploy_plan_reviewed_spec(
        self,
        payload: dict[str, Any],
        *,
        source: str,
    ) -> None:
        data = payload["data"]
        self.assertIn("reviewed_spec", data)
        reviewed_spec = data["reviewed_spec"]
        self.assertIsInstance(reviewed_spec, dict)
        status = data.get("status")
        if status is not None:
            self.assertIn(status, {"ready", "blocked"})
        backend = reviewed_spec.get("backend")
        backend_override = self._live_backend_override(source)
        if status == "blocked":
            blockers = data.get("blockers")
            self.assertIsInstance(blockers, list)
            self.assertTrue(
                blockers,
                "Blocked deploy plan must report at least one blocker.",
            )
            if backend_override or backend is not None:
                self.assertIsInstance(backend, str)
            return
        self.assertIsInstance(backend, str)

    def _resolve_live_candidate(self, *, source: str, model: str) -> str:
        payload = self._run_cli_json("models", "resolve", model, "--sources", source)
        candidates = payload.get("data", {}).get("candidates", [])
        matches = [
            item
            for item in candidates
            if isinstance(item, dict)
            and item.get("source") == source
            and item.get("model") == model
            and isinstance(item.get("candidate_id"), str)
        ]
        self.assertEqual(
            len(matches),
            1,
            f"Live resolve must return exactly one {source}:{model} candidate before deploy plan.",
        )
        return matches[0]["candidate_id"]

    def _require_live_route(self) -> str:
        if self.route_name:
            return self.route_name
        _skip_or_fail(
            "No GPUStack model route with discoverable targets was found for this route-dependent live smoke. "
            "Set GPUSTACK_LIVE_ROUTE when all routes have zero targets or when you want to pin a specific route."
        )

    def _require_live_local_path_model(self) -> str:
        if not self.local_path_model:
            self.skipTest(
                "Set GPUSTACK_LIVE_LOCAL_PATH_MODEL to run local_path live smoke."
            )
        if self.local_path_model.strip().lower() == "auto":
            return self._discover_live_local_path_model()
        return self.local_path_model

    def _get_route(self, route_name: str) -> dict[str, Any] | None:
        payload = self._read_cli("routes", "list", "--search", route_name)
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise AssertionError(
                "GPUStack /v2/model-routes did not return an items list."
            )
        for item in items:
            if isinstance(item, dict) and item.get("name") == route_name:
                return item
        return None

    def _exercise_live_deploy_apply(
        self,
        *,
        source: str,
        model: str,
        resolve_first: bool = False,
    ) -> None:
        self.assertEqual(
            self.cli_command,
            [self.python, "-m", "gpustack_ctl"],
            "Same-deployment source acceptance requires the pinned Python module; test a custom installation separately.",
        )
        candidate_id = (
            self._resolve_live_candidate(source=source, model=model)
            if resolve_first
            else None
        )
        plan_payload = self._run_cli_json(
            *self._build_deploy_plan_args(
                source=source,
                model=model,
                candidate_id=candidate_id,
            )
        )
        self.assertEqual(plan_payload["data"]["requested"]["source"], source)
        self.assertEqual(
            plan_payload["data"]["status"],
            "ready",
            f"Live deploy plan for {source}:{model} is blocked and cannot validate deploy apply.",
        )
        from tests.live.deployment_acceptance import run_acceptance

        # Use one explicit interpreter/module for the case and its build observation.
        # Do not bind a source fingerprint to an unrelated gpustackctl on PATH.
        python = self.python
        environment = self._cli_env()

        def invoke(*args, stdin_text=None):
            result = subprocess.run(
                [
                    python,
                    "-B",
                    "-m",
                    "gpustack_ctl",
                    *map(str, args),
                    "--output",
                    "json",
                ],
                cwd=ROOT,
                env=environment,
                text=True,
                capture_output=True,
                input=stdin_text,
                timeout=self.wait_timeout_seconds + 60
                if args[:2] == ("deploy", "apply")
                else 45,
            )
            return result.returncode, json.loads(result.stdout)

        def observe_build():
            result = subprocess.run(
                [
                    python,
                    "-B",
                    "-c",
                    "import json; from tests.live.deployment_acceptance import current_build; print(json.dumps(current_build()))",
                ],
                cwd=ROOT,
                env=environment,
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            build = json.loads(result.stdout)
            expected = os.environ.get("GPUSTACK_ACCEPTANCE_BUILD")
            if expected and build != json.loads(expected):
                raise AssertionError(
                    "Acceptance interpreter does not load the reviewed CLI build"
                )
            return build

        evidence_path = os.environ.get("GPUSTACK_ACCEPTANCE_EVIDENCE_FILE")
        self.acceptance_report = run_acceptance(
            invoke,
            plan_payload["data"],
            source=source,
            environment={
                "server_url": self.public_base,
                "organization_id": self.organization_id,
            },
            observe_build=observe_build,
            wait_timeout=self.wait_timeout_seconds,
            wait_interval=self.wait_interval_seconds,
            evidence_path=Path(evidence_path) if evidence_path else None,
            run_id=os.environ.get("GPUSTACK_ACCEPTANCE_RUN_ID"),
        )
        self.assertTrue(
            self.acceptance_report["passed"],
            json.dumps(self.acceptance_report, ensure_ascii=False),
        )

    def _exercise_server_recheck_apply(self) -> None:
        plan_payload = self._run_cli_json(
            *self._build_deploy_plan_args(
                source="modelscope", model=self.modelscope_model
            )
        )
        plan = plan_payload["data"]
        expected_route_name = plan["reviewed_spec"]["name"]
        cleanup_model_id: int | None = None
        cleanup_model_name: str | None = None
        route_cleanup_expected = False
        try:
            command, result, apply_payload = self._invoke_cli(
                "deploy",
                "apply",
                "--plan-file",
                "-",
                "--confirm",
                stdin_text=json.dumps(plan, ensure_ascii=True),
            )
            cleanup_model_id, cleanup_model_name = _extract_cleanup_model_identity(
                apply_payload
            )
            route_cleanup_expected = result.returncode == 0 and (
                apply_payload.get("ok") is True
            )
            if result.returncode != 0 or apply_payload.get("ok") is not True:
                self.fail(
                    f"CLI command failed: {' '.join(command)}\n"
                    f"exit={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
                )

            self.assertEqual(
                apply_payload["meta"]["command"], "gpustackctl deploy apply"
            )
            self.assertFalse(apply_payload["data"]["wait"]["requested"])
            self.assertEqual(
                apply_payload["data"]["resource_validation"]["validation_mode"],
                "server_assessment",
            )
            self.assertEqual(apply_payload["data"]["plan_hash"], plan["plan_hash"])
            self.assertEqual(apply_payload["data"]["evaluation_requests"], 1)
            self.assertEqual(
                apply_payload["data"]["verification"]["configuration"], "matched"
            )
        finally:
            delete_payload = self._delete_model_if_present(
                model_name=cleanup_model_name,
                model_id=cleanup_model_id,
            )
            if delete_payload is not None:
                delete_data = delete_payload["data"]
                pending = self._assert_delete_receipt(delete_data)
                route_cleanup = delete_data.get("route_cleanup", {})
                removed_target_count = int(
                    route_cleanup.get("removed_target_count") or 0
                )
                if route_cleanup_expected and expected_route_name:
                    if pending and (
                        removed_target_count < 1
                        or route_cleanup.get("status") == "pending"
                    ):
                        effective_model_id = (
                            cleanup_model_id
                            if cleanup_model_id is not None
                            else _int_value(delete_data.get("id"))
                        )
                        self._assert_route_targets_removed(
                            model_id=effective_model_id,
                            route_name=expected_route_name,
                        )
                    else:
                        self.assertGreaterEqual(removed_target_count, 1)

    def _assert_delete_receipt(self, data: Any) -> bool:
        self.assertIsInstance(data, dict)
        assert isinstance(data, dict)
        if data.get("cleanup_pending") is True:
            self.assertIs(data.get("deleted"), False)
            deleted_at = data.get("deleted_at")
            self.assertIsInstance(deleted_at, str)
            assert isinstance(deleted_at, str)
            self.assertTrue(bool(deleted_at.strip()))
            return True
        self.assertIs(data.get("deleted"), True)
        return False

    def _delete_model_if_present(
        self,
        *,
        model_name: str | None,
        model_id: int | None,
    ) -> dict[str, Any] | None:
        if model_id is not None:
            command, result, payload = self._invoke_cli(
                "models", "delete", "--yes", "--id", str(model_id)
            )
        elif model_name:
            command, result, payload = self._invoke_cli(
                "models", "delete", "--yes", "--name", model_name
            )
        else:
            return None
        if result.returncode == 0 and payload.get("ok") is True:
            data = payload.get("data")
            if self._assert_delete_receipt(data):
                target_id = (
                    model_id if model_id is not None else _int_value(data.get("id"))
                )
                self._wait_for_model_cleanup_pending(
                    model_id=target_id,
                    model_name=model_name,
                )
            return payload
        if _is_missing_model_delete(payload, model_name=model_name, model_id=model_id):
            return None
        self.fail(
            f"CLI cleanup command failed: {' '.join(command)}\n"
            f"exit={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
        )
        return None

    def _wait_for_model_cleanup_pending(
        self,
        *,
        model_id: int | None,
        model_name: str | None,
    ) -> None:
        timeout = float(
            getattr(
                self,
                "wait_timeout_seconds",
                _float_env("GPUSTACK_LIVE_WAIT_TIMEOUT", 600.0),
            )
        )
        interval = max(
            float(
                getattr(
                    self,
                    "wait_interval_seconds",
                    _float_env("GPUSTACK_LIVE_WAIT_INTERVAL", 2.0),
                )
            ),
            0.0,
        )
        deadline = time.monotonic() + timeout
        while True:
            if model_id is not None:
                command, result, payload = self._invoke_cli(
                    "models", "status", "--id", str(model_id)
                )
                if (
                    result.returncode != 0
                    and _first_error_code(payload) == "remote_not_found"
                ):
                    return
                if (
                    result.returncode != 0 or payload.get("ok") is not True
                ) and not _is_retryable_failure(payload):
                    self.fail(
                        f"CLI cleanup observation failed: {' '.join(command)}\n"
                        f"exit={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
                    )
            elif model_name:
                command, result, payload = self._invoke_cli("models", "list")
                if result.returncode == 0 and payload.get("ok") is True:
                    models = (payload.get("data") or {}).get("models", [])
                    if isinstance(models, list) and not any(
                        isinstance(item, dict) and item.get("name") == model_name
                        for item in models
                    ):
                        return
                elif not _is_retryable_failure(payload):
                    self.fail(
                        f"CLI cleanup observation failed: {' '.join(command)}\n"
                        f"exit={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
                    )
            else:
                return
            if time.monotonic() >= deadline:
                self.fail(
                    f"Timed out waiting {timeout}s for async model deletion cleanup "
                    f"(model_id={model_id}, model_name={model_name!r})."
                )
            remaining = deadline - time.monotonic()
            if remaining > 0 and interval > 0:
                time.sleep(min(interval, remaining))

    def _assert_route_targets_removed(
        self,
        *,
        model_id: int | None,
        route_name: str,
    ) -> None:
        command, result, payload = self._invoke_cli_with_retries(
            "route-targets", "list"
        )
        if result.returncode != 0 or payload.get("ok") is not True:
            self.fail(
                f"CLI route-targets check failed: {' '.join(command)}\n"
                f"exit={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
            )
        items = (payload.get("data") or {}).get("items", [])
        self.assertIsInstance(items, list)
        remaining = [
            target
            for target in items
            if isinstance(target, dict)
            and (
                (model_id is not None and target.get("model_id") == model_id)
                or target.get("route_name") == route_name
            )
        ]
        self.assertEqual(remaining, [])

    def test_config_check_readonly(self) -> None:
        payload = self._run_cli_json(
            "config", "check", "--no-input", "--output", "json"
        )
        self.assertIs(payload.get("ok"), True)
        data = payload.get("data")
        self.assertIsInstance(data, dict)
        assert isinstance(data, dict)
        self.assertIs(data.get("healthy"), True)
        checks = data.get("checks")
        self.assertIsInstance(checks, list)
        self.assertTrue(checks)

    def test_capabilities_local_schema_compact(self) -> None:
        command, result, payload = self._invoke_cli(
            "capabilities",
            "--local",
            "--schema",
            "--no-input",
            "--output",
            "json",
            "--compact",
        )
        if result.returncode != 0 or payload.get("ok") is not True:
            self.fail(
                f"CLI command failed: {' '.join(command)}\n"
                f"exit={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
            )
        self.assertEqual(len(result.stdout.splitlines()), 1)
        data = payload.get("data")
        self.assertIsInstance(data, dict)
        assert isinstance(data, dict)
        scope = data.get("scope")
        self.assertIsInstance(scope, dict)
        assert isinstance(scope, dict)
        self.assertIs(scope.get("local"), True)
        self.assertIs(scope.get("schema"), True)
        cli = data.get("environment", {}).get("capabilities", {}).get("cli")
        self.assertIsInstance(cli, dict)
        assert isinstance(cli, dict)
        self.assertIsInstance(cli.get("global_options"), dict)
        self.assertTrue(cli["global_options"])

    def test_access_show(self) -> None:
        route_name = self._require_live_route()
        payload = self._run_cli_json("access", "show", "--route", route_name)

        self.assertEqual(payload["meta"]["command"], "gpustackctl access show")
        self.assertEqual(payload["data"]["route"]["name"], route_name)
        self.assertEqual(
            payload["data"]["access"]["access_url"], f"{self.public_base}/v1"
        )
        warning_codes = {item["code"] for item in payload["warnings"]}
        self.assertIn("api_key_value_unavailable", warning_codes)

    def test_models_status(self) -> None:
        route_name = self._require_live_route()
        payload = self._run_cli_json("models", "status", "--route", route_name)

        self.assertEqual(payload["meta"]["command"], "gpustackctl models status")
        # Status includes every route of the model; the selector is not a sort key.
        selected_routes = [
            route
            for route in payload["data"]["routes"]
            if route.get("route_name") == route_name
        ]
        self.assertEqual(len(selected_routes), 1)
        expected_route = self._get_route(route_name)
        self.assertIsNotNone(expected_route)
        assert expected_route is not None
        selected = selected_routes[0]
        self.assertEqual(selected["route_id"], expected_route["id"])
        self.assertTrue(
            any(
                target.get("model_id") == payload["data"]["model"]["id"]
                for target in selected["targets"]
            )
        )
        instance_count = int(payload["data"]["instance_summary"]["count"])
        if int(payload["data"]["model"].get("replicas") or 0) > 0:
            self.assertGreaterEqual(instance_count, 1)
        else:
            self.assertEqual(payload["data"]["lifecycle_state"], "stopped")

    def test_models_logs(self) -> None:
        route_name = self._require_live_route()
        status_payload = self._run_cli_json("models", "status", "--route", route_name)
        if int(status_payload["data"]["instance_summary"]["count"]) <= 0:
            self.skipTest(
                "Selected live route is currently idle; models logs smoke requires at least one model instance."
            )
        payload = self._run_cli_json(
            "models", "logs", "--route", route_name, "--tail", "5"
        )

        self.assertEqual(payload["meta"]["command"], "gpustackctl models logs")
        self.assertTrue(payload["data"]["logs"]["line_count"] >= 1)
        self.assertTrue(bool(payload["data"]["logs"]["text"]))
        warning_codes = {item["code"] for item in payload["warnings"]}
        self.assertTrue(
            warning_codes.issubset(
                {
                    "log_options_endpoint_unavailable",
                    "log_options_lookup_failed",
                    "log_sample_may_be_truncated",
                }
            )
        )

    def test_deploy_plan_huggingface(self) -> None:
        payload = self._run_deploy_plan_smoke(source="huggingface", model=self.hf_model)

        self.assertEqual(payload["meta"]["command"], "gpustackctl deploy plan")
        self.assertEqual(payload["data"]["requested"]["source"], "huggingface")
        self.assertIn("plan_id", payload["data"])
        self.assertIn("plan_hash", payload["data"])
        self._assert_deploy_plan_reviewed_spec(payload, source="huggingface")

    def test_deploy_plan_modelscope(self) -> None:
        payload = self._run_deploy_plan_smoke(
            source="modelscope", model=self.modelscope_model
        )

        self.assertEqual(payload["meta"]["command"], "gpustackctl deploy plan")
        self.assertEqual(payload["data"]["requested"]["source"], "modelscope")
        self._assert_deploy_plan_reviewed_spec(payload, source="modelscope")

    def test_deploy_plan_local_path(self) -> None:
        local_path_model = self._require_live_local_path_model()
        payload = self._run_deploy_plan_smoke(
            source="local_path", model=local_path_model
        )

        self.assertEqual(payload["meta"]["command"], "gpustackctl deploy plan")
        self.assertEqual(payload["data"]["requested"]["source"], "local_path")
        self.assertEqual(payload["data"]["requested"]["model"], local_path_model)
        self._assert_deploy_plan_reviewed_spec(payload, source="local_path")

    def test_access_create_scoped_key_and_cleanup(self) -> None:
        if os.environ.get("GPUSTACK_LIVE_RUN_SCOPED_KEY") != "1":
            _skip_or_fail(
                "Set GPUSTACK_LIVE_RUN_SCOPED_KEY=1 (or use --scoped-key) to create and delete a temporary API key."
            )
        route_name = self._require_live_route()
        route_payload = self._get_route(route_name)
        ready_targets = (
            int(route_payload.get("ready_targets") or 0) if route_payload else 0
        )
        key_name = f"gpustackctl-live-smoke-{int(time.time())}"
        command, result, payload = self._invoke_cli(
            "access",
            "create",
            "--yes",
            "--route",
            route_name,
            "--key-name",
            key_name,
            "--expires-in",
            "120",
        )
        if result.returncode != 0 or payload.get("ok") is not True:
            if _is_scoped_key_scope_unsupported(payload):
                _skip_or_fail(_scoped_key_scope_unsupported_message(payload))
            self.fail(
                f"CLI command failed: {' '.join(command)}\n"
                f"exit={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
            )

        api_key = payload["data"]["api_key"]
        key_id = api_key["id"]
        key_value = api_key["value"]
        self.assertIsInstance(key_id, int)
        self.assertIsInstance(key_value, str)
        self.assertEqual(payload["data"]["route"]["name"], route_name)
        self.assertEqual(
            payload["data"]["access"]["access_url"], f"{self.public_base}/v1"
        )

        try:
            models_payload = _request_json(
                f"{self.public_base}/v1/models",
                token=key_value,
                organization_id=self.organization_id,
            )
            items = models_payload.get("data")
            self.assertIsInstance(items, list)
            visible_ids = {item.get("id") for item in items if isinstance(item, dict)}
            if ready_targets > 0:
                self.assertIn(payload["data"]["access"]["model"], visible_ids)
        finally:
            self._run_cli_json(
                "api-keys", "delete", "--id", str(key_id), "--yes", retries=0
            )

    def test_isolated_route_key_lifecycle(self) -> None:
        if os.environ.get("GPUSTACK_LIVE_RUN_ROUTE_KEY") != "1":
            _skip_or_fail(
                "Set GPUSTACK_LIVE_RUN_ROUTE_KEY=1 (or use --isolated-writes) for temporary route/key writes."
            )
        evidence = os.environ.get("GPUSTACK_LIVE_CONTROL_EVIDENCE_FILE")
        if not evidence:
            _skip_or_fail(
                "Set GPUSTACK_LIVE_CONTROL_EVIDENCE_FILE to a new private report path."
            )
        from tests.live.route_key_acceptance import run_route_key_case

        def invoke(*args):
            _, result, payload = self._invoke_cli(
                *map(str, args), "--no-input", "--output", "json", timeout=45
            )
            return result.returncode, payload

        report = run_route_key_case(invoke, evidence_path=Path(evidence))
        self.assertTrue(report["passed"], json.dumps(report, ensure_ascii=False))

    def test_readiness_environment_has_ready_route(self) -> None:
        route_name = self._require_live_route()
        route_payload = self._get_route(route_name)
        if route_payload is None:
            _skip_or_fail(
                f"GPUStack route {route_name!r} was not visible during readiness check."
            )
        if not _route_payload_has_targets(route_payload):
            _skip_or_fail(_readiness_route_gap_message(route_name, route_payload))

        command, result, payload = self._invoke_cli(
            "models", "status", "--route", route_name
        )
        if result.returncode != 0 or payload.get("ok") is not True:
            self.fail(
                f"CLI command failed: {' '.join(command)}\n"
                f"exit={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
            )
        status_payload = payload["data"]
        if not _route_payload_has_ready_target(
            route_payload
        ) or not _model_status_payload_is_ready(status_payload):
            _skip_or_fail(_readiness_status_gap_message(route_payload, status_payload))

        self.assertEqual(status_payload["lifecycle_state"], "ready")
        self.assertGreaterEqual(
            int(status_payload["model"].get("ready_replicas") or 0),
            int(status_payload["model"].get("replicas") or 0),
        )

    def test_deploy_apply_huggingface_and_cleanup(self) -> None:
        if not _live_apply_enabled():
            self.skipTest(
                "Set GPUSTACK_LIVE_RUN_DEPLOY_APPLY=1 to run real deploy/apply live tests."
            )
        self._exercise_live_deploy_apply(
            source="huggingface",
            model=self.hf_model,
            resolve_first=True,
        )

    def test_deploy_apply_modelscope_and_cleanup(self) -> None:
        if not _live_apply_enabled():
            self.skipTest(
                "Set GPUSTACK_LIVE_RUN_DEPLOY_APPLY=1 to run real deploy/apply live tests."
            )
        self._exercise_live_deploy_apply(
            source="modelscope",
            model=self.modelscope_model,
            resolve_first=True,
        )

    def test_deploy_apply_local_path_and_cleanup(self) -> None:
        if not _live_apply_enabled():
            self.skipTest(
                "Set GPUSTACK_LIVE_RUN_DEPLOY_APPLY=1 to run real deploy/apply live tests."
            )
        local_path_model = self._require_live_local_path_model()
        self._exercise_live_deploy_apply(source="local_path", model=local_path_model)

    def test_deploy_apply_rechecks_original_plan_and_cleanup(self) -> None:
        if not _live_apply_enabled():
            self.skipTest(
                "Set GPUSTACK_LIVE_RUN_DEPLOY_APPLY=1 to run real deploy/apply live tests."
            )
        self._exercise_server_recheck_apply()


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        _skip_or_fail(f"Missing required live test environment variable {name}.")
    return value


def _is_retryable_failure(payload: dict[str, Any]) -> bool:
    errors = payload.get("errors")
    if not isinstance(errors, list) or not errors:
        return False
    first = errors[0]
    if not isinstance(first, dict):
        return False
    code = first.get("code")
    if code == "remote_unavailable":
        return True
    if code != "api_error":
        return False
    details = first.get("details")
    if not isinstance(details, dict):
        return False
    haystack = json.dumps(details, ensure_ascii=True).lower()
    return any(
        needle in haystack
        for needle in (
            "connection refused",
            "timed out",
            "temporarily unavailable",
            "failed to establish a new connection",
        )
    )


def _select_route_name(items: list[Any]) -> str | None:
    idle_fallback: str | None = None
    for item in items:
        if not isinstance(item, dict):
            continue
        route_name = item.get("name")
        if not isinstance(route_name, str) or not route_name:
            continue
        ready_targets = int(item.get("ready_targets") or 0)
        if ready_targets > 0:
            return route_name
        targets = int(item.get("targets") or 0)
        if targets > 0 and idle_fallback is None:
            idle_fallback = route_name
    return idle_fallback


def _has_active_gpu_filters(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    return any(item not in (None, "", [], {}) for item in value.values())


def _catalog_specs_prove_cluster_filtering(
    unscoped_specs: list[Any],
    impossible_cluster_specs: list[Any],
) -> bool:
    """Return true only when a filtered Catalog spec disappears under cluster scope."""

    unscoped_filtered = {
        json.dumps(spec, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        for spec in unscoped_specs
        if isinstance(spec, dict) and _has_active_gpu_filters(spec.get("gpu_filters"))
    }
    if not unscoped_filtered:
        return False
    impossible_identities = {
        json.dumps(spec, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        for spec in impossible_cluster_specs
        if isinstance(spec, dict)
    }
    return bool(unscoped_filtered - impossible_identities)


def _route_payload_has_ready_target(route_payload: dict[str, Any]) -> bool:
    return (_int_value(route_payload.get("ready_targets")) or 0) > 0


def _route_payload_has_targets(route_payload: dict[str, Any]) -> bool:
    return (_int_value(route_payload.get("targets")) or 0) > 0


def _model_status_payload_is_ready(payload: dict[str, Any]) -> bool:
    model = payload.get("model")
    if not isinstance(model, dict):
        return False
    replicas = _int_value(model.get("replicas")) or 0
    ready_replicas = _int_value(model.get("ready_replicas")) or 0
    if replicas <= 0 or ready_replicas < replicas:
        return False
    if payload.get("lifecycle_state") != "ready":
        return False
    routes = payload.get("routes")
    if not isinstance(routes, list) or not routes:
        return False
    return any(_route_status_payload_is_ready(item) for item in routes)


def _route_status_payload_is_ready(route_payload: Any) -> bool:
    if not isinstance(route_payload, dict):
        return False
    targets = route_payload.get("targets")
    if not isinstance(targets, list) or not targets:
        return False
    active_target_count = _int_value(route_payload.get("active_target_count")) or 0
    if active_target_count <= 0:
        return False
    return any(
        isinstance(item, dict) and item.get("state") == "active" for item in targets
    )


def _readiness_route_gap_message(
    route_name: str,
    route_payload: dict[str, Any],
) -> str:
    return (
        "No existing GPUStack route reports ready targets for readiness live smoke. "
        f"route={route_name!r} targets={route_payload.get('targets')} "
        f"ready_targets={route_payload.get('ready_targets')}. "
        "Fix server/worker/runtime readiness propagation or pin GPUSTACK_LIVE_ROUTE "
        "to a route that already has a ready target before running HF/local_path apply gates."
    )


def _readiness_status_gap_message(
    route_payload: dict[str, Any],
    payload: dict[str, Any],
) -> str:
    model = payload.get("model") if isinstance(payload.get("model"), dict) else {}
    instances = (
        payload.get("instances") if isinstance(payload.get("instances"), list) else []
    )
    routes = payload.get("routes") if isinstance(payload.get("routes"), list) else []
    instance_states = [
        item.get("state")
        for item in instances
        if isinstance(item, dict) and item.get("state")
    ]
    route_target_states = [
        target.get("state")
        for route in routes
        if isinstance(route, dict)
        for target in route.get("targets", [])
        if isinstance(target, dict) and target.get("state")
    ]
    return (
        "Existing GPUStack model route is visible but not ready under models status. "
        f"route={route_payload.get('name')!r} targets={route_payload.get('targets')} "
        f"ready_targets={route_payload.get('ready_targets')}. "
        f"model={model.get('name')!r} lifecycle_state={payload.get('lifecycle_state')!r} "
        f"ready_replicas={model.get('ready_replicas')} replicas={model.get('replicas')} "
        f"instance_states={instance_states} route_target_states={route_target_states}. "
        "Inspect GPUStack server/worker logs and runtime health-check reachability before rerunning destructive apply gates."
    )


def _select_local_path_model(items: list[Any]) -> str | None:
    candidates: list[tuple[int, int, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("state") not in (None, "ready") and not model_file_ready(item):
            continue
        progress = _float_value(item.get("download_progress"))
        if progress is not None and progress < 100.0:
            continue
        path = _first_absolute_model_path(item)
        if path is None:
            continue
        source = _string_value(item.get("source")) or ""
        source_rank = {"local_path": 0, "model_scope": 1, "huggingface": 2}.get(
            source, 3
        )
        size = _int_value(item.get("size")) or 10**18
        candidates.append((size, source_rank, path))
    if not candidates:
        return None
    return sorted(candidates)[0][2]


def _first_absolute_model_path(item: dict[str, Any]) -> str | None:
    return absolute_model_file_path(item)


def _resolve_live_backend_override(
    source: str,
    *,
    default_backend: str | None,
    huggingface_backend: str | None,
    modelscope_backend: str | None,
    local_path_backend: str | None,
) -> str | None:
    if source == "huggingface" and huggingface_backend:
        return huggingface_backend
    if source == "modelscope" and modelscope_backend:
        return modelscope_backend
    if source == "local_path" and local_path_backend:
        return local_path_backend
    return default_backend


def _extract_cleanup_model_identity(
    payload: dict[str, Any],
) -> tuple[int | None, str | None]:
    if payload.get("ok") is True:
        return _extract_model_identity(payload.get("data"))

    details = _first_error_details(payload)
    if not details:
        return None, None

    model_id, model_name = _extract_model_identity(details)
    if model_id is not None and model_name:
        return model_id, model_name

    if _is_wait_timeout(payload):
        return None, None

    model_id = _int_value(details.get("model_id"))
    model_name = _string_value(details.get("model_name"))
    if model_id is not None and model_name:
        return model_id, model_name
    return None, None


def _is_wait_timeout(payload: dict[str, Any]) -> bool:
    errors = payload.get("errors")
    if not isinstance(errors, list) or not errors:
        return False
    first = errors[0]
    return isinstance(first, dict) and first.get("code") == "wait_timeout"


def _is_scoped_key_scope_unsupported(payload: dict[str, Any]) -> bool:
    errors = payload.get("errors")
    if not isinstance(errors, list) or not errors:
        return False
    first = errors[0]
    if not isinstance(first, dict) or first.get("code") != "dependency_error":
        return False
    details = first.get("details")
    if not isinstance(details, dict):
        return False
    actual_scope = details.get("actual_scope")
    actual_allowed = details.get("actual_allowed_model_names")
    expected_allowed = details.get("expected_allowed_model_names")
    cleanup = details.get("cleanup")
    return (
        actual_scope == []
        and isinstance(actual_allowed, list)
        and sorted(actual_allowed) == sorted(expected_allowed or [])
        and isinstance(cleanup, dict)
        and cleanup.get("succeeded") is True
    )


def _scoped_key_scope_unsupported_message(payload: dict[str, Any]) -> str:
    details = _first_error_details(payload)
    api_key_id = details.get("api_key_id")
    return (
        "GPUStack created an allowed_model_names-limited key but did not expose "
        'scope=["inference"]. The temporary key was deleted; this GPUStack '
        f"server cannot validate scoped inference key live smoke. api_key_id={api_key_id}"
    )


def _handle_scoped_key_gap_during_apply(payload: dict[str, Any]) -> None:
    message = _scoped_key_scope_unsupported_message(payload)
    if _strict_live_enabled():
        raise AssertionError(message)
    print(f"WARNING: {message}", file=sys.stderr)


def _is_missing_model_delete(
    payload: dict[str, Any],
    *,
    model_name: str | None,
    model_id: int | None,
) -> bool:
    errors = payload.get("errors")
    if not isinstance(errors, list) or not errors:
        return False
    first = errors[0]
    if not isinstance(first, dict):
        return False
    if first.get("code") == "remote_not_found" and model_id is not None:
        return True
    if first.get("code") != "validation_error":
        return False
    details = first.get("details")
    if not isinstance(details, dict):
        return False
    if model_name and details.get("name") == model_name:
        return True
    return model_id is not None and details.get("id") == model_id


def _extract_model_identity(payload: Any) -> tuple[int | None, str | None]:
    if not isinstance(payload, dict):
        return None, None
    model = payload.get("model")
    if isinstance(model, dict):
        payload = model
    return _int_value(payload.get("id")), _string_value(payload.get("name"))


def _first_error_code(payload: dict[str, Any]) -> str | None:
    errors = payload.get("errors")
    if not isinstance(errors, list) or not errors:
        return None
    first = errors[0]
    if not isinstance(first, dict):
        return None
    code = first.get("code")
    return code if isinstance(code, str) else None


def _first_error_details(payload: dict[str, Any]) -> dict[str, Any]:
    errors = payload.get("errors")
    if not isinstance(errors, list) or not errors:
        return {}
    first = errors[0]
    if not isinstance(first, dict):
        return {}
    details = first.get("details")
    if not isinstance(details, dict):
        return {}
    return details


def _int_value(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
    return None


def _float_value(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if text:
            try:
                return float(text)
            except ValueError:
                return None
    return None


def _string_value(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _request_json(
    url: str,
    *,
    token: str,
    method: str = "GET",
    organization_id: str | None = None,
) -> dict[str, Any]:
    response = _request(
        url,
        token=token,
        method=method,
        expect_status={200},
        organization_id=organization_id,
    )
    try:
        payload = json.loads(response.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise AssertionError(f"Expected JSON response from {url!r}.") from exc
    if not isinstance(payload, dict):
        raise AssertionError(f"Expected JSON object response from {url!r}.")
    return payload


def _request(
    url: str,
    *,
    token: str,
    method: str = "GET",
    expect_status: set[int],
    organization_id: str | None = None,
    retries: int = 4,
) -> bytes:
    # Only supplementary Server API observations use this helper. All mutations
    # and the deployment acceptance workflow go through public CLI commands.
    if method != "GET":
        raise AssertionError(
            "Server probes are read-only; use the public CLI for mutations."
        )
    headers = {"Authorization": f"Bearer {token}"}
    if organization_id:
        headers["X-Organization-Id"] = organization_id
    parsed = parse.urlsplit(url)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    connection_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        connection = connection_cls(parsed.hostname, port, timeout=15)
        try:
            connection.request(method, path, headers=headers)
            response = connection.getresponse()
            status = response.status
            body = response.read()
        except Exception as exc:  # pragma: no cover - live retry path
            last_error = exc
            if attempt < retries:
                time.sleep(1.0)
                continue
            _skip_or_fail(
                f"GPUStack service is not reachable for live smoke tests: {method} {url}",
                cause=exc,
            )
        finally:
            connection.close()
        if status not in expect_status:
            raise AssertionError(
                f"Unexpected HTTP {status} for {method} {url}: {body.decode('utf-8', errors='replace')}"
            )
        return body
    if last_error is not None:  # pragma: no cover - defensive
        raise last_error
    raise AssertionError(f"Request did not complete for {method} {url}.")


if __name__ == "__main__":
    unittest.main()
