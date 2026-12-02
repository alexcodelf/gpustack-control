"""Live GPUStack Server v2.3.1 end-to-end test suite.

Runs standalone with:
    RUN_GPUSTACK_LIVE=1 .venv/bin/pytest tests/live/test_v231_live_e2e.py -v

When RUN_GPUSTACK_LIVE != "1", all tests skip immediately without reading .env
or contacting any server.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.core.redaction import (
    redact_error_payload,
    redact_sensitive_fields,
    redact_url_credentials,
)
from gpustack_ctl.core.urls import derive_public_server_base
from gpustack_ctl.models.model_file_observation import (
    absolute_model_file_path,
    model_file_ready,
)

_NON_LLM_CATEGORIES = frozenset({"embedding", "rerank", "reranker", "decision"})
_CREDENTIAL_URL_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>/@:]+:[^\s\"'<>/@]+@"
)
_RAW_BEARER_RE = re.compile(
    r"\bBearer\s+(?!\[REDACTED|<REDACTED)(?=\S*[0-9_-])[A-Za-z0-9._~+/=-]{8,}",
    re.IGNORECASE,
)


def _live_enabled() -> bool:
    return os.environ.get("RUN_GPUSTACK_LIVE") == "1"


def _readonly_enabled() -> bool:
    return os.environ.get("GPUSTACK_LIVE_READONLY") == "1"


def _strict_live_enabled() -> bool:
    return os.environ.get("GPUSTACK_LIVE_STRICT") == "1"


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    text = raw.strip()
    if not text:
        return default
    return float(text)


def _int_value(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
    return None


def _float_value(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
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


def _load_dotenv_if_live(dotenv_path: Path | None = None) -> dict[str, str]:
    """Parse repo-root .env in-process ONLY when RUN_GPUSTACK_LIVE=1.

    - Never sets RUN_GPUSTACK_LIVE from .env.
    - Never overrides pre-existing os.environ keys or mutates os.environ.
    - Returns parsed values so credentials are passed solely via subprocess env.
    """
    if not _live_enabled():
        return {}
    path = dotenv_path or (ROOT / ".env")
    if not path.is_file():
        return {}
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key == "RUN_GPUSTACK_LIVE":
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key in os.environ:
            continue
        parsed[key] = value
    return parsed


def _first_error(payload: dict[str, Any]) -> dict[str, Any]:
    errors = payload.get("errors")
    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
        return errors[0]
    return {}


def _is_forbidden_403(payload: dict[str, Any], returncode: int) -> bool:
    if returncode != 4:
        return False
    err = _first_error(payload)
    code = err.get("code")
    details = err.get("details") if isinstance(err.get("details"), dict) else {}
    return (
        code in {"api_error", "remote_access_denied"}
        and details.get("status_code") == 403
    )


def _is_retryable_failure(payload: dict[str, Any]) -> bool:
    err = _first_error(payload)
    code = err.get("code")
    if code == "remote_unavailable":
        return True
    if code != "api_error":
        return False
    details = err.get("details")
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
        path = absolute_model_file_path(item)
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


@unittest.skipUnless(
    _live_enabled(),
    "Set RUN_GPUSTACK_LIVE=1 to run live v2.3.1 E2E tests.",
)
class LiveV231E2ETests(unittest.TestCase):
    """End-to-end live verification against a GPUStack v2.3.1 server."""

    maxDiff = None

    python: str
    gpustack_url: str
    gpustack_api_key: str
    inference_api_key: str | None
    organization_id: str | None
    public_base: str
    cluster_selector: str | None
    wait_timeout_seconds: float
    wait_interval_seconds: float
    cli_command: list[str]
    _state_tempdir: tempfile.TemporaryDirectory[str] | None = None
    _redaction_url_tokens: tuple[str, ...] = ()

    @classmethod
    def setUpClass(cls) -> None:
        cls.python = os.environ.get("GPUSTACK_LIVE_PYTHON", sys.executable)
        dotenv = _load_dotenv_if_live()
        url = os.environ.get("GPUSTACK_URL") or dotenv.get("GPUSTACK_URL")
        api_key = os.environ.get("GPUSTACK_API_KEY") or dotenv.get("GPUSTACK_API_KEY")
        inference_api_key = os.environ.get("GPUSTACK_INFERENCE_API_KEY") or dotenv.get(
            "GPUSTACK_INFERENCE_API_KEY"
        )
        org_id = os.environ.get("GPUSTACK_ORGANIZATION_ID") or dotenv.get(
            "GPUSTACK_ORGANIZATION_ID"
        )
        if not url:
            cls._skip_or_fail("Missing required live test setting GPUSTACK_URL.")
        if not api_key:
            cls._skip_or_fail("Missing required live test setting GPUSTACK_API_KEY.")

        cls.gpustack_url = url
        cls.gpustack_api_key = api_key
        cls.inference_api_key = (
            inference_api_key.strip()
            if isinstance(inference_api_key, str) and inference_api_key.strip()
            else None
        )
        cls.organization_id = org_id
        cls.public_base = derive_public_server_base(url)
        cls.cluster_selector = os.environ.get("GPUSTACK_LIVE_CLUSTER")
        cls.wait_timeout_seconds = _float_env("GPUSTACK_LIVE_WAIT_TIMEOUT", 600.0)
        cls.wait_interval_seconds = _float_env("GPUSTACK_LIVE_WAIT_INTERVAL", 2.0)

        parsed = urlsplit(url)
        url_tokens: list[str] = []
        for candidate in (
            url,
            url.rstrip("/"),
            cls.public_base,
            cls.public_base.rstrip("/"),
            parsed.netloc,
            parsed.hostname or "",
        ):
            if candidate and candidate not in url_tokens:
                url_tokens.append(candidate)
        url_tokens.sort(key=len, reverse=True)
        cls._redaction_url_tokens = tuple(url_tokens)

        if not os.environ.get("GPUSTACKCTL_STATE_DIR"):
            cls._state_tempdir = tempfile.TemporaryDirectory(
                prefix="gpustackctl-live-v231-"
            )

        cls._assert_python_ready()
        cls.cli_command = cls._resolve_cli_command()
        cls._assert_service_reachable()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._state_tempdir is not None:
            cls._state_tempdir.cleanup()
            cls._state_tempdir = None

    @classmethod
    def _redact_text(cls, text: str) -> str:
        redacted = text
        api_key = getattr(cls, "gpustack_api_key", "")
        if api_key:
            redacted = redacted.replace(api_key, "[REDACTED]")
        inference_key = getattr(cls, "inference_api_key", None)
        if inference_key:
            redacted = redacted.replace(inference_key, "[REDACTED]")
        gpustack_url = getattr(cls, "gpustack_url", "")
        public_base = getattr(cls, "public_base", "")
        for token in getattr(cls, "_redaction_url_tokens", ()):
            replacement = (
                "<GPUSTACK_URL>"
                if token
                in {
                    gpustack_url,
                    gpustack_url.rstrip("/"),
                    public_base,
                    public_base.rstrip("/"),
                }
                else "<GPUSTACK_HOST>"
            )
            redacted = redacted.replace(token, replacement)
        return str(redact_url_credentials(redacted))

    @classmethod
    def _redact_payload(cls, payload: Any) -> Any:
        cleaned = redact_error_payload(redact_sensitive_fields(payload))
        text = json.dumps(cleaned, ensure_ascii=True, indent=2)
        return cls._redact_text(text)

    @classmethod
    def _skip_or_fail(
        cls, message: str, *, cause: BaseException | None = None
    ) -> NoReturn:
        safe_message = cls._redact_text(message)
        if _strict_live_enabled():
            if cause is not None:
                raise AssertionError(safe_message) from cause
            raise AssertionError(safe_message)
        if cause is not None:
            raise unittest.SkipTest(safe_message) from cause
        raise unittest.SkipTest(safe_message)

    @classmethod
    def _cli_env(cls) -> dict[str, str]:
        env = os.environ.copy()
        if os.environ.get("GPUSTACK_LIVE_CLI_BIN"):
            env.pop("PYTHONPATH", None)
            env.pop("PYTHONHOME", None)
        else:
            pythonpath = env.get("PYTHONPATH")
            env["PYTHONPATH"] = (
                str(SRC) if not pythonpath else f"{SRC}{os.pathsep}{pythonpath}"
            )
        env["GPUSTACK_URL"] = cls.gpustack_url
        env["GPUSTACK_API_KEY"] = cls.gpustack_api_key
        if getattr(cls, "inference_api_key", None):
            env["GPUSTACK_INFERENCE_API_KEY"] = cls.inference_api_key or ""
        else:
            env.pop("GPUSTACK_INFERENCE_API_KEY", None)
        if cls.organization_id:
            env["GPUSTACK_ORGANIZATION_ID"] = cls.organization_id
        else:
            env.pop("GPUSTACK_ORGANIZATION_ID", None)
        if cls._state_tempdir is not None and not env.get("GPUSTACKCTL_STATE_DIR"):
            env["GPUSTACKCTL_STATE_DIR"] = cls._state_tempdir.name
        return env

    @classmethod
    def _assert_python_ready(cls) -> None:
        result = subprocess.run(
            [cls.python, "-c", "import gpustack_ctl"],
            cwd=ROOT,
            env=cls._cli_env(),
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            cls._skip_or_fail(
                "Live E2E requires a Python environment that can import gpustack_ctl."
            )

    @classmethod
    def _resolve_cli_command(cls) -> list[str]:
        configured = os.environ.get("GPUSTACK_LIVE_CLI_BIN")
        if configured:
            executable = shutil.which(configured)
            if executable is None:
                raise AssertionError("GPUSTACK_LIVE_CLI_BIN must name an executable.")
            return [str(Path(executable).absolute())]
        return [cls.python, "-B", "-m", "gpustack_ctl"]

    @classmethod
    def _assert_service_reachable(cls) -> None:
        command = [*cls.cli_command, "clusters", "list", "--output", "json"]
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                env=cls._cli_env(),
                text=True,
                capture_output=True,
                check=False,
                timeout=30.0,
            )
        except subprocess.TimeoutExpired as exc:
            cls._skip_or_fail("Live GPUStack server preflight timed out.", cause=exc)
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            cls._skip_or_fail(
                f"Live server preflight returned non-JSON output (exit={result.returncode}): "
                f"{cls._redact_text(result.stderr or result.stdout)}",
                cause=exc,
            )
        if (
            result.returncode != 0
            or not isinstance(payload, dict)
            or payload.get("ok") is not True
        ):
            cls._skip_or_fail(
                f"Live server preflight failed (exit={result.returncode}): "
                f"{cls._redact_payload(payload)}"
            )

    def _invoke_cli(
        self,
        *args: str,
        stdin_text: str | None = None,
        timeout: float | None = 45.0,
        extra_secrets: tuple[str, ...] = (),
    ) -> tuple[list[str], subprocess.CompletedProcess[str], dict[str, Any]]:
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
        self._assert_no_raw_secrets(
            result.stdout,
            result.stderr,
            args=args,
            extra_secrets=extra_secrets,
        )
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            self.fail(
                self._redact_text(
                    f"CLI did not return JSON for {' '.join(args)}; "
                    f"exit={result.returncode}\nstdout={result.stdout}\nstderr={result.stderr}"
                )
            )
        if not isinstance(payload, dict):
            self.fail(
                self._redact_text(
                    f"CLI JSON result must be an object for {' '.join(args)}."
                )
            )
        return command, result, payload

    def _assert_no_raw_secrets(
        self,
        stdout: str,
        stderr: str,
        *,
        args: tuple[str, ...],
        extra_secrets: tuple[str, ...] = (),
    ) -> None:
        combined = stdout + "\n" + stderr
        checks: list[tuple[str, str]] = []
        if self.gpustack_api_key:
            checks.append(("GPUSTACK_API_KEY", self.gpustack_api_key))
        if getattr(self, "inference_api_key", None):
            checks.append(("GPUSTACK_INFERENCE_API_KEY", self.inference_api_key or ""))
        for idx, secret in enumerate(extra_secrets):
            if secret:
                checks.append((f"ephemeral_secret_{idx}", secret))
        parsed_url = urlsplit(self.gpustack_url)
        if parsed_url.password:
            checks.append(("GPUSTACK_URL password", parsed_url.password))
        if parsed_url.username or parsed_url.password:
            checks.append(("credentialed GPUSTACK_URL", self.gpustack_url))
        for label, token in checks:
            if token and token in combined:
                self.fail(f"CLI leaked {label} in output for command: {' '.join(args)}")
        if _CREDENTIAL_URL_RE.search(combined):
            self.fail(
                self._redact_text(
                    f"CLI leaked credential-embedded URL in output for command: {' '.join(args)}"
                )
            )
        if _RAW_BEARER_RE.search(combined):
            self.fail(
                self._redact_text(
                    f"CLI leaked raw Bearer credential in output for command: {' '.join(args)}"
                )
            )

    def _invoke_cli_with_retries(
        self,
        *args: str,
        retries: int = 2,
        stdin_text: str | None = None,
        timeout: float | None = 45.0,
        extra_secrets: tuple[str, ...] = (),
    ) -> tuple[list[str], subprocess.CompletedProcess[str], dict[str, Any]]:
        last_payload: dict[str, Any] = {}
        last_stderr = ""
        last_command: list[str] = [*self.cli_command, *args]
        for attempt in range(retries + 1):
            command, result, payload = self._invoke_cli(
                *args,
                stdin_text=stdin_text,
                timeout=timeout,
                extra_secrets=extra_secrets,
            )
            last_command = command
            last_payload = payload
            last_stderr = result.stderr
            if result.returncode == 0 and payload.get("ok") is True:
                return command, result, payload
            if not _is_retryable_failure(payload):
                return command, result, payload
            if attempt < retries:
                time.sleep(1.0)
        self._skip_or_fail(
            f"GPUStack service became unavailable during {' '.join(last_command)}\n"
            f"payload={self._redact_payload(last_payload)}\nstderr={self._redact_text(last_stderr)}"
        )

    def _run_cli_json(
        self,
        *args: str,
        retries: int = 2,
        stdin_text: str | None = None,
        timeout: float | None = 45.0,
        extra_secrets: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        full_args = args if "--output" in args else (*args, "--output", "json")
        command, result, payload = self._invoke_cli_with_retries(
            *full_args,
            retries=retries,
            stdin_text=stdin_text,
            timeout=timeout,
            extra_secrets=extra_secrets,
        )
        if result.returncode == 0 and payload.get("ok") is True:
            return payload
        self.fail(
            self._redact_text(
                f"CLI command failed: {' '.join(command)}\n"
                f"exit={result.returncode}\n"
                f"payload={self._redact_payload(payload)}\n"
                f"stderr={result.stderr}"
            )
        )
        return {}

    def _first_item(self, *list_args: str) -> dict[str, Any] | None:
        payload = self._run_cli_json(*list_args)
        data = payload.get("data") or {}
        items = data.get("items")
        if items is None and "models" in data:
            items = data.get("models")
        if not isinstance(items, list):
            return None
        for item in items:
            if isinstance(item, dict):
                return item
        return None

    def _discover_cluster_id(self) -> int | None:
        if self.cluster_selector and str(self.cluster_selector).isdigit():
            val = int(self.cluster_selector)
            if val > 0:
                return val
        payload = self._run_cli_json("clusters", "list")
        items = (payload.get("data") or {}).get("items") or []
        ready_default: int | None = None
        ready_any: int | None = None
        any_cluster: int | None = None
        for item in items:
            if not isinstance(item, dict):
                continue
            cid = _int_value(item.get("id"))
            if cid is None or cid <= 0:
                continue
            if any_cluster is None:
                any_cluster = cid
            if item.get("state") == "ready":
                if item.get("is_default") is True:
                    ready_default = cid
                if ready_any is None:
                    ready_any = cid
        return ready_default or ready_any or any_cluster

    def _run_cleanup_stack(
        self,
        cleanup_stack: list[tuple[str, dict[str, Any]]],
        run_prefix: str,
        *,
        extra_errors: list[str] | None = None,
    ) -> None:
        cleanup_errors: list[str] = list(extra_errors or ())
        for kind, meta in reversed(cleanup_stack):
            try:
                names = [
                    candidate
                    for candidate in (meta.get("name"), *(meta.get("alt_names") or ()))
                    if isinstance(candidate, str) and candidate
                ]
                if kind == "model":
                    self._cleanup_model(
                        model_id=meta.get("id"),
                        model_name=meta.get("name"),
                    )
                elif kind == "api_key":
                    self._cleanup_simple_resource(
                        "api-keys", item_id=meta.get("id"), names=names
                    )
                elif kind == "route":
                    self._cleanup_simple_resource(
                        "routes", item_id=meta.get("id"), names=names
                    )
            except Exception as exc:
                cleanup_errors.append(
                    self._redact_text(f"{kind} cleanup failed: {exc}")
                )

        # Verify zero residual test resources carrying run_prefix
        residual: list[str] = []
        for kind, args, items_key in (
            ("models", ("models", "list", "--search", run_prefix), "models"),
            ("routes", ("routes", "list", "--search", run_prefix), "items"),
            ("api-keys", ("api-keys", "list", "--search", run_prefix), "items"),
        ):
            _, result, payload = self._invoke_cli(*args, "--output", "json")
            if result.returncode == 0 and payload.get("ok") is True:
                data = payload.get("data") or {}
                items = data.get(items_key)
                if items is None:
                    items = data.get("items")
                if isinstance(items, list):
                    leftover = [
                        item.get("name") or item.get("id")
                        for item in items
                        if isinstance(item, dict)
                        and str(item.get("name", "")).startswith(run_prefix)
                    ]
                    if leftover:
                        residual.append(f"{kind}={leftover}")

        if cleanup_errors or residual:
            self.fail(
                self._redact_text(
                    f"Cleanup failures={cleanup_errors}; residual_resources={residual}"
                )
            )

    @staticmethod
    def _is_not_found_cleanup_error(payload: dict[str, Any]) -> bool:
        err = _first_error(payload)
        code = err.get("code")
        if code == "remote_not_found":
            return True
        if code == "validation_error":
            details = err.get("details")
            if isinstance(details, dict):
                reason = details.get("reason")
                if isinstance(reason, str) and reason.endswith("_not_found"):
                    return True
        return False

    def _cleanup_simple_resource(
        self,
        group: str,
        *,
        item_id: int | None = None,
        names: list[str] | tuple[str, ...] = (),
    ) -> None:
        if item_id is not None:
            command, result, payload = self._invoke_cli(
                group, "delete", "--id", str(item_id), "--yes", "--output", "json"
            )
            if result.returncode == 0 and payload.get("ok") is True:
                return
            if self._is_not_found_cleanup_error(payload):
                return
            raise AssertionError(
                self._redact_text(
                    f"Cleanup failed for {' '.join(command)}: {self._redact_payload(payload)}"
                )
            )

        for name in dict.fromkeys(names):
            command, result, payload = self._invoke_cli(
                group, "delete", "--name", name, "--yes", "--output", "json"
            )
            if result.returncode == 0 and payload.get("ok") is True:
                return
            if self._is_not_found_cleanup_error(payload):
                continue
            raise AssertionError(
                self._redact_text(
                    f"Cleanup failed for {' '.join(command)}: {self._redact_payload(payload)}"
                )
            )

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

    def _cleanup_model(self, *, model_id: int | None, model_name: str | None) -> None:
        if model_id is not None:
            selector = ("--id", str(model_id))
        elif model_name:
            selector = ("--name", model_name)
        else:
            return
        command, result, payload = self._invoke_cli(
            "models", "delete", "--yes", *selector, "--output", "json"
        )
        if result.returncode == 0 and payload.get("ok") is True:
            data = payload.get("data")
            if self._assert_delete_receipt(data):
                target_id = (
                    model_id if model_id is not None else _int_value(data.get("id"))
                )
                self._wait_for_model_cleanup_pending(
                    model_id=target_id, model_name=model_name
                )
            return
        err = _first_error(payload)
        if err.get("code") == "remote_not_found":
            return
        if err.get("code") == "validation_error":
            details = err.get("details") or {}
            if (
                model_name
                and details.get("name") == model_name
                and "model_ids" not in details
            ) or (model_id is not None and details.get("id") == model_id):
                return
        raise AssertionError(
            self._redact_text(
                f"Model cleanup failed for {' '.join(command)}: {self._redact_payload(payload)}"
            )
        )

    def _wait_for_model_cleanup_pending(
        self, *, model_id: int | None, model_name: str | None
    ) -> None:
        deadline = time.monotonic() + self.wait_timeout_seconds
        interval = max(self.wait_interval_seconds, 0.5)
        while True:
            if model_id is not None:
                command, result, payload = self._invoke_cli(
                    "models", "status", "--id", str(model_id), "--output", "json"
                )
                if (
                    result.returncode != 0
                    and _first_error(payload).get("code") == "remote_not_found"
                ):
                    return
                if (
                    result.returncode != 0 or payload.get("ok") is not True
                ) and not _is_retryable_failure(payload):
                    self.fail(
                        self._redact_text(
                            f"Model cleanup status poll failed for {' '.join(command)}: "
                            f"{self._redact_payload(payload)}"
                        )
                    )
            elif model_name:
                command, result, payload = self._invoke_cli(
                    "models", "list", "--search", model_name, "--output", "json"
                )
                if result.returncode == 0 and payload.get("ok") is True:
                    models = (payload.get("data") or {}).get("models", [])
                    if isinstance(models, list) and not any(
                        isinstance(item, dict) and item.get("name") == model_name
                        for item in models
                    ):
                        return
                elif not _is_retryable_failure(payload):
                    self.fail(
                        self._redact_text(
                            f"Model cleanup list poll failed for {' '.join(command)}: "
                            f"{self._redact_payload(payload)}"
                        )
                    )
            else:
                return
            if time.monotonic() >= deadline:
                self.fail(
                    f"Timed out waiting {self.wait_timeout_seconds}s for 202 async model cleanup "
                    f"(model_id={model_id}, model_name={model_name!r})."
                )
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(interval, remaining))

    # ------------------------------------------------------------------
    # 1. Read-Only & Server Version Checks
    # ------------------------------------------------------------------

    def test_config_check_probes_version_and_whoami(self) -> None:
        payload = self._run_cli_json(
            "config", "check", "--probes", "--check-tenant", "--no-input"
        )
        data = payload["data"]
        self.assertIs(data.get("healthy"), True)
        self.assertIs(data.get("read_only"), True)
        checks = {
            item["name"]: item
            for item in data.get("checks", [])
            if isinstance(item, dict) and "name" in item
        }
        self.assertIn("server_openapi", checks)
        self.assertEqual(checks["server_openapi"]["status"], "ok")
        self.assertIn("management_auth", checks)
        self.assertEqual(checks["management_auth"]["status"], "ok")
        self.assertIn("tenant_scope", checks)
        self.assertIn("server_probes", checks)

        observed_versions = [
            v
            for v in (
                checks["server_probes"].get("version"),
                checks["server_openapi"].get("server_version"),
            )
            if isinstance(v, str) and v.strip()
        ]
        if observed_versions:
            self.assertTrue(
                any("2.3.1" in ver for ver in observed_versions),
                f"Expected GPUStack v2.3.1 server version, observed {observed_versions!r}",
            )

        whoami = self._run_cli_json("config", "whoami")
        whoami_data = whoami["data"]
        self.assertIs(whoami_data.get("read_only"), True)
        self.assertTrue(
            whoami_data.get("principal") is not None
            or whoami_data.get("organizations") is not None
        )

    def test_capabilities_and_status_readonly(self) -> None:
        live_caps = self._run_cli_json("capabilities")
        self.assertIn("environment", live_caps["data"])

        _, local_res, local_caps = self._invoke_cli(
            "capabilities",
            "--local",
            "--schema",
            "--compact",
            "--no-input",
            "--output",
            "json",
        )
        self.assertEqual(local_res.returncode, 0, self._redact_text(local_res.stderr))
        self.assertIs(local_caps.get("ok"), True)
        self.assertEqual(len(local_res.stdout.splitlines()), 1)
        self.assertLess(len(local_res.stdout.encode("utf-8")), 250_000)
        self.assertIs(local_caps["data"]["scope"]["local"], True)
        self.assertIs(local_caps["data"]["scope"]["schema"], True)

        status_payload = self._run_cli_json("status")
        status_data = status_payload["data"]
        for key in ("clusters", "workers", "gpus", "models", "routes"):
            self.assertIn(key, status_data)

    def test_clusters_workers_gpus_backends_readonly(self) -> None:
        clusters = self._run_cli_json("clusters", "list")
        self.assertIsInstance(clusters["data"].get("items"), list)

        for enabled_flag in ("true", "false"):
            filtered = self._run_cli_json(
                "clusters", "list", "--gpu-instance-enabled", enabled_flag
            )
            self.assertIsInstance(filtered["data"].get("items"), list)

        first_cluster = self._first_item("clusters", "list")
        if first_cluster is not None:
            cid = str(first_cluster["id"])
            got = self._run_cli_json("clusters", "get", cid)
            self.assertEqual(got["data"]["resource"]["id"], first_cluster["id"])
            topo = self._run_cli_json("clusters", "topology", cid)
            self.assertIsInstance(topo["data"], dict)

            _, acc_res, acc_payload = self._invoke_cli(
                "clusters", "access", cid, "--output", "json"
            )
            if acc_res.returncode == 0:
                self.assertIs(acc_payload.get("ok"), True)
                self.assertIsInstance(acc_payload["data"].get("items"), list)
            else:
                self.assertTrue(
                    _is_forbidden_403(acc_payload, acc_res.returncode),
                    self._redact_payload(acc_payload),
                )

        workers = self._run_cli_json("workers", "list")
        self.assertIsInstance(workers["data"].get("items"), list)
        first_worker = self._first_item("workers", "list")
        if first_worker is not None:
            wid = str(first_worker["id"])
            worker_got = self._run_cli_json("workers", "get", wid)
            self.assertEqual(worker_got["data"]["resource"]["id"], first_worker["id"])

        gpus = self._run_cli_json("gpu-devices", "list")
        self.assertIsInstance(gpus["data"].get("items"), list)
        first_gpu = self._first_item("gpu-devices", "list")
        if first_gpu is not None:
            gid = str(first_gpu["id"])
            gpu_got = self._run_cli_json("gpu-devices", "get", gid)
            self.assertEqual(gpu_got["data"]["resource"]["id"], first_gpu["id"])

        backends = self._run_cli_json("backends", "list")
        self.assertIsInstance(backends["data"].get("items"), list)
        catalog_backends = self._run_cli_json("backends", "catalog")
        self.assertIsInstance(catalog_backends["data"].get("items"), list)
        first_backend = self._first_item("backends", "list")
        if first_backend is not None and _int_value(first_backend.get("id")):
            bid = str(first_backend["id"])
            backend_got = self._run_cli_json("backends", "get", bid)
            self.assertEqual(backend_got["data"]["resource"]["id"], first_backend["id"])

    def test_instances_routes_targets_and_api_keys_readonly(self) -> None:
        instances = self._run_cli_json("instances", "list")
        self.assertIsInstance(instances["data"].get("items"), list)
        first_instance = self._first_item("instances", "list")
        if first_instance is not None:
            iid = str(first_instance["id"])
            inst_get = self._run_cli_json("instances", "get", iid)
            self.assertIsInstance(inst_get["data"], dict)
            inst_cfg = self._run_cli_json(
                "instances", "get", iid, "--check-configuration"
            )
            self.assertIsInstance(inst_cfg["data"], dict)
            if first_instance.get("state") == "running":
                _, log_opt_res, log_opt_payload = self._invoke_cli(
                    "instances", "log-options", iid, "--output", "json"
                )
                if log_opt_res.returncode == 0:
                    self.assertIs(log_opt_payload.get("ok"), True)
                    self.assertIsInstance(log_opt_payload["data"], dict)

        routes = self._run_cli_json("routes", "list")
        self.assertIsInstance(routes["data"].get("items"), list)
        first_route = self._first_item("routes", "list")
        if first_route is not None:
            rid = str(first_route["id"])
            route_get = self._run_cli_json("routes", "get", rid)
            self.assertEqual(route_get["data"]["resource"]["id"], first_route["id"])
            policy_get = self._run_cli_json("routes", "policy", "get", rid)
            self.assertIsInstance(policy_get["data"]["resource"], dict)

        targets = self._run_cli_json("route-targets", "list")
        self.assertIsInstance(targets["data"].get("items"), list)

        keys = self._run_cli_json("api-keys", "list")
        self.assertIsInstance(keys["data"].get("items"), list)

    def test_models_discovery_readonly(self) -> None:
        models = self._run_cli_json("models", "list")
        self.assertIsInstance(models["data"].get("models"), list)

        catalog = self._run_cli_json("models", "catalog")
        self.assertIsInstance(catalog["data"].get("items"), list)

        pd_modes = self._run_cli_json("models", "pd-modes")
        self.assertIsInstance(pd_modes["data"].get("items"), list)

        draft_models = self._run_cli_json("models", "draft-models")
        self.assertIsInstance(draft_models["data"].get("items"), list)

        my_models = self._run_cli_json("models", "my-models")
        self.assertIsInstance(my_models["data"].get("items"), list)

        files = self._run_cli_json("models", "files")
        self.assertIsInstance(files["data"].get("items"), list)
        first_file = self._first_item("models", "files")
        if first_file is not None and _int_value(first_file.get("id")):
            file_get = self._run_cli_json("models", "file-get", str(first_file["id"]))
            self.assertIsInstance(file_get["data"], dict)

        first_model = self._first_item("models", "list")
        if first_model is not None and _int_value(first_model.get("id")):
            mid = str(first_model["id"])
            status_res = self._run_cli_json("models", "status", "--id", mid)
            self.assertEqual(status_res["data"]["model"]["id"], first_model["id"])
            inst_res = self._run_cli_json("instances", "list", "--model", mid)
            self.assertIsInstance(inst_res["data"].get("items"), list)

    def test_list_sort_by_live_probes(self) -> None:
        for group, items_key in (
            ("clusters", "items"),
            ("workers", "items"),
            ("models", "models"),
            ("routes", "items"),
        ):
            with self.subTest(group=group):
                payload = self._run_cli_json(group, "list", "--sort-by", "name")
                self.assertIsInstance(payload["data"].get(items_key), list)

    # ------------------------------------------------------------------
    # 2. Tier 3 High-Value Commands, --dry-run & Redaction
    # ------------------------------------------------------------------

    def test_tier3_model_providers_readonly(self) -> None:
        providers = self._run_cli_json("model-providers", "list")
        self.assertIsInstance(providers["data"].get("items"), list)
        first_provider = self._first_item("model-providers", "list")
        if first_provider is not None and _int_value(first_provider.get("id")):
            pid = str(first_provider["id"])
            got = self._run_cli_json("model-providers", "get", pid)
            self.assertEqual(got["data"]["resource"]["id"], first_provider["id"])

    def test_isolated_scoped_access_key_and_route_cleanup(self) -> None:
        if _readonly_enabled() or os.environ.get("GPUSTACK_LIVE_RUN_MUTATIONS") == "0":
            self.skipTest("Mutation lifecycle skipped in readonly/disabled mode.")

        run_prefix = f"e2e-v231-{uuid4().hex[:8]}"
        route_name = f"{run_prefix}-route"
        key_name = f"{run_prefix}-key"
        cleanup_stack: list[tuple[str, dict[str, Any]]] = []

        try:
            route_entry: dict[str, Any] = {"id": None, "name": route_name}
            cleanup_stack.append(("route", route_entry))
            route_created = self._run_cli_json(
                "routes",
                "create",
                "--name",
                route_name,
                "--description",
                "e2e v2.3.1 isolated route",
                "--yes",
            )
            route_id = route_created["data"]["resource"]["id"]
            route_entry["id"] = route_id

            key_entry: dict[str, Any] = {"id": None, "name": key_name}
            cleanup_stack.append(("api_key", key_entry))
            _, res, key_payload = self._invoke_cli(
                "access",
                "create",
                "--route",
                route_name,
                "--key-name",
                key_name,
                "--expires-in",
                "120",
                "--yes",
                "--output",
                "json",
            )
            if res.returncode == 0 and key_payload.get("ok") is True:
                api_key = key_payload["data"]["api_key"]
                key_id = api_key["id"]
                key_entry["id"] = key_id
                self.assertEqual(key_payload["data"]["route"]["name"], route_name)
            else:
                # Some servers disallow scoped keys with scope=["inference"]; fall back to api-keys create.
                key_created = self._run_cli_json(
                    "api-keys",
                    "create",
                    "--name",
                    key_name,
                    "--scope",
                    "inference",
                    "--allowed-model-name",
                    route_name,
                    "--expires-in",
                    "120",
                    "--yes",
                )
                key_id = key_created["data"]["resource"]["id"]
                key_entry["id"] = key_id

            key_read = self._run_cli_json("api-keys", "get", "--id", str(key_id))
            self.assertEqual(key_read["data"]["resource"]["name"], key_name)
        finally:
            self._run_cleanup_stack(cleanup_stack, run_prefix)

    @staticmethod
    def _is_deleted_record(record: dict[str, Any]) -> bool:
        return record.get("deleted_at") not in (None, "")

    def _discover_route_target_specs(self) -> list[tuple[str, list[dict[str, Any]]]]:
        """Group visible route targets by category, preferring ``llm``.

        A local model joins every category it lists, so a ``["vision", "llm"]``
        model can pair with an ``llm`` model. Records with ``deleted_at`` are
        skipped.
        """
        by_category: dict[str, list[dict[str, Any]]] = {}
        seen: set[tuple[Any, ...]] = set()

        def add(category: str, key: tuple[Any, ...], spec: dict[str, Any]) -> None:
            if (category, *key) in seen:
                return
            seen.add((category, *key))
            by_category.setdefault(category, []).append(spec)

        providers_payload = self._run_cli_json("model-providers", "list")
        for provider in (providers_payload.get("data") or {}).get("items") or []:
            if not isinstance(provider, dict) or self._is_deleted_record(provider):
                continue
            pid = _int_value(provider.get("id"))
            models = provider.get("models")
            if pid is None or pid <= 0 or not isinstance(models, list):
                continue
            for entry in models:
                if not isinstance(entry, dict) or self._is_deleted_record(entry):
                    continue
                model_name = _string_value(entry.get("name"))
                if not model_name:
                    continue
                category = (_string_value(entry.get("category")) or "llm").lower()
                add(
                    category,
                    ("provider", pid, model_name),
                    {"provider_id": pid, "overridden_model_name": model_name},
                )

        models_payload = self._run_cli_json("models", "list")
        for model in (models_payload.get("data") or {}).get("models") or []:
            if not isinstance(model, dict) or self._is_deleted_record(model):
                continue
            mid = _int_value(model.get("id"))
            if mid is None or mid <= 0:
                continue
            categories = [
                cat.strip().lower()
                for cat in (model.get("categories") or [])
                if isinstance(cat, str) and cat.strip()
            ] or ["llm"]
            for category in dict.fromkeys(categories):
                add(category, ("model", mid), {"model_id": mid})

        preferred_order = [
            *(["llm"] if "llm" in by_category else []),
            *(cat for cat in sorted(by_category) if cat != "llm"),
        ]
        return [(category, by_category[category]) for category in preferred_order]

    def _skip_route_target_mutations_if_disabled(self) -> None:
        if _readonly_enabled() or os.environ.get("GPUSTACK_LIVE_RUN_MUTATIONS") == "0":
            self.skipTest("Mutation lifecycle skipped in readonly/disabled mode.")

    def _create_isolated_targets_route(
        self,
        *,
        route_entry: dict[str, Any],
        cleanup_stack: list[tuple[str, dict[str, Any]]],
        category: str,
        target_specs: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]]]:
        """Create a run-owned route with ``target_specs``; return its ID and targets."""
        cleanup_stack.append(("route", route_entry))
        route_created = self._run_cli_json(
            "routes",
            "create",
            "--name",
            route_entry["name"],
            "--categories",
            category,
            "--description",
            "e2e v2.3.1 isolated route-targets test",
            "--yes",
        )
        route_id = route_created["data"]["resource"]["id"]
        route_entry["id"] = route_id

        self._run_cli_json(
            "routes",
            "update",
            "--id",
            str(route_id),
            "--targets-json",
            json.dumps(target_specs, ensure_ascii=True),
            "--yes",
        )
        listed = self._run_cli_json(
            "route-targets", "list", "--route-id", str(route_id)
        )
        targets = [
            item
            for item in (listed["data"].get("items") or [])
            if isinstance(item, dict) and _int_value(item.get("id"))
        ]
        self.assertEqual(len(targets), len(target_specs), self._redact_payload(listed))
        return str(route_id), targets

    def _clear_isolated_route_targets(self, route_entry: dict[str, Any]) -> list[str]:
        """Empty the route's targets before deletion; return cleanup errors."""
        if route_entry.get("id") is None:
            return []
        command, result, payload = self._invoke_cli(
            "routes",
            "update",
            "--id",
            str(route_entry["id"]),
            "--targets-json",
            "[]",
            "--yes",
            "--output",
            "json",
        )
        if result.returncode == 0 and payload.get("ok") is True:
            return []
        if self._is_not_found_cleanup_error(payload):
            return []
        return [
            self._redact_text(
                f"route targets cleanup failed for {' '.join(command)}: "
                f"exit={result.returncode} payload={self._redact_payload(payload)}"
            )
        ]

    def _finish_isolated_targets_route(
        self,
        route_entry: dict[str, Any],
        cleanup_stack: list[tuple[str, dict[str, Any]]],
        run_prefix: str,
    ) -> None:
        self._run_cleanup_stack(
            cleanup_stack,
            run_prefix,
            extra_errors=self._clear_isolated_route_targets(route_entry),
        )

    def _set_target_fallback(self, target_id: str, *codes: str) -> list[str] | None:
        flags = [arg for code in codes for arg in ("--status-code", code)] or [
            "--clear"
        ]
        payload = self._run_cli_json(
            "route-targets", "set-fallback", "--id", target_id, *flags, "--yes"
        )
        return payload["data"]["resource"].get("fallback_status_codes")

    def test_v231_isolated_single_target_route_targets_lifecycle(self) -> None:
        self._skip_route_target_mutations_if_disabled()
        candidates = self._discover_route_target_specs()
        if not candidates:
            self._skip_or_fail(
                "No visible model or model-provider targets available for isolated route-targets lifecycle."
            )
        category, entries = candidates[0]

        run_prefix = f"e2e-v231-{uuid4().hex[:8]}"
        cleanup_stack: list[tuple[str, dict[str, Any]]] = []
        route_entry: dict[str, Any] = {
            "id": None,
            "name": f"{run_prefix}-targets-route",
        }
        try:
            route_id, targets = self._create_isolated_targets_route(
                route_entry=route_entry,
                cleanup_stack=cleanup_stack,
                category=category,
                target_specs=[{**entries[0], "weight": 100}],
            )
            t1_id = str(targets[0]["id"])

            updated_t1 = self._run_cli_json(
                "route-targets",
                "update",
                "--id",
                t1_id,
                "--weight",
                "60",
                "--max-running-requests",
                "4",
                "--yes",
            )
            t1_res = updated_t1["data"]["resource"]
            self.assertEqual(t1_res.get("weight"), 60)
            self.assertEqual(t1_res.get("max_running_requests"), 4)

            self.assertEqual(self._set_target_fallback(t1_id, "5xx"), ["5xx"])
            t1_read = self._run_cli_json("route-targets", "get", "--id", t1_id)
            self.assertEqual(
                t1_read["data"]["resource"].get("fallback_status_codes"), ["5xx"]
            )
            self.assertIn(self._set_target_fallback(t1_id), (None, []))

            self._run_cli_json("route-targets", "delete", "--id", t1_id, "--yes")
            after_del = self._run_cli_json(
                "route-targets", "list", "--route-id", route_id
            )
            self.assertEqual(after_del["data"].get("items") or [], [])
        finally:
            self._finish_isolated_targets_route(route_entry, cleanup_stack, run_prefix)

    def test_v231_isolated_multi_target_fallback_exclusivity_and_partial_delete(
        self,
    ) -> None:
        self._skip_route_target_mutations_if_disabled()
        pair = next(
            (
                (category, entries[:2])
                for category, entries in self._discover_route_target_specs()
                if len(entries) >= 2
            ),
            None,
        )
        if pair is None:
            self._skip_or_fail(
                "Multi-target fallback exclusivity needs at least 2 visible "
                "same-category model or model-provider targets."
            )
        category, (first, second) = pair

        run_prefix = f"e2e-v231-{uuid4().hex[:8]}"
        cleanup_stack: list[tuple[str, dict[str, Any]]] = []
        route_entry: dict[str, Any] = {
            "id": None,
            "name": f"{run_prefix}-targets-route",
        }
        try:
            route_id, targets = self._create_isolated_targets_route(
                route_entry=route_entry,
                cleanup_stack=cleanup_stack,
                category=category,
                target_specs=[{**first, "weight": 70}, {**second, "weight": 30}],
            )
            t1, t2 = targets[0], targets[1]
            t1_id, t2_id = str(t1["id"]), str(t2["id"])

            self.assertEqual(self._set_target_fallback(t1_id, "5xx"), ["5xx"])
            self.assertEqual(
                sorted(self._set_target_fallback(t2_id, "4xx", "5xx") or []),
                ["4xx", "5xx"],
            )
            # Only one target per route may hold the fallback role.
            t1_after_peer = self._run_cli_json("route-targets", "get", "--id", t1_id)
            self.assertIn(
                t1_after_peer["data"]["resource"].get("fallback_status_codes"),
                (None, []),
            )
            self.assertIn(self._set_target_fallback(t2_id), (None, []))

            self._run_cli_json("route-targets", "delete", "--id", t2_id, "--yes")
            after_del = self._run_cli_json(
                "route-targets", "list", "--route-id", route_id
            )
            remaining_ids = [
                item.get("id")
                for item in (after_del["data"].get("items") or [])
                if isinstance(item, dict)
            ]
            self.assertEqual(remaining_ids, [t1["id"]])
        finally:
            self._finish_isolated_targets_route(route_entry, cleanup_stack, run_prefix)

    def test_tier3_non_llm_models_smoke(self) -> None:
        routes_payload = self._run_cli_json("routes", "list")
        items = routes_payload["data"].get("items") or []
        candidate_route: str | None = None
        for item in items:
            if not isinstance(item, dict):
                continue
            if (_int_value(item.get("ready_targets")) or 0) <= 0:
                continue
            categories = {
                str(cat).strip().lower()
                for cat in (item.get("categories") or [])
                if isinstance(cat, str)
            }
            if categories & _NON_LLM_CATEGORIES:
                candidate_route = _string_value(item.get("name"))
                if candidate_route:
                    break

        if not candidate_route:
            self._skip_or_fail(
                "No ready embedding/rerank/decision route provisioned on this live server."
            )

        if self.inference_api_key:
            smoke = self._run_cli_json(
                "models",
                "smoke",
                "--route",
                candidate_route,
                "--prompt",
                "e2e health probe",
            )
            self.assertIs(smoke.get("ok"), True)
            self.assertIs(smoke["data"].get("smoke_success"), True)
            return

        if _readonly_enabled() or os.environ.get("GPUSTACK_LIVE_RUN_MUTATIONS") == "0":
            self._skip_or_fail(
                "Non-LLM models smoke requires GPUSTACK_INFERENCE_API_KEY when live mutations are disabled."
            )

        run_prefix = f"e2e-v231-{uuid4().hex[:8]}"
        key_name = f"{run_prefix}-smoke-key"
        cleanup_stack: list[tuple[str, dict[str, Any]]] = []
        raw_key: str | None = None
        try:
            key_entry: dict[str, Any] = {"id": None, "name": key_name}
            cleanup_stack.append(("api_key", key_entry))
            _, res, key_payload = self._invoke_cli(
                "access",
                "create",
                "--route",
                candidate_route,
                "--key-name",
                key_name,
                "--expires-in",
                "120",
                "--yes",
                "--output",
                "json",
            )
            if res.returncode == 0 and key_payload.get("ok") is True:
                data_obj = key_payload.get("data") or {}
                api_key_obj = data_obj.get("api_key") or {}
                access_obj = data_obj.get("access") or {}
                key_entry["id"] = _int_value(api_key_obj.get("id"))
                raw_key = _string_value(api_key_obj.get("value")) or _string_value(
                    access_obj.get("api_key")
                )
            elif _is_forbidden_403(key_payload, res.returncode):
                self._skip_or_fail(
                    "Temporary inference key provisioning via access create is forbidden (HTTP 403) "
                    "and GPUSTACK_INFERENCE_API_KEY is unset."
                )
            else:
                fb_cmd, fb_res, fb_payload = self._invoke_cli(
                    "api-keys",
                    "create",
                    "--name",
                    key_name,
                    "--scope",
                    "inference",
                    "--allowed-model-name",
                    candidate_route,
                    "--expires-in",
                    "120",
                    "--yes",
                    "--output",
                    "json",
                )
                if fb_res.returncode == 0 and fb_payload.get("ok") is True:
                    res_obj = (fb_payload.get("data") or {}).get("resource") or {}
                    key_entry["id"] = _int_value(res_obj.get("id"))
                    raw_key = _string_value(res_obj.get("value"))
                elif _is_forbidden_403(fb_payload, fb_res.returncode) or _first_error(
                    fb_payload
                ).get("code") in {"validation_error", "user_action_required"}:
                    self._skip_or_fail(
                        f"Unable to provision scoped inference key for non-LLM smoke: "
                        f"{self._redact_payload(fb_payload)}"
                    )
                else:
                    self.fail(
                        self._redact_text(
                            f"Temporary inference key creation failed ({' '.join(fb_cmd)}): "
                            f"{self._redact_payload(fb_payload)}"
                        )
                    )

            self.assertTrue(
                bool(raw_key),
                "Scoped inference key creation did not return a usable secret.",
            )
            assert raw_key is not None
            smoke = self._run_cli_json(
                "models",
                "smoke",
                "--route",
                candidate_route,
                "--prompt",
                "e2e health probe",
                "--api-key-stdin",
                stdin_text=f"{raw_key}\n",
                extra_secrets=(raw_key,),
            )
            self.assertIs(smoke.get("ok"), True)
            self.assertIs(smoke["data"].get("smoke_success"), True)
        finally:
            self._run_cleanup_stack(cleanup_stack, run_prefix)

    def test_tier3_dry_run_across_discovered_resources(self) -> None:
        exercised = 0

        def assert_dry_run(args: list[str]) -> None:
            nonlocal exercised
            payload = self._run_cli_json(*args, "--dry-run")
            data = payload["data"]
            self.assertIs(data.get("dry_run"), True, self._redact_payload(payload))
            self.assertEqual(
                data.get("request_outcome"),
                "not_sent",
                self._redact_payload(payload),
            )
            exercised += 1

        model = self._first_item("models", "list")
        if model and _int_value(model.get("id")):
            with self.subTest(resource="models"):
                assert_dry_run(
                    [
                        "models",
                        "update",
                        "--id",
                        str(model["id"]),
                        "--description",
                        "e2e dry-run check",
                    ]
                )

        worker = self._first_item("workers", "list")
        if worker and _int_value(worker.get("id")):
            with self.subTest(resource="workers"):
                assert_dry_run(
                    [
                        "workers",
                        "update",
                        str(worker["id"]),
                        "--maintenance-message",
                        "e2e dry-run check",
                    ]
                )

        route = self._first_item("routes", "list")
        if route and _int_value(route.get("id")):
            with self.subTest(resource="routes"):
                assert_dry_run(
                    [
                        "routes",
                        "update",
                        str(route["id"]),
                        "--description",
                        "e2e dry-run check",
                    ]
                )

        target = self._first_item("route-targets", "list")
        if target and _int_value(target.get("id")):
            with self.subTest(resource="route-targets"):
                weight = _int_value(target.get("weight")) or 100
                assert_dry_run(
                    [
                        "route-targets",
                        "update",
                        str(target["id"]),
                        "--weight",
                        str(weight),
                    ]
                )

        api_key = self._first_item("api-keys", "list")
        if api_key and _int_value(api_key.get("id")):
            with self.subTest(resource="api-keys"):
                assert_dry_run(
                    [
                        "api-keys",
                        "update",
                        str(api_key["id"]),
                        "--description",
                        "e2e dry-run check",
                    ]
                )

        self.assertGreaterEqual(
            exercised, 1, "Expected at least one live resource for --dry-run."
        )

    @classmethod
    def _strip_documented_server_metadata(
        cls, payload: dict[str, Any], *, cmd_args: tuple[str, ...]
    ) -> dict[str, Any]:
        stripped = copy.deepcopy(payload)
        meta = stripped.get("meta")
        if isinstance(meta, dict):
            env_meta = meta.get("environment")
            if isinstance(env_meta, dict) and "server_url" in env_meta:
                if (
                    env_meta["server_url"] is not None
                    and env_meta["server_url"] != cls.public_base
                ):
                    raise AssertionError(
                        cls._redact_text(
                            f"meta.environment.server_url leaked unexpected URL: {env_meta['server_url']}"
                        )
                    )
                env_meta.pop("server_url", None)
            follow_up = meta.get("follow_up")
            if isinstance(follow_up, dict):
                target = follow_up.get("target")
                if isinstance(target, dict) and "server_url" in target:
                    if (
                        target["server_url"] is not None
                        and target["server_url"] != cls.public_base
                    ):
                        raise AssertionError(
                            cls._redact_text(
                                f"meta.follow_up.target.server_url leaked unexpected URL: {target['server_url']}"
                            )
                        )
                    target.pop("server_url", None)

        data = stripped.get("data")
        if isinstance(data, dict):
            if cmd_args[:1] == ("status",):
                identity = data.get("identity")
                if isinstance(identity, dict) and "server_url" in identity:
                    if (
                        identity["server_url"] is not None
                        and identity["server_url"] != cls.public_base
                    ):
                        raise AssertionError(
                            cls._redact_text(
                                f"data.identity.server_url leaked unexpected URL: {identity['server_url']}"
                            )
                        )
                    identity.pop("server_url", None)
            if cmd_args[:2] == ("workers", "list"):
                items = data.get("items")
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            for key in (
                                "ip",
                                "advertise_address",
                                "hostname",
                                "ifaces",
                            ):
                                item.pop(key, None)
        return stripped

    def test_secret_redaction_across_cli_outputs(self) -> None:
        secret_tokens = [self.gpustack_api_key]
        if self.inference_api_key:
            secret_tokens.append(self.inference_api_key)
        parsed_url = urlsplit(self.gpustack_url)
        if parsed_url.password:
            secret_tokens.append(parsed_url.password)
        if parsed_url.username or parsed_url.password:
            secret_tokens.append(self.gpustack_url)

        url_tokens = list(self._redaction_url_tokens)

        redaction_commands: tuple[tuple[str, ...], ...] = (
            ("capabilities", "--local"),
            ("status",),
            ("clusters", "list"),
            ("workers", "list"),
            ("models", "list"),
            ("routes", "list"),
            ("api-keys", "list"),
            ("model-providers", "list"),
        )
        for cmd_args in redaction_commands:
            with self.subTest(command=" ".join(cmd_args)):
                _, result, payload = self._invoke_cli(
                    *cmd_args,
                    "--output",
                    "json",
                    extra_secrets=tuple(secret_tokens),
                )
                combined = result.stdout + "\n" + result.stderr
                for token in secret_tokens:
                    if token:
                        self.assertNotIn(token, combined)
                self.assertIsNone(_CREDENTIAL_URL_RE.search(combined))
                self.assertIsNone(_RAW_BEARER_RE.search(combined))

                stripped_json = json.dumps(
                    self._strip_documented_server_metadata(payload, cmd_args=cmd_args),
                    ensure_ascii=True,
                )
                for url_tok in url_tokens:
                    if url_tok:
                        self.assertNotIn(url_tok, result.stderr)
                        self.assertNotIn(url_tok, stripped_json)
                        if cmd_args[:2] == ("capabilities", "--local"):
                            self.assertNotIn(url_tok, result.stdout)

    # ------------------------------------------------------------------
    # 3. v2.3.1 HTTP 202 Async Stop/Delete Lifecycle & Cleanup
    # ------------------------------------------------------------------

    def test_v231_async_202_model_deploy_restart_and_delete_lifecycle(self) -> None:
        if (
            _readonly_enabled()
            or os.environ.get("GPUSTACK_LIVE_RUN_DEPLOY_APPLY") == "0"
        ):
            self.skipTest("Deploy/restart/delete lifecycle skipped.")

        cluster_id = self._discover_cluster_id()
        if cluster_id is None:
            self._skip_or_fail(
                "No GPUStack cluster available for live deploy lifecycle."
            )

        local_model = os.environ.get("GPUSTACK_LIVE_LOCAL_PATH_MODEL")
        if not local_model or local_model.strip().lower() == "auto":
            files_payload = self._run_cli_json(
                "models", "files", "--ready-only", "--limit", "200"
            )
            local_model = _select_local_path_model(
                (files_payload.get("data") or {}).get("items") or []
            )

        explicit_apply = os.environ.get("GPUSTACK_LIVE_RUN_DEPLOY_APPLY") == "1"
        if local_model:
            source = "local_path"
            model_ref = local_model
        elif explicit_apply:
            source = (
                "modelscope"
                if os.environ.get("GPUSTACK_LIVE_MODELSCOPE_MODEL")
                else "huggingface"
            )
            model_ref = (
                os.environ.get("GPUSTACK_LIVE_MODELSCOPE_MODEL")
                or os.environ.get("GPUSTACK_LIVE_HF_MODEL")
                or "Qwen/Qwen2.5-0.5B-Instruct"
            )
        else:
            self._skip_or_fail(
                "No ready local_path model file found for automatic v2.3.1 202 lifecycle "
                "(set GPUSTACK_LIVE_RUN_DEPLOY_APPLY=1 or GPUSTACK_LIVE_LOCAL_PATH_MODEL)."
            )

        run_prefix = f"e2e-v231-{uuid4().hex[:8]}"
        deploy_name = f"{run_prefix}-model"
        plan_args = [
            "deploy",
            "plan",
            "--source",
            source,
            "--model",
            model_ref,
            "--cluster-id",
            str(cluster_id),
            "--name",
            deploy_name,
        ]
        backend_override = os.environ.get("GPUSTACK_LIVE_BACKEND")
        if backend_override:
            plan_args.extend(["--backend", backend_override])

        _, plan_res, plan_payload = self._invoke_cli(
            *plan_args, "--output", "json", timeout=60.0
        )
        if plan_res.returncode != 0 or plan_payload.get("ok") is not True:
            self._skip_or_fail(
                f"Live deploy plan could not prepare test model: {self._redact_payload(plan_payload)}"
            )
        plan = plan_payload["data"]
        if plan.get("status") != "ready":
            self._skip_or_fail(
                f"Live deploy plan status is {plan.get('status')!r}; insufficient cluster capacity."
            )

        cleanup_stack: list[tuple[str, dict[str, Any]]] = []
        model_id: int | None = None
        model_entry: dict[str, Any] = {"id": None, "name": deploy_name}
        cleanup_stack.append(("model", model_entry))
        try:
            apply_cmd, apply_res, apply_payload = self._invoke_cli(
                "deploy",
                "apply",
                "--plan-file",
                "-",
                "--yes",
                "--wait",
                "--wait-timeout",
                str(int(self.wait_timeout_seconds)),
                "--output",
                "json",
                stdin_text=json.dumps(plan, ensure_ascii=True),
                timeout=self.wait_timeout_seconds + 60.0,
            )
            apply_data = apply_payload.get("data") or {}
            model_obj = (
                apply_data.get("model")
                if isinstance(apply_data.get("model"), dict)
                else {}
            )
            model_id = _int_value(model_obj.get("id") or apply_data.get("model_id"))
            model_entry["id"] = model_id
            if apply_res.returncode != 0 or apply_payload.get("ok") is not True:
                self.fail(
                    self._redact_text(
                        f"deploy apply failed ({' '.join(apply_cmd)}): {self._redact_payload(apply_payload)}"
                    )
                )

            self.assertIsNotNone(model_id)
            assert model_id is not None

            status_payload = self._run_cli_json(
                "models", "status", "--id", str(model_id)
            )
            self.assertEqual(status_payload["data"]["lifecycle_state"], "ready")

            instances_payload = self._run_cli_json(
                "instances", "list", "--model", str(model_id)
            )
            inst_items = instances_payload["data"].get("items") or []
            self.assertTrue(inst_items, "Expected at least one running model instance.")
            first_inst_id = _int_value(inst_items[0].get("id"))
            self.assertIsNotNone(first_inst_id)

            log_opts = self._run_cli_json(
                "instances", "log-options", str(first_inst_id)
            )
            self.assertIsInstance(log_opts["data"], dict)

            with tempfile.TemporaryDirectory(prefix="e2e-v231-logs-") as logdir:
                log_path = Path(logdir) / "model.log"
                dl_payload = self._run_cli_json(
                    "models",
                    "logs",
                    "--id",
                    str(model_id),
                    "--tail",
                    "10",
                    "--download-to",
                    str(log_path),
                )
                self.assertIs(dl_payload.get("ok"), True)
                self.assertTrue(log_path.is_file())
                self.assertEqual(stat.S_IMODE(log_path.stat().st_mode), 0o600)

            restart_payload = self._run_cli_json(
                "models",
                "restart",
                "--id",
                str(model_id),
                "--yes",
                "--wait-timeout",
                str(int(self.wait_timeout_seconds)),
                timeout=self.wait_timeout_seconds + 60.0,
            )
            restart_data = restart_payload["data"].get("restart") or {}
            response_receipt = restart_data.get("response")
            if isinstance(response_receipt, dict):
                self.assertIs(response_receipt.get("restarted"), True)
                self.assertTrue(bool(response_receipt.get("spec_digest")))
                if "phase" in response_receipt:
                    self.assertIn(
                        response_receipt["phase"],
                        {"stopping", "restarting", "completed"},
                    )
                self.assertIs(restart_data.get("generation_verified"), True)

            delete_payload = self._run_cli_json(
                "models", "delete", "--id", str(model_id), "--yes"
            )
            delete_data = delete_payload["data"]
            pending = self._assert_delete_receipt(delete_data)
            if pending:
                self._wait_for_model_cleanup_pending(
                    model_id=model_id, model_name=deploy_name
                )
            cleanup_stack.clear()

            targets_after = self._run_cli_json("route-targets", "list")["data"].get(
                "items", []
            )
            self.assertEqual(
                [
                    t
                    for t in targets_after
                    if isinstance(t, dict)
                    and (
                        t.get("model_id") == model_id
                        or t.get("route_name") == deploy_name
                    )
                ],
                [],
            )
        finally:
            self._run_cleanup_stack(cleanup_stack, run_prefix)


if __name__ == "__main__":
    unittest.main()
