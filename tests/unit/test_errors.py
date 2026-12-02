from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.commands.models import _add_runtime_identity
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import APIError, ConfigError
from gpustack_ctl.core.exit_codes import ExitCode
from gpustack_ctl.output import (
    render_error,
    render_meta,
    render_success,
    render_unexpected_error,
)


class ErrorTests(unittest.TestCase):
    def test_render_success_preserves_common_shape(self) -> None:
        payload = render_success(
            summary="ready",
            data={"value": 1},
            warnings=[],
            meta=render_meta(
                command="gpustackctl deploy plan",
                output="json",
                version="0.1.0",
            ),
        )
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["summary"], "ready")
        self.assertEqual(payload["data"]["value"], 1)
        self.assertEqual(payload["warnings"], [])
        self.assertEqual(payload["errors"], [])
        self.assertEqual(payload["meta"]["command"], "gpustackctl deploy plan")

    def test_render_error_preserves_shape(self) -> None:
        error = ConfigError(
            "Missing required environment variable GPUSTACK_URL.",
            details={"missing": "GPUSTACK_URL"},
        )
        payload = render_error(
            error,
            meta=render_meta(
                command="gpustackctl deploy plan",
                output="json",
                version="0.1.0",
            ),
        )
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["errors"][0]["code"], "config_error")
        self.assertEqual(payload["errors"][0]["details"]["missing"], "GPUSTACK_URL")
        self.assertEqual(
            payload["summary"], "Missing required environment variable GPUSTACK_URL."
        )
        self.assertEqual(payload["meta"]["output"], "json")

    def test_render_error_debug_does_not_mutate_error_details(self) -> None:
        error = ConfigError("bad config", details={"missing": "GPUSTACK_URL"})

        payload = render_error(error, debug=True, traceback_text="debug trace")

        self.assertEqual(error.details, {"missing": "GPUSTACK_URL"})
        self.assertEqual(payload["errors"][0]["details"]["traceback"], "debug trace")

    def test_exit_code_mapping_is_stable(self) -> None:
        error = ConfigError("bad config")
        self.assertEqual(error.exit_code, ExitCode.CONFIG_ERROR)

    def test_api_error_preserves_specific_error_code(self) -> None:
        error = APIError(
            "GPUStack returned a non-success response.", code="remote_not_found"
        )
        payload = render_error(error)

        self.assertEqual(payload["errors"][0]["code"], "remote_not_found")

    def test_observation_identity_keeps_effective_and_requested_context(self) -> None:
        result = {"identity": {"model_id": 7, "organization_id": 9}}
        context = SimpleNamespace(
            settings=Settings(
                gpustack_url="https://gpu.example/v2",
                gpustack_api_key="gsk-test",
                gpustack_organization_id="42",
            )
        )

        _add_runtime_identity(result, context)

        self.assertEqual(result["identity"]["server_url"], "https://gpu.example")
        self.assertEqual(result["identity"]["organization_id"], 9)
        self.assertEqual(result["identity"]["requested_organization_id"], "42")

    def test_error_identity_adds_runtime_context_without_dropping_resource_ids(
        self,
    ) -> None:
        error = APIError(
            "read failed",
            details={"identity": {"model_id": 7, "route_id": 8}},
        )

        payload = render_error(
            error,
            runtime_identity={
                "server_url": "https://gpu.example",
                "organization_id": "42",
            },
        )

        identity = payload["errors"][0]["details"]["identity"]
        self.assertEqual(identity["model_id"], 7)
        self.assertEqual(identity["route_id"], 8)
        self.assertEqual(identity["server_url"], "https://gpu.example")
        self.assertEqual(identity["organization_id"], "42")

    def test_render_error_strips_secrets_and_url_userinfo_while_preserving_provenance(
        self,
    ) -> None:
        import json

        digest = "d" * 64
        error = APIError(
            "Request to https://user:msg-secret@gpu.example:8443/v2/models failed.",
            details={
                "api_key": "gsk-details-secret",
                "payload": {"token": "payload-token-secret", "name": "qwen"},
                "api_tokens": [{"input": "raw-tok-secret"}, {"hash": digest}],
                "files": {"/etc/lmcache/tls.key": "private-key-secret"},
                "cache_config": {
                    "env": {
                        "REDIS_PASSWORD": "redis-secret",
                        "OMP_NUM_THREADS": "4",
                    }
                },
                "url": "https://user:detail-secret@gpu.example:8443/v2/models?token=1",
                "credential_source": "environment",
                "credential_evidence": {"scope_status": "unknown"},
                "api_key_configured": True,
                "api_key_set": True,
                "api_key_id": 501,
                "api_key_file": False,
                "api_key_stdin": True,
                "secret_notice": "Keep private",
                "redacted_secret": "blocked",
            },
        )
        error.data = {
            "api_key": "gsk-data-secret",
            "api_key_configured": True,
            "credential_source": "file",
        }
        payload = render_error(error, meta={"command": "gpustackctl models status"})
        serialized = json.dumps(payload)
        for secret in (
            "msg-secret",
            "gsk-details-secret",
            "payload-token-secret",
            "raw-tok-secret",
            "private-key-secret",
            "redis-secret",
            "detail-secret",
            "gsk-data-secret",
        ):
            self.assertNotIn(secret, serialized)

        details = payload["errors"][0]["details"]
        self.assertNotIn("api_key", details)
        self.assertNotIn("files", details)
        self.assertEqual(details["payload"], {"name": "qwen"})
        self.assertEqual(details["api_tokens"], [{"hash": digest}])
        self.assertEqual(details["cache_config"], {"env": {"OMP_NUM_THREADS": "4"}})
        self.assertEqual(details["url"], "https://gpu.example:8443")
        self.assertEqual(details["credential_source"], "environment")
        self.assertEqual(details["credential_evidence"], {"scope_status": "unknown"})
        self.assertTrue(details["api_key_configured"])
        self.assertTrue(details["api_key_set"])
        self.assertEqual(details["api_key_id"], 501)
        self.assertFalse(details["api_key_file"])
        self.assertTrue(details["api_key_stdin"])
        self.assertEqual(details["secret_notice"], "Keep private")
        self.assertEqual(details["redacted_secret"], "blocked")

        self.assertNotIn("api_key", payload["data"])
        self.assertTrue(payload["data"]["api_key_configured"])
        self.assertEqual(payload["data"]["credential_source"], "file")
        self.assertEqual(
            payload["meta"]["follow_up"]["authorization"],
            "not_granted",
        )

    def test_render_unexpected_error_redacts_secrets_and_url_userinfo(self) -> None:
        import json

        try:
            raise RuntimeError("boom")
        except RuntimeError:
            payload = render_unexpected_error(
                debug=True,
                meta={
                    "command": "gpustackctl status",
                    "api_key": "gsk-meta-secret",
                    "api_key_configured": True,
                },
                runtime_identity={
                    "server_url": "https://user:id-secret@gpu.example:8443/v2",
                    "token": "identity-token-secret",
                },
            )
        serialized = json.dumps(payload)
        for secret in ("gsk-meta-secret", "id-secret", "identity-token-secret"):
            self.assertNotIn(secret, serialized)
        self.assertTrue(payload["meta"]["api_key_configured"])
        self.assertEqual(
            payload["errors"][0]["details"]["identity"]["server_url"],
            "https://gpu.example:8443",
        )
        self.assertNotIn("token", payload["errors"][0]["details"]["identity"])
