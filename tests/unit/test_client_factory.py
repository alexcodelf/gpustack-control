from __future__ import annotations

import os
import ssl
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.clients.gpustack_client import (
    GPUStackClient,
    NativeHTTPClient,
    build_client,
)
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import ConfigError


class ClientFactoryTests(unittest.TestCase):
    def test_build_client_initializes_native_client(self) -> None:
        settings = Settings(
            gpustack_url="https://gpustack.example.com",
            gpustack_api_key="gsk-test",
        )

        with build_client(settings) as client:
            self.assertIsInstance(client, GPUStackClient)
            self.assertIsInstance(client.http_client, NativeHTTPClient)
            self.assertEqual(client.base_url, "https://gpustack.example.com")
            self.assertEqual(
                client.http_client.versioned_url, "https://gpustack.example.com/v2"
            )
            self.assertEqual(client.headers, {"Authorization": "Bearer gsk-test"})
            self.assertTrue(client.http_client._trust_env)
            self.assertNotIn("gsk-test", repr(client))
            self.assertNotIn("gsk-test", repr(client.http_client))
            sync_http = client.http_client.get_httpx_client()
            self.assertEqual(sync_http.headers.get("Authorization"), "Bearer gsk-test")
            self.assertFalse(sync_http.is_closed)
        self.assertTrue(sync_http.is_closed)

    def test_build_client_normalizes_versioned_base_url(self) -> None:
        settings = Settings(
            gpustack_url="https://gpustack.example.com/gateway/v2",
            gpustack_api_key="gsk-test",
        )

        with build_client(settings) as client:
            self.assertEqual(client.base_url, "https://gpustack.example.com/gateway")
            self.assertEqual(
                client.http_client.versioned_url,
                "https://gpustack.example.com/gateway/v2",
            )
            self.assertEqual(client.headers, {"Authorization": "Bearer gsk-test"})

    def test_build_client_passes_organization_header_when_configured(self) -> None:
        settings = Settings(
            gpustack_url="https://gpustack.example.com",
            gpustack_api_key="gsk-test",
            gpustack_organization_id="42",
        )

        with build_client(settings) as client:
            self.assertEqual(client.base_url, "https://gpustack.example.com")
            self.assertEqual(
                client.headers,
                {
                    "Authorization": "Bearer gsk-test",
                    "X-Organization-Id": "42",
                },
            )
            sync_http = client.http_client.get_httpx_client()
            self.assertEqual(sync_http.headers.get("X-Organization-Id"), "42")

    def test_build_client_rejects_invalid_settings(self) -> None:
        with self.assertRaises(ConfigError):
            build_client(Settings(gpustack_url=None, gpustack_api_key="gsk-test"))

    def test_build_client_bypasses_proxy_env_for_ip_urls_without_mutating_environ(
        self,
    ) -> None:
        ipv4_settings = Settings(
            gpustack_url="http://172.22.0.254",
            gpustack_api_key="gsk-test",
        )
        with patch.dict(os.environ, {"NO_PROXY": "127.0.0.1/32"}, clear=True):
            with patch.object(
                os.environ, "__setitem__", wraps=os.environ.__setitem__
            ) as set_env:
                with build_client(ipv4_settings) as client:
                    self.assertEqual(client.base_url, "http://172.22.0.254")
                    self.assertFalse(client.http_client._trust_env)
                set_env.assert_not_called()
            self.assertEqual(os.environ.get("NO_PROXY"), "127.0.0.1/32")

        ipv6_settings = Settings(
            gpustack_url="http://[2001:0db8::1]:8080",
            gpustack_api_key="gsk-test",
        )
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(
                os.environ, "__setitem__", wraps=os.environ.__setitem__
            ) as set_env:
                with build_client(ipv6_settings) as client:
                    self.assertEqual(client.base_url, "http://[2001:0db8::1]:8080")
                    self.assertFalse(client.http_client._trust_env)
                set_env.assert_not_called()
            self.assertNotIn("NO_PROXY", os.environ)

    def test_build_client_keeps_tls_verification_enabled_on_loopback_https(
        self,
    ) -> None:
        settings = Settings(
            gpustack_url="https://127.0.0.1:8443",
            gpustack_api_key="gsk-test",
        )
        with patch.dict(os.environ, {}, clear=True), build_client(settings) as client:
            self.assertIsInstance(client.http_client._verify_ssl, ssl.SSLContext)
            self.assertEqual(
                client.http_client._verify_ssl.verify_mode, ssl.CERT_REQUIRED
            )

    def test_build_client_rejects_invalid_tls_ca_configuration(self) -> None:
        settings = Settings(
            gpustack_url="https://gpustack.example.com",
            gpustack_api_key="gsk-test",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = str(Path(tmpdir) / "missing.pem")
            with (
                patch.dict(os.environ, {"SSL_CERT_FILE": missing}, clear=True),
                self.assertRaises(ConfigError) as caught,
            ):
                build_client(settings)
            self.assertEqual(caught.exception.details.get("reason"), "tls_ca_invalid")

            missing_dir = str(Path(tmpdir) / "missing-dir")
            with (
                patch.dict(os.environ, {"SSL_CERT_DIR": missing_dir}, clear=True),
                self.assertRaises(ConfigError) as caught_dir,
            ):
                build_client(settings)
            self.assertEqual(
                caught_dir.exception.details.get("reason"), "tls_ca_invalid"
            )
