"""Native HTTP client factory for GPUStack management and inference transports."""

from __future__ import annotations

import ipaddress
import os
import ssl
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from ..core.config import Settings, validate_settings
from ..core.errors import ConfigError
from ..core.urls import derive_public_server_base

_DEFAULT_TIMEOUT_SECONDS = 60.0
_DEFAULT_VERSIONED_PREFIX = "/v2"


def _merge_headers(
    base: Mapping[str, str], updates: Mapping[str, str]
) -> dict[str, str]:
    """Merge HTTP headers case-insensitively so updates replace prior spellings."""
    merged = dict(base)
    for key, value in updates.items():
        lowered = key.lower()
        for existing in [name for name in merged if name.lower() == lowered]:
            del merged[existing]
        merged[key] = value
    return merged


class NativeHTTPClient:
    """Lazy sync/async HTTPX client builder preserving TLS, proxy, and header policy."""

    def __init__(
        self,
        *,
        base_url: str,
        headers: Mapping[str, str] | None = None,
        cookies: Mapping[str, str] | None = None,
        timeout: float | httpx.Timeout = _DEFAULT_TIMEOUT_SECONDS,
        verify_ssl: ssl.SSLContext | bool | str = True,
        follow_redirects: bool = False,
        trust_env: bool = True,
        versioned_prefix: str = _DEFAULT_VERSIONED_PREFIX,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._versioned_prefix = versioned_prefix
        self._headers = _merge_headers({}, headers or {})
        self._cookies = dict(cookies or {})
        self._timeout = (
            timeout if isinstance(timeout, httpx.Timeout) else httpx.Timeout(timeout)
        )
        self._verify_ssl = verify_ssl
        self._follow_redirects = follow_redirects
        self._trust_env = trust_env
        self._client: httpx.Client | None = None
        self._async_client: httpx.AsyncClient | None = None
        self._background_close_tasks: set[Any] = set()

    @property
    def versioned_url(self) -> str:
        prefix = self._versioned_prefix.rstrip("/")
        if not prefix:
            return self._base_url
        if not prefix.startswith("/"):
            prefix = f"/{prefix}"
        if urlsplit(self._base_url).path.rstrip("/").endswith(prefix):
            return self._base_url
        return f"{self._base_url}{prefix}"

    def with_headers(self, headers: Mapping[str, str]) -> NativeHTTPClient:
        """Return an immutable clone with merged headers and uncached transports."""
        return NativeHTTPClient(
            base_url=self._base_url,
            headers=_merge_headers(self._headers, headers),
            cookies=dict(self._cookies),
            timeout=self._timeout,
            verify_ssl=self._verify_ssl,
            follow_redirects=self._follow_redirects,
            trust_env=self._trust_env,
            versioned_prefix=self._versioned_prefix,
        )

    def get_httpx_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.versioned_url,
                cookies=dict(self._cookies),
                headers=dict(self._headers),
                timeout=self._timeout,
                verify=self._verify_ssl,
                follow_redirects=self._follow_redirects,
                trust_env=self._trust_env,
            )
        return self._client

    def get_async_httpx_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                base_url=self.versioned_url,
                cookies=dict(self._cookies),
                headers=dict(self._headers),
                timeout=self._timeout,
                verify=self._verify_ssl,
                follow_redirects=self._follow_redirects,
                trust_env=self._trust_env,
            )
        return self._async_client

    def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            self._client.close()
        self._close_async_client()

    def _close_async_client(self) -> None:
        async_client = self._async_client
        if async_client is None or getattr(async_client, "is_closed", False):
            return
        aclose = getattr(async_client, "aclose", None)
        if not callable(aclose):
            return
        import asyncio

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            with suppress(Exception):
                asyncio.run(aclose())
            return
        if loop.is_closed():
            return
        with suppress(Exception):
            task = loop.create_task(aclose())
            self._background_close_tasks.add(task)

            def _on_done(done_task: Any) -> None:
                self._background_close_tasks.discard(done_task)
                with suppress(Exception):
                    done_task.exception()

            task.add_done_callback(_on_done)

    def __enter__(self) -> NativeHTTPClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"NativeHTTPClient(base_url={self._base_url!r})"


class GPUStackClient:
    """Lightweight native client surface replacing ``gpustack.client.ClientSet``."""

    def __init__(
        self,
        *,
        base_url: str,
        headers: Mapping[str, str],
        verify_ssl: ssl.SSLContext | bool | str,
        trust_env: bool,
        timeout: float | httpx.Timeout = _DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = dict(headers)
        self.http_client = NativeHTTPClient(
            base_url=self.base_url,
            headers=self.headers,
            timeout=timeout,
            verify_ssl=verify_ssl,
            follow_redirects=False,
            trust_env=trust_env,
        )

    def close(self) -> None:
        self.http_client.close()

    def __enter__(self) -> GPUStackClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"GPUStackClient(base_url={self.base_url!r})"


def build_client(settings: Settings) -> GPUStackClient:
    """Build a native HTTPX-backed GPUStack control client."""
    validate_settings(settings)
    base_url = derive_public_server_base(settings.gpustack_url or "")
    api_key = (settings.gpustack_api_key or "").strip()
    headers = {"Authorization": f"Bearer {api_key}"}
    if settings.gpustack_organization_id:
        headers["X-Organization-Id"] = str(settings.gpustack_organization_id)

    verify = tls_context()
    use_proxy_env = use_proxy_env_for_url(base_url)
    return GPUStackClient(
        base_url=base_url,
        headers=headers,
        verify_ssl=verify,
        trust_env=use_proxy_env,
    )


def tls_context() -> ssl.SSLContext:
    import truststore

    ca_file = os.environ.get("SSL_CERT_FILE") or None
    ca_dir = os.environ.get("SSL_CERT_DIR") or None
    if not ca_file and not ca_dir:
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    try:
        if ca_dir and not Path(ca_dir).is_dir():
            raise ValueError("CA directory does not exist")
        return ssl.create_default_context(cafile=ca_file, capath=ca_dir)
    except (OSError, ValueError):
        raise ConfigError(
            "SSL_CERT_FILE/SSL_CERT_DIR must identify a readable CA bundle or certificate directory.",
            details={"reason": "tls_ca_invalid"},
        ) from None


def use_proxy_env_for_url(base_url: str) -> bool:
    host = urlsplit(base_url).hostname
    if not host:
        return True
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return True
    return False
