"""Native HTTP client factory for GPUStack management and inference transports."""

import asyncio
import copy
import ipaddress
import os
import ssl
from contextlib import suppress
from urllib.parse import urlsplit

import httpx

from ..core import config, errors, value_utils


def _merge_headers(base: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    out = dict(base)
    for k, v in updates.items():
        out = {ek: ev for ek, ev in out.items() if ek.lower() != k.lower()} | {k: v}
    return out


class _Closable:
    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        self.close()


class NativeHTTPClient(_Closable):
    """Lazy sync/async HTTPX client builder preserving TLS, proxy, and header policy."""

    def __init__(self, base_url: str, headers=None, **opts) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = _merge_headers({}, headers or {})
        self._cookies = dict(opts.get("cookies") or {})
        self._verify_ssl = opts.get("verify_ssl", True)
        self._trust_env = bool(opts.get("trust_env", True))
        self._opts = opts
        self._client = self._async_client = None
        self._background_close_tasks: set[object] = set()

    @property
    def versioned_url(self) -> str:
        p = str(self._opts.get("versioned_prefix", "/v2")).strip("/")
        if not p or urlsplit(self._base_url).path.rstrip("/").endswith(f"/{p}"):
            return self._base_url
        return f"{self._base_url}/{p}"

    def with_headers(self, headers) -> "NativeHTTPClient":
        clone = copy.copy(self)
        clone._headers = _merge_headers(self._headers, headers)
        clone._cookies = dict(self._cookies)
        clone._client = clone._async_client = None
        clone._background_close_tasks = set()
        return clone

    def _open(self, attr: str, cls):
        if (client := getattr(self, attr)) is None:
            t = self._opts.get("timeout", 60.0)
            client = cls(
                base_url=self.versioned_url,
                cookies=dict(self._cookies),
                headers=dict(self._headers),
                timeout=t if isinstance(t, httpx.Timeout) else httpx.Timeout(t),
                verify=self._verify_ssl,
                follow_redirects=bool(self._opts.get("follow_redirects", False)),
                trust_env=self._trust_env,
            )
            setattr(self, attr, client)
        return client

    def get_httpx_client(self) -> httpx.Client:
        return self._open("_client", httpx.Client)

    def get_async_httpx_client(self) -> httpx.AsyncClient:
        return self._open("_async_client", httpx.AsyncClient)

    def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            self._client.close()
        ac = self._async_client
        aclose = getattr(ac, "aclose", None)
        if ac is None or getattr(ac, "is_closed", False) or not callable(aclose):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            with suppress(Exception):
                asyncio.run(aclose())
            return
        if not loop.is_closed():
            t = loop.create_task(aclose())
            self._background_close_tasks.add(t)
            t.add_done_callback(self._background_close_tasks.discard)

    def __repr__(self) -> str:
        return f"NativeHTTPClient(base_url={self._base_url!r})"


class GPUStackClient(_Closable):
    """Native management client carrying base URL, headers, and HTTPX transport."""

    def __init__(self, base_url: str, headers=None, **opts) -> None:
        self.base_url, self.headers = base_url.rstrip("/"), dict(headers or {})
        self.http_client = NativeHTTPClient(self.base_url, self.headers, **opts)

    def close(self) -> None:
        self.http_client.close()

    def __repr__(self) -> str:
        return f"GPUStackClient(base_url={self.base_url!r})"


def build_client(settings: config.Settings) -> GPUStackClient:
    """Build a native HTTPX-backed GPUStack control client."""
    config.validate_settings(settings)
    base = value_utils.derive_public_server_base(settings.gpustack_url or "")
    hdrs = {"Authorization": f"Bearer {(settings.gpustack_api_key or '').strip()}"}
    if settings.gpustack_organization_id:
        hdrs["X-Organization-Id"] = str(settings.gpustack_organization_id)
    verify, trust_env = tls_context(), use_proxy_env_for_url(base)
    return GPUStackClient(base, hdrs, verify_ssl=verify, trust_env=trust_env)


def tls_context() -> ssl.SSLContext:
    """Return a TLS context using truststore or explicit SSL_CERT_FILE/SSL_CERT_DIR."""
    import truststore

    ca_file = os.environ.get("SSL_CERT_FILE") or None
    ca_dir = os.environ.get("SSL_CERT_DIR") or None
    if not ca_file and not ca_dir:
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    try:
        if ca_dir and not os.path.isdir(ca_dir):
            raise ValueError("CA directory does not exist")
        return ssl.create_default_context(cafile=ca_file, capath=ca_dir)
    except (OSError, ValueError):
        msg = "SSL_CERT_FILE/SSL_CERT_DIR must identify a readable CA bundle or certificate directory."
        raise errors.ConfigError(msg, details={"reason": "tls_ca_invalid"}) from None


def use_proxy_env_for_url(base_url: str) -> bool:
    """Bypass proxy environment variables when base_url targets a literal IP address."""
    if host := urlsplit(base_url).hostname:
        with suppress(ValueError):
            ipaddress.ip_address(host)
            return False
    return True
