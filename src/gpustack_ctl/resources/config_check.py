"""Read-only configuration and management API health check."""

from __future__ import annotations

import ipaddress
import os
import ssl
import stat
import time
from argparse import Namespace
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import urlsplit

from ..clients.gpustack_adapter import adapt_client
from ..clients.gpustack_client import (
    tls_context,
    use_proxy_env_for_url,
)
from ..core.config import (
    ASCII_DIGITS_RE,
    ConfigDocument,
    default_config_path,
    default_state_dir,
    env_string,
    is_pure_env_override,
    load_config,
    load_settings,
    require_safe_config_parent,
)
from ..core.context import CLIContext
from ..core.errors import APIError, CLIError, ConfigError, DependencyError
from ..core.issues import (
    normalize_positive_org_id,
    pinned_key_organization_mismatch_warning,
    render_issue,
)
from ..core.redaction import redact_url_credentials
from ..core.urls import (
    derive_public_server_base,
    public_config_url,
    validate_server_url,
)
from ..core.value_utils import (
    int_or_none,
    string_or_none,
)
from ..output import render_success
from .cluster_management import list_clusters

_ENV_OVERRIDE_NAMES = (
    "GPUSTACK_URL",
    "GPUSTACK_API_KEY",
    "GPUSTACK_ORGANIZATION_ID",
    "GPUSTACK_PROFILE",
    "GPUSTACKCTL_STATE_DIR",
)
_PROXY_ENV_NAMES = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY")
_API_KEY_PROBE_PER_PAGE = 100
_API_KEY_PROBE_MAX_PAGES = 10
_SUGGESTED_COMMANDS = ("gpustackctl configure", "gpustackctl config get")
_INVALID_URL_MESSAGE = (
    "GPUSTACK_URL must be an absolute http(s) service URL with a valid host and port, "
    "without user information, query, fragment or whitespace. Supply credentials separately."
)
_INVALID_TLS_CA_MESSAGE = "SSL_CERT_FILE/SSL_CERT_DIR must identify a readable CA bundle or certificate directory."


def _failed_check(name: str, detail: str) -> dict[str, str]:
    return {"name": name, "status": "failed", "detail": detail}


def _tls_handshake_error(path: str, exc: ssl.SSLError) -> APIError:
    return APIError(
        "TLS handshake with GPUStack Server failed.",
        code="remote_unavailable",
        details={
            "path": path,
            "exception_type": type(exc).__name__,
            "reason": "tls_handshake_failed",
        },
    )


def _resolve_effective_settings(
    source: Mapping[str, str],
    *,
    raw_profile: Any,
    raw_org: Any,
    active_env_overrides: list[str],
    warnings: list[dict[str, Any]],
    tenant_probe_enabled: bool,
    probes_enabled: bool,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    pure_env = is_pure_env_override(
        source,
        profile=raw_profile.strip()
        if isinstance(raw_profile, str) and raw_profile.strip()
        else None,
    )
    config_file_warning: ConfigError | None = None

    try:
        _verify_state_dir_override(source)
        if pure_env:
            effective_settings = load_settings(env=source, profile=None)
            try:
                document = load_config(env=source)
                if document.exists:
                    _verify_config_file_privacy(document.path)
            except ConfigError as file_exc:
                config_file_warning = file_exc
                config_path = default_config_path(source)
                document = ConfigDocument(
                    path=config_path,
                    exists=os.path.lexists(config_path),
                    default_profile=None,
                    profiles={},
                )
        else:
            document = load_config(env=source)
            if document.exists:
                _verify_config_file_privacy(document.path)
            effective_settings = load_settings(
                env=source,
                profile=raw_profile,
                document=document,
            )
        if raw_org is not None:
            org_text = str(raw_org).strip()
            effective_settings = replace(
                effective_settings,
                gpustack_organization_id=org_text or None,
                sources={
                    **effective_settings.sources,
                    "organization_id": "argument:--organization-id",
                },
            )
        if (raw_org is not None and not str(raw_org).strip()) or (
            effective_settings.gpustack_organization_id is not None
            and not ASCII_DIGITS_RE.fullmatch(
                effective_settings.gpustack_organization_id
            )
        ):
            raise ConfigError(
                "GPUSTACK_ORGANIZATION_ID must be a positive numeric string when provided.",
                details={
                    "field": "GPUSTACK_ORGANIZATION_ID",
                    "reason": "organization_id_invalid",
                },
            )
    except ValueError:
        config_error = ConfigError(
            _INVALID_URL_MESSAGE,
            details={"field": "GPUSTACK_URL", "reason": "server_url_invalid"},
        )
        checks = [
            _failed_check("config_file", config_error.message),
            _skipped(
                "tls_and_proxy", "Skipped because configuration resolution failed."
            ),
            _skipped(
                "server_openapi", "Skipped because configuration resolution failed."
            ),
            _skipped(
                "management_auth", "Skipped because configuration resolution failed."
            ),
        ]
        _fail_with_report(
            config_error,
            profile_summary=_fallback_profile_summary(
                source, raw_profile=raw_profile, raw_org=raw_org
            ),
            checks=checks,
            warnings=warnings,
            check_tenant=tenant_probe_enabled,
            check_probes=probes_enabled,
        )
    except ConfigError as exc:
        checks = [
            _failed_check("config_file", exc.message),
            _skipped(
                "tls_and_proxy", "Skipped because configuration validation failed."
            ),
            _skipped(
                "server_openapi", "Skipped because configuration validation failed."
            ),
            _skipped(
                "management_auth", "Skipped because configuration validation failed."
            ),
        ]
        _fail_with_report(
            exc,
            profile_summary=_fallback_profile_summary(
                source, raw_profile=raw_profile, raw_org=raw_org
            ),
            checks=checks,
            warnings=warnings,
            check_tenant=tenant_probe_enabled,
            check_probes=probes_enabled,
        )

    profile_summary = {
        "selected": effective_settings.profile,
        "url": public_config_url(effective_settings.gpustack_url),
        "organization_id": effective_settings.gpustack_organization_id,
        "api_key_configured": effective_settings.gpustack_api_key is not None,
        "sources": dict(effective_settings.sources),
    }
    config_check = _build_config_file_check(
        document=document,
        selected_profile=effective_settings.profile,
        raw_profile=raw_profile,
        source=source,
        active_env_overrides=active_env_overrides,
        warnings=warnings,
        config_file_warning=config_file_warning,
    )
    return effective_settings, profile_summary, config_check


def _probe_server_openapi(adapter: Any) -> tuple[dict[str, Any], CLIError | None, bool]:
    openapi_error: CLIError | None = None
    probe_clusters = False
    started = time.perf_counter()
    try:
        document_json = adapter.get_openapi_json(refresh=True)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        info = (
            document_json.get("info")
            if isinstance(document_json.get("info"), dict)
            else {}
        )
        server_version = string_or_none(info.get("version"))
        version_label = server_version or "unknown"
        openapi_check: dict[str, Any] = {
            "name": "server_openapi",
            "status": "ok",
            "detail": f"Fetched /openapi.json (server version: {version_label}, {latency_ms} ms).",
            "server_version": server_version,
            "latency_ms": latency_ms,
        }
        probe_clusters = True
    except ssl.SSLError as exc:
        openapi_error = _tls_handshake_error("/openapi.json", exc)
        openapi_check = _failed_check("server_openapi", openapi_error.message)
    except CLIError as exc:
        openapi_error = _normalize_remote_error("/openapi.json", exc, auth_probe=False)
        openapi_check = _failed_check(
            "server_openapi", _describe_remote_failure("/openapi.json", openapi_error)
        )
        if _is_auth_rejection(openapi_error):
            probe_clusters = True
    return openapi_check, openapi_error, probe_clusters


def _probe_management_auth(adapter: Any) -> tuple[dict[str, Any], CLIError | None]:
    auth_error: CLIError | None = None
    try:
        clusters_payload = list_clusters(adapter)
        visible_clusters = int(clusters_payload["count"])
        auth_check: dict[str, Any] = {
            "name": "management_auth",
            "status": "ok",
            "detail": f"Verified GET /v2/clusters ({visible_clusters} visible cluster(s)).",
            "visible_clusters": visible_clusters,
        }
    except ssl.SSLError as exc:
        auth_error = _tls_handshake_error("/v2/clusters", exc)
        auth_check = _failed_check("management_auth", auth_error.message)
    except CLIError as exc:
        auth_error = _normalize_remote_error("/v2/clusters", exc, auth_probe=True)
        auth_check = _failed_check(
            "management_auth", _describe_remote_failure("/v2/clusters", auth_error)
        )
    return auth_check, auth_error


def run_config_check(
    args: Namespace,
    context: CLIContext,
    *,
    env: Mapping[str, str] | None = None,
    check_tenant: bool | None = None,
    check_probes: bool | None = None,
) -> dict[str, Any]:
    """Check local config, TLS/proxy settings, OpenAPI reachability, and /v2/clusters auth."""

    source = os.environ if env is None else env
    warnings: list[dict[str, Any]] = []
    tenant_probe_enabled = (
        bool(getattr(args, "check_tenant", False))
        if check_tenant is None
        else bool(check_tenant)
    )
    probes_enabled = (
        bool(getattr(args, "probes", False))
        if check_probes is None
        else bool(check_probes)
    )
    raw_profile = getattr(args, "profile", None)
    raw_org = getattr(args, "organization_id", None)
    active_env_overrides = [
        name for name in _ENV_OVERRIDE_NAMES if env_string(source, name) is not None
    ]

    effective_settings, profile_summary, config_check = _resolve_effective_settings(
        source,
        raw_profile=raw_profile,
        raw_org=raw_org,
        active_env_overrides=active_env_overrides,
        warnings=warnings,
        tenant_probe_enabled=tenant_probe_enabled,
        probes_enabled=probes_enabled,
    )

    if effective_settings.gpustack_url is None:
        missing_url = ConfigError(
            "Missing required connection setting GPUSTACK_URL. "
            "Run 'gpustackctl configure', select a configured profile with "
            "'--profile NAME', or set GPUSTACK_URL.",
            details={"missing": "GPUSTACK_URL", "reason": "missing_url"},
        )
        checks = [
            config_check,
            _failed_check(
                "tls_and_proxy", "Missing required connection setting GPUSTACK_URL."
            ),
            _skipped("server_openapi", "Skipped because GPUSTACK_URL is not set."),
            _skipped("management_auth", "Skipped because GPUSTACK_URL is not set."),
        ]
        _fail_with_report(
            missing_url,
            profile_summary=profile_summary,
            checks=checks,
            warnings=warnings,
            check_tenant=tenant_probe_enabled,
            check_probes=probes_enabled,
        )

    try:
        validate_server_url(effective_settings.gpustack_url)
    except ValueError:
        invalid_url = ConfigError(
            _INVALID_URL_MESSAGE,
            details={"field": "GPUSTACK_URL", "reason": "server_url_invalid"},
        )
        checks = [
            config_check,
            _failed_check("tls_and_proxy", _INVALID_URL_MESSAGE),
            _skipped("server_openapi", "Skipped because GPUSTACK_URL is invalid."),
            _skipped("management_auth", "Skipped because GPUSTACK_URL is invalid."),
        ]
        _fail_with_report(
            invalid_url,
            profile_summary=profile_summary,
            checks=checks,
            warnings=warnings,
            check_tenant=tenant_probe_enabled,
            check_probes=probes_enabled,
        )

    context.settings = effective_settings

    try:
        _verify_tls_configuration(source)
    except ConfigError as exc:
        checks = [
            config_check,
            _failed_check("tls_and_proxy", exc.message),
            _skipped(
                "server_openapi", "Skipped because TLS CA configuration is invalid."
            ),
            _skipped(
                "management_auth", "Skipped because TLS CA configuration is invalid."
            ),
        ]
        _fail_with_report(
            exc,
            profile_summary=profile_summary,
            checks=checks,
            warnings=warnings,
            check_tenant=tenant_probe_enabled,
            check_probes=probes_enabled,
        )

    tls_check = _build_tls_and_proxy_check(
        url=effective_settings.gpustack_url,
        source=source,
        warnings=warnings,
    )

    if effective_settings.gpustack_api_key is None:
        missing_key = ConfigError(
            "Missing required connection setting GPUSTACK_API_KEY. "
            "Run 'gpustackctl configure', select a configured profile with "
            "'--profile NAME', or set GPUSTACK_API_KEY.",
            details={"missing": "GPUSTACK_API_KEY", "reason": "missing_api_key"},
        )
        checks = [
            config_check,
            tls_check,
            _skipped(
                "server_openapi",
                "Skipped because GPUSTACK_API_KEY is not set.",
            ),
            _failed_check(
                "management_auth",
                "Missing required connection setting GPUSTACK_API_KEY.",
            ),
        ]
        _fail_with_report(
            missing_key,
            profile_summary=profile_summary,
            checks=checks,
            warnings=warnings,
            check_tenant=tenant_probe_enabled,
            check_probes=probes_enabled,
        )

    try:
        adapter = adapt_client(context.client_builder(effective_settings))
    except ConfigError as exc:
        checks = [
            config_check,
            _failed_check("tls_and_proxy", exc.message),
            _skipped(
                "server_openapi",
                "Skipped because client TLS setup failed.",
            ),
            _skipped(
                "management_auth",
                "Skipped because client TLS setup failed.",
            ),
        ]
        _fail_with_report(
            exc,
            profile_summary=profile_summary,
            checks=checks,
            warnings=warnings,
            check_tenant=tenant_probe_enabled,
            check_probes=probes_enabled,
        )

    openapi_check, openapi_error, probe_clusters = _probe_server_openapi(adapter)
    if probe_clusters:
        auth_check, auth_error = _probe_management_auth(adapter)
    else:
        auth_error = None
        auth_check = _skipped(
            "management_auth",
            "Skipped because /openapi.json could not be reached.",
        )

    checks = [config_check, tls_check, openapi_check, auth_check]
    primary_error = auth_error or openapi_error
    if primary_error is not None:
        _fail_with_report(
            primary_error,
            profile_summary=profile_summary,
            checks=checks,
            warnings=warnings,
            check_tenant=tenant_probe_enabled,
            check_probes=probes_enabled,
        )

    if probes_enabled:
        checks.append(_probe_server_endpoints(adapter, warnings=warnings))

    if tenant_probe_enabled:
        checks.append(
            _probe_tenant_scope(
                adapter,
                requested_org_id=effective_settings.gpustack_organization_id
                or adapter.requested_organization_id(),
                warnings=warnings,
            )
        )

    report = _build_report(
        healthy=True,
        profile_summary=profile_summary,
        checks=checks,
    )
    return render_success(
        summary="Configuration and GPUStack management connectivity verified.",
        data=report,
        warnings=warnings,
    )


def _verify_config_file_privacy(path: Path) -> None:
    """Require 0600 ownership and a safe parent even when a profile omits api_key."""
    info: os.stat_result | None = None
    try:
        require_safe_config_parent(path.parent)
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
        ):
            raise ValueError("configuration file is not private")
    except (OSError, ValueError, CLIError):
        details: dict[str, Any] = {
            "reason": "config_credentials_not_private",
            "path": str(path),
        }
        if info is not None and info.st_mode & 0o077:
            details["mode"] = f"0{stat.S_IMODE(info.st_mode):03o}"
        raise ConfigError(
            "Credential configuration must be private (0600), owned by this user, "
            "with one link and a non-shared parent. Fix permissions before retrying. "
            f"Run 'chmod 600 {path}' before retrying.",
            details=details,
        ) from None


def _verify_state_dir_override(source: Mapping[str, str]) -> None:
    """Check GPUSTACKCTL_STATE_DIR without creating or chmodding directories."""
    if env_string(source, "GPUSTACKCTL_STATE_DIR") is None:
        return
    state_root = default_state_dir(source)
    try:
        info = state_root.lstat()
    except FileNotFoundError:
        ancestor = state_root.parent
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
            raise ConfigError(
                "Cannot prepare the private state directory; check GPUSTACKCTL_STATE_DIR and directory permissions.",
                details={
                    "reason": "state_directory_unavailable",
                    "path": str(state_root),
                },
            ) from None
        return
    except OSError as exc:
        raise ConfigError(
            "Cannot prepare the private state directory; check GPUSTACKCTL_STATE_DIR and directory permissions.",
            details={
                "reason": "state_directory_unavailable",
                "path": str(state_root),
                "os_error": str(exc),
            },
        ) from None

    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or not os.access(state_root, os.R_OK | os.W_OK | os.X_OK)
    ):
        raise ConfigError(
            "Cannot prepare the private state directory; check GPUSTACKCTL_STATE_DIR and directory permissions.",
            details={
                "reason": "state_directory_unavailable",
                "path": str(state_root),
            },
        )


def _verify_tls_configuration(source: Mapping[str, str]) -> None:
    ca_file = env_string(source, "SSL_CERT_FILE")
    ca_dir = env_string(source, "SSL_CERT_DIR")
    if ca_file is not None:
        # System CA bundles are frequently symlinks; avoid O_NOFOLLOW while still
        # opening non-blocking so FIFOs or unreadable paths fail immediately.
        try:
            fd = os.open(ca_file, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
            try:
                info = os.fstat(fd)
            finally:
                os.close(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("SSL_CERT_FILE is not a regular file")
        except (OSError, ValueError):
            raise ConfigError(
                _INVALID_TLS_CA_MESSAGE,
                details={"reason": "tls_ca_invalid", "field": "SSL_CERT_FILE"},
            ) from None

    if ca_dir is not None and not Path(ca_dir).is_dir():
        raise ConfigError(
            _INVALID_TLS_CA_MESSAGE,
            details={"reason": "tls_ca_invalid", "field": "SSL_CERT_DIR"},
        )

    if ca_file is not None or ca_dir is not None:
        try:
            ssl.create_default_context(cafile=ca_file, capath=ca_dir)
        except (OSError, ValueError):
            raise ConfigError(
                _INVALID_TLS_CA_MESSAGE,
                details={"reason": "tls_ca_invalid"},
            ) from None
        return

    if source is os.environ:
        tls_context()


def _build_config_file_check(
    *,
    document: ConfigDocument,
    selected_profile: str | None,
    raw_profile: Any,
    source: Mapping[str, str],
    active_env_overrides: list[str],
    warnings: list[dict[str, Any]],
    config_file_warning: ConfigError | None = None,
) -> dict[str, Any]:
    profile_obj = (
        document.profiles.get(selected_profile)
        if selected_profile is not None
        else None
    )
    shadowed: list[str] = []
    if profile_obj is not None:
        if env_string(source, "GPUSTACK_URL") and profile_obj.url:
            shadowed.append("GPUSTACK_URL")
        if env_string(source, "GPUSTACK_API_KEY") and profile_obj.api_key:
            shadowed.append("GPUSTACK_API_KEY")
        if (
            env_string(source, "GPUSTACK_ORGANIZATION_ID")
            and profile_obj.organization_id
        ):
            shadowed.append("GPUSTACK_ORGANIZATION_ID")
    env_profile = env_string(source, "GPUSTACK_PROFILE")
    if (
        document.exists
        and document.default_profile
        and raw_profile is None
        and env_profile is not None
        and env_profile != document.default_profile
    ):
        shadowed.append("GPUSTACK_PROFILE")

    status = "ok"
    if shadowed:
        status = "warning"
        warnings.append(
            {
                "code": "environment_overrides_active",
                "message": (
                    f"Environment overrides ({', '.join(shadowed)}) take precedence "
                    "over stored profile settings."
                ),
                "details": {"variables": shadowed},
            }
        )

    if config_file_warning is not None:
        status = "warning"
        warn_reason = str(
            config_file_warning.details.get("reason") or "config_file_warning"
        )
        warn_path = str(config_file_warning.details.get("path") or document.path)
        warn_details = redact_url_credentials(
            dict(config_file_warning.details), preserve_locations=True
        )
        if warn_reason == "config_credentials_not_private":
            warn_details.setdefault("suggested_commands", [f"chmod 600 {warn_path}"])
        warnings.append(
            {
                "code": warn_reason,
                "message": config_file_warning.message,
                "details": warn_details,
            }
        )
        file_detail = (
            f"Config file warning at {warn_path}: {config_file_warning.message}"
        )
    elif document.exists:
        profile_text = (
            f"profile '{selected_profile}'"
            if selected_profile is not None
            else "no profile selected"
        )
        file_detail = (
            f"Verified {document.path} (regular file, mode 0600, {profile_text})"
        )
    else:
        file_detail = f"No config file at {document.path}"

    if active_env_overrides:
        env_detail = (
            f"; active environment overrides: {', '.join(active_env_overrides)}."
        )
    else:
        env_detail = "; no environment overrides."

    return {
        "name": "config_file",
        "status": status,
        "detail": file_detail + env_detail,
    }


def _build_tls_and_proxy_check(
    *,
    url: str,
    source: Mapping[str, str],
    warnings: list[dict[str, Any]],
) -> dict[str, Any]:
    base_url = derive_public_server_base(url)
    parsed = urlsplit(base_url)
    uses_proxy_env = use_proxy_env_for_url(base_url)
    proxy_vars = [
        name
        for name in _PROXY_ENV_NAMES
        if env_string(source, name) or env_string(source, name.lower())
    ]
    no_proxy_set = bool(
        env_string(source, "NO_PROXY") or env_string(source, "no_proxy")
    )

    if parsed.scheme == "https":
        ca_vars = [
            name
            for name in ("SSL_CERT_FILE", "SSL_CERT_DIR")
            if env_string(source, name) is not None
        ]
        tls_detail = (
            f"HTTPS TLS verification enabled ({', '.join(ca_vars)})"
            if ca_vars
            else "HTTPS TLS verification enabled (system trust store)"
        )
        status = "ok"
    elif _is_loopback_host(parsed.hostname):
        tls_detail = "Cleartext HTTP on loopback host"
        status = "ok"
    else:
        tls_detail = "Cleartext HTTP without TLS on non-loopback host"
        status = "warning"
        warnings.append(
            {
                "code": "cleartext_http_url",
                "message": (
                    "GPUSTACK_URL uses cleartext HTTP on a non-loopback host; "
                    "management credentials are sent without TLS."
                ),
                "details": {},
            }
        )

    if not uses_proxy_env:
        proxy_detail = (
            f"proxy env ({', '.join(proxy_vars)}) bypassed for literal IP host"
            if proxy_vars
            else "literal IP host bypasses proxy env"
        )
    elif proxy_vars:
        suffix = " with NO_PROXY" if no_proxy_set else ""
        proxy_detail = f"proxy env active ({', '.join(proxy_vars)}{suffix})"
    elif no_proxy_set:
        proxy_detail = "direct connection (NO_PROXY set)"
    else:
        proxy_detail = "direct connection (no proxy env set)"

    return {
        "name": "tls_and_proxy",
        "status": status,
        "detail": f"{tls_detail}; {proxy_detail}.",
    }


def _is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    if hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _is_auth_rejection(error: CLIError) -> bool:
    status_code = error.details.get("status_code")
    return error.code == "remote_access_denied" or status_code in {401, 403}


def _normalize_remote_error(
    endpoint: str, error: CLIError, *, auth_probe: bool
) -> CLIError:
    status_code = error.details.get("status_code")
    details = redact_url_credentials(dict(error.details), preserve_locations=True)
    details.setdefault("path", endpoint)
    if _is_auth_rejection(error):
        target = "management credentials" if auth_probe else f"{endpoint} request"
        suffix = f" (HTTP {status_code})" if status_code is not None else ""
        return APIError(
            f"GPUStack Server rejected {target}{suffix}.",
            code="remote_access_denied",
            details=details,
        )
    if isinstance(error, APIError):
        return APIError(
            _describe_remote_failure(endpoint, error),
            code=error.code,
            details=details,
        )
    return error


def _describe_remote_failure(endpoint: str, error: CLIError) -> str:
    status_code = error.details.get("status_code")
    if _is_auth_rejection(error):
        suffix = f" (HTTP {status_code})" if status_code is not None else ""
        return f"GPUStack Server rejected request to {endpoint}{suffix}."
    if error.code == "remote_unavailable" and status_code is None:
        exc_name = error.details.get("exception_type") or "transport error"
        return f"Could not reach {endpoint} ({exc_name})."
    if status_code is not None:
        return f"GPUStack Server returned HTTP {status_code} for {endpoint}."
    return str(redact_url_credentials(error.message, preserve_locations=True))


def _fallback_profile_summary(
    source: Mapping[str, str],
    *,
    raw_profile: Any,
    raw_org: Any,
) -> dict[str, Any]:
    env_profile = env_string(source, "GPUSTACK_PROFILE")
    selected = (
        raw_profile.strip()
        if isinstance(raw_profile, str) and raw_profile.strip()
        else env_profile
    )
    env_url = env_string(source, "GPUSTACK_URL")
    env_key = env_string(source, "GPUSTACK_API_KEY")
    env_org = env_string(source, "GPUSTACK_ORGANIZATION_ID")
    org_arg = str(raw_org).strip() if raw_org is not None else None
    return {
        "selected": selected,
        "url": public_config_url(env_url),
        "organization_id": org_arg if org_arg is not None else env_org,
        "api_key_configured": env_key is not None,
        "sources": {
            "profile": (
                "argument:--profile"
                if raw_profile is not None
                else (
                    "environment:GPUSTACK_PROFILE"
                    if env_profile is not None
                    else "unknown"
                )
            ),
            "url": "environment:GPUSTACK_URL" if env_url is not None else "unknown",
            "api_key": (
                "environment:GPUSTACK_API_KEY" if env_key is not None else "unknown"
            ),
            "organization_id": (
                "argument:--organization-id"
                if raw_org is not None
                else (
                    "environment:GPUSTACK_ORGANIZATION_ID"
                    if env_org is not None
                    else "unknown"
                )
            ),
        },
    }


def _skipped(name: str, detail: str) -> dict[str, str]:
    return {"name": name, "status": "skipped", "detail": detail}


def _build_report(
    *,
    healthy: bool,
    profile_summary: dict[str, Any],
    checks: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "healthy": healthy,
        "read_only": True,
        "inference_request_count": 0,
        "profile": profile_summary,
        "checks": checks,
    }


def _fetch_tenant_api_keys(
    adapter: Any,
    *,
    requested_org_id: str,
) -> tuple[list[dict[str, Any]], bool]:
    """Read up to _API_KEY_PROBE_MAX_PAGES pages of API keys to catch pinned keys."""
    collected: list[dict[str, Any]] = []
    seen_ids: set[int | str] = set()
    truncated = False
    for page in range(1, _API_KEY_PROBE_MAX_PAGES + 1):
        try:
            payload = adapter.get_json(
                "/v2/api-keys",
                params={"page": page, "perPage": _API_KEY_PROBE_PER_PAGE},
            )
        except DependencyError:
            if page == 1:
                items = adapter.list_items_json(
                    "api_keys",
                    resource_name="api keys",
                    params={"perPage": _API_KEY_PROBE_PER_PAGE},
                    paginate=False,
                )
                return [item for item in items if isinstance(item, dict)], False
            raise
        page_items = adapter.extract_items(payload, "api keys")
        dict_items = [item for item in page_items if isinstance(item, dict)]
        page_ids = {
            item["id"] for item in dict_items if type(item.get("id")) in (int, str)
        }
        if page > 1 and (not dict_items or (page_ids and page_ids.issubset(seen_ids))):
            break
        seen_ids.update(page_ids)
        collected.extend(dict_items)
        if (
            pinned_key_organization_mismatch_warning(
                dict_items, requested_organization_id=requested_org_id
            )
            is not None
        ):
            break
        pagination = payload.get("pagination") if isinstance(payload, dict) else None
        total_page = (
            int_or_none(pagination.get("totalPage"), coerce=True)
            if isinstance(pagination, dict)
            else None
        )
        if total_page is not None:
            if page >= total_page:
                break
        elif len(page_items) < _API_KEY_PROBE_PER_PAGE:
            break
        if page == _API_KEY_PROBE_MAX_PAGES and (
            total_page is None or total_page > _API_KEY_PROBE_MAX_PAGES
        ):
            truncated = True
    return collected, truncated


def run_config_whoami(
    args: Namespace,
    context: CLIContext,
) -> dict[str, Any]:
    """Read caller identity, visible organizations, and effective scope without mutating Server."""
    adapter = adapt_client(context.client_builder(context.settings))
    raw_org = getattr(args, "organization_id", None)
    requested_org_id = (
        str(raw_org).strip()
        if raw_org is not None and str(raw_org).strip()
        else (
            context.settings.gpustack_organization_id
            or adapter.requested_organization_id()
        )
    )
    warnings: list[dict[str, Any]] = []
    scope = _collect_tenant_scope(
        adapter,
        requested_org_id=requested_org_id,
        warnings=warnings,
    )
    principal_summary = scope["principal"]
    organizations_summary = scope["organizations"]
    if principal_summary is None and organizations_summary is None:
        me_error = scope["me_error"]
        orgs_error = scope["orgs_error"]
        primary_error = me_error or orgs_error
        primary_path = (
            "/v2/users/me"
            if me_error is primary_error
            else "/v2/users/me/organizations"
        )
        if isinstance(primary_error, ssl.SSLError):
            raise APIError(
                "TLS handshake with GPUStack Server failed.",
                code="remote_unavailable",
                details={
                    "path": primary_path,
                    "exception_type": type(primary_error).__name__,
                    "reason": "tls_handshake_failed",
                },
            )
        if isinstance(primary_error, CLIError):
            normalized = _normalize_remote_error(
                primary_path, primary_error, auth_probe=True
            )
            if isinstance(normalized, APIError):
                raise normalized
            raise APIError(
                _describe_remote_failure(primary_path, normalized),
                code="remote_unavailable",
                details=normalized.details,
            )
        raise APIError(
            "Could not read /v2/users/me or /v2/users/me/organizations.",
            code="remote_unavailable",
            details={"failed_probes": scope["failed_probes"]},
        )

    organization_count = (
        len(organizations_summary) if organizations_summary is not None else None
    )
    user_label = (
        principal_summary.get("username") or principal_summary.get("id")
        if principal_summary is not None
        else "unknown"
    )
    count_text = (
        f"{organization_count} visible organization(s)"
        if organization_count is not None
        else "visible organizations unknown"
    )
    return render_success(
        summary=f"Observed GPUStack identity {user_label} ({count_text}).",
        data={
            "read_only": True,
            "inference_request_count": 0,
            "server_url": public_config_url(context.settings.gpustack_url),
            "profile": context.settings.profile,
            "requested_organization_id": scope["requested_organization_id"],
            "principal": principal_summary,
            "organizations": organizations_summary,
            "organization_count": organization_count,
        },
        warnings=warnings or None,
    )


def _collect_tenant_scope(
    adapter: Any,
    *,
    requested_org_id: str | None,
    warnings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Read caller identity, org memberships, and pinned-key X-Organization-Id conflicts."""
    requested_org_id = (
        str(requested_org_id).strip()
        if requested_org_id is not None and str(requested_org_id).strip()
        else None
    )
    principal_summary: dict[str, Any] | None = None
    organizations_summary: list[dict[str, Any]] | None = None
    me_error: Exception | None = None
    orgs_error: Exception | None = None
    me_failed = False
    orgs_failed = False
    api_keys_failed = False

    try:
        me_payload = adapter.get_json("/v2/users/me")
        if isinstance(me_payload, dict):
            is_admin = me_payload.get("is_admin")
            principal_summary = {
                "id": int_or_none(me_payload.get("id"), coerce=True),
                "username": string_or_none(me_payload.get("username"), coerce=True),
                "is_admin": is_admin if isinstance(is_admin, bool) else None,
            }
        else:
            me_failed = True
    except (
        APIError,
        DependencyError,
        ValueError,
        TypeError,
        AttributeError,
        ssl.SSLError,
    ) as exc:
        principal_summary = None
        me_error = exc
        me_failed = True

    try:
        orgs_response = adapter.request("GET", "/v2/users/me/organizations")
        orgs_payload = orgs_response.json()
        if isinstance(orgs_payload, list):
            organizations_summary = []
            for entry in orgs_payload:
                if not isinstance(entry, dict):
                    continue
                org = (
                    entry["organization"]
                    if isinstance(entry.get("organization"), dict)
                    else entry
                )
                is_personal = org.get("is_personal")
                organizations_summary.append(
                    {
                        "id": int_or_none(org.get("id"), coerce=True),
                        "name": string_or_none(org.get("name"), coerce=True),
                        "is_personal": (
                            is_personal if isinstance(is_personal, bool) else None
                        ),
                        "role": string_or_none(entry.get("role"), coerce=True),
                    }
                )
        else:
            orgs_failed = True
    except (
        APIError,
        DependencyError,
        ValueError,
        TypeError,
        AttributeError,
        ssl.SSLError,
    ) as exc:
        organizations_summary = None
        orgs_error = exc
        orgs_failed = True

    status = "ok"
    mismatch_reasons: list[str] = []
    requested_org_int = normalize_positive_org_id(requested_org_id)

    if (
        requested_org_id is not None
        and principal_summary is not None
        and principal_summary.get("is_admin") is False
        and organizations_summary is not None
    ):
        visible_int_ids = {
            org_int
            for item in organizations_summary
            if (org_int := normalize_positive_org_id(item.get("id"))) is not None
        }
        visible_ids = sorted(str(item_id) for item_id in visible_int_ids)
        principal_int = normalize_positive_org_id(principal_summary.get("id"))
        principal_id = principal_summary.get("id")
        if requested_org_int is not None:
            in_memberships = requested_org_int in visible_int_ids or (
                principal_int is not None and requested_org_int == principal_int
            )
        else:
            in_memberships = requested_org_id in visible_ids or (
                principal_id is not None and requested_org_id == str(principal_id)
            )
        if not in_memberships:
            warnings.append(
                render_issue(
                    code="organization_scope_not_in_memberships",
                    message=(
                        "Requested organization ID is not in the caller's visible organization "
                        "memberships."
                    ),
                    details={
                        "requested_organization_id": requested_org_id,
                        "visible_organization_ids": visible_ids,
                    },
                )
            )
            status = "warning"
            mismatch_reasons.append("not in visible memberships")

    api_keys_truncated = False
    if requested_org_id is not None:
        try:
            key_items, api_keys_truncated = _fetch_tenant_api_keys(
                adapter, requested_org_id=requested_org_id
            )
        except (
            APIError,
            DependencyError,
            ValueError,
            TypeError,
            AttributeError,
            ssl.SSLError,
        ):
            key_items = []
            api_keys_failed = True
        mismatch_warning = pinned_key_organization_mismatch_warning(
            key_items, requested_organization_id=requested_org_id
        )
        if mismatch_warning is not None:
            warnings.append(mismatch_warning)
            status = "warning"
            mismatch_reasons.append("pinned API key ignores X-Organization-Id")
        elif api_keys_truncated:
            status = "warning"
            limit = _API_KEY_PROBE_MAX_PAGES * _API_KEY_PROBE_PER_PAGE
            mismatch_reasons.append(f"/v2/api-keys scan capped at {limit} keys")
            warnings.append(
                render_issue(
                    code="tenant_scope_probe_truncated",
                    message=(
                        f"API key scan reached the bounded limit of {limit} keys "
                        "without observing a pinned-key mismatch; later keys were not scanned."
                    ),
                    details={
                        "max_pages": _API_KEY_PROBE_MAX_PAGES,
                        "per_page": _API_KEY_PROBE_PER_PAGE,
                        "scanned_keys": len(key_items),
                    },
                )
            )

    failed_probes: list[str] = []
    if me_failed:
        failed_probes.append("/v2/users/me")
    if orgs_failed:
        failed_probes.append("/v2/users/me/organizations")
    if requested_org_id is not None and api_keys_failed:
        failed_probes.append("/v2/api-keys")

    if failed_probes:
        status = "warning"
        warnings.append(
            render_issue(
                code="tenant_scope_probe_incomplete",
                message=(
                    "Tenant scope verification could not read "
                    f"{', '.join(failed_probes)}."
                ),
                details={"failed_probes": failed_probes},
            )
        )

    if principal_summary is None and organizations_summary is None:
        status = "warning"
        if api_keys_failed:
            detail = (
                "Could not read /v2/users/me, /v2/users/me/organizations, or /v2/api-keys "
                "(insufficient permissions or unsupported endpoints)."
            )
        else:
            detail = (
                "Could not read /v2/users/me or /v2/users/me/organizations "
                "(insufficient permissions or unsupported endpoints)."
            )
    else:
        if failed_probes:
            mismatch_reasons.append(
                f"incomplete tenant probe ({', '.join(failed_probes)})"
            )
        user_label = (
            principal_summary.get("username") or principal_summary.get("id")
            if principal_summary is not None
            else "unknown"
        )
        org_count = (
            len(organizations_summary)
            if organizations_summary is not None
            else "unknown"
        )
        org_text = requested_org_id if requested_org_id is not None else "none"
        detail = (
            f"Verified tenant scope (principal: {user_label}, "
            f"organizations: {org_count}, requested_organization_id: {org_text})"
        )
        if mismatch_reasons:
            detail = f"{detail}; warning: {', '.join(mismatch_reasons)}."
        else:
            detail = f"{detail}."

    return {
        "status": status,
        "detail": detail,
        "principal": principal_summary,
        "organizations": organizations_summary,
        "requested_organization_id": requested_org_id,
        "me_error": me_error,
        "orgs_error": orgs_error,
        "failed_probes": failed_probes,
    }


def _probe_tenant_scope(
    adapter: Any,
    *,
    requested_org_id: str | None,
    warnings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the tenant_scope check entry for `config check --check-tenant`."""
    collected = _collect_tenant_scope(
        adapter,
        requested_org_id=requested_org_id,
        warnings=warnings,
    )
    return {
        "name": "tenant_scope",
        "status": collected["status"],
        "detail": collected["detail"],
        "principal": collected["principal"],
        "organizations": collected["organizations"],
        "requested_organization_id": collected["requested_organization_id"],
    }


def _root_probe_target(adapter: Any, endpoint: str) -> str:
    """Resolve an unversioned root probe path without /v2 prefix rewriting."""
    client_base_url = getattr(getattr(adapter, "_client", None), "base_url", None)
    if isinstance(client_base_url, str) and client_base_url.strip():
        return f"{derive_public_server_base(client_base_url)}{endpoint}"
    try:
        transport = adapter._get_httpx_client()
    except DependencyError:
        return endpoint
    transport_base = getattr(transport, "base_url", None)
    if transport_base and urlsplit(str(transport_base)).scheme:
        return f"{derive_public_server_base(str(transport_base))}{endpoint}"
    return endpoint


def _issue_unversioned_probe(
    adapter: Any, endpoint: str
) -> tuple[str, Any, str | None]:
    """Run one bounded GET against an unversioned root probe endpoint."""
    try:
        response = adapter.request("GET", _root_probe_target(adapter, endpoint))
    except APIError as exc:
        status_code = exc.details.get("status_code")
        if status_code == 404:
            return "not_exposed", None, "not_exposed"
        if isinstance(status_code, int):
            return "degraded", None, f"http_{status_code}"
        return "degraded", None, "unavailable"
    except (DependencyError, ssl.SSLError):
        return "degraded", None, "unavailable"
    return "ok", response, None


def _parse_text_probe(response: Any) -> tuple[bool, str]:
    """Parse /healthz or /readyz JSON or plain-text status payloads."""
    text: str | None = None
    json_fn = getattr(response, "json", None)
    if callable(json_fn):
        with suppress(Exception):
            decoded = json_fn()
            if isinstance(decoded, str):
                text = decoded.strip()
            elif isinstance(decoded, dict):
                status_val = string_or_none(decoded.get("status"), coerce=True)
                if status_val is not None:
                    text = status_val
    if text is None:
        raw_text = getattr(response, "text", None)
        if isinstance(raw_text, str):
            text = raw_text.strip()
        else:
            raw_content = getattr(response, "content", None)
            if isinstance(raw_content, (bytes, bytearray)):
                text = bytes(raw_content).decode("utf-8", errors="replace").strip()
            else:
                text = ""
    cleaned = str(
        redact_url_credentials(" ".join(text.split()), preserve_locations=True)
    )[:64]
    if cleaned.lower() in {"", "ok", "healthy", "ready", "true"}:
        return True, cleaned or "ok"
    return False, cleaned


def _parse_version_probe(response: Any) -> tuple[bool, str | None, str | None, str]:
    """Parse /version JSON payload returning (ok, version, git_commit, label)."""
    try:
        decoded = response.json()
    except Exception:
        return False, None, None, "invalid_response"
    if not isinstance(decoded, dict):
        return False, None, None, "invalid_response"
    version = string_or_none(decoded.get("version"), coerce=True)
    git_commit = string_or_none(decoded.get("git_commit"), coerce=True)
    if version is None and git_commit is None:
        return False, None, None, "missing_version"
    return True, version, git_commit, "ok"


def _probe_server_endpoints(
    adapter: Any,
    *,
    warnings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the server_probes check entry for `config check --probes`."""
    probe_outcomes: dict[str, str] = {}
    probe_values: dict[str, str] = {}
    failed_probes: list[str] = []

    for endpoint, key in (("/healthz", "healthz"), ("/readyz", "readyz")):
        outcome, response, err_label = _issue_unversioned_probe(adapter, endpoint)
        if outcome == "ok":
            is_healthy, value = _parse_text_probe(response)
            if is_healthy:
                probe_outcomes[key] = "ok"
                probe_values[key] = value
            else:
                probe_outcomes[key] = "degraded"
                probe_values[key] = value
                failed_probes.append(f"{endpoint} ({value})")
        elif outcome == "not_exposed":
            probe_outcomes[key] = "not_exposed"
            probe_values[key] = "not_exposed"
        else:
            label = err_label or "unavailable"
            probe_outcomes[key] = "degraded"
            probe_values[key] = label
            failed_probes.append(f"{endpoint} ({label})")

    version_outcome, version_resp, version_err = _issue_unversioned_probe(
        adapter, "/version"
    )
    version_value: str | None = None
    git_commit_value: str | None = None
    if version_outcome == "ok":
        ver_ok, version_value, git_commit_value, version_state = _parse_version_probe(
            version_resp
        )
        if ver_ok:
            probe_outcomes["version"] = "ok"
            if version_value and git_commit_value:
                probe_values["version"] = f"{version_value}, commit {git_commit_value}"
            else:
                probe_values["version"] = version_value or git_commit_value or "ok"
        else:
            probe_outcomes["version"] = "degraded"
            probe_values["version"] = version_state
            failed_probes.append(f"/version ({version_state})")
    elif version_outcome == "not_exposed":
        probe_outcomes["version"] = "not_exposed"
        probe_values["version"] = "not_exposed"
    else:
        label = version_err or "unavailable"
        probe_outcomes["version"] = "degraded"
        probe_values["version"] = label
        failed_probes.append(f"/version ({label})")

    if failed_probes:
        status = "degraded"
        detail = (
            "Server probes degraded: "
            f"/healthz ({probe_values['healthz']}), "
            f"/readyz ({probe_values['readyz']}), "
            f"/version ({probe_values['version']})."
        )
        warnings.append(
            render_issue(
                code="server_probes_degraded",
                message=(
                    "Server health probes reported degraded status "
                    f"({', '.join(failed_probes)})."
                ),
                details={
                    "healthz": probe_values["healthz"],
                    "readyz": probe_values["readyz"],
                    "version_status": probe_values["version"],
                    "failed_probes": failed_probes,
                },
            )
        )
    elif all(outcome == "not_exposed" for outcome in probe_outcomes.values()):
        status = "not_exposed"
        detail = (
            "Unversioned server probes (/healthz, /readyz, /version) "
            "returned HTTP 404 (not exposed)."
        )
    else:
        status = "ok"
        detail = (
            f"Probed /healthz ({probe_values['healthz']}), "
            f"/readyz ({probe_values['readyz']}), "
            f"/version ({probe_values['version']})."
        )

    return {
        "name": "server_probes",
        "status": status,
        "detail": detail,
        "healthz": probe_values["healthz"],
        "readyz": probe_values["readyz"],
        "version": version_value,
        "git_commit": git_commit_value,
    }


def _fail_with_report(
    error: CLIError,
    *,
    profile_summary: dict[str, Any],
    checks: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    check_tenant: bool = False,
    check_probes: bool = False,
) -> NoReturn:
    checks_out = list(checks)
    if check_probes and all(item.get("name") != "server_probes" for item in checks_out):
        checks_out.append(
            _skipped(
                "server_probes",
                "Skipped because management connectivity was not established.",
            )
        )
    if check_tenant and all(item.get("name") != "tenant_scope" for item in checks_out):
        checks_out.append(
            _skipped(
                "tenant_scope",
                "Skipped because management connectivity was not established.",
            )
        )
    details = redact_url_credentials(dict(error.details), preserve_locations=True)
    config_file_failed = any(
        item.get("name") == "config_file" and item.get("status") == "failed"
        for item in checks_out
    )
    if (
        details.get("reason") == "config_credentials_not_private"
        and isinstance(details.get("path"), str)
        and details["path"]
    ):
        details.setdefault(
            "suggested_commands",
            [f"chmod 600 {details['path']}", "gpustackctl configure"],
        )
    elif config_file_failed:
        if "default_profile" in error.message or details.get("profiles"):
            details.setdefault(
                "suggested_commands",
                ["gpustackctl configure", "gpustackctl config list"],
            )
        else:
            details.setdefault("suggested_commands", ["gpustackctl configure"])
    else:
        details.setdefault("suggested_commands", list(_SUGGESTED_COMMANDS))
    error.details = details
    error.data = _build_report(
        healthy=False,
        profile_summary=profile_summary,
        checks=checks_out,
    )
    error.warnings = list(warnings)
    raise error
