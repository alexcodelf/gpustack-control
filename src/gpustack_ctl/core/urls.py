"""URL normalization helpers shared across GPUStack integrations."""

from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit


def validate_server_url(base_url: str) -> None:
    """Validate the supported connection form without putting the input in errors."""
    parsed = urlsplit(base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.port == 0
        or parsed.username is not None
        or parsed.password is not None
        or "?" in base_url
        or "#" in base_url
        or "\\" in base_url
        or any(
            character.isspace() or not character.isprintable() for character in base_url
        )
    ):
        raise ValueError("unsupported server URL")


def public_config_url(value: str | None) -> str | None:
    """Hide URL credentials in old profiles and environment values without changing stored settings."""
    if value is None:
        return None
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return "[invalid URL]"
        # Accessing port validates it, even though display preserves its original spelling.
        _ = parsed.port
        netloc = parsed.netloc.rsplit("@", 1)[-1]
        return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    except ValueError:
        return "[invalid URL]"


def derive_public_server_base(base_url: str) -> str:
    """Normalize a GPUStack URL to the public server base without API version suffix."""

    parsed = urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/v2") or path.endswith("/v1"):
        path = path[:-3]
    # Credentials belong in the authentication configuration, never in a
    # server identity that may be returned in success or error output.
    netloc = parsed.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parsed.scheme, netloc, path or "", "", "")).rstrip("/")


def derive_management_api_base(base_url: str) -> str:
    """Return the normalized GPUStack management API base URL."""

    return f"{derive_public_server_base(base_url)}/v2"


def derive_inference_api_base(base_url: str) -> str:
    """Return the normalized GPUStack inference API base URL."""

    return f"{derive_public_server_base(base_url)}/v1"
