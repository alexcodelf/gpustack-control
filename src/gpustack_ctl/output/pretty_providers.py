"""Pretty renderers for model-providers commands."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TextIO

from ..core.redaction import (
    redact_sensitive_fields,
    scrub_inline_secrets,
    scrub_log_text,
)
from .rendering import (
    as_dict as _as_dict,
)
from .rendering import (
    as_list as _as_list,
)
from .rendering import (
    print_issue_section as _print_issue_section,
)
from .rendering import (
    write_heading as _write_heading,
)
from .rendering import (
    write_key_values as _write_key_values,
)
from .rendering import (
    write_line as _write_line,
)
from .rendering import (
    write_mapped_table as _write_table,
)

_SENSITIVE_DISPLAY_DROP = frozenset({"api_tokens", "api_token", "hunyuanauthkey"})


def _safe_display_value(value: Any) -> Any:
    """Redact credentials and raw token inputs before pretty formatting."""
    if isinstance(value, dict):
        sanitized = scrub_inline_secrets(
            redact_sensitive_fields(value, drop_fields=_SENSITIVE_DISPLAY_DROP),
        )
        if isinstance(sanitized, dict) and isinstance(value.get("api_tokens"), list):
            hashes = _extract_hashes(value["api_tokens"])
            sanitized["api_tokens"] = [{"hash": h} for h in hashes]
        return sanitized
    if isinstance(value, list):
        return [_safe_display_value(item) for item in value]
    if isinstance(value, str):
        return scrub_log_text(value, preserve_url_locations=True)
    return value


def _extract_hashes(raw_tokens: Any) -> list[str]:
    hashes: list[str] = []
    for entry in _as_list(raw_tokens):
        if (
            isinstance(entry, dict)
            and isinstance(entry.get("hash"), str)
            and entry["hash"]
        ):
            hashes.append(entry["hash"])
    return hashes


def _format_model_summary(models: Any) -> str:
    items = [item for item in _as_list(models) if isinstance(item, dict)]
    if not items:
        return "-"
    names = [str(item["name"]) for item in items if item.get("name")]
    if not names:
        return f"{len(items)}"
    preview = ", ".join(names[:3])
    if len(names) > 3:
        return f"{preview} (+{len(names) - 3})"
    return preview


def _render_provider_details(stream: TextIO, resource: dict[str, Any]) -> None:
    if not resource:
        return
    config = _as_dict(resource.get("config"))
    safe_config = _safe_display_value(config)
    hashes = _extract_hashes(resource.get("api_tokens"))
    token_count = (
        resource.get("api_token_count")
        if isinstance(resource.get("api_token_count"), int)
        else len(hashes)
    )
    proxy_url = resource.get("proxy_url")
    safe_proxy_url = (
        scrub_log_text(proxy_url, preserve_url_locations=True)
        if isinstance(proxy_url, str)
        else proxy_url
    )
    _write_key_values(
        stream,
        "Provider",
        [
            ("id", resource.get("id")),
            ("name", resource.get("name")),
            ("type", config.get("type")),
            ("description", resource.get("description")),
            ("timeout", resource.get("timeout")),
            ("proxy_url", safe_proxy_url),
            ("proxy_timeout", resource.get("proxy_timeout")),
            ("api_token_count", token_count),
            ("owner_principal_id", resource.get("owner_principal_id")),
            ("created_at", resource.get("created_at")),
            ("updated_at", resource.get("updated_at")),
        ],
    )
    if isinstance(safe_config, dict):
        config_rows = [(str(k), v) for k, v in safe_config.items() if k != "type"]
        if config_rows:
            _write_key_values(stream, "Config", config_rows)
    if hashes:
        _write_heading(stream, "Token hashes:")
        for digest in hashes:
            _write_line(stream, f"- {digest}")
    models = [
        item for item in _as_list(resource.get("models")) if isinstance(item, dict)
    ]
    if models:
        _write_heading(stream, "Models:")
        rows = [
            {
                "name": item.get("name"),
                "category": item.get("category") or "-",
            }
            for item in models
        ]
        _write_table(stream, (("NAME", "name"), ("CATEGORY", "category")), rows)


def _print_pretty_provider_list(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    items = [item for item in _as_list(data.get("items")) if isinstance(item, dict)]
    _write_line(stream, payload.get("summary") or "Model providers listed.")
    if not items:
        _write_line(stream, "No model providers matched the requested filters.")
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return
    rows = []
    for item in items:
        config = _as_dict(item.get("config"))
        hashes = _extract_hashes(item.get("api_tokens"))
        token_count = (
            item.get("api_token_count")
            if isinstance(item.get("api_token_count"), int)
            else len(hashes)
        )
        rows.append(
            {
                "id": item.get("id"),
                "name": item.get("name"),
                "type": config.get("type"),
                "models": _format_model_summary(item.get("models")),
                "tokens": token_count,
                "timeout": item.get("timeout"),
                "owner_principal_id": item.get("owner_principal_id"),
            }
        )
    _write_table(
        stream,
        (
            ("ID", "id"),
            ("NAME", "name"),
            ("TYPE", "type"),
            ("MODELS", "models"),
            ("TOKENS", "tokens"),
            ("TIMEOUT", "timeout"),
            ("OWNER", "owner_principal_id"),
        ),
        rows,
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_provider_get(payload: dict[str, Any], *, stream: TextIO) -> None:
    resource = _as_dict(_as_dict(payload.get("data")).get("resource"))
    _write_line(stream, payload.get("summary") or "Model provider retrieved.")
    _render_provider_details(stream, resource)
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


PRETTY_RENDERERS: dict[str, Callable[..., None]] = {
    "model-providers list": _print_pretty_provider_list,
    "model-providers get": _print_pretty_provider_get,
}
