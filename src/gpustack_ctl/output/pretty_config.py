"""Pretty renderers for configuration and capabilities commands."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, TextIO

from .rendering import (
    as_dict as _as_dict,
)
from .rendering import (
    as_list as _as_list,
)
from .rendering import (
    command_tail as _command_tail,
)
from .rendering import (
    print_issue_section as _print_issue_section,
)
from .rendering import (
    stringify_scalar as _stringify_scalar,
)
from .rendering import (
    style_label as _style_label,
)
from .rendering import (
    style_status_token as _style_status_token,
)
from .rendering import (
    table_value as _table_value,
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
from .rendering import (
    write_table as _write_rendering_table,
)
from .terminal import terminal_text


def _print_pretty_configuration(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    command = _command_tail(str(payload.get("meta", {}).get("command") or ""))
    if command == "config list":
        profiles = [_as_dict(profile) for profile in _as_list(data.get("profiles"))]
        rows = [
            {
                "name": profile.get("name"),
                "default": "*" if profile.get("default") else "-",
                "url": profile.get("url"),
                "api_key": "set" if profile.get("api_key_set") else "missing",
                "organization_id": profile.get("organization_id"),
            }
            for profile in profiles
        ]
        _write_table(
            stream,
            (
                ("NAME", "name"),
                ("DEFAULT", "default"),
                ("URL", "url"),
                ("API_KEY", "api_key"),
                ("ORGANIZATION_ID", "organization_id"),
            ),
            rows,
        )
        if not profiles:
            _write_line(stream, "No configured profiles.")
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return
    _write_line(stream, payload.get("summary") or "Configuration")
    _write_key_values(
        stream,
        "Configuration",
        [
            (key, data.get(key))
            for key in ("config_file", "config_exists", "profile", "default_profile")
        ],
    )
    fields = ("url", "api_key_set", "organization_id")
    values_title = "Saved profile" if command == "configure" else "Effective values"
    for key, title in (
        ("values", values_title),
        ("profile_values", "Stored profile"),
    ):
        values = _as_dict(data.get(key))
        if values:
            _write_key_values(
                stream, title, [(field, values.get(field)) for field in fields]
            )
    if data.get("sources"):
        _write_key_values(
            stream, "Configuration sources", list(_as_dict(data["sources"]).items())
        )
    if isinstance(data.get("check"), dict):
        print_config_check_sections(stream, data["check"])
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def print_config_check_sections(stream: TextIO, data: dict[str, Any]) -> None:
    """Render profile summary and diagnostic check rows for config check."""
    profile = _as_dict(data.get("profile"))
    sources = _as_dict(profile.get("sources"))
    sources_text = (
        ", ".join(f"{key}={_stringify_scalar(val)}" for key, val in sources.items())
        if sources
        else None
    )
    _write_key_values(
        stream,
        "Profile",
        [
            ("healthy", data.get("healthy")),
            ("selected", profile.get("selected")),
            ("url", profile.get("url")),
            ("organization_id", profile.get("organization_id")),
            ("api_key_configured", profile.get("api_key_configured")),
            ("sources", sources_text),
            ("read_only", data.get("read_only")),
            ("inference_request_count", data.get("inference_request_count")),
        ],
    )
    checks = [
        _as_dict(item)
        for item in _as_list(data.get("checks"))
        if isinstance(item, dict)
    ]
    if not checks:
        return
    rows: list[list[str]] = []
    for item in checks:
        detail = str(item.get("detail") or "-")
        extras: list[str] = []
        server_version = item.get("server_version")
        if server_version is not None and str(server_version) not in detail:
            extras.append(f"version={server_version}")
        latency_ms = item.get("latency_ms")
        if (
            isinstance(latency_ms, (int, float))
            and not isinstance(latency_ms, bool)
            and "ms" not in detail
        ):
            extras.append(f"latency={latency_ms:.1f}ms")
        visible_clusters = item.get("visible_clusters")
        if (
            isinstance(visible_clusters, int)
            and not isinstance(visible_clusters, bool)
            and "cluster" not in detail.lower()
        ):
            extras.append(f"visible_clusters={visible_clusters}")
        if extras:
            detail = (
                f"{detail} ({', '.join(extras)})"
                if detail != "-"
                else ", ".join(extras)
            )
        rows.append(
            [
                _table_value(item.get("name")),
                _table_value(item.get("status")),
                _table_value(detail),
            ]
        )
    _write_heading(stream, "Checks:")
    _write_rendering_table(
        stream,
        ("CHECK", "STATUS", "DETAIL"),
        rows,
        protect_columns=("CHECK", "STATUS"),
    )
    probes_check = next(
        (
            item
            for item in checks
            if item.get("name") == "server_probes" and item.get("status") != "skipped"
        ),
        None,
    )
    if probes_check is not None:
        _print_server_probes_section(stream, probes_check)
    tenant_check = next(
        (
            item
            for item in checks
            if item.get("name") == "tenant_scope" and item.get("status") != "skipped"
        ),
        None,
    )
    if tenant_check is not None:
        _print_tenant_scope_section(stream, tenant_check)


def _print_server_probes_section(stream: TextIO, probes_check: dict[str, Any]) -> None:
    _write_key_values(
        stream,
        "Server probes",
        [
            ("status", probes_check.get("status")),
            ("healthz", probes_check.get("healthz")),
            ("readyz", probes_check.get("readyz")),
            ("version", probes_check.get("version")),
            ("git_commit", probes_check.get("git_commit")),
        ],
    )


def _format_tenant_principal(principal: Any) -> str:
    if not isinstance(principal, dict):
        return "unknown"
    username = principal.get("username")
    principal_id = principal.get("id")
    if username and principal_id is not None:
        return f"{username} (id={principal_id})"
    if username:
        return str(username)
    if principal_id is not None:
        return f"id={principal_id}"
    return "unknown"


def _format_tenant_organizations(organizations: Any) -> str:
    if organizations is None:
        return "unknown"
    if not isinstance(organizations, list):
        return "unknown"
    if not organizations:
        return "none"
    parts: list[str] = []
    for org in organizations:
        if not isinstance(org, dict):
            continue
        org_id = org.get("id")
        org_name = org.get("name")
        org_role = org.get("role")
        if org_id is not None and org_name:
            label = f"{org_id}:{org_name}"
        elif org_id is not None:
            label = str(org_id)
        elif org_name:
            label = str(org_name)
        else:
            continue
        if org_role:
            label = f"{label} ({org_role})"
        parts.append(label)
    return ", ".join(parts) or "none"


def _print_tenant_scope_section(stream: TextIO, tenant_check: dict[str, Any]) -> None:
    principal = tenant_check.get("principal")
    is_admin = (
        principal.get("is_admin")
        if isinstance(principal, dict) and isinstance(principal.get("is_admin"), bool)
        else None
    )
    _write_key_values(
        stream,
        "Tenant scope",
        [
            ("principal", _format_tenant_principal(principal)),
            ("is_admin", is_admin),
            (
                "requested_organization_id",
                tenant_check.get("requested_organization_id"),
            ),
            (
                "organizations",
                _format_tenant_organizations(tenant_check.get("organizations")),
            ),
        ],
    )


def _print_pretty_config_check(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    _write_line(stream, payload.get("summary") or "Configuration check completed.")
    print_config_check_sections(stream, data)
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_config_whoami(payload: dict[str, Any], *, stream: TextIO) -> None:
    """Render caller identity and visible organization memberships."""
    data = _as_dict(payload.get("data"))
    principal = _as_dict(data.get("principal"))
    is_admin = principal.get("is_admin")
    _write_line(stream, payload.get("summary") or "GPUStack identity.")
    _write_key_values(
        stream,
        "Identity",
        [
            ("username", principal.get("username")),
            ("user_id", principal.get("id")),
            ("is_admin", is_admin if isinstance(is_admin, bool) else None),
            ("profile", data.get("profile")),
            ("server_url", data.get("server_url")),
            ("requested_organization_id", data.get("requested_organization_id")),
            ("organization_count", data.get("organization_count")),
        ],
    )
    orgs_raw = data.get("organizations")
    if isinstance(orgs_raw, list) and orgs_raw:
        rows = [
            {
                "id": item.get("id"),
                "name": item.get("name"),
                "role": item.get("role"),
                "personal": item.get("is_personal"),
            }
            for item in orgs_raw
            if isinstance(item, dict)
        ]
        if rows:
            _write_heading(stream, "Organizations:")
            _write_table(
                stream,
                (
                    ("ID", "id"),
                    ("NAME", "name"),
                    ("ROLE", "role"),
                    ("PERSONAL", "personal"),
                ),
                rows,
            )
    elif orgs_raw == []:
        _write_line(stream, "No visible organizations.")
    elif orgs_raw is None:
        _write_line(stream, "Visible organizations unavailable.")
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_config_clear_key(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    _write_line(stream, payload.get("summary") or "Local profile key cleared.")
    _write_key_values(
        stream,
        "Local credentials",
        [
            ("config_file", data.get("config_file")),
            ("profile", data.get("profile")),
            ("changed", data.get("changed")),
            ("api_key_set", data.get("api_key_set")),
            ("remote_write", data.get("remote_write")),
            ("remote_revocation", data.get("remote_revocation")),
        ],
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_config_delete(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    remaining = _as_list(data.get("remaining_profiles"))
    _write_line(stream, payload.get("summary") or "Local profile deleted.")
    _write_key_values(
        stream,
        "Local profile",
        [
            ("config_file", data.get("config_file")),
            ("profile", data.get("profile")),
            ("deleted", data.get("deleted")),
            ("default_profile", data.get("default_profile")),
            (
                "remaining_profiles",
                ", ".join(_stringify_scalar(name) for name in remaining)
                if remaining
                else None,
            ),
            ("remote_write", data.get("remote_write")),
            ("remote_revocation", data.get("remote_revocation")),
        ],
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_local_command_schema(stream: TextIO, entry: dict[str, Any]) -> None:
    side_effect = _as_dict(entry.get("side_effect"))
    if side_effect:
        _write_line(
            stream,
            "  side_effect: "
            f"effect={_stringify_scalar(side_effect.get('effect'))}, "
            f"confirmation={_stringify_scalar(side_effect.get('confirmation'))}, "
            f"requires_settings={_stringify_scalar(side_effect.get('requires_settings'))}",
        )
    options = [
        _as_dict(opt) for opt in _as_list(entry.get("options")) if isinstance(opt, dict)
    ]
    if not options:
        schema = _as_dict(entry.get("arguments_schema"))
        props = _as_dict(schema.get("properties"))
        if not props:
            _write_line(stream, "  Arguments: (none)")
            return
        req_set = set(_as_list(schema.get("required")))
        flags_map = _as_dict(entry.get("flags"))
        for dest, prop_raw in props.items():
            prop = _as_dict(prop_raw)
            raw_flags = [str(f) for f in _as_list(flags_map.get(dest))]
            positional = "<positional>" in raw_flags
            flag_list = [f for f in raw_flags if f != "<positional>"]
            if not raw_flags:
                flag_list = [f"--{dest.replace('_', '-')}"]
            synth: dict[str, Any] = {
                "name": dest,
                "flags": flag_list,
                "positional": positional,
                "required": dest in req_set,
                "type": prop.get("type") or "string",
            }
            if "enum" in prop:
                synth["choices"] = prop["enum"]
            if "default" in prop:
                synth["default"] = prop["default"]
            if "description" in prop:
                synth["help"] = prop["description"]
            options.append(synth)
    rows: list[list[str]] = []
    for option in options:
        flags = [str(f) for f in _as_list(option.get("flags"))]
        if flags and option.get("positional"):
            label = f"{option.get('name')} | {', '.join(flags)}"
        elif flags:
            label = ", ".join(flags)
        else:
            label = str(option.get("name") or "-")
        arg_type = str(option.get("type") or "string")
        choices = _as_list(option.get("choices"))
        if choices:
            arg_type = f"{arg_type} ({','.join(str(c) for c in choices)})"
        default_text = (
            _stringify_scalar(option["default"]) if "default" in option else "-"
        )
        rows.append(
            [
                label,
                arg_type,
                "yes" if option.get("required") else "no",
                default_text,
                str(option.get("help") or "-"),
            ]
        )
    _write_heading(stream, "  Arguments:")
    _write_rendering_table(
        stream,
        headers=("ARGUMENT", "TYPE", "REQUIRED", "DEFAULT", "DESCRIPTION"),
        rows=rows,
    )


def _print_pretty_capabilities(payload: dict[str, Any], *, stream: TextIO) -> None:
    """Show local interfaces or the Server evidence requested by the caller."""
    data = _as_dict(payload.get("data"))
    _write_line(stream, payload.get("summary") or "GPUStack capabilities.")
    if not data:
        return
    versions = _as_dict(data.get("versions"))
    _write_line(stream)
    _write_key_values(
        stream,
        "Versions",
        [
            ("cli", versions.get("cli")),
            ("server", versions.get("server")),
        ],
    )
    capabilities = _as_dict(_as_dict(data.get("environment")).get("capabilities"))
    if _as_dict(data.get("scope")).get("local"):
        _write_line(
            stream, "Registered commands (confirmation and scope checks still apply):"
        )
        for entry in _as_list(_as_dict(capabilities.get("cli")).get("commands")):
            restriction = _as_dict(entry.get("execution_restriction"))
            suffix = f" [blocked: {restriction.get('reason')}]" if restriction else ""
            _write_line(
                stream,
                f"- {entry['command']}: {entry['description']}{suffix}",
            )
            if "options" in entry or "side_effect" in entry:
                _print_pretty_local_command_schema(stream, _as_dict(entry))
        _write_line(stream, "Server, permissions and runtime: unknown (not queried).")
        _write_line(stream, "Use gpustackctl COMMAND --help for options and examples.")
    if _as_dict(data.get("scope")).get("resource") == "models":
        fields = _as_dict(
            _as_dict(capabilities.get("server")).get("model_update_fields")
        )
        details = _as_dict(fields.get("details"))
        _write_key_values(
            stream,
            "Model update request",
            [
                ("status", fields.get("status")),
                ("reason", fields.get("reason")),
                ("path", details.get("path")),
                ("method", details.get("method")),
                ("observed_at", data.get("observed_at")),
            ],
        )
        for entry in _as_list(details.get("fields")):
            _write_line(
                stream,
                f"- {entry['name']}: patch={entry['patch']}, cli_flag={entry['cli_flag']}",
            )
            _write_line(
                stream, json.dumps(entry["schema"], ensure_ascii=True, indent=2)
            )
        _write_line(stream, "Write permission and runtime: unknown (not probed).")
        _write_line(
            stream,
            "JSON objects and arrays replace the whole field; omitted fields are preserved.",
        )
    backends = [
        item
        for item in _as_list(_as_dict(data.get("backends")).get("items"))
        if isinstance(item, dict)
    ]
    if backends:
        _write_heading(stream, "Backends:")
        for item in backends:
            marker = "enabled" if item.get("enabled") else "disabled"
            origin = _table_value(item.get("source"))
            _write_line(
                stream,
                f"- {_stringify_scalar(item.get('name'))} "
                f"{_stringify_scalar(item.get('version'))} "
                f"({origin}, {marker})",
            )
    collections = _as_dict(data.get("collections"))
    if collections:
        _write_heading(stream, "Collections:")
        for name, entry in collections.items():
            entry_dict = _as_dict(entry)
            status = _stringify_scalar(entry_dict.get("status"))
            count = entry_dict.get("count")
            suffix = f" ({count})" if isinstance(count, int) else ""
            _write_line(stream, f"- {name}: {status}{suffix}")
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


_MAX_STATUS_ATTENTION_ITEMS = 8


def _format_gib_pair(used_bytes: Any, total_bytes: Any) -> str | None:
    if not isinstance(total_bytes, int) or total_bytes < 0:
        return None
    total_gib = total_bytes / (1024**3)
    if isinstance(used_bytes, int) and used_bytes >= 0:
        used_gib = used_bytes / (1024**3)
        if total_bytes > 0:
            pct = (used_bytes / total_bytes) * 100.0
            return f"{used_gib:.1f}/{total_gib:.1f} GiB ({pct:.1f}%)"
        return f"{used_gib:.1f}/{total_gib:.1f} GiB"
    return f"{total_gib:.1f} GiB total"


def _print_pretty_status(payload: dict[str, Any], *, stream: TextIO) -> None:
    """Render a compact single-screen overview of fleet status."""
    data = _as_dict(payload.get("data"))
    if not data:
        _write_line(stream, payload.get("summary") or "GPUStack fleet status.")
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return

    identity = _as_dict(data.get("identity"))
    filters = _as_dict(data.get("filters"))
    clusters = _as_dict(data.get("clusters"))
    workers = _as_dict(data.get("workers"))
    gpus = _as_dict(data.get("gpus"))
    models = _as_dict(data.get("models"))
    routes = _as_dict(data.get("routes"))

    healthy = data.get("healthy")
    health_label = (
        "healthy"
        if healthy is True
        else ("unhealthy" if healthy is False else "unknown")
    )
    cluster_filter = filters.get("cluster_id")
    server_url = identity.get("server_url")
    org_id = identity.get("organization_id")
    context_parts = [p for p in (server_url,) if p]
    if org_id is not None:
        context_parts.append(f"org={org_id}")
    if cluster_filter is not None:
        context_parts.append(f"cluster_id={cluster_filter}")

    status_meta = {
        True: ("✓", "Fleet healthy", "healthy"),
        False: ("✗", "Fleet unhealthy", "unhealthy"),
    }
    icon, headline, color_key = status_meta.get(
        healthy if isinstance(healthy, bool) else None,
        ("?", "Fleet status unknown", "unknown"),
    )
    styled_head = _style_status_token(stream, f"{icon} {headline}", key=color_key)
    if context_parts:
        ctx_text = _style_label(stream, f" ({', '.join(context_parts)})")
        stream.write(f"{styled_head}{ctx_text}\n")
    else:
        stream.write(f"{styled_head}\n")

    clusters_text = (
        "unavailable"
        if clusters.get("observed") is False
        else f"{clusters.get('ready', 0)}/{clusters.get('count', 0)} ready"
    )
    if workers.get("observed") is False:
        workers_text = "unavailable"
    else:
        worker_extras: list[str] = []
        if workers.get("maintenance"):
            worker_extras.append(f"{workers['maintenance']} maintenance")
        if workers.get("unhealthy"):
            worker_extras.append(f"{workers['unhealthy']} unhealthy")
        suffix = f" ({', '.join(worker_extras)})" if worker_extras else ""
        workers_text = (
            f"{workers.get('ready', 0)}/{workers.get('count', 0)} ready{suffix}"
        )

    if gpus.get("observed") is False:
        gpus_text = "unavailable"
    else:
        gpu_head = f"{gpus.get('count', 0)} total"
        vendors = _as_dict(gpus.get("vendors"))
        if vendors:
            vendor_str = ", ".join(
                f"{name}={count}" for name, count in sorted(vendors.items())
            )
            gpu_head = f"{gpu_head} ({vendor_str})"
        gpu_parts = [gpu_head]
        vram_text = _format_gib_pair(
            gpus.get("memory_used_bytes"), gpus.get("memory_total_bytes")
        )
        if vram_text:
            alloc = gpus.get("memory_allocated_bytes")
            alloc_text = (
                f", {alloc / (1024**3):.1f} GiB allocated"
                if isinstance(alloc, int) and alloc >= 0
                else ""
            )
            gpu_parts.append(f"VRAM {vram_text}{alloc_text}")
        avg_util = gpus.get("avg_utilization_rate")
        if isinstance(avg_util, (int, float)) and not isinstance(avg_util, bool):
            gpu_parts.append(f"avg util {avg_util:.1f}%")
        gpus_text = " · ".join(gpu_parts)

    if models.get("observed") is False:
        models_text = "unavailable"
    else:
        model_extras: list[str] = []
        if models.get("stopped"):
            model_extras.append(f"{models['stopped']} stopped")
        if models.get("not_ready"):
            model_extras.append(f"{models['not_ready']} not_ready")
        suffix = f" ({', '.join(model_extras)})" if model_extras else ""
        models_text = f"{models.get('ready', 0)}/{models.get('count', 0)} ready{suffix}"

    if routes.get("observed") is False:
        routes_text = "unavailable"
    else:
        route_extras: list[str] = []
        if routes.get("stopped"):
            route_extras.append(f"{routes['stopped']} stopped")
        if routes.get("not_ready"):
            route_extras.append(f"{routes['not_ready']} not_ready")
        if routes.get("scope") == "tenant":
            route_extras.append("tenant scope")
        suffix = f" ({', '.join(route_extras)})" if route_extras else ""
        routes_text = f"{routes.get('ready', 0)}/{routes.get('count', 0)} ready{suffix}"

    _write_line(stream)
    _write_heading(stream, "Overview:")
    for key, val in (
        ("health", health_label),
        ("clusters", clusters_text),
        ("workers", workers_text),
        ("gpus", gpus_text),
        ("models", models_text),
        ("routes", routes_text),
    ):
        if val in (None, ""):
            continue
        label = _style_label(stream, f"{key}:")
        rendered = (
            _style_status_token(stream, val)
            if key == "health" or val == "unavailable"
            else terminal_text(val)
        )
        stream.write(f"  {label} {rendered}\n")

    cluster_items = [
        _as_dict(item)
        for item in _as_list(clusters.get("items"))
        if isinstance(item, dict)
    ]
    if cluster_items:
        table_rows = [
            {
                "id": item.get("id"),
                "name": item.get("name"),
                "state": item.get("state"),
                "provider": item.get("provider"),
                "workers": (
                    f"{item['ready_workers']}/{item['workers']}"
                    if isinstance(item.get("ready_workers"), int)
                    and isinstance(item.get("workers"), int)
                    else item.get("workers")
                ),
                "gpus": item.get("gpus"),
                "models": item.get("models"),
            }
            for item in cluster_items
        ]
        _write_line(stream)
        _write_heading(stream, "Clusters:")
        _write_table(
            stream,
            (
                ("ID", "id"),
                ("NAME", "name"),
                ("STATE", "state"),
                ("PROVIDER", "provider"),
                ("WORKERS", "workers"),
                ("GPUS", "gpus"),
                ("MODELS", "models"),
            ),
            table_rows,
        )

    attention = [
        _as_dict(item)
        for item in _as_list(data.get("attention"))
        if isinstance(item, dict)
    ]
    if attention:
        _write_line(stream)
        _write_heading(stream, "Attention needed:")
        for item in attention[:_MAX_STATUS_ATTENTION_ITEMS]:
            kind = _stringify_scalar(item.get("kind") or "resource")
            name = _stringify_scalar(item.get("name") or item.get("id") or "unknown")
            item_id = item.get("id")
            id_suffix = f" (id={item_id})" if item_id is not None else ""
            state = _stringify_scalar(item.get("state") or "unknown")
            detail_parts = [state]
            if kind == "model" and item.get("replicas") is not None:
                detail_parts.append(
                    f"{item.get('ready_replicas')}/{item.get('replicas')} replicas"
                )
            elif kind == "route" and item.get("targets") is not None:
                detail_parts.append(
                    f"{item.get('ready_targets')}/{item.get('targets')} targets"
                )
            msg = item.get("state_message")
            if isinstance(msg, str) and msg.strip():
                short_msg = " ".join(msg.split())
                if len(short_msg) > 120:
                    short_msg = short_msg[:117] + "..."
                detail_parts.append(short_msg)
            _write_line(
                stream, f"- [{kind}] {name}{id_suffix}: {'; '.join(detail_parts)}"
            )
        remaining = len(attention) - _MAX_STATUS_ATTENTION_ITEMS
        if remaining > 0:
            _write_line(
                stream,
                f"... and {remaining} more; run 'gpustackctl status --output json' for full details.",
            )

    if any(_as_dict(w) for w in _as_list(payload.get("warnings"))):
        _write_line(stream)
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


PRETTY_RENDERERS: dict[str, Callable[..., None]] = {
    "configure": _print_pretty_configuration,
    "config get": _print_pretty_configuration,
    "config list": _print_pretty_configuration,
    "config use": _print_pretty_configuration,
    "config check": _print_pretty_config_check,
    "config whoami": _print_pretty_config_whoami,
    "config clear-key": _print_pretty_config_clear_key,
    "config delete": _print_pretty_config_delete,
    "capabilities": _print_pretty_capabilities,
    "status": _print_pretty_status,
}
