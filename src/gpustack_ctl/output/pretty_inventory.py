"""Pretty renderers for inventory, routes, backends, API keys, and access."""

from __future__ import annotations

import json
import shlex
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
    first_non_none,
)
from .rendering import (
    print_issue_section as _print_issue_section,
)
from .rendering import (
    stringify_scalar as _stringify_scalar,
)
from .rendering import (
    table_has as _table_has,
)
from .rendering import (
    table_label as _table_label,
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


def _print_pretty_route_policy(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    if data.get("dry_run"):
        planned = _as_dict(data.get("planned_request"))
        planned_payload = _as_dict(planned.get("payload"))
        details = _as_dict(data.get("details"))
        _write_line(stream, payload.get("summary") or "Route policy dry-run preview.")
        _write_line(stream, "[DRY RUN] No changes written to Server.")
        rows: list[tuple[str, Any]] = [
            ("operation", data.get("operation")),
            ("route_id", first_non_none(data.get("id"), details.get("id"))),
            ("method", planned.get("method") or data.get("method")),
            ("path", planned.get("path") or data.get("path")),
            ("access_policy", planned_payload.get("access_policy")),
        ]
        if "principals" in planned_payload:
            rows.append(("principals", planned_payload.get("principals")))
        rows.append(("request_outcome", data.get("request_outcome")))
        _write_key_values(stream, "Preview", rows)
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return
    resource = _as_dict(data.get("resource"))
    _write_line(stream, payload.get("summary") or "Route policy")
    _write_line(stream, f"route_id: {resource.get('id', 'unknown')}")
    _write_line(stream, f"access_policy: {resource.get('access_policy', 'unknown')}")
    _write_line(
        stream,
        f"principals: {_stringify_scalar(resource.get('principals', 'unknown'))}",
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_resource(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    resource = _as_dict(data.get("resource"))
    _write_line(stream, payload.get("summary") or "Resource retrieved.")
    _write_key_values(stream, "Resource", list(resource.items()))


def _print_pretty_route(payload: dict[str, Any], *, stream: TextIO) -> None:
    resource = _as_dict(_as_dict(payload.get("data")).get("resource"))
    _write_line(stream, payload.get("summary") or "Route retrieved.")
    # This is a view of known route fields, not a dump of arbitrary metadata.
    _write_key_values(
        stream,
        "Route",
        [
            (key, resource.get(key))
            for key in (
                "id",
                "name",
                "effective_name",
                "description",
                "categories",
                "models",
                "targets",
                "ready_targets",
                "lb_mode",
                "plugins",
                "access_policy",
                "generic_proxy",
                "owner_principal_id",
                "created_at",
                "updated_at",
            )
        ],
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_created_key(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    if data.get("dry_run"):
        planned = _as_dict(data.get("planned_request"))
        planned_payload = _as_dict(planned.get("payload"))
        _write_line(stream, payload.get("summary") or "API key create dry-run preview.")
        _write_line(stream, "[DRY RUN] No changes written to Server.")
        _write_key_values(
            stream,
            "Preview",
            [
                ("operation", data.get("operation")),
                ("method", planned.get("method") or data.get("method")),
                ("path", planned.get("path") or data.get("path")),
                ("name", planned_payload.get("name")),
                ("scope", planned_payload.get("scope")),
                ("allowed_model_names", planned_payload.get("allowed_model_names")),
                ("expires_in", planned_payload.get("expires_in")),
                ("request_outcome", data.get("request_outcome")),
            ],
        )
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return
    resource = _as_dict(data.get("resource"))
    _write_line(stream, payload.get("summary") or "API key created.")
    _write_key_values(
        stream,
        "API key",
        [
            (key, resource.get(key))
            for key in ("id", "name", "scope", "allowed_model_names", "expires_at")
        ],
    )
    # Creation is the only opportunity to deliver this secret. Other key views
    # deliberately omit it; never substitute a dump of arbitrary server fields.
    _write_line(stream, "Store this secret securely; it cannot be retrieved later.")
    _write_key_values(stream, "One-time secret", [("value", resource.get("value"))])
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _format_bound_models(items: Any) -> str | None:
    if not isinstance(items, (list, tuple)) or not items:
        return None
    parts: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        name = item.get("name")
        if name and model_id is not None:
            parts.append(f"{name} (id={model_id})")
        elif name:
            parts.append(str(name))
        elif model_id is not None:
            parts.append(f"id={model_id}")
    return ", ".join(parts) or None


def _format_bound_providers(items: Any) -> str | None:
    if not isinstance(items, (list, tuple)) or not items:
        return None
    parts: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        provider_id = item.get("provider_id")
        provider_name = item.get("provider_name")
        if provider_name and provider_id is not None:
            label = f"{provider_name} (id={provider_id})"
        elif provider_name:
            label = str(provider_name)
        elif provider_id is not None:
            label = f"id={provider_id}"
        else:
            continue
        overridden = item.get("overridden_model_name")
        if overridden:
            label = f"{label}->{overridden}"
        parts.append(label)
    return ", ".join(parts) or None


def _render_access_curl_command(
    *,
    endpoint_example: dict[str, Any],
    example_base: str,
    example_model: str | None,
) -> str:
    example_url = endpoint_example.get("url")
    if isinstance(example_url, str) and example_url:
        target_url = example_url
        form_fields = endpoint_example.get("form_fields")
        if isinstance(form_fields, dict):
            form_flags = " ".join(
                f"-F {shlex.quote(f'{field}={value}')}"
                for field, value in form_fields.items()
            )
            base_cmd = (
                f"  curl -sS {shlex.quote(target_url)} "
                '-H "Authorization: Bearer $OPENAI_API_KEY"'
            )
            return f"{base_cmd} {form_flags}" if form_flags else base_cmd
        body = endpoint_example.get("body")
        if isinstance(body, dict):
            request_body = json.dumps(body, ensure_ascii=True)
            return (
                f"  curl -sS {shlex.quote(target_url)} "
                '-H "Authorization: Bearer $OPENAI_API_KEY" '
                '-H "Content-Type: application/json" '
                f"-d {shlex.quote(request_body)}"
            )
        return (
            f"  curl -sS {shlex.quote(target_url)} "
            '-H "Authorization: Bearer $OPENAI_API_KEY"'
        )

    chat_url = f"{example_base.rstrip('/')}/chat/completions"
    request_body = json.dumps(
        {
            "model": example_model,
            "messages": [{"role": "user", "content": "Hello"}],
        },
        ensure_ascii=True,
    )
    return (
        f"  curl -sS {shlex.quote(chat_url)} "
        '-H "Authorization: Bearer $OPENAI_API_KEY" '
        '-H "Content-Type: application/json" '
        f"-d {shlex.quote(request_body)}"
    )


def _print_pretty_access(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    route = _as_dict(data.get("route"))
    access = _as_dict(data.get("access"))
    created_key = _as_dict(data.get("api_key"))
    snippets = _as_dict(data.get("snippets"))
    openai = _as_dict(snippets.get("openai"))
    openclaw = _as_dict(snippets.get("openclaw"))
    endpoint_example = _as_dict(snippets.get("endpoint_example"))

    _write_line(stream, payload.get("summary") or "Access info generated.")
    _write_line(stream)
    _write_key_values(
        stream,
        "Route",
        [
            ("name", route.get("name")),
            ("id", route.get("id")),
            ("effective_name", route.get("effective_name")),
            ("categories", route.get("categories")),
            ("access_policy", route.get("access_policy")),
            ("ready_targets", route.get("ready_targets")),
            ("bound_models", _format_bound_models(route.get("bound_models"))),
            ("bound_providers", _format_bound_providers(route.get("bound_providers"))),
        ],
    )
    api_key_value = access.get("api_key") or created_key.get("value")
    api_key_text = _stringify_scalar(api_key_value) if api_key_value else "not included"
    _write_key_values(
        stream,
        "Access",
        [
            ("url", access.get("access_url")),
            ("model", access.get("model")),
            (
                "scope",
                ", ".join(
                    _stringify_scalar(item) for item in _as_list(access.get("scope"))
                ),
            ),
            ("api_key", api_key_text),
        ],
    )
    if created_key:
        raw_scope = created_key.get("scope")
        scope_text = (
            ", ".join(_stringify_scalar(item) for item in raw_scope)
            if isinstance(raw_scope, list)
            else raw_scope
        )
        raw_allowed = created_key.get("allowed_model_names")
        allowed_text = (
            ", ".join(_stringify_scalar(item) for item in raw_allowed)
            if isinstance(raw_allowed, list)
            else raw_allowed
        )
        expires_at = (
            created_key.get("expires_at")
            if created_key.get("expires_at") is not None
            else ("never" if "expires_at" in created_key else None)
        )
        _write_key_values(
            stream,
            "API key",
            [
                ("id", created_key.get("id")),
                ("name", created_key.get("name")),
                ("scope", scope_text),
                ("allowed_model_names", allowed_text),
                ("expires_at", expires_at),
                ("value", created_key.get("value")),
            ],
        )
        _write_line(stream, "Store this secret securely; it cannot be retrieved later.")
    _write_key_values(
        stream,
        "Snippets",
        [
            ("openai.base_url", openai.get("base_url")),
            ("openai.model", openai.get("model")),
            ("openclaw.api_base_url", openclaw.get("api_base_url")),
            ("openclaw.model_id", openclaw.get("model_id")),
            ("endpoint_example.url", endpoint_example.get("url")),
        ],
    )
    example_base = openai.get("base_url") or access.get("access_url")
    example_model = openai.get("model") or access.get("model")
    has_example_url = isinstance(endpoint_example.get("url"), str) and bool(
        endpoint_example.get("url")
    )
    if (
        isinstance(example_base, str)
        and example_base
        and (
            has_example_url or (isinstance(example_model, str) and bool(example_model))
        )
    ):
        key_expr = (
            shlex.quote(str(api_key_value))
            if isinstance(api_key_value, str) and api_key_value
            else "'<YOUR_API_KEY>'"
        )
        _write_heading(stream, "Client examples:")
        _write_line(stream, f"  export OPENAI_BASE_URL={shlex.quote(example_base)}")
        _write_line(stream, f"  export OPENAI_API_KEY={key_expr}")
        _write_line(
            stream,
            _render_access_curl_command(
                endpoint_example=endpoint_example,
                example_base=example_base,
                example_model=example_model,
            ),
        )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_generic_list(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    rows = [r for r in _as_list(data.get("items")) if isinstance(r, dict)]
    _write_line(stream, payload.get("summary") or "Items listed.")
    if not rows:
        _write_line(stream, "No items matched the requested filters.")
        return
    command = _command_tail(str(payload.get("meta", {}).get("command") or ""))
    preferred_keys = {
        "workers list": ["id", "name", "state", "ip", "cluster_id"],
        "clusters list": [
            "id",
            "name",
            "provider",
            "state",
            "gpus",
            "models",
            "workers",
        ],
        "gpu-devices list": [
            "id",
            "name",
            "worker_name",
            "vendor",
            "temperature",
            "core.utilization_rate",
            "memory.utilization_rate",
        ],
        "api-keys list": ["id", "name", "scope", "owner_principal_id", "user_name"],
        "backends list": [
            "id",
            "backend_name",
            "backend_source",
            "default_version",
            "enabled",
        ],
        "route-targets list": [
            "id",
            "name",
            "state",
            "route_id",
            "weight",
            "max_running_requests",
        ],
    }
    keys = preferred_keys.get(command, ["id", "name", "status", "state"])
    keys = [k for k in keys if any(_table_has(r, k) for r in rows)] or list(rows[0])[:4]
    _write_table(stream, tuple((_table_label(key), key) for key in keys), rows)


def _print_pretty_route_list(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    rows = [item for item in _as_list(data.get("items")) if isinstance(item, dict)]
    columns: list[tuple[str, str]] = [
        ("ID", "id"),
        ("NAME", "name"),
        ("EFFECTIVE_NAME", "effective_name"),
        ("TARGETS", "targets"),
        ("READY", "ready_targets"),
    ]
    if any(row.get("lb_mode") not in (None, "") for row in rows):
        columns.append(("LB_MODE", "lb_mode"))
    if any(
        isinstance(row.get("categories"), (list, tuple)) and row["categories"]
        for row in rows
    ):
        columns.append(("CATEGORIES", "categories"))
    _write_table(
        stream,
        tuple(columns),
        rows,
    )
    if not rows:
        _write_line(stream, "No routes matched the requested filters.")
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_route_create(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    if data.get("dry_run"):
        planned = _as_dict(data.get("planned_request"))
        planned_payload = _as_dict(planned.get("payload"))
        _write_line(stream, payload.get("summary") or "Route create dry-run preview.")
        _write_line(stream, "[DRY RUN] No changes written to Server.")
        _write_key_values(
            stream,
            "Preview",
            [
                ("operation", data.get("operation")),
                ("method", planned.get("method") or data.get("method")),
                ("path", planned.get("path") or data.get("path")),
                ("name", planned_payload.get("name")),
                ("request_outcome", data.get("request_outcome")),
            ],
        )
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return
    resource = _as_dict(data.get("resource"))
    observation = _as_dict(data.get("observation"))
    _write_line(stream, payload.get("summary") or "Route created.")
    _write_key_values(
        stream,
        "Operation",
        [
            ("phase", data.get("phase")),
            ("request_outcome", data.get("request_outcome")),
            ("observation", observation.get("status")),
            ("result_file", _as_dict(payload.get("meta")).get("result_file")),
        ],
    )
    _write_key_values(
        stream,
        "Route",
        [
            (key, resource.get(key))
            for key in (
                "id",
                "name",
                "effective_name",
                "description",
                "categories",
                "lb_mode",
                "plugins",
                "access_policy",
                "generic_proxy",
                "owner_principal_id",
                "created_at",
            )
        ],
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_resource_update(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    _write_line(stream, payload.get("summary") or "Resource updated.")
    if data.get("dry_run"):
        _write_line(stream, "[DRY RUN] No changes written to Server.")
        _write_key_values(
            stream,
            "Preview",
            [
                ("operation", data.get("operation")),
                ("id", data.get("id")),
                ("phase", data.get("phase")),
                ("request_outcome", data.get("request_outcome")),
                ("has_changes", data.get("has_changes")),
            ],
        )
        diff_entries = [
            item for item in _as_list(data.get("diff")) if isinstance(item, dict)
        ]
        if diff_entries:
            _write_heading(stream, "Changes:")
            for entry in diff_entries:
                field = _stringify_scalar(entry.get("field"))
                before_text = _stringify_scalar(entry.get("before"))
                after_text = _stringify_scalar(entry.get("after"))
                _write_line(stream, f"- {field}: {before_text} -> {after_text}")
        else:
            _write_line(stream, "No field values would change.")
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return

    observation = _as_dict(data.get("observation"))
    resource = _as_dict(data.get("resource"))
    if observation:
        _write_key_values(
            stream,
            "Operation",
            [
                ("operation", data.get("operation")),
                ("phase", data.get("phase")),
                ("request_outcome", data.get("request_outcome")),
                ("observation", observation.get("status")),
            ],
        )
    if resource:
        # Rows with missing values are dropped, so commands without
        # state or maintenance fields keep the id/name-only block.
        maintenance = _as_dict(resource.get("maintenance"))
        _write_key_values(
            stream,
            "Resource",
            [
                ("id", resource.get("id")),
                ("name", resource.get("name")),
                ("state", resource.get("state")),
                ("maintenance.enabled", maintenance.get("enabled")),
                ("maintenance.message", maintenance.get("message")),
            ],
        )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _format_label_map(value: Any) -> str:
    labels = _as_dict(value)
    if not labels:
        return "-"
    return ", ".join(f"{key}={labels[key]}" for key in sorted(labels))


def _write_topology_tree(
    stream: TextIO, node: dict[str, Any], *, depth: int = 0
) -> None:
    if depth > 16:
        return
    indent = "  " * depth
    layer = _stringify_scalar(node.get("layer"))
    name = _stringify_scalar(node.get("name"))
    workers = _stringify_scalar(node.get("workers"))
    gpus = _stringify_scalar(node.get("gpus"))
    free_gpus = _stringify_scalar(node.get("free_gpus"))
    _write_line(
        stream,
        f"{indent}- {layer}: {name} (workers={workers}, gpus={gpus}, free_gpus={free_gpus})",
    )
    for child in _as_list(node.get("children")):
        if isinstance(child, dict):
            _write_topology_tree(stream, child, depth=depth + 1)


def _print_pretty_cluster_topology(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    _write_line(stream, payload.get("summary") or "Retrieved cluster topology.")
    _write_key_values(
        stream,
        "Overview",
        [
            ("total_workers", data.get("total_workers")),
            ("unclassified_workers", data.get("unclassified_workers")),
        ],
    )
    layers = [item for item in _as_list(data.get("layers")) if isinstance(item, dict)]
    if layers:
        _write_heading(stream, "Layers:")
        layer_rows = [
            {
                "id": layer.get("id"),
                "name": layer.get("name"),
                "display_name": layer.get("display_name"),
                "builtin": layer.get("builtin"),
                "active": layer.get("active"),
                "disabled": layer.get("disabled"),
                "label_keys": ", ".join(
                    str(k) for k in _as_list(layer.get("label_keys"))
                )
                or "-",
            }
            for layer in layers
        ]
        _write_table(
            stream,
            (
                ("id", "id"),
                ("name", "name"),
                ("display_name", "display_name"),
                ("builtin", "builtin"),
                ("active", "active"),
                ("disabled", "disabled"),
                ("label_keys", "label_keys"),
            ),
            layer_rows,
        )
    workers = [item for item in _as_list(data.get("workers")) if isinstance(item, dict)]
    if workers:
        _write_heading(stream, "Workers:")
        worker_rows = [
            {
                "id": worker.get("id"),
                "name": worker.get("name"),
                "state": worker.get("state"),
                "gpus": worker.get("gpus"),
                "free_gpus": worker.get("free_gpus"),
                "labels": _format_label_map(worker.get("labels")),
            }
            for worker in workers
        ]
        _write_table(
            stream,
            (
                ("id", "id"),
                ("name", "name"),
                ("state", "state"),
                ("gpus", "gpus"),
                ("free_gpus", "free_gpus"),
                ("labels", "labels"),
            ),
            worker_rows,
        )
    tree = _as_dict(data.get("tree"))
    if tree:
        _write_heading(stream, "Tree:")
        _write_topology_tree(stream, tree)
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_resource_delete(
    payload: dict[str, Any],
    *,
    stream: TextIO,
    default_summary: str,
    section_title: str = "Deletion",
    include_route_id: bool = False,
) -> None:
    data = _as_dict(payload.get("data"))
    resource = _as_dict(data.get("resource"))
    source = resource or data
    verification = _as_dict(source.get("verification") or data.get("verification"))
    _write_line(stream, payload.get("summary") or default_summary)
    if data.get("dry_run"):
        planned = _as_dict(data.get("planned_request"))
        details = _as_dict(data.get("details"))
        _write_line(stream, "[DRY RUN] No changes written to Server.")
        preview_rows: list[tuple[str, Any]] = [
            ("operation", data.get("operation")),
            (
                "id",
                first_non_none(source.get("id"), data.get("id"), details.get("id")),
            ),
            ("name", source.get("name") or data.get("name") or details.get("name")),
            ("method", planned.get("method") or data.get("method")),
            ("path", planned.get("path") or data.get("path")),
            ("request_outcome", data.get("request_outcome")),
        ]
        _write_key_values(stream, "Preview", preview_rows)
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return

    item_id = first_non_none(source.get("id"), data.get("id"))
    name_val = source.get("name") or data.get("name")
    deleted_val = source["deleted"] if "deleted" in source else data.get("deleted")
    rows: list[tuple[str, Any]] = [
        ("id", item_id),
        ("name", name_val),
    ]
    if include_route_id:
        rows.append(
            ("route_id", first_non_none(source.get("route_id"), data.get("route_id")))
        )
    rows.extend(
        [
            ("deleted", deleted_val),
            ("phase", source.get("phase") or data.get("phase")),
            (
                "request_outcome",
                source.get("request_outcome") or data.get("request_outcome"),
            ),
        ]
    )
    _write_key_values(stream, section_title, rows)
    if verification:
        _write_key_values(
            stream,
            "Verification",
            [
                ("resource", verification.get("resource")),
                ("scope", verification.get("scope")),
                ("runtime", verification.get("runtime")),
                ("capacity_released", verification.get("capacity_released")),
            ],
        )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_route_delete(payload: dict[str, Any], *, stream: TextIO) -> None:
    _print_pretty_resource_delete(
        payload,
        stream=stream,
        default_summary="Route deleted.",
        section_title="Route deletion",
    )


def _print_pretty_route_target_delete(
    payload: dict[str, Any], *, stream: TextIO
) -> None:
    _print_pretty_resource_delete(
        payload,
        stream=stream,
        default_summary="Route target deleted.",
        section_title="Route target deletion",
        include_route_id=True,
    )


def _print_pretty_api_key_delete(payload: dict[str, Any], *, stream: TextIO) -> None:
    _print_pretty_resource_delete(
        payload,
        stream=stream,
        default_summary="API key deleted.",
        section_title="API key deletion",
    )


def _format_cleared_siblings(data: dict[str, Any], target_id: Any) -> str | None:
    explicit = _as_list(
        data.get("cleared_sibling_targets") or data.get("sibling_targets_cleared")
    )
    if explicit:
        parts = [
            _stringify_scalar(item.get("id") if isinstance(item, dict) else item)
            for item in explicit
        ]
        return ", ".join(parts) or None

    observed_before = [
        item for item in _as_list(data.get("observed_before")) if isinstance(item, dict)
    ]
    observed_after = [
        item
        for item in _as_list(
            data.get("observed_targets") or data.get("expected_targets")
        )
        if isinstance(item, dict)
    ]
    if observed_before and observed_after:
        after_by_id = {
            item.get("id"): item
            for item in observed_after
            if item.get("id") is not None
        }
        cleared_parts: list[str] = []
        for before_item in observed_before:
            sib_id = before_item.get("id")
            if sib_id is None or sib_id == target_id:
                continue
            old_codes = before_item.get("fallback_status_codes")
            if not old_codes:
                continue
            after_item = after_by_id.get(sib_id)
            if after_item is not None and not after_item.get("fallback_status_codes"):
                old_text = (
                    ",".join(str(c) for c in old_codes)
                    if isinstance(old_codes, list)
                    else _stringify_scalar(old_codes)
                )
                cleared_parts.append(f"{sib_id} (was {old_text})")
        if cleared_parts:
            return ", ".join(cleared_parts)

    affected = [
        tid for tid in _as_list(data.get("affected_target_ids")) if tid != target_id
    ]
    if affected:
        return ", ".join(_stringify_scalar(tid) for tid in affected)
    return None


def _print_pretty_route_target_set_fallback(
    payload: dict[str, Any], *, stream: TextIO
) -> None:
    data = _as_dict(payload.get("data"))
    resource = _as_dict(data.get("resource"))
    observation = _as_dict(data.get("observation"))
    _write_line(stream, payload.get("summary") or "Updated route target fallback.")

    planned = _as_dict(data.get("planned_request"))
    planned_payload = _as_dict(planned.get("payload"))
    target_id = first_non_none(
        data.get("id"), data.get("target_id"), resource.get("id")
    )
    route_id = first_non_none(data.get("route_id"), resource.get("route_id"))
    has_codes = (
        "fallback_status_codes" in resource
        or "fallback_status_codes" in data
        or "fallback_status_codes" in planned_payload
    )
    raw_codes = (
        resource["fallback_status_codes"]
        if "fallback_status_codes" in resource
        else data["fallback_status_codes"]
        if "fallback_status_codes" in data
        else planned_payload.get("fallback_status_codes")
    )
    if isinstance(raw_codes, list):
        codes_text: Any = ", ".join(str(code) for code in raw_codes) or "none (cleared)"
    elif has_codes and raw_codes is None:
        codes_text = "none (cleared)"
    else:
        codes_text = raw_codes

    if data.get("dry_run"):
        _write_line(stream, "[DRY RUN] No changes written to Server.")
        _write_key_values(
            stream,
            "Preview",
            [
                ("operation", data.get("operation")),
                ("target_id", target_id),
                ("method", planned.get("method") or data.get("method")),
                ("path", planned.get("path") or data.get("path")),
                ("fallback_status_codes", codes_text),
                ("request_outcome", data.get("request_outcome")),
            ],
        )
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return

    _write_key_values(
        stream,
        "Route target fallback",
        [
            ("target_id", target_id),
            ("route_id", route_id),
            ("fallback_status_codes", codes_text),
            ("sibling_targets_cleared", _format_cleared_siblings(data, target_id)),
            ("phase", data.get("phase")),
            ("request_outcome", data.get("request_outcome")),
            ("observation", observation.get("status")),
        ],
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_cluster_access(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    items = [item for item in _as_list(data.get("items")) if isinstance(item, dict)]
    _write_line(stream, payload.get("summary") or "Cluster access grants listed.")
    _write_key_values(
        stream,
        "Cluster",
        [
            ("cluster_id", data.get("cluster_id")),
            (
                "count",
                data.get("count", len(items)) if items or "count" in data else None,
            ),
        ],
    )
    if not items:
        _write_line(stream, "No access grants found for this cluster.")
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return

    _write_table(
        stream,
        (
            ("PRINCIPAL_ID", "principal_id"),
            ("TYPE", "principal_type"),
            ("NAME", "principal_name"),
            ("DISPLAY_NAME", "principal_display_name"),
            ("GRANTED_BY", "granted_by"),
            ("CREATED_AT", "created_at"),
        ),
        items,
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


PRETTY_RENDERERS: dict[str, Callable[..., None]] = {
    "api-keys create": _print_pretty_created_key,
    "api-keys delete": _print_pretty_api_key_delete,
    "access show": _print_pretty_access,
    "access create": _print_pretty_access,
    "routes policy get": _print_pretty_route_policy,
    "routes policy set": _print_pretty_route_policy,
    "routes get": _print_pretty_route,
    "routes create": _print_pretty_route_create,
    "routes update": _print_pretty_resource_update,
    "routes delete": _print_pretty_route_delete,
    "routes list": _print_pretty_route_list,
    "workers list": _print_pretty_generic_list,
    "clusters list": _print_pretty_generic_list,
    "clusters access": _print_pretty_cluster_access,
    "clusters topology": _print_pretty_cluster_topology,
    "gpu-devices list": _print_pretty_generic_list,
    "api-keys list": _print_pretty_generic_list,
    "backends list": _print_pretty_generic_list,
    "backends catalog": _print_pretty_generic_list,
    "route-targets list": _print_pretty_generic_list,
    "route-targets update": _print_pretty_resource_update,
    "route-targets delete": _print_pretty_route_target_delete,
    "route-targets set-fallback": _print_pretty_route_target_set_fallback,
    "workers get": _print_pretty_resource,
    "workers update": _print_pretty_resource_update,
    "clusters get": _print_pretty_resource,
    "gpu-devices get": _print_pretty_resource,
    "route-targets get": _print_pretty_resource,
    "api-keys get": _print_pretty_resource,
    "api-keys update": _print_pretty_resource_update,
    "backends get": _print_pretty_resource,
}
