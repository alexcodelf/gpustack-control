"""Pretty renderers for models, logs, snapshots, rollouts, and runtime verification."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TextIO

from ..core.redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)
from .pretty_deploy import print_change_summary_fields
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
    format_seconds as _format_seconds,
)
from .rendering import (
    print_issue_section as _print_issue_section,
)
from .rendering import (
    stringify_scalar as _stringify_scalar,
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
    write_table as _write_rendering_table,
)
from .terminal import terminal_text


def _print_pretty_rollout(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    if data.get("dry_run") is True:
        planned = _as_dict(data.get("planned_request"))
        raw_body = (
            planned.get("payload") if "payload" in planned else planned.get("body")
        )
        redacted_body = (
            scrub_inline_secrets(
                redact_url_credentials(
                    redact_sensitive_fields(raw_body), preserve_locations=True
                ),
                preserve_url_locations=True,
            )
            if raw_body is not None
            else None
        )
        _write_line(
            stream,
            payload.get("summary")
            or "Dry-run preview for models rollout apply; no instances were deleted.",
        )
        _write_line(stream, "[DRY RUN] No changes written to Server.")
        preview_rows: list[tuple[str, Any]] = [
            ("operation", data.get("operation") or "models rollout apply"),
            ("phase", "dry_run"),
            ("request_outcome", data.get("request_outcome") or "not_sent"),
            ("rollout_file", data.get("rollout_file")),
        ]
        if data.get("phase") not in (None, "dry_run"):
            preview_rows.append(("rollout_phase", data.get("phase")))
        if "planned_deletions" in data:
            raw_deletions = data.get("planned_deletions")
            preview_rows.append(
                (
                    "planned_deletions",
                    raw_deletions if raw_deletions not in (None, []) else "[]",
                )
            )
        _write_key_values(stream, "Preview", preview_rows)
        if planned:
            req_rows: list[tuple[str, Any]] = [
                ("method", planned.get("method")),
                ("path", planned.get("path")),
            ]
            if redacted_body not in (None, "", [], {}):
                req_rows.append(("body", redacted_body))
            _write_key_values(stream, "Planned request", req_rows, multiline=True)
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return

    record = _as_dict(data.get("rollout"))
    spec = _as_dict(record.get("spec"))
    _write_line(stream, payload.get("summary") or "Instance rollout")
    _write_key_values(
        stream,
        "Reviewed replacement",
        [
            ("model_id", _as_dict(spec.get("identity")).get("model_id")),
            ("phase", record.get("phase")),
            ("strategy", spec.get("strategy")),
            ("purpose", spec.get("purpose", "update")),
            ("replicas", spec.get("replicas")),
            ("maximum_unavailable", spec.get("max_unavailable")),
            (
                "old_instance_ids",
                [i.get("id") for i in _as_list(spec.get("old_instances"))],
            ),
            (
                "affected_route_ids",
                sorted(
                    {t.get("route_id") for t in _as_list(spec.get("affected_targets"))}
                ),
            ),
            ("deletion_states", record.get("deletions")),
            (
                "replacement_ids",
                [i.get("id") for i in _as_list(record.get("replacements"))],
            ),
            ("rollout_file", data.get("rollout_file")),
        ],
    )
    _write_line(
        stream,
        "Service interruption is possible; single replicas and all recovery rollouts require --allow-downtime.",
    )
    _write_line(
        stream,
        "On uncertainty, inspect or resume the SAME rollout file. New instances are never deletion targets.",
    )
    _write_line(
        stream,
        "A completed replacement still requires models runtime verify or models restore-verify.",
    )


def _print_pretty_snapshot(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    assessment = _as_dict(data.get("restoration"))
    _write_line(stream, payload.get("summary") or "Snapshot")
    _write_key_values(
        stream,
        "Restoration evidence",
        [
            ("snapshot_file", data.get("snapshot_file")),
            ("snapshot_id", _as_dict(data.get("snapshot")).get("snapshot_id")),
            ("status", assessment.get("status")),
            ("not_applicable_fields", assessment.get("not_applicable_fields")),
            ("preserved_fields", assessment.get("preserved_fields")),
        ],
    )
    for blocker in _as_list(assessment.get("blockers")):
        item = _as_dict(blocker)
        _write_line(
            stream,
            f"  {item.get('field')}: {item.get('reason')} — {item.get('action')}",
        )


def _print_pretty_model_list(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    models = [item for item in _as_list(data.get("models")) if isinstance(item, dict)]
    _write_line(stream, payload.get("summary") or "Deployed models listed.")
    if not models:
        _write_line(stream, "No deployed models matched the requested filters.")
    show_categories = any(
        isinstance(row.get("categories"), (list, tuple)) and row["categories"]
        for row in models
    )
    headers: tuple[str, ...] = (
        ("ID", "NAME", "CLUSTER_ID", "STATE", "READY", "BACKEND", "CATEGORIES")
        if show_categories
        else ("ID", "NAME", "CLUSTER_ID", "STATE", "READY", "BACKEND")
    )
    table_rows = []
    for row in models:
        cells = [
            _table_value(row.get("id")),
            _table_value(row.get("name")),
            _table_value(row.get("cluster_id")),
            _table_value(row.get("state")),
            _table_value(f"{row.get('ready_replicas')}/{row.get('replicas')}"),
            _table_value(row.get("backend")),
        ]
        if show_categories:
            raw_categories = row.get("categories")
            categories = (
                raw_categories if isinstance(raw_categories, (list, tuple)) else ()
            )
            cells.append(_table_value(", ".join(str(c) for c in categories) or "-"))
        table_rows.append(cells)
    _write_rendering_table(stream, headers, table_rows)
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_model_wait(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    model = _as_dict(data.get("model"))
    route = _as_dict(data.get("route"))
    wait = _as_dict(data.get("wait"))
    _write_line(stream, payload.get("summary") or "Model readiness observed.")
    _write_key_values(
        stream,
        "Model",
        [
            ("id", model.get("id")),
            ("name", model.get("name")),
            (
                "ready_replicas",
                f"{model.get('ready_replicas')}/{model.get('replicas')}",
            ),
        ],
    )
    _write_key_values(
        stream,
        "Route",
        [
            ("name", route.get("name")),
            ("ready_targets", route.get("ready_target_count")),
        ],
    )
    _write_key_values(
        stream,
        "Wait",
        [
            ("completed", wait.get("completed")),
            ("attempts", wait.get("attempts")),
            ("timeout_seconds", wait.get("timeout_seconds")),
        ],
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_model_status(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    model = _as_dict(data.get("model"))
    instance_summary = _as_dict(data.get("instance_summary"))
    routes = _as_list(data.get("routes"))
    recent_issues = _as_list(data.get("recent_issues"))

    _write_line(stream, payload.get("summary") or "Model status fetched.")
    _write_line(stream)
    _write_key_values(
        stream,
        "Model",
        [
            ("name", model.get("name")),
            ("id", model.get("id")),
            ("lifecycle_state", data.get("lifecycle_state")),
            (
                "replicas",
                f"{model.get('ready_replicas')}/{model.get('replicas')} ready",
            ),
            ("instance_count", instance_summary.get("count")),
            ("created_at", model.get("created_at")),
            ("updated_at", model.get("updated_at")),
        ],
    )
    state_counts = _as_dict(instance_summary.get("state_counts"))
    if state_counts:
        _write_heading(stream, "Instance states:")
        for key, value in state_counts.items():
            _write_line(stream, f"- {key}: {_stringify_scalar(value)}")
    if routes:
        _write_heading(stream, "Routes:")
        for route in routes:
            route_dict = _as_dict(route)
            ready_target_count = route_dict.get("ready_target_count")
            if ready_target_count is None:
                ready_target_count = route_dict.get("active_target_count")
            _write_line(
                stream,
                f"- {route_dict.get('route_name')} (targets={_stringify_scalar(route_dict.get('target_count'))}, ready={_stringify_scalar(ready_target_count)})",
            )
    if recent_issues:
        _write_heading(stream, "Recent issues:")
        for issue in recent_issues:
            issue_dict = _as_dict(issue)
            message = (
                issue_dict.get("state_message")
                or issue_dict.get("message")
                or issue_dict.get("state")
            )
            _write_line(
                stream,
                f"- instance {issue_dict.get('instance_id')} ({issue_dict.get('instance_name')}): {_stringify_scalar(message)}",
            )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_model_inspect(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    _write_line(stream, payload.get("summary") or "Model reference inspected.")
    _write_line(stream)
    _write_key_values(
        stream,
        "Model profile",
        [
            ("reference_kind", data.get("reference_kind")),
            ("candidate_id", data.get("candidate_id")),
            ("source", data.get("source")),
            ("model", data.get("canonical_model_id")),
            ("source_url", data.get("source_url")),
            ("revision", data.get("revision")),
            ("license", data.get("license")),
            ("private", data.get("private")),
            ("gated", data.get("gated")),
            ("parameter_count", data.get("parameter_count")),
            ("weight_bytes", data.get("weight_bytes")),
            ("dtypes", ", ".join(_as_list(data.get("dtypes")))),
            ("context_window", data.get("context_window")),
        ],
    )
    inspection = _as_dict(data.get("inspection"))
    if inspection:
        _write_key_values(
            stream,
            "Source inspection",
            [
                (key, inspection.get(key))
                for key in (
                    "basis",
                    "observed_at",
                    "deployment_evaluated",
                    "runtime_verified",
                )
            ],
        )
        _write_line(
            stream,
            "Optional information, not a deployment requirement or Server compatibility proof.",
        )
        _write_line(
            stream,
            "Declared context is not runtime capacity; listed weight bytes are not GPU memory requirements.",
        )
    model_set = _as_dict(data.get("catalog_model_set"))
    specs = _as_list(data.get("available_specs"))
    if model_set:
        _write_key_values(
            stream,
            "Catalog model set",
            [
                ("id", model_set.get("id")),
                ("name", model_set.get("name")),
                ("available_specs", len(specs)),
            ],
        )
    missing = _as_list(data.get("missing_evidence"))
    if missing:
        _write_heading(stream, "Missing evidence:")
        for field in missing:
            _write_line(stream, f"- {_stringify_scalar(field)}")
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_model_files(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    rows = [item for item in _as_list(data.get("items")) if isinstance(item, dict)]
    _write_line(stream, payload.get("summary") or "GPUStack model files listed.")
    if not rows:
        _write_line(stream, "No model files matched the requested filters.")
        return
    columns = (
        ("ID", "_id"),
        ("SIZE", "_size"),
        ("IN USE", "_usage"),
        ("PATH", "path"),
        ("SOURCE", "source"),
    )
    _write_rendering_table(
        stream,
        [label for label, _ in columns],
        [[_file_cell(row, key) for _, key in columns] for row in rows],
    )
    _print_model_file_disk_use(stream, _as_dict(data.get("disk_use")))
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _file_cell(row: dict[str, Any], key: str) -> str:
    """Render one model-file cell, deriving the reference view in place."""
    if key == "_id":
        return _table_value(row.get("id"))
    if key == "_size":
        return _format_bytes(row.get("size"))
    if key == "_usage":
        if (
            row.get("reference_status") == "unknown"
            or row.get("referenced_model_count") is None
        ):
            return "unknown"
        active = row.get("active_reference_count") or 0
        total = row.get("referenced_model_count") or 0
        if active:
            names = ",".join(
                str(item.get("name")) for item in _as_list(row.get("referenced_by"))
            )
            return f"active:{names}" if names else "active"
        if total:
            names = ",".join(
                str(item.get("name")) for item in _as_list(row.get("referenced_by"))
            )
            return f"stopped:{names}" if names else "stopped"
        return "unreferenced"
    return _table_value(row.get(key))


def _format_bytes(value: Any) -> str:
    if type(value) is not int or value < 0:
        return "-"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return "-"


def _print_model_file_disk_use(stream: TextIO, disk_use: dict[str, Any]) -> None:
    if not disk_use:
        return
    _write_line(stream)
    _write_key_values(
        stream,
        "Disk (returned records)",
        [
            ("total", _format_bytes(disk_use.get("total_bytes"))),
            ("unreferenced", _format_bytes(disk_use.get("unreferenced_bytes"))),
            ("stopped only", _format_bytes(disk_use.get("inactive_reference_bytes"))),
            (
                "unknown references",
                _format_bytes(disk_use.get("unknown_reference_bytes")),
            ),
        ],
    )
    note = disk_use.get("note")
    if note:
        _write_line(stream, f"- {note}")


def _print_pretty_model_file_reset(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    resource = _as_dict(data.get("resource"))
    observation = _as_dict(data.get("observation"))
    is_dry_run = data.get("dry_run") is True
    _write_line(
        stream,
        payload.get("summary")
        or ("Model file reset dry-run preview." if is_dry_run else "Model file reset."),
    )
    if is_dry_run:
        _write_line(stream, "[DRY RUN] No changes written to Server.")
    _write_key_values(
        stream,
        "Model file",
        [
            ("id", first_non_none(resource.get("id"), data.get("id"))),
            ("state", resource.get("state")),
            ("ready", resource.get("ready")),
            ("download_progress", resource.get("download_progress")),
            ("path", resource.get("path")),
            ("worker_id", resource.get("worker_id")),
            ("source", resource.get("source")),
            ("observation", observation.get("status")),
        ],
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_model_file_get(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    resource = _as_dict(data.get("resource"))
    _write_line(stream, payload.get("summary") or "Model file retrieved.")
    raw_size = resource.get("size")
    formatted_size = _format_bytes(raw_size) if type(raw_size) is int else raw_size
    _write_key_values(
        stream,
        "Model file",
        [
            ("id", resource.get("id")),
            ("state", resource.get("state")),
            ("ready", resource.get("ready")),
            ("download_progress", resource.get("download_progress")),
            ("size", formatted_size),
            ("source", resource.get("source")),
            ("huggingface_repo_id", resource.get("huggingface_repo_id")),
            ("huggingface_filename", resource.get("huggingface_filename")),
            ("model_scope_model_id", resource.get("model_scope_model_id")),
            ("model_scope_file_path", resource.get("model_scope_file_path")),
            ("local_path", resource.get("local_path")),
            ("local_dir", resource.get("local_dir")),
            ("path", resource.get("path")),
            ("resolved_paths", resource.get("resolved_paths")),
            ("is_lora", resource.get("is_lora")),
            ("base_model", resource.get("base_model")),
            ("cleanup_on_delete", resource.get("cleanup_on_delete")),
            ("worker_id", resource.get("worker_id")),
            ("worker_name", resource.get("worker_name")),
            ("cluster_id", resource.get("cluster_id")),
            ("owner_principal_id", resource.get("owner_principal_id")),
            ("state_message", resource.get("state_message")),
            ("created_at", resource.get("created_at")),
            ("updated_at", resource.get("updated_at")),
        ],
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_model_resolve(payload: dict[str, Any], *, stream: TextIO) -> None:
    """List the candidates and mark the one the CLI would preselect."""
    data = _as_dict(payload.get("data"))
    _write_line(stream, payload.get("summary") or "Resolved model candidates.")
    candidates = [
        item for item in _as_list(data.get("candidates")) if isinstance(item, dict)
    ]
    recommended = data.get("recommended_candidate_id")
    searched = _as_list(data.get("sources"))
    if searched:
        _write_line(stream, f"Searched: {', '.join(str(s) for s in searched)}")
    if not candidates:
        _write_line(stream, "No candidate matched; widen the query or add --sources.")
        return
    _write_line(stream)
    for item in candidates:
        candidate_id = _stringify_scalar(item.get("candidate_id"))
        suffix = " (recommended)" if candidate_id == recommended else ""
        _write_line(
            stream,
            f"- {_stringify_scalar(item.get('display_name'))} "
            f"[{candidate_id}] source={_stringify_scalar(item.get('source'))} "
            f"confidence={_stringify_scalar(item.get('confidence'))}{suffix}",
        )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_model_update(payload: dict[str, Any], *, stream: TextIO) -> None:
    """Show what changed, not just which field names were requested.

    The summary line alone cannot tell a same-value write from a real change, nor
    whether a collection replacement dropped entries, so those details are shown
    whenever the command reported them.
    """
    data = _as_dict(payload.get("data"))
    is_dry_run = data.get("dry_run") is True
    default_summary = (
        "Model update dry-run preview." if is_dry_run else "Model updated."
    )
    _write_line(stream, payload.get("summary") or default_summary)
    if is_dry_run:
        _write_line(stream, "[DRY RUN] No changes written to Server.")
    summary = _as_dict(data.get("change_summary"))
    fields = [
        item for item in _as_list(summary.get("fields")) if isinstance(item, dict)
    ]
    if not fields:
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return
    _write_line(stream)
    _write_heading(stream, "Changes:")
    print_change_summary_fields(stream, fields)
    verification = _as_dict(data.get("verification"))
    if verification:
        _write_key_values(
            stream,
            "Verification",
            [
                ("configuration", verification.get("configuration")),
                ("runtime", verification.get("runtime")),
                ("capacity_released", verification.get("capacity_released")),
            ],
        )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _write_model_verification_section(
    stream: TextIO, verification: dict[str, Any]
) -> None:
    if not verification:
        return
    ordered = (
        "configuration",
        "runtime",
        "replica_convergence",
        "capacity_released",
        "resource",
        "scope",
    )
    rows: list[tuple[str, Any]] = [(key, verification.get(key)) for key in ordered]
    for key, val in verification.items():
        if key not in ordered:
            rows.append((key, val))
    _write_key_values(stream, "Verification", rows)


def _print_pretty_model_replica_change(
    payload: dict[str, Any],
    *,
    stream: TextIO,
    default_summary: str,
    section_title: str,
    include_state: bool = False,
    include_wait: bool = False,
) -> None:
    data = _as_dict(payload.get("data"))
    before = _as_dict(data.get("model_before"))
    after = _as_dict(data.get("model_after"))
    model = _as_dict(data.get("model"))
    _write_line(stream, payload.get("summary") or default_summary)
    if data.get("dry_run") is True:
        _write_line(stream, "[DRY RUN] No changes written to Server.")

    model_id = first_non_none(
        after.get("id"), before.get("id"), model.get("id"), data.get("id")
    )
    model_name = (
        after.get("name") or before.get("name") or model.get("name") or data.get("name")
    )
    before_replicas = (
        before["replicas"] if "replicas" in before else data.get("replicas_before")
    )
    after_replicas = (
        after["replicas"]
        if "replicas" in after
        else (data["replicas"] if "replicas" in data else data.get("replicas_after"))
    )
    replicas_display: Any = (
        f"{before_replicas} -> {after_replicas}"
        if before_replicas is not None and after_replicas is not None
        else after_replicas
    )
    rows: list[tuple[str, Any]] = [
        ("id", model_id),
        ("name", model_name),
    ]
    if include_state:
        state_val = after.get("state") or model.get("state") or data.get("state")
        rows.append(("state", state_val))
    rows.extend(
        [
            ("replicas", replicas_display),
            ("phase", data.get("phase")),
            ("request_outcome", data.get("request_outcome")),
            ("restart_required", data.get("restart_required")),
        ]
    )
    _write_key_values(stream, section_title, rows)
    _write_model_verification_section(stream, _as_dict(data.get("verification")))
    if include_wait:
        wait = _as_dict(data.get("wait"))
        if wait:
            wait_order = ("completed", "attempts", "timeout_seconds")
            wait_rows = [(key, wait.get(key)) for key in wait_order]
            for key, val in wait.items():
                if key not in wait_order:
                    wait_rows.append((key, val))
            _write_key_values(stream, "Wait", wait_rows)
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_model_scale(payload: dict[str, Any], *, stream: TextIO) -> None:
    _print_pretty_model_replica_change(
        payload,
        stream=stream,
        default_summary="Model scale updated.",
        section_title="Scale",
    )


def _print_pretty_model_stop(payload: dict[str, Any], *, stream: TextIO) -> None:
    _print_pretty_model_replica_change(
        payload,
        stream=stream,
        default_summary="Model stop requested.",
        section_title="Stop",
        include_state=True,
        include_wait=True,
    )


def _print_pretty_model_delete(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    model = _as_dict(data.get("model"))
    verification = _as_dict(data.get("verification"))
    route_cleanup = _as_dict(data.get("route_cleanup"))
    instances_before = _as_dict(data.get("instances_before"))
    is_dry_run = data.get("dry_run") is True
    _write_line(
        stream,
        payload.get("summary")
        or (
            "Model delete dry-run preview."
            if is_dry_run
            else "Model deletion processed."
        ),
    )
    if is_dry_run:
        _write_line(stream, "[DRY RUN] No changes written to Server.")
    _write_key_values(
        stream,
        "Model deletion",
        [
            ("id", first_non_none(data.get("id"), model.get("id"))),
            ("name", model.get("name") or data.get("name")),
            ("deleted", data.get("deleted")),
            ("cleanup_pending", data.get("cleanup_pending")),
            ("deleted_at", data.get("deleted_at")),
            ("phase", data.get("phase")),
            ("request_outcome", data.get("request_outcome")),
            ("instances_before", instances_before.get("count")),
            ("route_cleanup", route_cleanup.get("status")),
            ("removed_route_targets", route_cleanup.get("removed_target_count")),
        ],
    )
    _write_model_verification_section(stream, verification)
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_model_restart(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    restart = _as_dict(data.get("restart"))
    is_dry_run = data.get("dry_run") is True
    _write_line(
        stream,
        payload.get("summary")
        or ("Model restart dry-run preview." if is_dry_run else "Model restarted."),
    )
    if is_dry_run:
        _write_line(stream, "[DRY RUN] No changes written to Server.")
    if restart:
        _write_key_values(
            stream,
            "Restart",
            [
                ("mode", restart.get("mode")),
                (
                    "request_outcome",
                    first_non_none(
                        restart.get("request_outcome"), data.get("request_outcome")
                    ),
                ),
                ("restarted", _as_dict(restart.get("response")).get("restarted")),
                ("spec_digest", _as_dict(restart.get("response")).get("spec_digest")),
                ("generation_verified", restart.get("generation_verified")),
                ("previous_replicas", restart.get("previous_replicas")),
                ("stopped", _as_dict(restart.get("stopped")).get("instance_count")),
                ("readiness", _as_dict(restart.get("readiness")).get("ready")),
            ],
        )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_model_logs(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    selected_instance = _as_dict(data.get("selected_instance"))
    log_request = _as_dict(data.get("log_request"))
    download = _as_dict(data.get("download"))
    logs = _as_dict(data.get("logs"))
    analysis = _as_dict(data.get("analysis"))

    _write_line(stream, payload.get("summary") or "Model logs fetched.")
    _write_line(stream)
    _write_key_values(
        stream,
        "Selection",
        [
            (
                "instance",
                f"{selected_instance.get('name')} (id={_stringify_scalar(selected_instance.get('id'))})",
            ),
            ("reason", _as_dict(data.get("selection")).get("reason")),
            ("reason_detail", _as_dict(data.get("selection")).get("reason_detail")),
            ("worker_id", selected_instance.get("worker_id")),
            ("worker_name", selected_instance.get("worker_name")),
        ],
    )
    _write_key_values(
        stream,
        "Request",
        [
            ("tail", log_request.get("tail")),
            ("offset", log_request.get("offset")),
            ("limit", log_request.get("limit")),
            ("previous", log_request.get("previous")),
            ("worker_id", log_request.get("worker_id")),
            ("source", log_request.get("source")),
            (
                "container",
                log_request.get("container_name") or log_request.get("container"),
            ),
        ],
    )
    log_window = _as_dict(data.get("log_window"))
    if log_window:
        _write_key_values(
            stream,
            "Log window",
            [
                ("offset", log_window.get("offset")),
                ("line_count", log_window.get("line_count")),
                ("total_lines", log_window.get("total_lines")),
                ("total_bytes", log_window.get("total_bytes")),
                ("has_more", log_window.get("has_more")),
            ],
        )
    if download:
        _write_key_values(
            stream,
            "Download",
            [
                ("saved_to", download.get("saved_to")),
                ("bytes_written", download.get("bytes_written")),
                ("content_type", download.get("content_type")),
                ("archive_format", download.get("archive_format")),
            ],
        )
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return
    log_filter = _as_dict(data.get("log_filter"))
    if log_filter:
        _write_key_values(
            stream,
            "Filter",
            [
                ("pattern", log_filter.get("pattern")),
                ("context", log_filter.get("context")),
                ("matched", log_filter.get("matched_line_count")),
                ("shown", log_filter.get("selected_line_count")),
                ("sample", log_filter.get("total_line_count")),
            ],
        )
    print_log_analysis_section(stream, analysis)
    _print_issue_section(stream, "Warnings", payload.get("warnings"))
    _write_heading(stream, "Logs:")
    text = logs.get("text")
    if isinstance(text, str) and text:
        stream.write(terminal_text(text))
        if not text.endswith("\n"):
            stream.write("\n")
    elif log_filter and log_filter.get("matched_line_count") == 0:
        _write_line(
            stream,
            "(no line in this sample matched the filter; the sample is not the full log)",
        )
    else:
        _write_line(stream, "(empty)")


def print_log_analysis_section(stream: TextIO, analysis: dict[str, Any]) -> None:
    """Render probable causes and evidence extracted from fetched log samples."""
    if not analysis:
        return

    _write_heading(stream, "Analysis:")
    _write_line(stream, f"- status: {_stringify_scalar(analysis.get('status'))}")
    scope = _as_dict(analysis.get("scope"))
    if scope.get("basis") == "unfiltered_sample":
        _write_line(
            stream,
            f"- scope: whole fetched sample ({_stringify_scalar(scope.get('total_line_count'))} lines), "
            "not only the filtered lines",
        )
    probable_causes = [
        _as_dict(item)
        for item in _as_list(analysis.get("probable_causes"))
        if _as_dict(item)
    ]
    if probable_causes:
        _write_heading(stream, "Probable causes:")
        for cause in probable_causes:
            code = _stringify_scalar(cause.get("code"))
            confidence = _stringify_scalar(cause.get("confidence"))
            _write_line(stream, f"- {code} (confidence={confidence})")
            for evidence in _as_list(cause.get("evidence")):
                evidence_dict = _as_dict(evidence)
                if not evidence_dict:
                    continue
                source = evidence_dict.get("source") or "evidence"
                text = evidence_dict.get("text")
                if text:
                    _write_line(
                        stream, f"  evidence[{source}]: {_stringify_scalar(text)}"
                    )
    suggested_actions = [
        item for item in _as_list(analysis.get("suggested_actions")) if item
    ]
    if suggested_actions:
        _write_heading(stream, "Suggested actions:")
        for action in suggested_actions:
            _write_line(stream, f"- {_stringify_scalar(action)}")


def print_failure_log_tail(stream: TextIO, diagnostics: dict[str, Any]) -> None:
    """Render a bounded tail of failed instance logs or log-unavailable notices."""
    raw_text = _as_dict(diagnostics.get("logs")).get("text")
    if isinstance(raw_text, str) and raw_text:
        lines = raw_text.splitlines()
        text = "\n".join(lines[-50:])
        encoded = text.encode("utf-8")
        truncated = len(lines) > 50 or len(encoded) > 16384
        text = encoded[-16384:].decode("utf-8", errors="ignore")
        instance_id = _as_dict(diagnostics.get("selected_instance")).get("id")
        _write_line(
            stream,
            f"Recent logs (instance {instance_id})"
            + (" [truncated]:" if truncated else ":"),
        )
        _write_line(stream, terminal_text(text))
    elif (
        diagnostics.get("status") == "unavailable"
        or _as_dict(diagnostics.get("logs")).get("status") == "unavailable"
    ):
        unavailable = (
            diagnostics
            if diagnostics.get("status") == "unavailable"
            else _as_dict(diagnostics["logs"])
        )
        reason = _as_dict(unavailable.get("reason"))
        _write_line(
            stream,
            f"Logs unavailable: {reason.get('message') or reason.get('code') or 'not observed'}",
        )
        for candidate in _as_list(_as_dict(reason.get("details")).get("instances")):
            _write_line(
                stream,
                f"- instance {_as_dict(candidate).get('id')}; select with --instance-id",
            )


def _print_pretty_runtime_observe(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    runtime = _as_dict(data.get("runtime_configuration"))
    identity = _as_dict(data.get("identity"))
    instances = [
        _as_dict(item) for item in _as_list(runtime.get("instances")) if _as_dict(item)
    ]
    _write_line(stream, payload.get("summary") or "Runtime configuration observed.")
    _write_key_values(
        stream,
        "Target",
        [
            ("model_id", identity.get("model_id")),
            ("model_name", identity.get("model_name")),
            ("route_id", identity.get("route_id")),
            ("route_name", identity.get("route_name")),
            ("effective_name", identity.get("effective_name")),
            ("cluster_id", identity.get("cluster_id")),
        ],
    )
    _write_key_values(
        stream,
        "Runtime observation",
        [
            ("status", runtime.get("status")),
            ("scope", runtime.get("scope")),
            ("instance_count", len(instances) if instances else None),
            ("instance_replacement", runtime.get("instance_replacement")),
            ("unverified_runtime_fields", runtime.get("unverified_runtime_fields")),
            ("remote_write", data.get("remote_write")),
            ("inference_request_count", data.get("inference_request_count")),
            ("result_file", _as_dict(payload.get("meta")).get("result_file")),
        ],
    )
    if instances:
        _write_heading(stream, "Observed instances:")
        for item in instances:
            generation = _as_dict(item.get("generation"))
            instance_id = _stringify_scalar(generation.get("id"))
            instance_name = generation.get("name")
            meta_parts: list[str] = []
            if instance_name:
                label = str(instance_name)
                meta_parts.append(f"id={instance_id}")
            else:
                label = f"instance {instance_id}"
            if generation.get("worker_id") is not None:
                meta_parts.append(
                    f"worker_id={_stringify_scalar(generation.get('worker_id'))}"
                )
            if generation.get("restart_count") is not None:
                meta_parts.append(
                    f"restarts={_stringify_scalar(generation.get('restart_count'))}"
                )
            status = _stringify_scalar(item.get("status") or "unknown")
            suffix = f" ({', '.join(meta_parts)})" if meta_parts else ""
            _write_line(stream, f"- {label}{suffix}: status={status}")
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_runtime_verification(
    payload: dict[str, Any], *, stream: TextIO
) -> None:
    data = _as_dict(payload.get("data"))
    command = _command_tail(str(payload.get("meta", {}).get("command") or ""))
    is_restore = "restore_success" in data or command == "models restore-verify"
    default_summary = (
        "Restoration verification passed."
        if is_restore
        else "Runtime verification passed."
    )
    _write_line(stream, payload.get("summary") or default_summary)
    _write_key_values(
        stream,
        "Verification",
        [
            (
                "restore_success" if is_restore else "runtime_success",
                data.get("restore_success" if is_restore else "runtime_success"),
            ),
            ("verification_phase", data.get("verification_phase")),
            ("plan_id", data.get("plan_id")),
            ("plan_hash", data.get("plan_hash")),
            ("snapshot_id", data.get("snapshot_id")),
            ("remote_write", data.get("remote_write")),
            ("inference_request_count", data.get("inference_request_count")),
            ("remote_consumption_unknown", data.get("remote_consumption_unknown")),
            ("result_file", _as_dict(payload.get("meta")).get("result_file")),
        ],
    )
    identity = _as_dict(data.get("identity"))
    _write_key_values(
        stream,
        "Target",
        [
            ("model_id", identity.get("model_id")),
            ("model_name", identity.get("model_name")),
            ("route_id", identity.get("route_id")),
            ("route_name", identity.get("route_name")),
            ("effective_name", identity.get("effective_name")),
            ("cluster_id", identity.get("cluster_id")),
        ],
    )
    configuration = _as_dict(data.get("configuration"))
    runtime = _as_dict(data.get("runtime_configuration"))
    runtime_instances = _as_list(runtime.get("instances"))
    _write_key_values(
        stream,
        "Evidence",
        [
            ("configuration", configuration.get("status")),
            ("runtime", runtime.get("status")),
            ("scope", runtime.get("scope")),
            (
                "instances_verified",
                len(runtime_instances) if runtime_instances else None,
            ),
            ("instance_replacement", runtime.get("instance_replacement")),
            ("unverified_runtime_fields", runtime.get("unverified_runtime_fields")),
        ],
    )
    readiness = _as_dict(data.get("readiness"))
    wait = _as_dict(readiness.get("wait"))
    _write_key_values(
        stream,
        "Readiness",
        [
            ("completed", wait.get("completed")),
            ("attempts", wait.get("attempts")),
        ],
    )
    smoke = _as_dict(data.get("smoke"))
    _write_key_values(
        stream,
        "Inference smoke",
        [
            ("smoke_success", smoke.get("smoke_success")),
            ("model", smoke.get("model")),
            ("endpoint", smoke.get("endpoint")),
            ("http_status", smoke.get("http_status")),
            ("finish_reason", smoke.get("finish_reason")),
            (
                "elapsed_seconds",
                _format_seconds(smoke.get("elapsed_seconds"))
                if smoke.get("elapsed_seconds") is not None
                else None,
            ),
        ],
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _catalog_model_ref(row: dict[str, Any]) -> Any:
    return (
        row.get("huggingface_repo_id")
        or row.get("model_scope_model_id")
        or row.get("local_path")
    )


def _format_catalog_size(row: dict[str, Any]) -> str:
    size = row.get("size")
    if size is None or isinstance(size, bool):
        return "-"
    unit = row.get("size_unit") or ""
    text = f"{size:g}" if isinstance(size, (int, float)) else str(size)
    return f"{text}{unit}"


def _print_pretty_model_catalog(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    rows = [item for item in _as_list(data.get("items")) if isinstance(item, dict)]
    if "model_set_id" in data:
        _write_line(stream, payload.get("summary") or "Catalog model set specs listed.")
        _write_key_values(
            stream,
            "Catalog model set",
            [
                ("model_set_id", data.get("model_set_id")),
                ("cluster_id", data.get("cluster_id")),
                ("count", data.get("count")),
            ],
        )
        if not rows:
            _write_line(stream, "No matching model specs found.")
        else:
            _write_rendering_table(
                stream,
                ("NAME", "MODE", "QUANTIZATION", "BACKEND", "SOURCE", "MODEL"),
                [
                    [
                        _table_value(row.get("name")),
                        _table_value(row.get("mode")),
                        _table_value(row.get("quantization")),
                        _table_value(row.get("backend")),
                        _table_value(row.get("source")),
                        _table_value(_catalog_model_ref(row)),
                    ]
                    for row in rows
                ],
            )
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return

    _write_line(stream, payload.get("summary") or "Catalog model sets listed.")
    if not rows:
        _write_line(stream, "No catalog model sets matched the requested filters.")
    else:
        _write_rendering_table(
            stream,
            ("ID", "NAME", "CATEGORIES", "SIZE", "RELEASE_DATE"),
            [
                [
                    _table_value(row.get("id")),
                    _table_value(row.get("name")),
                    _table_value(row.get("categories")),
                    _table_value(_format_catalog_size(row)),
                    _table_value(row.get("release_date")),
                ]
                for row in rows
            ],
        )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_pd_modes(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    if "resolution" in data:
        resolution = _as_dict(data.get("resolution"))
        _write_line(stream, payload.get("summary") or "PD mode resolution completed.")
        _write_key_values(
            stream,
            "PD mode resolution",
            [
                ("mode", resolution.get("mode")),
                ("vendor", resolution.get("vendor")),
                (
                    "cluster_vendors",
                    ", ".join(
                        str(v) for v in _as_list(resolution.get("cluster_vendors"))
                    ),
                ),
                (
                    "candidate_vendors",
                    ", ".join(
                        str(v) for v in _as_list(resolution.get("candidate_vendors"))
                    ),
                ),
                ("unresolved_code", resolution.get("unresolved_code")),
                ("unresolved_reason", resolution.get("unresolved_reason")),
            ],
        )
        options = [
            item
            for item in _as_list(resolution.get("options"))
            if isinstance(item, dict)
        ]
        if options:
            _write_rendering_table(
                stream,
                ("NAME", "ELIGIBLE", "RECOMMENDED", "INELIGIBLE_CODE", "REASON"),
                [
                    [
                        _table_value(opt.get("name")),
                        _table_value(opt.get("eligible")),
                        _table_value(opt.get("recommended")),
                        _table_value(opt.get("ineligible_code")),
                        _table_value(opt.get("ineligible_reason")),
                    ]
                    for opt in options
                ],
            )
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return

    _write_line(stream, payload.get("summary") or "PD modes listed.")
    rows = [item for item in _as_list(data.get("items")) if isinstance(item, dict)]
    if not rows:
        _write_line(stream, "No PD modes matched the requested filters.")
    else:
        _write_rendering_table(
            stream,
            (
                "NAME",
                "DISPLAY_NAME",
                "BACKENDS",
                "TRANSPORT",
                "PREFERRED",
                "VERSIONS",
            ),
            [
                [
                    _table_value(row.get("name")),
                    _table_value(row.get("display_name")),
                    _table_value(row.get("backends")),
                    _table_value(row.get("transport")),
                    _table_value(row.get("preferred")),
                    _table_value(row.get("backend_versions")),
                ]
                for row in rows
            ],
        )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_draft_models(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    rows = [item for item in _as_list(data.get("items")) if isinstance(item, dict)]
    _write_line(stream, payload.get("summary") or "Draft models listed.")
    if not rows:
        _write_line(stream, "No draft models matched the requested filters.")
    else:
        _write_rendering_table(
            stream,
            ("NAME", "ALGORITHM", "SOURCE", "MODEL", "DESCRIPTION"),
            [
                [
                    _table_value(row.get("name")),
                    _table_value(row.get("algorithm")),
                    _table_value(row.get("source")),
                    _table_value(_catalog_model_ref(row)),
                    _table_value(row.get("description")),
                ]
                for row in rows
            ],
        )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_my_models(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    if "resource" in data:
        resource = _as_dict(data.get("resource"))
        _write_line(stream, payload.get("summary") or "Accessible model route fetched.")
        _write_key_values(
            stream,
            "Route",
            [
                (key, resource.get(key))
                for key in (
                    "id",
                    "name",
                    "description",
                    "categories",
                    "targets",
                    "ready_targets",
                    "access_policy",
                    "lb_mode",
                    "generic_proxy",
                    "owner_principal_id",
                    "created_at",
                    "updated_at",
                )
            ],
        )
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return

    _write_line(stream, payload.get("summary") or "Accessible model routes listed.")
    rows = [item for item in _as_list(data.get("items")) if isinstance(item, dict)]
    if not rows:
        _write_line(stream, "No accessible model routes matched the requested filters.")
    else:
        show_lb_mode = any(row.get("lb_mode") is not None for row in rows)
        headers: tuple[str, ...] = (
            ("ID", "NAME", "READY", "TARGETS", "POLICY", "CATEGORIES", "LB_MODE")
            if show_lb_mode
            else ("ID", "NAME", "READY", "TARGETS", "POLICY", "CATEGORIES")
        )
        table_rows = []
        for row in rows:
            cells = [
                _table_value(row.get("id")),
                _table_value(row.get("name")),
                _table_value(row.get("ready_targets")),
                _table_value(row.get("targets")),
                _table_value(row.get("access_policy")),
                _table_value(row.get("categories")),
            ]
            if show_lb_mode:
                cells.append(_table_value(row.get("lb_mode")))
            table_rows.append(cells)
        _write_rendering_table(stream, headers, table_rows)
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


PRETTY_RENDERERS: dict[str, Callable[..., None]] = {
    "models rollout plan": _print_pretty_rollout,
    "models rollout apply": _print_pretty_rollout,
    "models rollout status": _print_pretty_rollout,
    "models snapshot create": _print_pretty_snapshot,
    "models snapshot show": _print_pretty_snapshot,
    "models restore-verify": _print_pretty_runtime_verification,
    "models runtime observe": _print_pretty_runtime_observe,
    "models runtime verify": _print_pretty_runtime_verification,
    "models list": _print_pretty_model_list,
    "models status": _print_pretty_model_status,
    "models wait": _print_pretty_model_wait,
    "models inspect": _print_pretty_model_inspect,
    "models files": _print_pretty_model_files,
    "models file-reset": _print_pretty_model_file_reset,
    "models file-get": _print_pretty_model_file_get,
    "models logs": _print_pretty_model_logs,
    "models resolve": _print_pretty_model_resolve,
    "models update": _print_pretty_model_update,
    "models scale": _print_pretty_model_scale,
    "models stop": _print_pretty_model_stop,
    "models delete": _print_pretty_model_delete,
    "models restart": _print_pretty_model_restart,
    "models catalog": _print_pretty_model_catalog,
    "models pd-modes": _print_pretty_pd_modes,
    "models draft-models": _print_pretty_draft_models,
    "models my-models": _print_pretty_my_models,
}
