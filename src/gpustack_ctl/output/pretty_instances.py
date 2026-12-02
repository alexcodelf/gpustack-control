"""Pretty renderers for instances commands."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TextIO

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
    write_table as _write_table,
)


def _format_ports(row: dict[str, Any]) -> Any:
    ports = row.get("ports")
    if isinstance(ports, list) and ports:
        return ports
    return row.get("port")


def render_instance_table(stream: TextIO, rows: list[dict[str, Any]]) -> None:
    """Render a compact table of model instance records."""
    show_role = any(row.get("role") not in (None, "") for row in rows)
    headers: tuple[str, ...] = (
        ("ID", "NAME", "MODEL", "WORKER", "STATE", "PORTS", "RESTARTS", "ROLE")
        if show_role
        else ("ID", "NAME", "MODEL", "WORKER", "STATE", "PORTS", "RESTARTS")
    )
    table_rows: list[list[str]] = []
    for row in rows:
        cells = [
            _table_value(row.get("id")),
            _table_value(row.get("name")),
            _table_value(row.get("model_name") or row.get("model_id")),
            _table_value(row.get("worker_name") or row.get("worker_id")),
            _table_value(row.get("state")),
            _table_value(_format_ports(row)),
            _table_value(row.get("restart_count")),
        ]
        if show_role:
            cells.append(_table_value(row.get("role")))
        table_rows.append(cells)

    _write_table(stream, headers, table_rows)


def _print_pretty_instances_list(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    rows = [item for item in _as_list(data.get("items")) if isinstance(item, dict)]
    _write_line(stream, payload.get("summary") or "Model instances listed.")
    if not rows:
        _write_line(stream, "No model instances matched the requested filters.")
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return

    render_instance_table(stream, rows)
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_instance_get(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    instance = _as_dict(data.get("instance")) or _as_dict(data.get("resource"))
    _write_line(stream, payload.get("summary") or "Model instance retrieved.")

    if data.get("check_configuration") is True:
        _write_key_values(
            stream,
            "Configuration check",
            [
                ("check_configuration", True),
                ("configuration_fresh", data.get("configuration_fresh")),
            ],
        )

    _write_key_values(
        stream,
        "Instance",
        [
            (key, instance.get(key))
            for key in (
                "id",
                "name",
                "state",
                "state_message",
                "model_id",
                "model_name",
                "worker_id",
                "worker_name",
                "cluster_id",
                "backend",
                "backend_version",
                "role",
                "group_id",
                "spec_digest",
                "port",
                "ports",
                "pid",
                "restart_count",
                "download_progress",
                "gpu_type",
                "gpu_indexes",
                "gpu_addresses",
                "resolved_path",
                "created_at",
                "updated_at",
            )
        ],
    )

    cache_config = _as_dict(instance.get("cache_config"))
    if cache_config:
        _write_key_values(
            stream,
            "Cache config",
            [
                (key, cache_config.get(key))
                for key in (
                    "cache_service_id",
                    "cache_service_name",
                    "provider_name",
                    "provider_version",
                    "injected",
                    "reason",
                    "endpoint_live",
                    "chunk_size",
                    "endpoint",
                )
            ],
            multiline=True,
        )

    distributed = _as_dict(instance.get("distributed_servers"))
    if distributed:
        subordinates = [
            item
            for item in _as_list(distributed.get("subordinate_workers"))
            if isinstance(item, dict)
        ]
        _write_key_values(
            stream,
            "Distributed servers",
            [
                ("mode", distributed.get("mode")),
                ("orchestration_mode", distributed.get("orchestration_mode")),
                ("download_model_files", distributed.get("download_model_files")),
                ("stop_requested", distributed.get("stop_requested")),
                ("group_recovery", distributed.get("group_recovery")),
                ("subordinate_worker_count", len(subordinates)),
            ],
        )
        if subordinates:
            _write_heading(stream, "Subordinate workers:")
            _write_table(
                stream,
                ("WORKER_ID", "WORKER_NAME", "STATE", "PORTS", "STATE_MESSAGE"),
                [
                    [
                        _table_value(item.get("worker_id")),
                        _table_value(item.get("worker_name")),
                        _table_value(item.get("state")),
                        _table_value(item.get("ports")),
                        _table_value(item.get("state_message")),
                    ]
                    for item in subordinates
                ],
                protect_columns=("WORKER_ID",),
            )

    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_instance_log_options(
    payload: dict[str, Any], *, stream: TextIO
) -> None:
    data = _as_dict(payload.get("data"))
    workers = [item for item in _as_list(data.get("workers")) if isinstance(item, dict)]
    _write_line(
        stream, payload.get("summary") or "Model instance log options retrieved."
    )
    _write_key_values(
        stream,
        "Log options",
        [
            ("instance_id", data.get("instance_id")),
            ("main_worker_id", data.get("main_worker_id")),
            ("worker_count", len(workers) if workers or "workers" in data else None),
        ],
    )
    if not workers:
        _write_line(stream, "No worker log options available.")
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return

    table_rows: list[list[str]] = []
    worker_errors: list[tuple[Any, Any, str]] = []
    for worker in workers:
        worker_id = worker.get("worker_id")
        worker_name = worker.get("name") or "-"
        error = worker.get("error")
        if isinstance(error, str) and error.strip():
            worker_errors.append((worker_id, worker_name, error.strip()))
        for restart in _as_list(worker.get("restarts")):
            if not isinstance(restart, dict):
                continue
            previous = restart.get("previous")
            containers = (
                ", ".join(str(c) for c in _as_list(restart.get("containers"))) or "-"
            )
            sources = [
                src for src in _as_list(restart.get("sources")) if isinstance(src, dict)
            ]
            if not sources:
                table_rows.append(
                    [
                        _table_value(worker_id),
                        _table_value(worker_name),
                        _table_value(previous),
                        _table_value(containers),
                        "-",
                        "-",
                        "-",
                    ]
                )
                continue
            for src in sources:
                table_rows.append(
                    [
                        _table_value(worker_id),
                        _table_value(worker_name),
                        _table_value(src.get("previous", previous)),
                        _table_value(src.get("container_name") or containers),
                        _table_value(src.get("id")),
                        _table_value(src.get("kind")),
                        _table_value(src.get("available")),
                    ]
                )

    if table_rows:
        _write_table(
            stream,
            (
                "WORKER_ID",
                "WORKER",
                "PREVIOUS",
                "CONTAINERS",
                "SOURCE_ID",
                "KIND",
                "AVAILABLE",
            ),
            table_rows,
            protect_columns=("WORKER_ID", "SOURCE_ID"),
        )
    if worker_errors:
        _write_heading(stream, "Worker errors:")
        for worker_id, worker_name, message in worker_errors:
            _write_line(stream, f"- worker {worker_id} ({worker_name}): {message}")
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


PRETTY_RENDERERS: dict[str, Callable[..., None]] = {
    "instances list": _print_pretty_instances_list,
    "instances get": _print_pretty_instance_get,
    "instances log-options": _print_pretty_instance_log_options,
}
