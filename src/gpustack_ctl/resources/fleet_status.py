"""Read-only fleet status aggregation across GPUStack inventory endpoints."""

from __future__ import annotations

from math import isfinite
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import APIError, DependencyError, ValidationError
from ..core.issues import render_issue
from ..core.redaction import (
    redact_sensitive_fields,
    scrub_inline_secrets,
    scrub_log_text,
)
from ..core.urls import derive_public_server_base
from ..core.value_utils import (
    get_field,
    int_or_none,
    jsonable,
    string_or_none,
)
from ..models.model_observation import normalize_model_list_item

_COLLECTION_SPECS: tuple[tuple[str, str, str], ...] = (
    ("clusters", "clusters", "clusters"),
    ("workers", "workers", "workers"),
    ("gpus", "gpu_devices", "GPU devices"),
    ("models", "models", "models"),
    ("routes", "model_routes", "model routes"),
)
_DEGRADABLE_STATUS_CODES = frozenset({403, 404})
_NON_UNHEALTHY_WORKER_STATES = frozenset(
    {"ready", "maintenance", "pending", "provisioning", "initializing", "deleting"}
)


def _redact_text(value: Any) -> str | None:
    text = string_or_none(value, coerce=True, allow_enum=True)
    if text is None:
        return None
    return scrub_log_text(text, preserve_url_locations=True)


def _redact_record(item: Any) -> dict[str, Any]:
    payload = jsonable(item)
    if not isinstance(payload, dict):
        return {}
    cleaned = scrub_inline_secrets(redact_sensitive_fields(payload))
    return cleaned if isinstance(cleaned, dict) else {}


def _resolve_identity(
    adapter: Any,
    *,
    server_url: str | None,
    organization_id: str | int | None,
) -> dict[str, Any]:
    resolved_url = server_url
    resolved_org = (
        str(organization_id).strip()
        if organization_id is not None and str(organization_id).strip()
        else None
    )
    try:
        conn = adapter.connection_identity()
    except DependencyError:
        conn = {}
        raw_base = getattr(adapter._client, "base_url", None)
        if isinstance(raw_base, str) and raw_base.strip():
            conn["server_url"] = raw_base.strip()
    if not resolved_url and isinstance(conn.get("server_url"), str):
        resolved_url = conn["server_url"]
    if resolved_url:
        try:
            resolved_url = derive_public_server_base(str(resolved_url))
        except ValueError:
            resolved_url = None
    if not resolved_org:
        resolved_org = (
            conn.get("requested_organization_id") or adapter.requested_organization_id()
        )
    return {
        "server_url": resolved_url or None,
        "organization_id": resolved_org or None,
    }


def _filter_by_cluster(items: list[Any], cluster_id: int | None) -> list[Any]:
    if cluster_id is None:
        return items
    filtered: list[Any] = []
    for item in items:
        item_cluster = int_or_none(get_field(item, "cluster_id"), coerce=True)
        if item_cluster is None or item_cluster == cluster_id:
            filtered.append(item)
    return filtered


def _extract_worker_maintenance(worker: Any) -> tuple[bool, str | None]:
    maintenance = get_field(worker, "maintenance")
    if maintenance is None:
        return False, None
    enabled = get_field(maintenance, "enabled") is True
    message = _redact_text(get_field(maintenance, "message"))
    return enabled, message


def _summarize_workers(
    items: list[Any] | None,
) -> tuple[dict[str, Any], dict[int, tuple[int, int]], list[dict[str, Any]]]:
    if items is None:
        return (
            {
                "observed": False,
                "count": 0,
                "ready": 0,
                "maintenance": 0,
                "unreachable": 0,
                "not_ready": 0,
                "error": 0,
                "unhealthy": 0,
                "states": {},
            },
            {},
            [],
        )

    states: dict[str, int] = {}
    ready_count = 0
    maintenance_count = 0
    unreachable_count = 0
    not_ready_count = 0
    error_count = 0
    unhealthy_count = 0
    by_cluster: dict[int, list[int]] = {}
    attention: list[dict[str, Any]] = []

    for raw in items:
        safe = _redact_record(raw)
        worker_id = int_or_none(get_field(safe, "id"), coerce=True)
        worker_name = string_or_none(
            get_field(safe, "name"), coerce=True, allow_enum=True
        )
        cluster_id = int_or_none(get_field(safe, "cluster_id"), coerce=True)
        raw_state = (
            string_or_none(get_field(safe, "state"), coerce=True, allow_enum=True)
            or "unknown"
        ).lower()
        maint_enabled, maint_message = _extract_worker_maintenance(safe)
        unreachable_flag = get_field(safe, "unreachable") is True
        if maint_enabled:
            effective_state = "maintenance"
        elif unreachable_flag and raw_state == "ready":
            effective_state = "unreachable"
        else:
            effective_state = raw_state

        states[effective_state] = states.get(effective_state, 0) + 1
        if cluster_id is not None:
            counts = by_cluster.setdefault(cluster_id, [0, 0])
            counts[0] += 1
            if effective_state == "ready":
                counts[1] += 1

        if effective_state == "ready":
            ready_count += 1
            continue

        if maint_enabled or effective_state == "maintenance":
            maintenance_count += 1
        if effective_state == "unreachable":
            unreachable_count += 1
        if effective_state == "not_ready":
            not_ready_count += 1
        if effective_state == "error":
            error_count += 1
        if effective_state not in _NON_UNHEALTHY_WORKER_STATES:
            unhealthy_count += 1

        state_message = _redact_text(get_field(safe, "state_message"))
        if state_message is None and maint_enabled:
            state_message = maint_message
        attention.append(
            _redact_record(
                {
                    "kind": "worker",
                    "id": worker_id,
                    "name": worker_name,
                    "cluster_id": cluster_id,
                    "state": effective_state,
                    "maintenance_enabled": maint_enabled,
                    "state_message": state_message,
                }
            )
        )

    cluster_totals = {cid: (pair[0], pair[1]) for cid, pair in by_cluster.items()}
    summary = {
        "observed": True,
        "count": len(items),
        "ready": ready_count,
        "maintenance": maintenance_count,
        "unreachable": unreachable_count,
        "not_ready": not_ready_count,
        "error": error_count,
        "unhealthy": unhealthy_count,
        "states": dict(sorted(states.items())),
    }
    return summary, cluster_totals, attention


def _summarize_gpus(
    items: list[Any] | None,
) -> tuple[dict[str, Any], dict[int, int]]:
    if items is None:
        return (
            {
                "observed": False,
                "count": 0,
                "memory_total_bytes": 0,
                "memory_used_bytes": 0,
                "memory_allocated_bytes": 0,
                "memory_used_ratio": None,
                "memory_allocated_ratio": None,
                "avg_utilization_rate": None,
                "vendors": {},
            },
            {},
        )

    memory_total = 0
    memory_used = 0
    memory_allocated = 0
    util_values: list[float] = []
    vendors: dict[str, int] = {}
    by_cluster: dict[int, int] = {}

    for raw in items:
        cluster_id = int_or_none(get_field(raw, "cluster_id"), coerce=True)
        if cluster_id is not None:
            by_cluster[cluster_id] = by_cluster.get(cluster_id, 0) + 1

        vendor = string_or_none(get_field(raw, "vendor"), coerce=True, allow_enum=True)
        vendor_key = vendor.lower() if vendor else "unknown"
        vendors[vendor_key] = vendors.get(vendor_key, 0) + 1

        memory = get_field(raw, "memory")
        if memory is not None:
            total = int_or_none(get_field(memory, "total"), coerce=True)
            used = int_or_none(get_field(memory, "used"), coerce=True)
            allocated = int_or_none(get_field(memory, "allocated"), coerce=True)
            if total is not None and total >= 0:
                memory_total += total
            if used is not None and used >= 0:
                memory_used += used
            if allocated is not None and allocated >= 0:
                memory_allocated += allocated

        core = get_field(raw, "core")
        if core is not None:
            util = get_field(core, "utilization_rate")
            if (
                isinstance(util, (int, float))
                and not isinstance(util, bool)
                and isfinite(util)
            ):
                util_values.append(float(util))

    used_ratio = round(memory_used / memory_total, 4) if memory_total > 0 else None
    allocated_ratio = (
        round(memory_allocated / memory_total, 4) if memory_total > 0 else None
    )
    avg_util = round(sum(util_values) / len(util_values), 2) if util_values else None
    return (
        {
            "observed": True,
            "count": len(items),
            "memory_total_bytes": memory_total,
            "memory_used_bytes": memory_used,
            "memory_allocated_bytes": memory_allocated,
            "memory_used_ratio": used_ratio,
            "memory_allocated_ratio": allocated_ratio,
            "avg_utilization_rate": avg_util,
            "vendors": dict(sorted(vendors.items())),
        },
        by_cluster,
    )


def _summarize_models(
    items: list[Any] | None,
) -> tuple[dict[str, Any], dict[int, int], list[dict[str, Any]]]:
    if items is None:
        return (
            {
                "observed": False,
                "count": 0,
                "ready": 0,
                "not_ready": 0,
                "stopped": 0,
                "error": 0,
                "states": {},
            },
            {},
            [],
        )

    states: dict[str, int] = {}
    ready_count = 0
    not_ready_count = 0
    stopped_count = 0
    error_count = 0
    by_cluster: dict[int, int] = {}
    attention: list[dict[str, Any]] = []

    for raw in items:
        item = normalize_model_list_item(raw)
        cluster_id = item.get("cluster_id")
        if cluster_id is not None:
            by_cluster[cluster_id] = by_cluster.get(cluster_id, 0) + 1

        raw_state = (
            string_or_none(item.get("state"), coerce=True, allow_enum=True) or "unknown"
        ).lower()
        states[raw_state] = states.get(raw_state, 0) + 1
        replicas = item.get("replicas")
        ready_replicas = item.get("ready_replicas")
        degradations = (
            item.get("degradations")
            if isinstance(item.get("degradations"), list)
            else []
        )

        is_stopped = raw_state == "stopped" or (replicas == 0 and raw_state != "error")
        if is_stopped:
            stopped_count += 1
            continue

        replicas_satisfied = replicas is None or (
            replicas > 0 and ready_replicas is not None and ready_replicas >= replicas
        )
        is_ready = (
            raw_state in {"ready", "running"}
            and replicas_satisfied
            and not degradations
        )
        if is_ready:
            ready_count += 1
            continue

        not_ready_count += 1
        if raw_state == "error":
            error_count += 1
        attention.append(
            _redact_record(
                {
                    "kind": "model",
                    "id": item.get("id"),
                    "name": item.get("name"),
                    "cluster_id": cluster_id,
                    "state": raw_state,
                    "replicas": replicas,
                    "ready_replicas": ready_replicas,
                    "state_message": _redact_text(item.get("state_message")),
                }
            )
        )

    return (
        {
            "observed": True,
            "count": len(items),
            "ready": ready_count,
            "not_ready": not_ready_count,
            "stopped": stopped_count,
            "error": error_count,
            "states": dict(sorted(states.items())),
        },
        by_cluster,
        attention,
    )


def _summarize_routes(
    items: list[Any] | None, *, cluster_id: int | None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scope_note = (
        "Model routes are tenant-scoped and are not filtered by cluster_id."
        if cluster_id is not None
        else "Model routes are tenant-scoped across visible clusters."
    )
    if items is None:
        return (
            {
                "observed": False,
                "scope": "tenant",
                "filtered_by_cluster": False,
                "scope_note": scope_note,
                "count": 0,
                "ready": 0,
                "not_ready": 0,
                "stopped": 0,
            },
            [],
        )

    ready_count = 0
    not_ready_count = 0
    stopped_count = 0
    attention: list[dict[str, Any]] = []

    for raw in items:
        safe = _redact_record(raw)
        route_id = int_or_none(get_field(safe, "id"), coerce=True)
        route_name = string_or_none(
            get_field(safe, "name"), coerce=True, allow_enum=True
        )
        effective_name = string_or_none(
            get_field(safe, "effective_name"), coerce=True, allow_enum=True
        )
        targets = int_or_none(get_field(safe, "targets"), coerce=True)
        ready_targets = int_or_none(get_field(safe, "ready_targets"), coerce=True)
        lb_mode = string_or_none(
            get_field(safe, "lb_mode"), coerce=True, allow_enum=True
        )

        if targets == 0 and lb_mode != "invalid":
            stopped_count += 1
            continue

        unready = (
            lb_mode == "invalid"
            or targets is None
            or ready_targets is None
            or ready_targets <= 0
            or (targets > 0 and ready_targets < targets)
        )
        if not unready:
            ready_count += 1
            continue

        not_ready_count += 1
        state_label = "invalid" if lb_mode == "invalid" else "not_ready"
        attention.append(
            _redact_record(
                {
                    "kind": "route",
                    "id": route_id,
                    "name": route_name,
                    "effective_name": effective_name,
                    "targets": targets,
                    "ready_targets": ready_targets,
                    "state": state_label,
                    "state_message": _redact_text(get_field(safe, "state_message")),
                }
            )
        )

    return (
        {
            "observed": True,
            "scope": "tenant",
            "filtered_by_cluster": False,
            "scope_note": scope_note,
            "count": len(items),
            "ready": ready_count,
            "not_ready": not_ready_count,
            "stopped": stopped_count,
        },
        attention,
    )


def _summarize_clusters(
    items: list[Any] | None,
    *,
    workers_observed: bool,
    workers_by_cluster: dict[int, tuple[int, int]],
    gpus_observed: bool,
    gpus_by_cluster: dict[int, int],
    models_observed: bool,
    models_by_cluster: dict[int, int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if items is None:
        return (
            {
                "observed": False,
                "count": 0,
                "ready": 0,
                "not_ready": 0,
                "states": {},
                "items": [],
            },
            [],
        )

    states: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    ready_count = 0
    not_ready_count = 0
    attention: list[dict[str, Any]] = []

    for raw in items:
        safe = _redact_record(raw)
        cid = int_or_none(get_field(safe, "id"), coerce=True)
        cname = string_or_none(get_field(safe, "name"), coerce=True, allow_enum=True)
        provider = string_or_none(
            get_field(safe, "provider"), coerce=True, allow_enum=True
        )
        cstate = (
            string_or_none(get_field(safe, "state"), coerce=True, allow_enum=True)
            or "unknown"
        ).lower()
        state_message = _redact_text(get_field(safe, "state_message"))
        is_default = get_field(safe, "is_default") is True

        workers = int_or_none(get_field(safe, "workers"), coerce=True)
        ready_workers = int_or_none(get_field(safe, "ready_workers"), coerce=True)
        if cid is not None and workers_observed:
            obs_workers, obs_ready = workers_by_cluster.get(cid, (0, 0))
            if workers is None:
                workers = obs_workers
            if ready_workers is None:
                ready_workers = obs_ready

        gpus = int_or_none(get_field(safe, "gpus"), coerce=True)
        if gpus is None and cid is not None and gpus_observed:
            gpus = gpus_by_cluster.get(cid, 0)

        models = int_or_none(get_field(safe, "models"), coerce=True)
        if models is None and cid is not None and models_observed:
            models = models_by_cluster.get(cid, 0)

        states[cstate] = states.get(cstate, 0) + 1
        if cstate == "ready":
            ready_count += 1
        else:
            not_ready_count += 1
            attention.append(
                _redact_record(
                    {
                        "kind": "cluster",
                        "id": cid,
                        "name": cname,
                        "state": cstate,
                        "state_message": state_message,
                    }
                )
            )

        rows.append(
            _redact_record(
                {
                    "id": cid,
                    "name": cname,
                    "provider": provider,
                    "state": cstate,
                    "is_default": is_default,
                    "workers": workers,
                    "ready_workers": ready_workers,
                    "gpus": gpus,
                    "models": models,
                }
            )
        )

    return (
        {
            "observed": True,
            "count": len(rows),
            "ready": ready_count,
            "not_ready": not_ready_count,
            "states": dict(sorted(states.items())),
            "items": rows,
        },
        attention,
    )


def collect_fleet_status(
    client: Any,
    *,
    cluster_id: int | None = None,
    server_url: str | None = None,
    organization_id: str | int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Collect a read-only fleet status summary across clusters, workers, GPUs, models, and routes."""

    if cluster_id is not None and (type(cluster_id) is not int or cluster_id <= 0):
        raise ValidationError(
            "cluster_id must be a positive integer.",
            details={"cluster_id": cluster_id},
        )

    adapter = adapt_client(client)
    identity = _resolve_identity(
        adapter, server_url=server_url, organization_id=organization_id
    )

    fetched: dict[str, list[Any] | None] = {}
    degraded_sections: list[str] = []
    warnings: list[dict[str, Any]] = []
    errors: list[APIError] = []
    succeeded = 0

    for section, collection_name, resource_name in _COLLECTION_SPECS:
        params: dict[str, Any] | None = None
        if cluster_id is not None and section in {"workers", "gpus", "models"}:
            params = {"cluster_id": cluster_id}
        try:
            items = adapter.list_items_json(
                collection_name,
                resource_name=resource_name,
                params=params,
                paginate=True,
            )
        except APIError as exc:
            status_code = exc.details.get("status_code")
            if status_code not in _DEGRADABLE_STATUS_CODES:
                raise
            fetched[section] = None
            degraded_sections.append(section)
            errors.append(exc)
            warnings.append(
                render_issue(
                    code="status_section_unavailable",
                    message=(
                        f"Fleet status section '{section}' is unavailable "
                        f"(HTTP {status_code})."
                    ),
                    details={
                        "section": section,
                        "collection": collection_name,
                        "status_code": status_code,
                    },
                )
            )
            continue

        succeeded += 1
        if section == "clusters" and cluster_id is not None:
            items = [
                item
                for item in items
                if int_or_none(get_field(item, "id"), coerce=True) == cluster_id
            ]
            if not items:
                raise ValidationError(
                    f"Cluster {cluster_id} was not found.",
                    details={"cluster_id": cluster_id, "reason": "cluster_not_found"},
                )
        elif section in {"workers", "gpus", "models"}:
            items = _filter_by_cluster(items, cluster_id)
        fetched[section] = items

    if succeeded == 0:
        primary = errors[0]
        raise APIError(
            primary.message,
            code=primary.code,
            details={**primary.details, "failed_sections": degraded_sections},
        )

    workers_summary, workers_by_cluster, worker_attention = _summarize_workers(
        fetched.get("workers")
    )
    gpus_summary, gpus_by_cluster = _summarize_gpus(fetched.get("gpus"))
    models_summary, models_by_cluster, model_attention = _summarize_models(
        fetched.get("models")
    )
    routes_summary, route_attention = _summarize_routes(
        fetched.get("routes"), cluster_id=cluster_id
    )
    clusters_summary, cluster_attention = _summarize_clusters(
        fetched.get("clusters"),
        workers_observed=workers_summary["observed"],
        workers_by_cluster=workers_by_cluster,
        gpus_observed=gpus_summary["observed"],
        gpus_by_cluster=gpus_by_cluster,
        models_observed=models_summary["observed"],
        models_by_cluster=models_by_cluster,
    )

    attention = [
        *cluster_attention,
        *worker_attention,
        *model_attention,
        *([] if cluster_id is not None else route_attention),
    ]
    healthy = (
        not degraded_sections
        and clusters_summary["not_ready"] == 0
        and workers_summary["unhealthy"] == 0
        and workers_summary["unreachable"] == 0
        and models_summary["not_ready"] == 0
        and (cluster_id is not None or routes_summary["not_ready"] == 0)
    )

    return {
        "identity": identity,
        "filters": {"cluster_id": cluster_id},
        "healthy": healthy,
        "clusters": clusters_summary,
        "workers": workers_summary,
        "gpus": gpus_summary,
        "models": models_summary,
        "routes": routes_summary,
        "degraded_sections": degraded_sections,
        "attention": attention,
    }, warnings
