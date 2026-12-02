"""Read-only model log selection, bounded retrieval, and file download."""

from __future__ import annotations

from typing import Any

from ..clients.gpustack_adapter import GPUStackAdapter, adapt_client
from ..core.control_input import validate_log_tail
from ..core.errors import (
    APIError,
    DependencyError,
    UserActionRequiredError,
    ValidationError,
)
from ..core.file_input import reserve_private_file
from ..core.issues import render_issue
from ..core.redaction import (
    public_text_or_none,
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
    scrub_log_text,
)
from ..core.value_utils import (
    get_field,
    header_value,
    int_or_none,
    jsonable,
    string_or_none,
)
from ..runtime.runtime_evidence import analyze_runtime_evidence
from .model_observation import (
    LOG_FAILURE_STATES,
    ModelObservation,
    ModelSelector,
    as_list,
    build_observation_contract,
    derive_lifecycle_state,
    group_route_targets,
    normalize_instance,
    normalize_instance_identity,
    normalize_model_identity,
    observe_model,
    parse_timestamp,
    required_int,
    state,
    stringify,
)

DEFAULT_LOG_DOWNLOAD_MAX_BYTES = 104_857_600


DEFAULT_LOG_RESPONSE_MAX_BYTES = 10 * 1024 * 1024


DEFAULT_LOG_RANGE_LIMIT = 1000


MAX_LOG_RANGE_LIMIT = 10_000


LOG_ABNORMAL_STATE_PRIORITY = {
    "error": 0,
    "unreachable": 1,
    "downloading": 2,
    "starting": 3,
    "initializing": 4,
    "analyzing": 5,
    "scheduled": 6,
    "pending": 7,
    "running": 8,
}


def validate_log_range_options(
    *,
    offset: int | None,
    limit: int | None,
    tail: int | None = None,
    follow: bool = False,
) -> tuple[int | None, int | None, int]:
    """Validate and normalize --offset/--limit against --tail and --follow."""

    if (offset is not None or limit is not None) and (follow or tail is not None):
        raise ValidationError(
            "--offset and --limit cannot be combined with --tail or --follow.",
            details={
                "reason": "conflicting_log_range_options",
                "offset": offset,
                "limit": limit,
                "tail": tail,
                "follow": follow,
            },
        )
    if offset is None:
        if limit is not None:
            raise ValidationError(
                "--limit requires --offset.",
                details={"reason": "limit_requires_offset", "limit": limit},
            )
        effective_tail = 200 if tail is None else tail
        validate_log_tail(effective_tail)
        return None, None, effective_tail
    if type(offset) is not int or offset < 0:
        raise ValidationError(
            "Log offset must be a non-negative integer.",
            details={"reason": "invalid_log_offset", "offset": offset},
        )
    effective_limit = DEFAULT_LOG_RANGE_LIMIT if limit is None else limit
    if (
        type(effective_limit) is not int
        or not 1 <= effective_limit <= MAX_LOG_RANGE_LIMIT
    ):
        raise ValidationError(
            f"Log limit must be an integer between 1 and {MAX_LOG_RANGE_LIMIT}.",
            details={"reason": "invalid_log_limit", "limit": effective_limit},
        )
    return offset, effective_limit, -1


def validate_log_source_options(
    *,
    source: str | None,
    container_name: str | None,
    previous: bool = False,
) -> str | None:
    """Normalize and validate --source against mutually exclusive log options."""

    normalized_source = string_or_none(source)
    if source is not None and normalized_source is None:
        raise ValidationError(
            "--source cannot be empty.",
            details={"reason": "invalid_log_source"},
        )
    if normalized_source is not None and (container_name is not None or previous):
        raise ValidationError(
            "--source cannot be combined with --container or --previous.",
            details={
                "reason": "conflicting_log_source_options",
                "source": normalized_source,
            },
        )
    return normalized_source


def validate_log_download_options(
    *,
    download_to: str | None,
    source: str | None,
    worker_id: int | None,
    container_name: str | None,
    previous: bool = False,
    follow: bool = False,
    grep: str | None = None,
    grep_context: int = 0,
    offset: int | None = None,
    limit: int | None = None,
    tail: int | None = None,
) -> tuple[str | None, str | None]:
    """Validate --download-to preflight rules before opening files or sending requests."""

    normalized_source = string_or_none(source)
    if source is not None and normalized_source is None:
        raise ValidationError(
            "--source cannot be empty.",
            details={"reason": "invalid_log_source"},
        )
    if download_to is None:
        normalized_source = validate_log_source_options(
            source=source,
            container_name=container_name,
            previous=previous,
        )
        validate_log_range_options(
            offset=offset,
            limit=limit,
            tail=tail,
            follow=follow,
        )
        return None, normalized_source
    normalized_path = string_or_none(download_to)
    if normalized_path is None:
        raise ValidationError(
            "--download-to cannot be empty.",
            details={"reason": "invalid_log_download_path"},
        )
    if (
        follow
        or grep is not None
        or bool(grep_context)
        or previous
        or container_name is not None
        or offset is not None
        or limit is not None
    ):
        raise ValidationError(
            "--download-to cannot be combined with --follow, --grep, --grep-context, --previous, --container, --offset, or --limit.",
            details={"reason": "conflicting_log_download_options"},
        )
    if worker_id is not None and normalized_source is None:
        raise ValidationError(
            "Specify --source when --worker-id is used with --download-to.",
            details={"reason": "source_required_for_worker_download"},
        )
    return normalized_path, normalized_source


def get_model_logs(
    client: Any,
    *,
    selector: ModelSelector,
    instance_id: int | None = None,
    worker_id: int | None = None,
    container_name: str | None = None,
    source: str | None = None,
    tail: int | None = None,
    offset: int | None = None,
    limit: int | None = None,
    previous: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fetch logs for the best matching model instance in one observation."""

    validate_log_range_options(offset=offset, limit=limit, tail=tail)
    normalized_source = validate_log_source_options(
        source=source,
        container_name=container_name,
        previous=previous,
    )

    observation, warnings = observe_model(
        client,
        selector=selector,
        include_route_targets=False,
    )
    if not observation.instances:
        raise ValidationError(
            "The selected model does not have any model instances yet.",
            details={
                "model_id": observation.model_id,
                "model_name": public_text_or_none(
                    get_field(observation.model, "name"), preserve_url_locations=False
                ),
            },
        )

    return collect_model_log_evidence(
        client,
        observation,
        instance_id=instance_id,
        worker_id=worker_id,
        container_name=container_name,
        source=normalized_source,
        tail=tail,
        offset=offset,
        limit=limit,
        previous=previous,
        warnings=warnings,
    )


def _log_truncation_warning(
    *,
    line_count: int,
    effective_offset: int | None,
    effective_limit: int | None,
    effective_tail: int,
    log_window: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if effective_offset is None:
        if effective_tail != -1 and line_count >= effective_tail:
            return {
                "code": "log_sample_may_be_truncated",
                "message": (
                    f"The sample returned {line_count} lines, at or above --tail {effective_tail}; "
                    "earlier lines may be omitted. Use a larger --tail or -1 for the whole log."
                ),
            }
        return None

    if log_window is not None and log_window.get("has_more") is True:
        win_offset = log_window["offset"]
        win_count = log_window["line_count"]
        total_lines = log_window["total_lines"]
        next_offset = win_offset + win_count
        return {
            "code": "log_sample_may_be_truncated",
            "message": (
                f"Returned {win_count} of {total_lines} total lines from offset {win_offset}; "
                f"pass --offset {next_offset} to read subsequent lines."
            ),
        }
    if log_window is not None and log_window.get("has_more") is False:
        return None
    if effective_limit is not None and line_count >= effective_limit:
        next_offset = effective_offset + line_count
        return {
            "code": "log_sample_may_be_truncated",
            "message": (
                f"The range returned {line_count} lines, at or above --limit {effective_limit}, "
                "and log window headers were unavailable; later lines may remain. "
                f"Pass --offset {next_offset} to continue."
            ),
        }
    return None


def collect_model_log_evidence(
    client: Any,
    observation: ModelObservation,
    *,
    instance_id: int | None = None,
    worker_id: int | None = None,
    container_name: str | None = None,
    source: str | None = None,
    tail: int | None = None,
    offset: int | None = None,
    limit: int | None = None,
    previous: bool = False,
    warnings: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Collect bounded log evidence from an existing observation snapshot."""

    effective_offset, effective_limit, effective_tail = validate_log_range_options(
        offset=offset, limit=limit, tail=tail
    )
    normalized_source = validate_log_source_options(
        source=source,
        container_name=container_name,
        previous=previous,
    )
    if not observation.instances:
        raise ValidationError(
            "The selected model does not have any model instances yet.",
            details={
                "model_id": observation.model_id,
                "model_name": public_text_or_none(
                    get_field(observation.model, "name"), preserve_url_locations=False
                ),
            },
        )

    selected_instance, selection_reason, log_options, log_warnings = select_log_source(
        client,
        observation,
        instance_id=instance_id,
        worker_id=worker_id,
        container_name=container_name,
        previous=previous,
    )
    effective_worker_id = resolve_log_worker_and_source(
        log_options,
        worker_id=worker_id,
        source=normalized_source,
    )
    collected_warnings = [*(warnings or []), *log_warnings]
    selected_instance_id = required_int(selected_instance, "id", "model instance")

    selected_instance_payload = normalize_instance(selected_instance)
    log_text, log_window = _fetch_logs_result(
        client,
        instance_id=selected_instance_id,
        worker_id=effective_worker_id,
        container_name=container_name,
        source=normalized_source,
        tail=None if effective_offset is not None else effective_tail,
        offset=effective_offset,
        limit=effective_limit,
        previous=previous,
    )
    result = {
        "model": normalize_model_identity(observation.model),
        "selected_instance": selected_instance_payload,
        "selection": {
            "reason": selection_reason,
            "reason_detail": selection_reason_detail(selection_reason),
            "requested_instance_id": instance_id,
            "basis": selection_basis(selected_instance),
        },
        "log_request": {
            "tail": None if effective_offset is not None else effective_tail,
            "offset": effective_offset,
            "limit": effective_limit,
            "previous": previous,
            "worker_id": effective_worker_id,
            "source": normalized_source,
            "container_name": container_name,
        },
        "log_window": log_window,
        "log_options": redact_log_options(log_options),
        "analysis": analyze_runtime_evidence(
            log_text=log_text,
            selected_instance=selected_instance_payload,
        ),
        "logs": {
            "text": log_text,
            "line_count": count_lines(log_text),
        },
        **build_observation_contract(
            observation.model,
            [normalize_instance(item) for item in observation.instances],
            group_route_targets(observation.route_targets),
            lifecycle_state=derive_lifecycle_state(
                observation.model,
                [normalize_instance(item) for item in observation.instances],
            ),
            route_targets_observed=observation.route_targets_observed,
        ),
    }
    truncation_warning = _log_truncation_warning(
        line_count=result["logs"]["line_count"],
        effective_offset=effective_offset,
        effective_limit=effective_limit,
        effective_tail=effective_tail,
        log_window=log_window,
    )
    if truncation_warning is not None:
        collected_warnings.append(truncation_warning)
    causes = result["analysis"].get("probable_causes", [])
    if causes:
        result["reason"] = causes[0]["code"]
        result["evidence"].extend(causes[0].get("evidence", []))
    return result, collected_warnings


def download_model_logs(
    client: Any,
    *,
    selector: ModelSelector,
    download_to: str,
    instance_id: int | None = None,
    worker_id: int | None = None,
    source: str | None = None,
    container_name: str | None = None,
    previous: bool = False,
    grep: str | None = None,
    grep_context: int = 0,
    follow: bool = False,
    max_bytes: int = DEFAULT_LOG_DOWNLOAD_MAX_BYTES,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Download full current logs or an instance log archive to a private local file."""

    normalized_path, normalized_source = validate_log_download_options(
        download_to=download_to,
        source=source,
        worker_id=worker_id,
        container_name=container_name,
        previous=previous,
        follow=follow,
        grep=grep,
        grep_context=grep_context,
    )
    if normalized_path is None:
        raise ValidationError(
            "--download-to cannot be empty.",
            details={"reason": "invalid_log_download_path"},
        )

    with reserve_private_file(
        normalized_path,
        mode="wb",
        create_parents=True,
        label="Log download",
        exists_reason="download_destination_exists",
        unavailable_reason="download_destination_unavailable",
        unsafe_reason="download_destination_unavailable",
        invalid_path_reason="invalid_log_download_path",
        reject_stdio=True,
        unlink_dest_on_abort=True,
    ) as reservation:
        dest = reservation.dest
        tmp_stream = reservation.stream
        observation, warnings = observe_model(
            client,
            selector=selector,
            include_route_targets=False,
        )
        if not observation.instances:
            raise ValidationError(
                "The selected model does not have any model instances yet.",
                details={
                    "model_id": observation.model_id,
                    "model_name": public_text_or_none(
                        get_field(observation.model, "name"),
                        preserve_url_locations=False,
                    ),
                },
            )
        selected_instance, selection_reason, log_options, log_warnings = (
            select_log_source(
                client,
                observation,
                instance_id=instance_id,
                worker_id=worker_id,
                container_name=None,
                previous=False,
            )
        )
        effective_worker_id = resolve_log_worker_and_source(
            log_options,
            worker_id=worker_id,
            source=normalized_source,
        )
        collected_warnings = [*warnings, *log_warnings]
        selected_instance_id = required_int(selected_instance, "id", "model instance")
        download_params: dict[str, Any] | None = None
        if normalized_source is not None:
            download_params = {"source": normalized_source}
            if effective_worker_id is not None:
                download_params["worker_id"] = effective_worker_id

        def write_chunk(chunk: bytes) -> None:
            try:
                tmp_stream.write(chunk)
            except OSError as exc:
                raise APIError(
                    "Failed to write the downloaded log file.",
                    code="log_download_write_failed",
                    details={
                        "reason": "log_download_write_failed",
                        "path": str(dest),
                    },
                ) from exc

        download_info = adapt_client(client).download_instance_logs(
            selected_instance_id,
            write_chunk=write_chunk,
            params=download_params,
            max_bytes=max_bytes,
        )
        try:
            reservation.commit()
        except OSError as exc:
            raise APIError(
                "Failed to save the downloaded log file.",
                code="log_download_write_failed",
                details={"reason": "log_download_write_failed", "path": str(dest)},
            ) from exc

    normalized_instances = [normalize_instance(item) for item in observation.instances]
    selected_instance_payload = normalize_instance(selected_instance)
    result = {
        "model": normalize_model_identity(observation.model),
        "selected_instance": selected_instance_payload,
        "selection": {
            "reason": selection_reason,
            "reason_detail": selection_reason_detail(selection_reason),
            "requested_instance_id": instance_id,
            "basis": selection_basis(selected_instance),
        },
        "log_request": {
            "tail": None,
            "offset": None,
            "limit": None,
            "previous": False,
            "worker_id": effective_worker_id,
            "source": normalized_source,
            "container_name": None,
        },
        "log_options": redact_log_options(log_options),
        "download": {
            "saved_to": str(dest.absolute()),
            "bytes_written": download_info["bytes_written"],
            "content_type": download_info["content_type"],
            "archive_format": download_info["archive_format"],
        },
        "analysis": None,
        "logs": None,
        **build_observation_contract(
            observation.model,
            normalized_instances,
            group_route_targets(observation.route_targets),
            lifecycle_state=derive_lifecycle_state(
                observation.model,
                normalized_instances,
            ),
            route_targets_observed=observation.route_targets_observed,
        ),
    }
    return result, collected_warnings


def select_log_source(
    client: Any,
    observation: ModelObservation,
    *,
    instance_id: int | None,
    worker_id: int | None,
    container_name: str | None,
    previous: bool = False,
) -> tuple[Any, str, dict | None, list[dict]]:
    if not observation.instances:
        raise ValidationError(
            "The selected model does not have any model instances yet.",
            details={"model_id": observation.model_id},
        )
    selected_instance, selection_reason = select_log_instance(
        observation.instances,
        instance_id=instance_id,
    )
    selected_instance_id = required_int(selected_instance, "id", "model instance")
    log_options, log_warnings = fetch_log_options(
        client,
        instance_id=selected_instance_id,
    )
    if worker_id is not None:
        validate_worker_selection(log_options, worker_id=worker_id)
    if container_name is not None:
        validate_container_selection(
            log_options,
            worker_id=worker_id,
            container_name=container_name,
            previous=previous,
        )

    return selected_instance, selection_reason, log_options, log_warnings


def select_log_instance(
    instances: list[Any],
    *,
    instance_id: int | None,
) -> tuple[Any, str]:
    if instance_id is not None:
        for item in instances:
            if int_or_none(get_field(item, "id"), coerce=True) == instance_id:
                return item, "explicit_instance_id"
        raise ValidationError(
            "The requested model instance was not found under the selected model.",
            details={"instance_id": instance_id},
        )

    if len(instances) == 1:
        return instances[0], "single_instance"

    failure_candidates = [
        item for item in instances if state(item) in LOG_FAILURE_STATES
    ]
    chosen = choose_unique_candidate(failure_candidates, "failed_instance")
    if chosen is not None:
        return chosen

    abnormal_candidates = [item for item in instances if state(item) != "running"]
    chosen = choose_unique_candidate(abnormal_candidates, "abnormal_instance")
    if chosen is not None:
        return chosen

    raise UserActionRequiredError(
        "Multiple running model instances are available; choose one with --instance-id.",
        details={
            "instances": [
                normalize_log_candidate(item)
                for item in sorted(instances, key=log_instance_rank)
            ],
            "selection_reason": "running_instances_are_equally_healthy",
        },
    )


def choose_unique_candidate(
    candidates: list[Any],
    reason: str,
) -> tuple[Any, str] | None:
    if not candidates:
        return None
    ranked = sorted(candidates, key=log_instance_rank)
    if len(ranked) == 1:
        return ranked[0], reason
    if log_instance_rank(ranked[0]) != log_instance_rank(ranked[1]):
        return ranked[0], reason
    raise UserActionRequiredError(
        "Multiple model instances are equally suitable for log inspection; choose one with --instance-id.",
        details={
            "instances": [normalize_log_candidate(item) for item in ranked],
            "selection_reason": reason,
        },
    )


def log_instance_rank(item: Any) -> tuple[int, float, int, int]:
    updated_at = parse_timestamp(get_field(item, "updated_at"))
    restart_count = int_or_none(get_field(item, "restart_count"), coerce=True) or 0
    has_state_message = (
        1
        if string_or_none(
            get_field(item, "state_message"), coerce=True, allow_enum=True
        )
        else 0
    )
    return (
        LOG_ABNORMAL_STATE_PRIORITY.get(state(item), 99),
        -updated_at.timestamp() if updated_at is not None else 0.0,
        -restart_count,
        -has_state_message,
    )


def selection_reason_detail(reason: str) -> str:
    if reason == "explicit_instance_id":
        return "Used the explicitly requested model instance."
    if reason == "single_instance":
        return "Only one model instance is available."
    if reason == "failed_instance":
        return "Selected the highest-priority failed instance."
    if reason == "abnormal_instance":
        return "Selected the highest-priority abnormal non-running instance."
    return "Selected the best matching model instance."


def selection_basis(item: Any) -> dict[str, Any]:
    return {
        "state": state(item),
        "updated_at": stringify(get_field(item, "updated_at")),
        "restart_count": int_or_none(get_field(item, "restart_count"), coerce=True)
        or 0,
        "has_state_message": bool(
            string_or_none(
                get_field(item, "state_message"), coerce=True, allow_enum=True
            )
        ),
    }


def normalize_log_candidate(item: Any) -> dict[str, Any]:
    payload = normalize_instance_identity(item)
    payload["selection_basis"] = selection_basis(item)
    return payload


def redact_log_options(log_options: Any) -> Any:
    """Redact sensitive fields, credentialed URLs, and inline secrets from log options."""
    if log_options is None:
        return None
    cleaned = redact_sensitive_fields(jsonable(log_options))
    cleaned = redact_url_credentials(cleaned, preserve_locations=True)
    return scrub_inline_secrets(cleaned, preserve_url_locations=True)


def fetch_log_options(
    client: Any,
    *,
    instance_id: int,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    try:
        return adapt_client(client).get_json(
            f"/model-instances/{instance_id}/log-options"
        ), []
    except DependencyError:
        return None, [
            render_issue(
                "log_options_unavailable",
                "GPUStack client does not expose http_client; log option metadata is omitted.",
            )
        ]
    except APIError as exc:
        details = exc.details if isinstance(exc.details, dict) else {}
        if details.get("status_code") == 404:
            return None, [
                render_issue(
                    "log_options_endpoint_unavailable",
                    "Current GPUStack service does not expose model instance log-options; continuing with direct log fetch.",
                    details={
                        "path": details.get("path"),
                        "status_code": details.get("status_code"),
                    },
                )
            ]
        return None, [
            render_issue(
                "log_options_lookup_failed",
                "Failed to fetch model instance log options; continuing with direct log fetch.",
                details={
                    "reason": scrub_log_text(str(exc), preserve_url_locations=True)
                },
            )
        ]


def validate_worker_selection(
    log_options: dict[str, Any] | None, *, worker_id: int
) -> None:
    if not log_options:
        return
    workers = as_list(log_options.get("workers"))
    worker_ids = {
        item.get("worker_id")
        for item in workers
        if isinstance(item, dict) and item.get("worker_id") is not None
    }
    if worker_id not in worker_ids:
        raise ValidationError(
            "The requested worker_id is not valid for the selected model instance.",
            details={
                "worker_id": worker_id,
                "available_worker_ids": sorted(worker_ids),
            },
        )


def resolve_log_worker_and_source(
    log_options: dict[str, Any] | None,
    *,
    worker_id: int | None,
    source: str | None,
) -> int | None:
    """Resolve and validate the target worker_id for an optional log source."""

    normalized_source = string_or_none(source)
    if source is not None and normalized_source is None:
        raise ValidationError(
            "--source cannot be empty.",
            details={"reason": "invalid_log_source"},
        )
    if normalized_source is None:
        return worker_id

    if worker_id is not None:
        validate_worker_selection(log_options, worker_id=worker_id)
        if not log_options:
            return worker_id
        workers = as_list(log_options.get("workers"))
        worker_entry = next(
            (
                item
                for item in workers
                if isinstance(item, dict) and item.get("worker_id") == worker_id
            ),
            None,
        )
        if worker_entry is not None:
            worker_sources = [
                src
                for restart in as_list(worker_entry.get("restarts"))
                if isinstance(restart, dict)
                for src in as_list(restart.get("sources"))
                if isinstance(src, dict)
            ]
            if worker_sources:
                matching = [
                    src for src in worker_sources if src.get("id") == normalized_source
                ]
                if not matching:
                    raise ValidationError(
                        "The requested log source is not valid for the selected worker.",
                        details={
                            "reason": "invalid_log_source",
                            "source": normalized_source,
                            "worker_id": worker_id,
                            "available_sources": [
                                src.get("id")
                                for src in worker_sources
                                if src.get("id") is not None
                            ],
                        },
                    )
                if all(src.get("available") is False for src in matching):
                    raise ValidationError(
                        "The requested log source is currently unavailable.",
                        details={
                            "reason": "log_source_unavailable",
                            "source": normalized_source,
                            "worker_id": worker_id,
                        },
                    )
        return worker_id

    if log_options is None:
        raise ValidationError(
            "Specify --worker-id with --source when model instance log-options are unavailable.",
            details={
                "reason": "worker_id_required_for_source",
                "source": normalized_source,
            },
        )

    matched_by_worker: dict[int, list[dict[str, Any]]] = {}
    available_sources: list[str] = []
    for worker in as_list(log_options.get("workers")):
        if not isinstance(worker, dict):
            continue
        candidate_worker_id = int_or_none(worker.get("worker_id"), coerce=True)
        for restart in as_list(worker.get("restarts")):
            if not isinstance(restart, dict):
                continue
            for src in as_list(restart.get("sources")):
                if not isinstance(src, dict):
                    continue
                src_id = src.get("id")
                if isinstance(src_id, str) and src_id not in available_sources:
                    available_sources.append(src_id)
                if src_id == normalized_source and candidate_worker_id is not None:
                    matched_by_worker.setdefault(candidate_worker_id, []).append(src)

    if not matched_by_worker:
        raise ValidationError(
            "The requested log source was not found in model instance log-options.",
            details={
                "reason": "invalid_log_source",
                "source": normalized_source,
                "available_sources": available_sources,
            },
        )
    if len(matched_by_worker) > 1:
        raise ValidationError(
            "Multiple workers expose this log source; specify --worker-id.",
            details={
                "reason": "log_source_worker_ambiguous",
                "source": normalized_source,
                "matching_worker_ids": sorted(matched_by_worker),
            },
        )
    matched_worker_id, matched_sources = next(iter(matched_by_worker.items()))
    if all(src.get("available") is False for src in matched_sources):
        raise ValidationError(
            "The requested log source is currently unavailable.",
            details={
                "reason": "log_source_unavailable",
                "source": normalized_source,
                "worker_id": matched_worker_id,
            },
        )
    return matched_worker_id


def validate_container_selection(
    log_options: dict[str, Any] | None,
    *,
    worker_id: int | None,
    container_name: str,
    previous: bool,
) -> None:
    if not log_options:
        return
    workers = as_list(log_options.get("workers"))
    if not workers:
        return
    target_worker_id = worker_id or log_options.get("main_worker_id")
    for worker in workers:
        if not isinstance(worker, dict) or worker.get("worker_id") != target_worker_id:
            continue
        restarts = as_list(worker.get("restarts"))
        matched_restart = None
        for restart in restarts:
            if isinstance(restart, dict) and bool(restart.get("previous")) == previous:
                matched_restart = restart
                break
        if matched_restart is None and restarts:
            matched_restart = restarts[0]
        if matched_restart is None:
            return
        containers = as_list(matched_restart.get("containers"))
        if container_name not in containers:
            raise ValidationError(
                "The requested container name is not valid for the selected model instance worker.",
                details={
                    "container_name": container_name,
                    "worker_id": target_worker_id,
                    "available_containers": containers,
                },
            )
        return


def _parse_log_int_header(headers: Any, name: str) -> int | None:
    raw = header_value(headers, name)
    if raw is None:
        return None
    text = raw.strip()
    if not text or not text.isascii() or not text.isdigit():
        return None
    return int(text)


def _parse_log_window_headers(headers: Any) -> dict[str, Any] | None:
    """Parse optional worker X-Log-* window headers without failing on bad values."""

    offset = _parse_log_int_header(headers, "X-Log-Offset")
    line_count = _parse_log_int_header(headers, "X-Log-Line-Count")
    total_lines = _parse_log_int_header(headers, "X-Log-Total-Lines")
    total_bytes = _parse_log_int_header(headers, "X-Log-Total-Bytes")
    if (
        offset is None
        and line_count is None
        and total_lines is None
        and total_bytes is None
    ):
        return None
    has_more: bool | None = None
    if offset is not None and line_count is not None and total_lines is not None:
        has_more = (offset + line_count) < total_lines
    return {
        "offset": offset,
        "line_count": line_count,
        "total_lines": total_lines,
        "total_bytes": total_bytes,
        "has_more": has_more,
    }


def _build_log_fetch_params(
    *,
    worker_id: int | None,
    container_name: str | None,
    tail: int | None,
    offset: int | None,
    limit: int | None,
    previous: bool,
    source: str | None,
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if offset is not None:
        params["offset"] = offset
        params["limit"] = DEFAULT_LOG_RANGE_LIMIT if limit is None else limit
    else:
        params["tail"] = 200 if tail is None else tail
    if source is not None:
        params["source"] = source
        if worker_id is not None:
            params["worker_id"] = worker_id
        return params
    params["previous"] = str(previous).lower()
    if worker_id is not None:
        params["worker_id"] = worker_id
    if container_name is not None:
        params["container_name"] = container_name
    return params


def _log_response_too_large_error(
    *,
    path: str,
    max_bytes: int,
    extra: dict[str, Any],
) -> APIError:
    return APIError(
        "Model instance log response exceeds the size limit.",
        code="log_response_too_large",
        details={
            "path": path,
            "max_bytes": max_bytes,
            "reason": "log_response_too_large",
            **extra,
        },
    )


def _decode_bounded_log_response(
    response: Any,
    *,
    path: str,
    max_bytes: int,
) -> tuple[str, dict[str, Any] | None]:
    headers = getattr(response, "headers", None)
    content_encoding = (
        (header_value(headers, "Content-Encoding") or "identity").strip().lower()
    )
    if content_encoding not in {"", "identity"}:
        raise APIError(
            "Compressed responses are unsupported for bounded streaming.",
            code="log_download_encoding_unsupported",
            details={
                "path": path,
                "content_encoding": content_encoding,
                "reason": "log_download_encoding_unsupported",
            },
        )
    declared_length = _parse_log_int_header(headers, "Content-Length")
    if declared_length is not None and declared_length > max_bytes:
        raise _log_response_too_large_error(
            path=path,
            max_bytes=max_bytes,
            extra={"content_length": declared_length},
        )
    content = getattr(response, "content", None)
    if isinstance(content, (bytes, bytearray)):
        if len(content) > max_bytes:
            raise _log_response_too_large_error(
                path=path,
                max_bytes=max_bytes,
                extra={"bytes_read": len(content)},
            )
        text = bytes(content).decode("utf-8", errors="replace")
    else:
        raw_text = getattr(response, "text", None)
        text = raw_text if isinstance(raw_text, str) else str(raw_text or "")
        encoded_length = len(text.encode("utf-8", errors="replace"))
        if encoded_length > max_bytes:
            raise _log_response_too_large_error(
                path=path,
                max_bytes=max_bytes,
                extra={"bytes_read": encoded_length},
            )
    return text, _parse_log_window_headers(headers)


def _fetch_logs_result(
    client: Any,
    *,
    instance_id: int,
    worker_id: int | None,
    container_name: str | None,
    tail: int | None = 200,
    offset: int | None = None,
    limit: int | None = None,
    previous: bool = False,
    source: str | None = None,
    max_bytes: int = DEFAULT_LOG_RESPONSE_MAX_BYTES,
) -> tuple[str, dict[str, Any] | None]:
    params = _build_log_fetch_params(
        worker_id=worker_id,
        container_name=container_name,
        tail=tail,
        offset=offset,
        limit=limit,
        previous=previous,
        source=source,
    )
    path = f"/model-instances/{instance_id}/logs"
    adapter = adapt_client(client)

    use_stream_helper = callable(getattr(adapter, "stream_bounded_bytes", None)) and (
        not isinstance(adapter, GPUStackAdapter)
        or (
            type(adapter).request is GPUStackAdapter.request
            and "request" not in adapter.__dict__
        )
    )
    if use_stream_helper:
        raw_bytes, headers = adapter.stream_bounded_bytes(
            path,
            params=params,
            max_bytes=max_bytes,
            too_large_code="log_response_too_large",
            too_large_message="Model instance log response exceeds the size limit.",
        )
        return (
            scrub_log_text(raw_bytes.decode("utf-8", errors="replace")),
            _parse_log_window_headers(headers),
        )

    response = adapter.request("GET", path, params=params)
    text, window = _decode_bounded_log_response(
        response, path=path, max_bytes=max_bytes
    )
    return scrub_log_text(text), window


def fetch_logs(
    client: Any,
    *,
    instance_id: int,
    worker_id: int | None,
    container_name: str | None,
    tail: int | None = 200,
    previous: bool = False,
    source: str | None = None,
    offset: int | None = None,
    limit: int | None = None,
) -> str:
    text, _window = _fetch_logs_result(
        client,
        instance_id=instance_id,
        worker_id=worker_id,
        container_name=container_name,
        tail=tail,
        offset=offset,
        limit=limit,
        previous=previous,
        source=source,
    )
    return text


def count_lines(text: str) -> int:
    if not text:
        return 0
    return len(text.splitlines())
