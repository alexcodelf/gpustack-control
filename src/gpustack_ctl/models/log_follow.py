"""Follow one selected model instance without reselecting on reconnect."""

from __future__ import annotations

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import sleep
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.control_input import validate_log_tail
from ..core.errors import APIError, UserActionRequiredError, ValidationError
from ..core.log_scrubbing import log_fragments, scrub_log_fragments
from ..core.redaction import scrub_log_text
from ..core.value_utils import get_field
from ..output.event_stream import EventStream
from .model_logs import (
    resolve_log_worker_and_source,
    select_log_source,
    validate_log_source_options,
)
from .model_observation import (
    ModelSelector,
    build_observation_contract,
    normalize_instance,
    observe_model,
    required_int,
)


def follow_model_logs(
    client: Any,
    *,
    selector: ModelSelector,
    events: EventStream,
    instance_id: int | None,
    worker_id: int | None,
    container_name: str | None,
    tail: int,
    source: str | None = None,
    previous: bool = False,
) -> None:
    if previous:
        raise ValidationError(
            "--previous cannot be combined with --follow; GPUStack Server does not support live-following previous container logs.",
            details={"reason": "previous_follow_incompatible"},
        )
    validate_log_tail(tail)
    normalized_source = validate_log_source_options(
        source=source,
        container_name=container_name,
        previous=False,
    )
    observation, warnings = observe_model(
        client, selector=selector, include_route_targets=False
    )
    instance, reason, log_options, log_warnings = select_log_source(
        client,
        observation,
        instance_id=instance_id,
        worker_id=worker_id,
        container_name=container_name,
    )
    effective_worker_id = resolve_log_worker_and_source(
        log_options,
        worker_id=worker_id,
        source=normalized_source,
    )
    instance_id = required_int(instance, "id", "model instance")
    model_id = observation.model_id
    identity = build_observation_contract(
        observation.model,
        [normalize_instance(instance)],
        [],
        lifecycle_state="unknown",
        route_targets_observed=False,
    )["identity"]
    events.identity.update(identity)
    events.identity.update(instance_id=instance_id)
    if effective_worker_id is not None:
        events.identity["worker_id"] = effective_worker_id
    if container_name is not None:
        events.identity["container_name"] = container_name
    if normalized_source is not None:
        events.identity["source"] = normalized_source
    events.emit(
        "start",
        {
            "message": f"Following model {model_id}, instance {instance_id}; waiting for logs. Ctrl+C stops following.",
            "selection_reason": reason,
            "tail": tail,
        },
    )
    for warning in [*warnings, *log_warnings]:
        events.emit("warning", warning)
    if normalized_source is not None:
        params: dict[str, Any] = {
            "tail": tail,
            "source": normalized_source,
        }
        if effective_worker_id is not None:
            params["worker_id"] = effective_worker_id
    else:
        params = {"tail": tail, "previous": "false"}
        if effective_worker_id is not None:
            params["worker_id"] = effective_worker_id
        if container_name is not None:
            params["container_name"] = container_name
    adapter = adapt_client(client)
    attempts = 0
    while True:
        try:
            if attempts:
                current = _verify_instance(adapter, instance_id, model_id)
                previous_restarts = get_field(instance, "restart_count")
                restarts = get_field(current, "restart_count")
                if (
                    previous_restarts is not None
                    and restarts is not None
                    and previous_restarts != restarts
                ):
                    events.emit(
                        "warning",
                        {
                            "code": "log_instance_restarted",
                            "message": "The fixed instance restarted; log continuity is not guaranteed.",
                            "details": {"restart_count": restarts},
                        },
                    )
                instance = current
            with adapter.stream_logs(instance_id, params=params) as response:
                response.encoding = "utf-8"
                for text in scrub_log_fragments(
                    log_fragments(response), scrub_line=scrub_log_text
                ):
                    events.emit("log", {"text": text})
            # EOF may be caused by deletion, not completion of the deployment.
            _verify_instance(adapter, instance_id, model_id)
            events.emit("end", {"reason": "stream_ended", "exit_code": 0})
            return
        except APIError as exc:
            status = exc.details.get("status_code")
            if status == 404:
                _verify_instance(adapter, instance_id, model_id)
            if status in {405, 501}:
                raise UserActionRequiredError(
                    "GPUStack does not support continuous logs at this endpoint.",
                    details={
                        "reason": "log_follow_unsupported",
                        "suggested_commands": [
                            f"gpustackctl --pretty models logs --id {model_id} --instance-id {instance_id} --tail {tail}",
                        ],
                    },
                ) from exc
            retryable = exc.code == "remote_unavailable" or status in {
                408,
                429,
                500,
                502,
                503,
                504,
            }
            if not retryable or attempts >= 3:
                exc.details.update(
                    identity=events.identity, reconnect_attempts=attempts
                )
                raise
            delay = max(2**attempts, _retry_after(exc.details.get("retry_after")))
            if delay > 30:
                raise APIError(
                    "GPUStack requested a longer retry delay; retry the log command later.",
                    code=exc.code,
                    details={**exc.details, "retry_after_seconds": delay},
                ) from exc
            attempts += 1
            events.emit(
                "reconnecting",
                {
                    "attempt": attempts,
                    "max_attempts": 3,
                    "delay_seconds": delay,
                    "reason": exc.code,
                    "message": f"Reconnecting to instance {instance_id} in {delay:g}s ({attempts}/3).",
                },
            )
            events.emit(
                "warning",
                {
                    "code": "log_continuity_unknown",
                    "message": "The log API has no resume cursor; reconnected logs may contain gaps or duplicates.",
                    "details": {"instance_id": instance_id},
                },
            )
            sleep(delay)


def _verify_instance(adapter, instance_id: int, model_id: int) -> dict:
    try:
        instance = adapter.get_item_json(
            "model_instances", instance_id, resource_name="model instance"
        )
    except APIError as exc:
        if exc.code != "remote_not_found":
            raise
        raise UserActionRequiredError(
            "The followed instance no longer exists; select a new log source.",
            details={
                "reason": "log_instance_disappeared",
                "model_id": model_id,
                "instance_id": instance_id,
                "suggested_commands": [
                    f"gpustackctl models status --id {model_id}",
                    f"gpustackctl --pretty models logs --id {model_id} --follow",
                ],
            },
        ) from exc
    if get_field(instance, "model_id") != model_id:
        raise UserActionRequiredError(
            "The followed instance is no longer associated with the selected model.",
            details={
                "reason": "log_instance_identity_changed",
                "model_id": model_id,
                "instance_id": instance_id,
            },
        )
    return instance


def _retry_after(value: str | None) -> float:
    if not value:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=UTC)
            return max(0, (date - datetime.now(UTC)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 0
