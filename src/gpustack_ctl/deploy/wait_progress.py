"""Progress event helpers for deploy apply wait loops."""

from __future__ import annotations

from typing import Any

from ..core.redaction import (
    public_text_or_none,
)
from ..core.value_utils import (
    get_field,
    int_or_none,
    string_or_none,
)
from ..output.rendering import download_percentage
from ..runtime.runtime_evidence import phase_for_runtime_cause
from .readiness_observation import (
    instances_failed_without_restart,
    role_replica_counts,
)


def build_wait_progress_entry(
    *,
    attempt: int,
    elapsed_seconds: float,
    next_check_seconds: float | None,
    model: Any,
    expected_replicas: int,
    model_ready: bool,
    route_ready: bool | None,
    route_lookup_observed: bool,
    route_info: dict[str, Any],
    instances: list[Any] | None = None,
) -> dict[str, Any]:
    """Build one structured progress snapshot from a wait-loop observation."""

    ready_replicas = int_or_none(get_field(model, "ready_replicas"), coerce=True) or 0
    model_replicas = int_or_none(get_field(model, "replicas"), coerce=True)
    expected = (
        model_replicas
        if get_field(model, "roles") and type(model_replicas) is int
        else expected_replicas
    )
    role_counts = role_replica_counts(model)
    if role_counts is not None:
        ready_replicas, expected = role_counts
    model_state = string_or_none(
        get_field(model, "state"), coerce=True, allow_enum=True
    )
    download_progress = download_percentage(get_field(model, "download_progress"))
    phase = _phase_from_observation(
        model_state=model_state,
        download_progress=download_progress,
        model_ready=model_ready,
        route_ready=route_ready,
    )
    if instances_failed_without_restart(model, instances or []):
        phase = "blocked"
    if phase == "starting" and any(
        string_or_none(get_field(item, "state"), allow_enum=True) == "downloading"
        for item in instances or []
    ):
        phase = "downloading"
    entry: dict[str, Any] = {
        "identity": {
            key: value
            for key, value in {
                "model_id": get_field(model, "id"),
                "model_name": public_text_or_none(get_field(model, "name")),
                "cluster_id": get_field(model, "cluster_id"),
            }.items()
            if value is not None
        },
        "phase": phase,
        "message": _message_for_phase(phase),
        "attempt": attempt,
        "elapsed_seconds": round(max(0.0, elapsed_seconds), 3),
        "model_ready": model_ready,
        "route_ready": route_ready,
        "route_lookup_observed": route_lookup_observed,
        "ready_replicas": ready_replicas,
        "expected_replicas": expected,
        "route_ready_target_count": int_or_none(
            route_info.get("ready_target_count"), coerce=True
        ),
    }
    if model_replicas is not None:
        entry["replicas"] = model_replicas
    if model_state:
        entry["model_state"] = model_state
    if download_progress is not None:
        entry["download_progress"] = download_progress
    if next_check_seconds is not None:
        entry["next_check_seconds"] = round(max(0.0, next_check_seconds), 3)
    return entry


def build_diagnostics_progress_entries(
    *,
    diagnostics: dict[str, Any],
    attempt: int,
    elapsed_seconds: float,
) -> list[dict[str, Any]]:
    """Convert timeout diagnostics into final progress events."""

    entries: list[dict[str, Any]] = []
    diagnostic_entry = build_diagnostics_progress_entry(
        diagnostics=diagnostics,
        attempt=attempt,
        elapsed_seconds=elapsed_seconds,
    )
    if diagnostic_entry is not None:
        entries.append(diagnostic_entry)

    entries.append(
        {
            "phase": "timeout",
            "message": "Wait timeout elapsed before readiness was fully verified.",
            "attempt": attempt,
            "elapsed_seconds": round(max(0.0, elapsed_seconds), 3),
        }
    )
    return entries


def build_diagnostics_progress_entry(
    *,
    diagnostics: dict[str, Any],
    attempt: int,
    elapsed_seconds: float,
) -> dict[str, Any] | None:
    """Convert terminal runtime evidence into one progress event."""

    selected_instance = diagnostics.get("selected_instance")
    if not isinstance(selected_instance, dict):
        return None
    return _diagnostic_entry(
        phase=_phase_from_diagnostics(diagnostics, selected_instance),
        attempt=attempt,
        elapsed_seconds=elapsed_seconds,
        selected_instance=selected_instance,
        diagnostics=diagnostics,
    )


def _phase_from_observation(
    *,
    model_state: str | None,
    download_progress: float | None,
    model_ready: bool,
    route_ready: bool | None,
) -> str:
    normalized_state = (model_state or "").lower()
    if normalized_state in {"error", "failed", "unreachable"}:
        return "blocked"
    if model_ready and route_ready is True:
        return "ready"
    if normalized_state == "downloading" or (
        not model_ready and download_progress is not None and download_progress < 100
    ):
        return "downloading"
    if model_ready and route_ready is not True:
        return "runtime_readiness_not_reported"
    return "starting"


def _phase_from_diagnostics(
    diagnostics: dict[str, Any],
    selected_instance: dict[str, Any],
) -> str:
    cause_code = _first_cause_code(diagnostics)
    cause_phase = phase_for_runtime_cause(cause_code)
    if cause_phase is not None:
        return cause_phase
    state = (
        string_or_none(selected_instance.get("state"), coerce=True, allow_enum=True)
        or ""
    ).lower()
    if state == "downloading":
        return "downloading"
    if state in {"error", "failed", "unreachable"}:
        return "blocked"
    if state == "running":
        return "runtime_readiness_not_reported"
    return "starting"


def _diagnostic_entry(
    *,
    phase: str,
    attempt: int,
    elapsed_seconds: float,
    selected_instance: dict[str, Any],
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "phase": phase,
        "message": _message_for_phase(phase),
        "attempt": attempt,
        "elapsed_seconds": round(max(0.0, elapsed_seconds), 3),
    }
    state = string_or_none(selected_instance.get("state"), coerce=True, allow_enum=True)
    if state:
        entry["model_instance_state"] = state
    download_progress = download_percentage(selected_instance.get("download_progress"))
    if download_progress is not None:
        entry["download_progress"] = download_progress
    cause_code = _first_cause_code(diagnostics)
    if cause_code:
        entry["diagnostic_cause"] = cause_code
    return entry


def _first_cause_code(diagnostics: dict[str, Any]) -> str | None:
    analysis = diagnostics.get("analysis")
    if not isinstance(analysis, dict):
        return None
    causes = analysis.get("probable_causes")
    if not isinstance(causes, list):
        return None
    for cause in causes:
        if isinstance(cause, dict):
            code = string_or_none(cause.get("code"))
            if code:
                return code
    return None


def _message_for_phase(phase: str) -> str:
    if phase == "downloading":
        return "Model files are still downloading."
    if phase == "starting":
        return "Model runtime is starting."
    if phase == "runtime_readiness_not_reported":
        return "Runtime progress is visible, but readiness is not fully reported."
    if phase == "ready":
        return "Model and route readiness were verified."
    if phase == "blocked":
        return "Observed model state indicates readiness is blocked."
    return "Waiting for deployment readiness."
