"""Shared write workflow; resource modules still own payload rules."""

from __future__ import annotations

import shlex
from collections.abc import Callable
from typing import Any, Literal

from ..clients.gpustack_adapter import GPUStackAdapter
from ..core.control_input import confirm_change
from ..core.errors import APIError, CLIError
from ..core.read_deadline import (
    ReadDeadlineExpired,
    bounded_read,
    validate_read_deadline_runtime,
)
from ..core.redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)


def _redact_evidence(value: Any) -> Any:
    return scrub_inline_secrets(
        redact_url_credentials(redact_sensitive_fields(value), preserve_locations=True)
    )


def write_outcome(
    error: BaseException,
) -> Literal["not_sent", "failed", "unknown", "succeeded"]:
    status = error.details.get("status_code") if isinstance(error, CLIError) else None
    if type(status) is int and 400 <= status < 500 and status != 408:
        return "failed"
    if isinstance(error, CLIError):
        outcome = error.details.get("request_outcome")
        if outcome in {"not_sent", "failed", "unknown", "succeeded"}:
            return outcome
    if getattr(error, "_gpustack_write_submitted", None) is False:
        return "not_sent"
    return "unknown"


def write_error(error: BaseException) -> APIError:
    outcome = write_outcome(error)
    if outcome == "failed":
        message = "GPUStack rejected the write request."
        code = error.code if isinstance(error, CLIError) else "api_error"
    elif outcome == "not_sent":
        message = "Write was not submitted to the transport."
        code = "write_not_sent"
    elif outcome == "succeeded":
        message = "Write succeeded but observation failed."
        code = "write_observation_failed"
    else:
        message = (
            "Write outcome is unknown; observe the original target before any retry."
        )
        code = "write_outcome_unknown"
    details = {"request_outcome": outcome}
    if isinstance(error, CLIError) and "status_code" in error.details:
        details["status_code"] = error.details["status_code"]
    return APIError(message, code=code, details=details)


def run_creation(
    *,
    operation: str,
    intent: dict[str, Any],
    context: dict[str, Any],
    write: Callable[[], Any],
    identify: Callable[[Any], dict[str, Any]],
    observe: Callable[[int], dict[str, Any]],
    verify: Callable[[dict[str, Any], dict[str, Any]], bool],
    preflight: Callable[[], None] | None = None,
    observations: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Submit once; response identity, not a name search, binds the readback."""
    evidence = {
        "operation": operation,
        "context": _redact_evidence(context),
        "intent": _redact_evidence(intent),
        "id": None,
        "phase": "preflight",
        "request_outcome": "not_sent",
        "observation": {"status": "not_requested"},
    }
    if observations is not None:
        evidence["completed_observations"] = observations
    try:
        validate_read_deadline_runtime()
        if preflight is not None:
            bounded_read(10.0, preflight)
    except (Exception, KeyboardInterrupt, ReadDeadlineExpired) as exc:
        if isinstance(exc, ReadDeadlineExpired):
            error: CLIError = APIError(
                "Creation preflight exceeded its budget.",
                details={"reason": "observation_timeout"},
            )
        elif isinstance(exc, CLIError):
            error = exc
        else:
            error = APIError(
                "Creation preflight failed before any write was submitted.",
                code="write_not_sent",
                details={"reason": "preflight_failed"},
            )
        error.details.update(phase="preflight", request_outcome="not_sent")
        error.data = _redact_evidence(evidence)
        raise error from None

    evidence.update(phase="write", request_outcome="not_sent")
    try:
        response = write()
    except (Exception, KeyboardInterrupt) as exc:
        error = write_error(exc)
        evidence["request_outcome"] = error.details["request_outcome"]
        error.details["phase"] = "write"
        error.data = _redact_evidence(evidence)
        raise error from None

    # These create endpoints return 2xx only after committing. Decoding the
    # response and proving the postcondition are separate from that acceptance.
    evidence.update(phase="observe", request_outcome="succeeded")
    evidence["observation"] = {"status": "incomplete"}
    try:
        created = identify(response.json())
        item_id = created.get("id")
        if type(item_id) is not int or item_id <= 0:
            raise ValueError("creation response has no reliable identity")
        evidence["id"] = item_id
        evidence["resource"] = _redact_evidence(created)
        observed = bounded_read(10.0, lambda: observe(item_id))
        evidence["observed_resource"] = _redact_evidence(observed)
        if (
            type(observed.get("id")) is not int
            or observed["id"] != item_id
            or not verify(observed, created)
        ):
            evidence["observation"] = {"status": "mismatched"}
            raise ValueError("readback did not match creation intent")
    except (Exception, KeyboardInterrupt, ReadDeadlineExpired) as exc:
        error = APIError(
            "Creation was accepted but could not be verified; do not resubmit.",
            code="write_observation_failed",
            details={
                "phase": "observe",
                "request_outcome": "succeeded",
                "id": evidence["id"],
                "reason": "observation_timeout"
                if isinstance(exc, ReadDeadlineExpired)
                else "creation_unverified",
            },
        )
        if isinstance(exc, CLIError):
            for key in ("status_code", "page"):
                if key in exc.details:
                    error.details[key] = exc.details[key]
        error.data = _redact_evidence(evidence)
        raise error from None
    evidence.update(
        phase="complete",
        resource=_redact_evidence(observed),
        observation={"status": "verified"},
    )
    return _redact_evidence(evidence)


def observe_deleted(
    adapter: GPUStackAdapter, *, resource: str, item_id: int
) -> dict[str, Any]:
    """Observe the original address only; 404 is absence, not cascade evidence."""
    try:
        adapter.request("GET", f"/v2/{resource}/{item_id}")
    except APIError as exc:
        if exc.details.get("status_code") != 404:
            raise
        return {"id": item_id, "deleted": True}
    return {"id": item_id, "deleted": False}


def run_write(
    *,
    yes: bool,
    url: str,
    operation: str,
    resource: str,
    item_id: int,
    changes: dict[str, Any],
    write: Callable[[], Any],
    observe: Callable[[], Any] | None = None,
    verify: Callable[[Any], bool] | None = None,
    before_write: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Confirm once, issue one write, then optionally verify the result."""

    confirm_change(yes=yes, url=url, operation=operation, changes=changes)
    if before_write is not None:
        before_write()
    write_succeeded = False
    try:
        written = write()
        write_succeeded = True
        if observe is None:
            return {
                "operation": operation,
                "phase": "written",
                "request_outcome": "succeeded",
                "resource": written,
                "observation": {"status": "not_requested"},
            }
        observed = observe()
        if verify is not None and not verify(observed):
            raise ValueError("readback did not match requested change")
    except (Exception, KeyboardInterrupt) as exc:
        if write_succeeded:
            error = APIError(
                "Write succeeded but observation failed.",
                code="write_observation_failed",
                details={"request_outcome": "succeeded"},
            )
            if isinstance(exc, CLIError) and "status_code" in exc.details:
                error.details["status_code"] = exc.details["status_code"]
        else:
            error = write_error(exc)
        error.details.update(
            url=url,
            resource=resource,
            id=item_id,
            phase="observe" if write_succeeded else "write",
            recovery_command=_recovery_command(
                url=url, resource=resource, item_id=item_id
            ),
        )
        error.data = dict(error.details)
        raise error from None
    return {
        "operation": operation,
        "phase": "written",
        "request_outcome": "succeeded",
        "resource": observed,
        "observation": {"status": "verified"},
    }


def run_delete(
    *,
    resource: str,
    item_id: int,
    write: Callable[[], Any],
    observe: Callable[[], dict],
    observed_before: dict | None = None,
    before_write: Callable[[], None] | None = None,
    allow_pending_cleanup: bool = False,
) -> dict[str, Any]:
    """Submit once and check visibility; absence proves neither cascade nor freed capacity."""
    observed_visibility = "unknown"
    observed_result: dict[str, Any] = {}
    before_write_failed = False

    def observe_once():
        nonlocal observed_visibility, observed_result
        result = observe()
        observed_result = result
        if result.get("deleted") is True:
            observed_visibility = "not_visible"
        elif allow_pending_cleanup and result.get("cleanup_pending") is True:
            observed_visibility = "deletion_pending"
        elif result.get("deleted") is False:
            observed_visibility = "visible"
        return result

    def run_before_write() -> None:
        nonlocal before_write_failed
        if before_write is None:
            return
        try:
            before_write()
        except BaseException:
            before_write_failed = True
            raise

    try:
        run_write(
            yes=True,
            url="",
            operation=f"{resource} delete",
            resource=resource,
            item_id=item_id,
            changes={"id": item_id},
            write=write,
            observe=observe_once,
            verify=lambda result: (
                result.get("deleted") is True
                or (allow_pending_cleanup and result.get("cleanup_pending") is True)
            ),
            before_write=run_before_write if before_write is not None else None,
        )
    except CLIError as error:
        if before_write_failed:
            error.details.setdefault("phase", "preflight")
            error.details.setdefault("request_outcome", "not_sent")
        report = dict(error.details)
        report.update(resource=resource, id=item_id, deleted=None)
        report["verification"] = {
            "resource": observed_visibility,
            "scope": "current_context",
            "runtime": "not_checked",
            "capacity_released": "not_checked",
        }
        report.setdefault(
            "recovery_command",
            _recovery_command(url="", resource=resource, item_id=item_id),
        )
        report["recovery_note"] = (
            "Observe the original resource in the same server and credential context; never replay an unknown deletion. Visibility does not prove cascade completion."
        )
        if observed_before is not None:
            report["observed_before"] = observed_before
        error.data = report
        raise
    if allow_pending_cleanup and observed_result.get("cleanup_pending") is True:
        return {
            "id": item_id,
            "deleted": False,
            "cleanup_pending": True,
            "deleted_at": observed_result.get("deleted_at"),
            "phase": "cleanup_pending",
            "request_outcome": "succeeded",
            "verification": {
                "resource": "deletion_pending",
                "scope": "current_context",
                "runtime": "not_checked",
                "capacity_released": "not_checked",
            },
        }
    return {
        "id": item_id,
        "deleted": True,
        "phase": "complete",
        "request_outcome": "succeeded",
        "verification": {
            "resource": "not_visible",
            "scope": "current_context",
            "runtime": "not_checked",
            "capacity_released": "not_checked",
        },
    }


def _recovery_command(*, url: str, resource: str, item_id: int) -> str:
    """Return a command that exists in the public CLI for the resource."""

    prefix = f"GPUSTACK_URL={shlex.quote(url)} " if url else ""
    if resource == "models":
        command = f"gpustackctl models status --id {item_id} --output json"
    else:
        command = f"gpustackctl {resource} get --id {item_id} --output json"
    return prefix + command
