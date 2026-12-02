"""Private CLI result files and the plan/receipt handoff shared by consumers."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from ..core.control_input import validate_apply_evidence
from ..core.errors import CLIError, ValidationError
from ..core.file_input import (
    MAX_RECORD_BYTES,
    PrivateFileReservation,
    overwrite_private_file_atomic,
    read_record_bytes,
    read_record_or_stdin_bytes,
    reserve_private_file,
)
from ..core.value_utils import strict_json_loads
from ..deploy.planner.contracts import compute_plan_hash, extract_plan_document
from ..output import render_error
from ..output.follow_up import attach_follow_up


@dataclass
class _ResultFile:
    stream: TextIO
    path: str
    temp_path: str | None = None
    replaced: bool = False
    evidence: dict = field(default_factory=dict)
    warnings: list[dict] = field(default_factory=list)
    _reservation: PrivateFileReservation | None = field(default=None, repr=False)

    def failure(self, reason: str) -> CLIError:
        return CLIError(
            code="result_file_write_failed",
            message="The command result could not be saved; preserve the returned evidence before any further operation.",
            details={
                "reason": reason,
                "report_available": bool(self.evidence),
                "result_file": self.path,
            },
            data=self.evidence,
            warnings=self.warnings,
        )

    def close(self) -> None:
        try:
            self.stream.close()
        except OSError as exc:
            raise self.failure("result_file_close_failed") from exc
        finally:
            if self.temp_path and not self.replaced:
                with suppress(OSError):
                    os.unlink(self.temp_path)


def _parse_json_object_bytes(
    raw: bytes,
    *,
    error_message: str,
    reason: str,
    non_object_message: str,
    non_object_reason: str | None = None,
) -> dict[str, Any]:
    try:
        value = strict_json_loads(raw)
    except (UnicodeError, ValueError, RecursionError, TypeError):
        raise ValidationError(
            error_message,
            details={"reason": reason},
        ) from None
    if not isinstance(value, dict):
        details = (
            {"reason": non_object_reason} if non_object_reason is not None else None
        )
        raise ValidationError(non_object_message, details=details)
    return value


def load_verification_record(
    path: str,
    *,
    require_private: bool = False,
    max_bytes: int = MAX_RECORD_BYTES,
) -> dict[str, Any]:
    """Read one bounded local artifact; stdin is reserved for restricted keys."""
    if path == "-":
        raise ValidationError(
            "Use a saved plan and receipt file; stdin is reserved for the inference key."
        )
    try:
        raw = read_record_bytes(
            path, require_private=require_private, max_bytes=max_bytes
        )
    except (OSError, ValueError):
        raise ValidationError(
            "Unable to read the verification record.",
            details={"reason": "restore_record_invalid"},
        ) from None
    return _parse_json_object_bytes(
        raw,
        error_message="Unable to read the verification record.",
        reason="restore_record_invalid",
        non_object_message="Verification records must be JSON objects.",
        non_object_reason=None,
    )


def load_user_json_record(
    path: str,
    *,
    allow_stdin: bool = True,
    require_private: bool = True,
    max_bytes: int = MAX_RECORD_BYTES,
    reason: str = "restore_record_invalid",
    message: str = "Unable to read the JSON record.",
) -> dict[str, Any]:
    """Read one bounded JSON object from a local file or piped stdin when '-' is passed."""
    if path == "-" and not allow_stdin:
        raise ValidationError(
            "Standard input '-' is not supported for this input; use a saved file path.",
            details={"reason": reason},
        )
    try:
        raw = read_record_or_stdin_bytes(
            path,
            allow_stdin=allow_stdin,
            require_private=require_private,
            max_bytes=max_bytes,
        )
    except (OSError, ValueError):
        raise ValidationError(
            message,
            details={"reason": reason},
        ) from None
    return _parse_json_object_bytes(
        raw,
        error_message=message,
        reason=reason,
        non_object_message="JSON input must be a JSON object.",
        non_object_reason=reason,
    )


def load_plan_and_receipt(
    plan_file: str | None,
    receipt_file: str | None,
    *,
    linked_receipt_file: str | None = None,
) -> tuple[dict, dict]:
    """Read private inputs in order; consumers still verify their association."""
    validate_apply_evidence(plan_file, receipt_file, linked_receipt_file)
    receipt = None
    if linked_receipt_file is not None:
        receipt = extract_apply_receipt(
            load_verification_record(linked_receipt_file, require_private=True)
        )
        if receipt.get("request_outcome") != "succeeded":
            raise ValidationError(
                "An unknown or failed write cannot supply follow-up evidence.",
                details={"reason": "apply_receipt_not_succeeded"},
            )
        plan_file = receipt.get("source_plan_file")
        if not isinstance(plan_file, str) or not Path(plan_file).is_absolute():
            raise ValidationError(
                "This receipt has no absolute source plan reference; use --plan-file with --apply-result-file.",
                details={"reason": "receipt_plan_reference_missing"},
            )
    plan = extract_plan_document(
        load_verification_record(plan_file, require_private=True)
    )
    if receipt is None:
        receipt = extract_apply_receipt(
            load_verification_record(receipt_file, require_private=True)
        )
    elif (
        plan.get("plan_hash") != compute_plan_hash(plan)
        or plan.get("plan_hash") != receipt.get("plan_hash")
        or plan.get("plan_id") != receipt.get("plan_id")
    ):
        raise ValidationError(
            "The source plan no longer matches this apply receipt.",
            details={"reason": "receipt_plan_mismatch"},
        )
    return plan, receipt


@contextmanager
def reserve_result_file(
    path: str | None, *, create_parents: bool = False
) -> Iterator[_ResultFile | None]:
    """Reserve a private new file before effects; callers choose the stored document format."""
    if path is None:
        yield None
        return
    with reserve_private_file(
        path,
        mode="w",
        encoding="utf-8",
        create_parents=create_parents,
        label="private result",
        exists_reason="result_file_unavailable",
        unavailable_reason="result_file_unavailable",
        unsafe_reason="result_file_unavailable",
        invalid_path_reason="result_file_unavailable",
        reject_stdio=True,
        unlink_dest_on_abort=False,
    ) as reservation:
        result_file = _ResultFile(
            stream=reservation.stream,
            path=str(reservation.dest.absolute()),
            temp_path=reservation.temp_path,
            _reservation=reservation,
        )
        try:
            yield result_file
        except BaseException as exc:
            try:
                result_file.close()
            except CLIError as save_error:
                # Storage cleanup cannot replace an operation failure or interruption.
                if isinstance(exc, CLIError):
                    exc.details.setdefault("result_file_error", save_error.details)
            raise
        else:
            result_file.close()


@contextmanager
def private_result_file(path: str | None) -> Iterator[_ResultFile | None]:
    """Reserve the destination before effects and retain the operation's error envelope."""
    with reserve_result_file(path) as result_file:
        try:
            yield result_file
        except CLIError as exc:
            try:
                write_operation_result(result_file, render_error(exc))
            except CLIError as save_error:
                exc.details["result_file_error"] = save_error.details
            raise


def write_operation_result(result_file: _ResultFile | None, payload: dict) -> None:
    if result_file is not None:
        payload.setdefault("meta", {}).setdefault("result_file", result_file.path)
        payload["meta"] = attach_follow_up(payload)["meta"]
    write_result_document(
        result_file,
        payload,
        evidence=payload.get("data", {}),
        warnings=payload.get("warnings", []),
    )


def write_result_document(
    result_file: _ResultFile | None,
    document: dict,
    *,
    evidence: dict,
    warnings: list[dict] | None = None,
) -> None:
    """Persist an envelope or native report atomically, retaining its evidence on any write failure."""
    if result_file is None:
        return
    result_file.evidence = evidence
    result_file.warnings = warnings or []
    try:
        serialized = (
            json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    except (ValueError, TypeError) as exc:
        raise result_file.failure("result_file_write_failed") from exc

    if result_file._reservation is not None and not result_file.replaced:
        stream = result_file.stream
        try:
            stream.seek(0)
            stream.write(serialized)
            stream.truncate()
            result_file._reservation.commit(close_stream=False)
            result_file.replaced = True
        except OSError as exc:
            raise result_file.failure("result_file_write_failed") from exc
        return

    if result_file.temp_path and not result_file.replaced:
        stream = result_file.stream
        try:
            stream.seek(0)
            stream.write(serialized)
            stream.truncate()
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(result_file.temp_path, result_file.path)
            result_file.replaced = True
        except OSError as exc:
            raise result_file.failure("result_file_write_failed") from exc
        return

    try:
        overwrite_private_file_atomic(
            result_file.path,
            serialized,
            label="private result",
            unavailable_reason="result_file_write_failed",
            unsafe_reason="result_file_write_failed",
        )
    except (OSError, ValidationError) as exc:
        raise result_file.failure("result_file_write_failed") from exc


def extract_apply_receipt(record: dict) -> dict:
    if "ok" not in record:
        return record
    if record.get("ok") is not True or not isinstance(record.get("data"), dict):
        raise ValidationError(
            "A successful apply receipt is required.",
            details={"reason": "restore_receipt_incomplete"},
        )
    return record["data"]
