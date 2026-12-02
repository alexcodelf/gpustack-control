"""Read-only model-file inspection and projection."""

from __future__ import annotations

from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import APIError, ValidationError
from ..core.redaction import redact_sensitive_fields, scrub_inline_secrets
from ..core.value_utils import get_field, int_or_none, jsonable
from .model_file_observation import model_file_record


def _stringify_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    converted = jsonable(value)
    return converted if isinstance(converted, str) and converted else None


def project_model_file(raw: Any) -> dict[str, Any]:
    """Project one model-file row with timestamps and recursive credential redaction."""
    if not isinstance(raw, dict):
        raise APIError(
            "GPUStack returned an unexpected model file payload.",
            details={"resource": "model file"},
        )
    projected = model_file_record(raw)
    created_at = _stringify_timestamp(get_field(raw, "created_at"))
    if created_at is not None:
        projected["created_at"] = created_at
    updated_at = _stringify_timestamp(get_field(raw, "updated_at"))
    if updated_at is not None:
        projected["updated_at"] = updated_at
    cleaned = scrub_inline_secrets(redact_sensitive_fields(projected))
    return cleaned if isinstance(cleaned, dict) else projected


def get_model_file(client: Any, *, file_id: int) -> dict[str, Any]:
    """Read one model-file record by positive ID with redacted credentials."""
    if type(file_id) is not int or file_id <= 0:
        raise ValidationError(
            "Model file id must be a positive integer.",
            details={"id": file_id, "request_outcome": "not_sent"},
        )
    adapter = adapt_client(client)
    raw = adapter.get_item_json("model_files", file_id, resource_name="model file")
    observed_id = int_or_none(get_field(raw, "id"), coerce=True)
    if observed_id != file_id:
        raise APIError(
            "GPUStack returned a different model file identity than requested.",
            code="model_file_identity_unverified",
            details={"requested_id": file_id, "observed_id": observed_id},
        )
    return {"resource": project_model_file(raw)}
