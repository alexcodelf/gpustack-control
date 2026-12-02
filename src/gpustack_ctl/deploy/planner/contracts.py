"""Deployment plan serialization and the reviewed ModelCreate projection."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from ...core.errors import ValidationError
from ...core.value_utils import jsonable

# Catalog descriptors have no corresponding ModelCreate field. Nonempty GPU
# filters must be rejected by plan review, not discarded as placement intent.
EVALUATION_ONLY_FIELDS = frozenset({"mode", "quantization", "gpu_filters"})


def build_model_create_payload(plan: dict[str, Any]) -> dict[str, Any]:
    """Project a validated new-deployment plan into the one creation request."""
    payload = {
        key: deepcopy(value)
        for key, value in plan["reviewed_spec"].items()
        if key not in EVALUATION_ONLY_FIELDS
    }
    payload.update(cluster_id=plan["cluster"]["id"], enable_model_route=True)
    payload["meta"] = {
        **(payload.get("meta") or {}),
        "gpustack_control_plan_id": plan["plan_id"],
        "gpustack_control_plan_hash": plan["plan_hash"],
        "gpustack_control_deployment_name": payload["name"],
        "gpustack_control_route_name": payload["name"],
    }
    return payload


def compute_plan_hash(plan: Any) -> str:
    """Compute a stable hash over the plan payload excluding identity fields."""

    payload = _normalize_plan_like(plan)
    payload.pop("plan_hash", None)
    payload.pop("plan_id", None)
    serialized = json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def extract_plan_document(payload: dict[str, Any]) -> dict[str, Any]:
    """Accept either a raw plan or a full CLI success envelope."""

    if isinstance(payload, dict) and "ok" in payload and payload["ok"] is not True:
        raise ValidationError(
            "A failed or invalid command result cannot supply a deployment plan.",
            details={"reason": "plan_result_not_successful"},
        )
    if isinstance(payload, dict) and "plan_version" in payload:
        return payload
    data = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(data, dict) and "plan_version" in data:
        return data
    if (
        isinstance(data, dict)
        and isinstance(data.get("plan"), dict)
        and "plan_version" in data["plan"]
    ):
        return data["plan"]
    raise ValidationError("Provided JSON payload does not contain a deployment plan.")


def parse_plan_timestamp(value: Any, *, field: str) -> datetime:
    """Parse an ISO timestamp from a plan field."""

    if not isinstance(value, str) or not value:
        raise ValidationError(
            "Deployment plan is missing a timestamp field.", details={"field": field}
        )
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(
            "Deployment plan timestamp is invalid.",
            details={"field": field, "value": value},
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _normalize_plan_like(plan: Any) -> dict[str, Any]:
    if hasattr(plan, "to_dict") and callable(plan.to_dict):
        payload = plan.to_dict()
    else:
        payload = jsonable(plan)
    if not isinstance(payload, dict):
        raise ValidationError("Deployment plan payload must be a JSON object.")
    return payload
