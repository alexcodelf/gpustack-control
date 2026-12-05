"""Deployment plan dataclass, serialization, hashing, and create projection."""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from ...core import errors as _e
from ...core import value_utils as _vu

EVALUATION_ONLY_FIELDS = frozenset({"mode", "quantization", "gpu_filters"})
_E_FAIL = "A failed or invalid command result cannot supply a deployment plan."


def _ve(msg, **det):
    raise _e.ValidationError(msg, details=det)


@dataclass(slots=True)
class DeploymentPlan:
    """Reviewable deployment plan and supporting assessment evidence."""

    plan_version: int
    status: str
    created_at: str
    expires_at: str
    requested: dict[str, Any]
    environment: dict[str, Any]
    cluster: dict[str, Any]
    evaluation: dict[str, Any]
    reviewed_spec: dict[str, Any]
    default_changes: list[dict[str, Any]]
    blockers: list[dict[str, Any]]
    backend_dependency: dict[str, Any]
    plan_kind: str = "deployment"
    plan_hash: str | None = None
    plan_id: str | None = None

    def to_dict(self):
        """Serialize the plan without unset identity fields."""
        skip = {"plan_hash", "plan_id"}
        return {k: v for k, v in asdict(self).items() if k not in skip or v is not None}


def build_model_create_payload(plan):
    """Project a validated new-deployment plan into one ModelCreate payload."""
    spec = plan["reviewed_spec"]
    out = {k: deepcopy(v) for k, v in spec.items() if k not in EVALUATION_ONLY_FIELDS}
    out["cluster_id"], out["enable_model_route"] = plan["cluster"]["id"], True
    nm, pid, ph = out["name"], plan["plan_id"], plan["plan_hash"]
    m = dict(out.get("meta") or {})
    m["gpustack_control_plan_id"], m["gpustack_control_plan_hash"] = pid, ph
    m["gpustack_control_deployment_name"] = m["gpustack_control_route_name"] = nm
    out["meta"] = m
    return out


def compute_plan_hash(plan):
    """Compute a stable SHA-256 hash over the plan excluding identity fields."""
    fn = getattr(plan, "to_dict", None)
    d = fn() if callable(fn) else _vu.jsonable(plan)
    if not isinstance(d, dict):
        _ve("Deployment plan payload must be a JSON object.")
    d.pop("plan_hash", None)
    d.pop("plan_id", None)
    raw = json.dumps(d, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def extract_plan_document(payload):
    """Extract a plan object from a raw document or a CLI success envelope."""
    p = payload
    if isinstance(p, dict):
        if "ok" in p and p["ok"] is not True:
            _ve(_E_FAIL, reason="plan_result_not_successful")
        if "plan_version" in p:
            return p
        if isinstance(d := p.get("data"), dict):
            if "plan_version" in d:
                return d
            if isinstance(sp := d.get("plan"), dict) and "plan_version" in sp:
                return sp
    _ve("Provided JSON payload does not contain a deployment plan.")


def parse_plan_timestamp(value, *, field):
    """Parse an ISO timestamp string from a plan field as UTC."""
    if not isinstance(value, str) or not value:
        _ve("Deployment plan is missing a timestamp field.", field=field)
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        msg = "Deployment plan timestamp is invalid."
        raise _e.ValidationError(msg, details={"field": field, "value": value}) from exc
    return (dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt).astimezone(UTC)
