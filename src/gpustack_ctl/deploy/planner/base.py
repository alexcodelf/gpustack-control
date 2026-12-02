"""One reviewable deployment request and the evidence supporting it."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(slots=True)
class DeploymentPlan:
    """The first public format; readiness here means ready for confirmation."""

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

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for field in ("plan_hash", "plan_id"):
            if payload[field] is None:
                payload.pop(field)
        return payload
