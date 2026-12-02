"""Stable issue payloads shared by domain and presentation modules."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .value_utils import int_or_none


def render_issue(
    code: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a warning or error item with a stable shape."""

    return {
        "code": code,
        "message": message,
        "details": details or {},
    }


def normalize_positive_org_id(value: Any) -> int | None:
    """Return a positive integer organization or principal ID when valid."""
    parsed = int_or_none(value, coerce=True)
    if parsed is not None and parsed > 0:
        return parsed
    return None


def pinned_key_organization_mismatch_warning(
    api_key_items: Sequence[Any],
    *,
    requested_organization_id: str | None,
) -> dict[str, Any] | None:
    """Detect when a pinned API key ignores X-Organization-Id on GET /v2/api-keys."""
    requested = (
        str(requested_organization_id).strip()
        if requested_organization_id is not None
        and str(requested_organization_id).strip()
        else None
    )
    if requested is None:
        return None
    requested_int = normalize_positive_org_id(requested)
    for item in api_key_items:
        if not isinstance(item, dict) or "owner_principal_id" not in item:
            continue
        owner_int = normalize_positive_org_id(item.get("owner_principal_id"))
        if owner_int is None:
            continue
        mismatch = (
            owner_int != requested_int
            if requested_int is not None
            else str(owner_int) != requested
        )
        if mismatch:
            return render_issue(
                code="organization_header_ignored_by_pinned_key",
                message=(
                    "GPUStack returned API keys owned by another principal; the active credential "
                    "appears pinned and ignores X-Organization-Id."
                ),
                details={
                    "requested_organization_id": requested,
                    "observed_owner_principal_id": owner_int,
                },
            )
    return None
