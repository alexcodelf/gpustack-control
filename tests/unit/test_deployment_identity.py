from __future__ import annotations

import pytest

from gpustack_ctl.core.errors import UserActionRequiredError
from gpustack_ctl.deploy.deployment_identity import (
    build_deployment_identity,
    identity_mismatches,
    identity_org_scope,
    same_org_scope,
)


def _model() -> dict[str, object]:
    return {
        "id": 10,
        "name": "demo",
        "cluster_id": 2,
        "created_at": "2026-09-18T12:00:00Z",
        "owner_principal_id": 41,
    }


def _route() -> dict[str, object]:
    return {
        "id": 7,
        "name": "demo",
        "effective_name": "team/demo",
        "owner_principal_id": 41,
        "raw": {"id": 7, "organization_id": "team-a"},
    }


def test_projection_captures_route_org_and_stable_target_binding() -> None:
    identity = build_deployment_identity(
        model=_model(),
        route=_route(),
        targets=[
            {"id": 8, "model_id": 10, "route_id": 7, "weight": 100},
            {"id": 99, "model_id": 11, "route_id": 7, "weight": 1},
        ],
        server_url="https://user:secret@gpu.example/v2/",
        organization_id=None,
    )

    assert identity["server_url"] == "https://gpu.example"
    assert identity["organization_id"] == "team-a"
    assert identity["target_ids"] == [8]
    assert identity["target_bindings"] == [
        {"id": 8, "weight": 100, "fallback_status_codes": None}
    ]


def test_projection_rejects_ambiguous_target_for_plan_creation() -> None:
    targets = [
        {"id": 8, "model_id": 10, "route_id": 7, "weight": 100},
        {"id": 9, "model_id": 10, "route_id": 7, "weight": 100},
    ]
    with pytest.raises(UserActionRequiredError) as caught:
        build_deployment_identity(
            model=_model(),
            route=_route(),
            targets=targets,
            server_url="https://gpu.example",
            organization_id="team-a",
        )
    assert caught.value.details["reason"] == "target_identity_ambiguous"
    assert caught.value.details["target_ids"] == [8, 9]


def test_identity_mismatches_preserves_target_binding_reason() -> None:
    planned = {
        "server_url": "https://gpu.example",
        "organization_id": "team-a",
        "model_id": 10,
        "cluster_id": 2,
        "route_id": 7,
        "target_ids": [8],
        "target_bindings": [{"id": 8, "weight": 100}],
    }
    observed = {**planned, "target_bindings": [{"id": 9, "weight": 100}]}

    mismatches = identity_mismatches(planned, observed)

    assert list(mismatches) == ["target_bindings"]
    assert mismatches["target_bindings"]["planned"][0]["id"] == 8


def test_identity_mismatches_supports_legacy_snapshot_target_ids() -> None:
    planned = {"target_ids": [8]}
    observed = {"target_ids": [9]}

    assert identity_mismatches(planned, observed) == {
        "route_target": {"planned": [8], "current": [9]}
    }


def test_org_scope_helpers_normalize_v231_owner_principal_and_zero_padding() -> None:
    assert same_org_scope("0042", 42) is True
    assert same_org_scope("0042", "42") is True
    assert same_org_scope("42", "99") is False
    assert same_org_scope("team-a", "team-a") is True
    assert same_org_scope(None, "42") is False

    v231_identity = {
        "organization_id": None,
        "requested_organization_id": None,
        "owner_principal_id": 7,
        "route_owner_principal_id": 7,
    }
    assert identity_org_scope(v231_identity) == 7
    assert (
        identity_org_scope(
            {**v231_identity, "requested_organization_id": "007"},
            environment={"organization_id": "9"},
        )
        == "007"
    )
    assert (
        identity_org_scope(
            {
                "organization_id": "team-a",
                "requested_organization_id": None,
                "owner_principal_id": 41,
            }
        )
        == "team-a"
    )

    assert (
        identity_mismatches(
            {"requested_organization_id": "007", "owner_principal_id": 7},
            {"requested_organization_id": "7", "owner_principal_id": 7},
        )
        == {}
    )
    assert (
        identity_mismatches(
            {"requested_organization_id": None, "owner_principal_id": 7},
            {"requested_organization_id": "7", "owner_principal_id": 7},
            allow_requested_org_promotion=True,
        )
        == {}
    )
