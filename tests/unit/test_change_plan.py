"""Shared change-plan validation must preserve its serialized contract."""

import subprocess
import sys
from copy import deepcopy

import pytest

from gpustack_ctl.core.errors import PlanExpiredError, PlanInvalidError, ValidationError
from gpustack_ctl.deploy.change_plan import validate_change_plan
from gpustack_ctl.deploy.planner.contracts import compute_plan_hash


def test_contract_import_does_not_load_execution_workflows():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import gpustack_ctl.deploy.change_plan; "
            "print(*sorted(sys.modules), sep=chr(10))",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    loaded = set(result.stdout.splitlines())
    assert not loaded & {
        "gpustack_ctl.deploy.deployment_change",
        "gpustack_ctl.runtime.instance_rollout",
        "gpustack_ctl.models.restoration_verification",
    }


def _seal(plan):
    digest = compute_plan_hash(plan)
    plan.update(plan_hash=digest, plan_id=f"plan-{digest[:12]}")
    return plan


@pytest.fixture
def plan():
    return _seal(
        {
            "plan_kind": "model_change",
            "plan_version": 3,
            "change_plan_version": 1,
            "expires_at": "2100-01-01T00:00:00Z",
            "environment": {"url": "https://gpu.example", "organization_id": "42"},
            "changes": {"replicas": 2},
            "status": "ready",
            "target_identity": {
                "model_id": 10,
                "route_id": 7,
                "cluster_id": 1,
                "target_ids": [8],
                "target_bindings": [{"id": 8}],
            },
            "configuration_before": {"replicas": 1},
            "configuration_after": {"replicas": 2},
        }
    )


@pytest.mark.parametrize("kind", ["model_change", "restore"])
def test_validation_returns_shallow_copy_without_mutating_plan(plan, kind):
    plan["plan_kind"] = kind
    _seal(plan)
    original = deepcopy(plan)

    result = validate_change_plan(
        plan, expected_url="https://gpu.example/v2", expected_organization_id="42"
    )

    assert result == plan == original
    assert result is not plan
    assert result["changes"] is plan["changes"]


@pytest.mark.parametrize("invalid", [None, [], {}, {"plan_kind": "deploy"}])
def test_kind_is_checked_before_plan_contents(invalid):
    with pytest.raises(PlanInvalidError, match="not an existing-model change plan"):
        validate_change_plan(invalid)


@pytest.mark.parametrize(
    "field,value", [("plan_version", 2), ("change_plan_version", 2)]
)
def test_version_is_checked_before_hash(plan, field, value):
    plan[field] = value
    with pytest.raises(PlanInvalidError, match="version is unsupported"):
        validate_change_plan(plan)


@pytest.mark.parametrize("field", ["plan_hash", "plan_id"])
def test_hash_and_id_are_checked_before_timestamp(plan, field):
    plan["expires_at"] = "not-a-timestamp"
    _seal(plan)
    plan[field] = "tampered"
    with pytest.raises(PlanExpiredError) as caught:
        validate_change_plan(plan, allow_expired=True)
    assert caught.value.details == {
        "reason": "plan_hash_mismatch",
        "kind": "integrity_failure",
    }


@pytest.mark.parametrize("timestamp", [None, "", "not-a-timestamp"])
def test_invalid_timestamp_remains_validation_error_even_when_expiry_allowed(
    plan, timestamp
):
    plan["expires_at"] = timestamp
    _seal(plan)
    with pytest.raises(ValidationError) as caught:
        validate_change_plan(plan, allow_expired=True)
    assert type(caught.value) is ValidationError
    assert caught.value.details["field"] == "expires_at"


def test_expiry_is_checked_before_environment(plan):
    plan["expires_at"] = "2000-01-01T00:00:00Z"
    _seal(plan)
    with pytest.raises(PlanExpiredError) as caught:
        validate_change_plan(plan, expected_url="https://other.example")
    assert caught.value.details == {"reason": "plan_expired"}
    assert validate_change_plan(plan, allow_expired=True) == plan


def test_allow_expired_does_not_skip_environment_and_organization_checks(plan):
    plan["expires_at"] = "2000-01-01T00:00:00Z"
    _seal(plan)
    with pytest.raises(PlanInvalidError) as caught:
        validate_change_plan(
            plan,
            allow_expired=True,
            expected_url="https://other.example",
            expected_organization_id="99",
        )
    assert caught.value.details == {"reason": "environment_mismatch"}
    with pytest.raises(PlanInvalidError) as caught:
        validate_change_plan(plan, allow_expired=True, expected_organization_id="99")
    assert caught.value.details == {"reason": "organization_mismatch"}


@pytest.mark.parametrize("field", ["changes", "target_identity"])
def test_organization_is_checked_before_incomplete_plan(plan, field):
    plan.pop(field)
    _seal(plan)
    with pytest.raises(PlanInvalidError) as caught:
        validate_change_plan(plan, expected_organization_id="99")
    assert caught.value.details == {"reason": "organization_mismatch"}
    with pytest.raises(PlanInvalidError, match="plan is incomplete"):
        validate_change_plan(plan)


@pytest.mark.parametrize("changes", [{}, {"env": {"OMP_NUM_THREADS": "1"}}])
def test_empty_changes_and_environment_are_restore_only(plan, changes):
    plan.update(changes=changes, status="ready" if changes else "no_changes")
    _seal(plan)
    with pytest.raises(PlanInvalidError) as caught:
        validate_change_plan(plan)
    assert caught.value.details["reason"] == "change_field_not_allowed"

    plan["plan_kind"] = "restore"
    _seal(plan)
    assert validate_change_plan(plan) == plan


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"run_command": "unreviewed"}, "change_field_not_allowed"),
        ({"meta": {"unreviewed": "value"}}, "metadata_not_replayable"),
        (
            {"env": {"PYTORCH_NPU_ALLOC_CONF": "value\nnext"}},
            "environment_not_replayable",
        ),
    ],
)
def test_field_policy_errors_keep_details_and_precede_identity_checks(
    plan, changes, reason
):
    plan.update(plan_kind="restore", changes=changes, target_identity={})
    _seal(plan)
    with pytest.raises(PlanInvalidError) as caught:
        validate_change_plan(plan)
    assert caught.value.details == {"reason": reason, "fields": list(changes)}
    assert isinstance(caught.value.__cause__, ValidationError)


@pytest.mark.parametrize(
    "kind,changes,status",
    [("model_change", {"replicas": 2}, "no_changes"), ("restore", {}, "ready")],
)
def test_status_must_match_changes(plan, kind, changes, status):
    plan.update(plan_kind=kind, changes=changes, status=status)
    _seal(plan)
    with pytest.raises(PlanInvalidError) as caught:
        validate_change_plan(plan)
    assert caught.value.details == {"reason": "change_field_not_allowed"}
    assert (
        str(caught.value.__cause__) == "Change plan status does not match its changes."
    )


@pytest.mark.parametrize("field", ["model_id", "route_id", "cluster_id", "target_ids"])
def test_required_identity_is_checked_before_effect(plan, field):
    plan["target_identity"].pop(field)
    plan["change_effect"] = {}
    _seal(plan)
    with pytest.raises(PlanInvalidError) as caught:
        validate_change_plan(plan)
    assert caught.value.details == {"reason": "target_identity_incomplete"}


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_ids", "8"),
        ("target_ids", [True]),
        ("target_ids", ["8"]),
        ("target_bindings", {}),
        ("target_bindings", [None]),
        ("target_bindings", [{}]),
        ("target_bindings", [{"id": True}]),
        ("target_bindings", [{"id": "8"}]),
    ],
)
def test_target_ids_and_bindings_keep_strict_integer_checks(plan, field, value):
    plan["target_identity"][field] = value
    _seal(plan)
    with pytest.raises(PlanInvalidError) as caught:
        validate_change_plan(plan)
    assert caught.value.details == {"reason": "target_identity_invalid"}


def test_change_effect_must_match_configurations(plan):
    plan["change_effect"] = {}
    _seal(plan)
    with pytest.raises(PlanInvalidError) as caught:
        validate_change_plan(plan)
    assert caught.value.details == {"reason": "change_effect_mismatch"}
