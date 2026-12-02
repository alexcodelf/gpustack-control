"""Role counts follow the installed GPUStack RoleStatus wire fields."""

from __future__ import annotations

from gpustack.schemas.models import RoleStatus

from gpustack_ctl.deploy.readiness_observation import (
    instances_failed_without_restart,
    role_replica_counts,
)
from gpustack_ctl.deploy.wait_progress import build_wait_progress_entry


def role_status(desired: int, ready: int, draining: int = 0) -> dict[str, int]:
    return RoleStatus(desired=desired, ready=ready, draining=draining).model_dump()


def group_model() -> dict:
    return {
        "state": "running",
        "replicas": 1,
        "ready_replicas": 3,
        "roles": [{"name": "router"}, {"name": "prefill"}, {"name": "decode"}],
        "role_status": {
            "router": role_status(1, 1),
            "prefill": role_status(2, 2, draining=1),
            "decode": role_status(3, 0),
        },
    }


def test_installed_schema_drives_complete_role_sums_and_progress():
    assert set(RoleStatus.model_fields) == {"desired", "ready", "draining"}
    model = group_model()

    assert role_replica_counts(model) == (3, 6)
    entry = build_wait_progress_entry(
        attempt=1,
        elapsed_seconds=0,
        next_check_seconds=2,
        model=model,
        expected_replicas=1,
        model_ready=False,
        route_ready=False,
        route_lookup_observed=True,
        route_info={},
    )
    assert entry["ready_replicas"] == 3
    assert entry["expected_replicas"] == 6
    assert entry["replicas"] == 1


def test_installed_schema_requires_all_rows_before_terminal_failure():
    model = group_model()
    model["restart_on_error"] = False
    model["ready_replicas"] = 0
    for name in model["role_status"]:
        model["role_status"][name]["ready"] = 0
    instances = [{"id": number, "state": "error"} for number in range(1, 7)]

    assert instances_failed_without_restart(model, instances) is True
    assert instances_failed_without_restart(model, instances[:-1]) is False

    model["role_status"]["router"]["desired"] = True
    assert instances_failed_without_restart(model, instances) is False

    model["role_status"]["router"]["desired"] = 1
    model["role_status"].pop("router")
    assert instances_failed_without_restart(model, instances) is False
