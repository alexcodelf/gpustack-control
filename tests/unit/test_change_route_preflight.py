"""An unsupported route must be rejected before a model configuration write."""

import pytest

from tests.unit.test_change_effect_verification import ActiveService
from tests.unit.test_recovery_rollout_cli import cli, save


def plan(service):
    return cli(
        service,
        "deploy",
        "plan",
        "--model-id",
        10,
        "--route-id",
        7,
        "--change-json",
        '{"backend_parameters":["--max-model-len=131072"]}',
    )


def add_other_target(service):
    service.targets.append({**service.targets[0], "id": 9, "model_id": 11})


def test_change_plan_rejects_shared_route_before_writing():
    service = ActiveService()
    try:
        add_other_target(service)
        code, result, _ = plan(service)
        assert code == 6, result
        assert (
            result["errors"][0]["details"]["reason"]
            == "change_route_attribution_unknown"
        )
        assert all(r.method == "GET" for r in service.calls)
    finally:
        service.http.close()


@pytest.mark.parametrize("legacy", [False, True])
def test_apply_rechecks_all_route_targets_before_put(tmp_path, legacy):
    from gpustack_ctl.deploy.planner.contracts import compute_plan_hash

    service = ActiveService()
    try:
        code, result, _ = plan(service)
        assert code == 0, result
        if legacy:
            # Saved plans made before the preflight still undergo fresh checks.
            result["data"].pop("follow_up", None)
            digest = compute_plan_hash(result["data"])
            result["data"].update(plan_hash=digest, plan_id="plan-" + digest[:12])
        path = save(tmp_path, "plan.json", result)
        add_other_target(service)
        service.calls.clear()
        code, result, _ = cli(
            service, "deploy", "apply", "--plan-file", path, "--confirm"
        )
        assert code == 6, result
        assert (
            result["errors"][0]["details"]["reason"]
            == "change_route_attribution_unknown"
        )
        assert all(r.method == "GET" for r in service.calls)
    finally:
        service.http.close()
