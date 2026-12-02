"""An omitted organization is a reviewed choice, not a wildcard for apply."""

import pytest

from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.deployment_cli_support import DeploymentService

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "planned,executed",
    [(None, "42"), ("42", None), ("42", "43"), (None, None), ("42", "42")],
)
def test_new_deployment_requires_same_requested_context(tmp_path, planned, executed):
    with http_cli(tmp_path, DeploymentService()) as (service, cli, env):
        if planned is not None:
            env["GPUSTACK_ORGANIZATION_ID"] = planned
        plan = cli(
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--backend",
            "vllm",
            "--cluster-id",
            "1",
        )["data"]
        path = save(tmp_path / "plan.json", plan)
        env.pop("GPUSTACK_ORGANIZATION_ID", None)
        if executed is not None:
            env["GPUSTACK_ORGANIZATION_ID"] = executed
        service.wire_calls.clear()
        result = cli(
            "deploy",
            "apply",
            "--plan-file",
            path,
            "--confirm",
            expected=0 if planned == executed else 5,
        )
        if planned != executed:
            assert (
                result["errors"][0]["details"]["reason"] == "plan_organization_changed"
            )
            assert service.wire_calls == []
            assert not service.models
        else:
            assert len(service.models) == 1
            assert result["data"]["identity"]["requested_organization_id"] == executed
            assert result["data"]["identity"]["tenant_context"]["status"] == "unknown"
