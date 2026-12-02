"""The unpublished MVP has one reviewable request, not ranked plan alternatives."""

import json

import pytest

from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.deployment_cli_support import AssessedDeploymentService, plan

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("compatible", [True, False])
def test_plan_contains_one_request_and_explicit_blockers_not_a_risk_score(
    tmp_path, compatible
):
    with http_cli(tmp_path, AssessedDeploymentService(compatible=compatible)) as (
        service,
        cli,
        _,
    ):
        value = plan(cli, tmp_path)
        assert value["plan_kind"] == "deployment"
        assert value["plan_version"] == 1
        assert value["cluster"]["id"] == 1
        assert value["status"] == ("ready" if compatible else "blocked")
        assert bool(value["blockers"]) is not compatible
        assert not set(value) & {
            "recommended",
            "fallback",
            "risk",
            "model_metadata",
            "replan_fields",
            "planning_preference",
            "resource_summary",
            "resource_remediation",
        }
        assert value["reviewed_spec"]["local_path"] == "/models/demo"
        assert len(service.evaluations) == 1
        if compatible:
            result = cli(
                "deploy", "apply", "--plan-file", tmp_path / "plan.json", "--confirm"
            )["data"]
            assert result["verification"]["configuration"] == "matched"
            assert "selection" not in result and "applied_option" not in result
        else:
            cli(
                "deploy",
                "apply",
                "--plan-file",
                tmp_path / "plan.json",
                "--confirm",
                expected=6,
            )
            assert not service.models


def test_removed_selection_flag_never_reaches_server(tmp_path):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        value = plan(cli, tmp_path)
        before = len(service.wire_calls)
        cli(
            "deploy",
            "apply",
            "--plan-json",
            json.dumps(value),
            "--selection",
            "fallback",
            "--confirm",
            expected=2,
        )
        assert len(service.wire_calls) == before


def test_old_internal_v1_is_not_mistaken_for_the_current_contract(tmp_path):
    legacy = {
        "plan_version": 1,
        "plan_kind": "deployment",
        "plan_id": "old",
        "plan_hash": "old",
        "recommended": {"status": "deployable"},
    }
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        cli(
            "deploy",
            "apply",
            "--plan-file",
            save(tmp_path / "legacy.json", legacy),
            "--confirm",
            expected=5,
        )
        assert service.wire_calls == []
