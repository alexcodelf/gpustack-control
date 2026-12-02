"""A blocked recovery describes bounded next observations, not broader mutations."""

from __future__ import annotations

import pytest

from tests.unit.cli_runtime_support import http_cli

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "state", ["pending", "absent", "too_many", "distributed", "missing_generation"]
)
def test_cli_blocked_recovery_retains_observation_and_requires_operator_handoff(
    tmp_path, state
):
    with http_cli(tmp_path) as (service, cli, _):
        baseline = tmp_path / "baseline.json"
        plan = tmp_path / "restore.json"
        receipt = tmp_path / "receipt.json"
        journal = tmp_path / "recovery.json"
        cli("models", "snapshot", "create", "--route", "demo", "--save-to", baseline)
        cli("models", "restore-plan", "--snapshot-file", baseline, "--save-to", plan)
        cli(
            "deploy",
            "apply",
            "--plan-file",
            plan,
            "--confirm",
            "--result-file",
            receipt,
        )
        if state == "absent":
            service.instances.clear()
        elif state == "too_many":
            service.instances.append(service.instance(21))
        elif state == "distributed":
            service.instances[0]["distributed_servers"] = {
                "subordinate_workers": [{"worker_id": 2}]
            }
        elif state == "missing_generation":
            service.instances[0].pop("created_at")
        else:
            service.instances[0]["state"] = state
        service.calls.clear()
        result = cli(
            "models",
            "rollout",
            "plan",
            "--purpose",
            "recovery",
            "--snapshot-file",
            baseline,
            "--plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--save-to",
            journal,
            expected=6,
        )
        assert not journal.exists()
        assert all(r.method == "GET" for r in service.calls)
        report = result["data"]
        assert report["operation_phase"] == "planning"
        assert report["configuration"]["status"] == "matched"
        assert report["identity"]["model_id"] == 10
        assert report["inference_requests"] == 0
        assert report["remote_write"] is False
        assert report["recovery"]["status"] == "blocked"
        assert report["recovery"]["expected_replicas"] == 1
        assert len(report["recovery"]["observed_instances"]) == len(service.instances)
        assert report["recovery"]["after_observation"] == "operator_decision_required"
        if state == "pending":
            assert report["recovery"]["observed_instances"][0]["state"] == "pending"
        assert "restore_success" not in report
        assert report["next_actions"]
        for action in report["next_actions"]:
            assert action["kind"] == "observe"
            assert action["requires_confirmation"] is False
            assert action["command"].startswith("gpustackctl models ")
            assert not any(
                word in action["command"].split()
                for word in ["scale", "stop", "delete", "apply"]
            )


def test_cli_unobserved_recovery_does_not_invent_a_recovery_inventory(tmp_path):
    with http_cli(tmp_path) as (service, cli, _):
        baseline = tmp_path / "baseline.json"
        plan = tmp_path / "restore.json"
        receipt = tmp_path / "receipt.json"
        journal = tmp_path / "recovery.json"
        cli("models", "snapshot", "create", "--route", "demo", "--save-to", baseline)
        cli("models", "restore-plan", "--snapshot-file", baseline, "--save-to", plan)
        cli(
            "deploy",
            "apply",
            "--plan-file",
            plan,
            "--confirm",
            "--result-file",
            receipt,
        )
        service.model["backend_parameters"] = ["--max-model-len=2048"]
        service.calls.clear()
        result = cli(
            "models",
            "rollout",
            "plan",
            "--purpose",
            "recovery",
            "--snapshot-file",
            baseline,
            "--plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--save-to",
            journal,
            expected=6,
        )
        assert result["errors"][0]["details"]["reason"] == "rollout_configuration_drift"
        assert "recovery" not in result["data"]
        assert not journal.exists()
        assert all(r.method == "GET" for r in service.calls)
