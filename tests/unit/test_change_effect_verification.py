"""Prove active settings at the public CLI, not merely equal model records."""

from __future__ import annotations

import json

import httpx
import pytest

from tests.unit.configuration_support import startup_logs
from tests.unit.rollout_support import Service, deletions
from tests.unit.test_recovery_rollout_cli import cli, save


class ActiveService(Service):
    """A saved model update does not change the engine's loaded context length."""

    def __init__(self):
        self.active_context = 262144
        self.log_available = True
        self.smoke_hook = None
        super().__init__()

    def handler(self, request):
        if request.url.path.endswith("/logs"):
            self.calls.append(request)
            return httpx.Response(
                200,
                text=startup_logs(self.active_context)
                if self.log_available
                else "request log only",
            )
        if request.url.path == "/v1/chat/completions" and self.smoke_hook:
            self.smoke_hook()
        return super().handler(request)


def noop_restore(service, directory):
    snapshot = directory / "baseline.json"
    code, value, _ = cli(
        service,
        "models",
        "snapshot",
        "create",
        "--route",
        "demo",
        "--save-to",
        snapshot,
    )
    assert code == 0, value
    code, value, _ = cli(service, "models", "restore-plan", "--snapshot-file", snapshot)
    assert code == 0, value
    plan = save(directory, "noop.json", value)
    code, value, _ = cli(service, "deploy", "apply", "--plan-file", plan, "--confirm")
    assert code == 0, value
    return plan, save(directory, "receipt.json", value)


def verify(service, plan, receipt, command="restore-verify"):
    return cli(
        service,
        "models",
        *command.split(),
        "--plan-file",
        plan,
        "--apply-result-file",
        receipt,
        "--api-key-stdin",
        key="scoped-test",
    )


def test_noop_restore_uses_fresh_current_engine_evidence_without_restarting(tmp_path):
    service = ActiveService()
    try:
        plan, receipt = noop_restore(service, tmp_path)
        code, result, _ = verify(service, plan, receipt)
        assert code == 0, result
        assert result["data"]["restore_success"]
        assert result["data"]["instance_replacement"] == "not_required"
        assert result["data"]["change_effect"]["category"] == "no_op"
        assert result["data"]["runtime_configuration"]["status"] == "matched"
        assert not deletions(service)
        assert not any(r.method == "PUT" for r in service.calls)
        assert sum(r.method == "POST" for r in service.calls) == 1
    finally:
        service.http.close()


@pytest.mark.parametrize(
    "failure",
    ["old_runtime", "missing_logs", "restarted_during_smoke", "drift_during_smoke"],
)
def test_noop_does_not_waive_active_runtime_and_generation_evidence(tmp_path, failure):
    service = ActiveService()
    try:
        plan, receipt = noop_restore(service, tmp_path)
        if failure == "old_runtime":
            service.active_context = 131072
        elif failure == "missing_logs":
            service.log_available = False
        elif failure == "restarted_during_smoke":
            service.smoke_hook = lambda: service.instances[0].update(restart_count=1)
        else:
            service.smoke_hook = lambda: service.targets[0].update(weight=10)
        code, result, _ = verify(service, plan, receipt)
        assert code == 6, result
        assert (
            result["errors"][0]["details"]["reason"]
            != "runtime_rollout_evidence_required"
        )
        assert not deletions(service)
        assert not result.get("data", {}).get("restore_success", False)
    finally:
        service.http.close()


@pytest.mark.parametrize(
    "changes,category",
    [
        ({"meta": {"max_model_len": 4096}}, "engine_activation"),
        ({"backend_parameters": ["--max-model-len=4096"]}, "engine_activation"),
        ({"replicas": 2}, "replica_reconciliation"),
    ],
)
def test_effects_requiring_activation_still_need_correlated_rollout(
    tmp_path, changes, category
):
    service = ActiveService()
    try:
        code, planned, _ = cli(
            service,
            "deploy",
            "plan",
            "--model-id",
            "10",
            "--route-id",
            "7",
            "--change-json",
            json.dumps(changes),
        )
        assert code == 0, planned
        assert planned["data"]["change_effect"]["category"] == category
        plan = save(tmp_path, "engine.json", planned)
        code, applied, _ = cli(
            service, "deploy", "apply", "--plan-file", plan, "--confirm"
        )
        assert code == 0, applied
        code, result, _ = verify(
            service,
            plan,
            save(tmp_path, "engine-receipt.json", applied),
            "runtime verify",
        )
        assert code == 6, result
        assert (
            result["errors"][0]["details"]["reason"]
            == "runtime_rollout_evidence_required"
        )
        assert not deletions(service)
        assert not any(r.method == "POST" for r in service.calls)
    finally:
        service.http.close()


def test_forged_effect_is_rejected_even_after_rehashing(tmp_path):
    from gpustack_ctl.deploy.planner.contracts import compute_plan_hash

    service = ActiveService()
    try:
        code, planned, _ = cli(
            service,
            "deploy",
            "plan",
            "--model-id",
            "10",
            "--route-id",
            "7",
            "--change-json",
            '{"backend_parameters":["--max-model-len=4096"]}',
        )
        assert code == 0
        document = planned["data"]
        document["change_effect"]["instance_replacement_required"] = False
        document["plan_hash"] = compute_plan_hash(document)
        document["plan_id"] = "plan-" + document["plan_hash"][:12]
        code, result, _ = cli(
            service,
            "deploy",
            "apply",
            "--plan-file",
            save(tmp_path, "forged.json", document),
            "--confirm",
        )
        assert code != 0
        assert result["errors"][0]["details"]["reason"] == "change_effect_mismatch"
        assert not any(r.method in {"PUT", "DELETE", "POST"} for r in service.calls)
    finally:
        service.http.close()


def test_provenance_only_change_does_not_require_instance_replacement(tmp_path):
    service = ActiveService()
    try:
        metadata = {**service.model["meta"], "gpustack_control_selection": "fallback"}
        code, planned, _ = cli(
            service,
            "deploy",
            "plan",
            "--model-id",
            "10",
            "--route-id",
            "7",
            "--change-json",
            json.dumps({"meta": metadata}),
        )
        assert code == 0, planned
        assert planned["data"]["change_effect"]["category"] == "provenance_only"
        assert planned["data"]["restart_required"] is False
        plan = save(tmp_path, "meta.json", planned)
        code, applied, _ = cli(
            service, "deploy", "apply", "--plan-file", plan, "--confirm"
        )
        assert code == 0, applied
        assert applied["data"]["restart_required"] is False
        receipt = save(tmp_path, "meta-receipt.json", applied)
        code, result, _ = verify(service, plan, receipt, "runtime verify")
        assert code == 0, result
        assert result["data"]["runtime_success"]
        assert not deletions(service)
    finally:
        service.http.close()
