"""Candidate checks cross the CLI seam and count actual HTTP effects."""

import json
from pathlib import Path

import httpx
import pytest

from tests.unit.cli_runtime_support import RuntimeService, save
from tests.unit.recovery_workflow_support import invoke


class SharedModelService(RuntimeService):
    def __init__(self):
        super().__init__()
        self.production_route = {
            "id": 17,
            "name": "production",
            "owner_principal_id": 4,
        }
        self.fail_impact = False

    def add_production_route(self):
        self.targets.append({**self.targets[0], "id": 18, "route_id": 17})

    def handler(self, request):
        if request.url.path == "/v2/model-routes/17":
            self.calls.append(request)
            return (
                httpx.Response(403)
                if self.fail_impact
                else httpx.Response(200, json=self.production_route)
            )
        return super().handler(request)


@pytest.fixture
def service():
    value = SharedModelService()
    try:
        yield value
    finally:
        value.http.close()


def baseline(service, directory):
    path = directory / "baseline.json"
    code, result, _ = invoke(
        service.client,
        ["models", "snapshot", "create", "--route", "demo", "--save-to", str(path)],
    )
    assert code == 0, result
    return str(path)


def plan(service, snapshot=None, changes=None):
    args = [
        "deploy",
        "plan",
        "--model-id",
        "10",
        "--route-id",
        "7",
        "--change-json",
        json.dumps(
            changes
            or {
                "backend_parameters": ["--max-model-len=131072"],
                "meta": {"max_model_len": 131072},
            }
        ),
    ]
    if snapshot:
        args += ["--baseline-snapshot", snapshot]
    return invoke(service.client, args)


def apply(service, directory, result):
    path = save(directory / "candidate.json", result)
    return invoke(service.client, ["deploy", "apply", "--plan-file", path, "--confirm"])


def test_candidate_captures_runtime_and_shared_model_impact(service, tmp_path):
    service.add_production_route()
    snapshot = baseline(service, tmp_path)
    code, result, _ = plan(service, snapshot)
    assert code == 0, result
    candidate = result["data"]
    assert [r["id"] for r in candidate["change_impact"]["routes"]] == [7, 17]
    assert candidate["baseline"]["snapshot_id"]
    assert candidate["follow_up"]["runtime_before"]["status"] == "matched"
    assert candidate["follow_up"]["candidate_verification"] == "preflight_observed"
    assert all(r.method == "GET" for r in service.calls)
    code, receipt, _ = apply(service, tmp_path, result)
    assert code == 0, receipt
    assert receipt["data"]["change_impact"] == candidate["change_impact"]
    assert sum(r.method == "PUT" for r in service.calls) == 1
    assert all(r.method in {"GET", "PUT"} for r in service.calls)


@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize(
    "drift", ["added_route", "route_rename", "route_owner", "target_weight"]
)
def test_unselected_route_drift_prevents_put(service, tmp_path, protected, drift):
    if drift != "added_route":
        service.add_production_route()
    snapshot = baseline(service, tmp_path) if protected else None
    code, result, _ = plan(service, snapshot)
    assert code == 0, result
    if drift == "added_route":
        service.add_production_route()
    elif drift == "route_rename":
        service.production_route["name"] = "other-team"
    elif drift == "route_owner":
        service.production_route["owner_principal_id"] = 5
    else:
        service.targets[-1]["weight"] = 20
    service.calls.clear()
    code, result, _ = apply(service, tmp_path, result)
    assert code != 0, result
    assert result["errors"][0]["details"]["reason"] == "change_impact_drift"
    assert all(r.method == "GET" for r in service.calls)


def test_incomplete_impact_is_not_a_single_route_plan(service):
    service.add_production_route()
    service.fail_impact = True
    code, result, _ = plan(service)
    assert code != 0, result
    assert all(r.method == "GET" for r in service.calls)


@pytest.mark.parametrize(
    "failure",
    [
        "distributed",
        "unhealthy",
        "missing_generation",
        "missing_instance",
        "runtime_mismatch",
    ],
)
@pytest.mark.parametrize("stage", ["plan", "apply"])
def test_known_runtime_blockers_precede_candidate_write(
    service, tmp_path, failure, stage
):
    snapshot = baseline(service, tmp_path)
    if stage == "apply":
        code, candidate, _ = plan(service, snapshot)
        assert code == 0, candidate
    if failure == "distributed":
        service.instances[0]["distributed_servers"] = {
            "subordinate_workers": [{"worker_id": 2}]
        }
    elif failure == "unhealthy":
        service.instances[0]["state"] = "error"
    elif failure == "missing_generation":
        del service.instances[0]["created_at"]
    elif failure == "missing_instance":
        service.instances.clear()
    else:
        service.runtime_contexts[20] = 4096
    service.calls.clear()
    code, result, _ = (
        plan(service, snapshot)
        if stage == "plan"
        else apply(service, tmp_path, candidate)
    )
    assert code != 0, result
    assert all(r.method == "GET" for r in service.calls)


def test_generic_change_does_not_claim_candidate_verification(service):
    service.instances[0]["state"] = "error"
    code, result, _ = plan(service)
    assert code == 0, result
    assert result["data"]["follow_up"]["candidate_verification"] == "not_requested"


def test_unsupported_candidate_is_rejected_before_put(service, tmp_path):
    snapshot = baseline(service, tmp_path)
    code, result, _ = plan(service, snapshot, {"backend": "SGLang"})
    assert code != 0, result
    assert all(r.method == "GET" for r in service.calls)


def test_baseline_configuration_must_match_current_deployment(service, tmp_path):
    snapshot = baseline(service, tmp_path)
    service.model["replicas"] = 2
    code, result, _ = plan(service, snapshot)
    assert code != 0, result
    assert result["errors"][0]["details"]["reason"] == "candidate_baseline_mismatch"


def test_changed_runtime_generation_requires_replanning(service, tmp_path):
    snapshot = baseline(service, tmp_path)
    code, candidate, _ = plan(service, snapshot)
    assert code == 0, candidate
    service.instances[0]["restart_count"] += 1
    code, result, _ = apply(service, tmp_path, candidate)
    assert code != 0, result
    assert result["errors"][0]["details"]["reason"] == "candidate_runtime_drift"
    assert all(r.method == "GET" for r in service.calls)


def test_route_impact_rechecked_after_runtime_preflight(service, tmp_path):
    snapshot = baseline(service, tmp_path)
    code, candidate, _ = plan(service, snapshot)
    assert code == 0, candidate
    service.log_hook = service.add_production_route
    code, result, _ = apply(service, tmp_path, candidate)
    assert code != 0, result
    assert all(r.method == "GET" for r in service.calls)


@pytest.mark.parametrize("failure", ["deleted", "replaced"])
def test_candidate_baseline_file_must_survive_until_apply(service, tmp_path, failure):
    snapshot = baseline(service, tmp_path)
    code, candidate, _ = plan(service, snapshot)
    assert code == 0, candidate
    Path(snapshot).unlink()
    if failure == "replaced":
        baseline(service, tmp_path)
    service.calls.clear()
    code, result, _ = apply(service, tmp_path, candidate)
    assert code != 0, result
    assert result["errors"][0]["details"]["reason"] == (
        "snapshot_read_failed" if failure == "deleted" else "candidate_baseline_drift"
    )
    assert all(r.method == "GET" for r in service.calls)


@pytest.mark.parametrize("field", ["model_id", "route_id", "id"])
def test_incomplete_unselected_target_blocks_plan(service, field):
    service.add_production_route()
    del service.targets[-1][field]
    code, result, _ = plan(service)
    assert code != 0, result
    assert all(r.method == "GET" for r in service.calls)


def test_configured_custom_version_does_not_require_a_build_digest(service, tmp_path):
    service.model["backend_version"] = "custom-local"
    snapshot = baseline(service, tmp_path)
    code, result, _ = plan(service, snapshot)
    assert code == 0, result
    assert result["data"]["configuration_before"]["backend_version"] == "custom-local"
    assert result["data"]["follow_up"]["candidate_verification"] == "preflight_observed"
