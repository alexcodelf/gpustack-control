"""Live acceptance rejects superficial success and cross-plan runtime evidence."""

from __future__ import annotations

import copy

import pytest

from tests.live.runtime_result_assertions import check_verification


@pytest.fixture
def pair():
    identity = {"model_id": 10, "route_id": 7, "server_url": "https://gpu.invalid"}
    configuration = {
        "replicas": 1,
        "env": {"OMP_NUM_THREADS": "1"},
        "backend_parameters": ["--max-model-len=256", "--enforce-eager"],
    }
    plan = {
        "plan_kind": "model_change",
        "plan_id": "plan-test",
        "plan_hash": "abc",
        "target_identity": identity,
        "configuration_after": configuration,
        "configuration_after_revision": {"hash": "config-hash"},
    }
    runtime = {
        "status": "matched",
        "binding": {
            "configuration_revision_hash": "config-hash",
            "identity": copy.deepcopy(identity),
        },
        "instances": [
            {
                "status": "matched",
                "generation": {"id": 20, "model_id": 10, "restart_count": 0},
                "checks": [
                    {"field": name, "status": "matched"}
                    for name in (
                        "max-model-len",
                        "gpu-memory-utilization",
                        "max-num-seqs",
                        "max-num-batched-tokens",
                        "enforce-eager",
                    )
                ],
            }
        ],
    }
    data = {
        "runtime_success": True,
        "verification_phase": "completed",
        "plan_id": "plan-test",
        "plan_hash": "abc",
        "identity": copy.deepcopy(identity),
        "remote_write": False,
        "remote_consumption_unknown": False,
        "inference_request_count": 1,
        "configuration": {
            "status": "matched",
            "revision": {"configuration": copy.deepcopy(configuration)},
        },
        "smoke": {
            "smoke_success": True,
            "request_count": 1,
            "http_status": 200,
            "response_content_length": 2,
            "route": {"route_id": 7},
        },
        "runtime_configuration": runtime,
        "final_runtime_configuration": copy.deepcopy(runtime),
    }
    return data, plan


def test_complete_candidate_verification(pair):
    proof = check_verification(*pair)
    assert proof["runtime_success"] is True
    assert proof["instance_ids"] == [20]
    assert proof["environment_process_effect"] == "not_verified"


def test_restore_success_is_selected_by_plan_not_command_name(pair):
    data, plan = pair
    plan["plan_kind"] = "restore"
    data["restore_success"] = data.pop("runtime_success")
    assert check_verification(data, plan)["restore_success"] is True
    del data["restore_success"]
    data["runtime_success"] = True
    with pytest.raises(AssertionError):
        check_verification(data, plan)


@pytest.mark.parametrize(
    "path,value",
    [
        (("runtime_success",), False),
        (("verification_phase",), "readiness"),
        (("plan_hash",), "different"),
        (("identity", "model_id"), 999),
        (("identity", "route_id"), 8),
        (("remote_write",), True),
        (("remote_consumption_unknown",), True),
        (("inference_request_count",), True),
        (("inference_request_count",), 0),
        (("configuration", "status"), "unknown"),
        (("configuration", "revision", "configuration", "env"), {}),
        (("smoke", "route", "route_id"), 8),
        (("smoke", "response_content_length"), 0),
        (("smoke", "response_content_length"), True),
        (("smoke", "http_status"), 500),
        (("runtime_configuration", "status"), "unknown"),
        (("runtime_configuration", "binding", "configuration_revision_hash"), "old"),
        (("final_runtime_configuration", "instances"), []),
    ],
)
def test_incomplete_or_unrelated_proof_is_not_a_pass(pair, path, value):
    data, plan = pair
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(AssertionError):
        check_verification(data, plan)


@pytest.mark.parametrize(
    "change", ["missing_check", "duplicate_check", "mismatch", "generation"]
)
def test_parameter_and_generation_evidence_are_required(pair, change):
    data, plan = pair
    instance = data["final_runtime_configuration"]["instances"][0]
    if change == "missing_check":
        instance["checks"].pop()
    elif change == "duplicate_check":
        instance["checks"].append(copy.deepcopy(instance["checks"][0]))
    elif change == "mismatch":
        instance["checks"][0]["status"] = "mismatched"
    else:
        instance["generation"]["restart_count"] = 1
    with pytest.raises(AssertionError):
        check_verification(data, plan)
