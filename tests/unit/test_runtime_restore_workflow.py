from __future__ import annotations

import copy

import pytest

from tests.unit.cli_runtime_support import save
from tests.unit.recovery_workflow_support import invoke
from tests.unit.rollout_support import Service, deletions

ACTIVE_LORA = [
    {
        "lora_name": "demo_adapter",
        "source": "local_path",
        "local_path": "/models/adapter",
    }
]


def prepare_restore(tmp_path, baseline_settings, candidate_settings):
    service = Service()
    service.model["backend_parameters"][0] = "--max-model-len=131072"
    service.model["meta"]["max_model_len"] = 131072
    service.model.update(copy.deepcopy(baseline_settings))
    baseline = str(tmp_path / "baseline.json")
    code, saved, _ = invoke(
        service.client,
        ["models", "snapshot", "create", "demo", "--save-to", baseline],
    )
    assert code == 0, saved
    assert saved["data"]["snapshot"]["restoration_complete"] is True
    assert all(
        saved["data"]["snapshot"]["configuration"][field] == value
        for field, value in baseline_settings.items()
    )
    service.model.update(copy.deepcopy(candidate_settings))
    code, planned, _ = invoke(
        service.client, ["models", "restore-plan", "--snapshot-file", baseline]
    )
    assert code == 0, planned
    plan = planned["data"]["plan"]
    assert plan["changes"] == baseline_settings
    assert plan["change_effect"]["instance_replacement_required"] is True
    plan_file = save(tmp_path / "restore.json", planned)
    code, applied, _ = invoke(
        service.client, ["deploy", "apply", "-f", plan_file, "--confirm"]
    )
    assert code == 0, applied
    assert applied["data"]["request_outcome"] == "succeeded"
    assert all(
        service.model[field] == value for field, value in baseline_settings.items()
    )
    receipt_file = save(tmp_path / "restore-receipt.json", applied)
    rollout_file = str(tmp_path / "recovery.json")
    code, rollout, _ = invoke(
        service.client,
        [
            "models",
            "rollout",
            "plan",
            "-f",
            receipt_file,
            "--purpose",
            "recovery",
            "--save-to",
            rollout_file,
        ],
    )
    assert code == 0, rollout
    code, rolled, _ = invoke(
        service.client,
        [
            "models",
            "rollout",
            "apply",
            "-f",
            rollout_file,
            "--confirm",
            "--allow-downtime",
            "--wait-timeout",
            "2",
        ],
    )
    assert code == 0, rolled
    assert deletions(service) == ["/v2/model-instances/20"]
    assert service.instances[0]["id"] == 120
    verify_args = [
        "models",
        "restore-verify",
        "-f",
        receipt_file,
        "--rollout-file",
        rollout_file,
        "--api-key-stdin",
    ]
    return service, plan, verify_args


@pytest.mark.parametrize("baseline_env", [None, {}, {"OMP_NUM_THREADS": "1"}])
def test_env_restore_verifies_replacement_without_claiming_process_values(
    tmp_path, baseline_env
):
    service, plan, args = prepare_restore(
        tmp_path,
        {"env": baseline_env},
        {"env": {"OMP_NUM_THREADS": "4", "NATIVE_SETTING": "value"}},
    )
    service.calls.clear()
    code, result, _ = invoke(service.client, args, key="scoped-test")
    assert code == 0, result
    report = result["data"]
    assert report["restore_success"] is True
    assert report["verification_phase"] == "completed"
    assert report["configuration"]["status"] == "matched"
    assert report["inference_request_count"] == 1
    assert report["remote_consumption_unknown"] is False
    assert report["readiness"]["wait"]["completed"] is True
    assert report["smoke"]["smoke_success"] is True
    assert plan["follow_up"]["runtime_verification"]["status"] == "requires_observation"
    for key in ("runtime_configuration", "final_runtime_configuration"):
        runtime = report[key]
        assert runtime["status"] == "matched"
        assert runtime["scope"] == "explicit_vllm_backend_parameters_and_speculation"
        assert runtime["unverified_runtime_fields"] == [
            "env." + name for name in sorted(baseline_env or {})
        ]
        assert (
            runtime["binding"]["configuration_revision_hash"]
            == plan["configuration_after_revision"]["hash"]
        )
        assert runtime["instances"][0]["generation"]["id"] == 120
        assert all(
            not check["field"].startswith("env")
            for instance in runtime["instances"]
            for check in instance["checks"]
        )
    assert all(r.method in {"GET", "POST"} for r in service.calls)
    assert len([r for r in service.calls if r.method == "POST"]) == 1


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("configuration_drift", "restore_configuration_mismatched"),
        ("missing_logs", "runtime_configuration_unknown"),
        ("wrong_logs", "runtime_configuration_mismatched"),
        ("old_generation", "rollout_generation_unverified"),
        ("missing_rollout", "runtime_rollout_evidence_required"),
        ("post_smoke_drift", "restore_configuration_mismatched"),
    ],
)
def test_env_restore_failure_retains_apply_and_inference_accounting(
    tmp_path, monkeypatch, failure, reason
):
    service, _, args = prepare_restore(
        tmp_path, {"env": {"OMP_NUM_THREADS": "1"}}, {"env": {"OMP_NUM_THREADS": "4"}}
    )
    if failure == "configuration_drift":
        service.model["env"] = {"OMP_NUM_THREADS": "9"}
    elif failure == "missing_logs":
        service.log_mode = "missing"
    elif failure == "wrong_logs":
        service.log_mode = "wrong"
    elif failure == "old_generation":
        service.instances = [service.instance(20)]
    elif failure == "missing_rollout":
        start = args.index("--rollout-file")
        del args[start : start + 2]
    else:
        handler = service.handler

        def drift_after_smoke(request):
            response = handler(request)
            if request.url.path == "/v1/chat/completions":
                service.model["env"] = {"OMP_NUM_THREADS": "9"}
            return response

        monkeypatch.setattr(service, "handler", drift_after_smoke)
    service.calls.clear()
    code, result, _ = invoke(service.client, args, key="scoped-test")
    assert code == 6, result
    assert result["errors"][0]["details"]["reason"] == reason
    report = result["data"]
    assert report["restore_success"] is False
    assert report["apply"]["request_outcome"] == "succeeded"
    assert report["remote_write"] is False
    assert report["inference_request_count"] == int(failure == "post_smoke_drift")
    assert report["remote_consumption_unknown"] is False
    if failure == "post_smoke_drift":
        assert report["smoke"]["smoke_success"] is True
        assert report["runtime_configuration"]["unverified_runtime_fields"] == [
            "env.OMP_NUM_THREADS"
        ]
    assert all(r.method in {"GET", "POST"} for r in service.calls)
    assert len([r for r in service.calls if r.method == "POST"]) == (
        int(failure == "post_smoke_drift")
    )


@pytest.mark.parametrize(
    "field,disabled,active",
    [
        ("extended_kv_cache", None, {"enabled": True}),
        ("extended_kv_cache", {}, {"enabled": True}),
        ("extended_kv_cache", {"enabled": False}, {"enabled": True}),
        ("lora_list", None, ACTIVE_LORA),
        ("lora_list", [], ACTIVE_LORA),
    ],
)
def test_restore_disabled_runtime_features_keeps_rollout_and_startup_checks(
    tmp_path, field, disabled, active
):
    service, plan, args = prepare_restore(tmp_path, {field: disabled}, {field: active})
    assert plan["follow_up"]["runtime_verification"]["status"] == "requires_observation"
    service.calls.clear()
    code, result, _ = invoke(service.client, args, key="scoped-test")
    assert code == 0, result
    report = result["data"]
    assert report["restore_success"] is True
    assert report["configuration"]["status"] == "matched"
    assert report["inference_request_count"] == 1
    for key in ("runtime_configuration", "final_runtime_configuration"):
        runtime = report[key]
        assert runtime["status"] == "matched"
        assert runtime["scope"] == "explicit_vllm_backend_parameters_and_speculation"
        assert runtime["instances"][0]["generation"]["id"] == 120
    assert all(r.method in {"GET", "POST"} for r in service.calls)


@pytest.mark.parametrize(
    "field,active,disabled",
    [
        ("extended_kv_cache", {"enabled": True}, {"enabled": False}),
        ("lora_list", ACTIVE_LORA, []),
    ],
)
def test_active_runtime_features_remain_unsupported_on_restore_and_candidate(
    tmp_path, field, active, disabled
):
    import json

    service, _, args = prepare_restore(tmp_path, {field: active}, {field: disabled})
    service.calls.clear()
    code, result, _ = invoke(service.client, args, key="scoped-test")
    assert code == 6, result
    assert (
        result["errors"][0]["details"]["reason"] == "runtime_verification_unsupported"
    )
    assert result["errors"][0]["details"]["fields"] == [field]
    assert result["data"]["restore_success"] is False
    assert result["data"]["apply"]["request_outcome"] == "succeeded"
    assert result["data"]["inference_request_count"] == 0
    assert all(r.method == "GET" for r in service.calls)
    service.calls.clear()
    code, candidate, _ = invoke(
        service.client,
        [
            "deploy",
            "plan",
            "--baseline-snapshot",
            str(tmp_path / "baseline.json"),
            "--change-json",
            json.dumps({"backend_parameters": ["--max-num-seqs=8"]}),
        ],
    )
    assert code == 6, candidate
    details = candidate["errors"][0]["details"]
    assert details["reason"] == "candidate_runtime_unsupported"
    assert details["unsupported_fields"]["baseline"] == [field]
    assert all(r.method == "GET" for r in service.calls)
