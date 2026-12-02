"""Deletion lifecycle and runtime proof through real domain/HTTP seams."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from gpustack_ctl.core.errors import CLIError
from gpustack_ctl.models.restoration_verification import verify_restoration
from gpustack_ctl.runtime.instance_rollout import (
    verify_rollout_runtime,
)
from gpustack_ctl.runtime.rollout_store import RolloutStore, locked_rollout
from gpustack_ctl.runtime.runtime_configuration import parse_runtime_startup
from tests.unit.configuration_support import (
    RUNTIME_METADATA,
    RUNTIME_PARAMETERS,
    startup_logs,
)
from tests.unit.rollout_support import Service, deletions, execute


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--seed=42", "--native-option", "value"],
        ["--native-option", "value", "--seed", "42"],
    ],
)
def test_rollout_and_current_observation_keep_the_same_unverified_fields(
    tmp_path, extra
):
    from gpustack_ctl.deploy.deployment_change import (
        apply_model_change_plan,
        build_model_change_plan,
    )
    from gpustack_ctl.models.model_observation import ModelSelector
    from gpustack_ctl.runtime.instance_rollout import prepare_rollout
    from gpustack_ctl.runtime.runtime_observation import observe_current_runtime

    service = Service()
    service.model["env"] = {"OMP_NUM_THREADS": "1"}
    plan, _ = build_model_change_plan(
        service.client,
        selector=ModelSelector(model_id=10),
        changes={
            "backend_parameters": [
                "--max-model-len=131072",
                *RUNTIME_PARAMETERS[1:],
                *extra,
            ],
            "meta": {**RUNTIME_METADATA, "max_model_len": 131072},
        },
        server_url=str(service.http.base_url),
        organization_id=None,
    )
    applied, _ = apply_model_change_plan(service.client, plan=plan, confirmed=True)
    path = tmp_path / "rollout.json"
    prepare_rollout(service.client, plan=plan, applied_result=applied, path=str(path))
    service.journal = path
    execute(service, path)
    rolled = verify_rollout_runtime(
        service.client, path=str(path), plan=plan, applied_result=applied
    )
    current = observe_current_runtime(
        service.client,
        identity=plan["target_identity"],
        revision=plan["configuration_after_revision"],
    )
    expected = ["env.OMP_NUM_THREADS"]
    if extra:
        expected += ["backend_parameters.native-option", "backend_parameters.seed"]
    assert rolled["status"] == current["status"] == "matched"
    assert rolled["unverified_runtime_fields"] == expected
    assert current["unverified_runtime_fields"] == expected
    checked = {
        check["field"]
        for instance in rolled["instances"]
        for check in instance["checks"]
    }
    assert "seed" not in checked
    assert "native-option" not in checked


@pytest.mark.parametrize("replicas", [1, 2, 3])
def test_serial_rollout_only_deletes_fixed_old_set_and_is_idempotent(
    tmp_path, replicas
):
    service = Service(replicas)
    plan, applied, path = service.prepare(tmp_path)
    result = execute(service, path)
    assert result["rollout"]["phase"] == "complete"
    assert result["runtime_verification"] == "required"
    assert deletions(service) == [
        f"/v2/model-instances/{20 + n}" for n in range(replicas)
    ]
    execute(service, path)
    assert len(deletions(service)) == replicas
    evidence = verify_rollout_runtime(
        service.client, path=str(path), plan=plan, applied_result=applied
    )
    assert evidence["status"] == "matched"
    assert len(evidence["instances"]) == replicas
    assert (
        "management-test" not in path.read_text()
        and "scoped-test" not in path.read_text()
    )


@pytest.mark.parametrize(
    "failure", ["missing_key", "management_key", "bad_key", "no_confirm", "no_downtime"]
)
def test_preflight_failures_send_zero_deletions(tmp_path, failure):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    options = {}
    if failure == "missing_key":
        options["inference_api_key"] = ""
    if failure == "management_key":
        options["inference_api_key"] = "management-test"
    if failure == "bad_key":
        service.key_ok = False
    if failure == "no_confirm":
        options["confirmed"] = False
    if failure == "no_downtime":
        options["allow_downtime"] = False
    with pytest.raises(CLIError):
        execute(service, path, **options)
    assert not deletions(service)
    assert set(json.loads(path.read_text())["deletions"].values()) == {"pending"}


def test_lost_delete_response_resumes_by_observation_never_repeating_delete(tmp_path):
    service = Service(2)
    _, _, path = service.prepare(tmp_path)
    service.mode = "lost"
    with pytest.raises(CLIError) as caught:
        execute(service, path)
    assert caught.value.details["reason"] == "rollout_delete_outcome_unknown"
    assert json.loads(path.read_text())["deletions"]["20"] == "intent"
    execute(service, path)
    assert deletions(service) == ["/v2/model-instances/20", "/v2/model-instances/21"]


def test_stuck_instance_timeout_and_resume_do_not_repeat_delete(tmp_path):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    service.mode = "stuck"
    with pytest.raises(CLIError):
        execute(service, path, timeout_seconds=0.15)
    with pytest.raises(CLIError):
        execute(service, path, timeout_seconds=0.15)
    assert deletions(service) == ["/v2/model-instances/20"]
    service.instances = [service.instance(120)]
    assert execute(service, path)["rollout"]["phase"] == "complete"
    assert len(deletions(service)) == 1


def test_explicit_rejection_keeps_classification_and_blocks_resume(tmp_path):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    service.mode = "rejected"
    with pytest.raises(CLIError) as caught:
        execute(service, path)
    assert caught.value.details["status_code"] == 403
    with pytest.raises(CLIError):
        execute(service, path)
    assert len(deletions(service)) == 1


@pytest.mark.parametrize(
    "drift", ["configuration", "target", "generation", "extra_instance"]
)
def test_drift_before_rollout_is_never_turned_into_new_deletion_target(tmp_path, drift):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    if drift == "configuration":
        service.model["meta"]["max_model_len"] = 100
    if drift == "target":
        service.targets[0]["weight"] = 10
    if drift == "generation":
        service.instances[0]["restart_count"] = 1
    if drift == "extra_instance":
        service.instances.append(service.instance(999))
    with pytest.raises(CLIError):
        execute(service, path)
    assert not deletions(service)


def test_storage_failure_before_intent_prevents_mutation(tmp_path):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    with patch.object(RolloutStore, "save", side_effect=OSError("disk unavailable")):
        with pytest.raises((CLIError, OSError)):
            execute(service, path)
    assert not deletions(service)


def test_concurrent_or_nonprivate_record_is_rejected(tmp_path):
    service = Service()
    _, _, path = service.prepare(tmp_path)
    with locked_rollout(str(path)):
        with pytest.raises(CLIError):
            execute(service, path)
    path.chmod(0o644)
    with pytest.raises(CLIError):
        execute(service, path)
    assert not deletions(service)


@pytest.mark.parametrize("mode", ["wrong", "missing", "restart"])
def test_runtime_proof_needs_matching_current_boot_records(tmp_path, mode):
    service = Service()
    plan, applied, path = service.prepare(tmp_path)
    execute(service, path)
    service.log_mode = mode
    if mode == "restart":
        service.log_hook = lambda: service.instances[0].update(restart_count=1)
    with pytest.raises(CLIError):
        verify_rollout_runtime(
            service.client, path=str(path), plan=plan, applied_result=applied
        )


def test_old_ready_instance_plus_smoke_does_not_prove_runtime(tmp_path):
    service = Service()
    plan, applied, _ = service.prepare(tmp_path)
    with pytest.raises(CLIError) as caught:
        verify_restoration(
            service.client,
            plan=plan,
            applied_result=applied,
            management_base_url="https://gpu.example",
            inference_api_key="scoped-test",
            allow_model_change=True,
        )
    assert caught.value.details["reason"] == "runtime_rollout_evidence_required"
    assert not any(r.method == "POST" for r in service.calls)


@pytest.mark.parametrize(
    "log_change", ["remove_engine", "duplicate_engine", "user_text", "secret_value"]
)
def test_startup_parser_does_not_promote_unrelated_or_ambiguous_text(log_change):
    config = {"backend": "vLLM", "backend_parameters": RUNTIME_PARAMETERS}
    log = startup_logs(262144)
    if log_change == "remove_engine":
        log = log.splitlines()[0]
    if log_change == "duplicate_engine":
        log += log.splitlines()[1]
    if log_change == "user_text":
        log = "user says max_seq_len=262144, kv_cache_dtype=fp8"
    if log_change == "secret_value":
        log = log.replace("kv_cache_dtype=fp8", "kv_cache_dtype=private-secret")
    result = parse_runtime_startup(config, log)
    assert result["status"] != "matched"
    assert "private-secret" not in json.dumps(result)


@pytest.mark.parametrize(
    "enabled,observed,expected",
    [(True, 2, "matched"), (True, 3, "mismatched"), (False, 2, "mismatched")],
)
def test_mtp_is_proved_from_effective_engine_config(enabled, observed, expected):
    config = {
        "backend": "vLLM",
        "backend_parameters": RUNTIME_PARAMETERS,
        "speculative_config": {
            "enabled": enabled,
            "algorithm": "mtp",
            "num_draft_tokens": 2,
            "draft_model": None,
        },
    }
    text = startup_logs(262144).replace(
        "speculative_config=None",
        f"speculative_config=SpeculativeConfig(method='mtp', model='/local/model', num_spec_tokens={observed})",
    )
    proof = parse_runtime_startup(config, text)
    assert proof["status"] == expected
    assert "/local/model" not in json.dumps(proof)


def test_embedded_startup_text_in_a_user_log_is_not_engine_evidence():
    text = "\n".join(
        "user input: " + line for line in startup_logs(262144).splitlines()
    )
    proof = parse_runtime_startup(
        {"backend": "vLLM", "backend_parameters": RUNTIME_PARAMETERS}, text
    )
    assert proof["status"] == "unknown"


def test_completed_rollout_and_fresh_runtime_and_smoke_succeed(tmp_path):
    service = Service()
    plan, applied, path = service.prepare(tmp_path)
    execute(service, path)
    result, _ = verify_restoration(
        service.client,
        plan=plan,
        applied_result=applied,
        management_base_url="https://gpu.example",
        inference_api_key="scoped-test",
        rollout_file=str(path),
        allow_model_change=True,
    )
    assert (
        result["runtime_success"]
        and result["runtime_configuration"]["status"] == "matched"
    )
