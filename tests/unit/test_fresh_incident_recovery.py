"""Incident tests may restore a baseline, never replay uncertain old deletions."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.live.fresh_incident_recovery import recover_failed_candidate


@pytest.mark.parametrize("fault", [None, "success", "runtime", "count"])
def test_runtime_verifier_respects_restore_plan_result_shape(tmp_path, fault):
    from tests.live.fresh_incident_recovery import verify_recovered_baseline

    (tmp_path / "incident-restore-plan.json").write_text(
        json.dumps({"plan_kind": "restore"})
    )
    result = {
        "restore_success": fault != "success",
        "verification_phase": "completed",
        "configuration": {"status": "matched"},
        "runtime_configuration": {
            "status": "unknown" if fault == "runtime" else "matched"
        },
        "inference_request_count": 0 if fault == "count" else 1,
    }
    calls = []

    def case(command, scenario, procedure, *, success_status):
        assert command == "models runtime verify"
        assert success_status == "partial"
        proof = procedure()
        assert proof["restore_success"] is True

    def data(*args, **kwargs):
        calls.append(args)
        return result

    run = SimpleNamespace(
        directory=tmp_path,
        state={"facts": {"inference_key_file": "/private/key"}},
        data=data,
        case=case,
    )
    if fault is None:
        verify_recovered_baseline(run)
    else:
        with pytest.raises(AssertionError):
            verify_recovered_baseline(run)
    assert len(calls) == 1
    assert calls[0][:3] == ("models", "runtime", "verify")


def fixture(tmp_path, *, deletion="accepted", instances=None):
    config = {
        "backend_parameters": ["--max-model-len=512", "--enforce-eager"],
        "env": {"OMP_NUM_THREADS": "1"},
    }
    snapshot = {
        "restoration_complete": True,
        "identity": {"model_id": 44},
        "configuration": config,
    }
    (tmp_path / "baseline-snapshot.json").write_text(json.dumps(snapshot))
    journal = {
        "spec": {"identity": {"model_id": 44}, "old_instances": [{"id": 106}]},
        "deletions": {"106": deletion},
    }
    (tmp_path / "runtime-rollout.json").write_text(json.dumps(journal))
    calls = []
    cases = []

    def data(*args, **kwargs):
        calls.append((args, kwargs))
        if args[:3] == ("models", "rollout", "status"):
            return {
                "current_instances": instances
                if instances is not None
                else [{"id": 107}]
            }
        if args[:2] == ("models", "restore-plan"):
            return {
                "plan": {
                    "plan_kind": "restore",
                    "configuration_after": config,
                    "target_identity": {"model_id": 44},
                    "plan_id": "p",
                    "plan_hash": "hash",
                }
            }
        if args[:2] == ("deploy", "apply"):
            return {"verification": {"configuration": "matched"}}
        if args[:3] == ("models", "rollout", "plan"):
            (tmp_path / "incident-recovery-rollout.json").write_text(
                json.dumps(
                    {
                        "spec": {
                            "identity": {"model_id": 44},
                            "old_instances": [{"id": 107}],
                        }
                    }
                )
            )
            return {}
        if args[:3] == ("models", "rollout", "apply"):
            return {
                "operation_phase": "completed",
                "inference_requests": 0,
                "rollout": {"replacements": [{"id": 108}]},
            }
        if args[:2] == ("models", "restore-verify"):
            return {
                "restore_success": True,
                "configuration": {"revision": {"configuration": config}},
                "runtime_configuration": {"status": "matched"},
                "inference_request_count": 1,
            }
        raise AssertionError("Unexpected call")

    def case(command, scenario, procedure):
        proof = procedure()
        cases.append((command, proof))
        return True

    run = SimpleNamespace(
        directory=tmp_path,
        state={"facts": {"inference_key_file": "/private/test.key"}},
        owned=lambda kind, label: {"id": 44},
        data=data,
        case=case,
        persist=lambda: None,
    )
    return run, calls, cases


@pytest.mark.parametrize("deletion", ["pending", "unknown", "rejected"])
def test_uncertain_original_deletion_cannot_be_replaced_with_new_recovery(
    tmp_path, deletion
):
    run, calls, _ = fixture(tmp_path, deletion=deletion)
    with pytest.raises(AssertionError, match="Unresolved"):
        recover_failed_candidate(run)
    assert not calls


@pytest.mark.parametrize("instances", [[], [{"id": 106}]])
def test_missing_or_not_yet_deleted_generation_stops_before_recovery_write(
    tmp_path, instances
):
    run, calls, _ = fixture(tmp_path, instances=instances)
    with pytest.raises(AssertionError):
        recover_failed_candidate(run)
    assert len(calls) == 1
    assert calls[0][0][:3] == ("models", "rollout", "status")


def test_success_uses_a_distinct_recovery_journal_and_retains_original_failure(
    tmp_path,
):
    run, calls, cases = fixture(tmp_path)
    original = (tmp_path / "runtime-rollout.json").read_bytes()
    recover_failed_candidate(run)
    assert (tmp_path / "runtime-rollout.json").read_bytes() == original
    replacements = [
        args for args, _ in calls if args[:3] == ("models", "rollout", "apply")
    ]
    assert len(replacements) == 1
    assert replacements[0][4].name == "incident-recovery-rollout.json"
    assert "--api-key-file" not in replacements[0]
    assert cases[-1][0] == "models restore-verify"
    assert cases[-1][1]["restore_success"] is True
    assert cases[-1][1]["environment_process_effect"] == "not_verified"
