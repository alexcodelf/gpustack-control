"""Incident recovery through the public CLI and an external HTTP substitute."""

from __future__ import annotations

import json
from io import StringIO
from unittest.mock import patch

import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings
from tests.unit.configuration_support import RUNTIME_METADATA, RUNTIME_PARAMETERS
from tests.unit.rollout_support import Service, deletions


def cli(service, *args, key="", pretty=False):
    stdout, stderr = StringIO(), StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("https://gpu.example", "management-test"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=service.client),
        patch.dict("os.environ", {"GPUSTACK_INFERENCE_API_KEY": ""}),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
        patch("sys.stdin", StringIO(key)),
    ):
        code = main([*map(str, args), "--output", "pretty" if pretty else "json"])
    assert "management-test" not in stdout.getvalue()
    assert "scoped-test" not in stdout.getvalue()
    return (
        code,
        stdout.getvalue() if pretty else json.loads(stdout.getvalue()),
        stderr.getvalue(),
    )


def save(directory, name, value):
    path = directory / name
    path.write_text(json.dumps(value), encoding="utf-8")
    path.chmod(0o600)
    return path


def restored_candidate(service, directory, *, states=("error",)):
    snapshot = directory / "baseline.json"
    code, payload, _ = cli(
        service,
        "models",
        "snapshot",
        "create",
        "--route",
        "demo",
        "--save-to",
        snapshot,
    )
    assert code == 0, payload
    code, candidate, _ = cli(
        service,
        "deploy",
        "plan",
        "--model-id",
        "10",
        "--route-id",
        "7",
        "--change-json",
        json.dumps(
            {
                "backend_parameters": [
                    "--max-model-len=131072",
                    *RUNTIME_PARAMETERS[1:],
                ],
                "meta": {**RUNTIME_METADATA, "max_model_len": 131072},
            }
        ),
    )
    assert code == 0, candidate
    candidate_path = save(directory, "candidate.json", candidate)
    code, applied, _ = cli(
        service, "deploy", "apply", "--plan-file", candidate_path, "--confirm"
    )
    assert code == 0, applied
    for instance, state in zip(service.instances, states, strict=True):
        instance["state"] = state
    service.model["ready_replicas"] = sum(s == "running" for s in states)
    # An incident route cannot answer the preflight. This remains false through repair.
    service.key_ok = False
    code, restore, _ = cli(
        service, "models", "restore-plan", "--snapshot-file", snapshot
    )
    assert code == 0, restore
    plan = save(directory, "restore.json", restore)
    code, applied, _ = cli(service, "deploy", "apply", "--plan-file", plan, "--confirm")
    assert code == 0, applied
    receipt = save(directory, "restored.json", applied)
    return snapshot, plan, receipt


def test_failed_candidate_can_be_repaired_without_inference_credentials(tmp_path):
    service = Service()
    try:
        snapshot, plan, receipt = restored_candidate(service, tmp_path)
        record = tmp_path / "recovery.json"
        code, planned, _ = cli(
            service,
            "models",
            "rollout",
            "plan",
            "--plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--save-to",
            record,
            "--purpose",
            "recovery",
            "--snapshot-file",
            snapshot,
        )
        assert code == 0, planned
        assert planned["data"]["rollout"]["spec"]["purpose"] == "recovery"
        service.journal = record
        code, repaired, _ = cli(
            service,
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            record,
            "--confirm",
            "--allow-downtime",
            "--wait-timeout",
            "3",
            "--wait-interval",
            "0.01",
        )
        assert code == 0, repaired
        assert repaired["data"]["rollout"]["phase"] == "complete"
        assert "restore_success" not in repaired["data"]
        assert repaired["data"]["runtime_configuration"]["status"] == "unknown"
        assert deletions(service) == ["/v2/model-instances/20"]
        assert not any(r.method == "POST" for r in service.calls)
        assert service.model["backend_parameters"] == RUNTIME_PARAMETERS
        assert service.instances[0]["state"] == "running"
    finally:
        service.http.close()


def recovery_record(service, directory, states):
    snapshot, plan, receipt = restored_candidate(service, directory, states=states)
    record = directory / "recovery.json"
    code, payload, _ = cli(
        service,
        "models",
        "rollout",
        "plan",
        "--plan-file",
        plan,
        "--apply-result-file",
        receipt,
        "--save-to",
        record,
        "--purpose",
        "recovery",
        "--snapshot-file",
        snapshot,
    )
    assert code == 0, payload
    service.journal = record
    return record, snapshot, plan, receipt


@pytest.mark.parametrize(
    "states", [("error", "error"), ("running", "error"), ("error", "starting", "error")]
)
def test_recovery_waits_for_new_replacement_not_all_unrecovered_old_instances(
    tmp_path, states
):
    service = Service(len(states))
    try:
        record, _, _, _ = recovery_record(service, tmp_path, states)
        code, result, _ = cli(
            service,
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            record,
            "--confirm",
            "--allow-downtime",
            "--wait-timeout",
            "3",
            "--wait-interval",
            "0.01",
        )
        assert code == 0, result
        assert result["data"]["rollout"]["phase"] == "complete"
        assert deletions(service) == [
            f"/v2/model-instances/{20 + i}" for i in range(len(states))
        ]
        assert not any(r.method == "POST" for r in service.calls)
        code, repeated, _ = cli(
            service,
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            record,
            "--confirm",
            "--allow-downtime",
        )
        assert code == 0 and repeated["data"]["remote_write"] is False
        assert len(deletions(service)) == len(states)
    finally:
        service.http.close()


@pytest.mark.parametrize(
    "options,expected",
    [
        ([], 6),
        (["--confirm"], 6),
        (["--confirm", "--allow-downtime", "--api-key-stdin"], 2),
    ],
)
def test_recovery_confirmation_and_credential_boundary(tmp_path, options, expected):
    service = Service(2)
    try:
        record, _, _, _ = recovery_record(service, tmp_path, ("error", "error"))
        before = record.read_bytes()
        code, _, _ = cli(
            service,
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            record,
            *options,
            key="scoped-test",
        )
        assert code == expected
        assert not deletions(service)
        assert record.read_bytes() == before
    finally:
        service.http.close()


@pytest.mark.parametrize(
    "drift",
    ["configuration", "target", "generation", "extra_instance", "missing_instance"],
)
def test_recovery_never_waives_identity_or_configuration_drift(tmp_path, drift):
    service = Service()
    try:
        record, _, _, _ = recovery_record(service, tmp_path, ("error",))
        if drift == "configuration":
            service.model["meta"]["max_model_len"] = 4096
        elif drift == "target":
            service.targets[0]["weight"] = 10
        elif drift == "generation":
            service.instances[0]["restart_count"] += 1
        elif drift == "extra_instance":
            service.instances.append(service.instance(999))
        else:
            service.instances = []
        code, result, _ = cli(
            service,
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            record,
            "--confirm",
            "--allow-downtime",
        )
        assert code != 0, result
        assert not deletions(service)
    finally:
        service.http.close()


def test_recovery_uncertain_delete_is_observation_only_on_resume(tmp_path):
    service = Service()
    try:
        record, _, _, _ = recovery_record(service, tmp_path, ("error",))
        service.mode = "lost"
        args = (
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            record,
            "--confirm",
            "--allow-downtime",
        )
        code, failed, _ = cli(service, *args)
        assert (
            code == 6
            and failed["errors"][0]["details"]["reason"]
            == "rollout_delete_outcome_unknown"
        )
        code, resumed, _ = cli(service, *args)
        assert code == 0 and resumed["data"]["remote_write"] is False
        assert deletions(service) == ["/v2/model-instances/20"]
        assert not any(r.method == "POST" for r in service.calls)
    finally:
        service.http.close()


@pytest.mark.parametrize(
    "case", ["no_snapshot", "wrong_snapshot", "candidate_plan", "normal_update"]
)
def test_recovery_plan_is_not_an_unrestricted_force_switch(tmp_path, case):
    service = Service()
    try:
        snapshot, plan, receipt = restored_candidate(service, tmp_path)
        args = [
            "models",
            "rollout",
            "plan",
            "--plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--save-to",
            tmp_path / "recovery.json",
        ]
        if case != "normal_update":
            args += ["--purpose", "recovery"]
        if case == "wrong_snapshot":
            other = tmp_path / "other.json"
            code, _, _ = cli(
                service,
                "models",
                "snapshot",
                "create",
                "--route",
                "demo",
                "--save-to",
                other,
            )
            assert code == 0
            args += ["--snapshot-file", other]
        elif case == "candidate_plan":
            args[args.index("--plan-file") + 1] = tmp_path / "candidate.json"
            args += ["--snapshot-file", snapshot]
        elif case == "normal_update":
            pass  # default still requires healthy old replicas
        code, result, _ = cli(service, *args)
        assert code != 0, result
        assert not (tmp_path / "recovery.json").exists()
        assert not deletions(service)
    finally:
        service.http.close()


def test_legacy_v1_rollout_remains_normal_update(tmp_path):
    from gpustack_ctl.models.configuration_identity import configuration_digest

    service = Service()
    try:
        _, _, record = service.prepare(tmp_path)
        value = json.loads(record.read_text())
        value["version"] = 1
        value["spec"].pop("purpose")
        value["spec"].pop("recovery")
        value["spec_hash"] = configuration_digest(value["spec"])
        value["record_hash"] = configuration_digest(
            {k: v for k, v in value.items() if k != "record_hash"}
        )
        record.write_text(json.dumps(value))
        code, _, _ = cli(
            service,
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            record,
            "--confirm",
            "--allow-downtime",
        )
        assert code == 2 and not deletions(
            service
        )  # a v1 record still needs inference credentials
        code, result, _ = cli(
            service,
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            record,
            "--confirm",
            "--allow-downtime",
            "--api-key-stdin",
            key="scoped-test",
        )
        assert code == 0, result
        assert result["data"]["rollout"]["version"] == 1
        assert "purpose" not in json.loads(record.read_text())["spec"]
    finally:
        service.http.close()
