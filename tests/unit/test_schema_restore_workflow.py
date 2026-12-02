"""Exercise schema-aware recovery through the same CLI handlers as production."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gpustack_ctl.core.errors import CLIError
from gpustack_ctl.deploy.deployment_change import (
    apply_model_change_plan,
    build_restore_plan,
)
from gpustack_ctl.deploy.planner.contracts import compute_plan_hash
from gpustack_ctl.models.configuration_identity import configuration_digest
from gpustack_ctl.models.configuration_snapshot import load_snapshot
from tests.unit.configuration_support import legacy_model, schema_document
from tests.unit.recovery_workflow_support import invoke, service, snapshot_for


def rollout_for(client, plan, applied, tmp_path):
    from gpustack_ctl.runtime.instance_rollout import execute_rollout, prepare_rollout

    path = tmp_path / "rollout.json"
    prepare_rollout(client, plan=plan, applied_result=applied, path=str(path))
    execute_rollout(
        client,
        path=str(path),
        confirmed=True,
        allow_downtime=True,
        inference_api_key="scoped-test",
        timeout_seconds=3,
        interval_seconds=0.01,
    )
    client.rollout_file = str(path)


def test_full_cli_restore_plan_apply_verify_with_older_schema(tmp_path):
    model = legacy_model()
    model["ready_replicas"] = 1
    client, _, calls = service(model, schema_document())
    path = tmp_path / "snapshot.json"
    code, saved, _ = invoke(
        client,
        ["models", "snapshot", "create", "--route", "demo", "--save-to", str(path)],
    )
    assert code == 0 and saved["data"]["snapshot"]["restoration_complete"]
    assert saved["data"]["restoration"]["not_applicable_fields"] == [
        "gpu_type_selector",
        "revision_history_limit",
        "scaling_schedule",
    ]
    model["replicas"] = 2
    code, plan_envelope, _ = invoke(
        client, ["models", "restore-plan", "--snapshot-file", str(path)]
    )
    assert code == 0
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan_envelope))
    plan_path.chmod(0o600)
    code, applied, _ = invoke(
        client, ["deploy", "apply", "--plan-file", str(plan_path), "--confirm"]
    )
    assert code == 0 and model["replicas"] == 1
    rollout_for(client, plan_envelope["data"]["plan"], applied["data"], tmp_path)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(applied))
    receipt.chmod(0o600)
    before = len(calls)
    code, verified, progress = invoke(
        client,
        [
            "models",
            "restore-verify",
            "--plan-file",
            str(plan_path),
            "--apply-result-file",
            str(receipt),
            "--api-key-stdin",
            "--progress",
            "jsonl",
        ],
        key="scoped-test",
    )
    assert code == 0 and verified["data"]["restore_success"]
    assert verified["data"]["remote_write"] is False
    assert json.loads(progress.splitlines()[0])["type"] == "progress"
    assert sum(r.method == "PUT" for r in calls) == 1
    assert all(
        r.method == "GET" or r.url.path == "/v1/chat/completions"
        for r in calls[before:]
    )
    assert not any(
        field in json.loads(r.content)
        for r in calls
        if r.method == "PUT"
        for field in ("gpu_type_selector", "scaling_schedule")
    )
    assert "scoped-test" not in json.dumps(verified)


@pytest.mark.parametrize("new_schema", [None, schema_document(supported=True)])
def test_capability_drift_blocks_write_even_with_same_configuration(
    tmp_path, new_schema
):
    client, state, calls = service(legacy_model(), schema_document())
    path = snapshot_for(client, tmp_path)
    plan, _ = build_restore_plan(
        client,
        snapshot_path=str(path),
        server_url="https://gpu.example",
        organization_id=None,
    )
    state["schema"] = new_schema
    with pytest.raises(CLIError) as caught:
        apply_model_change_plan(client, plan=plan, confirmed=True)
    assert caught.value.details["reason"] == "configuration_schema_drift"
    assert all(r.method == "GET" for r in calls)


def test_missing_supported_fields_and_external_values_still_block(tmp_path):
    model = legacy_model()
    model["env"] = {"TOKEN": "private-value"}
    client, _, _ = service(model, schema_document(supported=True))
    path = snapshot_for(client, tmp_path)
    loaded = load_snapshot(str(path))
    assert not loaded["restoration_complete"]
    assert "private-value" not in path.read_text()
    assert {"gpu_type_selector", "scaling_schedule", "env"} <= set(
        loaded["missing_configuration_fields"]
    )
    code, result, _ = invoke(
        client, ["models", "restore-plan", "--snapshot-file", str(path)]
    )
    assert code == 6 and result["errors"][0]["details"]["restoration"]["blockers"]
    code, text, _ = invoke(
        client,
        ["models", "snapshot", "show", "--snapshot-file", str(path)],
        pretty=True,
    )
    assert code == 0 and "redacted_secret" in text and "is blocked" in text


def test_noop_and_expired_receipt_verification_never_write(tmp_path):
    model = legacy_model()
    model["ready_replicas"] = 1
    client, _, calls = service(model, schema_document())
    path = snapshot_for(client, tmp_path)
    plan, _ = build_restore_plan(
        client,
        snapshot_path=str(path),
        server_url="https://gpu.example",
        organization_id=None,
    )
    applied, _ = apply_model_change_plan(client, plan=plan, confirmed=True)
    assert applied["write_performed"] is False
    # Model an old but correlated receipt; TTL must still reject a new write.
    plan["expires_at"] = "2020-01-01T00:00:00+00:00"
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
    applied.update(plan_id=plan["plan_id"], plan_hash=plan["plan_hash"])
    rollout_for(client, plan, applied, tmp_path)
    with pytest.raises(CLIError):
        apply_model_change_plan(client, plan=plan, confirmed=True)
    pp, rp = tmp_path / "plan.json", tmp_path / "receipt.json"
    pp.write_text(json.dumps(plan))
    rp.write_text(json.dumps(applied))
    pp.chmod(0o600)
    rp.chmod(0o600)
    code, result, _ = invoke(
        client,
        [
            "models",
            "restore-verify",
            "--plan-file",
            str(pp),
            "--apply-result-file",
            str(rp),
            "--api-key-stdin",
        ],
        key="scoped-test",
    )
    assert code == 0 and result["data"]["restore_success"]
    assert not any(r.method == "PUT" for r in calls)


def test_malformed_verification_records_fail_before_network(tmp_path):
    client, _, calls = service(legacy_model(), schema_document())
    path = tmp_path / "bad.json"
    path.write_text("[]")
    code, _, _ = invoke(
        client,
        [
            "models",
            "restore-verify",
            "--plan-file",
            str(path),
            "--apply-result-file",
            str(path),
            "--api-key-stdin",
        ],
        key="scoped-test",
    )
    assert code == 2 and not calls


def test_v1_snapshot_remains_readable_without_invented_capabilities(tmp_path):
    from tests.unit.configuration_support import complete_model

    client, _, _ = service(complete_model(), None)
    path = snapshot_for(client, tmp_path)
    old = json.loads(path.read_text())
    old["snapshot_version"] = 1
    old.pop("not_applicable_configuration_fields")
    # v1 omitted known-empty environment values; do not relabel a v3 body as v1.
    old["configuration"].pop("env")
    old["empty_external_configuration_fields"].append("env")
    old["empty_external_configuration_fields"].sort()
    old["configuration_revision"]["configuration"] = dict(old["configuration"])
    old["configuration_revision"]["version"] = 1
    old["configuration_revision"]["hash"] = old["configuration_hash"] = (
        configuration_digest(old["configuration"])
    )
    old["snapshot_hash"] = configuration_digest(
        {k: v for k, v in old.items() if k != "snapshot_hash"}
    )
    path.write_text(json.dumps(old))
    loaded = load_snapshot(str(path))
    assert loaded["snapshot_version"] == 1
    assert "schema_evidence" not in loaded["configuration_revision"]


def test_scoped_wait_rejects_a_different_ready_route_in_fallback():
    from gpustack_ctl.core.errors import APIError
    from gpustack_ctl.deploy.deployment_readiness import lookup_route_info

    def unavailable(*args, **kwargs):
        raise APIError("unavailable", code="remote_unavailable")

    adapter = SimpleNamespace(
        list_items=unavailable,
        list_items_json=lambda *args, **kwargs: [
            {"id": 9, "name": "demo", "ready_targets": 1, "targets": 1}
        ],
    )
    route, _, observed = lookup_route_info(
        adapter, model_id=10, default_route_name="demo", expected_route_id=7
    )
    assert not observed and route.get("route_id") is None


def test_restore_pins_the_snapshot_route_when_model_has_multiple_routes(tmp_path):
    model = legacy_model()
    model["ready_replicas"] = 1
    client, state, _ = service(model, schema_document())
    path = snapshot_for(client, tmp_path)
    state["extra_targets"] = [
        {
            "id": 90,
            "model_id": 10,
            "route_id": 9,
            "weight": 100,
            "state": "active",
            "route_name": "other",
        }
    ]
    plan, _ = build_restore_plan(
        client,
        snapshot_path=str(path),
        server_url="https://gpu.example",
        organization_id=None,
    )
    applied, _ = apply_model_change_plan(client, plan=plan, confirmed=True)
    rollout_for(client, plan, applied, tmp_path)
    pp, rp = tmp_path / "plan.json", tmp_path / "receipt.json"
    pp.write_text(json.dumps(plan))
    rp.write_text(json.dumps(applied))
    pp.chmod(0o600)
    rp.chmod(0o600)
    code, result, _ = invoke(
        client,
        [
            "models",
            "restore-verify",
            "--plan-file",
            str(pp),
            "--apply-result-file",
            str(rp),
            "--api-key-stdin",
        ],
        key="scoped-test",
    )
    assert code == 0 and result["data"]["restore_success"]
    assert result["data"]["readiness"]["route"]["route_id"] == 7


def test_unknown_server_field_blocks_snapshot_without_saving_its_value(tmp_path):
    document = schema_document()
    document["components"]["schemas"]["ModelUpdate"]["properties"]["future_option"] = {}
    model = legacy_model()
    model["future_option"] = "private-value"
    client, _, _ = service(model, document)
    path = snapshot_for(client, tmp_path)
    loaded = load_snapshot(str(path))
    assert not loaded["restoration_complete"]
    assert (
        loaded["missing_field_reasons"]["future_option"] == "unsupported_server_field"
    )
    assert "private-value" not in path.read_text()


def test_restore_verify_interrupt_is_structured_and_never_reapplies(tmp_path):
    client, _, calls = service(legacy_model(), schema_document())
    path = snapshot_for(client, tmp_path)
    plan, _ = build_restore_plan(
        client,
        snapshot_path=str(path),
        server_url="https://gpu.example",
        organization_id=None,
    )
    applied, _ = apply_model_change_plan(client, plan=plan, confirmed=True)
    rollout_for(client, plan, applied, tmp_path)
    calls.clear()
    pp, rp = tmp_path / "plan.json", tmp_path / "receipt.json"
    pp.write_text(json.dumps(plan))
    rp.write_text(json.dumps(applied))
    pp.chmod(0o600)
    rp.chmod(0o600)
    with patch(
        "gpustack_ctl.deploy.deployment_readiness.wait_for_existing_model_readiness",
        side_effect=KeyboardInterrupt,
    ):
        code, result, _ = invoke(
            client,
            [
                "models",
                "restore-verify",
                "--plan-file",
                str(pp),
                "--apply-result-file",
                str(rp),
                "--api-key-stdin",
            ],
            key="scoped-test",
        )
    assert code == 6
    assert (
        result["errors"][0]["details"]["reason"] == "restore_verification_interrupted"
    )
    assert all(r.method == "GET" for r in calls)


def test_snapshot_forged_absence_cannot_hide_external_dependency(tmp_path):
    client, _, _ = service(legacy_model(), schema_document())
    path = snapshot_for(client, tmp_path)
    value = json.loads(path.read_text())
    value["not_applicable_configuration_fields"].append("env")
    value["snapshot_hash"] = configuration_digest(
        {k: v for k, v in value.items() if k != "snapshot_hash"}
    )
    path.write_text(json.dumps(value))
    with pytest.raises(CLIError):
        load_snapshot(str(path))
