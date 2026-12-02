from __future__ import annotations

import json
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.commands.deploy import _apply_summary
from gpustack_ctl.core.errors import (
    PlanExpiredError,
    PlanInvalidError,
    UserActionRequiredError,
    ValidationError,
    WaitTimeoutError,
)
from gpustack_ctl.core.read_deadline import ReadDeadlineExpired
from gpustack_ctl.deploy.change_plan import validate_change_plan
from gpustack_ctl.deploy.deployment_change import (
    apply_model_change_plan,
    build_model_change_plan,
    build_restore_plan,
)
from gpustack_ctl.deploy.planner.contracts import compute_plan_hash
from gpustack_ctl.models.configuration_identity import configuration_revision
from gpustack_ctl.models.configuration_snapshot import create_snapshot
from gpustack_ctl.models.model_observation import ModelSelector
from gpustack_ctl.models.restoration_verification import verify_restoration
from gpustack_ctl.runtime.operation_records import private_result_file
from tests.unit.configuration_support import _model
from tests.unit.control_http_support import invoke as invoke_http_cli


def _client(
    model: dict,
    *,
    fail_put: bool = False,
    fail_readback: bool = False,
    target_ids: list[int] | None = None,
    target_weight: int = 100,
    fallback_status_codes: list[int] | None = None,
):
    current_target_ids = [8] if target_ids is None else target_ids
    write_completed = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal write_completed
        if request.method == "GET" and request.url.path == "/openapi.json":
            return httpx.Response(404, request=request)
        if request.method == "GET" and request.url.path == "/v2/models/10":
            if fail_readback and write_completed:
                raise httpx.ReadError("readback unavailable")
            return httpx.Response(200, json=model, request=request)
        if request.method == "GET" and request.url.path == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": target_id,
                            "route_id": 7,
                            "model_id": 10,
                            "weight": target_weight,
                            "fallback_status_codes": fallback_status_codes,
                        }
                        for target_id in current_target_ids
                    ],
                    "pagination": {"totalPage": 1, "total": len(current_target_ids)},
                },
                request=request,
            )
        if request.method == "GET" and request.url.path == "/v2/model-routes/7":
            return httpx.Response(
                200,
                json={"id": 7, "name": "demo", "effective_name": "team/demo"},
                request=request,
            )
        if request.method == "PUT" and request.url.path == "/v2/models/10":
            if fail_put:
                raise httpx.ReadTimeout("response lost")
            payload = json.loads(request.content)
            model.update(payload)
            write_completed = True
            return httpx.Response(200, json=model, request=request)
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    transport = httpx.MockTransport(handler)
    http = httpx.Client(base_url="https://gpu.example", transport=transport)
    return SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))


def test_change_plan_is_read_only_hash_covered_and_applies_once():
    model = {**_model(), "owner_principal_id": 42}
    client = _client(model)
    plan, warnings = build_model_change_plan(
        client,
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example/api",
        organization_id="42",
    )

    assert warnings == []
    assert plan["plan_kind"] == "model_change"
    assert plan["target_identity"]["route_id"] == 7
    assert plan["configuration_before"]["replicas"] == 1
    assert validate_change_plan(plan)["plan_hash"] == plan["plan_hash"]
    result, _ = apply_model_change_plan(client, plan=plan, confirmed=True)
    assert result["request_outcome"] == "succeeded"
    assert result["changed_fields"] == ["replicas"]
    assert model["replicas"] == 2


def test_change_plan_rejects_disallowed_fields_before_remote_write():
    with pytest.raises(ValidationError) as caught:
        build_model_change_plan(
            _client(_model()),
            selector=ModelSelector(model_id=10),
            changes={"image_name": "unsafe"},
            server_url="https://gpu.example",
            organization_id=None,
        )
    assert caught.value.details["reason"] == "change_field_not_allowed"


def test_change_apply_stops_on_configuration_drift():
    model = _model()
    client = _client(model)
    plan, _ = build_model_change_plan(
        client,
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example",
        organization_id=None,
    )
    model["backend"] = "sglang"
    with pytest.raises(PlanExpiredError) as caught:
        apply_model_change_plan(client, plan=plan, confirmed=True)
    assert caught.value.details["reason"] == "configuration_drift"
    assert model["replicas"] == 1


def test_change_apply_requires_confirmation():
    client = _client(_model())
    plan, _ = build_model_change_plan(
        client,
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example",
        organization_id=None,
    )
    with pytest.raises(UserActionRequiredError) as caught:
        apply_model_change_plan(client, plan=plan, confirmed=False)
    assert caught.value.details["reason"] == "confirmation_required"


def test_change_apply_does_not_retry_when_write_response_is_lost():
    model = _model()
    client = _client(model, fail_put=True)
    plan, _ = build_model_change_plan(
        client,
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example",
        organization_id=None,
    )
    with pytest.raises(UserActionRequiredError) as caught:
        apply_model_change_plan(client, plan=plan, confirmed=True)
    assert caught.value.details["reason"] == "write_outcome_unknown"
    assert caught.value.details["request_outcome"] == "unknown"
    assert model["replicas"] == 1


def test_change_apply_stops_when_route_target_identity_changes():
    model = _model()
    client = _client(model)
    plan, _ = build_model_change_plan(
        client,
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example",
        organization_id=None,
    )
    changed_client = _client(model, target_ids=[9])
    with pytest.raises(PlanExpiredError) as caught:
        apply_model_change_plan(changed_client, plan=plan, confirmed=True)
    assert caught.value.details["reason"] == "target_identity_drift"
    assert caught.value.details["field"] == "target_bindings"


def test_change_apply_stops_when_route_target_binding_changes():
    model = _model()
    plan, _ = build_model_change_plan(
        _client(model),
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example",
        organization_id=None,
    )
    with pytest.raises(PlanExpiredError) as caught:
        apply_model_change_plan(
            _client(model, target_weight=50), plan=plan, confirmed=True
        )
    assert caught.value.details["reason"] == "target_identity_drift"
    assert caught.value.details["field"] == "target_bindings"


def test_change_apply_reports_partial_success_when_readback_fails():
    model = _model()
    planning_client = _client(model)
    plan, _ = build_model_change_plan(
        planning_client,
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example",
        organization_id=None,
    )
    with pytest.raises(UserActionRequiredError) as caught:
        apply_model_change_plan(
            _client(model, fail_readback=True), plan=plan, confirmed=True
        )
    assert caught.value.details["reason"] == "post_write_observation_failed"
    assert caught.value.details["request_outcome"] == "succeeded"
    assert caught.value.details["partial_success"] is True
    assert model["replicas"] == 2


def test_change_wait_timeout_receipt_retains_the_readiness_stage(tmp_path, monkeypatch):
    model = {**_model(), "roles": [{"name": "prefill", "replicas": 1}]}
    client = _client(model)
    plan, _ = build_model_change_plan(
        client,
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example",
        organization_id=None,
    )

    def expire(seconds, operation):
        raise ReadDeadlineExpired()

    monkeypatch.setattr("gpustack_ctl.deploy.deployment_readiness.bounded_read", expire)
    receipt = tmp_path / "wait-receipt.json"
    with pytest.raises(WaitTimeoutError) as caught, private_result_file(str(receipt)):
        apply_model_change_plan(client, plan=plan, confirmed=True, wait=True)

    assert model["replicas"] == 2
    details = caught.value.details
    assert details["phase"] == "readiness"
    assert details["readiness_phase"] == "preflight"
    assert details["request_outcome"] == "succeeded"
    assert details["write_performed"] is True
    saved = json.loads(receipt.read_text())["errors"][0]
    assert saved["code"] == "wait_timeout"
    assert saved["details"]["phase"] == "readiness"
    assert saved["details"]["readiness_phase"] == "preflight"
    assert saved["details"]["request_outcome"] == "succeeded"
    assert saved["details"]["write_performed"] is True


def test_change_plan_validation_rejects_tampered_allowlist():
    plan, _ = build_model_change_plan(
        _client(_model()),
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example",
        organization_id=None,
    )
    plan["changes"] = {"image_name": "unsafe"}
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
    with pytest.raises(PlanInvalidError) as caught:
        validate_change_plan(plan)
    assert caught.value.details["reason"] == "change_field_not_allowed"


def test_change_plan_rejects_cross_organization_apply_context():
    plan, _ = build_model_change_plan(
        _client({**_model(), "owner_principal_id": 42}),
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example",
        organization_id="42",
    )
    with pytest.raises(PlanInvalidError) as caught:
        validate_change_plan(plan, expected_organization_id="99")
    assert caught.value.details["reason"] == "organization_mismatch"


def test_restore_plan_blocks_incomplete_snapshot_before_remote_change(tmp_path):
    snapshot_path = tmp_path / "snapshot.json"
    model = _model()
    snapshot_target = (
        model,
        {
            "server_url": "https://gpu.example",
            "organization_id": None,
            "model_id": 10,
            "model_name": "demo",
            "route_id": 7,
            "route_name": "demo",
            "effective_name": "team/demo",
            "cluster_id": 2,
            "target_ids": [8],
        },
        [],
    )
    from unittest.mock import patch

    with patch(
        "gpustack_ctl.models.configuration_snapshot.read_snapshot_target",
        return_value=snapshot_target,
    ):
        create_snapshot(
            object(),
            route_name="demo",
            model_id=10,
            server_url="https://gpu.example",
            organization_id=None,
            path=str(snapshot_path),
        )
    with pytest.raises(UserActionRequiredError) as caught:
        build_restore_plan(
            _client(model),
            snapshot_path=str(snapshot_path),
            server_url="https://gpu.example",
            organization_id=None,
        )
    assert caught.value.details["reason"] == "snapshot_missing_dependencies"


def test_restore_verification_rejects_unlinked_legacy_evidence(
    monkeypatch,
):
    model = _model()
    model["replicas"] = 2
    configuration = configuration_revision(model)
    plan = {
        "plan_version": 3,
        "change_plan_version": 1,
        "plan_kind": "restore",
        "plan_id": "",
        "plan_hash": "",
        "created_at": "2026-09-18T08:00:00+00:00",
        "expires_at": "2099-09-18T08:00:00+00:00",
        "status": "ready",
        "environment": {"url": "https://gpu.example", "organization_id": None},
        "target_identity": {
            "server_url": "https://gpu.example",
            "organization_id": None,
            "model_id": 10,
            "route_id": 7,
            "route_name": "demo",
            "cluster_id": 2,
            "target_ids": [8],
        },
        "configuration_revision": configuration,
        "configuration_before": configuration["configuration"],
        "configuration_after": configuration["configuration"],
        "changes": {"replicas": 2},
        "allowed_fields": sorted({"replicas"}),
        "preserved_fields": [],
        "restart_required": True,
        "write_scope": "existing_model_only",
        "source_snapshot_id": "snapshot-a",
        "expected_update_payload": {"replicas": 2},
    }
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
    monkeypatch.setattr(
        "gpustack_ctl.deploy.deployment_readiness.wait_for_existing_model_readiness",
        lambda *args, **kwargs: ({"ready": True, "route": "demo"}, []),
    )
    monkeypatch.setattr(
        "gpustack_ctl.inference.inference_smoke.run_inference_smoke",
        lambda *args, **kwargs: ({"smoke_success": True, "request_count": 1}, []),
    )
    with pytest.raises(UserActionRequiredError) as caught:
        verify_restoration(
            _client(model),
            plan=plan,
            applied_result={"request_outcome": "succeeded"},
            management_base_url="https://gpu.example",
            inference_api_key="restricted-key",
        )
    assert caught.value.details["reason"] == "restore_receipt_incomplete"
    assert caught.value.details["status"] == "unknown"


def test_restore_plan_blocks_route_target_identity_drift(monkeypatch):
    snapshot = {
        "snapshot_id": "snapshot-a",
        "restoration_complete": True,
        "identity": {
            "server_url": "https://gpu.example",
            "organization_id": None,
            "model_id": 10,
            "route_id": 7,
            "cluster_id": 2,
            "target_ids": [8],
        },
        "configuration": {"replicas": 3},
        "benchmark_result": None,
    }
    monkeypatch.setattr(
        "gpustack_ctl.deploy.deployment_change.load_snapshot", lambda _: snapshot
    )
    with pytest.raises(UserActionRequiredError) as caught:
        build_restore_plan(
            _client(_model(), target_ids=[9]),
            snapshot_path="snapshot.json",
            server_url="https://gpu.example",
            organization_id=None,
        )
    assert caught.value.details["reason"] == "restore_identity_mismatch"
    assert caught.value.details["field"] == "route_target"


def test_existing_model_apply_has_a_safe_cli_summary():
    assert (
        _apply_summary(
            {
                "plan_id": "plan-abc",
                "phase": "written",
                "identity": {"model_name": "demo", "model_id": 10},
            }
        )
        == "Applied existing-model plan plan-abc for demo."
    )


@pytest.mark.parametrize("ttl", [1, 3600])
def test_change_plan_accepts_bounded_ttl_values(ttl):
    model = {**_model(), "owner_principal_id": 42}
    plan, _ = build_model_change_plan(
        _client(model),
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example/api",
        organization_id="42",
        ttl_seconds=ttl,
    )
    elapsed = (
        datetime.fromisoformat(plan["expires_at"])
        - datetime.fromisoformat(plan["created_at"])
    ).total_seconds()
    assert elapsed == ttl


@pytest.mark.parametrize("ttl", [0, -1, 3601, 10**12, True, 1.5])
def test_change_plan_rejects_out_of_bounds_or_non_int_ttl(ttl):
    with pytest.raises(ValidationError):
        build_model_change_plan(
            _client(_model()),
            selector=ModelSelector(model_id=10),
            changes={"replicas": 2},
            server_url="https://gpu.example/api",
            organization_id="42",
            ttl_seconds=ttl,
        )


@pytest.mark.parametrize("bad_ttl", ["0", "3601", "1000000000000"])
def test_cli_plan_ttl_rejects_out_of_range_before_requests(
    tmp_path, monkeypatch, bad_ttl
):
    snapshot_path = tmp_path / "snap.json"
    snapshot_path.write_text(
        json.dumps(
            {
                "snapshot_id": "snap-1",
                "restoration_complete": True,
                "identity": {
                    "server_url": "http://test-server",
                    "organization_id": None,
                    "model_id": 10,
                    "route_id": 7,
                    "cluster_id": 1,
                    "target_ids": [8],
                },
                "configuration": {"replicas": 1},
            }
        ),
        encoding="utf-8",
    )
    snapshot_path.chmod(0o600)
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    commands = [
        [
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--cluster-id",
            "1",
            "--plan-ttl",
            bad_ttl,
        ],
        [
            "deploy",
            "plan",
            "--model-id",
            "10",
            "--change-json",
            '{"replicas": 2}',
            "--plan-ttl",
            bad_ttl,
        ],
        [
            "models",
            "restore-plan",
            "--snapshot-file",
            str(snapshot_path),
            "--plan-ttl",
            bad_ttl,
        ],
    ]
    for argv in commands:
        code, payload = invoke_http_cli(argv, fail_if_called)
        assert code == 2, (argv, payload)
        assert payload["errors"][0]["code"] == "validation_error"


def test_change_apply_rechecks_plan_expiry_after_preflight_before_put(monkeypatch):
    from datetime import UTC, timedelta

    model = {**_model(), "owner_principal_id": 42}
    put_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal put_calls
        if request.method == "PUT" and request.url.path == "/v2/models/10":
            put_calls += 1
            raise AssertionError("PUT must not be issued after plan TTL elapses")
        if request.method == "GET" and request.url.path == "/openapi.json":
            return httpx.Response(404, request=request)
        if request.method == "GET" and request.url.path == "/v2/models/10":
            return httpx.Response(200, json=model, request=request)
        if request.method == "GET" and request.url.path == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 8,
                            "route_id": 7,
                            "model_id": 10,
                            "weight": 100,
                            "fallback_status_codes": None,
                        }
                    ],
                    "pagination": {"totalPage": 1, "total": 1},
                },
                request=request,
            )
        if request.method == "GET" and request.url.path == "/v2/model-routes/7":
            return httpx.Response(
                200,
                json={"id": 7, "name": "demo", "effective_name": "team/demo"},
                request=request,
            )
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    transport = httpx.MockTransport(handler)
    http = httpx.Client(base_url="https://gpu.example", transport=transport)
    client = SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
    plan, _ = build_model_change_plan(
        client,
        selector=ModelSelector(model_id=10),
        changes={"replicas": 2},
        server_url="https://gpu.example/api",
        organization_id="42",
        ttl_seconds=10,
    )
    expires_at = datetime.fromisoformat(plan["expires_at"])
    clock = {"now": expires_at - timedelta(seconds=5)}

    class AdvancingDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock["now"] if tz is UTC else super().now(tz)

    monkeypatch.setattr(
        "gpustack_ctl.deploy.change_plan.datetime",
        AdvancingDateTime,
    )
    monkeypatch.setattr(
        "gpustack_ctl.deploy.deployment_change.datetime",
        AdvancingDateTime,
    )
    original_observe_impact = __import__(
        "gpustack_ctl.deploy.deployment_change", fromlist=["observe_change_impact"]
    ).observe_change_impact

    def delayed_observe_impact(adapter, model_id):
        result = original_observe_impact(adapter, model_id)
        clock["now"] = expires_at + timedelta(seconds=1)
        return result

    monkeypatch.setattr(
        "gpustack_ctl.deploy.deployment_change.observe_change_impact",
        delayed_observe_impact,
    )

    with pytest.raises(PlanExpiredError) as caught:
        apply_model_change_plan(
            client,
            plan=plan,
            confirmed=True,
            expected_url="https://gpu.example/api",
            expected_organization_id="42",
        )
    assert caught.value.details["reason"] == "plan_expired"
    assert put_calls == 0
