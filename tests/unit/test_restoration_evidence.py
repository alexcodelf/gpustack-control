"""Restore success requires correlated, freshly observed evidence at every step."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from gpustack_ctl.core.errors import CLIError, PlanInvalidError, UserActionRequiredError
from gpustack_ctl.deploy.deployment_change import (
    apply_model_change_plan,
    build_restore_plan,
)
from gpustack_ctl.models.configuration_snapshot import create_snapshot
from gpustack_ctl.models.restoration_verification import verify_restoration
from gpustack_ctl.runtime.instance_rollout import prepare_rollout
from tests.unit.rollout_support import Service, execute
from tests.unit.test_deployment_change import _client
from tests.unit.test_review_configuration_regressions import plan_for

pytestmark = pytest.mark.slow


@pytest.fixture
def restoration(tmp_path):
    service = Service()
    model, client = service.model, service.client
    identity = plan_for(client)["target_identity"]
    path = tmp_path / "snapshot.json"
    with patch(
        "gpustack_ctl.models.configuration_snapshot.read_snapshot_target",
        return_value=(model, identity, []),
    ):
        create_snapshot(
            client,
            route_name="demo",
            model_id=10,
            server_url="https://gpu.example",
            organization_id=None,
            path=str(path),
        )
    model["replicas"] = 3
    plan, _ = build_restore_plan(
        client,
        snapshot_path=str(path),
        server_url="https://gpu.example",
        organization_id=None,
    )
    applied, _ = apply_model_change_plan(client, plan=plan, confirmed=True)
    rollout_file = tmp_path / "rollout.json"
    prepare_rollout(client, plan=plan, applied_result=applied, path=str(rollout_file))
    service.journal = rollout_file
    execute(service, rollout_file)
    client.rollout_file = str(rollout_file)
    client.rollout_service = service
    return model, client, plan, applied


def readiness(plan):
    return {
        "model": {"id": 10},
        "route": {"route_id": 7},
        "wait": {"completed": True},
        "identity": plan["target_identity"],
    }


def smoke():
    return {
        "smoke_success": True,
        "request_count": 1,
        "route": {"route_id": 7, "identity_verified": True},
        "model": "team/demo",
        "endpoint": "https://gpu.example/v1/chat/completions",
    }


def verify(case, **overrides):
    _, client, plan, applied = case
    return verify_restoration(
        client,
        plan=plan,
        applied_result=applied,
        inference_api_key="scoped-test",
        rollout_file=getattr(client, "rollout_file", None),
        management_base_url=overrides.get("url", "https://gpu.example"),
    )


@pytest.mark.parametrize("field", ["plan_id", "plan_hash"])
def test_unrelated_apply_receipt_is_rejected_before_observation(restoration, field):
    restoration[3][field] = "unrelated"
    http = restoration[1].http_client.get_httpx_client()
    with patch.object(
        http, "get", side_effect=AssertionError("receipt must be checked before I/O")
    ):
        with pytest.raises(CLIError):
            verify(restoration)


def test_wrong_environment_never_receives_smoke_credentials(restoration):
    with patch("gpustack_ctl.inference.inference_smoke.run_inference_smoke") as request:
        with pytest.raises(CLIError):
            verify(restoration, url="https://other.example")
    request.assert_not_called()


def test_actual_client_server_must_match_the_declared_server(restoration):
    restoration[1].http_client.get_httpx_client().base_url = "https://other.example"
    with patch("gpustack_ctl.inference.inference_smoke.run_inference_smoke") as request:
        with pytest.raises(CLIError):
            verify(restoration)
    request.assert_not_called()


def test_external_dependency_is_unknown_not_configuration_match(restoration):
    restoration[0]["env"] = {"TOKEN": "private"}
    with patch(
        "gpustack_ctl.deploy.deployment_readiness.wait_for_existing_model_readiness"
    ) as waited:
        with pytest.raises(CLIError) as caught:
            verify(restoration)
    waited.assert_not_called()
    assert "private" not in str(caught.value.details)
    assert caught.value.details["status"] == "unknown"


def test_restoration_rechecks_target_binding_before_smoke(restoration):
    model, _, plan, applied = restoration
    case = (model, _client(model, target_weight=50), plan, applied)
    with patch("gpustack_ctl.inference.inference_smoke.run_inference_smoke") as request:
        with pytest.raises(CLIError):
            verify(case)
    request.assert_not_called()


@pytest.mark.parametrize("stage", ["readiness", "smoke"])
def test_partial_verification_cannot_be_called_restore_success(restoration, stage):
    plan = restoration[2]
    ready = readiness(plan) if stage != "readiness" else {"wait": {"completed": False}}
    inference = smoke() if stage != "smoke" else {"smoke_success": False}
    with (
        patch(
            "gpustack_ctl.deploy.deployment_readiness.wait_for_existing_model_readiness",
            return_value=(ready, []),
        ),
        patch(
            "gpustack_ctl.inference.inference_smoke.run_inference_smoke",
            return_value=(inference, []),
        ),
    ):
        with pytest.raises(CLIError):
            verify(restoration)


def test_post_smoke_configuration_drift_prevents_restore_success(restoration):
    model, _, plan, _ = restoration

    def infer(*args, **kwargs):
        model["env"] = {"TOKEN": "private"}
        return smoke(), []

    with (
        patch(
            "gpustack_ctl.deploy.deployment_readiness.wait_for_existing_model_readiness",
            return_value=(readiness(plan), []),
        ),
        patch(
            "gpustack_ctl.inference.inference_smoke.run_inference_smoke",
            side_effect=infer,
        ),
    ):
        with pytest.raises(CLIError) as caught:
            verify(restoration)
    assert caught.value.details["status"] == "unknown"


def test_full_restore_verification_uses_real_readiness_and_inference(restoration):
    service = restoration[1].rollout_service
    service.calls.clear()
    result, _ = verify(restoration)
    assert result["restore_success"]
    assert result["readiness"]["wait"]["completed"]
    assert result["runtime_configuration"]["status"] == "matched"
    assert sum(r.method == "POST" for r in service.calls) == 1
    assert all(r.method in {"GET", "POST"} for r in service.calls)
    assert any(r.url.path.endswith("/logs") for r in service.calls)


def test_correlated_restoration_keeps_separate_fresh_results(restoration):
    plan = restoration[2]
    with (
        patch(
            "gpustack_ctl.deploy.deployment_readiness.wait_for_existing_model_readiness",
            return_value=(readiness(plan), []),
        ),
        patch(
            "gpustack_ctl.inference.inference_smoke.run_inference_smoke",
            return_value=(smoke(), []),
        ) as request,
    ):
        result, warnings = verify(restoration)
    assert result["restore_success"] and not warnings
    assert result["plan_id"] == plan["plan_id"]
    assert result["configuration"]["status"] == "matched"
    assert result["historical_benchmark_reused"] is False
    assert request.call_args.kwargs["expected_route_id"] == 7


class _V231OrgService(Service):
    """Simulate GPUStack v2.3.1 where models and routes expose owner_principal_id only."""

    def __init__(self, *, owner_principal_id: int = 7, requested_org: str | None = "7"):
        super().__init__()
        self.owner_principal_id = owner_principal_id
        self.model["owner_principal_id"] = owner_principal_id
        self.model.pop("organization_id", None)
        if requested_org is not None:
            self.http.headers["X-Organization-Id"] = requested_org

    def handler(self, request):
        import httpx

        if request.url.path == "/v2/model-routes/7":
            self.calls.append(request)
            route = {
                "id": 7,
                "name": "demo",
                "effective_name": "org7/demo",
                "owner_principal_id": self.owner_principal_id,
                "ready_targets": int(bool(self.instances)),
                "targets": 1,
                "created_at": self.model["created_at"],
                "updated_at": self.model["updated_at"],
            }
            return httpx.Response(200, json=route)
        if request.url.path == "/v2/model-routes":
            self.calls.append(request)
            route = {
                "id": 7,
                "name": "demo",
                "effective_name": "org7/demo",
                "owner_principal_id": self.owner_principal_id,
                "ready_targets": int(bool(self.instances)),
                "targets": 1,
                "created_at": self.model["created_at"],
                "updated_at": self.model["updated_at"],
            }
            return httpx.Response(
                200,
                json={
                    "items": [route],
                    "pagination": {
                        "page": 1,
                        "perPage": 100,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        return super().handler(request)


@pytest.mark.parametrize("plan_kind", ["restore", "model_change"])
def test_v231_owner_principal_id_restore_and_runtime_verify_pass_on_matching_org(
    tmp_path, plan_kind
):
    from gpustack_ctl.deploy.deployment_change import build_model_change_plan
    from gpustack_ctl.models.model_observation import ModelSelector
    from tests.unit.configuration_support import RUNTIME_METADATA, RUNTIME_PARAMETERS

    service = _V231OrgService(owner_principal_id=7, requested_org="7")
    if plan_kind == "restore":
        snap_path = tmp_path / "v231-snapshot.json"
        create_snapshot(
            service.client,
            route_name="demo",
            model_id=10,
            server_url="https://gpu.example",
            organization_id="7",
            path=str(snap_path),
        )
        service.model["replicas"] = 3
        plan, _ = build_restore_plan(
            service.client,
            snapshot_path=str(snap_path),
            server_url="https://gpu.example",
            organization_id="7",
        )
        purpose = "recovery"
        snapshot_arg = str(snap_path)
        allow_model_change = False
    else:
        plan, _ = build_model_change_plan(
            service.client,
            selector=ModelSelector(model_id=10),
            changes={
                "backend_parameters": [
                    "--max-model-len=131072",
                    *RUNTIME_PARAMETERS[1:],
                ],
                "meta": {**RUNTIME_METADATA, "max_model_len": 131072},
            },
            server_url="https://gpu.example",
            organization_id="7",
        )
        purpose = "update"
        snapshot_arg = None
        allow_model_change = True

    assert plan["target_identity"]["organization_id"] is None
    assert plan["target_identity"]["owner_principal_id"] == 7
    assert plan["target_identity"]["requested_organization_id"] == "7"

    applied, _ = apply_model_change_plan(
        service.client,
        plan=plan,
        confirmed=True,
        expected_organization_id="7",
    )
    rollout_file = tmp_path / "v231-rollout.json"
    prepare_rollout(
        service.client,
        plan=plan,
        applied_result=applied,
        path=str(rollout_file),
        purpose=purpose,
        snapshot_path=snapshot_arg,
    )
    service.journal = rollout_file
    execute(service, rollout_file)

    service.calls.clear()
    with (
        patch(
            "gpustack_ctl.deploy.deployment_readiness.wait_for_existing_model_readiness",
            return_value=(readiness(plan), []),
        ),
        patch(
            "gpustack_ctl.inference.inference_smoke.run_inference_smoke",
            return_value=({**smoke(), "model": "org7/demo"}, []),
        ),
    ):
        result, _ = verify_restoration(
            service.client,
            plan=plan,
            applied_result=applied,
            management_base_url="https://gpu.example",
            inference_api_key="scoped-test",
            rollout_file=str(rollout_file),
            allow_model_change=allow_model_change,
        )
    success_field = "restore_success" if plan_kind == "restore" else "runtime_success"
    assert result[success_field] is True
    assert result["identity"]["owner_principal_id"] == 7


@pytest.mark.parametrize("allow_model_change", [False, True])
def test_v231_owner_principal_id_blocks_mismatched_org_in_restore_plan_and_verify(
    tmp_path, allow_model_change
):
    service = _V231OrgService(owner_principal_id=7, requested_org="7")
    snap_path = tmp_path / "v231-snapshot.json"
    create_snapshot(
        service.client,
        route_name="demo",
        model_id=10,
        server_url="https://gpu.example",
        organization_id="7",
        path=str(snap_path),
    )
    service.calls.clear()
    with pytest.raises(PlanInvalidError) as plan_mismatch:
        build_restore_plan(
            service.client,
            snapshot_path=str(snap_path),
            server_url="https://gpu.example",
            organization_id="99",
        )
    assert plan_mismatch.value.details["reason"] == "snapshot_organization_mismatch"
    assert service.calls == []

    # Unscoped v2.3.1 snapshot still enforces owner_principal_id scope on restore-plan.
    unscoped_snap = tmp_path / "v231-unscoped.json"
    create_snapshot(
        service.client,
        route_name="demo",
        model_id=10,
        server_url="https://gpu.example",
        organization_id=None,
        path=str(unscoped_snap),
    )
    service.calls.clear()
    with pytest.raises(PlanInvalidError) as unscoped_mismatch:
        build_restore_plan(
            service.client,
            snapshot_path=str(unscoped_snap),
            server_url="https://gpu.example",
            organization_id="99",
        )
    assert unscoped_mismatch.value.details["reason"] == "snapshot_organization_mismatch"
    assert service.calls == []

    service.model["replicas"] = 3
    scoped_from_unscoped, _ = build_restore_plan(
        service.client,
        snapshot_path=str(unscoped_snap),
        server_url="https://gpu.example",
        organization_id="7",
    )
    assert scoped_from_unscoped["target_identity"]["requested_organization_id"] == "7"

    plan, _ = build_restore_plan(
        service.client,
        snapshot_path=str(snap_path),
        server_url="https://gpu.example",
        organization_id="7",
    )
    applied, _ = apply_model_change_plan(
        service.client,
        plan=plan,
        confirmed=True,
        expected_organization_id="7",
    )
    service.http.headers["X-Organization-Id"] = "99"
    with (
        patch("gpustack_ctl.inference.inference_smoke.run_inference_smoke") as request,
        pytest.raises(UserActionRequiredError) as caught,
    ):
        verify_restoration(
            service.client,
            plan=plan,
            applied_result=applied,
            management_base_url="https://gpu.example",
            inference_api_key="scoped-test",
            allow_model_change=allow_model_change,
        )
    assert caught.value.details["reason"] == "restore_environment_mismatch"
    assert caught.value.details["fields"] == ["organization_id"]
    request.assert_not_called()


def test_v231_cli_restore_plan_restore_verify_and_runtime_verify_org_scope(
    tmp_path, capsys
):
    import json

    from gpustack_ctl.cli import main
    from gpustack_ctl.core.config import Settings

    service = _V231OrgService(owner_principal_id=7, requested_org="7")
    snap_path = tmp_path / "v231-cli-snap.json"
    create_snapshot(
        service.client,
        route_name="demo",
        model_id=10,
        server_url="https://gpu.example",
        organization_id="7",
        path=str(snap_path),
    )
    service.model["replicas"] = 3
    plan_path = tmp_path / "v231-cli-plan.json"
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("https://gpu.example", "mgmt-key"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=service.client),
    ):
        assert (
            main(
                [
                    "--organization-id",
                    "7",
                    "models",
                    "restore-plan",
                    "--snapshot-file",
                    str(snap_path),
                    "--save-to",
                    str(plan_path),
                    "--output",
                    "json",
                ]
            )
            == 0
        )
        plan_payload = json.loads(capsys.readouterr().out)
        plan = plan_payload["data"]["plan"]

        applied, _ = apply_model_change_plan(
            service.client, plan=plan, confirmed=True, expected_organization_id="7"
        )
        apply_path = tmp_path / "v231-cli-apply.json"
        apply_path.write_text(json.dumps(applied), encoding="utf-8")
        apply_path.chmod(0o600)

        rollout_file = tmp_path / "v231-cli-rollout.json"
        prepare_rollout(
            service.client,
            plan=plan,
            applied_result=applied,
            path=str(rollout_file),
            purpose="recovery",
            snapshot_path=str(snap_path),
        )
        service.journal = rollout_file
        execute(service, rollout_file)

        # Mismatched org fails via CLI before smoke.
        key_file = tmp_path / "inference.key"
        key_file.write_text("scoped-test\n", encoding="utf-8")
        key_file.chmod(0o600)
        service.http.headers["X-Organization-Id"] = "99"
        assert (
            main(
                [
                    "--organization-id",
                    "99",
                    "models",
                    "restore-verify",
                    "--plan-file",
                    str(plan_path),
                    "--apply-result-file",
                    str(apply_path),
                    "--rollout-file",
                    str(rollout_file),
                    "--api-key-file",
                    str(key_file),
                    "--output",
                    "json",
                ]
            )
            != 0
        )
        mismatch_out = json.loads(capsys.readouterr().out)
        assert (
            mismatch_out["errors"][0]["details"]["reason"]
            == "restore_environment_mismatch"
        )

        service.http.headers["X-Organization-Id"] = "7"
        with (
            patch(
                "gpustack_ctl.models.restoration_verification.verify_restoration",
                wraps=verify_restoration,
            ),
            patch(
                "gpustack_ctl.deploy.deployment_readiness.wait_for_existing_model_readiness",
                return_value=(readiness(plan), []),
            ),
            patch(
                "gpustack_ctl.inference.inference_smoke.run_inference_smoke",
                return_value=({**smoke(), "model": "org7/demo"}, []),
            ),
        ):
            assert (
                main(
                    [
                        "--organization-id",
                        "7",
                        "models",
                        "restore-verify",
                        "--plan-file",
                        str(plan_path),
                        "--apply-result-file",
                        str(apply_path),
                        "--rollout-file",
                        str(rollout_file),
                        "--api-key-file",
                        str(key_file),
                        "--output",
                        "json",
                    ]
                )
                == 0
            )
            restore_out = json.loads(capsys.readouterr().out)
            assert restore_out["data"]["restore_success"] is True

            assert (
                main(
                    [
                        "--organization-id",
                        "7",
                        "models",
                        "runtime",
                        "verify",
                        "--plan-file",
                        str(plan_path),
                        "--apply-result-file",
                        str(apply_path),
                        "--rollout-file",
                        str(rollout_file),
                        "--api-key-file",
                        str(key_file),
                        "--output",
                        "json",
                    ]
                )
                == 0
            )
            runtime_out = json.loads(capsys.readouterr().out)
            assert runtime_out["data"]["restore_success"] is True
