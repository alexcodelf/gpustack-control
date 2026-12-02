"""Regression tests for GPUStack v2.3.0 model lifecycle alignment."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from gpustack.schemas.model_evaluations import (
    ModelEvaluationResult,
    ResourceClaim,
    RoleResourceClaim,
    RoleResourceDemand,
)
from gpustack.schemas.models import (
    ExtendedKVCacheConfig,
    GPUTypeSelector,
    ModelPublic,
    ScalingSchedule,
)

from gpustack_ctl.core.errors import (
    APIError,
    DependencyError,
    UserActionRequiredError,
    ValidationError,
)
from gpustack_ctl.deploy.creation_verification import (
    expected_model_configuration,
    model_field_matches,
    verify_created_model,
)
from gpustack_ctl.deploy.deploy_executor import apply_deployment_plan
from gpustack_ctl.deploy.deployment_identity import (
    build_deployment_identity,
    require_requested_model_scope,
)
from gpustack_ctl.deploy.planner.contracts import compute_plan_hash
from gpustack_ctl.models.model_evaluation import (
    _RESULT_FIELDS,
    evaluate_model,
    validate_evaluation_result,
)
from gpustack_ctl.models.model_management import (
    ModelSelector,
    scale_model,
    stop_model,
    update_model,
)
from gpustack_ctl.models.model_observation import (
    ModelObservation,
    normalize_model_for_update,
)
from gpustack_ctl.models.model_update_payload import (
    MODEL_UPDATE_PROTECTED_FIELDS,
    ModelUpdateRequest,
    prepare_model_update,
    verify_model_update_persistence,
)
from tests.unit.test_deploy_apply import FakeClient as DeployFakeClient
from tests.unit.test_deploy_apply import _build_plan
from tests.unit.test_model_management import FakeClient as ModelFakeClient
from tests.unit.test_model_management import _model as make_model

pytestmark = pytest.mark.slow

ENABLED_SCHEDULE = {
    "enabled": True,
    "baseline_replicas": 1,
    "rules": [
        {
            "start_cron": "0 9 * * *",
            "duration_seconds": 3600,
            "replicas": 3,
        }
    ],
}


def _mock_model_client(observed: dict) -> SimpleNamespace:
    def handler(request: httpx.Request) -> httpx.Response:
        if (
            request.method == "GET"
            and request.url.path == f"/v2/models/{observed['id']}"
        ):
            return httpx.Response(200, json=observed)
        return httpx.Response(404)

    transport = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://gpu.example"
    )
    return SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: transport)
    )


def _base_create_payload(**overrides) -> dict:
    payload = {
        "name": "qwen-230",
        "source": "huggingface",
        "huggingface_repo_id": "Qwen/Qwen3-8B",
        "backend": "vLLM",
        "replicas": 1,
        "cluster_id": 1,
        "enable_model_route": True,
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Task 1: Nested 2.3.0 object normalization & read-only ModelPublic fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "submitted",
    [
        {"type": "NVIDIA H100"},
        {
            "type": "NVIDIA H100",
            "accelerator_sliced_memory_percentage": None,
            "accelerator_sliced_cores_percentage": None,
        },
        {
            "type": "NVIDIA H100",
            "accelerator_sliced_memory_percentage": 0,
            "accelerator_sliced_cores_percentage": None,
        },
        {"type": "NVIDIA H100", "accelerator_sliced_memory_percentage": 50},
        {
            "type": "NVIDIA H100",
            "accelerator_sliced_memory_percentage": 50,
            "accelerator_sliced_cores_percentage": None,
        },
        {"type": "NVIDIA H100", "accelerator_partitioned_profile": "1g.5gb"},
    ],
)
def test_gpu_type_selector_verification_matches_upstream_normalization(submitted):
    server_selector = GPUTypeSelector.model_validate(submitted).model_dump()
    payload = _base_create_payload(gpu_type_selector=submitted)
    observed = {**payload, "id": 10, "gpu_type_selector": server_selector}
    observed.pop("enable_model_route")

    verification = verify_created_model(
        _mock_model_client(observed), model_id=10, create_payload=payload
    )
    assert verification["configuration"] == "matched"

    model = make_model(id=10)
    prepared = prepare_model_update(
        model, ModelUpdateRequest({"gpu_type_selector": submitted})
    )
    verify_model_update_persistence(
        {**model, "gpu_type_selector": server_selector}, prepared, model_id=10
    )


@pytest.mark.parametrize(
    ("submitted", "persisted"),
    [
        (
            {"type": "NVIDIA H100"},
            {
                "type": "NVIDIA H100",
                "accelerator_sliced_memory_percentage": 50,
                "accelerator_sliced_cores_percentage": 100,
                "accelerator_partitioned_profile": None,
            },
        ),
        (
            {"type": "NVIDIA H100"},
            {
                "type": "NVIDIA H100",
                "accelerator_sliced_memory_percentage": None,
                "accelerator_sliced_cores_percentage": None,
                "accelerator_partitioned_profile": "1g.5gb",
            },
        ),
        (
            {"type": "NVIDIA H100", "accelerator_sliced_memory_percentage": 50},
            {
                "type": "NVIDIA H100",
                "accelerator_sliced_memory_percentage": 50,
                "accelerator_sliced_cores_percentage": 25,
                "accelerator_partitioned_profile": None,
            },
        ),
    ],
)
def test_gpu_type_selector_verification_still_detects_mismatches(submitted, persisted):
    assert model_field_matches("gpu_type_selector", submitted, persisted) is False


def test_role_level_gpu_type_selector_and_shared_kv_cache_normalize():
    submitted_roles = [
        {
            "name": "prefill",
            "replicas": 1,
            "gpu_type_selector": {"type": "NVIDIA H100"},
            "extended_kv_cache": {
                "enabled": True,
                "mode": "shared",
                "cache_service_id": 7,
                "ram_ratio": 1.2,
                "ram_size": 16,
            },
        }
    ]
    observed_roles = [
        {
            "name": "prefill",
            "replicas": 1,
            "gpu_type_selector": GPUTypeSelector.model_validate(
                {"type": "NVIDIA H100"}
            ).model_dump(),
            "extended_kv_cache": {
                "enabled": True,
                "mode": "shared",
                "cache_service_id": 7,
                "ram_ratio": None,
                "ram_size": None,
                "chunk_size": None,
            },
        }
    ]
    payload = _base_create_payload(roles=submitted_roles)
    observed = {**payload, "id": 10, "roles": observed_roles}
    observed.pop("enable_model_route")

    verification = verify_created_model(
        _mock_model_client(observed), model_id=10, create_payload=payload
    )
    assert verification["configuration"] == "matched"


def test_scaling_schedule_verification_matches_upstream_defaults_and_pause_rules():
    # Enabled schedule omitting paused and rule name: Server defaults paused=False, name=None
    server_enabled = ScalingSchedule.model_validate(ENABLED_SCHEDULE).model_dump()
    assert server_enabled["paused"] is False
    assert server_enabled["rules"][0]["name"] is None
    assert model_field_matches("scaling_schedule", ENABLED_SCHEDULE, server_enabled)

    # Updating an already-paused enabled schedule while omitting paused: Server preserves paused=True
    server_preserved_pause = {**server_enabled, "paused": True}
    assert model_field_matches(
        "scaling_schedule", ENABLED_SCHEDULE, server_preserved_pause
    )

    # Explicit paused=True on enabled schedule still strictly verified
    explicit_paused = {**ENABLED_SCHEDULE, "paused": True}
    assert model_field_matches(
        "scaling_schedule", explicit_paused, server_preserved_pause
    )
    assert not model_field_matches("scaling_schedule", explicit_paused, server_enabled)

    # Disabled schedule with paused=True: Server forces paused=False
    disabled_with_paused = {"enabled": False, "paused": True, "rules": []}
    server_disabled = {
        "enabled": False,
        "paused": False,
        "baseline_replicas": None,
        "rules": [],
    }
    expected = expected_model_configuration({"scaling_schedule": disabled_with_paused})
    assert expected["scaling_schedule"]["paused"] is False
    assert model_field_matches(
        "scaling_schedule", expected["scaling_schedule"], server_disabled
    )

    # Altered rule replicas must still fail verification
    mutated = deepcopy(server_enabled)
    mutated["rules"][0]["replicas"] = 9
    assert not model_field_matches("scaling_schedule", ENABLED_SCHEDULE, mutated)


def test_extended_kv_cache_shared_mode_allows_server_cleared_local_knobs():
    submitted = {
        "enabled": True,
        "mode": "shared",
        "cache_service_id": 7,
        "ram_ratio": 1.2,
        "ram_size": 32,
        "chunk_size": 256,
    }
    server_ext = ExtendedKVCacheConfig.model_validate(submitted).model_dump(mode="json")
    # Mirror Server _drop_local_only_cache_knobs
    server_ext["ram_size"] = None
    server_ext["ram_ratio"] = None

    expected = expected_model_configuration({"extended_kv_cache": submitted})
    assert expected["extended_kv_cache"]["ram_size"] is None
    assert expected["extended_kv_cache"]["ram_ratio"] is None
    assert expected["extended_kv_cache"]["chunk_size"] == 256
    assert model_field_matches(
        "extended_kv_cache", expected["extended_kv_cache"], server_ext
    )

    # Dropping chunk_size in shared mode still fails verification
    assert not model_field_matches(
        "extended_kv_cache",
        expected["extended_kv_cache"],
        {**server_ext, "chunk_size": None},
    )

    # Local mode keeps strict ram_size/ram_ratio verification
    local = {"enabled": True, "mode": "local", "ram_ratio": 1.5, "ram_size": 32}
    assert not model_field_matches(
        "extended_kv_cache",
        local,
        {**local, "ram_size": None, "ram_ratio": None},
    )

    # Disabled shared cache is not cleared by Server (is_shared() is False)
    disabled_shared = {
        "enabled": False,
        "mode": "shared",
        "cache_service_id": 7,
        "ram_size": 32,
    }
    assert not model_field_matches(
        "extended_kv_cache",
        disabled_shared,
        {**disabled_shared, "ram_size": None},
    )


@pytest.mark.parametrize(
    "field",
    ["role_status", "stale", "degradations", "restarting_since", "deleted_at"],
)
def test_230_readonly_model_public_fields_are_protected_and_excluded(field):
    assert field in ModelPublic.model_fields
    assert field in MODEL_UPDATE_PROTECTED_FIELDS

    with pytest.raises(ValidationError) as caught:
        ModelUpdateRequest(patch={field: None})
    assert caught.value.details["fields"] == [field]

    snapshot = normalize_model_for_update(
        {
            **make_model(),
            "role_status": {"prefill": {"desired": 1, "ready": 1}},
            "stale": True,
            "degradations": ["member_unhealthy"],
            "restarting_since": "2026-11-20T00:00:00Z",
            "deleted_at": "2026-11-22T00:00:00Z",
        },
        include_fields={field},
    )
    assert field not in snapshot


# ---------------------------------------------------------------------------
# Task 2: deploy_executor write_outcome exhaustiveness & scheduled replicas
# ---------------------------------------------------------------------------


def test_deploy_apply_succeeded_write_outcome_is_never_mislabeled_rejected():
    plan = _build_plan()
    client = DeployFakeClient(
        model_create_error=APIError(
            "response decode failed after commit",
            code="api_error",
            details={"request_outcome": "succeeded"},
        ),
        model_create_error_after_store=True,
    )

    with pytest.raises(APIError) as caught:
        apply_deployment_plan(
            client,
            raw_plan_payload=plan,
            confirmed=True,
            expected_url="http://gpu.example",
        )

    assert caught.value.code == "write_observation_failed"
    assert caught.value.details["request_outcome"] == "succeeded"
    assert caught.value.details["partial_success"] is True
    assert "rejected" not in caught.value.message.lower()


@pytest.mark.parametrize(
    ("schedule", "observed_replicas", "should_pass"),
    [
        (ENABLED_SCHEDULE, 3, True),
        (ENABLED_SCHEDULE, 1, True),
        (ENABLED_SCHEDULE, 99, False),
        ({**ENABLED_SCHEDULE, "paused": True}, 0, True),
        ({**ENABLED_SCHEDULE, "paused": True}, 1, False),
        ({"enabled": False, "rules": []}, 1, True),
        ({"enabled": False, "rules": []}, 3, False),
        (None, 1, True),
        (None, 3, False),
    ],
)
def test_verify_created_model_replicas_under_scaling_schedule(
    schedule, observed_replicas, should_pass
):
    payload = _base_create_payload(replicas=1)
    if schedule is not None:
        payload["scaling_schedule"] = schedule
    observed = {**payload, "id": 10, "replicas": observed_replicas}
    observed.pop("enable_model_route")
    if schedule is not None:
        observed["scaling_schedule"] = ScalingSchedule.model_validate(
            schedule
        ).model_dump()
        if not schedule.get("enabled"):
            observed["scaling_schedule"]["paused"] = False

    if should_pass:
        verification = verify_created_model(
            _mock_model_client(observed), model_id=10, create_payload=payload
        )
        assert verification["configuration"] == "matched"
    else:
        with pytest.raises(APIError) as caught:
            verify_created_model(
                _mock_model_client(observed), model_id=10, create_payload=payload
            )
        assert caught.value.code == "deployment_configuration_unverified"
        assert caught.value.data["verification"]["mismatched_fields"] == ["replicas"]


def _build_scheduled_plan(schedule: dict, *, replicas: int = 1) -> dict:
    plan = _build_plan()
    plan["reviewed_spec"]["replicas"] = replicas
    plan["reviewed_spec"]["scaling_schedule"] = deepcopy(schedule)
    plan["evaluation"]["request"]["model_specs"][0]["replicas"] = replicas
    plan["evaluation"]["request"]["model_specs"][0]["scaling_schedule"] = deepcopy(
        schedule
    )
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
    return plan


def test_deploy_apply_wait_uses_server_computed_scheduled_replicas():
    plan = _build_scheduled_plan(ENABLED_SCHEDULE, replicas=1)
    client = DeployFakeClient(ready_after_model_gets=0)
    original_create = client.models.create

    def create_with_schedule(payload):
        created = original_create(payload)
        # Server computes active window replicas=3 and populates schedule defaults
        updates = {
            "replicas": 3,
            "ready_replicas": 3,
            "scaling_schedule": ScalingSchedule.model_validate(
                ENABLED_SCHEDULE
            ).model_dump(),
        }
        created.update(updates)
        client.models.created_items[-1].update(updates)
        return created

    client.models.create = create_with_schedule

    result, warnings = apply_deployment_plan(
        client,
        raw_plan_payload=plan,
        wait=True,
        wait_timeout_seconds=1.0,
        wait_interval_seconds=0.01,
        confirmed=True,
        expected_url="http://gpu.example",
    )

    assert not warnings
    assert result["verification"]["configuration"] == "matched"
    assert result["wait"]["completed"] is True
    assert result["model"]["replicas"] == 3
    assert result["progress"][-1]["expected_replicas"] == 3


def test_deploy_apply_wait_with_zero_scheduled_replicas_stops_cleanly():
    paused_schedule = {**ENABLED_SCHEDULE, "paused": True}
    plan = _build_scheduled_plan(paused_schedule, replicas=1)
    client = DeployFakeClient(ready_after_model_gets=0)
    original_create = client.models.create

    def create_paused(payload):
        created = original_create(payload)
        updates = {
            "replicas": 0,
            "ready_replicas": 0,
            "scaling_schedule": ScalingSchedule.model_validate(
                paused_schedule
            ).model_dump(),
        }
        created.update(updates)
        client.models.created_items[-1].update(updates)
        return created

    client.models.create = create_paused

    with pytest.raises(UserActionRequiredError) as caught:
        apply_deployment_plan(
            client,
            raw_plan_payload=plan,
            wait=True,
            wait_timeout_seconds=1.0,
            wait_interval_seconds=0.01,
            confirmed=True,
            expected_url="http://gpu.example",
        )

    assert caught.value.details["reason"] == "scheduled_replicas_zero"
    assert caught.value.details["request_outcome"] == "succeeded"
    assert caught.value.details["partial_success"] is True
    assert caught.value.data["verification"]["configuration"] == "matched"


# ---------------------------------------------------------------------------
# Task 3: model_management write_outcome & scaling_schedule guards
# ---------------------------------------------------------------------------


def test_update_model_succeeded_write_outcome_is_observation_failed():
    client = ModelFakeClient(models=[make_model()])
    with patch(
        "gpustack_ctl.models.model_management.submit_model_update",
        side_effect=APIError(
            "post-commit decode error",
            code="api_error",
            details={"request_outcome": "succeeded"},
        ),
    ):
        with pytest.raises(APIError) as caught:
            update_model(
                client,
                selector=ModelSelector(name="qwen-main"),
                request=ModelUpdateRequest({"description": "updated"}),
            )

    assert caught.value.code == "write_observation_failed"
    assert caught.value.details["request_outcome"] == "succeeded"


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("current_replicas", [0, 2])
def test_stop_and_scale_reject_active_scaling_schedule_before_put(
    paused, current_replicas
):
    schedule = {**ENABLED_SCHEDULE, "paused": paused}
    for operation in ("stop", "scale_same", "scale_different"):
        client = ModelFakeClient(
            models=[
                {
                    **make_model(replicas=current_replicas),
                    "scaling_schedule": schedule,
                }
            ]
        )
        with pytest.raises(ValidationError) as caught:
            if operation == "stop":
                stop_model(client, selector=ModelSelector(name="qwen-main"))
            elif operation == "scale_same":
                scale_model(
                    client,
                    selector=ModelSelector(name="qwen-main"),
                    replicas=current_replicas,
                )
            else:
                scale_model(
                    client,
                    selector=ModelSelector(name="qwen-main"),
                    replicas=current_replicas + 1,
                )

        assert caught.value.details["reason"] == "replicas_managed_by_scaling_schedule"
        assert caught.value.details["request_outcome"] == "not_sent"
        assert "scaling_schedule" in str(caught.value)
        if operation == "stop":
            assert "disable or pause" in str(caught.value)
        else:
            assert "disable the schedule" in str(caught.value)
            assert "pause" not in str(caught.value)
        assert client.models.last_update_payload is None


def test_stop_and_scale_allow_disabled_scaling_schedule():
    disabled = {"enabled": False, "paused": False, "rules": []}
    client = ModelFakeClient(
        models=[{**make_model(replicas=2), "scaling_schedule": disabled}]
    )
    result, _ = scale_model(
        client, selector=ModelSelector(name="qwen-main"), replicas=3
    )
    assert result["model_after"]["replicas"] == 3

    stopped, _ = stop_model(client, selector=ModelSelector(name="qwen-main"))
    assert stopped["model_after"]["replicas"] == 0


# ---------------------------------------------------------------------------
# Task 4: model_evaluation 2.3.0 PD result fields & schema baseline
# ---------------------------------------------------------------------------


def test_model_evaluation_result_fields_and_schema_baseline():
    assert {
        "role_resource_claims",
        "role_resource_claims_by_cluster_id",
        "role_resource_demands_by_cluster_id",
    } <= _RESULT_FIELDS

    upstream_result = ModelEvaluationResult(
        compatible=True,
        compatibility_messages=[],
        scheduling_messages=[],
        resource_claim=ResourceClaim(ram=2048, vram=4096),
        resource_claim_by_cluster_id={1: ResourceClaim(ram=2048, vram=4096)},
        role_resource_claims=[
            RoleResourceClaim(
                role="prefill",
                replicas=2,
                ram=1024,
                vram=2048,
                per_replica=ResourceClaim(ram=512, vram=1024),
            ),
            RoleResourceClaim(
                role="decode",
                replicas=2,
                ram=1024,
                vram=2048,
                per_replica=None,
            ),
        ],
        role_resource_claims_by_cluster_id={
            1: [
                RoleResourceClaim(
                    role="prefill",
                    replicas=2,
                    ram=1024,
                    vram=2048,
                    per_replica=ResourceClaim(ram=512, vram=1024),
                )
            ]
        },
        role_resource_demands_by_cluster_id={
            1: [
                RoleResourceDemand(
                    role="decode",
                    replicas=2,
                    placeable=1,
                    ram=1024,
                    vram=2048,
                    per_replica=ResourceClaim(ram=512, vram=1024),
                )
            ]
        },
    ).model_dump(mode="json")

    validate_evaluation_result(upstream_result, cluster_id=1)

    # Full evaluate_model preserves PD fields and reports GPUStack v2.3.1 baseline
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and request.url.path == "/v2/model-evaluations"
        return httpx.Response(200, json={"results": [upstream_result]})

    transport = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://gpu.example"
    )
    client = SimpleNamespace(
        http_client=SimpleNamespace(get_httpx_client=lambda: transport)
    )
    report = evaluate_model(
        client,
        request={
            "cluster_id": 1,
            "model_specs": [
                {"source": "local_path", "local_path": "/models/demo", "replicas": 1}
            ],
        },
        server_url="https://gpu.example",
    )
    assert report["schema_baseline"] == "GPUStack v2.3.1"
    assert report["status"] == "compatible"
    assert (
        report["result"]["role_resource_claims"]
        == upstream_result["role_resource_claims"]
    )
    assert (
        report["result"]["role_resource_claims_by_cluster_id"]
        == upstream_result["role_resource_claims_by_cluster_id"]
    )
    assert (
        report["result"]["role_resource_demands_by_cluster_id"]
        == upstream_result["role_resource_demands_by_cluster_id"]
    )


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        (
            "role_resource_claims",
            [{"role": "prefill", "replicas": True, "ram": 1, "vram": 1}],
        ),
        (
            "role_resource_claims_by_cluster_id",
            {"2": [{"role": "prefill", "replicas": 1, "ram": 1, "vram": 1}]},
        ),
        (
            "role_resource_demands_by_cluster_id",
            {"1": [{"role": "decode", "replicas": 1, "ram": 1, "vram": 1}]},
        ),
        (
            "role_resource_claims",
            [
                {
                    "role": "prefill",
                    "replicas": 1,
                    "ram": 1,
                    "vram": 1,
                    "per_replica": {"ram": -1, "vram": 1},
                }
            ],
        ),
    ],
)
def test_model_evaluation_rejects_malformed_230_pd_result_fields(field, bad_value):
    base = {
        "compatible": True,
        "compatibility_messages": [],
        "scheduling_messages": [],
        "default_spec": None,
        "resource_claim": {"ram": 1024, "vram": 2048},
        "resource_claim_by_cluster_id": {"1": {"ram": 1024, "vram": 2048}},
        "error": None,
        "error_message": None,
        field: bad_value,
    }
    with pytest.raises(APIError) as caught:
        validate_evaluation_result(base, cluster_id=1)
    assert caught.value.code == "evaluation_response_invalid"
    assert field in caught.value.details["fields"]


# ---------------------------------------------------------------------------
# Task 5: model_observation & deployment_identity ownership vs organization
# ---------------------------------------------------------------------------


def test_model_observation_identity_separates_owner_principal_and_legacy_org():
    # GPUStack 2.3.0 model has owner_principal_id without legacy organization_id
    model_230 = {**make_model(), "owner_principal_id": 42}
    status_230 = ModelObservation(model_230, [], []).to_status()
    assert status_230["identity"]["owner_principal_id"] == 42
    assert "organization_id" not in status_230["identity"]

    # Legacy model with organization_id keeps organization_id
    model_legacy = {**make_model(), "organization_id": 7, "owner_principal_id": 42}
    status_legacy = ModelObservation(model_legacy, [], []).to_status()
    assert status_legacy["identity"]["organization_id"] == 7
    assert status_legacy["identity"]["owner_principal_id"] == 42


def test_deployment_identity_keeps_adr0016_tenant_scope_separation():
    model = {"id": 10, "name": "demo", "cluster_id": 2, "owner_principal_id": 42}
    route = {"id": 7, "name": "demo", "owner_principal_id": 42, "raw": {"id": 7}}
    identity = build_deployment_identity(
        model=model,
        route=route,
        targets=[{"id": 8, "model_id": 10, "route_id": 7}],
        server_url="https://gpu.example",
        organization_id="42",
    )
    assert identity["owner_principal_id"] == 42
    assert identity["requested_organization_id"] == "42"
    assert identity["organization_id"] is None
    assert identity["tenant_context"]["status"] == "unknown"

    # Requested scope verification still falls back to owner_principal_id
    require_requested_model_scope(model, "42")


def test_update_model_persistence_succeeds_when_230_server_normalizes_nested_fields():
    model = {
        **make_model(id=10),
        "scaling_schedule": {**ENABLED_SCHEDULE, "paused": True},
    }
    prepared = prepare_model_update(
        model,
        ModelUpdateRequest(
            {
                "gpu_type_selector": {"type": "NVIDIA H100"},
                "scaling_schedule": ENABLED_SCHEDULE,
                "extended_kv_cache": {
                    "enabled": True,
                    "mode": "shared",
                    "cache_service_id": 7,
                    "ram_ratio": 1.2,
                    "ram_size": 32,
                },
            }
        ),
    )
    model_after = {
        **model,
        "gpu_type_selector": GPUTypeSelector.model_validate(
            {"type": "NVIDIA H100"}
        ).model_dump(),
        "scaling_schedule": {
            **ScalingSchedule.model_validate(ENABLED_SCHEDULE).model_dump(),
            "paused": True,
        },
        "extended_kv_cache": {
            "enabled": True,
            "mode": "shared",
            "cache_service_id": 7,
            "ram_ratio": None,
            "ram_size": None,
            "chunk_size": None,
        },
    }
    verify_model_update_persistence(model_after, prepared, model_id=10)

    # Confirm genuinely dropped nested field still fails
    with pytest.raises(DependencyError):
        verify_model_update_persistence(
            {**model_after, "gpu_type_selector": None}, prepared, model_id=10
        )


def test_model_field_matches_rejects_server_normalization_violations():
    # Disabled scaling_schedule persisting paused=True must fail verification.
    persisted_paused = {
        "enabled": False,
        "paused": True,
        "baseline_replicas": None,
        "rules": [],
    }
    for submitted in (
        {"enabled": False, "paused": True, "rules": []},
        {"enabled": False, "paused": False, "rules": []},
        {"enabled": False, "rules": []},
    ):
        assert not model_field_matches("scaling_schedule", submitted, persisted_paused)

    # Shared extended_kv_cache retaining stale ram_size or ram_ratio must fail.
    shared_submitted = {
        "enabled": True,
        "mode": "shared",
        "cache_service_id": 7,
        "ram_size": 32,
        "ram_ratio": 1.2,
    }
    shared_minimal = {"enabled": True, "mode": "shared", "cache_service_id": 7}
    stale_ram_size = {
        "enabled": True,
        "mode": "shared",
        "cache_service_id": 7,
        "ram_size": 32,
        "ram_ratio": None,
        "chunk_size": None,
    }
    stale_ram_ratio = {
        "enabled": True,
        "mode": "shared",
        "cache_service_id": 7,
        "ram_size": None,
        "ram_ratio": 1.2,
        "chunk_size": None,
    }
    assert not model_field_matches(
        "extended_kv_cache", shared_submitted, stale_ram_size
    )
    assert not model_field_matches(
        "extended_kv_cache", shared_submitted, stale_ram_ratio
    )
    assert not model_field_matches("extended_kv_cache", shared_minimal, stale_ram_size)
    # Omitting nullable cleared knobs on observed shared cache still matches.
    assert model_field_matches("extended_kv_cache", shared_submitted, shared_minimal)

    # Sliced gpu_type_selector where server drops cores to None must fail.
    dropped_cores = {
        "type": "NVIDIA H100",
        "accelerator_sliced_memory_percentage": 50,
        "accelerator_sliced_cores_percentage": None,
        "accelerator_partitioned_profile": None,
    }
    assert not model_field_matches(
        "gpu_type_selector",
        {
            "type": "NVIDIA H100",
            "accelerator_sliced_memory_percentage": 50,
            "accelerator_sliced_cores_percentage": 100,
        },
        dropped_cores,
    )
    assert not model_field_matches(
        "gpu_type_selector",
        {"type": "NVIDIA H100", "accelerator_sliced_memory_percentage": 50},
        dropped_cores,
    )


def test_deployment_change_write_verified_change_preserves_normalization_and_succeeded_outcome():
    from gpustack_ctl.clients.gpustack_adapter import adapt_client
    from gpustack_ctl.deploy.deployment_change import _write_verified_change

    # (a) Normalized access_policy and stripped lora_name prefix verify cleanly.
    current = make_model(id=10, name="qwen-main")
    stored = dict(current)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT" and request.url.path == "/v2/models/10":
            import json

            body = json.loads(request.content)
            stored.update(body)
            if stored.get("access_policy") == "allowed_users":
                stored["access_policy"] = "allowed_principals"
            if isinstance(stored.get("lora_list"), list):
                stored["lora_list"] = [
                    {
                        **entry,
                        "lora_name": entry["lora_name"].removeprefix("qwen-main:"),
                    }
                    for entry in stored["lora_list"]
                ]
            return httpx.Response(200, json=dict(stored))
        if request.method == "GET" and request.url.path == "/v2/models/10":
            return httpx.Response(200, json=dict(stored))
        return httpx.Response(404)

    with httpx.Client(
        base_url="https://gpu.example", transport=httpx.MockTransport(handler)
    ) as transport:
        adapter = adapt_client(
            SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport)
            )
        )
        after, _ = _write_verified_change(
            adapter,
            current,
            {
                "access_policy": "allowed_users",
                "lora_list": [
                    {
                        "lora_name": "qwen-main:adapter-a",
                        "source": "huggingface",
                        "lora_repo_name": "org/adapter-a",
                    }
                ],
            },
            model_id=10,
        )
        assert after["access_policy"] == "allowed_principals"
        assert after["lora_list"][0]["lora_name"] == "adapter-a"

        # (b) Post-commit response failure (request_outcome="succeeded") is never unknown.
        with patch(
            "gpustack_ctl.deploy.deployment_change.submit_model_update",
            side_effect=APIError(
                "response decode failed after commit",
                code="api_error",
                details={"request_outcome": "succeeded"},
            ),
        ):
            with pytest.raises(UserActionRequiredError) as caught:
                _write_verified_change(
                    adapter,
                    current,
                    {"description": "updated"},
                    model_id=10,
                )
        assert caught.value.details["reason"] == "post_write_observation_failed"
        assert caught.value.details["request_outcome"] == "succeeded"
        assert caught.value.details["partial_success"] is True


def test_deploy_apply_wait_tracks_mid_wait_scheduled_replica_tick_and_drop_to_zero():
    # Poll 1: replicas=1, ready_replicas=0; Poll 2: schedule ticks 1 -> 3 and ready=3.
    plan = _build_scheduled_plan(ENABLED_SCHEDULE, replicas=1)
    client = DeployFakeClient(ready_after_model_gets=99)
    original_create = client.models.create
    original_get = client.models.get
    wait_polls = 0

    def create_with_schedule(payload):
        created = original_create(payload)
        updates = {
            "replicas": 1,
            "ready_replicas": 0,
            "scaling_schedule": ScalingSchedule.model_validate(
                ENABLED_SCHEDULE
            ).model_dump(),
        }
        created.update(updates)
        client.models.created_items[-1].update(updates)
        return created

    def get_with_tick(model_id, **kwargs):
        nonlocal wait_polls
        wait_polls += 1
        item = original_get(model_id, **kwargs)
        if wait_polls >= 1:
            item.update(replicas=3, ready_replicas=3)
        return item

    client.models.create = create_with_schedule
    client.models.get = get_with_tick

    result, warnings = apply_deployment_plan(
        client,
        raw_plan_payload=plan,
        wait=True,
        wait_timeout_seconds=1.0,
        wait_interval_seconds=0.001,
        confirmed=True,
        expected_url="http://gpu.example",
    )
    assert not warnings
    assert result["wait"]["completed"] is True
    assert result["model"]["replicas"] == 3
    assert result["progress"][-1]["expected_replicas"] == 3

    # Mid-wait drop to 0 under active schedule with baseline_replicas=0 surfaces scheduled_replicas_zero.
    zero_schedule = {**ENABLED_SCHEDULE, "baseline_replicas": 0}
    plan_zero = _build_scheduled_plan(zero_schedule, replicas=1)
    client_zero = DeployFakeClient(ready_after_model_gets=99)
    orig_create_z = client_zero.models.create
    orig_get_z = client_zero.models.get

    def create_zero_sched(payload):
        created = orig_create_z(payload)
        updates = {
            "replicas": 3,
            "ready_replicas": 0,
            "scaling_schedule": ScalingSchedule.model_validate(
                zero_schedule
            ).model_dump(),
        }
        created.update(updates)
        client_zero.models.created_items[-1].update(updates)
        return created

    def get_drop_to_zero(model_id, **kwargs):
        item = orig_get_z(model_id, **kwargs)
        item.update(replicas=0, ready_replicas=0)
        return item

    client_zero.models.create = create_zero_sched
    client_zero.models.get = get_drop_to_zero

    with pytest.raises(UserActionRequiredError) as caught:
        apply_deployment_plan(
            client_zero,
            raw_plan_payload=plan_zero,
            wait=True,
            wait_timeout_seconds=1.0,
            wait_interval_seconds=0.001,
            confirmed=True,
            expected_url="http://gpu.example",
        )
    assert caught.value.details["reason"] == "scheduled_replicas_zero"
    assert caught.value.details["request_outcome"] == "succeeded"
    assert caught.value.details["partial_success"] is True


def test_non_scheduled_model_readiness_keeps_strict_expected_replicas():
    from gpustack_ctl.deploy.readiness_observation import observe_readiness

    route = {"target_count": 1, "ready_target_count": 1}
    # Without an active unpaused schedule, replicas != expected_replicas stays not ready.
    obs = observe_readiness(
        {"replicas": 2, "ready_replicas": 2},
        route,
        expected_replicas=1,
        route_lookup_observed=True,
    )
    assert obs.model_ready is False
    assert obs.ready is False
