"""Alignment tests for GPUStack v2.3.1 schemas, receipts, and write verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gpustack
import gpustack.schemas.models as upstream_models_module
import httpx
import pytest
from gpustack.schemas.model_evaluations import (
    ModelEvaluationRequest,
    ModelEvaluationResult,
)
from gpustack.schemas.model_routes import ModelRouteCreate, ModelRouteUpdate
from gpustack.schemas.models import (
    CategoryEnum,
    ModelCreate,
    ModelPublic,
    ModelRestartResult,
    ModelUpdate,
)

from gpustack_ctl.core.errors import APIError, CLIError, ValidationError
from gpustack_ctl.models.configuration_identity import configuration_revision
from gpustack_ctl.models.configuration_schema import (
    schema_evidence,
    validate_schema_evidence,
)
from gpustack_ctl.models.model_evaluation import _RESULT_FIELDS
from gpustack_ctl.models.model_management import (
    ModelSelector,
    delete_model,
    restart_model,
)
from gpustack_ctl.models.model_observation import (
    _MODEL_UPDATE_EXCLUDED_FIELDS,
    normalize_model_for_update,
)
from gpustack_ctl.models.model_update_payload import (
    MODEL_UPDATE_PROTECTED_FIELDS,
    ModelUpdateRequest,
)
from gpustack_ctl.resources.route_management import (
    create_route,
    delete_route,
    update_route,
)
from gpustack_ctl.resources.write_workflow import run_delete
from tests.unit.cli_runtime_support import http_cli
from tests.unit.rollout_support import Service

FIXTURE_231_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "gpustack_2_3_1_model_schema_projection.json"
)


def _http_client(handler: Any) -> SimpleNamespace:
    http = httpx.Client(
        base_url="https://gpu.example",
        transport=httpx.MockTransport(handler),
    )
    return SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))


def test_upstream_231_pin_and_schema_projection_parity():
    import importlib.metadata

    assert importlib.metadata.version("gpustack") == "2.3.1"
    assert gpustack.__version__ == "v2.3.1"
    fixture = json.loads(FIXTURE_231_PATH.read_text(encoding="utf-8"))
    models_source = Path(upstream_models_module.__file__).read_bytes()
    assert (
        hashlib.sha256(models_source).hexdigest()
        == fixture["x-fixture-source"]["sha256"]
    )

    base_props = set(
        fixture["components"]["schemas"]["ModelBaseProjection"]["properties"]
    )
    for schema_name, cls in (
        ("ModelCreate", ModelCreate),
        ("ModelUpdate", ModelUpdate),
        ("ModelPublic", ModelPublic),
    ):
        upstream_schema = cls.model_json_schema(
            ref_template="#/components/schemas/{model}"
        )
        projected = base_props | set(
            fixture["components"]["schemas"][schema_name]["properties"]
        )
        assert set(upstream_schema["properties"]) == projected

    deleted_at_schema = ModelPublic.model_json_schema(
        ref_template="#/components/schemas/{model}"
    )["properties"]["deleted_at"]
    assert deleted_at_schema.get("readOnly") is True

    proof = schema_evidence(fixture, "https://gpu.example")
    assert proof is not None
    validate_schema_evidence(proof, server_url="https://gpu.example")
    revision = configuration_revision(
        {**fixture["x-model-sample"], "deleted_at": "2026-11-22T01:00:00Z"},
        schema=proof,
    )
    assert "deleted_at" not in revision["configuration"]
    assert revision["not_applicable_fields"] == []

    assert set(ModelEvaluationResult.model_fields) <= _RESULT_FIELDS
    assert {"cluster_id", "model_specs"} <= set(ModelEvaluationRequest.model_fields)


def test_all_231_model_public_only_fields_are_protected_and_excluded():
    from gpustack_ctl.models.model_update_payload import prepare_model_update

    public_only = set(ModelPublic.model_fields) - set(ModelUpdate.model_fields)
    assert "deleted_at" in public_only
    assert public_only <= MODEL_UPDATE_PROTECTED_FIELDS
    assert public_only <= _MODEL_UPDATE_EXCLUDED_FIELDS

    identity_keys = {"id", "created_at", "updated_at"}
    for field in sorted(public_only):
        with pytest.raises(ValidationError) as caught:
            ModelUpdateRequest(patch={field: None})
        assert caught.value.details["fields"] == [field]

        snapshot = normalize_model_for_update(
            {
                "id": 1,
                "name": "qwen-231",
                "source": "local_path",
                "local_path": "/models/qwen",
                "replicas": 1,
                "created_at": "2026-11-22T00:00:00Z",
                "updated_at": "2026-11-22T00:00:00Z",
                field: "2026-11-22T01:00:00Z",
            },
            include_fields={field},
        )
        if field not in identity_keys:
            assert field not in snapshot
        prepared = prepare_model_update(
            snapshot, ModelUpdateRequest({"description": "updated"})
        )
        assert field not in prepared.payload


class ManagedStopBarrierRestartService(Service):
    def __init__(self, *, receipt_overrides: dict[str, Any] | None = None, status=202):
        super().__init__()
        self.spec_digest = "sha1:managed-231"
        self.status = status
        self.receipt_overrides = receipt_overrides or {}
        self.post_restart_polls = 0
        self.model.update(
            roles=[
                {"name": "prefill", "replicas": 1},
                {"name": "decode", "replicas": 1},
            ],
            state="running",
            stale=False,
            role_status={
                "prefill": {"desired": 1, "ready": 1},
                "decode": {"desired": 1, "ready": 1},
            },
        )
        self.instances = [
            {**self.instance(20), "role": "prefill", "spec_digest": "sha1:old"},
            {**self.instance(21), "role": "decode", "spec_digest": "sha1:old"},
        ]

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/openapi.json":
            self.calls.append(request)
            return httpx.Response(
                200, json={"paths": {"/v2/models/{id}/restart": {"post": {}}}}
            )
        if request.method == "POST" and path == "/v2/models/10/restart":
            self.calls.append(request)
            upstream_receipt = ModelRestartResult(
                completed=False,
                phase="restarting",
                observe_url="/v2/models/10",
                spec_digest=self.spec_digest,
                restarted=True,
                deleted_instances=[],
                message="Restart accepted; waiting for all old workloads to stop before rebuilding.",
            ).model_dump(mode="json")
            upstream_receipt.update(self.receipt_overrides)
            # Poll 1 sees old instances draining under restarting_since before replacement starts.
            self.model["restarting_since"] = "2026-11-22T01:00:00Z"
            for item in self.instances:
                item["draining_since"] = "2026-11-22T01:00:00Z"
            return httpx.Response(self.status, json=upstream_receipt)
        if (
            request.method == "GET"
            and path == "/v2/models/10"
            and self.model.get("restarting_since")
        ):
            self.post_restart_polls += 1
            if self.post_restart_polls >= 2:
                self.model["restarting_since"] = None
                self.instances = [
                    {
                        **self.instance(120),
                        "role": "prefill",
                        "spec_digest": self.spec_digest,
                    },
                    {
                        **self.instance(121),
                        "role": "decode",
                        "spec_digest": self.spec_digest,
                    },
                ]
        return super().handler(request)


def test_models_restart_accepts_231_http_202_stop_barrier_receipt_and_verifies_generation():
    service = ManagedStopBarrierRestartService()
    result, warnings = restart_model(
        service.client,
        selector=ModelSelector(model_id=10),
        wait_timeout_seconds=0.5,
        wait_interval_seconds=0.001,
    )
    assert not warnings
    restart = result["restart"]
    assert restart["generation_verified"] is True
    assert restart["new_instance_ids"] == [120, 121]
    receipt = restart["response"]
    assert receipt["accepted"] is True
    assert receipt["completed"] is False
    assert receipt["phase"] == "restarting"
    assert receipt["observe_url"] == "/v2/models/10"
    assert receipt["restarted"] is True
    assert receipt["deleted_instances"] == []
    assert receipt["spec_digest"] == "sha1:managed-231"
    assert service.post_restart_polls >= 2


def test_models_restart_accepts_231_noop_completed_receipt():
    service = ManagedStopBarrierRestartService(
        status=200,
        receipt_overrides={
            "restarted": False,
            "completed": True,
            "phase": "completed",
            "deleted_instances": [],
        },
    )
    service.instances = []
    service.model.update(replicas=0, ready_replicas=0, roles=None)
    result, _ = restart_model(
        service.client,
        selector=ModelSelector(model_id=10),
        wait_timeout_seconds=0.05,
        wait_interval_seconds=0.001,
    )
    assert result["restart"]["generation_verified"] is False
    assert result["restart"]["response"]["completed"] is True
    assert result["restart"]["response"]["phase"] == "completed"


@pytest.mark.parametrize(
    "bad_receipt",
    [
        # 2.3.0-shaped receipt (completed/phase absent) with restarted=True and empty deleted_instances
        {"restarted": True, "spec_digest": "sha1:x", "deleted_instances": []},
        # Contradictory completed=True with restarted=True and empty deleted_instances
        {
            "accepted": True,
            "completed": True,
            "phase": "completed",
            "restarted": True,
            "spec_digest": "sha1:x",
            "deleted_instances": [],
        },
        {
            "accepted": True,
            "completed": True,
            "phase": "restarting",
            "restarted": True,
            "spec_digest": "sha1:x",
            "deleted_instances": [],
        },
        # restarted=False must still have empty deleted_instances
        {
            "accepted": True,
            "completed": False,
            "phase": "restarting",
            "restarted": False,
            "spec_digest": "sha1:x",
            "deleted_instances": ["inst-1"],
        },
        # Invalid optional 2.3.1 field types
        {
            "accepted": "yes",
            "completed": False,
            "phase": "restarting",
            "restarted": True,
            "spec_digest": "sha1:x",
            "deleted_instances": [],
        },
        {
            "accepted": True,
            "completed": False,
            "phase": "invalid_phase",
            "restarted": True,
            "spec_digest": "sha1:x",
            "deleted_instances": [],
        },
    ],
)
def test_models_restart_preserves_receipt_strictness_for_invalid_combinations(
    bad_receipt: dict[str, Any],
):
    class RawReceiptService(Service):
        def handler(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/openapi.json":
                return httpx.Response(
                    200, json={"paths": {"/v2/models/{id}/restart": {"post": {}}}}
                )
            if request.method == "POST" and request.url.path == "/v2/models/10/restart":
                return httpx.Response(202, json=bad_receipt)
            return super().handler(request)

    with pytest.raises(CLIError) as caught:
        restart_model(
            RawReceiptService().client,
            selector=ModelSelector(model_id=10),
            wait_timeout_seconds=0.05,
            wait_interval_seconds=0.001,
        )
    assert caught.value.code == "write_observation_failed"
    assert caught.value.data["restart"]["request_outcome"] == "succeeded"


def test_routes_create_and_update_support_231_decision_category():
    assert CategoryEnum.DECISION.value == "decision"
    created_schema = ModelRouteCreate(name="jev-router", categories=["decision"])
    updated_schema = ModelRouteUpdate(name="jev-router", categories=["decision"])
    assert created_schema.categories == ["decision"]
    assert updated_schema.categories == ["decision"]

    stored: dict[str, Any] = {
        "id": 5,
        "name": "jev-router",
        "categories": ["llm"],
        "meta": {},
        "generic_proxy": False,
        "owner_principal_id": 1,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/v2/model-routes":
            body = json.loads(request.content)
            stored.update(body)
            return httpx.Response(200, json=dict(stored))
        if request.method == "PUT" and path == "/v2/model-routes/5":
            body = json.loads(request.content)
            stored.update(body)
            return httpx.Response(200, json=dict(stored))
        if request.method == "GET" and path == "/v2/model-routes/5":
            return httpx.Response(200, json=dict(stored))
        if request.method == "GET" and path == "/v2/model-route-targets":
            return httpx.Response(
                200, json={"items": [], "pagination": {"page": 1, "totalPage": 1}}
            )
        return httpx.Response(404)

    client = _http_client(handler)
    created = create_route(
        client,
        name="jev-router",
        categories=["decision"],
        yes=True,
    )
    assert created["observation"]["status"] == "verified"
    assert created["resource"]["categories"] == ["decision"]

    stored["categories"] = ["llm"]
    updated = update_route(
        client,
        route_id=5,
        categories=["decision"],
        yes=True,
        url="https://gpu.example",
    )
    assert updated["observation"]["status"] == "verified"
    assert updated["resource"]["categories"] == ["decision"]

    with pytest.raises(ValidationError):
        create_route(
            client,
            name="bad-router",
            categories=["decisions"],
            yes=True,
        )


def _model_public_231_dict(*, deleted_at: str | None = None) -> dict[str, Any]:
    record = ModelPublic(
        id=1,
        name="qwen-managed",
        source="local_path",
        local_path="/models/qwen-managed",
        backend="vLLM",
        replicas=0 if deleted_at else 1,
        ready_replicas=0,
        cluster_id=1,
        owner_principal_id=1,
        created_at="2026-11-22T00:00:00Z",
        updated_at="2026-11-22T01:00:00Z",
        deleted_at=deleted_at,
    )
    return record.model_dump(mode="json")


@pytest.mark.slow
def test_models_delete_http_202_pending_cleanup_and_cli_summary(tmp_path: Path):
    deleted_timestamp = "2026-11-22T01:05:00Z"
    state = {"deleted": False}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/v2/models/1":
            model = _model_public_231_dict(
                deleted_at=deleted_timestamp if state["deleted"] else None
            )
            return httpx.Response(200, json=model)
        if request.method == "DELETE" and path == "/v2/models/1":
            state["deleted"] = True
            return httpx.Response(202, content=b"")
        if request.method == "GET" and path in (
            "/v2/model-route-targets",
            "/v2/model-instances",
        ):
            return httpx.Response(
                200, json={"items": [], "pagination": {"page": 1, "totalPage": 1}}
            )
        return httpx.Response(404)

    result, warnings = delete_model(
        _http_client(handler), selector=ModelSelector(model_id=1)
    )
    assert result["deleted"] is False
    assert result["cleanup_pending"] is True
    assert result["deleted_at"] == deleted_timestamp
    assert result["phase"] == "cleanup_pending"
    assert result["request_outcome"] == "succeeded"
    assert result["verification"]["resource"] == "deletion_pending"
    assert "cleanup is pending" in result["summary"]
    assert any(w["code"] == "model_deletion_cleanup_pending" for w in warnings)

    # Full CLI invocation through commands/models.py uses the pending-cleanup summary.
    state["deleted"] = False
    with http_cli(tmp_path, SimpleNamespace(handler=handler)) as (service, cli, _):
        envelope = cli("models", "delete", "--id", "1", "--yes", "--no-input")
    assert sum(r.method == "DELETE" for r in service.wire_calls) == 1
    assert envelope["ok"] is True
    assert "cleanup is pending" in envelope["summary"]
    assert envelope["data"]["deleted"] is False
    assert envelope["data"]["cleanup_pending"] is True
    assert envelope["data"]["deleted_at"] == deleted_timestamp
    assert envelope["data"]["verification"]["resource"] == "deletion_pending"
    assert any(
        w["code"] == "model_deletion_cleanup_pending" for w in envelope["warnings"]
    )


def test_models_delete_synchronous_404_keeps_exact_existing_contract():
    state = {"deleted": False}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/v2/models/1":
            if state["deleted"]:
                return httpx.Response(404, json={"message": "Model not found"})
            return httpx.Response(200, json=_model_public_231_dict())
        if request.method == "DELETE" and path == "/v2/models/1":
            state["deleted"] = True
            return httpx.Response(204)
        if request.method == "GET" and path in (
            "/v2/model-route-targets",
            "/v2/model-instances",
        ):
            return httpx.Response(
                200, json={"items": [], "pagination": {"page": 1, "totalPage": 1}}
            )
        return httpx.Response(404)

    result, warnings = delete_model(
        _http_client(handler), selector=ModelSelector(model_id=1)
    )
    assert warnings == []
    assert result["deleted"] is True
    assert result["phase"] == "complete"
    assert result["verification"]["resource"] == "not_visible"
    assert "cleanup_pending" not in result
    assert "deleted_at" not in result
    assert "summary" not in result


@pytest.mark.parametrize("delete_status", [200, 204])
def test_models_delete_still_fails_when_200_or_204_leaves_active_model_visible(
    delete_status: int,
):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/v2/models/1":
            return httpx.Response(200, json=_model_public_231_dict(deleted_at=None))
        if request.method == "DELETE" and path == "/v2/models/1":
            return httpx.Response(delete_status)
        if request.method == "GET" and path in (
            "/v2/model-route-targets",
            "/v2/model-instances",
        ):
            return httpx.Response(
                200, json={"items": [], "pagination": {"page": 1, "totalPage": 1}}
            )
        return httpx.Response(404)

    with pytest.raises(APIError) as caught:
        delete_model(_http_client(handler), selector=ModelSelector(model_id=1))
    assert caught.value.code == "write_observation_failed"
    assert caught.value.data["deleted"] is None
    assert caught.value.data["verification"]["resource"] == "visible"


def test_non_model_run_delete_callers_keep_strict_not_visible_requirement():
    # Direct run_delete default (allow_pending_cleanup=False) rejects cleanup_pending=True.
    with pytest.raises(APIError) as caught:
        run_delete(
            resource="routes",
            item_id=5,
            write=lambda: None,
            observe=lambda: {
                "deleted": False,
                "cleanup_pending": True,
                "deleted_at": "2026-11-22T01:05:00Z",
            },
        )
    assert caught.value.code == "write_observation_failed"
    assert caught.value.data["verification"]["resource"] == "visible"

    # Route deletion returning 202 + GET 200 still fails with write_observation_failed.
    route = {"id": 5, "name": "jev-router", "owner_principal_id": 1}

    def route_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE" and request.url.path == "/v2/model-routes/5":
            return httpx.Response(202)
        if request.method == "GET" and request.url.path == "/v2/model-routes/5":
            return httpx.Response(200, json=route)
        if request.method == "GET" and request.url.path == "/v2/model-route-targets":
            return httpx.Response(
                200, json={"items": [], "pagination": {"page": 1, "totalPage": 1}}
            )
        return httpx.Response(404)

    with pytest.raises(APIError) as route_err:
        delete_route(_http_client(route_handler), route_id=5, yes=True)
    assert route_err.value.code == "write_observation_failed"
