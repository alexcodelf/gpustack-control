"""Regression tests for CLI friction bugs found during Phase 1 cold-start dogfooding."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import httpx
import pytest

from gpustack_ctl.core.errors import UserActionRequiredError
from gpustack_ctl.deploy.deployment_change import (
    apply_model_change_plan,
    build_model_change_plan,
)
from gpustack_ctl.models.configuration_identity import configuration_revision
from gpustack_ctl.models.model_observation import (
    ModelSelector,
    build_observation_contract,
)
from gpustack_ctl.resources.write_workflow import run_write
from gpustack_ctl.runtime.instance_rollout import correlate_receipt
from tests.unit.configuration_support import RUNTIME_METADATA, RUNTIME_PARAMETERS
from tests.unit.rollout_support import Service
from tests.unit.test_v231_usability_e2e import MockGPUStackServer, run_cli


def test_correlate_receipt_accepts_server_synced_max_model_len_and_reports_mismatches():
    """Server syncing meta.max_model_len to --max-model-len must not block rollout plan."""
    service = Service()

    orig_handler = service.handler

    def syncing_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT" and request.url.path == "/v2/models/10":
            payload = json.loads(request.content)
            service.model.update(payload)
            service.model["meta"] = {**RUNTIME_METADATA, "max_model_len": 131072}
            return httpx.Response(200, json=service.model)
        return orig_handler(request)

    service.http = httpx.Client(
        base_url="https://gpu.example",
        headers={"Authorization": "Bearer management-test"},
        transport=httpx.MockTransport(syncing_handler),
    )
    service.client.http_client.get_httpx_client = lambda: service.http

    # Caller changes backend_parameters only (without manually duplicating meta.max_model_len).
    changes = {
        "backend_parameters": ["--max-model-len=131072", *RUNTIME_PARAMETERS[1:]],
    }
    plan, _ = build_model_change_plan(
        service.client,
        selector=ModelSelector(model_id=10),
        changes=changes,
        server_url="https://gpu.example",
        organization_id=None,
    )
    receipt, _ = apply_model_change_plan(service.client, plan=plan, confirmed=True)
    assert receipt["verification"]["configuration"] == "matched"
    assert (
        receipt["verification"]["configuration_revision"]["configuration"]["meta"][
            "max_model_len"
        ]
        == 131072
    )

    checked = correlate_receipt(service.client, plan, receipt)
    assert checked["plan_id"] == plan["plan_id"]

    # An unrequested/wrong meta.max_model_len drift must still block AND expose mismatched_fields.
    bad_receipt = copy.deepcopy(receipt)
    wrong_model = copy.deepcopy(service.model)
    wrong_model["meta"] = {**RUNTIME_METADATA, "max_model_len": 65536}
    bad_receipt["verification"]["configuration_revision"] = configuration_revision(
        wrong_model,
        schema=receipt["verification"]["configuration_revision"]["schema_evidence"],
    )
    with pytest.raises(UserActionRequiredError) as exc_info:
        correlate_receipt(service.client, plan, bad_receipt)
    assert (
        exc_info.value.details["reason"] == "rollout_configuration_evidence_incomplete"
    )
    assert exc_info.value.details["revision_comparison_status"] == "mismatched"
    assert exc_info.value.details["mismatched_fields"] == ["meta"]


def test_run_write_includes_phase_and_request_outcome_succeeded():
    result_no_obs = run_write(
        yes=True,
        url="https://gpu.example",
        operation="worker_update",
        resource="workers",
        item_id=1,
        changes={"maintenance": {"enabled": True}},
        write=lambda: {"id": 1},
    )
    assert result_no_obs["phase"] == "written"
    assert result_no_obs["request_outcome"] == "succeeded"

    result_obs = run_write(
        yes=True,
        url="https://gpu.example",
        operation="worker_update",
        resource="workers",
        item_id=1,
        changes={"maintenance": {"enabled": True}},
        write=lambda: {"id": 1},
        observe=lambda: {"id": 1, "maintenance": {"enabled": True}},
        verify=lambda row: row["maintenance"]["enabled"] is True,
    )
    assert result_obs["phase"] == "written"
    assert result_obs["request_outcome"] == "succeeded"
    assert result_obs["observation"]["status"] == "verified"


def test_workers_update_confirmed_sets_follow_up_request_outcome_and_singular_get_summaries(
    tmp_path: Path,
):
    srv = MockGPUStackServer()
    res_worker_get = run_cli(tmp_path, ["workers", "get", "1"], server=srv)
    assert res_worker_get.code == 0
    assert res_worker_get.payload is not None
    assert res_worker_get.payload["summary"] == "Retrieved worker 1."

    res_gpu_get = run_cli(tmp_path, ["gpu-devices", "get", "1-0"], server=srv)
    assert res_gpu_get.code == 0
    assert res_gpu_get.payload is not None
    assert res_gpu_get.payload["summary"] == "Retrieved GPU device 1-0."

    res_update = run_cli(
        tmp_path,
        [
            "workers",
            "update",
            "1",
            "--maintenance",
            "enabled",
            "--maintenance-message",
            "patching",
            "--yes",
        ],
        server=srv,
    )
    assert res_update.code == 0
    assert res_update.payload is not None
    assert res_update.payload["data"]["phase"] == "written"
    assert res_update.payload["data"]["request_outcome"] == "succeeded"
    assert res_update.payload["meta"]["follow_up"]["request_outcome"] == "succeeded"


def test_models_status_omits_logs_next_action_when_instances_observed_empty():
    model = {
        "id": 101,
        "name": "local-demo",
        "cluster_id": 1,
        "replicas": 1,
        "ready_replicas": 1,
        "backend": "vLLM",
        "source": "local_path",
        "local_path": "/models/demo",
    }
    routes = [
        {
            "route_id": 201,
            "route_name": "local-demo",
            "targets": [{"id": 301, "model_id": 101, "state": "active"}],
        }
    ]

    empty_obs = build_observation_contract(
        model,
        [],
        routes,
        lifecycle_state="ready",
        instances_observed=True,
        route_targets_observed=True,
    )
    commands_empty = [a["command"] for a in empty_obs["next_actions"]]
    assert commands_empty == ["gpustackctl models status --id 101"]

    with_instance = build_observation_contract(
        model,
        [{"id": 20, "state": "running"}],
        routes,
        lifecycle_state="ready",
        instances_observed=True,
        route_targets_observed=True,
    )
    commands_with_inst = [a["command"] for a in with_instance["next_actions"]]
    assert "gpustackctl models logs --id 101" in commands_with_inst

    unobserved = build_observation_contract(
        model,
        [],
        routes,
        lifecycle_state="unknown",
        instances_observed=False,
        route_targets_observed=True,
    )
    commands_unobserved = [a["command"] for a in unobserved["next_actions"]]
    assert "gpustackctl models logs --id 101" in commands_unobserved
