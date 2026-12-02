"""Server owns name uniqueness; creation success includes configuration readback."""

from __future__ import annotations

import json
from copy import deepcopy

import httpx
import pytest

from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.deployment_cli_support import AssessedDeploymentService, plan

pytestmark = pytest.mark.slow


class CreationService(AssessedDeploymentService):
    def __init__(self, *, collision_owner=None, readback=None):
        super().__init__()
        self.collision_owner = collision_owner
        self.readback = readback
        if collision_owner is not None:
            self.models[99] = {
                **self.model,
                "id": 99,
                "name": "local-demo",
                "owner_principal_id": collision_owner,
                "cluster_id": 2,
                "created_at": "2026-09-20T00:00:00Z",
                "updated_at": "2026-09-20T00:00:00Z",
            }

    def handler(self, request):
        path = request.url.path
        if request.method == "GET" and path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "selected", "owner_principal_id": 42}],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "totalPage": 1,
                        "total": 1,
                    },
                },
            )
        if (
            request.method == "POST"
            and path == "/v2/models"
            and self.collision_owner == 42
        ):
            return httpx.Response(
                409, json={"message": "Model name already exists in this organization."}
            )
        result = super().handler(request)
        if request.method == "POST" and path == "/v2/models":
            self.models[101]["owner_principal_id"] = 42
        if request.method == "GET" and path == "/v2/models/101":
            if self.readback in ("denied", "missing"):
                return httpx.Response(
                    403 if self.readback == "denied" else 404, json={}
                )
            if self.readback == "lost":
                result.extensions["drop_connection"] = True
                return result
            value = deepcopy(self.models[101])
            if self.readback == "mismatch":
                value["backend_parameters"] = ["--max-model-len=1024"]
            elif self.readback == "missing_field":
                value.pop("backend_parameters", None)
            elif self.readback == "wrong_identity":
                value["id"] = 999
            elif self.readback == "wrong_owner":
                value["owner_principal_id"] = 99
            elif self.readback == "defaults":
                value["gpu_selector"] = {"gpu_ids": None, "gpus_per_replica": 1}
                value["backend"] = "vLLM"
            return httpx.Response(200, json=value)
        return result


def writes(service):
    return [
        (r.method, r.url.path)
        for r in service.wire_calls
        if r.method in {"POST", "PUT", "DELETE"}
        and not r.url.path.endswith("/model-evaluations")
    ]


def test_other_organization_same_name_is_not_a_client_side_conflict(tmp_path):
    with http_cli(tmp_path, CreationService(collision_owner=99)) as (service, cli, _):
        plan(cli, tmp_path)
        receipt = cli(
            "deploy", "apply", "--plan-file", tmp_path / "plan.json", "--confirm"
        )["data"]
        assert receipt["model"]["id"] == 101
        assert service.models[99]["owner_principal_id"] == 99
        assert writes(service) == [("POST", "/v2/models")]


def test_server_conflict_is_not_retried_or_replaced(tmp_path):
    with http_cli(tmp_path, CreationService(collision_owner=42)) as (service, cli, _):
        plan(cli, tmp_path)
        failure = cli(
            "deploy",
            "apply",
            "--plan-file",
            tmp_path / "plan.json",
            "--confirm",
            expected=4,
        )
        assert failure["errors"][0]["details"]["request_outcome"] == "failed"
        assert failure["errors"][0]["details"]["status_code"] == 409
        assert writes(service) == [("POST", "/v2/models")]
        assert 101 not in service.models


@pytest.mark.parametrize(
    "fault",
    [
        "mismatch",
        "missing_field",
        "denied",
        "missing",
        "lost",
        "wrong_identity",
        "wrong_owner",
    ],
)
def test_created_model_is_retained_when_configuration_cannot_be_verified(
    tmp_path, fault
):
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "name": "readback",
        "replicas": 1,
        "backend": "vLLM",
        "backend_parameters": ["--max-model-len=4096"],
    }
    with http_cli(tmp_path, CreationService(readback=fault)) as (service, cli, _):
        cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            1,
            "--save-to",
            tmp_path / "plan.json",
        )
        failure = cli(
            "deploy",
            "apply",
            "--plan-file",
            tmp_path / "plan.json",
            "--confirm",
            "--result-file",
            tmp_path / "receipt.json",
            expected=4,
        )
        assert failure["errors"][0]["code"] == "deployment_configuration_unverified"
        assert failure["data"]["request_outcome"] == "succeeded"
        assert failure["data"]["model"]["id"] == 101
        assert failure["data"]["verification"]["configuration"] in {
            "mismatched",
            "unknown",
        }
        assert failure["data"]["verification"]["runtime"] == "not_checked"
        assert failure["data"]["evaluation_requests"] == 1
        assert (
            json.loads((tmp_path / "receipt.json").read_text())["data"]
            == failure["data"]
        )
        assert writes(service) == [("POST", "/v2/models")]
        assert 101 in service.models


def test_success_reads_explicit_fields_without_claiming_runtime_success(tmp_path):
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "name": "defaults",
        "replicas": 1,
        "backend": "vLLM",
        "gpu_selector": {"gpus_per_replica": 1},
    }
    with http_cli(tmp_path, CreationService(readback="defaults")) as (service, cli, _):
        cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            1,
            "--save-to",
            tmp_path / "plan.json",
        )
        receipt = cli(
            "deploy", "apply", "--plan-file", tmp_path / "plan.json", "--confirm"
        )["data"]
        assert receipt["verification"]["configuration"] == "matched"
        assert receipt["verification"]["runtime"] == "not_checked"
        assert "gpu_selector" in receipt["verification"]["checked_fields"]
        assert any(
            r.method == "GET" and r.url.path == "/v2/models/101"
            for r in service.wire_calls
        )
        assert writes(service) == [("POST", "/v2/models")]
