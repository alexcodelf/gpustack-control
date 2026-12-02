"""Cross-command Server authority, durable plans, and exact specification boundaries."""

import json
from copy import deepcopy

import httpx
import pytest

from gpustack_ctl.deploy.planner.contracts import compute_plan_hash
from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.deployment_cli_support import AssessedDeploymentService, plan

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("status", [403, 404, 429, 503])
def test_failed_assessment_is_saved_without_local_fallback_or_deployment(
    tmp_path, status
):
    output = tmp_path / "assessment-failure.json"
    with http_cli(tmp_path, AssessedDeploymentService(status=status)) as (
        service,
        cli,
        _,
    ):
        failure = cli(
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--backend",
            "vllm",
            "--cluster-id",
            1,
            "--save-to",
            output,
            expected=4,
        )
        assert len(service.evaluations) == 1
        assert not service.models
        assert failure["data"]["status"] == "unknown"
        assert json.loads(output.read_text())["data"] == failure["data"]
        assert output.stat().st_mode & 0o077 == 0
        before = len(service.wire_calls)
        cli("deploy", "apply", "--plan-file", output, "--confirm", expected=2)
        assert len(service.wire_calls) == before


def test_plan_destination_is_reserved_before_active_assessment(tmp_path):
    output = tmp_path / "existing.json"
    output.write_text("existing evidence")
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        cli(
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--backend",
            "vllm",
            "--cluster-id",
            1,
            "--save-to",
            output,
            expected=2,
        )
        assert not service.wire_calls
    assert output.read_text() == "existing evidence"


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--cluster-id", "auto"],
        ["--cluster-id", "0"],
        ["--cluster-id", "-1"],
        ["--cluster-id", "1", "--deployment-preference", "throughput"],
    ],
)
def test_no_implicit_cluster_or_planning_preference(tmp_path, arguments):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        cli(
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            *arguments,
            expected=2,
        )
        assert not service.wire_calls


def test_missing_backend_without_server_proposal_is_blocked_not_guessed(tmp_path):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        result = cli(
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--cluster-id",
            1,
        )["data"]
        assert result["status"] == "blocked"
        assert result["evaluation"]["status"] == "compatible"
        assert "backend" not in result["evaluation"]["request"]["model_specs"][0]
        assert any(
            i["code"] == "deployment_backend_unresolved" for i in result["blockers"]
        )
        assert len(service.evaluations) == 1 and not service.models


@pytest.mark.parametrize(
    "source,field,reference",
    [
        ("huggingface", "huggingface_repo_id", "org/model"),
        ("model_scope", "model_scope_model_id", "org/model"),
        ("local_path", "local_path", "/models/demo"),
    ],
)
def test_explicit_native_spec_is_not_rewritten_by_sdk_or_metadata(
    source, field, reference, tmp_path
):
    spec = {
        "source": source,
        field: reference,
        "name": "exact",
        "backend": "custom",
        "replicas": 2,
        "gpu_selector": {"gpu_ids": ["worker:cuda:0"], "gpus_per_replica": None},
        "worker_selector": {"pool": "exact"},
        "backend_parameters": ["--some-native-argument=unchanged"],
        "cpu_offloading": None,
    }
    path = save(tmp_path / "spec.json", spec)
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        result = cli(
            "deploy",
            "plan",
            "--spec-file",
            path,
            "--cluster-id",
            1,
            "--save-to",
            tmp_path / "plan.json",
        )["data"]
        assert service.evaluations[0]["model_specs"] == [spec]
        assert result["reviewed_spec"] == spec
        cli("deploy", "apply", "--plan-file", tmp_path / "plan.json", "--confirm")
        creation = next(
            json.loads(r.content)
            for r in service.wire_calls
            if r.method == "POST" and r.url.path == "/v2/models"
        )
        assert {key: creation[key] for key in spec} == spec
        assert len(service.evaluations) == 2


def test_recheck_cannot_apply_new_server_defaults_implicitly(tmp_path):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        planned = plan(cli, tmp_path)
        service.default_spec = {
            **planned["reviewed_spec"],
            "backend_parameters": ["--different"],
        }
        result = cli(
            "deploy",
            "apply",
            "--plan-file",
            tmp_path / "plan.json",
            "--confirm",
            expected=6,
        )
        assert result["errors"][0]["details"]["reason"] == "server_evaluation_changed"
        assert not service.models
        assert len(service.evaluations) == 2


@pytest.mark.parametrize(
    "change",
    [
        "old_version",
        "environment_type",
        "cluster_type",
        "reviewed_type",
        "request_context",
        "requested_model",
        "hash",
    ],
)
def test_bad_or_detached_saved_plan_stops_before_any_new_request(tmp_path, change):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        result = plan(cli, tmp_path)
        if change == "old_version":
            result["plan_version"] = 3
        elif change == "environment_type":
            result["environment"] = ["not an object"]
        elif change == "cluster_type":
            result["cluster"] = ["not an object"]
        elif change == "reviewed_type":
            result["reviewed_spec"] = None
        elif change == "request_context":
            result["evaluation"]["context"]["requested_organization_id"] = "unapproved"
        elif change == "requested_model":
            result["requested"]["model"] = "another model"
        else:
            result["reviewed_spec"]["replicas"] = 3
        if change != "hash":
            result["plan_hash"] = compute_plan_hash(result)
            result["plan_id"] = f"plan-{result['plan_hash'][:12]}"
        path = save(tmp_path / "bad.json", result)
        before = len(service.wire_calls)
        failure = cli("deploy", "apply", "--plan-file", path, "--confirm", expected=5)
        details = failure["errors"][0]["details"]
        assert failure["errors"][0]["code"] == (
            "plan_expired" if change == "hash" else "plan_invalid"
        )
        if change == "hash":
            assert details["kind"] == "integrity_failure"
        assert len(service.wire_calls) == before
        assert not service.models


class CatalogService(AssessedDeploymentService):
    def __init__(self, specs):
        super().__init__()
        self.specs = specs

    def handler(self, request):
        if request.method == "GET" and request.url.path in {
            "/v2/model-sets",
            "/v2/model-sets/8/specs",
        }:
            self.calls.append(request)
            values = (
                [{"id": 8, "name": "chosen"}]
                if request.url.path == "/v2/model-sets"
                else self.specs
            )
            return httpx.Response(
                200,
                json={
                    "items": deepcopy(values),
                    "pagination": {"totalPage": 1, "total": len(values)},
                },
            )
        return super().handler(request)


def test_catalog_requires_explicit_choice_instead_of_brand_or_parameter_rank(tmp_path):
    specs = [
        {
            "source": "local_path",
            "local_path": "/models/demo",
            "backend": backend,
            "backend_parameters": parameters,
            "mode": mode,
        }
        for backend, parameters, mode in [
            ("SGLang", ["--long-list=1", "--other=2"], "throughput"),
            ("vLLM", [], "standard"),
        ]
    ]
    with http_cli(tmp_path, CatalogService(specs)) as (service, cli, _):
        result = cli(
            "deploy",
            "plan",
            "--candidate-id",
            "catalog:8",
            "--cluster-id",
            1,
            expected=6,
        )
        assert (
            result["errors"][0]["details"]["reason"]
            == "catalog_spec_selection_required"
        )
        choices = result["errors"][0]["details"]["choices"]
        assert [choice["index"] for choice in choices] == [0, 1]
        assert choices[0]["spec"]["backend"] == "SGLang"
        assert choices[1]["spec"]["backend"] == "vLLM"
        assert not service.evaluations
        selected = cli(
            "deploy",
            "plan",
            "--candidate-id",
            "catalog:8",
            "--cluster-id",
            1,
            "--catalog-spec-index",
            0,
            "--name",
            "catalog-test",
            "--save-to",
            tmp_path / "plan.json",
        )["data"]
        assert selected["reviewed_spec"]["backend"] == "SGLang"
        assert (
            selected["reviewed_spec"]["backend_parameters"]
            == specs[0]["backend_parameters"]
        )
        cli("deploy", "apply", "--plan-file", tmp_path / "plan.json", "--confirm")
        assert len(service.models) == 1
        creation = next(
            json.loads(r.content)
            for r in service.wire_calls
            if r.method == "POST" and r.url.path == "/v2/models"
        )
        assert "mode" not in creation
        assert creation["backend"] == "SGLang"


def test_catalog_eligibility_filter_is_not_silently_dropped_for_creation(tmp_path):
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "backend": "vLLM",
        "gpu_filters": {"vendor": ["nvidia"]},
    }
    with http_cli(tmp_path, CatalogService([spec])) as (service, cli, _):
        result = cli(
            "deploy",
            "plan",
            "--candidate-id",
            "catalog:8",
            "--cluster-id",
            1,
            "--save-to",
            tmp_path / "plan.json",
        )["data"]
        assert result["status"] == "blocked"
        assert any(i["code"] == "evaluation_only_placement" for i in result["blockers"])
        cli(
            "deploy",
            "apply",
            "--plan-file",
            tmp_path / "plan.json",
            "--confirm",
            expected=6,
        )
        assert not service.models
