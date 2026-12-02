"""The public deployment workflow consumes Server decisions, not local ranks."""

from __future__ import annotations

import json

import pytest

from tests.unit.cli_runtime_support import http_cli
from tests.unit.deployment_cli_support import (
    AssessedDeploymentService,
    plan,
)

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("compatible", [True, False])
def test_plan_uses_server_verdict_and_never_builds_a_local_fallback(
    tmp_path, compatible
):
    with http_cli(
        tmp_path, AssessedDeploymentService(compatible=compatible), base_path="/gpu"
    ) as (service, cli, _):
        result = plan(cli, tmp_path)
        assert result["plan_version"] == 1
        assert result["status"] == ("ready" if compatible else "blocked")
        assert result["evaluation"]["status"] == (
            "compatible" if compatible else "incompatible"
        )
        assert result["environment"]["url"].endswith("/gpu")
        assert result["evaluation"]["context"]["server_url"].endswith("/gpu")
        assert not result.get("fallback")
        assert not result.get("resource_remediation")
        assert len(service.evaluations) == 1
        assert service.evaluations[0]["model_specs"][0]["local_path"] == "/models/demo"
        assert not [
            r
            for r in service.wire_calls
            if r.method != "GET" and not r.url.path.endswith("/model-evaluations")
        ]
        assert not any(r.url.path.endswith("/workers") for r in service.wire_calls)
        assert sum(
            r.url.path.endswith("/inference-backends") for r in service.wire_calls
        ) == int(compatible)
        if not compatible:
            cli(
                "deploy",
                "apply",
                "--plan-file",
                tmp_path / "plan.json",
                "--confirm",
                expected=6,
            )
            assert not service.models
            assert len(service.evaluations) == 1


def test_apply_requires_confirmation_then_rechecks_exact_spec_before_one_creation(
    tmp_path,
):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        result = plan(cli, tmp_path)
        before = len(service.wire_calls)
        cli("deploy", "apply", "--plan-file", tmp_path / "plan.json", expected=6)
        assert len(service.wire_calls) == before
        receipt = cli(
            "deploy",
            "apply",
            "--plan-file",
            tmp_path / "plan.json",
            "--confirm",
            "--result-file",
            tmp_path / "apply.json",
        )["data"]
        assert len(service.evaluations) == 2
        assert service.evaluations[1]["model_specs"] == [result["reviewed_spec"]]
        creations = [
            r
            for r in service.wire_calls
            if r.method == "POST" and r.url.path == "/v2/models"
        ]
        assert len(creations) == 1
        payload = json.loads(creations[0].content)
        for key, value in result["reviewed_spec"].items():
            assert payload[key] == value
        assert payload["cluster_id"] == 1
        assert receipt["server_evaluation"]["status"] == "compatible"
        assert receipt["model"]["id"] == 101


def test_server_rejection_at_apply_never_falls_back_to_local_inventory(tmp_path):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        plan(cli, tmp_path)
        service.compatible = False
        failure = cli(
            "deploy",
            "apply",
            "--plan-file",
            tmp_path / "plan.json",
            "--confirm",
            expected=6,
        )
        assert failure["errors"][0]["details"]["reason"] == "server_evaluation_changed"
        assert failure["data"]["server_evaluation"]["status"] == "incompatible"
        assert len(service.evaluations) == 2
        assert not service.models


def test_server_defaults_are_reviewed_and_safe_nulls_do_not_make_them_redacted(
    tmp_path,
):
    defaults = {
        "source": "local_path",
        "local_path": "/models/demo",
        "name": "local-demo",
        "backend": "vLLM",
        "replicas": 1,
        "gpu_selector": {"gpus_per_replica": 1},
        "backend_parameters": ["--max-model-len=4096"],
        "env": None,
        "run_command": None,
        "ready_replicas": 0,
    }
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=defaults)) as (
        service,
        cli,
        _,
    ):
        result = plan(cli, tmp_path)
        assert result["status"] == "ready"
        assert result["evaluation"]["result_redacted"] is False
        assert result["reviewed_spec"]["backend_parameters"] == ["--max-model-len=4096"]
        assert any(
            change["field"] == "gpu_selector" for change in result["default_changes"]
        )
        assert not service.models
        receipt = cli(
            "deploy", "apply", "--plan-file", tmp_path / "plan.json", "--confirm"
        )["data"]
        assert receipt["model_create_payload"]["backend_parameters"] == [
            "--max-model-len=4096"
        ]
        assert "ready_replicas" not in receipt["model_create_payload"]
        assert len(service.evaluations) == 2


@pytest.mark.parametrize(
    "field,value",
    [("backend", "SGLang"), ("replicas", 2), ("local_path", "/models/other")],
)
def test_server_cannot_override_explicit_intent(tmp_path, field, value):
    defaults = {
        "source": "local_path",
        "local_path": "/models/demo",
        "backend": "vLLM",
        "replicas": 1,
    }
    defaults[field] = value
    with http_cli(tmp_path, AssessedDeploymentService(default_spec=defaults)) as (
        service,
        cli,
        _,
    ):
        result = plan(cli, tmp_path)
        assert result["status"] == "blocked"
        assert any(
            item["code"] == "server_defaults_conflict" for item in result["blockers"]
        )
        cli(
            "deploy",
            "apply",
            "--plan-file",
            tmp_path / "plan.json",
            "--confirm",
            expected=6,
        )
        assert not service.models


def test_unknown_creation_preserves_server_evaluation_and_does_not_replay(tmp_path):
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        plan(cli, tmp_path)
        service.lose_creation = True
        failure = cli(
            "deploy",
            "apply",
            "--plan-file",
            tmp_path / "plan.json",
            "--confirm",
            "--result-file",
            tmp_path / "lost.json",
            expected=4,
        )
        assert failure["errors"][0]["code"] == "write_outcome_unknown"
        assert failure["data"]["server_evaluation"]["status"] == "compatible"
        assert (
            len(
                [
                    r
                    for r in service.wire_calls
                    if r.method == "POST" and r.url.path == "/v2/models"
                ]
            )
            == 1
        )
        assert service.models
        assert (
            json.loads((tmp_path / "lost.json").read_text())["data"] == failure["data"]
        )
