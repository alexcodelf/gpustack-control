"""Deployment acceptance verifies persisted inputs, not evaluation descriptors."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy

import pytest

from tests.live.deployment_acceptance import (
    current_build,
    evidence_problems,
    run_acceptance,
)
from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.deployment_cli_support import (
    AssessedDeploymentService,
    DeploymentService,
)

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def projected_case(tmp_path_factory):
    directory = tmp_path_factory.mktemp("deployment-projection")
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "backend": "vLLM",
        "name": "projection",
        "replicas": 1,
        "mode": "standard",
        "quantization": "bf16",
        "gpu_filters": None,
        "backend_parameters": ["--max-model-len=4096"],
        "env": {"OMP_NUM_THREADS": "1"},
        "meta": {"purpose": "acceptance"},
    }
    with http_cli(directory, DeploymentService()) as (service, cli, environment):
        planned = cli(
            "deploy",
            "plan",
            "--spec-file",
            save(directory / "spec.json", spec),
            "--cluster-id",
            1,
            "--save-to",
            directory / "plan.json",
        )["data"]
        assert planned["status"] == "ready"

        def invoke(*args, stdin_text=None):
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "gpustack_ctl",
                    *map(str, args),
                    "--output",
                    "json",
                ],
                env=environment,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return result.returncode, json.loads(result.stdout)

        report = run_acceptance(
            invoke,
            planned,
            source="local_path",
            environment={
                "server_url": environment["GPUSTACK_URL"],
                "organization_id": None,
            },
            observe_build=current_build,
            wait_timeout=2,
            wait_interval=0.01,
            evidence_path=directory / "acceptance.json",
        )
        receipt = json.loads(
            (directory / "acceptance.json.apply-result.json").read_text()
        )
        creations = [
            json.loads(r.content)
            for r in service.wire_calls
            if r.method == "POST" and r.url.path == "/v2/models"
        ]
        assert len(creations) == 1
        assert not (
            service.models or service.routes or service.bindings or service.keys
        )
        return planned, receipt, report, creations[0]


def recheck(plan, receipt, report):
    return evidence_problems(
        report,
        build=report["build_before"],
        run_id=report["run_id"],
        environment=report["environment"],
        plan=plan,
        receipt=receipt,
    )


def test_evaluation_descriptors_do_not_fail_successful_deployment_acceptance(
    projected_case,
):
    plan, receipt, report, creation = projected_case
    descriptors = {"mode", "quantization", "gpu_filters"}
    assert descriptors <= plan["reviewed_spec"].keys()
    assert not descriptors.intersection(creation)
    checked = set(receipt["data"]["verification"]["checked_fields"])
    assert checked == (set(creation) - {"enable_model_route"}) | {"id"}
    assert receipt["data"]["verification"]["configuration"] == "matched"
    assert report["smoke"]["smoke_success"] is True
    assert report["smoke"]["request_count"] == 1
    assert report["residual_resources"] == []
    assert report["passed"], report["problems"]
    assert recheck(plan, receipt, report) == []


@pytest.mark.parametrize("field", ["backend_parameters", "env", "meta", "cluster_id"])
def test_projection_does_not_excuse_missing_persisted_field_evidence(
    projected_case, field
):
    plan, original_receipt, original_report, _ = projected_case
    receipt, report = deepcopy(original_receipt), deepcopy(original_report)
    receipt["data"]["verification"]["checked_fields"].remove(field)
    report["stages"]["apply"]["verification"]["checked_fields"].remove(field)
    assert "configuration_receipt_mismatch" in recheck(plan, receipt, report)


def test_nonempty_evaluation_gpu_filter_still_blocks_creation(tmp_path):
    spec = {
        "source": "local_path",
        "local_path": "/models/demo",
        "backend": "vLLM",
        "name": "placement",
        "replicas": 1,
        "gpu_filters": {"vendor": "nvidia"},
    }
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        plan = cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", spec),
            "--cluster-id",
            1,
            "--save-to",
            tmp_path / "plan.json",
        )["data"]
        assert plan["status"] == "blocked"
        assert any(
            item["code"] == "evaluation_only_placement" for item in plan["blockers"]
        )
        before = len(service.wire_calls)
        cli(
            "deploy",
            "apply",
            "--plan-file",
            tmp_path / "plan.json",
            "--confirm",
            expected=6,
        )
        assert len(service.wire_calls) == before
        assert not service.models
