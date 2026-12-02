"""Deployment acceptance through native CLI processes and a loopback server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.live.deployment_acceptance import current_build, run_acceptance
from tests.unit.cli_runtime_support import http_cli
from tests.unit.deployment_cli_support import (
    DeploymentService,
)

pytestmark = pytest.mark.slow


def exercise(tmp_path, fault=None, *, smoke_timeout=30):
    service = DeploymentService(fault)
    with http_cli(tmp_path, service) as (_, cli, environment):
        planned = cli(
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--backend",
            "vllm",
            "--cluster-id",
            "1",
            "--save-to",
            tmp_path / "source-plan.json",
        )
        if fault == "preexisting":
            service.models[99] = {
                **service.model,
                "id": 99,
                "name": planned["data"]["reviewed_spec"]["name"],
            }

        installed = os.environ.get("GPUSTACK_TEST_CLI_BIN")
        entry = (
            [installed] if installed else [sys.executable, "-B", "-m", "gpustack_ctl"]
        )

        def observed_build():
            build = current_build()
            if installed:
                # The harness is source-based; identify the actual installed CLI separately.
                python = str(Path(installed).parent / "python")
                probe = subprocess.run(
                    [
                        python,
                        "-I",
                        "-c",
                        "import hashlib,json,pathlib,gpustack_ctl; r=pathlib.Path(gpustack_ctl.__file__).parent; print(json.dumps({'origin':str(r),'files':{str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(r.rglob('*.py'))}}))",
                    ],
                    cwd=tmp_path,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                assert probe.returncode == 0, probe.stderr
                build.update(
                    kind="installed_cli_with_source_acceptance_harness",
                    installed=json.loads(probe.stdout),
                )
            return build

        def invoke(*args, stdin_text=None):
            service.invocations.append(tuple(map(str, args)))
            result = subprocess.run(
                [
                    *entry,
                    *map(str, args),
                    "--output",
                    "json",
                ],
                cwd=tmp_path,
                env=environment,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=20,
            )
            return result.returncode, json.loads(result.stdout)

        report = run_acceptance(
            invoke,
            planned["data"],
            source="local_path",
            environment={
                "server_url": environment["GPUSTACK_URL"],
                "organization_id": None,
            },
            observe_build=observed_build,
            wait_timeout=2,
            wait_interval=0.01,
            smoke_timeout=smoke_timeout,
            evidence_path=tmp_path / "acceptance.json",
        )
        assert "private-created-inference-key" not in json.dumps(report)
        return service, report


@pytest.mark.parametrize("smoke_timeout", [30, 90])
def test_same_new_deployment_generates_and_cleans_up_through_cli(
    tmp_path, smoke_timeout
):
    service, report = exercise(tmp_path, smoke_timeout=smoke_timeout)
    assert report["passed"], report
    assert report["smoke"]["route_id"] == report["target"]["route_id"] == 201
    assert report["target"]["model_id"] == 101
    assert (
        not service.models
        and not service.routes
        and not service.bindings
        and not service.keys
    )
    assert (
        sum(
            r.method == "POST" and r.url.path == "/v1/chat/completions"
            for r in service.calls
        )
        == 1
    )
    apply = next(
        args for args in service.invocations if args[:2] == ("deploy", "apply")
    )
    assert apply[apply.index("--plan-file") + 1] == "-"
    smoke = next(
        args for args in service.invocations if args[:2] == ("models", "smoke")
    )
    assert smoke[smoke.index("--timeout") + 1] == str(smoke_timeout)


@pytest.mark.parametrize(
    "fault",
    [
        "create_lost",
        "key_lost",
        "key_delete_lost",
        "ready_timeout",
        "inference_and_key",
        "preexisting",
    ],
)
def test_uncertain_writes_and_partial_failures_preserve_owned_cleanup_boundaries(
    tmp_path, fault
):
    service, report = exercise(tmp_path, fault)
    assert not report["passed"]
    assert (
        sum(r.method == "POST" and r.url.path == "/v2/models" for r in service.calls)
        <= 1
    )
    assert (
        sum(r.method == "POST" and r.url.path == "/v2/api-keys" for r in service.calls)
        <= 1
    )
    assert (
        sum(
            r.method == "DELETE" and r.url.path == "/v2/api-keys/401"
            for r in service.calls
        )
        <= 1
    )
    if fault in {"create_lost", "preexisting"}:
        assert not any(r.method == "DELETE" for r in service.calls)
        assert service.models
    else:
        assert not service.models
    if fault == "inference_and_key":
        assert {e["stage"] for e in report["errors"]} >= {"smoke", "cleanup_key"}
    if fault in {"create_lost", "key_lost", "key_delete_lost"}:
        assert report["residual_resources"]


@pytest.mark.parametrize(
    "fault",
    ["inference", "empty_stream", "target_drift", "key_cleanup", "model_cleanup"],
)
def test_failed_generation_or_cleanup_cannot_pass_and_other_cleanup_still_runs(
    tmp_path, fault
):
    service, report = exercise(tmp_path, fault)
    assert not report["passed"]
    assert report["errors"] or report["problems"]
    if fault == "key_cleanup":
        assert not service.models and service.keys
        assert any(
            r.method == "DELETE" and r.url.path == "/v2/models/101"
            for r in service.calls
        )
    elif fault == "model_cleanup":
        assert not service.keys and service.models
    else:
        assert not service.models and not service.routes and not service.keys
