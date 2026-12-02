"""Regression tests for reviewed change plans and snapshot round trips."""

from __future__ import annotations

import json
from io import StringIO
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings
from gpustack_ctl.core.errors import (
    CLIError,
    PlanExpiredError,
    WaitTimeoutError,
)
from gpustack_ctl.deploy.deployment_change import (
    apply_model_change_plan,
    build_model_change_plan,
    build_restore_plan,
)
from gpustack_ctl.models.configuration_identity import configuration_revision
from gpustack_ctl.models.configuration_snapshot import create_snapshot, load_snapshot
from gpustack_ctl.models.model_observation import ModelSelector
from tests.unit.configuration_support import _model, complete_model
from tests.unit.test_configuration_snapshot import _target
from tests.unit.test_deployment_change import _client


def plan_for(client, changes=None):
    return build_model_change_plan(
        client,
        selector=ModelSelector(model_id=10),
        changes=changes or {"replicas": 2},
        server_url="https://gpu.example",
        organization_id=None,
    )[0]


@pytest.mark.parametrize(
    "external", [{"env": {}}, {"env": None}, {"run_command": None}, {"meta": {}}]
)
def test_empty_external_fields_survive_snapshot_round_trip(tmp_path, external):
    model = {**_model(), **external}
    destination = tmp_path / "snapshot.json"
    with patch(
        "gpustack_ctl.models.configuration_snapshot.read_snapshot_target",
        return_value=(model, _target()[1], []),
    ):
        result, _ = create_snapshot(
            object(),
            route_name="demo",
            model_id=10,
            server_url="https://gpu.example",
            organization_id=None,
            path=str(destination),
        )
    loaded = load_snapshot(str(destination))
    assert loaded == result["snapshot"]
    assert not set(external) & set(loaded["missing_configuration_fields"])
    assert destination.stat().st_mode & 0o777 == 0o600


def test_complete_snapshot_restore_and_noop_recheck(tmp_path):
    model = complete_model()
    client = _client(model)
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
    assert load_snapshot(str(path))["restoration_complete"]
    noop, _ = build_restore_plan(
        client,
        snapshot_path=str(path),
        server_url="https://gpu.example",
        organization_id=None,
    )
    assert noop["status"] == "no_changes"
    http = client.http_client.get_httpx_client()
    with patch.object(http, "put", side_effect=AssertionError("no-op must not write")):
        result, _ = apply_model_change_plan(client, plan=noop, confirmed=True)
    assert result["phase"] == "no_changes"
    with (
        patch.object(http, "put", side_effect=AssertionError("no-op must not write")),
        patch(
            "gpustack_ctl.deploy.deployment_readiness.wait_for_existing_model_readiness",
            return_value=({"ready": True}, []),
        ) as waited,
    ):
        waited_result, _ = apply_model_change_plan(
            client, plan=noop, confirmed=True, wait=True
        )
    waited.assert_called_once()
    assert waited_result["verification"]["readiness"]["ready"] is True
    assert waited_result["write_performed"] is False
    model["replicas"] = 3
    with pytest.raises(PlanExpiredError):
        apply_model_change_plan(client, plan=noop, confirmed=True)
    restore, _ = build_restore_plan(
        client,
        snapshot_path=str(path),
        server_url="https://gpu.example",
        organization_id=None,
    )
    result, _ = apply_model_change_plan(client, plan=restore, confirmed=True)
    assert model["replicas"] == 1
    assert result["verification"]["configuration"] == "matched"


def test_plan_reports_exact_backend_parameter_change_without_blocking():
    """Exact argv is comparable evidence, even for an unreviewed option."""
    model = {**_model(), "backend_parameters": ["--dtype=half"]}
    client = _client(model)
    plan = plan_for(client, {"backend_parameters": ["--max-model-len=4096"]})
    assert plan["changes"]["backend_parameters"] == ["--max-model-len=4096"]
    assert model["backend_parameters"] == ["--dtype=half"]


def test_readback_checks_replicas_even_after_http_200():
    model = _model()
    client = _client(model)
    plan = plan_for(client)
    http = client.http_client.get_httpx_client()
    with patch.object(
        http, "put", return_value=httpx.Response(200, json=model)
    ) as write:
        with pytest.raises(CLIError) as caught:
            apply_model_change_plan(client, plan=plan, confirmed=True)
    assert write.call_count == 1
    assert model["replicas"] == 1
    assert caught.value.details["request_outcome"] == "succeeded"
    assert "replicas" in json.dumps(caught.value.details)


@pytest.mark.parametrize(
    "failure",
    [
        WaitTimeoutError(
            "still downloading",
            details={
                "diagnostics": {"logs": {"text": "loading"}},
                "progress": [{"phase": "downloading"}],
            },
        ),
        KeyboardInterrupt(),
    ],
)
def test_cli_change_wait_retains_remote_outcome_and_diagnostics(failure):
    model = _model()
    client = _client(model)
    plan = plan_for(client)
    stdout = StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("https://gpu.example", "test"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=client),
        patch(
            "gpustack_ctl.deploy.deployment_readiness.wait_for_existing_model_readiness",
            side_effect=failure,
        ),
        patch("sys.stdout", stdout),
    ):
        code = main(
            ["deploy", "apply", "--plan-json", json.dumps(plan), "--confirm", "--wait"]
        )
    assert code == 6
    assert model["replicas"] == 2
    error = json.loads(stdout.getvalue())["errors"][0]
    assert error["details"]["request_outcome"] == "succeeded"
    if isinstance(failure, WaitTimeoutError):
        assert error["code"] == "wait_timeout"
        assert error["details"]["diagnostics"]["logs"]["text"] == "loading"
        assert error["details"]["progress"][0]["phase"] == "downloading"
    else:
        assert error["details"]["reason"] == "wait_interrupted"


def test_drifted_backend_parameters_still_expire_the_plan():
    """Concurrent argv change is still detected before any write."""
    from gpustack_ctl.deploy.planner.contracts import compute_plan_hash

    model = _model()
    client = _client(model)
    plan = plan_for(client)
    model["backend_parameters"] = ["--dtype=half"]
    plan["configuration_revision"] = configuration_revision(model)
    plan["changes"] = {"backend_parameters": ["--max-model-len=4096"]}
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
    model["backend_parameters"] = ["--dtype=bfloat16"]
    with pytest.raises(PlanExpiredError):
        apply_model_change_plan(client, plan=plan, confirmed=True)
    assert model["backend_parameters"] == ["--dtype=bfloat16"]


def test_benchmark_never_proves_unchanged_from_a_partial_hash():
    from gpustack_ctl.inference.benchmark import run_benchmark
    from tests.unit.test_benchmark import _client as benchmark_client
    from tests.unit.test_benchmark import _route_response, _sse_response

    measured = False

    def handler(request):
        nonlocal measured
        if request.method == "POST":
            measured = True
            return _sse_response(request)
        if request.url.path == "/v2/model-route-targets":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 8, "route_id": 3, "model_id": 10}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        if request.url.path == "/v2/models/10":
            model = {
                **_model(),
                "backend_parameters": [
                    "--dtype=bfloat16" if measured else "--dtype=half"
                ],
            }
            return httpx.Response(200, json=model)
        return _route_response(request)

    result, _ = run_benchmark(
        benchmark_client(handler),
        management_base_url="http://gpu.example",
        route_name="qwen",
        api_key="test",
        prompts=["one"],
    )
    assert result["comparison"]["configuration_unchanged"] is False
    assert result["comparison"]["reason"] == "deployment_changed_during_measurement"


def test_explicit_403_is_failed_not_unknown():
    client = _client(_model())
    plan = plan_for(client)
    http = client.http_client.get_httpx_client()
    with patch.object(http, "put", return_value=httpx.Response(403)) as write:
        with pytest.raises(CLIError) as caught:
            apply_model_change_plan(client, plan=plan, confirmed=True)
    assert write.call_count == 1
    assert caught.value.code == "remote_access_denied"
    assert caught.value.details["status_code"] == 403
    assert caught.value.details["request_outcome"] == "failed"
