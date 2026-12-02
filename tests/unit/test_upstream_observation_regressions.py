"""Public observations preserve the meanings established by GPUStack sources."""

import json
from copy import deepcopy

import httpx
import pytest

from gpustack_ctl.runtime.runtime_evidence import analyze_runtime_evidence
from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_download_diagnosis_cli import _logs_service
from tests.unit.test_native_restart import NativeRestartService
from tests.unit.test_restart_stop_wait import RestartService


def _aliased_service(*, multiple=False, service=None):
    service = RuntimeService() if service is None else service
    service.model["name"] = "old-model-name"
    service.targets[0]["route_name"] = "local-route"
    if multiple:
        service.targets.append(
            {
                **service.targets[0],
                "id": 9,
                "route_id": 8,
                "route_name": "second-route",
            }
        )
    original = service.handler

    def handler(request):
        if request.url.path == "/v2/model-routes":
            service.calls.append(request)
            routes = [
                {
                    "id": target["route_id"],
                    "name": target["route_name"],
                    "effective_name": target["route_name"],
                    "targets": 1,
                    "ready_targets": 1,
                }
                for target in service.targets
            ]
            return httpx.Response(
                200,
                json={
                    "items": routes,
                    "pagination": {"totalPage": 1, "total": len(routes)},
                },
            )
        return original(request)

    service.http = httpx.Client(
        base_url="https://gpu.example", transport=httpx.MockTransport(handler)
    )
    service.handler = handler
    return service


def test_wait_by_id_discovers_a_unique_nonmatching_route_name():
    service = _aliased_service()
    code, result, stderr = invoke(
        service.client,
        ["models", "wait", "--id", "10", "--wait-timeout", "0"],
    )
    assert code == 0, (result, stderr)
    assert result["data"]["route"]["name"] == "local-route"
    assert result["data"]["route"]["route_id"] == 7
    assert all(request.method == "GET" for request in service.calls)


def test_wait_by_id_reports_route_choice_instead_of_readiness_timeout():
    service = _aliased_service(multiple=True)
    code, result, stderr = invoke(
        service.client,
        ["models", "wait", "--id", "10", "--wait-timeout", "0"],
    )
    assert code == 6, (result, stderr)
    error = result["errors"][0]
    assert error["code"] == "user_action_required"
    assert error["details"]["reason"] == "route_target_identity_ambiguous"
    assert error["details"]["route_ids"] == [7, 8]
    # The instruction must be executable: the selector keeps --route exclusive
    # with --id, so a caller needs the route names to act on it.
    assert error["details"]["suggested_commands"] == [
        "gpustackctl models wait --route local-route",
        "gpustackctl models wait --route second-route",
    ]
    assert all(request.method == "GET" for request in service.calls)


def test_wait_timeout_names_a_model_with_no_linked_route():
    """A deployment without a linked route can never be ready.

    The generic timeout message points at the Worker, so the report has to say
    that the routing table was the missing half. Silence here costs an operator
    the whole wait window before they look in the wrong place.
    """

    from gpustack_ctl.deploy.deployment_readiness import _route_observation_issue

    issue = _route_observation_issue(
        route_lookup_succeeded=True, route_targets_seen=False
    )
    assert issue["reason"] == "route_targets_not_observed"
    assert issue["target_count"] == 0
    assert issue["suggested_commands"] == ["gpustackctl routes list"]
    # Targets were linked: nothing is missing, so the timeout keeps its usual
    # message instead of blaming the routing table.
    assert (
        _route_observation_issue(route_lookup_succeeded=True, route_targets_seen=True)
        is None
    )
    # An unreachable route list is absence of evidence, not evidence of no route.
    assert (
        _route_observation_issue(route_lookup_succeeded=False, route_targets_seen=False)
        is None
    )


@pytest.mark.parametrize("service_type", [RestartService, NativeRestartService])
def test_restart_resolves_route_ambiguity_before_any_write(service_type):
    service = _aliased_service(multiple=True, service=service_type())
    code, result, stderr = invoke(
        service.client,
        ["models", "restart", "--id", "10", "--yes", "--wait-timeout", "0"],
    )
    assert code == 6, (result, stderr)
    assert result["errors"][0]["details"]["reason"] == "route_target_identity_ambiguous"
    assert result["errors"][0]["details"]["suggested_commands"] == [
        "gpustackctl models restart --route local-route",
        "gpustackctl models restart --route second-route",
    ]
    assert result["meta"]["follow_up"]["actions"][0]["effect"] == "write"
    assert result["meta"]["follow_up"]["authorization"] == "not_granted"
    assert all(request.method == "GET" for request in service.calls)


def test_explicit_alias_still_waits_for_the_same_model_with_multiple_routes():
    service = _aliased_service(multiple=True)
    code, result, stderr = invoke(
        service.client,
        ["models", "wait", "--route", "local-route", "--wait-timeout", "0"],
    )
    assert code == 0, (result, stderr)
    assert result["data"]["identity"]["model_id"] == 10
    assert result["data"]["route"]["route_id"] == 7


@pytest.mark.parametrize("service_type", [RestartService, NativeRestartService])
def test_restart_by_id_can_verify_a_unique_route_with_a_different_name(service_type):
    service = _aliased_service(service=service_type())
    code, result, stderr = invoke(
        service.client,
        ["models", "restart", "--id", "10", "--yes", "--wait-timeout", "0"],
    )
    assert code == 0, (result, stderr)
    assert result["data"]["restart"]["readiness"]["route"]["route_id"] == 7


@pytest.mark.parametrize("service_type", [RestartService, NativeRestartService])
def test_restart_readiness_failure_keeps_the_accepted_write_outcome(service_type):
    service = _aliased_service(service=service_type())
    service.targets[0]["state"] = "unavailable"
    code, result, stderr = invoke(
        service.client,
        ["models", "restart", "--id", "10", "--yes", "--wait-timeout", "0"],
    )
    assert code == 6, (result, stderr)
    assert result["errors"][0]["details"]["request_outcome"] == "succeeded"
    assert result["meta"]["follow_up"]["request_outcome"] == "succeeded"
    writes = [r for r in service.calls if r.method in {"POST", "PUT", "DELETE"}]
    assert [r.method for r in writes] == (
        ["POST"] if service_type is NativeRestartService else ["PUT", "PUT"]
    )


@pytest.mark.parametrize(
    "text",
    [
        "Matched 1/2 workers by READY status.",
        "Model path '/models/demo' does not exist in server node. Trying workers...",
    ],
)
def test_upstream_progress_messages_do_not_establish_terminal_failure(text):
    analysis = analyze_runtime_evidence(
        log_text=text, selected_instance={"state": "running"}
    )
    assert analysis["probable_causes"] == []


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("Matched 0/2 workers by READY status.", "scheduler_no_suitable_workers"),
        ("No suitable workers.", "scheduler_no_suitable_workers"),
        ("Model path '/models/demo' does not exist.", "model_source_not_found"),
        ("Repository org/missing not found.", "model_source_not_found"),
    ],
)
def test_actual_upstream_source_and_scheduler_failures_remain_visible(text, code):
    analysis = analyze_runtime_evidence(
        log_text=text, selected_instance={"state": "error"}
    )
    assert code in {cause["code"] for cause in analysis["probable_causes"]}


@pytest.mark.slow
@pytest.mark.parametrize("multiple", [False, True])
def test_alias_wait_and_restart_choice_through_subprocess_and_http(tmp_path, multiple):
    service = _aliased_service(multiple=multiple, service=NativeRestartService())
    with http_cli(tmp_path, service) as (_, cli, _):
        waited = cli(
            "models",
            "wait",
            "--id",
            "10",
            "--wait-timeout",
            "0",
            expected=6 if multiple else 0,
        )
        if multiple:
            assert waited["errors"][0]["details"]["reason"] == (
                "route_target_identity_ambiguous"
            )
        explicit = cli(
            "models",
            "wait",
            "--route",
            "local-route",
            "--wait-timeout",
            "0",
        )
        assert explicit["data"]["route"]["route_id"] == 7
        restarted = cli(
            "models",
            "restart",
            "--id",
            "10",
            "--yes",
            "--wait-timeout",
            "0",
            expected=6 if multiple else 0,
        )
    writes = [r for r in service.wire_calls if r.method != "GET"]
    if multiple:
        error = restarted["errors"][0]
        assert error["details"]["reason"] == "route_target_identity_ambiguous"
        assert error["details"]["request_outcome"] == "not_sent"
        assert writes == []
    else:
        assert restarted["data"]["restart"]["generation_verified"] is True
        assert [(r.method, r.url.path) for r in writes] == [
            ("POST", "/v2/models/10/restart")
        ]


def test_server_ucx_diagnosis_is_not_relabelled_as_a_missing_model_source():
    # GPUStack worker/pd_diagnostics.py: "ucx no device"; appended by serve_manager.
    message = (
        "Runner exited. The interface name the engine was given does not exist on "
        "this worker. If it looks like an unresolved template placeholder, the "
        "value could not be derived \u2014 set kv_transfer_ifname on this worker. "
        "Log: ZMQError: No such device"
    )
    service = _logs_service("")
    service.instances[0].update(state="error", state_message=message)
    code, result, stderr = invoke(service.client, ["models", "logs", "--id", "10"])
    assert code == 0, (result, stderr)
    assert "model_source_not_found" not in {
        cause["code"] for cause in result["data"]["analysis"]["probable_causes"]
    }
    assert result["data"]["selected_instance"]["state_message"] == message


@pytest.mark.parametrize("operation", ["null", "empty", "from_null"])
def test_nullable_parameter_arrays_report_added_and_removed_entries(operation):
    service = RuntimeService()
    parameters = ["--ordinary-setting=one", "--another-setting=two"]
    service.model["backend_parameters"] = (
        None if operation == "from_null" else deepcopy(parameters)
    )
    after = (
        parameters if operation == "from_null" else [] if operation == "empty" else None
    )
    code, result, stderr = invoke(
        service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--backend-parameters-json",
            json.dumps(after),
            "--yes",
        ],
    )
    assert code == 0, (result, stderr)
    assert service.model["backend_parameters"] == after
    summary = result["data"]["change_summary"]
    assert summary["changed_count"] == 1
    assert summary["removed_entry_count"] == (0 if operation == "from_null" else 2)
    assert summary["added_entry_count"] == (2 if operation == "from_null" else 0)
    assert (
        summary["fields"][0]["added" if operation == "from_null" else "removed"]
        == parameters
    )
    assert len([r for r in service.calls if r.method == "PUT"]) == 1
    assert (
        json.loads(next(r for r in service.calls if r.method == "PUT").content)[
            "backend_parameters"
        ]
        == after
    )
