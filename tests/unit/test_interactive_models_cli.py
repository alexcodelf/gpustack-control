from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.test_cli_contracts import TTYStringIO
from tests.unit.test_interactive_deploy_cli import run_interactive

pytestmark = pytest.mark.slow


class ObservationService(RuntimeService):
    def __init__(self):
        super().__init__()
        self.extra_models = []
        self.model_hook = None
        self.route_hook = None
        self.targets_hook = None
        self.target_status = 200
        self.target_reads = 0

    def handler(self, request):
        if request.url.path.startswith(
            "/v2/model-routes/"
        ) and request.url.path.endswith("/access"):
            return httpx.Response(200, json={"access_policy": "authed", "items": []})
        if request.url.path == "/v2/models":
            models = [self.model, *self.extra_models]
            return httpx.Response(
                200,
                json={
                    "items": models,
                    "pagination": {
                        "totalPage": 1,
                        "total": len(models),
                        "page": 1,
                        "perPage": 100,
                    },
                },
            )
        if request.url.path == "/v2/models/10" and self.model_hook:
            self.model_hook()
        if request.url.path == "/v2/model-route-targets":
            self.target_reads += 1
            if self.targets_hook:
                self.targets_hook()
            if self.target_status != 200:
                return httpx.Response(self.target_status)
        response = super().handler(request)
        if request.url.path == "/v2/model-routes" and self.route_hook:
            body = response.json()
            self.route_hook(body)
            return httpx.Response(200, json=body)
        return response


@pytest.mark.parametrize(
    "answer,task,expected",
    [
        ("1\n1\n", "status", {"model_id": 10}),
        ("1\n2\n", "logs", {"model_id": 10, "instance_id": 20}),
        ("1\n3\n", "access", {"model_id": 10, "route_id": 7}),
    ],
)
def test_models_observation_runs_existing_read_paths_without_writes(
    tmp_path, answer, task, expected
):
    service = ObservationService()
    service.model["name"] = "glm-flash"
    with http_cli(tmp_path, service) as (_, _, environment):
        code, result, transcript = run_interactive(environment, ["models"], answer)
    assert code == 0, result
    assert result["meta"]["command"] == "gpustackctl models"
    assert result["data"]["task"] == task
    assert result["data"]["selection"] == expected
    assert "glm-flash (model ID 10" in transcript
    assert "Direct command: gpustackctl " in transcript
    assert all(request.method == "GET" for request in service.wire_calls)
    assert not any(
        request.url.path.startswith("/v1/") for request in service.wire_calls
    )
    assert "management-test" not in transcript + json.dumps(result)
    if task == "access":
        assert result["data"]["route"]["name"] == "demo"
        assert result["data"]["snippets"]["openai"]["model"] == "team/demo"
        assert result["data"]["access"]["api_key"] is None


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX terminal support.")
@pytest.mark.parametrize(
    "answer,expected",
    [("1\n1\n", "Model:"), ("1\n2\n", "Logs:"), ("1\n3\n", "Snippets:")],
)
def test_models_observation_in_a_real_terminal(tmp_path, answer, expected):
    import pty

    with http_cli(tmp_path, ObservationService()) as (service, _, environment):
        master, slave = pty.openpty()
        try:
            with subprocess.Popen(
                [sys.executable, "-B", "-m", "gpustack_ctl", "models", "--pretty"],
                stdin=slave,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=environment,
            ) as process:
                os.write(master, answer.encode())
                try:
                    stdout, stderr = process.communicate(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                    raise
        finally:
            os.close(slave)
            os.close(master)
    assert process.returncode == 0, stdout + stderr
    assert expected in stdout
    assert "Select deployment:" in stderr
    assert "management-test" not in stdout + stderr
    assert all(request.method == "GET" for request in service.wire_calls)


@pytest.mark.parametrize("tty", [False, True])
def test_no_input_and_non_terminal_fall_back_to_models_list(tmp_path, tty):
    with http_cli(tmp_path, ObservationService()) as (service, _, environment):
        stdin = TTYStringIO("") if tty else StringIO("")
        stdout = StringIO()
        args = ["models", "--output", "json"]
        if tty:
            args.append("--no-input")
        with (
            patch.dict("os.environ", environment, clear=False),
            patch("sys.stdin", stdin),
            patch("sys.stdout", stdout),
        ):
            code = main(args)
        assert code == 0
        payload = json.loads(stdout.getvalue())
        assert payload["data"]["count"] == 1
        assert [(r.method, r.url.path) for r in service.wire_calls] == [
            ("GET", "/v2/models")
        ]


@pytest.mark.parametrize("answers", ["q\n", "1\nq\n", "", "1\n"])
def test_cancel_and_end_of_input_send_only_inventory_reads(tmp_path, answers):
    with http_cli(tmp_path, ObservationService()) as (service, _, environment):
        code, result, _ = run_interactive(environment, ["models"], answers)
    assert code == 6
    assert result["errors"][0]["details"]["reason"] in {"cancelled", "end_of_input"}
    assert [(request.method, request.url.path) for request in service.wire_calls] == [
        ("GET", "/v2/models")
    ]


def test_invalid_menu_answers_do_not_requery_or_choose_a_default(tmp_path):
    with http_cli(tmp_path, ObservationService()) as (service, _, environment):
        code, result, transcript = run_interactive(
            environment, ["models"], "\n0\nnot-a-number\n1\n99\n1\n"
        )
    assert code == 0, result
    assert transcript.count("Choose a number from") == 4
    assert sum(request.url.path == "/v2/models" for request in service.wire_calls) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", 99),
        ("cluster_id", 99),
        ("name", "replacement"),
        ("owner_principal_id", 99),
    ],
)
def test_deployment_drift_stops_before_logs_or_access(tmp_path, field, value):
    service = ObservationService()
    service.model["owner_principal_id"] = 42
    service.model_hook = lambda: service.model.update({field: value})
    with http_cli(tmp_path, service) as (_, _, environment):
        code, result, _ = run_interactive(environment, ["models"], "1\n2\n")
    assert code == 2, result
    assert result["errors"][0]["details"]["reason"] == "model_identity_changed"
    assert not any(request.url.path.endswith("/logs") for request in service.wire_calls)


def test_duplicate_names_keep_the_selected_model_id(tmp_path):
    service = ObservationService()
    service.extra_models = [{**deepcopy(service.model), "id": 99}]
    with http_cli(tmp_path, service) as (_, _, environment):
        code, result, _ = run_interactive(environment, ["models"], "1\n1\n")
    assert code == 0, result
    assert result["data"]["model"]["id"] == 10
    assert any(request.url.path == "/v2/models/10" for request in service.wire_calls)
    assert not any(
        request.url.path == "/v2/models/99" for request in service.wire_calls
    )


def test_multiple_log_instances_require_explicit_selection(tmp_path):
    service = ObservationService()
    service.instances.append(service.instance(21))
    service.runtime_contexts[21] = service.runtime_contexts[20]
    with http_cli(tmp_path, service) as (_, _, environment):
        code, result, transcript = run_interactive(environment, ["models"], "1\n2\n2\n")
    assert code == 0, result
    assert result["data"]["selection"]["instance_id"] == 21
    assert "Select log instance" in transcript
    logs = [
        request.url.path
        for request in service.wire_calls
        if request.url.path.endswith("/logs")
    ]
    assert logs == ["/v2/model-instances/21/logs"]


def test_multiple_routes_require_selection_from_observed_links(tmp_path):
    service = ObservationService()
    service.targets.append(
        {**service.targets[0], "id": 9, "route_id": 9, "route_name": "other"}
    )
    with http_cli(tmp_path, service) as (_, _, environment):
        code, result, transcript = run_interactive(environment, ["models"], "1\n3\n1\n")
    assert code == 0, result
    assert result["data"]["selection"]["route_id"] == 7
    assert "Select access route" in transcript


def test_removed_route_link_stops_before_access_lookup(tmp_path):
    service = ObservationService()

    def remove_link():
        if service.target_reads == 2:
            service.targets.clear()

    service.targets_hook = remove_link
    with http_cli(tmp_path, service) as (_, _, environment):
        code, result, _ = run_interactive(environment, ["models"], "1\n3\n")
    assert code == 2, result
    assert result["errors"][0]["details"]["reason"] == "deployment_route_changed"
    assert not any(
        request.url.path == "/v2/model-routes" for request in service.wire_calls
    )


def test_replaced_same_named_route_is_not_returned(tmp_path):
    service = ObservationService()
    service.route_hook = lambda body: body["items"][0].update(id=99)
    with http_cli(tmp_path, service) as (_, _, environment):
        code, result, _ = run_interactive(environment, ["models"], "1\n3\n")
    assert code == 2, result
    assert result["errors"][0]["details"]["reason"] == "deployment_route_changed"
    assert "snippets" not in result["data"]


def test_unobserved_route_links_do_not_fall_back_to_a_deployment_name(tmp_path):
    service = ObservationService()
    service.target_status = 403
    with http_cli(tmp_path, service) as (_, _, environment):
        code, result, _ = run_interactive(environment, ["models"], "1\n3\n")
    assert code == 2, result
    assert result["errors"][0]["details"]["reason"] == "deployment_routes_unobserved"
    assert not any(
        request.url.path == "/v2/model-routes" for request in service.wire_calls
    )


def test_removed_link_during_access_read_is_not_returned(tmp_path):
    service = ObservationService()

    def remove_link():
        if service.target_reads == 3:
            service.targets.clear()

    service.targets_hook = remove_link
    with http_cli(tmp_path, service) as (_, _, environment):
        code, result, _ = run_interactive(environment, ["models"], "1\n3\n")
    assert code == 2, result
    assert result["errors"][0]["details"]["reason"] == "deployment_route_changed"
    assert "snippets" not in result["data"]


def test_unrelated_instances_and_routes_are_not_offered(tmp_path):
    service = ObservationService()
    service.instances.append({**service.instance(99), "model_id": 99})
    service.targets.append(
        {
            **service.targets[0],
            "id": 99,
            "model_id": 99,
            "route_id": 99,
            "route_name": "other",
        }
    )
    with http_cli(tmp_path, service) as (_, _, environment):
        code, result, transcript = run_interactive(environment, ["models"], "1\n2\n")
    assert code == 0, result
    assert result["data"]["selection"]["instance_id"] == 20
    assert "Select log instance" not in transcript
    assert "other" not in transcript


def test_noninteractive_models_fallback_respects_profile_and_organization(tmp_path):
    with http_cli(tmp_path, ObservationService()) as (service, _, environment):
        stdout = StringIO()
        with (
            patch.dict("os.environ", environment, clear=False),
            patch("sys.stdin", StringIO("")),
            patch("sys.stdout", stdout),
        ):
            code = main(
                [
                    "models",
                    "--organization-id",
                    "42",
                    "--no-input",
                    "--output",
                    "json",
                ]
            )
        assert code == 0
        result = json.loads(stdout.getvalue())
        assert result["data"]["count"] == 1
        assert service.wire_calls[-1].headers.get("x-organization-id") == "42"
