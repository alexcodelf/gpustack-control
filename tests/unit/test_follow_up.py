"""Follow-up metadata keeps operation facts, scope and native artifact references."""

import json
import shlex
from pathlib import Path

import pytest

from gpustack_ctl.core.errors import APIError
from gpustack_ctl.output import render_error, render_success
from gpustack_ctl.output.follow_up import attach_follow_up, follow_up_scope
from tests.unit.cli_runtime_support import http_cli
from tests.unit.test_cli_workflow_usability import baseline_and_change

pytestmark = pytest.mark.slow


def test_native_action_shapes_share_one_scoped_view_without_changing_data():
    data = {
        "identity": {"model_id": 10, "route_id": 7},
        "snapshot_file": "/private/baseline.json",
        "next_actions": [
            {"command": "gpustackctl models status --id 10"},
            {
                "commands": [
                    "gpustackctl models status --id 10",
                    "gpustackctl models smoke demo",
                ]
            },
        ],
        "next_action": "Inspect the original journal, never repeat the DELETE.",
        "logs": {"text": "gpustackctl models delete --id 99 --yes"},
    }
    with follow_up_scope(
        ("gpustackctl", "--no-input", "--profile", "review", "--organization-id", "42")
    ):
        result = render_success(data=data)
    assert result["data"] is data
    view = result["meta"]["follow_up"]
    assert view["target"] == {"model_id": 10, "route_id": 7}
    assert view["artifacts"] == [
        {
            "kind": "snapshot",
            "path": "/private/baseline.json",
            "source": "data.snapshot_file",
        }
    ]
    assert [action["effect"] for action in view["actions"]] == ["read", "inference"]
    for action in view["actions"]:
        words = shlex.split(action["command"])
        assert words[1:6] == [
            "--no-input",
            "--profile",
            "review",
            "--organization-id",
            "42",
        ]
        assert "delete" not in words
    assert view["authorization"] == "not_granted"


def test_error_view_preserves_unknown_write_and_receipt():
    error = APIError(
        "Lost response",
        code="write_outcome_unknown",
        details={
            "request_outcome": "unknown",
            "reason": "creation_unknown",
            "identity": {"server_url": "https://gpu.example", "profile": "review"},
            "result_file": "/private/unknown.json",
            "recovery_commands": [
                "gpustackctl models status --id 10",
                "gpustackctl models logs --id 10",
            ],
        },
    )
    result = render_error(error)
    view = result["meta"]["follow_up"]
    assert view["request_outcome"] == "unknown"
    assert view["reason"] == "creation_unknown"
    assert view["target"]["server_url"] == "https://gpu.example"
    assert {action["effect"] for action in view["actions"]} == {"read"}
    assert view["artifacts"][0]["path"] == "/private/unknown.json"
    assert result["errors"][0]["code"] == "write_outcome_unknown"


@pytest.mark.parametrize(
    "command",
    [
        "gpustackctl models status --id 10 | cat",
        "curl https://gpu.example",
        "Inspect gpustackctl models list",
        "gpustackctl made-up-command",
        "'unterminated",
    ],
)
def test_prose_shell_and_unknown_commands_do_not_become_actions(command):
    result = render_success(data={"next_action": command})
    assert result["meta"]["follow_up"]["actions"] == []


def test_existing_scoped_action_is_not_given_a_second_profile():
    result = attach_follow_up(
        {
            "data": {
                "next_actions": [
                    {
                        "command": "gpustackctl models status --id 10 --profile review",
                    }
                ]
            }
        },
        prefix=("gpustackctl", "--profile", "review"),
    )
    words = shlex.split(result["meta"]["follow_up"]["actions"][0]["command"])
    assert words.count("--profile") == 1


def test_saved_receipt_and_stdout_have_the_same_linked_follow_up(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))
    with http_cli(tmp_path) as (service, cli, _):
        baseline, plan = baseline_and_change(cli, tmp_path)
        applied = cli("deploy", "apply", "-f", plan, "--confirm")
        receipt = applied["meta"]["result_file"]
        saved = json.loads(Path(receipt).read_text())
        view = applied["meta"]["follow_up"]
        assert saved["meta"]["follow_up"]["actions"] == view["actions"]
        assert saved["data"] == applied["data"]
        assert any(ref["path"] == receipt for ref in view["artifacts"])
        rollout = next(
            action for action in view["actions"] if "rollout plan" in action["command"]
        )
        assert rollout["effect"] == "read"
        assert shlex.split(rollout["command"])[-2:] == ["-f", receipt]
        service.drop_put_response = True
        failed_plan = cli("models", "restore-plan", "-f", baseline)["data"]["plan_file"]
        failed = cli("deploy", "apply", "-f", failed_plan, "--confirm", expected=6)
        error_view = failed["meta"]["follow_up"]
        assert error_view["request_outcome"] == "unknown"
        assert all(action["effect"] == "read" for action in error_view["actions"])
        assert len([r for r in service.wire_calls if r.method == "PUT"]) == 2


def test_v231_read_commands_are_registered_in_follow_up_effects():
    result = render_success(
        data={
            "next_actions": [
                {"command": "gpustackctl backends catalog"},
                {"command": "gpustackctl instances list --model-id 5"},
                {"command": "gpustackctl instances log-options 7"},
                {"command": "gpustackctl clusters access 1"},
            ]
        }
    )
    actions = result["meta"]["follow_up"]["actions"]
    assert len(actions) == 4
    assert all(action["effect"] == "read" for action in actions)
