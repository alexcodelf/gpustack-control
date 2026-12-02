"""Model update receipts compare saved configuration without exposing private values."""

import json

import httpx
import pytest
from gpustack.schemas.models import ModelPublic, ModelUpdate

from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.recovery_workflow_support import invoke


class NormalizingModelService(RuntimeService):
    def __init__(self, readback_change=None):
        super().__init__()
        self.readback_change = readback_change

    def handler(self, request):
        response = super().handler(request)
        if request.method == "PUT" and request.url.path == "/v2/models/10":
            body = json.loads(request.content)
            update = ModelUpdate.model_validate(body)
            public = ModelPublic.model_validate(
                {
                    **self.model,
                    **update.model_dump(mode="json", include=set(body)),
                }
            ).model_dump(mode="json")
            self.model.update({key: public[key] for key in body})
            if self.readback_change:
                self.readback_change(self.model)
            return httpx.Response(200, json=self.model)
        return response


NORMALIZED_UPDATES = [
    ("access_policy", "--access-policy", "allowed_users"),
    (
        "lora_list",
        "--lora-list-json",
        [{"lora_name": "adapter1", "lora_repo_name": "org/adapter1"}],
    ),
    (
        "lora_list",
        "--lora-list-json",
        [{"lora_name": "demo:adapter1", "lora_repo_name": "org/adapter1"}],
    ),
    ("extended_kv_cache", "--extended-kv-cache-json", {"enabled": False}),
]


@pytest.mark.parametrize("field,option,value", NORMALIZED_UPDATES)
@pytest.mark.parametrize("patch", [False, True])
def test_update_accepts_upstream_normalized_readback(field, option, value, patch):
    service = NormalizingModelService()
    flags = (
        ["--patch-json", json.dumps({field: value})]
        if patch
        else [option, value if isinstance(value, str) else json.dumps(value)]
    )
    code, result, stderr = invoke(
        service.client, ["models", "update", "--id", "10", *flags, "--yes"]
    )
    assert code == 0, (result, stderr)
    assert result["data"]["request_outcome"] == "succeeded"
    assert result["data"]["verification"]["configuration"] == "matched"
    assert len([r for r in service.calls if r.method == "PUT"]) == 1


def test_successful_update_offers_a_read_only_status_check():
    service = NormalizingModelService()
    code, result, stderr = invoke(
        service.client,
        ["models", "update", "--id", "10", "--description", "changed", "--yes"],
    )
    assert code == 0, (result, stderr)
    assert result["data"]["restart_required"] is True
    action = result["data"]["next_actions"][0]
    assert action["kind"] == "observe"
    assert action["requires_confirmation"] is False
    assert action["command"] == "gpustackctl models status --id 10 --output json"
    assert result["meta"]["follow_up"]["actions"] == [
        {
            "command": "gpustackctl models status --id 10 --output json",
            "effect": "read",
            "source": "data.next_actions",
        }
    ]


@pytest.mark.parametrize(
    "arguments,expected_replicas",
    [
        (["models", "scale", "--id", "10", "--replicas", "2", "--yes"], 2),
        (["models", "stop", "--id", "10", "--yes"], 0),
    ],
)
def test_replica_operations_do_not_require_a_follow_up_restart(
    arguments, expected_replicas
):
    service = NormalizingModelService()
    code, result, stderr = invoke(service.client, arguments)
    assert code == 0, (result, stderr)
    assert service.model["replicas"] == expected_replicas
    assert result["data"]["restart_required"] is False
    assert result["data"]["verification"]["replica_convergence"] == "not_checked"
    assert result["meta"]["follow_up"]["actions"][0]["effect"] == "read"
    assert len([r for r in service.calls if r.method == "PUT"]) == 1


@pytest.mark.parametrize("field,option,value", NORMALIZED_UPDATES)
def test_normalization_does_not_hide_missing_requested_fields(field, option, value):
    service = NormalizingModelService(lambda model: model.pop(field))
    code, result, _ = invoke(
        service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            option,
            value if isinstance(value, str) else json.dumps(value),
            "--yes",
        ],
    )
    assert code == 1, result
    assert result["errors"][0]["details"]["reason"] == "fields_not_persisted"
    assert result["errors"][0]["details"]["fields"] == [field]
    assert result["data"]["request_outcome"] == "succeeded"
    assert len([r for r in service.calls if r.method == "PUT"]) == 1


@pytest.mark.parametrize(
    "requested,observed",
    [
        ({"access_policy": "allowed_users"}, {"access_policy": "public"}),
        (
            {"extended_kv_cache": {"enabled": False}},
            {"extended_kv_cache": {"enabled": True}},
        ),
        (
            {"extended_kv_cache": {"enabled": False}},
            {"extended_kv_cache": {"enabled": 0}},
        ),
        (
            {"lora_list": [{"lora_name": "adapter1", "lora_repo_name": "org/a"}]},
            {"lora_list": [{"lora_name": "adapter1", "lora_repo_name": "org/b"}]},
        ),
        (
            {"lora_list": [{"lora_name": "adapter1", "lora_repo_name": "org/a"}]},
            {"lora_list": []},
        ),
        ({"env": {"PLAIN_SETTING": "before"}}, {"env": {"PLAIN_SETTING": "after"}}),
        ({"meta": {}}, {"meta": {"unexpected": True}}),
        ({"backend_parameters": ["--ordinary"]}, {"backend_parameters": []}),
        ({"backend_parameters": None}, {"backend_parameters": []}),
    ],
)
def test_normalization_keeps_real_persistence_mismatches_visible(requested, observed):
    service = NormalizingModelService(lambda model: model.update(observed))
    code, result, _ = invoke(
        service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            json.dumps(requested),
            "--yes",
        ],
    )
    assert code == 1, result
    assert result["errors"][0]["details"]["reason"] == "fields_not_persisted"
    assert result["data"]["request_outcome"] == "succeeded"
    assert len([r for r in service.calls if r.method == "PUT"]) == 1


@pytest.mark.slow
def test_upstream_normalized_updates_cross_subprocess_and_http(tmp_path):
    service = NormalizingModelService()
    with http_cli(tmp_path, service) as (_, cli, _):
        for _field, option, value in NORMALIZED_UPDATES:
            output = cli(
                "models",
                "update",
                "--id",
                "10",
                option,
                value if isinstance(value, str) else json.dumps(value),
                "--yes",
            )
            assert output["data"]["verification"]["configuration"] == "matched"
    assert len([r for r in service.wire_calls if r.method == "PUT"]) == len(
        NORMALIZED_UPDATES
    )


@pytest.mark.slow
def test_replica_receipts_cross_subprocess_and_http(tmp_path):
    service = NormalizingModelService()
    with http_cli(tmp_path, service) as (_, cli, _):
        scaled = cli("models", "scale", "--id", "10", "--replicas", "2", "--yes")
        stopped = cli("models", "stop", "--id", "10", "--yes")
    assert scaled["data"]["restart_required"] is False
    assert stopped["data"]["restart_required"] is False
    assert service.model["replicas"] == 0
    assert scaled["meta"]["follow_up"]["actions"][0]["effect"] == "read"
    assert stopped["meta"]["follow_up"]["actions"][0]["effect"] == "read"
    assert len([r for r in service.wire_calls if r.method == "PUT"]) == 2


@pytest.mark.parametrize("pretty", [False, True])
def test_environment_changes_do_not_report_already_matched(pretty):
    service = RuntimeService()
    service.model["env"] = {"SWITCH": "unit-before-private"}
    for value in ("unit-first-private", "unit-second-private"):
        code, result, stderr = invoke(
            service.client,
            [
                "models",
                "update",
                "--id",
                "10",
                "--env-json",
                json.dumps({"SWITCH": value}),
                "--yes",
            ],
            pretty=pretty,
        )
        assert code == 0, (result, stderr)
        assert service.model["env"] == {"SWITCH": value}
        if pretty:
            assert "already matched" not in result
            assert "unchanged" not in result
            assert "env" in result
        else:
            assert result["data"]["change_summary"]["changed_count"] == 1
            assert result["data"]["change_summary"]["fields"][0]["changed"] is True
            assert "already matched" not in result["summary"]
        assert "unit-before-private" not in str(result)
        assert "unit-first-private" not in str(result)
        assert "unit-second-private" not in str(result)
    assert len([r for r in service.calls if r.method == "PUT"]) == 2


@pytest.mark.parametrize(
    ("before", "after", "changed"),
    [
        ({"SWITCH": "private-one"}, {"SWITCH": "private-one"}, False),
        ({"SWITCH": "private-one"}, {}, True),
        ({"SWITCH": "private-one"}, None, True),
        ({}, {"SWITCH": "private-one"}, True),
        ({"HF_TOKEN": "private-one"}, {"HF_TOKEN": "private-two"}, True),
    ],
)
def test_environment_receipts_preserve_comparison_and_omit_values(
    before, after, changed
):
    service = RuntimeService()
    service.model["env"] = before
    code, result, stderr = invoke(
        service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--env-json",
            json.dumps(after),
            "--yes",
        ],
    )
    assert code == 0, (result, stderr)
    assert service.model["env"] == after
    summary = result["data"]["change_summary"]
    entry = summary["fields"][0]
    assert entry["changed"] is changed
    assert entry["values_projected"] is True
    assert entry["before"] is entry["after"] is None
    assert "added" not in entry and "removed" not in entry
    assert summary["changed_count"] == int(changed)
    assert summary["added_entry_count"] == summary["removed_entry_count"] == 0
    assert ("already matched" in result["summary"]) is (not changed)
    assert "private-one" not in str(result) + stderr
    assert "private-two" not in str(result) + stderr


@pytest.mark.parametrize("pretty", [False, True])
def test_url_projection_does_not_hide_a_real_change(pretty):
    service = RuntimeService()
    service.model["description"] = "https://mirror.example/private-before"
    code, result, stderr = invoke(
        service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--description",
            "https://mirror.example/private-after",
            "--yes",
        ],
        pretty=pretty,
    )
    assert code == 0, (result, stderr)
    assert service.model["description"] == "https://mirror.example/private-after"
    assert "already matched" not in str(result)
    assert "private-before" not in str(result) + stderr
    assert "private-after" not in str(result) + stderr
    if not pretty:
        entry = result["data"]["change_summary"]["fields"][0]
        assert entry["changed"] is True
        assert entry["before"] == entry["after"] == "https://mirror.example"
        assert entry["values_projected"] is True


@pytest.mark.slow
def test_environment_receipt_crosses_subprocess_and_http(tmp_path):
    service = RuntimeService()
    service.model["env"] = {"SWITCH": "private-before"}
    with http_cli(tmp_path, service) as (_, cli, _):
        result = cli(
            "models",
            "update",
            "--id",
            "10",
            "--env-json",
            '{"SWITCH":"private-after"}',
            "--yes",
        )
    assert service.model["env"] == {"SWITCH": "private-after"}
    assert "already matched" not in result["summary"]
    assert result["data"]["change_summary"]["changed_count"] == 1
    assert len([r for r in service.wire_calls if r.method == "PUT"]) == 1
    assert "private-before" not in str(result)
    assert "private-after" not in str(result)
