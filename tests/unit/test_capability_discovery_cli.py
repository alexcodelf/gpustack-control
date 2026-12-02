"""Capability queries through the public CLI, without a remote GPUStack target."""

import json
import re
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.commands.completion import iter_parsers
from gpustack_ctl.core.api_surface import CLI_WRITE_RESTRICTIONS
from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_model_update_payload import _openapi_document


def _schema_client(document, *, status=200):
    calls = []

    def handler(request):
        calls.append(request)
        assert (request.method, request.url.path) == ("GET", "/openapi.json")
        return httpx.Response(status, json=document)

    http = httpx.Client(
        base_url="https://gpu.example", transport=httpx.MockTransport(handler)
    )
    client = SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
    return client, calls


@pytest.mark.parametrize("pretty", [False, True])
def test_local_discovery_never_loads_settings_or_builds_a_client(pretty):
    stdout = StringIO()
    with (
        patch("gpustack_ctl.core.context.load_settings", side_effect=AssertionError),
        patch("gpustack_ctl.core.context.build_client", side_effect=AssertionError),
        patch("builtins.input", side_effect=AssertionError),
        patch("getpass.getpass", side_effect=AssertionError),
        patch("sys.stdout", stdout),
        patch("sys.stderr", StringIO()),
    ):
        assert (
            main(
                [
                    "capabilities",
                    "--local",
                    "--no-input",
                    "--output",
                    "pretty" if pretty else "json",
                ]
            )
            == 0
        )
    text = stdout.getvalue()
    if pretty:
        assert "models update" in text
        assert "route_target_append_unverified" not in text
        assert "Server, permissions and runtime: unknown" in text
        return
    result = json.loads(text)
    assert result["ok"]
    assert result["meta"]["command"] == "gpustackctl capabilities"
    data = result["data"]
    assert data["scope"] == {"local": True, "environment": False}
    capabilities = data["environment"]["capabilities"]
    assert capabilities["cli"]["features_scope"] == "summary"
    assert capabilities["server"]["status"] == "unknown"
    assert capabilities["permissions"]["status"] == "unknown"
    assert capabilities["runtime"]["status"] == "unknown"
    commands = capabilities["cli"]["commands"]
    expected = {
        " ".join(path)
        for parser, path in iter_parsers(build_parser())
        if parser.get_default("handler") is not None
    }
    assert {entry["command"] for entry in commands} == expected
    assert len(commands) == len(expected)
    assert all(
        entry["help_command"] == f"gpustackctl {entry['command']} --help"
        for entry in commands
    )
    for entry in commands:
        assert entry["description"]
        assert entry.get("execution_restriction") == (
            {"status": "blocked", "reason": CLI_WRITE_RESTRICTIONS[entry["command"]]}
            if entry["command"] in CLI_WRITE_RESTRICTIONS
            else None
        )
    assert data["write_probe"]["performed"] is False
    assert capabilities["cli"]["exit_codes"]["5"] == "plan_invalid"
    assert "collections" not in data
    assert "environment" not in result["meta"]


@pytest.mark.parametrize(
    ("command_filter", "expected_present", "expected_absent"),
    [
        (
            "routes",
            {"routes list", "routes get", "routes policy set"},
            {"route-targets list", "models list"},
        ),
        (
            "routes   policy",
            {"routes policy get", "routes policy set"},
            {"routes list", "route-targets list"},
        ),
        (
            "models   rollout",
            {"models rollout apply", "models rollout status"},
            {"models", "models list", "model-providers list"},
        ),
        (
            "models",
            {"models", "models list", "models status", "models rollout apply"},
            {"model-providers list"},
        ),
        (
            "deploy",
            {"deploy", "deploy plan", "deploy apply", "deploy evaluate"},
            {"models list"},
        ),
    ],
)
def test_local_discovery_supports_command_group_prefix_filtering(
    command_filter, expected_present, expected_absent, capsys
):
    with (
        patch("gpustack_ctl.core.context.load_settings", side_effect=AssertionError),
        patch("gpustack_ctl.core.context.build_client", side_effect=AssertionError),
    ):
        assert (
            main(
                [
                    "capabilities",
                    "--local",
                    "--schema",
                    "--command",
                    command_filter,
                    "--output",
                    "json",
                ]
            )
            == 0
        )
    payload = json.loads(capsys.readouterr().out)
    normalized = " ".join(command_filter.split())
    assert payload["ok"] is True
    assert payload["data"]["scope"]["command"] == normalized
    cli = payload["data"]["environment"]["capabilities"]["cli"]
    assert "global_options" in cli
    names = {entry["command"] for entry in cli["commands"]}
    assert expected_present <= names
    assert names.isdisjoint(expected_absent)
    assert all(
        name == normalized or name.startswith(f"{normalized} ") for name in names
    )
    assert all(
        "arguments_schema" in entry and "side_effect" in entry
        for entry in cli["commands"]
    )


def test_local_discovery_unknown_command_prefix_returns_validation_error(capsys):
    assert (
        main(
            [
                "capabilities",
                "--local",
                "--command",
                "routes missing",
                "--output",
                "json",
            ]
        )
        == 2
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["errors"][0]["code"] == "validation_error"
    assert payload["errors"][0]["details"]["reason"] == "unknown_cli_command"


@pytest.mark.parametrize(
    "options",
    [
        ["--local", "--model", "demo"],
        ["--local", "--source", "catalog"],
        ["--local", "--cluster-id", "1"],
        ["--local", "--cluster-name", "demo"],
        ["--local", "--resource", "models", "--operation", "update"],
        ["--resource", "models"],
        ["--operation", "update"],
        ["--field", "env"],
        ["--resource", "models", "--operation", "update", "--field", ""],
        ["--resource", "models", "--operation", "update", "--model", "demo"],
        ["--resource", "models", "--operation", "update", "--cluster-id", "1"],
    ],
)
def test_discovery_mode_conflicts_fail_before_configuration(options, capsys):
    with (
        patch("gpustack_ctl.core.context.load_settings", side_effect=AssertionError),
        patch("gpustack_ctl.core.context.build_client", side_effect=AssertionError),
    ):
        assert main(["capabilities", *options, "--output", "json"]) == 2
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["errors"][0]["code"] == "argument_error"
    assert envelope["errors"][0]["details"]["reason"] == "capability_query_conflict"


@pytest.mark.parametrize("pretty", [False, True])
def test_field_query_uses_only_the_request_schema_and_preserves_nested_structure(
    pretty,
):
    document = _openapi_document(
        {
            "future_setting": {"$ref": "#/components/schemas/Settings"},
            "unrelated": {"$ref": "#/components/schemas/Unavailable"},
        }
    )
    document["info"] = {"version": "2.3.0"}
    document["components"] = {
        "schemas": {
            "Settings": {
                "description": "Future service settings.",
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "count": {
                                "type": "integer",
                                "description": "Number of items.",
                                "default": "private-default",
                                "examples": ["private-example"],
                            }
                        },
                    },
                    {"type": "null"},
                ],
            },
            "ModelPublic": {"properties": {"response_only": {"type": "string"}}},
        }
    }
    original = deepcopy(document)
    client, calls = _schema_client(document)
    code, result, stderr = invoke(
        client,
        [
            "capabilities",
            "--resource",
            "models",
            "--operation",
            "update",
            "--field",
            "future_setting",
        ],
        pretty=pretty,
    )
    assert code == 0, (result, stderr)
    assert len(calls) == 1
    assert document == original
    assert "private-default" not in str(result)
    assert "private-example" not in str(result)
    if pretty:
        assert "future_setting" in result
        assert "Future service settings." in result
        assert "Number of items." in result
        assert "unknown" in result
        assert "/v2/models/{id}" in result
        return
    data = result["data"]
    assert data["scope"]["field"] == "future_setting"
    assert data["versions"]["server"] == "2.3.0"
    assert data["observed_at"]
    assert "collections" not in data
    fields = data["environment"]["capabilities"]["server"]["model_update_fields"]
    assert fields["status"] == "supported"
    details = fields["details"]
    assert details["path"] == "/v2/models/{id}"
    assert details["method"] == "PUT"
    assert details["write_permission"] == details["runtime"] == "unknown"
    assert details["fields"] == [
        {
            "name": "future_setting",
            "schema": {
                "description": "Future service settings.",
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "count": {
                                "type": "integer",
                                "description": "Number of items.",
                            }
                        },
                    },
                    {"type": "null"},
                ],
            },
            "cli_flag": None,
            "patch": True,
        }
    ]
    assert data["write_probe"]["performed"] is False


@pytest.mark.parametrize(
    ("properties", "field", "status", "reason", "patchable"),
    [
        ({"backend_version": {"type": "string"}}, None, "supported", None, True),
        ({"id": {"type": "integer"}}, "id", "supported", None, False),
        ({"observed": {"readOnly": True}}, "observed", "supported", None, False),
        ({}, "response_only", "unknown", "model_update_field_not_declared", None),
        (
            {"loop": {"$ref": "#/components/schemas/Loop"}},
            "loop",
            "unknown",
            "model_update_request_schema_unverified",
            None,
        ),
    ],
)
def test_field_queries_report_declarations_without_claiming_write_permission(
    properties, field, status, reason, patchable
):
    document = _openapi_document(properties)
    document["components"] = {
        "schemas": {
            "Loop": {"$ref": "#/components/schemas/Loop"},
            "ModelPublic": {"properties": {"response_only": {"type": "string"}}},
        }
    }
    client, calls = _schema_client(document)
    code, result, _ = invoke(
        client,
        [
            "capabilities",
            "--resource",
            "models",
            "--operation",
            "update",
            *([] if field is None else ["--field", field]),
        ],
    )
    assert code == 0, result
    assert len(calls) == 1
    fields = result["data"]["environment"]["capabilities"]["server"][
        "model_update_fields"
    ]
    assert fields["status"] == status
    if reason is not None:
        assert fields["reason"] == reason
    if patchable is not None:
        entry = fields["details"]["fields"][0]
        assert entry["patch"] is patchable
        assert entry["cli_flag"] == (
            "--backend-version" if entry["name"] == "backend_version" else None
        )


@pytest.mark.parametrize(
    "http_status, expected", [(403, "forbidden"), (404, "unsupported")]
)
def test_schema_query_preserves_remote_failure_status(http_status, expected):
    client, calls = _schema_client({}, status=http_status)
    code, result, _ = invoke(
        client, ["capabilities", "--resource", "models", "--operation", "update"]
    )
    assert code == 0, result
    assert len(calls) == 1
    assert (
        result["data"]["environment"]["capabilities"]["server"]["model_update_fields"][
            "status"
        ]
        == expected
    )


def test_field_query_uses_each_servers_schema_without_local_value_lists():
    for schema in ({"type": "integer"}, {"type": "string", "enum": ["new-format"]}):
        client, calls = _schema_client(_openapi_document({"future_setting": schema}))
        code, result, _ = invoke(
            client,
            ["capabilities", "--resource", "models", "--operation", "update"],
        )
        assert code == 0
        assert len(calls) == 1
        assert (
            result["data"]["environment"]["capabilities"]["server"][
                "model_update_fields"
            ]["details"]["fields"][0]["schema"]
            == schema
        )


def test_local_discovery_retains_value_projection_without_settings(capsys):
    with patch("gpustack_ctl.core.context.load_settings", side_effect=AssertionError):
        assert (
            main(
                [
                    "capabilities",
                    "--local",
                    "--output",
                    "json",
                    "--jq",
                    ".data.scope.local",
                ]
            )
            == 0
        )
    assert json.loads(capsys.readouterr().out) is True


@pytest.mark.parametrize(
    "document",
    [
        {},
        {"components": {"schemas": {"ModelUpdate": {"properties": {"env": {}}}}}},
    ],
)
def test_missing_operation_schema_is_unknown_even_with_response_definitions(document):
    client, calls = _schema_client(document)
    code, result, _ = invoke(
        client, ["capabilities", "--resource", "models", "--operation", "update"]
    )
    assert code == 0
    assert len(calls) == 1
    fields = result["data"]["environment"]["capabilities"]["server"][
        "model_update_fields"
    ]
    assert fields["status"] == "unknown"
    assert fields["reason"] == "model_update_request_schema_unverified"


@pytest.mark.parametrize(
    "path",
    [
        "docs/contracts/cli-command-contract.md",
        "docs/contracts/cli-command-contract.zh-CN.md",
    ],
)
def test_documented_sparse_example_replaces_explicit_fields_once(tmp_path, path):
    text = (Path(__file__).resolve().parents[2] / path).read_text(encoding="utf-8")
    block = next(
        block
        for block in re.findall(r"```json\n(.*?)```", text, flags=re.S)
        if '"description": null, "backend_parameters": [], "env": {}' in block
    )
    patch_file = tmp_path / "changes.json"
    patch_file.write_text(block, encoding="utf-8")
    patch_file.chmod(0o600)
    service = RuntimeService()
    service.model.update(
        description="Old description.",
        env={"OMP_NUM_THREADS": "4"},
        backend_parameters=["--ordinary-setting=old"],
    )
    replicas = service.model["replicas"]
    code, result, _ = invoke(
        service.client,
        ["models", "update", "--id", "10", "--patch-file", str(patch_file), "--yes"],
    )
    assert code == 0, result
    writes = [request for request in service.calls if request.method == "PUT"]
    assert len(writes) == 1
    body = json.loads(writes[0].content)
    for field, value in json.loads(block).items():
        assert body[field] == value
        assert service.model[field] == value
    assert service.model["replicas"] == replicas


@pytest.mark.slow
@pytest.mark.parametrize("base_path", ["", "/gpu"])
def test_discovery_crosses_subprocess_and_http(tmp_path, base_path):
    class SchemaService(RuntimeService):
        def handler(self, request):
            assert (request.method, request.url.path) == ("GET", "/openapi.json")
            return httpx.Response(
                200,
                json=_openapi_document({"future_setting": {"type": "integer"}}),
            )

    with http_cli(tmp_path, SchemaService(), base_path=base_path) as (service, cli, _):
        local = cli("capabilities", "--local", "--no-input")
        assert local["data"]["scope"]["local"] is True
        assert service.wire_calls == []
        result = cli(
            "capabilities",
            "--resource",
            "models",
            "--operation",
            "update",
            "--field",
            "future_setting",
        )
        assert (
            result["data"]["environment"]["capabilities"]["server"][
                "model_update_fields"
            ]["status"]
            == "supported"
        )
        assert [(r.method, r.url.path) for r in service.wire_calls] == [
            ("GET", f"{base_path}/openapi.json")
        ]
