"""Tests for response field projection."""

import pytest

from gpustack_ctl.core.errors import ValidationError
from gpustack_ctl.output.projection import (
    MAX_PATH_LENGTH,
    parse_path,
    project_response,
    resolve_path,
)

ENVELOPE = {
    "ok": True,
    "data": {
        "state": "ready",
        "instances": [{"name": "first", "state": "running"}],
        "model": {"name": "demo", "replicas": 2},
    },
    "errors": [],
    "meta": {"command": "gpustackctl models status", "output": "json"},
}


def test_parse_path_accepts_names_and_indexes():
    assert parse_path(".data.state") == ["data", "state"]
    assert parse_path(".data.instances[0].name") == [
        "data",
        "instances",
        0,
        "name",
    ]
    assert parse_path(".data[0][1]") == ["data", 0, 1]
    assert parse_path(".data.matrix[0][1].value") == ["data", "matrix", 0, 1, "value"]
    assert parse_path(".data[]") == ["data", "[]"]
    assert parse_path(".data.items[].name") == ["data", "items", "[]", "name"]
    assert parse_path(".data.items[][0].id") == ["data", "items", "[]", 0, "id"]
    assert parse_path(".data.items[].instances[].state") == [
        "data",
        "items",
        "[]",
        "instances",
        "[]",
        "state",
    ]
    assert parse_path(".data[0][]") == ["data", 0, "[]"]


@pytest.mark.parametrize(
    "path",
    [
        "data.state",
        "$.data.state",
        ".data[",
        ".[]",
        ".data[1:2]",
        ".data[-1]",
        ".data[²]",
        ".data[0]name",
        ".data[]name",
        ".data[0]..name",
        ".data..state",
        ".data.items[*]",
        ".data[?(@.x)]",
        ".data.a-b",
        ".data.state|length",
        ".data[]|length",
        ".",
        ".data.state.extra.",
        ".data[].",
    ],
)
def test_parse_path_rejects_unsupported_syntax(path):
    assert parse_path(path) is None


def test_project_supports_chained_list_indexes():
    payload = {
        "ok": True,
        "data": {"matrix": [[{"value": "a"}, {"value": "b"}]]},
        "errors": [],
        "meta": {},
    }
    assert project_response(payload, path=".data.matrix[0][1].value") == "b"


def test_project_returns_the_value_itself():
    assert project_response(ENVELOPE, path=".data.state") == "ready"


def test_project_supports_list_index():
    assert project_response(ENVELOPE, path=".data.instances[0].name") == "first"


def test_missing_field_raises_instead_of_returning_null():
    with pytest.raises(ValidationError) as excinfo:
        project_response(ENVELOPE, path=".data.absent")
    assert excinfo.value.details["reason"] == "missing_field"


def test_null_value_is_returned_when_present():
    payload = {"ok": True, "data": {"value": None}, "errors": [], "meta": {}}
    assert project_response(payload, path=".data.value") is None


def test_index_out_of_range_reports_length():
    with pytest.raises(ValidationError) as excinfo:
        project_response(ENVELOPE, path=".data.instances[5]")
    assert excinfo.value.details["reason"] == "index_out_of_range"
    assert excinfo.value.details["length"] == 1


def test_indexing_a_non_list_is_rejected():
    with pytest.raises(ValidationError) as excinfo:
        project_response(ENVELOPE, path=".data.model[0]")
    assert excinfo.value.details["reason"] == "not_a_list"


def test_walking_into_a_scalar_is_rejected():
    with pytest.raises(ValidationError) as excinfo:
        project_response(ENVELOPE, path=".data.state.name")
    assert excinfo.value.details["reason"] == "not_an_object"


def test_failed_response_is_never_projected():
    failure = {
        "ok": False,
        "data": {},
        "errors": [{"code": "argument_error", "message": "bad"}],
        "meta": {},
    }
    assert project_response(failure, path=".data.state") is None


def test_overlong_path_is_rejected():
    with pytest.raises(ValidationError):
        project_response(ENVELOPE, path="." + "a" * MAX_PATH_LENGTH)


def test_unsupported_path_is_rejected_with_reason():
    with pytest.raises(ValidationError) as excinfo:
        project_response(ENVELOPE, path="data.state")
    assert excinfo.value.details["reason"] == "unsupported_path"


def test_resolve_path_handles_empty_segments_guard():
    assert resolve_path({"a": 1}, ["a"]) == 1


def test_project_supports_array_fanout_and_nested_fanout():
    payload = {
        "ok": True,
        "data": {
            "items": [
                {
                    "name": "alpha",
                    "instances": [{"state": "running"}, {"state": "ready"}],
                },
                {
                    "name": "beta",
                    "instances": [],
                },
            ],
            "groups": [[{"id": 10}, {"id": 11}], [{"id": 20}]],
            "tags": ["a", "b"],
            "empty": [],
        },
        "errors": [],
        "meta": {},
    }
    assert project_response(payload, path=".data.items[].name") == ["alpha", "beta"]
    assert project_response(payload, path=".data.groups[][0].id") == [10, 20]
    assert project_response(payload, path=".data.items[].instances[].state") == [
        ["running", "ready"],
        [],
    ]
    assert project_response(payload, path=".data.tags[]") == ["a", "b"]
    assert project_response(payload, path=".data.empty[]") == []
    assert project_response(payload, path=".data.empty[].name") == []


def test_project_array_fanout_reports_exact_errors():
    payload = {
        "ok": True,
        "data": {
            "not_list": {"name": "x"},
            "items": [{"name": "ok"}, {"other": "missing"}],
            "nested": [[{"id": 1}], []],
            "bad_nested": [{"instances": "not-a-list"}],
        },
        "errors": [],
        "meta": {},
    }

    with pytest.raises(ValidationError) as not_list_exc:
        project_response(payload, path=".data.not_list[].name")
    assert not_list_exc.value.details["reason"] == "not_a_list"
    assert not_list_exc.value.details["path_fragment"] == "data.not_list[]"

    with pytest.raises(ValidationError) as missing_exc:
        project_response(payload, path=".data.items[].name")
    assert missing_exc.value.details["reason"] == "missing_field"
    assert missing_exc.value.details["path_fragment"] == "data.items[1].name"

    with pytest.raises(ValidationError) as oob_exc:
        project_response(payload, path=".data.nested[][0].id")
    assert oob_exc.value.details["reason"] == "index_out_of_range"
    assert oob_exc.value.details["path_fragment"] == "data.nested[1][0]"

    with pytest.raises(ValidationError) as nested_not_list_exc:
        project_response(payload, path=".data.bad_nested[].instances[].state")
    assert nested_not_list_exc.value.details["reason"] == "not_a_list"
    assert (
        nested_not_list_exc.value.details["path_fragment"]
        == "data.bad_nested[0].instances[]"
    )


def test_value_only_prints_scalars_as_plain_text():
    from gpustack_ctl.output.projection import render_value_only

    assert render_value_only("ready") == "ready"
    assert render_value_only(3) == "3"
    assert render_value_only(True) == "true"
    assert render_value_only(None) == ""


def test_value_only_keeps_structure_as_json():
    import json

    from gpustack_ctl.output.projection import render_value_only

    rendered = render_value_only({"b": 2, "a": 1})
    assert json.loads(rendered) == {"a": 1, "b": 2}


def test_value_only_preserves_string_content():
    from gpustack_ctl.output.projection import render_value_only

    assert render_value_only("two words") == "two words"


def test_deployment_projection_preserves_identity_and_execution_input():
    from copy import deepcopy

    from gpustack_ctl.output.projection import public_deployment_output

    url = "https://mirror.example/path/private-token"
    source = {
        "data": {
            "environment": {"url": "https://gpu.example/gpu"},
            "reviewed_spec": {"env": {"HF_ENDPOINT": url}},
            "evaluation": {
                "context": {"server_url": "https://gpu.example/gpu"},
                "request": {"model_specs": [{"env": {"HF_ENDPOINT": url}}]},
            },
        },
        "meta": {"environment": {"server_url": "https://gpu.example/gpu"}},
    }
    original = deepcopy(source)
    public = public_deployment_output(source)
    assert public["data"]["environment"] == source["data"]["environment"]
    assert (
        public["data"]["evaluation"]["context"]
        == source["data"]["evaluation"]["context"]
    )
    assert public["meta"] == source["meta"]
    assert public["data"]["reviewed_spec"]["env"] == {
        "HF_ENDPOINT": "https://mirror.example"
    }
    assert public["data"]["evaluation"]["request"]["model_specs"][0]["env"] == {
        "HF_ENDPOINT": "https://mirror.example"
    }
    assert source == original


def test_projection_error_keeps_the_configuration_projection_marker(tmp_path):
    from tests.unit.cli_runtime_support import RuntimeService
    from tests.unit.recovery_workflow_support import invoke, snapshot_for

    service = RuntimeService()
    service.model["env"] = {"HF_ENDPOINT": "https://mirror.example/private-path"}
    path = snapshot_for(service.client, tmp_path)
    original = path.read_bytes()
    code, result, _ = invoke(
        service.client,
        [
            "models",
            "snapshot",
            "show",
            "--snapshot-file",
            str(path),
            "--jq",
            ".data.missing",
        ],
    )
    assert code == 2
    assert result["meta"]["configuration_values_projected"] is True
    assert result["errors"][0]["details"]["operation_completed"] is True
    assert "private-path" not in str(result)
    assert path.read_bytes() == original


def test_jq_alternative_operator_across_fanout_stream_and_truthiness():
    payload = {
        "ok": True,
        "data": {
            "items": [
                {"meta": {"owner": "ops"}},
                {"meta": None},
                {},
            ],
            "mixed": [0, "", False, None, "ok"],
            "empty": [],
        },
        "errors": [],
        "meta": {},
    }
    assert project_response(
        payload, path='.data.items[] | (.meta?.owner? // "none")'
    ) == ["ops", "none", "none"]
    assert project_response(
        payload, path='.data.items | map(.meta?.owner? // "none")'
    ) == ["ops", "none", "none"]
    assert project_response(payload, path='.data.mixed[] // "fallback"') == [
        0,
        "",
        "fallback",
        "fallback",
        "ok",
    ]
    assert project_response(payload, path='.data.mixed[] | (. // "fallback")') == [
        0,
        "",
        "fallback",
        "fallback",
        "ok",
    ]
    assert project_response(payload, path='.data.empty[] // "fallback"') == "fallback"


def test_jq_select_keyword_splitting_handles_parens_tabs_newlines_and_identifiers():
    payload = {
        "ok": True,
        "data": {
            "items": [
                {"id": 1, "replicas": 2, "command": "android", "order": 1, "and": True},
                {"id": 2, "replicas": 1, "command": "other", "order": 2, "and": False},
            ]
        },
        "errors": [],
        "meta": {},
    }
    assert project_response(
        payload, path=".data.items[] | select((.id == 1)and(.replicas == 2)) | .id"
    ) == [1]
    assert project_response(
        payload, path=".data.items[] | select(.id == 1\nand .replicas == 2) | .id"
    ) == [1]
    assert project_response(
        payload, path=".data.items[] | select((.id == 1) and\t(.replicas == 2)) | .id"
    ) == [1]
    assert project_response(
        payload, path=".data.items[] | select((.id == 1)or(.replicas == 2)) | .id"
    ) == [1]
    assert project_response(
        payload,
        path='.data.items[] | select(.command == "android" and .order == 1 and .and == true) | .id',
    ) == [1]


def test_jq_alternative_with_parenthesized_pipes_streams_empty_and_false():
    payload = {
        "ok": True,
        "data": {
            "a": {"b": 1},
            "x": None,
            "items": [{"a": {"b": 1}}, {"a": {}}],
            "arrs": [{"a": [1, 2]}, {"a": []}],
            "owners": [{"meta": {"owner": "ops"}}, {"meta": None}, {}],
            "with_none": [None, "ok"],
            "left": [None, "ok"],
            "right": ["x", "y"],
        },
        "errors": [],
        "meta": {},
    }
    assert project_response(payload, path='(.data.a | .b) // "x"') == 1
    assert project_response(payload, path='(.data.items[] | .a.b?) // "missing"') == [
        1,
        "missing",
    ]
    assert project_response(payload, path="(.data.arrs[] | .a | length) // 0") == [2, 0]
    assert project_response(payload, path=".data.x // (.data.a | .b)") == 1
    assert project_response(payload, path='(.data.a | .b // "y") // "x"') == 1
    assert project_response(payload, path=".data.with_none[] // empty") == ["ok"]
    assert project_response(payload, path=".data.with_none[] | (. // empty)") == ["ok"]
    assert project_response(payload, path=".data.left[] // .data.right[]") == [
        "x",
        "y",
        "ok",
    ]
    assert project_response(
        {
            "ok": True,
            "data": {"items": [{"a": None, "b": ["x", "y"]}, {"a": "ok", "b": ["z"]}]},
        },
        path=".data.items[] | (.a // .b[])",
    ) == ["x", "y", "ok"]
    assert project_response(payload, path="null // (.data.with_none[] | empty)") == []
    assert (
        project_response(payload, path='(.data.with_none[] | empty) // "fallback"')
        == "fallback"
    )
    assert project_response(payload, path="null // false") is False
    assert project_response(payload, path='.data.owners[].meta?.owner? // "none"') == [
        "ops",
        "none",
        "none",
    ]


def test_jq_chained_fanout_pipes_and_outer_parenthesized_pipelines():
    payload = {
        "ok": True,
        "data": {
            "a": {"b": 1},
            "items": [
                {
                    "instances": [{"state": "running"}, {"state": "ready"}],
                    "a": None,
                    "b": "fallback1",
                },
                {"instances": [], "a": "ok2", "b": "fallback2"},
                {
                    "instances": [{"state": "stopped"}],
                    "a": None,
                    "b": "fallback3",
                },
            ],
        },
        "errors": [],
        "meta": {},
    }
    assert project_response(payload, path=".data.items[] | .instances[] | .state") == [
        "running",
        "ready",
        "stopped",
    ]
    assert project_response(
        payload, path="(.data.items[] | .instances[]) | .state"
    ) == ["running", "ready", "stopped"]
    assert project_response(payload, path=".data.items[].instances[].state") == [
        ["running", "ready"],
        [],
        ["stopped"],
    ]
    assert project_response(payload, path="(.data.a | .b) | .") == 1
    assert project_response(payload, path="(.data.a | .b)") == 1
    assert project_response(payload, path="(.data.items[] | .a // .b)") == [
        "fallback1",
        "ok2",
        "fallback3",
    ]


def test_project_deployment_response_preserves_clean_meta_provenance():
    from gpustack_ctl.output.projection import project_deployment_response

    clean_envelope = {
        "ok": True,
        "summary": "Benchmark completed for route clean-route.",
        "data": {
            "route": {"route_name": "clean-route"},
            "credential_source": "file",
            "credential_evidence": {"source": "file", "configured": True},
        },
        "errors": [],
        "warnings": [],
        "meta": {
            "command": "gpustackctl models benchmark",
            "output": "json",
            "environment": {
                "server_url": "https://gpu.example",
                "configuration_sources": {
                    "url": "environment:GPUSTACK_URL",
                    "api_key": "environment:GPUSTACK_API_KEY",
                },
            },
            "follow_up": {
                "version": 1,
                "target": {"route_name": "clean-route"},
                "authorization": "not_granted",
            },
        },
    }
    clean_out = project_deployment_response(clean_envelope)
    assert "configuration_values_projected" not in clean_out["meta"]
    assert clean_out["meta"]["follow_up"]["authorization"] == "not_granted"
    assert (
        clean_out["meta"]["environment"]["configuration_sources"]["api_key"]
        == "environment:GPUSTACK_API_KEY"
    )
    assert clean_out == clean_envelope

    tainted_meta_envelope = {
        "ok": True,
        "summary": "Benchmark completed.",
        "data": {"credential_source": "file"},
        "errors": [],
        "warnings": [],
        "meta": {
            "environment": {
                "server_url": "https://gpu.example",
                "configuration_sources": {
                    "url": "environment:GPUSTACK_URL",
                    "api_key": "environment:GPUSTACK_API_KEY",
                },
            },
            "follow_up": {
                "version": 1,
                "target": {"route_name": "rt API_KEY=meta_target_sec"},
                "authorization": "not_granted",
            },
        },
    }
    tainted_meta_out = project_deployment_response(tainted_meta_envelope)
    assert "meta_target_sec" not in str(tainted_meta_out)
    assert (
        tainted_meta_out["meta"]["follow_up"]["target"]["route_name"]
        == "rt API_KEY=[REDACTED]"
    )
    assert tainted_meta_out["meta"]["configuration_values_projected"] is True
    assert tainted_meta_out["meta"]["follow_up"]["authorization"] == "not_granted"
    assert (
        tainted_meta_out["meta"]["environment"]["configuration_sources"]["api_key"]
        == "environment:GPUSTACK_API_KEY"
    )

    tainted_data_envelope = {
        "ok": True,
        "summary": "Deploy planned.",
        "data": {
            "credential_source": "file",
            "api_key": "raw_data_secret",
            "reviewed_spec": {"env": {"HF_ENDPOINT": "https://mirror.example/private"}},
        },
        "errors": [],
        "warnings": [],
        "meta": {
            "environment": {
                "server_url": "https://gpu.example",
                "configuration_sources": {
                    "url": "environment:GPUSTACK_URL",
                    "api_key": "environment:GPUSTACK_API_KEY",
                },
            },
            "follow_up": {
                "version": 1,
                "target": {"route_name": "clean-route"},
                "authorization": "not_granted",
            },
        },
    }
    tainted_data_out = project_deployment_response(tainted_data_envelope)
    assert "raw_data_secret" not in str(tainted_data_out)
    assert "api_key" not in tainted_data_out["data"]
    assert tainted_data_out["data"]["credential_source"] == "file"
    assert tainted_data_out["data"]["reviewed_spec"]["env"] == {
        "HF_ENDPOINT": "https://mirror.example"
    }
    assert tainted_data_out["meta"]["configuration_values_projected"] is True
    assert tainted_data_out["meta"]["follow_up"]["authorization"] == "not_granted"
    assert (
        tainted_data_out["meta"]["environment"]["configuration_sources"]["api_key"]
        == "environment:GPUSTACK_API_KEY"
    )
