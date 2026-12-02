from copy import deepcopy
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.core.errors import DependencyError, ValidationError
from gpustack_ctl.models.model_management import ModelSelector, update_model
from gpustack_ctl.models.model_update_payload import (
    ModelUpdateRequest,
    validate_model_update_patch,
)
from gpustack_ctl.resources.capability_management import discover_capabilities
from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.test_capabilities import CapabilityClient
from tests.unit.test_model_management import FakeClient, _model
from tests.unit.test_model_update_payload import _openapi_document

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    ("schema", "value"),
    [
        ({"type": "integer"}, "2"),
        ({"type": "integer"}, True),
        ({"type": "number"}, False),
        ({"type": "boolean"}, 1),
        ({"type": "string"}, None),
        ({"type": "string", "enum": ["fast", "slow"]}, "other"),
        ({"type": "integer", "minimum": 1, "maximum": 4}, 0),
        ({"type": "integer", "minimum": 1, "maximum": 4}, 5),
        ({"type": "number", "minimum": 1, "exclusiveMinimum": True}, 1),
        ({"type": "number", "maximum": 4, "exclusiveMaximum": True}, 4),
        ({"type": "number", "multipleOf": 2}, 3),
        ({"type": "string", "minLength": 2}, "a"),
        ({"type": "string", "maxLength": 2}, "abc"),
        ({"type": "string", "pattern": "^gpu[0-9]+$"}, "cpu0"),
        ({"type": "array", "items": {"type": "integer"}}, ["2"]),
        ({"type": "array", "minItems": 1}, []),
        ({"type": "array", "uniqueItems": True}, [1, 1]),
        ({"type": "object", "required": ["count"]}, {}),
        ({"type": "object", "additionalProperties": False}, {"extra": 1}),
        ({"type": "object", "additionalProperties": {"type": "string"}}, {"a": 2}),
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "2"),
        ({"oneOf": [{"type": "number"}, {"type": "integer"}]}, 2),
        ({"allOf": [{"type": "integer"}, {"minimum": 2}]}, 1),
        (
            {"type": "object", "properties": {"status": {"readOnly": True}}},
            {"status": "ready"},
        ),
    ],
)
def test_invalid_patch_value_stops_before_model_lookup_or_write(schema, value):
    client = FakeClient(models=[_model()])
    document = _openapi_document({"future_setting": schema})
    with (
        patch(
            "gpustack_ctl.clients.gpustack_adapter.GPUStackAdapter.get_openapi_json",
            return_value=document,
        ),
        patch("gpustack_ctl.models.model_management.resolve_model_selector") as lookup,
        pytest.raises(ValidationError) as error,
    ):
        update_model(
            client,
            selector=ModelSelector(model_id=1),
            request=ModelUpdateRequest(patch={"future_setting": value}),
        )
    assert error.value.details["fields"] == ["future_setting"]
    assert error.value.details["reason"] == "schema_value_invalid"
    lookup.assert_not_called()
    assert client.models.last_update_payload is None


@pytest.mark.parametrize(
    ("schema", "value"),
    [
        ({"type": "integer", "minimum": 1}, 2),
        ({"type": "number"}, 2.5),
        ({"type": "boolean"}, True),
        ({"type": "string", "enum": ["fast", "slow"]}, "fast"),
        ({"type": "string", "nullable": True}, None),
        ({"type": ["string", "null"]}, None),
        ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, None),
        ({"oneOf": [{"type": "string"}, {"type": "integer"}]}, "2"),
        ({"type": "array", "items": {"type": "integer"}}, [1, 2]),
        (
            {
                "type": "object",
                "properties": {"count": {"type": "integer", "default": 5}},
            },
            {},
        ),
        ({"type": "number", "minimum": 1, "exclusiveMinimum": False}, 1),
        ({"type": "number", "exclusiveMinimum": 1}, 2),
    ],
)
def test_valid_patch_preserves_values_without_coercion_or_defaults(schema, value):
    document = _openapi_document({"future_setting": schema})
    original = deepcopy(document)
    result = validate_model_update_patch(
        {"future_setting": value}, openapi_document=document, require_openapi=True
    )
    assert result == {"future_setting": value}
    assert document == original


@pytest.mark.parametrize(
    "reference",
    [
        "https://untrusted.invalid/schema",
        "#/components/schemas/Missing",
        "#/components/schemas/Loop",
    ],
)
def test_unresolved_or_cyclic_schema_references_block_the_update(reference):
    document = _openapi_document({"future_setting": {"$ref": reference}})
    document["components"] = {
        "schemas": {"Loop": {"$ref": "#/components/schemas/Loop"}}
    }
    with pytest.raises(DependencyError) as error:
        validate_model_update_patch(
            {"future_setting": 2}, openapi_document=document, require_openapi=True
        )
    assert error.value.details["reason"] == "schema_unavailable"


def test_nested_local_reference_enforces_required_property_and_type():
    document = _openapi_document(
        {"future_setting": {"$ref": "#/components/schemas/Settings"}}
    )
    document["components"] = {
        "schemas": {
            "Settings": {
                "type": "object",
                "required": ["count"],
                "properties": {"count": {"type": "integer"}},
            }
        }
    }
    for value in ({}, {"count": "secret-value"}):
        with pytest.raises(ValidationError) as error:
            validate_model_update_patch(
                {"future_setting": value},
                openapi_document=document,
                require_openapi=True,
            )
        assert "secret-value" not in str(error.value)
        assert "secret-value" not in str(error.value.details)
    assert validate_model_update_patch(
        {"future_setting": {"count": 2}},
        openapi_document=document,
        require_openapi=True,
    ) == {"future_setting": {"count": 2}}


def test_allof_property_constraints_are_intersected():
    document = _openapi_document({})
    document["paths"]["/v2/models/{id}"]["put"]["requestBody"]["content"][
        "application/json"
    ]["schema"] = {
        "allOf": [
            {"properties": {"future_setting": {"type": "integer", "minimum": 2}}},
            {"properties": {"future_setting": {"maximum": 4}}},
        ]
    }
    for value in (1, 5, "3"):
        with pytest.raises(ValidationError):
            validate_model_update_patch(
                {"future_setting": value},
                openapi_document=document,
                require_openapi=True,
            )
    assert (
        validate_model_update_patch(
            {"future_setting": 3}, openapi_document=document, require_openapi=True
        )["future_setting"]
        == 3
    )


def test_capabilities_exposes_request_fields_without_promoting_response_fields():
    document = _openapi_document(
        {
            "future_setting": {"type": "integer", "minimum": 1},
            "backend_version": {"type": "string"},
        }
    )
    document["components"] = {
        "schemas": {
            "ModelPublic": {"properties": {"response_only": {"type": "string"}}}
        }
    }
    result = discover_capabilities(CapabilityClient(openapi=document))
    fields = result["environment"]["capabilities"]["server"]["model_update_fields"]
    assert fields["status"] == "supported"
    assert fields["details"]["path"] == "/v2/models/{id}"
    entries = {field["name"]: field for field in fields["details"]["fields"]}
    assert "response_only" not in entries
    assert entries["future_setting"]["schema"] == {"type": "integer", "minimum": 1}
    assert entries["future_setting"]["cli_flag"] is None
    assert entries["future_setting"]["patch"] is True
    assert entries["backend_version"]["cli_flag"] == "--backend-version"
    assert result["write_probe"]["performed"] is False


def test_capabilities_reports_missing_request_schema_as_unknown():
    result = discover_capabilities(
        CapabilityClient(
            openapi={
                "components": {
                    "schemas": {
                        "ModelUpdate": {
                            "properties": {"future_setting": {"type": "integer"}}
                        }
                    }
                }
            }
        )
    )
    assert (
        result["environment"]["capabilities"]["server"]["model_update_fields"]["status"]
        == "unknown"
    )


def test_capabilities_resolves_fields_and_omits_defaults_and_response_examples():
    document = _openapi_document(
        {
            "future_setting": {"$ref": "#/components/schemas/Count"},
            "id": {"type": "integer"},
            "observed": {"type": "string", "readOnly": True},
        }
    )
    document["components"] = {
        "schemas": {
            "Count": {
                "type": "integer",
                "default": "private-default",
                "examples": ["private-example"],
            }
        }
    }
    result = discover_capabilities(CapabilityClient(openapi=document))
    entries = result["environment"]["capabilities"]["server"]["model_update_fields"][
        "details"
    ]
    fields = {field["name"]: field for field in entries["fields"]}
    assert fields["future_setting"]["schema"] == {"type": "integer"}
    assert fields["id"]["patch"] is False
    assert fields["observed"]["patch"] is False
    assert entries["write_permission"] == entries["runtime"] == "unknown"
    assert "private-default" not in str(result)
    assert "private-example" not in str(result)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "invalid"},
        {"$schema": "https://example.invalid/dialect", "type": "integer"},
        {"type": "string", "pattern": "["},
    ],
)
def test_invalid_field_schema_is_a_dependency_error(schema):
    document = _openapi_document({"future_setting": schema})
    with pytest.raises(DependencyError) as error:
        validate_model_update_patch(
            {"future_setting": 2}, openapi_document=document, require_openapi=True
        )
    assert error.value.details["reason"] == "schema_unavailable"


def test_request_body_ref_and_escaped_schema_name_are_supported():
    document = _openapi_document({})
    operation = document["paths"]["/v2/models/{id}"]["put"]
    operation["requestBody"] = {"$ref": "#/components/requestBodies/Update"}
    document["components"] = {
        "requestBodies": {
            "Update": {
                "content": {
                    "application/json": {
                        "schema": {"$ref": "#/components/schemas/Model~1Update~0"}
                    }
                }
            }
        },
        "schemas": {
            "Model/Update~": {"properties": {"future_setting": {"type": "integer"}}}
        },
    }
    assert (
        validate_model_update_patch(
            {"future_setting": 2}, openapi_document=document, require_openapi=True
        )["future_setting"]
        == 2
    )


def test_self_referencing_request_schema_is_bounded():
    document = _openapi_document({})
    document["paths"]["/v2/models/{id}"]["put"]["requestBody"]["content"][
        "application/json"
    ]["schema"] = {"$ref": "#/components/schemas/Loop"}
    document["components"] = {
        "schemas": {"Loop": {"allOf": [{"$ref": "#/components/schemas/Loop"}]}}
    }
    with pytest.raises(DependencyError):
        validate_model_update_patch(
            {"future_setting": 2}, openapi_document=document, require_openapi=True
        )


@pytest.mark.parametrize("base_path", ["", "/gpu"])
def test_cli_discovers_validates_and_reads_back_patch_fields(
    tmp_path, base_path, monkeypatch
):
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path}/unused-docker.sock")

    class SchemaService(RuntimeService):
        def handler(self, request):
            if request.url.path == "/openapi.json":
                self.calls.append(request)
                return httpx.Response(
                    200,
                    json=_openapi_document(
                        {"future_setting": {"type": "integer", "minimum": 1}}
                    ),
                )
            if request.url.path in {
                "/v2/clusters",
                "/v2/workers",
                "/v2/inference-backends",
                "/v2/model-files",
                "/v2/api-keys",
            }:
                self.calls.append(request)
                return httpx.Response(
                    200,
                    json={
                        "items": [],
                        "pagination": {
                            "page": 1,
                            "perPage": 100,
                            "total": 0,
                            "totalPage": 0,
                        },
                    },
                )
            if request.url.path == "/v2/models":
                self.calls.append(request)
                return httpx.Response(
                    200,
                    json={
                        "items": [self.model],
                        "pagination": {
                            "page": 1,
                            "perPage": 100,
                            "total": 1,
                            "totalPage": 1,
                        },
                    },
                )
            return super().handler(request)

    service = SchemaService()
    with http_cli(tmp_path, service, base_path=base_path) as (_, cli, _):
        observed = cli("capabilities")
        fields = observed["data"]["environment"]["capabilities"]["server"][
            "model_update_fields"
        ]
        assert fields["status"] == "supported"
        service.wire_calls.clear()
        rejected = cli(
            "models",
            "update",
            "--id",
            "10",
            "--yes",
            "--patch-json",
            '{"future_setting":"private-value"}',
            expected=2,
        )
        assert rejected["errors"][0]["details"]["reason"] == "schema_value_invalid"
        assert "private-value" not in str(rejected)
        assert all(request.method == "GET" for request in service.wire_calls)
        assert len(service.wire_calls) == 1
        patch_file = tmp_path / "patch.json"
        patch_file.write_text('{"future_setting":2}')
        patch_file.chmod(0o600)
        applied = cli(
            "models", "update", "--id", "10", "--yes", "--patch-file", patch_file
        )
        assert applied["data"]["model_after"]["future_setting"] == 2
        assert (
            len([request for request in service.wire_calls if request.method == "PUT"])
            == 1
        )
