import json
from unittest.mock import Mock, patch

import pytest

from gpustack_ctl.core.errors import DependencyError, ValidationError
from gpustack_ctl.models.model_update_payload import (
    ModelUpdateRequest,
    validate_model_update_capabilities,
)
from tests.unit.test_model_update_payload import _openapi_document


@pytest.mark.parametrize(
    ("field", "value", "properties"),
    [
        (
            "extended_kv_cache",
            {"mode": "shared", "cache_service_id": 7},
            {
                "mode": {"enum": ["local", "shared"]},
                "cache_service_id": {"type": "integer"},
            },
        ),
        ("scaling_schedule", {"paused": True}, {"paused": {"type": "boolean"}}),
    ],
)
def test_nested_additions_require_server_declarations(field, value, properties):
    request = ModelUpdateRequest({field: value})
    adapter = Mock()
    adapter.get_openapi_json.return_value = _openapi_document(
        {field: {"type": "object", "properties": {}}}
    )
    with pytest.raises(DependencyError):
        validate_model_update_capabilities(adapter, request)
    adapter.get_openapi_json.return_value = _openapi_document(
        {
            field: {
                "anyOf": [
                    {"type": "object", "properties": properties},
                    {"type": "null"},
                ]
            }
        }
    )
    validate_model_update_capabilities(adapter, request)


@pytest.mark.parametrize("mode", ["local", None])
def test_enabled_local_cache_rejects_service_binding_before_network(mode):
    with pytest.raises(ValidationError) as error:
        ModelUpdateRequest(
            {
                "extended_kv_cache": {
                    "enabled": True,
                    "mode": mode,
                    "cache_service_id": 7,
                }
            }
        )
    assert error.value.details["field"] == "extended_kv_cache.cache_service_id"


def test_cli_rejects_contradictory_cache_before_client(capsys):
    from types import SimpleNamespace

    from gpustack_ctl.cli import main

    client_builder = Mock()
    context = SimpleNamespace(
        settings=None, pretty=False, client_builder=client_builder
    )
    with patch("gpustack_ctl.cli.create_context", return_value=context):
        code = main(
            [
                "models",
                "update",
                "--id",
                "10",
                "--yes",
                "--output",
                "json",
                "--extended-kv-cache-json",
                json.dumps(
                    {
                        "enabled": True,
                        "mode": "local",
                        "cache_service_id": 7,
                    }
                ),
            ]
        )
    assert code == 2
    client_builder.assert_not_called()
    payload = json.loads(capsys.readouterr().out)
    assert (
        payload["errors"][0]["details"]["field"] == "extended_kv_cache.cache_service_id"
    )


def test_disabled_local_cache_preserves_inactive_configuration():
    value = {"enabled": False, "mode": "local", "cache_service_id": 7}
    assert (
        ModelUpdateRequest({"extended_kv_cache": value}).all_values()[
            "extended_kv_cache"
        ]
        == value
    )


@pytest.mark.parametrize("mode", [[], {}, True, "other"])
def test_invalid_cache_mode_is_a_validation_error(mode):
    with pytest.raises(ValidationError):
        ModelUpdateRequest({"extended_kv_cache": {"mode": mode}})
