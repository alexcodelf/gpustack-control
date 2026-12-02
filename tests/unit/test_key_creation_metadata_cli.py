"""An unusable key response still carries the creation facts already received."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from tests.unit.cli_runtime_support import RuntimeService, http_cli

pytestmark = pytest.mark.slow


class KeyResponseService(RuntimeService):
    def __init__(self, response):
        super().__init__()
        self.response = response
        self.created = []

    def handler(self, request):
        if request.method == "POST" and request.url.path == "/v2/api-keys":
            self.calls.append(request)
            self.created.append(json.loads(request.content))
            return httpx.Response(200, json=self.response)
        return super().handler(request)


def create_args():
    return [
        "api-keys",
        "create",
        "--name",
        "requested-key",
        "--scope",
        "inference",
        "--allowed-model-name",
        "team/demo",
        "--expires-in",
        300,
        "--yes",
    ]


@pytest.mark.parametrize("secret_field", ["missing", "null"])
def test_known_key_metadata_survives_unavailable_secret(tmp_path, secret_field):
    response = {
        "id": 501,
        "name": "observed-key",
        "scope": ["inference"],
        "allowed_model_names": ["team/demo"],
        "owner_principal_id": 42,
        "created_at": "2026-09-21T11:00:00Z",
        "expires_at": "2026-09-21T12:00:00Z",
        "description": "private-description-not-for-error-output",
        "hashed_key": "private-hash-not-for-error-output",
        "token": "private-token-not-for-error-output",
        "extra": {"value": "private-nested-value-not-for-error-output"},
    }
    if secret_field == "null":
        response["value"] = None
    with http_cli(tmp_path, KeyResponseService(response)) as (service, cli, _):
        result = cli(*create_args(), expected=2)
        assert result["errors"][0]["code"] == "validation_error"
        assert result["errors"][0]["details"]["reason"] == "api_key_secret_unavailable"
        report = result["data"]
        assert report["id"] == 501
        assert report["resource"] == "api-keys"
        assert report["phase"] == "response_validation"
        assert report["request_outcome"] == "succeeded"
        assert report["raw_key_available"] is False
        assert report["metadata"] == {
            k: response[k]
            for k in (
                "id",
                "name",
                "scope",
                "allowed_model_names",
                "owner_principal_id",
                "created_at",
                "expires_at",
            )
        }
        assert (
            report["recovery_command"]
            == "gpustackctl api-keys get --id 501 --output json"
        )
        assert "private-" not in json.dumps(result)
        assert len(service.created) == 1
        assert service.created[0]["name"] == "requested-key"
        assert [r.method for r in service.wire_calls] == ["POST"]


@pytest.mark.parametrize("identifier", [None, True, -1, "not-an-id"])
def test_missing_secret_never_invents_a_key_identifier(tmp_path, identifier):
    response = {"id": identifier, "name": "observed-key", "scope": ["inference"]}
    with http_cli(tmp_path, KeyResponseService(response)) as (service, cli, _):
        report = cli(*create_args(), expected=2)["data"]
        assert report["id"] is None
        assert report["metadata"]["id"] is None
        assert report["request_outcome"] == "succeeded"
        assert report["recovery_command"] == "gpustackctl api-keys list --output json"
        assert [r.method for r in service.wire_calls] == ["POST"]


def test_successful_one_time_key_response_is_unchanged(tmp_path):
    response = {
        "id": 501,
        "name": "requested-key",
        "scope": ["inference"],
        "allowed_model_names": ["team/demo"],
        "value": "one-time-fixture-secret",
        "expires_at": (datetime.now(UTC) + timedelta(seconds=300)).isoformat(),
    }
    with http_cli(tmp_path, KeyResponseService(response)) as (service, cli, _):
        result = cli(*create_args())
        assert result["data"]["resource"] == response
        assert [r.method for r in service.wire_calls] == ["POST"]
