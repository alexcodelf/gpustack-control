"""Creation never delivers unverified credentials or overstates failed cleanup."""

import json

import httpx
import pytest

from tests.unit.cli_runtime_support import http_cli
from tests.unit.test_strict_key_contract_cli import Keys, creation

pytestmark = pytest.mark.slow


class CreationFaults(Keys):
    def __init__(self, response_patch, *, cleanup="retained"):
        super().__init__()
        self.response_patch = response_patch
        self.cleanup = cleanup
        self.deleted = False

    def handler(self, request):
        path, method = request.url.path, request.method
        if path == "/v2/api-keys/501" and method == "DELETE":
            self.calls.append(request)
            self.deleted = True
            return httpx.Response(
                403 if self.cleanup == "rejected" else 204,
                extensions={"drop_connection": self.cleanup == "lost"},
            )
        if path == "/v2/api-keys" and method == "GET" and self.deleted:
            self.calls.append(request)
            if self.cleanup == "denied":
                return httpx.Response(403)
            items = [] if self.cleanup == "removed" else [self.key]
            if self.cleanup == "malformed":
                items = [{"id": "501"}]
            return httpx.Response(
                200,
                json={
                    "items": items,
                    "pagination": {"totalPage": 1, "total": len(items)},
                },
            )
        response = super().handler(request)
        if path == "/v2/api-keys" and method == "POST":
            if not isinstance(self.response_patch, dict):
                return httpx.Response(200, json=self.response_patch)
            body = response.json()
            body.update(self.response_patch)
            return httpx.Response(200, json=body)
        return response


@pytest.mark.parametrize(
    "patch",
    [
        {"scope": ["*"], "allowed_model_names": None},
        {"scope": None},
        {"scope": "inference"},
        {"allowed_model_names": ["other"]},
        {"allowed_model_names": ["demo", 7]},
        {"id": None},
        {"id": True},
        {"id": 0},
        {"id": -1},
        {"id": "501"},
        [],
    ],
)
def test_generic_creation_rejects_unverified_identity_or_restrictions(tmp_path, patch):
    with http_cli(tmp_path, CreationFaults(patch)) as (service, cli, _):
        result = cli(*creation("api-keys", 0), expected=2)
        assert not result["ok"]
        assert result["data"]["request_outcome"] == "succeeded"
        assert result["data"]["observation"]["status"] == "unverified"
        assert "fixture-one-time" not in json.dumps(result)
        assert [r.method for r in service.wire_calls if r.method != "GET"] == ["POST"]


@pytest.mark.parametrize(
    ("fault", "outcome", "visibility", "succeeded"),
    [
        ("retained", "succeeded", "visible", None),
        ("lost", "unknown", "unknown", None),
        ("rejected", "failed", "unknown", False),
        ("denied", "succeeded", "unknown", None),
        ("malformed", "succeeded", "unknown", None),
        ("removed", "succeeded", "not_visible", True),
    ],
)
def test_access_cleanup_reports_request_and_visibility_separately(
    tmp_path, fault, outcome, visibility, succeeded
):
    with http_cli(tmp_path, CreationFaults({"scope": ["*"]}, cleanup=fault)) as (
        service,
        cli,
        _,
    ):
        result = cli(*creation("access", 0), expected=1)
        details = result["errors"][0]["details"]
        cleanup = details["cleanup"]
        assert cleanup["request_outcome"] == outcome
        assert cleanup["succeeded"] is succeeded
        assert cleanup["verification"]["resource"] == visibility
        assert details.get("cleanup_required", False) is (succeeded is not True)
        assert "fixture-one-time" not in json.dumps(result)
        methods = [(r.method, r.url.path) for r in service.wire_calls]
        assert sum(method == "DELETE" for method, _ in methods) == 1
        assert sum(method == "POST" for method, _ in methods) == 1
        if fault in {"retained", "removed", "denied"}:
            assert methods[-1] == ("GET", "/v2/api-keys")


@pytest.mark.parametrize("key_id", [None, True, 0, -1, "501"])
def test_access_does_not_deliver_or_cleanup_an_unreliable_identity(tmp_path, key_id):
    with http_cli(tmp_path, CreationFaults({"id": key_id})) as (service, cli, _):
        result = cli(*creation("access", 0), expected=1)
        details = result["errors"][0]["details"]
        assert details["cleanup"]["attempted"] is False
        assert details["cleanup"]["request_outcome"] == "not_sent"
        assert details["cleanup_required"] is True
        assert "fixture-one-time" not in json.dumps(result)
        assert not any(r.method == "DELETE" for r in service.wire_calls)


@pytest.mark.parametrize("entry", ["api-keys", "access"])
def test_secret_without_identity_is_not_delivered(tmp_path, entry):
    service = CreationFaults({})
    original = service.handler

    def secret_only(request):
        response = original(request)
        if request.method == "POST" and request.url.path == "/v2/api-keys":
            return httpx.Response(200, json={"value": service.value})
        return response

    service.handler = secret_only
    with http_cli(tmp_path, service) as (service, cli, _):
        result = cli(*creation(entry, 0), expected=2 if entry == "api-keys" else 1)
        assert "fixture-one-time" not in json.dumps(result)
        assert [r.method for r in service.wire_calls if r.method != "GET"] == ["POST"]


@pytest.mark.parametrize("allowed", [None, []])
def test_explicit_unrestricted_response_matches_omitted_model_restriction(
    tmp_path, allowed
):
    with http_cli(tmp_path, CreationFaults({"allowed_model_names": allowed})) as (
        _,
        cli,
        _,
    ):
        result = cli(
            "api-keys",
            "create",
            "--name",
            "admin",
            "--scope",
            "management",
            "--expires-in",
            0,
            "--yes",
        )
        assert result["ok"]
        assert result["data"]["resource"]["value"] == "fixture-one-time"
