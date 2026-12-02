"""Public key commands validate intent and preserve single-request outcomes."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from tests.unit.cli_runtime_support import RuntimeService, http_cli

pytestmark = pytest.mark.slow


class Keys(RuntimeService):
    def __init__(self, *, value="fixture-one-time", expiry="valid", update_fault=None):
        super().__init__()
        self.value = value
        self.expiry = expiry
        self.update_fault = update_fault
        self.updated = False
        self.key = {
            "id": 501,
            "name": "short-key",
            "scope": ["inference"],
            "allowed_model_names": ["demo"],
            "description": "old",
            "owner_principal_id": 42,
        }

    def handler(self, request):
        path, method = request.url.path, request.method
        if path == "/v2/model-routes/7/access":
            self.calls.append(request)
            return httpx.Response(200, json={"items": []})
        if path == "/v2/api-keys":
            self.calls.append(request)
            if method == "POST":
                body = json.loads(request.content)
                now = datetime.now(UTC)
                expiry = (
                    now + timedelta(seconds=body.get("expires_in") or 300)
                ).isoformat()
                expiry = {
                    "missing": None,
                    "invalid": "invalid",
                    "past": (now - timedelta(seconds=10)).isoformat(),
                    "too_long": (now + timedelta(days=1)).isoformat(),
                    "too_short": (now + timedelta(seconds=30)).isoformat(),
                    "naive": now.replace(tzinfo=None).isoformat(),
                }.get(self.expiry, expiry)
                self.key.update(body, created_at=now.isoformat(), expires_at=expiry)
                return httpx.Response(200, json={**self.key, "value": self.value})
            if self.updated and self.update_fault == "readback_denied":
                return httpx.Response(403)
            return httpx.Response(
                200,
                json={"items": [self.key], "pagination": {"totalPage": 1, "total": 1}},
            )
        if path == "/v2/api-keys/501":
            self.calls.append(request)
            if method == "PUT":
                self.updated = True
                if self.update_fault == "rejected":
                    return httpx.Response(403)
                if self.update_fault != "ignored":
                    self.key.update(json.loads(request.content))
                return httpx.Response(
                    200,
                    json=self.key,
                    extensions={"drop_connection": self.update_fault == "lost"},
                )
            if method == "DELETE":
                return httpx.Response(204)
        return super().handler(request)


def creation(entry, expires=300):
    args = (
        [
            "api-keys",
            "create",
            "--name",
            "short-key",
            "--scope",
            "inference",
            "--allowed-model-name",
            "demo",
            "--yes",
        ]
        if entry == "api-keys"
        else ["access", "create", "--yes", "--route", "demo", "--key-name", "short-key"]
    )
    return [*args, "--expires-in", expires]


@pytest.mark.parametrize("entry", ["api-keys", "access"])
def test_negative_expiry_is_rejected_before_any_request(tmp_path, entry):
    with http_cli(tmp_path, Keys()) as (service, cli, _):
        result = cli(*creation(entry, -1), expected=2)
        assert not result["ok"]
        assert not service.wire_calls


@pytest.mark.parametrize("value", ["", "   ", 0, False, {}])
@pytest.mark.parametrize("entry", ["api-keys", "access"])
def test_unusable_secret_is_not_handed_out(tmp_path, entry, value):
    with http_cli(tmp_path, Keys(value=value)) as (service, cli, _):
        result = cli(*creation(entry), expected=2 if entry == "api-keys" else 1)
        assert not result["ok"]
        assert sum(r.method == "POST" for r in service.wire_calls) == 1
        if entry == "api-keys":
            assert result["data"]["id"] == 501
            assert result["data"]["raw_key_available"] is False
            assert not any(r.method == "DELETE" for r in service.wire_calls)


@pytest.mark.parametrize(
    "expiry", ["missing", "invalid", "past", "too_long", "too_short", "naive"]
)
@pytest.mark.parametrize("entry", ["api-keys", "access"])
def test_positive_expiry_needs_returned_deadline_evidence(tmp_path, entry, expiry):
    with http_cli(tmp_path, Keys(expiry=expiry)) as (service, cli, _):
        result = cli(*creation(entry), expected=2)
        assert result["errors"][0]["details"]["reason"] == "api_key_expiry_unverified"
        assert result["data"]["id"] == 501
        assert result["data"]["request_outcome"] == "succeeded"
        assert "fixture-one-time" not in json.dumps(result)
        assert [r.method for r in service.wire_calls if r.method != "GET"] == ["POST"]


@pytest.mark.parametrize("entry", ["api-keys", "access"])
@pytest.mark.parametrize("expires", [0, 300])
def test_explicit_zero_or_valid_finite_expiry_remains_supported(
    tmp_path, entry, expires
):
    with http_cli(tmp_path, Keys(expiry="missing" if expires == 0 else "valid")) as (
        service,
        cli,
        _,
    ):
        result = cli(*creation(entry, expires))
        assert result["ok"]
        assert sum(r.method == "POST" for r in service.wire_calls) == 1


@pytest.mark.parametrize("target", [["--id", "501"], ["501"]])
@pytest.mark.parametrize("name", ["renamed", "601"])
def test_unsupported_key_rename_is_rejected_without_request(tmp_path, target, name):
    with http_cli(tmp_path, Keys()) as (service, cli, _):
        result = cli("api-keys", "update", *target, "--name", name, "--yes", expected=2)
        assert result["errors"][0]["code"] == "argument_error"
        assert "--name" in result["summary"]
        assert not service.wire_calls


@pytest.mark.parametrize(
    "fault", [None, "ignored", "lost", "rejected", "readback_denied"]
)
def test_key_update_checks_every_requested_field_and_never_replays(tmp_path, fault):
    with http_cli(tmp_path, Keys(update_fault=fault)) as (service, cli, _):
        result = cli(
            "api-keys",
            "update",
            "--id",
            501,
            "--description",
            "new",
            "--scope",
            "management",
            "--allowed-model-name",
            "other",
            "--yes",
            expected=0 if fault is None else 4,
        )
        assert sum(r.method == "PUT" for r in service.wire_calls) == 1
        assert not any(r.method in {"POST", "DELETE"} for r in service.wire_calls)
        if fault is None:
            assert result["data"]["resource"]["description"] == "new"
            assert result["data"]["resource"]["scope"] == ["management"]
        else:
            assert result["data"]["request_outcome"] == (
                "unknown"
                if fault == "lost"
                else "failed"
                if fault == "rejected"
                else "succeeded"
            )
            assert result["data"]["id"] == 501
