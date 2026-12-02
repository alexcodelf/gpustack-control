"""Exact key reads keep Server-enforced scope for admin cross-user updates."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from gpustack.routes.api_keys import _api_key_in_scope, _api_key_list_fields
from gpustack.schemas.principals import OrgRole

from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter
from gpustack_ctl.core.errors import ValidationError
from gpustack_ctl.resources.access_management import revoke_api_key
from gpustack_ctl.resources.api_key_management import create_key, delete_key, update_key
from tests.unit.control_http_support import invoke

pytestmark = pytest.mark.slow


def context(user_id: int, *, is_admin: bool, org_role: OrgRole | None = None):
    return SimpleNamespace(
        user=SimpleNamespace(id=user_id, is_admin=is_admin),
        current_principal_id=None if is_admin else user_id,
        org_role=org_role,
    )


class ScopedKeyService:
    def __init__(self, ctx, *, retain_on_delete: bool = False):
        self.ctx = ctx
        self.retain_on_delete = retain_on_delete
        self.calls: list[httpx.Request] = []
        self.keys = {
            501: {
                "id": 501,
                "name": "admin-own",
                "user_id": 1,
                "owner_principal_id": None,
                "scope": ["inference"],
                "allowed_model_names": ["demo"],
                "description": "own",
                "value": "private-own-secret",
            },
            502: {
                "id": 502,
                "name": "member-key",
                "user_id": 42,
                "owner_principal_id": 42,
                "scope": ["inference"],
                "allowed_model_names": ["team/demo"],
                "description": "old",
                "value": "private-member-secret",
            },
        }

    def public(self, key):
        return {field: value for field, value in key.items() if field != "value"}

    def handler(self, request):
        self.calls.append(request)
        path, method = request.url.path, request.method
        if path == "/v2/api-keys" and method == "GET":
            fields = _api_key_list_fields(self.ctx, request.url.params.get("user_id"))
            items = [
                dict(key)
                for key in self.keys.values()
                if all(key.get(field) == expected for field, expected in fields.items())
            ]
            per_page = int(request.url.params.get("perPage", 200))
            return httpx.Response(
                200,
                json={
                    "items": items,
                    "pagination": {
                        "page": 1,
                        "perPage": per_page,
                        "totalPage": 1,
                        "total": len(items),
                    },
                },
            )
        if path.startswith("/v2/api-keys/") and method == "PUT":
            key = self.keys.get(int(path.rsplit("/", 1)[-1]))
            if key is None or not _api_key_in_scope(SimpleNamespace(**key), self.ctx):
                return httpx.Response(404)
            key.update(json.loads(request.content))
            return httpx.Response(200, json=self.public(key))
        if path.startswith("/v2/api-keys/") and method == "DELETE":
            key_id = int(path.rsplit("/", 1)[-1])
            key = self.keys.get(key_id)
            if key is None or not _api_key_in_scope(SimpleNamespace(**key), self.ctx):
                return httpx.Response(404)
            if not self.retain_on_delete:
                self.keys.pop(key_id)
            return httpx.Response(204)
        return httpx.Response(404)


def test_admin_exact_read_and_update_reach_another_users_key():
    service = ScopedKeyService(context(1, is_admin=True))

    code, result = invoke(["api-keys", "get", "--id", "502"], service.handler)
    assert code == 0, result
    assert result["data"]["resource"]["id"] == 502
    assert "private-member-secret" not in str(result)

    code, result = invoke(
        [
            "api-keys",
            "update",
            "--id",
            "502",
            "--description",
            "shared",
            "--yes",
        ],
        service.handler,
    )
    assert code == 0, result
    assert result["data"]["resource"]["description"] == "shared"
    assert "private-member-secret" not in str(result)

    reads = [
        call
        for call in service.calls
        if call.method == "GET" and call.url.path == "/v2/api-keys"
    ]
    assert reads and all(call.url.params.get("user_id") == "*" for call in reads)
    assert any(call.method == "PUT" for call in service.calls)
    assert service.keys[502]["description"] == "shared"


def test_ordinary_key_list_keeps_default_scope_and_hides_other_users():
    service = ScopedKeyService(context(42, is_admin=False, org_role=OrgRole.MEMBER))

    code, result = invoke(["api-keys", "list"], service.handler)

    assert code == 0, result
    assert [item["id"] for item in result["data"]["items"]] == [502]
    assert "private-member-secret" not in str(result)
    assert service.calls[0].url.params.get("user_id") is None


def test_ordinary_exact_read_cannot_use_all_users_scope():
    service = ScopedKeyService(context(42, is_admin=False, org_role=OrgRole.MEMBER))

    code, result = invoke(["api-keys", "get", "--id", "501"], service.handler)

    assert code == 2
    assert result["errors"][0]["code"] == "validation_error"
    assert "private-own-secret" not in str(result)
    assert any(call.url.params.get("user_id") == "*" for call in service.calls)


def test_admin_delete_observes_all_users_and_detects_retained_cross_user_key():
    retained = ScopedKeyService(context(1, is_admin=True), retain_on_delete=True)
    code, result = invoke(
        ["api-keys", "delete", "--id", "502", "--yes"], retained.handler
    )
    assert code == 4, result
    assert result["data"]["verification"]["resource"] == "visible"
    reads = [
        call
        for call in retained.calls
        if call.method == "GET" and call.url.path == "/v2/api-keys"
    ]
    assert reads and all(call.url.params.get("user_id") == "*" for call in reads)

    removed = ScopedKeyService(context(1, is_admin=True), retain_on_delete=False)
    code, result = invoke(
        ["api-keys", "delete", "--id", "502", "--yes"], removed.handler
    )
    assert code == 0, result
    assert result["data"]["resource"]["deleted"] is True
    assert 502 not in removed.keys
    reads = [
        call
        for call in removed.calls
        if call.method == "GET" and call.url.path == "/v2/api-keys"
    ]
    assert reads and all(call.url.params.get("user_id") == "*" for call in reads)


def test_create_key_verifies_owner_principal_against_requested_organization():
    def run_create(returned_owner):
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "id": 509,
                    "name": body["name"],
                    "scope": body["scope"],
                    "allowed_model_names": body.get("allowed_model_names"),
                    "owner_principal_id": returned_owner,
                    "value": "secret-created-key",
                },
            )

        with httpx.Client(
            base_url="https://gpu.example",
            headers={"X-Organization-Id": "42"},
            transport=httpx.MockTransport(handler),
        ) as transport:
            adapter = GPUStackAdapter(
                SimpleNamespace(
                    http_client=SimpleNamespace(get_httpx_client=lambda: transport)
                )
            )
            return create_key(
                adapter,
                {
                    "name": "org-key",
                    "scope": ["inference"],
                    "allowed_model_names": ["team/demo"],
                },
                yes=True,
            )

    with pytest.raises(ValidationError) as caught:
        run_create(99)
    assert caught.value.details["reason"] == "api_key_organization_mismatch"
    assert "secret-created-key" not in json.dumps(caught.value.data)

    with pytest.raises(ValidationError) as caught_none:
        run_create(None)
    assert caught_none.value.details["reason"] == "api_key_organization_mismatch"

    created = run_create(42)
    assert created["id"] == 509
    assert created["value"] == "secret-created-key"


def test_update_key_allows_explicit_clearing_of_description_and_allowed_model_names():
    service = ScopedKeyService(context(1, is_admin=True))
    with httpx.Client(
        base_url="https://gpu.example",
        transport=httpx.MockTransport(service.handler),
    ) as transport:
        adapter = GPUStackAdapter(
            SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport)
            )
        )
        updated = update_key(
            adapter,
            502,
            {"description": None, "allowed_model_names": None},
            yes=True,
        )
        assert updated["description"] is None
        assert updated["allowed_model_names"] is None
        assert service.keys[502]["description"] is None
        assert service.keys[502]["allowed_model_names"] is None

        # Also accept [] on readback when clearing allowed_model_names=None.
        service.keys[501]["allowed_model_names"] = ["demo"]
        original_handler = service.handler

        def empty_list_handler(request: httpx.Request) -> httpx.Response:
            response = original_handler(request)
            if request.method == "PUT" and request.url.path == "/v2/api-keys/501":
                service.keys[501]["allowed_model_names"] = []
            return response

        with httpx.Client(
            base_url="https://gpu.example",
            transport=httpx.MockTransport(empty_list_handler),
        ) as transport2:
            adapter2 = GPUStackAdapter(
                SimpleNamespace(
                    http_client=SimpleNamespace(get_httpx_client=lambda: transport2)
                )
            )
            cleared = update_key(adapter2, 501, {"allowed_model_names": None}, yes=True)
            assert cleared["allowed_model_names"] == []

        for invalid in ({"scope": None}, {"scope": []}, {"allowed_model_names": []}):
            with pytest.raises(ValidationError):
                update_key(adapter, 502, invalid, yes=True)


@pytest.mark.parametrize("action", ["update", "delete", "revoke"])
@pytest.mark.parametrize("owner", [42, None, True, "9", "MISSING"])
def test_key_mutations_refuse_owner_mismatch_under_requested_organization(
    action, owner
):
    service = ScopedKeyService(context(1, is_admin=True))
    if owner == "MISSING":
        service.keys.pop(502)
    else:
        service.keys[502]["owner_principal_id"] = owner
    with httpx.Client(
        base_url="https://gpu.example",
        headers={"X-Organization-Id": "9"},
        transport=httpx.MockTransport(service.handler),
    ) as transport:
        adapter = GPUStackAdapter(
            SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport)
            )
        )
        with pytest.raises(ValidationError) as caught:
            if action == "update":
                update_key(adapter, 502, {"description": "changed"}, yes=True)
            elif action == "delete":
                delete_key(adapter, 502, yes=True)
            else:
                revoke_api_key(adapter, api_key_id=502)
    assert caught.value.details["request_outcome"] == "not_sent"
    expected_reason = (
        "api_key_not_found"
        if owner == "MISSING"
        else "organization_mismatch"
        if owner == 42
        else "organization_scope_unverified"
    )
    assert caught.value.details["reason"] == expected_reason
    assert all(call.method == "GET" for call in service.calls)


@pytest.mark.parametrize("action", ["update", "delete", "revoke"])
def test_key_mutations_succeed_when_owner_matches_requested_organization(action):
    service = ScopedKeyService(context(1, is_admin=True))
    with httpx.Client(
        base_url="https://gpu.example",
        headers={"X-Organization-Id": "42"},
        transport=httpx.MockTransport(service.handler),
    ) as transport:
        adapter = GPUStackAdapter(
            SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: transport)
            )
        )
        if action == "update":
            updated = update_key(adapter, 502, {"description": "scoped-ok"}, yes=True)
            assert updated["description"] == "scoped-ok"
            assert sum(call.method == "PUT" for call in service.calls) == 1
        elif action == "delete":
            deleted = delete_key(adapter, 502, yes=True)
            assert deleted["deleted"] is True
            assert sum(call.method == "DELETE" for call in service.calls) == 1
        else:
            revoked, _ = revoke_api_key(adapter, api_key_id=502)
            assert revoked["revoked"] is True
            assert sum(call.method == "DELETE" for call in service.calls) == 1
