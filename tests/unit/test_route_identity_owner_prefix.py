from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter
from gpustack_ctl.core.errors import ValidationError
from gpustack_ctl.resources.route_identity import (
    _infer_effective_name_from_owner,
    resolve_route_identity,
)

DETAIL_NAMES = {11: "orga", 12: "orgb"}


def _handler(items, details, owners, my_orgs=None, org_status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v2/users/me/organizations":
            if my_orgs is None:
                return httpx.Response(404, json={"detail": "not found"})
            return httpx.Response(200, json=my_orgs)
        for owner_id, org_name in owners.items():
            if path.endswith(f"/organizations/{owner_id}"):
                if org_status != 200:
                    return httpx.Response(org_status, json={"detail": "forbidden"})
                return httpx.Response(200, json={"id": owner_id, "name": org_name})
            if path.endswith(f"/users/{owner_id}"):
                return httpx.Response(
                    200,
                    json={"id": owner_id, "username": org_name},
                )
        for tail, body in details.items():
            if path.endswith(tail):
                return httpx.Response(200, json=body)
        if path.startswith(("/v2/my-models/", "/v2/organizations/", "/v2/users/")):
            return httpx.Response(404, json={"detail": "not found"})
        return httpx.Response(
            200,
            json={
                "items": items,
                "pagination": {
                    "page": 1,
                    "perPage": 200,
                    "total": len(items),
                    "totalPage": 1,
                },
            },
        )

    return handler


_DETAILS = {
    "/v2/my-models/1": {
        "id": 1,
        "name": "orga/x",
        "owner_principal_id": 11,
    },
    "/v2/my-models/2": {
        "id": 2,
        "name": "orgb/x",
        "owner_principal_id": 12,
    },
}


def _adapter(items, details=None, owners=None, *, my_orgs=None, org_status=200):
    transport = httpx.Client(
        transport=httpx.MockTransport(
            _handler(
                items,
                _DETAILS if details is None else details,
                DETAIL_NAMES if owners is None else owners,
                my_orgs=my_orgs,
                org_status=org_status,
            )
        ),
        base_url="https://gpu.example",
    )
    return GPUStackAdapter(
        SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: transport))
    )


def _route(route_id: int, owner: int):
    return {
        "id": route_id,
        "name": "x",
        "owner_principal_id": owner,
        "effective_name": None,
        "access_policy": None,
        "ready_targets": 1,
        "targets": 1,
    }


def test_owner_prefix_request_resolves_across_same_name_routes():
    adapter = _adapter([_route(1, 11), _route(2, 12)])
    identity, warnings = resolve_route_identity(
        adapter, "orga/x", require_effective_name=True
    )
    assert identity["id"] == 1
    assert identity["effective_name"] == "orga/x"
    assert identity["identity_verified"] is True
    assert warnings == []


def test_bare_name_multi_match_lists_actionable_candidates():
    adapter = _adapter([_route(1, 11), _route(2, 12)])
    with pytest.raises(ValidationError) as caught:
        resolve_route_identity(adapter, "x", require_effective_name=True)
    candidates = caught.value.details["candidate_routes"]
    assert [candidate["effective_name"] for candidate in candidates] == [
        "orga/x",
        "orgb/x",
    ]


def test_bare_name_cross_org_match_reports_actionable_identity_evidence():
    adapter = _adapter([_route(2, 12)])
    identity, warnings = resolve_route_identity(
        adapter, "x", require_effective_name=True
    )
    assert identity["id"] == 2
    assert identity["effective_name"] == "orgb/x"
    assert identity["identity_verified"] is True
    assert identity["effective_name_source"] == "my_model_name"
    assert warnings == []


def test_unresolvable_prefix_request_still_rejects_with_route_ids():
    adapter = _adapter([_route(1, 11), _route(2, 12)])
    with pytest.raises(ValidationError) as caught:
        resolve_route_identity(adapter, "orgc/x", require_effective_name=True)
    assert caught.value.details["route_ids"] == [1, 2]


def test_single_suffix_match_without_effective_name_evidence_is_rejected():
    calls = []
    adapter = _adapter([_route(3, 13)], details={}, owners={})
    get_json = adapter.get_json

    def tracked(path, **kwargs):
        calls.append(path)
        return get_json(path, **kwargs)

    adapter.get_json = tracked
    with pytest.raises(ValidationError) as caught:
        resolve_route_identity(adapter, "orga/x", require_effective_name=True)
    assert caught.value.details["route_ids"] == [3]
    assert caught.value.details["candidate_routes"] == [
        {"route_id": 3, "effective_name": None}
    ]
    assert all("/users/" not in path for path in calls)


def test_qualified_name_accepts_verified_organization_owner():
    adapter = _adapter([_route(3, 13)], details={}, owners={13: "orga"})
    identity, warnings = resolve_route_identity(
        adapter, "orga/x", require_effective_name=True
    )
    assert identity["id"] == 3
    assert identity["effective_name"] == "orga/x"
    assert identity["effective_name_source"] == "owner_principal_organization"
    assert identity["identity_verified"] is True
    assert warnings == []


def test_route_effective_name_mismatch_is_not_overridden_by_owner_lookup():
    route = {**_route(3, 13), "effective_name": "orgb/x"}
    calls = []
    adapter = _adapter([route], details={}, owners={13: "orga"})
    get_json = adapter.get_json

    def tracked(path, **kwargs):
        calls.append(path)
        return get_json(path, **kwargs)

    adapter.get_json = tracked
    with pytest.raises(ValidationError) as caught:
        resolve_route_identity(adapter, "orga/x", require_effective_name=True)
    assert caught.value.details["route_ids"] == [3]
    assert not any(
        "/my-models/" in path or "/organizations/" in path or "/users/" in path
        for path in calls
    )


def test_consumption_view_mismatch_is_not_overridden_by_owner_lookup():
    calls = []
    visible = {"id": 3, "name": "orgb/x", "owner_principal_id": 13}
    adapter = _adapter(
        [_route(3, 13)], details={"/v2/my-models/3": visible}, owners={13: "orga"}
    )
    get_json = adapter.get_json

    def tracked(path, **kwargs):
        calls.append(path)
        return get_json(path, **kwargs)

    adapter.get_json = tracked
    with pytest.raises(ValidationError) as caught:
        resolve_route_identity(adapter, "orga/x", require_effective_name=True)
    assert caught.value.details["reason"] == "effective_route_name_mismatch"
    assert [path for path in calls if not path.startswith("/v2/model-routes")] == [
        "/v2/my-models/3"
    ]


def test_multiple_qualified_matches_keep_candidate_names_and_ids():
    routes = [
        {**_route(1, 11), "effective_name": "orga/x"},
        {**_route(2, 12), "effective_name": "orga/x"},
    ]
    with pytest.raises(ValidationError) as caught:
        resolve_route_identity(_adapter(routes), "orga/x", require_effective_name=True)
    assert caught.value.details["route_ids"] == [1, 2]
    assert [c["effective_name"] for c in caught.value.details["candidate_routes"]] == [
        "orga/x",
        "orga/x",
    ]


def test_exact_slash_route_name_is_not_discarded_or_requeried():
    requests = []
    route = {
        "id": 7,
        "name": "legacy/x",
        "owner_principal_id": None,
        "effective_name": "legacy/x",
        "access_policy": None,
        "ready_targets": 1,
        "targets": 1,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.url.path, dict(request.url.params)))
        items = [route] if request.url.params.get("name") == "legacy/x" else []
        return httpx.Response(
            200,
            json={
                "items": items,
                "pagination": {
                    "page": 1,
                    "perPage": 200,
                    "total": len(items),
                    "totalPage": 1,
                },
            },
        )

    transport = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://gpu.example"
    )
    adapter = GPUStackAdapter(
        SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: transport))
    )
    identity, warnings = resolve_route_identity(
        adapter, "legacy/x", require_effective_name=True
    )
    assert identity["id"] == 7
    assert identity["effective_name"] == "legacy/x"
    assert warnings == []
    route_lookups = [
        params["name"] for path, params in requests if path == "/v2/model-routes"
    ]
    assert route_lookups == ["legacy/x"]


def test_non_admin_org_owner_resolves_via_me_organizations_without_admin_org_lookup():
    my_orgs = [
        {
            "organization": {
                "id": 21,
                "name": "alice",
                "is_personal": True,
                "is_platform": False,
            },
            "role": "owner",
        },
        {
            "organization": {
                "id": 13,
                "name": "orga",
                "is_personal": False,
                "is_platform": False,
            },
            "role": "owner",
        },
        {
            "organization": {
                "id": 1,
                "name": "default",
                "is_personal": False,
                "is_platform": True,
            },
            "role": "member",
        },
    ]
    adapter = _adapter(
        [_route(3, 13)],
        details={},
        owners={13: "orga"},
        my_orgs=my_orgs,
        org_status=403,
    )
    identity, warnings = resolve_route_identity(
        adapter, "orga/x", require_effective_name=True
    )
    assert identity["id"] == 3
    assert identity["effective_name"] == "orga/x"
    assert identity["effective_name_source"] == "owner_principal_organization"
    assert warnings == []

    personal_adapter = _adapter(
        [_route(4, 21)],
        details={},
        owners={},
        my_orgs=my_orgs,
        org_status=403,
    )
    personal_identity, personal_warnings = resolve_route_identity(
        personal_adapter, "x", require_effective_name=True
    )
    assert personal_identity["id"] == 4
    assert personal_identity["effective_name"] == "x"
    assert personal_identity["effective_name_source"] == "personal_principal_owner"
    assert personal_warnings == []

    platform_adapter = _adapter(
        [_route(5, 1)],
        details={},
        owners={},
        my_orgs=my_orgs,
        org_status=403,
    )
    platform_identity, platform_warnings = resolve_route_identity(
        platform_adapter, "x", require_effective_name=True
    )
    assert platform_identity["id"] == 5
    assert platform_identity["effective_name"] == "x"
    assert (
        platform_identity["effective_name_source"] == "platform_principal_organization"
    )
    assert platform_warnings == []


def test_user_owned_route_never_calls_admin_users_endpoint_or_fabricates_prefix():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        if request.url.path == "/v2/model-routes":
            return httpx.Response(
                200,
                json={
                    "items": [_route(8, 99)],
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        if request.url.path == "/v2/users/99":
            return httpx.Response(200, json={"id": 99, "username": "alice"})
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://gpu.example"
    )
    adapter = GPUStackAdapter(
        SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: transport))
    )
    identity, warnings = resolve_route_identity(
        adapter, "x", require_effective_name=True
    )
    assert identity["effective_name"] is None
    assert identity["identity_verified"] is False
    assert warnings[0]["code"] == "effective_route_name_unverified"
    assert "/v2/users/99" not in requests


def test_sdk_only_client_without_http_client_handles_ambiguous_and_unverified_routes():
    def make_sdk_client(items):
        return SimpleNamespace(
            model_routes=SimpleNamespace(
                list=lambda params=None: {
                    "items": items,
                    "pagination": {
                        "page": 1,
                        "perPage": 200,
                        "total": len(items),
                        "totalPage": 1,
                    },
                }
            )
        )

    ambiguous_client = make_sdk_client([_route(1, 11), _route(2, 12)])
    with pytest.raises(ValidationError) as caught:
        resolve_route_identity(ambiguous_client, "x", require_effective_name=True)
    assert caught.value.details["route_ids"] == [1, 2]
    assert caught.value.details["candidate_routes"] == [
        {"route_id": 1, "effective_name": None},
        {"route_id": 2, "effective_name": None},
    ]

    single_client = make_sdk_client([_route(1, 11)])
    identity, warnings = resolve_route_identity(
        single_client, "x", require_effective_name=True
    )
    assert identity["id"] == 1
    assert identity["effective_name"] is None
    assert identity["identity_verified"] is False
    assert warnings[0]["code"] == "effective_route_name_unverified"


def test_owner_inference_falls_back_to_get_json_when_adapter_lacks_request():
    stub = SimpleNamespace(
        get_json=lambda path: (
            {"id": 13, "name": "orga"} if path == "/v2/organizations/13" else None
        )
    )
    name, source = _infer_effective_name_from_owner(
        stub, route_name="x", owner_principal_id=13
    )
    assert name == "orga/x"
    assert source == "owner_principal_organization"


def test_bare_name_multi_match_uses_consumption_view_when_org_lookup_forbidden():
    adapter = _adapter(
        [_route(1, 11), _route(2, 12)],
        details=_DETAILS,
        owners={11: "orga", 12: "orgb"},
        my_orgs=[],
        org_status=403,
    )
    with pytest.raises(ValidationError) as caught:
        resolve_route_identity(adapter, "x", require_effective_name=True)
    assert caught.value.details["candidate_routes"] == [
        {"route_id": 1, "effective_name": "orga/x"},
        {"route_id": 2, "effective_name": "orgb/x"},
    ]
