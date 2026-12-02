from __future__ import annotations

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.core.errors import DependencyError, ValidationError
from gpustack_ctl.resources.access_management import (
    AccessShowOptions,
    create_route_access,
    revoke_api_key,
    show_route_access,
)


class AccessManagementTests(unittest.TestCase):
    def test_create_requires_verified_effective_name_before_writing(self) -> None:
        for requested, users in [
            ("qwen-main", {}),
            ("wrong-owner/qwen-main", {"9": {"id": 9, "username": "team-a"}}),
            ("team-a/qwen-main", {}),
        ]:
            with self.subTest(requested=requested, users=users):
                client = FakeClient(
                    routes_payload={
                        "items": [
                            {"id": 401, "name": "qwen-main", "owner_principal_id": 9}
                        ]
                    },
                    users_payload=users,
                )
                with self.assertRaises(ValidationError):
                    create_route_access(
                        client,
                        management_base_url="https://gpustack.example.com",
                        route_name=requested,
                    )
                self.assertIsNone(client.http.last_post_payload)

    def test_revoke_api_key_deletes_explicit_key_id(self) -> None:
        client = FakeClient()

        result, warnings = revoke_api_key(client, api_key_id=501)

        self.assertFalse(warnings)
        self.assertTrue(result["revoked"])
        self.assertEqual(result["api_key"]["id"], 501)
        self.assertEqual(client.http.deleted_api_key_ids, [501])

    def test_revoke_api_key_rejects_non_positive_id_before_remote_call(self) -> None:
        client = FakeClient()

        with self.assertRaises(ValidationError) as ctx:
            revoke_api_key(client, api_key_id=0)

        self.assertEqual(ctx.exception.details["api_key_id"], 0)
        self.assertEqual(client.http.deleted_api_key_ids, [])

    def test_create_route_access_creates_scoped_inference_key(self) -> None:
        client = FakeClient()

        result, warnings = create_route_access(
            client,
            management_base_url="https://gpustack.example.com",
            route_name="qwen-main",
        )

        self.assertFalse(warnings)
        self.assertEqual(result["route"]["effective_name"], "team-a/qwen-main")
        self.assertEqual(
            result["access"]["access_url"], "https://gpustack.example.com/v1"
        )
        self.assertEqual(
            result["access"]["allowed_model_names"],
            ["team-a/qwen-main"],
        )
        self.assertEqual(result["api_key"]["value"], "gsk_access_secret")
        self.assertEqual(result["api_key"]["scope"], ["inference"])
        self.assertEqual(
            client.http.last_post_payload["allowed_model_names"],
            ["team-a/qwen-main"],
        )
        self.assertNotIn("route_id", client.http.last_post_payload)
        self.assertEqual(client.http.last_post_payload["scope"], ["inference"])
        self.assertEqual(
            result["snippets"]["openclaw"]["api_base_url"],
            "https://gpustack.example.com/v1",
        )
        self.assertEqual(
            result["snippets"]["openai"]["model"],
            "team-a/qwen-main",
        )

    def test_show_route_access_warns_when_api_key_value_missing(self) -> None:
        client = FakeClient()

        result, warnings = show_route_access(
            client,
            management_base_url="https://gpustack.example.com",
            options=AccessShowOptions(route_name="qwen-main"),
        )

        self.assertEqual(result["access"]["api_key"], None)
        self.assertEqual(result["snippets"]["openai"]["api_key"], None)
        self.assertEqual(warnings[0]["code"], "api_key_value_unavailable")

    def test_create_route_access_rejects_unscoped_key_and_cleans_up(self) -> None:
        client = FakeClient(
            api_key_payload={
                "id": 501,
                "name": "gpustack-route-qwen-main",
                "description": "Scoped inference API key",
                "value": "gsk_unscoped_secret",
                "masked_value": "gsk_****",
                "created_at": "2026-05-18T10:00:00Z",
                "updated_at": "2026-05-18T10:00:00Z",
                "expires_at": None,
            }
        )

        with self.assertRaises(DependencyError) as ctx:
            create_route_access(
                client,
                management_base_url="https://gpustack.example.com",
                route_name="qwen-main",
            )

        self.assertEqual(ctx.exception.details["actual_scope"], [])
        self.assertEqual(ctx.exception.details["actual_allowed_model_names"], [])
        self.assertEqual(
            ctx.exception.details["expected_allowed_model_names"],
            ["team-a/qwen-main"],
        )
        self.assertEqual(ctx.exception.details["cleanup"]["attempted"], True)
        self.assertEqual(ctx.exception.details["cleanup"]["succeeded"], True)
        self.assertEqual(client.http.deleted_api_key_ids, [501])

    def test_create_route_access_rejects_missing_raw_value_and_cleans_up(
        self,
    ) -> None:
        client = FakeClient(
            api_key_payload={
                "id": 501,
                "name": "gpustack-route-qwen-main",
                "description": "Scoped inference API key",
                "masked_value": "gsk_****",
                "scope": ["inference"],
                "allowed_model_names": ["team-a/qwen-main"],
                "created_at": "2026-05-18T10:00:00Z",
                "updated_at": "2026-05-18T10:00:00Z",
                "expires_at": None,
            }
        )

        with self.assertRaises(DependencyError) as ctx:
            create_route_access(
                client,
                management_base_url="https://gpustack.example.com",
                route_name="qwen-main",
            )

        self.assertFalse(ctx.exception.details["raw_key_available"])
        self.assertEqual(ctx.exception.details["cleanup"]["succeeded"], True)
        self.assertEqual(client.http.deleted_api_key_ids, [501])

    def test_create_route_access_preserves_error_when_cleanup_is_unmapped(
        self,
    ) -> None:
        client = FakeClient(
            api_key_payload={
                "id": 501,
                "name": "gpustack-route-qwen-main",
                "description": "Scoped inference API key",
                "value": "gsk_unscoped_secret",
                "masked_value": "gsk_****",
                "created_at": "2026-05-18T10:00:00Z",
                "updated_at": "2026-05-18T10:00:00Z",
                "expires_at": None,
            }
        )
        original_request = client.http.request

        def request(method: str, path: str, **kwargs: object) -> FakeHTTPResponse:
            if method == "DELETE":
                raise RuntimeError("delete failed unexpectedly")
            return original_request(method, path, **kwargs)

        with (
            patch.object(client.http, "request", side_effect=request),
            self.assertRaises(DependencyError) as ctx,
        ):
            create_route_access(
                client,
                management_base_url="https://gpustack.example.com",
                route_name="qwen-main",
            )

        self.assertTrue(ctx.exception.details["cleanup_required"])
        cleanup = ctx.exception.details["cleanup"]
        self.assertIsNone(cleanup["succeeded"])
        self.assertEqual(cleanup["request_outcome"], "unknown")
        self.assertEqual(cleanup["verification"]["resource"], "unknown")
        self.assertEqual(cleanup["error"]["code"], "write_outcome_unknown")
        self.assertNotIn("delete failed unexpectedly", str(cleanup))

    def test_create_route_access_rejects_negative_expiry_before_remote_calls(
        self,
    ) -> None:
        client = FakeClient()

        with self.assertRaises(ValidationError) as ctx:
            create_route_access(
                client,
                management_base_url="https://gpustack.example.com",
                route_name="qwen-main",
                expires_in=-1,
            )

        self.assertEqual(ctx.exception.details["expires_in"], -1)
        self.assertIsNone(client.http.last_post_payload)

    def test_show_route_access_uses_raw_route_name_when_effective_name_is_missing(
        self,
    ) -> None:
        client = FakeClient(
            routes_payload={
                "items": [
                    {
                        "id": 401,
                        "name": "qwen-main",
                        "targets": 1,
                        "ready_targets": 1,
                        "access_policy": "org",
                        "owner_principal_id": 9,
                    }
                ]
            }
        )

        result, warnings = show_route_access(
            client,
            management_base_url="https://gpustack.example.com",
            options=AccessShowOptions(
                route_name="qwen-main", api_key_value="gsk_inline"
            ),
        )

        self.assertIsNone(result["route"]["effective_name"])
        self.assertEqual(result["access"]["allowed_model_names"], ["qwen-main"])
        self.assertEqual(result["access"]["model"], "qwen-main")
        self.assertEqual(warnings[0]["code"], "effective_model_name_unresolved")

    def test_create_route_access_does_not_fabricate_username_prefix_for_user_owner(
        self,
    ) -> None:
        client = FakeClient(
            routes_payload={
                "items": [
                    {
                        "id": 401,
                        "name": "qwen-main",
                        "targets": 1,
                        "ready_targets": 1,
                        "access_policy": "authed",
                        "owner_principal_id": 1,
                    }
                ]
            },
            users_payload={
                "1": {
                    "id": 1,
                    "username": "admin",
                    "full_name": "Default System Admin",
                }
            },
        )

        with self.assertRaises(ValidationError):
            create_route_access(
                client,
                management_base_url="https://gpustack.example.com",
                route_name="qwen-main",
            )
        self.assertIsNone(client.http.last_post_payload)
        self.assertNotIn("/v2/users/1", client.http.requested_paths)

    def test_create_route_access_resolves_org_and_personal_owner_via_me_organizations(
        self,
    ) -> None:
        my_orgs = [
            {
                "organization": {
                    "id": 1,
                    "name": "alice",
                    "is_personal": True,
                    "is_platform": False,
                },
                "role": "owner",
            },
            {
                "organization": {
                    "id": 6,
                    "name": "team-a",
                    "is_personal": False,
                    "is_platform": False,
                },
                "role": "owner",
            },
        ]
        org_client = FakeClient(
            routes_payload={
                "items": [
                    {
                        "id": 401,
                        "name": "qwen-main",
                        "targets": 1,
                        "ready_targets": 1,
                        "access_policy": "authed",
                        "owner_principal_id": 6,
                    }
                ]
            },
            my_organizations_payload=my_orgs,
            organization_status_code=403,
            api_key_payload={
                "id": 501,
                "name": "gpustack-route-qwen-main",
                "description": "Scoped inference API key",
                "value": "gsk_access_secret",
                "masked_value": "gsk_****",
                "scope": ["inference"],
                "allowed_model_names": ["team-a/qwen-main"],
                "created_at": "2026-05-18T10:00:00Z",
                "updated_at": "2026-05-18T10:00:00Z",
                "expires_at": None,
            },
        )
        result, warnings = create_route_access(
            org_client,
            management_base_url="https://gpustack.example.com",
            route_name="qwen-main",
        )
        self.assertFalse(warnings)
        self.assertEqual(result["route"]["effective_name"], "team-a/qwen-main")
        self.assertEqual(
            result["route"]["effective_name_source"], "owner_principal_organization"
        )
        self.assertNotIn("/v2/organizations/6", org_client.http.requested_paths)

        personal_client = FakeClient(
            routes_payload={
                "items": [
                    {
                        "id": 401,
                        "name": "qwen-main",
                        "targets": 1,
                        "ready_targets": 1,
                        "access_policy": "authed",
                        "owner_principal_id": 1,
                    }
                ]
            },
            my_organizations_payload=my_orgs,
            organization_status_code=403,
            api_key_payload={
                "id": 501,
                "name": "gpustack-route-qwen-main",
                "description": "Scoped inference API key",
                "value": "gsk_access_secret",
                "masked_value": "gsk_****",
                "scope": ["inference"],
                "allowed_model_names": ["qwen-main"],
                "created_at": "2026-05-18T10:00:00Z",
                "updated_at": "2026-05-18T10:00:00Z",
                "expires_at": None,
            },
        )
        personal_result, personal_warnings = create_route_access(
            personal_client,
            management_base_url="https://gpustack.example.com",
            route_name="qwen-main",
        )
        self.assertFalse(personal_warnings)
        self.assertEqual(personal_result["route"]["effective_name"], "qwen-main")
        self.assertEqual(
            personal_result["route"]["effective_name_source"],
            "personal_principal_owner",
        )
        self.assertEqual(
            personal_result["access"]["allowed_model_names"], ["qwen-main"]
        )

    def test_show_route_access_preserves_principals_field_for_org_and_group_grants(
        self,
    ) -> None:
        grants = [
            {"principal_type": "org", "principal_id": 9, "principal_name": "team-a"},
            {"principal_type": "group", "principal_id": 15, "principal_name": "ml"},
        ]
        client = FakeClient(
            route_access_payload={
                "access_policy": "allowed_principals",
                "items": [],
                "principals": grants,
            }
        )

        result, warnings = show_route_access(
            client,
            management_base_url="https://gpustack.example.com",
            options=AccessShowOptions(
                route_name="qwen-main", api_key_value="gsk_inline"
            ),
        )

        self.assertFalse(warnings)
        self.assertEqual(result["route"]["principals"], grants)

    def test_create_route_access_rejects_mismatched_key_owner_principal_and_cleans_up(
        self,
    ) -> None:
        for observed_owner in (99, None):
            with self.subTest(observed_owner=observed_owner):
                client = FakeClient(
                    headers={"X-Organization-Id": "9"},
                    api_key_payload={
                        "id": 501,
                        "name": "gpustack-route-qwen-main",
                        "description": "Scoped inference API key",
                        "value": "gsk_wrong_org_secret",
                        "masked_value": "gsk_****",
                        "scope": ["inference"],
                        "allowed_model_names": ["team-a/qwen-main"],
                        "owner_principal_id": observed_owner,
                        "created_at": "2026-05-18T10:00:00Z",
                        "updated_at": "2026-05-18T10:00:00Z",
                        "expires_at": None,
                    },
                )

                with self.assertRaises(DependencyError) as ctx:
                    create_route_access(
                        client,
                        management_base_url="https://gpustack.example.com",
                        route_name="qwen-main",
                    )

                self.assertEqual(
                    ctx.exception.details["reason"], "api_key_organization_mismatch"
                )
                self.assertEqual(ctx.exception.details["cleanup"]["succeeded"], True)
                self.assertEqual(client.http.deleted_api_key_ids, [501])
                self.assertNotIn("gsk_wrong_org_secret", str(ctx.exception.details))

        matching_client = FakeClient(
            headers={"X-Organization-Id": "9"},
            api_key_payload={
                "id": 501,
                "name": "gpustack-route-qwen-main",
                "description": "Scoped inference API key",
                "value": "gsk_matching_org_secret",
                "masked_value": "gsk_****",
                "scope": ["inference"],
                "allowed_model_names": ["team-a/qwen-main"],
                "owner_principal_id": 9,
                "created_at": "2026-05-18T10:00:00Z",
                "updated_at": "2026-05-18T10:00:00Z",
                "expires_at": None,
            },
        )
        result, warnings = create_route_access(
            matching_client,
            management_base_url="https://gpustack.example.com",
            route_name="qwen-main",
        )
        self.assertFalse(warnings)
        self.assertEqual(result["api_key"]["value"], "gsk_matching_org_secret")

    def test_create_route_access_infers_effective_name_from_owner_organization(
        self,
    ) -> None:
        client = FakeClient(
            routes_payload={
                "items": [
                    {
                        "id": 401,
                        "name": "qwen-main",
                        "targets": 1,
                        "ready_targets": 1,
                        "access_policy": "authed",
                        "owner_principal_id": 6,
                    }
                ]
            },
            organizations_payload={
                "6": {
                    "id": 6,
                    "name": "team-a",
                    "display_name": "Team A",
                }
            },
            api_key_payload={
                "id": 501,
                "name": "gpustack-route-qwen-main",
                "description": "Scoped inference API key",
                "value": "gsk_access_secret",
                "masked_value": "gsk_****",
                "scope": ["inference"],
                "allowed_model_names": ["team-a/qwen-main"],
                "created_at": "2026-05-18T10:00:00Z",
                "updated_at": "2026-05-18T10:00:00Z",
                "expires_at": None,
            },
        )

        result, warnings = create_route_access(
            client,
            management_base_url="https://gpustack.example.com",
            route_name="qwen-main",
        )

        self.assertFalse(warnings)
        self.assertEqual(result["route"]["effective_name"], "team-a/qwen-main")
        self.assertEqual(
            result["route"]["effective_name_source"],
            "owner_principal_organization",
        )
        self.assertEqual(result["access"]["model"], "team-a/qwen-main")
        self.assertEqual(result["access"]["allowed_model_names"], ["team-a/qwen-main"])

    def test_create_route_access_keeps_platform_owner_route_unprefixed(
        self,
    ) -> None:
        client = FakeClient(
            routes_payload={
                "items": [
                    {
                        "id": 401,
                        "name": "qwen-main",
                        "targets": 1,
                        "ready_targets": 1,
                        "access_policy": "authed",
                        "owner_principal_id": 7,
                    }
                ]
            },
            organizations_payload={
                "7": {
                    "id": 7,
                    "name": "default",
                    "display_name": "Default",
                }
            },
            # The upstream compatibility user endpoint can expose the same
            # platform principal id. Organization identity must win.
            users_payload={"7": {"id": 7, "username": "default"}},
            api_key_payload={
                "id": 501,
                "name": "gpustack-route-qwen-main",
                "description": "Scoped inference API key",
                "value": "gsk_access_secret",
                "masked_value": "gsk_****",
                "scope": ["inference"],
                "allowed_model_names": ["qwen-main"],
                "created_at": "2026-05-18T10:00:00Z",
                "updated_at": "2026-05-18T10:00:00Z",
                "expires_at": None,
            },
        )

        result, warnings = create_route_access(
            client,
            management_base_url="https://gpustack.example.com",
            route_name="qwen-main",
        )

        self.assertFalse(warnings)
        self.assertEqual(result["route"]["effective_name"], "qwen-main")
        self.assertEqual(
            result["route"]["effective_name_source"],
            "platform_principal_organization",
        )
        self.assertEqual(result["access"]["model"], "qwen-main")
        self.assertEqual(result["access"]["allowed_model_names"], ["qwen-main"])

    def test_show_route_access_warns_when_route_binding_lookup_is_unavailable(
        self,
    ) -> None:
        client = FakeClient(
            routes_payload={
                "items": [
                    {
                        "id": 401,
                        "name": "qwen-main",
                        "targets": 1,
                        "ready_targets": 1,
                        "access_policy": "org",
                        "owner_principal_id": 9,
                    }
                ]
            }
        )
        delattr(client, "model_route_targets")

        result, warnings = show_route_access(
            client,
            management_base_url="https://gpustack.example.com",
            options=AccessShowOptions(
                route_name="qwen-main", api_key_value="gsk_inline"
            ),
        )

        self.assertIsNone(result["route"]["effective_name"])
        self.assertEqual(result["access"]["allowed_model_names"], ["qwen-main"])
        self.assertEqual(result["snippets"]["openai"]["model"], "qwen-main")
        self.assertEqual(warnings[0]["code"], "route_binding_lookup_unavailable")
        self.assertEqual(warnings[1]["code"], "effective_model_name_unresolved")

    def test_show_route_access_accepts_prefixed_route_input(self) -> None:
        client = FakeClient()

        result, warnings = show_route_access(
            client,
            management_base_url="https://gpustack.example.com/gateway/v2",
            options=AccessShowOptions(
                route_name="team-a/qwen-main", api_key_value="gsk_inline"
            ),
        )

        self.assertFalse(warnings)
        self.assertEqual(result["route"]["name"], "qwen-main")
        self.assertEqual(result["route"]["effective_name"], "team-a/qwen-main")
        self.assertEqual(
            client.http.route_lookup_names, ["team-a/qwen-main", "qwen-main"]
        )
        self.assertTrue(
            any(
                call.get("route_id") == 401 for call in client.model_route_targets.calls
            )
        )
        self.assertFalse(
            any(
                call.get("route_name") == "qwen-main"
                for call in client.model_route_targets.calls
            )
        )

    def test_show_route_access_rejects_unverified_prefixed_route_suffix(self) -> None:
        client = FakeClient(
            routes_payload={
                "items": [
                    {
                        "id": 401,
                        "name": "qwen-main",
                        "targets": 1,
                        "ready_targets": 1,
                        "access_policy": "org",
                        "owner_principal_id": 9,
                    }
                ]
            }
        )

        with self.assertRaises(ValidationError) as caught:
            show_route_access(
                client,
                management_base_url="https://gpustack.example.com/gateway/v2",
                options=AccessShowOptions(
                    route_name="team-a/qwen-main", api_key_value="gsk_inline"
                ),
            )

        self.assertEqual(caught.exception.details["route_ids"], [401])
        self.assertEqual(
            caught.exception.details["candidate_routes"],
            [{"route_id": 401, "effective_name": None}],
        )
        self.assertFalse(
            any(
                call.get("route_id") == 401 for call in client.model_route_targets.calls
            )
        )
        self.assertEqual(
            client.http.route_lookup_names, ["team-a/qwen-main", "qwen-main"]
        )

    def test_show_route_access_queries_targets_by_route_id(self) -> None:
        client = FakeClient(
            route_targets_payload={
                "items": [
                    {
                        "id": 601,
                        "name": "team-a-target",
                        "route_id": 401,
                        "route_name": "qwen-main",
                        "model_id": 901,
                        "weight": 100,
                        "state": "active",
                    },
                    {
                        "id": 602,
                        "name": "team-b-target",
                        "route_id": 402,
                        "route_name": "qwen-main",
                        "model_id": 902,
                        "weight": 100,
                        "state": "active",
                    },
                ]
            },
            models_payload={
                "items": [
                    {"id": 901, "name": "qwen-team-a"},
                    {"id": 902, "name": "qwen-team-b"},
                ]
            },
        )

        result, warnings = show_route_access(
            client,
            management_base_url="https://gpustack.example.com",
            options=AccessShowOptions(
                route_name="qwen-main", api_key_value="gsk_inline"
            ),
        )

        self.assertFalse(warnings)
        self.assertEqual(
            result["route"]["bound_models"], [{"id": 901, "name": "qwen-team-a"}]
        )
        self.assertTrue(
            any(
                call.get("route_id") == 401 for call in client.model_route_targets.calls
            )
        )
        self.assertFalse(
            any(
                call.get("route_name") == "qwen-main"
                for call in client.model_route_targets.calls
            )
        )

    def test_show_route_access_uses_raw_route_name_for_ambiguous_multi_model_route(
        self,
    ) -> None:
        client = FakeClient(
            routes_payload={
                "items": [
                    {
                        "id": 401,
                        "name": "shared-route",
                        "targets": 2,
                        "ready_targets": 2,
                        "access_policy": "org",
                        "owner_principal_id": 9,
                    }
                ]
            },
            route_targets_payload={
                "items": [
                    {
                        "id": 601,
                        "name": "shared-route-a",
                        "route_id": 401,
                        "route_name": "shared-route",
                        "model_id": 901,
                        "weight": 50,
                        "state": "active",
                    },
                    {
                        "id": 602,
                        "name": "shared-route-b",
                        "route_id": 401,
                        "route_name": "shared-route",
                        "model_id": 902,
                        "weight": 50,
                        "state": "active",
                    },
                ]
            },
            models_payload={
                "items": [
                    {"id": 901, "name": "qwen-prod"},
                    {"id": 902, "name": "qwen-canary"},
                ]
            },
        )

        result, warnings = show_route_access(
            client,
            management_base_url="https://gpustack.example.com",
            options=AccessShowOptions(
                route_name="shared-route", api_key_value="gsk_inline"
            ),
        )

        self.assertIsNone(result["route"]["effective_name"])
        self.assertEqual(result["access"]["model"], "shared-route")
        self.assertEqual(result["access"]["allowed_model_names"], ["shared-route"])
        self.assertEqual(
            result["route"]["bound_models"],
            [
                {"id": 901, "name": "qwen-prod"},
                {"id": 902, "name": "qwen-canary"},
            ],
        )
        self.assertEqual(warnings[0]["code"], "effective_model_name_ambiguous")

    def test_show_route_access_warns_when_route_binds_multiple_models(self) -> None:
        client = FakeClient(
            routes_payload={
                "items": [
                    {
                        "id": 401,
                        "name": "qwen-main",
                        "targets": 2,
                        "ready_targets": 2,
                        "access_policy": "org",
                        "owner_principal_id": 9,
                    }
                ]
            },
            route_targets_payload={
                "items": [
                    {
                        "id": 601,
                        "name": "qwen-main",
                        "route_id": 401,
                        "route_name": "qwen-main",
                        "model_id": 901,
                        "weight": 100,
                        "state": "active",
                    },
                    {
                        "id": 602,
                        "name": "qwen-main",
                        "route_id": 401,
                        "route_name": "qwen-main",
                        "model_id": 902,
                        "weight": 50,
                        "state": "active",
                    },
                ]
            },
            models_payload={
                "items": [
                    {"id": 901, "name": "qwen-main-deployment"},
                    {"id": 902, "name": "qwen-main-canary"},
                ]
            },
        )

        result, warnings = show_route_access(
            client,
            management_base_url="https://gpustack.example.com",
            options=AccessShowOptions(
                route_name="qwen-main", api_key_value="gsk_inline"
            ),
        )

        self.assertIsNone(result["route"]["effective_name"])
        self.assertEqual(result["access"]["model"], "qwen-main")
        self.assertEqual(result["access"]["allowed_model_names"], ["qwen-main"])
        self.assertEqual(len(result["route"]["bound_models"]), 2)
        self.assertEqual(warnings[0]["code"], "effective_model_name_ambiguous")

    def test_show_route_access_rejects_multiple_exact_route_matches(self) -> None:
        client = FakeClient(
            routes_payload={
                "items": [
                    {
                        "id": 401,
                        "name": "qwen-main",
                        "effective_name": "team-a/qwen-main",
                    },
                    {
                        "id": 402,
                        "name": "qwen-main",
                        "effective_name": "team-b/qwen-main",
                    },
                ]
            }
        )

        with self.assertRaises(ValidationError) as ctx:
            show_route_access(
                client,
                management_base_url="https://gpustack.example.com",
                options=AccessShowOptions(
                    route_name="qwen-main", api_key_value="gsk_inline"
                ),
            )

        self.assertEqual(ctx.exception.details["route_name"], "qwen-main")
        self.assertEqual(ctx.exception.details["route_ids"], [401, 402])

    def test_create_api_key_once_reports_observation_failed_on_succeeded_outcome(
        self,
    ) -> None:
        from gpustack_ctl.core.errors import APIError
        from gpustack_ctl.resources.access_management import create_api_key_once

        class _SucceededDecodeErrorAdapter:
            def post_json(self, path: str, payload: dict) -> dict:
                raise APIError(
                    "response decode failed after commit",
                    code="api_error",
                    details={"request_outcome": "succeeded", "status_code": 200},
                )

        with self.assertRaises(APIError) as ctx:
            create_api_key_once(
                _SucceededDecodeErrorAdapter(),
                {"name": "demo-key", "scope": ["inference"]},
            )

        self.assertEqual(ctx.exception.code, "write_observation_failed")
        self.assertEqual(ctx.exception.details["request_outcome"], "succeeded")
        self.assertEqual(ctx.exception.data["request_outcome"], "succeeded")
        self.assertIn("accepted", ctx.exception.message.lower())
        self.assertNotIn("unknown", ctx.exception.message.lower())


class FakeClient:
    def __init__(
        self,
        *,
        routes_payload: dict | None = None,
        route_access_payload: dict | None = None,
        api_key_payload: dict | None = None,
        route_targets_payload: dict | None = None,
        models_payload: dict | None = None,
        users_payload: dict | None = None,
        organizations_payload: dict | None = None,
        my_organizations_payload: list | None = None,
        organization_status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.routes_payload = deepcopy(
            routes_payload
            or {
                "items": [
                    {
                        "id": 401,
                        "name": "qwen-main",
                        "effective_name": "team-a/qwen-main",
                        "targets": 1,
                        "ready_targets": 1,
                        "access_policy": "org",
                        "owner_principal_id": 9,
                    }
                ]
            }
        )
        self.route_access_payload = deepcopy(
            route_access_payload
            or {
                "access_policy": "org",
                "items": [{"id": 88, "username": "alex", "full_name": "Alex"}],
            }
        )
        self.api_key_payload = deepcopy(
            api_key_payload
            or {
                "id": 501,
                "name": "gpustack-route-qwen-main",
                "description": "Scoped inference API key",
                "value": "gsk_access_secret",
                "masked_value": "gsk_****",
                "scope": ["inference"],
                "allowed_model_names": ["team-a/qwen-main"],
                "created_at": "2026-05-18T10:00:00Z",
                "updated_at": "2026-05-18T10:00:00Z",
                "expires_at": None,
            }
        )
        self.route_targets_payload = deepcopy(
            route_targets_payload
            or {
                "items": [
                    {
                        "id": 601,
                        "name": "qwen-main",
                        "route_id": 401,
                        "route_name": "qwen-main",
                        "model_id": 901,
                        "weight": 100,
                        "state": "active",
                    }
                ]
            }
        )
        self.models_payload = deepcopy(
            models_payload
            or {
                "items": [
                    {
                        "id": 901,
                        "name": "qwen-qwen3-8b-deployment",
                    }
                ],
            }
        )
        self.users_payload = deepcopy(users_payload or {})
        self.organizations_payload = deepcopy(organizations_payload or {})
        self.my_organizations_payload = deepcopy(my_organizations_payload)
        self.organization_status_code = organization_status_code

        self.model_route_targets = FakeRouteTargetsClient(self)
        self.models = FakeModelsClient(self)
        self.http = FakeHTTPXClient(self, headers=headers)
        self.http_client = FakeHTTPClient(self.http)


class FakeRouteTargetsClient:
    def __init__(self, owner: FakeClient) -> None:
        self.owner = owner
        self.calls: list[dict] = []

    def list(self, params: dict | None = None, use_cache: bool = False) -> dict:
        self.calls.append(deepcopy(params or {}))
        items = deepcopy(self.owner.route_targets_payload["items"])
        route_id = (params or {}).get("route_id")
        if route_id is not None:
            items = [item for item in items if item["route_id"] == int(route_id)]
        route_name = (params or {}).get("route_name")
        if route_name is not None:
            items = [item for item in items if item["route_name"] == route_name]
        return {"items": items, "pagination": {"totalPage": 1, "total": len(items)}}


class FakeModelsClient:
    def __init__(self, owner: FakeClient) -> None:
        self.owner = owner

    def get(self, item_id: int, use_cache: bool = False) -> dict:
        for item in self.owner.models_payload["items"]:
            if item["id"] == item_id:
                return deepcopy(item)
        raise AssertionError(item_id)


class FakeHTTPClient:
    def __init__(self, client: FakeHTTPXClient) -> None:
        self._client = client

    def get_httpx_client(self) -> FakeHTTPXClient:
        return self._client


class FakeHTTPXClient:
    def __init__(
        self, owner: FakeClient, *, headers: dict[str, str] | None = None
    ) -> None:
        self.owner = owner
        self.headers = dict(headers or {})
        self.last_post_payload: dict | None = None
        self.route_lookup_names: list[object] = []
        self.deleted_api_key_ids: list[int] = []
        self.requested_paths: list[str] = []

    def request(self, method: str, path: str, **kwargs: object) -> FakeHTTPResponse:
        normalized_path = urlsplit(path).path if "://" in path else path
        self.requested_paths.append(normalized_path)
        if method == "GET":
            params = kwargs.get("params") or {}
            if normalized_path == "/v2/api-keys":
                items = [] if self.deleted_api_key_ids else [self.owner.api_key_payload]
                return FakeHTTPResponse(
                    payload={
                        "items": items,
                        "pagination": {"totalPage": 1, "total": len(items)},
                    }
                )
            if normalized_path.endswith("/v2/model-routes"):
                name = params.get("name")
                self.route_lookup_names.append(name)
                items = [
                    item
                    for item in self.owner.routes_payload["items"]
                    if item["name"] == name
                ]
                return FakeHTTPResponse(
                    payload={
                        "items": items,
                        "pagination": {"totalPage": 1, "total": len(items)},
                    }
                )
            if normalized_path.endswith("/v2/model-routes/401/access"):
                return FakeHTTPResponse(payload=self.owner.route_access_payload)
            if normalized_path.startswith("/v2/my-models/"):
                return FakeHTTPResponse(
                    payload={"detail": "Not Found"}, status_code=404
                )
            if normalized_path == "/v2/users/me/organizations":
                if self.owner.my_organizations_payload is None:
                    return FakeHTTPResponse(
                        payload={"detail": "Not Found"}, status_code=404
                    )
                return FakeHTTPResponse(payload=self.owner.my_organizations_payload)
            if normalized_path.startswith("/v2/users/") or normalized_path.startswith(
                "/users/"
            ):
                user_id = normalized_path.rsplit("/", 1)[-1]
                user_payload = self.owner.users_payload.get(user_id)
                if user_payload is None:
                    return FakeHTTPResponse(
                        payload={"detail": "Not Found"}, status_code=404
                    )
                return FakeHTTPResponse(payload=user_payload)
            if normalized_path.startswith(
                "/v2/organizations/"
            ) or normalized_path.startswith("/organizations/"):
                if self.owner.organization_status_code != 200:
                    return FakeHTTPResponse(
                        payload={"detail": "Forbidden"},
                        status_code=self.owner.organization_status_code,
                    )
                organization_id = normalized_path.rsplit("/", 1)[-1]
                organization_payload = self.owner.organizations_payload.get(
                    organization_id
                )
                if organization_payload is None:
                    return FakeHTTPResponse(
                        payload={"detail": "Not Found"}, status_code=404
                    )
                return FakeHTTPResponse(payload=organization_payload)
            if normalized_path.endswith("/v2/model-route-targets"):
                targets = getattr(self.owner, "model_route_targets", None)
                if targets is None:
                    raise DependencyError("Client does not expose target lookup.")
                return FakeHTTPResponse(payload=targets.list(params=params))
            if normalized_path.endswith("/model-route-targets"):
                return FakeHTTPResponse(
                    payload={"detail": "Not Found"}, status_code=404
                )
            raise AssertionError(path)

        if method == "POST":
            if normalized_path != "/v2/api-keys":
                raise AssertionError(path)
            content = kwargs.get("content")
            if not isinstance(content, str):
                raise AssertionError("POST content missing")
            self.last_post_payload = json.loads(content)
            return FakeHTTPResponse(payload=self.owner.api_key_payload)

        if method == "DELETE":
            if not normalized_path.startswith("/v2/api-keys/"):
                raise AssertionError(path)
            self.deleted_api_key_ids.append(int(normalized_path.rsplit("/", 1)[-1]))
            return FakeHTTPResponse(payload={})

        raise AssertionError(method)


class FakeHTTPResponse:
    def __init__(self, *, payload: dict, status_code: int = 200) -> None:
        self.status_code = status_code
        self._payload = deepcopy(payload)
        self.text = json.dumps(payload)
        self.content = self.text.encode("utf-8")

    def json(self) -> dict:
        return deepcopy(self._payload)


if __name__ == "__main__":
    unittest.main()
