"""Incomplete external observations must not authorize model writes."""

import httpx
import pytest

from gpustack_ctl.deploy.deployment_identity import build_deployment_identity
from tests.unit.cli_runtime_support import RuntimeService, http_cli

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "fault",
    [
        "missing_total_pages",
        "wrong_page",
        "negative",
        "boolean",
        "total_mismatch",
        "too_many_pages",
    ],
)
def test_incomplete_target_pagination_stops_plan_before_write(tmp_path, fault):
    class Incomplete(RuntimeService):
        def handler(self, request):
            if request.url.path == "/v2/model-route-targets":
                self.calls.append(request)
                page = {"page": 1, "perPage": 1, "total": 2, "totalPage": 2}
                if fault == "missing_total_pages":
                    page.pop("totalPage")
                if fault == "wrong_page":
                    page["page"] = 9
                if fault == "negative":
                    page["totalPage"] = -1
                if fault == "boolean":
                    page["totalPage"] = True
                if fault == "total_mismatch":
                    page["totalPage"] = 1
                if fault == "too_many_pages":
                    page["totalPage"] = 10001
                return httpx.Response(
                    200, json={"items": self.targets, "pagination": page}
                )
            return super().handler(request)

    with http_cli(tmp_path, Incomplete()) as (service, cli, _):
        result = cli(
            "deploy",
            "plan",
            "--model-id",
            10,
            "--route-id",
            7,
            "--change-json",
            '{"replicas": 2}',
            expected=4,
        )
        assert result["errors"][0]["details"]["reason"].startswith("pagination_")
        assert not any(r.method != "GET" for r in service.wire_calls)


@pytest.mark.parametrize("pagination", [None, {"totalPage": True}, {"totalPage": -1}])
def test_incomplete_cluster_inventory_cannot_fall_back_to_workers(pagination):
    import json
    from io import StringIO
    from unittest.mock import patch

    from gpustack_ctl.cli import main
    from gpustack_ctl.core.config import Settings
    from tests.unit.test_deploy_apply import FakeClient, FakeHTTPClient, _build_plan

    client = FakeClient()
    inventory = {
        "items": [{"id": 9, "name": "other", "state": "ready", "provider": "Docker"}]
    }
    if pagination is not None:
        inventory["pagination"] = pagination
    client.http_client = FakeHTTPClient(inventory)
    output = StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("http://gpu.example", "fake-key"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=client),
        patch("sys.stdin", StringIO()),
        patch("sys.stdout", output),
        patch("sys.stderr", StringIO()),
    ):
        code = main(
            [
                "deploy",
                "apply",
                "--plan-json",
                json.dumps(_build_plan()),
                "--confirm",
                "--output",
                "json",
            ]
        )
    result = json.loads(output.getvalue())
    assert code != 0, result
    assert result["errors"][0]["code"] == "inventory_incomplete"
    assert client.models.created_items == []


def test_requested_organization_is_not_observed_organization():
    identity = build_deployment_identity(
        model={"id": 10, "cluster_id": 2, "owner_principal_id": 42},
        route={"id": 7, "owner_principal_id": 42},
        targets=[{"id": 8, "model_id": 10, "route_id": 7}],
        server_url="https://gpu.example",
        organization_id=None,
    )
    assert identity["organization_id"] is None
    assert identity["tenant_context"]["status"] == "unknown"
    assert identity["owner_principal_id"] == 42


@pytest.mark.parametrize("owner", [42, None])
def test_unverified_requested_model_scope_blocks_plan_and_put(tmp_path, owner):
    service = RuntimeService()
    if owner is not None:
        service.model["owner_principal_id"] = owner
    with http_cli(tmp_path, service) as (service, cli, env):
        env["GPUSTACK_ORGANIZATION_ID"] = "99"
        result = cli(
            "deploy",
            "plan",
            "--model-id",
            10,
            "--route-id",
            7,
            "--change-json",
            '{"replicas": 2}',
            expected=5,
        )
        assert result["errors"][0]["details"]["reason"] in {
            "organization_mismatch",
            "organization_scope_unverified",
        }
        assert not any(r.method == "PUT" for r in service.wire_calls)


def test_matching_resource_owner_does_not_claim_effective_auth_context(tmp_path):
    service = RuntimeService()
    service.model["owner_principal_id"] = 99
    with http_cli(tmp_path, service) as (service, cli, env):
        env["GPUSTACK_ORGANIZATION_ID"] = "99"
        path = tmp_path / "plan.json"
        plan = cli(
            "deploy",
            "plan",
            "--model-id",
            10,
            "--route-id",
            7,
            "--change-json",
            '{"replicas": 2}',
            "--save-to",
            path,
        )["data"]
        identity = plan["target_identity"]
        assert identity["requested_organization_id"] == "99"
        assert identity["organization_id"] is None
        assert identity["tenant_context"]["status"] == "unknown"
        receipt = cli("deploy", "apply", "--plan-file", path, "--confirm")["data"]
        assert receipt["identity"] == identity
        assert sum(r.method == "PUT" for r in service.wire_calls) == 1


def test_missing_pagination_cannot_claim_complete_inventory(tmp_path):
    class Bare(RuntimeService):
        def handler(self, request):
            if request.url.path == "/v2/model-route-targets":
                return httpx.Response(200, json={"items": self.targets})
            return super().handler(request)

    with http_cli(tmp_path, Bare()) as (service, cli, _):
        result = cli("route-targets", "list", expected=4)
        assert result["errors"][0]["details"]["reason"] == "pagination_incomplete"
        assert all(r.method == "GET" for r in service.wire_calls)


@pytest.mark.parametrize("fault", ["duplicate", "changed_total", "changed_pages"])
def test_later_page_inconsistency_never_returns_complete_inventory(tmp_path, fault):
    class Changing(RuntimeService):
        def handler(self, request):
            if request.url.path == "/v2/model-route-targets":
                page = int(request.url.params.get("page", 1))
                item = dict(self.targets[0])
                if page == 2 and fault != "duplicate":
                    item["id"] = 99
                return httpx.Response(
                    200,
                    json={
                        "items": [item],
                        "pagination": {
                            "page": page,
                            "totalPage": 3
                            if page == 2 and fault == "changed_pages"
                            else 2,
                            "total": 3 if page == 2 and fault == "changed_total" else 2,
                        },
                    },
                )
            return super().handler(request)

    with http_cli(tmp_path, Changing()) as (service, cli, _):
        result = cli("route-targets", "list", expected=4)
        assert result["errors"][0]["code"] == "inventory_incomplete"
        assert len(service.wire_calls) == 2


@pytest.mark.parametrize(
    "fault", ["page_size_changed", "page_size_missing", "empty_last_page"]
)
def test_page_boundary_changes_cannot_claim_complete_inventory(tmp_path, fault):
    class Changing(RuntimeService):
        def handler(self, request):
            if request.url.path == "/v2/model-route-targets":
                page = int(request.url.params.get("page", 1))
                pagination = {"page": page, "totalPage": 2, "perPage": 1}
                item = {**self.targets[0], "id": page}
                if page == 2 and fault == "page_size_changed":
                    pagination["perPage"] = 2
                elif page == 2 and fault == "page_size_missing":
                    pagination.pop("perPage")
                items = [] if page == 2 and fault == "empty_last_page" else [item]
                return httpx.Response(
                    200, json={"items": items, "pagination": pagination}
                )
            return super().handler(request)

    with http_cli(tmp_path, Changing()) as (service, cli, _):
        result = cli("route-targets", "list", expected=4)
        assert result["errors"][0]["code"] == "inventory_incomplete"
        assert len(service.wire_calls) == 2
        assert all(r.method == "GET" for r in service.wire_calls)


def test_model_owner_drift_between_plan_and_apply_sends_no_put(tmp_path):
    service = RuntimeService()
    service.model["owner_principal_id"] = 99
    with http_cli(tmp_path, service) as (service, cli, env):
        env["GPUSTACK_ORGANIZATION_ID"] = "99"
        path = tmp_path / "plan.json"
        cli(
            "deploy",
            "plan",
            "--model-id",
            10,
            "--route-id",
            7,
            "--change-json",
            '{"replicas": 2}',
            "--save-to",
            path,
        )
        service.model["owner_principal_id"] = 42
        result = cli("deploy", "apply", "--plan-file", path, "--confirm", expected=5)
        assert result["errors"][0]["details"]["reason"] == "organization_mismatch"
        assert not any(r.method == "PUT" for r in service.wire_calls)


@pytest.mark.parametrize("action", ["stop", "delete"])
def test_ordinary_mutation_respects_explicit_model_scope(tmp_path, action):
    service = RuntimeService()
    service.model["owner_principal_id"] = 42
    with http_cli(tmp_path, service) as (service, cli, env):
        env["GPUSTACK_ORGANIZATION_ID"] = "99"
        result = cli("models", action, "--id", 10, "--yes", expected=5)
        assert result["errors"][0]["details"]["reason"] == "organization_mismatch"
        assert all(r.method == "GET" for r in service.wire_calls)
