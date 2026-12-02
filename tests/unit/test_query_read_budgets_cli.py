"""Query contracts through the source or independently installed CLI entry."""

import json
import time
from types import SimpleNamespace

import httpx
import pytest

from tests.unit.cli_runtime_support import http_cli

pytestmark = pytest.mark.slow


@pytest.fixture(params=[("routes", "model-routes"), ("clusters", "clusters")])
def resource(request):
    return request.param


def test_get_reads_exact_resource_and_redacts_credentials(tmp_path, resource):
    group, collection = resource

    def handler(request):
        assert request.url.path == f"/v2/{collection}/7"
        return httpx.Response(
            200, json={"id": 7, "name": "seven", "token": "private-value"}
        )

    service = SimpleNamespace(handler=handler)
    with http_cli(tmp_path, service, base_path="/gpu") as (_, cli, _):
        result = cli(group, "get", "--id", "7", "--read-timeout", "5")
        assert result["data"]["resource"]["id"] == 7
        assert "private-value" not in json.dumps(result)
        assert [(r.method, r.url.path) for r in service.wire_calls] == [
            ("GET", f"/gpu/v2/{collection}/7")
        ]


def test_list_returns_all_pages_and_preserves_search(tmp_path, resource):
    group, collection = resource

    def handler(request):
        assert request.url.path == f"/v2/{collection}"
        if group == "routes":
            assert request.url.params["search"] == "candidate"
        page = int(request.url.params.get("page", "1"))
        return httpx.Response(
            200,
            json={
                "items": [{"id": page, "token": "private-value"}],
                "pagination": {"page": page, "perPage": 1, "totalPage": 2, "total": 2},
            },
        )

    service = SimpleNamespace(handler=handler)
    with http_cli(tmp_path, service, base_path="/gpu") as (_, cli, _):
        flags = ["--search", "candidate"] if group == "routes" else []
        result = cli(group, "list", *flags, "--read-timeout", "5")
        assert result["data"]["count"] == 2
        assert [item["id"] for item in result["data"]["items"]] == [1, 2]
        assert "private-value" not in json.dumps(result)
        assert [(r.method, r.url.path) for r in service.wire_calls] == [
            ("GET", f"/gpu/v2/{collection}"),
            ("GET", f"/gpu/v2/{collection}"),
        ]


@pytest.mark.parametrize("command", ["list", "get"])
def test_timeout_returns_structured_failure_without_partial_data(
    tmp_path, resource, command
):
    group, collection = resource

    def handler(request):
        suffix = "/7" if command == "get" else ""
        assert request.url.path == f"/v2/{collection}{suffix}"
        page = int(request.url.params.get("page", "1"))
        time.sleep(6 if command == "get" else (2 if page == 1 else 9))
        return httpx.Response(
            200,
            json={
                "items": [{"id": page}],
                "pagination": {"page": page, "perPage": 1, "totalPage": 2, "total": 2},
            },
        )

    service = SimpleNamespace(handler=handler)
    with http_cli(tmp_path, service) as (_, cli, _):
        flags = ["--id", "7"] if command == "get" else []
        seconds = "5" if command == "get" else "10"
        result = cli(group, command, *flags, "--read-timeout", seconds, expected=4)
        error = result["errors"][0]
        assert error["code"] == "read_timeout"
        assert error["details"]["complete"] is False
        assert not result["data"]
        assert len(service.wire_calls) == (1 if command == "get" else 2)
        assert all(r.method == "GET" for r in service.wire_calls)
