"""Historical native 404 shape, reproduced locally through the installed CLI."""

import json
from types import SimpleNamespace

import httpx
import pytest

from tests.unit.cli_runtime_support import http_cli

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("base_path", ["", "/gpu"])
@pytest.mark.parametrize("operation", ["delete", "set-fallback"])
def test_visible_target_native_404_never_replays_or_falls_back(
    tmp_path, base_path, operation
):
    target = {"id": 7, "route_id": 3, "model_id": 5, "weight": 0}

    def handler(request):
        if request.method == "GET":
            assert request.url.path == "/v2/model-route-targets"
            return httpx.Response(
                200,
                json={
                    "items": [target],
                    "pagination": {"page": 1, "totalPage": 1},
                },
            )
        return httpx.Response(404, text="private-server-response")

    service = SimpleNamespace(handler=handler)
    with http_cli(tmp_path, service, base_path=base_path) as (_, cli, _):
        before = cli("route-targets", "get", "--id", "7")
        assert before["data"]["resource"]["id"] == 7
        flags = ["--status-code", "5xx"] if operation == "set-fallback" else []
        result = cli(
            "route-targets", operation, "--id", "7", *flags, "--yes", expected=4
        )
        error = result["errors"][0]
        assert error["code"] == "remote_not_found"
        assert error["details"]["status_code"] == 404
        assert error["details"]["request_outcome"] == "failed"
        assert "private-server-response" not in json.dumps(result)
        writes = [r for r in service.wire_calls if r.method != "GET"]
        suffix = "/set-fallback" if operation == "set-fallback" else ""
        method = "POST" if operation == "set-fallback" else "DELETE"
        assert [(r.method, r.url.path) for r in writes] == [
            (method, f"{base_path}/v2/model-route-targets/7{suffix}")
        ]
        after = cli("route-targets", "get", "--id", "7")
        assert after["data"]["resource"]["id"] == 7
