"""All ordinary deletion entrances report one request and scoped absence."""

from __future__ import annotations

import httpx
import pytest

from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.control_http_support import invoke

pytestmark = pytest.mark.slow


class DeletionService(RuntimeService):
    def __init__(self, resource, fault):
        super().__init__()
        self.resource = "api-keys" if resource == "access" else resource
        self.fault = fault
        self.attempted = False
        self.removed = False

    def handler(self, request):
        path, method = request.url.path, request.method
        address = {
            "models": "/v2/models/10",
            "routes": "/v2/model-routes/7",
            "route-targets": "/v2/model-route-targets/9",
            "api-keys": "/v2/api-keys/501",
        }[self.resource]
        if method == "DELETE" and path == address:
            self.calls.append(request)
            self.attempted = True
            if self.fault == "rejected":
                return httpx.Response(409)
            self.removed = self.fault != "pending"
            return httpx.Response(
                204, extensions={"drop_connection": self.fault == "lost"}
            )
        if method == "GET":
            if self.attempted and self.fault == "observe_denied":
                self.calls.append(request)
                return httpx.Response(403)
            if path in {"/v2/api-keys", "/v2/model-route-targets"}:
                self.calls.append(request)
                item = (
                    {"id": 501, "name": "scoped"}
                    if path.endswith("api-keys")
                    else {"id": 9, "route_id": 7, "model_id": 10}
                )
                values = [] if self.removed else [item]
                return httpx.Response(
                    200,
                    json={
                        "items": values,
                        "pagination": {"totalPage": 1, "total": len(values)},
                    },
                )
            if path == address and self.removed:
                self.calls.append(request)
                return httpx.Response(404)
        return super().handler(request)


@pytest.mark.parametrize("resource", ["models", "routes", "route-targets", "api-keys"])
@pytest.mark.parametrize(
    "fault", [None, "lost", "rejected", "observe_denied", "pending"]
)
def test_ordinary_delete_retains_accepted_unknown_and_observed_states(
    tmp_path, resource, fault
):
    identifier = {
        "models": 10,
        "routes": 7,
        "route-targets": 9,
        "api-keys": 501,
    }[resource]
    with http_cli(tmp_path, DeletionService(resource, fault)) as (service, cli, _):
        result = cli(
            resource,
            "delete",
            "--id",
            identifier,
            "--yes",
            expected=0 if fault is None else 4,
        )
        assert sum(r.method == "DELETE" for r in service.wire_calls) == 1
        assert not any(r.method in {"POST", "PUT"} for r in service.wire_calls)
        data = result["data"]
        if fault is None:
            report = data.get("resource", data)
            assert report["deleted"] is True
            assert report["request_outcome"] == "succeeded"
            assert report["verification"]["resource"] == "not_visible"
            assert report["verification"]["capacity_released"] == "not_checked"
        else:
            assert data["id"] == identifier
            assert data["request_outcome"] == (
                "unknown"
                if fault == "lost"
                else "failed"
                if fault == "rejected"
                else "succeeded"
            )
            assert data["deleted"] is None
            assert data["verification"]["resource"] == (
                "visible" if fault == "pending" else "unknown"
            )
            assert data["phase"] == (
                "write" if fault in {"lost", "rejected"} else "observe"
            )
            assert "delete" not in data["recovery_command"]
            if resource == "models":
                assert data["observed_before"]["model"]["id"] == identifier


@pytest.mark.parametrize("resource", ["models", "routes", "route-targets", "api-keys"])
def test_interrupt_during_delete_retains_unknown_outcome(resource):
    calls = []

    def handler(request):
        calls.append(request.method)
        if request.method == "DELETE":
            raise KeyboardInterrupt
        if request.url.path == "/v2/models/10":
            return httpx.Response(200, json={"id": 10, "name": "demo", "replicas": 1})
        return httpx.Response(
            200, json={"items": [], "pagination": {"totalPage": 1, "total": 0}}
        )

    code, result = invoke(
        [
            resource,
            "delete",
            "--id",
            "10",
            "--yes",
        ],
        handler,
    )
    assert code == 4
    assert result["data"]["request_outcome"] == "unknown"
    assert result["data"]["deleted"] is None
    assert calls.count("DELETE") == 1


def test_interrupt_after_confirmed_model_absence_retains_accepted_delete():
    deleted = False
    calls = []

    def handler(request):
        nonlocal deleted
        calls.append(request.method)
        if request.method == "DELETE":
            deleted = True
            return httpx.Response(204)
        if request.url.path == "/v2/models/10":
            return httpx.Response(
                404 if deleted else 200, json={"id": 10, "name": "demo", "replicas": 1}
            )
        if deleted and request.url.path == "/v2/model-route-targets":
            raise KeyboardInterrupt
        return httpx.Response(
            200, json={"items": [], "pagination": {"totalPage": 1, "total": 0}}
        )

    code, result = invoke(["models", "delete", "--yes", "--id", "10"], handler)
    assert code == 4
    assert result["data"]["request_outcome"] == "succeeded"
    assert result["data"]["deleted"] is True
    assert result["data"]["phase"] == "cleanup_observation"
    assert calls.count("DELETE") == 1
