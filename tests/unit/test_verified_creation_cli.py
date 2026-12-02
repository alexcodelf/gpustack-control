"""Loopback acceptance; GPUSTACK_TEST_CLI_BIN selects a clean installed CLI."""

import json
from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.core.errors import ExitCode
from tests.unit.cli_runtime_support import http_cli

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("fault", [None, "missing_id", "lost"])
def test_creation_cli_receipt_and_single_submission(tmp_path, fault):
    route = {"id": 3, "name": "chat", "owner_principal_id": 1}

    def handler(request):
        if request.method == "POST":
            if fault == "lost":
                return httpx.Response(200, extensions={"drop_connection": True})
            body = {} if fault == "missing_id" else route
            return httpx.Response(200, json=body)
        assert request.url.path == "/v2/model-routes/3"
        return httpx.Response(200, json=route)

    receipt = tmp_path / "receipt.json"
    with http_cli(tmp_path, SimpleNamespace(handler=handler)) as (service, cli, _):
        result = cli(
            "routes",
            "create",
            "--name",
            "chat",
            "--yes",
            "--no-input",
            "--result-file",
            receipt,
            expected=0 if fault is None else ExitCode.API_ERROR,
        )
    assert sum(r.method == "POST" for r in service.wire_calls) == 1
    assert {r.method for r in service.wire_calls} <= {"GET", "POST"}
    data = result["data"]
    assert data["request_outcome"] == ("unknown" if fault == "lost" else "succeeded")
    assert (data["observation"]["status"] == "verified") == (fault is None)
    if fault is not None:
        assert data["id"] is None
    assert json.loads(receipt.read_text())["data"] == data
    assert receipt.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("peer_cleared", [True, False])
def test_fallback_cli_checks_peer_effects(tmp_path, peer_cleared):
    targets = [
        {
            "id": 6,
            "route_id": 3,
            "model_id": 4,
            "weight": 0,
            "fallback_status_codes": ["5xx"],
        },
        {
            "id": 7,
            "route_id": 3,
            "model_id": 5,
            "weight": 0,
            "fallback_status_codes": None,
        },
    ]

    def handler(request):
        if request.method == "POST":
            targets[1]["fallback_status_codes"] = ["5xx"]
            if peer_cleared:
                targets[0]["fallback_status_codes"] = None
            return httpx.Response(200, json=targets[1])
        return httpx.Response(
            200, json={"items": targets, "pagination": {"page": 1, "totalPage": 1}}
        )

    with http_cli(tmp_path, SimpleNamespace(handler=handler)) as (service, cli, _):
        result = cli(
            "route-targets",
            "set-fallback",
            "--id",
            "7",
            "--status-code",
            "5xx",
            "--yes",
            "--no-input",
            expected=0 if peer_cleared else ExitCode.API_ERROR,
        )
    assert sum(r.method == "POST" for r in service.wire_calls) == 1
    assert result["data"]["request_outcome"] == "succeeded"
    assert result["data"]["affected_target_ids"] == [6, 7]
    assert len(result["data"]["observed_targets"]) == 2
    assert (result["data"]["observation"]["status"] == "verified") == peer_cleared
