"""Live key probes may observe APIs, but cleanup uses a single CLI write."""

from __future__ import annotations

import json
import os
import sys
from unittest.mock import patch

import pytest

from tests.live import test_cli_live_smoke as live_smoke
from tests.unit.cli_runtime_support import http_cli
from tests.unit.deployment_cli_support import DeploymentService

pytestmark = pytest.mark.slow


def test_live_key_probe_never_replays_an_unknown_cleanup(tmp_path):
    with http_cli(tmp_path, DeploymentService("key_delete_lost")) as (
        service,
        cli,
        environment,
    ):
        planned = cli(
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--backend",
            "vllm",
            "--cluster-id",
            "1",
        )["data"]
        cli("deploy", "apply", "--plan-json", json.dumps(planned), "--confirm")
        route = planned["reviewed_spec"]["name"]

        class LiveCase(live_smoke.LiveCLISmokeTests):
            gpustack_url = environment["GPUSTACK_URL"]
            public_base = gpustack_url
            gpustack_api_key = environment["GPUSTACK_API_KEY"]
            organization_id = None
            cli_command = (sys.executable, "-B", "-m", "gpustack_ctl")
            route_name = route

        # Model-list visibility is a separate Server capability. This regression
        # exercises the real CLI key creation and the lost cleanup response.
        with (
            patch.dict(
                os.environ,
                {
                    **environment,
                    "GPUSTACK_LIVE_STRICT": "1",
                    "GPUSTACK_LIVE_RUN_SCOPED_KEY": "1",
                    "GPUSTACK_LIVE_READONLY": "0",
                },
            ),
            patch.object(
                live_smoke, "_request_json", return_value={"data": [{"id": route}]}
            ),
            pytest.raises(AssertionError),
        ):
            LiveCase("runTest").test_access_create_scoped_key_and_cleanup()
        deletions = [r for r in service.wire_calls if r.method == "DELETE"]
        assert len(deletions) == 1
        assert deletions[0].url.path == "/v2/api-keys/401"
        assert "python-httpx" in deletions[0].headers["user-agent"]
        assert not service.keys
        assert 101 in service.models


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE"])
def test_supplementary_server_probe_cannot_submit_a_write(method):
    with patch.object(live_smoke.http.client, "HTTPConnection") as connection:
        with pytest.raises(AssertionError, match="read-only"):
            live_smoke._request(
                "http://127.0.0.1/v2/models/10",
                token="test",
                method=method,
                expect_status={200, 204},
            )
    connection.assert_not_called()
