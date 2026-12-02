"""Creation facts survive expiration of the configuration-read deadline."""

import json
import time

import pytest

from tests.unit.cli_runtime_support import http_cli
from tests.unit.deployment_cli_support import AssessedDeploymentService, plan

pytestmark = pytest.mark.slow


class SlowConfigurationService(AssessedDeploymentService):
    def handler(self, request):
        if request.method == "GET" and request.url.path == "/v2/models/101":
            time.sleep(10.5)
        return super().handler(request)


def test_configuration_deadline_keeps_created_identity_and_private_receipt(tmp_path):
    with http_cli(tmp_path, SlowConfigurationService()) as (service, cli, _):
        plan(cli, tmp_path)
        receipt = tmp_path / "timeout-receipt.json"
        result = cli(
            "deploy",
            "apply",
            "--plan-file",
            tmp_path / "plan.json",
            "--confirm",
            "--result-file",
            receipt,
            expected=4,
        )
        assert result["errors"][0]["code"] == "deployment_configuration_unverified"
        assert result["errors"][0]["details"]["cause_code"] == "ReadDeadlineExpired"
        assert result["data"]["model"]["id"] == 101
        assert result["data"]["request_outcome"] == "succeeded"
        assert result["data"]["verification"]["configuration"] == "unknown"
        assert result["data"]["verification"]["runtime"] == "not_checked"
        assert result["data"]["evaluation_requests"] == 1
        assert json.loads(receipt.read_text())["data"] == result["data"]
        assert 101 in service.models
        assert [
            (r.method, r.url.path)
            for r in service.wire_calls
            if r.method in {"POST", "PUT", "DELETE"}
            and not r.url.path.endswith("/model-evaluations")
        ] == [("POST", "/v2/models")]
