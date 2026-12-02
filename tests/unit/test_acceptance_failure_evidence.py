"""Failed generation remains accounted in the public acceptance report."""

from __future__ import annotations

import pytest

from tests.unit.test_deployment_acceptance_cli import exercise

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "fault, status, uncertain",
    [("inference", 503, False), ("inference_lost", None, True)],
)
def test_failed_smoke_retains_request_evidence_and_independent_cleanup(
    tmp_path, fault, status, uncertain
):
    service, report = exercise(tmp_path, fault)
    assert report["passed"] is False
    smoke = report["smoke"]
    assert smoke["smoke_success"] is False
    assert smoke["request_count"] == 1
    assert smoke["route_id"] == report["target"]["route_id"] == 201
    assert smoke["http_status"] == status
    assert smoke["remote_consumption_unknown"] is uncertain
    assert (
        sum(
            r.method == "POST" and r.url.path == "/v1/chat/completions"
            for r in service.calls
        )
        == 1
    )
    assert (
        not service.models
        and not service.routes
        and not service.bindings
        and not service.keys
    )
    assert report["stages"]["cleanup_key"]["status"] == "passed"
    assert report["stages"]["cleanup_model"]["status"] == "passed"
