"""Environment evidence around trials through the public benchmark CLI."""

from __future__ import annotations

import json

import httpx
import pytest

from tests.unit.cli_runtime_support import prepare_baseline
from tests.unit.configuration_support import startup_logs
from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_attributable_trials import TrialService, trial_args


class VersionedService(TrialService):
    version = "2.2.3"

    def handler(self, request):
        response = super().handler(request)
        if request.url.path == "/openapi.json":
            document = response.json()
            document["info"] = {"title": "GPUStack", "version": self.version}
            return httpx.Response(200, json=document)
        return response


def test_trial_reads_server_version_with_scoped_source_and_timestamp(tmp_path):
    service = prepare_baseline(tmp_path, VersionedService())
    code, result, _ = invoke(service.client, trial_args(tmp_path), key="scoped-test")
    assert code == 0, result
    report = result["data"]
    assert report["environment"]["server_version"] == "2.2.3"
    for trial in report["trials"]:
        for field in ("environment_before", "environment_after"):
            evidence = trial[field]
            assert evidence["server_version"] == "2.2.3"
            assert evidence["status"] == "observed"
            assert evidence["source"] == "openapi.info.version"
            assert evidence["observed_at"]
    assert "server_version_unobserved" not in report["comparison"]["reasons"]
    assert report["comparison"]["status"] == "inconclusive"


@pytest.mark.parametrize(
    "version,reason",
    [("2.2.4", "trial_environment_drift"), (None, "trial_environment_unverifiable")],
)
def test_version_drift_or_lost_evidence_preserves_paid_trial_and_stops(
    tmp_path, version, reason
):
    service = prepare_baseline(tmp_path, VersionedService())
    service.inference_hook = lambda: setattr(service, "version", version)
    code, result, _ = invoke(service.client, trial_args(tmp_path), key="scoped-test")
    assert code == 6, result
    report = result["data"]
    assert report["reason"] == reason
    assert report["trial_success"] is False
    assert report["inference_requests"] == 2
    assert len(report["trials"]) == 1
    assert report["trials"][0]["benchmark"]["counts"]["succeeded"] == 1


@pytest.mark.parametrize(
    "version", [None, {"secret": "private-value"}, "private-value"]
)
def test_unavailable_or_unsafe_version_remains_unknown_without_disclosing_value(
    tmp_path, version
):
    service = VersionedService()
    service.version = version
    service = prepare_baseline(tmp_path, service)
    code, result, _ = invoke(service.client, trial_args(tmp_path), key="scoped-test")
    assert code == 0, result
    report = result["data"]
    assert report["environment"]["server_version"] is None
    assert report["trials"][0]["environment_before"]["status"] == "unknown"
    assert "server_version_unobserved" in report["comparison"]["reasons"]
    assert "private-value" not in json.dumps(report)


@pytest.mark.parametrize("logged", ["v0.28.0-custom", "unrecognized-build"])
def test_actual_backend_version_is_separate_from_configuration(tmp_path, logged):
    class BackendVersionService(VersionedService):
        def handler(self, request):
            if request.url.path.endswith("/logs"):
                self.calls.append(request)
                return httpx.Response(
                    200, text=startup_logs(262144).replace("v0.28.0", logged)
                )
            return super().handler(request)

    service = BackendVersionService()
    service.model["backend_version"] = "9.9.9-custom"
    service = prepare_baseline(tmp_path, service)
    code, result, _ = invoke(service.client, trial_args(tmp_path), key="scoped-test")
    assert code == 0, result
    report = result["data"]
    environment = report["environment"]
    assert environment["configured_backend_version"] == "9.9.9-custom"
    assert environment["backend_version"] == (
        logged if logged.startswith("v0") else None
    )
    assert environment["backend_build_identity"] == "unknown"
    for trial in report["trials"]:
        for side in ("runtime_before", "runtime_after"):
            evidence = trial[side]["instances"][0]["backend_version_evidence"]
            assert evidence["source"] == "engine_initialization.version"
            assert evidence["status"] == (
                "observed" if logged.startswith("v0") else "unknown"
            )
            assert trial[side]["status"] == "matched"
    assert "unrecognized-build" not in json.dumps(report)
