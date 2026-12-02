"""Known failed requests are observations, not missing measurement evidence."""

from __future__ import annotations

import copy
import json

import httpx
import pytest

from tests.unit.cli_runtime_support import prepare_baseline
from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_attributable_trials import TrialService, trial_args


class MixedService(TrialService):
    def __init__(self):
        super().__init__()
        self.requests = 0

    def handler(self, request):
        if request.url.path == "/v1/chat/completions" and json.loads(
            request.content
        ).get("stream"):
            self.requests += 1
            if self.requests % 5 == 0:
                self.calls.append(request)
                return httpx.Response(400)
        return super().handler(request)


@pytest.mark.parametrize("strict", [False, True])
def test_complete_mixed_measurement_preserves_failures_and_optional_strict_exit(
    tmp_path, strict
):
    service = prepare_baseline(tmp_path, MixedService())
    args = trial_args(tmp_path)
    args[args.index("--warmup") + 1] = "0"
    args.extend(["--iterations", "5", "--allow-sample-failures"])
    if strict:
        args.append("--require-success")
    code, result, _ = invoke(service.client, args, key="scoped-test")
    assert code == (4 if strict else 0), result
    report = result["data"]
    assert report["result_version"] == "trials-v2"
    assert report["measurement_valid"] is True
    assert report["trial_success"] is False
    assert report["outcomes"] == {
        "planned": 10,
        "succeeded": 8,
        "failed": 2,
        "success_rate": 0.8,
    }
    assert report["inference_requests"] == service.requests == 10
    assert all(len(t["benchmark"]["samples"]) == 5 for t in report["trials"])
    assert report["metric_scope"]["latency"] == "successful_requests_only"


def test_incomplete_or_unidentified_failed_samples_cannot_qualify_as_valid(tmp_path):
    from gpustack_ctl.inference.trial_evidence import complete_trial_evidence

    service = prepare_baseline(tmp_path, MixedService())
    args = trial_args(tmp_path)
    args[args.index("--warmup") + 1] = "0"
    args.extend(["--iterations", "5", "--allow-sample-failures"])
    code, result, _ = invoke(service.client, args, key="scoped-test")
    assert code == 0
    assert complete_trial_evidence(result["data"])
    for fault in (
        "missing_reason",
        "unknown_consumption",
        "duplicate_ordinal",
        "counter_mismatch",
    ):
        report = copy.deepcopy(result["data"])
        benchmark = report["trials"][0]["benchmark"]
        if fault == "missing_reason":
            benchmark["samples"][-1]["error"] = {}
        elif fault == "unknown_consumption":
            benchmark["samples"][-1]["error"]["reason"] = "timeout_or_transport_failure"
        elif fault == "duplicate_ordinal":
            benchmark["samples"][-1]["ordinal"] = 0
        else:
            benchmark["counts"]["failed"] = 0
        assert not complete_trial_evidence(report), fault


def test_pretty_mixed_result_explains_scope_and_failures(tmp_path):
    service = prepare_baseline(tmp_path, MixedService())
    args = trial_args(tmp_path)
    args[args.index("--warmup") + 1] = "0"
    args.extend(["--iterations", "5", "--allow-sample-failures"])
    code, text, _ = invoke(service.client, args, key="scoped-test", pretty=True)
    assert code == 0
    assert (
        "measurement_valid" in text
        and "outcomes" in text
        and "successful_requests_only" in text
    )
