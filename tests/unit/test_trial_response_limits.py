from __future__ import annotations

import copy

import pytest

from gpustack_ctl.inference.trial_evidence import complete_trial_evidence
from tests.unit.cli_runtime_support import TrialService, prepare_baseline
from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_attributable_trials import trial_args
from tests.unit.test_valid_measurement_outcomes import MixedService


@pytest.fixture(scope="module", params=["trials-v1", "trials-v2"])
def measured_report(request, tmp_path_factory):
    directory = tmp_path_factory.mktemp(request.param)
    mixed = request.param == "trials-v2"
    service = prepare_baseline(directory, MixedService() if mixed else TrialService())
    args = trial_args(directory)
    args[args.index("--warmup") + 1] = "0"
    args.extend(["--iterations", "5", "--max-response-bytes", "1000000"])
    if mixed:
        args.append("--allow-sample-failures")
    code, result, _ = invoke(service.client, args, key="scoped-test")
    assert code == 0, result
    assert result["data"]["result_version"] == request.param
    return result["data"]


def test_complete_response_limits_keep_the_record_valid(measured_report):
    original = copy.deepcopy(measured_report)
    assert complete_trial_evidence(measured_report)
    assert measured_report == original


def test_default_total_and_line_budgets_can_differ(measured_report):
    report = copy.deepcopy(measured_report)
    report["response_limits"] = {
        "max_response_bytes": 2_000_000,
        "max_line_bytes": 262_144,
    }
    for trial in report["trials"]:
        trial["benchmark"]["load"].update(report["response_limits"])
    assert complete_trial_evidence(report)


def test_legacy_reports_without_any_response_limits_remain_valid(measured_report):
    report = copy.deepcopy(measured_report)
    del report["response_limits"]
    for trial in report["trials"]:
        del trial["benchmark"]["load"]["max_response_bytes"]
        del trial["benchmark"]["load"]["max_line_bytes"]
    original = copy.deepcopy(report)
    assert complete_trial_evidence(report)
    assert report == original


@pytest.mark.parametrize(
    "missing",
    ["top", "top_field", "top_null", "trial", "trial_field", "all_loads"],
)
def test_partial_response_limit_evidence_is_incomplete(measured_report, missing):
    report = copy.deepcopy(measured_report)
    if missing == "top":
        del report["response_limits"]
    elif missing == "top_field":
        del report["response_limits"]["max_line_bytes"]
    elif missing == "top_null":
        report["response_limits"] = None
    elif missing == "trial":
        load = report["trials"][1]["benchmark"]["load"]
        del load["max_response_bytes"], load["max_line_bytes"]
    elif missing == "trial_field":
        del report["trials"][1]["benchmark"]["load"]["max_response_bytes"]
    else:
        for trial in report["trials"]:
            load = trial["benchmark"]["load"]
            del load["max_response_bytes"], load["max_line_bytes"]
    assert not complete_trial_evidence(report)


@pytest.mark.parametrize("field", ["max_response_bytes", "max_line_bytes"])
@pytest.mark.parametrize("value", [None, 0, -1, True, 1.0, "1"])
@pytest.mark.parametrize("target", ["top", "trial"])
def test_response_limits_require_positive_integers(
    measured_report, field, value, target
):
    report = copy.deepcopy(measured_report)
    report["response_limits"] = {"max_response_bytes": 1, "max_line_bytes": 1}
    for trial in report["trials"]:
        trial["benchmark"]["load"].update(report["response_limits"])
    assert complete_trial_evidence(report)
    limits = (
        report["response_limits"]
        if target == "top"
        else report["trials"][1]["benchmark"]["load"]
    )
    limits[field] = value
    assert not complete_trial_evidence(report)


@pytest.mark.parametrize("field", ["max_response_bytes", "max_line_bytes"])
def test_one_trial_with_a_different_budget_invalidates_evidence(measured_report, field):
    report = copy.deepcopy(measured_report)
    report["trials"][1]["benchmark"]["load"][field] = 10
    assert not complete_trial_evidence(report)
