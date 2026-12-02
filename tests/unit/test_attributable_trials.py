"""Evidence-backed trials use the public benchmark interface, not a fake label."""

from __future__ import annotations

import json

import httpx
import pytest

from tests.unit.cli_runtime_support import TrialService, prepare_baseline
from tests.unit.recovery_workflow_support import invoke


def truncated_finish(reason):
    return (
        'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"' + reason + '"}]}\n\n'
        'data: {"choices":[],"usage":{"completion_tokens":2}}\n\ndata: [DONE]\n\n'
    )


def trial_args(tmp_path):
    return [
        "models",
        "benchmark",
        "--route",
        "demo",
        "--prompts-file",
        str(tmp_path / "prompts.txt"),
        "--snapshot-file",
        str(tmp_path / "baseline.json"),
        "--trials",
        "2",
        "--warmup",
        "1",
        "--max-duration",
        "20",
        "--api-key-stdin",
    ]


def test_baseline_trials_bind_runtime_and_count_warmup(tmp_path):
    service = prepare_baseline(tmp_path, TrialService())
    code, result, _ = invoke(service.client, trial_args(tmp_path), key="scoped-test")
    assert code == 0, result
    data = result["data"]
    assert data["result_version"] == "trials-v1"
    assert data["attribution"] == "verified_single_target"
    assert data["inference_requests"] == 4
    assert len(data["trials"]) == 2
    before = data["trials"][0]["runtime_before"]
    after = data["trials"][0]["runtime_after"]
    assert before["binding"] == after["binding"]
    assert before["instances"][0]["generation"] == after["instances"][0]["generation"]
    assert before["instances"][0]["checks"] == after["instances"][0]["checks"]
    assert (
        before["instances"][0]["log_observation"]["observed_at"]
        <= after["instances"][0]["log_observation"]["observed_at"]
    )
    assert data["comparison"]["status"] == "inconclusive"
    assert all(r.method in {"GET", "POST"} for r in service.calls)


@pytest.mark.parametrize("failure", ["generation", "target", "configuration"])
def test_trial_drift_preserves_paid_samples_but_refuses_attribution(tmp_path, failure):
    service = prepare_baseline(tmp_path, TrialService())
    if failure == "generation":
        service.inference_hook = lambda: service.instances[0].update(restart_count=1)
    elif failure == "target":
        service.inference_hook = lambda: service.targets[0].update(weight=5)
    else:
        service.inference_hook = lambda: service.model["meta"].update(max_model_len=123)
    code, result, _ = invoke(service.client, trial_args(tmp_path), key="scoped-test")
    assert code == 6, result
    assert result["data"]["trial_success"] is False
    assert result["data"]["attribution"] == "inconclusive"
    assert result["data"]["inference_requests"] == 2
    assert len(result["data"]["trials"]) == 1


@pytest.mark.parametrize(
    "failure",
    ["fallback", "multiple_targets", "missing_logs", "wrong_route", "invalid_timeout"],
)
def test_missing_attribution_evidence_sends_no_inference(tmp_path, failure):
    service = prepare_baseline(tmp_path, TrialService())
    args = trial_args(tmp_path)
    if failure == "fallback":
        service.targets[0]["fallback_status_codes"] = [500]
    elif failure == "multiple_targets":
        service.targets.append({**service.targets[0], "id": 9, "model_id": 99})
    elif failure == "missing_logs":
        service.log_mode = "missing"
    elif failure == "wrong_route":
        args[args.index("demo")] = "other"
    else:
        args[args.index("20")] = "nan"
    code, result, _ = invoke(service.client, args, key="scoped-test")
    assert code in {2, 6}, result
    assert not any(r.method == "POST" for r in service.calls)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--iterations", "0"],
        ["--concurrency", "0"],
        ["--max-tokens", "0"],
        ["--timeout", "0"],
    ],
)
def test_invalid_trial_workload_reports_zero_known_requests(tmp_path, arguments):
    service = prepare_baseline(tmp_path, TrialService())
    code, result, _ = invoke(
        service.client, trial_args(tmp_path) + arguments, key="scoped-test"
    )
    assert code == 2, result
    assert result["data"]["inference_requests"] == 0
    assert result["data"]["remote_consumption_unknown"] is False
    assert result["data"]["trials"] == []
    assert not any(r.method == "POST" for r in service.calls)


@pytest.mark.parametrize("with_facts", [False, True])
def test_trial_failure_retains_prior_counts_and_unknown(
    tmp_path, monkeypatch, with_facts
):
    from gpustack_ctl.core.errors import APIError
    from gpustack_ctl.inference.benchmark import run_benchmark

    service = prepare_baseline(tmp_path, TrialService())
    calls = 0

    def measure(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return run_benchmark(*args, **kwargs)
        raise APIError(
            "Measurement failed.",
            details={"request_count": 1, "remote_consumption_unknown": True}
            if with_facts
            else {},
        )

    monkeypatch.setattr(
        "gpustack_ctl.inference.trial_measurement.run_benchmark", measure
    )
    code, result, _ = invoke(service.client, trial_args(tmp_path), key="scoped-test")
    assert code == 4, result
    assert result["data"]["inference_requests"] == (3 if with_facts else 2)
    assert result["data"]["remote_consumption_unknown"] is True
    assert len(result["data"]["trials"]) == 1


def test_all_truncated_samples_do_not_claim_verified_attribution(tmp_path):
    from gpustack_ctl.inference.trial_evidence import complete_trial_evidence

    service = prepare_baseline(tmp_path, TrialService())
    service.inference_hook = None

    def truncated_handler(request):
        if request.url.path == "/v1/chat/completions" and json.loads(
            request.content
        ).get("stream"):
            service.calls.append(request)
            return httpx.Response(200, text=truncated_finish("length"))
        return TrialService.handler(service, request)

    service.handler = truncated_handler
    code, result, _ = invoke(service.client, trial_args(tmp_path), key="scoped-test")
    assert code == 0, result
    data = result["data"]
    assert data["trial_success"] is True
    assert data["attribution"] == "inconclusive"
    assert data["attribution_reason"] == "truncated_samples_only"
    assert complete_trial_evidence(data) is True


@pytest.mark.parametrize("inject_failure", [False, True])
def test_all_truncated_samples_with_allow_sample_failures_keep_valid_evidence(
    tmp_path, inject_failure
):
    from gpustack_ctl.inference.trial_evidence import complete_trial_evidence

    service = prepare_baseline(tmp_path, TrialService())
    service.inference_hook = None
    stream_calls = 0

    def truncated_handler(request):
        nonlocal stream_calls
        if request.url.path == "/v1/chat/completions" and json.loads(
            request.content
        ).get("stream"):
            stream_calls += 1
            service.calls.append(request)
            # With warmup=0 and iterations=2, fail the 2nd measurement sample per trial.
            if inject_failure and stream_calls % 2 == 0:
                return httpx.Response(400)
            return httpx.Response(200, text=truncated_finish("length"))
        return TrialService.handler(service, request)

    service.handler = truncated_handler
    args = trial_args(tmp_path)
    args[args.index("--warmup") + 1] = "0"
    args.extend(["--iterations", "2", "--allow-sample-failures"])
    code, result, _ = invoke(service.client, args, key="scoped-test")
    assert code == 0, result
    data = result["data"]
    assert data["result_version"] == "trials-v2"
    assert data["measurement_valid"] is True
    assert data["trial_success"] is (not inject_failure)
    assert data["attribution"] == "inconclusive"
    assert data["attribution_reason"] == "truncated_samples_only"
    assert complete_trial_evidence(data) is True


def test_complete_trial_evidence_rejects_unbacked_inconclusive_attribution(tmp_path):
    import copy

    from gpustack_ctl.inference.trial_evidence import complete_trial_evidence

    service = prepare_baseline(tmp_path, TrialService())
    code, result, _ = invoke(service.client, trial_args(tmp_path), key="scoped-test")
    assert code == 0, result
    normal_report = result["data"]
    assert complete_trial_evidence(normal_report) is True

    # Inconclusive without truncated_samples_only must still be rejected.
    plain_inconclusive = copy.deepcopy(normal_report)
    plain_inconclusive["attribution"] = "inconclusive"
    assert complete_trial_evidence(plain_inconclusive) is False

    # Claiming truncated_samples_only when samples finished normally must be rejected.
    forged_truncated = copy.deepcopy(normal_report)
    forged_truncated["attribution"] = "inconclusive"
    forged_truncated["attribution_reason"] = "truncated_samples_only"
    assert complete_trial_evidence(forged_truncated) is False

    # Even if counts.truncated is forged, sample finish_reason mismatch must be rejected.
    for trial in forged_truncated["trials"]:
        trial["benchmark"]["counts"]["truncated"] = trial["benchmark"]["counts"][
            "succeeded"
        ]
    assert complete_trial_evidence(forged_truncated) is False


def test_run_trials_emits_on_progress_and_ignores_callback_errors(tmp_path):
    from gpustack_ctl.inference.trial_measurement import run_trials

    service = prepare_baseline(tmp_path, TrialService())
    snapshot = json.loads((tmp_path / "baseline.json").read_text(encoding="utf-8"))
    events: list[str] = []

    report, warnings = run_trials(
        service.client,
        snapshot=snapshot,
        trials=2,
        trial_seconds=10.0,
        management_base_url="https://fixture.invalid",
        route_name="demo",
        api_key="scoped-test",
        prompts=["Reply OK."],
        iterations=1,
        concurrency=1,
        warmup=1,
        max_tokens=16,
        timeout_seconds=10.0,
        max_duration_seconds=20.0,
        dataset_digest="0" * 64,
        on_progress=events.append,
    )
    assert warnings == []
    assert report["trial_success"] is True
    assert any("Trial 1/2: measuring runtime" in msg for msg in events)
    assert any("Trial 2/2: measuring runtime" in msg for msg in events)
    assert any("Trial 1/2: Warmup 1 sample" in msg for msg in events)

    def broken(_msg: str) -> None:
        raise RuntimeError("progress listener failed")

    resilient, _ = run_trials(
        service.client,
        snapshot=snapshot,
        trials=2,
        trial_seconds=10.0,
        management_base_url="https://fixture.invalid",
        route_name="demo",
        api_key="scoped-test",
        prompts=["Reply OK."],
        iterations=1,
        concurrency=1,
        warmup=0,
        max_tokens=16,
        timeout_seconds=10.0,
        max_duration_seconds=20.0,
        dataset_digest="0" * 64,
        on_progress=broken,
    )
    assert resilient["trial_success"] is True
