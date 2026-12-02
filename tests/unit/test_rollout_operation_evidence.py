"""One rollout's report distinguishes inference from uncertain instance writes."""

from __future__ import annotations

import json

import pytest

from tests.unit.cli_runtime_support import RuntimeService, candidate, http_cli
from tests.unit.rollout_support import Service
from tests.unit.test_recovery_rollout_cli import cli as inline_cli

pytestmark = pytest.mark.slow


def reviewed_rollout(cli, directory):
    plan = candidate(cli, directory)
    receipt = directory / "apply.json"
    cli("deploy", "apply", "--plan-file", plan, "--confirm", "--result-file", receipt)
    journal = directory / "rollout.json"
    cli(
        "models",
        "rollout",
        "plan",
        "--plan-file",
        plan,
        "--apply-result-file",
        receipt,
        "--save-to",
        journal,
    )
    return journal


def run_rollout(cli, journal, *, expected=0):
    return cli(
        "models",
        "rollout",
        "apply",
        "--rollout-file",
        journal,
        "--confirm",
        "--allow-downtime",
        "--wait-timeout",
        10,
        "--wait-interval",
        0.01,
        expected=expected,
    )


def test_cli_lost_delete_preserves_successful_preflight_and_resumes_without_replay(
    tmp_path,
):
    with http_cli(tmp_path) as (service, cli, environment):
        journal = reviewed_rollout(cli, tmp_path)
        service.calls.clear()
        service.drop_delete_response = True
        failed = run_rollout(cli, journal, expected=6)
        assert sum(r.method == "POST" for r in service.calls) == 1
        assert sum(r.method == "DELETE" for r in service.calls) == 1
        report = failed["data"]
        assert report["operation_phase"] == "deletion"
        assert report.get("runtime_verification") is None
        assert report["inference_requests"] == 1
        assert report["remote_consumption_unknown"] is False
        assert report["smoke"]["smoke_success"] is True
        assert report["remote_write"] is True
        assert report["deletion_attempts"] == [
            {"instance_id": 20, "request_outcome": "unknown"}
        ]
        assert report["rollout"]["deletions"] == {"20": "intent"}
        assert report["runtime_configuration"]["status"] == "unknown"
        assert "restore_success" not in report and "runtime_success" not in report
        assert json.loads(journal.read_text())["deletions"] == {"20": "intent"}

        environment.pop("GPUSTACK_INFERENCE_API_KEY")
        service.calls.clear()
        resumed = run_rollout(cli, journal)["data"]
        assert resumed["rollout"]["phase"] == "complete"
        assert resumed["inference_requests"] == 0
        assert resumed["remote_consumption_unknown"] is False
        assert resumed["deletion_attempts"] == []
        assert resumed["remote_write"] is False
        assert all(r.method == "GET" for r in service.calls)


@pytest.mark.parametrize(
    "failure,exit_code,requests,unknown",
    [
        ("observation", 6, 0, False),
        ("denied", 4, 1, False),
        ("lost_inference", 4, 1, True),
        ("post_smoke_drift", 6, 1, False),
    ],
)
def test_cli_preflight_failure_reports_known_inference_without_deleting(
    tmp_path,
    failure,
    exit_code,
    requests,
    unknown,
):
    class FaultService(RuntimeService):
        drift_after_smoke = False

        def handler(self, request):
            result = super().handler(request)
            if request.url.path == "/v1/chat/completions" and self.drift_after_smoke:
                self.instances[0]["restart_count"] += 1
            return result

    with http_cli(tmp_path, FaultService()) as (service, cli, _):
        journal = reviewed_rollout(cli, tmp_path)
        service.calls.clear()
        if failure == "observation":
            service.model["meta"]["max_model_len"] = 1024
        elif failure == "denied":
            service.key_ok = False
        elif failure == "lost_inference":
            service.drop_inference_response = True
        else:
            service.drift_after_smoke = True
        failed = run_rollout(cli, journal, expected=exit_code)
        report = failed["data"]
        assert sum(r.method == "POST" for r in service.calls) == requests
        assert not any(r.method == "DELETE" for r in service.calls)
        assert report["inference_requests"] == requests
        assert report["remote_consumption_unknown"] is unknown
        assert report["remote_write"] is False
        assert report["deletion_attempts"] == []
        assert report["rollout"]["deletions"] == {"20": "pending"}
        if requests:
            assert report["smoke"]["smoke_success"] is (failure == "post_smoke_drift")
        else:
            assert "smoke" not in report


@pytest.mark.parametrize("phase", ["during_smoke", "after_smoke"])
def test_cli_interrupt_keeps_completed_or_unknown_inference(tmp_path, phase):
    class InterruptedService(Service):
        interrupt_enabled = False
        interrupt_read = False

        def handler(self, request):
            if self.interrupt_read and request.method == "GET":
                self.interrupt_read = False
                raise KeyboardInterrupt
            if self.interrupt_enabled and request.url.path == "/v1/chat/completions":
                if phase == "during_smoke":
                    self.calls.append(request)
                    raise KeyboardInterrupt
                result = super().handler(request)
                self.interrupt_read = True
                return result
            return super().handler(request)

    service = InterruptedService()
    try:
        _, _, journal = service.prepare(tmp_path)
        service.interrupt_enabled = True
        service.calls.clear()
        code, result, _ = inline_cli(
            service,
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            journal,
            "--confirm",
            "--allow-downtime",
            "--api-key-stdin",
            key="scoped-test",
        )
        assert code == 6, result
        assert sum(r.method == "POST" for r in service.calls) == 1
        assert not any(r.method == "DELETE" for r in service.calls)
        report = result["data"]
        assert report["inference_requests"] == 1
        assert report["remote_consumption_unknown"] is (phase == "during_smoke")
        assert report["smoke"]["smoke_success"] is (phase == "after_smoke")
        assert report["remote_write"] is False
    finally:
        service.http.close()


@pytest.mark.parametrize(
    "outcome,expected_exit", [("lost", 6), ("rejected", 4), ("success", 2)]
)
def test_cli_journal_failure_preserves_delete_outcome_and_known_smoke(
    tmp_path, monkeypatch, outcome, expected_exit
):
    def disk_unavailable(*args, **kwargs):
        raise OSError("simulated journal disk failure")

    class FailingJournalService(Service):
        def handler(self, request):
            if request.method == "DELETE":
                monkeypatch.setattr(
                    "gpustack_ctl.runtime.rollout_store.os.replace", disk_unavailable
                )
            return super().handler(request)

    service = FailingJournalService()
    try:
        _, _, journal = service.prepare(tmp_path)
        service.mode = outcome
        service.calls.clear()
        code, result, _ = inline_cli(
            service,
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            journal,
            "--confirm",
            "--allow-downtime",
            "--api-key-stdin",
            key="scoped-test",
        )
        assert code == expected_exit, result
        if outcome == "lost":
            assert (
                result["errors"][0]["details"]["reason"]
                == "rollout_delete_outcome_unknown"
            )
        elif outcome == "rejected":
            assert result["errors"][0]["code"] == "remote_access_denied"
        report = result["data"]
        assert report["inference_requests"] == 1
        assert report["remote_consumption_unknown"] is False
        assert report["smoke"]["smoke_success"] is True
        assert report["journal_persistence"] == "unknown"
        assert report["journal_error"]["reason"] == "rollout_record_write_failed"
        assert report["deletion_attempts"] == [
            {
                "instance_id": 20,
                "request_outcome": {
                    "lost": "unknown",
                    "rejected": "failed",
                    "success": "succeeded",
                }[outcome],
            }
        ]
        assert json.loads(journal.read_text())["deletions"] == {"20": "intent"}
        assert sum(r.method == "POST" for r in service.calls) == 1
        assert sum(r.method == "DELETE" for r in service.calls) == 1
    finally:
        service.http.close()


def test_cli_failed_intent_save_never_sends_delete_and_retains_smoke(
    tmp_path, monkeypatch
):
    service = Service()
    try:
        _, _, journal = service.prepare(tmp_path)
        service.calls.clear()

        def disk_unavailable(*args, **kwargs):
            raise OSError("disk unavailable")

        monkeypatch.setattr(
            "gpustack_ctl.runtime.rollout_store.os.replace", disk_unavailable
        )
        code, result, _ = inline_cli(
            service,
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            journal,
            "--confirm",
            "--allow-downtime",
            "--api-key-stdin",
            key="scoped-test",
        )
        assert code == 2, result
        report = result["data"]
        assert report["operation_phase"] == "write_intent"
        assert report["inference_requests"] == 1
        assert report["smoke"]["smoke_success"] is True
        assert report["remote_write"] is False and report["deletion_attempts"] == []
        assert report["journal_persistence"] == "unknown"
        assert json.loads(journal.read_text())["deletions"] == {"20": "pending"}
        assert sum(r.method == "POST" for r in service.calls) == 1
        assert not any(r.method == "DELETE" for r in service.calls)
    finally:
        service.http.close()


def test_pretty_rollout_error_shows_completed_inference_and_unknown_delete(tmp_path):
    service = Service()
    try:
        _, _, journal = service.prepare(tmp_path)
        service.mode = "lost"
        code, stdout, text = inline_cli(
            service,
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            journal,
            "--confirm",
            "--allow-downtime",
            "--api-key-stdin",
            key="scoped-test",
            pretty=True,
        )
        assert code == 6
        assert stdout == ""
        assert "inference_requests: 1" in text
        assert "smoke_success: true" in text
        assert "deletion_attempts" in text and "unknown" in text
        assert "operation_phase: deletion" in text
    finally:
        service.http.close()
