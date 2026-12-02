"""A new no-op cannot replace runtime proof or replay an uncertain deletion."""

from __future__ import annotations

import json

import pytest

from tests.unit.cli_runtime_support import candidate, http_cli, save

pytestmark = pytest.mark.slow


def test_lost_restore_then_noop_replans_and_observes_original_rollout(tmp_path):
    with http_cli(tmp_path) as (service, cli, environment):
        baseline = tmp_path / "baseline.json"
        cli("models", "snapshot", "create", "--route", "demo", "--save-to", baseline)
        plan = candidate(cli, tmp_path)
        applied = save(
            tmp_path / "candidate-apply.json",
            cli("deploy", "apply", "--plan-file", plan, "--confirm"),
        )
        candidate_rollout = tmp_path / "candidate-rollout.json"
        cli(
            "models",
            "rollout",
            "plan",
            "--plan-file",
            plan,
            "--apply-result-file",
            applied,
            "--save-to",
            candidate_rollout,
        )
        cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            candidate_rollout,
            "--confirm",
            "--allow-downtime",
            "--wait-timeout",
            10,
        )
        cli(
            "models",
            "runtime",
            "verify",
            "--plan-file",
            plan,
            "--apply-result-file",
            applied,
            "--rollout-file",
            candidate_rollout,
        )
        assert service.runtime_contexts[service.instances[0]["id"]] == 131072

        restore = save(
            tmp_path / "restore.json",
            cli("models", "restore-plan", "--snapshot-file", baseline),
        )
        service.drop_put_response = True
        lost = cli("deploy", "apply", "--plan-file", restore, "--confirm", expected=6)
        lost_file = tmp_path / "lost-restore.json"
        save(lost_file, lost)
        original_receipt = lost_file.read_bytes()
        assert lost["errors"][0]["details"]["request_outcome"] == "unknown"
        status = cli("models", "status", "--id", 10)["data"]
        assert status["model"]["meta"]["max_model_len"] == 262144

        noop = cli("models", "restore-plan", "--snapshot-file", baseline)
        assert noop["data"]["plan"]["status"] == "no_changes"
        noop_file = save(tmp_path / "noop.json", noop)
        noop_applied = cli("deploy", "apply", "--plan-file", noop_file, "--confirm")
        assert noop_applied["data"]["write_performed"] is False
        noop_receipt = save(tmp_path / "noop-apply.json", noop_applied)
        before = len(service.calls)
        rejected = cli(
            "models",
            "restore-verify",
            "--plan-file",
            noop_file,
            "--apply-result-file",
            noop_receipt,
            expected=6,
        )
        assert (
            rejected["errors"][0]["details"]["reason"]
            == "runtime_configuration_mismatched"
        )
        assert all(request.method == "GET" for request in service.calls[before:])
        assert service.runtime_contexts[service.instances[0]["id"]] == 131072

        journal = tmp_path / "recovery-rollout.json"
        cli(
            "models",
            "rollout",
            "plan",
            "--purpose",
            "recovery",
            "--snapshot-file",
            baseline,
            "--plan-file",
            noop_file,
            "--apply-result-file",
            noop_receipt,
            "--save-to",
            journal,
        )
        original_spec = json.loads(journal.read_text())["spec"]
        environment.pop("GPUSTACK_INFERENCE_API_KEY")
        service.drop_delete_response = True
        cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            journal,
            "--confirm",
            "--allow-downtime",
            "--wait-timeout",
            10,
            expected=6,
        )
        before = len(service.calls)
        cli("models", "rollout", "status", "--rollout-file", journal)
        continued = cli(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            journal,
            "--observation-only",
            "--confirm",
            "--allow-downtime",
            "--wait-timeout",
            10,
        )
        assert continued["data"]["remote_write"] is False
        assert continued["data"]["inference_requests"] == 0
        assert all(request.method == "GET" for request in service.calls[before:])
        assert json.loads(journal.read_text())["spec"] == original_spec

        environment["GPUSTACK_INFERENCE_API_KEY"] = "scoped-test"
        verified = cli(
            "models",
            "restore-verify",
            "--plan-file",
            noop_file,
            "--apply-result-file",
            noop_receipt,
            "--rollout-file",
            journal,
        )
        assert verified["data"]["restore_success"] is True
        assert service.runtime_contexts[service.instances[0]["id"]] == 262144
        current_only = cli(
            "models",
            "restore-verify",
            "--plan-file",
            noop_file,
            "--apply-result-file",
            noop_receipt,
        )
        assert current_only["data"]["restore_success"] is True
        assert current_only["data"]["instance_replacement"] == "not_required"
        assert lost_file.read_bytes() == original_receipt
        assert sum(request.method == "PUT" for request in service.calls) == 2
        assert [
            request.url.path for request in service.calls if request.method == "DELETE"
        ] == ["/v2/model-instances/20", "/v2/model-instances/120"]
