from __future__ import annotations

import copy
import json

import httpx
import pytest

from gpustack_ctl.runtime.vllm_runtime import unsupported_configuration
from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.recovery_workflow_support import invoke

MTP = {
    "enabled": True,
    "algorithm": "mtp",
    "num_draft_tokens": 2,
    "draft_model": None,
    "ngram_min_match_length": None,
    "ngram_max_match_length": None,
}


class MTPService(RuntimeService):
    def __init__(self):
        super().__init__()
        self.model["speculative_config"] = copy.deepcopy(MTP)

    def handler(self, request):
        if request.url.path.endswith("/logs"):
            response = super().handler(request)
            config = self.model["speculative_config"]
            observed = (
                "SpeculativeConfig(method='mtp', model='local', "
                f"num_spec_tokens={config['num_draft_tokens']})"
                if config and config.get("enabled")
                else "None"
            )
            return httpx.Response(
                200,
                text=response.text.replace(
                    "speculative_config=None", f"speculative_config={observed}"
                ),
            )
        return super().handler(request)


@pytest.mark.parametrize(
    "speculation",
    [None, {"enabled": False}, {**MTP, "num_draft_tokens": 1}, MTP],
)
def test_supported_speculation_changes_use_the_existing_value_validator(speculation):
    config = {
        "backend": "vLLM",
        "backend_parameters": [],
        "speculative_config": speculation,
    }
    assert unsupported_configuration(config, {"speculative_config": speculation}) == []


@pytest.mark.parametrize(
    "speculation",
    [
        {**MTP, "algorithm": "eagle3"},
        {**MTP, "num_draft_tokens": 0},
        {**MTP, "num_draft_tokens": True},
        {**MTP, "draft_model": {"source": "local_path", "local_path": "/draft"}},
    ],
)
def test_unimplemented_speculation_does_not_pass_runtime_support(speculation):
    config = {
        "backend": "vLLM",
        "backend_parameters": [],
        "speculative_config": speculation,
    }
    assert unsupported_configuration(config, {"speculative_config": speculation}) == [
        "speculative_config"
    ]


def exercise_mtp_change(cli, tmp_path):
    key_file = tmp_path / "inference.key"
    key_file.write_text("scoped-test\n")
    key_file.chmod(0o600)
    baseline = tmp_path / "baseline.json"
    cli("models", "snapshot", "create", "demo", "--save-to", str(baseline))
    plan_file = tmp_path / "candidate.json"
    planned = cli(
        "deploy",
        "plan",
        "--baseline-snapshot",
        str(baseline),
        "--change-json",
        json.dumps({"speculative_config": {**MTP, "num_draft_tokens": 1}}),
        "--save-to",
        str(plan_file),
    )
    plan = planned["data"]
    assert plan["status"] == "ready"
    assert plan["follow_up"]["candidate_verification"] == "preflight_observed"
    candidate_receipt = tmp_path / "candidate-receipt.json"
    cli(
        "deploy",
        "apply",
        "-f",
        str(plan_file),
        "--confirm",
        "--result-file",
        str(candidate_receipt),
    )
    rollout_file = tmp_path / "candidate-rollout.json"
    cli(
        "models",
        "rollout",
        "plan",
        "-f",
        str(candidate_receipt),
        "--save-to",
        str(rollout_file),
    )
    cli(
        "models",
        "rollout",
        "apply",
        "-f",
        str(rollout_file),
        "--confirm",
        "--allow-downtime",
        "--api-key-file",
        str(key_file),
        "--wait-timeout",
        "2",
    )
    verified = cli(
        "models",
        "runtime",
        "verify",
        "-f",
        str(candidate_receipt),
        "--rollout-file",
        str(rollout_file),
        "--api-key-file",
        str(key_file),
        "--wait-timeout",
        "2",
    )
    assert verified["data"]["runtime_configuration"]["status"] == "matched"
    restore_file = tmp_path / "restore.json"
    cli(
        "models",
        "restore-plan",
        "--snapshot-file",
        str(baseline),
        "--save-to",
        str(restore_file),
    )
    restore_receipt = tmp_path / "restore-receipt.json"
    cli(
        "deploy",
        "apply",
        "-f",
        str(restore_file),
        "--confirm",
        "--result-file",
        str(restore_receipt),
    )
    recovery_file = tmp_path / "recovery.json"
    cli(
        "models",
        "rollout",
        "plan",
        "-f",
        str(restore_receipt),
        "--purpose",
        "recovery",
        "--save-to",
        str(recovery_file),
    )
    cli(
        "models",
        "rollout",
        "apply",
        "-f",
        str(recovery_file),
        "--confirm",
        "--allow-downtime",
        "--wait-timeout",
        "2",
    )
    restored = cli(
        "models",
        "restore-verify",
        "-f",
        str(restore_receipt),
        "--rollout-file",
        str(recovery_file),
        "--api-key-file",
        str(key_file),
        "--wait-timeout",
        "2",
    )
    assert restored["data"]["restore_success"] is True


def test_mtp_candidate_activation_and_baseline_recovery(tmp_path):
    service = MTPService()

    def cli(*args):
        code, result, stderr = invoke(service.client, list(args), key="scoped-test")
        assert code == 0, (result, stderr)
        return result

    exercise_mtp_change(cli, tmp_path)
    assert service.model["speculative_config"]["num_draft_tokens"] == 2
    writes = [json.loads(r.content) for r in service.calls if r.method == "PUT"]
    assert [p["speculative_config"]["num_draft_tokens"] for p in writes] == [1, 2]


@pytest.mark.slow
def test_mtp_change_and_recovery_through_subprocess_and_http(tmp_path):
    service = MTPService()
    with http_cli(tmp_path, service) as (_, cli, _):
        exercise_mtp_change(cli, tmp_path)
    assert service.model["speculative_config"]["num_draft_tokens"] == 2
