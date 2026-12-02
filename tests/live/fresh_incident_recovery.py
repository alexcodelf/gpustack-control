"""Explicit recovery of a run-owned failed candidate, without replaying its write.

The original update journal remains evidence. Recovery has its own reviewed
restore plan and may replace only the freshly observed failed generation.
"""

from __future__ import annotations

import hashlib
import json

from tests.live.fresh_cli_support import FreshRun, require


def verify_recovered_baseline(run: FreshRun) -> None:
    """Exercise runtime verify with a restore plan; do not certify the failed candidate."""

    def verify():
        plan_file = run.directory / "incident-restore-plan.json"
        document = json.loads(plan_file.read_text())
        plan = document.get("data", document)
        plan = plan.get("plan", plan)
        require(
            plan["plan_kind"] == "restore", "This case requires the actual restore plan"
        )
        data = run.data(
            "models",
            "runtime",
            "verify",
            "--plan-file",
            plan_file,
            "--apply-result-file",
            run.directory / "incident-restore-receipt.json",
            "--rollout-file",
            run.directory / "incident-recovery-rollout.json",
            "--api-key-file",
            run.state["facts"]["inference_key_file"],
            "--wait-timeout",
            30,
            "--smoke-timeout",
            30,
            "--smoke-max-tokens",
            32,
            effect="inference",
            timeout=85,
        )
        # The native result's success field follows the plan kind, not the command spelling.
        require(
            data.get("restore_success") is True
            and data.get("verification_phase") == "completed",
            "Recovered baseline verification is incomplete",
        )
        require(
            data["configuration"]["status"] == "matched"
            and data["runtime_configuration"]["status"] == "matched",
            "Recovered configuration or runtime did not match",
        )
        require(
            data.get("inference_request_count") == 1,
            "Expected one actual restricted inference request",
        )
        return {
            "restore_success": True,
            "configuration": "matched",
            "runtime": "matched",
            "inference_request_count": 1,
            "scope": "Recovered original baseline only; failed candidate activation remains unverified",
        }

    run.case(
        "models runtime verify",
        "Positive runtime verification of the restored baseline; candidate path remains unverified",
        verify,
        success_status="partial",
    )


def recover_failed_candidate(run: FreshRun) -> None:
    model = run.owned("models", "model")
    snapshot_file = run.directory / "baseline-snapshot.json"
    snapshot = json.loads(snapshot_file.read_text())
    require(
        snapshot.get("restoration_complete") is True,
        "Incident recovery needs the original complete baseline",
    )
    require(
        snapshot["identity"]["model_id"] == model["id"],
        "Baseline targets another model",
    )
    original = run.directory / "runtime-rollout.json"
    original_hash = hashlib.sha256(original.read_bytes()).hexdigest()
    prior = json.loads(original.read_text())
    require(
        prior["spec"]["identity"]["model_id"] == model["id"],
        "Original journal targets another model",
    )
    require(
        all(value in {"accepted", "gone"} for value in prior["deletions"].values()),
        "Unresolved original deletions require observation, not a replacement plan",
    )
    observed = run.data("models", "rollout", "status", "--rollout-file", original)
    old_ids = {item["id"] for item in prior["spec"]["old_instances"]}
    current_ids = {item["id"] for item in observed["current_instances"]}
    require(
        not old_ids & current_ids, "Original deletion has not been observed complete"
    )
    require(current_ids, "No attributable failed generation to recover")
    run.state["facts"]["incident_recovery"] = {
        "original_journal": str(original),
        "original_sha256": original_hash,
        "old_ids": sorted(old_ids),
        "observed_new_ids": sorted(current_ids),
        "scope": "Explicit original-baseline restoration, not another candidate or deletion replay",
    }
    run.persist()
    plan_file = run.directory / "incident-restore-plan.json"
    receipt_file = run.directory / "incident-restore-receipt.json"
    journal_file = run.directory / "incident-recovery-rollout.json"

    def plan():
        data = run.data(
            "models",
            "restore-plan",
            "--snapshot-file",
            snapshot_file,
            "--save-to",
            plan_file,
        )
        value = data["plan"]
        require(
            value["plan_kind"] == "restore"
            and value["configuration_after"] == snapshot["configuration"],
            "Incident plan must restore the exact original baseline",
        )
        require(
            value["target_identity"]["model_id"] == model["id"],
            "Restore plan identity changed",
        )
        return {
            "plan_id": value["plan_id"],
            "plan_hash": value["plan_hash"],
            "baseline_exact": True,
        }

    if not run.case(
        "models restore-plan",
        "Fresh original-baseline plan after an observed failed candidate",
        plan,
    ):
        return

    def apply():
        data = run.data(
            "deploy",
            "apply",
            "--plan-file",
            plan_file,
            "--confirm",
            "--result-file",
            receipt_file,
            effect="write",
        )
        require(
            data["verification"]["configuration"] == "matched",
            "Baseline persistence was not verified",
        )
        return {"configuration": "matched", "model_id": model["id"]}

    if not run.case(
        "deploy apply",
        "Persist only the original baseline after candidate failure",
        apply,
    ):
        return

    def rollout_plan():
        run.data(
            "models",
            "rollout",
            "plan",
            "--purpose",
            "recovery",
            "--snapshot-file",
            snapshot_file,
            "--plan-file",
            plan_file,
            "--apply-result-file",
            receipt_file,
            "--save-to",
            journal_file,
            timeout=45,
        )
        saved = json.loads(journal_file.read_text())
        selected = {item["id"] for item in saved["spec"]["old_instances"]}
        require(
            saved["spec"]["identity"]["model_id"] == model["id"]
            and selected == current_ids,
            "Recovery must not broaden the failed instance set",
        )
        return {"purpose": "recovery", "old_ids": sorted(selected)}

    if not run.case(
        "models rollout plan",
        "Review recovery of only the observed failed generation",
        rollout_plan,
    ):
        return

    def rollout_apply():
        result = run.data(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            journal_file,
            "--confirm",
            "--allow-downtime",
            "--wait-timeout",
            360,
            "--wait-interval",
            2,
            effect="write",
            timeout=425,
        )
        require(
            result.get("operation_phase") == "completed",
            "Recovery replacement is incomplete",
        )
        return {
            "operation_phase": result["operation_phase"],
            "inference_requests": result.get("inference_requests"),
            "replacements": [item["id"] for item in result["rollout"]["replacements"]],
        }

    if not run.case(
        "models rollout apply",
        "Explicit incident recovery; original timeout remains a separate result",
        rollout_apply,
    ):
        return

    def verify():
        key = run.state["facts"]["inference_key_file"]
        data = run.data(
            "models",
            "restore-verify",
            "--plan-file",
            plan_file,
            "--apply-result-file",
            receipt_file,
            "--rollout-file",
            journal_file,
            "--api-key-file",
            key,
            "--wait-timeout",
            30,
            "--smoke-timeout",
            30,
            "--smoke-max-tokens",
            32,
            effect="inference",
            timeout=85,
        )
        require(
            data.get("restore_success") is True,
            "Actual baseline activation and inference are not verified",
        )
        require(
            data["configuration"]["revision"]["configuration"]
            == snapshot["configuration"],
            "Final configuration differs from the original baseline",
        )
        require(
            hashlib.sha256(original.read_bytes()).hexdigest() == original_hash,
            "The original timeout journal was altered",
        )
        return {
            "restore_success": True,
            "original_journal_unchanged": True,
            "configuration": "matched",
            "runtime_configuration": data["runtime_configuration"],
            "inference_request_count": data.get("inference_request_count"),
            "environment_process_effect": "not_verified",
        }

    run.case(
        "models restore-verify",
        "Real baseline restoration following candidate engine initialization failure",
        verify,
    )
