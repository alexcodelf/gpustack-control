"""Real runtime/lifecycle cases with explicit prerequisites and no fake journals."""

from __future__ import annotations

import json
import os
import pty
import subprocess
import time
from typing import Any

from tests.live.fresh_cli_cases import get_items
from tests.live.fresh_cli_support import Blocked, FreshRun, atomic_json, now, require
from tests.live.fresh_model_cases import MODEL_REFERENCE
from tests.live.runtime_result_assertions import check_verification

RUNTIME_COMMANDS = (
    "models rollout plan",
    "models rollout status",
    "models rollout apply",
    "models runtime verify",
    "models restore-verify",
)


def runtime_change(run: FreshRun, *, candidate_context_length: int = 256) -> None:
    """Attempt the supported candidate path, never bypass a rejected baseline."""
    require(
        type(candidate_context_length) is int
        and candidate_context_length > 0
        and candidate_context_length != 512,
        "Candidate context must be a positive integer different from 512",
    )
    snapshot_path = run.directory / "baseline-snapshot.json"
    if not snapshot_path.exists():
        for command in RUNTIME_COMMANDS:
            run.block(command, "No snapshot of the newly created model")
        return
    snapshot = json.loads(snapshot_path.read_text())
    if not snapshot.get("restoration_complete"):
        reason = "Fresh snapshot cannot support a safe change/recovery: " + json.dumps(
            snapshot.get("missing_field_reasons", {}), sort_keys=True
        )
        for command in RUNTIME_COMMANDS:
            run.block(command, reason)
        return
    model = run.owned("models", "model")
    route = run.owned("routes", "model")
    key = run.state["facts"].get("inference_key_file")
    if not key:
        for command in RUNTIME_COMMANDS:
            run.block(command, "No verified run-owned inference key")
        return
    candidate_path = run.directory / "runtime-change-plan.json"
    receipt_path = run.directory / "runtime-change-receipt.json"
    parameters = snapshot["configuration"]["backend_parameters"]
    changed = [
        value.replace(
            "--max-model-len=512", f"--max-model-len={candidate_context_length}"
        )
        for value in parameters
    ]
    require(
        changed != parameters,
        "The runtime test must produce a real bounded configuration change",
    )
    require(
        snapshot["configuration"].get("env") == {"OMP_NUM_THREADS": "1"},
        "Recovery fixture lost its reviewed environment",
    )
    require(
        "--enforce-eager" in parameters and "--enforce-eager" in changed,
        "Recovery fixture dropped enforce-eager",
    )
    metadata = dict(snapshot["configuration"].get("meta") or {})
    if "max_model_len" in metadata:
        metadata["max_model_len"] = candidate_context_length
    changes = {"backend_parameters": changed, "meta": metadata}
    try:
        planned = run.data(
            "deploy",
            "plan",
            "--model-id",
            model["id"],
            "--route-id",
            route["id"],
            "--change-json",
            json.dumps(changes),
            "--baseline-snapshot",
            snapshot_path,
            "--save-to",
            candidate_path,
            effect="assessment",
            timeout=60,
        )
        plan = planned.get("plan", planned)
        require(
            plan["target_identity"]["model_id"] == model["id"],
            "Change plan targets another model",
        )
        require(plan["status"] == "ready", "Runtime change is blocked")
        run.data(
            "deploy",
            "apply",
            "--plan-file",
            candidate_path,
            "--confirm",
            "--result-file",
            receipt_path,
            effect="write",
            timeout=60,
        )
    except Exception as error:
        run.state["facts"]["runtime_preparation_failure"] = str(error)
        run.persist()
        for command in RUNTIME_COMMANDS:
            run.block(
                command,
                "Fresh baseline-bound preparation did not pass; no bypass attempted: "
                + str(error),
            )
        return
    journal = run.directory / "runtime-rollout.json"

    def plan_rollout() -> dict[str, Any]:
        run.data(
            "models",
            "rollout",
            "plan",
            "--plan-file",
            candidate_path,
            "--apply-result-file",
            receipt_path,
            "--save-to",
            journal,
            timeout=60,
        )
        saved = json.loads(journal.read_text())
        require(
            saved["spec"]["identity"]["model_id"] == model["id"], "Wrong rollout model"
        )
        require(
            bool(saved["spec"]["old_instances"]), "No actual old instances selected"
        )
        return {
            "model_id": model["id"],
            "old_instances": [i["id"] for i in saved["spec"]["old_instances"]],
        }

    run.case(
        "models rollout plan",
        "Create a real fixed-instance replacement plan from correlated receipts",
        plan_rollout,
    )

    def status() -> dict[str, Any]:
        if not journal.exists():
            raise Blocked("No actual rollout journal")
        data = run.data(
            "models", "rollout", "status", "--rollout-file", journal, timeout=60
        )
        require(
            data.get("remote_write") is False, "Rollout observation performed a write"
        )
        return {"journal": str(journal), "keys": sorted(data)}

    run.case(
        "models rollout status",
        "Observe the original live journal without deletion or inference",
        status,
    )

    def apply() -> dict[str, Any]:
        if not journal.exists():
            raise Blocked("No actual rollout journal")
        old_ids = {
            i["id"] for i in json.loads(journal.read_text())["spec"]["old_instances"]
        }
        data = run.data(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            journal,
            "--confirm",
            "--allow-downtime",
            "--api-key-file",
            key,
            "--wait-timeout",
            "360",
            "--wait-interval",
            "2",
            effect="write",
            timeout=425,
        )
        current = run.data("models", "status", "--id", model["id"])
        ids = {i["id"] for i in current["instances"]}
        require(
            ids and not ids & old_ids and current["lifecycle_state"] == "ready",
            "Replacement generation not proven",
        )
        return {
            "before_ids": sorted(old_ids),
            "after_ids": sorted(ids),
            "operation_phase": data.get("operation_phase"),
        }

    run.case(
        "models rollout apply",
        "Replace only the new test model's reviewed instances and check generations",
        apply,
    )

    def verify() -> dict[str, Any]:
        if (
            not journal.exists()
            or run.state["commands"]["models rollout apply"]["status"] != "passed"
        ):
            raise Blocked("Actual replacement has not completed")
        data = run.data(
            "models",
            "runtime",
            "verify",
            "--plan-file",
            candidate_path,
            "--apply-result-file",
            receipt_path,
            "--rollout-file",
            journal,
            "--api-key-file",
            key,
            "--wait-timeout",
            "30",
            "--smoke-timeout",
            "30",
            "--smoke-max-tokens",
            "32",
            effect="inference",
            timeout=85,
        )
        return check_verification(data, plan)

    run.case(
        "models runtime verify",
        "Verify actual changed engine settings and a bounded real request",
        verify,
    )

    def restore_verify() -> dict[str, Any]:
        if run.state["commands"]["models runtime verify"]["status"] != "passed":
            raise Blocked(
                "Candidate runtime did not verify; no inferred recovery proof"
            )
        restore_path, restored_receipt = (
            run.directory / "recovery-plan.json",
            run.directory / "recovery-receipt.json",
        )
        data = run.data(
            "models",
            "restore-plan",
            "--snapshot-file",
            snapshot_path,
            "--save-to",
            restore_path,
        )
        require(data["plan"]["status"] == "ready", "No actual restore diff")
        restore_plan = data["plan"]
        run.data(
            "deploy",
            "apply",
            "--plan-file",
            restore_path,
            "--confirm",
            "--result-file",
            restored_receipt,
            effect="write",
        )
        recovery = run.directory / "recovery-rollout.json"
        run.data(
            "models",
            "rollout",
            "plan",
            "--purpose",
            "recovery",
            "--snapshot-file",
            snapshot_path,
            "--plan-file",
            restore_path,
            "--apply-result-file",
            restored_receipt,
            "--save-to",
            recovery,
        )
        run.data(
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            recovery,
            "--confirm",
            "--allow-downtime",
            "--wait-timeout",
            "360",
            effect="write",
            timeout=425,
        )
        data = run.data(
            "models",
            "restore-verify",
            "--plan-file",
            restore_path,
            "--apply-result-file",
            restored_receipt,
            "--rollout-file",
            recovery,
            "--api-key-file",
            key,
            "--wait-timeout",
            "30",
            "--smoke-timeout",
            "30",
            "--smoke-max-tokens",
            "32",
            effect="inference",
            timeout=85,
        )
        proof = check_verification(data, restore_plan)
        observed = run.data("models", "status", "--id", model["id"])
        require(
            observed["model"].get("backend_parameters")
            == snapshot["configuration"]["backend_parameters"],
            "Restored argv differs from the original baseline",
        )
        # The native verification revision proves persisted env; public status may redact it.
        require(
            data["configuration"]["revision"]["configuration"].get("env")
            == {"OMP_NUM_THREADS": "1"},
            "Restoration lost the saved environment",
        )
        return {
            **proof,
            "backend_parameters_preserved": True,
            "environment_configuration": "matched",
            "environment_process_effect": "not_verified",
            "runtime_configuration": data.get("runtime_configuration"),
            "inference_request_count": data.get("inference_request_count"),
        }

    run.case(
        "models restore-verify",
        "Restore the actual baseline and verify new runtime plus inference",
        restore_verify,
    )


def scale_roundtrip(run: FreshRun) -> None:
    def scale() -> dict[str, Any]:
        model = run.owned("models", "model")
        before = run.data("models", "status", "--id", model["id"])
        require(
            before["model"]["replicas"] == 1,
            "Scale test requires the new one-replica model",
        )
        run.data(
            "models",
            "scale",
            "--id",
            model["id"],
            "--replicas",
            "0",
            "--yes",
            effect="write",
        )
        zero = run.data("models", "status", "--id", model["id"])
        require(zero["model"]["replicas"] == 0, "Scale-down did not persist")
        deadline = time.monotonic() + 45
        while zero["instances"] and time.monotonic() < deadline:
            time.sleep(2)
            zero = run.data("models", "status", "--id", model["id"])
        if zero["instances"]:
            raise Blocked(
                "Instance termination did not converge within the fixed observation window"
            )
        run.data(
            "models",
            "scale",
            "--id",
            model["id"],
            "--replicas",
            "1",
            "--yes",
            effect="write",
        )
        restored = run.data("models", "status", "--id", model["id"])
        require(restored["model"]["replicas"] == 1, "Scale-up did not persist")
        run.data(
            "models",
            "wait",
            "--id",
            model["id"],
            "--wait-timeout",
            "360",
            "--wait-interval",
            "2",
            timeout=410,
        )
        final = run.data("models", "status", "--id", model["id"])
        require(
            final["lifecycle_state"] == "ready"
            and final["model"]["ready_replicas"] == 1,
            "Scaled model did not become ready",
        )
        return {"model_id": model["id"], "replicas": [1, 0, 1], "ready": True}

    run.case(
        "models scale",
        "Real 1-to-0-to-1 transition on the run-owned model, with bounded readiness",
        scale,
    )


def launch_cancel(run: FreshRun) -> None:
    """Interactive review is tested; cancellation is not a successful deployment."""

    def exercise() -> dict[str, Any]:
        before_models = {m["id"] for m in get_items(run, "models")}
        before_routes = {r["id"] for r in get_items(run, "routes")}
        args = [
            "deploy",
            "--model",
            MODEL_REFERENCE,
            "--sources",
            "huggingface",
            "--cluster-id",
            "1",
            "--output",
            "json",
        ]
        number = len(run.state["calls"]) + 1
        entry = {
            "id": number,
            "argv": args,
            "effect": "interactive_assessment_cancel",
            "started_at": now(),
            "status": "intent",
        }
        run.state["calls"].append(entry)
        if run.active_calls is not None:
            run.active_calls.append(number)
        run.persist()
        master, slave = pty.openpty()
        child = None
        try:
            child = subprocess.Popen(
                [str(run.cli), *args],
                stdin=slave,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=run.directory,
                env=run.env,
            )
            os.write(master, b"1\n3\n")
            output, errors = child.communicate(timeout=120)
            payload = json.loads(output)
            entry.update(
                status="returned",
                exit_code=child.returncode,
                ok=payload.get("ok"),
                finished_at=now(),
                file=f"calls/{number:03d}.json",
            )
            atomic_json(
                run.directory / entry["file"],
                run.scrub({**entry, "payload": payload, "stderr": errors}),
            )
            run.persist()
            require(
                child.returncode != 0
                and any(
                    e.get("details", {}).get("reason") == "cancelled"
                    for e in payload.get("errors", [])
                ),
                "Launch did not stop through its explicit cancellation path",
            )
            require(
                "Select model candidate" in errors and "Choose an action" in errors,
                "Actual interactive selection/review was not reached",
            )
        finally:
            if child is not None and child.poll() is None:
                child.kill()
                child.communicate(timeout=5)
                entry.update(status="unknown", finished_at=now())
                run.persist()
            os.close(slave)
            os.close(master)
        require(
            {m["id"] for m in get_items(run, "models")} == before_models,
            "Cancelled launch changed model inventory",
        )
        require(
            {r["id"] for r in get_items(run, "routes")} == before_routes,
            "Cancelled launch changed route inventory",
        )
        return {
            "tty_stdin": True,
            "selection_and_review": True,
            "cancelled": True,
            "deployment_path_tested": False,
        }

    run.case(
        "deploy",
        "Real PTY selection, Server assessment, review and explicit cancellation",
        exercise,
        success_status="partial",
    )
