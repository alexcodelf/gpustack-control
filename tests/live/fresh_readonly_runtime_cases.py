"""Read-only alternate fixtures for runtime observation and restore planning.

This never applies a plan, restarts an instance, or sends inference to an
existing deployment. A no-op plan is planning evidence, not restored runtime.
"""

from __future__ import annotations

import json
from typing import Any

from tests.live.fresh_cli_support import Blocked, FreshRun, require


def readonly_runtime_cases(run: FreshRun) -> None:
    identifier = run.state["facts"].get("read_model")
    route = run.state["facts"].get("read_route")
    if identifier is None or not route:
        raise Blocked("No freshly observed ready deployment for read-only tests")
    path = run.directory / "existing-observation-snapshot.json"
    snapshot_data = run.data(
        "models",
        "snapshot",
        "create",
        "--route",
        route,
        "--model-id",
        identifier,
        "--save-to",
        path,
    )
    snapshot = json.loads(path.read_text())
    require(
        snapshot == snapshot_data["snapshot"]
        and snapshot["identity"]["model_id"] == identifier,
        "Read-only fixture identity differs",
    )
    run.state["facts"]["alternate_readonly_snapshot"] = {
        "model_id": identifier,
        "path": str(path),
        "restoration_complete": snapshot["restoration_complete"],
        "missing_field_reasons": snapshot.get("missing_field_reasons"),
        "mutation_authorized": False,
    }
    run.persist()

    def observe() -> dict[str, Any]:
        data = run.data(
            "models",
            "runtime",
            "observe",
            "--snapshot-file",
            path,
            "--timeout",
            "30",
            timeout=45,
        )
        require(
            data["identity"]["model_id"] == identifier
            and data["remote_write"] is False
            and data["inference_request_count"] == 0,
            "Runtime observation changed scope or effects",
        )
        evidence = data["runtime_configuration"]
        require(isinstance(evidence, dict) and evidence, "No actual runtime evidence")
        return {
            "model_id": identifier,
            "read_only": True,
            "runtime_configuration": evidence,
            "generation_tested": False,
            "new_model_fixture_supported": False,
        }

    run.case(
        "models runtime observe",
        "Read actual engine evidence from a fresh snapshot of an existing supported configuration; no inference or writes",
        observe,
    )

    def restore_plan() -> dict[str, Any]:
        data = run.data(
            "models",
            "restore-plan",
            "--snapshot-file",
            path,
            "--save-to",
            run.directory / "existing-readonly-restore-plan.json",
            timeout=45,
        )
        plan = data["plan"]
        require(
            plan["target_identity"]["model_id"] == identifier
            and data["remote_write"] is False,
            "Read-only restoration plan targeted another model",
        )
        require(
            plan["status"] == "no_changes" and not plan["changes"],
            "Existing deployment changed since the fresh snapshot",
        )
        return {
            "model_id": identifier,
            "status": "no_changes",
            "plan_id": plan["plan_id"],
            "applied": False,
            "scope": "fresh read-only no-op planning, not a successful restoration",
        }

    run.case(
        "models restore-plan",
        "Generate a fresh no-op restore plan for the existing unchanged configuration; never apply it",
        restore_plan,
    )
