"""Fresh model/target cases; the operator reviews each phase before the next.

The cached small model and explicit native parameters are test inputs, not
performance recommendations. No pre-existing deployment is modified.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from tests.live.fresh_cli_cases import get_items
from tests.live.fresh_cli_support import Blocked, CommandFailed, FreshRun, require

MODEL_REFERENCE = "Qwen/Qwen2.5-0.5B-Instruct"
LOCAL_MODEL = "/var/lib/gpustack/cache/huggingface/Qwen/Qwen2.5-0.5B-Instruct"


def prepare(run: FreshRun) -> None:
    def resolve() -> dict[str, Any]:
        data = run.data(
            "models", "resolve", MODEL_REFERENCE, "--sources", "huggingface", timeout=90
        )
        matches = [
            c
            for c in data["candidates"]
            if c.get("model") == MODEL_REFERENCE and c.get("source") == "huggingface"
        ]
        require(
            len(matches) == 1 and bool(matches[0]["candidate_id"]),
            "Exact source candidate not uniquely resolved",
        )
        run.state["facts"]["candidate_reference"] = matches[0]["candidate_id"]
        run.persist()
        return {"candidate_id": matches[0]["candidate_id"]}

    run.case(
        "models resolve",
        "Resolve the exact small-model reference from its real source",
        resolve,
        scope="live_source",
    )

    def inspect() -> dict[str, Any]:
        reference = run.state["facts"].get("candidate_reference")
        if not reference:
            raise Blocked("Exact source resolution did not produce a candidate")
        data = run.data("models", "inspect", "--candidate-id", reference, timeout=90)
        require(
            data.get("candidate_id") == reference,
            "Inspection returned another candidate",
        )
        require(
            MODEL_REFERENCE in json.dumps(data),
            "Inspection lacks the selected model reference",
        )
        return {"candidate_id": reference, "metadata_keys": sorted(data)}

    run.case(
        "models inspect",
        "Fetch actual source metadata for the newly resolved candidate",
        inspect,
        scope="live_source",
    )

    files = run.data("models", "files", "--ready-only", "--limit", "200")["items"]
    require(
        any(
            item.get("path") == LOCAL_MODEL and item.get("worker_id") == 3
            for item in files
        ),
        "Reviewed small-model path is not currently visible on Worker 3",
    )
    require(
        1 in run.state["facts"]["baseline_ids"]["clusters"],
        "Reviewed cluster is unavailable",
    )
    spec = {
        "source": "local_path",
        "local_path": LOCAL_MODEL,
        "name": run.prefix + "-model",
        "backend": "vLLM",
        "backend_version": "v0.28.0-custom",
        "replicas": 1,
        "backend_parameters": [
            "--gpu-memory-utilization=0.035",
            "--max-model-len=512",
            "--max-num-seqs=1",
            "--max-num-batched-tokens=512",
            "--enforce-eager",
        ],
        "env": {"OMP_NUM_THREADS": "1"},
    }
    # Validate the recovery test fixture before asking Server to assess or create it.
    # Acceptance of the input does not prove deployment compatibility or activation.
    from gpustack_ctl.models.configuration_policy import (
        backend_parameters_issue,
        environment_issue,
    )
    from gpustack_ctl.runtime.runtime_configuration import runtime_support

    require(
        backend_parameters_issue(spec["backend_parameters"], spec["backend"]) is None,
        "Fixture parameters are outside the reviewed recovery policy",
    )
    require(
        environment_issue(spec["env"]) is None,
        "Fixture environment is outside the reviewed recovery policy",
    )
    require(
        not runtime_support(spec, {}), "Fixture requires unsupported runtime evidence"
    )
    run.save("model-spec.json", spec)
    body = run.save("evaluation-body.json", {"cluster_id": 1, "model_specs": [spec]})
    run.state["facts"]["model_spec"] = spec
    run.persist()

    def evaluate() -> dict[str, Any]:
        data = run.data(
            "deploy",
            "evaluate",
            "--body-file",
            body,
            "--timeout",
            "60",
            "--result-file",
            run.directory / "evaluation-result.json",
            effect="assessment",
            timeout=80,
        )
        require(
            data["request"] == {"cluster_id": 1, "model_specs": [spec]},
            "Evaluation changed the input specification",
        )
        require(
            data["evaluation_requests"] == 1
            and data["status"] in {"compatible", "incompatible"},
            "Evaluation is incomplete or unknown",
        )
        require(
            data["deployment_mutation"] is False and data["inference_requests"] == 0,
            "Assessment made an unexpected effect",
        )
        return {"status": data["status"], "request_count": 1}

    run.case(
        "deploy evaluate",
        "Fresh Server assessment of exactly one model and cluster",
        evaluate,
    )

    plan_for_deployment(run)


def plan_for_deployment(run: FreshRun) -> None:
    spec = run.state["facts"]["model_spec"]
    spec_path = run.directory / "model-spec.json"
    ordinal = len(list(run.directory.glob("deployment-plan*.json"))) + 1
    plan_path = run.directory / f"deployment-plan-{ordinal}.json"

    def plan() -> dict[str, Any]:
        data = run.data(
            "deploy",
            "plan",
            "--spec-file",
            spec_path,
            "--cluster-id",
            "1",
            "--save-to",
            plan_path,
            effect="assessment",
            timeout=90,
        )
        require(
            all(data["reviewed_spec"].get(k) == v for k, v in spec.items()),
            "Plan changed explicitly requested fields",
        )
        require(
            data["plan_id"] == "plan-" + data["plan_hash"][:12],
            "Plan identity is inconsistent",
        )
        saved = json.loads(plan_path.read_text())
        require(
            saved.get("ok") is True and saved.get("data") == data,
            "Saved plan envelope differs from the returned plan",
        )
        if data["status"] != "ready":
            raise Blocked(
                "Fresh Server plan is blocked; no deployment may be attempted"
            )
        run.state["facts"]["deployment_plan_file"] = str(plan_path)
        run.state["facts"]["deployment_plan_ready"] = True
        run.persist()
        return {
            "plan_id": data["plan_id"],
            "status": data["status"],
            "cluster_id": data["cluster"]["id"],
        }

    run.case(
        "deploy plan", "Build and privately save a fresh reviewed ready plan", plan
    )


def deploy(run: FreshRun) -> None:
    def apply() -> dict[str, Any]:
        if not run.state["facts"].get("deployment_plan_ready"):
            raise Blocked("No compatible fresh deployment plan")
        require(
            "model" not in run.state["owned"].get("models", {}),
            "Do not replay model creation",
        )
        plan_path = Path(run.state["facts"]["deployment_plan_file"])
        plan = json.loads(plan_path.read_text())["data"]
        devices = run.data("gpu-devices", "list", "--cluster-id", "1")["items"]
        device = next(d for d in devices if d["worker_id"] == 3)
        memory = device["memory"]
        required = plan["evaluation"]["result"]["resource_claim"]["vram"]
        free = min(
            memory["total"] - memory["used"], memory["total"] - memory["allocated"]
        )
        if free < required * 1.08:
            raise Blocked(
                f"Observed free VRAM {free} is below test claim plus margin {int(required * 1.08)}"
            )
        try:
            data = run.data(
                "deploy",
                "apply",
                "--plan-file",
                plan_path,
                "--confirm",
                "--wait",
                "--wait-timeout",
                "360",
                "--wait-interval",
                "2",
                "--result-file",
                run.directory / "deployment-receipt.json",
                effect="write",
                timeout=425,
            )
        except CommandFailed:
            # Adopt cleanup responsibility only from an explicitly succeeded write receipt.
            record = json.loads(
                (run.directory / run.state["calls"][-1]["file"]).read_text()
            )
            payload = record["payload"]
            detail = (payload.get("errors") or [{}])[0].get("details") or {}
            if (
                detail.get("request_outcome") == "succeeded"
                and detail.get("plan_hash") == plan["plan_hash"]
            ):
                model = (detail.get("created_resources") or {}).get(
                    "model"
                ) or detail.get("model")
                if (
                    isinstance(model, dict)
                    and model.get("name") == plan["reviewed_spec"]["name"]
                ):
                    run.remember("models", "model", model)
            raise
        run.remember("models", "model", data["model"])
        rid = data["route"]["route_id"]
        route = run.data("routes", "get", "--id", rid)["resource"]
        run.remember("routes", "model", route)
        require(
            data["plan_hash"] == plan["plan_hash"]
            and data["verification"]["configuration"] == "matched",
            "Apply did not verify the reviewed configuration",
        )
        require(data["wait"]["completed"] is True, "New model did not become ready")
        targets = run.data("route-targets", "list", "--route-id", rid)["items"]
        require(
            len(targets) == 1 and targets[0]["model_id"] == data["model"]["id"],
            "New deployment route does not uniquely target the new model",
        )
        run.remember("targets", "deployment", targets[0])
        run.state["facts"]["new_model_ready"] = True
        run.persist()
        return {
            "model_id": data["model"]["id"],
            "route_id": rid,
            "target_id": targets[0]["id"],
            "configuration": "matched",
            "ready": True,
        }

    run.case(
        "deploy apply",
        "Create exactly one reviewed temporary model, read back configuration and wait for readiness",
        apply,
    )


def model_and_target_operations(run: FreshRun) -> None:
    def model() -> dict[str, Any]:
        value = run.owned("models", "model")
        if not run.state["facts"].get("new_model_ready"):
            raise Blocked("New temporary model has not been verified ready")
        return value

    def access_create() -> dict[str, Any]:
        model()
        route = run.owned("routes", "model")
        data = run.data(
            "access",
            "create",
            "--route",
            route["name"],
            "--key-name",
            run.prefix + "-access",
            "--expires-in",
            "1800",
            "--yes",
            effect="write",
        )
        key = data["api_key"]
        run.remember("keys", "access", key)
        require(
            key["scope"] == ["inference"]
            and key["allowed_model_names"] == [data["access"]["model"]],
            "Access key has incorrect scope",
        )
        path = run.private_key("inference.key", key["value"])
        run.state["facts"]["inference_key_file"] = str(path)
        run.persist()
        observed = run.data("api-keys", "get", "--id", key["id"])["resource"]
        require(
            observed["scope"] == key["scope"]
            and observed["allowed_model_names"] == key["allowed_model_names"],
            "Key readback differs",
        )
        return {"key_id": key["id"], "model": data["access"]["model"]}

    run.case(
        "access create",
        "Create and verify a new inference key restricted to the new model route",
        access_create,
    )

    def smoke() -> dict[str, Any]:
        model()
        route = run.owned("routes", "model")
        key = run.state["facts"].get("inference_key_file")
        if not key:
            raise Blocked("No verified short-lived inference key")
        data = run.data(
            "models",
            "smoke",
            "--route",
            route["name"],
            "--api-key-file",
            key,
            "--stream",
            "--max-tokens",
            "64",
            "--timeout",
            "30",
            effect="inference",
            timeout=45,
        )
        require(
            data["smoke_success"] is True
            and data["http_status"] == 200
            and data["request_count"] == 1,
            "Smoke did not complete one successful request",
        )
        require(
            data["response_content_length"] > 0
            and data["route"]["route_id"] == route["id"],
            "Generation missing or attributed to another route",
        )
        return {
            k: data[k]
            for k in (
                "request_count",
                "http_status",
                "finish_reason",
                "response_content_length",
            )
        }

    run.case(
        "models smoke", "One bounded real generation on this run's own new route", smoke
    )

    from tests.live.fresh_benchmark_case import benchmark_case

    benchmark_case(run)

    def ensure_control_target() -> dict[str, Any]:
        existing = run.state["owned"].get("targets", {}).get("control")
        if existing and not existing.get("deleted"):
            return existing
        mid = model()["id"]
        route = run.owned("routes", "control")
        before = run.data("route-targets", "list", "--route-id", route["id"])["items"]
        require(not before, "Control route has unexpected consumers")
        run.data(
            "routes",
            "update",
            "--id",
            route["id"],
            "--targets-json",
            json.dumps([{"model_id": mid, "weight": 100}]),
            "--yes",
            effect="write",
        )
        after = run.data("route-targets", "list", "--route-id", route["id"])["items"]
        created = next(
            (
                t
                for t in after
                if isinstance(t, dict)
                and t.get("model_id") == mid
                and t.get("route_id") == route["id"]
            ),
            None,
        )
        require(
            created is not None, "Route target binding lacks an attributable new ID"
        )
        run.remember("targets", "control", created)
        observed = run.data("route-targets", "get", "--id", created["id"])["resource"]
        require(
            observed["route_id"] == route["id"] and observed["model_id"] == mid,
            "Target binding was not persisted",
        )
        return run.owned("targets", "control")

    def target_update() -> dict[str, Any]:
        target = ensure_control_target()
        data = run.data(
            "route-targets",
            "update",
            "--id",
            target["id"],
            "--route-id",
            target["route_id"],
            "--weight",
            "37",
            "--yes",
            effect="write",
        )
        observed = run.data("route-targets", "get", "--id", target["id"])["resource"]
        require(
            data["verification"]["configuration"] == "matched"
            and observed["weight"] == 37,
            "Target weight did not persist",
        )
        require(
            observed["model_id"] == target["model_id"]
            and observed["route_id"] == target["route_id"],
            "Target changed ownership",
        )
        return {"target_id": target["id"], "weight": 37}

    run.case(
        "route-targets update",
        "Change real target weight and verify identity plus persisted value",
        target_update,
    )

    def fallback() -> dict[str, Any]:
        target = ensure_control_target()
        for flags, expected in (
            (["--status-code", "5xx"], ["5xx"]),
            (["--clear"], None),
        ):
            run.data(
                "route-targets",
                "set-fallback",
                "--id",
                target["id"],
                *flags,
                "--yes",
                effect="write",
            )
            observed = run.data("route-targets", "get", "--id", target["id"])[
                "resource"
            ]
            require(
                observed.get("fallback_status_codes") == expected,
                "Fallback did not match the requested state",
            )
        return {"target_id": target["id"], "set_and_clear": True}

    run.case(
        "route-targets set-fallback",
        "Set and clear fallback on the isolated test binding",
        fallback,
    )

    def target_delete() -> dict[str, Any]:
        target = run.owned("targets", "control")
        run.data(
            "route-targets",
            "delete",
            "--id",
            target["id"],
            "--route-id",
            target["route_id"],
            "--yes",
            effect="write",
        )
        remaining = run.data("route-targets", "list", "--route-id", target["route_id"])[
            "items"
        ]
        require(
            target["id"] not in {t["id"] for t in remaining},
            "Deleted binding is still visible",
        )
        target["deleted"] = True
        run.persist()
        return {"target_id": target["id"], "absent": True}

    run.case(
        "route-targets delete",
        "Explicitly delete the new binding and verify absence",
        target_delete,
    )

    def update_model() -> dict[str, Any]:
        mid = model()["id"]
        run.data(
            "models",
            "update",
            "--id",
            mid,
            "--description",
            "fresh model update verified",
            "--yes",
            effect="write",
        )
        observed = run.data("models", "status", "--id", mid)["model"]
        require(
            observed.get("description") == "fresh model update verified",
            "Model description was not saved",
        )
        return {"model_id": mid, "description": observed["description"]}

    run.case(
        "models update",
        "Update only the temporary model description and read it back",
        update_model,
    )


def snapshot_and_runtime(run: FreshRun) -> None:
    snapshot_path = run.directory / "baseline-snapshot.json"

    def snapshot() -> dict[str, Any]:
        model = run.owned("models", "model")
        route = run.owned("routes", "model")
        data = run.data(
            "models",
            "snapshot",
            "create",
            "--route",
            route["name"],
            "--model-id",
            model["id"],
            "--save-to",
            snapshot_path,
        )
        saved = json.loads(snapshot_path.read_text())
        require(
            saved == data["snapshot"] and saved["identity"]["model_id"] == model["id"],
            "Snapshot identity or persisted bytes differ",
        )
        require(snapshot_path.stat().st_mode & 0o077 == 0, "Snapshot is not private")
        run.state["facts"]["restoration_complete"] = saved["restoration_complete"]
        run.persist()
        return {
            "snapshot_id": saved["snapshot_id"],
            "restorable": saved["restoration_complete"],
            "missing_fields": saved["missing_configuration_fields"],
        }

    run.case(
        "models snapshot create",
        "Save a fresh private snapshot of the new deployment with explicit completeness",
        snapshot,
    )

    def show() -> dict[str, Any]:
        if not snapshot_path.exists():
            raise Blocked("No fresh snapshot")
        data = run.data("models", "snapshot", "show", "--snapshot-file", snapshot_path)
        require(
            data["snapshot"] == json.loads(snapshot_path.read_text()),
            "Snapshot show changed saved content",
        )
        require(data["remote_write"] is False, "Snapshot show mutated the server")
        return {"snapshot_id": data["snapshot"]["snapshot_id"]}

    run.case(
        "models snapshot show",
        "Validate and inspect this run's saved snapshot",
        show,
        scope="local_with_live_artifact",
    )

    def observe() -> dict[str, Any]:
        if not snapshot_path.exists():
            raise Blocked("No fresh snapshot")
        data = run.data(
            "models",
            "runtime",
            "observe",
            "--snapshot-file",
            snapshot_path,
            "--result-file",
            run.directory / "baseline-runtime-observation.json",
            timeout=60,
        )
        run.state["facts"]["runtime_observation"] = data
        run.persist()
        require(isinstance(data, dict) and bool(data), "No runtime observation")
        return {"keys": sorted(data), "observation": data}

    run.case(
        "models runtime observe",
        "Read the real running engine evidence against the fresh snapshot",
        observe,
    )

    def restore_plan() -> dict[str, Any]:
        if not snapshot_path.exists():
            raise Blocked("No fresh snapshot")
        data = run.data(
            "models",
            "restore-plan",
            "--snapshot-file",
            snapshot_path,
            "--save-to",
            run.directory / "restore-plan.json",
        )
        require(
            data["remote_write"] is False
            and data["plan"]["status"] in {"ready", "no_changes"},
            "Restore plan is not applicable",
        )
        return {"plan_id": data["plan"]["plan_id"], "status": data["plan"]["status"]}

    run.case(
        "models restore-plan",
        "Request a real restore plan without modifying incomplete snapshot evidence",
        restore_plan,
    )


def stop_and_delete(run: FreshRun) -> None:
    def stop() -> dict[str, Any]:
        model = run.owned("models", "model")
        before = run.data("models", "status", "--id", model["id"])
        if before["model"]["replicas"] == 0:
            raise Blocked(
                "Model already stopped; cannot count a no-op as a stop transition"
            )
        run.data("models", "stop", "--id", model["id"], "--yes", effect="write")
        observed = run.data("models", "status", "--id", model["id"])
        require(observed["model"]["replicas"] == 0, "Stop did not save zero replicas")
        return {
            "model_id": model["id"],
            "replicas": 0,
            "capacity_release": "not_proven",
        }

    run.case(
        "models stop",
        "Stop only the newly created model and verify zero configured replicas",
        stop,
    )

    def delete() -> dict[str, Any]:
        model = run.owned("models", "model")
        observed = run.data("models", "status", "--id", model["id"])["model"]
        require(observed["name"] == model["name"], "Model ownership drift")
        delete_data = run.data(
            "models", "delete", "--id", model["id"], "--yes", effect="write"
        )
        if delete_data.get("cleanup_pending") is True:
            _wait_for_model_cleanup_pending(
                run,
                model_id=model["id"],
                delete_data=delete_data,
            )
        else:
            require(
                delete_data.get("deleted") is True,
                "Deleted model was not confirmed absent",
            )
        require(
            model["id"] not in {m["id"] for m in get_items(run, "models")},
            "Deleted model remains visible",
        )
        model["deleted"] = True
        for target in run.state["owned"].get("targets", {}).values():
            if target["model_id"] == model["id"]:
                targets = run.data(
                    "route-targets", "list", "--route-id", target["route_id"]
                )["items"]
                require(
                    target["id"] not in {t["id"] for t in targets},
                    "Model-associated target remains after cleanup",
                )
                target["deleted"] = True
        run.persist()
        return {"model_id": model["id"], "absent": True}

    run.case(
        "models delete",
        "Delete the owned model once and separately verify model/target absence",
        delete,
    )


def _last_call_error_codes(run: FreshRun, error: CommandFailed) -> list[str]:
    calls = (
        run.state.get("calls")
        if isinstance(getattr(run, "state", None), dict)
        else None
    )
    if isinstance(calls, list) and calls and isinstance(calls[-1], dict):
        file_rel = calls[-1].get("file")
        if isinstance(file_rel, str) and hasattr(run, "directory"):
            record_path = run.directory / file_rel
            if record_path.is_file():
                record = json.loads(record_path.read_text())
                errors = (record.get("payload") or {}).get("errors") or []
                return [
                    err["code"]
                    for err in errors
                    if isinstance(err, dict) and isinstance(err.get("code"), str)
                ]
    message = str(error)
    return [
        candidate
        for candidate in ("remote_not_found", "remote_unavailable")
        if candidate in message
    ]


def _wait_for_model_cleanup_pending(
    run: FreshRun,
    *,
    model_id: int,
    delete_data: dict[str, Any],
    wait_timeout: float | None = None,
    wait_interval: float | None = None,
) -> None:
    deleted_at = delete_data.get("deleted_at")
    require(
        delete_data.get("deleted") is False
        and isinstance(deleted_at, str)
        and bool(deleted_at.strip()),
        "Async model deletion receipt lacks deleted=False and deleted_at",
    )
    timeout = (
        float(os.environ.get("GPUSTACK_LIVE_WAIT_TIMEOUT", "600.0"))
        if wait_timeout is None
        else float(wait_timeout)
    )
    interval = max(
        float(os.environ.get("GPUSTACK_LIVE_WAIT_INTERVAL", "2.0"))
        if wait_interval is None
        else float(wait_interval),
        0.0,
    )
    deadline = time.monotonic() + timeout
    while True:
        try:
            run.data("models", "status", "--id", model_id)
        except CommandFailed as error:
            codes = _last_call_error_codes(run, error)
            if "remote_not_found" in codes:
                return
            if "remote_unavailable" not in codes:
                raise
        if time.monotonic() >= deadline:
            require(False, "Deleted model cleanup remained pending past wait timeout")
        remaining = deadline - time.monotonic()
        if remaining > 0 and interval > 0:
            time.sleep(min(interval, remaining))
