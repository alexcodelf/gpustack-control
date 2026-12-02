"""One deployment acceptance case and its release evidence, outside the product CLI.

All service effects use the supplied native CLI adapter. No mutation is retried;
cleanup actions are independent and restricted to resources created by this case.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import time
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

STAGES = (
    "preflight",
    "apply",
    "ready",
    "access",
    "smoke",
    "target_after",
    "cleanup_key",
    "cleanup_model",
    "cleanup_targets",
    "cleanup_route",
    "build",
)


def current_build() -> dict:
    import gpustack_ctl

    root = Path(gpustack_ctl.__file__).resolve().parent
    files = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*.py"))
    }
    repository = Path(__file__).resolve().parents[2]
    acceptance_files = {
        name: hashlib.sha256((repository / name).read_bytes()).hexdigest()
        if (repository / name).is_file()
        else None
        for name in (
            "tests/live/deployment_acceptance.py",
            "tests/live/test_cli_live_smoke.py",
            "scripts/run_live_smoke.sh",
            "scripts/run_tuning_release_gate.sh",
        )
    }
    dependencies = {}
    for name in ("gpustack", "httpx", "jsonschema", "pydantic", "truststore"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return {
        "kind": "source_module",
        "source_digest": hashlib.sha256(
            json.dumps(files, sort_keys=True).encode()
        ).hexdigest(),
        "python_version": sys.version.split()[0],
        "cli_version": gpustack_ctl.__version__,
        "acceptance_digest": hashlib.sha256(
            json.dumps(acceptance_files, sort_keys=True).encode()
        ).hexdigest(),
        "dependency_versions": dependencies,
    }


def evidence_problems(
    report, *, build, run_id, environment, source="local_path", plan=None, receipt=None
) -> list[str]:
    """Recheck required evidence rather than trusting process exit or a passed flag."""
    try:
        reasons = []
        if (
            type(report.get("evidence_version")) is not int
            or report["evidence_version"] != 1
            or report.get("scope") != "same-deployment-generation-cleanup"
        ):
            reasons.append("evidence_contract_invalid")
        if (
            report.get("run_id") != run_id
            or report.get("environment") != environment
            or report.get("source") != source
        ):
            reasons.append("acceptance_case_mismatch")
        if report.get("build_before") != build or report.get("build_after") != build:
            reasons.append("tested_build_mismatch")
        if (
            not re.fullmatch(r"[0-9a-f]{64}", report["plan"]["hash"])
            or report["plan"]["id"] != "plan-" + report["plan"]["hash"][:12]
        ):
            reasons.append("plan_identity_invalid")
        if report.get("errors") or any(
            report["stages"].get(s, {}).get("status") != "passed" for s in STAGES
        ):
            reasons.append("acceptance_stage_incomplete")
        target = report["target"]
        if any(
            type(target.get(f)) is not int or target[f] <= 0
            for f in ("model_id", "route_id", "target_id")
        ):
            reasons.append("deployment_identity_invalid")
        if report["target_after"] != target:
            reasons.append("deployment_drift")
        applied = report["stages"]["apply"]["identity"]
        if (
            any(applied[k] != target[k] for k in ("model_id", "route_id"))
            or applied["plan_id"] != report["plan"]["id"]
            or applied["plan_hash"] != report["plan"]["hash"]
        ):
            reasons.append("apply_target_or_plan_mismatch")
        if not _configuration_verified(report["stages"]["apply"].get("verification")):
            reasons.append("configuration_not_verified")
        smoke = report["smoke"]
        if not (
            smoke["smoke_success"] is True
            and smoke["route_id"] == target["route_id"]
            and smoke["model"] == target["effective_name"]
            and type(smoke["request_count"]) is int
            and smoke["request_count"] == 1
            and type(smoke["http_status"]) is int
            and smoke["http_status"] == 200
            and smoke["finish_reason"] == "stop"
            and type(smoke["response_content_length"]) is int
            and smoke["response_content_length"] > 0
        ):
            reasons.append("generation_not_verified")
        if report["credential"]["scope"] != ["inference"] or report["credential"][
            "allowed_model_names"
        ] != [target["effective_name"]]:
            reasons.append("credential_scope_mismatch")
        if report.get("residual_resources") != []:
            reasons.append("cleanup_unverified")
        reasons.extend(_native_handoff_problems(report, plan, receipt))
        return reasons
    except (KeyError, TypeError, ValueError, AttributeError):
        return ["acceptance_evidence_missing_or_invalid"]


def load_acceptance_records(evidence_path: Path) -> tuple[dict, dict]:
    """Read fixed sibling artifacts, never file paths supplied by a report."""
    from gpustack_ctl.runtime.operation_records import load_verification_record

    plan, receipt = (
        load_verification_record(str(evidence_path) + suffix, require_private=True)
        for suffix in (".plan.json", ".apply-result.json")
    )
    return plan, receipt


def _native_handoff_problems(report, plan, record) -> list[str]:
    from gpustack_ctl.core.errors import CLIError
    from gpustack_ctl.core.value_utils import int_or_none
    from gpustack_ctl.deploy.creation_verification import expected_model_configuration
    from gpustack_ctl.deploy.planner.contracts import (
        build_model_create_payload,
        compute_plan_hash,
        extract_plan_document,
    )
    from gpustack_ctl.deploy.planner.deploy import (
        review_server_defaults,
        validate_assessed_plan,
    )
    from gpustack_ctl.models.model_evaluation import (
        validate_evaluation_request,
        validate_evaluation_result,
    )
    from gpustack_ctl.runtime.operation_records import extract_apply_receipt

    if plan is None or record is None:
        return ["native_handoff_unavailable"]
    try:
        plan = extract_plan_document(plan)
        receipt = extract_apply_receipt(record)
        validate_assessed_plan(plan)
        digest = compute_plan_hash(plan)
        target = report["target"]
        if (
            type(plan["plan_version"]) is not int
            or plan["plan_version"] != 1
            or plan["plan_hash"] != digest
            or plan["plan_id"] != "plan-" + digest[:12]
            or report["plan"] != {"id": plan["plan_id"], "hash": digest}
            or receipt["plan_hash"] != digest
            or receipt["plan_id"] != plan["plan_id"]
            or receipt["phase"] != "complete"
            or receipt["request_outcome"] != "succeeded"
            or type(receipt["model"]["id"]) is not int
            or receipt["model"]["id"] != target["model_id"]
            or type(receipt["route"]["route_id"]) is not int
            or receipt["route"]["route_id"] != target["route_id"]
            or receipt["model"]["name"] != plan["reviewed_spec"]["name"]
            or receipt["route"]["name"] != target["route_name"]
            or receipt["wait"]["completed"] is not True
            or plan["environment"]["url"] != report["environment"]["server_url"]
            or plan["environment"].get("organization_id")
            != report["environment"].get("organization_id")
        ):
            return ["native_handoff_mismatch"]
        verification = receipt["verification"]
        fields = set(
            expected_model_configuration(
                build_model_create_payload(plan),
                model_id=target["model_id"],
                owner_principal_id=int_or_none(
                    plan["cluster"].get("owner_principal_id")
                ),
            )
        )
        if (
            not _configuration_verified(verification)
            or verification != report["stages"]["apply"]["verification"]
            or not fields.issubset(verification["checked_fields"])
        ):
            return ["configuration_receipt_mismatch"]
        recheck = receipt["server_evaluation"]
        request = {
            "cluster_id": plan["cluster"]["id"],
            "model_specs": [plan["reviewed_spec"]],
        }
        validate_evaluation_request(recheck["request"])
        validate_evaluation_result(recheck["result"], request["cluster_id"])
        reviewed, _, blockers = review_server_defaults(plan["reviewed_spec"], recheck)
        if (
            recheck["request"] != request
            or recheck["status"] != "compatible"
            or recheck["result"]["compatible"] is not True
            or recheck["result"].get("error") is True
            or recheck.get("phase") != "complete"
            or recheck.get("remote_execution_unknown") is not False
            or type(receipt.get("evaluation_requests")) is not int
            or receipt["evaluation_requests"] != 1
            or recheck["request_outcome"] != "succeeded"
            or recheck["context"]["server_url"] != plan["environment"]["url"]
            or recheck["context"].get("requested_organization_id")
            != plan["environment"].get("organization_id")
            or blockers
            or reviewed != plan["reviewed_spec"]
        ):
            return ["server_recheck_not_correlated"]
        return []
    except (CLIError, KeyError, TypeError, ValueError, AttributeError):
        return ["native_handoff_invalid"]


def _configuration_verified(value) -> bool:
    """Require observed field evidence, not a stage's success label."""
    if not isinstance(value, dict):
        return False
    fields = value.get("checked_fields")
    observed_at = value.get("observed_at")
    if not (
        value.get("configuration") == "matched"
        and value.get("source") == "model_detail"
        and isinstance(fields, list)
        and fields
        and all(isinstance(field, str) and field for field in fields)
        and "id" in fields
        and len(set(fields)) == len(fields)
        and value.get("missing_fields") == []
        and value.get("mismatched_fields") == []
        and isinstance(observed_at, str)
    ):
        return False
    try:
        return datetime.fromisoformat(observed_at).utcoffset() is not None
    except ValueError:
        return False


def _failed_smoke_evidence(payload: dict) -> dict:
    """Retain bounded CLI facts; a missing response never becomes zero requests."""
    error = (payload.get("errors") or [{}])[0]
    detail = error.get("details") or {}
    count = detail.get("request_count")
    if type(count) is not int or count not in (0, 1):
        count = None
    status = (detail.get("remote_error") or {}).get("status_code")
    if type(status) is not int or not 100 <= status <= 599:
        status = None
    route_id = (detail.get("route") or {}).get("route_id")
    if type(route_id) is not int or route_id <= 0:
        route_id = None
    return {
        "smoke_success": False,
        "request_count": count,
        "route_id": route_id,
        "http_status": status,
        "remote_consumption_unknown": not (
            count == 0 or (count == 1 and status is not None and 400 <= status <= 599)
        ),
    }


def save_evidence(path: Path, report: dict, *, create=False) -> None:
    content = (
        json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
        + b"\n"
    )
    if create:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        _sync_evidence_directory(path)
        return
    fd, name = tempfile.mkstemp(prefix=".acceptance-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        _sync_evidence_directory(path)
    finally:
        Path(name).unlink(missing_ok=True)


def _sync_evidence_directory(path: Path) -> None:
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _receipt_facts(payload: dict) -> dict:
    """Save safe identity/consumption fields, never raw keys or inference text."""
    data = payload.get("data") or {}
    details = (payload.get("errors") or [{}])[0].get("details") or {}
    facts = {
        field: data.get(field, details.get(field))
        for field in (
            "plan_id",
            "plan_hash",
            "request_outcome",
            "phase",
            "request_count",
            "remote_consumption_unknown",
            "smoke_success",
            "finish_reason",
            "id",
            "raw_key_available",
        )
        if field in data or field in details
    }
    for source in ("model", "route", "api_key", "metadata"):
        value = data.get(source) or details.get(source) or {}
        if isinstance(value, dict):
            facts[source] = {
                field: value[field]
                for field in (
                    "id",
                    "route_id",
                    "name",
                    "created_at",
                    "owner_principal_id",
                    "scope",
                    "allowed_model_names",
                    "expires_at",
                )
                if field in value
            }
    return facts


class AcceptanceFailure(Exception):
    pass


def run_acceptance(
    invoke,
    plan: dict,
    *,
    source: str,
    environment: dict,
    observe_build,
    wait_timeout=300.0,
    wait_interval=2.0,
    smoke_timeout=30,
    evidence_path: Path | None = None,
    run_id: str | None = None,
) -> dict:
    report = {
        "evidence_version": 1,
        "scope": "same-deployment-generation-cleanup",
        "run_id": run_id or uuid4().hex,
        "source": source,
        "environment": environment,
        "started_at": datetime.now(UTC).isoformat(),
        "build_before": observe_build(),
        "plan": {"id": plan["plan_id"], "hash": plan["plan_hash"]},
        "stages": {name: {"status": "not_run"} for name in STAGES},
        "errors": [],
        "residual_resources": [],
        "operations": [],
        "handoff_required": False,
        "passed": False,
    }
    if evidence_path:
        plan_path = Path(str(evidence_path) + ".plan.json")
        save_evidence(plan_path, plan, create=True)
        report["plan_file"] = str(plan_path)
        save_evidence(evidence_path, report, create=True)
    applied = None
    model_name = route_name = plan["reviewed_spec"]["name"]
    owned_model = owned_route = owned_key = None
    model_attempted = key_attempted = False
    phase = "preflight"
    key_value = ""
    failed_payloads = {}
    persistence_failed = False

    def checkpoint():
        nonlocal persistence_failed
        report["owned_resources"] = {
            "model_id": owned_model,
            "route_id": owned_route,
            "key_id": owned_key,
        }
        report["handoff_required"] = (
            bool(report["residual_resources"])
            if "completed_at" in report
            else model_attempted or key_attempted
        )
        if evidence_path:
            try:
                save_evidence(evidence_path, report)
            except (OSError, ValueError, RecursionError):
                persistence_failed = True
                report["passed"] = False
                raise AcceptanceFailure("evidence_persistence_failed") from None

    def check(condition, reason):
        if not condition:
            raise AcceptanceFailure(reason)

    def fail_stage(stage, code, payload):
        if stage == "smoke":
            report["smoke"] = _failed_smoke_evidence(payload)
        failed_payloads[stage] = payload
        errors = payload.get("errors") or [{}]
        first = errors[0] if isinstance(errors[0], dict) else {}
        detail = first.get("details") or {}
        report["stages"][stage] = {
            "status": "failed",
            "exit_code": code,
            "code": first.get("code"),
            "request_outcome": detail.get("request_outcome", "unknown"),
        }
        checkpoint()
        raise AcceptanceFailure("cli_operation_failed")

    def run_cli_call(stage, *args, stdin_text=None):
        if persistence_failed:
            raise AcceptanceFailure("evidence_persistence_failed")
        if args[:2] == ("deploy", "apply") and evidence_path:
            receipt_path = str(evidence_path) + ".apply-result.json"
            report["apply_result_file"] = receipt_path
            args = (*args, "--result-file", receipt_path)
        entry = {
            "stage": stage,
            "command": list(map(str, args)),
            "status": "intent",
            "started_at": datetime.now(UTC).isoformat(),
        }
        report["operations"].append(entry)
        checkpoint()
        try:
            code, payload = invoke(*args, stdin_text=stdin_text)
        except Exception as exc:
            if stage == "smoke":
                report["smoke"] = _failed_smoke_evidence({})
            report["stages"][stage] = {
                "status": "unknown",
                "reason": type(exc).__name__,
            }
            entry.update(status="unknown", request_outcome="unknown")
            checkpoint()
            raise AcceptanceFailure("cli_outcome_unavailable") from None
        entry.update(
            status="returned",
            exit_code=code,
            ok=payload.get("ok"),
            facts=_receipt_facts(payload),
        )
        checkpoint()
        return code, payload

    def call(stage, *args, stdin_text=None):
        code, payload = run_cli_call(stage, *args, stdin_text=stdin_text)
        if code != 0 or payload.get("ok") is not True:
            fail_stage(stage, code, payload)
        report["stages"][stage] = {
            "status": "passed",
            "observed_at": datetime.now(UTC).isoformat(),
        }
        checkpoint()
        return payload["data"]

    def items(stage, command, *args, key="items"):
        values = call(stage, command, "list", *args)[key]
        check(isinstance(values, list), "inventory_unavailable")
        return values

    def target(stage):
        status = call(stage, "models", "status", "--id", owned_model)
        model = status["model"]
        check(
            model["id"] == owned_model
            and model["name"] == model_name
            and model["replicas"] > 0
            and model["replicas"] == model["ready_replicas"],
            "model_not_ready",
        )
        route = call(stage, "routes", "get", "--id", owned_route)["resource"]
        targets = items(stage, "route-targets", "--route-id", owned_route)
        check(
            route["id"] == owned_route
            and route["name"] == route_name
            and len(targets) == 1,
            "route_not_exclusive",
        )
        binding = targets[0]
        check(
            binding["route_id"] == owned_route
            and binding["model_id"] == owned_model
            and not binding.get("provider_id")
            and not binding.get("fallback_status_codes")
            and not binding.get("overridden_model_name"),
            "target_not_exclusive",
        )
        return {
            "model_id": owned_model,
            "model_created_at": model.get("created_at"),
            "route_id": owned_route,
            "route_created_at": route.get("created_at"),
            "route_name": route_name,
            "effective_name": route.get("effective_name") or route_name,
            "target_id": binding["id"],
            "target_created_at": binding.get("created_at"),
            "weight": binding.get("weight"),
        }

    try:
        before_models = items(phase, "models", key="models")
        before_routes = items(phase, "routes")
        before_keys = items(phase, "api-keys")
        check(
            not any(m["name"] == model_name for m in before_models)
            and not any(r["name"] == route_name for r in before_routes),
            "preexisting_deployment_or_route",
        )
        report["stages"][phase] = {"status": "passed", "names_absent": True}
        phase = "apply"
        model_attempted = True
        applied = call(
            phase,
            "deploy",
            "apply",
            "--plan-file",
            "-",
            "--confirm",
            "--wait",
            "--wait-timeout",
            wait_timeout,
            "--wait-interval",
            wait_interval,
            stdin_text=json.dumps(plan),
        )
        mid = applied["model"]["id"]
        check(
            type(mid) is int
            and mid > 0
            and mid not in {m["id"] for m in before_models}
            and applied["model"]["name"] == model_name,
            "created_model_identity_unknown",
        )
        owned_model = mid
        rid = applied["route"].get("route_id")
        check(
            type(rid) is int
            and rid > 0
            and rid not in {r["id"] for r in before_routes}
            and applied["route"]["name"] == route_name,
            "created_route_identity_unknown",
        )
        owned_route = rid
        check(
            applied["plan_id"] == plan["plan_id"]
            and applied["plan_hash"] == plan["plan_hash"]
            and applied["wait"]["completed"] is True
            and applied.get("verification", {}).get("configuration") == "matched",
            "apply_receipt_mismatch",
        )
        report["stages"][phase]["identity"] = {
            "model_id": mid,
            "route_id": rid,
            "plan_id": applied["plan_id"],
            "plan_hash": applied["plan_hash"],
        }
        report["stages"][phase]["verification"] = applied["verification"]
        checkpoint()
        phase = "ready"
        report["target"] = target(phase)
        phase = "access"
        key_attempted = True
        key_name = "gpustackctl-acceptance-" + report["run_id"]
        access = call(
            phase,
            "access",
            "create",
            "--yes",
            "--route",
            route_name,
            "--key-name",
            key_name,
            "--expires-in",
            120,
        )
        key = access["api_key"]
        check(
            type(key["id"]) is int
            and key["id"] > 0
            and key["id"] not in {k["id"] for k in before_keys},
            "created_key_identity_unknown",
        )
        owned_key = key["id"]
        report["credential"] = {
            k: key.get(k)
            for k in ("id", "name", "scope", "allowed_model_names", "expires_at")
        }
        check(
            key.get("name") == key_name
            and key["scope"] == ["inference"]
            and key["allowed_model_names"] == [report["target"]["effective_name"]]
            and key.get("expires_at"),
            "restricted_key_not_verified",
        )
        key_value = key["value"]
        check(
            isinstance(key_value, str) and bool(key_value.strip()),
            "inference_key_missing",
        )
        check(target(phase) == report["target"], "target_drift_before_inference")
        phase = "smoke"
        smoke = call(
            phase,
            "models",
            "smoke",
            "--route",
            route_name,
            "--stream",
            "--max-tokens",
            256,
            "--timeout",
            smoke_timeout,
            "--api-key-stdin",
            stdin_text=key_value,
        )
        report["smoke"] = {
            k: smoke.get(k)
            for k in (
                "smoke_success",
                "request_count",
                "model",
                "http_status",
                "finish_reason",
                "response_content_length",
            )
        }
        report["smoke"]["route_id"] = smoke["route"]["route_id"]
        phase = "target_after"
        report["target_after"] = target(phase)
        check(
            report["target_after"] == report["target"], "target_drift_after_inference"
        )
    except (AcceptanceFailure, KeyError, TypeError, ValueError) as exc:
        if phase == "apply" and owned_model is None:
            # A confirmed create followed by failed waiting still owns the model.
            # Reconciled observations of an UNKNOWN create do not grant ownership.
            detail = (failed_payloads.get("apply", {}).get("errors") or [{}])[0].get(
                "details"
            ) or {}
            created = (
                (detail.get("created_resources") or {}).get("model")
                or detail.get("model")
                or {}
            )
            mid = created.get("id", detail.get("model_id"))
            if (
                detail.get("request_outcome") == "succeeded"
                and detail.get("plan_hash") == plan["plan_hash"]
                and type(mid) is int
                and mid > 0
                and mid not in {m["id"] for m in before_models}
                and created.get("name", detail.get("model_name")) == model_name
            ):
                owned_model = mid
                report["stages"]["apply"]["known_created_model_id"] = mid
            route = detail.get("route") or {}
            rid = route.get("route_id")
            if (
                owned_model
                and type(rid) is int
                and rid > 0
                and rid not in {r["id"] for r in before_routes}
                and route.get("name") == route_name
            ):
                owned_route = rid
        report["errors"].append(
            {
                "stage": phase,
                "reason": str(exc)
                if isinstance(exc, AcceptanceFailure)
                else "malformed_cli_evidence",
            }
        )
        if report["stages"][phase]["status"] == "passed":
            report["stages"][phase]["status"] = "failed"
    finally:
        # A cleanup failure never prevents an independent owned resource's cleanup.
        def cleanup(stage, action, resource, identifier, attempted):
            if identifier is None:
                report["stages"][stage] = {
                    "status": "unknown" if attempted else "not_required"
                }
                if attempted:
                    report["residual_resources"].append(
                        {
                            "resource": resource,
                            "id": None,
                            "status": "ownership_unknown",
                        }
                    )
                return
            try:
                action()
            except (AcceptanceFailure, KeyError, TypeError, ValueError) as exc:
                report["stages"][stage] = {"status": "failed"}
                report["errors"].append(
                    {
                        "stage": stage,
                        "reason": str(exc)
                        if isinstance(exc, AcceptanceFailure)
                        else "cleanup_evidence_invalid",
                    }
                )
                report["residual_resources"].append(
                    {
                        "resource": resource,
                        "id": identifier,
                        "status": "not_verified_absent",
                    }
                )

        def key_cleanup():
            key = call("cleanup_key", "api-keys", "get", "--id", owned_key)["resource"]
            check(
                key["name"] == report["credential"]["name"]
                and key["scope"] == report["credential"]["scope"]
                and key["allowed_model_names"]
                == report["credential"]["allowed_model_names"],
                "key_ownership_drift",
            )
            call("cleanup_key", "api-keys", "delete", "--id", owned_key, "--yes")
            check(
                owned_key not in {k["id"] for k in items("cleanup_key", "api-keys")},
                "key_still_present",
            )

        def model_cleanup():
            observed = call("cleanup_model", "models", "status", "--id", owned_model)[
                "model"
            ]
            check(
                observed["name"] == model_name
                and (
                    "target" not in report
                    or observed.get("created_at")
                    == report["target"]["model_created_at"]
                ),
                "model_ownership_drift",
            )
            delete_data = call(
                "cleanup_model", "models", "delete", "--id", owned_model, "--yes"
            )
            if delete_data.get("cleanup_pending") is True:
                deleted_at = delete_data.get("deleted_at")
                check(
                    delete_data.get("deleted") is False
                    and isinstance(deleted_at, str)
                    and bool(deleted_at.strip()),
                    "model_cleanup_pending_invalid",
                )
                deadline = time.monotonic() + float(wait_timeout)
                gone = False
                while True:
                    code, status_payload = run_cli_call(
                        "cleanup_model", "models", "status", "--id", owned_model
                    )
                    errors = status_payload.get("errors") or []
                    first = errors[0] if errors and isinstance(errors[0], dict) else {}
                    error_code = first.get("code")
                    if code != 0 and error_code == "remote_not_found":
                        gone = True
                        break
                    if (
                        code != 0 or status_payload.get("ok") is not True
                    ) and error_code != "remote_unavailable":
                        fail_stage("cleanup_model", code, status_payload)
                    if time.monotonic() >= deadline:
                        if code != 0 or status_payload.get("ok") is not True:
                            fail_stage("cleanup_model", code, status_payload)
                        break
                    remaining = deadline - time.monotonic()
                    if remaining > 0 and wait_interval > 0:
                        time.sleep(min(float(wait_interval), remaining))
                check(gone, "model_still_present")
            else:
                check(delete_data.get("deleted") is True, "model_still_present")
            check(
                owned_model
                not in {
                    m["id"] for m in items("cleanup_model", "models", key="models")
                },
                "model_still_present",
            )

        def targets_cleanup():
            check(
                not items(
                    "cleanup_targets", "route-targets", "--route-id", owned_route
                ),
                "route_targets_remain",
            )

        def route_cleanup():
            routes = items("cleanup_route", "routes")
            found = [r for r in routes if r["id"] == owned_route]
            if found:
                check(
                    found[0]["name"] == route_name
                    and (
                        "target" not in report
                        or found[0].get("created_at")
                        == report["target"]["route_created_at"]
                    )
                    and not items(
                        "cleanup_route", "route-targets", "--route-id", owned_route
                    ),
                    "route_ownership_or_targets_changed",
                )
                call("cleanup_route", "routes", "delete", "--id", owned_route, "--yes")
                check(
                    owned_route
                    not in {r["id"] for r in items("cleanup_route", "routes")},
                    "route_still_present",
                )

        cleanup("cleanup_key", key_cleanup, "api_key", owned_key, key_attempted)
        cleanup("cleanup_model", model_cleanup, "model", owned_model, model_attempted)
        cleanup(
            "cleanup_targets",
            targets_cleanup,
            "route_targets",
            owned_route,
            model_attempted,
        )
        cleanup("cleanup_route", route_cleanup, "route", owned_route, model_attempted)
        key_value = ""
        try:
            report["build_after"] = observe_build()
        except Exception as exc:
            report["build_after"] = None
            report["errors"].append({"stage": "build", "reason": type(exc).__name__})
        report["stages"]["build"] = {
            "status": "passed"
            if report["build_after"] == report["build_before"]
            else "failed"
        }
        report["completed_at"] = datetime.now(UTC).isoformat()
        native_plan, native_receipt = plan, applied
        if evidence_path:
            from gpustack_ctl.core.errors import CLIError

            try:
                native_plan, native_receipt = load_acceptance_records(evidence_path)
            except (CLIError, OSError, ValueError):
                native_plan = native_receipt = None
        report["problems"] = evidence_problems(
            report,
            build=report["build_before"],
            run_id=report["run_id"],
            environment=environment,
            source=source,
            plan=native_plan,
            receipt=native_receipt,
        )
        report["passed"] = not report["problems"]
        checkpoint()
    return report
