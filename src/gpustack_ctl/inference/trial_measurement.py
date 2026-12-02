"""Repeated fixed-load trials attributed to observed single-target runtime evidence."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from math import isfinite
from uuid import uuid4

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import CLIError, UserActionRequiredError, ValidationError
from ..models.configuration_snapshot import validate_snapshot
from ..runtime.instance_rollout import correlate_receipt, verify_runtime_configuration
from ..runtime.runtime_configuration import same_runtime_observation
from ..runtime.runtime_observation import observe_current_runtime
from .benchmark import _notify_progress, run_benchmark
from .inference_execution import observe_with_deadline, response_limits
from .trial_evidence import complete_trial_evidence, trial_outcomes


def _server_version(client, deadline: float) -> dict:
    """Read a bounded, same-server version observation, never a capability claim."""
    evidence = {
        "source": "openapi.info.version",
        "status": "unknown",
        "server_version": None,
        "observed_at": datetime.now(UTC).isoformat(),
    }
    try:
        document = observe_with_deadline(
            min(deadline, time.monotonic() + 2.0),
            lambda: adapt_client(client).get_openapi_json(refresh=True),
        )
    except CLIError as exc:
        evidence["reason"] = exc.code
        return evidence
    info = document.get("info") if isinstance(document, dict) else None
    version = info.get("version") if isinstance(info, dict) else None
    if (
        isinstance(info, dict)
        and info.get("title") == "GPUStack"
        and isinstance(version, str)
        and len(version) <= 96
        and re.fullmatch(r"v?[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.+-]+)?", version)
    ):
        evidence.update(status="observed", server_version=version)
    return evidence


def _require_stable_version(before: dict, after: dict) -> None:
    if before["server_version"] != after["server_version"]:
        reason = (
            "trial_environment_drift"
            if before["status"] == after["status"] == "observed"
            else "trial_environment_unverifiable"
        )
        raise UserActionRequiredError(
            "Server version evidence changed during the trial set; paid samples were retained.",
            details={"reason": reason},
        )


def run_trials(
    client,
    *,
    snapshot=None,
    plan=None,
    receipt=None,
    rollout_file=None,
    trials=2,
    trial_seconds=30.0,
    cache_policy="uncontrolled",
    allow_sample_failures=False,
    on_progress: Callable[[str], None] | None = None,
    **options,
):
    if type(trials) is not int or not 2 <= trials <= 10:
        raise ValidationError("Trials must be an integer between 2 and 10.")
    for seconds in (trial_seconds, options["max_duration_seconds"]):
        if (
            type(seconds) not in (int, float)
            or not 0.01 <= seconds <= 3600
            or not isfinite(seconds)
        ):
            raise ValidationError(
                "Trial time limits must be finite and between 0.01 and 3600 seconds."
            )
    if cache_policy != "uncontrolled" or (snapshot is None) == (plan is None):
        raise ValidationError(
            "Trials require exactly one snapshot or correlated runtime plan; cache policy is uncontrolled."
        )
    response_bytes, line_bytes = response_limits(options.get("max_response_bytes"))
    if snapshot is not None:
        validate_snapshot(snapshot)
        if not snapshot["restoration_complete"]:
            raise ValidationError("Trial snapshot is incomplete.")
        identity, revision = snapshot["identity"], snapshot["configuration_revision"]
    else:
        checked = correlate_receipt(client, plan, receipt)
        identity, revision = (
            checked["target_identity"],
            checked["configuration_after_revision"],
        )
    if options["route_name"] not in {
        identity.get("route_name"),
        identity.get("effective_name"),
    }:
        raise ValidationError("Trial route does not match its evidence.")
    started = time.monotonic()
    deadline = started + options["max_duration_seconds"]
    report = {
        "result_version": "trials-v2" if allow_sample_failures else "trials-v1",
        "trial_id": str(uuid4()),
        "created_at": datetime.now(UTC).isoformat(),
        "identity": identity,
        "configuration_revision": revision,
        "source_plan_id": plan.get("plan_id") if plan else None,
        "source_plan_hash": plan.get("plan_hash") if plan else None,
        "trial_success": False,
        "attribution": "inconclusive",
        "trials": [],
        "inference_requests": 0,
        "remote_consumption_unknown": False,
        "workload": {
            k: options[k]
            for k in (
                "iterations",
                "concurrency",
                "warmup",
                "max_tokens",
                "timeout_seconds",
                "dataset_digest",
            )
        },
        "response_limits": {
            "max_response_bytes": response_bytes,
            "max_line_bytes": line_bytes,
        },
        "environment": {
            "backend": revision["configuration"].get("backend"),
            "configured_backend_version": revision["configuration"].get(
                "backend_version"
            ),
            "backend_version": None,
            "backend_version_source": "current_instance_startup_logs",
            "backend_build_identity": "unknown",
            "server_version": None,
            "background_load": "unknown",
        },
        "comparison": {
            "status": "inconclusive",
            "reasons": ["background_load_uncontrolled", "cache_state_uncontrolled"],
        },
    }
    if allow_sample_failures:
        report.update(
            measurement_valid=False,
            metric_scope={
                "latency": "successful_requests_only",
                "success_rate": "all_measurement_requests",
            },
        )
    report["workload"].update(
        trials=trials, trial_seconds=trial_seconds, cache_policy=cache_policy
    )
    warnings = []

    def proof():
        if plan is not None:
            return verify_runtime_configuration(
                client,
                path=rollout_file,
                plan=plan,
                applied_result=receipt,
                deadline=deadline,
            )
        return observe_current_runtime(
            client, identity=identity, revision=revision, deadline=deadline
        )

    measurement_in_progress = False
    try:
        for ordinal in range(trials):
            trial_number = ordinal + 1
            _notify_progress(
                on_progress, f"Trial {trial_number}/{trials}: observing runtime"
            )
            before = proof()
            environment_before = _server_version(client, deadline)
            if not report["trials"]:
                report["environment"]["server_version"] = environment_before[
                    "server_version"
                ]
                versions = [
                    item.get("backend_version_evidence", {})
                    for item in before["instances"]
                ]
                observed = {item.get("version") for item in versions}
                if (
                    versions
                    and all(item.get("status") == "observed" for item in versions)
                    and len(observed) == 1
                    and None not in observed
                ):
                    report["environment"]["backend_version"] = observed.pop()
                else:
                    report["comparison"]["reasons"].append(
                        "backend_version_unobserved_or_mixed"
                    )
            if (
                environment_before["status"] == "unknown"
                and "server_version_unobserved" not in report["comparison"]["reasons"]
            ):
                report["comparison"]["reasons"].append("server_version_unobserved")
            if report["trials"]:
                _require_stable_version(
                    report["trials"][-1]["environment_after"], environment_before
                )
            if report["trials"] and not same_runtime_observation(
                before, report["trials"][-1]["runtime_after"]
            ):
                raise UserActionRequiredError(
                    "Runtime changed between trials.",
                    details={"reason": "trial_runtime_drift"},
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise UserActionRequiredError(
                    "Trial budget exhausted.", details={"reason": "trial_deadline"}
                )
            measurement_in_progress = True
            _notify_progress(
                on_progress, f"Trial {trial_number}/{trials}: measuring runtime"
            )
            trial_progress_kwargs = (
                {
                    "on_progress": lambda msg, n=trial_number: _notify_progress(
                        on_progress, f"Trial {n}/{trials}: {msg}"
                    )
                }
                if on_progress is not None
                else {}
            )
            result, notes = run_benchmark(
                client,
                **{**options, "max_duration_seconds": min(trial_seconds, remaining)},
                expected_route_id=identity["route_id"],
                **trial_progress_kwargs,
            )
            warnings.extend(notes)
            measurement_in_progress = False
            report["inference_requests"] += (
                result["counts"]["sent"] + result["counts"]["warmup_sent"]
            )
            report["remote_consumption_unknown"] |= result["remote_consumption_unknown"]
            entry = {
                "ordinal": ordinal,
                "runtime_before": before,
                "runtime_after": None,
                "environment_before": environment_before,
                "environment_after": None,
                "benchmark": result,
            }
            report["trials"].append(entry)
            _notify_progress(
                on_progress,
                f"Trial {trial_number}/{trials}: verifying post-trial runtime",
            )
            entry["runtime_after"] = proof()
            entry["environment_after"] = _server_version(client, deadline)
            _require_stable_version(environment_before, entry["environment_after"])
            if not same_runtime_observation(before, entry["runtime_after"]):
                raise UserActionRequiredError(
                    "Runtime changed during measurement.",
                    details={"reason": "trial_runtime_drift"},
                )
            if (
                (not allow_sample_failures and not result["benchmark_success"])
                or result["termination_reason"] != "completed"
                or result["remote_consumption_unknown"]
                or result["counts"]["sent"] != result["counts"]["planned"]
                or result["counts"]["cancelled"] != 0
                or not all(sample["success"] for sample in result["warmup_samples"])
                or result["comparison"].get("configuration_unchanged") is not True
            ):
                raise UserActionRequiredError(
                    "Measurement did not retain complete successful evidence.",
                    details={"reason": "trial_measurement_incomplete"},
                )
        report["trial_success"] = all(
            t["benchmark"]["benchmark_success"] for t in report["trials"]
        )
        truncated_only = bool(report["trials"]) and all(
            t["benchmark"]["counts"]["succeeded"] > 0
            and t["benchmark"]["counts"]["truncated"]
            == t["benchmark"]["counts"]["succeeded"]
            for t in report["trials"]
        )
        if truncated_only:
            report["attribution"] = "inconclusive"
            report["attribution_reason"] = "truncated_samples_only"
        else:
            report["attribution"] = "verified_single_target"
        if allow_sample_failures:
            report.update(measurement_valid=True, outcomes=trial_outcomes(report))
            if not complete_trial_evidence(report):
                report["measurement_valid"] = False
                raise UserActionRequiredError(
                    "Measurement evidence is incomplete or inconsistent.",
                    details={"reason": "trial_measurement_incomplete"},
                )
    except CLIError as exc:
        if measurement_in_progress:
            count = exc.details.get("request_count")
            if type(count) is int and count >= 0:
                report["inference_requests"] += count
            report["remote_consumption_unknown"] |= exc.details.get(
                "remote_consumption_unknown", count != 0
            )
        report["reason"] = exc.details.get("reason", exc.code)
        report["comparison"]["reasons"].append(report["reason"])
        report["elapsed_seconds"] = time.monotonic() - started
        exc.data = report
        raise
    report["elapsed_seconds"] = time.monotonic() - started
    return report, warnings
