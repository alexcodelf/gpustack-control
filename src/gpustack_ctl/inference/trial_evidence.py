"""Consistency checks shared by trial admission and historical comparison.

This validates a recorded observation, not its authenticity or current server
state. Missing legacy environment evidence stays unknown rather than invented.
"""

from __future__ import annotations

from typing import Any

from ..core.errors import CLIError
from ..models.configuration_identity import compare_configuration_revisions
from ..runtime.runtime_configuration import (
    runtime_evidence_matches,
    same_runtime_observation,
)

# Older reports omitted both budgets and used these fixed values.
_LEGACY_RESPONSE_LIMITS = {
    "max_response_bytes": 2_000_000,
    "max_line_bytes": 262_144,
}


def trial_outcomes(report: dict) -> dict:
    """Aggregate known measurement outcomes; warmup is accounted separately."""
    counts = [t["benchmark"]["counts"] for t in report["trials"]]
    planned = sum(c["planned"] for c in counts)
    succeeded = sum(c["succeeded"] for c in counts)
    return {
        "planned": planned,
        "succeeded": succeeded,
        "failed": sum(c["failed"] for c in counts),
        "success_rate": succeeded / planned if planned else None,
    }


def complete_trial_evidence(report: Any) -> bool:
    """Require the per-trial chain, not only a top-level success flag."""
    try:
        if not isinstance(report, dict) or report.get("result_version") not in {
            "trials-v1",
            "trials-v2",
        }:
            return False
        mixed = report["result_version"] == "trials-v2"
        attribution = report.get("attribution")
        truncated_only_attribution = (
            attribution == "inconclusive"
            and report.get("attribution_reason") == "truncated_samples_only"
        )
        if (
            (
                report.get("measurement_valid") is not True
                if mixed
                else report.get("trial_success") is not True
            )
            or (
                attribution != "verified_single_target"
                and not truncated_only_attribution
            )
            or report.get("remote_consumption_unknown") is not False
        ):
            return False
        revision = report["configuration_revision"]
        if compare_configuration_revisions(revision, revision)["status"] != "matched":
            return False
        identity, workload, trials = (
            report["identity"],
            report["workload"],
            report["trials"],
        )
        if (
            not isinstance(identity, dict)
            or not isinstance(workload, dict)
            or not isinstance(report["environment"], dict)
            or not isinstance(trials, list)
            or type(workload.get("trials")) is not int
            or not 2 <= len(trials) == workload["trials"] <= 10
        ):
            return False
        if (
            any(
                type(identity.get(k)) is not int
                for k in ("model_id", "route_id", "cluster_id")
            )
            or not isinstance(identity.get("server_url"), str)
            or len(identity.get("target_ids", [])) != 1
        ):
            return False
        legacy_limits = "response_limits" not in report
        limits = report.get("response_limits", _LEGACY_RESPONSE_LIMITS)
        if not isinstance(limits, dict) or any(
            type(limits.get(key)) is not int or limits[key] <= 0
            for key in _LEGACY_RESPONSE_LIMITS
        ):
            return False
        requests = 0
        previous = None
        for ordinal, trial in enumerate(trials):
            if trial["ordinal"] != ordinal:
                return False
            before, after = trial["runtime_before"], trial["runtime_after"]
            if (
                not runtime_evidence_matches(
                    before, identity=identity, revision=revision
                )
                or not runtime_evidence_matches(
                    after, identity=identity, revision=revision
                )
                or not same_runtime_observation(before, after)
                or (
                    previous is not None
                    and not same_runtime_observation(before, previous)
                )
                or not isinstance(before.get("instances"), list)
                or not before["instances"]
            ):
                return False
            previous = after
            benchmark = trial["benchmark"]
            if (
                benchmark["result_version"] != "v1"
                or (not mixed and benchmark["benchmark_success"] is not True)
                or benchmark["remote_consumption_unknown"] is not False
                or benchmark["termination_reason"] != "completed"
                or benchmark["comparison"].get("configuration_unchanged") is not True
                or benchmark["route"]["route_id"] != identity["route_id"]
            ):
                return False
            load, counts = benchmark["load"], benchmark["counts"]
            if legacy_limits:
                if any(key in load for key in _LEGACY_RESPONSE_LIMITS):
                    return False
            elif any(
                type(load.get(key)) is not int or load[key] != limits[key]
                for key in _LEGACY_RESPONSE_LIMITS
            ):
                return False
            if any(
                load[k] != workload[k]
                for k in (
                    "dataset_digest",
                    "iterations",
                    "concurrency",
                    "warmup",
                    "max_tokens",
                    "timeout_seconds",
                )
            ):
                return False
            if type(load["prompt_count"]) is not int or load["prompt_count"] <= 0:
                return False
            planned = load["prompt_count"] * workload["iterations"]
            if (
                any(
                    type(counts[k]) is not int
                    for k in (
                        "planned",
                        "sent",
                        "succeeded",
                        "failed",
                        "cancelled",
                        "warmup_sent",
                    )
                )
                or not 0
                < planned
                == counts["planned"]
                == counts["sent"]
                == counts["succeeded"] + counts["failed"]
                or counts["succeeded"] < 0
                or counts["failed"] < 0
                or (not mixed and counts["failed"] != 0)
                or counts["cancelled"] != 0
                or counts["warmup_sent"] != workload["warmup"]
            ):
                return False
            for samples, expected, phase in (
                (benchmark["samples"], planned, "measurement"),
                (benchmark["warmup_samples"], workload["warmup"], "warmup"),
            ):
                if (
                    not isinstance(samples, list)
                    or len(samples) != expected
                    or any(
                        type(s.get("success")) is not bool
                        or s.get("sent") is not True
                        or type(s.get("ordinal")) is not int
                        or s["ordinal"] != ordinal
                        or s.get("phase") != phase
                        or (
                            not s["success"]
                            and (
                                not mixed
                                or phase == "warmup"
                                or not isinstance(s.get("error"), dict)
                                or s["error"].get("reason")
                                not in {
                                    "inference_request_failed",
                                    "inference_service_error",
                                }
                            )
                        )
                        for ordinal, s in enumerate(samples)
                    )
                ):
                    return False
            successes = sum(s["success"] for s in benchmark["samples"])
            if successes != counts["succeeded"] or benchmark[
                "benchmark_success"
            ] is not (counts["failed"] == 0):
                return False
            if truncated_only_attribution:
                truncated_count = counts.get("truncated")
                observed_truncated = sum(
                    s["success"] and s.get("finish_reason") == "length"
                    for s in benchmark["samples"]
                )
                if (
                    counts["succeeded"] <= 0
                    or type(truncated_count) is not int
                    or truncated_count != counts["succeeded"]
                    or observed_truncated != truncated_count
                ):
                    return False
            requests += counts["sent"] + counts["warmup_sent"]
            # Older trials-v1 records have no version observation. Do not invent
            # it, but never accept a present contradictory observation.
            if "environment_before" in trial or "environment_after" in trial:
                env_before, env_after = (
                    trial["environment_before"],
                    trial["environment_after"],
                )
                if (
                    not isinstance(env_before, dict)
                    or not isinstance(env_after, dict)
                    or env_before.get("server_version")
                    != env_after.get("server_version")
                    or env_before.get("server_version")
                    != report["environment"].get("server_version")
                ):
                    return False
        if mixed and (
            report.get("outcomes") != trial_outcomes(report)
            or report.get("trial_success")
            is not all(t["benchmark"]["benchmark_success"] for t in trials)
        ):
            return False
        return (
            type(report["inference_requests"]) is int
            and report["inference_requests"] == requests
        )
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError, CLIError):
        return False
