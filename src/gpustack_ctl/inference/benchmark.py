"""Bounded, repeatable inference benchmarks for an existing GPUStack route."""

from __future__ import annotations

import hashlib
import math
import threading
import uuid
from collections.abc import Callable, Iterable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, perf_counter
from typing import Any

from .. import __version__
from ..clients.gpustack_adapter import adapt_client
from ..core.errors import APIError, CLIError, UserActionRequiredError, ValidationError
from ..core.file_input import read_record_or_stdin_bytes
from ..core.redaction import scrub_public_text
from ..core.urls import derive_inference_api_base
from ..core.value_utils import int_or_none
from ..models.configuration_identity import configuration_revision
from ..models.configuration_schema import read_configuration_schema
from ..resources.route_identity import (
    ensure_chat_completions_route_category,
    resolve_route_identity,
)
from ..runtime.operation_records import reserve_result_file, write_result_document
from .inference_execution import (
    InferenceRun,
    observe_with_deadline,
    response_limits,
    run_sync,
)
from .inference_protocol import completion_tokens, response_validation_details

BENCHMARK_RESULT_VERSION = "v1"
MAX_ITERATIONS = 1000
MAX_CONCURRENCY = 32
MAX_WARMUP = 100
MAX_REQUESTS = 1000
MAX_PROMPTS_BYTES = 8_000_000


def _prompts_digest(prompts: list[str]) -> str:
    return hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest()


def _notify_progress(on_progress: Callable[[str], None] | None, message: str) -> None:
    """Invoke a progress callback without interrupting benchmark execution."""
    if on_progress is None:
        return
    with suppress(Exception):
        on_progress(message)


def load_prompts_file(path: str) -> tuple[list[str], str]:
    """Load one non-empty UTF-8 prompt per line and return a dataset digest."""

    try:
        content = read_record_or_stdin_bytes(
            path, allow_stdin=True, max_bytes=MAX_PROMPTS_BYTES
        ).decode("utf-8")
    except (OSError, UnicodeError, ValueError, CLIError):
        raise ValidationError(
            "Prompts must be piped UTF-8 stdin or a regular UTF-8 file of at most 8000000 bytes; links and special files are not accepted.",
            details={"path": path, "reason": "prompts_input_invalid"},
        ) from None
    prompts = [line.strip() for line in content.splitlines() if line.strip()]
    if not prompts:
        raise ValidationError(
            "Benchmark prompts file must contain at least one non-empty line."
        )
    digest = _prompts_digest(prompts)
    return prompts, digest


def run_benchmark(
    client: Any,
    *,
    management_base_url: str,
    route_name: str,
    api_key: str,
    prompts: list[str],
    iterations: int = 1,
    concurrency: int = 1,
    warmup: int = 0,
    max_tokens: int = 32,
    timeout_seconds: float = 30.0,
    max_response_bytes: int | None = None,
    max_duration_seconds: float = 300.0,
    dataset_digest: str | None = None,
    stop_event: threading.Event | None = None,
    expected_route_id: int | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run a bounded benchmark while keeping unsent work cancelable."""

    try:
        _validate_options(
            api_key=api_key,
            prompts=prompts,
            iterations=iterations,
            concurrency=concurrency,
            warmup=warmup,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            max_duration_seconds=max_duration_seconds,
        )
        response_bytes, line_bytes = response_limits(max_response_bytes)
        normalized_api_key = api_key.strip()
        credential_evidence = adapt_client(client).validate_restricted_inference_key(
            normalized_api_key
        )
        run_started = perf_counter()
        deadline = monotonic() + max_duration_seconds
        route, warnings = observe_with_deadline(
            deadline,
            lambda: resolve_route_identity(client, route_name, True),
        )
        if expected_route_id is not None and route.get("id") != expected_route_id:
            raise UserActionRequiredError(
                "Benchmark route changed; no inference was sent.",
                details={"reason": "benchmark_route_drift", "request_count": 0},
            )
        public_requested_route = scrub_public_text(route_name)
        raw_effective_model_name = route.get("effective_name")
        route_identity = {
            "route_id": route.get("id"),
            "route_name": scrub_public_text(route.get("name")),
            "requested_route": public_requested_route,
            "effective_model_name": scrub_public_text(raw_effective_model_name),
            "identity_verified": route.get("identity_verified"),
            "ready_targets": route.get("ready_targets"),
            "target_count": route.get("target_count"),
        }
        if not route.get("identity_verified", False) or not raw_effective_model_name:
            raise UserActionRequiredError(
                "The route-visible model name could not be verified; benchmark was not sent.",
                details={
                    "reason": "route_identity_unverified",
                    "request_count": 0,
                    "route": route_identity,
                },
            )
        ensure_chat_completions_route_category(
            route, route_identity, operation="benchmark"
        )
        ready_targets = int_or_none(route.get("ready_targets"), coerce=True)
        if ready_targets is None:
            raise UserActionRequiredError(
                "Route readiness is unknown; benchmark was not sent.",
                details={
                    "reason": "route_readiness_unknown",
                    "request_count": 0,
                    "route": route_identity,
                },
            )
        if ready_targets <= 0:
            raise UserActionRequiredError(
                "Route has no ready target; benchmark was not sent.",
                details={
                    "reason": "route_not_ready",
                    "request_count": 0,
                    "route": route_identity,
                },
            )

        adapter = adapt_client(client)
        _notify_progress(on_progress, f"Inspecting route {public_requested_route}")
        deployment_before = _observe_deployments(
            adapter, route_identity["route_id"], deadline=deadline
        )
        endpoint = f"{derive_inference_api_base(management_base_url)}/chat/completions"
    except CLIError as exc:
        exc.details.update(request_count=0, remote_consumption_unknown=False)
        raise
    planned = iterations * len(prompts)
    warmup_results, measured, elapsed, stop_reason = run_sync(
        lambda: _measure(
            client,
            endpoint=endpoint,
            api_key=normalized_api_key,
            model=str(raw_effective_model_name),
            prompts=prompts,
            planned=planned,
            warmup=warmup,
            concurrency=concurrency,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            deadline=deadline,
            stop_event=stop_event,
            max_bytes=response_bytes,
            max_line_bytes=line_bytes,
            iterations=iterations,
            on_progress=on_progress,
        )
    )
    sent = sum(sample["sent"] for sample in measured)
    cancelled = planned - sent
    result = _build_result(
        route_identity=route_identity,
        endpoint=endpoint,
        prompts=prompts,
        dataset_digest=dataset_digest,
        iterations=iterations,
        concurrency=concurrency,
        warmup=warmup,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        planned=planned,
        sent=sent,
        cancelled=cancelled,
        elapsed_seconds=elapsed,
        samples=measured,
        warmup_results=warmup_results,
        interrupted=stop_reason == "user_interrupted",
    )
    result["credential_evidence"] = credential_evidence
    result["load"].update(
        max_duration_seconds=max_duration_seconds,
        max_response_bytes=response_bytes,
        max_line_bytes=line_bytes,
    )
    result["termination_reason"] = stop_reason or "completed"
    result["versions"] = {"cli": __version__, "server": None, "backend": None}
    _notify_progress(on_progress, "Verifying deployment configuration")
    deployment_after = _observe_deployments(
        adapter, route_identity["route_id"], deadline=deadline
    )
    result["run_duration_seconds"] = perf_counter() - run_started
    result["deployments"] = {"before": deployment_before, "after": deployment_after}
    if deployment_before["observed"] and deployment_after["observed"]:
        if deployment_before != deployment_after:
            result["comparison"].update(
                configuration_unchanged=False,
                comparable=False,
                reason="deployment_changed_during_measurement",
            )
        elif all(
            model["configuration_complete"] for model in deployment_before["models"]
        ):
            result["comparison"]["configuration_unchanged"] = True
        else:
            result["comparison"].update(
                configuration_unchanged=None,
                reason="configuration_comparison_incomplete",
            )
    else:
        result["comparison"]["configuration_unchanged"] = None
    result["remote_consumption_unknown"] = any(
        sample["execution"]["remote_consumption_unknown"]
        for sample in [*measured, *warmup_results]
    )
    successful = (
        result["termination_reason"] == "completed"
        and result["counts"]["succeeded"] == planned
        and all(sample.get("success") for sample in warmup_results)
    )
    result["benchmark_success"] = successful
    result["run_status"] = (
        "succeeded"
        if successful
        else "aborted"
        if result["termination_reason"] != "completed"
        else "failed"
        if result["counts"]["succeeded"] == 0
        else "partial"
    )
    if result["counts"]["truncated"]:
        warnings.append(
            {
                "code": "benchmark_samples_truncated",
                "message": (
                    f"{result['counts']['truncated']} measurement sample(s) ended with "
                    "finish_reason=length. Check final_text_present separately; "
                    "request success does not prove a complete answer."
                ),
            }
        )
    return result, warnings


def _observe_deployments(
    adapter: Any, route_id: int, *, deadline: float
) -> dict[str, Any]:
    """Record control-plane configurations without asserting per-request attribution."""
    try:
        schema = observe_with_deadline(
            deadline, lambda: read_configuration_schema(adapter, force=True)
        )
        targets = observe_with_deadline(
            deadline,
            lambda: adapter.list_items_json(
                "model_route_targets",
                resource_name="route targets",
                params={"route_id": route_id},
                paginate=True,
            ),
        )
        targets = [target for target in targets if target.get("route_id") == route_id]
        model_ids = sorted(
            {
                target["model_id"]
                for target in targets
                if type(target.get("model_id")) is int
            }
        )
        models = []
        for model_id in model_ids:
            model = observe_with_deadline(
                deadline,
                lambda model_id=model_id: adapter.get_item_json(
                    "models", model_id, resource_name="model"
                ),
            )
            if model.get("id") != model_id:
                raise ValidationError(
                    "Model observation did not match the requested identity."
                )
            revision = configuration_revision(model, schema=schema)
            missing = [
                field
                for field in revision["missing_fields"]
                if revision["missing_field_reasons"].get(field) != "preserved_current"
            ]
            models.append(
                {
                    "model_id": model_id,
                    "cluster_id": model.get("cluster_id"),
                    "organization_id": model.get("organization_id"),
                    "backend": model.get("backend"),
                    "backend_version": model.get("backend_version"),
                    "configuration_hash": revision["hash"],
                    "configuration_schema": schema["fingerprint"] if schema else None,
                    "not_applicable_fields": revision.get("not_applicable_fields", []),
                    "configuration_complete": not missing,
                    "missing_configuration_fields": missing,
                }
            )
        return {
            "observed": bool(targets) and bool(models),
            "models": models,
            "targets": sorted(
                [
                    {
                        key: target.get(key)
                        for key in ("id", "model_id", "weight", "fallback_status_codes")
                    }
                    for target in targets
                ],
                key=lambda target: str(target["id"]),
            ),
        }
    except CLIError as exc:
        return {"observed": False, "models": [], "targets": [], "error_code": exc.code}


def save_benchmark_result(result: dict[str, Any], path: str) -> str:
    """Write a private, versioned result without overwriting an existing file."""

    with reserve_result_file(path, create_parents=True) as stream:
        write_result_document(stream, result, evidence=result)
    return str(Path(path).expanduser())


async def _measure(
    client: Any,
    *,
    endpoint: str,
    api_key: str,
    model: str,
    prompts: list[str],
    planned: int,
    warmup: int,
    concurrency: int,
    max_tokens: int,
    timeout_seconds: float,
    deadline: float,
    stop_event: threading.Event | None,
    max_bytes: int,
    max_line_bytes: int,
    iterations: int,
    on_progress: Callable[[str], None] | None,
):
    def payloads(count):
        return [
            {
                "model": model,
                "messages": [{"role": "user", "content": prompts[i % len(prompts)]}],
                "max_tokens": max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": 0,
            }
            for i in range(count)
        ]

    run = InferenceRun(
        client,
        endpoint=endpoint,
        api_key=api_key,
        deadline=deadline,
        stop_event=stop_event,
        allow_reasoning_only=True,
        max_bytes=max_bytes,
        max_line_bytes=max_line_bytes,
    )
    warmup_samples, measured = [], []
    elapsed = 0.0
    try:
        async with run:
            if warmup > 0:
                sample_word = "sample" if warmup == 1 else "samples"
                _notify_progress(on_progress, f"Warmup {warmup} {sample_word}")
                warmup_samples = await run.execute(
                    payloads(warmup), concurrency=1, timeout_seconds=timeout_seconds
                )
            iter_word = "iteration" if iterations == 1 else "iterations"
            req_word = "request" if planned == 1 else "requests"
            _notify_progress(
                on_progress,
                f"Benchmarking {iterations} {iter_word} ({planned} {req_word}, concurrency={concurrency})",
            )
            started = perf_counter()
            measured = await run.execute(
                payloads(planned),
                concurrency=concurrency,
                timeout_seconds=timeout_seconds,
            )
            elapsed = perf_counter() - started
    except CLIError as exc:
        if exc.code != "inference_cleanup_failed":
            raise
        # The request results are known even if closing the run-owned client
        # fails. Preserve the report, but never turn cleanup failure into success.
        run.stop_reason = "cleanup_failed"
    return (
        _benchmark_samples(warmup_samples, "warmup"),
        _benchmark_samples(measured, "measurement"),
        elapsed,
        run.stop_reason,
    )


def _benchmark_samples(
    samples: list[dict[str, Any]], phase: str
) -> list[dict[str, Any]]:
    """Metric projection only; request lifetime stays inside InferenceRun."""
    results = []
    for ordinal, sample in enumerate(samples):
        parsed = sample["result"] or {}
        latency = sample["latency_seconds"]
        tokens = completion_tokens(parsed.get("usage")) if sample["success"] else None
        item = {
            "ordinal": ordinal,
            "phase": phase,
            "sent": sample["sent"],
            "execution": sample["execution"],
            "success": sample["success"],
            "latency_seconds": latency,
            "ttft_seconds": parsed.get("ttft_seconds"),
            "generation_ttft_seconds": parsed.get("generation_ttft_seconds"),
            "final_text_present": parsed.get("final_text_present"),
            "reasoning_present": parsed.get("reasoning_present"),
            "output_tokens": tokens,
            "output_rate_tokens_per_second": tokens / latency
            if tokens is not None and latency
            else None,
        }
        if sample["error"] is not None:
            item["error"] = (
                _classify_exception(sample["error"])
                if sample["sent"]
                else {"reason": "cancelled_before_send"}
            )
        else:
            item.update(
                http_status=parsed["http_status"], finish_reason=parsed["finish_reason"]
            )
        results.append(item)
    return results


def _build_result(
    *,
    route_identity: dict[str, Any],
    endpoint: str,
    prompts: list[str],
    dataset_digest: str | None,
    iterations: int,
    concurrency: int,
    warmup: int,
    max_tokens: int,
    timeout_seconds: float,
    planned: int,
    sent: int,
    cancelled: int,
    elapsed_seconds: float,
    samples: list[dict[str, Any]],
    warmup_results: list[dict[str, Any]],
    interrupted: bool,
) -> dict[str, Any]:
    successes = [sample for sample in samples if sample.get("success")]
    failures = [
        sample for sample in samples if sample.get("sent") and not sample.get("success")
    ]
    latencies = [
        float(sample["latency_seconds"])
        for sample in successes
        if sample.get("latency_seconds") is not None
    ]
    ttfts = [
        float(sample["ttft_seconds"])
        for sample in successes
        if sample.get("ttft_seconds") is not None
    ]
    generation_ttfts = [
        float(sample["generation_ttft_seconds"])
        for sample in successes
        if sample.get("generation_ttft_seconds") is not None
    ]
    token_counts = [
        int(sample["output_tokens"])
        for sample in successes
        if sample.get("output_tokens") is not None
    ]
    total_tokens = (
        sum(token_counts) if successes and len(token_counts) == len(successes) else None
    )
    truncated = sum(sample.get("finish_reason") == "length" for sample in successes)
    return {
        "result_version": BENCHMARK_RESULT_VERSION,
        "benchmark_id": str(uuid.uuid4()),
        "created_at": datetime.now(UTC).isoformat(),
        "route": route_identity,
        "endpoint": endpoint,
        "load": {
            "dataset_digest": dataset_digest or _prompts_digest(prompts),
            "prompt_count": len(prompts),
            "iterations": iterations,
            "concurrency": concurrency,
            "warmup": warmup,
            "max_tokens": max_tokens,
            "timeout_seconds": timeout_seconds,
            "temperature": 0,
        },
        "counts": {
            "planned": planned,
            "sent": sent,
            "succeeded": len(successes),
            "failed": len(failures),
            "cancelled": cancelled,
            "warmup_sent": sum(sample["sent"] for sample in warmup_results),
            "truncated": truncated,
        },
        "metrics": {
            "success_rate": len(successes) / sent if sent else None,
            "truncation_rate": truncated / len(successes) if successes else None,
            "measurement_window_seconds": elapsed_seconds,
            "concurrency": concurrency,
            "ttft_seconds": _summary(ttfts),
            "generation_ttft_seconds": _summary(generation_ttfts),
            "latency_seconds": _summary(latencies),
            "request_output_tokens_per_second": _summary(
                [
                    sample["output_rate_tokens_per_second"]
                    for sample in successes
                    if sample.get("output_rate_tokens_per_second") is not None
                ],
                unit="tokens/second",
            ),
            "overall_output_tokens_per_second": (
                total_tokens / elapsed_seconds
                if total_tokens is not None and elapsed_seconds > 0
                else None
            ),
            "output_tokens_per_request": _summary(
                [float(value) for value in token_counts], unit="tokens"
            )
            if len(token_counts) == len(successes)
            else None,
            "gpu_telemetry": None,
        },
        "errors": _error_summary(failures),
        "samples": sorted(samples, key=lambda sample: sample["ordinal"]),
        "warmup_samples": warmup_results,
        "interrupted": interrupted,
        "comparison": {
            "comparable": None,
            "reason": "requires_matching_environment_configuration_and_load",
            "attribution": "route_only",
        },
    }


def _summary(values: list[float], *, unit: str = "seconds") -> dict[str, Any] | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "unit": unit,
        "percentile_method": "linear_interpolation",
        "p50": _percentile(ordered, 0.50),
        "p90": _percentile(ordered, 0.90),
        "p99": _percentile(ordered, 0.99),
    }


def _percentile(values: list[float], fraction: float) -> float:
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] + (values[upper] - values[lower]) * weight


def _error_summary(samples: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, int] = {}
    for sample in samples:
        error = sample.get("error")
        code = error.get("reason", "unknown") if isinstance(error, dict) else "unknown"
        grouped[code] = grouped.get(code, 0) + 1
    return [
        {"reason": reason, "count": count} for reason, count in sorted(grouped.items())
    ]


def _classify_exception(error: BaseException) -> dict[str, Any]:
    if isinstance(error, APIError):
        status = error.details.get("status_code")
        if status in {401, 403} or error.code == "remote_access_denied":
            reason = "authentication_failed"
        elif (
            status is not None
            and int_or_none(status, coerce=True)
            and int(status) >= 500
        ):
            reason = "inference_service_error"
        elif error.code == "remote_unavailable":
            reason = "timeout_or_transport_failure"
        else:
            reason = "inference_request_failed"
        return {
            "reason": reason,
            "code": error.code,
            "status_code": status,
            **response_validation_details(error.details),
        }
    if isinstance(error, (UserActionRequiredError, KeyboardInterrupt)):
        return {"reason": "interrupted"}
    return {"reason": "unexpected_error", "exception_type": type(error).__name__}


def _validate_options(
    *,
    api_key: str,
    prompts: list[str],
    iterations: int,
    concurrency: int,
    warmup: int,
    max_tokens: int,
    timeout_seconds: float,
    max_duration_seconds: float,
) -> None:
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValidationError(
            "Benchmark requires a non-empty restricted inference key."
        )
    if not prompts or any(
        not isinstance(prompt, str) or not prompt.strip() for prompt in prompts
    ):
        raise ValidationError(
            "Benchmark prompts must contain at least one non-empty prompt."
        )
    if type(iterations) is not int or iterations <= 0 or iterations > MAX_ITERATIONS:
        raise ValidationError(
            "Benchmark iterations must be between 1 and 1000.",
            details={"iterations": iterations},
        )
    if (
        type(concurrency) is not int
        or concurrency <= 0
        or concurrency > MAX_CONCURRENCY
    ):
        raise ValidationError(
            "Benchmark concurrency must be between 1 and 32.",
            details={"concurrency": concurrency},
        )
    if type(warmup) is not int or warmup < 0 or warmup > MAX_WARMUP:
        raise ValidationError(
            "Benchmark warmup must be between 0 and 100.", details={"warmup": warmup}
        )
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValidationError(
            "Benchmark max tokens must be a positive integer.",
            details={"max_tokens": max_tokens},
        )
    if iterations * len(prompts) + warmup > MAX_REQUESTS:
        raise ValidationError(
            "Benchmark allows at most 1000 requests including warmup."
        )
    for name, value in {
        "timeout_seconds": timeout_seconds,
        "max_duration_seconds": max_duration_seconds,
    }.items():
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not 0 < value <= 3600
        ):
            raise ValidationError(
                "Benchmark time limits must be finite and between 0 and 3600 seconds.",
                details={"option": name},
            )
