"""Pretty renderers for inference smoke checks, benchmarks, and repeated trials."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TextIO

from .rendering import (
    as_dict as _as_dict,
)
from .rendering import (
    as_list as _as_list,
)
from .rendering import (
    format_seconds as _format_seconds,
)
from .rendering import (
    print_issue_section as _print_issue_section,
)
from .rendering import (
    stringify_scalar as _stringify_scalar,
)
from .rendering import (
    write_heading as _write_heading,
)
from .rendering import (
    write_key_values as _write_key_values,
)
from .rendering import (
    write_line as _write_line,
)
from .rendering import (
    write_table as _write_rendering_table,
)


def _format_metric_number(value: Any, *, precision: int = 3) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.{precision}f}"
    return "-"


def _format_rate_percent(value: Any) -> str | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value * 100:.1f}%"
    return None


def _format_outcomes_inline(outcomes: Any) -> str | None:
    outcomes_dict = _as_dict(outcomes)
    if not outcomes_dict:
        return None
    parts: list[str] = []
    for key in ("planned", "succeeded", "failed"):
        if outcomes_dict.get(key) is not None:
            parts.append(f"{key}={_stringify_scalar(outcomes_dict.get(key))}")
    rate = _format_rate_percent(outcomes_dict.get("success_rate"))
    if rate is not None:
        parts.append(f"success_rate={rate}")
    return ", ".join(parts) if parts else None


def _format_flat_mapping(mapping: Any) -> str | None:
    mapping_dict = _as_dict(mapping)
    if not mapping_dict:
        return None
    parts = [
        f"{key}={_stringify_scalar(val)}"
        for key, val in mapping_dict.items()
        if val not in (None, "")
    ]
    return ", ".join(parts) if parts else None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _format_duration_cell(
    seconds_summary: dict[str, Any],
    ms_raw: Any,
    *,
    field: str = "p50",
) -> str:
    sec_val = seconds_summary.get(field)
    if _is_number(sec_val):
        return f"{sec_val:.3f}s"
    if isinstance(ms_raw, dict):
        ms_val = ms_raw.get(field)
        if _is_number(ms_val):
            return f"{ms_val:.1f}ms"
    elif field == "p50" and _is_number(ms_raw):
        return f"{ms_raw:.1f}ms"
    return "-"


def print_pretty_trials(payload: dict[str, Any], *, stream: TextIO) -> None:
    """Render repeated benchmark trial summaries and per-trial metrics."""
    data = _as_dict(payload.get("data"))
    identity = _as_dict(data.get("identity"))
    route_name = (
        data.get("route_name")
        or identity.get("effective_name")
        or identity.get("route_name")
    )
    _write_line(stream, payload.get("summary") or "Repeated benchmark trials")
    raw_elapsed = data.get("elapsed_seconds")
    elapsed_text = (
        _format_seconds(raw_elapsed) if _is_number(raw_elapsed) else raw_elapsed
    )
    _write_key_values(
        stream,
        "Trial evidence",
        [
            ("route_name", route_name),
            ("trial_id", data.get("trial_id")),
            ("trial_success", data.get("trial_success")),
            ("measurement_valid", data.get("measurement_valid")),
            ("outcomes", _format_outcomes_inline(data.get("outcomes"))),
            ("metric_scope", _format_flat_mapping(data.get("metric_scope"))),
            ("attribution", data.get("attribution")),
            ("attribution_reason", data.get("attribution_reason")),
            ("inference_requests", data.get("inference_requests")),
            ("remote_consumption_unknown", data.get("remote_consumption_unknown")),
            ("elapsed_seconds", elapsed_text),
            ("reason", data.get("reason")),
            ("result_file", data.get("result_file")),
        ],
    )
    environment = _as_dict(data.get("environment"))
    if environment:
        env_order = (
            "backend",
            "configured_backend_version",
            "backend_version",
            "backend_version_source",
            "backend_build_identity",
            "server_version",
            "background_load",
        )
        env_rows: list[tuple[str, Any]] = [
            (key, environment.get(key)) for key in env_order
        ]
        for key, value in environment.items():
            if key not in env_order:
                env_rows.append((key, value))
        _write_key_values(stream, "Environment", env_rows, multiline=True)
    trials = [
        _as_dict(item)
        for item in _as_list(data.get("trials"))
        if isinstance(item, dict)
    ]
    if trials:
        show_status = any(
            trial.get("status") or _as_dict(trial.get("benchmark")).get("run_status")
            for trial in trials
        )
        trial_rows: list[list[str]] = []
        ttft_p50_values: list[float] = []
        latency_p50_values: list[float] = []
        tps_values: list[float] = []
        for idx, trial in enumerate(trials):
            ordinal = trial.get("ordinal")
            label = f"#{ordinal + 1}" if type(ordinal) is int else f"#{idx + 1}"
            bench = _as_dict(trial.get("benchmark")) or trial
            counts = _as_dict(bench.get("counts"))
            metrics = _as_dict(bench.get("metrics"))
            ttft = _as_dict(metrics.get("ttft_seconds"))
            latency = _as_dict(metrics.get("latency_seconds"))
            req_tps = _as_dict(metrics.get("request_output_tokens_per_second"))
            overall_tps = metrics.get("overall_output_tokens_per_second")
            fallback_tps = metrics.get("tokens_per_second")
            if isinstance(fallback_tps, dict):
                fallback_tps = fallback_tps.get("p50")
            tps_val = (
                overall_tps
                if _is_number(overall_tps)
                else (
                    req_tps.get("p50")
                    if _is_number(req_tps.get("p50"))
                    else fallback_tps
                )
            )
            if _is_number(ttft.get("p50")):
                ttft_p50_values.append(float(ttft["p50"]))
            if _is_number(latency.get("p50")):
                latency_p50_values.append(float(latency["p50"]))
            if _is_number(tps_val):
                tps_values.append(float(tps_val))
            succeeded_cell = (
                f"{counts.get('succeeded')}/{counts.get('planned')}"
                if counts.get("planned") is not None
                else "-"
            )
            ttft_cell = _format_duration_cell(ttft, metrics.get("ttft_ms"), field="p50")
            lat_p50_cell = _format_duration_cell(
                latency, metrics.get("e2e_latency_ms"), field="p50"
            )
            lat_p99_cell = _format_duration_cell(
                latency, metrics.get("e2e_latency_ms"), field="p99"
            )
            tps_cell = _format_metric_number(tps_val, precision=2)
            sr_cell = _format_rate_percent(metrics.get("success_rate")) or "-"
            row = [
                label,
                succeeded_cell,
                ttft_cell,
                lat_p50_cell,
                lat_p99_cell,
                tps_cell,
                sr_cell,
            ]
            if show_status:
                status_val = trial.get("status") or bench.get("run_status") or "-"
                row.insert(1, str(status_val))
            trial_rows.append(row)
        _write_heading(stream, "Trial metrics:")
        headers: tuple[str, ...] = (
            (
                "TRIAL",
                "STATUS",
                "SUCCEEDED",
                "TTFT_P50",
                "LATENCY_P50",
                "LATENCY_P99",
                "OUTPUT_TOK_S",
                "SUCCESS_RATE",
            )
            if show_status
            else (
                "TRIAL",
                "SUCCEEDED",
                "TTFT_P50",
                "LATENCY_P50",
                "LATENCY_P99",
                "OUTPUT_TOK_S",
                "SUCCESS_RATE",
            )
        )
        _write_rendering_table(
            stream,
            headers,
            trial_rows,
            protect_columns=("TRIAL", "STATUS") if show_status else ("TRIAL",),
        )
        aggregate_rows: list[tuple[str, Any]] = []
        if ttft_p50_values:
            mean_ttft = sum(ttft_p50_values) / len(ttft_p50_values)
            aggregate_rows.append(("mean_ttft_p50", f"{mean_ttft:.3f}s"))
        if latency_p50_values:
            mean_lat = sum(latency_p50_values) / len(latency_p50_values)
            aggregate_rows.append(("mean_latency_p50", f"{mean_lat:.3f}s"))
        if tps_values:
            mean_tps = sum(tps_values) / len(tps_values)
            aggregate_rows.append(
                ("mean_output_tokens_per_second", f"{mean_tps:.2f} tokens/second")
            )
        for agg_key, agg_val in aggregate_rows:
            _write_line(stream, f"- {agg_key}: {agg_val}")
    comparison = _as_dict(data.get("comparison"))
    if comparison:
        reasons_raw = comparison.get("reasons")
        reasons_text = (
            ", ".join(_stringify_scalar(item) for item in reasons_raw)
            if isinstance(reasons_raw, list)
            else reasons_raw
        )
        comparison_rows: list[tuple[str, Any]] = [
            ("status", comparison.get("status")),
            ("reasons", reasons_text),
        ]
        for key, val in comparison.items():
            if key not in {"status", "reasons"}:
                comparison_rows.append((key, val))
        _write_key_values(stream, "Comparison", comparison_rows)
    _print_issue_section(stream, "Errors", payload.get("errors"))
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def print_pretty_benchmark(payload: dict[str, Any], *, stream: TextIO) -> None:
    """Render single-run benchmark counts and latency/throughput percentiles."""
    data = _as_dict(payload.get("data"))
    route_dict = _as_dict(data.get("route"))
    route_name = (
        data.get("route_name")
        or route_dict.get("route_name")
        or route_dict.get("requested_route")
    )
    effective_model = route_dict.get("effective_model_name")
    _write_line(stream, payload.get("summary") or "Benchmark report")
    _write_key_values(
        stream,
        "Run result",
        [
            ("route_name", route_name),
            (
                "effective_model",
                effective_model if effective_model != route_name else None,
            ),
            ("status", data.get("run_status")),
            ("benchmark_success", data.get("benchmark_success")),
            ("termination_reason", data.get("termination_reason")),
            *list(_as_dict(data.get("counts")).items()),
            ("result_file", data.get("result_file")),
            ("remote_consumption_unknown", data.get("remote_consumption_unknown")),
        ],
    )
    metrics = _as_dict(data.get("metrics"))
    if not metrics:
        metrics = {
            key: data[key]
            for key in (
                "ttft_seconds",
                "generation_ttft_seconds",
                "latency_seconds",
                "request_output_tokens_per_second",
                "output_tokens_per_request",
                "overall_output_tokens_per_second",
                "ttft_ms",
                "tpot_ms",
                "e2e_latency_ms",
                "tokens_per_second",
                "success_rate",
                "truncation_rate",
            )
            if key in data
        }
    if metrics:
        metric_rows: list[list[str]] = []
        scalar_lines: list[tuple[str, str]] = []
        percentile_specs = (
            ("ttft_seconds", "seconds", 3),
            ("generation_ttft_seconds", "seconds", 3),
            ("latency_seconds", "seconds", 3),
            ("request_output_tokens_per_second", "tokens/second", 2),
            ("output_tokens_per_request", "tokens", 2),
            ("ttft_ms", "ms", 2),
            ("tpot_ms", "ms", 2),
            ("e2e_latency_ms", "ms", 2),
            ("tokens_per_second", "tokens/second", 2),
        )
        for metric_key, default_unit, default_precision in percentile_specs:
            summary_obj = metrics.get(metric_key)
            if isinstance(summary_obj, dict) and summary_obj:
                unit = str(summary_obj.get("unit") or default_unit)
                precision = 3 if unit == "seconds" else default_precision
                metric_rows.append(
                    [
                        metric_key,
                        _format_metric_number(
                            summary_obj.get("p50"), precision=precision
                        ),
                        _format_metric_number(
                            summary_obj.get("p90"), precision=precision
                        ),
                        _format_metric_number(
                            summary_obj.get("p99"), precision=precision
                        ),
                        unit,
                    ]
                )
            elif _is_number(summary_obj):
                scalar_lines.append(
                    (metric_key, f"{float(summary_obj):.2f} {default_unit}")
                )
        overall_tps = metrics.get("overall_output_tokens_per_second")
        if _is_number(overall_tps):
            scalar_lines.append(
                (
                    "overall_output_tokens_per_second",
                    f"{overall_tps:.2f} tokens/second",
                )
            )
        success_rate = _format_rate_percent(metrics.get("success_rate"))
        if success_rate is not None:
            scalar_lines.append(("success_rate", success_rate))
        truncation_rate = _format_rate_percent(metrics.get("truncation_rate"))
        if truncation_rate is not None:
            scalar_lines.append(("truncation_rate", truncation_rate))
        if metric_rows or scalar_lines:
            _write_heading(stream, "Metrics:")
            if metric_rows:
                _write_rendering_table(
                    stream,
                    ("METRIC", "P50", "P90", "P99", "UNIT"),
                    metric_rows,
                    protect_columns=("METRIC",),
                )
            for key, rendered_val in scalar_lines:
                _write_line(stream, f"- {key}: {rendered_val}")
    _print_issue_section(stream, "Errors", payload.get("errors"))
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_models_benchmark(payload: dict[str, Any], *, stream: TextIO) -> None:
    """Dispatch single-run or repeated-trial benchmark output gracefully."""
    data = _as_dict(payload.get("data"))
    if (
        data.get("result_version") in {"trials-v1", "trials-v2"}
        or isinstance(data.get("trials"), list)
        or "trial_success" in data
    ):
        print_pretty_trials(payload, stream=stream)
        return
    if data.get("counts") or any(
        key in data
        for key in (
            "run_status",
            "benchmark_success",
            "metrics",
            "route",
            "route_name",
            "ttft_ms",
            "tpot_ms",
            "e2e_latency_ms",
            "tokens_per_second",
        )
    ):
        print_pretty_benchmark(payload, stream=stream)
        return
    _write_line(stream, payload.get("summary") or "Command completed.")
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_model_smoke(payload: dict[str, Any], *, stream: TextIO) -> None:
    """Show what the one restricted request actually returned.

    The summary line only says it succeeded; a reader still needs the excerpt,
    token usage and elapsed time to judge whether the deployment serves the
    workload they asked about.
    """
    data = _as_dict(payload.get("data"))
    _write_line(stream, payload.get("summary") or "Inference smoke finished.")
    if not data:
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return
    _write_line(stream)
    _write_key_values(
        stream,
        "Request",
        [
            ("model", data.get("model")),
            ("endpoint", data.get("endpoint")),
            ("http_status", data.get("http_status")),
            ("finish_reason", data.get("finish_reason")),
            ("elapsed_seconds", _format_seconds(data.get("elapsed_seconds"))),
        ],
    )
    usage = _as_dict(data.get("usage"))
    if usage:
        _write_key_values(
            stream,
            "Usage",
            [
                ("prompt_tokens", usage.get("prompt_tokens")),
                ("completion_tokens", usage.get("completion_tokens")),
                ("total_tokens", usage.get("total_tokens")),
            ],
        )
    excerpt = data.get("response_excerpt")
    if isinstance(excerpt, str) and excerpt:
        _write_heading(stream, "Response:")
        for line in excerpt.splitlines():
            _write_line(stream, f"  {line}")
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


PRETTY_RENDERERS: dict[str, Callable[..., None]] = {
    "models benchmark": _print_pretty_models_benchmark,
    "models smoke": _print_pretty_model_smoke,
}
