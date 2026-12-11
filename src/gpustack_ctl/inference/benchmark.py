"""Bounded inference benchmarks and repeated route-attributed trials."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import time
import uuid
from array import array
from collections.abc import Callable
from contextlib import suppress
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, perf_counter
from typing import Any

from .. import __version__
from ..clients.gpustack_adapter import adapt_client
from ..core import errors as _er
from ..core.file_input import read_record_or_stdin_bytes
from ..core.redaction import (
    TOKEN_PREFIXES,
    has_credential_arguments,
    object_contains_secrets,
    redact_sensitive_fields,
    scrub_inline_secrets,
)
from ..core.value_utils import derive_inference_api_base, strict_json_loads
from ..models import configuration_identity as _ci
from ..models import configuration_snapshot as _cs
from ..resources import route_management as _rm
from ..runtime import instance_rollout as _ir
from ..runtime import operation_records as _or
from ..runtime import runtime_evidence as _re
from . import inference_execution as _ie

D = dict[str, Any]
BENCHMARK_RESULT_VERSION = "v1"
MAX_ITERATIONS, MAX_CONCURRENCY, MAX_WARMUP = 10_000, 256, 100
MAX_REQUESTS, MAX_PROMPTS_BYTES = 10_000, 8_000_000
MAX_EXTRA_BODY_CHARS = 16_384
_MIN_SEED, _MAX_SEED = -(2**63), 2**63 - 1
_RESERVED_EXTRA_BODY_KEYS = frozenset(
    {
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "n",
        "best_of",
        "use_beam_search",
        "stream",
        "stream_options",
        "temperature",
        "top_p",
        "seed",
    }
)
_SAMPLING_OPT_KEYS = ("top_p", "seed", "extra_body")
_LIMS = {"max_response_bytes": 2_000_000, "max_line_bytes": 262_144}
_K_WL = "dataset_digest iterations concurrency warmup max_tokens timeout_seconds"
_K_CNT = "planned sent succeeded failed cancelled warmup_sent"
_K_ER = "inference_request_failed inference_service_error"
_K_PK = "ttft_seconds generation_ttft_seconds final_text_present reasoning_present"
_WL_KEYS, _CNT_KEYS = tuple(_K_WL.split()), tuple(_K_CNT.split())
_ERR_REASONS, _P_KEYS = frozenset(_K_ER.split()), tuple(_K_PK.split())
_ID_KS = ("model_id", "route_id", "cluster_id")
VALID_CACHE_POLICIES = frozenset({"uncontrolled", "bust_prefix"})
_MS_1 = "ttft_seconds:ttft_seconds:seconds generation_ttft_seconds:generation_ttft_seconds:seconds"
_MS_2 = "tpot_seconds:tpot_seconds:seconds latency_seconds:latency_seconds:seconds"
_MS_3 = "request_output_tokens_per_second:output_rate_tokens_per_second:tokens/second input_tokens_per_second:input_rate_tokens_per_second:tokens/second"
_M_SPECS = tuple(tuple(p.split(":")) for p in f"{_MS_1} {_MS_2} {_MS_3}".split())
_DIFF_SUMMARY_SPECS = (
    ("ttft_seconds", "seconds", "lower_is_better"),
    ("generation_ttft_seconds", "seconds", "lower_is_better"),
    ("tpot_seconds", "seconds", "lower_is_better"),
    ("itl_seconds", "seconds", "lower_is_better"),
    ("latency_seconds", "seconds", "lower_is_better"),
    ("request_output_tokens_per_second", "tokens/second", "higher_is_better"),
    ("input_tokens_per_second", "tokens/second", "higher_is_better"),
)
_DIFF_SCALAR_SPECS = (
    ("overall_output_tokens_per_second", "tokens/second", "higher_is_better"),
    ("overall_input_tokens_per_second", "tokens/second", "higher_is_better"),
    ("truncation_rate", "ratio", "lower_is_better"),
    ("success_rate", "ratio", "higher_is_better"),
)
_DIFF_WORKLOAD_KEYS = (
    "dataset_digest",
    "iterations",
    "concurrency",
    "warmup",
    "max_tokens",
    "cache_policy",
    "temperature",
    "top_p",
    "seed",
    "extra_body",
)
_CMP0 = {"comparable": None, "attribution": "route_only"}
_CMP0["reason"] = "requires_matching_environment_configuration_and_load"
_BVS = "current_instance_startup_logs"
_ENV0: D = {"backend_version": None, "server_version": None}
_ENV0 |= {"background_load": "unknown", "backend_version_source": _BVS}
_ENV0["backend_build_identity"] = "unknown"
_REP0: D = {
    "trial_success": False,
    "attribution": "inconclusive",
    "runtime_verification_scope": None,
}
_REP0 |= {"inference_requests": 0, "remote_consumption_unknown": False}
_SCOPE2 = {"latency": "successful_requests_only"}
_SCOPE2["success_rate"] = "all_measurement_requests"
_VER_RE = re.compile(r"v?[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.+-]+)?")
_E1 = (KeyError, TypeError, ValueError)
_TR_EXCS = (*_E1, AttributeError, OverflowError, RecursionError, _er.CLIError)


_TR_S = "snapshot plan receipt rollout_file trials trial_seconds cache_policy cache_buster compare_to baseline_report allow_sample_failures on_progress"
_TR_OPT_RM = frozenset(_TR_S.split())


def _req(ok: bool) -> None:
    if not ok:
        raise ValueError


def _prompts_digest(prompts):
    return hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest()


def _validated_prompts(prompts):
    _ie._bv(
        not isinstance(prompts, (list, tuple))
        or not prompts
        or any(_ie._bad_str(p) for p in prompts),
        "Benchmark prompts must contain at least one non-empty prompt.",
    )
    return tuple(prompts)


def _notify_progress(on_progress: Callable[[str], None] | None, message: str) -> None:
    if on_progress is not None:
        with suppress(Exception):
            on_progress(message)


def _sampling_err(msg: str, reason: str, **details: Any) -> _er.ValidationError:
    det = {
        "reason": reason,
        **details,
        "request_count": 0,
        "remote_consumption_unknown": False,
    }
    return _er.ValidationError(msg, details=det)


def _all_str_keys(value: Any) -> bool:
    if isinstance(value, dict):
        return all(isinstance(k, str) and _all_str_keys(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(_all_str_keys(x) for x in value)
    return True


def _has_nested_credential_args(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            has_credential_arguments(k) or _has_nested_credential_args(v)
            for k, v in value.items()
        )
    if isinstance(value, (list, tuple)):
        items = list(value)
        return has_credential_arguments(items) or any(
            _has_nested_credential_args(x) for x in items
        )
    if isinstance(value, str):
        if has_credential_arguments(value):
            return True
        for tok in (value.strip(), *value.split()):
            low = tok.strip("\"'").lower()
            if "/" not in low and len(low) >= 12 and low.startswith(TOKEN_PREFIXES):
                return True
        return False
    return False


def _validate_extra_body(extra_body: Any, extra_body_json: Any) -> D | None:
    if extra_body is not None and extra_body_json is not None:
        raise _sampling_err(
            "Specify at most one of extra_body or extra_body_json.",
            "conflicting_extra_body",
        )
    raw = extra_body if extra_body is not None else extra_body_json
    if raw is None:
        return None
    if isinstance(raw, str):
        if len(raw) > MAX_EXTRA_BODY_CHARS:
            raise _sampling_err(
                f"Benchmark --extra-body-json must be at most {MAX_EXTRA_BODY_CHARS} characters.",
                "extra_body_too_large",
                option="--extra-body-json",
                max_length=MAX_EXTRA_BODY_CHARS,
            )
        try:
            parsed = strict_json_loads(raw)
        except (ValueError, TypeError, RecursionError):
            raise _sampling_err(
                "--extra-body-json must contain a valid JSON object without duplicate keys or non-finite numbers.",
                "invalid_extra_body_json",
                option="--extra-body-json",
            ) from None
    else:
        parsed = raw
    if not isinstance(parsed, dict):
        raise _sampling_err(
            "Benchmark extra_body must be a JSON object.",
            "invalid_extra_body_type",
            option="--extra-body-json",
        )
    if overlap := (_RESERVED_EXTRA_BODY_KEYS & parsed.keys()):
        ks = sorted(str(k) for k in overlap)
        raise _sampling_err(
            f"Benchmark extra_body cannot override reserved key(s): {', '.join(ks)}.",
            "reserved_extra_body_key",
            keys=ks,
        )
    try:
        if not _all_str_keys(parsed):
            raise _sampling_err(
                "Benchmark extra_body object keys must be strings.",
                "invalid_extra_body_type",
                option="--extra-body-json",
            )
        eb = json.loads(json.dumps(parsed, allow_nan=False))
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise _sampling_err(
            "Benchmark extra_body must contain only finite JSON values.",
            "unsafe_extra_body",
        ) from None
    try:
        unsafe = (
            redact_sensitive_fields(eb) != eb
            or scrub_inline_secrets(eb) != eb
            or _has_nested_credential_args(eb)
            or object_contains_secrets(eb)
        )
    except RecursionError:
        unsafe = True
    if unsafe:
        raise _sampling_err(
            "Benchmark extra_body must not contain credentials or secret values.",
            "unsafe_extra_body",
        )
    return eb


def validate_sampling_controls(
    *,
    temperature: Any = None,
    top_p: Any = None,
    seed: Any = None,
    extra_body: Any = None,
    extra_body_json: Any = None,
) -> D:
    """Validate optional sampling and extra-body controls before sending inference."""
    if temperature is None:
        eff_temp: int | float = 0
    else:
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not 0.0 <= temperature <= 2.0
        ):
            raise _sampling_err(
                "Benchmark temperature must be a finite number between 0.0 and 2.0.",
                "invalid_temperature",
                option="--temperature",
            )
        eff_temp = (
            0.0
            if isinstance(temperature, float) and temperature == 0.0
            else temperature
        )
    if top_p is None:
        eff_top_p: int | float | None = None
    else:
        if (
            isinstance(top_p, bool)
            or not isinstance(top_p, (int, float))
            or not 0.0 < top_p <= 1.0
        ):
            raise _sampling_err(
                "Benchmark top_p must be a finite number greater than 0.0 and at most 1.0.",
                "invalid_top_p",
                option="--top-p",
            )
        eff_top_p = top_p
    if seed is None:
        eff_seed: int | None = None
    else:
        if type(seed) is not int or seed < _MIN_SEED or seed > _MAX_SEED:
            raise _sampling_err(
                f"Benchmark seed must be an integer between {_MIN_SEED} and {_MAX_SEED}.",
                "invalid_seed",
                option="--seed",
            )
        eff_seed = seed
    eff_eb = _validate_extra_body(extra_body, extra_body_json)
    return {
        "temperature": eff_temp,
        "top_p": eff_top_p,
        "seed": eff_seed,
        "extra_body": eff_eb,
    }


def _record_sampling_controls(target: D, sampling: D) -> None:
    target["temperature"] = sampling["temperature"]
    for k in _SAMPLING_OPT_KEYS:
        if sampling[k] is not None:
            target[k] = deepcopy(sampling[k])


def resolve_cache_policy(*, cache_policy: Any = None, cache_buster: Any = False) -> str:
    """Resolve and validate cache_policy and cache_buster options."""
    if type(cache_buster) is not bool:
        raise _sampling_err(
            "Benchmark cache_buster must be a boolean.",
            "invalid_cache_buster",
            option="--cache-buster",
        )
    if cache_policy is None:
        return "bust_prefix" if cache_buster else "uncontrolled"
    if not isinstance(cache_policy, str) or cache_policy not in VALID_CACHE_POLICIES:
        raise _sampling_err(
            "Benchmark cache_policy must be 'uncontrolled' or 'bust_prefix'.",
            "invalid_cache_policy",
            option="--cache-policy",
        )
    if cache_buster and cache_policy != "bust_prefix":
        raise _sampling_err(
            "Cannot combine --cache-buster with --cache-policy uncontrolled.",
            "conflicting_cache_policy",
            option="--cache-buster",
        )
    return cache_policy


def _record_cache_controls(target: D, cache_policy: str) -> None:
    target["cache_policy"] = cache_policy
    if cache_policy == "bust_prefix":
        target["cache_buster"] = True


def _cache_tags():
    seen = set()
    while True:
        tag = uuid.uuid4().hex[:8]
        if tag not in seen:
            seen.add(tag)
            yield tag


def _finite_num(value: Any) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        fv = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    return fv if math.isfinite(fv) else None


def _validate_baseline_numeric_fields(doc: D, *, is_trials: bool, p_det: D) -> None:
    def _bad(msg: str, field: str) -> None:
        raise _sampling_err(
            msg,
            "baseline_report_invalid",
            field=field,
            **p_det,
        )

    wl = doc["workload"] if is_trials else doc["load"]
    float_keys = (
        ("temperature", "top_p", "timeout_seconds", "trial_seconds")
        if is_trials
        else ("temperature", "top_p", "timeout_seconds")
    )
    for key in float_keys:
        if key in wl and wl[key] is not None and _finite_num(wl[key]) is None:
            _bad(
                f"Baseline workload field '{key}' must be a finite number or null.",
                key,
            )
    int_keys = (
        ("iterations", "concurrency", "warmup", "max_tokens", "trials")
        if is_trials
        else ("iterations", "concurrency", "warmup", "max_tokens")
    )
    for key in int_keys:
        if key in wl and wl[key] is not None:
            val = wl[key]
            if type(val) is not int or _finite_num(val) is None:
                _bad(
                    f"Baseline workload field '{key}' must be a finite integer or null.",
                    key,
                )
    if "seed" in wl and wl["seed"] is not None:
        sv = wl["seed"]
        if type(sv) is not int or not (_MIN_SEED <= sv <= _MAX_SEED):
            _bad(
                "Baseline workload field 'seed' must be a 64-bit integer or null.",
                "seed",
            )

    metrics_list = (
        [t["benchmark"]["metrics"] for t in doc["trials"]]
        if is_trials
        else [doc["metrics"]]
    )
    for m in metrics_list:
        for name, _, _ in _DIFF_SUMMARY_SPECS:
            if name not in m or m[name] is None:
                continue
            summary = m[name]
            if not isinstance(summary, dict):
                _bad(
                    f"Baseline metric '{name}' must be a summary object or null.",
                    name,
                )
            for pk in ("p50", "p90", "p99"):
                if (
                    pk in summary
                    and summary[pk] is not None
                    and _finite_num(summary[pk]) is None
                ):
                    _bad(
                        f"Baseline metric '{name}.{pk}' must be a finite number or null.",
                        f"{name}.{pk}",
                    )
        for name, _, _ in _DIFF_SCALAR_SPECS:
            if name in m and m[name] is not None and _finite_num(m[name]) is None:
                _bad(
                    f"Baseline metric '{name}' must be a finite number or null.",
                    name,
                )


def validate_baseline_report(
    report: Any,
    *,
    expect_trials: bool | None = None,
    path: str | None = None,
) -> D:
    """Validate and unwrap a v1 or trials-v1/trials-v2 baseline report."""
    p_det = {"path": path} if path is not None else {}
    if not isinstance(report, dict):
        raise _sampling_err(
            "Baseline benchmark report must be a JSON object.",
            "baseline_report_invalid",
            **p_det,
        )
    doc = report
    if "ok" in doc and "result_version" not in doc:
        data = doc.get("data")
        if not isinstance(data, dict) or not data:
            raise _sampling_err(
                "Baseline report envelope does not contain a benchmark result.",
                "baseline_report_invalid",
                **p_det,
            )
        doc = data
    rv = doc.get("result_version")
    if rv == BENCHMARK_RESULT_VERSION:
        if not (
            isinstance(doc.get("load"), dict)
            and isinstance(doc.get("metrics"), dict)
            and isinstance(doc.get("counts"), dict)
        ):
            raise _sampling_err(
                "Single-run baseline report is missing load, counts, or metrics.",
                "baseline_report_invalid",
                **p_det,
            )
        is_trials = False
    elif rv in {"trials-v1", "trials-v2"}:
        tr_list = doc.get("trials")
        if not (
            isinstance(doc.get("workload"), dict)
            and isinstance(tr_list, list)
            and bool(tr_list)
            and all(
                isinstance(t, dict)
                and isinstance(t.get("benchmark"), dict)
                and isinstance(t["benchmark"].get("metrics"), dict)
                for t in tr_list
            )
        ):
            raise _sampling_err(
                "Trial baseline report is missing workload or per-trial benchmark metrics.",
                "baseline_report_invalid",
                **p_det,
            )
        is_trials = True
    else:
        raise _sampling_err(
            "Baseline report must have result_version 'v1', 'trials-v1', or 'trials-v2'.",
            "baseline_report_invalid",
            **p_det,
        )
    _validate_baseline_numeric_fields(doc, is_trials=is_trials, p_det=p_det)
    if expect_trials is not None and is_trials is not expect_trials:
        exp_k = "trials" if expect_trials else "single_run"
        act_k = "trials" if is_trials else "single_run"
        msg = (
            "Repeated --trials benchmark requires a trials-v1 or trials-v2 baseline report in --compare-to."
            if expect_trials
            else "Single-run benchmark requires a v1 single-run baseline report in --compare-to."
        )
        raise _sampling_err(
            msg,
            "baseline_report_kind_mismatch",
            expected_kind=exp_k,
            actual_kind=act_k,
            **p_det,
        )
    return doc


def load_baseline_report(
    path: Any, *, expect_trials: bool | None = None
) -> tuple[D, str]:
    """Load and validate a private 0600 baseline benchmark report before inference."""
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise _sampling_err(
            "Baseline benchmark path must be a non-empty local file path.",
            "baseline_report_invalid",
            option="--compare-to",
        )
    raw_p = str(path)
    p_str = "-" if raw_p == "-" else str(Path(raw_p).expanduser())
    try:
        raw = _or.load_user_json_record(
            raw_p,
            allow_stdin=False,
            require_private=True,
            reason="baseline_report_invalid",
            message="Unable to read the baseline benchmark report.",
        )
        rep = validate_baseline_report(raw, expect_trials=expect_trials, path=p_str)
    except _er.CLIError as exc:
        exc.details.update(request_count=0, remote_consumption_unknown=False)
        raise
    return rep, str(Path(p_str).absolute())


def _resolve_baseline_input(
    *, compare_to: Any = None, baseline_report: Any = None, expect_trials: bool
) -> tuple[D | None, str | None]:
    if compare_to is not None and baseline_report is not None:
        raise _sampling_err(
            "Specify at most one of compare_to or baseline_report.",
            "conflicting_baseline_inputs",
        )
    if compare_to is not None:
        return load_baseline_report(compare_to, expect_trials=expect_trials)
    if baseline_report is not None:
        try:
            return (
                validate_baseline_report(baseline_report, expect_trials=expect_trials),
                None,
            )
        except _er.CLIError as exc:
            exc.details.update(request_count=0, remote_consumption_unknown=False)
            raise
    return None, None


def _norm_workload_value(wl: D, key: str) -> Any:
    if key == "cache_policy":
        return wl.get("cache_policy", "uncontrolled")
    if key == "temperature":
        v = wl.get("temperature", 0)
        fn = _finite_num(v)
        return (0.0 if fn == 0.0 else fn) if fn is not None else v
    if key == "top_p":
        v = wl.get("top_p")
        fn = _finite_num(v)
        return fn if fn is not None else v
    if key in {"timeout_seconds", "trial_seconds"}:
        if key not in wl or wl.get(key) is None:
            return None
        fn = _finite_num(wl[key])
        return (0.0 if fn == 0.0 else fn) if fn is not None else wl[key]
    if key == "extra_body":
        eb = wl.get("extra_body")
        try:
            return json.dumps(eb, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError, OverflowError):
            return repr(eb)
    return wl.get(key)


def _delta_pair(
    b_val: float | None, c_val: float | None
) -> tuple[float | None, float | None]:
    if b_val is None or c_val is None:
        return None, None
    try:
        delta = c_val - b_val
    except (OverflowError, TypeError, ValueError):
        return None, None
    if not math.isfinite(delta):
        return None, None
    pct: float | None = None
    if b_val != 0.0:
        try:
            cand_pct = (delta / b_val) * 100.0
        except (OverflowError, ZeroDivisionError):
            cand_pct = None
        if cand_pct is not None and math.isfinite(cand_pct):
            pct = cand_pct
    return delta, pct


def _safe_mean(vals: list[float]) -> float | None:
    if not vals:
        return None
    try:
        m = statistics.fmean(vals)
    except (OverflowError, TypeError, ValueError):
        return None
    return m if math.isfinite(m) else None


def _series_diff(b_vals: list[float], c_vals: list[float]) -> D:
    b_mean = _safe_mean(b_vals)
    c_mean = _safe_mean(c_vals)
    b_rng = [min(b_vals), max(b_vals)] if b_vals else None
    c_rng = [min(c_vals), max(c_vals)] if c_vals else None
    delta, pct = _delta_pair(b_mean, c_mean)
    overlap = (
        bool(max(b_rng[0], c_rng[0]) <= min(b_rng[1], c_rng[1]))
        if b_rng is not None and c_rng is not None
        else None
    )
    return {
        "baseline": b_mean,
        "candidate": c_mean,
        "delta": delta,
        "pct_change": pct,
        "baseline_range": b_rng,
        "candidate_range": c_rng,
        "range_overlap": overlap,
    }


def _single_run_execution_complete(doc: D) -> bool:
    if doc.get("termination_reason") != "completed":
        return False
    counts = doc.get("counts")
    if not isinstance(counts, dict):
        return False
    planned, sent, cancelled = (
        counts.get("planned"),
        counts.get("sent"),
        counts.get("cancelled"),
    )
    return (
        type(planned) is int
        and planned > 0
        and type(sent) is int
        and type(cancelled) is int
        and sent == planned
        and cancelled == 0
    )


def _execution_complete(doc: D, *, is_trials: bool) -> bool:
    if not is_trials:
        return _single_run_execution_complete(doc)
    if (tr := doc.get("termination_reason")) is not None and tr != "completed":
        return False
    if (rs := doc.get("run_status")) is not None and rs != "completed":
        return False
    if doc.get("reason") is not None:
        return False
    trials = doc.get("trials")
    if not isinstance(trials, list) or len(trials) < 1:
        return False
    wl = doc.get("workload")
    wl_trials = wl.get("trials") if isinstance(wl, dict) else None
    if type(wl_trials) is int and (wl_trials < 1 or len(trials) != wl_trials):
        return False
    return all(
        isinstance(t, dict)
        and isinstance(t.get("runtime_after"), dict)
        and isinstance(t.get("benchmark"), dict)
        and _single_run_execution_complete(t["benchmark"])
        for t in trials
    )


def compare_benchmark_reports(
    baseline: D, candidate: D, *, baseline_path: str | None = None
) -> D:
    """Compute deterministic metric deltas and workload parity against a baseline report."""
    base = validate_baseline_report(baseline, path=baseline_path)
    is_trials = base["result_version"] in {"trials-v1", "trials-v2"}
    cand = validate_baseline_report(candidate, expect_trials=is_trials)
    b_wl = base["workload"] if is_trials else base["load"]
    c_wl = cand["workload"] if is_trials else cand["load"]
    mismatches = [
        k
        for k in _DIFF_WORKLOAD_KEYS
        if _norm_workload_value(b_wl, k) != _norm_workload_value(c_wl, k)
    ]
    timing_keys = (
        ("timeout_seconds", "trial_seconds") if is_trials else ("timeout_seconds",)
    )
    unknown_fields: list[str] = []
    for tk in timing_keys:
        bv, cv = _norm_workload_value(b_wl, tk), _norm_workload_value(c_wl, tk)
        if bv is None or cv is None:
            unknown_fields.append(tk)
        elif bv != cv:
            mismatches.append(tk)
    execution_mismatches: list[str] = []
    if not _execution_complete(base, is_trials=is_trials):
        execution_mismatches.append("baseline_incomplete")
    if not _execution_complete(cand, is_trials=is_trials):
        execution_mismatches.append("candidate_incomplete")
    execution_complete = not execution_mismatches
    workload_matched: bool | None = (
        False
        if (mismatches or not execution_complete)
        else (None if unknown_fields else True)
    )
    metrics_out: dict[str, D] = {}
    if is_trials:
        b_mts = [t["benchmark"]["metrics"] for t in base["trials"]]
        c_mts = [t["benchmark"]["metrics"] for t in cand["trials"]]
        for name, unit, direction in _DIFF_SUMMARY_SPECS:
            pcts: dict[str, D] = {}
            for pk in ("p50", "p90", "p99"):
                b_vs = [
                    v
                    for m in b_mts
                    if isinstance(s := m.get(name), dict)
                    and (v := _finite_num(s.get(pk))) is not None
                ]
                c_vs = [
                    v
                    for m in c_mts
                    if isinstance(s := m.get(name), dict)
                    and (v := _finite_num(s.get(pk))) is not None
                ]
                pcts[pk] = _series_diff(b_vs, c_vs)
            p50 = pcts["p50"]
            b_cnt = sum(
                isinstance(s := m.get(name), dict)
                and _finite_num(s.get("p50")) is not None
                for m in b_mts
            )
            c_cnt = sum(
                isinstance(s := m.get(name), dict)
                and _finite_num(s.get("p50")) is not None
                for m in c_mts
            )
            metrics_out[name] = {
                "kind": "summary",
                "unit": unit,
                "direction": direction,
                "statistic": "trial_mean_p50",
                **p50,
                "baseline_trial_count": b_cnt,
                "candidate_trial_count": c_cnt,
                "percentiles": pcts,
            }
        for name, unit, direction in _DIFF_SCALAR_SPECS:
            b_vs = [v for m in b_mts if (v := _finite_num(m.get(name))) is not None]
            c_vs = [v for m in c_mts if (v := _finite_num(m.get(name))) is not None]
            metrics_out[name] = {
                "kind": "scalar",
                "unit": unit,
                "direction": direction,
                "statistic": "trial_mean",
                **_series_diff(b_vs, c_vs),
                "baseline_trial_count": len(b_vs),
                "candidate_trial_count": len(c_vs),
            }
    else:
        bm_d, cm_d = base["metrics"], cand["metrics"]
        for name, unit, direction in _DIFF_SUMMARY_SPECS:
            b_obj = bm_d.get(name) if isinstance(bm_d.get(name), dict) else {}
            c_obj = cm_d.get(name) if isinstance(cm_d.get(name), dict) else {}
            pcts = {}
            for pk in ("p50", "p90", "p99"):
                bv = _finite_num(b_obj.get(pk))
                cv = _finite_num(c_obj.get(pk))
                dv, pv = _delta_pair(bv, cv)
                pcts[pk] = {
                    "baseline": bv,
                    "candidate": cv,
                    "delta": dv,
                    "pct_change": pv,
                }
            p50 = pcts["p50"]
            metrics_out[name] = {
                "kind": "summary",
                "unit": unit,
                "direction": direction,
                "statistic": "p50",
                **p50,
                "percentiles": pcts,
            }
        for name, unit, direction in _DIFF_SCALAR_SPECS:
            bv = _finite_num(bm_d.get(name))
            cv = _finite_num(cm_d.get(name))
            dv, pv = _delta_pair(bv, cv)
            metrics_out[name] = {
                "kind": "scalar",
                "unit": unit,
                "direction": direction,
                "statistic": "value",
                "baseline": bv,
                "candidate": cv,
                "delta": dv,
                "pct_change": pv,
            }
    id_k = "trial_id" if is_trials else "benchmark_id"
    return {
        "mode": "trials" if is_trials else "single_run",
        "baseline_result_version": base["result_version"],
        "candidate_result_version": cand["result_version"],
        "baseline_id": base.get(id_k),
        "candidate_id": cand.get(id_k),
        "baseline_file": baseline_path,
        "execution_complete": execution_complete,
        "execution_mismatches": execution_mismatches,
        "workload_matched": workload_matched,
        "workload_mismatches": mismatches,
        "workload_unknown_fields": unknown_fields,
        "metrics": metrics_out,
    }


def _comparison_incomplete_warning(execution_mismatches: list[str]) -> D:
    joined = ", ".join(execution_mismatches)
    return {
        "code": "benchmark_comparison_incomplete",
        "message": f"Baseline comparison is incomplete because execution did not finish cleanly: {joined}.",
        "details": {"execution_mismatches": list(execution_mismatches)},
    }


def _workload_mismatch_warning(mismatches: list[str]) -> D:
    joined = ", ".join(mismatches)
    return {
        "code": "benchmark_baseline_workload_mismatch",
        "message": f"Candidate workload differs from baseline report on: {joined}.",
        "details": {"mismatched_fields": list(mismatches)},
    }


def _workload_unknown_warning(unknown_fields: list[str]) -> D:
    joined = ", ".join(unknown_fields)
    return {
        "code": "benchmark_baseline_workload_unknown",
        "message": f"Baseline workload parity is unknown because required field(s) are missing: {joined}.",
        "details": {"unknown_fields": list(unknown_fields)},
    }


def load_prompts_file(path: str) -> tuple[list[str], str]:
    """Load one non-empty UTF-8 prompt per line and return a dataset digest."""
    try:
        mp = MAX_PROMPTS_BYTES
        raw = read_record_or_stdin_bytes(path, allow_stdin=True, max_bytes=mp)
        content = raw.decode("utf-8")
    except (OSError, UnicodeError, ValueError, _er.CLIError):
        s0 = "Prompts must be piped UTF-8 stdin or a regular UTF-8 file of at most 8000000 bytes;"
        det = {"path": path, "reason": "prompts_input_invalid"}
        m = f"{s0} links and special files are not accepted."
        raise _er.ValidationError(m, details=det) from None
    if not (prompts := [ln.strip() for ln in content.splitlines() if ln.strip()]):
        m = "Benchmark prompts file must contain at least one non-empty line."
        raise _er.ValidationError(m)
    return prompts, _prompts_digest(prompts)


def run_benchmark(client, **o):
    """Run a bounded benchmark while keeping unsent work cancelable."""
    rn, key, prompts = o["route_name"], o["api_key"], o["prompts"]
    it, conc, wm = o.get("iterations", 1), o.get("concurrency", 1), o.get("warmup", 0)
    mt, ts = o.get("max_tokens", 32), o.get("timeout_seconds", 30.0)
    md, on_prog = o.get("max_duration_seconds", 300.0), o.get("on_progress")
    bv, bad_s, bad_i, bad_t = _ie._bv, _ie._bad_str, _ie._bad_int, _ie._bad_timeout
    try:
        bv(bad_s(key), "Benchmark requires a non-empty restricted inference key.")
        prompts = _validated_prompts(prompts)
        b0 = ("iterations", it, 1, MAX_ITERATIONS)
        b1 = ("concurrency", conc, 1, MAX_CONCURRENCY)
        for k, v, lo, hi in (b0, b1, ("warmup", wm, 0, MAX_WARMUP)):
            m_b = f"Benchmark {k} must be between {lo} and {hi}."
            bv(bad_i(v, lo, hi), m_b, **{k: v})
        m_mt = "Benchmark max tokens must be a positive integer."
        bv(bad_i(mt, 1), m_mt, max_tokens=mt)
        over = it * len(prompts) + wm > MAX_REQUESTS
        bv(over, f"Benchmark allows at most {MAX_REQUESTS} requests including warmup.")
        tl_m = "Benchmark time limits must be finite and between 0 and 86400 seconds."
        bv(bad_t(ts), tl_m, option="timeout_seconds")
        bv(bad_t(md), tl_m, option="max_duration_seconds")
        sc = validate_sampling_controls(
            temperature=o.get("temperature"),
            top_p=o.get("top_p"),
            seed=o.get("seed"),
            extra_body=o.get("extra_body"),
            extra_body_json=o.get("extra_body_json"),
        )
        cp = resolve_cache_policy(
            cache_policy=o.get("cache_policy"),
            cache_buster=o.get("cache_buster", False),
        )
        base_rep, base_path = _resolve_baseline_input(
            compare_to=o.get("compare_to"),
            baseline_report=o.get("baseline_report"),
            expect_trials=False,
        )
        rb, lb = _ie.response_limits(o.get("max_response_bytes"))
        run_started, dl = perf_counter(), monotonic() + md
        ar = (client, rn, key, dl, _rm.resolve_route_identity)
        erid = o.get("expected_route_id")
        dm = "Benchmark route changed; no inference was sent."
        ri_x = _ie.prepare_route(*ar, erid, "benchmark", dm, "benchmark_route_drift")
        key, cred_ev, route, ri, warnings, raw_eff = ri_x
        _rm.ensure_chat_completions_route_category(route, ri, operation="benchmark")
        _ie.check_route_ready(route, ri, op_label="benchmark")
        adapter = adapt_client(client)
        _notify_progress(on_prog, f"Inspecting route {ri['requested_route']}")
        dep_before = _observe_deployments(adapter, ri["route_id"], deadline=dl)
        ep = f"{derive_inference_api_base(o['management_base_url'])}/chat/completions"
    except _er.CLIError as exc:
        exc.details.update(request_count=0, remote_consumption_unknown=False)
        raise
    planned = it * len(prompts)
    cache_tags = o.get("_cache_tags") or _cache_tags()

    def _payloads(count):
        b: D = {
            "model": raw_eff,
            "max_tokens": mt,
            "stream": True,
            "temperature": sc["temperature"],
            "stream_options": {"include_usage": True},
        }
        if sc["top_p"] is not None:
            b["top_p"] = sc["top_p"]
        if sc["seed"] is not None:
            b["seed"] = sc["seed"]
        if sc["extra_body"] is not None:
            b |= deepcopy(sc["extra_body"])
        bust = cp == "bust_prefix"
        out_p = []
        for i in range(count):
            txt = prompts[i % len(prompts)]
            if bust:
                txt = f"[cb:{next(cache_tags)}] {txt}"
            out_p.append({**b, "messages": [{"role": "user", "content": txt}]})
        return out_p

    async def _measure():
        rk = {"endpoint": ep, "api_key": key, "deadline": dl, "max_bytes": rb}
        rk |= {"max_line_bytes": lb, "stop_event": o.get("stop_event")}
        run = _ie.InferenceRun(client, **rk, allow_reasoning_only=True)
        warm, meas, el, to_d = [], [], 0.0, {"timeout_seconds": ts}
        try:
            async with run:
                if wm > 0:
                    m_w = f"Warmup {wm} {'sample' if wm == 1 else 'samples'}"
                    _notify_progress(on_prog, m_w)
                    warm = await run.execute(_payloads(wm), concurrency=1, **to_d)
                uw = "iteration" if it == 1 else "iterations"
                ur = "request" if planned == 1 else "requests"
                m_b = f"Benchmarking {it} {uw} ({planned} {ur}, concurrency={conc})"
                _notify_progress(on_prog, m_b)
                exec_cb = (
                    (
                        lambda done, tot: _notify_progress(
                            on_prog, f"Benchmarking {done}/{tot} completed"
                        )
                    )
                    if on_prog is not None and planned > 1
                    else None
                )
                t0 = perf_counter()
                meas = await run.execute(
                    _payloads(planned), concurrency=conc, **to_d, on_progress=exec_cb
                )
                el = perf_counter() - t0
        except _er.CLIError as exc:
            if exc.code != "inference_cleanup_failed":
                raise
            run.stop_reason = "cleanup_failed"
        itl_vals: array[float] = array("d")
        _pr = _project_samples
        return (
            _pr(warm, "warmup", release_itl=True),
            _pr(meas, "measurement", pooled_itl=itl_vals, release_itl=True),
            itl_vals,
            el,
            run.stop_reason,
        )

    warm_res, measured, itl_vals, elapsed, stop_rsn = _ie.run_sync(_measure)
    sent = sum(s["sent"] for s in measured)
    bkw = {"route_identity": ri, "endpoint": ep, "prompts": prompts, "sent": sent}
    bkw |= {"dataset_digest": _prompts_digest(prompts), "iterations": it}
    bkw |= {"concurrency": conc, "warmup": wm, "max_tokens": mt}
    bkw |= {"timeout_seconds": ts, "planned": planned, "cancelled": planned - sent}
    bkw |= {"elapsed_seconds": elapsed, "samples": measured, "warmup_results": warm_res}
    res = _build_result(
        **bkw,
        sampling=sc,
        cache_policy=cp,
        itl_values=itl_vals,
        interrupted=stop_rsn == "user_interrupted",
    )
    res["load"] |= {"max_duration_seconds": md, "max_response_bytes": rb}
    res["load"]["max_line_bytes"] = lb
    _notify_progress(on_prog, "Verifying deployment configuration")
    dep_after = _observe_deployments(adapter, ri["route_id"], deadline=dl)
    cmp = res["comparison"]
    if not (dep_before["observed"] and dep_after["observed"]):
        cmp["configuration_unchanged"] = None
    elif dep_before != dep_after:
        rsn_d = "deployment_changed_during_measurement"
        cmp.update(configuration_unchanged=False, comparable=False, reason=rsn_d)
    elif all(m["configuration_complete"] for m in dep_before["models"]):
        cmp["configuration_unchanged"] = True
    else:
        rsn_i = "configuration_comparison_incomplete"
        cmp.update(configuration_unchanged=None, reason=rsn_i)
    tr, all_s = stop_rsn or "completed", [*measured, *warm_res]
    unk = any(s["execution"]["remote_consumption_unknown"] for s in all_s)
    vers = {"cli": __version__, "server": None, "backend": None}
    res |= {"credential_evidence": cred_ev, "termination_reason": tr, "versions": vers}
    dur = perf_counter() - run_started
    res["run_duration_seconds"], res["remote_consumption_unknown"] = dur, unk
    res["deployments"] = {"before": dep_before, "after": dep_after}
    ok = tr == "completed" and res["counts"]["succeeded"] == planned
    ok = ok and all(s.get("success") for s in warm_res)
    rs_f = "failed" if res["counts"]["succeeded"] == 0 else "partial"
    st = "succeeded" if ok else ("aborted" if tr != "completed" else rs_f)
    res.update(benchmark_success=ok, run_status=st)
    if base_rep is not None:
        b_diff = compare_benchmark_reports(base_rep, res, baseline_path=base_path)
        cmp["baseline_diff"] = b_diff
        if not b_diff["execution_complete"]:
            if cmp.get("comparable") is None:
                cmp.update(comparable=False, reason="baseline_comparison_incomplete")
            warnings.append(
                _comparison_incomplete_warning(b_diff["execution_mismatches"])
            )
        if b_diff["workload_mismatches"]:
            if cmp.get("comparable") is None:
                cmp.update(comparable=False, reason="baseline_workload_mismatch")
            warnings.append(_workload_mismatch_warning(b_diff["workload_mismatches"]))
        elif (
            b_diff["workload_matched"] is None
            and cmp.get("comparable") is None
            and cmp.get("reason") == _CMP0["reason"]
        ):
            cmp["reason"] = "baseline_workload_unknown"
        if b_diff["workload_unknown_fields"]:
            warnings.append(
                _workload_unknown_warning(b_diff["workload_unknown_fields"])
            )
    if trunc := res["counts"]["truncated"]:
        w = f"{trunc} measurement sample(s) ended with finish_reason=length. Check final_text_present separately; request success does not prove a complete answer."
        warnings.append({"code": "benchmark_samples_truncated", "message": w})
    return res, warnings


def _obs(dl, fn):
    return _ie.observe_with_deadline(dl, fn)


def _uar(msg, rsn, **det):
    return _er.UserActionRequiredError(msg, details={"reason": rsn, **det})


def _observe_deployments(adapter, route_id, *, deadline):
    try:
        rcs = _ci.read_configuration_schema
        schema = _obs(deadline, lambda: rcs(adapter, force=True))
        kw = {"resource_name": "route targets", "paginate": True}
        kw["params"] = {"route_id": route_id}
        li, gi = adapter.list_items_json, adapter.get_item_json
        raw_t = _obs(deadline, lambda: li("model_route_targets", **kw))
        tgts, models = [t for t in raw_t if t.get("route_id") == route_id], []
        mids = sorted({t["model_id"] for t in tgts if type(t.get("model_id")) is int})
        for mid in mids:
            m = _obs(deadline, lambda x=mid: gi("models", x, resource_name="model"))
            if m.get("id") != mid:
                m_id = "Model observation did not match the requested identity."
                raise _er.ValidationError(m_id)
            rev, _g = _ci.configuration_revision(m, schema=schema), m.get
            rsns, mf = rev["missing_field_reasons"], rev["missing_fields"]
            miss = [f for f in mf if rsns.get(f) != "preserved_current"]
            sfp = schema["fingerprint"] if schema else None
            na = rev.get("not_applicable_fields", [])
            ks = ("cluster_id", "backend", "backend_version", "organization_id")
            rec = {"model_id": mid, **{k: m.get(k) for k in ks}}
            rec |= {"configuration_hash": rev["hash"], "configuration_schema": sfp}
            rec |= {"configuration_complete": not miss, "not_applicable_fields": na}
            models.append(rec | {"missing_configuration_fields": miss})
        tks = ("id", "model_id", "weight", "fallback_status_codes")
        rt_tgts = [{k: t.get(k) for k in tks} for t in tgts]
        rt_tgts.sort(key=lambda t: str(t["id"]))
        obs_ok = bool(tgts) and bool(models)
        return {"observed": obs_ok, "models": models, "targets": rt_tgts}
    except _er.CLIError as exc:
        return {"observed": False, "models": [], "targets": [], "error_code": exc.code}


def save_benchmark_result(result: D, path: str) -> str:
    """Write a private, versioned result without overwriting an existing file."""
    with _or.reserve_result_file(path, create_parents=True) as stream:
        _or.write_result_document(stream, result, evidence=result)
    return str(Path(path).expanduser())


def _project_samples(
    samples,
    phase,
    *,
    pooled_itl: array[float] | None = None,
    release_itl: bool = False,
):
    out = []
    for idx, s in enumerate(samples):
        raw_res = s["result"]
        p, lat = raw_res or {}, s["latency_seconds"]
        usage = p.get("usage") if s["success"] else None
        tk = _ie.completion_tokens(usage) if s["success"] else None
        ptk = _ie.prompt_tokens(usage) if s["success"] else None
        rate = tk / lat if tk is not None and lat else None
        g_ttft = p.get("generation_ttft_seconds") if s["success"] else None
        g_ok = (
            isinstance(g_ttft, (int, float))
            and not isinstance(g_ttft, bool)
            and math.isfinite(g_ttft)
            and g_ttft >= 0
        )
        lat_ok = (
            isinstance(lat, (int, float))
            and not isinstance(lat, bool)
            and math.isfinite(lat)
        )
        timing_ok = g_ok and lat_ok and g_ttft <= lat
        tpot = (
            (lat - g_ttft) / (tk - 1)
            if s["success"] and tk is not None and tk >= 2 and timing_ok
            else None
        )
        in_rate = (
            ptk / g_ttft
            if s["success"] and ptk is not None and timing_ok and g_ttft > 0
            else None
        )
        src_itl = (
            raw_res.pop("itl_samples", None)
            if release_itl and isinstance(raw_res, dict)
            else p.get("itl_samples")
        )
        raw_itl = (
            [
                float(dt)
                for dt in (src_itl or ())
                if isinstance(dt, (int, float))
                and not isinstance(dt, bool)
                and math.isfinite(dt)
                and dt >= 0.0
            ]
            if s["success"]
            else []
        )
        if pooled_itl is not None and raw_itl:
            pooled_itl.extend(raw_itl)
        item = dict(ordinal=idx, phase=phase, sent=s["sent"], execution=s["execution"])
        item |= dict(
            success=s["success"],
            latency_seconds=lat,
            prompt_tokens=ptk,
            output_tokens=tk,
            tpot_seconds=tpot,
            itl_seconds=_summary(raw_itl, unit="seconds"),
        )
        item["output_rate_tokens_per_second"] = rate
        item["input_rate_tokens_per_second"] = in_rate
        item |= {k: p.get(k) for k in _P_KEYS}
        if s["error"] is not None:
            cs = {"reason": "cancelled_before_send"}
            item["error"] = _classify_exception(s["error"]) if s["sent"] else cs
        else:
            item.update(http_status=p["http_status"], finish_reason=p["finish_reason"])
        out.append(item)
    return out


def _build_result(**kw):
    samples, warmup_results = kw["samples"], kw["warmup_results"]
    prompts, sent, el = kw["prompts"], kw["sent"], kw["elapsed_seconds"]
    succ = [s for s in samples if s.get("success")]
    fail = [s for s in samples if s.get("sent") and not s.get("success")]

    def _vals(key, fn=float):
        return [fn(s[key]) for s in succ if s.get(key) is not None]

    tks = _vals("output_tokens", int)
    ptks = _vals("prompt_tokens", int)
    tot_tk = sum(tks) if succ and len(tks) == len(succ) else None
    tot_ptk = sum(ptks) if succ and len(ptks) == len(succ) else None
    trunc = sum(s.get("finish_reason") == "length" for s in succ)
    ld = {f: kw[f] for f in _WL_KEYS}
    ld["prompt_count"] = len(prompts)
    _record_sampling_controls(ld, kw["sampling"])
    _record_cache_controls(ld, kw["cache_policy"])
    ws = sum(s["sent"] for s in warmup_results)
    cnts = {"planned": kw["planned"], "sent": sent, "succeeded": len(succ)}
    cnts |= {"failed": len(fail), "cancelled": kw["cancelled"]}
    cnts |= {"warmup_sent": ws, "truncated": trunc}
    mts = {dst: _summary(_vals(src), unit=u) for dst, src, u in _M_SPECS}
    mts["itl_seconds"] = _summary(kw.get("itl_values") or [], unit="seconds")
    rate = tot_tk / el if tot_tk is not None and el > 0 else None
    in_rate = tot_ptk / el if tot_ptk is not None and el > 0 else None
    tok_s = _summary([float(v) for v in tks], unit="tokens")
    tok_s = tok_s if len(tks) == len(succ) else None
    ptok_s = _summary([float(v) for v in ptks], unit="tokens")
    ptok_s = ptok_s if len(ptks) == len(succ) else None
    sr, tr = len(succ) / sent if sent else None, trunc / len(succ) if succ else None
    mts |= {"success_rate": sr, "truncation_rate": tr}
    mts |= {"concurrency": kw["concurrency"], "measurement_window_seconds": el}
    mts |= {
        "gpu_telemetry": None,
        "overall_output_tokens_per_second": rate,
        "overall_input_tokens_per_second": in_rate,
    }
    mts["output_tokens_per_request"] = tok_s
    mts["prompt_tokens_per_request"] = ptok_s
    grp: dict[str, int] = {}
    for s in fail:
        e = s.get("error")
        rsn_e = e.get("reason", "unknown") if isinstance(e, dict) else "unknown"
        grp[rsn_e] = grp.get(rsn_e, 0) + 1
    errs = [{"reason": r, "count": c} for r, c in sorted(grp.items())]
    rv, uid = BENCHMARK_RESULT_VERSION, str(uuid.uuid4())
    out = {"result_version": rv, "benchmark_id": uid}
    out |= {"created_at": datetime.now(UTC).isoformat()}
    out |= {"route": kw["route_identity"], "endpoint": kw["endpoint"]}
    out |= {"load": ld, "counts": cnts, "metrics": mts, "errors": errs}
    out |= {"warmup_samples": warmup_results}
    out["samples"] = sorted(samples, key=lambda s: s["ordinal"])
    return out | {"interrupted": kw["interrupted"], "comparison": dict(_CMP0)}


def _summary(values, *, unit="seconds"):
    if not values:
        return None
    o = sorted(values)

    def pct(f):
        if len(o) == 1:
            return o[0]
        pos, lo = (len(o) - 1) * f, int((len(o) - 1) * f)
        return o[lo] + (o[min(lo + 1, len(o) - 1)] - o[lo]) * (pos - lo)

    res = dict(count=len(o), unit=unit, percentile_method="linear_interpolation")
    return res | dict(p50=pct(0.50), p90=pct(0.90), p99=pct(0.99))


def _classify_exception(error):
    if isinstance(error, _er.APIError):
        tr = "timeout_or_transport_failure"
        rsn = _ie.classify_api_reason(error, timeout_reason=tr)
        sc = error.details.get("status_code")
        d = {"reason": rsn, "code": error.code, "status_code": sc}
        return d | _ie.response_validation_details(error.details)
    if isinstance(error, (_er.UserActionRequiredError, KeyboardInterrupt)):
        return {"reason": "interrupted"}
    return {"reason": "unexpected_error", "exception_type": type(error).__name__}


def _server_version(client, deadline):
    now = datetime.now(UTC).isoformat()
    ev: D = {"source": "openapi.info.version", "status": "unknown", "observed_at": now}
    ev["server_version"] = None
    doc = None
    for attempt in range(2):
        try:
            dl = min(deadline, time.monotonic() + 5.0)
            doc = _obs(dl, lambda: adapt_client(client).get_openapi_json(refresh=True))
            break
        except _er.CLIError as exc:
            rem = deadline - time.monotonic()
            if attempt == 0 and exc.code == "remote_unavailable" and rem > 0.25:
                time.sleep(min(0.1, max(0.0, rem - 0.25)))
                continue
            return ev | {"reason": exc.code}
    info = doc.get("info") if isinstance(doc, dict) else None
    ver = info.get("version") if isinstance(info, dict) else None
    ok_i = isinstance(info, dict) and info.get("title") == "GPUStack"
    if ok_i and isinstance(ver, str) and len(ver) <= 96 and _VER_RE.fullmatch(ver):
        ev.update(
            status="observed",
            server_version=ver,
            observed_at=datetime.now(UTC).isoformat(),
        )
    return ev


def trial_outcomes(report: dict) -> D:
    """Aggregate known measurement outcomes; warmup is accounted separately."""
    cs = [t["benchmark"]["counts"] for t in report["trials"]]
    pl = sum(c["planned"] for c in cs)
    ok, fl = sum(c["succeeded"] for c in cs), sum(c["failed"] for c in cs)
    sr = ok / pl if pl else None
    return {"planned": pl, "succeeded": ok, "failed": fl, "success_rate": sr}


def _samps_ok(samps, exp_n, ph, mixed):
    if not isinstance(samps, list) or len(samps) != exp_n:
        return False
    for i, s in enumerate(samps):
        if type(s.get("success")) is not bool or s.get("sent") is not True:
            return False
        bad_o = type(s.get("ordinal")) is not int or s["ordinal"] != i
        if bad_o or s.get("phase") != ph:
            return False
        e = s.get("error")
        bad_e = not isinstance(e, dict) or e.get("reason") not in _ERR_REASONS
        if not s["success"] and (not mixed or ph == "warmup" or bad_e):
            return False
    return True


def complete_trial_evidence(report: Any) -> bool:
    """Require the per-trial chain, not only a top-level success flag."""

    def _ints(d, *ks):
        return isinstance(d, dict) and all(type(d.get(k)) is int for k in ks)

    try:
        r, rem, sro = report, _re.runtime_evidence_matches, _re.same_runtime_observation
        rvs = {"trials-v1", "trials-v2"}
        _req(isinstance(r, dict) and r.get("result_version") in rvs)
        mixed = r["result_version"] == "trials-v2"
        t_r = r.get("attribution_reason") == "truncated_samples_only"
        trunc_only = (attr := r.get("attribution")) == "inconclusive" and t_r
        rev, ident, wl = r["configuration_revision"], r["identity"], r["workload"]
        trials, env = r["trials"], r["environment"]
        legacy, lims = "response_limits" not in r, r.get("response_limits", _LIMS)
        ok_top = r.get("measurement_valid") if mixed else r.get("trial_success")
        _req(ok_top is True and (attr == "verified_single_target" or trunc_only))
        _req(r.get("remote_consumption_unknown") is False)
        _req(_ci.compare_configuration_revisions(rev, rev)["status"] == "matched")
        _req(all(isinstance(x, dict) for x in (ident, wl, env, lims)))
        _req(wl.get("extra_body") is None or isinstance(wl["extra_body"], dict))
        validate_sampling_controls(
            **{k: wl.get(k) for k in ("temperature", *_SAMPLING_OPT_KEYS)}
        )
        _req(isinstance(trials, list) and type(wl.get("trials")) is int)
        _req(2 <= len(trials) == wl["trials"] <= 10)
        _req(_ints(ident, *_ID_KS) and isinstance(ident.get("server_url"), str))
        _req(len(ident.get("target_ids", [])) == 1)
        _req(_ints(lims, *_LIMS) and all(lims[k] > 0 for k in _LIMS))
        reqs, prev = 0, None
        for idx, tr in enumerate(trials):
            bef, aft, bm = tr["runtime_before"], tr["runtime_after"], tr["benchmark"]
            ld, cnt = bm["load"], bm["counts"]
            pl = ld["prompt_count"] * wl["iterations"]
            _req(tr["ordinal"] == idx and rem(bef, identity=ident, revision=rev))
            _req(rem(aft, identity=ident, revision=rev) and sro(bef, aft))
            _req(prev is None or sro(bef, prev))
            _req(isinstance(bef.get("instances"), list) and bool(bef["instances"]))
            rt_ok = bm["route"]["route_id"] == ident["route_id"]
            _req(bm["result_version"] == "v1" and rt_ok)
            rcu_ok = bm["remote_consumption_unknown"] is False
            cfg_ok = bm["comparison"].get("configuration_unchanged") is True
            _req(rcu_ok and cfg_ok and bm["termination_reason"] == "completed")
            _req(mixed or bm["benchmark_success"])
            if legacy:
                _req(not any(k in ld for k in _LIMS))
            else:
                _req(all(type(ld.get(k)) is int and ld[k] == lims[k] for k in _LIMS))
            _req(all(ld[k] == wl[k] for k in _WL_KEYS))
            t_ld, t_wl = ld.get("temperature", 0), wl.get("temperature", 0)
            _req(
                isinstance(t_ld, (int, float))
                and type(t_ld) is not bool
                and math.isfinite(t_ld)
                and isinstance(t_wl, (int, float))
                and type(t_wl) is not bool
                and math.isfinite(t_wl)
                and t_ld == t_wl
            )
            tp_ld, tp_wl = ld.get("top_p"), wl.get("top_p")
            _req(type(tp_ld) is not bool and type(tp_wl) is not bool and tp_ld == tp_wl)
            if tp_ld is not None:
                _req(isinstance(tp_ld, (int, float)) and math.isfinite(tp_ld))
            sd_ld, sd_wl = ld.get("seed"), wl.get("seed")
            _req(type(sd_ld) is type(sd_wl) and sd_ld == sd_wl)
            eb_ld, eb_wl = ld.get("extra_body"), wl.get("extra_body")
            _req(
                json.dumps(eb_ld, sort_keys=True, allow_nan=False)
                == json.dumps(eb_wl, sort_keys=True, allow_nan=False)
            )
            cp_wl = wl.get("cache_policy", "uncontrolled")
            cp_ld = ld.get("cache_policy", "uncontrolled")
            _req(cp_wl in VALID_CACHE_POLICIES and cp_ld == cp_wl)
            cb_wl = wl.get("cache_buster", False)
            cb_ld = ld.get("cache_buster", False)
            _req(
                type(cb_wl) is bool
                and type(cb_ld) is bool
                and cb_wl is (cp_wl == "bust_prefix")
                and cb_ld is (cp_ld == "bust_prefix")
            )
            _req(type(ld["prompt_count"]) is int and ld["prompt_count"] > 0)
            _req(_ints(cnt, *_CNT_KEYS) and 0 < pl == cnt["planned"] == cnt["sent"])
            cs, cf = cnt["succeeded"], cnt["failed"]
            _req(cnt["sent"] == cs + cf and min(cs, cf) >= 0 and cnt["cancelled"] == 0)
            _req((mixed or cf == 0) and cnt["warmup_sent"] == wl["warmup"])
            _req(_samps_ok(bm["samples"], pl, "measurement", mixed))
            _req(_samps_ok(bm["warmup_samples"], wl["warmup"], "warmup", mixed))
            _req(sum(s["success"] for s in bm["samples"]) == cs)
            _req(bm["benchmark_success"] is (cf == 0))
            if trunc_only:
                trc, bs, ln = cnt.get("truncated"), bm["samples"], "length"
                n_tr = sum(s["success"] and s.get("finish_reason") == ln for s in bs)
                _req(cs > 0 and type(trc) is int and trc == cs == n_tr)
            if "environment_before" in tr or "environment_after" in tr:
                eb, ea = tr.get("environment_before"), tr.get("environment_after")
                _req(isinstance(eb, dict) and isinstance(ea, dict))
                sv = "server_version"
                _req(eb.get(sv) == ea.get(sv) == env.get(sv))
            prev = aft
            reqs += cnt["sent"] + cnt["warmup_sent"]
        if "runtime_verification_scope" in r:
            _req(
                r["runtime_verification_scope"]
                == trials[0]["runtime_before"].get("scope")
            )
        if mixed:
            _req(r.get("outcomes") == trial_outcomes(r))
            all_b = all(t["benchmark"]["benchmark_success"] for t in trials)
            _req(r.get("trial_success") is all_b)
        return type(r["inference_requests"]) is int and r["inference_requests"] == reqs
    except _TR_EXCS:
        return False


def run_trials(client, **o):
    """Run repeated route-attributed benchmark trials with pre/post runtime proof."""
    g = o.get
    sn, pln, rcpt, rf = g("snapshot"), g("plan"), g("receipt"), g("rollout_file")
    trials, ts = g("trials", 2), g("trial_seconds", 30.0)
    asf = g("allow_sample_failures", False)
    on_progress = g("on_progress")
    options = {k: v for k, v in o.items() if k not in _TR_OPT_RM}
    bv = _ie._bv
    try:
        sc = validate_sampling_controls(
            temperature=g("temperature"),
            top_p=g("top_p"),
            seed=g("seed"),
            extra_body=g("extra_body"),
            extra_body_json=g("extra_body_json"),
        )
        cp = resolve_cache_policy(
            cache_policy=g("cache_policy"),
            cache_buster=g("cache_buster", False),
        )
        base_rep, base_path = _resolve_baseline_input(
            compare_to=g("compare_to"),
            baseline_report=g("baseline_report"),
            expect_trials=True,
        )
        bv(_ie._bad_int(trials, 2, 10), "Trials must be an integer between 2 and 10.")
        bad_t = _ie._bad_timeout
        ts_bad = bad_t(ts, lo=0.01, strict_lo=False)
        ts_bad = ts_bad or bad_t(
            options["max_duration_seconds"], lo=0.01, strict_lo=False
        )
        bv(
            ts_bad,
            "Trial time limits must be finite and between 0.01 and 86400 seconds.",
        )
        bad_ev = (sn is None) == (pln is None)
        m_ev = "Trials require exactly one snapshot or correlated runtime plan."
        bv(bad_ev, m_ev)
        options["prompts"] = _validated_prompts(options["prompts"])
        options["dataset_digest"] = _prompts_digest(options["prompts"])
        rb, lb = _ie.response_limits(options.get("max_response_bytes"))
        if sn is not None:
            _cs.validate_snapshot(sn)
            if not sn["restoration_complete"]:
                raise _er.ValidationError("Trial snapshot is incomplete.")
            ident, rev = sn["identity"], sn["configuration_revision"]
        else:
            chk = _ir.correlate_receipt(client, pln, rcpt)
            ident, rev = chk["target_identity"], chk["configuration_after_revision"]
        rns = (ident.get("route_name"), ident.get("effective_name"))
        if options["route_name"] not in rns:
            raise _er.ValidationError("Trial route does not match its evidence.")
    except _er.CLIError as exc:
        exc.details.update(request_count=0, remote_consumption_unknown=False)
        raise
    started, deadline = (t0 := time.monotonic()), t0 + options["max_duration_seconds"]
    cfg, wl = rev["configuration"], {k: options[k] for k in _WL_KEYS}
    wl |= {"trials": trials, "trial_seconds": ts}
    _record_sampling_controls(wl, sc)
    _record_cache_controls(wl, cp)
    rv = "trials-v2" if asf else "trials-v1"
    pid, phash = (pln.get("plan_id"), pln.get("plan_hash")) if pln else (None, None)
    rep: D = dict(_REP0, result_version=rv, trial_id=str(uuid.uuid4()), trials=[])
    rep |= {"created_at": datetime.now(UTC).isoformat(), "identity": ident}
    rep |= {"configuration_revision": rev, "workload": wl, "source_plan_id": pid}
    rep["source_plan_hash"] = phash
    rep["response_limits"] = {"max_response_bytes": rb, "max_line_bytes": lb}
    rep["environment"] = dict(_ENV0, backend=cfg.get("backend"))
    rep["environment"]["configured_backend_version"] = cfg.get("backend_version")
    rsn0 = (
        ["background_load_uncontrolled"]
        if cp == "bust_prefix"
        else ["background_load_uncontrolled", "cache_state_uncontrolled"]
    )
    rep["comparison"] = {"status": "inconclusive", "reasons": rsn0}
    if asf:
        rep |= {"measurement_valid": False, "metric_scope": dict(_SCOPE2)}
    env, cmp_d, warnings = rep["environment"], rep["comparison"], []
    md_s = options["max_duration_seconds"]
    if trials * ts > md_s:
        m_cap = (
            f"Requested trial budget ({trials} * {ts:g}s = {trials * ts:g}s) exceeds "
            f"--max-duration ({md_s:g}s); the outer deadline limits total runtime."
        )
        warnings.append(
            {
                "code": "trial_budget_exceeds_max_duration",
                "message": m_cap,
                "details": {
                    "trials": trials,
                    "trial_seconds": ts,
                    "max_duration_seconds": md_s,
                    "requested_trial_budget_seconds": trials * ts,
                },
            }
        )

    def check_step(prev_rt, prev_env, drift_msg):
        if pln is not None:
            kw_v = {"path": rf, "plan": pln, "applied_result": rcpt}
            rt = _ir.verify_runtime_configuration(client, **kw_v, deadline=deadline)
        else:
            kw_o = {"identity": ident, "revision": rev, "deadline": deadline}
            rt = _ir.observe_current_runtime(client, **kw_o)
        ev = _server_version(client, deadline)
        rsns = cmp_d["reasons"]
        if not rep["trials"] and prev_rt is None:
            rep["runtime_verification_scope"] = rt.get("scope")
            env["server_version"] = ev["server_version"]
            vs = [i.get("backend_version_evidence", {}) for i in rt["instances"]]
            ok_v = vs and all(v.get("status") == "observed" for v in vs)
            obs = {v.get("version") for v in vs} if ok_v else set()
            is_gen = rt.get("scope") == "configuration_and_instance_generation"
            if len(obs) == 1 and None not in obs:
                env["backend_version"] = obs.pop()
                if is_gen:
                    srcs = {
                        v.get("source") for v in vs if isinstance(v.get("source"), str)
                    }
                    env["backend_version_source"] = (
                        srcs.pop() if len(srcs) == 1 else "instance_metadata"
                    )
            else:
                if is_gen:
                    env["backend_version_source"] = "instance_metadata"
                rsns.append("backend_version_unobserved_or_mixed")
        if ev["status"] == "unknown" and "server_version_unobserved" not in rsns:
            rsns.append("server_version_unobserved")
        if prev_rt is not None and prev_env is not None:
            if prev_env["server_version"] != ev["server_version"]:
                ok_b = prev_env["status"] == ev["status"] == "observed"
                tu = "trial_environment_unverifiable"
                rsn = "trial_environment_drift" if ok_b else tu
                m = "Server version evidence changed during the trial set; paid samples were retained."
                raise _uar(m, rsn)
            if not _re.same_runtime_observation(rt, prev_rt):
                raise _uar(drift_msg, "trial_runtime_drift")
        return rt, ev

    in_prog = False
    if cp == "bust_prefix":
        options["_cache_tags"] = _cache_tags()
    try:
        for idx in range(trials):
            tn, pt = idx + 1, rep["trials"][-1] if rep["trials"] else None
            _notify_progress(on_progress, f"Trial {tn}/{trials}: observing runtime")
            pr = pt["runtime_after"] if pt else None
            pe = pt["environment_after"] if pt else None
            bef, env_bef = check_step(pr, pe, "Runtime changed between trials.")
            if (rem := deadline - time.monotonic()) <= 0:
                raise _uar("Trial budget exhausted.", "trial_deadline")
            in_prog = True
            _notify_progress(on_progress, f"Trial {tn}/{trials}: measuring runtime")
            opts = {k: v for k, v in options.items() if k != "extra_body_json"}
            opts["expected_route_id"] = ident["route_id"]
            opts["max_duration_seconds"] = min(ts, rem)
            opts["cache_policy"] = cp
            if sc["extra_body"] is not None:
                opts["extra_body"] = deepcopy(sc["extra_body"])

            def _cb(msg, n=tn):
                _notify_progress(on_progress, f"Trial {n}/{trials}: {msg}")

            cb = _cb if on_progress else None
            res, notes = run_benchmark(client, **opts, on_progress=cb)
            warnings.extend(notes)
            in_prog = False
            cnt = res["counts"]
            rep["inference_requests"] += cnt["sent"] + cnt["warmup_sent"]
            rep["remote_consumption_unknown"] |= res["remote_consumption_unknown"]
            entry = {"ordinal": idx, "runtime_before": bef, "runtime_after": None}
            entry |= {"environment_before": env_bef, "environment_after": None}
            entry["benchmark"] = res
            rep["trials"].append(entry)
            m_pv = f"Trial {tn}/{trials}: verifying post-trial runtime"
            _notify_progress(on_progress, m_pv)
            dm_r = "Runtime changed during measurement."
            aft, env_aft = check_step(bef, env_bef, dm_r)
            entry["runtime_after"], entry["environment_after"] = aft, env_aft
            ok1 = (asf or res["benchmark_success"]) and cnt["cancelled"] == 0
            ok_t = res["termination_reason"] == "completed"
            ok2 = cnt["sent"] == cnt["planned"] and ok_t
            ok3 = res["comparison"].get("configuration_unchanged") is True
            ok4 = not res["remote_consumption_unknown"]
            ok_w = all(s["success"] for s in res["warmup_samples"])
            if not (ok1 and ok2 and ok3 and ok4 and ok_w):
                m = "Measurement did not retain complete successful evidence."
                raise _uar(m, "trial_measurement_incomplete")
        ts_list = rep["trials"]
        rep["trial_success"] = all(t["benchmark"]["benchmark_success"] for t in ts_list)
        cs = [t["benchmark"]["counts"] for t in ts_list]
        if ts_list and all(0 < c["succeeded"] == c["truncated"] for c in cs):
            rep["attribution"] = "inconclusive"
            rep["attribution_reason"] = "truncated_samples_only"
        else:
            rep["attribution"] = "verified_single_target"
        if base_rep is not None:
            b_diff = compare_benchmark_reports(base_rep, rep, baseline_path=base_path)
            cmp_d["baseline_diff"] = b_diff
            if not b_diff["execution_complete"]:
                if "baseline_comparison_incomplete" not in cmp_d["reasons"]:
                    cmp_d["reasons"].append("baseline_comparison_incomplete")
                warnings.append(
                    _comparison_incomplete_warning(b_diff["execution_mismatches"])
                )
            if b_diff["workload_mismatches"]:
                if "baseline_workload_mismatch" not in cmp_d["reasons"]:
                    cmp_d["reasons"].append("baseline_workload_mismatch")
                warnings.append(
                    _workload_mismatch_warning(b_diff["workload_mismatches"])
                )
            if b_diff["workload_unknown_fields"]:
                if "baseline_workload_unknown" not in cmp_d["reasons"]:
                    cmp_d["reasons"].append("baseline_workload_unknown")
                warnings.append(
                    _workload_unknown_warning(b_diff["workload_unknown_fields"])
                )
        if asf:
            rep.update(measurement_valid=True, outcomes=trial_outcomes(rep))
            if not complete_trial_evidence(rep):
                rep["measurement_valid"] = False
                m = "Measurement evidence is incomplete or inconsistent."
                raise _uar(m, "trial_measurement_incomplete")
    except _er.CLIError as exc:
        if in_prog:
            rc, unk = _ie.err_req_info(exc.details)
            rep["inference_requests"] += rc
            rep["remote_consumption_unknown"] |= unk
        rep["reason"] = exc.details.get("reason", exc.code)
        cmp_d["reasons"].append(rep["reason"])
        rep["elapsed_seconds"] = time.monotonic() - started
        exc.data = rep
        if warnings:
            exc.warnings = [*warnings, *(w for w in exc.warnings if w not in warnings)]
        raise
    rep["elapsed_seconds"] = time.monotonic() - started
    return rep, warnings
