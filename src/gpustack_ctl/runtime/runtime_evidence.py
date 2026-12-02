"""Deterministic evidence classification for model runtime failures."""

from __future__ import annotations

import re
from dataclasses import dataclass
from re import Pattern
from typing import Any


@dataclass(frozen=True, slots=True)
class RuntimeEvidenceRule:
    """One stable cause code and the evidence that can support it."""

    code: str
    confidence: str
    patterns: tuple[Pattern[str], ...]
    suggested_actions: tuple[str, ...]
    state_values: tuple[str, ...] = ()


def analyze_runtime_evidence(
    *,
    log_text: str,
    selected_instance: dict[str, Any],
) -> dict[str, Any]:
    """Classify collected logs and instance state without mutating GPUStack."""

    log_lines = _iter_log_lines(log_text)
    probable_causes: list[dict[str, Any]] = []
    for rule in RUNTIME_EVIDENCE_RULES:
        evidence = _collect_rule_evidence(
            rule,
            log_lines=log_lines,
            selected_instance=selected_instance,
        )
        if evidence:
            probable_causes.append(
                {
                    "code": rule.code,
                    "confidence": rule.confidence,
                    "evidence": evidence,
                }
            )

    probable_causes.extend(
        _collect_state_evidence(
            log_lines=log_lines,
            selected_instance=selected_instance,
            existing_codes={item["code"] for item in probable_causes},
        )
    )
    probable_causes = _suppress_generic_network_cause(probable_causes)
    memory_rules = [
        rule
        for rule in RUNTIME_EVIDENCE_RULES
        if rule.code in {"host_ram_exhausted", "insufficient_vram"}
    ]
    for cause in probable_causes:
        if cause["code"] == "memory_pressure_unknown":
            cause["evidence"] = [
                evidence
                for evidence in cause["evidence"]
                if not any(
                    _matches(rule.patterns, evidence["text"]) for rule in memory_rules
                )
            ]
    probable_causes = [cause for cause in probable_causes if cause["evidence"]]
    if not probable_causes:
        return {
            "status": "insufficient_evidence",
            "probable_causes": [],
            "suggested_actions": [
                "Fetch more log lines with --tail 1000.",
                "If the instance restarted, rerun logs with --previous.",
                "Run gpustackctl models status to inspect instance state and route targets.",
            ],
        }

    actions = _actions_for_causes(probable_causes)
    return {
        "status": "matched",
        "probable_causes": probable_causes,
        "suggested_actions": actions,
    }


def _collect_rule_evidence(
    rule: RuntimeEvidenceRule,
    *,
    log_lines: list[str],
    selected_instance: dict[str, Any],
) -> list[dict[str, str]]:
    evidence: list[dict[str, str]] = []
    state = _as_text(selected_instance.get("state")).lower()
    if state and state in rule.state_values:
        _append_evidence(evidence, source="instance_state", text=f"state={state}")

    state_message = _as_text(selected_instance.get("state_message"))
    if state_message and _matches_rule(rule, state_message, selected_instance):
        _append_evidence(evidence, source="state_message", text=state_message)

    for line in log_lines:
        if not _matches_rule(rule, line, selected_instance):
            continue
        _append_evidence(evidence, source="logs", text=line)
        if _source_count(evidence, "logs") >= 3:
            break

    return evidence[:4]


def _matches_rule(
    rule: RuntimeEvidenceRule, text: str, selected_instance: dict[str, Any]
) -> bool:
    if not _matches(rule.patterns, text):
        return False
    if rule.code not in {"download_network_failed", "model_source_not_found"}:
        return True
    if rule.code == "model_source_not_found" and _matches(_MODEL_SOURCE_FALLBACK, text):
        return False
    return (
        _as_text(selected_instance.get("state")).lower() == "downloading"
        or _matches(_MODEL_SOURCE_CONTEXT, text)
        or (
            rule.code == "model_source_not_found"
            and _matches(_MODEL_SOURCE_NOT_FOUND_CONTEXT, text)
        )
        or _matches(
            _MODEL_DOWNLOAD_FAILURE,
            _as_text(selected_instance.get("state_message")),
        )
    )


def _collect_state_evidence(
    *,
    log_lines: list[str],
    selected_instance: dict[str, Any],
    existing_codes: set[str],
) -> list[dict[str, Any]]:
    state = _as_text(selected_instance.get("state")).lower()
    if state == "downloading" and "model_files_downloading" not in existing_codes:
        return [
            {
                "code": "model_files_downloading",
                "confidence": "high",
                "evidence": _download_evidence(selected_instance),
            }
        ]

    if state == "starting" and "runtime_readiness_not_reported" not in existing_codes:
        progress = _float_or_none(selected_instance.get("download_progress"))
        if progress is None or progress >= 100:
            signals = _runtime_readiness_log_signals(log_lines)
            if _has_runtime_started_signal(signals) or _has_engine_ready_signal(
                signals
            ):
                return [
                    {
                        "code": "runtime_readiness_not_reported",
                        "confidence": "medium",
                        "evidence": _runtime_readiness_evidence(
                            selected_instance, signals
                        ),
                    }
                ]
    return []


def _suppress_generic_network_cause(
    probable_causes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    specific_runtime_codes = {
        "distributed_store_unreachable",
        "runner_image_pull_failed",
        "runtime_bind_address_unavailable",
    }
    if not any(item.get("code") in specific_runtime_codes for item in probable_causes):
        return probable_causes
    return [
        item
        for item in probable_causes
        if item.get("code") != "download_network_failed"
    ]


def _actions_for_causes(probable_causes: list[dict[str, Any]]) -> list[str]:
    actions: list[str] = []
    rules = {rule.code: rule for rule in RUNTIME_EVIDENCE_RULES}
    for cause in probable_causes:
        rule = rules.get(cause.get("code"))
        if rule is not None:
            actions.extend(rule.suggested_actions)
        actions.extend(STATE_CAUSE_ACTIONS.get(cause.get("code"), ()))
    return _dedupe_actions(actions)


def _download_evidence(selected_instance: dict[str, Any]) -> list[dict[str, str]]:
    evidence = [{"source": "instance_state", "text": "state=downloading"}]
    progress = selected_instance.get("download_progress")
    if progress is not None:
        evidence.append(
            {"source": "download_progress", "text": f"download_progress={progress}"}
        )
    worker_name = _as_text(selected_instance.get("worker_name"))
    if worker_name:
        evidence.append({"source": "worker", "text": worker_name})
    return evidence


def _runtime_readiness_evidence(
    selected_instance: dict[str, Any],
    signals: list[str],
) -> list[dict[str, str]]:
    evidence = [{"source": "instance_state", "text": "state=starting"}]
    progress = selected_instance.get("download_progress")
    if progress is not None:
        evidence.append(
            {"source": "download_progress", "text": f"download_progress={progress}"}
        )
    for line in signals[:3]:
        evidence.append({"source": "logs", "text": line})
    worker_name = _as_text(selected_instance.get("worker_name"))
    if worker_name:
        evidence.append({"source": "worker", "text": worker_name})
    return evidence


def _runtime_readiness_log_signals(log_lines: list[str]) -> list[str]:
    patterns = (
        "model files are ready",
        "started model instance",
        "finished provisioning model instance",
        "model loading took",
        "graph capturing finished",
        "init engine",
        "application startup complete",
        "uvicorn running on",
        "server is listening on",
        "the server is fired up",
    )
    signals: list[str] = []
    for line in log_lines:
        lower = line.lower()
        if any(pattern in lower for pattern in patterns):
            signals.append(line)
    return signals


def _has_runtime_started_signal(signals: list[str]) -> bool:
    return any(
        "started model instance" in signal.lower() and " on ports " in signal.lower()
        for signal in signals
    )


def _has_engine_ready_signal(signals: list[str]) -> bool:
    engine_ready_patterns = (
        "init engine",
        "graph capturing finished",
        "application startup complete",
        "uvicorn running on",
        "server is listening on",
        "the server is fired up",
    )
    return any(
        any(pattern in signal.lower() for pattern in engine_ready_patterns)
        for signal in signals
    )


def _append_evidence(
    evidence: list[dict[str, str]],
    *,
    source: str,
    text: str,
) -> None:
    cleaned = _clean_text(text)
    if not cleaned:
        return
    item = {"source": source, "text": cleaned}
    if item not in evidence:
        evidence.append(item)


def _iter_log_lines(log_text: str) -> list[str]:
    return [
        cleaned
        for cleaned in (_clean_text(line) for line in log_text.splitlines())
        if cleaned
    ]


def _matches(patterns: tuple[Pattern[str], ...], text: str) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _source_count(evidence: list[dict[str, str]], source: str) -> int:
    return sum(1 for item in evidence if item.get("source") == source)


def _dedupe_actions(actions: Any) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for action in actions:
        if not isinstance(action, str) or not action or action in seen:
            continue
        seen.add(action)
        unique.append(action)
    return unique


def _clean_text(text: str) -> str:
    return " ".join(text.strip().split())


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _rx(*patterns: str) -> tuple[Pattern[str], ...]:
    return tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)


_MODEL_SOURCE_CONTEXT = _rx(
    r"\b(?:download(?:ing|ed|s)?|huggingface(?:_hub)?|hf_hub(?:_download)?|modelscope|snapshot_download)\b",
    r"\bmodel[- ](?:source|files?|weights?)\b",
)
_MODEL_SOURCE_NOT_FOUND_CONTEXT = _rx(
    r"\bmodel[- ](?:files?|path)\b",
    r"\b(?:repository|repo|revision)\b",
)
_MODEL_SOURCE_FALLBACK = _rx(r"\bTrying workers\b")
_MODEL_DOWNLOAD_FAILURE = _rx(
    r"\b(?:failed|unable|could not)\b.{0,80}\bdownload\b",
    r"\bdownload\b.{0,80}\b(?:failed|failure|error)\b",
)


RUNTIME_EVIDENCE_RULES: tuple[RuntimeEvidenceRule, ...] = (
    RuntimeEvidenceRule(
        code="scheduler_no_suitable_workers",
        confidence="high",
        patterns=_rx(
            r"\bno suitable workers?\b",
            r"\bmatched\s+0/[1-9]\d*\s+workers?\s+by\s+ready\s+status\b",
        ),
        suggested_actions=(
            "Inspect ready-worker GPU availability before taking another write action.",
            "Stop a selected running model only with explicit confirmation, then generate a fresh deployment plan.",
            "Restore any stopped model with its previous replica count after this deployment no longer needs the released capacity.",
        ),
    ),
    RuntimeEvidenceRule(
        code="runner_image_pull_failed",
        confidence="high",
        patterns=_rx(
            r"\bfailed to pull\b.{0,120}\b(runner|image)\b",
            r"\b(runner|image)\b.{0,120}\b(pull|download|fetch)\b.{0,80}\b(fail|error|denied|refused|timeout)",
            r"\bpull access denied\b",
        ),
        suggested_actions=(
            "Check the worker registry, proxy, DNS, and credentials for the Runner image.",
            "Pre-pull the exact Runner image on the worker before starting another deployment.",
        ),
    ),
    RuntimeEvidenceRule(
        code="runtime_bind_address_unavailable",
        confidence="high",
        patterns=_rx(
            r"cannot assign requested address",
            r"\[errno\s*99\]",
            r"bind(?:ing)?[^\n]{0,100}requested address",
        ),
        suggested_actions=(
            "Check the worker advertised address and the Runner container network namespace.",
            "Verify that the runtime bind address exists on the worker and is reachable from GPUStack.",
        ),
    ),
    RuntimeEvidenceRule(
        code="distributed_store_unreachable",
        confidence="high",
        patterns=_rx(
            r"\btcpstore\b.{0,120}\b(fail|error|refused|unreachable|timeout|cannot|unable)",
            r"\bfailed to connect\b.{0,120}\b(store|rendezvous|master_addr|172\.\d+\.)",
            r"\brendezvous\b.{0,120}\b(fail|error|refused|unreachable|timeout)",
            r"\b(master_addr|c10d)\b.{0,120}\b(fail|error|refused|unreachable|timeout)",
        ),
        suggested_actions=(
            "Check worker-to-worker connectivity and the distributed runtime advertised address.",
            "Verify the TCPStore or rendezvous port is reachable inside the GPUStack worker network.",
        ),
    ),
    RuntimeEvidenceRule(
        code="runtime_label_invalid",
        confidence="high",
        patterns=_rx(
            r"\binvalid label value\b",
            r"\blabel value\b.{0,100}\b(?:63 characters|must contain|length)\b",
        ),
        suggested_actions=(
            "Generate a new plan so the CLI can produce a valid base model name.",
            "Do not retry the existing failed deployment without changing its plan.",
        ),
    ),
    RuntimeEvidenceRule(
        code="model_source_auth_failed",
        confidence="high",
        patterns=_rx(
            r"\b(?:http|status|status_code|response|code|error)[^\n]{0,40}\b(?:401|403)\b",
            r"\b(?:401|403)\b[^\n]{0,80}\b(?:unauthori[sz]ed|forbidden|denied|authentication|token)\b",
            r"\bunauthori[sz]ed\b",
            r"\bforbidden\b",
            r"\bgated (repo|repository|model)\b",
            r"\btoken\b.{0,80}\b(missing|required|invalid|expired)\b",
            r"\b(requires|need).{0,80}\bauthentication\b",
            r"\bnot authorized\b",
        ),
        suggested_actions=(
            "Verify the Hugging Face or ModelScope token configured for the deployment.",
            "For gated models, confirm access terms before retrying deployment intentionally.",
        ),
    ),
    RuntimeEvidenceRule(
        code="model_source_not_found",
        confidence="medium",
        patterns=_rx(
            r"\b404\b.{0,80}\bnot found\b",
            r"\b(repository|repo|model)\b.{0,80}\bnot found\b",
            r"\bdoes not exist\b",
            r"\brevision\b.{0,80}\bnot found\b",
        ),
        suggested_actions=(
            "Verify the model id, namespace, revision, and filename or path in the deployment plan.",
            "Generate a new plan with the corrected model source before applying again.",
        ),
    ),
    RuntimeEvidenceRule(
        code="download_network_failed",
        confidence="medium",
        patterns=_rx(
            r"\btimed out\b",
            r"\b(?:(?:Connect|Read|Write|Pool)Timeout(?:Error)?|TimeoutError|ConnectionError|ConnectError|ReadError|WriteError|ProxyError|SSLError)\b",
            r"\bconnection reset\b",
            r"\bconnection refused\b",
            r"\bnetwork is unreachable\b",
            r"\btemporary failure in name resolution\b",
            r"\b(dns|tls|ssl|proxy)\b.{0,80}\b(error|failed|failure)\b",
            r"\b(httpx|httpcore)\b.{0,80}\b(error|failed|failure)\b",
        ),
        suggested_actions=(
            "Check worker network, DNS, proxy, and TLS access to the model source.",
            "Retry write operations only as an intentional new action after the network issue is resolved.",
        ),
    ),
    RuntimeEvidenceRule(
        code="host_ram_exhausted",
        confidence="high",
        patterns=_rx(
            r"\b(?:DefaultCPUAllocator|CPUAllocator|CPU allocator)\b.{0,120}\b(?:not enough memory|out of memory|can't allocate|cannot allocate)\b",
            r"\b(?:host|system|cpu)\s+(?:ram|memory)\b.{0,80}\b(?:insufficient|not enough|exhausted|out of memory)\b",
            r"\binsufficient\s+(?:host|system|cpu)\s+(?:ram|memory)\b",
        ),
        suggested_actions=(
            "Inspect host RAM availability and the container memory limit on the selected worker.",
            "Read worker logs to identify the allocation that failed before changing deployment settings.",
        ),
    ),
    RuntimeEvidenceRule(
        code="insufficient_vram",
        confidence="high",
        patterns=_rx(
            r"\b(?:cuda|npu|gpu|device|hbm)\b.{0,80}\b(?:out[ -]?of[ -]?memory|oom|not enough memory|memory exhausted)\b",
            r"\bnot enough (?:gpu|npu|device) memory\b",
            r"\binsufficient (?:vram|gpu memory|npu memory|device memory)\b",
            r"\b(?:vram|hbm)\b.{0,80}\b(insufficient|not enough|exhausted)\b",
            r"\bcurrent available gpu only has\b.{0,120}\b(vram|gpu memory)\b",
        ),
        suggested_actions=(
            "Inspect GPU memory availability before retrying.",
            "Use a smaller model, lower replicas, a lighter quantization, or a larger GPU.",
        ),
    ),
    RuntimeEvidenceRule(
        code="memory_pressure_unknown",
        confidence="low",
        patterns=_rx(
            r"\bout[ -]?of[ -]?memory\b",
            r"\boom\b",
            r"\bnot enough memory\b",
            r"\binsufficient memory\b",
        ),
        suggested_actions=(
            "Inspect both host RAM limits and device memory on the selected worker.",
            "Collect allocator or device details before attributing this failure to GPU memory.",
        ),
    ),
    RuntimeEvidenceRule(
        code="runtime_hardware_incompatible",
        confidence="high",
        patterns=_rx(
            r"\bcustomize_dtype is not supported by the current soc version\b",
            r"\b(?:dtype|kernel|operator)\b.{0,100}\bnot supported\b.{0,80}\b(?:soc|hardware|device)\b",
        ),
        suggested_actions=(
            "Check the reported dtype or operator against the worker hardware and runtime library versions.",
            "Record the engine image and build identity before selecting a compatible configuration.",
        ),
    ),
    RuntimeEvidenceRule(
        code="runtime_startup_exception",
        confidence="high",
        patterns=_rx(r"^\s*(?:NameError|ImportError|ModuleNotFoundError|SyntaxError):"),
        suggested_actions=(
            "Inspect the traceback and record the engine image and build identity.",
            "Verify that the same startup command and runtime dependencies work in that image.",
        ),
    ),
    RuntimeEvidenceRule(
        code="unsupported_backend_argument",
        confidence="high",
        patterns=_rx(
            r"\b(unrecognized|unknown|unsupported|forbidden|invalid)\b.{0,80}\b(argument|option|parameter)\b",
            r"\b(unrecognized|unknown|unsupported|forbidden|invalid|not allowed)\b.{0,80}--(port|api-key|served-model-name)\b",
            r"--(port|api-key|served-model-name)\b.{0,80}\b(unrecognized|unknown|unsupported|forbidden|invalid|not allowed)\b",
        ),
        suggested_actions=(
            "Generate a new plan with backend-compatible high-level options.",
            "Avoid passing reserved server arguments such as --port, --api-key, or --served-model-name.",
        ),
    ),
    RuntimeEvidenceRule(
        code="worker_unreachable",
        confidence="high",
        patterns=_rx(
            r"\bworker\b.{0,80}\bunreachable\b",
            r"\bworker\b.{0,80}\bnot reachable\b",
            r"\blost connection to worker\b",
            r"\bnode\b.{0,80}\bunreachable\b",
            r"\bheartbeat\b.{0,80}\b(timeout|lost|failed)\b",
        ),
        suggested_actions=(
            "Check GPUStack worker process, node health, and connectivity.",
            "Do not redeploy until worker health is restored or a different ready worker is selected.",
        ),
        state_values=("unreachable",),
    ),
    RuntimeEvidenceRule(
        code="disk_space_exhausted",
        confidence="high",
        patterns=_rx(
            r"\bno space left on device\b",
            r"\bdisk full\b",
            r"\binsufficient disk\b",
            r"\bquota exceeded\b",
            r"\benospc\b",
        ),
        suggested_actions=(
            "Free disk or model-cache space on the worker before retrying.",
            "Move the model cache or choose a worker with enough disk capacity.",
        ),
    ),
    RuntimeEvidenceRule(
        code="route_target_unavailable",
        confidence="medium",
        patterns=_rx(
            r"\broute target\b.{0,80}\bunavailable\b",
            r"\btarget state\b.{0,80}\bunavailable\b",
            r"\bno ready targets?\b",
            r"\bno active targets?\b",
            r"\broute\b.{0,80}\b(not ready|unavailable)\b",
        ),
        suggested_actions=(
            "Run gpustackctl models status to inspect route target readiness.",
            "Fix or wait for the target model instance before using the route.",
        ),
    ),
)


STATE_CAUSE_ACTIONS: dict[str, tuple[str, ...]] = {
    "model_files_downloading": (
        "Wait for model file download to complete, then rerun models status.",
        "Increase --wait-timeout for first-time deployments or pre-cache the model files.",
        "Use a source mirror or local_path when remote model downloads are slow in this environment.",
    ),
    "runtime_readiness_not_reported": (
        "Inspect GPUStack server and worker logs for runtime health-check or readiness update failures.",
        "Verify the worker can reach the runtime endpoint and that the runtime health-check port is not blocked on the internal network.",
        "Increase --wait-timeout only to distinguish slow cold start from readiness propagation failure.",
        "Do not rerun deploy apply blindly; check models status and logs for the existing deployment first.",
    ),
}

# Readiness progress consumes this mapping instead of maintaining another list
# of runtime cause codes. Causes not listed here fall back to the observed
# model state in wait_progress.
RUNTIME_CAUSE_PHASES: dict[str, str] = {
    "model_files_downloading": "downloading",
    "runtime_readiness_not_reported": "runtime_readiness_not_reported",
    "distributed_store_unreachable": "blocked",
    "runner_image_pull_failed": "blocked",
    "runtime_bind_address_unavailable": "blocked",
    "runtime_label_invalid": "blocked",
    "worker_unreachable": "blocked",
    "disk_space_exhausted": "blocked",
    "insufficient_vram": "blocked",
    "host_ram_exhausted": "blocked",
    "memory_pressure_unknown": "blocked",
    "runtime_hardware_incompatible": "blocked",
    "runtime_startup_exception": "blocked",
    "scheduler_no_suitable_workers": "blocked",
}


def phase_for_runtime_cause(code: str | None) -> str | None:
    """Return the readiness phase owned by a runtime evidence cause."""

    if not isinstance(code, str):
        return None
    return RUNTIME_CAUSE_PHASES.get(code)
