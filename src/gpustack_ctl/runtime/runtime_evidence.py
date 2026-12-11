"""Runtime log analysis, vLLM startup evidence, and current runtime observation."""

from __future__ import annotations

import ast
import hashlib
import inspect
import re
import time
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from re import Pattern
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core import errors as _er
from ..core.read_deadline import ReadDeadlineExpired, bounded_read
from ..core.value_utils import strict_json_loads
from ..deploy import deployment_identity as _di
from ..models import configuration_identity as _ci
from ..resources import inventory as _inv

D, M, L = dict[str, Any], Mapping[str, Any], list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class RuntimeEvidenceRule:
    """One stable cause code and the evidence that can support it."""

    code: str
    confidence: str
    patterns: tuple[Pattern[str], ...]
    suggested_actions: tuple[str, ...]
    state_values: tuple[str, ...] = ()


def _rx(*patterns: str) -> tuple[Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


_SC_S = r"\b(?:download(?:ing|ed|s)?|huggingface(?:_hub)?|hf_hub(?:_download)?|modelscope|snapshot_download|model[- ](?:source|files?|weights?))\b"
_DL_S = r"\b(?:failed|unable|could not)\b.{0,80}\bdownload\b|\bdownload\b.{0,80}\b(?:failed|failure|error)\b"
_PREVENTIVE_OOM = re.compile(
    r"\b(?:to\s+)?(?:avoid(?:s|ed|ing)?|prevent(?:s|ed|ing)?|mitigat(?:e|es|ed|ing)|guard(?:s|ed|ing)?\s+against|without)\b"
    r"[^.\n;:]{0,48}\b(?:(?:cuda|npu|gpu|device|hbm|host|cpu|system)\s+)?"
    r"(?:out[ -]?of[ -]?memory|outofmemoryerror|oom|cuda_error_out_of_memory"
    r"|not\s+enough\s+(?:(?:gpu|npu|device|vram|hbm)\s+)?memory"
    r"|insufficient\s+(?:vram|gpu\s+memory|npu\s+memory|device\s+memory|memory)"
    r"|memory\s+exhaust(?:ed|ion))\b",
    re.IGNORECASE,
)
_SRC_CTX = _rx(_SC_S)
_NF_CTX = _rx(r"\bmodel[- ](?:files?|path)\b", r"\b(?:repository|repo|revision)\b")
_SRC_FALLBACK, _DL_FAIL = _rx(r"\bTrying workers\b"), _rx(_DL_S)

_RAW_RULES = r"""scheduler_no_suitable_workers|high|	\bno suitable workers?\b ;; \bmatched\s+0/[1-9]\d*\s+workers?\s+by\s+ready\s+status\b	Inspect ready-worker GPU availability before taking another write action. ;; Stop a selected running model only with explicit confirmation, then generate a fresh deployment plan. ;; Restore any stopped model with its previous replica count after this deployment no longer needs the released capacity.
runner_image_pull_failed|high|	\bfailed to pull\b.{0,120}\b(runner|image)\b ;; \b(runner|image)\b.{0,120}\b(pull|download|fetch)\b.{0,80}\b(fail|error|denied|refused|timeout) ;; \bpull access denied\b ;; \bmanifest unknown\b ;; \b(?:ErrImagePull|ImagePullBackOff)\b ;; \bfailed to resolve reference\b	Check the worker registry, proxy, DNS, and credentials for the Runner image. ;; Pre-pull the exact Runner image on the worker before starting another deployment.
runtime_bind_address_unavailable|high|	cannot assign requested address ;; \[errno\s*99\] ;; bind(?:ing)?[^\n]{0,100}requested address	Check the worker advertised address and the Runner container network namespace. ;; Verify that the runtime bind address exists on the worker and is reachable from GPUStack.
distributed_store_unreachable|high|	\btcpstore\b.{0,120}\b(fail|error|refused|unreachable|timeout|cannot|unable) ;; \bfailed to connect\b.{0,120}\b(store|rendezvous|master_addr|172\.\d+\.) ;; \brendezvous\b.{0,120}\b(fail|error|refused|unreachable|timeout) ;; \b(master_addr|c10d)\b.{0,120}\b(fail|error|refused|unreachable|timeout)	Check worker-to-worker connectivity and the distributed runtime advertised address. ;; Verify the TCPStore or rendezvous port is reachable inside the GPUStack worker network.
runtime_label_invalid|high|	\binvalid label value\b ;; \blabel value\b.{0,100}\b(?:63 characters|must contain|length)\b	Generate a new plan so the CLI can produce a valid base model name. ;; Do not retry the existing failed deployment without changing its plan.
model_source_auth_failed|high|	\b(?:http|status|status_code|response|code|error)[^\n]{0,40}\b(?:401|403)\b ;; \b(?:401|403)\b[^\n]{0,80}\b(?:unauthori[sz]ed|forbidden|denied|authentication|token)\b ;; \bunauthori[sz]ed\b ;; \bforbidden\b ;; \bgated (repo|repository|model)\b ;; \btoken\b.{0,80}\b(missing|required|invalid|expired)\b ;; \b(requires|need).{0,80}\bauthentication\b ;; \bnot authorized\b	Verify the Hugging Face or ModelScope token configured for the deployment. ;; For gated models, confirm access terms before retrying deployment intentionally.
model_source_not_found|medium|	\b404\b.{0,80}\bnot found\b ;; \b(repository|repo|model)\b.{0,80}\bnot found\b ;; \bdoes not exist\b ;; \brevision\b.{0,80}\bnot found\b	Verify the model id, namespace, revision, and filename or path in the deployment plan. ;; Generate a new plan with the corrected model source before applying again.
download_network_failed|medium|	\btimed out\b ;; \b(?:(?:Connect|Read|Write|Pool)Timeout(?:Error)?|TimeoutError|ConnectionError|ConnectError|ReadError|WriteError|ProxyError|SSLError)\b ;; \bconnection reset\b ;; \bconnection refused\b ;; \bnetwork is unreachable\b ;; \btemporary failure in name resolution\b ;; \b(dns|tls|ssl|proxy)\b.{0,80}\b(error|failed|failure)\b ;; \b(httpx|httpcore)\b.{0,80}\b(error|failed|failure)\b	Check worker network, DNS, proxy, and TLS access to the model source. ;; Retry write operations only as an intentional new action after the network issue is resolved.
host_ram_exhausted|high|	\b(?:DefaultCPUAllocator|CPUAllocator|CPU allocator)\b.{0,120}\b(?:not enough memory|out of memory|can't allocate|cannot allocate)\b ;; \b(?:host|system|cpu)\s+(?:ram|memory)\b.{0,80}\b(?:insufficient|not enough|exhausted|out of memory)\b ;; \binsufficient\s+(?:host|system|cpu)\s+(?:ram|memory)\b	Inspect host RAM availability and the container memory limit on the selected worker. ;; Read worker logs to identify the allocation that failed before changing deployment settings.
insufficient_vram|high|	\b(?:cuda|npu|gpu|device|hbm)\b.{0,80}\b(?:out[ -]?of[ -]?memory|outofmemoryerror|oom|not enough memory|memory exhausted)\b ;; \bCUDA_ERROR_OUT_OF_MEMORY\b ;; \bnot enough (?:gpu|npu|device) memory\b ;; \binsufficient (?:vram|gpu memory|npu memory|device memory)\b ;; \b(?:vram|hbm)\b.{0,80}\b(insufficient|not enough|exhausted)\b ;; \bcurrent available gpu only has\b.{0,120}\b(vram|gpu memory)\b	Inspect GPU memory availability before retrying. ;; Use a smaller model, lower replicas, a lighter quantization, or a larger GPU.
memory_pressure_unknown|low|	\bout[ -]?of[ -]?memory\b ;; \boom\b ;; \bnot enough memory\b ;; \binsufficient memory\b	Inspect both host RAM limits and device memory on the selected worker. ;; Collect allocator or device details before attributing this failure to GPU memory.
runtime_hardware_incompatible|high|	\bcustomize_dtype is not supported by the current soc version\b ;; \b(?:dtype|kernel|operator)\b.{0,100}\bnot supported\b.{0,80}\b(?:soc|hardware|device)\b ;; \bCUDA driver version is insufficient\b ;; \b(?:nvidia|gpu|cuda)\s+driver\b.{0,80}\b(?:too old|insufficient|incompatible|outdated|requires?\s+newer|not supported|unsupported)\b ;; \bPTX\b.{0,80}\b(?:unsupported|too new|mismatch|incompatible|jit\s+compil(?:e|ation)\s+(?:fail|error)|fatal)\b ;; \bcudaError(?:InsufficientDriver|UnsupportedPtxVersion|NoKernelImageForDevice|CompatNotSupportedOnDevice)\b ;; \bno kernel image is available for execution on the device\b ;; \bsm_\d+\b.{0,100}\b(?:not compatible|incompatible|not supported|unsupported|too old|too new|not compiled|missing|no kernel image)\b ;; \b(?:not compatible with|unsupported|not supported|not compiled for|requires)\b.{0,80}\bsm_\d+\b ;; \bCUDA\b.{0,80}\b(?:capability|arch(?:itecture)?|version|runtime)\b.{0,80}\b(?:incompatible|not compatible|unsupported|not supported|mismatch|insufficient)\b ;; \bnccl(?:System|Internal|Unhandled(?:Cuda)?|Invalid(?:Usage|Argument)?|Remote|Socket)?Error\b ;; \bNCCL\b.{0,80}\b(?:error|failed|failure|unhandled|timeout|timed out|abort(?:ed)?|mismatch|unsupported|version mismatch)\b ;; (?<![A-Za-z0-9_])/dev/shm\b.{0,100}\b(?:full|no space|insufficient|too small|small|limit|exhausted|enospc|bus error|error|fail(?:ed|ure)?|cannot|unable|denied)\b ;; \b(?:insufficient|too small|no space(?: left)?|bus error|unexpected bus error|cannot write|failed to (?:open|create|map|resize))\b.{0,100}(?:(?<![A-Za-z0-9_])/dev/shm\b|shared memory\s*\(shm\))	Check the reported dtype or operator against the worker hardware and runtime library versions. ;; Record the engine image and build identity before selecting a compatible configuration.
runtime_startup_exception|high|	^\s*(?:NameError|ImportError|ModuleNotFoundError|SyntaxError):	Inspect the traceback and record the engine image and build identity. ;; Verify that the same startup command and runtime dependencies work in that image.
unsupported_backend_argument|high|	\b(unrecognized|unknown|unsupported|forbidden|invalid)\b.{0,80}\b(argument|option|parameter)\b ;; \b(unrecognized|unknown|unsupported|forbidden|invalid|not allowed)\b.{0,80}--(port|api-key|served-model-name)\b ;; --(port|api-key|served-model-name)\b.{0,80}\b(unrecognized|unknown|unsupported|forbidden|invalid|not allowed)\b	Generate a new plan with backend-compatible high-level options. ;; Avoid passing reserved server arguments such as --port, --api-key, or --served-model-name.
worker_unreachable|high|unreachable	\bworker\b.{0,80}\bunreachable\b ;; \bworker\b.{0,80}\bnot reachable\b ;; \blost connection to worker\b ;; \bnode\b.{0,80}\bunreachable\b ;; \bheartbeat\b.{0,80}\b(timeout|lost|failed)\b	Check GPUStack worker process, node health, and connectivity. ;; Do not redeploy until worker health is restored or a different ready worker is selected.
disk_space_exhausted|high|	\bno space left on device\b ;; \bdisk full\b ;; \binsufficient disk\b ;; \bquota exceeded\b ;; \benospc\b	Free disk or model-cache space on the worker before retrying. ;; Move the model cache or choose a worker with enough disk capacity.
route_target_unavailable|medium|	\broute target\b.{0,80}\bunavailable\b ;; \btarget state\b.{0,80}\bunavailable\b ;; \bno ready targets?\b ;; \bno active targets?\b ;; \broute\b.{0,80}\b(not ready|unavailable)\b	Run gpustackctl models status to inspect route target readiness. ;; Fix or wait for the target model instance before using the route."""


_rules = []
for _ln in _RAW_RULES.strip().splitlines():
    _h, _p, _a = _ln.split("\t")
    _c, _f, _s = _h.split("|")
    _pts, _acts = _rx(*_p.split(" ;; ")), tuple(_a.split(" ;; "))
    _rules.append(RuntimeEvidenceRule(_c, _f, _pts, _acts, tuple(_s.split())))
RUNTIME_EVIDENCE_RULES = _RULES = tuple(_rules)
_PACK_S = "distributed_store_unreachable runner_image_pull_failed runtime_bind_address_unavailable runtime_label_invalid worker_unreachable disk_space_exhausted insufficient_vram host_ram_exhausted memory_pressure_unknown runtime_hardware_incompatible runtime_startup_exception scheduler_no_suitable_workers;;distributed_store_unreachable runner_image_pull_failed runtime_bind_address_unavailable;;model files are ready|started model instance|finished provisioning model instance|model loading took|graph capturing finished|init engine|application startup complete|uvicorn running on|server is listening on|the server is fired up;;compilation-config disable-cascade-attn;;enforce-eager trust-remote-code enable-auto-tool-choice enable-expert-parallel disable-cascade-attn;;max-model-len tensor-parallel-size pipeline-parallel-size max-num-seqs max-num-batched-tokens;;backend_parameters env extended_kv_cache lora_list meta replicas speculative_config;;id model_id worker_id created_at restart_count last_restart_time pid;;max-model-len:max_seq_len enforce-eager:enforce_eager kv-cache-dtype:kv_cache_dtype tensor-parallel-size:tensor_parallel_size pipeline-parallel-size:pipeline_parallel_size trust-remote-code:trust_remote_code;;reasoning-parser:reasoning_parser tool-call-parser:tool_call_parser enable-auto-tool-choice:enable_auto_tool_choice max-num-seqs:max_num_seqs max-num-batched-tokens:max_num_batched_tokens gpu-memory-utilization:gpu_memory_utilization enable-expert-parallel:enable_expert_parallel;;status source scope unknown_fields configuration_hash;;cudagraph_mode cudagraph_capture_sizes;;Wait for model file download to complete, then rerun models status.||Increase --wait-timeout for first-time deployments or pre-cache the model files.||Use a source mirror or local_path when remote model downloads are slow in this environment.;;Inspect GPUStack server and worker logs for runtime health-check or readiness update failures.||Verify the worker can reach the runtime endpoint and that the runtime health-check port is not blocked on the internal network.||Increase --wait-timeout only to distinguish slow cold start from readiness propagation failure.||Do not rerun deploy apply blindly; check models status and logs for the existing deployment first.;;Fetch more log lines with --tail 1000.||If the instance restarted, rerun logs with --previous.||Run gpustackctl models status to inspect instance state and route targets."
_PACK = _PACK_S.split(";;")
_BLOCKED_CAUSES, _SPEC_NET = frozenset(_PACK[0].split()), frozenset(_PACK[1].split())
_READY_PATS = tuple(_PACK[2].split("|"))
_SP_O, _B_OPT, _I_OPT, _SUP_C = (frozenset(_PACK[i].split()) for i in (3, 4, 5, 6))
_GF = tuple(_PACK[7].split())
_EGF, _COMP_KEYS = tuple(_PACK[10].split()), tuple(_PACK[11].split())
_EK = {k: v for p in _PACK[8].split() for k, _, v in [p.partition(":")]}
_SK = {k: v for p in _PACK[9].split() for k, _, v in [p.partition(":")]}
_MF, _NR = "model_files_downloading", "runtime_readiness_not_reported"
_EI = "engine_initialization"
_P12, _P13 = tuple(_PACK[12].split("||")), tuple(_PACK[13].split("||"))
STATE_CAUSE_ACTIONS = {_MF: _P12, _NR: _P13}
_RP = dict.fromkeys(_BLOCKED_CAUSES, "blocked")
RUNTIME_CAUSE_PHASES = _RP | {_MF: "downloading", _NR: _NR}
_LOG_MAX_BYTES = 4_000_000
_HEAD_LIMIT = 500
_HEAD_MAX_BYTES = 256_000
_HEAD_COMPAT_HTTP_STATUSES = frozenset({400, 404, 422, 501})
_LOG_LIMIT = "At most four windows (three tail windows plus one bounded head fallback) and 4000000 bytes total per instance; missing records remain unknown."
_BVE0 = {"status": "unknown", "source": f"{_EI}.version"}
_BVE0 |= {"version": None, "build_identity": "unknown"}
_SRES0 = {"status": "unknown", "source": "current_instance_startup_logs"}
_SRES0["scope"] = "explicit_vllm_backend_parameters_and_speculation"
_MC = {"host_ram_exhausted", "insufficient_vram"}
_MEM_PATS = tuple(p for r in _RULES if r.code in _MC for p in r.patterns)
_INSUF_ACTIONS = _PACK[14].split("||")
_CASC_EX = {"effect": "reset_by_backend", "effective_value": False}
_AC0 = {
    "compilation-config": strict_json_loads,
    "speculative-config": strict_json_loads,
    "gpu-memory-utilization": float,
}
_ARG_CONV: dict[str, Any] = dict.fromkeys(_I_OPT, int) | _AC0
_BOOL_STR = {"true": True, "false": False, "1": True, "0": False}
_REC_EXCS = (ValueError, TypeError, SyntaxError, RecursionError)


def _hit(pats, text):
    return any(p.search(text) for p in pats)


def phase_for_runtime_cause(code: str | None) -> str | None:
    """Return the readiness phase owned by a runtime evidence cause."""
    return RUNTIME_CAUSE_PHASES.get(code) if isinstance(code, str) else None


def _clean(text):
    return " ".join(text.strip().split())


def _iter_log_lines(log_text):
    return [c for c in (_clean(ln) for ln in log_text.splitlines()) if c]


def _matches_rule(rule, text, inst):
    rc = rule.code
    cand = (
        _PREVENTIVE_OOM.sub(" ", text)
        if rc in {"insufficient_vram", "memory_pressure_unknown"}
        else text
    )
    if not _hit(rule.patterns, cand):
        return False
    if rc not in {"download_network_failed", "model_source_not_found"}:
        return True
    if rc == "model_source_not_found" and _hit(_SRC_FALLBACK, cand):
        return False
    nf = rc == "model_source_not_found" and _hit(_NF_CTX, cand)
    sm, st = str(inst.get("state_message") or ""), str(inst.get("state") or "").lower()
    return st == "downloading" or nf or _hit(_SRC_CTX, cand) or _hit(_DL_FAIL, sm)


def _ev(src, txt):
    return {"source": src, "text": txt}


def analyze_runtime_evidence(*, log_text: str, selected_instance: D) -> D:
    """Classify collected logs and instance state without mutating GPUStack."""
    lines, si = _iter_log_lines(log_text), selected_instance
    st = str(si.get("state") or "").lower()
    sm, causes = str(si.get("state_message") or ""), []
    for rule in _RULES:
        in_st = bool(st) and rule.state_values and st in rule.state_values
        ev = [_ev("instance_state", f"state={st}")] if in_st else []
        if sm and _matches_rule(rule, sm, si) and (cl := _clean(sm)):
            ev.append(_ev("state_message", cl))
        seen = dict.fromkeys(_clean(ln) for ln in lines if _matches_rule(rule, ln, si))
        ev.extend([_ev("logs", c) for c in seen if c][:3])
        if ev := ev[:4]:
            causes.append(dict(code=rule.code, confidence=rule.confidence, evidence=ev))
    codes, prog = {c["code"] for c in causes}, si.get("download_progress")
    wn, fprog = str(si.get("worker_name") or ""), None
    with suppress(ValueError, TypeError):
        fprog = None if isinstance(prog, bool) else float(prog)
    _rp, _s0 = _READY_PATS, "started model instance"
    sigs = []
    if st == "starting":
        sigs = [ln for ln in lines if any(p in ln.lower() for p in _rp)]
    r_lo = [s.lower() for s in sigs]
    rsig = any(_s0 in lo and " on ports " in lo for lo in r_lo)
    rsig = rsig or any(any(p in lo for p in _rp[4:]) for lo in r_lo)
    rdy_ok = st == "starting" and (fprog is None or fprog >= 100) and rsig
    st_rows = ((_MF, "high", st == "downloading", []), (_NR, "medium", rdy_ok, sigs))
    for code, conf, cond, sl in st_rows:
        if cond and code not in codes:
            items = [_ev("instance_state", f"state={st}")]
            if prog is not None:
                items.append(_ev("download_progress", f"download_progress={prog}"))
            items.extend(_ev("logs", ln) for ln in sl[:3])
            if wn:
                items.append(_ev("worker", wn))
            causes.append({"code": code, "confidence": conf, "evidence": items})
    drop_net, filtered = any(c["code"] in _SPEC_NET for c in causes), []
    for c in causes:
        if drop_net and c["code"] == "download_network_failed":
            continue
        if c["code"] == "memory_pressure_unknown":
            c["evidence"] = [e for e in c["evidence"] if not _hit(_MEM_PATS, e["text"])]
        if c["evidence"]:
            filtered.append(c)
    if not filtered:
        rs: D = {"status": "insufficient_evidence", "probable_causes": []}
        return rs | {"suggested_actions": list(_INSUF_ACTIONS)}
    rmap, acts = {r.code: r.suggested_actions for r in _RULES}, {}
    for c in filtered:
        for sq in (rmap.get(c["code"], ()), STATE_CAUSE_ACTIONS.get(c["code"], ())):
            acts.update(dict.fromkeys(a for a in sq if a))
    matched = {"status": "matched", "probable_causes": filtered}
    return matched | {"suggested_actions": list(acts)}


_LP = r"^(?:\([A-Za-z0-9_-]+ pid=\d+\)\s+)?INFO\s+(?:\d{4}-)?\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+"
_S_TAIL = r"\[(?:api_utils|utils|api_server|startup)\.py:\d+\]\s+non-default args: (\{.*\})\s*$"
_R_TAIL = r"\[(?:api_utils|utils|api_server|startup)\.py:\d+\]\s+Launching Rust frontend:[^\r\n]*--args-json (\{.*\})\s*$"
_E_TAIL = r"\[(?:core|llm_engine)\.py:\d+\]\s+Initializing a V[01] LLM engine \((?P<version>[^\r\n]+)\) with config: (?P<configuration>.*)$"
_C_TAIL = r"\[platform\.py:\d+\]\s+GPU-specific parameter is not supported on Ascend\. parameter=disable_cascade_attn, value=True, action: resetting to False\.\s*$"
_G_TAIL = (
    r"\[(?:[a-z][a-z0-9_]*_)?model_runner\.py:\d+\]\s+"
    r"Graph capturing finished in (?P<secs>[0-9]+(?:\.[0-9]+)?) secs, "
    r"took (?P<gib>[0-9]+(?:\.[0-9]+)?) GiB\s*$"
)
_KV_TOKENS_REC = re.compile(
    r"\b(?:GPU|NPU|HBM|CPU)?\s*KV cache size:\s*(?P<tokens>[0-9][0-9,]*)\s+tokens\b"
)
_MAX_CONC_REC = re.compile(
    r"\bMaximum concurrency for [0-9][0-9,]* tokens per request:\s*"
    r"(?P<conc>[0-9]+(?:\.[0-9]+)?)x\b"
)
_GEN_CFG_KEY = re.compile(
    r"(?:^|[\s,])(?:override_generation_config|generation_config_overrides|generation_config)\s*(?:=|:)\s*\{"
)
_SERVER_REC, _RUST_REC, _ENGINE_REC = (
    re.compile(_LP + _S_TAIL),
    re.compile(_LP + _R_TAIL),
    re.compile(_LP + _E_TAIL),
)
_CASCADE_REC = re.compile(_LP.replace("INFO", "WARNING") + _C_TAIL)
_GRAPH_REC, _ANSI = re.compile(_LP + _G_TAIL), re.compile(r"\x1b\[[0-9;]*m")
_COMP_ENUM = re.compile(r"<([A-Za-z_][A-Za-z0-9_.]*)\.([A-Z_]+): [^<>]*>")
_PAT_EAGER = re.compile(r"(?:^|,\s*)enforce_eager=(True|False)(?=,|\s|$)")
_SPEC_PFX = re.compile(r"(?:^|,\s*)speculative_config=")
_OPAQUE_REPR = "__gpustack_opaque_repr__"
_PAT_METH = re.compile(r"(?:\(|,\s*)method=['\"]([a-z0-9_]+)['\"]")
_PAT_TOKS = re.compile(r"(?:\(|,\s*)num_spec_tokens=([0-9]{1,3})(?=,|\))")
_PAT_VER = re.compile(r"v?[0-9]+\.[0-9]+(?:\.[0-9A-Za-z]+)*(?:[-+][A-Za-z0-9.+-]+)?")
_SK_VALS = frozenset(_SK.values())


def _spec_ok(val):
    if not val or (isinstance(val, Mapping) and val.get("enabled") is False):
        return True
    ok = isinstance(val, Mapping) and val.get("enabled") is True
    ok = ok and val.get("algorithm") == "mtp" and val.get("draft_model") is None
    tk = val.get("num_draft_tokens") if ok else None
    ng = val.get("ngram_min_match_length") or val.get("ngram_max_match_length")
    return bool(ok and type(tk) is int and 1 <= tk <= 16 and not ng)


def unsupported_configuration(configuration: M, changes: M) -> list[str]:
    """Report settings with no startup evidence; never a mutation blocker."""
    c, bk = configuration, configuration.get("backend")
    bp, ec = c.get("backend_parameters"), c.get("extended_kv_cache")
    ec_off = isinstance(ec, Mapping) and ec.get("enabled") is False
    bad_c = (
        ("backend", str(bk or "").lower() != "vllm"),
        ("backend_parameters", not _ci.backend_parameters_replayable(bp, bk)),
        ("speculative_config", not _spec_ok(c.get("speculative_config"))),
        ("extended_kv_cache", bool(ec) and not ec_off),
        ("lora_list", bool(c.get("lora_list"))),
        ("run_command", bool(c.get("run_command"))),
    )
    return sorted((set(changes) - _SUP_C) | {k for k, v in bad_c if v})


def _arguments(parameters):
    res: dict[str, Any] = {}
    for name, val in _ci.backend_parameter_items(parameters) or []:
        parsed: Any = True if val is None else val
        if val is not None:
            with suppress(ValueError, TypeError, RecursionError):
                if name in _ARG_CONV:
                    parsed = _ARG_CONV[name](val)
                elif name in _B_OPT or name == "no-enforce-eager":
                    parsed = _BOOL_STR.get(val.lower(), val)
        if name == "no-enforce-eager":
            name = "enforce-eager"
            parsed = not parsed if type(parsed) is bool else parsed
        res[name] = parsed
    for n in list(res):
        pfx, dot, _ = n.partition(".")
        if dot and pfx in res:
            res[pfx] = None
    return res


def _observable_option(opt, val):
    if opt == "compilation-config":
        bad_c = not isinstance(val, dict) or bool(set(val) - set(_COMP_KEYS))
        ok_m = ("NONE", "FULL_DECODE_ONLY", "FULL", "PIECEWISE", "FULL_AND_PIECEWISE")
        if bad_c or val.get("cudagraph_mode") not in ok_m:
            return False
        if "cudagraph_capture_sizes" not in val:
            return True
        sz = val.get("cudagraph_capture_sizes")
        ok = isinstance(sz, list) and len(sz) <= 32 and len(set(sz)) == len(sz)
        sz_ok = ok and all(type(s) is int and 1 <= s <= 2048 for s in sz)
        return sz_ok and (val["cudagraph_mode"] == "NONE" or bool(sz))
    if opt in _B_OPT:
        return type(val) is bool
    if opt in _I_OPT:
        return type(val) is int and val > 0
    if opt == "gpu-memory-utilization":
        return type(val) is float and isfinite(val)
    return (opt in _EK or opt in _SK) and isinstance(val, str) and bool(val)


def _effective_spec_config(configuration: M) -> tuple[str, Any, list[str]]:
    has_top = "speculative_config" in configuration
    top = configuration.get("speculative_config")
    top_en = isinstance(top, Mapping) and top.get("enabled") is True
    args = _arguments(configuration.get("backend_parameters") or [])
    if "speculative-config" not in args:
        return ("top", top, []) if has_top else ("none", None, [])
    bp = args.get("speculative-config")
    bp_mtp = (
        isinstance(bp, Mapping)
        and isinstance((m := bp.get("method")), str)
        and m.lower() == "mtp"
        and type(tk := bp.get("num_speculative_tokens")) is int
        and 1 <= tk <= 16
        and bp.get("model") is None
        and bp.get("draft_model") is None
    )
    if bp_mtp:
        extra = [
            f"speculative-config.{k}"
            for k in sorted(bp)
            if k not in {"method", "num_speculative_tokens"}
        ]
        eff = {
            "enabled": True,
            "algorithm": "mtp",
            "draft_model": None,
            "num_draft_tokens": tk,
        }
        if top_en and (
            top.get("algorithm") != "mtp" or top.get("num_draft_tokens") != tk
        ):
            return ("conflict", None, [])
        return ("passthrough_mtp", eff, extra)
    if top_en:
        return ("conflict", None, [])
    return ("passthrough_unverified", None, [])


def unobservable_options(configuration: M) -> list[str]:
    """Name backend options that startup evidence cannot confirm."""
    args = _arguments(configuration.get("backend_parameters") or [])
    sp_mode, _, extra = _effective_spec_config(configuration)
    out = {
        o
        for o, v in args.items()
        if o != "speculative-config" and not _observable_option(o, v)
    }
    if "speculative-config" in args:
        if sp_mode == "passthrough_mtp":
            out.update(extra)
        else:
            out.add("speculative-config")
    return sorted(out)


def _opt_source(opt, val):
    if opt == "compilation-config":
        return _EI if val["cudagraph_mode"] == "NONE" else f"{_EI}_and_graph_capture"
    if opt == "disable-cascade-attn":
        return "ascend_platform_option_override"
    return _EI if opt in _EK else "server_parsed_startup_arguments"


def expected_sources(configuration: M) -> dict[str, str]:
    """Map observable configuration fields to their expected log evidence source."""
    args = _arguments(configuration.get("backend_parameters") or [])
    out = {
        f: _opt_source(f, v)
        for f, v in args.items()
        if f != "speculative-config" and _observable_option(f, v)
    }
    sp_mode, _, _ = _effective_spec_config(configuration)
    if sp_mode in {"top", "passthrough_mtp", "conflict"}:
        out["speculative_config"] = _EI
    return out


def _scan_paren_call(text: str, start: int, max_len: int = 2048) -> str | None:
    depth, quote, esc, lim = 1, None, False, min(len(text), start + max_len)
    for i in range(start, lim):
        ch = text[i]
        if ch in "\r\n":
            return None
        if quote is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
        elif ch in {"'", '"'}:
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[start - len("SpeculativeConfig(") : i + 1]
    return None


def _extract_spec_configs(eng: str) -> list[str] | None:
    if len(ents := list(_SPEC_PFX.finditer(eng))) != 1:
        return None
    pos = ents[0].end()
    if eng.startswith("None", pos) and (
        pos + 4 == len(eng) or eng[pos + 4] in ", \t\r\n"
    ):
        return ["None"]
    if eng.startswith("SpeculativeConfig(", pos):
        call = _scan_paren_call(eng, pos + len("SpeculativeConfig("))
        return [call] if call is not None else None
    return None


def _find_angle_end(raw: str, start: int) -> int:
    n = len(raw)
    if start + 1 >= n or not (raw[start + 1].isalpha() or raw[start + 1] == "_"):
        return -1
    q, esc = None, False
    for j in range(start + 1, min(n, start + 258)):
        ch = raw[j]
        if ch in "\r\n":
            return -1
        if q is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == q:
                q = None
        elif ch in {"'", '"'}:
            q = ch
        elif ch == "<":
            return -1
        elif ch == ">":
            return j
    return -1


def _mask_angle_reprs(raw: str) -> str:
    out: list[str] = []
    i, n, quote, esc = 0, len(raw), None, False
    while i < n:
        ch = raw[i]
        if quote is not None:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
            i += 1
            continue
        if ch in {"'", '"'}:
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "<":
            end = _find_angle_end(raw, i)
            if end != -1:
                out.append(repr(_OPAQUE_REPR))
                i = end + 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_server_args(raw: str, keys: AbstractSet[str] = _SK_VALS) -> D:
    try:
        tree = _parse_ast(raw)
    except SyntaxError:
        tree = _parse_ast(_mask_angle_reprs(raw))
    body = tree.body
    if not isinstance(body, ast.Dict):
        raise ValueError
    with suppress(ValueError, TypeError):
        p = ast.literal_eval(tree)
        if not isinstance(p, dict):
            raise ValueError
        return {k: p[k] for k in keys if k in p and p[k] != _OPAQUE_REPR}
    out: D = {}
    for kn, vn in zip(body.keys, body.values, strict=True):
        if (
            isinstance(kn, ast.Constant)
            and isinstance(kn.value, str)
            and kn.value in keys
        ):
            with suppress(*_REC_EXCS):
                val = ast.literal_eval(vn)
                if val != _OPAQUE_REPR:
                    out[kn.value] = val
    return out


def _extract_brace_dict(text: str, open_pos: int) -> D | None:
    depth, quote, esc = 0, None, False
    lim = min(len(text), open_pos + 4096)
    for i in range(open_pos, lim):
        ch = text[i]
        if ch in "\r\n":
            return None
        if quote is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
            continue
        if ch in {"'", '"'}:
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                snippet = _mask_angle_reprs(text[open_pos : i + 1])
                with suppress(*_REC_EXCS):
                    val = ast.literal_eval(_parse_ast(snippet))
                    if isinstance(val, dict) and val:
                        return {
                            k: v for k, v in val.items() if v != _OPAQUE_REPR
                        } or None
                return None
    return None


def _extract_gen_overrides(
    eng_sel: str, rust_sel: str | None, srv_sel: str | None
) -> D | None:
    merged: D = {}
    if rust_sel is not None:
        with suppress(*_REC_EXCS):
            rp = strict_json_loads(rust_sel)
            if isinstance(rp, dict) and isinstance(
                og := rp.get("override_generation_config"), dict
            ):
                merged.update(og)
    if srv_sel is not None:
        with suppress(*_REC_EXCS):
            sp = _parse_server_args(srv_sel, keys={"override_generation_config"})
            if isinstance(og := sp.get("override_generation_config"), dict):
                merged.update(og)
    for m in _GEN_CFG_KEY.finditer(eng_sel):
        if parsed := _extract_brace_dict(eng_sel, m.end() - 1):
            merged.update(parsed)
    if not merged:
        return None
    scrubbed = _ci.scrub_public(merged, preserve_locations=True)
    return dict(scrubbed) if isinstance(scrubbed, Mapping) and scrubbed else None


def _extract_engine_facts(
    *,
    last_eng_idx: int,
    eng_sel: str,
    rust_sel: str | None,
    srv_sel: str | None,
    graphs: list[int],
    graph_metrics: dict[int, D],
    kv_toks: list[tuple[int, int]],
    max_concs: list[tuple[int, float]],
) -> D:
    """Assemble additive observed vLLM telemetry for the latest startup epoch."""
    facts: D = {}
    ep_kv = [tok for idx, tok in kv_toks if idx > last_eng_idx]
    if ep_kv:
        facts["kv_cache_tokens"] = ep_kv[-1]
    ep_conc = [c for idx, c in max_concs if idx > last_eng_idx]
    if ep_conc:
        facts["max_concurrency"] = ep_conc[-1]
    ep_graphs = [g for g in graphs if g > last_eng_idx and g in graph_metrics]
    if ep_graphs:
        facts["graph_capture"] = graph_metrics[ep_graphs[-1]]
    if gen_ov := _extract_gen_overrides(eng_sel, rust_sel, srv_sel):
        facts["generation_config_overrides"] = gen_ov
    return facts


def _parse_ast(expr):
    tree = ast.parse(expr, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 2048:
        raise ValueError
    return tree


def _engine_compilation(engine):
    if len(ents := list(re.finditer(r"(?:^|,\s*)compilation_config=", engine))) != 1:
        return None
    text = engine[ents[0].end() :]
    for _ in range(3):
        text = _COMP_ENUM.sub(
            lambda m: repr(m[2] if m[1] == "CUDAGraphMode" else "__opaque_enum__"), text
        )
    try:
        b, AC = _parse_ast(f"_record(compilation_config={text})").body, ast.Constant
        if not isinstance(b, ast.Call) or getattr(b.func, "id", None) != "_record":
            return None
        kws = [kw.value for kw in b.keywords if kw.arg == "compilation_config"]
        if len(kws) != 1 or not isinstance((d := kws[0]), ast.Dict):
            return None
        ks = d.keys
        if any(not isinstance(k, AC) or type(k.value) is not str for k in ks):
            return None
        if len({k.value for k in ks}) != len(ks):
            return None
        pairs = zip(ks, d.values, strict=True)
        out = {k.value: ast.literal_eval(v) for k, v in pairs if k.value in _COMP_KEYS}
        sz = out.get("cudagraph_capture_sizes")
        ok = isinstance(out.get("cudagraph_mode"), str) and isinstance(sz, list)
        if not ok or len(set(sz)) != len(sz):
            return None
        bad_s = any(type(s) is not int or not 1 <= s <= 2**31 - 1 for s in sz)
        return None if bad_s else out
    except _REC_EXCS:
        return None


def _comp_status(exp, eng, cap_ok):
    if (obs := _engine_compilation(eng)) is None:
        return "unknown"
    cs = "cudagraph_capture_sizes"
    sz_bad = cs in exp and sorted(exp[cs]) != sorted(obs[cs])
    if exp["cudagraph_mode"] != obs["cudagraph_mode"] or sz_bad:
        return "mismatched"
    if exp["cudagraph_mode"] != "NONE":
        eager = _PAT_EAGER.findall(eng)
        if eager == ["True"]:
            return "mismatched"
        if len(eager) != 1 or not obs[cs] or not cap_ok:
            return "unknown"
    return "matched"


def _spec_status(sp, eng):
    en = isinstance(sp, Mapping) and sp.get("enabled") is True
    ents = _extract_spec_configs(eng)
    if not ents or len(ents) != 1:
        return "unknown"
    if ents[0] == "None" or not en:
        return "matched" if ents[0] == "None" and not en else "mismatched"
    md, tk = _PAT_METH.findall(ents[0]), _PAT_TOKS.findall(ents[0])
    if len(md) != 1 or len(tk) != 1:
        return "unknown"
    ok_m = md[0] == "mtp" and int(tk[0]) == sp["num_draft_tokens"]
    return "matched" if ok_m else "mismatched"


def parse_startup(configuration: M, log_text: str) -> D:
    """Project reviewed startup facts without exposing opaque log values."""
    unk, bve = unsupported_configuration(configuration, {}), dict(_BVE0)
    res: D = dict(_SRES0, checks=[], unknown_fields=unk, backend_version_evidence=bve)
    srvs: list[tuple[int, str]] = []
    rusts: list[tuple[int, str]] = []
    engs: list[tuple[int, str, str]] = []
    cascades: list[int] = []
    graphs: list[int] = []
    graph_metrics: dict[int, D] = {}
    kv_toks: list[tuple[int, int]] = []
    max_concs: list[tuple[int, float]] = []
    for idx, ln in enumerate(
        _ANSI.sub("", r) for r in log_text.splitlines() if len(r) <= 65_536
    ):
        if m := _SERVER_REC.search(ln):
            srvs.append((idx, m.group(1)))
        if m := _RUST_REC.search(ln):
            rusts.append((idx, m.group(1)))
        if m := _ENGINE_REC.search(ln):
            engs.append((idx, m.group("configuration"), m.group("version")))
        if _CASCADE_REC.fullmatch(ln):
            cascades.append(idx)
        if gm := _GRAPH_REC.fullmatch(ln):
            graphs.append(idx)
            graph_metrics[idx] = {
                "duration_seconds": float(gm.group("secs")),
                "memory_gib": float(gm.group("gib")),
            }
        if km := _KV_TOKENS_REC.search(ln):
            raw_t = km.group("tokens").replace(",", "")
            if len(raw_t) <= 15:
                kv_toks.append((idx, int(raw_t)))
        if cm := _MAX_CONC_REC.search(ln):
            conc_v = float(cm.group("conc"))
            if isfinite(conc_v):
                max_concs.append((idx, conc_v))
    if engs:
        ver_sel = engs[-1][2]
        if len(ver_sel) <= 96 and _PAT_VER.fullmatch(ver_sel):
            bve.update(status="observed", version=ver_sel)
    if unk or len(log_text.encode("utf-8")) > 4_000_000:
        rsn = "runtime_probe_unsupported" if unk else "runtime_log_byte_limit"
        return res | {"reason": rsn}
    res["configuration_hash"] = _ci.configuration_digest(configuration)
    expected = _arguments(configuration.get("backend_parameters") or [])
    sr_rec: D = {"engine": len(engs), "server": len(srvs)}
    if rusts:
        sr_rec["rust_frontend"] = len(rusts)
    if len(engs) > 1 or len(srvs) > 1 or len(rusts) > 1:
        sr_rec["selected"] = "latest"
    res["startup_records"] = sr_rec
    if not engs:
        unrec = "LLM engine" in log_text and "with config:" in log_text
        miss = "format_unrecognized" if unrec else "record_missing"
        return res | {"reason": f"runtime_startup_{miss}"}
    last_eng_idx, eng_sel, _ = engs[-1]
    prev_eng_idx = engs[-2][0] if len(engs) > 1 else -1
    prev_graph_idx = max((g for g in graphs if g < last_eng_idx), default=-1)
    epoch_start = max(prev_eng_idx, prev_graph_idx)
    cap_ok = any(g > last_eng_idx for g in graphs)
    epoch_srvs = [(i, s) for i, s in srvs if epoch_start < i < last_eng_idx]
    if epoch_srvs:
        srv_idx, srv_sel = epoch_srvs[-1]
    elif len(engs) == 1 and len(srvs) == 1 and srvs[0][0] > epoch_start:
        srv_idx, srv_sel = srvs[0]
    else:
        srv_idx, srv_sel = -1, None
    epoch_rusts = [(i, r) for i, r in rusts if epoch_start < i < last_eng_idx]
    if epoch_rusts:
        rust_sel = epoch_rusts[-1][1]
    elif len(engs) == 1 and len(rusts) == 1 and rusts[0][0] > epoch_start:
        rust_sel = rusts[0][1]
    else:
        rust_sel = None
    if srv_sel is not None and srv_idx < last_eng_idx:
        cascade = any(c > srv_idx for c in cascades)
    else:
        cascade = any(c > epoch_start for c in cascades)
    rust_args: D = {}
    if rust_sel is not None:
        with suppress(*_REC_EXCS):
            rp = strict_json_loads(rust_sel)
            if isinstance(rp, dict):
                rust_args = {k: rp[k] for k in _SK_VALS if k in rp}
    server: D = dict(rust_args)
    if srv_sel is not None:
        with suppress(*_REC_EXCS):
            server.update(_parse_server_args(srv_sel))
    for opt, val in (
        (k, v)
        for k, v in expected.items()
        if k != "speculative-config" and _observable_option(k, v)
    ):
        if opt == "compilation-config":
            st = _comp_status(val, eng_sel, cap_ok)
        elif opt == "disable-cascade-attn":
            st = "matched" if cascade else "unknown"
        else:
            obs = server.get(_SK.get(opt))
            if opt in _EK:
                ek = re.escape(_EK[opt])
                pat = rf"(?:^|,\s*){ek}=(['\"]?)([A-Za-z0-9_.]+)\1(?=,|\s|$)"
                ms = [m.group(2) for m in re.finditer(pat, eng_sel)]
                rv = ms[0] if len(ms) == 1 else None
                b_v = {"True": True, "False": False}.get(rv)
                i_v = int(rv) if rv and rv.isdecimal() and len(rv) <= 10 else None
                obs = b_v if type(val) is bool else (i_v if type(val) is int else rv)
            f_m = type(val) is float and type(obs) in (int, float)
            same_t = type(obs) is type(val) and obs == val
            matched = float(obs) == val if f_m else same_t
            st = "unknown" if obs is None else ("matched" if matched else "mismatched")
        kw = _CASC_EX if opt == "disable-cascade-attn" and cascade else {}
        ck = {"field": opt, "status": st, "source": _opt_source(opt, val)} | kw
        res["checks"].append(ck)
    sp_mode, eff_sp, _ = _effective_spec_config(configuration)
    if sp_mode in {"top", "passthrough_mtp"}:
        sp_st = _spec_status(eff_sp, eng_sel)
        res["checks"].append(
            {"field": "speculative_config", "status": sp_st, "source": _EI}
        )
    elif sp_mode == "conflict":
        res["checks"].append(
            {"field": "speculative_config", "status": "unknown", "source": _EI}
        )
    facts = _extract_engine_facts(
        last_eng_idx=last_eng_idx,
        eng_sel=eng_sel,
        rust_sel=rust_sel,
        srv_sel=srv_sel,
        graphs=graphs,
        graph_metrics=graph_metrics,
        kv_toks=kv_toks,
        max_concs=max_concs,
    )
    if facts:
        res["engine_facts"] = facts
    chks = res["checks"]
    if not (sts := {c["status"] for c in chks}):
        return res | {"reason": "runtime_no_supported_checks"}
    st_f = "unknown" if "unknown" in sts else "matched"
    res["status"] = "mismatched" if "mismatched" in sts else st_f
    res["unknown_fields"] = [c["field"] for c in chks if c["status"] == "unknown"]
    return res


def instance_generation(instance: M) -> D:
    """Reject incomplete generation identity instead of manufacturing defaults."""
    is_m = isinstance(instance, Mapping)
    val = {k: instance.get(k) for k in _GF} if is_m else {}
    try:
        bad_id = any(type(val[k]) is not int or val[k] <= 0 for k in _GF[:3])
        bad_rc = type(val["restart_count"]) is not int or val["restart_count"] < 0
        dt = datetime.fromisoformat(val["created_at"].replace("Z", "+00:00"))
        if bad_id or bad_rc or dt.tzinfo is None:
            raise ValueError
    except (ValueError, TypeError, AttributeError, KeyError):
        m = "Instance generation is incomplete."
        d = {"reason": "instance_generation_unknown"}
        raise _er.UserActionRequiredError(m, details=d) from None
    return val


def sorted_generations(instances: L) -> L:
    """Return instance generation records ordered by ascending instance id."""
    return sorted([instance_generation(i) for i in instances], key=lambda i: i["id"])


VERIFIED_RUNTIME_STATUSES = frozenset({"matched", "generation_verified"})
_GEN_SCOPE = "configuration_and_instance_generation"
_GEN_SRC = "current_instance_generation"
_ERR_STATES = frozenset({"error", "failed", "unreachable"})


def _clean_ver(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    s = value.strip()
    if not s or len(s) > 96 or any(ord(c) < 32 or ord(c) == 127 for c in s):
        return None
    if "[REDACTED" in s or _ci.scrub_public(s, preserve_locations=True) != s:
        return None
    return s


def verified_runtime_status(configuration: M) -> str:
    """Return the passing verification status for the backend's scope."""
    scope = _inv.runtime_verification_scope(configuration.get("backend"))
    if scope == "explicit_vllm_backend_parameters_and_speculation":
        return "matched"
    if scope == _GEN_SCOPE:
        return "generation_verified"
    return "unverified"


def _non_vllm_unsupported(configuration: M, changes: M) -> list[str]:
    bad: set[str] = set()
    allowed = _ci.SNAPSHOT_CONFIGURATION_FIELDS
    for k, v in changes.items():
        if k not in allowed or (
            k in _ci.NEUTRAL_FIELDS and not _ci.neutral_value(k, v)
        ):
            bad.add(k)
    for k in _ci.NEUTRAL_FIELDS:
        if k in configuration and not _ci.neutral_value(k, configuration[k]):
            bad.add(k)
    if (
        "backend" in changes
        and _inv.canonicalize_backend_name(changes.get("backend")) is None
    ):
        bad.add("backend")
    raw_bk = changes.get("backend", configuration.get("backend"))
    if "backend_parameters" in configuration or "backend_parameters" in changes:
        bp = changes.get("backend_parameters", configuration.get("backend_parameters"))
        if not _ci.backend_parameters_replayable(bp, raw_bk):
            bad.add("backend_parameters")
    if "env" in configuration or "env" in changes:
        ev = changes.get("env", configuration.get("env"))
        if _ci.environment_issue(ev) is not None:
            bad.add("env")
    if "run_command" in configuration or "run_command" in changes:
        rc = changes.get("run_command", configuration.get("run_command"))
        ok_proj = "run_command" not in changes and _ci.is_projected_run_command(rc)
        if (
            rc not in (None, "")
            and not ok_proj
            and _ci.run_command_issue(rc) is not None
        ):
            bad.add("run_command")
    if "meta" in configuration or "meta" in changes:
        mt = changes.get("meta", configuration.get("meta"))
        if not _ci.metadata_replayable(mt):
            bad.add("meta")
    return sorted(bad)


def runtime_support(configuration: M, changes: M) -> list[str]:
    """Return fields unsupported by this backend's runtime verification scope."""
    bk = _inv.canonicalize_backend_name(configuration.get("backend"))
    if not bk:
        return ["backend"]
    if bk == "vllm":
        return unsupported_configuration(configuration, changes)
    return _non_vllm_unsupported(configuration, changes)


def unverified_runtime_fields(configuration: M) -> list[str]:
    """List environment and backend settings outside startup checks."""
    out = ["env." + k for k in sorted(configuration.get("env") or {})]
    if _inv.canonicalize_backend_name(configuration.get("backend")) == "vllm":
        uo = unobservable_options(configuration)
        out.extend("backend_parameters." + o for o in uo)
        if configuration.get("run_command"):
            out.append("run_command")
    else:
        if (bp := configuration.get("backend_parameters")) is not None:
            opts: list[str] = []
            if isinstance(bp, (list, tuple)) and all(isinstance(x, str) for x in bp):
                items = _ci.backend_parameter_items(bp)
                if items is not None:
                    opts = sorted({name for name, _ in items})
                else:
                    opts = sorted(
                        {
                            name
                            for x in bp
                            if x.startswith("--")
                            and len(x) > 2
                            and (name := re.split(r"[=\s]", x[2:], maxsplit=1)[0])
                        }
                    )
            if opts:
                out.extend("backend_parameters." + o for o in opts)
            elif bp:
                out.append("backend_parameters")
        sc = configuration.get("speculative_config")
        if sc and not (isinstance(sc, Mapping) and sc.get("enabled") is False):
            out.append("speculative_config")
        ec = configuration.get("extended_kv_cache")
        if ec and not (isinstance(ec, Mapping) and ec.get("enabled") is False):
            out.append("extended_kv_cache")
        if configuration.get("run_command"):
            out.append("run_command")
        if configuration.get("lora_list"):
            out.append("lora_list")
    if (
        isinstance(configuration.get("image_name"), str)
        and configuration["image_name"].strip()
    ):
        out.append("image_name")
    if configuration.get("cpu_offloading") is True:
        out.append("cpu_offloading")
    if configuration.get("distributed_inference_across_workers") is True:
        out.append("distributed_inference_across_workers")
    if configuration.get("distributable") is True:
        out.append("distributable")
    for sel_field in ("worker_selector", "gpu_selector", "gpu_type_selector"):
        if configuration.get(sel_field):
            out.append(sel_field)
    ps = configuration.get("placement_strategy")
    if isinstance(ps, str) and ps and ps != "spread":
        out.append("placement_strategy")
    ss = configuration.get("scaling_schedule")
    if isinstance(ss, Mapping) and ss.get("enabled") is True:
        out.append("scaling_schedule")
    if configuration.get("generic_proxy") is True:
        out.append("generic_proxy")
    if configuration.get("native_anthropic_api") is True:
        out.append("native_anthropic_api")
    return out


def parse_runtime_startup(configuration: M, log_text: str) -> D:
    """Parse backend-specific startup logs against a configuration projection."""
    if _inv.canonicalize_backend_name(configuration.get("backend")) == "vllm":
        return parse_startup(configuration, log_text)
    rs = dict(_SRES0, scope=None, checks=[], unknown_fields=["backend"])
    return rs | {"reason": "runtime_verification_unsupported"}


def runtime_binding(identity: M, revision: M) -> D:
    """Bind a runtime observation to its exact reviewed deployment and configuration."""
    out = {"version": 1, "identity": dict(identity)}
    return out | {"configuration_revision_hash": revision["hash"]}


def same_runtime_observation(before: M, after: M) -> bool:
    """Compare proven runtime state excluding rolling log observation timestamps."""
    for v in (before, after):
        if not isinstance(v, Mapping):
            return False
        ins = v.get("instances")
        if not isinstance(ins, list) or any(not isinstance(i, Mapping) for i in ins):
            return False

    def _strip(d):
        lo = "log_observation"
        ins = [{k: x for k, x in i.items() if k != lo} for i in d["instances"]]
        return ins, {k: v for k, v in d.items() if k != "instances"}

    return _strip(before) == _strip(after)


def runtime_evidence_matches(evidence: Any, *, identity: M, revision: M) -> bool:
    """Validate saved evidence coverage and association, not authenticity or freshness."""
    try:
        cfg = revision["configuration"]
        scope = _inv.runtime_verification_scope(cfg.get("backend"))
        is_vllm = scope == "explicit_vllm_backend_parameters_and_speculation"
        is_gen = scope == _GEN_SCOPE
        insts = evidence["instances"]
        rep = cfg["replicas"]
        rev_c = _ci.compare_configuration_revisions(revision, revision)["status"]
        bad_e = not isinstance(evidence, Mapping) or type(rep) is not int or rep <= 0
        if rev_c != "matched" or runtime_support(cfg, {}) or bad_e:
            return False
        if not (is_vllm or is_gen):
            return False
        exp_st = verified_runtime_status(cfg)
        hdr = (evidence.get("status"), evidence.get("scope"), evidence.get("binding"))
        if hdr != (exp_st, scope, runtime_binding(identity, revision)):
            return False
        if "unverified_runtime_fields" in evidence and evidence[
            "unverified_runtime_fields"
        ] != unverified_runtime_fields(cfg):
            return False
        if not isinstance(insts, list) or len(insts) != rep:
            return False
        seen: set[int] = set()
        if is_vllm:
            exp_src = expected_sources(cfg)
            if not exp_src:
                return False
            exp_g = (
                "matched",
                "current_instance_startup_logs",
                scope,
                [],
                revision["hash"],
            )
            for inst in insts:
                gen, chks = instance_generation(inst["generation"]), inst["checks"]
                bad_id = gen["model_id"] != identity["model_id"] or gen["id"] in seen
                ok_h = isinstance(chks, list) and not bad_id
                if not ok_h or tuple(inst.get(k) for k in _EGF) != exp_g:
                    return False
                obs = {}
                for c in chks:
                    if c.get("status") != "matched":
                        continue
                    rbb = c.get("effect") == "reset_by_backend"
                    eff_ok = rbb and c.get("effective_value") is False
                    if c["field"] == "disable-cascade-attn" and not eff_ok:
                        continue
                    obs[c["field"]] = c.get("source")
                if len(obs) != len(chks) or obs != exp_src:
                    return False
                seen.add(gen["id"])
            return True
        exp_g = ("generation_verified", _GEN_SRC, scope, [], revision["hash"])
        cfg_bv, obs_vers = _clean_ver(cfg.get("backend_version")), set()
        for inst in insts:
            gen, chks = instance_generation(inst["generation"]), inst["checks"]
            bad_id = gen["model_id"] != identity["model_id"] or gen["id"] in seen
            ok_h = isinstance(chks, list) and bool(chks) and not bad_id
            if not ok_h or tuple(inst.get(k) for k in _EGF) != exp_g:
                return False
            if any(
                not isinstance(c, Mapping) or c.get("status") != "generation_verified"
                for c in chks
            ):
                return False
            flds = {c.get("field") for c in chks}
            if not {"instance_state", "instance_generation"} <= flds:
                return False
            bve = inst.get("backend_version_evidence")
            if isinstance(bve, Mapping):
                if bve.get("status") == "mismatched":
                    return False
                if bve.get("status") == "observed" and (
                    bv := _clean_ver(bve.get("version"))
                ):
                    if cfg_bv is not None and bv != cfg_bv:
                        return False
                    obs_vers.add(bv)
            seen.add(gen["id"])
        return len(obs_vers) <= 1
    except (KeyError, TypeError, ValueError, AttributeError, _er.CLIError):
        return False


def _obs_blocked(reason, *, rollout=False, **details):
    who = "Instance rollout" if rollout else "Runtime observation"
    act = "no additional deletion" if rollout else "no deployment mutation"
    msg = f"{who} cannot establish the required evidence; {act} was sent."
    raise _er.UserActionRequiredError(msg, details={"reason": reason, **details})


def list_route_targets(adapter: Any, model_id: int) -> L:
    """List normalized route targets bound to a single model id."""
    kw = {"resource_name": "route targets", "params": {"model_id": model_id}}
    items = adapter.list_items_json("model_route_targets", **kw, paginate=True)
    tks = ("id", "route_id", "model_id", "weight", "fallback_status_codes")
    tgts = [{k: i.get(k) for k in tks} for i in items if i.get("model_id") == model_id]
    bad = any(type(i["id"]) is not int or type(i["route_id"]) is not int for i in tgts)
    if not tgts or bad:
        _obs_blocked("rollout_route_evidence_incomplete")
    return sorted(tgts, key=lambda i: i["id"])


def healthy_instances(instances: L, replicas: int) -> bool:
    """Return True when every expected replica exists, is running, and is not stale."""
    ins = instances
    return len(ins) == replicas and all(
        i.get("state") == "running" and i.get("stale") is not True for i in ins
    )


def runtime_budget(deadline: float | None) -> float:
    """Return bounded remaining seconds for one runtime observation read."""
    rem = 30.0 if deadline is None else min(30.0, deadline - time.monotonic())
    if rem <= 0:
        _obs_blocked("runtime_observation_deadline", status="unknown")
    return rem


def observe_within_budget(dl, op):
    """Execute one read operation within the bounded runtime observation budget."""
    try:
        return bounded_read(runtime_budget(dl), op)
    except ReadDeadlineExpired:
        _obs_blocked("runtime_observation_timeout", status="unknown")


_ob = observe_within_budget


def _check_obs_env(
    adapter: Any, ident: M, *, rollout: bool = False
) -> tuple[D, str | None]:
    conn = adapter.connection_identity()
    org = conn.get("requested_organization_id")
    exp_org = ident.get("requested_organization_id", ident.get("organization_id"))
    if conn["server_url"] != ident["server_url"] or org not in (None, exp_org):
        _obs_blocked("rollout_environment_mismatch", rollout=rollout)
    return conn, org


def _check_obs_revision(
    adapter: Any,
    model: M,
    sr: M,
    *,
    rollout: bool = False,
    allow_unverified: bool = False,
    comparison_out: D | None = None,
) -> None:
    sch = None
    if sr.get("schema_evidence"):
        sch = _ci.read_configuration_schema(adapter, force=True)
    crev = _ci.configuration_revision(model, schema=sch)
    comp = _ci.compare_configuration_revisions(sr, crev, allow_runtime_meta_sync=True)
    if comparison_out is not None:
        comparison_out.clear()
        comparison_out.update(comp)
    allow_u = allow_unverified and not rollout
    if comp["status"] == "mismatched" or (comp["status"] != "matched" and not allow_u):
        _obs_blocked("rollout_configuration_drift", rollout=rollout, comparison=comp)


def _list_obs_instances(adapter: Any, mid: int, *, rollout: bool = False) -> L:
    kw_m = {"resource_name": "model instances", "params": {"model_id": mid}}
    raw_ins = adapter.list_items_json("model_instances", **kw_m, paginate=True)
    insts = [i for i in raw_ins if i.get("model_id") == mid]
    if len(insts) > 256 or len({i.get("id") for i in insts}) != len(insts):
        _obs_blocked("rollout_instance_set_invalid", rollout=rollout)
    return insts


def observe_target(
    adapter: Any,
    spec: M,
    *,
    rollout: bool = False,
    allow_unverified: bool = False,
    comparison_out: D | None = None,
) -> tuple[D, L]:
    """Observe one already-resolved deployment identity and configuration."""
    ident = spec["identity"]
    conn, org = _check_obs_env(adapter, ident, rollout=rollout)
    mid = ident["model_id"]
    kw = {"model_id": mid, "route_id": ident["route_id"]}
    kw |= {"server_url": conn["server_url"], "organization_id": org}
    odi = _di.observe_deployment_identity
    model, obs_id = odi(adapter, require_unique_target=True, **kw)
    if model.get("id") != mid or _di.identity_mismatches(ident, obs_id):
        _obs_blocked("rollout_identity_drift", rollout=rollout)
    _check_obs_revision(
        adapter,
        model,
        spec["configuration_revision"],
        rollout=rollout,
        allow_unverified=allow_unverified and not rollout,
        comparison_out=comparison_out,
    )
    tgts = list_route_targets(adapter, mid)
    if spec.get("affected_targets") is not None and tgts != spec["affected_targets"]:
        _obs_blocked("rollout_route_membership_drift", rollout=rollout)
    ra = "rollout_route_attribution_unknown"
    _di.require_route_attribution(adapter, ident, reason=ra)
    return model, _list_obs_instances(adapter, mid, rollout=rollout)


def _observe_unrouted_target(
    adapter: Any,
    spec: M,
    *,
    allow_unverified: bool = False,
    comparison_out: D | None = None,
) -> tuple[D, L]:
    """Observe one unrouted model and check environment, identity, and revision."""
    ident = spec["identity"]
    _check_obs_env(adapter, ident)
    mid = ident["model_id"]
    model = adapter.get_item_json("models", mid, resource_name="model")
    bad_c = (
        ident.get("cluster_id") is not None
        and model.get("cluster_id") != ident["cluster_id"]
    )
    bad_n = (
        ident.get("model_name") is not None and model.get("name") != ident["model_name"]
    )
    if model.get("id") != mid or bad_c or bad_n:
        _obs_blocked("rollout_identity_drift")
    _check_obs_revision(
        adapter,
        model,
        spec["configuration_revision"],
        allow_unverified=allow_unverified,
        comparison_out=comparison_out,
    )
    return model, _list_obs_instances(adapter, mid)


def _should_expand_tail(res: D) -> bool:
    if res.get("status") != "unknown":
        return False
    rsn = res.get("reason")
    return rsn == "runtime_startup_record_missing" or (
        rsn is None and bool(res.get("unknown_fields"))
    )


def _extract_instance_backend_version_evidence(
    inst: M, configuration: M
) -> tuple[D, D | None, str | None]:
    raw_bv = _clean_ver(inst.get("backend_version"))
    raw_api = _clean_ver(inst.get("api_detected_backend_version"))
    cfg_bv = _clean_ver(configuration.get("backend_version"))
    if raw_bv and raw_api and raw_bv != raw_api:
        bve: D = {
            "status": "mismatched",
            "source": "instance_metadata",
            "version": None,
            "build_identity": "unknown",
        }
        chk = {
            "field": "backend_version",
            "status": "mismatched",
            "source": "instance_metadata",
        }
        return bve, chk, "runtime_backend_version_mismatch"
    obs_ver = raw_api or raw_bv
    if obs_ver is not None:
        src = (
            "instance.api_detected_backend_version"
            if raw_api
            else "instance.backend_version"
        )
        if cfg_bv is not None and obs_ver != cfg_bv:
            bve = {
                "status": "mismatched",
                "source": src,
                "version": obs_ver,
                "build_identity": "unknown",
            }
            chk = {"field": "backend_version", "status": "mismatched", "source": src}
            return bve, chk, "runtime_backend_version_mismatch"
        bve = {
            "status": "observed",
            "source": src,
            "version": obs_ver,
            "build_identity": "unknown",
        }
        chk = {
            "field": "backend_version",
            "status": "generation_verified",
            "source": src,
        }
        return bve, chk, None
    bve = {
        "status": "unknown",
        "source": "instance_metadata",
        "version": None,
        "build_identity": "unknown",
    }
    return bve, None, None


def _non_vllm_instance_evidence(inst: M, configuration: M) -> D:
    cfg_bk = _inv.canonicalize_backend_name(configuration.get("backend"))
    inst_bk = _inv.canonicalize_backend_name(inst.get("backend"))
    bk_conflict = inst_bk is not None and cfg_bk is not None and inst_bk != cfg_bk
    bk_missing = cfg_bk is not None and inst_bk is None
    stale = inst.get("stale") is True
    state = inst.get("state")
    running_ok = state == "running" and not stale
    if running_ok:
        state_st = "generation_verified"
    elif state in _ERR_STATES:
        state_st = "mismatched"
    else:
        state_st = "unknown"
    bve, bv_chk, bv_reason = _extract_instance_backend_version_evidence(
        inst, configuration
    )
    cfg_bv = configuration.get("backend_version")
    bv_missing = (
        isinstance(cfg_bv, str)
        and bool(cfg_bv.strip())
        and bve.get("version") is None
        and bv_reason is None
    )
    if bk_conflict or bv_reason is not None or stale or state in _ERR_STATES:
        gen_st = "mismatched"
    elif not running_ok or bk_missing or bv_missing:
        gen_st = "unknown"
    else:
        gen_st = "generation_verified"
    checks: L = [
        {"field": "instance_state", "status": state_st, "source": _GEN_SRC},
        {
            "field": "instance_generation",
            "status": gen_st,
            "source": _GEN_SRC,
        },
    ]
    if bv_chk is not None:
        checks.append(bv_chk)
    status = "generation_verified"
    reason: str | None = None
    unknown_fields: list[str] = []
    if bk_conflict:
        status, reason = "mismatched", "runtime_backend_mismatch"
    elif bv_reason is not None:
        status, reason = "mismatched", bv_reason
    elif state_st == "mismatched":
        status, reason = "mismatched", "runtime_instance_unhealthy"
    elif not running_ok:
        status = "unknown"
        reason = "runtime_instance_stale" if stale else "runtime_generation_unverified"
        unknown_fields.append("instance_state")
    elif bk_missing or bv_missing:
        status = "unknown"
        reason = "runtime_generation_unverified"
    if bk_missing:
        unknown_fields.append("backend")
    if bv_missing:
        unknown_fields.append("backend_version")
    res: D = {
        "status": status,
        "source": _GEN_SRC,
        "scope": _inv.runtime_verification_scope(configuration.get("backend")),
        "checks": checks,
        "unknown_fields": unknown_fields,
        "configuration_hash": _ci.configuration_digest(configuration),
        "backend_version_evidence": bve,
    }
    if reason is not None:
        res["reason"] = reason
    return res


def validate_instance_evidence_consistency(evidence_items: L) -> None:
    """Reject contradictory backend versions across observed runtime instances."""
    vers: set[str] = set()
    for item in evidence_items:
        bve = item.get("backend_version_evidence")
        if not isinstance(bve, Mapping):
            continue
        if bve.get("status") == "mismatched":
            _obs_blocked(
                "runtime_backend_version_mismatch",
                status="mismatched",
                evidence=dict(bve),
            )
        if bve.get("status") == "observed" and isinstance(v := bve.get("version"), str):
            vers.add(v)
    if len(vers) > 1:
        _obs_blocked(
            "runtime_backend_version_mismatch",
            status="mismatched",
            versions=sorted(vers),
        )


def _rd_supports_head(rd: Any) -> bool:
    try:
        params = inspect.signature(rd).parameters.values()
    except (ValueError, TypeError):
        return False
    return {"offset", "limit"} <= {p.name for p in params}


def _decode_log_payload(got: Any) -> tuple[bytes, str]:
    if isinstance(got, bytes):
        return got, got.decode("utf-8", errors="replace")
    if isinstance(got, str):
        return got.encode("utf-8"), got
    raise TypeError("Runtime log payload must be bytes or str.")


def _adopt_head_startup_result(tail_res: D, head_res: D) -> D:
    if head_res["status"] in {"matched", "mismatched"}:
        return head_res
    tail_missing = tail_res.get("reason") in {
        "runtime_startup_record_missing",
        "runtime_log_byte_limit",
    }
    if tail_missing and head_res.get("startup_records", {}).get("engine", 0) > 0:
        return head_res
    return tail_res


def read_runtime_evidence(
    adapter, configuration, instances, *, deadline=None, allow_unverified=False
):
    """Collect bounded current-container runtime and generation checks."""
    ev, rb = [], getattr(adapter, "read_runtime_logs_bytes", None)
    rd = rb if callable(rb) else adapter.read_runtime_logs
    scope = _inv.runtime_verification_scope(configuration.get("backend"))
    is_vllm = scope == "explicit_vllm_backend_parameters_and_speculation"
    head_supported = _rd_supports_head(rd)
    tails = (2000, 10_000, 50_000) if is_vllm else (2000,)
    for inst in sorted(instances, key=lambda i: i["id"]):
        gen, iid = instance_generation(inst), inst["id"]
        if (inst.get("distributed_servers") or {}).get("subordinate_workers"):
            m_d = "distributed_runtime_verification_unsupported"
            if not allow_unverified:
                _obs_blocked(m_d, status="unknown")
            res = dict(
                _SRES0,
                scope=scope,
                checks=[],
                unknown_fields=["distributed_servers"],
                reason=m_d,
            )
            ev.append({"generation": gen, **res})
            continue
        log_dl = time.monotonic() + min(30.0, runtime_budget(deadline))
        rem_b, wins, reqs = _LOG_MAX_BYTES, [], 0
        head_reserve = _HEAD_MAX_BYTES if (is_vllm and head_supported) else 0
        tail_exhausted_same = False
        res = None
        for idx, tail in enumerate(tails):
            tail_cap = (
                rem_b
                if idx == 0
                else (rem_b - head_reserve if rem_b > head_reserve else rem_b)
            )
            reqs += 1
            try:
                got = _ob(
                    log_dl,
                    lambda x=iid, t=tail, b=tail_cap: rd(x, tail=t, max_bytes=b),
                )
            except _er.APIError as exc:
                if exc.details.get("reason") != "runtime_log_byte_limit":
                    raise
                rem_b = max(0, rem_b - tail_cap)
                if is_vllm:
                    res = parse_runtime_startup(configuration, "") | {
                        "reason": "runtime_log_byte_limit"
                    }
                else:
                    res = _non_vllm_instance_evidence(inst, configuration) | {
                        "status": "unknown",
                        "reason": "runtime_log_byte_limit",
                    }
                break
            raw, logs = _decode_log_payload(got)
            rem_b = max(0, rem_b - len(raw))
            hx = hashlib.sha256(raw).hexdigest()
            wins.append({"tail": tail, "bytes": len(raw), "sha256": hx})
            if not is_vllm:
                res = _non_vllm_instance_evidence(inst, configuration)
                break
            res = parse_runtime_startup(configuration, logs)
            if not _should_expand_tail(res):
                break
            if idx > 0 and hx == wins[-2]["sha256"]:
                tail_exhausted_same = True
                break
            if idx < 2 and (rem_b - head_reserve) <= len(raw):
                res["reason"] = "runtime_log_byte_limit"
                break
        if (
            is_vllm
            and head_supported
            and not tail_exhausted_same
            and res is not None
            and res["status"] == "unknown"
            and (
                _should_expand_tail(res)
                or res.get("reason") == "runtime_log_byte_limit"
            )
            and (head_cap := min(rem_b, _HEAD_MAX_BYTES)) >= 1
        ):
            reqs += 1
            try:
                h_got = _ob(
                    log_dl,
                    lambda x=iid, b=head_cap: rd(
                        x, offset=0, limit=_HEAD_LIMIT, max_bytes=b
                    ),
                )
            except _er.APIError as exc:
                rsn = exc.details.get("reason")
                compat_req = (
                    rsn == "runtime_log_request_failed"
                    and exc.details.get("status_code") in _HEAD_COMPAT_HTTP_STATUSES
                )
                if (
                    rsn
                    not in {
                        "runtime_log_byte_limit",
                        "runtime_log_encoding_unsupported",
                    }
                    and not compat_req
                ):
                    raise
                h_got = None
            if h_got is not None:
                h_raw, h_logs = _decode_log_payload(h_got)
                h_hx = hashlib.sha256(h_raw).hexdigest()
                wins.append(
                    {
                        "offset": 0,
                        "limit": _HEAD_LIMIT,
                        "bytes": len(h_raw),
                        "sha256": h_hx,
                    }
                )
                h_res = parse_runtime_startup(configuration, h_logs)
                res = _adopt_head_startup_result(res, h_res)
        assert res is not None
        lo = {"windows": wins, "requests": reqs, "current_container_only": True}
        lo |= {"observed_at": datetime.now(UTC).isoformat(), "limit": _LOG_LIMIT}
        res["log_observation"] = lo
        if res["status"] not in VERIFIED_RUNTIME_STATUSES and not (
            allow_unverified and res["status"] != "mismatched"
        ):
            ec = {"status": res["status"], "evidence": res, "instance_id": iid}
            _obs_blocked("runtime_configuration_" + res["status"], **ec)
        ev.append({"generation": gen, **res})
    return ev


def build_runtime_result(ev, identity, revision, repl, extra=None):
    """Assemble the attributed runtime evidence payload for a verified or unverified run."""
    cfg = revision["configuration"]
    out = {
        "status": verified_runtime_status(cfg),
        "instances": ev,
        "instance_replacement": repl,
    }
    out |= {"binding": runtime_binding(identity, revision)}
    out |= {"scope": _inv.runtime_verification_scope(cfg.get("backend"))}
    out |= {"unverified_runtime_fields": unverified_runtime_fields(cfg)}
    return out | (extra or {})


_runtime_result = build_runtime_result


def observe_current_runtime(
    client, *, identity, revision, deadline=None, allow_unverified=False
):
    """Read current activation evidence without inventing a plan or apply receipt."""
    self_comp = _ci.compare_configuration_revisions(revision, revision)
    if not allow_unverified and self_comp["status"] != "matched":
        _obs_blocked("runtime_starting_configuration_unknown", status="unknown")
    unsup = runtime_support(revision["configuration"], {})
    if unsup and not allow_unverified:
        _obs_blocked("runtime_verification_unsupported", status="unknown", fields=unsup)
    adapter = adapt_client(client)
    spec = {"identity": identity, "configuration_revision": revision}
    rev_state: D = {}
    rev_unk_fields: list[str] = list(
        self_comp.get("fields") or () if self_comp["status"] != "matched" else ()
    )
    if self_comp["status"] != "matched":
        rev_state["unknown"] = True

    def _obs_once() -> tuple[D, L]:
        comp: D = {}
        if identity.get("route_id") is not None:
            res_o = observe_target(
                adapter, spec, allow_unverified=allow_unverified, comparison_out=comp
            )
        else:
            res_o = _observe_unrouted_target(
                adapter, spec, allow_unverified=allow_unverified, comparison_out=comp
            )
        if comp.get("status") != "matched":
            rev_state["unknown"] = True
            for f in comp.get("fields") or ():
                if f not in rev_unk_fields:
                    rev_unk_fields.append(f)
        return res_o

    def _model_unhealthy(m: M) -> bool:
        return m.get("stale") is True or m.get("state") in {
            "error",
            "failed",
            "unreachable",
            "stopped",
        }

    model, insts = _ob(deadline, _obs_once)
    rep = model.get("replicas")
    if (
        _model_unhealthy(model)
        or type(rep) is not int
        or rep <= 0
        or not healthy_instances(insts, rep)
    ):
        _obs_blocked("runtime_generation_unverified", status="unknown")
    gens, cfg = sorted_generations(insts), revision["configuration"]
    ev = read_runtime_evidence(
        adapter, cfg, insts, deadline=deadline, allow_unverified=allow_unverified
    )
    validate_instance_evidence_consistency(ev)
    fin_m, fin = _ob(deadline, _obs_once)
    if (
        _model_unhealthy(fin_m)
        or not healthy_instances(fin, rep)
        or gens != sorted_generations(fin)
    ):
        _obs_blocked("runtime_generation_changed", status="unknown")
    rev_unk, ok_st = bool(rev_state.get("unknown")), verified_runtime_status(cfg)
    bad_inst = next((i for i in ev if i.get("status") != ok_st), None)
    if (
        unsup
        or rev_unk
        or bad_inst is not None
        or ok_st not in VERIFIED_RUNTIME_STATUSES
    ):
        rsn = (
            "runtime_verification_unsupported"
            if unsup
            else (
                bad_inst.get("reason")
                if bad_inst is not None and bad_inst.get("reason")
                else (
                    "runtime_starting_configuration_unknown"
                    if rev_unk
                    else "runtime_probe_unverified"
                )
            )
        )
        ex = {"status": "unverified", "reason": rsn}
        if unsup:
            ex["unsupported_fields"] = unsup
        if rev_unk_fields:
            ex["unknown_configuration_fields"] = sorted(set(rev_unk_fields))
        return build_runtime_result(ev, identity, revision, "not_required", ex)
    return build_runtime_result(ev, identity, revision, "not_required")
