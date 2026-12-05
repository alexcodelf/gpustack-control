"""Runtime log analysis, vLLM startup evidence, and current runtime observation."""

from __future__ import annotations

import ast
import hashlib
import re
import time
from collections.abc import Mapping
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
_SC_S = r"\b(?:download(?:ing|ed|s)?|huggingface(?:_hub)?|hf_hub(?:_download)?|modelscope|snapshot_download|model[- ](?:source|files?|weights?))\b"
_DL_S = r"\b(?:failed|unable|could not)\b.{0,80}\bdownload\b|\bdownload\b.{0,80}\b(?:failed|failure|error)\b"
_SRC_CTX = _rx(_SC_S)
_NF_CTX = _rx(r"\bmodel[- ](?:files?|path)\b", r"\b(?:repository|repo|revision)\b")
_SRC_FALLBACK, _DL_FAIL = _rx(r"\bTrying workers\b"), _rx(_DL_S)

_RAW_RULES = r"""scheduler_no_suitable_workers|high|	\bno suitable workers?\b ;; \bmatched\s+0/[1-9]\d*\s+workers?\s+by\s+ready\s+status\b	Inspect ready-worker GPU availability before taking another write action. ;; Stop a selected running model only with explicit confirmation, then generate a fresh deployment plan. ;; Restore any stopped model with its previous replica count after this deployment no longer needs the released capacity.
runner_image_pull_failed|high|	\bfailed to pull\b.{0,120}\b(runner|image)\b ;; \b(runner|image)\b.{0,120}\b(pull|download|fetch)\b.{0,80}\b(fail|error|denied|refused|timeout) ;; \bpull access denied\b	Check the worker registry, proxy, DNS, and credentials for the Runner image. ;; Pre-pull the exact Runner image on the worker before starting another deployment.
runtime_bind_address_unavailable|high|	cannot assign requested address ;; \[errno\s*99\] ;; bind(?:ing)?[^\n]{0,100}requested address	Check the worker advertised address and the Runner container network namespace. ;; Verify that the runtime bind address exists on the worker and is reachable from GPUStack.
distributed_store_unreachable|high|	\btcpstore\b.{0,120}\b(fail|error|refused|unreachable|timeout|cannot|unable) ;; \bfailed to connect\b.{0,120}\b(store|rendezvous|master_addr|172\.\d+\.) ;; \brendezvous\b.{0,120}\b(fail|error|refused|unreachable|timeout) ;; \b(master_addr|c10d)\b.{0,120}\b(fail|error|refused|unreachable|timeout)	Check worker-to-worker connectivity and the distributed runtime advertised address. ;; Verify the TCPStore or rendezvous port is reachable inside the GPUStack worker network.
runtime_label_invalid|high|	\binvalid label value\b ;; \blabel value\b.{0,100}\b(?:63 characters|must contain|length)\b	Generate a new plan so the CLI can produce a valid base model name. ;; Do not retry the existing failed deployment without changing its plan.
model_source_auth_failed|high|	\b(?:http|status|status_code|response|code|error)[^\n]{0,40}\b(?:401|403)\b ;; \b(?:401|403)\b[^\n]{0,80}\b(?:unauthori[sz]ed|forbidden|denied|authentication|token)\b ;; \bunauthori[sz]ed\b ;; \bforbidden\b ;; \bgated (repo|repository|model)\b ;; \btoken\b.{0,80}\b(missing|required|invalid|expired)\b ;; \b(requires|need).{0,80}\bauthentication\b ;; \bnot authorized\b	Verify the Hugging Face or ModelScope token configured for the deployment. ;; For gated models, confirm access terms before retrying deployment intentionally.
model_source_not_found|medium|	\b404\b.{0,80}\bnot found\b ;; \b(repository|repo|model)\b.{0,80}\bnot found\b ;; \bdoes not exist\b ;; \brevision\b.{0,80}\bnot found\b	Verify the model id, namespace, revision, and filename or path in the deployment plan. ;; Generate a new plan with the corrected model source before applying again.
download_network_failed|medium|	\btimed out\b ;; \b(?:(?:Connect|Read|Write|Pool)Timeout(?:Error)?|TimeoutError|ConnectionError|ConnectError|ReadError|WriteError|ProxyError|SSLError)\b ;; \bconnection reset\b ;; \bconnection refused\b ;; \bnetwork is unreachable\b ;; \btemporary failure in name resolution\b ;; \b(dns|tls|ssl|proxy)\b.{0,80}\b(error|failed|failure)\b ;; \b(httpx|httpcore)\b.{0,80}\b(error|failed|failure)\b	Check worker network, DNS, proxy, and TLS access to the model source. ;; Retry write operations only as an intentional new action after the network issue is resolved.
host_ram_exhausted|high|	\b(?:DefaultCPUAllocator|CPUAllocator|CPU allocator)\b.{0,120}\b(?:not enough memory|out of memory|can't allocate|cannot allocate)\b ;; \b(?:host|system|cpu)\s+(?:ram|memory)\b.{0,80}\b(?:insufficient|not enough|exhausted|out of memory)\b ;; \binsufficient\s+(?:host|system|cpu)\s+(?:ram|memory)\b	Inspect host RAM availability and the container memory limit on the selected worker. ;; Read worker logs to identify the allocation that failed before changing deployment settings.
insufficient_vram|high|	\b(?:cuda|npu|gpu|device|hbm)\b.{0,80}\b(?:out[ -]?of[ -]?memory|oom|not enough memory|memory exhausted)\b ;; \bnot enough (?:gpu|npu|device) memory\b ;; \binsufficient (?:vram|gpu memory|npu memory|device memory)\b ;; \b(?:vram|hbm)\b.{0,80}\b(insufficient|not enough|exhausted)\b ;; \bcurrent available gpu only has\b.{0,120}\b(vram|gpu memory)\b	Inspect GPU memory availability before retrying. ;; Use a smaller model, lower replicas, a lighter quantization, or a larger GPU.
memory_pressure_unknown|low|	\bout[ -]?of[ -]?memory\b ;; \boom\b ;; \bnot enough memory\b ;; \binsufficient memory\b	Inspect both host RAM limits and device memory on the selected worker. ;; Collect allocator or device details before attributing this failure to GPU memory.
runtime_hardware_incompatible|high|	\bcustomize_dtype is not supported by the current soc version\b ;; \b(?:dtype|kernel|operator)\b.{0,100}\bnot supported\b.{0,80}\b(?:soc|hardware|device)\b	Check the reported dtype or operator against the worker hardware and runtime library versions. ;; Record the engine image and build identity before selecting a compatible configuration.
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
_LOG_LIMIT = "At most two windows and 2000000 bytes total per instance; missing records remain unknown."
_BVE0 = {"status": "unknown", "source": f"{_EI}.version"}
_BVE0 |= {"version": None, "build_identity": "unknown"}
_SRES0 = {"status": "unknown", "source": "current_instance_startup_logs"}
_SRES0["scope"] = "explicit_vllm_backend_parameters_and_speculation"
_MC = {"host_ram_exhausted", "insufficient_vram"}
_MEM_PATS = tuple(p for r in _RULES if r.code in _MC for p in r.patterns)
_INSUF_ACTIONS = _PACK[14].split("||")
_CASC_EX = {"effect": "reset_by_backend", "effective_value": False}
_AC0 = {"compilation-config": strict_json_loads, "gpu-memory-utilization": float}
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
    if not _hit(rule.patterns, text):
        return False
    if (rc := rule.code) not in {"download_network_failed", "model_source_not_found"}:
        return True
    if rc == "model_source_not_found" and _hit(_SRC_FALLBACK, text):
        return False
    nf = rc == "model_source_not_found" and _hit(_NF_CTX, text)
    sm, st = str(inst.get("state_message") or ""), str(inst.get("state") or "").lower()
    return st == "downloading" or nf or _hit(_SRC_CTX, text) or _hit(_DL_FAIL, sm)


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
_S_TAIL = r"\[(?:api_utils|utils|api_server)\.py:\d+\]\s+non-default args: (\{.*\})\s*$"
_E_TAIL = r"\[(?:core|llm_engine)\.py:\d+\]\s+Initializing a V[01] LLM engine \((?P<version>[^\r\n]+)\) with config: (?P<configuration>.*)$"
_C_TAIL = r"\[platform\.py:\d+\]\s+GPU-specific parameter is not supported on Ascend\. parameter=disable_cascade_attn, value=True, action: resetting to False\.\s*$"
_G_TAIL = r"\[[a-z][a-z0-9_]*_model_runner\.py:\d+\]\s+Graph capturing finished in [0-9]+(?:\.[0-9]+)? secs, took [0-9]+(?:\.[0-9]+)? GiB\s*$"
_SERVER_REC, _ENGINE_REC = re.compile(_LP + _S_TAIL), re.compile(_LP + _E_TAIL)
_CASCADE_REC = re.compile(_LP.replace("INFO", "WARNING") + _C_TAIL)
_GRAPH_REC, _ANSI = re.compile(_LP + _G_TAIL), re.compile(r"\x1b\[[0-9;]*m")
_COMP_ENUM = re.compile(r"<([A-Za-z_][A-Za-z0-9_.]*)\.([A-Z_]+): [^<>]*>")
_PAT_EAGER = re.compile(r"(?:^|,\s*)enforce_eager=(True|False)(?=,|\s|$)")
_SPEC_S = r"(?:^|,\s*)speculative_config=(None|SpeculativeConfig\([^\r\n)]{1,2048}\))"
_PAT_SPEC = re.compile(_SPEC_S)
_PAT_METH = re.compile(r"(?:\(|,\s*)method=['\"]([a-z0-9_]+)['\"]")
_PAT_TOKS = re.compile(r"(?:\(|,\s*)num_spec_tokens=([0-9]{1,3})(?=,|\))")
_PAT_VER = re.compile(r"v?[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.+-]+)?")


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
        if bad_c or val.get("cudagraph_mode") not in ("NONE", "FULL_DECODE_ONLY"):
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


def unobservable_options(configuration: M) -> list[str]:
    """Name backend options that startup evidence cannot confirm."""
    args = _arguments(configuration.get("backend_parameters") or [])
    return sorted({o for o, v in args.items() if not _observable_option(o, v)})


def _opt_source(opt, val):
    if opt == "compilation-config":
        return _EI if val["cudagraph_mode"] == "NONE" else f"{_EI}_and_graph_capture"
    if opt == "disable-cascade-attn":
        return "ascend_platform_option_override"
    return _EI if opt in _EK else "server_parsed_startup_arguments"


def expected_sources(configuration: M) -> dict[str, str]:
    """Map observable configuration fields to their expected log evidence source."""
    args = _arguments(configuration.get("backend_parameters") or [])
    out = {f: _opt_source(f, v) for f, v in args.items() if _observable_option(f, v)}
    if "speculative_config" in configuration:
        out["speculative_config"] = _EI
    return out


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
    ents = _PAT_SPEC.findall(eng)
    if len(ents) != 1:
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
    if unk or len(log_text.encode("utf-8")) > 2_000_000:
        rsn = "runtime_probe_unsupported" if unk else "runtime_log_byte_limit"
        return res | {"reason": rsn}
    res["configuration_hash"] = _ci.configuration_digest(configuration)
    expected = _arguments(configuration.get("backend_parameters") or [])
    srvs, engs, vers, cascade, cap_ok = [], [], [], False, False
    for ln in (_ANSI.sub("", r) for r in log_text.splitlines() if len(r) <= 65_536):
        if m := _SERVER_REC.search(ln):
            srvs.append(m.group(1))
        if m := _ENGINE_REC.search(ln):
            engs.append(m.group("configuration"))
            vers.append(m.group("version"))
        cascade = cascade or bool(_CASCADE_REC.fullmatch(ln))
        cap_ok = cap_ok or (bool(engs) and bool(_GRAPH_REC.fullmatch(ln)))
    res["startup_records"] = {"engine": len(engs), "server": len(srvs)}
    if (amb := len(engs) > 1 or len(srvs) > 1) or not engs:
        unrec = "LLM engine" in log_text and "with config:" in log_text
        miss = "format_unrecognized" if unrec else "record_missing"
        tag = "record_ambiguous" if amb else miss
        return res | {"reason": f"runtime_startup_{tag}"}
    if len(vers[0]) <= 96 and _PAT_VER.fullmatch(vers[0]):
        bve.update(status="observed", version=vers[0])
    server: D = {}
    if srvs:
        try:
            p = ast.literal_eval(_parse_ast(srvs[0]))
            if not isinstance(p, dict):
                raise ValueError
            server = {k: p[k] for k in _SK.values() if k in p}
        except _REC_EXCS:
            return res | {"reason": "runtime_startup_record_invalid"}
    for opt, val in ((k, v) for k, v in expected.items() if _observable_option(k, v)):
        if opt == "compilation-config":
            st = _comp_status(val, engs[0], cap_ok)
        elif opt == "disable-cascade-attn":
            st = "matched" if cascade else "unknown"
        else:
            obs = server.get(_SK.get(opt))
            if opt in _EK:
                ek = re.escape(_EK[opt])
                pat = rf"(?:^|,\s*){ek}=(['\"]?)([A-Za-z0-9_.]+)\1(?=,|\s|$)"
                ms = [m.group(2) for m in re.finditer(pat, engs[0])]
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
    if "speculative_config" in configuration:
        sp_st = _spec_status(configuration["speculative_config"], engs[0])
        ck_s = {"field": "speculative_config", "status": sp_st, "source": _EI}
        res["checks"].append(ck_s)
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


def runtime_support(configuration: M, changes: M) -> list[str]:
    """Return fields unsupported by bounded startup verification."""
    if _inv.canonicalize_backend_name(configuration.get("backend")) != "vllm":
        return ["backend"]
    return unsupported_configuration(configuration, changes)


def unverified_runtime_fields(configuration: M) -> list[str]:
    """List environment and backend settings outside startup checks."""
    out = ["env." + k for k in sorted(configuration.get("env") or {})]
    if _inv.canonicalize_backend_name(configuration.get("backend")) == "vllm":
        uo = unobservable_options(configuration)
        out.extend("backend_parameters." + o for o in uo)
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
        exp_src, insts = expected_sources(cfg), evidence["instances"]
        rep = cfg["replicas"]
        rev_c = _ci.compare_configuration_revisions(revision, revision)["status"]
        bad_e = not isinstance(evidence, Mapping) or type(rep) is not int or rep <= 0
        if rev_c != "matched" or runtime_support(cfg, {}) or bad_e or not exp_src:
            return False
        hdr = (evidence.get("status"), evidence.get("scope"), evidence.get("binding"))
        if hdr != ("matched", scope, runtime_binding(identity, revision)):
            return False
        if not isinstance(insts, list) or len(insts) != rep:
            return False
        seen, src_s = set(), "current_instance_startup_logs"
        exp_g = ("matched", src_s, scope, [], revision["hash"])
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
    """Return True when every expected replica exists and is running."""
    ins = instances
    return len(ins) == replicas and all(i.get("state") == "running" for i in ins)


def runtime_budget(deadline: float | None) -> float:
    """Return bounded remaining seconds for one runtime observation read."""
    rem = 10.0 if deadline is None else min(10.0, deadline - time.monotonic())
    if rem <= 0:
        _obs_blocked("runtime_observation_deadline", status="unknown")
    return rem


def _ob(dl, op):
    try:
        return bounded_read(runtime_budget(dl), op)
    except ReadDeadlineExpired:
        _obs_blocked("runtime_observation_timeout", status="unknown")


def observe_target(adapter: Any, spec: M, *, rollout: bool = False) -> tuple[D, L]:
    """Observe one already-resolved deployment identity and configuration."""
    ident, conn = spec["identity"], adapter.connection_identity()
    mid = ident["model_id"]
    org = conn.get("requested_organization_id")
    exp_org = ident.get("requested_organization_id", ident.get("organization_id"))
    if conn["server_url"] != ident["server_url"] or org not in (None, exp_org):
        _obs_blocked("rollout_environment_mismatch", rollout=rollout)
    kw = {"model_id": mid, "route_id": ident["route_id"]}
    kw |= {"server_url": conn["server_url"], "organization_id": org}
    odi = _di.observe_deployment_identity
    model, obs_id = odi(adapter, require_unique_target=True, **kw)
    if model.get("id") != mid or _di.identity_mismatches(ident, obs_id):
        _obs_blocked("rollout_identity_drift", rollout=rollout)
    sr = spec["configuration_revision"]
    sch = None
    if sr.get("schema_evidence"):
        sch = _ci.read_configuration_schema(adapter, force=True)
    crev = _ci.configuration_revision(model, schema=sch)
    comp = _ci.compare_configuration_revisions(sr, crev, allow_runtime_meta_sync=True)
    if comp["status"] != "matched":
        _obs_blocked("rollout_configuration_drift", rollout=rollout, comparison=comp)
    tgts = list_route_targets(adapter, mid)
    if spec.get("affected_targets") is not None and tgts != spec["affected_targets"]:
        _obs_blocked("rollout_route_membership_drift", rollout=rollout)
    ra = "rollout_route_attribution_unknown"
    _di.require_route_attribution(adapter, ident, reason=ra)
    kw_m = {"resource_name": "model instances", "params": {"model_id": mid}}
    raw_ins = adapter.list_items_json("model_instances", **kw_m, paginate=True)
    insts = [i for i in raw_ins if i.get("model_id") == mid]
    if len(insts) > 32 or len({i.get("id") for i in insts}) != len(insts):
        _obs_blocked("rollout_instance_set_invalid", rollout=rollout)
    return model, insts


def read_runtime_evidence(adapter, configuration, instances, *, deadline=None):
    """Collect bounded current-container startup logs and parse configuration checks."""
    ev, rb = [], getattr(adapter, "read_runtime_logs_bytes", None)
    rd = rb if callable(rb) else adapter.read_runtime_logs
    for inst in sorted(instances, key=lambda i: i["id"]):
        gen, iid = instance_generation(inst), inst["id"]
        if (inst.get("distributed_servers") or {}).get("subordinate_workers"):
            m_d = "distributed_runtime_verification_unsupported"
            _obs_blocked(m_d, status="unknown")
        log_dl = time.monotonic() + min(8.0, runtime_budget(deadline))
        rem_b, wins = 2_000_000, []
        for tail in (2000, 10_000):
            got = _ob(log_dl, lambda x=iid, t=tail, b=rem_b: rd(x, tail=t, max_bytes=b))
            is_b = isinstance(got, bytes)
            raw = got if is_b else got.encode("utf-8")
            logs = got.decode("utf-8", errors="replace") if is_b else got
            rem_b -= len(raw)
            hx = hashlib.sha256(raw).hexdigest()
            wins.append({"tail": tail, "bytes": len(raw), "sha256": hx})
            res = parse_runtime_startup(configuration, logs)
            if res.get("reason") != "runtime_startup_record_missing" or rem_b <= 0:
                break
        lo = {"windows": wins, "requests": len(wins), "current_container_only": True}
        lo |= {"observed_at": datetime.now(UTC).isoformat(), "limit": _LOG_LIMIT}
        res["log_observation"] = lo
        if res["status"] != "matched":
            ec = {"status": res["status"], "evidence": res, "instance_id": iid}
            _obs_blocked("runtime_configuration_" + res["status"], **ec)
        ev.append({"generation": gen, **res})
    return ev


def _runtime_result(ev, identity, revision, repl, extra=None):
    cfg = revision["configuration"]
    out = {"status": "matched", "instances": ev, "instance_replacement": repl}
    out |= {"binding": runtime_binding(identity, revision)}
    out |= {"scope": _inv.runtime_verification_scope(cfg.get("backend"))}
    out |= {"unverified_runtime_fields": unverified_runtime_fields(cfg)}
    return out | (extra or {})


def observe_current_runtime(client, *, identity, revision, deadline=None):
    """Read current activation evidence without inventing a plan or apply receipt."""
    if _ci.compare_configuration_revisions(revision, revision)["status"] != "matched":
        _obs_blocked("runtime_starting_configuration_unknown", status="unknown")
    if unsup := runtime_support(revision["configuration"], {}):
        _obs_blocked("runtime_verification_unsupported", status="unknown", fields=unsup)
    adapter = adapt_client(client)
    spec = {"identity": identity, "configuration_revision": revision}
    model, insts = _ob(deadline, lambda: observe_target(adapter, spec))
    rep = model.get("replicas")
    if type(rep) is not int or rep <= 0 or not healthy_instances(insts, rep):
        _obs_blocked("runtime_generation_unverified", status="unknown")
    gens, cfg = sorted_generations(insts), revision["configuration"]
    ev = read_runtime_evidence(adapter, cfg, insts, deadline=deadline)
    _, fin = _ob(deadline, lambda: observe_target(adapter, spec))
    if not healthy_instances(fin, rep) or gens != sorted_generations(fin):
        _obs_blocked("runtime_generation_changed", status="unknown")
    return _runtime_result(ev, identity, revision, "not_required")
