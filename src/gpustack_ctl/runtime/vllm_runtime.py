"""Concrete vLLM startup evidence adapter; no tuning decisions or API effects."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from math import isfinite
from typing import Any

from ..core.value_utils import strict_json_loads
from ..models.configuration_identity import configuration_digest
from ..models.configuration_policy import (
    backend_parameter_items,
    backend_parameters_replayable,
)

_ENGINE_KEYS = {
    "max-model-len": "max_seq_len",
    "enforce-eager": "enforce_eager",
    "kv-cache-dtype": "kv_cache_dtype",
    "tensor-parallel-size": "tensor_parallel_size",
    "pipeline-parallel-size": "pipeline_parallel_size",
    "trust-remote-code": "trust_remote_code",
}
_SERVER_KEYS = {
    "reasoning-parser": "reasoning_parser",
    "tool-call-parser": "tool_call_parser",
    "enable-auto-tool-choice": "enable_auto_tool_choice",
    "max-num-seqs": "max_num_seqs",
    "max-num-batched-tokens": "max_num_batched_tokens",
    "gpu-memory-utilization": "gpu_memory_utilization",
    "enable-expert-parallel": "enable_expert_parallel",
}
_SPECIAL_OPTIONS = {"compilation-config", "disable-cascade-attn"}
_BOOLEAN_OPTIONS = {
    "enforce-eager",
    "trust-remote-code",
    "enable-auto-tool-choice",
    "enable-expert-parallel",
    "disable-cascade-attn",
}
_INTEGER_OPTIONS = {
    "max-model-len",
    "tensor-parallel-size",
    "pipeline-parallel-size",
    "max-num-seqs",
    "max-num-batched-tokens",
}
_LOG_PREFIX = r"^(?:\([A-Za-z0-9_-]+ pid=\d+\)\s+)?INFO\s+(?:\d{4}-)?\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+"
_SERVER_RECORD = re.compile(
    _LOG_PREFIX
    + r"\[(?:api_utils|utils|api_server)\.py:\d+\]\s+non-default args: (\{.*\})\s*$"
)
_ENGINE_RECORD = re.compile(
    _LOG_PREFIX
    + r"\[(?:core|llm_engine)\.py:\d+\]\s+Initializing a V[01] LLM engine \((?P<version>[^\r\n]+)\) with config: (?P<configuration>.*)$"
)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_CASCADE_OVERRIDE_RECORD = re.compile(
    _LOG_PREFIX.replace("INFO", "WARNING")
    + r"\[platform\.py:\d+\]\s+GPU-specific parameter is not supported on Ascend\. "
    r"parameter=disable_cascade_attn, value=True, action: resetting to False\.\s*$"
)
_GRAPH_CAPTURE_RECORD = re.compile(
    _LOG_PREFIX + r"\[[a-z][a-z0-9_]*_model_runner\.py:\d+\]\s+"
    r"Graph capturing finished in [0-9]+(?:\.[0-9]+)? secs, "
    r"took [0-9]+(?:\.[0-9]+)? GiB\s*$"
)
_COMPILATION_ENUM = re.compile(r"<([A-Za-z_][A-Za-z0-9_.]*)\.([A-Z_]+): [^<>]*>")


def unsupported_configuration(
    configuration: Mapping[str, Any], changes: Mapping[str, Any]
) -> list[str]:
    """Report settings with no startup evidence; never a mutation blocker.

    An engine option the probe cannot read stays in the configuration. Callers
    present it as not observable instead of refusing the work, so the CLI does
    not decide which engine flags are legitimate.
    """
    unsupported = set(changes) - {
        "backend_parameters",
        "env",
        "extended_kv_cache",
        "lora_list",
        "meta",
        "replicas",
        "speculative_config",
    }
    if str(configuration.get("backend", "")).lower() != "vllm":
        unsupported.add("backend")
    parameters = configuration.get("backend_parameters")
    if not backend_parameters_replayable(parameters, configuration.get("backend")):
        unsupported.add("backend_parameters")
    speculative = configuration.get("speculative_config")
    if not _speculation_supported(speculative):
        unsupported.add("speculative_config")
    cache = configuration.get("extended_kv_cache")
    if cache and not (isinstance(cache, Mapping) and cache.get("enabled") is False):
        unsupported.add("extended_kv_cache")
    if configuration.get("lora_list"):
        unsupported.add("lora_list")
    return sorted(unsupported)


def unobservable_options(configuration: Mapping[str, Any]) -> list[str]:
    """Name backend options that startup evidence cannot confirm.

    These stay in the deployment and its snapshots. Reporting them separately
    keeps "cannot verify" distinct from "invalid".
    """

    parameters = configuration.get("backend_parameters") or []
    return sorted(
        {
            option
            for option, value in _arguments(parameters).items()
            if not _observable_option(option, value)
        }
    )


def _speculation_supported(value: Any) -> bool:
    if not value:
        return True
    if not isinstance(value, Mapping):
        return False
    if value.get("enabled") is False:
        return True
    return (
        value.get("enabled") is True
        and value.get("algorithm") == "mtp"
        and value.get("draft_model") is None
        and type(value.get("num_draft_tokens")) is int
        and 1 <= value["num_draft_tokens"] <= 16
        and not value.get("ngram_min_match_length")
        and not value.get("ngram_max_match_length")
    )


def _arguments(parameters: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in backend_parameter_items(parameters) or []:
        parsed: Any = True if value is None else value
        try:
            if name == "compilation-config" and value is not None:
                parsed = strict_json_loads(value)
            elif name in _INTEGER_OPTIONS and value is not None:
                parsed = int(value)
            elif name == "gpu-memory-utilization" and value is not None:
                parsed = float(value)
            elif name in _BOOLEAN_OPTIONS | {"no-enforce-eager"} and value is not None:
                parsed = {"true": True, "false": False, "1": True, "0": False}.get(
                    value.lower(), value
                )
        except (ValueError, TypeError, RecursionError):
            parsed = value
        if name == "no-enforce-eager":
            name = "enforce-eager"
            parsed = not parsed if type(parsed) is bool else parsed
        result[name] = parsed
    # Dotted updates can change a supplied JSON object. Leave its parent
    # unverified rather than duplicate the engine's merge rules here.
    for name in result:
        parent, dot, _ = name.partition(".")
        if dot and parent in result:
            result[parent] = None
    return result


def _observable_option(option: str, value: Any) -> bool:
    if option == "compilation-config":
        if (
            not isinstance(value, dict)
            or set(value) - {"cudagraph_mode", "cudagraph_capture_sizes"}
            or value.get("cudagraph_mode") not in ("NONE", "FULL_DECODE_ONLY")
        ):
            return False
        sizes = value.get("cudagraph_capture_sizes")
        return "cudagraph_capture_sizes" not in value or (
            isinstance(sizes, list)
            and len(sizes) <= 32
            and all(type(size) is int and 1 <= size <= 2048 for size in sizes)
            and len(set(sizes)) == len(sizes)
            and (value["cudagraph_mode"] == "NONE" or bool(sizes))
        )
    if option in _BOOLEAN_OPTIONS:
        return type(value) is bool
    if option in _INTEGER_OPTIONS:
        # Auto/sentinel settings resolve to another value; equality with the
        # submitted spelling cannot establish their effective runtime setting.
        return type(value) is int and value > 0
    if option == "gpu-memory-utilization":
        return type(value) is float and isfinite(value)
    return (
        (option in _ENGINE_KEYS or option in _SERVER_KEYS)
        and isinstance(value, str)
        and bool(value)
    )


def expected_sources(configuration: Mapping[str, Any]) -> dict[str, str]:
    sources = {
        field: _option_source(field, value)
        for field, value in _arguments(
            configuration.get("backend_parameters") or []
        ).items()
        if _observable_option(field, value)
    }
    if "speculative_config" in configuration:
        sources["speculative_config"] = "engine_initialization"
    return sources


def _option_source(option: str, value: Any) -> str:
    if option == "compilation-config":
        return (
            "engine_initialization"
            if value["cudagraph_mode"] == "NONE"
            else "engine_initialization_and_graph_capture"
        )
    if option == "disable-cascade-attn":
        return "ascend_platform_option_override"
    return (
        "engine_initialization"
        if option in _ENGINE_KEYS
        else "server_parsed_startup_arguments"
    )


def _engine_compilation(engine: str) -> dict[str, Any] | None:
    entries = list(re.finditer(r"(?:^|,\s*)compilation_config=", engine))
    if len(entries) != 1:
        return None
    text = engine[entries[0].end() :]
    for _ in range(3):
        text = _COMPILATION_ENUM.sub(
            lambda match: repr(
                match[2] if match[1] == "CUDAGraphMode" else "__opaque_enum__"
            ),
            text,
        )
    try:
        tree = ast.parse("_record(compilation_config=" + text + ")", mode="eval")
        if (
            not isinstance(tree.body, ast.Call)
            or not isinstance(tree.body.func, ast.Name)
            or tree.body.func.id != "_record"
            or sum(1 for _ in ast.walk(tree)) > 2048
        ):
            return None
        keywords = [
            keyword.value
            for keyword in tree.body.keywords
            if keyword.arg == "compilation_config"
        ]
        if len(keywords) != 1 or not isinstance(keywords[0], ast.Dict):
            return None
        keys = keywords[0].keys
        if any(
            not isinstance(key, ast.Constant) or not isinstance(key.value, str)
            for key in keys
        ) or len({key.value for key in keys}) != len(keys):
            return None
        result = {}
        for key, node in zip(keywords[0].keys, keywords[0].values, strict=True):
            if isinstance(key, ast.Constant) and key.value in (
                "cudagraph_mode",
                "cudagraph_capture_sizes",
            ):
                if key.value in result:
                    return None
                result[key.value] = ast.literal_eval(node)
        sizes = result.get("cudagraph_capture_sizes")
        if (
            not isinstance(result.get("cudagraph_mode"), str)
            or not isinstance(sizes, list)
            or any(
                type(size) is not int or not 1 <= size <= 2**31 - 1 for size in sizes
            )
            or len(set(sizes)) != len(sizes)
        ):
            return None
        return result
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return None


def _compilation_status(
    expected: Mapping[str, Any], engine: str, capture_complete: bool
) -> str:
    observed = _engine_compilation(engine)
    if observed is None:
        return "unknown"
    if expected["cudagraph_mode"] != observed["cudagraph_mode"]:
        return "mismatched"
    if "cudagraph_capture_sizes" in expected and sorted(
        expected["cudagraph_capture_sizes"]
    ) != sorted(observed["cudagraph_capture_sizes"]):
        return "mismatched"
    if expected["cudagraph_mode"] != "NONE":
        eager = re.findall(r"(?:^|,\s*)enforce_eager=(True|False)(?=,|\s|$)", engine)
        if len(eager) != 1:
            return "unknown"
        if eager[0] == "True":
            return "mismatched"
        if not observed["cudagraph_capture_sizes"] or not capture_complete:
            return "unknown"
    return "matched"


def _values_match(observed: Any, expected: Any) -> bool:
    if type(expected) is float:
        return type(observed) in (int, float) and float(observed) == expected
    return type(observed) is type(expected) and observed == expected


def parse_startup(configuration: Mapping[str, Any], log_text: str) -> dict[str, Any]:
    """Project reviewed startup facts without exposing opaque log values."""
    unknown = unsupported_configuration(configuration, {})
    result: dict[str, Any] = {
        "status": "unknown",
        "source": "current_instance_startup_logs",
        "scope": "explicit_vllm_backend_parameters_and_speculation",
        "checks": [],
        "unknown_fields": unknown,
        "backend_version_evidence": {
            "status": "unknown",
            "source": "engine_initialization.version",
            "version": None,
            "build_identity": "unknown",
        },
    }
    if unknown:
        result["reason"] = "runtime_probe_unsupported"
        return result
    if len(log_text.encode("utf-8")) > 2_000_000:
        result["reason"] = "runtime_log_byte_limit"
        return result
    result["configuration_hash"] = configuration_digest(configuration)
    expected = _arguments(configuration.get("backend_parameters") or [])
    servers, engines, versions = [], [], []
    cascade_reset = False
    capture_complete = False
    for raw in log_text.splitlines():
        if len(raw) > 65_536:
            continue
        line = _ANSI.sub("", raw)
        if match := _SERVER_RECORD.search(line):
            servers.append(match.group(1))
        if match := _ENGINE_RECORD.search(line):
            engines.append(match.group("configuration"))
            versions.append(match.group("version"))
        cascade_reset = cascade_reset or bool(_CASCADE_OVERRIDE_RECORD.fullmatch(line))
        capture_complete = capture_complete or (
            bool(engines) and bool(_GRAPH_CAPTURE_RECORD.fullmatch(line))
        )
    result["startup_records"] = {"engine": len(engines), "server": len(servers)}
    # More than one initialization cannot be safely attributed to a single boot.
    if len(engines) > 1 or len(servers) > 1:
        result["reason"] = "runtime_startup_record_ambiguous"
        return result
    if not engines:
        result["reason"] = (
            "runtime_startup_format_unrecognized"
            if "LLM engine" in log_text and "with config:" in log_text
            else "runtime_startup_record_missing"
        )
        return result
    if len(versions[0]) <= 96 and re.fullmatch(
        r"v?[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.+-]+)?", versions[0]
    ):
        result["backend_version_evidence"].update(
            status="observed", version=versions[0]
        )
    server: dict[str, Any] = {}
    if servers:
        try:
            tree = ast.parse(servers[0], mode="eval")
            if sum(1 for _ in ast.walk(tree)) > 2048:
                raise ValueError
            parsed = ast.literal_eval(tree)
            if not isinstance(parsed, dict):
                raise ValueError
            server = {
                key: parsed[key] for key in _SERVER_KEYS.values() if key in parsed
            }
        except (ValueError, TypeError, SyntaxError, RecursionError):
            result["reason"] = "runtime_startup_record_invalid"
            return result
    for option, value in expected.items():
        if not _observable_option(option, value):
            continue
        if option in _SPECIAL_OPTIONS:
            check = {
                "field": option,
                "source": _option_source(option, value),
                "status": (
                    _compilation_status(value, engines[0], capture_complete)
                    if option == "compilation-config"
                    else "matched"
                    if cascade_reset
                    else "unknown"
                ),
            }
            if option == "disable-cascade-attn" and cascade_reset:
                check.update(effect="reset_by_backend", effective_value=False)
            result["checks"].append(check)
            continue
        if option in _ENGINE_KEYS:
            key = _ENGINE_KEYS[option]
            matches = [
                match.group("value")
                for match in re.finditer(
                    r"(?:^|,\s*)"
                    + re.escape(key)
                    + r"=(?P<quote>['\"]?)(?P<value>[A-Za-z0-9_.]+)(?P=quote)(?=,|\s|$)",
                    engines[0],
                )
            ]
            observed: Any = matches[0] if len(matches) == 1 else None
            if type(value) is bool:
                observed = {"True": True, "False": False}.get(observed)
            if type(value) is int and observed is not None:
                observed = (
                    int(observed)
                    if observed.isdecimal() and len(observed) <= 10
                    else None
                )
            source = "engine_initialization"
        else:
            observed = server.get(_SERVER_KEYS[option])
            source = "server_parsed_startup_arguments"
        status = (
            "unknown"
            if observed is None
            else "matched"
            if _values_match(observed, value)
            else "mismatched"
        )
        # Values from untrusted logs are not exposed, even on a mismatch.
        result["checks"].append({"field": option, "status": status, "source": source})
    if "speculative_config" in configuration:
        speculative = configuration["speculative_config"]
        enabled = (
            isinstance(speculative, Mapping) and speculative.get("enabled") is True
        )
        entries = re.findall(
            r"(?:^|,\s*)speculative_config=(None|SpeculativeConfig\([^\r\n)]{1,2048}\))",
            engines[0],
        )
        status = "unknown"
        if len(entries) == 1:
            if not enabled:
                status = "matched" if entries[0] == "None" else "mismatched"
            elif entries[0] == "None":
                status = "mismatched"
            else:
                method = re.findall(
                    r"(?:\(|,\s*)method=['\"]([a-z0-9_]+)['\"]", entries[0]
                )
                tokens = re.findall(
                    r"(?:\(|,\s*)num_spec_tokens=([0-9]{1,3})(?=,|\))", entries[0]
                )
                if len(method) == 1 and len(tokens) == 1:
                    status = (
                        "matched"
                        if method[0] == "mtp"
                        and int(tokens[0]) == speculative["num_draft_tokens"]
                        else "mismatched"
                    )
        result["checks"].append(
            {
                "field": "speculative_config",
                "status": status,
                "source": "engine_initialization",
            }
        )
    statuses = {check["status"] for check in result["checks"]}
    if not statuses:
        result["reason"] = "runtime_no_supported_checks"
        return result
    result["status"] = (
        "mismatched"
        if "mismatched" in statuses
        else "unknown"
        if "unknown" in statuses
        else "matched"
    )
    result["unknown_fields"] = [
        check["field"] for check in result["checks"] if check["status"] == "unknown"
    ]
    return result
