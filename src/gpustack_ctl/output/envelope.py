"""JSON envelope builders, dispatchers, and generic error/follow-up rendering."""

from __future__ import annotations

import json
import shlex
import sys
import traceback
from collections.abc import Callable
from itertools import groupby
from typing import Any, TextIO

from ..core.errors import CLIError
from ..core.issues import render_issue
from ..core.redaction import redact_error_payload
from .follow_up import attach_follow_up
from .pretty_config import (
    PRETTY_RENDERERS as _CONFIG_RENDERERS,
)
from .pretty_config import (
    print_config_check_sections,
)
from .pretty_deploy import (
    PRETTY_RENDERERS as _DEPLOY_RENDERERS,
)
from .pretty_deploy import (
    print_pretty_evaluation,
)
from .pretty_inference import (
    PRETTY_RENDERERS as _INFERENCE_RENDERERS,
)
from .pretty_inference import (
    print_pretty_benchmark,
    print_pretty_trials,
)
from .pretty_instances import (
    PRETTY_RENDERERS as _INSTANCE_RENDERERS,
)
from .pretty_inventory import (
    PRETTY_RENDERERS as _INVENTORY_RENDERERS,
)
from .pretty_models import (
    PRETTY_RENDERERS as _MODEL_RENDERERS,
)
from .pretty_models import (
    print_failure_log_tail,
    print_log_analysis_section,
)
from .pretty_providers import (
    PRETTY_RENDERERS as _PROVIDER_RENDERERS,
)
from .rendering import (
    _COMPACT_JSON,
)
from .rendering import (
    as_dict as _as_dict,
)
from .rendering import (
    as_list as _as_list,
)
from .rendering import (
    command_tail as _command_tail,
)
from .rendering import (
    print_issue_section as _print_issue_section,
)
from .rendering import (
    stringify_scalar as _stringify_scalar,
)
from .rendering import (
    style_error_prefix as _style_error_prefix,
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
    write_resource_remediation as _write_resource_remediation,
)
from .terminal import terminal_text


def render_meta(
    *,
    command: str,
    output: str,
    version: str,
) -> dict[str, Any]:
    """Build common metadata attached to every CLI response."""

    return {
        "command": command,
        "output": output,
        "version": version,
    }


def render_success(
    *,
    data: dict[str, Any] | None = None,
    summary: str | None = None,
    meta: dict[str, Any] | None = None,
    warnings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a standard success payload."""

    return attach_follow_up(
        {
            "ok": True,
            "summary": summary,
            "data": data or {},
            "errors": [],
            "meta": meta or {},
            "warnings": warnings or [],
        }
    )


def ensure_payload_shape(
    payload: dict[str, Any],
    *,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Normalize a handler payload to the standard top-level contract."""

    normalized = dict(payload)
    normalized.setdefault("ok", True)
    normalized.setdefault("summary", None)
    normalized.setdefault("data", {})
    normalized.setdefault("warnings", [])
    normalized.setdefault("errors", [])
    merged_meta = dict(meta)
    merged_meta.update(normalized.get("meta", {}))
    normalized["meta"] = merged_meta
    return attach_follow_up(normalized)


def render_error(
    error: CLIError,
    *,
    debug: bool = False,
    meta: dict[str, Any] | None = None,
    traceback_text: str | None = None,
    runtime_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standard error payload from a CLIError."""

    details = dict(error.details)
    if runtime_identity:
        existing_identity = details.get("identity")
        identity = dict(runtime_identity)
        if isinstance(existing_identity, dict):
            identity.update(existing_identity)
        details["identity"] = identity
    payload: dict[str, Any] = {
        "ok": False,
        "summary": error.message,
        "data": error.data,
        "warnings": error.warnings,
        "errors": [
            render_issue(
                code=error.code,
                message=error.message,
                details=details,
            )
        ],
        "meta": meta or {},
    }
    if debug and traceback_text:
        payload["errors"][0]["details"]["traceback"] = traceback_text
    return attach_follow_up(redact_error_payload(payload))


def render_unexpected_error(
    *,
    debug: bool = False,
    meta: dict[str, Any] | None = None,
    runtime_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a fallback payload for unexpected exceptions."""

    exception_type, _value, tb = sys.exc_info()
    payload: dict[str, Any] = {
        "ok": False,
        "summary": "An unexpected error occurred.",
        "data": {},
        "warnings": [],
        "errors": [
            render_issue(
                code="unexpected_error",
                message="An unexpected error occurred.",
            )
        ],
        "meta": meta or {},
    }
    if debug:
        details = payload["errors"][0]["details"]
        details["exception_type"] = (
            exception_type.__name__ if exception_type else "unknown"
        )
        details["traceback"] = [
            {"file": frame.filename, "line": frame.lineno, "function": frame.name}
            for frame in traceback.extract_tb(tb)
        ]
    if runtime_identity:
        payload["errors"][0]["details"]["identity"] = dict(runtime_identity)
    return attach_follow_up(redact_error_payload(payload))


def print_json(
    payload: dict[str, Any],
    *,
    stream: TextIO | None = None,
    compact: bool = False,
) -> None:
    """Write JSON output with a stable shape and formatting."""

    stream = sys.stdout if stream is None else stream
    use_compact = bool(compact or _COMPACT_JSON.get())
    if use_compact:
        json.dump(
            payload,
            stream,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
    else:
        json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True)
    stream.write("\n")


def print_pretty(payload: dict[str, Any], *, stream: TextIO | None = None) -> None:
    """Write a compact human-readable representation."""

    stream = sys.stdout if stream is None else stream
    command = _command_tail(str(payload.get("meta", {}).get("command") or ""))
    # Assessment and measurement failures still carry their own evidence reports.
    if command == "deploy evaluate":
        print_pretty_evaluation(payload, stream=stream)
        _print_pretty_follow_up(
            payload,
            stream=stream,
            exclude_signatures=_inline_rendered_signatures(command, payload),
        )
        return
    if payload.get("data", {}).get("result_version") in {"trials-v1", "trials-v2"}:
        print_pretty_trials(payload, stream=stream)
        _print_pretty_follow_up(payload, stream=stream)
        return
    if command == "models benchmark":
        data = _as_dict(payload.get("data"))
        if isinstance(data.get("trials"), list) or "trial_success" in data:
            print_pretty_trials(payload, stream=stream)
            _print_pretty_follow_up(payload, stream=stream)
            return
        if data.get("counts"):
            print_pretty_benchmark(payload, stream=stream)
            _print_pretty_follow_up(payload, stream=stream)
            return
    if not payload.get("ok"):
        _print_pretty_error(payload, stream=stream)
        return
    if command == "models":
        data_dict = payload.get("data") or {}
        if (
            isinstance(data_dict, dict)
            and data_dict.get("task") is None
            and "models" in data_dict
        ):
            command = "models list"
        else:
            command = {
                "status": "models status",
                "logs": "models logs",
                "access": "access show",
            }.get(
                data_dict.get("task") if isinstance(data_dict, dict) else None, command
            )
    renderer = _PRETTY_RENDERERS.get(command)
    if renderer is not None:
        renderer(payload, stream=stream)
        _print_pretty_follow_up(
            payload,
            stream=stream,
            exclude_signatures=_inline_rendered_signatures(command, payload),
        )
        return

    _print_pretty_success(payload, stream=stream)
    _print_pretty_follow_up(payload, stream=stream)


def _inline_rendered_signatures(
    command: str, payload: dict[str, Any]
) -> set[tuple[str, ...]]:
    data = _as_dict(payload.get("data"))
    signatures: set[tuple[str, ...]] = set()
    if command == "deploy apply":
        for action in _as_list(data.get("next_actions")):
            sig = _command_signature(_as_dict(action).get("command"))
            if sig is not None:
                signatures.add(sig)
    elif command == "deploy":
        sig = _command_signature(_as_dict(data.get("next_steps")).get("access_create"))
        if sig is not None:
            signatures.add(sig)
    elif command == "deploy evaluate":
        for field in ("next", "next_actions", "suggested_commands"):
            raw = data.get(field)
            if isinstance(raw, str):
                sig = _command_signature(raw)
                if sig is not None:
                    signatures.add(sig)
            else:
                for item in _as_list(raw):
                    cmd = (
                        _as_dict(item).get("command")
                        if isinstance(item, dict)
                        else item
                    )
                    sig = _command_signature(cmd)
                    if sig is not None:
                        signatures.add(sig)
    return signatures


def _print_pretty_follow_up(
    payload: dict[str, Any],
    *,
    stream: TextIO,
    exclude_signatures: set[tuple[str, ...]] | None = None,
) -> None:
    """Render only normalized facts already present in the JSON envelope."""
    view = _as_dict(_as_dict(payload.get("meta")).get("follow_up"))
    actions = _as_list(view.get("actions"))
    if exclude_signatures:
        actions = [
            action
            for action in actions
            if _command_signature(_as_dict(action).get("command"))
            not in exclude_signatures
        ]
    if not actions:
        return
    _write_line(stream)
    _write_heading(stream, "Next actions:")
    for action in actions:
        action = _as_dict(action)
        _write_line(
            stream,
            f"- [{_stringify_scalar(action.get('effect'))}] "
            f"{_stringify_scalar(action.get('command'))}",
        )
    _write_line(
        stream, "Review the JSON result; suggested actions do not grant authorization."
    )


def emit(
    payload: dict[str, Any],
    *,
    pretty: bool = False,
    stream: TextIO | None = None,
    compact: bool = False,
) -> None:
    """Keep machine envelopes on stdout and human diagnostics on stderr."""

    if pretty and stream is None and payload.get("ok") is False:
        stream = sys.stderr
    if pretty:
        print_pretty(payload, stream=stream)
        return
    print_json(payload, stream=stream, compact=compact)


def _print_pretty_success(payload: dict[str, Any], *, stream: TextIO) -> None:
    _write_line(stream, payload.get("summary") or "Command completed.")
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


_FOLLOW_UP_COMMAND_DETAIL_KEYS = frozenset(
    {
        "suggested_commands",
        "recovery_commands",
        "continuation_commands",
        "recovery_command",
        "next_action",
        "next_actions",
        "help_command",
    }
)


def _command_signature(command: Any) -> tuple[str, ...] | None:
    """Normalize a CLI command string so follow-up prefix flags don't cause duplicates."""
    if not isinstance(command, str) or not command.strip():
        return None
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    normalized: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        if word in {"--profile", "--organization-id"}:
            index += 2
            continue
        if word == "--no-input" or word.startswith(
            ("--profile=", "--organization-id=")
        ):
            index += 1
            continue
        normalized.append(word)
        index += 1
    return tuple(normalized) if normalized else None


def _uncovered_action_dict(
    item: dict[str, Any], covered: set[tuple[str, ...]]
) -> tuple[bool, dict[str, Any] | None]:
    has_command = isinstance(item.get("command"), str) and bool(item["command"].strip())
    raw_commands = item.get("commands")
    has_commands = (
        isinstance(raw_commands, list)
        and bool(raw_commands)
        and all(isinstance(cmd, str) for cmd in raw_commands)
    )
    if not has_command and not has_commands:
        return True, item

    updated = dict(item)
    any_remaining = False
    if has_command:
        if _command_signature(item["command"]) in covered:
            updated.pop("command", None)
        else:
            any_remaining = True
    if has_commands:
        remaining_commands = [
            cmd for cmd in raw_commands if _command_signature(cmd) not in covered
        ]
        if remaining_commands:
            updated["commands"] = remaining_commands
            any_remaining = True
        else:
            updated.pop("commands", None)
    if not any_remaining:
        return False, None
    return True, updated


def _uncovered_command_detail(
    value: Any, covered: set[tuple[str, ...]]
) -> tuple[bool, Any]:
    """Drop commands already shown in Next actions while keeping any uncaptured entries."""
    if not covered:
        return True, value
    if isinstance(value, str):
        if _command_signature(value) in covered:
            return False, None
        return True, value
    if isinstance(value, dict):
        return _uncovered_action_dict(value, covered)
    if isinstance(value, list):
        if not value:
            return True, value
        remaining: list[Any] = []
        for item in value:
            if isinstance(item, str):
                if _command_signature(item) not in covered:
                    remaining.append(item)
            elif isinstance(item, dict):
                keep_item, filtered = _uncovered_action_dict(item, covered)
                if keep_item:
                    remaining.append(filtered)
            else:
                remaining.append(item)
        return (bool(remaining), remaining)
    return True, value


def _write_error_line(stream: TextIO, message: Any) -> None:
    prefix = _style_error_prefix(stream, "error:")
    stream.write(f"{prefix} {terminal_text(str(message))}\n")


def _write_error_detail(
    stream: TextIO,
    key: str,
    value: Any,
    *,
    indent: str = "  ",
    depth: int = 0,
) -> None:
    if isinstance(value, dict):
        if not value:
            _write_line(stream, f"{indent}{key}: (none)")
            return
        if depth >= 4:
            _write_line(stream, f"{indent}{key}: {_stringify_scalar(value)}")
            return
        _write_line(stream, f"{indent}{key}:")
        for sub_key, sub_value in value.items():
            _write_error_detail(
                stream,
                str(sub_key),
                sub_value,
                indent=indent + "  ",
                depth=depth + 1,
            )
        return
    if isinstance(value, list):
        if not value:
            _write_line(stream, f"{indent}{key}: (none)")
            return
        if depth >= 4:
            _write_line(stream, f"{indent}{key}: {_stringify_scalar(value)}")
            return
        _write_line(stream, f"{indent}{key}:")
        for item in value:
            if isinstance(item, dict):
                if item and all(
                    not isinstance(sub, (dict, list)) for sub in item.values()
                ):
                    summary = ", ".join(
                        f"{sub_key}={_stringify_scalar(sub_val)}"
                        for sub_key, sub_val in item.items()
                    )
                    _write_line(stream, f"{indent}  - {summary}")
                elif not item:
                    _write_line(stream, f"{indent}  - (none)")
                else:
                    _write_line(stream, f"{indent}  -")
                    for sub_key, sub_val in item.items():
                        _write_error_detail(
                            stream,
                            str(sub_key),
                            sub_val,
                            indent=indent + "    ",
                            depth=depth + 1,
                        )
            elif isinstance(item, list):
                if all(not isinstance(sub, (dict, list)) for sub in item):
                    joined = ", ".join(_stringify_scalar(sub) for sub in item)
                    _write_line(stream, f"{indent}  - {joined or '(none)'}")
                else:
                    _write_line(stream, f"{indent}  - {_stringify_scalar(item)}")
            else:
                _write_line(stream, f"{indent}  - {_stringify_scalar(item)}")
        return
    _write_line(stream, f"{indent}{key}: {_stringify_scalar(value)}")


def _has_dedicated_error_renderer(error_dict: dict[str, Any]) -> bool:
    details = _as_dict(error_dict.get("details"))
    return bool(
        error_dict.get("code") == "wait_timeout"
        or details.get("reason") == "readiness_blocked"
        or _as_list(details.get("instances"))
    )


def _print_pretty_error(payload: dict[str, Any], *, stream: TextIO) -> None:
    errors = _as_list(payload.get("errors"))
    if not errors:
        _write_error_line(stream, "Unknown error")
        _print_pretty_follow_up(payload, stream=stream)
        return

    follow_up_actions = _as_list(
        _as_dict(_as_dict(payload.get("meta")).get("follow_up")).get("actions")
    )
    follow_up_signatures = {
        sig
        for action in follow_up_actions
        if (sig := _command_signature(_as_dict(action).get("command"))) is not None
    }
    has_dedicated_renderer = any(
        _has_dedicated_error_renderer(_as_dict(item)) for item in errors
    )
    rendered_signatures: set[tuple[str, ...]] = set()

    for index, item in enumerate(errors):
        error_dict = _as_dict(item)
        _write_error_line(stream, error_dict.get("message", "Unknown error"))
        details = _as_dict(error_dict.get("details"))
        result_file = details.get("result_file")
        if result_file:
            _write_line(stream, f"result_file: {result_file}")
        if error_dict.get("code") == "wait_timeout":
            _print_wait_timeout_details(error_dict, stream=stream)
            continue
        if details.get("reason") == "readiness_blocked":
            _print_readiness_blocked_details(details, stream=stream)
            continue
        instances = _as_list(details.get("instances"))
        if instances:
            selection_reason = details.get("selection_reason")
            if selection_reason:
                _write_line(stream, f"Selection rule: {selection_reason}")
            _write_heading(stream, "Candidate instances:")
            for instance in instances:
                instance_dict = _as_dict(instance)
                state_text = instance_dict.get("state") or "unknown"
                worker_text = (
                    instance_dict.get("worker_name")
                    or instance_dict.get("worker_id")
                    or "unknown"
                )
                updated_at = instance_dict.get("updated_at") or "unknown"
                restart_count = _stringify_scalar(instance_dict.get("restart_count"))
                _write_line(
                    stream,
                    f"- id={_stringify_scalar(instance_dict.get('id'))} name={_stringify_scalar(instance_dict.get('name'))} state={state_text} worker={worker_text} updated_at={updated_at} restarts={restart_count}",
                )
                state_message = instance_dict.get("state_message")
                if state_message:
                    _write_line(stream, f"  note: {state_message}")
            _write_line(stream, "Next: rerun with --instance-id <id>.")
            continue

        for key, value in details.items():
            if key == "result_file" and result_file:
                continue
            if (
                index == 0
                and not has_dedicated_renderer
                and key in _FOLLOW_UP_COMMAND_DETAIL_KEYS
            ):
                keep, value = _uncovered_command_detail(value, follow_up_signatures)
                if not keep:
                    continue
            _write_error_detail(stream, str(key), value)

    data = _as_dict(payload.get("data"))
    if (
        _command_tail(str(_as_dict(payload.get("meta")).get("command") or ""))
        == "config check"
        and "checks" in data
    ):
        print_config_check_sections(stream, data)
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
    if "operation_phase" in data or "verification_phase" in data:
        _write_key_values(
            stream,
            "Retained operation facts",
            [
                (key, "unknown" if data[key] is None else data[key])
                for key in (
                    "operation_phase",
                    "verification_phase",
                    "remote_write",
                    "inference_requests",
                    "inference_request_count",
                    "remote_consumption_unknown",
                    "deletion_attempts",
                    "journal_persistence",
                    "journal_error",
                    "rollout_file",
                    "restore_success",
                    "runtime_success",
                )
                if key in data
            ],
        )
        if "smoke" in data:
            _write_key_values(
                stream,
                "Inference",
                [("smoke_success", _as_dict(data["smoke"]).get("smoke_success"))],
            )
        _write_key_values(
            stream, "Recovery handoff", list(_as_dict(data.get("recovery")).items())
        )
        for action in _as_list(data.get("next_actions")):
            command = _as_dict(action).get("command")
            if command:
                _write_line(stream, f"Observe: {command}")
                signature = _command_signature(command)
                if signature is not None:
                    rendered_signatures.add(signature)

    if not has_dedicated_renderer:
        _print_pretty_follow_up(
            payload, stream=stream, exclude_signatures=rendered_signatures
        )


def _print_readiness_blocked_details(
    details: dict[str, Any], *, stream: TextIO
) -> None:
    model = _as_dict(details.get("model"))
    diagnostics = _as_dict(details.get("diagnostics"))
    selected_instance = _as_dict(diagnostics.get("selected_instance"))
    _write_key_values(
        stream,
        "Blocked deployment",
        [
            ("model_id", model.get("id")),
            ("model", model.get("name")),
            ("instance_id", selected_instance.get("id")),
            ("instance_state", selected_instance.get("state")),
            ("reason", selected_instance.get("state_message")),
        ],
    )
    print_log_analysis_section(stream, _as_dict(diagnostics.get("analysis")))
    print_failure_log_tail(stream, diagnostics)
    _write_resource_remediation(
        stream,
        _as_dict(details.get("resource_remediation")),
    )
    commands = [
        command
        for command in _as_list(details.get("suggested_commands"))
        if isinstance(command, str) and command
    ]
    if commands:
        _write_heading(stream, "Next:")
        for command in commands:
            _write_line(stream, f"- {command}")


def _print_wait_timeout_details(error: dict[str, Any], *, stream: TextIO) -> None:
    details = _as_dict(error.get("details"))
    model = _as_dict(details.get("model"))
    route = _as_dict(details.get("route"))
    wait = _as_dict(details.get("wait"))
    diagnostics = _as_dict(details.get("diagnostics"))
    selected_instance = _as_dict(diagnostics.get("selected_instance"))
    if (
        selected_instance.get("state") in {"error", "failed"}
        or diagnostics.get("status") == "unavailable"
    ):
        print_failure_log_tail(stream, diagnostics)

    _write_key_values(
        stream,
        "Model",
        [
            ("id", model.get("id")),
            ("name", model.get("name")),
            ("backend", model.get("backend")),
            (
                "ready_replicas",
                f"{model.get('ready_replicas')}/{model.get('replicas')}",
            ),
        ],
    )
    _write_key_values(
        stream,
        "Route",
        [
            ("name", route.get("name")),
            (
                "ready_targets",
                f"{route.get('ready_target_count')}/{route.get('target_count')}",
            ),
        ],
    )
    _write_key_values(
        stream,
        "Wait",
        [
            ("attempts", wait.get("attempts")),
            ("timeout_seconds", wait.get("timeout_seconds")),
            ("model_ready", wait.get("model_ready")),
            ("route_ready", wait.get("route_ready")),
        ],
    )

    progress = [_as_dict(item) for item in _as_list(details.get("progress"))]
    progress = [item for item in progress if item]
    if progress:
        _write_heading(stream, "Progress:")
        pairs = [
            (
                observation.get("phase") or "observation",
                observation.get("message") or "No detail reported.",
            )
            for observation in progress
        ]
        for (phase, message), group in groupby(pairs):
            count = sum(1 for _ in group)
            label = f"{phase} (x{count})" if count > 1 else str(phase)
            _write_line(stream, f"- {label}: {message}")

    raw_diagnostic_reason = diagnostics.get("reason")
    diagnostic_reason = _as_dict(raw_diagnostic_reason)
    diagnostic_reason_text = diagnostic_reason.get("message") or diagnostic_reason.get(
        "code"
    )
    if not diagnostic_reason and isinstance(raw_diagnostic_reason, (str, int, float)):
        diagnostic_reason_text = raw_diagnostic_reason
    _write_key_values(
        stream,
        "Diagnostics",
        [
            ("status", diagnostics.get("status")),
            (
                "instance",
                (
                    f"{selected_instance.get('name')} "
                    f"(id={_stringify_scalar(selected_instance.get('id'))})"
                    if selected_instance
                    else None
                ),
            ),
            ("state", selected_instance.get("state")),
            (
                "worker",
                selected_instance.get("worker_name")
                or selected_instance.get("worker_id"),
            ),
            ("download_progress", selected_instance.get("download_progress")),
            ("restart_count", selected_instance.get("restart_count")),
            ("reason", diagnostic_reason_text),
        ],
    )
    print_log_analysis_section(stream, _as_dict(diagnostics.get("analysis")))
    _write_resource_remediation(
        stream,
        _as_dict(details.get("resource_remediation")),
    )

    next_commands: list[str] = list(_as_list(details.get("suggested_commands")))
    if model.get("id") is not None and not next_commands:
        next_commands.extend(
            [
                f"gpustackctl models status --id {model.get('id')}",
                f"gpustackctl --pretty models wait --id {model.get('id')} --wait-timeout 1800",
            ]
        )
    if selected_instance.get("id") is not None and model.get("id") is not None:
        next_commands.append(
            f"gpustackctl models logs --instance-id {selected_instance.get('id')} "
            f"--id {model.get('id')} --tail 1000"
        )
    if next_commands:
        _write_heading(stream, "Next:")
        for command in next_commands:
            _write_line(stream, f"- {command}")


_PRETTY_RENDERERS: dict[str, Callable[..., None]] = {
    **_CONFIG_RENDERERS,
    **_DEPLOY_RENDERERS,
    **_INFERENCE_RENDERERS,
    **_INSTANCE_RENDERERS,
    **_INVENTORY_RENDERERS,
    **_MODEL_RENDERERS,
    **_PROVIDER_RENDERERS,
}
