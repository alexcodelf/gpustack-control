"""Serialization checks for model runtime configuration.

These checks allow inclusion in a snapshot, not remote execution or access.
Keep original values: validation must not reorder or rewrite an argv array.
Unknown parameter names remain available for restoration.
"""

from __future__ import annotations

import re
from json import JSONDecodeError
from typing import Any

from ..core.redaction import (
    has_credential_arguments,
    redact_sensitive_fields,
    redact_url_credentials,
)
from ..core.value_utils import strict_json_loads

_OPTION = re.compile(
    r"--([A-Za-z][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*)(?:(?:=| +)(.*))?",
    re.ASCII,
)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}", re.ASCII)
_HASH = re.compile(r"[0-9a-f]{64}", re.ASCII)
_PLUGIN_OPTION = re.compile(r"--[A-Za-z0-9_-]*plugin(?:[.=]|\s|$)", re.I)
_PLAN_ID = re.compile(r"plan-[0-9a-f]{12}", re.ASCII)
_META_NAMES = frozenset(
    {"gpustack_control_deployment_name", "gpustack_control_route_name"}
)


def backend_parameters_replayable(value: Any, backend: Any) -> bool:
    return backend_parameters_issue(value, backend) is None


def backend_parameters_issue(value: Any, backend: Any) -> str | None:
    """Explain serialization coverage without claiming backend compatibility."""
    if value is None:
        return None
    if not isinstance(value, list) or len(value) > 128:
        return "invalid_backend_parameters"
    if (
        any(
            not isinstance(item, str)
            or any(character in item for character in "\n\r\x00")
            for item in value
        )
        or sum(map(len, value)) > 8192
    ):
        return "invalid_backend_parameters"
    if has_credential_arguments(value):
        return "redacted_secret"
    if any(_PLUGIN_OPTION.search(item) for item in value):
        # A backend plugin path loads executable code on the Worker. It is not a
        # tuning value, so it stays outside saved and replayable configuration.
        return "unsafe_value"
    if backend is not None and not isinstance(backend, str):
        return "invalid_backend_parameters"
    arguments = backend_parameter_items(value)
    if arguments is None:
        return "invalid_backend_parameters"
    for name, argument in arguments:
        root, _, path = name.partition(".")
        if root != "compilation-config":
            continue
        if argument is None:
            if not path:
                continue
            parsed = True
        else:
            try:
                parsed = strict_json_loads(argument)
            except JSONDecodeError:
                if not path or argument.lstrip().startswith(("{", "[", '"')):
                    return "invalid_backend_parameters"
                parsed = argument
            except (ValueError, TypeError, RecursionError):
                return "invalid_backend_parameters"
        for field in reversed(path.split(".")) if path else ():
            parsed = {field: parsed}
        if (
            redact_sensitive_fields(parsed) != parsed
            or redact_url_credentials(parsed, preserve_locations=True) != parsed
        ):
            return "redacted_secret"
        if _compilation_loads_code(parsed):
            return "unsafe_value"
    return None


def backend_parameter_items(value: list[str]) -> list[tuple[str, str | None]] | None:
    """Parse the saved argv grammar without deciding engine option semantics."""
    arguments = []
    seen: set[str] = set()
    index = 0
    while index < len(value):
        match = _OPTION.fullmatch(value[index])
        if match is None:
            return None
        name, argument = match.groups()
        logical_name = "enforce-eager" if name == "no-enforce-eager" else name
        if logical_name in seen:
            return None
        seen.add(logical_name)
        index += 1
        if (
            argument is None
            and index < len(value)
            and not value[index].startswith("--")
        ):
            argument = value[index]
            index += 1
        arguments.append((name, argument))
    return arguments


def _compilation_loads_code(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    # vLLM imports these two top-level callable settings. Unknown fields are
    # ordinary data; their spelling does not establish that they load code.
    backend = value.get("backend")
    return bool(value.get("inductor_passes")) or (
        isinstance(backend, str) and any(character in backend for character in "./\\:")
    )


def environment_issue(value: Any) -> str | None:
    """Keep process settings that survive structural checks.

    Names and values belong to the deployment target. Values remain single-line
    strings; serialization does not prove that a process supports or used them.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        return "invalid_environment"
    for name in value:
        if not isinstance(name, str) or not name:
            return "invalid_environment"
        # Open names still have to be usable as process variables. A name with
        # an equals sign or a control character cannot be exported at all.
        if "\n" in name or "\r" in name or "\x00" in name or "=" in name:
            return "invalid_environment"
    for setting in value.values():
        if not isinstance(setting, str):
            return "invalid_environment"
        if "\n" in setting or "\r" in setting or "\x00" in setting:
            return "invalid_environment"
    return None


def metadata_replayable(value: Any) -> bool:
    """Accept only typed CLI provenance and the observed context-length hint.

    Provenance remains ordinary data. It never replaces plan hashes, receipts,
    live deployment identity, or server-side authorization.
    """
    if value is None:
        return True
    if not isinstance(value, dict) or len(value) > 6:
        return False
    for key, item in value.items():
        if key == "max_model_len":
            if type(item) is not int or not 0 < item <= 2**31 - 1:
                return False
        elif key in _META_NAMES:
            if not isinstance(item, str) or _NAME.fullmatch(item) is None:
                return False
        elif key == "gpustack_control_plan_hash":
            if not isinstance(item, str) or _HASH.fullmatch(item) is None:
                return False
        elif key == "gpustack_control_plan_id":
            if not isinstance(item, str) or _PLAN_ID.fullmatch(item) is None:
                return False
        elif key == "gpustack_control_selection":
            if not isinstance(item, str) or item not in {"recommended", "fallback"}:
                return False
        else:
            return False
    return True
