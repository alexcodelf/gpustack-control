"""Build JSON Schemas and side-effect metadata from registered CLI parsers."""

from __future__ import annotations

import argparse
import difflib
import json
from typing import Any

from .api_surface import CLI_WRITE_RESTRICTIONS
from .control_input import positive_id, positive_int

SCHEMA_DRAFT_URL = "https://json-schema.org/draft/2020-12/schema"

GLOBAL_OPTION_DESTS: frozenset[str] = frozenset(
    {
        "output",
        "pretty",
        "wide",
        "compact",
        "no_input",
        "debug",
        "jq",
        "profile",
        "organization_id",
    }
)

_LOCAL_READ_COMMANDS: frozenset[str] = frozenset(
    {"completion", "config get", "config list", "models snapshot show"}
)
_LOCAL_WRITE_COMMANDS: frozenset[str] = frozenset(
    {"configure", "config use", "config clear-key", "config delete"}
)
_EVALUATION_COMMANDS: frozenset[str] = frozenset({"deploy evaluate"})
_INFERENCE_COMMANDS: frozenset[str] = frozenset(
    {
        "models smoke",
        "models benchmark",
        "models runtime verify",
        "models restore-verify",
    }
)
_MIXED_COMMANDS: frozenset[str] = frozenset(
    {"deploy", "deploy plan", "models rollout apply"}
)

_OMIT = object()


def _safe_json_default(value: Any) -> Any:
    if value is argparse.SUPPRESS:
        return _OMIT
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, dict)):
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            return _OMIT
        return value
    return _OMIT


def _scalar_type_schema(action: argparse.Action) -> dict[str, Any]:
    if action.type in (positive_id, positive_int):
        return {"type": "integer", "minimum": 1}
    if action.type is int:
        return {"type": "integer"}
    if action.type is float:
        return {"type": "number"}
    if getattr(action.type, "__name__", "") == "_positive_seconds":
        return {"type": "number", "exclusiveMinimum": 0}
    return {"type": "string"}


def _schema_for_action_group(
    actions: list[argparse.Action],
    *,
    help_text: str | None,
    default_value: Any,
) -> tuple[str, dict[str, Any], list[Any] | None]:
    primary = next((a for a in actions if a.option_strings), actions[0])
    choices: list[Any] | None = None
    for candidate in actions:
        if candidate.choices:
            choices = [
                c if isinstance(c, (bool, int, float, str)) else str(c)
                for c in candidate.choices
            ]
            break

    is_bool = any(
        isinstance(a, (argparse._StoreTrueAction, argparse._StoreFalseAction))
        for a in actions
    )
    if is_bool:
        arg_type = "boolean"
        prop: dict[str, Any] = {"type": "boolean"}
    elif any(isinstance(a, argparse._CountAction) for a in actions):
        arg_type = "integer"
        prop = {"type": "integer", "minimum": 0}
    else:
        item_action = next(
            (a for a in actions if a.type is not None),
            primary,
        )
        scalar = _scalar_type_schema(item_action)
        if choices is not None:
            scalar["enum"] = choices
        nargs = primary.nargs
        is_array = any(isinstance(a, argparse._AppendAction) for a in actions) or (
            nargs in {"+", "*"} or (isinstance(nargs, int) and nargs > 1)
        )
        if is_array:
            arg_type = "array"
            prop = {"type": "array", "items": scalar}
            if nargs == "+":
                prop["minItems"] = 1
            elif isinstance(nargs, int) and nargs > 1:
                prop["minItems"] = nargs
                prop["maxItems"] = nargs
        else:
            arg_type = str(scalar["type"])
            prop = scalar

    if help_text:
        prop["description"] = help_text
    if default_value is not _OMIT and default_value is not None:
        prop["default"] = default_value
    return arg_type, prop, choices


def _group_index_map(
    parser: argparse.ArgumentParser,
) -> tuple[dict[int, int], dict[int, bool]]:
    action_to_group: dict[int, int] = {}
    group_required: dict[int, bool] = {}
    for index, group in enumerate(parser._mutually_exclusive_groups):
        group_required[index] = bool(group.required)
        for member in group._group_actions:
            action_to_group[id(member)] = index
    return action_to_group, group_required


def extract_parser_schema(
    parser: argparse.ArgumentParser,
    *,
    include_dests: frozenset[str] | None = None,
    exclude_dests: frozenset[str] = frozenset(),
    compact: bool = False,
    include_schema_url: bool = True,
) -> dict[str, Any]:
    """Extract a Draft 2020-12 JSON Schema and structured option metadata."""

    grouped_actions: dict[str, list[argparse.Action]] = {}
    for action in parser._actions:
        if isinstance(
            action,
            (argparse._HelpAction, argparse._VersionAction, argparse._SubParsersAction),
        ):
            continue
        if action.help is argparse.SUPPRESS:
            continue
        if include_dests is not None and action.dest not in include_dests:
            continue
        if action.dest in exclude_dests:
            continue
        grouped_actions.setdefault(action.dest, []).append(action)

    action_to_group, group_required = _group_index_map(parser)
    dests_by_group: dict[int, set[str]] = {}
    for dest, actions in grouped_actions.items():
        for action in actions:
            group_idx = action_to_group.get(id(action))
            if group_idx is not None:
                dests_by_group.setdefault(group_idx, set()).add(dest)

    properties: dict[str, dict[str, Any]] = {}
    required: list[str] = []
    options: list[dict[str, Any]] = []
    compact_flags: dict[str, list[str]] = {}
    mx_groups: dict[int, list[str]] = {}

    for dest, actions in grouped_actions.items():
        flags = [flag for action in actions for flag in action.option_strings]
        positional = any(not action.option_strings for action in actions)
        help_text = next(
            (
                " ".join(action.help.split())
                for action in actions
                if isinstance(action.help, str) and action.help.strip()
            ),
            None,
        )
        default_value: Any = _OMIT
        for action in actions:
            candidate = _safe_json_default(action.default)
            if candidate is not _OMIT:
                default_value = candidate
                if candidate is not None:
                    break

        group_ids = sorted(
            {
                action_to_group[id(action)]
                for action in actions
                if id(action) in action_to_group
            }
        )
        group_id = group_ids[0] if len(group_ids) == 1 else None
        is_required = any(bool(action.required) for action in actions) or (
            group_id is not None
            and group_required.get(group_id, False)
            and len(dests_by_group.get(group_id, set())) == 1
        )
        if group_id is not None:
            mx_groups.setdefault(group_id, []).append(dest)

        arg_type, prop, choices = _schema_for_action_group(
            actions,
            help_text=None if compact else help_text,
            default_value=default_value,
        )
        properties[dest] = prop
        if is_required:
            required.append(dest)

        if compact:
            default_flag = f"--{dest.replace('_', '-')}"
            if positional:
                compact_flags[dest] = ["<positional>", *flags]
            elif flags != [default_flag]:
                compact_flags[dest] = flags
        else:
            nargs = next(
                (action.nargs for action in actions if action.nargs is not None),
                None,
            )
            option_entry: dict[str, Any] = {
                "name": dest,
                "flags": flags,
                "positional": positional,
                "required": is_required,
                "type": arg_type,
            }
            if choices is not None:
                option_entry["choices"] = choices
            if default_value is not _OMIT:
                option_entry["default"] = default_value
            if nargs is not None:
                option_entry["nargs"] = nargs
            if group_id is not None:
                option_entry["mutually_exclusive_group"] = group_id
            if help_text:
                option_entry["help"] = help_text
            options.append(option_entry)

    arguments_schema: dict[str, Any] = {}
    if include_schema_url:
        arguments_schema["$schema"] = SCHEMA_DRAFT_URL
    arguments_schema["type"] = "object"
    arguments_schema["properties"] = properties
    if required or not compact:
        arguments_schema["required"] = required
    arguments_schema["additionalProperties"] = False

    result: dict[str, Any] = {"arguments_schema": arguments_schema}
    if compact:
        if compact_flags:
            result["flags"] = compact_flags
    else:
        result["options"] = options
    multi_dest_groups = [
        {
            "group": group_id,
            "required": group_required.get(group_id, False),
            "arguments": dests,
        }
        for group_id, dests in sorted(mx_groups.items())
        if len(dests) > 1
    ]
    if multi_dest_groups:
        result["mutually_exclusive_groups"] = multi_dest_groups
    return result


def classify_side_effect(
    command: str, parser: argparse.ArgumentParser
) -> dict[str, Any]:
    """Return side-effect, confirmation, and settings metadata for one leaf parser."""

    has_yes = parser.get_default("confirmation") == "yes" or command == "deploy"
    has_confirm = "--confirm" in parser._option_string_actions
    if has_yes:
        confirmation = "yes"
    elif has_confirm:
        confirmation = "confirm"
    else:
        confirmation = "none"

    if command in _LOCAL_READ_COMMANDS:
        effect = "local"
    elif command in _LOCAL_WRITE_COMMANDS:
        effect = "local_write"
    elif command in _EVALUATION_COMMANDS:
        effect = "evaluation"
    elif command in _INFERENCE_COMMANDS:
        effect = "inference"
    elif command in _MIXED_COMMANDS:
        effect = "mixed"
    elif confirmation in {"yes", "confirm"}:
        effect = "write"
    else:
        effect = "read"

    requires_setting_default = parser.get_default("requires_settings")
    if callable(requires_setting_default):
        requires_settings: bool | str = "conditional"
    else:
        requires_settings = bool(requires_setting_default)

    return {
        "effect": effect,
        "confirmation": confirmation,
        "requires_settings": requires_settings,
    }


def suggest_commands(unknown: str, registered: list[str]) -> list[str]:
    """Suggest close or matching registered commands without guessing execution."""
    matches = difflib.get_close_matches(unknown, registered, n=3, cutoff=0.5)
    return [
        f"gpustackctl capabilities --local --schema --command {json.dumps(m)}"
        for m in matches
    ]


def _matches_command_filter(command: str, command_filter: str) -> bool:
    return command == command_filter or command.startswith(f"{command_filter} ")


def build_local_command_entries(
    root_parser: argparse.ArgumentParser,
    *,
    iter_parsers_fn: Any,
    include_schema: bool = False,
    command_filter: str | None = None,
    full_schema: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, list[str]]:
    """Build local command capability entries and optional global options schema."""

    registered_paths: list[tuple[str, argparse.ArgumentParser]] = []
    for parser, path in iter_parsers_fn(root_parser):
        if parser.get_default("handler") is None or not path:
            continue
        registered_paths.append((" ".join(path), parser))

    all_commands = [cmd for cmd, _ in registered_paths]
    matched_paths = (
        [
            (cmd, parser)
            for cmd, parser in registered_paths
            if _matches_command_filter(cmd, command_filter)
        ]
        if command_filter is not None
        else registered_paths
    )
    if command_filter is not None and not matched_paths:
        return [], None, all_commands

    compact_schema = include_schema and not full_schema
    entries: list[dict[str, Any]] = []
    for command, parser in matched_paths:
        description = (parser.description or "").split("\n", 1)[0]
        entry: dict[str, Any] = {
            "command": command,
            "description": description,
        }
        if not compact_schema:
            entry["help_command"] = f"gpustackctl {command} --help"
        if command in CLI_WRITE_RESTRICTIONS:
            entry["execution_restriction"] = {
                "status": "blocked",
                "reason": CLI_WRITE_RESTRICTIONS[command],
            }
        if include_schema or command_filter is not None:
            entry["side_effect"] = classify_side_effect(command, parser)
        if include_schema:
            schema_info = extract_parser_schema(
                parser,
                exclude_dests=GLOBAL_OPTION_DESTS,
                compact=compact_schema,
                include_schema_url=not compact_schema,
            )
            entry.update(schema_info)
        entries.append(entry)

    global_options = (
        extract_parser_schema(
            root_parser,
            include_dests=GLOBAL_OPTION_DESTS,
            compact=compact_schema,
            include_schema_url=True,
        )
        if include_schema
        else None
    )
    return entries, global_options, all_commands
