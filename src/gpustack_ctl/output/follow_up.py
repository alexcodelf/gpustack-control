"""Project existing operation facts into a stable, non-executable follow-up view."""

from __future__ import annotations

import shlex
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ..core.api_surface import public_api_surface

_PREFIX = ContextVar("gpustack_follow_up_prefix", default=("gpustackctl",))
_TARGET_FIELDS = (
    "server_url",
    "profile",
    "requested_organization_id",
    "organization_id",
    "model_id",
    "model_name",
    "cluster_id",
    "route_id",
    "route_name",
    "effective_name",
)
_ARTIFACT_FIELDS = {
    "plan_file": "plan",
    "source_plan_file": "source_plan",
    "snapshot_file": "snapshot",
    "rollout_file": "rollout",
    "result_file": "result",
}
_COMMAND_LISTS = ("suggested_commands", "recovery_commands", "continuation_commands")
_COMMAND_FIELDS = ("recovery_command", "next_action", "help_command")


def _effects() -> dict[str, str]:
    result = {}
    for entry in public_api_surface()["entries"]:
        words = entry["command"].split()
        for action in words[-1].split("/"):
            result[" ".join([*words[:-1], action])] = entry["kind"]
    for command in tuple(result):
        if command.split()[-1] in {
            "list",
            "get",
            "status",
            "wait",
            "logs",
            "files",
        }:
            result[command] = "read"
    result["access show"] = "read"
    for command in (
        "access create",
        "api-keys create",
        "api-keys update",
        "api-keys delete",
        "workers update",
        "configure",
        "config use",
        "config clear-key",
        "config delete",
    ):
        result[command] = "write"
    for command in ("models rollout plan", "models restore-plan"):
        result[command] = "read"
    for command in (
        "config get",
        "config list",
        "config check",
        "config whoami",
        "models snapshot show",
    ):
        result[command] = "read"
    return result


_EFFECTS = _effects()


def _help_targets(effects: dict[str, str]) -> frozenset[str]:
    targets = {
        "",
        "completion",
        "status",
        "deploy",
        "models",
        "instances",
        "access",
        "capabilities",
        "configure",
        "config",
        "routes",
        "route-targets",
        "model-providers",
        "api-keys",
        "clusters",
        "workers",
        "gpu-devices",
        "backends",
    }
    for command in effects:
        parts = command.split()
        for end in range(1, len(parts) + 1):
            targets.add(" ".join(parts[:end]))
    return frozenset(targets)


_HELP_TARGETS = _help_targets(_EFFECTS)


@contextmanager
def follow_up_scope(prefix: tuple[str, ...]) -> Iterator[None]:
    token = _PREFIX.set(prefix)
    try:
        yield
    finally:
        _PREFIX.reset(token)


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _command(value: Any, prefix: tuple[str, ...]) -> tuple[str, str] | None:
    if not isinstance(value, str):
        return None
    try:
        words = shlex.split(value)
    except ValueError:
        return None
    # Existing hints may pin the environment with literal assignments.
    environment = []
    index = 0
    if any(word in {"|", "||", "&&", ";", ">", ">>", "<"} for word in words):
        return None
    while len(words) > index and words[index].startswith(
        ("GPUSTACK_URL=", "GPUSTACK_ORGANIZATION_ID=")
    ):
        name, _, value = words[index].partition("=")
        environment.append(f"{name}={shlex.quote(value)}")
        index += 1
    if len(words) <= index or words[index] != "gpustackctl":
        return None
    words = [words[index], *words[index + 1 :]]
    index = 1
    while index < len(words) and words[index].startswith("-"):
        option = words[index]
        if option in {"--profile", "--organization-id", "--output", "-o"}:
            index += 2
        elif option in {"--no-input", "--pretty", "--debug"} or option.startswith(
            ("--profile=", "--organization-id=", "--output=")
        ):
            index += 1
        elif index == len(words) - 1 and option in {"--help", "-h"}:
            break
        else:
            return None
    if index < len(words) and words[-1] in {"--help", "-h"}:
        sub_words = words[index:-1]
        if all(not token.startswith("-") for token in sub_words) and (
            " ".join(sub_words) in _HELP_TARGETS
        ):
            return " ".join([*environment, shlex.join(words)]), "read"
        return None
    effect = next(
        (
            _EFFECTS[" ".join(words[index : index + size])]
            for size in (3, 2, 1)
            if " ".join(words[index : index + size]) in _EFFECTS
        ),
        None,
    )
    if effect is None:
        return None
    existing_options = words[1:]
    added = []
    for option in ("--no-input", "--profile", "--organization-id"):
        if option not in prefix or any(
            item == option or item.startswith(option + "=") for item in existing_options
        ):
            continue
        position = prefix.index(option)
        added.append(option)
        if option != "--no-input":
            added.append(prefix[position + 1])
    command = shlex.join([words[0], *added, *words[1:]])
    return " ".join([*environment, command]), effect


def attach_follow_up(payload: dict, *, prefix: tuple[str, ...] | None = None) -> dict:
    """Add metadata from known result fields without interpreting arbitrary content."""
    prefix = _PREFIX.get() if prefix is None else prefix
    data = _mapping(payload.get("data"))
    meta = dict(_mapping(payload.get("meta")))
    errors = payload.get("errors")
    first_error = _mapping(errors[0]) if isinstance(errors, list) and errors else {}
    details = _mapping(first_error.get("details"))
    sources = [("data", data), ("errors[0].details", details)]
    snapshot = _mapping(data.get("snapshot"))
    plan = _mapping(data.get("plan"))
    rollout_spec = _mapping(_mapping(data.get("rollout")).get("spec"))
    restart = _mapping(data.get("restart"))
    previous_target = _mapping(_mapping(meta.get("follow_up")).get("target"))
    target = {
        key: value
        for key, value in previous_target.items()
        if key in _TARGET_FIELDS
        and isinstance(value, (str, int))
        and not isinstance(value, bool)
    }
    for source in (
        meta.get("environment"),
        data.get("target_identity"),
        data.get("identity"),
        details.get("identity"),
        snapshot.get("identity"),
        plan.get("target_identity"),
        rollout_spec.get("identity"),
    ):
        for key, value in _mapping(source).items():
            if (
                key in _TARGET_FIELDS
                and isinstance(value, (str, int))
                and not isinstance(value, bool)
            ):
                target[key] = value
    for resource, field in (
        ("model", "model_id"),
        ("route", "route_id"),
        ("cluster", "cluster_id"),
    ):
        item = _mapping(data.get(resource))
        if not item and resource == "model":
            item = _mapping(data.get("model_after"))
            if not item:
                item = _mapping(
                    _mapping(restart.get("resumed") or restart.get("stopped")).get(
                        "model_after"
                    )
                )
        if type(item.get("id")) is int:
            target.setdefault(field, item["id"])
        if resource == "route" and type(item.get("route_id")) is int:
            target.setdefault("route_id", item["route_id"])
        if resource == "model" and type(item.get("cluster_id")) is int:
            target.setdefault("cluster_id", item["cluster_id"])
        if isinstance(item.get("name"), str):
            target.setdefault(
                "model_name"
                if resource == "model"
                else "route_name"
                if resource == "route"
                else "cluster_name",
                item["name"],
            )
    artifacts, actions = [], []
    seen_artifacts, seen_commands = set(), set()
    for source_name, source in [("meta", meta), *sources]:
        for field, kind in _ARTIFACT_FIELDS.items():
            path = source.get(field)
            if isinstance(path, str) and path and (kind, path) not in seen_artifacts:
                seen_artifacts.add((kind, path))
                artifacts.append(
                    {"kind": kind, "path": path, "source": f"{source_name}.{field}"}
                )
    hints = []
    for source_name, source in [*sources, ("meta", meta)]:
        for field in _COMMAND_LISTS:
            values = source.get(field)
            if isinstance(values, list):
                hints.extend((value, f"{source_name}.{field}") for value in values)
        hints.extend(
            (source.get(field), f"{source_name}.{field}") for field in _COMMAND_FIELDS
        )
        values = source.get("next_actions")
        if isinstance(values, list):
            for action in values:
                action = _mapping(action)
                hints.append((action.get("command"), f"{source_name}.next_actions"))
                if isinstance(action.get("commands"), list):
                    hints.extend(
                        (value, f"{source_name}.next_actions")
                        for value in action["commands"]
                    )
    for value, source in hints:
        command = _command(value, prefix)
        if command is not None and command[0] not in seen_commands:
            seen_commands.add(command[0])
            actions.append(
                {"command": command[0], "effect": command[1], "source": source}
            )
    reason = details.get("reason") or first_error.get("code") or data.get("reason")
    if reason is None and data.get("status") == "blocked":
        blockers = data.get("blockers")
        reason = (
            _mapping(blockers[0]).get("code")
            if isinstance(blockers, list) and blockers
            else None
        )
    if reason is None:
        blockers = details.get("blockers")
        reason = (
            _mapping(blockers[0]).get("code")
            if isinstance(blockers, list) and blockers
            else None
        )
    outcome = details.get("request_outcome", data.get("request_outcome"))
    meta["follow_up"] = {
        "version": 1,
        "target": target,
        "reason": reason if isinstance(reason, str) else None,
        "request_outcome": (
            outcome
            if isinstance(outcome, str)
            and outcome in {"not_sent", "succeeded", "failed", "unknown"}
            else None
        ),
        "artifacts": artifacts,
        "actions": actions,
        "authorization": "not_granted",
    }
    return {**payload, "meta": meta}
