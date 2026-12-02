"""Shared runtime context built once per CLI invocation."""

from __future__ import annotations

import shlex
from argparse import Namespace
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from .errors import CLIError

if TYPE_CHECKING:
    from .config import Settings


def build_client(*args: Any, **kwargs: Any) -> Any:
    """Lazily import and construct a GPUStack client."""
    from ..clients.gpustack_client import build_client as _build_client

    return _build_client(*args, **kwargs)


def load_settings(*args: Any, **kwargs: Any) -> Settings:
    """Lazily import and load CLI settings."""
    from .config import load_settings as _load_settings

    return _load_settings(*args, **kwargs)


def environment_identity(settings: Settings | None) -> dict[str, Any]:
    if settings is None:
        return {}
    identity: dict[str, Any] = {}
    if settings.gpustack_url:
        from .urls import derive_public_server_base

        identity["server_url"] = derive_public_server_base(settings.gpustack_url)
    if settings.gpustack_organization_id is not None:
        identity["organization_id"] = str(settings.gpustack_organization_id)
        identity["requested_organization_id"] = str(settings.gpustack_organization_id)
    if settings.profile is not None:
        identity["profile"] = settings.profile
    if settings.sources:
        identity["configuration_sources"] = dict(settings.sources)
    return identity


@dataclass(slots=True)
class CLIContext:
    """Values shared across command handlers."""

    settings: Settings | None
    output: str
    pretty: bool
    debug: bool
    command: str
    version: str
    client_builder: Callable[[Settings], Any]
    _clients: list[Any] = field(default_factory=list, init=False, repr=False)

    def track_client(self, client: Any) -> Any:
        self._clients.append(client)
        return client

    def close(self) -> None:
        clients = list(self._clients)
        self._clients.clear()
        for client in reversed(clients):
            close_method = getattr(client, "close", None)
            if callable(close_method):
                with suppress(Exception):
                    close_method()

    def __enter__(self) -> CLIContext:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def create_context(
    args: Namespace,
    *,
    command: str,
    version: str,
    require_settings: bool = False,
) -> CLIContext:
    """Build a runtime context from parsed CLI arguments."""

    output_mode = getattr(args, "output", "json")
    pretty = bool(getattr(args, "pretty", False) or output_mode == "pretty")

    settings: Settings | None = None
    if require_settings:
        settings = load_required_settings(args)

    context = CLIContext(
        settings=settings,
        output=output_mode,
        pretty=pretty,
        debug=bool(getattr(args, "debug", False)),
        command=command,
        version=version,
        client_builder=build_client,
    )

    def tracked_builder(client_settings: Settings) -> Any:
        return context.track_client(build_client(client_settings))

    context.client_builder = tracked_builder
    return context


def follow_up_prefix(args: Namespace, settings: Settings | None) -> tuple[str, ...]:
    """Carry the selected credential profile without putting credentials in argv."""
    prefix = ["gpustackctl"]
    if getattr(args, "no_input", False):
        prefix.append("--no-input")
    if args.profile is not None:
        prefix.extend(("--profile", args.profile))
    organization_id = args.organization_id
    if organization_id is None and settings is not None:
        organization_id = settings.gpustack_organization_id
    if organization_id is not None:
        prefix.extend(("--organization-id", str(organization_id)))
    return tuple(prefix)


@contextmanager
def scoped_follow_up_errors(prefix: tuple[str, ...]) -> Iterator[None]:
    """Scope generated recovery hints before the enclosing receipt writer runs."""
    try:
        yield
    except CLIError as error:
        if prefix != ("gpustackctl",):
            for details in (error.details, error.data):
                for field in (
                    "suggested_commands",
                    "recovery_commands",
                    "continuation_commands",
                ):
                    if field in details:
                        details[field] = [
                            _scope_command(command, prefix)
                            for command in details[field]
                        ]
                if "recovery_command" in details:
                    details["recovery_command"] = _scope_command(
                        details["recovery_command"], prefix
                    )
                for action in details.get("next_actions", []):
                    if isinstance(action, dict) and "commands" in action:
                        action["commands"] = [
                            _scope_command(command, prefix)
                            for command in action["commands"]
                        ]
        raise


def _scope_command(command: str, prefix: tuple[str, ...]) -> str:
    # Only CLI-generated command fields enter here, never plans, logs or source text.
    try:
        words = shlex.split(command)
    except ValueError:
        # Keep the original failure report if a legacy hint is not shell-parseable.
        return command
    assignments = []
    index = 0
    while index < len(words) and words[index].startswith(
        ("GPUSTACK_URL=", "GPUSTACK_ORGANIZATION_ID=")
    ):
        name, _, value = words[index].partition("=")
        assignments.append(f"{name}={shlex.quote(value)}")
        index += 1
    if index == len(words) or words[index] != "gpustackctl":
        return command
    existing_options = words[index + 1 :]
    added: list[str] = []
    pos = 1
    while pos < len(prefix):
        option = prefix[pos]
        takes_value = option in {"--profile", "--organization-id"} and pos + 1 < len(
            prefix
        )
        already_present = any(
            item == option or item.startswith(option + "=") for item in existing_options
        )
        if not already_present:
            added.append(option)
            if takes_value:
                added.append(prefix[pos + 1])
        pos += 2 if takes_value else 1
    if not added:
        return command
    return " ".join(
        [*assignments, shlex.join([words[index], *added, *existing_options])]
    )


def load_required_settings(args: Namespace) -> Settings:
    """Load and validate settings for a command that needs GPUStack."""
    from .config import validate_settings

    settings = load_settings(profile=getattr(args, "profile", None))
    organization_id = getattr(args, "organization_id", None)
    if organization_id is not None:
        settings = replace(
            settings,
            gpustack_organization_id=str(organization_id),
            sources={
                **settings.sources,
                "organization_id": "argument:--organization-id",
            },
        )
    validate_settings(settings)
    return settings
