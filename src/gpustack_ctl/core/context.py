"""Shared runtime context built once per CLI invocation."""

from __future__ import annotations

import shlex
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from .errors import CLIError
from .value_utils import derive_public_server_base

if TYPE_CHECKING:
    from .config import Settings

_FOLLOW_KEYS = ("suggested_commands", "recovery_commands", "continuation_commands")


def build_client(*args: Any, **kwargs: Any) -> Any:
    """Lazily import and construct a GPUStack client."""
    from ..clients.gpustack_client import build_client as _build

    return _build(*args, **kwargs)


def load_settings(*args: Any, **kwargs: Any) -> Settings:
    """Lazily import and load CLI settings."""
    from .config import load_settings as _load

    return _load(*args, **kwargs)


def environment_identity(settings: Settings | None) -> dict[str, Any]:
    """Project safe server and organization metadata from active settings."""
    if settings is None:
        return {}
    ident: dict[str, Any] = {}
    if settings.gpustack_url:
        ident["server_url"] = derive_public_server_base(settings.gpustack_url)
    if (org := settings.gpustack_organization_id) is not None:
        ident["organization_id"] = ident["requested_organization_id"] = str(org)
    if settings.profile is not None:
        ident["profile"] = settings.profile
    if settings.sources:
        ident["configuration_sources"] = dict(settings.sources)
    return ident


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
        clients, self._clients = list(self._clients), []
        for c in reversed(clients):
            if callable(fn := getattr(c, "close", None)):
                with suppress(Exception):
                    fn()

    def __enter__(self) -> CLIContext:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def create_context(
    args: Any, *, command: str, version: str, require_settings: bool = False
) -> CLIContext:
    """Build a runtime context from parsed CLI arguments."""
    out = getattr(args, "output", "json")
    pretty = bool(getattr(args, "pretty", False) or out == "pretty")
    dbg = bool(getattr(args, "debug", False))
    st = load_required_settings(args) if require_settings else None
    ctx = CLIContext(st, out, pretty, dbg, command, version, build_client)
    ctx.client_builder = lambda s: ctx.track_client(build_client(s))
    return ctx


def follow_up_prefix(args: Any, settings: Settings | None) -> tuple[str, ...]:
    """Carry the selected profile and org scope without putting secrets in argv."""
    pfx = ["gpustackctl"]
    if getattr(args, "no_input", False):
        pfx.append("--no-input")
    if (prof := getattr(args, "profile", None)) is not None:
        pfx.extend(("--profile", str(prof)))
    org = getattr(args, "organization_id", None)
    if org is None and settings is not None:
        org = settings.gpustack_organization_id
    if org is not None:
        pfx.extend(("--organization-id", str(org)))
    return tuple(pfx)


@contextmanager
def scoped_follow_up_errors(prefix: tuple[str, ...]) -> Iterator[None]:
    """Scope recovery command hints on raised CLIErrors."""
    if prefix == ("gpustackctl",):
        yield
        return
    try:
        yield
    except CLIError as err:
        sc = _scope_command
        for bag in (err.details, err.data):
            for k in _FOLLOW_KEYS:
                if k in bag:
                    bag[k] = [sc(c, prefix) for c in bag[k]]
            if "recovery_command" in bag:
                bag["recovery_command"] = sc(bag["recovery_command"], prefix)
            for act in bag.get("next_actions", []):
                if isinstance(act, dict) and "commands" in act:
                    act["commands"] = [sc(c, prefix) for c in act["commands"]]
        raise


def _scope_command(cmd: str, pfx: tuple[str, ...]) -> str:
    with suppress(ValueError):
        words = shlex.split(cmd)
        assigns, idx = [], 0
        env_p = ("GPUSTACK_URL=", "GPUSTACK_ORGANIZATION_ID=")
        while idx < len(words) and words[idx].startswith(env_p):
            n, _, v = words[idx].partition("=")
            assigns.append(f"{n}={shlex.quote(v)}")
            idx += 1
        if idx < len(words) and words[idx] == "gpustackctl":
            ex, add, pos = words[idx + 1 :], [], 1
            while pos < len(pfx):
                opt = pfx[pos]
                tv = opt in {"--profile", "--organization-id"} and pos + 1 < len(pfx)
                if not any(i == opt or i.startswith(opt + "=") for i in ex):
                    add.extend((opt, pfx[pos + 1]) if tv else (opt,))
                pos += 2 if tv else 1
            if add:
                return " ".join([*assigns, shlex.join([words[idx], *add, *ex])])
    return cmd


def load_required_settings(args: Any) -> Settings:
    """Load and validate settings for a command that requires GPUStack access."""
    from .config import validate_settings

    st = load_settings(profile=getattr(args, "profile", None))
    if (org := getattr(args, "organization_id", None)) is not None:
        srcs = {**st.sources, "organization_id": "argument:--organization-id"}
        st = replace(st, gpustack_organization_id=str(org), sources=srcs)
    validate_settings(st)
    return st
