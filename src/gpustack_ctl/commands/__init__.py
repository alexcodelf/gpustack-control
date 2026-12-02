"""CLI command groups."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["access", "backends", "capabilities", "deploy", "models", "routes"]

_SUBMODULES = frozenset(
    {
        "access",
        "api_keys",
        "backends",
        "capabilities",
        "clusters",
        "completion",
        "configuration",
        "deploy",
        "instances",
        "inventory",
        "model_evaluations",
        "model_providers",
        "models",
        "rollouts",
        "route_targets",
        "routes",
        "status",
    }
)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
