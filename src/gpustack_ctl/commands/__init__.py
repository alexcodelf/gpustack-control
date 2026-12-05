"""CLI command groups and lazy compatibility namespaces."""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

__all__ = ["access", "backends", "capabilities", "deploy", "models", "routes"]

_SUBS = "access api_keys backends capabilities clusters completion configuration deploy instances inventory model_providers models rollouts route_targets routes status"
_RESS = "access api_keys backends clusters instances inventory model_providers route_targets routes"
_MOD_S = "_models_files _models_discovery _model_update_options _models_parsers"
_ST = {"register": "register_status", "handle": "handle_status"}
_ST["_format_summary"] = "_format_status_summary"
_EV = {"register": "register_evaluate", "handle_evaluate": "handle_evaluate"}
_ALIASES = {
    "status": ("configuration", "", _ST),
    "model_evaluations": ("deploy", "", _EV),
}
_ALIASES |= {k: ("models", "", {}) for k in _MOD_S.split()}
_ALIASES |= {r: ("resources", r, {}) for r in _RESS.split()}
_OWN_S = "_target _prefix _map _orig __name__ __loader__ __package__ __spec__"


class _AliasModule(types.ModuleType):
    def __init__(self, full: str, tgt: str, pfx: str, m: dict[str, str]) -> None:
        super().__init__(full)
        self._target, self._prefix, self._map = tgt, pfx, m
        self._orig: dict[tuple[int, str], list[Any]] = {}

    def _res(self, a: str) -> tuple[Any, str]:
        mod = importlib.import_module(f".{self._target}", __package__)
        pn = f"{self._prefix}_{a}"
        nm = self._map.get(a) or (pn if self._prefix and hasattr(mod, pn) else a)
        return mod, nm

    def __getattr__(self, a: str) -> Any:
        return getattr(*self._res(a))

    def __setattr__(self, a: str, v: Any) -> None:
        if a in _OWN_S.split():
            super().__setattr__(a, v)
            return
        mod, nm = self._res(a)
        if hasattr(mod, nm):
            self._orig.setdefault((id(mod), nm), []).append(getattr(mod, nm))
        setattr(mod, nm, v)

    def __delattr__(self, a: str) -> None:
        mod, nm = self._res(a)
        if stk := self._orig.get((id(mod), nm)):
            setattr(mod, nm, stk.pop())
        else:
            delattr(mod, nm)


for _a, (_t, _p, _m) in _ALIASES.items():
    _fn = f"{__name__}.{_a}"
    sys.modules.setdefault(_fn, _AliasModule(_fn, _t, _p, _m))


def __getattr__(name: str) -> Any:
    if name in _ALIASES:
        mod = sys.modules[f"{__name__}.{name}"]
    elif name in _SUBS.split():
        mod = importlib.import_module(f".{name}", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = mod
    return mod
