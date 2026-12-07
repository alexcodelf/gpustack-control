"""Capability discovery command."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import Any

from . import _helpers as _h

_OPTS = "--local ;; act=bool ;; List registered commands and any CLI write restrictions without loading settings or contacting Server. || --schema ;; act=bool ;; Include per-command argument JSON Schemas and side-effect metadata; requires --local. || --full-schema ;; act=bool ;; Include full per-option metadata and descriptions in --local --schema output; requires --local --schema. || --command ;; dest=target_command def=NONE mv=COMMAND ;; Filter local capability output to a registered command path or command-group prefix; requires --local. || --resource ;; ch=models ;; Query request fields for this resource; requires --operation. || --operation ;; ch=update ;; Query this operation's request schema without reading inventories; requires --resource. || --field ;; ;; Select one exact top-level request field, including its nested schema. || --model ;; ;; Exact model reference; do not pass a guessed id. || --source ;; ch=catalog,huggingface,modelscope,local_path ;; Source for the exact --model reference. || @mx || --cluster-id ;; t=pid ;; Restrict evidence to one positive numeric cluster ID. || --cluster-name ;; ;; Restrict evidence to one exact cluster name. || @mx0 || @rt 120"
_INV = ("model", "source", "cluster_id", "cluster_name")
_CM = "Choose --local [--schema [--full-schema]] [--command COMMAND], inventory discovery, or --resource models --operation update [--field NAME]."


def register(sp: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    kw = {"handler": handle, "requires_settings": _requires_settings, "opts": _OPTS}
    desc = "Discover read-only GPUStack capabilities."
    _h.add_sub(sp, "capabilities", desc, parents=parents, **kw)


def _requires_settings(a: Namespace) -> bool:
    inv = any(getattr(a, n) is not None for n in _INV)
    sch = a.resource is not None or a.operation is not None
    raw, inc = getattr(a, "target_command", None), bool(getattr(a, "schema", False))
    full = bool(getattr(a, "full_schema", False))
    b1 = a.local and (inv or sch or a.field is not None)
    b2 = not a.local and (inc or raw is not None or full)
    b3 = (full and not inc) or (raw is not None and not raw.strip())
    b4 = (sch and inv) or ((a.resource is None) != (a.operation is None))
    b5 = a.field is not None and (not sch or not a.field.strip())
    if b1 or b2 or b3 or b4 or b5:
        _h.fail("A", _CM, "capability_query_conflict")
    if a.local:
        a.read_timeout = None
    return not a.local


def handle(a: Namespace, ctx: Any) -> dict[str, Any]:
    cap = _h.imp("resources.capability_management")
    if a.local:
        from ..cli import build_parser
        from ..core.api_surface import filter_public_api_surface
        from ..core.cli_schema import build_local_command_entries, suggest_commands
        from .completion import iter_parsers

        inc = bool(getattr(a, "schema", False))
        full = bool(getattr(a, "full_schema", False))
        raw = getattr(a, "target_command", None)
        cf = " ".join(raw.split()) if raw is not None else None
        res = cap.local_capabilities()
        kw = {"iter_parsers_fn": iter_parsers, "include_schema": inc}
        kw |= {"command_filter": cf, "full_schema": full}
        cmds, gopts, reg = build_local_command_entries(build_parser(), **kw)
        if cf is not None and not cmds:
            det = {"command": cf, "suggested_commands": suggest_commands(cf, reg)}
            m = f"Unknown CLI command: {cf!r}."
            _h.fail("V", m, "unknown_cli_command", details=det)
        for k, on in (("schema", inc), ("full_schema", full)):
            if on:
                res["scope"][k] = True
        cli = res["environment"]["capabilities"]["cli"]
        cli["commands"] = cmds
        if gopts is not None:
            cli["global_options"] = gopts
        if cf is not None:
            res["scope"]["command"] = cf
            ids = [e["command"] for e in cmds]
            cli["api_surface"] = filter_public_api_surface(cli["api_surface"], ids)
            sx, cx = ("s", "ies") if len(cmds) != 1 else ("", "y")
            m = f"Listed local CLI capabilit{cx} for {cf}."
            if inc:
                m = f"Described local CLI schema{sx} for {cf}."
        else:
            m = "Listed local CLI capabilities."
            if inc:
                m = "Listed local CLI capabilities with argument schemas."
        return _h.ok(m, res)
    c = _h.client_of(ctx)
    if a.resource is not None:
        d = cap.discover_model_update_fields(c, field=a.field)
        return _h.ok("Observed model update request fields.", d)
    kw = _h.pick(a, "model source cluster_id cluster_name")
    res, w = cap.discover_capabilities_with_warnings(c, **kw)
    return _h.ok("Discovered GPUStack capabilities.", res, w or None)
