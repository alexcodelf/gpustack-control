"""Build JSON Schemas and side-effect metadata from registered CLI parsers."""

from __future__ import annotations

import argparse
import difflib
import json
from contextlib import suppress
from typing import Any

from .api_surface import CLI_WRITE_RESTRICTIONS
from .control_input import positive_id, positive_int

SCHEMA_DRAFT_URL = "https://json-schema.org/draft/2020-12/schema"
_GD = "output pretty wide compact no_input debug jq profile organization_id"
GLOBAL_OPTION_DESTS = frozenset(_GD.split())
_EF_RAW = "local=completion|config get|config list|models snapshot show;local_write=configure|config use|config clear-key|config delete;evaluation=deploy evaluate;inference=models smoke|models benchmark|models runtime verify|models restore-verify;mixed=deploy|deploy plan|models rollout apply"
_EFFECTS = {
    k: frozenset(v.split("|")) for it in _EF_RAW.split(";") for k, v in (it.split("="),)
}
_OMIT = object()
_BOOL_H = {"enum": ["true", "false"], "x-value-type": "boolean"}
_BOOL_NULL_H = {"enum": ["true", "false", "null"], "x-value-type": "boolean_or_null"}
_INT_STR_H = {"pattern": "^[0-9]+$", "x-value-type": "integer"}
_INT_NULL_H = {"pattern": "^(null|[0-9]+)$", "x-value-type": "integer_or_null"}
_UPDATE_HINTS: dict[str, dict[str, Any]] = {
    **dict.fromkeys(
        (
            "generic_proxy",
            "distributed_inference_across_workers",
            "distributable",
            "cpu_offloading",
            "restart_on_error",
        ),
        _BOOL_NULL_H,
    ),
    "native_anthropic_api": _BOOL_H,
    "replicas": _INT_STR_H,
    "cluster_id": _INT_NULL_H,
    "revision_history_limit": _INT_STR_H,
    "placement_strategy": {"enum": ["binpack", "spread"]},
    "access_policy": {
        "enum": ["public", "authed", "allowed_users", "allowed_principals"]
    },
    "source": {"enum": ["huggingface", "modelscope", "model_scope", "local_path"]},
    "categories_json": {"x-value-type": "json_array"},
    "patch_json": {"x-value-type": "json_object"},
}
_RUNTIME_DEFAULTS: dict[str, dict[str, Any]] = {
    "deploy": {"deploy_wait_timeout": 300.0, "deploy_wait_interval": 2.0},
    "models files": {"limit": 200},
    "models logs": {"tail": 200, "limit": 1000},
}


def _apply_schema_hints(pr: dict[str, Any], dest: str, command: str | None) -> None:
    if command == "models update":
        if hint := _UPDATE_HINTS.get(dest):
            pr.update(hint)
        elif dest.endswith("_json"):
            pr["x-value-type"] = "json_or_null"
    if command and (rdefs := _RUNTIME_DEFAULTS.get(command)) and dest in rdefs:
        pr["x-runtime-default"] = rdefs[dest]


def _safe_default(val: Any) -> Any:
    if val is argparse.SUPPRESS:
        return _OMIT
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (list, dict)):
        with suppress(TypeError, ValueError):
            json.dumps(val)
            return val
    return _OMIT


def _scalar_schema(act: argparse.Action) -> dict[str, Any]:
    t = act.type
    if t in (positive_id, positive_int):
        return {"type": "integer", "minimum": 1}
    if t in (int, float):
        return {"type": "integer" if t is int else "number"}
    if getattr(t, "__name__", "") == "_positive_seconds":
        return {"type": "number", "exclusiveMinimum": 0}
    return {"type": "string"}


def _group_schema(acts: list[Any], htxt: str | None, dval: Any) -> Any:
    pri = next((a for a in acts if a.option_strings), acts[0])
    ch = None
    for a in acts:
        if a.choices:
            ch = [
                c if isinstance(c, (bool, int, float, str)) else str(c)
                for c in a.choices
            ]
            break
    ba = (argparse._StoreTrueAction, argparse._StoreFalseAction)
    if any(isinstance(a, ba) for a in acts):
        at, pr = "boolean", {"type": "boolean"}
    elif any(isinstance(a, argparse._CountAction) for a in acts):
        at, pr = "integer", {"type": "integer", "minimum": 0}
    else:
        sc = _scalar_schema(next((a for a in acts if a.type is not None), pri))
        if ch is not None:
            sc["enum"] = ch
        na = pri.nargs
        app = any(isinstance(a, argparse._AppendAction) for a in acts)
        if app or na in {"+", "*"} or (isinstance(na, int) and na > 1):
            at, pr = "array", {"type": "array", "items": sc}
            if na == "+":
                pr["minItems"] = 1
            elif isinstance(na, int) and na > 1:
                pr["minItems"] = pr["maxItems"] = na
        else:
            at, pr = str(sc["type"]), sc
    if htxt:
        pr["description"] = htxt
    if dval is not _OMIT and dval is not None:
        pr["default"] = dval
    return at, pr, ch


def extract_parser_schema(
    parser: Any,
    *,
    include_dests: frozenset[str] | None = None,
    exclude_dests: frozenset[str] = frozenset(),
    compact: bool = False,
    include_schema_url: bool = True,
    command: str | None = None,
) -> dict[str, Any]:
    """Extract a Draft 2020-12 JSON Schema and structured option metadata."""
    mgs = parser._mutually_exclusive_groups
    a2g = {id(m): i for i, g in enumerate(mgs) for m in g._group_actions}
    greq = {i: bool(g.required) for i, g in enumerate(mgs)}
    grp: dict[str, list[argparse.Action]] = {}
    dbg: dict[int, set[str]] = {}
    skip = (argparse._HelpAction, argparse._VersionAction, argparse._SubParsersAction)
    for a in parser._actions:
        inc = include_dests is None or a.dest in include_dests
        ok = not isinstance(a, skip) and a.help is not argparse.SUPPRESS
        if ok and inc and a.dest not in exclude_dests:
            grp.setdefault(a.dest, []).append(a)
            if (gid := a2g.get(id(a))) is not None:
                dbg.setdefault(gid, set()).add(a.dest)

    props: dict[str, dict[str, Any]] = {}
    req, opts, cflags, mxg = [], [], {}, {}
    for d, acts in grp.items():
        fl = [f for a in acts for f in a.option_strings]
        pos = any(not a.option_strings for a in acts)
        ht = None
        for a in acts:
            if isinstance(a.help, str) and a.help.strip():
                ht = " ".join(a.help.split())
                break
        cands = [c for a in acts if (c := _safe_default(a.default)) is not _OMIT]
        dv = next((c for c in cands if c is not None), cands[0] if cands else _OMIT)
        gids = sorted({a2g[id(a)] for a in acts if id(a) in a2g})
        gid = gids[0] if len(gids) == 1 else None
        is_r = any(bool(a.required) for a in acts) or (
            gid is not None and greq.get(gid, False) and len(dbg.get(gid, set())) == 1
        )
        if gid is not None:
            mxg.setdefault(gid, []).append(d)
        at, pr, ch = _group_schema(acts, None if compact else ht, dv)
        _apply_schema_hints(pr, d, command)
        props[d] = pr
        if is_r:
            req.append(d)
        if not compact:
            na = next((a.nargs for a in acts if a.nargs is not None), None)
            opt: dict[str, Any] = {"name": d, "flags": fl, "positional": pos}
            opt["required"], opt["type"] = is_r, at
            ex = (("choices", ch), ("nargs", na), ("mutually_exclusive_group", gid))
            opt.update((k, v) for k, v in ex if v is not None)
            if dv is not _OMIT:
                opt["default"] = dv
            if ht:
                opt["help"] = ht
            opts.append(opt)
        elif pos:
            cflags[d] = ["<positional>", *fl]
        elif fl != [f"--{d.replace('_', '-')}"]:
            cflags[d] = fl

    sch: dict[str, Any] = {"$schema": SCHEMA_DRAFT_URL} if include_schema_url else {}
    sch.update({"type": "object", "properties": props})
    if req or not compact:
        sch["required"] = req
    sch["additionalProperties"] = False
    res: dict[str, Any] = {"arguments_schema": sch}
    if compact and cflags:
        res["flags"] = cflags
    elif not compact:
        res["options"] = opts
    if multi := [
        {"group": g, "required": greq.get(g, False), "arguments": ds}
        for g, ds in sorted(mxg.items())
        if len(ds) > 1
    ]:
        res["mutually_exclusive_groups"] = multi
    return res


def classify_side_effect(command: str, parser: Any) -> dict[str, Any]:
    """Return side-effect, confirmation, and settings metadata for one leaf parser."""
    if parser.get_default("confirmation") == "yes" or command == "deploy":
        conf = "yes"
    else:
        conf = "confirm" if "--confirm" in parser._option_string_actions else "none"
    dflt = "write" if conf in {"yes", "confirm"} else "read"
    eff = next((n for n, cmds in _EFFECTS.items() if command in cmds), dflt)
    rd = parser.get_default("requires_settings")
    rs = "conditional" if callable(rd) else bool(rd)
    out: dict[str, Any] = {"effect": eff, "confirmation": conf, "requires_settings": rs}
    if bool(parser.get_default("writes_plain_text")):
        out["writes_plain_text"] = True
    return out


def suggest_commands(unknown: str, registered: list[str]) -> list[str]:
    """Suggest matching registered commands without guessing execution."""
    pfx = "gpustackctl capabilities --local --schema --command "
    matches = difflib.get_close_matches(unknown, registered, n=3, cutoff=0.5)
    return [f"{pfx}{json.dumps(m)}" for m in matches]


def build_local_command_entries(
    root_parser: Any,
    *,
    iter_parsers_fn: Any,
    include_schema: bool = False,
    command_filter: str | None = None,
    full_schema: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, list[str]]:
    """Build local command capability entries and optional global options schema."""
    reg = [
        (" ".join(pa), p)
        for p, pa in iter_parsers_fn(root_parser)
        if pa and p.get_default("handler") is not None
    ]
    cmds = [c for c, _ in reg]
    cf = command_filter
    if cf is not None:
        reg = [(c, p) for c, p in reg if c == cf or c.startswith(f"{cf} ")]
        if not reg:
            return [], None, cmds
    cmp_ = include_schema and not full_schema
    ents: list[dict[str, Any]] = []
    for cmd, p in reg:
        desc = (p.description or "").split("\n", 1)[0]
        ent: dict[str, Any] = {"command": cmd, "description": desc}
        if not cmp_:
            ent["help_command"] = f"gpustackctl {cmd} --help"
        if cmd in CLI_WRITE_RESTRICTIONS:
            rsn = CLI_WRITE_RESTRICTIONS[cmd]
            ent["execution_restriction"] = {"status": "blocked", "reason": rsn}
        if include_schema or cf is not None:
            ent["side_effect"] = classify_side_effect(cmd, p)
        if include_schema:
            kw = {"exclude_dests": GLOBAL_OPTION_DESTS, "compact": cmp_, "command": cmd}
            ent.update(extract_parser_schema(p, **kw, include_schema_url=not cmp_))
        ents.append(ent)
    gopts = None
    if include_schema:
        kw = {"include_dests": GLOBAL_OPTION_DESTS, "compact": cmp_}
        gopts = extract_parser_schema(root_parser, **kw, include_schema_url=True)
    return ents, gopts, cmds
