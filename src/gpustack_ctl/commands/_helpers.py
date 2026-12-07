"""Shared parser DSL, lazy resolution, watch stream, and response helpers."""

from __future__ import annotations

import argparse
import importlib
import sys
from argparse import ArgumentParser, Namespace
from typing import Any, NoReturn

from ..clients.watch_stream import register_watch_options, validate_watch_arguments
from ..core import control_input as _ci
from ..core import errors as _e
from ..core.read_deadline import register_read_timeout

_PI, _PS, _MS = _ci.positive_id, _ci.positive_int, _ci.make_positional_selector_action
_TYPES = {"int": int, "float": float, "str": str, "pid": _PI, "pint": _PS}
_ACTS = {"bool": "store_true", "bool0": "store_false", "app": "append"}
_DEFS = {"SUP": argparse.SUPPRESS, "NONE": None, "TRUE": True, "FALSE": False}
_CH = ("auto", "plain", "jsonl", "quiet")
_MSH = "Numeric deployment ID or exact deployment name; use --name for purely numeric names, or --route."
_RS = {"0": False, "N": None}
_ERR = dict(A=_e.ArgumentError, V=_e.ValidationError, U=_e.UserActionRequiredError)
_NA = {"@dry": _ci.register_dry_run_option}
_NA |= {"@yes": _ci.register_write_confirmation, "@evid": _ci.register_apply_evidence}


def add_selector(p: Any, **opt: Any) -> None:
    """Register standard model selector arguments."""
    fac = opt.get("selector_action_factory") or _MS
    sel = p.add_mutually_exclusive_group(required=opt.get("required", True))
    kw = {"nargs": "?", "default": argparse.SUPPRESS, "metavar": "ID_OR_NAME"}
    sel.add_argument("name", action=fac("model_id"), help=_MSH, **kw)
    sel.add_argument("--id", dest="model_id", type=_PI)
    sel.add_argument("--name")
    if opt.get("allow_route", True):
        sel.add_argument("--route")


def register_progress_option(p: Any, *, dest: str = "progress") -> None:
    """Register progress display option without importing output."""
    h = "Wait progress on stderr (default: auto; plain on non-TTY/JSON, pass quiet to silence)."
    p.add_argument("--progress", dest=dest, choices=_CH, help=h)


def _macro(tgt: Any, line: str) -> None:
    ps = [p.strip() for p in line.split(";;")]
    cmd, *r = ps[0].split()
    if cmd == "@rt":
        register_read_timeout(tgt, default=float(r[0]) if r else 30.0)
    elif fn := _NA.get(cmd):
        fn(tgt)
    elif cmd == "@watch":
        register_watch_options(tgt)
        for o in ("--watch", "--watch-timeout", "--max-events"):
            if a := tgt._option_string_actions.get(o):
                a.help = None
    elif cmd == "@prog":
        register_progress_option(tgt, dest=r[0] if r else "progress")
    elif cmd == "@rid":
        _ci.register_resource_id(tgt, value_type=str if r == ["str"] else _PI)
    elif cmd == "@rsel":
        an = r[1] == "1" if len(r) > 1 else True
        d = r[0] if r and r[0] != "-" else "id"
        _ci.register_resource_selector(tgt, id_dest=d, allow_name_flag=an)
    elif cmd == "@route":
        _ci.register_route_argument(tgt, required=(r != ["0"]))
    elif cmd == "@out":
        al = tuple(ps[1].split()) if len(ps) > 1 and ps[1] else ()
        d = ps[2] if len(ps) > 2 else "result_file"
        h = ps[3] if len(ps) > 3 and ps[3] else None
        _ci.register_output_path_flag(tgt, primary=r[0], aliases=al, dest=d, help=h)
    elif cmd == "@msel":
        add_selector(tgt, required=(r != ["0"]))


def add_opts(p: ArgumentParser, raw: str) -> None:
    """Register groups, mx groups, macros, and flags."""
    cur, mx = p, None
    lns = (x for ln in raw.splitlines() for s in ln.split(" || ") if (x := s.strip()))
    for s in lns:
        if s.startswith("@grp "):
            ps = [x.strip() for x in s[5:].split(";;", 1)]
            cur = next((g for g in p._action_groups if g.title == ps[0]), None)
            cur, mx = (cur or p.add_argument_group(*ps)), None
            continue
        if s == "@end":
            cur, mx = p, None
            continue
        if s.startswith("@"):
            for t in (x.strip() for x in s.split("|")):
                if t in {"@mx", "@mx!"}:
                    mx = cur.add_mutually_exclusive_group(required=(t == "@mx!"))
                elif t == "@mx0":
                    mx = None
                else:
                    _macro(mx or cur, t)
            continue
        ps, kw, tn = [x.strip() for x in s.split(";;")], {}, None
        for tok in ps[1].split() if len(ps) > 1 and ps[1] else ():
            k, _, v = tok.partition("=")
            if k in {"dest", "metavar", "mv"}:
                kw["metavar" if k == "mv" else k] = v
            elif k == "t":
                tn, kw["type"] = v, _TYPES[v]
            elif k == "ch":
                kw["choices"] = tuple(v.split(","))
            elif k == "act":
                kw["action"] = _MS(v[5:]) if v[:5] == "msel:" else _ACTS.get(v, v)
            elif k == "req":
                kw["required"] = v == "1"
            elif k == "nargs":
                kw["nargs"] = int(v) if v.isdigit() else v
            elif k == "def":
                n = v.lstrip("-")
                if v in _DEFS:
                    kw["default"] = _DEFS[v]
                elif tn == "float" or ("." in n and n.replace(".", "", 1).isdigit()):
                    kw["default"] = float(v)
                else:
                    dv = int(v) if tn == "int" or n.isdigit() else v.replace("~", " ")
                    kw["default"] = dv
        if len(ps) > 2 and ps[2]:
            kw["help"] = argparse.SUPPRESS if ps[2] == "SUP" else ps[2]
        (mx or cur).add_argument(*ps[0].split(), **kw)


def add_sub(sp: Any, name: str, hlp: str, **okw: Any) -> ArgumentParser:
    """Create one subparser with parents, defaults, and option spec."""
    kw = {k: v for k in ("usage", "description") if (v := okw.get(k)) is not None}
    p = sp.add_parser(name, help=hlp, parents=list(okw["parents"]), **kw)
    if spec := okw.get("opts"):
        add_opts(p, spec)
    df = dict(okw.get("defaults") or {})
    for k, d in (("handler", None), ("requires_settings", True)):
        if (v := okw.get(k, d)) is not None:
            df[k] = v
    if df:
        p.set_defaults(**df)
    return p


def reg_tree(sp: Any, raw: str, ns: dict[str, Any], **okw: Any) -> None:
    """Register a command hierarchy from a compact `+`-prefixed spec."""
    st, cur_p, buf = {0: sp}, None, []
    lns = [x for ln in raw.splitlines() for s in ln.split(" || ") if (x := s.strip())]
    for s in [*lns, "+"]:
        if not s.startswith("+"):
            buf.append(s)
            continue
        if cur_p is not None and buf:
            add_opts(cur_p, "\n".join(buf))
            buf.clear()
        if s == "+":
            break
        pl, rest = s.split(" ", 1)
        d, ps = len(pl), [x.strip() for x in rest.split(";;")]
        fn = ns[ps[2]] if len(ps) > 2 and ps[2] else None
        kw: dict[str, Any] = {"parents": okw["parents"], "handler": fn}
        subs = None
        for tok in ps[3:]:
            k, _, v = tok.partition("=")
            if k == "req":
                kw["requires_settings"] = _RS[v] if v in _RS else ns[v]
            elif k == "sub":
                subs = v
            elif k == "dflt":
                ps2 = (it.partition("=") for it in v.split(","))
                kw["defaults"] = {dk: dv.replace("~", " ") for dk, _, dv in ps2}
            elif k in {"desc", "usage"}:
                kw["description" if k == "desc" else k] = v.replace("\\n", "\n")
        cur_p = add_sub(st[d - 1], ps[0], ps[1], **kw)
        if subs:
            x = subs.split(":")
            skw: dict[str, Any] = {"dest": x[0], "required": len(x) < 2 or x[1] != "0"}
            if "prog" in x:
                skw["prog"] = cur_p.prog
            st[d] = cur_p.add_subparsers(**skw)


def imp(rel: str) -> Any:
    return importlib.import_module(f"..{rel}", __package__)


def resolve_symbol(cur: Any, mod: str, attr: str) -> Any:
    if cur is not None:
        return cur
    return getattr(importlib.import_module(mod, __package__), attr)


def load_structured_object(path: str, **kw: Any) -> dict[str, Any]:
    """Read one bounded JSON or YAML mapping object from a file or stdin."""
    mb = kw.pop("max_bytes", None) or imp("core.file_input").MAX_RECORD_BYTES
    df = {"allow_stdin": True, "require_private": True}
    df |= {"yaml_reason": "yaml_parse_error", "require_private_if_secrets": True}
    fn = imp("core.structured_input").load_structured_file_or_stdin
    return fn(path, max_bytes=mb, expect_object=True, **(df | kw))


def with_res(path: str | None, fn: Any) -> dict[str, Any]:
    """Write a private result file around fn() and return its payload."""
    rec = imp("runtime.operation_records")
    with rec.private_result_file(path) as stream:
        rec.write_operation_result(stream, pl := fn())
        return pl


def run_verify(a, ctx, *, lp, vf, wp, key, lbl, irq, ok_msg, allow_chg=False) -> Any:
    """Shared execution and interruption wrapper for runtime/restore verification."""

    def _run() -> dict[str, Any]:
        rf = a.receipt_file
        plan, rcpt = lp(a.plan_file, a.apply_result_file, linked_receipt_file=rf)
        inf_key = key() if callable(key) else key
        id_d = imp("core.context").environment_identity(ctx.settings)
        url = url_of(ctx) if ctx.settings else ""
        pid = {} if allow_chg else {"plan_id": plan.get("plan_id")}
        try:
            with wp(a.progress, pretty=ctx.pretty, identity=id_d, label=lbl) as prog:
                fs = "rollout_file wait_timeout:wait_timeout_seconds wait_interval:wait_interval_seconds smoke_timeout:smoke_timeout_seconds smoke_max_tokens"
                kw = {"plan": plan, "applied_result": rcpt, "management_base_url": url}
                kw |= {"inference_api_key": inf_key, "progress_callback": prog}
                kw |= pick(a, fs)
                if allow_chg:
                    kw["allow_model_change"] = True
                res, w = vf(client_of(ctx), **kw)
        except KeyboardInterrupt as exc:
            det = {"remote_write": False, **pid}
            fail("U", irq[1], irq[0], details=det, exc=exc)
        except _e.CLIError as exc:
            if pid:
                exc.details.setdefault("plan_id", plan.get("plan_id"))
            exc.details.setdefault("remote_write", False)
            raise
        return ok(ok_msg, res, w)

    return with_res(a.result_file, _run)


def watch(a: Namespace, ctx: Any, c=None, fn=None, kw=None, *, runner=None) -> Any:
    """Validate watch options, or run a watch stream and return None."""
    pr = "pretty" if getattr(ctx, "pretty", False) else "json"
    m = getattr(ctx, "output", None) or pr
    if fn is None and runner is None:
        validate_watch_arguments(a, output_mode=m)
        return bool(getattr(a, "watch", False))
    es = imp("output.event_stream").EventStream
    ev = getattr(a, "log_events", None) or es(sys.stdout, jsonl=m != "pretty")
    wkw = pick(a, "watch_timeout max_events") | (kw or {})
    try:
        runner(ev) if runner else fn(c, events=ev, **wkw)
    except KeyboardInterrupt as exc:
        d, wm = {"identity": ev.identity}, "Watch stream was interrupted."
        fail("U", wm, "watch_interrupted", details=d, exc=exc)


def ok(msg: str, d: Any = None, w: Any = None, *, meta: Any = None) -> dict[str, Any]:
    return imp("output").render_success(summary=msg, data=d, warnings=w, meta=meta)


def ok_res(msg: str, res: Any) -> dict[str, Any]:
    return ok(msg, {"resource": res})


def dry_msg(what: str) -> str:
    return f"Dry-run preview for {what}; no changes were written."


def dry_ok(msg: str, op: str, meth: str, path: str, pl=None, det=None) -> Any:
    kw = {"operation": op, "method": meth, "path": path, "payload": pl, "details": det}
    return ok(msg, _ci.build_dry_run_preview(**kw))


def org_kw(ctx: Any, uk: str = "server_url", ok_k: str = "organization_id") -> dict:
    s = ctx.settings
    u = s.gpustack_url if s else None
    return {uk: u, ok_k: s.gpustack_organization_id if s else None}


def fail(k: str, msg: str, rsn: str | None = None, **kw: Any) -> NoReturn:
    d = dict(kw.get("details") or {})
    if rsn is not None:
        d["reason"] = rsn
    raise _ERR[k](msg, details=d or None) from kw.get("exc")


def client_of(ctx: Any) -> Any:
    return ctx.client_builder(ctx.settings)


def url_of(ctx: Any) -> str:
    return ctx.settings.gpustack_url or ""


def state_path(path: Any, cat: str, stem: str) -> str:
    return imp("core.config").resolve_state_path(path, category=cat, stem=stem)


def res_id(c: Any, a: Namespace, col: str, lbl: str, slug: str, **kw: Any) -> int:
    fn = imp("resources.write_workflow").resolve_resource_id
    return fn(c, a, collection=col, resource_label=lbl, resource_slug=slug, **kw)


def pick(obj: Any, keys: str, *, nn: bool = False) -> dict[str, Any]:
    out = {(p := s.split(":", 1))[-1]: getattr(obj, p[0], None) for s in keys.split()}
    return {k: v for k, v in out.items() if v is not None} if nn else out


def scr(v: Any) -> str:
    return imp("core.redaction").scrub_public_text(v)


def dy(a: Namespace, req_msg: str | None = None) -> tuple[bool, bool]:
    dry, yes = bool(getattr(a, "dry_run", False)), bool(getattr(a, "yes", False))
    if req_msg and not dry and not yes:
        raise _e.UserActionRequiredError(req_msg)
    return dry, yes


def parse_json_arg(raw: str | None, opt: str, exp: type, msg: str) -> Any:
    if raw is None:
        return None
    v = _ci.parse_json_argument(raw, option=opt)
    if not isinstance(v, exp):
        raise _e.ValidationError(msg)
    return v
