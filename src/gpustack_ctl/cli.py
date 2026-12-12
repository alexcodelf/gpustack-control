"""Top-level CLI entrypoint and dispatch."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shlex
import sys
from collections.abc import Sequence
from contextlib import suppress
from types import SimpleNamespace
from typing import Any

from . import __version__
from .core.errors import APIError, ArgumentError, CLIError, UserActionRequiredError
from .core.exit_codes import ExitCode

PRIMARY_CLI_NAME, _g = "gpustackctl", getattr
_CM = "configuration status deploy models instances access capabilities completion routes route_targets model_providers api_keys clusters backends inventory"
_COMMAND_MODULES = tuple(_CM.split())
_SFD = "api_key_file apply_result_file baseline_snapshot benchmark_result body_file change_file deploy_spec_file patch_file plan_file plan_input_file prompts_file receipt_file rollout_file runtime_plan_file runtime_receipt_file snapshot snapshot_file spec_file"
_HR = "model-files,model_files,model-file=models files|model-instances,model_instances=instances,models status,models logs|model-evaluations,model_evaluations=deploy evaluate|model-routes,model_routes=routes|model-route-targets,model_route_targets=route-targets|model_providers,model-provider,model_provider,providers,provider=model-providers|orgs,org,organizations=config whoami,config check --check-tenant|whoami=config whoami"
_TOP_LEVEL_RESOURCE_HINTS: dict[str, list[str]] = {}
for _r in _HR.split("|"):
    _al, _tg = _r.split("=")
    for _a in _al.split(","):
        _TOP_LEVEL_RESOURCE_HINTS[_a] = _tg.split(",")
_WP = "models list|models files|models my-models|instances list|workers list|gpu-devices list"
_CP = "models snapshot|models restore-plan|models runtime|models rollout|models restore-verify|models benchmark"
_TKS = "id model_id route_id provider_id resource_selector selector_name name route source replicas policy maintenance target_profile plan_file rollout_file"
_STRIP_VAL_FLAGS = frozenset(
    {"--output", "-o", "--jq", "--profile", "--organization-id"}
)
_STRIP_BOOL_FLAGS = frozenset(
    {
        "--pretty",
        "--wide",
        "--compact",
        "--no-input",
        "--debug",
        "--yes",
        "--confirm",
        "--dry-run",
    }
)
_GO_S = "--output -o|c|Response format (default: pretty on TTY, json when piped; json or jsonl for --follow/--watch streams).||--pretty|b|Shortcut for --output pretty (or indented JSON when combined with --jq).||--wide|b|Disable table cell truncation in pretty output.||--compact|b|Emit single-line JSON (incompatible with --pretty or --output pretty/jsonl).||--no-input|b|Disable prompts, even on a TTY; does not authorize writes or inference.||--debug|b|Include traceback details in unexpected error output.||--jq|m|Project/filter JSON response (supports '.', dotted paths, '[index]', '[]', '?', '|', '//', length, keys, keys_unsorted, values, type, first, last, empty, map(...), and select(...)); implies --output json.||--profile|s|Local gpustackctl config profile to read or write.||--organization-id|i|GPUStack organization ID (sets X-Organization-Id)."
_JM = "--output jsonl is only supported on streaming commands with --follow or --watch."


def _imp(r: str) -> Any:
    return importlib.import_module(f".{r}", __package__)


def __getattr__(name: str) -> Any:
    """Resolve command submodules on demand so importing cli stays lightweight."""
    if name in _COMMAND_MODULES:
        mod = _imp(f"commands.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def create_context(*a: Any, **kw: Any) -> Any:
    return _imp("core.context").create_context(*a, **kw)


def bounded_read(*a: Any, **kw: Any) -> Any:
    return _imp("core.read_deadline").bounded_read(*a, **kw)


def emit(*a: Any, **kw: Any) -> Any:
    return _imp("output").emit(*a, **kw)


def _suggest_for_error(msg: str, p: argparse.ArgumentParser) -> Any:
    """Suggest intended commands or options for one parser error."""
    import difflib

    if m := re.match(r"^argument ([^:]+): invalid choice: ", msg):
        subs = [a for a in p._actions if isinstance(a, argparse._SubParsersAction)]
        d = m.group(1)
        nms = {n for a in subs for n in (a.dest, a.metavar) if n}
        if subs and d in {"command", "<command>", "subcommand", "<subcommand>"} | nms:
            q = msg[m.end() :].split("(", 1)[0].strip().strip("'\"")
            if d.strip("<>") == "command" and q.lower() in _TOP_LEVEL_RESOURCE_HINTS:
                return (_TOP_LEVEL_RESOURCE_HINTS[q.lower()], True)
            cs = [c for a in subs for c in a.choices]
            ms = difflib.get_close_matches(q, cs, n=3, cutoff=0.6)
            return (ms, True) if ms else None
    if "unrecognized argument: " in msg:
        tok = msg.split("unrecognized argument: ", 1)[1].split(" ", 1)[0].strip()
        if tok == "--json":
            return (["--output json"], False)
        if tok.startswith("-"):
            ss = {o for a in p._actions for o in a.option_strings if o[:2] == "--"}
            ms = difflib.get_close_matches(tok, sorted(ss), n=3, cutoff=0.6)
            return (ms, False) if ms else None
    return None


class _ParserArgumentError(ArgumentError):
    def __init__(self, msg: str, p: argparse.ArgumentParser) -> None:
        self.parser = p
        u, hp = p.format_usage().strip(), f"{p.prog} --help"
        super().__init__(msg, details={"usage": u, "help_command": hp})


class _ArgumentParser(argparse.ArgumentParser):
    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, allow_abbrev=False, **kw)

    def _has_sub(self) -> bool:
        return any(isinstance(a, argparse._SubParsersAction) for a in self._actions)

    def error(self, msg: str) -> None:
        if "did you mean" not in msg and (f := _suggest_for_error(msg, self)):
            h, b = " or ".join(f[0]), msg.split("(", 1)[0].strip()
            msg = f"{b}; did you mean {h}?" if f[1] else f"{msg} (did you mean {h}?)"
        raise _ParserArgumentError(msg, self)

    def _rej(self, s: str) -> None:
        u = s.partition("=")[0]
        f = _suggest_for_error(f"unrecognized argument: {u}", self)
        tail = f" (did you mean {' or '.join(f[0])}?)" if f else ""
        self.error(f"unrecognized argument: {u}{tail}")

    def _rej_parent(self, xs: list[str]) -> None:
        i, po = 0, super()._parse_optional

        def _one(tok: str) -> Any:
            o = po(tok)
            return (o[0] if len(o) == 1 else None) if isinstance(o, list) else o

        while i < len(xs) and xs[i] != "--" and (m := _one(xs[i])):
            act, _, sep, exp = m
            if act is None:
                self._rej(xs[i])
            if act.nargs == 0:
                rest = exp if sep == "" and exp else ""
                while rest and (sm := _one("-" + rest)):
                    sa, _, ss, sarg = sm
                    if sa is None:
                        self._rej("-" + rest)
                    if sa.nargs == 0 and ss == "" and sarg:
                        rest = sarg
                        continue
                    nx = xs[i + 1] if i + 1 < len(xs) else "--"
                    if sa.nargs is None and not sarg and nx != "--" and po(nx) is None:
                        i += 1
                    break
                i += 1
                continue
            cnt = 0 if exp is not None else (1 if act.nargs is None else act.nargs)
            if not isinstance(cnt, int) or i + cnt >= len(xs):
                break
            rng = range(i + 1, i + 1 + cnt)
            if any(xs[j] == "--" or po(xs[j]) is not None for j in rng):
                break
            i += 1 + cnt

    def parse_known_args(self, args: Any = None, namespace: Any = None) -> Any:
        if self._has_sub():
            args = sys.argv[1:] if args is None else list(args)
            self._rej_parent(args)
        return super().parse_known_args(args, namespace)

    def _parse_optional(self, arg_string: str) -> Any:
        opt = super()._parse_optional(arg_string)
        m = opt[0] if isinstance(opt, list) else opt
        if m is not None and m[0] is None and not self._has_sub():
            self._rej(arg_string)
        return opt

    def _get_values(self, act: Any, arg_strings: Any) -> Any:
        sp = act.nargs == "?" and act.default is argparse.SUPPRESS
        if not arg_strings and not act.option_strings and sp:
            return argparse.SUPPRESS
        return super()._get_values(act, arg_strings)


def build_parser(*, prog: str = PRIMARY_CLI_NAME) -> argparse.ArgumentParser:
    """Construct the top-level argument parser."""
    from .cli_help import complete_help

    pr = [_build_global_runtime_options_parent(defaults=True)]
    u = "%(prog)s [options] <command> [args]"
    desc = "Deploy models and manage GPUStack resources."
    p = _ArgumentParser(prog=prog, parents=pr, usage=u, description=desc)
    p.set_defaults(print_help=p.print_help)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    skw = {"dest": "command", "title": "Commands", "metavar": "<command>"}
    subs, gs = p.add_subparsers(**skw, prog=prog), p._action_groups
    gs.insert(gs.index(p._optionals), gs.pop())
    parents = (_build_global_runtime_options_parent(defaults=False),)
    for name in _COMMAND_MODULES:
        __getattr__(name).register(subs, parents=parents)
    _bind_command_paths(p)
    complete_help(p)
    return p


def _bind_command_paths(p: argparse.ArgumentParser, path: tuple[str, ...] = ()) -> None:
    p.set_defaults(command_path=path)
    for act in p._actions:
        if isinstance(act, argparse._SubParsersAction):
            for name, child in act.choices.items():
                _bind_command_paths(child, (*path, name))


def main(argv: Any = None) -> int:
    """Run the CLI and flush stdout before exiting."""
    try:
        rc = _main(argv)
        sys.stdout.flush()
        return rc
    except BrokenPipeError:
        with suppress(OSError, ValueError):
            fd, null = sys.stdout.fileno(), os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(null, fd)
            finally:
                os.close(null)
        return int(ExitCode.OK)


def _argv_prefix(opts: list[str]) -> tuple[str, ...]:
    pfx = [PRIMARY_CLI_NAME]
    if "--no-input" in opts:
        pfx.append("--no-input")
    for flag in ("--profile", "--organization-id"):
        for idx, tok in enumerate(opts):
            if (
                tok == flag
                and idx + 1 < len(opts)
                and not opts[idx + 1].startswith("-")
            ):
                pfx.extend((flag, opts[idx + 1]))
                break
            if tok.startswith(f"{flag}="):
                val = tok.split("=", 1)[1]
                if val:
                    pfx.extend((flag, val))
                break
    return tuple(pfx)


def _ns_prefix(a: argparse.Namespace) -> tuple[str, ...]:
    pfx = [PRIMARY_CLI_NAME]
    if _g(a, "no_input", False):
        pfx.append("--no-input")
    if (prof := _g(a, "profile", None)) is not None:
        pfx.extend(("--profile", str(prof)))
    if (org := _g(a, "organization_id", None)) is not None:
        pfx.extend(("--organization-id", str(org)))
    return tuple(pfx)


def _strip_suggestion_flags(raw_argv: Sequence[str]) -> tuple[list[str], list[str]]:
    raw = list(raw_argv)
    if "--" in raw:
        dash = raw.index("--")
        head, tail = raw[:dash], raw[dash:]
    else:
        head, tail = raw, []
    before: list[str] = []
    i = 0
    while i < len(head):
        tok = head[i]
        if (
            tok in _STRIP_BOOL_FLAGS
            or any(tok.startswith(f"{f}=") for f in _STRIP_VAL_FLAGS)
            or (tok.startswith("-o") and len(tok) > 2 and not tok.startswith("--"))
        ):
            i += 1
        elif tok in _STRIP_VAL_FLAGS:
            i += 2 if i + 1 < len(head) else 1
        else:
            before.append(tok)
            i += 1
    return before, tail


def _has_secret_json_token(red: Any, tokens: Sequence[str]) -> bool:
    for tok in tokens:
        val = tok.split("=", 1)[1] if tok.startswith("-") and "=" in tok else tok
        if val.lstrip().startswith(("{", "[")):
            with suppress(ValueError, RecursionError):
                if red.object_contains_secrets(json.loads(val)):
                    return True
    return False


def _confirm_suggestion(
    a: argparse.Namespace,
    pfx: tuple[str, ...],
    attr: str,
    raw_argv: Sequence[str] | None = None,
) -> str | None:
    red = _imp("core.redaction")
    if raw_argv is not None:
        before, tail = _strip_suggestion_flags(raw_argv)
        rest = [*before, *tail]
        if red.has_credential_arguments(rest) or _has_secret_json_token(red, rest):
            return None
        cmd = shlex.join([*pfx, *before, f"--{attr}", *tail])
        return None if red.scrub_public_text(cmd) != cmd else cmd
    cp = tuple(_g(a, "command_path", ()) or ())
    toks = [*pfx, *cp]
    ok_t = (str, int, bool)
    for pos_k in ("target_profile", "resource_selector"):
        pos_v = _g(a, pos_k, None)
        if (
            isinstance(pos_v, (str, int))
            and not isinstance(pos_v, bool)
            and str(pos_v) not in {"", "-"}
        ):
            toks.append(str(pos_v))
    is_rt_up = cp[:2] == ("routes", "update")
    id_v = _g(a, "id", None)
    has_id = isinstance(id_v, ok_t) and not isinstance(id_v, bool)
    mid_fl = (
        "--model-id"
        if has_id or cp[:2] in {("route-targets", "update"), ("deploy", "plan")}
        else "--id"
    )
    pairs = (
        ("id", "--id"),
        ("model_id", mid_fl),
        ("route_id", "--route-id"),
        ("provider_id", "--provider-id"),
        ("selector_name", "--name"),
        ("route", "--route"),
        ("plan_file", "-f"),
        ("rollout_file", "-f"),
        ("snapshot", "-f"),
        ("name", "--new-name" if is_rt_up else "--name"),
        ("replicas", "--replicas"),
        ("policy", "--policy"),
        ("weight", "--weight"),
        ("maintenance", "--maintenance"),
    )
    seen: set[str] = set()
    for fk, fl in pairs:
        if fl in seen:
            continue
        v = _g(a, fk, None)
        if isinstance(v, ok_t) and str(v) != "-":
            seen.add(fl)
            toks.extend((fl, str(v)))
    toks.append(f"--{attr}")
    if red.has_credential_arguments(toks[len(pfx) :]):
        return None
    return shlex.join(toks)


def _emit_err(err: CLIError, **opt: Any) -> int:
    d, mode, cmp_ = opt.get("d"), opt.get("mode", "json"), opt.get("cmp_", False)
    if mode == "jsonl" or (d and d.log_events is not None):
        es = _imp("output.event_stream").EventStream
        ev = (d.log_events if d else None) or es(sys.stdout, jsonl=True)
        ev.error(err)
        return int(err.exit_code)
    out, rnd = _imp("output"), _imp("output.rendering")
    rk = {
        "command": opt.get("cmd") or PRIMARY_CLI_NAME,
        "output": "json",
        "version": __version__,
    }
    m = opt.get("meta") or out.render_meta(**rk)
    dbg, rtid = d.debug if d else False, opt.get("rtid")
    if pfx := opt.get("pfx"):
        with _imp("output.follow_up").follow_up_scope(pfx):
            env = out.render_error(err, debug=dbg, meta=m, runtime_identity=rtid)
    else:
        env = out.render_error(err, debug=dbg, meta=m, runtime_identity=rtid)
    if d and d.cfg_out:
        env = _imp("output.projection").project_deployment_response(env)
    w, c = d.wide if d else False, d.compact if d else cmp_
    with rnd.wide_output_scope(w), rnd.compact_output_scope(c):
        emit(env, pretty=d.pretty if d else False)
    return int(err.exit_code)


def _tty_err(lines: tuple[str, ...], rc: Any) -> int:
    tt = _imp("output.terminal").terminal_text
    scrub = _imp("core.redaction").scrub_public_text
    for ln in lines:
        print(tt(scrub(ln)), file=sys.stderr)
    return int(rc)


def _emit_arg(err: CLIError, **opt: Any) -> int:
    req, cmp_ = opt.get("req"), opt.get("cmp_", False)
    cmd, pfx = opt.get("cmd"), opt.get("pfx")
    if req == "jsonl":
        return _emit_err(err, mode="jsonl")
    tty = req != "json" and not opt.get("no_in", False) and _stream_is_tty(sys.stdout)
    if req == "pretty" or tty:
        lns = opt.get("lns") or (f"{cmd or PRIMARY_CLI_NAME}: error: {err.message}",)
        return _tty_err(lns, err.exit_code)
    return _emit_err(err, cmp_=cmp_, cmd=cmd, pfx=pfx)


def _resolve_dispatch(a: argparse.Namespace) -> tuple[Any, Any]:
    exp, cmp_ = a.output, bool(_g(a, "compact", False))
    no_in, proj = bool(_g(a, "no_input", False)), _g(a, "jq", None)
    d_cmd = _build_command_name(a) if _g(a, "command_path", None) else PRIMARY_CLI_NAME
    d_pfx = _ns_prefix(a)
    kw = {
        "req": "pretty" if a.pretty or exp == "pretty" else exp,
        "no_in": no_in,
        "cmd": d_cmd,
        "pfx": d_pfx,
    }
    if a.pretty and exp in {"json", "jsonl"}:
        m = f"--pretty cannot be combined with --output {exp}"
        return None, _emit_arg(
            ArgumentError(m), req=exp, no_in=no_in, cmp_=cmp_, cmd=d_cmd, pfx=d_pfx
        )
    if cmp_ and (a.pretty or exp in {"pretty", "jsonl"}):
        m = "--compact cannot be combined with --pretty or --output pretty/jsonl."
        return None, _emit_arg(ArgumentError(m), **kw)
    if proj is not None and exp in {"pretty", "jsonl"}:
        m = "--jq prints a projected value; select --output json or omit --output."
        return None, _emit_arg(ArgumentError(m), **kw, cmp_=cmp_)
    jq_p = bool(a.pretty and proj is not None)
    if proj is not None or cmp_:
        a.output = "json"
    elif a.pretty or exp is None:
        a.output = "pretty" if a.pretty or _stream_is_tty(sys.stdout) else "json"
    mode, pretty = a.output, a.output == "pretty"
    sf = a.command_path == ("models", "logs")
    sw = " ".join(a.command_path) in _WP.split("|")
    fl, wt = bool(_g(a, "follow", False)) and sf, bool(_g(a, "watch", False))
    ss, st = sf or sw, fl or wt
    if proj is not None and st:
        m = f"--jq cannot be combined with a {'streaming' if wt else 'log'} event stream."
        rk = "pretty" if pretty else exp
        return None, _emit_arg(
            ArgumentError(m), req=rk, no_in=no_in, cmd=d_cmd, pfx=d_pfx
        )
    ev = None
    if mode == "jsonl":
        es = _imp("output.event_stream").EventStream
        ev = a.log_events = es(sys.stdout, jsonl=True)
    if not hasattr(a, "handler"):
        if mode == "jsonl":
            m = "Select --follow or --watch for JSONL output." if ss else _JM
            d_u = None if ss else {"reason": "jsonl_unsupported_for_command"}
            ev.error(e := ArgumentError(m, details=d_u))
            return None, int(e.exit_code)
        a.print_help()
        return None, int(ExitCode.OK)
    cfg_out = a.command == "deploy" or " ".join(a.command_path[:2]) in _CP.split("|")
    d = SimpleNamespace(output_mode=mode, pretty=pretty, compact=cmp_, proj=proj)
    d.wide, d.debug = bool(_g(a, "wide", False)), bool(_g(a, "debug", False))
    d.jq_pretty, d.cfg_out, d.cmd = jq_p, cfg_out, _build_command_name(a)
    d.sup_stream, d.following, d.watching = ss, fl, wt
    d.streaming, d.log_events = st, ev
    return d, None


def _stdin_req(a: argparse.Namespace) -> bool:
    if any(_g(a, n, False) for n in ("api_key_stdin", "api_key_value_stdin")):
        return True
    return any(_g(a, n, None) == "-" for n in _SFD.split())


def _validate_args(a: Any, p: argparse.ArgumentParser, d: SimpleNamespace) -> None:
    ci = _imp("core.control_input")
    if d.proj is not None:
        _imp("output.projection").project_response({"ok": False}, path=d.proj)
    cp = a.command_path
    if a.command in {"completion", "deploy"}:
        __getattr__(a.command).validate_arguments(a)
        if a.command == "completion" and p.prog == PRIMARY_CLI_NAME:
            a.__dict__.setdefault("_completion_parser", p)
    elif cp == ("models", "logs"):
        __getattr__("models").validate_log_args(a, d.following)
    elif cp in {("models", "snapshot", "create"), ("models", "benchmark")}:
        sub = "benchmark" if cp[1] == "benchmark" else "snapshot_create"
        getattr(__getattr__("models"), f"validate_{sub}_arguments")(a)
    if _g(a, "apply_evidence_input", False):
        ci.validate_apply_evidence(a.plan_file, a.apply_result_file, a.receipt_file)
    for attr, val in vars(a).items():
        if attr.endswith("_json") and isinstance(val, str):
            if attr == "plan_json":
                if val:
                    ep = _imp("deploy.deploy_executor").parse_json_payload
                    ep(val, source="--plan-json")
            else:
                ci.parse_json_argument(val, option=f"--{attr.replace('_', '-')}")
    if _g(a, "output", None) == "jsonl":
        if not d.sup_stream:
            det = {"reason": "jsonl_unsupported_for_command"}
            raise ArgumentError(_JM, details=det)
        if not d.streaming or d.pretty:
            m = "--output jsonl requires --follow or --watch and cannot be combined with --pretty."
            raise ArgumentError(m)
    if d.watching:
        ws = _imp("clients.watch_stream")
        ws.validate_watch_arguments(a, output_mode=d.output_mode)
    no_w = cp == ("deploy", "apply") and not a.wait
    if _g(a, "progress", None) is not None and no_w:
        raise ArgumentError("deploy apply --progress requires --wait.")
    if a.no_input and sys.stdin.isatty() and _stdin_req(a):
        m = "--no-input cannot read data from a TTY; pipe explicit input or use a file."
        raise ArgumentError(m, details={"reason": "terminal_input_disabled"})


def _emit_payload(pl: Any, *, ctx: Any, d: Any, pfx: Any, get_m: Any) -> None:
    if pl is None:
        return
    out, pj, rnd = _imp("output"), _imp("output.projection"), _imp("output.rendering")
    fu, m = _imp("output.follow_up"), get_m()
    if ident := _imp("core.context").environment_identity(ctx.settings):
        m["environment"] = ident
    with fu.follow_up_scope(pfx):
        env = out.ensure_payload_shape(pl, meta=m)
    if d.cfg_out:
        env = pj.project_deployment_response(env)
        m.clear()
        m.update(env["meta"])
    if d.proj:
        try:
            proj = pj.project_response(env, path=d.proj)
        except CLIError as e:
            e.data, e.warnings = env["data"], env["warnings"]
            ed = {"operation_completed": True, "operation_meta": env["meta"]}
            e.details |= ed | {"operation_summary": env["summary"]}
            raise
        if env.get("ok"):
            print(pj.render_value_only(proj, pretty=d.jq_pretty, compact=d.compact))
            return
    with rnd.wide_output_scope(d.wide), rnd.compact_output_scope(d.compact):
        emit(env, pretty=ctx.pretty)


def _runtime_identity(c: object) -> dict[str, object] | None:
    fn = _imp("core.context").environment_identity
    return fn(_g(c, "settings", None)) or None


def _main(argv: Any = None) -> int:
    av = list(sys.argv[1:] if argv is None else argv)
    if av == ["--version"]:
        print(f"{PRIMARY_CLI_NAME} {__version__}")
        return int(ExitCode.OK)
    p = build_parser()
    try:
        a = p.parse_args(av)
    except _ParserArgumentError as e:
        opts = av[: av.index("--")] if "--" in av else av
        u = e.details.get("usage", p.format_usage().strip())
        hc = e.details.get("help_command", f"{p.prog} --help")
        lns = (u, f"{p.prog}: error: {e.message}", f"Run '{hc}' for more information.")
        kw = {"req": _requested_error_output(av, e.parser), "lns": lns}
        kw |= {
            "no_in": "--no-input" in opts,
            "cmp_": "--compact" in opts,
            "cmd": e.parser.prog,
            "pfx": _argv_prefix(opts),
        }
        return _emit_arg(e, **kw)
    d, early = _resolve_dispatch(a)
    if early is not None or d is None:
        return 0 if early is None else early
    meta, ctx, cx = None, None, _imp("core.context")

    def _gm() -> dict[str, Any]:
        nonlocal meta
        if meta is None:
            rm = _imp("output").render_meta
            meta = rm(command=d.cmd, output=d.output_mode, version=__version__)
        return meta

    try:
        _validate_args(a, p, d)
        if d.streaming and d.log_events is None:
            es = _imp("output.event_stream").EventStream
            d.log_events = a.log_events = es(
                sys.stdout, jsonl=d.output_mode != "pretty"
            )
        rs = r(a) if callable(r := _g(a, "requires_settings", False)) else bool(r)
        dc: Any = None
        kw = {"command": d.cmd, "version": __version__, "require_settings": rs}
        try:
            ctx = create_context(a, **kw)
        except _imp("core.errors").ConfigError as e:
            dc, ctx = e, create_context(a, **{**kw, "require_settings": False})
        if d.log_events is not None:
            d.log_events.identity.update(_runtime_identity(ctx) or {})
        _require_explicit_write(a, ctx, raw_argv=av)
        if dc is not None:
            raise dc
        rsec = _g(a, "read_timeout", None)
        if _g(a, "writes_plain_text", False):
            _run_read(rsec, lambda: a.handler(a, ctx))
            return int(ExitCode.OK)
        pfx, fu = cx.follow_up_prefix(a, ctx.settings), _imp("output.follow_up")
        with fu.follow_up_scope(pfx), cx.scoped_follow_up_errors(pfx):
            if (
                _g(a, "watch", False)
                or _g(a, "follow", False)
                or a.command == "configure"
            ):
                rsec = None
            pl = _run_read(rsec, lambda: a.handler(a, ctx))
        _emit_payload(pl, ctx=ctx, d=d, pfx=pfx, get_m=_gm)
        return int(ExitCode.OK)
    except BrokenPipeError:
        raise
    except CLIError as e:
        if d.log_events is not None:
            return _emit_err(e, d=d)
        fu = _imp("output.follow_up")
        with fu.follow_up_scope(cx.follow_up_prefix(a, ctx.settings if ctx else None)):
            return _emit_err(e, d=d, meta=_gm(), rtid=_runtime_identity(ctx))
    except KeyboardInterrupt:
        m = "Operation interrupted by user."
        e = CLIError(code="interrupted", message=m, exit_code=ExitCode.INTERRUPTED)
        if d.pretty and d.log_events is None:
            return _tty_err(("Interrupted.",), e.exit_code)
        d.cfg_out = False
        return _emit_err(e, d=d, meta=_gm(), rtid=_runtime_identity(ctx))
    except Exception:
        if d.log_events is not None:
            m = "Unexpected log following failure."
            return _emit_err(CLIError(code="internal_error", message=m), d=d)
        out, rnd = _imp("output"), _imp("output.rendering")
        with rnd.wide_output_scope(d.wide), rnd.compact_output_scope(d.compact):
            rtid = _runtime_identity(ctx)
            rk = {"debug": d.debug, "meta": _gm(), "runtime_identity": rtid}
            emit(out.render_unexpected_error(**rk), pretty=d.pretty)
        return int(ExitCode.UNKNOWN_ERROR)
    finally:
        if callable(close := _g(ctx, "close", None)):
            with suppress(Exception):
                close()


def _run_read(sec: float | None, fn: Any) -> Any:
    if sec is None:
        return fn()
    rde = _imp("core.read_deadline").ReadDeadlineExpired
    try:
        return bounded_read(sec, fn)
    except rde:
        m = "The command read deadline expired; no complete result is available."
        d = {"read_timeout": sec, "complete": False}
        raise APIError(m, code="read_timeout", details=d) from None


def _print_tgt(op: str, tgt: dict[str, object], ident: dict[str, object]) -> None:
    tt, ps = _imp("output.terminal").terminal_text, [f"Confirmed target: {op}"]
    if tgt:
        dm = {"target_profile": "profile"}
        ps.append(f"({', '.join(f'{dm.get(k, k)}={v}' for k, v in tgt.items())})")
    ks = (("profile", "profile"), ("server_url", "server"), ("organization_id", "org"))
    if ctx := [f"{lbl}={ident[k]}" for k, lbl in ks if ident.get(k)]:
        ps.append(f"[{', '.join(ctx)}]")
    print(tt(" ".join(ps)), file=sys.stderr)


def _require_explicit_write(
    a: argparse.Namespace,
    c: object,
    raw_argv: Sequence[str] | None = None,
) -> None:
    """Require --yes/--confirm or TTY confirmation before remote writes."""
    no_in = bool(_g(a, "no_input", False))
    can_p = _stream_is_tty(sys.stdin) and not no_in and not _stdin_req(a)
    s, cx, ok_t = _g(c, "settings", None), _imp("core.context"), (str, int, bool)
    is_d = a.command_path == ("deploy",)
    is_pc = a.command_path in {("deploy", "apply"), ("models", "rollout", "apply")}
    if is_d:
        ds, dm = _g(a, "deploy_spec_file", None), _g(a, "deploy_model", None)
        dry_y = _g(a, "deploy_dry_run", False) or _g(a, "deploy_yes", False)
        if dry_y or can_p or (ds is None and dm is None):
            return
        kw = {"dry": False, "confirmed": False, "show_progress": False}
        kw |= {"no_input": no_in, "raw_sources": True}
        req = __getattr__("deploy").launch_request(a, **kw)
        fs = ("model", "spec_file", "cluster_id")
        tgt = {k: v for k in fs if isinstance(v := _g(a, f"deploy_{k}", None), ok_t)}
        op, rsn = "deploy", "confirmation_required_before_dispatch"
    else:
        if not is_pc and _g(a, "confirmation", None) != "yes":
            return
        if _g(a, "dry_run", False):
            return
        tgt = {k: v for k in _TKS.split() if isinstance(v := _g(a, k, None), ok_t)}
        if isinstance(mm := _g(a, "maintenance_message", None), str):
            tgt["maintenance_message"] = "<set>" if mm else "<clear>"
        op = _build_command_name(a)
        rsn = "confirmation_required" + ("" if is_pc else "_before_dispatch")
    ident = cx.environment_identity(s)
    det = {"reason": rsn, "operation": op, "identity": ident, "target": tgt}
    det["remote_write"] = False
    if is_d:
        dcc = _imp("deploy.launch_deployment").deploy_continuation_commands
        det["continuation_commands"] = dcc(req, cx.follow_up_prefix(a, s))
        m = "This deployment requires explicit --yes (or --confirm) in non-interactive mode; use --dry-run to preview or deploy plan -> deploy apply --confirm."
        raise UserActionRequiredError(m, details=det)
    attr = "confirm" if is_pc else "yes"
    if not _g(a, attr, False):
        if can_p:
            _print_tgt(op, tgt, ident)
            print("Proceed? [y/N]: ", end="", file=sys.stderr, flush=True)
            if sys.stdin.readline().strip().lower() in {"y", "yes"}:
                setattr(a, attr, True)
                return
            m_c = "Write operation cancelled by user."
            raise UserActionRequiredError(m_c, details={**det, "cancelled": True})
        alt, kind = ("yes", "plan") if is_pc else ("confirm", "effective target")
        if sug := _confirm_suggestion(
            a, cx.follow_up_prefix(a, s), attr, raw_argv=raw_argv
        ):
            det["suggested_commands"] = [sug]
        msg = f"This write requires explicit --{attr} (or --{alt}), including on a TTY; review the {kind} first."
        raise UserActionRequiredError(msg, details=det)
    if _g(c, "pretty", False):
        _print_tgt(op, tgt, ident)


def _build_command_name(args: argparse.Namespace) -> str:
    return " ".join((PRIMARY_CLI_NAME, *args.command_path))


def _requested_error_output(argv: Any, parser: argparse.ArgumentParser) -> str | None:
    pkw = {"add_help": False, "allow_abbrev": False, "exit_on_error": False}
    rp = argparse.ArgumentParser(**pkw)
    for act in parser._actions:
        if act.option_strings:
            kw = {"action": "store_true"} if act.nargs == 0 else {"nargs": act.nargs}
            kw |= {"dest": act.dest, "default": argparse.SUPPRESS}
            rp.add_argument(*act.option_strings, **kw)
    opts = list(argv[: argv.index("--")] if "--" in argv else argv)
    out, pretty, cmp_, idx = None, False, False, 0
    while idx < len(opts):
        rec = None
        for step in (1, 2):
            toks = opts[idx : idx + step]
            with suppress(argparse.ArgumentError):
                rec, extras = rp.parse_known_args(toks)
                break
        if rec is None:
            idx += 1
            continue
        out, pretty = _g(rec, "output", out), pretty or _g(rec, "pretty", False)
        cmp_ = cmp_ or _g(rec, "compact", False)
        idx += max(1, len(toks) - len(extras))
    if out in {"json", "jsonl"}:
        return out
    return "pretty" if pretty or out == "pretty" else ("json" if cmp_ else None)


_GK = {"b": {"action": "store_true"}, "m": {"metavar": "EXPR"}}
_GK["c"] = {"choices": ("json", "pretty", "jsonl")}


def _build_global_runtime_options_parent(*, defaults: bool) -> argparse.ArgumentParser:
    pid = _imp("core.control_input").positive_id
    parent = argparse.ArgumentParser(add_help=False)
    for ln in _GO_S.split("||"):
        rf, kind, h = ln.split("|", 2)
        dflt = (False if kind == "b" else None) if defaults else argparse.SUPPRESS
        extra = {"type": pid} if kind == "i" else _GK.get(kind, {})
        parent.add_argument(*rf.split(), help=h, default=dflt, **extra)
    return parent


def _stream_is_tty(stream: object) -> bool:
    """Return whether stream is an interactive terminal."""
    fn = _g(stream, "isatty", None)
    try:
        return bool(fn()) if callable(fn) else False
    except (OSError, ValueError):
        return False
