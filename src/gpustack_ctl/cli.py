"""Top-level CLI entrypoint and dispatch."""

from __future__ import annotations

import argparse
import importlib
import os
import re
import sys
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from . import __version__
from .core.errors import (
    APIError,
    ArgumentError,
    CLIError,
    UserActionRequiredError,
    ValidationError,
)
from .core.exit_codes import ExitCode

PRIMARY_CLI_NAME = "gpustackctl"

_COMMAND_MODULES = (
    "configuration",
    "status",
    "deploy",
    "models",
    "instances",
    "access",
    "capabilities",
    "completion",
    "routes",
    "route_targets",
    "model_providers",
    "api_keys",
    "clusters",
    "backends",
    "inventory",
)


def __getattr__(name: str) -> Any:
    """Resolve command submodules on demand so `cli` import stays lightweight."""
    if name in _COMMAND_MODULES:
        module = importlib.import_module(f".commands.{name}", __package__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def create_context(*args: Any, **kwargs: Any) -> Any:
    """Defer importing `core.context` until dispatch while staying patchable."""
    from .core.context import create_context as _create_context

    return _create_context(*args, **kwargs)


def bounded_read(*args: Any, **kwargs: Any) -> Any:
    """Defer importing `core.read_deadline` until dispatch while staying patchable."""
    from .core.read_deadline import bounded_read as _bounded_read

    return _bounded_read(*args, **kwargs)


def emit(*args: Any, **kwargs: Any) -> Any:
    """Defer importing `output` until payload emission while staying patchable."""
    from .output import emit as _emit

    return _emit(*args, **kwargs)


_STDIN_FILE_DESTS = (
    "api_key_file",
    "apply_result_file",
    "baseline_snapshot",
    "benchmark_result",
    "body_file",
    "change_file",
    "deploy_spec_file",
    "patch_file",
    "plan_file",
    "plan_input_file",
    "prompts_file",
    "receipt_file",
    "rollout_file",
    "runtime_plan_file",
    "runtime_receipt_file",
    "snapshot",
    "snapshot_file",
    "spec_file",
)


def _close_matches(word: str, candidates: list[str]) -> list[str]:
    """Return candidates close enough to be worth naming.

    Mirrors the behaviour of `git` and `kubectl`: suggest a short list, and say
    nothing rather than guess when nothing is close.
    """
    import difflib

    return difflib.get_close_matches(word, candidates, n=3, cutoff=0.6)


_TOP_LEVEL_RESOURCE_HINTS: dict[str, list[str]] = {
    "model-files": ["models files"],
    "model_files": ["models files"],
    "model-file": ["models files"],
    "model-instances": ["instances", "models status", "models logs"],
    "model_instances": ["instances", "models status", "models logs"],
    "model-evaluations": ["deploy evaluate"],
    "model_evaluations": ["deploy evaluate"],
    "model-routes": ["routes"],
    "model_routes": ["routes"],
    "model-route-targets": ["route-targets"],
    "model_route_targets": ["route-targets"],
    "model_providers": ["model-providers"],
    "model-provider": ["model-providers"],
    "model_provider": ["model-providers"],
    "providers": ["model-providers"],
    "provider": ["model-providers"],
    "orgs": ["config whoami", "config check --check-tenant"],
    "org": ["config whoami", "config check --check-tenant"],
    "organizations": ["config whoami", "config check --check-tenant"],
    "whoami": ["config whoami"],
}


def _suggest_for_error(
    message: str, parser: argparse.ArgumentParser
) -> tuple[list[str], bool] | None:
    """Name likely intended commands or options for one parser error.

    The second element says whether the suggestion should replace the verbose
    choice list in the message, as `git` and `kubectl` do for a typo.
    """
    subparsers = [
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    ]
    match = re.match(r"^argument (?P<dest>[^:]+): invalid choice: ", message)
    if match and subparsers:
        dest = match.group("dest")
        valid_dests = {"command", "<command>", "subcommand", "<subcommand>"} | {
            name
            for action in subparsers
            for name in (action.dest, action.metavar)
            if name
        }
        if dest in valid_dests:
            quoted = message[match.end() :].split("(", 1)[0].strip().strip("'\"")
            if dest.strip("<>") == "command":
                direct_hint = _TOP_LEVEL_RESOURCE_HINTS.get(quoted.lower())
                if direct_hint:
                    return (direct_hint, True)
            choices: list[str] = []
            for action in subparsers:
                choices.extend(action.choices)
            matches = _close_matches(quoted, choices)
            return (matches, True) if matches else None
    marker = "unrecognized argument: "
    if marker in message:
        token = message.split(marker, 1)[1].split(" ", 1)[0].strip()
        if not token.startswith("-"):
            return None
        if token == "--json":
            return (["--output json"], False)
        options = sorted(
            {
                option
                for action in parser._actions
                for option in action.option_strings
                if option.startswith("--")
            }
        )
        matches = _close_matches(token, options)
        return (matches, False) if matches else None
    return None


class _ParserArgumentError(ArgumentError):
    def __init__(self, message: str, parser: argparse.ArgumentParser) -> None:
        self.parser = parser
        super().__init__(
            message,
            details={
                "usage": parser.format_usage().strip(),
                "help_command": f"{parser.prog} --help",
            },
        )


class _ArgumentParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs["allow_abbrev"] = False
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> None:
        # _parse_optional already attaches an option hint; only add one here for
        # messages that did not pass through it, such as an invalid subcommand.
        if "did you mean" not in message:
            found = _suggest_for_error(message, self)
            if found:
                matches, replace = found
                hint = " or ".join(matches)
                message = (
                    f"{message.split('(', 1)[0].strip()}; did you mean {hint}?"
                    if replace
                    else f"{message} (did you mean {hint}?)"
                )
        raise _ParserArgumentError(message, self)

    def _reject_unknown_option(self, arg_string: str) -> None:
        unknown = arg_string.partition("=")[0]
        found = _suggest_for_error(f"unrecognized argument: {unknown}", self)
        self.error(
            f"unrecognized argument: {unknown}"
            + (f" (did you mean {' or '.join(found[0])}?)" if found else "")
        )

    def _reject_unknown_parent_options(self, arg_strings: Sequence[str]) -> None:
        index = 0
        while index < len(arg_strings):
            token = arg_strings[index]
            if token == "--":
                break
            option = super()._parse_optional(token)
            if option is None:
                # Stop at the first positional token (subcommand or invalid choice)
                # so tokens after a valid subcommand stay owned by that child.
                break
            matches = option if isinstance(option, list) else [option]
            if len(matches) > 1:
                break
            action, _option_string, sep, explicit_arg = matches[0]
            if action is None:
                self._reject_unknown_option(token)
            if action.nargs == 0:
                if sep == "" and explicit_arg:
                    rest = explicit_arg
                    while rest:
                        sub_opt = super()._parse_optional("-" + rest)
                        sub_matches = (
                            sub_opt if isinstance(sub_opt, list) else [sub_opt]
                        )
                        if len(sub_matches) != 1:
                            break
                        sub_action, _sub_opt_str, sub_sep, sub_arg = sub_matches[0]
                        if sub_action is None:
                            self._reject_unknown_option("-" + rest)
                        if sub_action.nargs == 0 and sub_sep == "" and sub_arg:
                            rest = sub_arg
                            continue
                        if (
                            sub_action.nargs is None
                            and not sub_arg
                            and index + 1 < len(arg_strings)
                            and arg_strings[index + 1] != "--"
                            and super()._parse_optional(arg_strings[index + 1]) is None
                        ):
                            index += 1
                        break
                index += 1
            elif explicit_arg is not None:
                index += 1
            elif action.nargs is None:
                if (
                    index + 1 < len(arg_strings)
                    and arg_strings[index + 1] != "--"
                    and super()._parse_optional(arg_strings[index + 1]) is None
                ):
                    index += 2
                else:
                    break
            elif isinstance(action.nargs, int):
                consumed = 0
                while (
                    consumed < action.nargs
                    and index + 1 + consumed < len(arg_strings)
                    and arg_strings[index + 1 + consumed] != "--"
                    and super()._parse_optional(arg_strings[index + 1 + consumed])
                    is None
                ):
                    consumed += 1
                if consumed < action.nargs:
                    break
                index += 1 + consumed
            else:
                break

    def parse_known_args(self, args=None, namespace=None):
        if any(isinstance(a, argparse._SubParsersAction) for a in self._actions):
            arg_strings = sys.argv[1:] if args is None else list(args)
            self._reject_unknown_parent_options(arg_strings)
            return super().parse_known_args(arg_strings, namespace)
        return super().parse_known_args(args, namespace)

    def _parse_optional(self, arg_string):
        option = super()._parse_optional(arg_string)
        # Supported argparse versions return either a tuple or a list of matches.
        match = option[0] if isinstance(option, list) else option
        # Parent parsers reject unknown pre-subcommand options in parse_known_args;
        # leaf parsers reject here before consuming an unknown option's value as a target.
        if (
            match is not None
            and match[0] is None
            and not any(
                isinstance(a, argparse._SubParsersAction) for a in self._actions
            )
        ):
            self._reject_unknown_option(arg_string)
        return option

    def _get_values(self, action, arg_strings):
        # Python 3.11 converts an omitted positional's SUPPRESS default through
        # its type validator. Keep it omitted instead of validating the sentinel.
        if (
            not arg_strings
            and not action.option_strings
            and action.nargs == "?"
            and action.default is argparse.SUPPRESS
        ):
            return argparse.SUPPRESS
        return super()._get_values(action, arg_strings)


def _command_module(name: str) -> Any:
    """Return an already-imported (possibly patched) command module or import it."""
    module = globals().get(name)
    if module is not None:
        return module
    return __getattr__(name)


def build_parser(*, prog: str = PRIMARY_CLI_NAME) -> argparse.ArgumentParser:
    """Construct the top-level argument parser."""
    from .cli_help import complete_help

    global_options = _build_global_runtime_options_parent(defaults=True)
    subcommand_global_options = _build_global_runtime_options_parent(defaults=False)
    parser = _ArgumentParser(
        prog=prog,
        usage="%(prog)s [options] <command> [args]",
        description="Deploy models and manage GPUStack resources.",
        parents=[global_options],
    )
    parser.set_defaults(print_help=parser.print_help)
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        title="Commands",
        metavar="<command>",
        prog=prog,
    )
    commands_group = parser._action_groups.pop()
    parser._action_groups.insert(
        parser._action_groups.index(parser._optionals), commands_group
    )
    parents = (subcommand_global_options,)
    for mod_name in _COMMAND_MODULES:
        _command_module(mod_name).register(subparsers, parents=parents)
    _bind_command_paths(parser)
    complete_help(parser)
    return parser


def _bind_command_paths(
    parser: argparse.ArgumentParser, path: tuple[str, ...] = ()
) -> None:
    """Derive canonical paths from registration, independent of help and nesting depth."""
    parser.set_defaults(command_path=path)
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                _bind_command_paths(child, (*path, name))


def main(argv: Sequence[str] | None = None) -> int:
    """Finish stdout while exceptions can still be handled by the CLI."""
    try:
        result = _main(argv)
        sys.stdout.flush()
        return result
    except BrokenPipeError:
        # CPython flushes stdout again at shutdown. Discard its pending buffer
        # without closing/replacing the caller's stream or changing SIGPIPE.
        with suppress(OSError, ValueError):
            descriptor = sys.stdout.fileno()
            null = os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(null, descriptor)
            finally:
                os.close(null)
        return int(ExitCode.OK)


@dataclass(frozen=True)
class _DispatchSettings:
    explicit_output: str | None
    output_mode: str
    pretty: bool
    compact: bool
    wide: bool
    debug: bool
    no_input: bool
    projection_path: str | None
    jq_pretty: bool
    configuration_output: bool
    command_name: str
    supports_follow: bool
    supports_watch: bool
    supports_streaming: bool
    following: bool
    watching: bool
    streaming: bool
    log_events: Any


def _handle_parser_argument_error(
    exc: _ParserArgumentError, argv_list: list[str], parser: argparse.ArgumentParser
) -> int:
    options = argv_list[: argv_list.index("--")] if "--" in argv_list else argv_list
    requested_output = _requested_error_output(argv_list, exc.parser)
    if requested_output == "jsonl":
        from .output.event_stream import EventStream

        EventStream(sys.stdout, jsonl=True).error(exc)
    elif requested_output != "pretty" and (
        requested_output == "json"
        or "--no-input" in options
        or not _stream_is_tty(sys.stdout)
    ):
        from .output import render_error, render_meta
        from .output.rendering import compact_output_scope

        with compact_output_scope("--compact" in options):
            emit(
                render_error(
                    exc,
                    meta=render_meta(
                        command=PRIMARY_CLI_NAME,
                        output="json",
                        version=__version__,
                    ),
                ),
                pretty=False,
            )
    else:
        from .output.terminal import terminal_text

        usage = exc.details.get("usage", parser.format_usage().strip())
        help_command = exc.details.get("help_command", f"{parser.prog} --help")
        print(terminal_text(usage), file=sys.stderr)
        print(terminal_text(f"{parser.prog}: error: {exc.message}"), file=sys.stderr)
        print(
            terminal_text(f"Run '{help_command}' for more information."),
            file=sys.stderr,
        )
    return int(exc.exit_code)


def _resolve_dispatch_settings(
    args: argparse.Namespace,
) -> tuple[_DispatchSettings | None, int | None]:
    explicit_output = args.output
    compact = bool(getattr(args, "compact", False))
    if args.pretty and explicit_output in {"json", "jsonl"}:
        error = ArgumentError(
            f"--pretty cannot be combined with --output {explicit_output}"
        )
        if explicit_output == "jsonl":
            from .output.event_stream import EventStream

            EventStream(sys.stdout, jsonl=True).error(error)
        else:
            from .output import render_error, render_meta
            from .output.rendering import compact_output_scope

            with compact_output_scope(compact):
                emit(
                    render_error(
                        error,
                        meta=render_meta(
                            command=PRIMARY_CLI_NAME, output="json", version=__version__
                        ),
                    ),
                    pretty=False,
                )
        return None, int(error.exit_code)
    if compact and (args.pretty or explicit_output in {"pretty", "jsonl"}):
        error = ArgumentError(
            "--compact cannot be combined with --pretty or --output pretty/jsonl."
        )
        if explicit_output == "jsonl":
            from .output.event_stream import EventStream

            EventStream(sys.stdout, jsonl=True).error(error)
            return None, int(error.exit_code)
        return None, _emit_argument_error(
            error,
            pretty=bool(args.pretty or explicit_output == "pretty"),
            explicit_output=explicit_output,
            no_input=bool(getattr(args, "no_input", False)),
            compact=False,
        )
    # Resolve once from complete, explicitly registered option spellings.
    projection_path = getattr(args, "jq", None)
    if projection_path is not None and explicit_output in {"pretty", "jsonl"}:
        return None, _emit_argument_error(
            ArgumentError(
                "--jq prints a projected value; select --output json or omit --output."
            ),
            pretty=bool(args.pretty or explicit_output == "pretty"),
            explicit_output=explicit_output,
            no_input=bool(getattr(args, "no_input", False)),
            compact=compact,
        )
    jq_pretty = bool(args.pretty and projection_path is not None)
    if projection_path is not None or compact:
        args.output = "json"
    elif args.pretty:
        args.output = "pretty"
    elif explicit_output is not None:
        args.output = explicit_output
    else:
        args.output = "pretty" if _stream_is_tty(sys.stdout) else "json"
    pretty = args.output == "pretty"
    debug = bool(getattr(args, "debug", False))
    no_input = bool(getattr(args, "no_input", False))
    output_mode = args.output
    configuration_output = args.command == "deploy" or args.command_path[:2] in {
        ("models", "snapshot"),
        ("models", "restore-plan"),
        ("models", "runtime"),
        ("models", "rollout"),
        ("models", "restore-verify"),
        ("models", "benchmark"),
    }
    command_name = _build_command_name(args)
    supports_follow = args.command_path == ("models", "logs")
    supports_watch = args.command_path in {
        ("models", "list"),
        ("models", "files"),
        ("models", "my-models"),
        ("instances", "list"),
        ("workers", "list"),
        ("gpu-devices", "list"),
    }
    supports_streaming = supports_follow or supports_watch
    following = bool(getattr(args, "follow", False)) and supports_follow
    watching = bool(getattr(args, "watch", False))
    streaming = following or watching
    if projection_path is not None and streaming:
        return None, _emit_argument_error(
            ArgumentError(
                "--jq cannot be combined with a streaming event stream."
                if watching
                else "--jq cannot be combined with a log event stream."
            ),
            pretty=pretty,
            explicit_output=explicit_output,
            no_input=no_input,
        )
    log_events = None
    if output_mode == "jsonl" or streaming:
        from .output.event_stream import EventStream

        log_events = EventStream(sys.stdout, jsonl=(output_mode != "pretty"))
        args.log_events = log_events

    if not hasattr(args, "handler"):
        if output_mode == "jsonl":
            error = (
                ArgumentError("Select --follow or --watch for JSONL output.")
                if supports_streaming
                else ArgumentError(
                    "--output jsonl is only supported on streaming commands with --follow or --watch.",
                    details={"reason": "jsonl_unsupported_for_command"},
                )
            )
            log_events.error(error)
            return None, int(error.exit_code)
        args.print_help()
        return None, int(ExitCode.OK)

    return _DispatchSettings(
        explicit_output=explicit_output,
        output_mode=output_mode,
        pretty=pretty,
        compact=compact,
        wide=bool(getattr(args, "wide", False)),
        debug=debug,
        no_input=no_input,
        projection_path=projection_path,
        jq_pretty=jq_pretty,
        configuration_output=configuration_output,
        command_name=command_name,
        supports_follow=supports_follow,
        supports_watch=supports_watch,
        supports_streaming=supports_streaming,
        following=following,
        watching=watching,
        streaming=streaming,
        log_events=log_events,
    ), None


def _validate_parsed_arguments(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    dispatch: _DispatchSettings,
) -> None:
    if dispatch.projection_path is not None:
        from .output.projection import project_response

        project_response({"ok": False}, path=dispatch.projection_path)
    if args.command == "completion":
        _command_module("completion").validate_arguments(args)
        if not hasattr(args, "_completion_parser") and parser.prog == PRIMARY_CLI_NAME:
            args._completion_parser = parser
    if args.command == "deploy":
        _command_module("deploy").validate_arguments(args)
    if args.command_path == ("models", "snapshot", "create"):
        _command_module("models").validate_snapshot_create_arguments(args)
    if args.command_path == ("models", "benchmark"):
        _command_module("models").validate_benchmark_arguments(args)
    if getattr(args, "apply_evidence_input", False):
        from .core.control_input import validate_apply_evidence

        validate_apply_evidence(
            args.plan_file, args.apply_result_file, args.receipt_file
        )
    _validate_local_json_arguments(args)
    if getattr(args, "output", None) == "jsonl":
        if not dispatch.supports_streaming:
            raise ArgumentError(
                "--output jsonl is only supported on streaming commands with --follow or --watch.",
                details={"reason": "jsonl_unsupported_for_command"},
            )
        if not dispatch.streaming or dispatch.pretty:
            raise ArgumentError(
                "--output jsonl requires --follow or --watch and cannot be combined with --pretty."
            )
    if dispatch.watching:
        from .clients.watch_stream import validate_watch_arguments

        validate_watch_arguments(args, output_mode=dispatch.output_mode)
    if (
        args.command_path == ("models", "logs")
        and getattr(args, "download_to", None) is not None
    ):
        from .models.model_logs import validate_log_download_options

        validate_log_download_options(
            download_to=args.download_to,
            source=args.source,
            worker_id=args.worker_id,
            container_name=args.container,
            previous=args.previous,
            follow=args.follow,
            grep=args.grep,
            grep_context=args.grep_context,
            offset=args.offset,
            limit=args.limit,
            tail=args.tail,
        )
    elif dispatch.following:
        if args.previous:
            raise ArgumentError(
                "--previous cannot be combined with --follow; GPUStack Server does not support live-following previous container logs.",
                details={"reason": "previous_follow_incompatible"},
            )
        if (
            getattr(args, "offset", None) is not None
            or getattr(args, "limit", None) is not None
        ):
            raise ArgumentError(
                "--offset and --limit cannot be combined with --follow.",
                details={"reason": "conflicting_log_range_options"},
            )
        if getattr(args, "grep", None) is not None or getattr(args, "grep_context", 0):
            raise ArgumentError(
                "--grep applies to one fetched sample; it cannot be combined with --follow.",
                details={"reason": "grep_follow_incompatible"},
            )
        from .core.control_input import validate_log_tail

        try:
            validate_log_tail(200 if args.tail is None else args.tail)
        except ValidationError as exc:
            raise ArgumentError(exc.message, details=exc.details) from None
    elif dispatch.supports_follow:
        from .models.log_filter import validate_grep
        from .models.model_logs import validate_log_download_options

        validate_log_download_options(
            download_to=None,
            source=args.source,
            worker_id=args.worker_id,
            container_name=args.container,
            previous=args.previous,
            follow=False,
            grep=args.grep,
            grep_context=args.grep_context,
            offset=args.offset,
            limit=args.limit,
            tail=args.tail,
        )
        validate_grep(getattr(args, "grep", None), getattr(args, "grep_context", 0))
    if (
        getattr(args, "progress", None) is not None
        and args.command_path == ("deploy", "apply")
        and not args.wait
    ):
        raise ArgumentError("deploy apply --progress requires --wait.")
    if args.no_input and sys.stdin.isatty() and _stdin_data_requested(args):
        raise ArgumentError(
            "--no-input cannot read data from a TTY; pipe explicit input or use a file.",
            details={"reason": "terminal_input_disabled"},
        )


def _run_with_read_deadline(
    read_seconds: float | None, action: Callable[[], Any]
) -> Any:
    if read_seconds is None:
        return action()
    from .core.read_deadline import ReadDeadlineExpired

    try:
        return bounded_read(read_seconds, action)
    except ReadDeadlineExpired:
        raise APIError(
            "The command read deadline expired; no complete result is available.",
            code="read_timeout",
            details={"read_timeout": read_seconds, "complete": False},
        ) from None


def _emit_command_payload(
    payload: Any,
    *,
    context: Any,
    dispatch: _DispatchSettings,
    prefix: str | None,
    get_meta: Callable[[], dict[str, Any]],
    set_meta: Callable[[dict[str, Any]], None],
) -> None:
    if payload is None:
        return
    from .core.context import environment_identity
    from .output import ensure_payload_shape
    from .output.follow_up import follow_up_scope
    from .output.projection import (
        project_deployment_response,
        project_response,
        render_value_only,
    )
    from .output.rendering import compact_output_scope, wide_output_scope

    active_meta = get_meta()
    identity = environment_identity(context.settings)
    if identity:
        active_meta["environment"] = identity
    with follow_up_scope(prefix):
        envelope = ensure_payload_shape(payload, meta=active_meta)
    if dispatch.configuration_output:
        envelope = project_deployment_response(envelope)
        set_meta(envelope["meta"])
    if dispatch.projection_path:
        try:
            projected = project_response(envelope, path=dispatch.projection_path)
        except CLIError as exc:
            exc.data = envelope["data"]
            exc.warnings = envelope["warnings"]
            exc.details.update(
                operation_completed=True,
                operation_summary=envelope["summary"],
                operation_meta=envelope["meta"],
            )
            raise
        if not envelope.get("ok"):
            with (
                wide_output_scope(dispatch.wide),
                compact_output_scope(dispatch.compact),
            ):
                emit(envelope, pretty=context.pretty)
        else:
            print(
                render_value_only(
                    projected, pretty=dispatch.jq_pretty, compact=dispatch.compact
                )
            )
        return
    with wide_output_scope(dispatch.wide), compact_output_scope(dispatch.compact):
        emit(envelope, pretty=context.pretty)


def _handle_cli_error(
    exc: CLIError,
    *,
    args: argparse.Namespace,
    context: Any,
    dispatch: _DispatchSettings,
    get_meta: Callable[[], dict[str, Any]],
) -> int:
    if dispatch.log_events is not None:
        dispatch.log_events.error(exc)
        return int(exc.exit_code)
    from .core.context import follow_up_prefix
    from .output import render_error
    from .output.follow_up import follow_up_scope
    from .output.rendering import compact_output_scope, wide_output_scope

    with follow_up_scope(follow_up_prefix(args, context.settings if context else None)):
        envelope = render_error(
            exc,
            debug=dispatch.debug,
            meta=get_meta(),
            runtime_identity=_runtime_identity(context),
        )
    if dispatch.configuration_output:
        from .output.projection import project_deployment_response

        envelope = project_deployment_response(envelope)
    with wide_output_scope(dispatch.wide), compact_output_scope(dispatch.compact):
        emit(envelope, pretty=dispatch.pretty)
    return int(exc.exit_code)


def _handle_keyboard_interrupt(
    *,
    context: Any,
    dispatch: _DispatchSettings,
    get_meta: Callable[[], dict[str, Any]],
) -> int:
    interrupted = CLIError(
        code="interrupted",
        message="Operation interrupted by user.",
        exit_code=ExitCode.INTERRUPTED,
    )
    if dispatch.log_events is not None:
        dispatch.log_events.error(interrupted)
    elif dispatch.pretty:
        from .output.terminal import terminal_text

        print(terminal_text("Interrupted."), file=sys.stderr)
    else:
        from .output import render_error
        from .output.rendering import compact_output_scope

        with compact_output_scope(dispatch.compact):
            emit(
                render_error(
                    interrupted,
                    meta=get_meta(),
                    runtime_identity=_runtime_identity(context),
                ),
                pretty=False,
            )
    return int(interrupted.exit_code)


def _handle_unexpected_error(
    *,
    context: Any,
    dispatch: _DispatchSettings,
    get_meta: Callable[[], dict[str, Any]],
) -> int:
    if dispatch.log_events is not None:
        dispatch.log_events.error(
            CLIError(code="internal_error", message="Unexpected log following failure.")
        )
        return int(ExitCode.UNKNOWN_ERROR)
    from .output import render_unexpected_error
    from .output.rendering import compact_output_scope, wide_output_scope

    with wide_output_scope(dispatch.wide), compact_output_scope(dispatch.compact):
        emit(
            render_unexpected_error(
                debug=dispatch.debug,
                meta=get_meta(),
                runtime_identity=_runtime_identity(context),
            ),
            pretty=dispatch.pretty,
        )
    return int(ExitCode.UNKNOWN_ERROR)


def _main(argv: Sequence[str] | None = None) -> int:
    """Parse and dispatch one command, including its structured errors."""

    argv_list = list(sys.argv[1:] if argv is None else argv)
    if argv_list == ["--version"]:
        print(f"{PRIMARY_CLI_NAME} {__version__}")
        return int(ExitCode.OK)

    parser = build_parser()
    try:
        args = parser.parse_args(argv_list)
    except _ParserArgumentError as exc:
        return _handle_parser_argument_error(exc, argv_list, parser)

    dispatch, early_exit = _resolve_dispatch_settings(args)
    if early_exit is not None or dispatch is None:
        return 0 if early_exit is None else early_exit

    meta: dict[str, Any] | None = None

    def _get_meta() -> dict[str, Any]:
        nonlocal meta
        if meta is None:
            from .output import render_meta

            meta = render_meta(
                command=dispatch.command_name,
                output=dispatch.output_mode,
                version=__version__,
            )
        return meta

    def _set_meta(new_meta: dict[str, Any]) -> None:
        nonlocal meta
        meta = new_meta

    context = None
    try:
        _validate_parsed_arguments(args, parser, dispatch)
        requires_settings = getattr(args, "requires_settings", False)
        if callable(requires_settings):
            requires_settings = requires_settings(args)
        from .core.errors import ConfigError

        deferred_config_error: ConfigError | None = None
        try:
            context = create_context(
                args,
                command=dispatch.command_name,
                version=__version__,
                require_settings=bool(requires_settings),
            )
        except ConfigError as exc:
            deferred_config_error = exc
            context = create_context(
                args,
                command=dispatch.command_name,
                version=__version__,
                require_settings=False,
            )
        if dispatch.log_events is not None:
            dispatch.log_events.identity.update(_runtime_identity(context) or {})
        _require_explicit_write(args, context)
        if deferred_config_error is not None:
            raise deferred_config_error
        if getattr(args, "writes_plain_text", False):
            _run_with_read_deadline(
                getattr(args, "read_timeout", None),
                lambda: args.handler(args, context),
            )
            return int(ExitCode.OK)

        from .core.context import follow_up_prefix, scoped_follow_up_errors
        from .output.follow_up import follow_up_scope

        prefix = follow_up_prefix(args, context.settings)
        with follow_up_scope(prefix), scoped_follow_up_errors(prefix):
            read_seconds = getattr(args, "read_timeout", None)
            if getattr(args, "watch", False) or (
                args.command == "configure"
                and not (
                    getattr(args, "check", False)
                    or getattr(args, "check_tenant", False)
                )
            ):
                read_seconds = None
            payload = _run_with_read_deadline(
                read_seconds, lambda: args.handler(args, context)
            )
        _emit_command_payload(
            payload,
            context=context,
            dispatch=dispatch,
            prefix=prefix,
            get_meta=_get_meta,
            set_meta=_set_meta,
        )
        return int(ExitCode.OK)
    except CLIError as exc:
        return _handle_cli_error(
            exc, args=args, context=context, dispatch=dispatch, get_meta=_get_meta
        )
    except BrokenPipeError:
        raise
    except KeyboardInterrupt:
        return _handle_keyboard_interrupt(
            context=context, dispatch=dispatch, get_meta=_get_meta
        )
    except Exception:
        return _handle_unexpected_error(
            context=context, dispatch=dispatch, get_meta=_get_meta
        )
    finally:
        close = getattr(context, "close", None)
        if callable(close):
            with suppress(Exception):
                close()


def _format_confirmed_target(
    *,
    operation: str,
    target: dict[str, object],
    identity: dict[str, object],
) -> str:
    parts = [f"Confirmed target: {operation}"]
    if target:
        rendered_target = ", ".join(
            f"{'profile' if key == 'target_profile' else key}={value}"
            for key, value in target.items()
        )
        parts.append(f"({rendered_target})")
    context_parts = []
    if identity.get("profile"):
        context_parts.append(f"profile={identity['profile']}")
    if identity.get("server_url"):
        context_parts.append(f"server={identity['server_url']}")
    if identity.get("organization_id"):
        context_parts.append(f"org={identity['organization_id']}")
    if context_parts:
        parts.append("[" + ", ".join(context_parts) + "]")
    return " ".join(parts)


def _stdin_data_requested(args: argparse.Namespace) -> bool:
    return any(
        getattr(args, name, False) for name in ("api_key_stdin", "api_key_value_stdin")
    ) or any(getattr(args, name, None) == "-" for name in _STDIN_FILE_DESTS)


def _validate_local_json_arguments(args: argparse.Namespace) -> None:
    """Validate inline --*-json flag syntax locally before config/auth/remote calls."""
    from .core.control_input import parse_json_argument

    for attr, value in vars(args).items():
        if not attr.endswith("_json") or not isinstance(value, str):
            continue
        if attr == "plan_json":
            if value:
                from .deploy.deploy_executor import parse_json_payload

                parse_json_payload(value, source="--plan-json")
            continue
        option = f"--{attr.replace('_', '-')}"
        parse_json_argument(value, option=option)


def _require_explicit_write(args: argparse.Namespace, context: object) -> None:
    """Require --yes/--confirm or interactive TTY [y/N] confirmation before remote writes."""
    if args.command_path == ("deploy",):
        if getattr(args, "deploy_dry_run", False):
            return
        can_prompt = (
            _stream_is_tty(sys.stdin)
            and not getattr(args, "no_input", False)
            and not _stdin_data_requested(args)
        )
        if can_prompt:
            return
        if (
            getattr(args, "deploy_spec_file", None) is None
            and getattr(args, "deploy_model", None) is None
        ):
            return
        if not getattr(args, "deploy_yes", False):
            from .core.context import environment_identity, follow_up_prefix
            from .deploy.launch_deployment import (
                LaunchRequest,
                deploy_continuation_commands,
            )

            settings = getattr(context, "settings", None)
            raw_sources = getattr(args, "deploy_sources", None)
            parsed_sources = (
                tuple(item.strip() for item in raw_sources.split(",") if item.strip())
                if isinstance(raw_sources, str)
                else ()
            )
            deploy_replicas = getattr(args, "deploy_replicas", None)
            deploy_wait_timeout = getattr(args, "deploy_wait_timeout", None)
            deploy_wait_interval = getattr(args, "deploy_wait_interval", None)
            launch_request = LaunchRequest(
                query=getattr(args, "deploy_model", None),
                spec_file=getattr(args, "deploy_spec_file", None),
                sources=parsed_sources,
                explicit_sources=bool(parsed_sources),
                cluster=getattr(args, "deploy_cluster_id", None),
                backend=getattr(args, "deploy_backend", None),
                replicas=1 if deploy_replicas is None else deploy_replicas,
                replicas_overridden=deploy_replicas is not None,
                distributed_across_workers=getattr(
                    args, "deploy_distributed_across_workers", None
                )
                or "auto",
                scheduling_preference=getattr(args, "deploy_placement_strategy", None)
                or "auto",
                wait_timeout_seconds=300.0
                if deploy_wait_timeout is None
                else deploy_wait_timeout,
                wait_interval_seconds=2.0
                if deploy_wait_interval is None
                else deploy_wait_interval,
                no_input=bool(getattr(args, "no_input", False)),
                progress_mode=getattr(args, "deploy_progress", None),
                catalog_spec_index=getattr(args, "deploy_catalog_spec_index", None),
                dry_run=False,
                confirmed=False,
            )
            command_prefix = follow_up_prefix(args, settings)
            deploy_target = {
                key: getattr(args, attr)
                for key, attr in (
                    ("model", "deploy_model"),
                    ("spec_file", "deploy_spec_file"),
                    ("cluster_id", "deploy_cluster_id"),
                )
                if isinstance(getattr(args, attr, None), (str, int, bool))
            }
            raise UserActionRequiredError(
                "This deployment requires explicit --yes (or --confirm) in non-interactive mode; use --dry-run to preview or deploy plan -> deploy apply --confirm.",
                details={
                    "reason": "confirmation_required_before_dispatch",
                    "operation": "deploy",
                    "identity": environment_identity(settings),
                    "target": deploy_target,
                    "remote_write": False,
                    "continuation_commands": deploy_continuation_commands(
                        launch_request, command_prefix
                    ),
                },
            )
        return
    is_plan_confirm = args.command_path in {
        ("deploy", "apply"),
        ("models", "rollout", "apply"),
    }
    if not is_plan_confirm and getattr(args, "confirmation", None) != "yes":
        return
    if getattr(args, "dry_run", False):
        return
    from .core.context import environment_identity

    target = {
        key: getattr(args, key)
        for key in (
            "id",
            "model_id",
            "route_id",
            "provider_id",
            "resource_selector",
            "selector_name",
            "name",
            "route",
            "source",
            "replicas",
            "policy",
            "maintenance",
            "target_profile",
            "plan_file",
            "rollout_file",
        )
        # Update parsers use an internal UNSET sentinel for omitted fields.
        if isinstance(getattr(args, key, None), (str, int, bool))
    }
    # Show whether the message is set or cleared, never the text itself.
    maintenance_message = getattr(args, "maintenance_message", None)
    if isinstance(maintenance_message, str):
        target["maintenance_message"] = "<set>" if maintenance_message else "<clear>"
    details = {
        "reason": "confirmation_required"
        if is_plan_confirm
        else "confirmation_required_before_dispatch",
        "operation": _build_command_name(args),
        "identity": environment_identity(getattr(context, "settings", None)),
        "target": target,
        "remote_write": False,
    }
    confirmed = (
        bool(getattr(args, "confirm", False))
        if is_plan_confirm
        else bool(getattr(args, "yes", False))
    )
    if not confirmed:
        can_prompt = (
            _stream_is_tty(sys.stdin)
            and not getattr(args, "no_input", False)
            and not _stdin_data_requested(args)
        )
        if can_prompt:
            from .output.terminal import terminal_text

            summary_line = _format_confirmed_target(
                operation=details["operation"],
                target=target,
                identity=details["identity"],
            )
            print(terminal_text(summary_line), file=sys.stderr)
            print("Proceed? [y/N]: ", end="", file=sys.stderr, flush=True)
            answer = sys.stdin.readline()
            if answer.strip().lower() in {"y", "yes"}:
                if is_plan_confirm:
                    args.confirm = True
                else:
                    args.yes = True
                return
            raise UserActionRequiredError(
                "Write operation cancelled by user.",
                details={**details, "cancelled": True},
            )
        raise UserActionRequiredError(
            "This write requires explicit --confirm (or --yes), including on a TTY; review the plan first."
            if is_plan_confirm
            else "This write requires explicit --yes (or --confirm), including on a TTY; review the effective target first.",
            details=details,
        )
    if getattr(context, "pretty", False):
        from .output.terminal import terminal_text

        print(
            terminal_text(
                _format_confirmed_target(
                    operation=details["operation"],
                    target=target,
                    identity=details["identity"],
                )
            ),
            file=sys.stderr,
        )


def _emit_argument_error(
    error: CLIError,
    *,
    pretty: bool = False,
    explicit_output: str | None = None,
    no_input: bool = False,
    compact: bool = False,
) -> int:
    """Report a pre-dispatch argument error in JSON, JSONL, or TTY stderr form."""
    if explicit_output == "jsonl":
        from .output.event_stream import EventStream

        EventStream(sys.stdout, jsonl=True).error(error)
        return int(error.exit_code)
    use_pretty = pretty or (
        explicit_output != "json" and not no_input and _stream_is_tty(sys.stdout)
    )
    if use_pretty:
        from .output.terminal import terminal_text

        print(
            terminal_text(f"{PRIMARY_CLI_NAME}: error: {error.message}"),
            file=sys.stderr,
        )
        return int(error.exit_code)
    from .output import render_error, render_meta
    from .output.rendering import compact_output_scope

    with compact_output_scope(compact):
        emit(
            render_error(
                error,
                meta=render_meta(
                    command=PRIMARY_CLI_NAME, output="json", version=__version__
                ),
            ),
            pretty=False,
        )
    return int(error.exit_code)


def _build_command_name(args: argparse.Namespace) -> str:
    """Render the current command path as a stable CLI string."""

    return " ".join((PRIMARY_CLI_NAME, *args.command_path))


def _requested_error_output(
    argv: Sequence[str], parser: argparse.ArgumentParser
) -> str | None:
    """Recover output options using the failing command's registered argument shapes."""
    recovery = argparse.ArgumentParser(
        add_help=False, allow_abbrev=False, exit_on_error=False
    )
    # Keep option arity, but omit validation and actions such as help and version.
    # Recovery must neither dispatch a command nor replace the original error.
    for action in parser._actions:
        if not action.option_strings:
            continue
        recovery.add_argument(
            *action.option_strings,
            dest=action.dest,
            default=argparse.SUPPRESS,
            **(
                {"action": "store_true"}
                if action.nargs == 0
                else {"nargs": action.nargs}
            ),
        )
    options = list(argv[: argv.index("--")] if "--" in argv else argv)
    output: str | None = None
    pretty = False
    compact = False
    index = 0
    while index < len(options):
        tokens = options[index : index + 1]
        try:
            recovered, extras = recovery.parse_known_args(tokens)
        except argparse.ArgumentError:
            tokens = options[index : index + 2]
            try:
                recovered, extras = recovery.parse_known_args(tokens)
            except argparse.ArgumentError:
                index += 1
                continue
        if hasattr(recovered, "output"):
            output = recovered.output
        pretty = pretty or getattr(recovered, "pretty", False)
        compact = compact or getattr(recovered, "compact", False)
        index += max(1, len(tokens) - len(extras))
    # Conflicting machine/human options still produce a machine-readable error.
    if output in {"json", "jsonl"}:
        return output
    if pretty or output == "pretty":
        return "pretty"
    if compact:
        return "json"
    return None


def _runtime_identity(context: object) -> dict[str, object] | None:
    """Return the normalized environment identity for command errors."""
    from .core.context import environment_identity

    return environment_identity(getattr(context, "settings", None)) or None


def _add_global_runtime_options(
    parser: argparse.ArgumentParser, *, defaults: bool
) -> None:
    from .core.control_input import positive_id

    default_output = None if defaults else argparse.SUPPRESS
    default_false = False if defaults else argparse.SUPPRESS
    default_none = None if defaults else argparse.SUPPRESS
    parser.add_argument(
        "--output",
        "-o",
        choices=("json", "pretty", "jsonl"),
        default=default_output,
        help="Response format (default: pretty on TTY, json when piped; json or jsonl for --follow/--watch streams).",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        default=default_false,
        help="Shortcut for --output pretty (or indented JSON when combined with --jq).",
    )
    parser.add_argument(
        "--wide",
        action="store_true",
        default=default_false,
        help="Disable table cell truncation in pretty output.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        default=default_false,
        help="Emit single-line JSON (incompatible with --pretty or --output pretty/jsonl).",
    )
    parser.add_argument(
        "--no-input",
        action="store_true",
        default=default_false,
        help="Disable prompts, even on a TTY; does not authorize writes or inference.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=default_false,
        help="Include traceback details in unexpected error output.",
    )
    parser.add_argument(
        "--jq",
        default=default_none,
        metavar="EXPR",
        help="Project/filter JSON response (supports '.', paths, '[]', '?', '|', '//', length, keys, values, select(...)); implies --output json.",
    )
    parser.add_argument(
        "--profile",
        default=default_none,
        help="Local gpustackctl config profile to read or write.",
    )
    parser.add_argument(
        "--organization-id",
        type=positive_id,
        default=default_none,
        help="GPUStack organization ID (sets X-Organization-Id).",
    )


def _build_global_runtime_options_parent(*, defaults: bool) -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    _add_global_runtime_options(parent, defaults=defaults)
    return parent


def _stream_is_tty(stream: object) -> bool:
    """Return terminal capability without making output selection fail."""

    isatty = getattr(stream, "isatty", None)
    try:
        return bool(isatty()) if callable(isatty) else False
    except (OSError, ValueError):
        return False
