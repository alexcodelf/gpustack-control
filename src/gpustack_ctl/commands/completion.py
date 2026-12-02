"""Generate shell completion scripts from the registered command tree."""

from __future__ import annotations

import argparse
import shlex
from collections.abc import Iterator, Sequence
from typing import Any

from ..core.errors import ArgumentError


def iter_parsers(
    parser: argparse.ArgumentParser, path: tuple[str, ...] = ()
) -> Iterator[tuple[argparse.ArgumentParser, tuple[str, ...]]]:
    """Yield every registered parser with its command path, independent of help."""

    yield parser, path
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                yield from iter_parsers(child, (*path, name))


def _split_options(parser: argparse.ArgumentParser) -> tuple[list[str], list[str]]:
    options: list[str] = []
    positionals: list[str] = []
    for action in parser._actions:
        if action.dest in {"help", "print_help"}:
            continue
        spellings = [name for name in action.option_strings if name.startswith("--")]
        if spellings:
            options.extend(spellings)
        elif isinstance(action, argparse._SubParsersAction):
            positionals.extend(action.choices)
        elif not action.option_strings and action.nargs != 0:
            # A free-form positional has no useful candidate list.
            continue
    return sorted(options), sorted(positionals)


_PROFILE_POSITIONAL_PATHS = frozenset(
    {
        ("config", "use"),
        ("config", "clear-key"),
        ("config", "delete"),
    }
)


def _local_profile_names() -> list[str]:
    """Return configured local profile names offline without touching the network."""
    from ..core.config import load_config

    try:
        document = load_config()
    except Exception:
        return []
    return sorted(document.profiles)


def _option_value_candidates(
    action: argparse.Action, path: tuple[str, ...]
) -> list[str]:
    if action.dest == "profile":
        return _local_profile_names()
    if path == ("completion",) and action.dest == "shell":
        return sorted(SCRIPTS)
    return [str(value) for value in (action.choices or ())]


def completion_words(
    parser: argparse.ArgumentParser, words: Sequence[str]
) -> list[str]:
    """Return candidates for the last word of ``words``.

    ``words`` is the command line without the program name, and its last element
    is the fragment being completed. Only registered names and local profile
    names are returned, so the list never reaches the network.
    """

    current = words[-1] if words else ""
    consumed = list(words[:-1])
    node = parser
    path: tuple[str, ...] = ()
    positional_consumed = False
    while consumed:
        name = consumed.pop(0)
        if name == "--":
            return []
        flag, equals, _value = name.partition("=")
        action = node._option_string_actions.get(flag)
        if action is not None:
            if action.nargs != 0 and not equals:
                if not consumed:
                    return sorted(
                        dict.fromkeys(
                            value
                            for value in _option_value_candidates(action, path)
                            if value.startswith(current)
                        )
                    )
                consumed.pop(0)
            continue
        subparsers = next(
            (
                item
                for item in node._actions
                if isinstance(item, argparse._SubParsersAction)
            ),
            None,
        )
        if subparsers is not None and name in subparsers.choices:
            node = subparsers.choices[name]
            path = (*path, name)
            positional_consumed = False
        elif name.startswith("-") or subparsers is not None:
            return []
        else:
            positional_consumed = True

    if current.startswith("-") and "=" in current:
        flag, _, prefix = current.partition("=")
        action = node._option_string_actions.get(flag)
        if action is None or action.nargs == 0:
            return []
        return sorted(
            dict.fromkeys(
                f"{flag}={value}"
                for value in _option_value_candidates(action, path)
                if value.startswith(prefix)
            )
        )

    options, children = _split_options(node)
    # Subcommands and options are separate namespaces in a command line: an
    # empty fragment after ``models`` offers its subcommands, not every flag.
    if current.startswith("-"):
        namespace = options
    elif children:
        namespace = children
    elif path in _PROFILE_POSITIONAL_PATHS and not positional_consumed:
        namespace = _local_profile_names()
    elif path == ("completion",) and not positional_consumed:
        namespace = sorted(SCRIPTS)
    else:
        namespace = []
    candidates = [item for item in namespace if item.startswith(current)]
    return sorted(dict.fromkeys(candidates))


_BASH = """\
# gpustackctl bash completion. Load with:
#   eval "$(gpustackctl completion --shell bash)"
_gpustackctl_complete() {
    if (( COMP_CWORD < 1 )); then
        COMPREPLY=()
        return
    fi
    local -a words=()
    local i=1 word cur_word="" strip_prefix="" candidates line
    while (( i <= COMP_CWORD )); do
        word="${COMP_WORDS[i]}"
        if (( i + 1 <= COMP_CWORD )) && [[ "$word" == -* && "${COMP_WORDS[i+1]}" == "=" ]]; then
            if (( i + 2 < COMP_CWORD )) || { (( i + 2 == COMP_CWORD )) && [[ -n "${COMP_WORDS[i+2]}" ]]; }; then
                words+=("${word}=${COMP_WORDS[i+2]}")
                i=$((i + 3))
            else
                words+=("${word}=")
                i=$((i + 2))
            fi
        else
            words+=("$word")
            i=$((i + 1))
        fi
    done
    if (( ${#words[@]} > 0 )); then
        cur_word="${words[${#words[@]}-1]}"
    fi
    if [[ "$cur_word" == -*=* && "$COMP_WORDBREAKS" == *"="* ]]; then
        strip_prefix="${cur_word%%=*}="
    fi
    # Keep the default IFS while expanding the words: bash 3.2 joins an array
    # slice into one argument once IFS is newline.
    candidates=$(gpustackctl completion --shell words -- "${words[@]}" 2>/dev/null)
    COMPREPLY=()
    while IFS= read -r line; do
        [[ -n "$line" ]] || continue
        if [[ -n "$strip_prefix" ]]; then
            line="${line#"$strip_prefix"}"
        fi
        COMPREPLY+=("$line")
    done <<< "$candidates"
}
complete -o default -F _gpustackctl_complete gpustackctl
"""

_ZSH = """\
#compdef gpustackctl
# gpustackctl zsh completion. Load with:
#   eval "$(gpustackctl completion --shell zsh)"
_gpustackctl() {
  local -a candidates
  local -a words_to_complete
  words_to_complete=("${(@)words[2,CURRENT-1]}")
  words_to_complete+=("${words[CURRENT]}")
  candidates=(${(f)"$(gpustackctl completion --shell words -- "${words_to_complete[@]}" 2>/dev/null)"})
  if (( ${#candidates} )); then
    compadd -a candidates
  else
    [[ "${words[CURRENT]}" == -*=* ]] && compset -P '*='
    _files
  fi
}
compdef _gpustackctl gpustackctl
"""

_FISH = """\
# gpustackctl fish completion. Load with:
#   gpustackctl completion --shell fish | source
function __gpustackctl_complete
    set -l tokens (commandline -opc)
    set -l current (commandline -ct)
    gpustackctl completion --shell words -- $tokens[2..-1] "$current" 2>/dev/null
end
function __gpustackctl_needs_file
    set -l tokens (commandline -opc)
    set -l current (commandline -ct)
    set -l prev ""
    if test (count $tokens) -ge 2
        set prev $tokens[-1]
    end
    if string match -qr -- '^--(file|(plan|spec|api-key|prompts|snapshot|apply-result|rollout|receipt|runtime-plan|runtime-receipt|patch|body|change|result|output)-file|baseline-snapshot|benchmark-result|save-to|download-to|local-path)=' "$current"
        return 0
    end
    if test "$prev" = "-f"
        if not contains -- logs $tokens
            return 0
        end
        return 1
    end
    contains -- "$prev" --file --plan-file --spec-file --api-key-file --prompts-file --snapshot-file --baseline-snapshot --benchmark-result --apply-result-file --rollout-file --receipt-file --runtime-plan-file --runtime-receipt-file --patch-file --body-file --change-file --result-file --output-file --save-to --download-to --local-path
end
complete -c gpustackctl -n 'not __gpustackctl_needs_file' -f -a '(__gpustackctl_complete)'
complete -c gpustackctl -n '__gpustackctl_needs_file' -F
"""

_POWERSHELL = """\
# gpustackctl PowerShell completion. Load with:
#   gpustackctl completion --shell powershell | Out-String | Invoke-Expression
Register-ArgumentCompleter -Native -CommandName gpustackctl -ScriptBlock {
    param($wordToComplete, $commandAst, $cursorPosition)
    $words = @($commandAst.CommandElements | Select-Object -Skip 1 | ForEach-Object { $_.ToString() })
    if ($wordToComplete -eq '' -or $words.Count -eq 0) { $words += $wordToComplete }
    gpustackctl completion --shell words -- @words |
        Where-Object { $_ } |
        ForEach-Object { [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_) }
}
"""

SCRIPTS = {
    "bash": _BASH,
    "zsh": _ZSH,
    "fish": _FISH,
    "powershell": _POWERSHELL,
}


def register(subparsers: Any, *, parents: tuple[argparse.ArgumentParser, ...]) -> None:
    parser = subparsers.add_parser(
        "completion",
        usage="%(prog)s [SHELL] [--shell {" + ",".join(SCRIPTS) + "}] [OPTIONS]",
        help="Print shell completion for a supported shell.",
        parents=list(parents),
    )
    parser.add_argument(
        "--shell",
        default=None,
        choices=(*SCRIPTS, "words"),
        metavar="{" + ",".join(SCRIPTS) + "}",
        help="Shell to generate a completion script for; positional SHELL accepts the same value.",
    )
    parser.add_argument(
        "words",
        nargs="*",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(handler=handle, requires_settings=False, writes_plain_text=True)


def validate_arguments(args: argparse.Namespace) -> None:
    if args.shell == "words":
        return
    words = list(args.words or ())
    if len(words) > 1:
        raise ArgumentError("Specify at most one shell name.")
    positional_shell = words[0] if words else None
    if positional_shell is not None and positional_shell not in SCRIPTS:
        raise ArgumentError(
            f"Unsupported shell '{positional_shell}'; choose from {', '.join(SCRIPTS)}."
        )
    if (
        args.shell is not None
        and positional_shell is not None
        and args.shell != positional_shell
    ):
        raise ArgumentError(
            "Conflicting shell values; specify either SHELL or --shell."
        )
    resolved = args.shell or positional_shell
    if resolved is None:
        raise ArgumentError(f"Specify a shell ({', '.join(SCRIPTS)}) or --shell.")
    args.shell = resolved


def handle(args: argparse.Namespace, _context: Any) -> None:
    from ..cli import build_parser

    validate_arguments(args)
    if args.shell != "words":
        print(SCRIPTS[args.shell], end="")
        return
    words = list(args.words)
    if words[:1] == ["--"]:
        words = words[1:]
    parser = getattr(args, "_completion_parser", None) or build_parser(
        prog="gpustackctl"
    )
    for candidate in completion_words(parser, words):
        print(shlex.quote(candidate) if " " in candidate else candidate)
