"""Generate shell completion scripts from the registered command tree."""

from __future__ import annotations

import argparse
import shlex
from collections.abc import Iterator, Sequence
from typing import Any

from ..core.errors import ArgumentError

_PPATHS = frozenset({("config", "use"), ("config", "clear-key"), ("config", "delete")})


def iter_parsers(p, path=()) -> Iterator[tuple[argparse.ArgumentParser, tuple]]:
    """Yield every registered parser with its command path."""
    yield p, path
    for a in p._actions:
        if isinstance(a, argparse._SubParsersAction):
            for n, ch in a.choices.items():
                yield from iter_parsers(ch, (*path, n))


def _profiles() -> list[str]:
    from ..core.config import load_config

    try:
        return sorted(load_config().profiles)
    except Exception:
        return []


def _cands(act: argparse.Action, path: tuple[str, ...]) -> list[str]:
    if act.dest == "profile":
        return _profiles()
    if path == ("completion",) and act.dest == "shell":
        return sorted(SCRIPTS)
    return [str(v) for v in (act.choices or ())]


def completion_words(p: argparse.ArgumentParser, words: Sequence[str]) -> list[str]:
    """Return offline completion candidates for the last word of words."""
    cur, rest = (words[-1] if words else ""), list(words[:-1])
    node, path, pos_done = p, (), False
    while rest:
        nm = rest.pop(0)
        if nm == "--":
            return []
        flg, eq, _ = nm.partition("=")
        if (act := node._option_string_actions.get(flg)) is not None:
            if act.nargs != 0 and not eq:
                if not rest:
                    return sorted({v for v in _cands(act, path) if v.startswith(cur)})
                rest.pop(0)
            continue
        sp_a = argparse._SubParsersAction
        subs = next((a for a in node._actions if isinstance(a, sp_a)), None)
        if subs is not None and nm in subs.choices:
            node, path, pos_done = subs.choices[nm], (*path, nm), False
        elif nm.startswith("-") or subs is not None:
            return []
        else:
            pos_done = True
    if cur.startswith("-") and "=" in cur:
        flg, _, pfx = cur.partition("=")
        if (act := node._option_string_actions.get(flg)) is None or act.nargs == 0:
            return []
        return sorted({f"{flg}={v}" for v in _cands(act, path) if v.startswith(pfx)})
    opts, pos = [], []
    for a in node._actions:
        if a.dest in {"help", "print_help"}:
            continue
        if sp := [n for n in a.option_strings if n.startswith("--")]:
            opts.extend(sp)
        elif isinstance(a, argparse._SubParsersAction):
            pos.extend(a.choices)
    ns: Any = ()
    if cur.startswith("-"):
        ns = opts
    elif pos:
        ns = pos
    elif path in _PPATHS and not pos_done:
        ns = _profiles()
    elif path == ("completion",) and not pos_done:
        ns = SCRIPTS
    return sorted({i for i in ns if i.startswith(cur)})


_BASH = '# gpustackctl bash completion. Load with:\n#   eval "$(gpustackctl completion --shell bash)"\n_gpustackctl_complete() {\n    if (( COMP_CWORD < 1 )); then\n        COMPREPLY=()\n        return\n    fi\n    local -a words=()\n    local i=1 word cur_word="" strip_prefix="" candidates line\n    while (( i <= COMP_CWORD )); do\n        word="${COMP_WORDS[i]}"\n        if (( i + 1 <= COMP_CWORD )) && [[ "$word" == -* && "${COMP_WORDS[i+1]}" == "=" ]]; then\n            if (( i + 2 < COMP_CWORD )) || { (( i + 2 == COMP_CWORD )) && [[ -n "${COMP_WORDS[i+2]}" ]]; }; then\n                words+=("${word}=${COMP_WORDS[i+2]}")\n                i=$((i + 3))\n            else\n                words+=("${word}=")\n                i=$((i + 2))\n            fi\n        else\n            words+=("$word")\n            i=$((i + 1))\n        fi\n    done\n    if (( ${#words[@]} > 0 )); then\n        cur_word="${words[${#words[@]}-1]}"\n    fi\n    if [[ "$cur_word" == -*=* && "$COMP_WORDBREAKS" == *"="* ]]; then\n        strip_prefix="${cur_word%%=*}="\n    fi\n    candidates=$(gpustackctl completion --shell words -- "${words[@]}" 2>/dev/null)\n    COMPREPLY=()\n    while IFS= read -r line; do\n        [[ -n "$line" ]] || continue\n        if [[ -n "$strip_prefix" ]]; then\n            line="${line#"$strip_prefix"}"\n        fi\n        COMPREPLY+=("$line")\n    done <<< "$candidates"\n}\ncomplete -o default -F _gpustackctl_complete gpustackctl\n'
_ZSH = '#compdef gpustackctl\n# gpustackctl zsh completion. Load with:\n#   eval "$(gpustackctl completion --shell zsh)"\n_gpustackctl() {\n  local -a candidates\n  local -a words_to_complete\n  words_to_complete=("${(@)words[2,CURRENT-1]}")\n  words_to_complete+=("${words[CURRENT]}")\n  candidates=(${(f)"$(gpustackctl completion --shell words -- "${words_to_complete[@]}" 2>/dev/null)"})\n  if (( ${#candidates} )); then\n    compadd -a candidates\n  else\n    [[ "${words[CURRENT]}" == -*=* ]] && compset -P \'*=\'\n    _files\n  fi\n}\ncompdef _gpustackctl gpustackctl\n'
_FISH = '# gpustackctl fish completion. Load with:\n#   gpustackctl completion --shell fish | source\nfunction __gpustackctl_complete\n    set -l tokens (commandline -opc)\n    set -l current (commandline -ct)\n    gpustackctl completion --shell words -- $tokens[2..-1] "$current" 2>/dev/null\nend\nfunction __gpustackctl_needs_file\n    set -l tokens (commandline -opc)\n    set -l current (commandline -ct)\n    set -l prev ""\n    if test (count $tokens) -ge 2\n        set prev $tokens[-1]\n    end\n    if string match -qr -- \'^--(file|(plan|spec|api-key|prompts|snapshot|apply-result|rollout|receipt|runtime-plan|runtime-receipt|patch|body|change|result|output)-file|baseline-snapshot|benchmark-result|save-to|download-to|local-path)=\' "$current"\n        return 0\n    end\n    if test "$prev" = "-f"\n        if not contains -- logs $tokens\n            return 0\n        end\n        return 1\n    end\n    contains -- "$prev" --file --plan-file --spec-file --api-key-file --prompts-file --snapshot-file --baseline-snapshot --benchmark-result --apply-result-file --rollout-file --receipt-file --runtime-plan-file --runtime-receipt-file --patch-file --body-file --change-file --result-file --output-file --save-to --download-to --local-path\nend\ncomplete -c gpustackctl -n \'not __gpustackctl_needs_file\' -f -a \'(__gpustackctl_complete)\'\ncomplete -c gpustackctl -n \'__gpustackctl_needs_file\' -F\n'
_POWERSHELL = "# gpustackctl PowerShell completion. Load with:\n#   gpustackctl completion --shell powershell | Out-String | Invoke-Expression\nRegister-ArgumentCompleter -Native -CommandName gpustackctl -ScriptBlock {\n    param($wordToComplete, $commandAst, $cursorPosition)\n    $words = @($commandAst.CommandElements | Select-Object -Skip 1 | ForEach-Object { $_.ToString() })\n    if ($wordToComplete -eq '' -or $words.Count -eq 0) { $words += $wordToComplete }\n    gpustackctl completion --shell words -- @words |\n        Where-Object { $_ } |\n        ForEach-Object { [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_) }\n}\n"

SCRIPTS = {"bash": _BASH, "zsh": _ZSH, "fish": _FISH, "powershell": _POWERSHELL}


def register(sp: Any, *, parents: tuple[argparse.ArgumentParser, ...]) -> None:
    mv, ch = "{" + ",".join(SCRIPTS) + "}", (*SCRIPTS, "words")
    u = f"%(prog)s [SHELL] [--shell {mv}] [OPTIONS]"
    h = "Print shell completion for a supported shell."
    p = sp.add_parser("completion", usage=u, help=h, parents=list(parents))
    sh = "Shell to generate a completion script for; positional SHELL accepts the same value."
    p.add_argument("--shell", default=None, choices=ch, metavar=mv, help=sh)
    p.add_argument("words", nargs="*", help=argparse.SUPPRESS)
    p.set_defaults(handler=handle, requires_settings=False, writes_plain_text=True)


def validate_arguments(a: argparse.Namespace) -> None:
    if a.shell == "words":
        return
    if len(ws := list(a.words or ())) > 1:
        raise ArgumentError("Specify at most one shell name.")
    pos = ws[0] if ws else None
    if pos is not None and pos not in SCRIPTS:
        m = f"Unsupported shell '{pos}'; choose from {', '.join(SCRIPTS)}."
        raise ArgumentError(m)
    if a.shell is not None and pos is not None and a.shell != pos:
        m = "Conflicting shell values; specify either SHELL or --shell."
        raise ArgumentError(m)
    if not (resolved := a.shell or pos):
        raise ArgumentError(f"Specify a shell ({', '.join(SCRIPTS)}) or --shell.")
    a.shell = resolved


def handle(a: argparse.Namespace, _ctx: Any) -> None:
    from ..cli import build_parser

    validate_arguments(a)
    if a.shell != "words":
        print(SCRIPTS[a.shell], end="")
        return
    ws = list(a.words)
    p = getattr(a, "_completion_parser", None) or build_parser(prog="gpustackctl")
    for c in completion_words(p, ws[1:] if ws[:1] == ["--"] else ws):
        print(shlex.quote(c) if " " in c else c)
