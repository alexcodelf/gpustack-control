"""Shell completion is generated from the registered command tree."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.commands.completion import SCRIPTS, completion_words, iter_parsers
from gpustack_ctl.core.config import Settings, save_config_profile

pytestmark = pytest.mark.slow

PARSER = build_parser(prog="gpustackctl")
SHELLS_PARSED_IN_CI = (
    ("bash",) if os.environ.get("CI") == "true" else tuple(sorted(SCRIPTS))
)


def test_completion_comes_from_registration_not_a_second_tree():
    paths = {path for _, path in iter_parsers(PARSER) if path}
    assert ("models", "runtime", "verify") in paths
    assert ("models", "file-get") in paths
    assert ("models", "file-reset") in paths
    assert ("instances", "get") in paths
    assert ("models", "logs") in paths
    assert ("benchmarks",) not in paths
    assert ("route-targets", "set-fallback") in paths
    assert ("completion",) in paths


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        (["mo"], ["model-providers", "models"]),
        (["b"], ["backends"]),
        (["ba"], ["backends"]),
        (["ca"], ["capabilities"]),
        (["in"], ["instances"]),
        (["instances", ""], ["get", "list", "log-options"]),
        (["models", "lo"], ["logs"]),
        (
            ["models", "file-"],
            ["file-get", "file-reset"],
        ),
        (
            ["deploy", "plan", "--mo"],
            ["--model", "--model-id", "--model-set-id", "--model-set-name"],
        ),
        (["models", "runtime", ""], ["observe", "verify"]),
        (["--profile", "dev", "models", "lo"], ["logs"]),
        (["--profile=dev", "models", "--no-input", "lo"], ["logs"]),
        (["models", "logs", "demo", "--ta"], ["--tail"]),
        (["models", "list", "--output", "j"], ["json", "jsonl"]),
        (["capabilities", "--lo"], ["--local"]),
        (["capabilities", "--resource", "mo"], ["models"]),
        (["capabilities", "--resource", "models", "--operation", "up"], ["update"]),
    ],
)
def test_candidates_follow_the_command_path(words, expected):
    assert completion_words(PARSER, words) == expected


def test_completion_never_guesses_across_branches_or_networks():
    assert completion_words(PARSER, ["not-a-command", "x"]) == []
    assert completion_words(PARSER, ["models", "logs", "--tail", ""]) == []
    # An unknown top-level fragment still only offers registered names.
    assert all(item.startswith("mo") for item in completion_words(PARSER, ["mo", "x"]))


@pytest.mark.parametrize("shell", sorted(SCRIPTS))
def test_every_script_names_its_own_install_command(shell, capsys):
    assert main(["completion", "--shell", shell]) == 0
    text = capsys.readouterr().out
    assert "gpustackctl completion" in text
    assert "completion --shell words" in text


def test_words_mode_prints_only_candidates(capsys):
    assert main(["completion", "--shell", "words", "--", "models", "lo"]) == 0
    assert capsys.readouterr().out == "logs\n"


@pytest.mark.parametrize("shell", SHELLS_PARSED_IN_CI)
def test_scripts_parse_in_their_shell(shell):
    script = SCRIPTS[shell]
    if shell == "zsh":
        program, arguments = "zsh", ["-n"]
    elif shell == "fish":
        program, arguments = "fish", ["-n"]
    elif shell == "powershell":
        program = "pwsh"
        # Parse stdin explicitly: $input is not populated in every -Command form.
        arguments = [
            "-NoProfile",
            "-Command",
            "$s=[Console]::In.ReadToEnd(); $e=$null; "
            "[void][System.Management.Automation.Language.Parser]::ParseInput("
            "$s, [ref]$null, [ref]$e); if ($e) { exit 1 }",
        ]
    else:
        program, arguments = "bash", ["-n"]
    if shutil.which(program) is None:
        pytest.skip(f"{program} is not installed")
    subprocess.run(
        [program, *arguments],
        input=script,
        text=True,
        check=True,
        capture_output=True,
    )


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        (["models", "list", "--output=j"], ["--output=json", "--output=jsonl"]),
        (["models", "list", "-o=p"], ["-o=pretty"]),
        (["capabilities", "--resource=mo"], ["--resource=models"]),
        (["completion", "--shell=b"], ["--shell=bash"]),
        (["completion", "--shell", ""], ["bash", "fish", "powershell", "zsh"]),
        (["models", "list", "--pretty=x"], []),
        (["models", "list", "--unknown=x"], []),
    ],
)
def test_equals_prefix_matching_and_hidden_words_choice(words, expected):
    assert completion_words(PARSER, words) == expected


def test_local_profile_completion_is_offline_and_covers_profile_commands(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    # Missing config silently yields no candidates.
    assert completion_words(PARSER, ["--profile", ""]) == []
    assert completion_words(PARSER, ["config", "use", ""]) == []

    config_path = tmp_path / "gpustackctl" / "config.toml"
    save_config_profile(
        profile="dev",
        settings=Settings("https://dev.example", "dev-secret", "1"),
        path=config_path,
    )
    save_config_profile(
        profile="prod",
        settings=Settings("https://prod.example", "prod-secret", "2"),
        path=config_path,
        make_default=False,
    )

    assert completion_words(PARSER, ["--profile", ""]) == ["dev", "prod"]
    assert completion_words(PARSER, ["--profile", "p"]) == ["prod"]
    assert completion_words(PARSER, ["--profile=p"]) == ["--profile=prod"]
    assert completion_words(PARSER, ["models", "list", "--profile=d"]) == [
        "--profile=dev"
    ]
    assert completion_words(PARSER, ["config", "use", "p"]) == ["prod"]
    assert completion_words(PARSER, ["config", "clear-key", "d"]) == ["dev"]
    assert completion_words(PARSER, ["config", "delete", ""]) == ["dev", "prod"]
    assert completion_words(PARSER, ["config", "delete", "dev", ""]) == []
    assert completion_words(PARSER, ["config", "delete", "dev", "--y"]) == ["--yes"]

    # Invalid/corrupt config is silently ignored during completion.
    config_path.write_text("not valid toml [[[", encoding="utf-8")
    assert completion_words(PARSER, ["--profile", ""]) == []
    assert completion_words(PARSER, ["config", "delete", ""]) == []


def test_shell_scripts_fix_bash_cursor_zsh_files_and_fish_file_flags():
    assert "COMP_CWORD" in SCRIPTS["bash"]
    assert "COMP_WORDBREAKS" in SCRIPTS["bash"]
    assert '"${(@)words[2,CURRENT-1]}"' in SCRIPTS["zsh"]
    assert "compset -P '*='" in SCRIPTS["zsh"]
    assert "_files" in SCRIPTS["zsh"]
    assert "complete -c gpustackctl -f -a" not in SCRIPTS["fish"]
    assert "--plan-file" in SCRIPTS["fish"]
    assert "--spec-file" in SCRIPTS["fish"]
    assert "--api-key-file" in SCRIPTS["fish"]


def _run_bash_completion(
    shell_bin: str,
    comp_words: list[str],
    comp_cword: int,
    *,
    wordbreaks: str = " \t\n\"'><=;|&(:",
) -> list[str]:
    import shlex
    import sys
    from pathlib import Path

    words_literal = " ".join(shlex.quote(word) for word in comp_words)
    script = (
        SCRIPTS["bash"]
        + "\ngpustackctl() { "
        + shlex.quote(sys.executable)
        + ' -m gpustack_ctl "$@"; }\n'
        + f"COMP_WORDBREAKS={shlex.quote(wordbreaks)}\n"
        + f"COMP_WORDS=({words_literal})\n"
        + f"COMP_CWORD={comp_cword}\n"
        + "_gpustackctl_complete\n"
        + 'if (( ${#COMPREPLY[@]} > 0 )); then printf "%s\\n" "${COMPREPLY[@]}"; fi\n'
    )
    result = subprocess.run(
        [shell_bin, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    return result.stdout.splitlines()


@pytest.mark.parametrize("shell_bin", ["bash", "/bin/bash"])
def test_bash_completion_handles_equals_wordbreaks_and_cursor_position(shell_bin):
    resolved = shutil.which(shell_bin) if "/" not in shell_bin else shell_bin
    if not resolved or not os.path.exists(resolved):
        pytest.skip(f"{shell_bin} is not installed")

    # Bash 4+/5+ splits `--output=j` on `=` when `=` is in COMP_WORDBREAKS.
    assert _run_bash_completion(resolved, ["gpustackctl", "--output", "=", "j"], 3) == [
        "json",
        "jsonl",
    ]
    assert _run_bash_completion(resolved, ["gpustackctl", "--output", "="], 2) == [
        "json",
        "jsonl",
        "pretty",
    ]
    assert _run_bash_completion(resolved, ["gpustackctl", "-o", "=", "p"], 3) == [
        "pretty"
    ]
    # Earlier `--flag=val` on the line must not break later completions.
    assert _run_bash_completion(
        resolved, ["gpustackctl", "--output", "=", "json", "models", "lo"], 5
    ) == ["logs"]
    subcommands = _run_bash_completion(
        resolved, ["gpustackctl", "--output", "=", "json", "models", ""], 5
    )
    assert {"list", "logs", "status"}.issubset(subcommands)
    # Trailing space after `=` starts a new word instead of completing `--output=`.
    top_level = _run_bash_completion(resolved, ["gpustackctl", "--output", "=", ""], 3)
    assert {"deploy", "models"}.issubset(top_level)
    # Bash 3.2 keeps `--output=j` as one token while readline still splits on `=`.
    assert _run_bash_completion(resolved, ["gpustackctl", "--output=j"], 1) == [
        "json",
        "jsonl",
    ]
    # When user removed `=` from COMP_WORDBREAKS, keep `--output=` prefix intact.
    assert _run_bash_completion(
        resolved,
        ["gpustackctl", "--output=j"],
        1,
        wordbreaks=" \t\n\"'><;|&(:",
    ) == ["--output=json", "--output=jsonl"]
    # Cursor in the middle of the line ignores trailing words.
    assert _run_bash_completion(
        resolved, ["gpustackctl", "models", "lo", "--output", "=", "json"], 2
    ) == ["logs"]


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="Hosted CI runs Bash-only shell checks.",
)
def test_zsh_completion_preserves_empty_args_and_strips_flag_prefix_for_files():
    import shlex
    import sys
    from pathlib import Path

    if shutil.which("zsh") is None:
        pytest.skip("zsh is not installed")

    def run_zsh(words: list[str], current: int) -> str:
        words_literal = " ".join(shlex.quote(word) for word in words)
        script = (
            "compdef() { :; }\n"
            + SCRIPTS["zsh"]
            + "\ngpustackctl() { "
            + shlex.quote(sys.executable)
            + ' -m gpustack_ctl "$@"; }\n'
            + 'compadd() { shift; eval "local -a items=(\\"\\${(@P)1}\\")"; printf "ADD:%s\\n" "${items[@]}"; }\n'
            + 'compset() { printf "COMPSET:%s\\n" "$*"; }\n'
            + '_files() { printf "FILES\\n"; }\n'
            + f"words=({words_literal})\n"
            + f"CURRENT={current}\n"
            + "_gpustackctl\n"
        )
        result = subprocess.run(
            ["zsh", "-c", script],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return result.stdout

    # Empty argument (`--maintenance-message ""`) is preserved, not dropped.
    out_empty = run_zsh(
        ["gpustackctl", "workers", "update", "11", "--maintenance-message", "", "--m"],
        7,
    )
    assert "ADD:--maintenance" in out_empty.splitlines()
    assert "ADD:--maintenance-message" in out_empty.splitlines()

    # First-word completion (`CURRENT=2`) does not inject a spurious empty word.
    assert run_zsh(["gpustackctl", "mo"], 2).splitlines() == [
        "ADD:model-providers",
        "ADD:models",
    ]

    # File-valued `--flag=prefix` strips `--flag=` via `compset -P '*='` before `_files`.
    assert run_zsh(
        ["gpustackctl", "deploy", "apply", "--plan-file=foo"], 4
    ).splitlines() == ["COMPSET:-P *=", "FILES"]

    # Non-flag token containing `=` falls through to `_files` without stripping.
    assert run_zsh(["gpustackctl", "models", "list", "foo=bar"], 4).splitlines() == [
        "FILES"
    ]


def test_completion_help_hides_internal_words_mode():
    completion_parser = next(
        parser for parser, path in iter_parsers(PARSER) if path == ("completion",)
    )
    help_text = completion_parser.format_help()
    assert "{bash,zsh,fish,powershell}" in help_text
    assert "words" not in help_text.split("Examples:", 1)[0]
