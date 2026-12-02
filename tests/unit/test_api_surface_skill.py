from __future__ import annotations

import json
import re
from pathlib import Path

from gpustack_ctl.cli import build_parser
from gpustack_ctl.commands.completion import iter_parsers
from gpustack_ctl.core.api_surface import public_api_surface
from gpustack_ctl.core.cli_schema import build_local_command_entries
from gpustack_ctl.output.envelope import _PRETTY_RENDERERS

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills" / "gpustack-model-ops"


def test_api_surface_is_json_safe_and_uses_gpu_stack_prefixes() -> None:
    surface = public_api_surface()

    json.dumps(surface)
    assert surface["management_prefix"] == "/v2"
    assert surface["inference_prefix"] == "/v1"
    assert surface["entries"][0]["command"] == "capabilities"
    assert len(surface["entries"]) >= 10
    assert all(entry["resources"] for entry in surface["entries"])
    assert "model_files" in surface["entries"][0]["resources"]
    assert any(entry["command"] == "models files" for entry in surface["entries"])
    assert not {"models snapshot show", "config use"}.intersection(
        entry["command"] for entry in surface["entries"]
    )


def test_api_skill_documents_every_api_surface_entry() -> None:
    commands_doc = (SKILL / "references/cli-commands.md").read_text(encoding="utf-8")
    skill_doc = (SKILL / "SKILL.md").read_text(encoding="utf-8")

    for entry in public_api_surface()["entries"]:
        assert f"`{entry['command']}`" in commands_doc
    assert "/v2" in skill_doc
    assert "/v1" in skill_doc


def test_api_skill_matches_live_cli_inventory_counts_and_v231_families() -> None:
    commands_doc = (SKILL / "references/cli-commands.md").read_text(encoding="utf-8")
    entries, _, _ = build_local_command_entries(
        build_parser(),
        iter_parsers_fn=iter_parsers,
        include_schema=True,
        full_schema=True,
    )
    dry_run_count = sum(
        1
        for entry in entries
        if any("--dry-run" in opt.get("flags", []) for opt in entry.get("options", []))
    )
    confirm_count = sum(
        1
        for entry in entries
        if entry["side_effect"]["confirmation"] in {"yes", "confirm"}
    )

    assert f"({len(entries)} commands)" in commands_doc
    assert (
        f"`{len(_PRETTY_RENDERERS)}` have dedicated `--pretty` renderers"
        in commands_doc
    )
    assert f"`{confirm_count}` write-confirmation commands" in commands_doc
    assert f"`{dry_run_count}` accept `--dry-run`" in commands_doc
    for command_family in (
        "`clusters topology`",
        "`clusters access`",
        "`backends catalog`",
        "`models file-get`",
        "`models file-reset`",
    ):
        assert command_family in commands_doc

    sort_by_commands = [
        entry["command"]
        for entry in entries
        if any("--sort-by" in opt.get("flags", []) for opt in entry.get("options", []))
    ]
    list_sort_count = len(sort_by_commands)
    assert list_sort_count == 10

    matrix_en = (ROOT / "docs/contracts/upstream-support-matrix.md").read_text(
        encoding="utf-8"
    )
    matrix_zh = (ROOT / "docs/contracts/upstream-support-matrix.zh-CN.md").read_text(
        encoding="utf-8"
    )
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"`{list_sort_count}` list commands" in matrix_en
    assert f"`{list_sort_count}` 个列表 `--sort-by` 命令" in matrix_zh
    assert f"`{list_sort_count}` list commands" in changelog
    assert (
        "`models {status,wait,logs,scale,stop,restart,update,delete}`" in commands_doc
    )


def _section(doc: str, start: str, end: str) -> str:
    return doc.split(start, 1)[1].split(end, 1)[0]


def _table_rows(section: str) -> list[list[str]]:
    rows = []
    for line in section.splitlines():
        if not line.startswith("| ") or line.startswith("| ---"):
            continue
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows[1:]  # Drop the header row.


def _expand_braces(spec: str) -> list[str]:
    match = re.fullmatch(r"(.*?)\{([^}]*)\}", spec)
    if match is None:
        return [spec]
    prefix, names = match.groups()
    return [f"{prefix}{name}" for name in names.split(",")]


def _local_entries() -> list[dict]:
    entries, _, _ = build_local_command_entries(
        build_parser(),
        iter_parsers_fn=iter_parsers,
        include_schema=True,
        full_schema=True,
    )
    return entries


def test_api_surface_map_table_matches_public_api_surface_exactly() -> None:
    commands_doc = (SKILL / "references/cli-commands.md").read_text(encoding="utf-8")
    section = _section(commands_doc, "## API surface map", "## Command inventory")
    surface = public_api_surface()
    rows = _table_rows(section)
    documented = {}
    for family, kind, _resources in rows:
        assert re.fullmatch(r"`[^`]+`", family), family
        documented[family.strip("`")] = kind
    expected = {entry["command"]: entry["kind"] for entry in surface["entries"]}

    assert len(rows) == len(documented), "duplicate API surface rows"
    assert documented == expected
    assert f"(`{len(surface['entries'])}` entries)" in section
    assert surface["execution_restrictions"] == {}
    assert "`execution_restrictions` stays `{}`" in section
    assert "`execution_restrictions: {}`" in commands_doc
    status = surface["release_certification"]
    assert f"`release_certification.status` stays `{status['status']}`" in section
    assert f"`reason={status['reason']}`" in section


def test_command_inventory_table_matches_parser_exactly() -> None:
    commands_doc = (SKILL / "references/cli-commands.md").read_text(encoding="utf-8")
    section = _section(commands_doc, "## Command inventory", "## Selectors")
    entries = _local_entries()
    parser_commands = {entry["command"] for entry in entries}

    documented: list[str] = []
    for group, cell, _notes in _table_rows(section):
        row_commands = [
            command
            for spec in re.findall(r"`([^`]+)`", cell)
            for command in _expand_braces(spec)
        ]
        declared = re.fullmatch(r".+ \((\d+)\)", group)
        assert declared is not None, group
        assert int(declared.group(1)) == len(row_commands), (group, row_commands)
        documented.extend(row_commands)

    assert len(documented) == len(set(documented)), "duplicate inventory commands"
    assert set(documented) == parser_commands
    assert f"## Command inventory ({len(parser_commands)} commands)" in commands_doc

    top_groups = {command.split()[0] for command in parser_commands}
    assert len(top_groups) == 17
    assert (
        f"`{len(parser_commands)}` commands across `{len(top_groups)}` "
        "top-level groups" in section
    )

    streaming = [
        entry["command"]
        for entry in entries
        if any(
            flag in option.get("flags", [])
            for option in entry.get("options", [])
            for flag in ("--watch", "--follow")
        )
    ]
    watch = [
        entry["command"]
        for entry in entries
        if any("--watch" in option.get("flags", []) for option in entry["options"])
    ]
    assert len(streaming) == 7
    assert f"all `{len(streaming)}` streaming commands" in commands_doc
    assert f"`{len(watch)}` `--watch` list commands" in commands_doc
    for command in watch:
        assert f"`{command}`" in commands_doc
