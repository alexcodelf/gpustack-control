"""Validate copied Skill directories, frontmatter metadata, and local reference closure."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import deque
from pathlib import Path
from urllib.parse import unquote, urlsplit

LINK = re.compile(r"\[[^\]]*\]\(([^\s)]+)(?:\s+\"[^\"]*\")?\)")
ROOT = Path(__file__).resolve().parents[1]
_TOP_KEY = re.compile(r"^([A-Za-z0-9_-]+):[ \t]*(.*)$")
_NESTED_KEY = re.compile(r"^[ \t]+([A-Za-z0-9_.-]+):[ \t]*(.*)$")
_NAME_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def _strip_quotes(value: str) -> str:
    stripped = value.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {"'", '"'}:
        return stripped[1:-1]
    return stripped


def _parse_frontmatter(block: str) -> dict[str, str | dict[str, str]]:
    """Parse top-level scalar fields and simple key-value mappings from YAML frontmatter."""
    lines = block.splitlines()
    parsed: dict[str, str | dict[str, str]] = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip() or line.lstrip().startswith("#"):
            index += 1
            continue
        match = _TOP_KEY.match(line)
        if match is None:
            raise ValueError(f"Unsupported YAML frontmatter line: {line}")
        key, raw_value = match[1], match[2].strip()
        if key in parsed:
            raise ValueError(
                f"Skill metadata requires exactly one {key} entry"
                if key in {"name", "description"}
                else f"Duplicate frontmatter key: {key}"
            )
        index += 1
        indented: list[str] = []
        while index < len(lines):
            nxt = lines[index]
            if nxt.strip() == "" or nxt[0] in {" ", "\t"}:
                indented.append(nxt)
                index += 1
            else:
                break
        if raw_value in {"|", ">", "|-", ">-"}:
            lines_clean = [item.strip() for item in indented if item.strip()]
            joiner = "\n" if raw_value.startswith("|") else " "
            parsed[key] = joiner.join(lines_clean)
        elif raw_value:
            extra = [item.strip() for item in indented if item.strip()]
            parsed[key] = _strip_quotes(" ".join([raw_value, *extra]))
        elif indented:
            mapping: dict[str, str] = {}
            for item in indented:
                if not item.strip() or item.lstrip().startswith("#"):
                    continue
                sub = _NESTED_KEY.match(item)
                if sub is None or not sub[2].strip():
                    raise ValueError(f"Invalid mapping entry under {key}: {item}")
                sub_key = sub[1]
                if sub_key in mapping:
                    raise ValueError(f"Duplicate key {sub_key} under {key}")
                mapping[sub_key] = _strip_quotes(sub[2])
            parsed[key] = mapping
        else:
            parsed[key] = ""
    return parsed


def _validate_frontmatter(text: str, directory: Path) -> None:
    """Enforce agentskills.io frontmatter rules on SKILL.md."""
    frontmatter = re.match(r"\A---\n(.*?)\n---(?:\n|$)", text, re.DOTALL)
    if frontmatter is None:
        raise ValueError("SKILL.md requires name and description frontmatter")
    fields = _parse_frontmatter(frontmatter[1])
    skill_name = fields.get("name")
    description = fields.get("description")
    if not isinstance(skill_name, str) or not skill_name:
        raise ValueError("SKILL.md requires name and description frontmatter")
    if not isinstance(description, str) or not description:
        raise ValueError("SKILL.md requires name and description frontmatter")
    if not _NAME_PATTERN.fullmatch(skill_name) or len(skill_name) > 64:
        raise ValueError(
            "Skill name must be at most 64 lowercase letters, digits and single hyphens"
        )
    if skill_name != directory.name:
        raise ValueError("Skill name must match its directory")
    if len(description) > 1024:
        raise ValueError(
            "Skill description must be nonempty and at most 1024 characters"
        )
    if "license" in fields:
        license_value = fields["license"]
        if not isinstance(license_value, str) or not license_value:
            raise ValueError("Skill license must be a nonempty string when provided")
    if "compatibility" in fields:
        compatibility = fields["compatibility"]
        if not isinstance(compatibility, str) or not compatibility:
            raise ValueError(
                "Skill compatibility must be a nonempty string when provided"
            )
        if len(compatibility) > 500:
            raise ValueError("Skill compatibility must be at most 500 characters")
    if "metadata" in fields and not isinstance(fields["metadata"], dict):
        raise ValueError("Skill metadata must be a key-value mapping when provided")


def _collect_links(
    directory: Path,
) -> tuple[dict[str, str], dict[Path, list[Path]], set[str]]:
    """Hash all Markdown files and resolve every local Markdown link."""
    files: dict[str, str] = {}
    adjacency: dict[Path, list[Path]] = {}
    external: set[str] = set()
    for path in sorted(directory.rglob("*.md")):
        resolved = path.resolve()
        if not resolved.is_relative_to(directory):
            raise ValueError(f"Skill file escapes its directory: {path.name}")
        content = path.read_bytes()
        rel = path.relative_to(directory).as_posix()
        files[rel] = hashlib.sha256(content).hexdigest()
        neighbors: list[Path] = []
        for match in LINK.finditer(content.decode("utf-8")):
            target = match[1]
            if urlsplit(target).scheme or target.startswith("//"):
                external.add(target)
                continue
            name = unquote(target.split("#", 1)[0])
            if not name:
                continue
            linked = (path.parent / name).resolve()
            if not linked.is_relative_to(directory) or not linked.is_file():
                raise ValueError(f"Unresolved local Skill reference in {rel}: {target}")
            neighbors.append(linked)
        adjacency[resolved] = neighbors
    return files, adjacency, external


def _reachable_depth(
    entry: Path, adjacency: dict[Path, list[Path]], directory: Path
) -> int:
    """Verify every Markdown file is reachable from SKILL.md and return max hop depth."""
    depths: dict[Path, int] = {entry: 0}
    queue: deque[Path] = deque([entry])
    while queue:
        current = queue.popleft()
        next_depth = depths[current] + 1
        for neighbor in adjacency.get(current, ()):
            if neighbor not in depths:
                depths[neighbor] = next_depth
                queue.append(neighbor)
    unreachable = {
        path.relative_to(directory).as_posix()
        for path in adjacency
        if path not in depths
    }
    if unreachable:
        raise ValueError(
            f"Unreachable local Skill files from SKILL.md: {', '.join(sorted(unreachable))}"
        )
    return max(depths.values())


def verify_skill(directory: Path) -> dict:
    """Require a local entry, valid metadata, and full reference closure without network access."""
    directory = directory.resolve()
    entry = directory / "SKILL.md"
    text = entry.read_text(encoding="utf-8")
    _validate_frontmatter(text, directory)
    files, adjacency, external = _collect_links(directory)
    max_hop_depth = _reachable_depth(entry.resolve(), adjacency, directory)
    serialized = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {
        "directory": str(directory),
        "entry_characters": len(text),
        "files": files,
        "sha256": hashlib.sha256(serialized).hexdigest(),
        "max_hop_depth": max_hop_depth,
        "external_references": sorted(external),
        "external_validation": "not_run",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, action="append")
    args = parser.parse_args()
    directories = args.directory or [ROOT / "skills/gpustack-model-ops"]
    try:
        result = {"ok": True, "skills": [verify_skill(path) for path in directories]}
    except (OSError, ValueError, UnicodeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
