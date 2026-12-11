"""Validate copied Skill directories, YAML frontmatter, and local reference closure."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

SKILL_NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---(?:\n|$)", re.DOTALL)
BLANK_OR_COMMENT_LINE_RE = re.compile(r"(?m)^[ \t]*(?:#.*)?$\n?")
TOP_LEVEL_BLOCK_RE = re.compile(r"(?ms)^\S.*?(?=^\S|\Z)")
HEADER_FIELD_RE = re.compile(r"^([A-Za-z0-9_-]+):[ \t]*(.*)$")
NESTED_FIELD_RE = re.compile(r"^([A-Za-z0-9_.-]+):[ \t]*(.+)$")
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\(([^\s)]+)(?:\s+\"[^\"]*\")?\)")
UNQUOTE_RE = re.compile(r"^([\"'])(.*)\1$")

ERR_FRONTMATTER = "SKILL.md requires name and description frontmatter"
ERR_NAME = "Skill name must be <= 64 lowercase letters, digits, hyphens and match its directory"
ERR_DESCRIPTION = "Skill description must be nonempty and at most 1024 characters"
ERR_METADATA = "Skill metadata must be a key-value mapping when provided"
ERR_DUPLICATE = "Skill frontmatter requires exactly one %s"
ERR_UNRESOLVED_LINK = "Unresolved local Skill reference in %s: %s"
ERR_UNREACHABLE = "Unreachable local Skill files from SKILL.md: %s"


def iter_skill_files(root: Path) -> list[Path]:
    """Return sorted regular files under a Skill directory, skipping caches and hidden paths."""
    result: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if "__pycache__" in rel_parts:
            continue
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.suffix == ".pyc":
            continue
        result.append(path)
    return result


def verify_skill(directory: Path) -> dict:
    """Validate frontmatter, local link targets, Python syntax, and reachability from SKILL.md."""

    def req(ok, msg: str) -> None:
        if not ok:
            raise ValueError(msg)

    root = directory.resolve()
    entry_path = (root / "SKILL.md").resolve()
    text = entry_path.read_text("utf-8")
    fm = FRONTMATTER_RE.match(text)
    body = BLANK_OR_COMMENT_LINE_RE.sub("", fm[1]) if fm else ""
    fs: dict = {}
    req(body[:1] not in " \t", f"Unexpected indent: {body[:20]!r}")
    for blk in TOP_LEVEL_BLOCK_RE.findall(body):
        hd, *rest = blk.splitlines()
        m = HEADER_FIELD_RE.match(hd)
        req(m, f"Bad: {hd}")
        k, v, sub = m[1], m[2].strip(), [x.strip() for x in rest]
        req(k not in fs, ERR_DUPLICATE % k)
        if v in {"|", ">", "|-", ">-"}:
            fs[k] = ("\n" if v[0] == "|" else " ").join(sub)
        elif v or not sub:
            fs[k] = UNQUOTE_RE.sub(r"\2", " ".join([v, *sub]).strip())
        else:
            mp: dict[str, str] = {}
            fs[k] = mp
            for x in sub:
                sm = NESTED_FIELD_RE.match(x)
                req(sm, f"Bad: {x}")
                req(sm[1] not in mp, ERR_DUPLICATE % f"{k}.{sm[1]}")
                mp[sm[1]] = UNQUOTE_RE.sub(r"\2", sm[2].strip())

    nm, desc = fs.get("name"), fs.get("description")
    req(isinstance(nm, str) and nm and isinstance(desc, str) and desc, ERR_FRONTMATTER)
    req(
        SKILL_NAME_RE.fullmatch(nm) and len(nm) <= 64 and nm == root.name,
        ERR_NAME,
    )
    req(len(desc) <= 1024, ERR_DESCRIPTION)
    for k, lim in (("license", 10**6), ("compatibility", 500)):
        if k in fs:
            val = fs[k]
            req(isinstance(val, str) and 0 < len(val) <= lim, f"Bad Skill {k}")
    req("metadata" not in fs or isinstance(fs["metadata"], dict), ERR_METADATA)

    files: dict[str, str] = {}
    adj: dict[Path, list[Path]] = {}
    ext: set[str] = set()
    for p in iter_skill_files(root):
        res = p.resolve()
        req(res.is_relative_to(root), f"Escapes dir: {p.name}")
        raw = p.read_bytes()
        rel = p.relative_to(root).as_posix()
        files[rel] = hashlib.sha256(raw).hexdigest()
        ns: list[Path] = []
        adj[res] = ns
        if p.suffix == ".md":
            for m in MARKDOWN_LINK_RE.finditer(raw.decode("utf-8")):
                tgt = m[1]
                if urlsplit(tgt).scheme or tgt.startswith("//"):
                    ext.add(tgt)
                elif name := unquote(tgt.split("#", 1)[0]):
                    lnk = (p.parent / name).resolve()
                    req(
                        lnk.is_relative_to(root) and lnk.is_file(),
                        ERR_UNRESOLVED_LINK % (rel, tgt),
                    )
                    ns.append(lnk)
        elif p.suffix == ".py":
            source = raw.decode("utf-8")
            try:
                compile(source, rel, "exec")
            except SyntaxError as exc:
                raise ValueError(f"Invalid Python syntax in {rel}: {exc}") from exc

    depths: dict[Path, int] = {entry_path: 0}
    queue = [entry_path]
    for cur in queue:
        for nxt in set(adj.get(cur, ())) - depths.keys():
            depths[nxt] = depths[cur] + 1
            queue.append(nxt)
    miss = sorted(p.relative_to(root).as_posix() for p in adj if p not in depths)
    req(not miss, ERR_UNREACHABLE % ", ".join(miss))

    ser = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {
        "directory": str(root),
        "entry_characters": len(text),
        "files": files,
        "sha256": hashlib.sha256(ser).hexdigest(),
        "external_validation": "not_run",
        "max_hop_depth": max(depths.values()),
        "external_references": sorted(ext),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, action="append")
    base = Path(__file__).resolve().parents[1] / "skills/gpustack-model-ops"
    try:
        dirs = p.parse_args().directory or [base]
        res = {"ok": True, "skills": [verify_skill(path) for path in dirs]}
        print(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, UnicodeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
