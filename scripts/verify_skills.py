"""Validate copied Skill directories, YAML frontmatter, and local reference closure."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

SKILL_NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|$)", re.DOTALL)
BLANK_OR_COMMENT_LINE_RE = re.compile(r"(?m)^[ \t]*(?:#.*)?$\r?\n?")
TOP_LEVEL_BLOCK_RE = re.compile(r"(?ms)^\S.*?(?=^\S|\Z)")
HEADER_FIELD_RE = re.compile(r"^([A-Za-z0-9_-]+):[ \t]*(.*)$")
NESTED_FIELD_RE = re.compile(r"^([A-Za-z0-9_.-]+):[ \t]*(.+)$")
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\(([^\s)]+)(?:\s+\"[^\"]*\")?\)")
QUOTED_SCALAR_RE = re.compile(r"^([\"'])(.*)\1(?:\s+#.*)?$")
HIDDEN_UNICODE_RE = re.compile(
    r"[\u061c\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff\U000e0000-\U000e007f]"
)
PIPE_TO_SHELL_RE = re.compile(
    r"\b(?:curl|wget)\b\s+\S[^\n]*\|\s*(?:[^\n|]+\|\s*)*"
    r"(?:sudo\s+)?(?:(?:/usr)?/bin/env\s+)?"
    r"(?:(?:/usr|/bin|/usr/local)?(?:/s?bin)/)?"
    r"(?:(?:ba|z|da|k|a|tc|c)?sh|fish|python3?(?:\.\d+)?)\b"
)
SUBST_EXEC_RE = re.compile(
    r"\b(?:source|\.|eval|(?:(?:ba|z|da|k)?sh)|python3?)\b[^\n]*"
    r"(?:<\(\s*(?:curl|wget)\b|\$\(\s*(?:curl|wget)\b|`\s*(?:curl|wget)\b)"
)
DIRECT_SECRET_RE = re.compile(
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\b(?:gsk_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"glpat-[A-Za-z0-9_-]{20,})\b"
)
SK_SECRET_RE = re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}\b")
MODEL_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+){2,}$")
ALLOWED_FRONTMATTER_KEYS = frozenset(
    {
        "name",
        "description",
        "license",
        "compatibility",
        "metadata",
        "allowed-tools",
        "user-invocable",
    }
)
BINARY_ASSET_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico"})
MAX_ENTRY_CHARACTERS = 6000

ERR_FRONTMATTER = "SKILL.md requires name and description frontmatter"
ERR_NAME = "Skill name must be <= 64 lowercase letters, digits, hyphens and match its directory"
ERR_DESCRIPTION = "Skill description must be nonempty and at most 1024 characters"
ERR_METADATA = "Skill metadata must be a key-value mapping when provided"
ERR_DUPLICATE = "Skill frontmatter requires exactly one %s"
ERR_UNRESOLVED_LINK = "Unresolved local Skill reference in %s: %s"
ERR_UNREACHABLE = "Unreachable local Skill files from SKILL.md: %s"


def _is_ignored_rel(rel_parts: tuple[str, ...], suffix: str) -> bool:
    if "__pycache__" in rel_parts:
        return True
    if any(part.startswith(".") for part in rel_parts):
        return True
    return suffix.lower() == ".pyc"


def _clean_yaml_scalar(raw_val: str) -> tuple[str, bool]:
    s = raw_val.strip()
    if m := QUOTED_SCALAR_RE.match(s):
        return m[2], True
    cleaned = re.sub(r"[ \t]+#.*$", "", s).strip()
    return cleaned, False


def _has_pipe_to_shell(text: str) -> bool:
    norm = re.sub(r"\\\r?\n[ \t]*", " ", text)
    for ln in norm.splitlines():
        s = ln.strip()
        if s.startswith("|") and s.endswith("|") and "://" not in s and " -" not in s:
            continue
        if PIPE_TO_SHELL_RE.search(ln) or SUBST_EXEC_RE.search(ln):
            return True
    return False


def _has_secret_literal(text: str) -> bool:
    if DIRECT_SECRET_RE.search(text):
        return True
    for m in SK_SECRET_RE.finditer(text):
        tok = m.group(0)
        if not MODEL_SLUG_RE.fullmatch(tok):
            return True
    return False


def iter_skill_files(root: Path) -> list[Path]:
    """Return sorted regular files under a Skill directory, skipping caches and hidden paths."""
    result: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if _is_ignored_rel(rel_parts, path.suffix):
            continue
        result.append(path)
    return result


def verify_skill(directory: Path) -> dict:
    """Validate frontmatter, local link targets, Python syntax, and reachability from SKILL.md."""

    def req(ok, msg: str) -> None:
        if not ok:
            raise ValueError(msg)

    req(
        not directory.is_symlink(), f"Symlinked Skill directory disallowed: {directory}"
    )
    root = directory.resolve()
    req(root.is_dir(), f"Skill directory does not exist: {directory}")
    entry_raw = root / "SKILL.md"
    req(
        entry_raw.is_file() and not entry_raw.is_symlink(),
        f"SKILL.md must be a regular file in {root}",
    )
    entry_path = entry_raw.resolve()
    req(entry_path.is_relative_to(root), "SKILL.md escapes Skill directory")
    try:
        text = entry_path.read_text("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 text in SKILL.md: {exc}") from exc
    req(
        not HIDDEN_UNICODE_RE.search(text),
        "Hidden, BOM, or bidi Unicode control character in SKILL.md",
    )
    fm = FRONTMATTER_RE.match(text)
    body = BLANK_OR_COMMENT_LINE_RE.sub("", fm[1]) if fm else ""
    fs: dict = {}
    quoted_fields: set[str] = set()
    req(body[:1] not in " \t", f"Unexpected indent: {body[:20]!r}")
    for blk in TOP_LEVEL_BLOCK_RE.findall(body):
        hd, *rest = blk.splitlines()
        m = HEADER_FIELD_RE.match(hd)
        req(m, f"Bad: {hd}")
        k, v, sub = m[1], m[2].strip(), [x.strip() for x in rest]
        req(k not in fs, ERR_DUPLICATE % k)
        if v in {"|", ">", "|-", ">-"}:
            fs[k] = ("\n" if v[0] == "|" else " ").join(sub)
        elif not v and sub and any(x == "-" or x.startswith("- ") for x in sub):
            raise ValueError(
                f"YAML sequence is not supported for Skill frontmatter field: {k}"
            )
        elif v or not sub:
            val, was_quoted = _clean_yaml_scalar(" ".join([v, *sub]).strip())
            fs[k] = val
            if was_quoted:
                quoted_fields.add(k)
        else:
            mp: dict[str, str] = {}
            fs[k] = mp
            for x in sub:
                sm = NESTED_FIELD_RE.match(x)
                req(sm, f"Bad: {x}")
                req(sm[1] not in mp, ERR_DUPLICATE % f"{k}.{sm[1]}")
                nval, nq = _clean_yaml_scalar(sm[2])
                req(
                    nq or nval.lower() not in {"", "null", "~"},
                    f"Bad Skill {k}.{sm[1]}",
                )
                mp[sm[1]] = nval

    for k in fs:
        req(k in ALLOWED_FRONTMATTER_KEYS, f"Unsupported Skill frontmatter field: {k}")
    req(
        len(text) <= MAX_ENTRY_CHARACTERS,
        f"SKILL.md exceeds {MAX_ENTRY_CHARACTERS}-character progressive-disclosure budget",
    )
    nm, desc = fs.get("name"), fs.get("description")
    req(
        isinstance(nm, str)
        and nm
        and (nm.lower() not in {"null", "~"} or "name" in quoted_fields)
        and isinstance(desc, str)
        and desc
        and (desc.lower() not in {"null", "~"} or "description" in quoted_fields),
        ERR_FRONTMATTER,
    )
    req(
        SKILL_NAME_RE.fullmatch(nm) and len(nm) <= 64 and nm == root.name,
        ERR_NAME,
    )
    req(len(desc) <= 1024, ERR_DESCRIPTION)
    for k, lim in (("license", 10**6), ("compatibility", 500), ("allowed-tools", 1024)):
        if k in fs:
            val = fs[k]
            req(
                isinstance(val, str)
                and 0 < len(val) <= lim
                and (val.lower() not in {"null", "~"} or k in quoted_fields),
                f"Bad Skill {k}",
            )
    if "user-invocable" in fs:
        val = fs["user-invocable"]
        req(
            isinstance(val, str)
            and "user-invocable" not in quoted_fields
            and val.lower() in {"true", "false"},
            "Bad Skill user-invocable",
        )
    req("metadata" not in fs or isinstance(fs["metadata"], dict), ERR_METADATA)

    for p in sorted(root.rglob("*")):
        rel_parts = p.relative_to(root).parts
        if _is_ignored_rel(rel_parts, p.suffix):
            continue
        req(
            not p.is_symlink(),
            f"Symlink disallowed in Skill directory: {p.relative_to(root).as_posix()}",
        )

    skill_files = iter_skill_files(root)
    allowed_targets = {p.resolve() for p in skill_files}
    files: dict[str, str] = {}
    adj: dict[Path, list[Path]] = {}
    ext: set[str] = set()
    for p in skill_files:
        res = p.resolve()
        req(res.is_relative_to(root), f"Escapes dir: {p.name}")
        raw = p.read_bytes()
        rel = p.relative_to(root).as_posix()
        files[rel] = hashlib.sha256(raw).hexdigest()
        ns: list[Path] = []
        adj[res] = ns
        sfx = p.suffix.lower()
        decoded: str | None
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            if sfx in BINARY_ASSET_SUFFIXES:
                decoded = None
            else:
                raise ValueError(f"Invalid UTF-8 text in {rel}: {exc}") from exc
        if decoded is not None:
            req(
                not HIDDEN_UNICODE_RE.search(decoded),
                f"Hidden, BOM, or bidi Unicode control character in {rel}",
            )
            req(
                not _has_pipe_to_shell(decoded),
                f"Remote pipe-to-shell command is disallowed in {rel}",
            )
            req(
                not _has_secret_literal(decoded),
                f"Credential-shaped literal is disallowed in {rel}",
            )
        if sfx == ".md":
            assert decoded is not None
            for m in MARKDOWN_LINK_RE.finditer(decoded):
                tgt = m[1]
                if urlsplit(tgt).scheme or tgt.startswith("//"):
                    ext.add(tgt)
                elif name := unquote(tgt.split("#", 1)[0]):
                    lnk = (p.parent / name).resolve()
                    req(
                        lnk.is_relative_to(root) and lnk in allowed_targets,
                        ERR_UNRESOLVED_LINK % (rel, tgt),
                    )
                    ns.append(lnk)
        elif sfx == ".py":
            assert decoded is not None
            try:
                compile(decoded, rel, "exec")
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
        "security_checks": "passed",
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
