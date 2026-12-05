"""Validate copied Skill directories, YAML frontmatter, and local reference closure."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

_S = '{"re":"[a-z0-9]+(?:-[a-z0-9]+)*","fm":"SKILL.md requires name and description frontmatter","nm":"Skill name must be <= 64 lowercase letters, digits, hyphens and match its directory","desc":"Skill description must be nonempty and at most 1024 characters","meta":"Skill metadata must be a key-value mapping when provided","dup":"Skill frontmatter requires exactly one %s","lnk":"Unresolved local Skill reference in %s: %s","unr":"Unreachable local Skill files from SKILL.md: %s","lk":"\\\\[[^\\\\]]*\\\\]\\\\(([^\\\\s)]+)(?:\\\\s+\\"[^\\"]*\\")?\\\\)","uq":"^([\\"\'])(.*)\\\\1$"}'
_M = json.loads(_S)


def verify_skill(directory: Path) -> dict:
    """Validate frontmatter, local link targets, and reachability from SKILL.md."""

    def req(ok, msg: str) -> None:
        if not ok:
            raise ValueError(msg)

    root = directory.resolve()
    text = (er := (root / "SKILL.md").resolve()).read_text("utf-8")
    fm = re.match(r"\A---\n(.*?)\n---(?:\n|$)", text, re.DOTALL)
    body = re.sub(r"(?m)^[ \t]*(?:#.*)?$\n?", "", fm[1]) if fm else ""
    fs, _ = {}, req(body[:1] not in " \t", f"Unexpected indent: {body[:20]!r}")
    for blk in re.findall(r"(?ms)^\S.*?(?=^\S|\Z)", body):
        hd, *rest = blk.splitlines()
        req(m := re.match(r"^([A-Za-z0-9_-]+):[ \t]*(.*)$", hd), f"Bad: {hd}")
        k, v, sub = m[1], m[2].strip(), [x.strip() for x in rest]
        req(k not in fs, _M["dup"] % k)
        if v in {"|", ">", "|-", ">-"}:
            fs[k] = ("\n" if v[0] == "|" else " ").join(sub)
        elif v or not sub:
            fs[k] = re.sub(_M["uq"], r"\2", " ".join([v, *sub]).strip())
        else:
            fs[k] = mp = {}
            for x in sub:
                req(sm := re.match(r"^([A-Za-z0-9_.-]+):[ \t]*(.+)$", x), f"Bad: {x}")
                req(sm[1] not in mp, _M["dup"] % f"{k}.{sm[1]}")
                mp[sm[1]] = re.sub(_M["uq"], r"\2", sm[2].strip())
    nm, desc = fs.get("name"), fs.get("description")
    req(isinstance(nm, str) and nm and isinstance(desc, str) and desc, _M["fm"])
    req(re.fullmatch(_M["re"], nm) and len(nm) <= 64 and nm == root.name, _M["nm"])
    req(len(desc) <= 1024, _M["desc"])
    for k, lim in (("license", 10**6), ("compatibility", 500)):
        if k in fs:
            req(isinstance(v := fs[k], str) and 0 < len(v) <= lim, f"Bad Skill {k}")
    req("metadata" not in fs or isinstance(fs["metadata"], dict), _M["meta"])
    files, adj, ext = {}, {}, set()
    for p in sorted(root.rglob("*.md")):
        req((res := p.resolve()).is_relative_to(root), f"Escapes dir: {p.name}")
        raw, rel = p.read_bytes(), p.relative_to(root).as_posix()
        files[rel], adj[res] = hashlib.sha256(raw).hexdigest(), (ns := [])
        for m in re.finditer(_M["lk"], raw.decode("utf-8")):
            if urlsplit(tgt := m[1]).scheme or tgt.startswith("//"):
                ext.add(tgt)
            elif name := unquote(tgt.split("#", 1)[0]):
                lnk = (p.parent / name).resolve()
                req(lnk.is_relative_to(root) and lnk.is_file(), _M["lnk"] % (rel, tgt))
                ns.append(lnk)
    depths, q = {er: 0}, [er]
    for c in q:
        for nxt in set(adj.get(c, ())) - depths.keys():
            depths[nxt] = depths[c] + 1
            q.append(nxt)
    miss = sorted(p.relative_to(root).as_posix() for p in adj if p not in depths)
    req(not miss, _M["unr"] % ", ".join(miss))
    ser = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    rep = {"directory": str(root), "entry_characters": len(text), "files": files}
    rep |= {"sha256": hashlib.sha256(ser).hexdigest(), "external_validation": "not_run"}
    rep |= {"max_hop_depth": max(depths.values()), "external_references": sorted(ext)}
    return rep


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
