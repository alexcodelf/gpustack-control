#!/usr/bin/env python3
"""Install a verified Agent Skill directory without Node.js."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import uuid
from contextlib import suppress
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_skills import iter_skill_files, verify_skill  # noqa: E402

ALL_AGENTS = ("agents", "claude-code", "cursor", "codex", "pi", "antigravity")
USER_TARGET_SUBDIRS: dict[str, tuple[str, ...]] = {
    "agents": (".agents", "skills"),
    "codex": (".agents", "skills"),
    "pi": (".agents", "skills"),
    "claude-code": (".claude", "skills"),
    "cursor": (".cursor", "skills"),
    "antigravity": (".gemini", "config", "skills"),
}
PROJECT_TARGET_SUBDIRS: dict[str, tuple[str, ...]] = {
    "agents": (".agents", "skills"),
    "cursor": (".agents", "skills"),
    "codex": (".agents", "skills"),
    "pi": (".agents", "skills"),
    "antigravity": (".agents", "skills"),
    "claude-code": (".claude", "skills"),
}


def _resolve_base(
    project_dir: Path | None = None,
    home_dir: Path | None = None,
    dest: Path | None = None,
) -> Path:
    if sum(x is not None for x in (project_dir, home_dir, dest)) > 1:
        raise ValueError("Specify at most one of project_dir, home_dir, or dest")
    if dest is not None:
        return dest.expanduser()
    if project_dir is not None:
        return project_dir.expanduser()
    return (home_dir or Path.home()).expanduser()


def resolve_targets(
    skill_name: str,
    *,
    agents: list[str] | None = None,
    project_dir: Path | None = None,
    home_dir: Path | None = None,
    dest: Path | None = None,
) -> list[Path]:
    """Return deduplicated destination skill directories in argument order."""
    base = _resolve_base(project_dir=project_dir, home_dir=home_dir, dest=dest)
    if dest is not None:
        if agents is not None:
            raise ValueError("Cannot combine dest with explicit agents")
        return [base / skill_name]
    eff_agents = ["agents"] if agents is None else list(agents)
    if not eff_agents:
        raise ValueError("At least one target agent must be specified")
    valid = frozenset((*ALL_AGENTS, "all"))
    expanded: list[str] = []
    for agent in eff_agents:
        if agent not in valid:
            raise ValueError(f"Unsupported agent target: {agent}")
        if agent == "all":
            expanded.extend(ALL_AGENTS)
        else:
            expanded.append(agent)
    table = PROJECT_TARGET_SUBDIRS if project_dir is not None else USER_TARGET_SUBDIRS
    targets: list[Path] = []
    seen: set[Path] = set()
    for agent in expanded:
        target = base.joinpath(*table[agent], skill_name)
        if target not in seen:
            seen.add(target)
            targets.append(target)
    return targets


def _validate_target(root: Path, base: Path, target: Path) -> None:
    if base.is_symlink():
        raise ValueError(f"Refusing symlinked base directory: {base}")
    if base.exists() and not base.is_dir():
        raise ValueError(f"Base path exists and is not a directory: {base}")
    cur = base
    for part in target.relative_to(base).parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing symlinked path component: {cur}")
        if cur.exists() and cur != target and not cur.is_dir():
            raise ValueError(f"Path component exists and is not a directory: {cur}")
    if target.exists() and not target.is_dir():
        raise ValueError(f"Target exists and is not a directory: {target}")
    base_real = base.resolve()
    target_real = target.resolve()
    if target_real == base_real or not target_real.is_relative_to(base_real):
        raise ValueError(f"Target escapes base directory: {target}")
    if (
        target_real == root
        or root.is_relative_to(target_real)
        or target_real.is_relative_to(root)
    ):
        raise ValueError(
            f"Refusing overlapping source and target directories: {root} vs {target}"
        )


def _copy_verified_tree(skill_dir: Path, stage_dir: Path) -> None:
    for src_file in iter_skill_files(skill_dir):
        rel = src_file.relative_to(skill_dir)
        cur = skill_dir
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Refusing symlink inside Skill directory: {cur}")
        dst_file = stage_dir / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_file, dst_file)
        shutil.copymode(src_file, dst_file)


def _install_batch(
    root: Path, base: Path, targets: list[Path], expected_sha256: str
) -> list[str]:
    staged: list[tuple[Path, Path, Path]] = []
    swapped: list[tuple[Path, Path | None]] = []
    warnings: list[str] = []
    try:
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            _validate_target(root, base, target)
            stage_parent = Path(
                tempfile.mkdtemp(prefix=f".{target.name}.stage-", dir=target.parent)
            )
            stage_dir = stage_parent / root.name
            stage_dir.mkdir()
            staged.append((target, stage_parent, stage_dir))
            _copy_verified_tree(root, stage_dir)
            staged_rep = verify_skill(stage_dir)
            if staged_rep["sha256"] != expected_sha256:
                raise ValueError(
                    f"Staged Skill checksum mismatch during installation to {target}"
                )

        for target, _stage_parent, stage_dir in staged:
            backup_dir: Path | None = None
            if target.exists():
                backup_dir = (
                    target.parent
                    / f".{target.name}.backup-{os.getpid()}-{uuid.uuid4().hex[:8]}"
                )
                os.replace(target, backup_dir)
            try:
                os.replace(stage_dir, target)
            except BaseException:
                if (
                    backup_dir is not None
                    and backup_dir.exists()
                    and not target.exists()
                ):
                    with suppress(OSError):
                        os.replace(backup_dir, target)
                raise
            swapped.append((target, backup_dir))
    except BaseException:
        for done_tgt, done_bkp in reversed(swapped):
            trash: Path | None = None
            if done_tgt.exists():
                trash = (
                    done_tgt.parent
                    / f".{done_tgt.name}.rollback-{os.getpid()}-{uuid.uuid4().hex[:8]}"
                )
                with suppress(OSError):
                    os.replace(done_tgt, trash)
            if done_bkp is not None and done_bkp.exists() and not done_tgt.exists():
                with suppress(OSError):
                    os.replace(done_bkp, done_tgt)
            if trash is not None and trash.exists():
                shutil.rmtree(trash, ignore_errors=True)
        raise
    finally:
        for _target, stage_parent, _stage_dir in staged:
            if stage_parent.exists():
                shutil.rmtree(stage_parent, ignore_errors=True)

    for _target, backup_dir in swapped:
        if backup_dir is not None and backup_dir.exists():
            try:
                shutil.rmtree(backup_dir)
            except OSError as exc:
                warnings.append(f"Failed to remove backup {backup_dir}: {exc}")
    return warnings


def install_skill(
    skill_dir: Path,
    *,
    agents: list[str] | None = None,
    project_dir: Path | None = None,
    home_dir: Path | None = None,
    dest: Path | None = None,
    dry_run: bool = False,
) -> dict:
    """Verify a Skill directory and install it atomically to one or more targets."""
    if skill_dir.is_symlink():
        raise ValueError(f"Refusing symlinked Skill directory: {skill_dir}")
    root = skill_dir.resolve()
    rep = verify_skill(root)
    base = _resolve_base(project_dir=project_dir, home_dir=home_dir, dest=dest)
    targets = resolve_targets(
        root.name,
        agents=agents,
        project_dir=project_dir,
        home_dir=home_dir,
        dest=dest,
    )
    for target in targets:
        _validate_target(root, base, target)
    warnings: list[str] = []
    if not dry_run:
        warnings = _install_batch(root, base, targets, rep["sha256"])
    out: dict = {
        "ok": True,
        "dry_run": dry_run,
        "skill": root.name,
        "sha256": rep["sha256"],
        "file_count": len(rep["files"]),
        "targets": [str(t) for t in targets],
    }
    if warnings:
        out["warnings"] = warnings
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skill-dir",
        type=Path,
        default=ROOT / "skills" / "gpustack-model-ops",
        help="Path to the Skill directory to verify and install.",
    )
    parser.add_argument(
        "--agent",
        nargs="+",
        choices=(*ALL_AGENTS, "all"),
        default=None,
        help="Target agent host(s) to install into (default: agents).",
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--project-dir",
        type=Path,
        help="Install into project-scoped skill directories under this path.",
    )
    scope.add_argument(
        "--dest",
        type=Path,
        help="Install directly under this parent skills directory.",
    )
    scope.add_argument(
        "--home-dir",
        type=Path,
        help="Override user home directory for user-scoped installation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify the Skill and print planned targets without writing files.",
    )
    args = parser.parse_args(argv)
    if args.dest is not None and args.agent is not None:
        parser.error("argument --dest: not allowed with argument --agent")
    try:
        res = install_skill(
            args.skill_dir,
            agents=args.agent,
            project_dir=args.project_dir,
            home_dir=args.home_dir,
            dest=args.dest,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError) as exc:
        print(
            json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2)
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
