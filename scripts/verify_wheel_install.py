"""Verify candidate source, wheel, and installed bytes without a Server connection."""

import argparse
import hashlib
import json
import platform
import sys
import sysconfig
import zipfile
from importlib import import_module, metadata
from pathlib import Path

PACKAGES = ("gpustack_ctl",)
RUNTIME_DEPENDENCIES = ("httpx", "jsonschema", "truststore")


def verify_runtime(wheel: Path, source_root: Path, installed_root: Path) -> int:
    """Require identical Python files and bytes across wheel, source, and install."""
    with zipfile.ZipFile(wheel) as zf:
        ms = [n for n in zf.namelist() if n.endswith(".py")]
        pkg = {n: zf.read(n) for n in ms}
    if not ms or len(ms) != len(pkg):
        raise ValueError("Wheel has no runtime files or duplicate entries.")
    if b := [n for n in ms if (q := n.split("/"))[0] not in PACKAGES or ".." in q]:
        raise ValueError(f"Wheel unsafe or unexpected runtime files: {b!r}")
    for label, root in (("source", source_root), ("installation", installed_root)):
        ps = (f for p in PACKAGES for f in (root / p).rglob("*.py"))
        if {f.relative_to(root).as_posix(): f.read_bytes() for f in ps} != pkg:
            raise ValueError(f"The {label} runtime differs from the wheel.")
    return len(pkg)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for a, kw in (("wheel", {}), ("--source-root", {"required": True})):
        p.add_argument(a, type=Path, **kw)
    if not sys.flags.isolated:
        p.error("Use the candidate Python with -I.")
    a, inst = p.parse_args(), Path(sysconfig.get_path("purelib")).resolve()
    try:
        n = verify_runtime(a.wheel, a.source_root, inst)
        ms = (*PACKAGES, *RUNTIME_DEPENDENCIES)
        paths = {k: str(Path(import_module(k).__file__ or "").resolve()) for k in ms}
        if any(not Path(v).is_relative_to(inst) for v in paths.values()):
            raise ValueError(f"Runtime modules must be imported from {inst}.")
        ds = metadata.distributions()
        rep = {"ok": True, "wheel": str(a.wheel.resolve()), "runtime_python_files": n}
        rep |= {"wheel_sha256": hashlib.sha256(a.wheel.read_bytes()).hexdigest()}
        rep |= {"module_paths": paths, "scope": "source/wheel/installation identity"}
        rep |= {"python": platform.python_version(), "platform": platform.platform()}
        rep["dependencies"] = dict(sorted((d.metadata["Name"], d.version) for d in ds))
        print(json.dumps(rep, indent=2, ensure_ascii=True))
        return 0
    except (OSError, ValueError, ImportError, zipfile.BadZipFile) as exc:
        print(f"Candidate installation check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
