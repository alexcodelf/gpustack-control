"""Verify candidate source, wheel and clean installation without a Server connection.

Run with the candidate environment's Python and -I. This checks installed bytes
and origins; CLI workflows and real-Server acceptance are separate evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import platform
import sys
import sysconfig
import zipfile
from pathlib import Path, PurePosixPath

PACKAGES = ("gpustack_ctl",)
RUNTIME_DEPENDENCIES = ("httpx", "jsonschema", "truststore")


def runtime_files(root: Path) -> dict[str, bytes]:
    return {
        file.relative_to(root).as_posix(): file.read_bytes()
        for package in PACKAGES
        for file in (root / package).rglob("*.py")
    }


def verify_runtime(wheel: Path, source_root: Path, installed_root: Path) -> int:
    """Require exact Python-file sets and bytes, not just a version string."""
    with zipfile.ZipFile(wheel) as archive:
        members = [name for name in archive.namelist() if name.endswith(".py")]
        if not members or len(members) != len(set(members)):
            raise ValueError("Wheel has no runtime files or has duplicate entries.")
        if any(".." in PurePosixPath(name).parts for name in members):
            raise ValueError("Wheel contains an unsafe runtime path.")
        unexpected = [
            name for name in members if PurePosixPath(name).parts[0] not in PACKAGES
        ]
        if unexpected:
            raise ValueError(f"Wheel contains unexpected runtime files: {unexpected!r}")
        packaged = {name: archive.read(name) for name in members}
    for label, root in (("source", source_root), ("installation", installed_root)):
        observed = runtime_files(root)
        if observed.keys() != packaged.keys():
            raise ValueError(f"The {label} runtime file set differs from the wheel.")
        mismatched = [name for name in packaged if observed[name] != packaged[name]]
        if mismatched:
            raise ValueError(f"The {label} differs from the wheel: {mismatched!r}")
    return len(packaged)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("Use the clean candidate environment's Python with -I.")
    installed_root = Path(sysconfig.get_path("purelib")).resolve()
    try:
        count = verify_runtime(args.wheel, args.source_root, installed_root)
        module_paths = {}
        for name in (*PACKAGES, *RUNTIME_DEPENDENCIES):
            origin = Path(importlib.import_module(name).__file__).resolve()
            if not origin.is_relative_to(installed_root):
                raise ValueError(
                    f"{name} was not imported from the candidate environment."
                )
            module_paths[name] = str(origin)
        report = {
            "ok": True,
            "wheel": str(args.wheel.resolve()),
            "wheel_sha256": hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
            "runtime_python_files": count,
            "module_paths": module_paths,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": dict(
                sorted(
                    (dist.metadata["Name"], dist.version)
                    for dist in importlib.metadata.distributions()
                )
            ),
            "scope": "source/wheel/installation identity; no Server or Agent acceptance",
        }
    except (OSError, ValueError, ImportError, zipfile.BadZipFile) as error:
        print(f"Candidate installation check failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
