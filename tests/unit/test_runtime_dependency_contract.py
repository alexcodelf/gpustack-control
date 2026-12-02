"""Direct imports must not depend on an SDK's incidental dependency graph."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT if (ROOT / "src" / "gpustack_ctl").is_dir() else ROOT / "source"


def test_distribution_declares_direct_runtime_libraries():
    project = tomllib.loads(
        (SOURCE_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    requirements = {
        Requirement(value).name: Requirement(value)
        for value in project["project"]["dependencies"]
    }
    assert "gpustack" not in requirements
    assert {"httpx", "jsonschema", "truststore"} == requirements.keys()
    for name, tested in (
        ("httpx", "0.28.1"),
        ("jsonschema", "4.26.0"),
        ("truststore", "0.10.4"),
    ):
        assert tested in requirements[name].specifier

    dev_requirements = {
        Requirement(value).name: Requirement(value)
        for value in project["dependency-groups"]["dev"]
    }
    assert "gpustack" not in dev_requirements

    upstream_requirements = {
        Requirement(value).name: Requirement(value)
        for value in project["dependency-groups"]["upstream"]
    }
    assert "gpustack" in upstream_requirements
    assert "2.3.1" in upstream_requirements["gpustack"].specifier


FORBIDDEN_RUNTIME_IMPORTS = frozenset(
    {"gpustack", "pydantic", "yaml", "sqlmodel", "sqlalchemy", "kubernetes"}
)


def _top_level_module(name: str) -> str:
    return name.split(".", 1)[0]


def test_runtime_source_has_no_forbidden_imports():
    offenders: list[tuple[str, int, str]] = []
    scanned = 0
    for path in sorted((SOURCE_ROOT / "src/gpustack_ctl").rglob("*.py")):
        scanned += 1
        relative = str(path.relative_to(SOURCE_ROOT))
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _top_level_module(alias.name) in FORBIDDEN_RUNTIME_IMPORTS:
                        offenders.append((relative, node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    continue
                module = node.module or ""
                if _top_level_module(module) in FORBIDDEN_RUNTIME_IMPORTS:
                    offenders.append((relative, node.lineno, module))
            elif isinstance(node, ast.Call):
                func = node.func
                name = (
                    func.attr
                    if isinstance(func, ast.Attribute)
                    else func.id
                    if isinstance(func, ast.Name)
                    else ""
                )
                if (
                    name in {"import_module", "__import__"}
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and _top_level_module(node.args[0].value)
                    in FORBIDDEN_RUNTIME_IMPORTS
                ):
                    offenders.append((relative, node.lineno, node.args[0].value))
    assert scanned > 0
    assert offenders == []


def test_cli_and_build_client_do_not_import_gpustack_or_kubernetes():
    env = dict(os.environ)
    env.pop("KUBECONFIG", None)
    env["PYTHONPATH"] = str(SOURCE_ROOT / "src")
    script = """
import sys
import gpustack_ctl
import gpustack_ctl.cli
import gpustack_ctl.resources.backend_dependency as backend_dep
import gpustack_ctl.core.context
from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter
from gpustack_ctl.clients.gpustack_client import build_client
from gpustack_ctl.core.config import Settings

client = build_client(Settings("https://gpustack.example.com", "gsk-test"))
adapter = GPUStackAdapter(client)
assert adapter.connection_identity()["server_url"] == "https://gpustack.example.com"
client.close()

resolved = backend_dep.resolve_target_version(
    version_configs={"0.11.0": {}},
    default_version="0.11.0",
    is_built_in=True,
)
assert resolved == "0.11.0"

forbidden = sorted(
    name
    for name in sys.modules
    if name == "gpustack"
    or name.startswith("gpustack.")
    or name == "kubernetes"
    or name.startswith("kubernetes.")
)
assert forbidden == [], forbidden
"""
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
