"""Enforceable AST and import-hygiene contracts for gpustack_ctl architecture."""

from __future__ import annotations

import ast
import importlib
import os
import subprocess
import sys
import unittest
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT if (ROOT / "src" / "gpustack_ctl").is_dir() else ROOT / "source"
SRC = SOURCE_ROOT / "src"
PACKAGE_ROOT = SRC / "gpustack_ctl"

ALLOWED_CORE_CROSS_PACKAGE_EDGES = frozenset(
    {
        ("gpustack_ctl.core.context", "gpustack_ctl.clients.gpustack_client"),
    }
)
ALLOWED_OUTPUT_CROSS_PACKAGE_EDGES: frozenset[tuple[str, str]] = frozenset()
ALLOWED_CLI_IMPORTERS = frozenset(
    {
        "gpustack_ctl.__main__",
        "gpustack_ctl.commands.capabilities",
        "gpustack_ctl.commands.completion",
    }
)
LOWER_PACKAGES = frozenset(
    {
        "core",
        "clients",
        "output",
        "resources",
        "models",
        "deploy",
        "inference",
        "runtime",
    }
)


def _discover_modules() -> dict[str, tuple[Path, bool]]:
    if not PACKAGE_ROOT.is_dir():
        raise AssertionError(f"Runtime package directory not found: {PACKAGE_ROOT}")
    modules: dict[str, tuple[Path, bool]] = {}
    for py_file in sorted(PACKAGE_ROOT.rglob("*.py")):
        rel = py_file.relative_to(SRC).with_suffix("")
        parts = list(rel.parts)
        is_pkg = parts[-1] == "__init__"
        mod_name = ".".join(parts[:-1] if is_pkg else parts)
        modules[mod_name] = (py_file, is_pkg)
    if not modules:
        raise AssertionError(f"No runtime Python modules discovered in {PACKAGE_ROOT}")
    return modules


def _package_of(module_name: str) -> str:
    parts = module_name.split(".")
    return parts[1] if len(parts) > 1 else "__root__"


def _resolve_import_from(importer: str, *, is_pkg: bool, node: ast.ImportFrom) -> str:
    if node.level > 0:
        pkg_prefix = importer if is_pkg else ".".join(importer.split(".")[:-1])
        base = pkg_prefix.split(".")
        if node.level > 1:
            base = base[: -(node.level - 1)]
        if node.module:
            base.append(node.module)
        return ".".join(base)
    return node.module or ""


def _is_internal_module(name: str) -> bool:
    return name == "gpustack_ctl" or name.startswith("gpustack_ctl.")


def _is_private_name(name: str) -> bool:
    return name.startswith("_") and not (
        len(name) > 4 and name.startswith("__") and name.endswith("__")
    )


def _has_private_module_segment(module_name: str) -> bool:
    return any(_is_private_name(segment) for segment in module_name.split("."))


def _iter_tree_internal_import_edges(
    mod_name: str,
    tree: ast.AST,
    *,
    is_pkg: bool = False,
    known_modules: Collection[str] = (),
) -> list[tuple[str, int, str, str]]:
    edges: list[tuple[str, int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            target = _resolve_import_from(mod_name, is_pkg=is_pkg, node=node)
            if not _is_internal_module(target):
                continue
            for alias in node.names:
                sub = f"{target}.{alias.name}" if alias.name != "*" else target
                dest = sub if sub in known_modules else target
                edges.append((mod_name, node.lineno, dest, alias.name))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if _is_internal_module(alias.name):
                    edges.append((mod_name, node.lineno, alias.name, ""))
    return edges


def _iter_internal_import_edges(
    modules: dict[str, tuple[Path, bool]],
) -> list[tuple[str, int, str, str]]:
    edges: list[tuple[str, int, str, str]] = []
    for mod_name, (py_file, is_pkg) in modules.items():
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        edges.extend(
            _iter_tree_internal_import_edges(
                mod_name,
                tree,
                is_pkg=is_pkg,
                known_modules=modules,
            )
        )
    return edges


def _find_unresolved_internal_imports_in_tree(
    mod_name: str,
    tree: ast.AST,
    *,
    is_pkg: bool = False,
) -> list[tuple[str, int, str, str, str]]:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    broken: list[tuple[str, int, str, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            target = _resolve_import_from(mod_name, is_pkg=is_pkg, node=node)
            if not _is_internal_module(target):
                continue
            try:
                target_mod = importlib.import_module(target)
            except Exception as exc:
                broken.append((mod_name, node.lineno, target, "*", repr(exc)))
                continue
            for alias in node.names:
                if alias.name == "*" or hasattr(target_mod, alias.name):
                    continue
                try:
                    importlib.import_module(f"{target}.{alias.name}")
                except Exception:
                    broken.append(
                        (mod_name, node.lineno, target, alias.name, "missing")
                    )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                target = alias.name
                if not _is_internal_module(target):
                    continue
                try:
                    importlib.import_module(target)
                except Exception as exc:
                    broken.append((mod_name, node.lineno, target, "", repr(exc)))
    return broken


def _find_cross_package_private_imports(
    edges: list[tuple[str, int, str, str]],
) -> list[tuple[str, int, str, str]]:
    violations: list[tuple[str, int, str, str]] = []
    for src_mod, line, dst_mod, symbol in edges:
        if _package_of(src_mod) == _package_of(dst_mod):
            continue
        if _is_private_name(symbol) or _has_private_module_segment(dst_mod):
            violations.append((src_mod, line, dst_mod, symbol))
    return violations


def _find_cross_package_private_imports_in_tree(
    mod_name: str,
    tree: ast.AST,
    *,
    is_pkg: bool = False,
    known_modules: Collection[str] = (),
) -> list[tuple[str, int, str, str]]:
    return _find_cross_package_private_imports(
        _iter_tree_internal_import_edges(
            mod_name,
            tree,
            is_pkg=is_pkg,
            known_modules=known_modules,
        )
    )


def _tarjan_sccs(nodes: list[str], graph: dict[str, set[str]]) -> list[list[str]]:
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index
        indices[node] = lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for neighbor in sorted(graph.get(node, ())):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])
        if lowlink[node] == indices[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1:
                cycles.append(sorted(component))

    for mod in sorted(nodes):
        if mod not in indices:
            strongconnect(mod)
    return cycles


def _calls_scrub_log_text_preserving_urls(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    for child in ast.walk(func):
        if not isinstance(child, ast.Call):
            continue
        called_name = None
        if isinstance(child.func, ast.Name):
            called_name = child.func.id
        elif isinstance(child.func, ast.Attribute):
            called_name = child.func.attr
        if called_name != "scrub_log_text":
            continue
        for kw in child.keywords:
            if (
                kw.arg == "preserve_url_locations"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
            ):
                return True
    return False


class ArchitectureContractsTests(unittest.TestCase):
    def test_no_circular_module_imports(self) -> None:
        modules = _discover_modules()
        graph: dict[str, set[str]] = defaultdict(set)
        for src_mod, _line, dst_mod, _symbol in _iter_internal_import_edges(modules):
            if dst_mod in modules and dst_mod != src_mod:
                graph[src_mod].add(dst_mod)
        self.assertEqual(_tarjan_sccs(list(modules), graph), [])

    def test_all_internal_imports_resolve(self) -> None:
        modules = _discover_modules()
        broken: list[tuple[str, int, str, str, str]] = []
        for mod_name, (py_file, is_pkg) in modules.items():
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            broken.extend(
                _find_unresolved_internal_imports_in_tree(mod_name, tree, is_pkg=is_pkg)
            )
        self.assertEqual(broken, [])

    def test_unresolved_plain_import_is_detected(self) -> None:
        tree = ast.parse(
            "import gpustack_ctl.models.does_not_exist\n"
            "import gpustack_ctl.core.redaction\n"
            "from gpustack_ctl.core.redaction import does_not_exist_symbol\n",
            filename="<synthetic>",
        )
        broken = _find_unresolved_internal_imports_in_tree(
            "gpustack_ctl.deploy.synthetic",
            tree,
        )
        self.assertEqual(len(broken), 2)
        plain_broken = [
            entry
            for entry in broken
            if entry[2] == "gpustack_ctl.models.does_not_exist"
        ]
        self.assertEqual(len(plain_broken), 1)
        src_mod, line, target, symbol, reason = plain_broken[0]
        self.assertEqual(
            (src_mod, line, target, symbol),
            (
                "gpustack_ctl.deploy.synthetic",
                1,
                "gpustack_ctl.models.does_not_exist",
                "",
            ),
        )
        self.assertIn("ModuleNotFoundError", reason)
        from_broken = [entry for entry in broken if entry[3] == "does_not_exist_symbol"]
        self.assertEqual(
            from_broken,
            [
                (
                    "gpustack_ctl.deploy.synthetic",
                    3,
                    "gpustack_ctl.core.redaction",
                    "does_not_exist_symbol",
                    "missing",
                )
            ],
        )

    def test_package_layer_boundaries(self) -> None:
        """Enforce explicit package layer boundaries across src/gpustack_ctl.

        Acyclic module imports are checked by test_no_circular_module_imports.
        This test checks explicit layer boundaries for core, clients, output,
        and lower packages so they do not import commands or cli. Peer domain
        packages such as models and deploy may collaborate as long as the
        module import graph stays acyclic.
        """
        modules = _discover_modules()
        violations: list[tuple[str, str, int, str]] = []
        for src_mod, line, dst_mod, _symbol in _iter_internal_import_edges(modules):
            src_pkg = _package_of(src_mod)
            dst_pkg = _package_of(dst_mod)
            if (
                src_pkg == "core"
                and dst_pkg not in ("core", "__root__")
                and (src_mod, dst_mod) not in ALLOWED_CORE_CROSS_PACKAGE_EDGES
            ):
                violations.append(("core->higher", src_mod, line, dst_mod))
            if src_pkg == "clients" and dst_pkg not in ("core", "clients", "__root__"):
                violations.append(("clients->higher", src_mod, line, dst_mod))
            if (
                src_pkg == "output"
                and dst_pkg not in ("core", "output", "__root__")
                and (src_mod, dst_mod) not in ALLOWED_OUTPUT_CROSS_PACKAGE_EDGES
            ):
                violations.append(("output->higher", src_mod, line, dst_mod))
            if src_pkg in LOWER_PACKAGES and (
                dst_pkg == "commands" or dst_mod == "gpustack_ctl.cli"
            ):
                violations.append(("lower->commands_or_cli", src_mod, line, dst_mod))
            if dst_mod == "gpustack_ctl.cli" and src_mod not in ALLOWED_CLI_IMPORTERS:
                violations.append(("unexpected->cli", src_mod, line, dst_mod))
        self.assertEqual(violations, [])

    def test_no_cross_package_private_symbol_imports(self) -> None:
        modules = _discover_modules()
        violations = _find_cross_package_private_imports(
            _iter_internal_import_edges(modules)
        )
        self.assertEqual(violations, [])

    def test_cross_package_private_module_path_segment_is_detected(self) -> None:
        cross_pkg_tree = ast.parse(
            "from gpustack_ctl.commands._models_files import handle_files\n"
            "import gpustack_ctl.models._private_helper\n"
            "from gpustack_ctl.core.redaction import _private_symbol\n"
            "from gpustack_ctl import __version__\n"
            "import gpustack_ctl.__main__\n",
            filename="<synthetic-cross>",
        )
        violations = _find_cross_package_private_imports_in_tree(
            "gpustack_ctl.deploy.synthetic",
            cross_pkg_tree,
        )
        self.assertEqual(
            violations,
            [
                (
                    "gpustack_ctl.deploy.synthetic",
                    1,
                    "gpustack_ctl.commands._models_files",
                    "handle_files",
                ),
                (
                    "gpustack_ctl.deploy.synthetic",
                    2,
                    "gpustack_ctl.models._private_helper",
                    "",
                ),
                (
                    "gpustack_ctl.deploy.synthetic",
                    3,
                    "gpustack_ctl.core.redaction",
                    "_private_symbol",
                ),
            ],
        )

        intra_pkg_tree = ast.parse(
            "from gpustack_ctl.commands._models_parsers import register_models_parser\n"
            "from ._models_parsers import register_models_parser\n"
            "import gpustack_ctl.commands._models_files\n",
            filename="<synthetic-intra>",
        )
        self.assertEqual(
            _find_cross_package_private_imports_in_tree(
                "gpustack_ctl.commands.models",
                intra_pkg_tree,
            ),
            [],
        )

    def test_canonical_implementations_and_deleted_shims(self) -> None:
        modules = _discover_modules()
        self.assertNotIn("gpustack_ctl.models.log_analysis", modules)
        duplicate_symbols: list[tuple[str, str]] = []
        duplicate_scrub_wrappers: list[tuple[str, str]] = []

        for mod_name, (py_file, _is_pkg) in modules.items():
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            if mod_name == "gpustack_ctl.core.file_input":
                top_names = {
                    node.name
                    for node in tree.body
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
                self.assertNotIn("__getattr__", top_names)
            for node in tree.body:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if (
                    node.name == "_header_value"
                    and mod_name != "gpustack_ctl.core.value_utils"
                ):
                    duplicate_symbols.append((mod_name, node.name))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if (
                    node.name
                    in {
                        "_redact_public_text",
                        "_is_sensitive_label_key",
                        "_is_sensitive_diff_key",
                    }
                    and mod_name != "gpustack_ctl.core.redaction"
                ):
                    duplicate_symbols.append((mod_name, node.name))
                if (
                    node.name == "register_progress_option"
                    and mod_name != "gpustack_ctl.commands._helpers"
                ):
                    duplicate_symbols.append((mod_name, node.name))
                if (
                    mod_name != "gpustack_ctl.core.redaction"
                    and node.name.startswith("_scrub_")
                    and _calls_scrub_log_text_preserving_urls(node)
                ):
                    duplicate_scrub_wrappers.append((mod_name, node.name))

        self.assertEqual(duplicate_symbols, [])
        self.assertEqual(duplicate_scrub_wrappers, [])

    def test_startup_import_hygiene(self) -> None:
        checks = (
            (
                "import gpustack_ctl.cli",
                ("httpx", "jsonschema"),
            ),
            (
                "import gpustack_ctl.output",
                ("httpx", "gpustack_ctl.clients"),
            ),
            (
                "import gpustack_ctl.clients.watch_stream",
                ("httpx", "gpustack_ctl.clients.gpustack_adapter"),
            ),
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC)
        for stmt, forbidden_prefixes in checks:
            with self.subTest(stmt=stmt):
                code = (
                    "import json, sys\n"
                    f"{stmt}\n"
                    f"loaded = sorted(m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in {forbidden_prefixes!r}))\n"
                    "print(json.dumps(loaded))\n"
                )
                proc = subprocess.run(
                    [sys.executable, "-B", "-c", code],
                    cwd=ROOT,
                    env=env,
                    text=True,
                    capture_output=True,
                    check=True,
                )
                self.assertEqual(proc.stdout.strip(), "[]")
