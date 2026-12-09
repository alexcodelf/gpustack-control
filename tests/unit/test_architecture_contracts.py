"""Enforceable AST, layer, dependency, and import-hygiene contracts for gpustack_ctl."""

from __future__ import annotations

import ast
import importlib
import os
import subprocess
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT if (ROOT / "src" / "gpustack_ctl").is_dir() else ROOT / "source"
SRC, PKG = SOURCE_ROOT / "src", SOURCE_ROOT / "src" / "gpustack_ctl"
ALLOWED_CORE_EDGES = frozenset(
    {("gpustack_ctl.core.context", "gpustack_ctl.clients.gpustack_client")}
)
ALLOWED_CLI_IMPORTERS = frozenset(
    f"gpustack_ctl.{m}"
    for m in ("__main__", "commands.capabilities", "commands.completion")
)
LOWER_PACKAGES = frozenset(
    [
        "core",
        "clients",
        "output",
        "resources",
        "models",
        "deploy",
        "inference",
        "runtime",
    ]
)
FORBIDDEN_RUNTIME = frozenset(
    ["gpustack", "pydantic", "yaml", "sqlmodel", "sqlalchemy", "kubernetes"]
)
DELETED_SHIMS = tuple(
    f"gpustack_ctl.{s}"
    for s in [
        "core.urls",
        "core.issues",
        "core.update_summary",
        "core.credential_input",
        "clients.pagination",
        "clients.transport_policy",
        "models.log_analysis",
        "models.log_filter",
        "models.log_follow",
        "resources.backend_dependency",
        "resources.route_identity",
        "output.pretty_config",
        "deploy.change_plan",
        "runtime.rollout_store",
        "inference.trial_measurement",
    ]
)


def _discover_modules() -> dict[str, tuple[Path, bool]]:
    mods = {}
    for py in sorted(PKG.rglob("*.py")):
        parts = list(py.relative_to(SRC).with_suffix("").parts)
        is_pkg = parts[-1] == "__init__"
        mods[".".join(parts[:-1] if is_pkg else parts)] = (py, is_pkg)
    assert mods
    return mods


def _pkg(mod: str) -> str:
    return parts[1] if len(parts := mod.split(".")) > 1 else "__root__"


def _resolve_from(importer: str, *, is_pkg: bool, node: ast.ImportFrom) -> str:
    if node.level > 0:
        base = (importer if is_pkg else importer.rsplit(".", 1)[0]).split(".")
        if node.level > 1:
            base = base[: -(node.level - 1)]
        return ".".join([*base, node.module] if node.module else base)
    return node.module or ""


def _is_internal(name: str) -> bool:
    return name == "gpustack_ctl" or name.startswith("gpustack_ctl.")


def _is_priv(name: str) -> bool:
    return name.startswith("_") and not (
        len(name) > 4 and name.startswith("__") and name.endswith("__")
    )


def _edges(mod: str, tree: ast.AST, *, is_pkg: bool = False, known=()):
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            tgt = _resolve_from(mod, is_pkg=is_pkg, node=n)
            if _is_internal(tgt):
                for a in n.names:
                    sub = f"{tgt}.{a.name}" if a.name != "*" else tgt
                    dst = sub if sub in known else tgt
                    out.append((mod, n.lineno, dst, a.name))
        elif isinstance(n, ast.Import):
            for a in n.names:
                if _is_internal(a.name):
                    out.append((mod, n.lineno, a.name, ""))
    return out


def _unresolved(mod: str, tree: ast.AST, *, is_pkg: bool = False):
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    broken = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            tgt = _resolve_from(mod, is_pkg=is_pkg, node=n)
            if not _is_internal(tgt):
                continue
            try:
                tmod = importlib.import_module(tgt)
            except Exception as exc:
                broken.append((mod, n.lineno, tgt, "*", repr(exc)))
                continue
            for a in n.names:
                if a.name != "*" and not hasattr(tmod, a.name):
                    try:
                        importlib.import_module(f"{tgt}.{a.name}")
                    except Exception:
                        broken.append((mod, n.lineno, tgt, a.name, "missing"))
        elif isinstance(n, ast.Import):
            for a in n.names:
                if _is_internal(a.name):
                    try:
                        importlib.import_module(a.name)
                    except Exception as exc:
                        broken.append((mod, n.lineno, a.name, "", repr(exc)))
    return broken


def _tarjan(nodes: list[str], graph: dict[str, set[str]]) -> list[list[str]]:
    idx, indices, low, stack, on, sccs = [0], {}, {}, [], set(), []

    def sc(v: str) -> None:
        indices[v] = low[v] = idx[0]
        idx[0] += 1
        stack.append(v)
        on.add(v)
        for w in sorted(graph.get(v, ())):
            if w not in indices:
                sc(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], indices[w])
        if low[v] == indices[v]:
            comp = []
            while True:
                on.remove(m := stack.pop())
                comp.append(m)
                if m == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for n in sorted(nodes):
        if n not in indices:
            sc(n)
    return sccs


def test_consolidated_module_count_and_no_circular_imports() -> None:
    mods = _discover_modules()
    assert len(mods) == 80
    graph: dict[str, set[str]] = defaultdict(set)
    for mod, (py, is_pkg) in mods.items():
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for src, _ln, dst, _sym in _edges(mod, tree, is_pkg=is_pkg, known=mods):
            if dst in mods and dst != src:
                graph[src].add(dst)
    assert _tarjan(list(mods), graph) == []


def test_all_internal_imports_resolve_and_unresolved_detected() -> None:
    mods = _discover_modules()
    broken = []
    for m, (py, ip) in mods.items():
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        broken.extend(_unresolved(m, tree, is_pkg=ip))
    assert broken == []
    s = "import gpustack_ctl.models.missing_mod\n"
    s += "from gpustack_ctl.core.redaction import no_sym\n"
    syn_broken = _unresolved("gpustack_ctl.deploy.syn", ast.parse(s))
    assert len(syn_broken) == 2
    assert syn_broken[0][2] == "gpustack_ctl.models.missing_mod"
    assert syn_broken[1][3:] == ("no_sym", "missing")


def test_package_layer_boundaries_and_private_imports() -> None:
    mods = _discover_modules()
    violations, priv_bad = [], []
    for mod, (py, is_pkg) in mods.items():
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for src, ln, dst, sym in _edges(mod, tree, is_pkg=is_pkg, known=mods):
            sp, dp = _pkg(src), _pkg(dst)
            hi = dp not in ("core", "__root__")
            if sp == "core" and hi and (src, dst) not in ALLOWED_CORE_EDGES:
                violations.append(("core->higher", src, ln, dst))
            if sp == "clients" and dp not in ("core", "clients", "__root__"):
                violations.append(("clients->higher", src, ln, dst))
            if sp == "output" and dp not in ("core", "output", "__root__"):
                violations.append(("output->higher", src, ln, dst))
            if sp in LOWER_PACKAGES and (dp == "commands" or dst == "gpustack_ctl.cli"):
                violations.append(("lower->commands_or_cli", src, ln, dst))
            if dst == "gpustack_ctl.cli" and src not in ALLOWED_CLI_IMPORTERS:
                violations.append(("unexpected->cli", src, ln, dst))
            if sp != dp and (_is_priv(sym) or any(_is_priv(s) for s in dst.split("."))):
                priv_bad.append((src, ln, dst, sym))
    assert violations == [] and priv_bad == []


def test_canonical_implementations_and_deleted_shims() -> None:
    mods = _discover_modules()
    for shim in DELETED_SHIMS:
        assert shim not in mods
    dup_syms, bad_rt = [], []
    red_p = {"_redact_public_text", "_is_sensitive_label_key", "_is_sensitive_diff_key"}
    for mod, (py, _ip) in mods.items():
        tree = ast.parse(py.read_text(encoding="utf-8"))
        rel = str(py.relative_to(SOURCE_ROOT))
        if mod == "gpustack_ctl.core.file_input":
            defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
            assert "__getattr__" not in defs
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if n.name == "_header_value" and mod != "gpustack_ctl.core.value_utils":
                    dup_syms.append((mod, n.name))
                if n.name in red_p and mod != "gpustack_ctl.core.redaction":
                    dup_syms.append((mod, n.name))
                if n.name == "register_progress_option" and not mod.endswith(
                    "_helpers"
                ):
                    dup_syms.append((mod, n.name))
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.split(".")[0] in FORBIDDEN_RUNTIME:
                        bad_rt.append((rel, n.lineno, a.name))
            elif (
                isinstance(n, ast.ImportFrom)
                and not n.level
                and (n.module or "").split(".")[0] in FORBIDDEN_RUNTIME
            ):
                bad_rt.append((rel, n.lineno, n.module))
    assert dup_syms == [] and bad_rt == []


def test_distribution_declares_direct_runtime_libraries() -> None:
    proj = tomllib.loads((SOURCE_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    reqs = {
        Requirement(v).name: Requirement(v) for v in proj["project"]["dependencies"]
    }
    assert "gpustack" not in reqs and set(reqs) == {"httpx", "jsonschema", "truststore"}
    for nm, ver in (
        ("httpx", "0.28.1"),
        ("jsonschema", "4.26.0"),
        ("truststore", "0.10.4"),
    ):
        assert ver in reqs[nm].specifier
    dev = {Requirement(v).name for v in proj["dependency-groups"]["dev"]}
    up = {
        Requirement(v).name: Requirement(v)
        for v in proj["dependency-groups"]["upstream"]
    }
    assert "gpustack" not in dev and "2.3.1" in up["gpustack"].specifier


@pytest.mark.parametrize(
    ("stmt", "forbidden"),
    [
        ("import gpustack_ctl.cli", ("httpx", "jsonschema", "gpustack", "kubernetes")),
        ("import gpustack_ctl.output", ("httpx", "gpustack_ctl.clients")),
        (
            "import gpustack_ctl.clients.watch_stream",
            ("httpx", "gpustack_ctl.clients.gpustack_adapter"),
        ),
    ],
)
def test_startup_import_hygiene(stmt: str, forbidden: tuple[str, ...]) -> None:
    env = os.environ | {"PYTHONPATH": str(SRC)}
    chk = f"any(m==p or m.startswith(p+'.') for p in {forbidden!r})"
    code = f"import json,sys\n{stmt}\nprint(json.dumps(sorted(m for m in sys.modules if {chk})))"
    cmd = [sys.executable, "-B", "-c", code]
    proc = subprocess.run(
        cmd, cwd=ROOT, env=env, text=True, capture_output=True, check=True
    )
    assert proc.stdout.strip() == "[]"


def test_cli_context_adapter_and_fleet_status_do_not_import_gpustack_or_kubernetes() -> (
    None
):
    env = {k: v for k, v in os.environ.items() if k != "KUBECONFIG"} | {
        "PYTHONPATH": str(SRC)
    }
    script = (
        "import sys,gpustack_ctl,gpustack_ctl.cli,gpustack_ctl.core.context,"
        "gpustack_ctl.resources.fleet_status as fs\n"
        "from gpustack_ctl.clients.gpustack_adapter import GPUStackAdapter\n"
        "from gpustack_ctl.clients.gpustack_client import build_client\n"
        "from gpustack_ctl.core.config import Settings\n"
        "c = build_client(Settings('https://gpustack.example.com', 'gsk-test'))\n"
        "assert GPUStackAdapter(c).connection_identity()['server_url'] == 'https://gpustack.example.com'\n"
        "c.close()\n"
        "assert fs.resolve_target_version(version_configs={'0.11.0': {}}, default_version='0.11.0', is_built_in=True) == '0.11.0'\n"
        "assert [m for m in sys.modules if m == 'gpustack' or m.startswith(('gpustack.', 'kubernetes.')) or m == 'kubernetes'] == []\n"
    )
    cmd = [sys.executable, "-B", "-c", script]
    proc = subprocess.run(
        cmd, cwd=ROOT, env=env, text=True, capture_output=True, check=False
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
