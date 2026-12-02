"""Candidate identity and delivery checks without a real GPUStack environment."""

from __future__ import annotations

import runpy
import tomllib
import zipfile
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from gpustack_ctl.resources.capability_management import discover_capabilities
from tests.unit.test_approved_release_contract import key_document
from tests.unit.test_capabilities import CapabilityClient

ROOT = Path(__file__).resolve().parents[2]
verify_runtime = runpy.run_path(str(ROOT / "scripts/verify_wheel_install.py"))[
    "verify_runtime"
]


@pytest.fixture
def candidate(tmp_path):
    source = tmp_path / "source"
    installed = tmp_path / "installed"
    files = {
        "gpustack_ctl/__init__.py": b"__version__ = '0.1.0'\n",
    }
    wheel = tmp_path / "candidate.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
            for root in (source, installed):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
    return wheel, source, installed


def test_install_verifier_requires_matching_source_and_installed_bytes(candidate):
    assert verify_runtime(*candidate) == 1


@pytest.mark.parametrize("root_index", [1, 2])
@pytest.mark.parametrize("change", ["missing", "changed", "extra"])
def test_install_verifier_rejects_missing_changed_or_stale_runtime(
    candidate, root_index, change
):
    path = candidate[root_index] / "gpustack_ctl/__init__.py"
    if change == "missing":
        path.unlink()
    elif change == "changed":
        path.write_text("__version__ = 'different'\n")
    else:
        path.with_name("stale.py").write_text("pass\n")
    with pytest.raises(ValueError):
        verify_runtime(*candidate)


def test_install_verifier_rejects_unsafe_wheel_runtime_path(candidate):
    with zipfile.ZipFile(candidate[0], "a") as archive:
        archive.writestr("gpustack_ctl/../unexpected.py", "pass\n")
    with pytest.raises(ValueError, match="unsafe"):
        verify_runtime(*candidate)


@pytest.mark.parametrize(
    "extra_path",
    ["gpustack_control/__init__.py", "gpustack_skills/__init__.py", "leftover.py"],
)
def test_install_verifier_rejects_unexpected_wheel_packages(candidate, extra_path):
    with zipfile.ZipFile(candidate[0], "a") as archive:
        archive.writestr(extra_path, "pass\n")
    with pytest.raises(ValueError, match="unexpected runtime"):
        verify_runtime(*candidate)


def test_install_verifier_rejects_empty_runtime(candidate):
    with zipfile.ZipFile(candidate[0], "w") as archive:
        archive.writestr("METADATA", "Name: unrelated\n")
    with pytest.raises(ValueError, match="no runtime"):
        verify_runtime(*candidate)


def test_install_verifier_checks_exact_declared_runtime_dependencies():
    verifier = runpy.run_path(str(ROOT / "scripts/verify_wheel_install.py"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    declared = {
        Requirement(value).name.replace("-", "_") for value in project["dependencies"]
    }
    checked = verifier["RUNTIME_DEPENDENCIES"]
    assert verifier["PACKAGES"] == ("gpustack_ctl",)
    assert set(checked) == declared
    assert "gpustack" not in checked
    assert "pydantic" not in checked


def test_constraints_mvp_pins_only_declared_runtime_dependencies():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    declared = {
        Requirement(value).name: Requirement(value).specifier
        for value in project["dependencies"]
    }
    constraints = {}
    for line in (ROOT / "constraints/mvp.txt").read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        req = Requirement(stripped)
        constraints[req.name] = req
    assert constraints.keys() == declared.keys()
    assert "gpustack" not in constraints
    assert "pydantic" not in constraints
    for name, req in constraints.items():
        pins = [spec.version for spec in req.specifier if spec.operator == "=="]
        assert len(pins) == 1
        assert pins[0] in declared[name]


def test_lockfile_direct_dependencies_match_package_metadata():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked = next(p for p in lock["package"] if p["name"] == project["name"])
    declared = {str(Requirement(value)) for value in project["dependencies"]}
    requirements = {
        str(Requirement(row["name"] + row.get("specifier", "")))
        for row in locked["metadata"]["requires-dist"]
    }
    assert declared == requirements
    assert SpecifierSet(lock["requires-python"]) == SpecifierSet(
        project["requires-python"]
    )


def test_package_metadata_describes_the_pinned_sdk_installation_range():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = pyproject["project"]
    supported = SpecifierSet(project["requires-python"])
    assert project["requires-python"] == ">=3.11"
    for version in ("3.11", "3.12", "3.13", "3.14"):
        assert version in supported
        assert f"Programming Language :: Python :: {version}" in project["classifiers"]
    assert "3.10" not in supported
    upstream = [
        Requirement(value) for value in pyproject["dependency-groups"]["upstream"]
    ]
    gpustack_req = next(req for req in upstream if req.name == "gpustack")
    assert str(gpustack_req.specifier) == "==2.3.1"
    assert gpustack_req.marker is not None
    assert gpustack_req.marker.evaluate({"python_version": "3.11"}) is True
    assert gpustack_req.marker.evaluate({"python_version": "3.12"}) is True
    assert gpustack_req.marker.evaluate({"python_version": "3.13"}) is False
    assert gpustack_req.marker.evaluate({"python_version": "3.14"}) is False
    assert project["readme"] == "README.md"
    assert (ROOT / project["readme"]).is_file()
    assert project["urls"]["Repository"].startswith("https://github.com/")
    assert project["urls"]["Issues"] == project["urls"]["Repository"] + "/issues"


def test_ci_checks_lock_and_exercises_a_clean_installed_candidate():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    for required in (
        "uv lock --check",
        "uv sync --locked --only-dev --no-install-project",
        "uv sync --locked --group upstream",
        "uv run --locked --group upstream",
        "pure-python-runtime:",
        'python-version: "3.13"',
        "uv sync --locked --no-dev",
        "uv sync --locked --group dev",
        "gpustackctl capabilities --local --no-input --output json",
        "gpustack-pure-3.13",
        "GPUSTACK_TEST_CLI_BIN=",
        "scripts/verify_wheel_install.py",
        "--report",
        "test_approved_release_contract.py",
        "test_key_lifecycle_verification.py",
        "test_strict_key_contract_cli.py",
        "test_model_evaluation_boundaries_cli.py",
        "test_cli_runtime_diagnostics.py",
        "test_read_deadline_cleanup.py",
        "deadline-platforms:",
        "os: [ubuntu-latest, macos-latest]",
        "test_readiness_route_identity_cli.py",
        "test_verified_creation_cli.py",
        "test_native_target_denials_cli.py",
        "gpustack-source-",
        "--junitxml=",
        # The local default deselects slow tests; CI must still run them all.
        '-m ""',
    ):
        assert required in workflow
    pure_section = workflow.split("pure-python-runtime:", 1)[1].split(
        "\n  deadline-platforms:", 1
    )[0]
    assert "--group upstream" not in pure_section
    assert "- run: uv sync\n" not in workflow
    assert "tests/unit/test_readiness_route_identity.py" not in workflow


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "docs/contracts/cli-command-contract.md",
        "docs/contracts/cli-command-contract.zh-CN.md",
        "docs/specs/gpustack-cli-mvp-spec.md",
        "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
        "skills/gpustack-model-ops/SKILL.md",
        "skills/gpustack-model-ops/references/deployment.md",
    ],
)
def test_active_docs_do_not_reintroduce_the_retired_all_json_default(path):
    text = (ROOT / path).read_text()
    assert "--output json" in text
    for retired in (
        "JSON is the default even on a TTY",
        "JSON is the default for every command",
        "JSON is the default response format for every command",
        "All commands default to JSON",
        "Every command returns one JSON document by default",
        "终端和管道中都默认输出 JSON",
        "终端与管道中都默认输出 JSON",
    ):
        assert retired not in text


@pytest.mark.parametrize("canonical_get", [False, True])
def test_key_capability_can_observe_an_explicit_legacy_create_contract(canonical_get):
    document = key_document()
    canonical = document["paths"].pop("/v2/api-keys")
    document["paths"]["/api-keys"] = canonical
    if canonical_get:
        document["paths"]["/v2/api-keys"] = {"get": {}}
    result = discover_capabilities(CapabilityClient(openapi=document))
    capability = result["environment"]["capabilities"]["server"]["scoped_key"]
    assert capability["status"] == "supported"
    assert capability["evidence"][0]["details"]["path"] == "/api-keys"
    assert result["write_probe"]["performed"] is False


def test_unreadable_canonical_create_schema_does_not_choose_a_different_contract():
    document = key_document()
    document["paths"]["/api-keys"] = document["paths"]["/v2/api-keys"]
    document["paths"]["/v2/api-keys"] = {"post": None}
    result = discover_capabilities(CapabilityClient(openapi=document))
    capability = result["environment"]["capabilities"]["server"]["scoped_key"]
    assert capability["status"] == "unknown"
