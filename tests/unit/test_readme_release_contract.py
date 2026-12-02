"""Keep the public release entry consistent with the first deployment contract."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
_FENCED_CODE_RE = re.compile(r"```.*?```", flags=re.S)
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\(([^\s)]+)(?:\s+\"[^\"]*\")?\)")


def _markdown_documents() -> list[Path]:
    paths = [
        ROOT / name
        for name in (
            "AGENTS.md",
            "CONTEXT.md",
            "README.md",
            "README.zh-CN.md",
            "CHANGELOG.md",
            "CONTRIBUTING.md",
            "SECURITY.md",
        )
    ]
    paths.extend(sorted((ROOT / "docs").rglob("*.md")))
    paths.extend(sorted((ROOT / "skills").rglob("*.md")))
    return paths


def readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def read_rel(relpath: str) -> str:
    return (ROOT / relpath).read_text(encoding="utf-8")


def test_readme_does_not_publish_conflicting_plan_versions():
    versions = []
    for relpath in (
        "README.md",
        "README.zh-CN.md",
        "docs/specs/gpustack-cli-mvp-spec.md",
        "skills/gpustack-model-ops/references/deployment.md",
    ):
        versions.extend(
            re.findall(
                r"plan_version\s*[:=]\s*(\d+)|version\s+(\d+)\s+plans",
                read_rel(relpath),
            )
        )
    assert versions
    assert {left or right for left, right in versions} == {"1"}


def test_current_deployment_sections_do_not_promise_retired_route_mutation():
    for relpath in (
        "README.md",
        "README.zh-CN.md",
        "docs/guides/model-ops-guide.md",
        "skills/gpustack-model-ops/references/deployment.md",
    ):
        assert "route_mutation" not in read_rel(relpath)
    deployment_ref = read_rel("skills/gpustack-model-ops/references/deployment.md")
    mvp_spec = read_rel("docs/specs/gpustack-cli-mvp-spec.md")
    assert "verification.configuration" in deployment_ref
    assert "deployment_configuration_unverified" in deployment_ref
    assert "verification.configuration" in mvp_spec
    assert "deployment_configuration_unverified" in mvp_spec


def test_release_entry_uses_distributable_evidence_links():
    for relpath in (
        "README.md",
        "README.zh-CN.md",
        "docs/README.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
    ):
        destinations = re.findall(r"\]\(([^)]+)\)", read_rel(relpath))
        assert not [
            path
            for path in destinations
            if path.removeprefix("./").startswith(".scratch/")
        ], relpath
        doc_dir = (ROOT / relpath).parent
        for path in destinations:
            if "://" in path or path.startswith("#"):
                continue
            target = (doc_dir / unquote(path.split("#", 1)[0])).resolve()
            assert target.exists(), (relpath, path)
    docs_index = read_rel("docs/README.md")
    assert "release/mvp-release-checklist.md" in docs_index


def test_docs_do_not_link_to_scratch_paths():
    for doc_path in sorted((ROOT / "docs").rglob("*.md")):
        destinations = re.findall(
            r"\]\(([^)]+)\)", doc_path.read_text(encoding="utf-8")
        )
        for target in destinations:
            if "://" in target or target.startswith("#"):
                continue
            normalized = target.split("#", 1)[0].lstrip("./")
            while normalized.startswith("../"):
                normalized = normalized[3:]
            assert not normalized.startswith(".scratch/"), (
                doc_path.relative_to(ROOT),
                target,
            )


def test_markdown_documents_have_no_broken_local_links():
    broken = []
    for doc_path in _markdown_documents():
        text = _FENCED_CODE_RE.sub("", doc_path.read_text(encoding="utf-8"))
        for target in _MARKDOWN_LINK_RE.findall(text):
            if urlsplit(target).scheme or target.startswith(("//", "#")):
                continue
            relative = unquote(target.split("#", 1)[0])
            if not relative:
                continue
            resolved = (doc_path.parent / relative).resolve()
            if not resolved.exists():
                broken.append((doc_path.relative_to(ROOT).as_posix(), target))
    assert broken == []


def test_release_scope_does_not_certify_every_available_command():
    text = readme()
    assert "docs/contracts/upstream-support-matrix.md" in text
    matrix = read_rel("docs/contracts/upstream-support-matrix.md")
    validation = read_rel("docs/release/validation.md")
    assert "The first release does not certify" in matrix
    assert "full gpustack feature parity" in matrix.lower()
    assert "ownership" in validation.lower()


def test_status_links_the_recorded_candidate_without_replacing_history():
    docs_index = read_rel("docs/README.md")
    changelog = read_rel("CHANGELOG.md")
    assert "release/validation.md" in docs_index
    assert "release/mvp-release-checklist.md" in docs_index
    assert "docs/release/validation.md" in changelog
    validation = read_rel("docs/release/validation.md")
    checklist = read_rel("docs/release/mvp-release-checklist.md")
    assert "historical evidence, not a pass for the current build" in validation
    assert "2026-09-22 acceptance" in checklist
    assert "validation.md" in checklist


def test_documented_complete_test_command_uses_pytest_collection():
    contributing = read_rel("CONTRIBUTING.md")
    assert re.search(r"pytest tests/unit -m ''", contributing)
    assert "unittest discover" not in contributing
    assert "unittest discover" not in readme()


def test_standalone_evaluation_is_not_also_listed_as_unimplemented():
    guide = read_rel("docs/guides/model-ops-guide.md")
    matrix = read_rel("docs/contracts/upstream-support-matrix.md")
    assert "deploy evaluate" in guide
    assert "deploy evaluate --body-file" in matrix
    assert (
        "Model-provider/evaluation and GPU-instance management remain outside"
        not in readme()
    )


def test_local_path_planning_does_not_require_client_metadata():
    for relpath in (
        "README.md",
        "docs/specs/gpustack-cli-mvp-spec.md",
        "skills/gpustack-model-ops/references/deployment.md",
    ):
        assert "control machine, GPUStack server, and GPUStack workers" not in read_rel(
            relpath
        )
    assert (
        "Controller-local file visibility and aggregate VRAM no longer decide compatibility."
        in read_rel("docs/specs/gpustack-cli-mvp-spec.md")
    )


def test_oss_entry_docs_and_community_files_exist():
    for required in (
        "CONTRIBUTING.md",
        "SECURITY.md",
        "CHANGELOG.md",
        "docs/README.md",
        ".github/ISSUE_TEMPLATE/bug_report.yml",
        ".github/ISSUE_TEMPLATE/feature_request.yml",
    ):
        assert (ROOT / required).is_file(), required
    for relpath in ("README.md", "README.zh-CN.md"):
        content = read_rel(relpath)
        lines = content.splitlines()
        assert len(lines) <= 100, (relpath, len(lines))
        assert "actions/workflows/ci.yml/badge.svg" in content, relpath
        assert "img.shields.io/badge/License-MIT" in content, relpath
        assert "img.shields.io/badge/python-3.11" in content, relpath
        assert "uv tool install" in content, relpath
        assert "--output json" in content, relpath
        assert "deploy plan" in content, relpath
        assert "deploy apply" in content, relpath
        assert "CONTRIBUTING.md" in content, relpath
        assert "SECURITY.md" in content, relpath
        assert "CHANGELOG.md" in content, relpath


def test_docs_have_no_dangling_github_commit_or_missing_file_links():
    history = (ROOT / "docs/history/history.md").read_text(encoding="utf-8")
    assert not re.search(r"(?m)^[0-9a-f]{40}$", history)
    for path in _markdown_documents():
        text = path.read_text(encoding="utf-8")
        stale = re.findall(
            r"https://github\.com/alexcodelf/gpustack-control/(?:blob|tree|commit)/[0-9a-f]{7,40}\b",
            text,
        )
        assert not stale, (path.relative_to(ROOT), stale)
        for target in re.findall(
            r"https://github\.com/alexcodelf/gpustack-control/(?:blob|tree)/main/([^\s)#]+)",
            text,
        ):
            assert (ROOT / target).exists(), (path.relative_to(ROOT), target)
