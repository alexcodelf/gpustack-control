"""A copied Skill must work without its source checkout or sibling packs."""

import re
import runpy
import shlex
import shutil
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills/gpustack-model-ops"
VERIFY_SKILLS_SCRIPT = (
    ROOT / "scripts/verify_skills.py"
    if (ROOT / "scripts/verify_skills.py").is_file()
    else ROOT / "tools/verify_skills.py"
)
validator = runpy.run_path(str(VERIFY_SKILLS_SCRIPT))
verify_skill = validator["verify_skill"]


@pytest.mark.parametrize(
    "directory",
    [".agents/skills", ".claude/skills", ".cursor/skills", ".gemini/config/skills"],
)
def test_copy_has_local_reference_closure_and_stable_identity(tmp_path, directory):
    copied = tmp_path / directory / "gpustack-model-ops"
    shutil.copytree(SKILL, copied)
    original = verify_skill(SKILL)
    installed = verify_skill(copied)
    assert installed["sha256"] == original["sha256"]
    assert installed["files"] == original["files"]
    assert installed["external_validation"] == "not_run"
    assert "SKILL.md" in installed["files"]


def test_only_one_canonical_skill_is_discoverable():
    import json

    assert not (ROOT / "SKILL.md").exists()
    assert not (ROOT / "skills.md").exists()
    manifest = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())
    assert manifest["name"] == "gpustack-model-ops"
    assert manifest["skills"] == "./skills/"
    marketplace = json.loads((ROOT / ".claude-plugin/marketplace.json").read_text())
    assert marketplace["name"] == "gpustack-control"
    assert (
        marketplace["owner"]["email"] == "85595852+alexcodelf@users.noreply.github.com"
    )
    plugins = marketplace["plugins"]
    assert isinstance(plugins, list) and len(plugins) == 1
    assert plugins[0]["name"] == "gpustack-model-ops"
    assert plugins[0]["source"] == "./"
    assert sorted((ROOT / "skills").glob("*/SKILL.md")) == [SKILL / "SKILL.md"]
    assert list(SKILL.rglob("SKILL.md")) == [SKILL / "SKILL.md"]
    description = (
        (SKILL / "SKILL.md").read_text().split("description:", 1)[1].split("\n", 1)[0]
    )
    assert 0 < len(description) <= 1024
    assert "GPUStack" in description and "gpustackctl" in description


def test_installer_examples_select_the_canonical_skill_not_the_root_pointer():
    documents = (
        ROOT / "README.md",
        ROOT / "README.zh-CN.md",
        ROOT / "docs/guides/quickstart.md",
        ROOT / "docs/guides/quickstart.zh-CN.md",
        SKILL / "references/installation.md",
    )
    for document in documents:
        commands = re.findall(
            r"^npx skills(?:@\S+)? add .+$", document.read_text(), re.M
        )
        assert commands, document
        for command in commands:
            arguments = shlex.split(command)
            source = arguments[3]
            if source.startswith("https://"):
                parsed = urlsplit(source)
                assert parsed.netloc == "github.com", (document, command)
                assert parsed.path in (
                    "/alexcodelf/gpustack-control",
                    "/alexcodelf/gpustack-control/tree/main/skills/gpustack-model-ops",
                ), (document, command)
            else:
                assert source in (
                    "alexcodelf/gpustack-control",
                    ".",
                    "./skills/gpustack-model-ops",
                ), (document, command)
            if "--skill" in arguments:
                assert (
                    arguments[arguments.index("--skill") + 1] == "gpustack-model-ops"
                ), (document, command)
    for readme_path in (ROOT / "README.md", ROOT / "README.zh-CN.md"):
        readme_commands = re.findall(
            r"^npx skills(?:@\S+)? add .+$", readme_path.read_text(), re.M
        )
        assert readme_commands[0] == "npx skills add alexcodelf/gpustack-control", (
            readme_path,
            readme_commands,
        )


def test_copied_resources_are_reachable_without_old_skill_dependencies(tmp_path):
    copied = tmp_path / "gpustack-model-ops"
    shutil.copytree(SKILL, copied)
    manifest = verify_skill(copied)
    pending = [copied / "SKILL.md"]
    visited = set()
    while pending:
        path = pending.pop().resolve()
        if path in visited:
            continue
        visited.add(path)
        for match in validator["LINK"].finditer(path.read_text()):
            target = match[1]
            if urlsplit(target).scheme or target.startswith("//"):
                continue
            relative = unquote(target.split("#", 1)[0])
            if relative:
                pending.append(path.parent / relative)
    assert {path.relative_to(copied).as_posix() for path in visited} == set(
        manifest["files"]
    )
    assert not any(
        f"/skills/{name}/" in target
        for target in manifest["external_references"]
        for name in ("gpustack-control", "gpustack-deploy", "gpustack-api")
    )


def test_entry_routes_to_short_tasks_and_keeps_shared_stop_rules():
    text = (SKILL / "SKILL.md").read_text()
    assert len(text) < 9000
    assert len((SKILL / "references/tuning.md").read_text()) < 16000
    for reference in (
        "references/installation.md",
        "references/cli-commands.md",
        "references/api-boundary.md",
        "references/execution.md",
        "references/hardware-and-network.md",
        "references/deployment.md",
        "references/models-and-logs.md",
        "references/access.md",
        "references/maintenance.md",
        "references/tuning.md",
        "references/engines.md",
        "references/live-validation.md",
        "assets/deployment-record.md",
        "assets/candidate-record.md",
        "assets/handoff-record.md",
    ):
        assert f"]({reference})" in text
    for invariant in (
        "--no-input --output json",
        "write_outcome_unknown",
        "meta.follow_up",
        "cleanup_required=true",
        'scope=["inference"]',
        "cumulative hard budget",
        "## Stop Conditions",
        "## Hard Rules",
        "not_run",
    ):
        assert invariant in text
    protocol = (SKILL / "references/tuning.md").read_text()
    assert "SGLang runtime verification is not implemented" in protocol
    assert "candidate_verification=preflight_observed" in protocol
    assert "journal_persistence=unknown" in protocol


def test_skill_uses_bounded_single_hop_english_layout():
    manifest = verify_skill(SKILL)
    assert manifest["max_hop_depth"] <= 2
    assert manifest["max_hop_depth"] == 1
    assert len(manifest["files"]) == 16
    for rel in manifest["files"]:
        content = (SKILL / rel).read_text(encoding="utf-8")
        assert not re.search(r"[\u4e00-\u9fff]", content), rel
        assert not re.search(
            r"https://github\.com/alexcodelf/gpustack-control/(?:blob|tree)/[^\s)]+/docs/",
            content,
        ), rel
        assert len(content) < 25000, rel


@pytest.mark.parametrize("reference", ["missing.md", "../outside.md"])
def test_validator_rejects_unresolved_local_reference(tmp_path, reference):
    skill = tmp_path / "fixture"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        f"---\nname: fixture\ndescription: fixture\n---\n[rule]({reference})\n"
    )
    with pytest.raises(ValueError, match="Unresolved local Skill reference"):
        verify_skill(skill)


@pytest.mark.parametrize(
    "frontmatter,error",
    [
        ("name: Wrong\ndescription: fixture", "lowercase"),
        ("name: fixture-name\ndescription: fixture", "match its directory"),
        ("name: fixture\ndescription: fixture\ndescription: duplicate", "exactly one"),
        ("name: fixture\ndescription: " + "x" * 1025, "at most 1024"),
    ],
)
def test_validator_rejects_nonportable_skill_metadata(tmp_path, frontmatter, error):
    skill = tmp_path / "fixture"
    skill.mkdir()
    (skill / "SKILL.md").write_text(f"---\n{frontmatter}\n---\n")
    with pytest.raises(ValueError, match=error):
        verify_skill(skill)


def test_tuning_reference_cites_primary_sources():
    text = (SKILL / "references/tuning.md").read_text()
    assert "[engines.md](engines.md)" in text
    sources = (SKILL / "references/engines.md").read_text()
    for required in (
        "docs/performance-lab/",
        "docs.vllm.ai",
        "docs.sglang.io",
        "configuration/optimization",
        "hyperparameter_tuning",
        "ascend_mindie",
        "MINDIE_ASYNC_SCHEDULING_ENABLE",
        "maxPrefillBatchSize",
        "local optimum",
        "not as values to apply",
        "measured once",
    ):
        assert required in sources
    assert (
        "docs/performance-lab/"
        in (SKILL / "references/hardware-and-network.md").read_text()
    )


@pytest.mark.parametrize(
    "asset", ["candidate-record.md", "handoff-record.md", "deployment-record.md"]
)
def test_record_assets_participate_in_copied_skill_identity(tmp_path, asset):
    copied = tmp_path / "gpustack-model-ops"
    shutil.copytree(SKILL, copied)
    before = verify_skill(copied)
    path = copied / "assets" / asset
    path.write_text(path.read_text() + "\nChanged record template.\n")
    after = verify_skill(copied)
    key = f"assets/{asset}"
    assert before["files"][key] != after["files"][key]
    assert before["sha256"] != after["sha256"]
    assert before["files"]["SKILL.md"] == after["files"]["SKILL.md"]


def test_installation_docs_align_host_skill_directories_and_verifier_paths():
    installation = (SKILL / "references/installation.md").read_text(encoding="utf-8")
    assert "~/.gemini/config/skills/gpustack-model-ops/" in installation
    assert "~/.gemini/antigravity/skills/" not in installation
    assert ".agents/skills/gpustack-model-ops/" in installation
    assert 'external_validation="not_run"' in installation

    for readme_path in (ROOT / "README.md", ROOT / "README.zh-CN.md"):
        readme = readme_path.read_text(encoding="utf-8")
        readme_commands = re.findall(r"^npx skills(?:@\S+)? add .+$", readme, re.M)
        assert readme_commands == ["npx skills add alexcodelf/gpustack-control"], (
            readme_path,
            readme_commands,
        )
        assert "/plugin marketplace add alexcodelf/gpustack-control" in readme
        assert "/plugin install gpustack-model-ops@gpustack-control" in readme
