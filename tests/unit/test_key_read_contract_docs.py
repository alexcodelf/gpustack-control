from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "name",
    ["contracts/cli-command-contract.md", "contracts/cli-command-contract.zh-CN.md"],
)
def test_bilingual_contract_records_lifecycle_and_read_boundaries(name):
    text = (ROOT / "docs" / name).read_text()
    for token in (
        "cleanup.request_outcome",
        "cleanup.verification.resource",
        "cleanup.succeeded=true",
        "cleanup_required=true",
        "observation.status=unverified",
        "--read-timeout SECONDS",
        "api-keys",
        "route-targets",
        "workers",
        "gpu-devices",
        "complete=false",
        "POSIX",
        "meta.version",
        "schema_version=1",
        "minor",
        "patch",
        "major",
    ):
        assert token in text


@pytest.mark.parametrize(
    ("name", "heading"),
    [
        ("contracts/cli-command-contract.md", "## Read cost and deadlines"),
        ("contracts/cli-command-contract.zh-CN.md", "## 读取成本与总时限"),
    ],
)
def test_read_budget_section_names_all_supported_queries(name, heading):
    text = (ROOT / "docs" / name).read_text()
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    for group in (
        "api-keys",
        "route-targets",
        "workers",
        "gpu-devices",
        "routes",
        "clusters",
    ):
        assert f"`{group}`" in section
    assert "`list/get`" in section
    assert "`routes policy get`" in section


def test_skill_does_not_authorize_replaying_uncertain_cleanup():
    text = (ROOT / "skills/gpustack-model-ops/references/execution.md").read_text()
    assert "cleanup.succeeded == null" in text
    assert "do not automatically delete, recreate or retry an unknown write" in text
    assert "tell the user to delete `api_key_id` before retrying" not in text


@pytest.mark.parametrize(
    "name", ["specs/gpustack-cli-mvp-spec.md", "specs/gpustack-cli-mvp-spec.zh-CN.md"]
)
def test_spec_links_to_command_contract(name):
    text = (ROOT / "docs" / name).read_text()
    assert "cli-command-contract" in text
