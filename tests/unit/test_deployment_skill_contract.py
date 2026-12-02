"""Published Skill pointers must match the first deployment plan contract."""

import re
from dataclasses import fields
from pathlib import Path

import pytest

from gpustack_ctl.deploy.planner.base import DeploymentPlan

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / "skills/gpustack-model-ops"


@pytest.mark.parametrize(
    "filename",
    [
        "references/execution.md",
        "docs/guides/model-ops-guide.md",
        "references/deployment.md",
    ],
)
def test_plan_output_pointers_exist_in_current_contract(filename):
    text = ((ROOT if filename.startswith("docs/") else SKILLS) / filename).read_text()
    if filename == "references/execution.md":
        section = next(
            line for line in text.splitlines() if line.startswith("| `deploy plan` |")
        )
    elif filename == "docs/guides/model-ops-guide.md":
        section = text.split("## Safe Deployment Workflow", 1)[1].split("\n## ", 1)[0]
    else:
        section = text.split("## 4. Ask Server before choosing parameters", 1)[1].split(
            "\n## ", 1
        )[0]
    pointers = set(re.findall(r"\bdata\.([a-z_]+)", section))
    assert pointers
    assert pointers <= {field.name for field in fields(DeploymentPlan)}, pointers


def test_active_deployment_advice_does_not_reference_retired_results():
    text = (SKILLS / "SKILL.md").read_text()
    assert "data.risk.grade" not in text
    assert "data.route_mutation" not in text
    assert "Version 4" not in text
    assert "--resource-fluctuation-apply" not in text
    stops = text.split("## Stop Conditions", 1)[1].split("\n## ", 1)[0]
    assert 'warnings[*].code == "local_path_' not in stops


def test_index_does_not_authorize_response_driven_write_fallback():
    text = (
        (ROOT / "docs/guides/model-ops-guide.md")
        .read_text()
        .split("## Historical Stage Evidence", 1)[0]
    )
    assert "after a versioned 404" not in text
    assert "updating the owning route target set" not in text
    assert "server-integration-contract.md" in text


def test_saved_plan_apply_example_requires_confirmation():
    text = (
        (ROOT / "docs/guides/model-ops-guide.md")
        .read_text()
        .split("## Safe Deployment Workflow", 1)[1]
        .split("\n## ", 1)[0]
    )
    examples = [
        line
        for line in text.splitlines()
        if "gpustackctl deploy apply --plan-file" in line
    ]
    assert examples
    assert all("--confirm" in line for line in examples)


@pytest.mark.parametrize("language", ["", ".zh-CN"])
def test_delivery_documents_point_to_native_handoff_and_operator_tasks(language):
    text = (ROOT / f"docs/release/mvp-release-checklist{language}.md").read_text()
    assert ".plan.json" in text and ".apply-result.json" in text
    assert "tuning-agent-evaluation.md" in text
    assert "truststore" in text and "POSIX" in text
    tasks = (ROOT / "docs/release/tuning-agent-evaluation.md").read_text()
    assert all(f"### {case}" in tasks for case in ("D1", "D2", "D3"))
    assert "not_run" in tasks
