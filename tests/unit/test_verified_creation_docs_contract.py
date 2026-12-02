"""Keep the creation handoff and compatibility boundaries in shipped guidance."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("suffix", ["", ".zh-CN"])
def test_command_contract_retains_creation_and_route_scope(suffix):
    text = (ROOT / f"docs/contracts/cli-command-contract{suffix}.md").read_text()
    for token in (
        "routes create",
        "--result-file PATH",
        "write_observation_failed",
        "request_outcome=succeeded",
        "phase=preflight",
        "request_outcome=not_sent",
        "observation.status=not_requested",
        "write_outcome_unknown",
        "route-targets set-fallback",
    ):
        assert token in text


@pytest.mark.parametrize(
    "path",
    [
        "docs/specs/gpustack-cli-mvp-spec.md",
        "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
        "skills/gpustack-model-ops/references/cli-commands.md",
    ],
)
def test_capability_guidance_separates_restrictions_and_certification(path):
    text = (ROOT / path).read_text()
    for token in (
        "data.environment.capabilities.cli.api_surface",
        "execution_restrictions",
        "release_certification",
        "not_assessed_by_capabilities",
    ):
        assert token in text


def test_skill_preserves_uncertain_creation_handoff():
    text = (ROOT / "skills/gpustack-model-ops/references/maintenance.md").read_text()
    for token in (
        "--result-file PATH",
        "name matches are candidates",
        "complete route target set",
        "not an atomic lock",
        "complete-looking file after forced termination",
    ):
        assert token in text


def test_field_policy_separates_patch_and_restoration():
    text = (ROOT / "docs/contracts/reviewed-default-field-compatibility.md").read_text()
    for token in (
        "native_anthropic_api",
        "roles",
        "disaggregation",
        "gather",
        "Ordinary `models update` generic patches",
        "Missing",
        "not a clean-build or live-Server",
    ):
        assert token.lower() in text.lower()
