"""The cross-hardware deployment Skill keeps process rules and hardware facts separate."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "skills/gpustack-model-ops"
TEXT = (SKILL / "references/hardware-and-network.md").read_text()
DEPLOYMENT = (SKILL / "references/deployment.md").read_text()
MODELS = (SKILL / "references/models-and-logs.md").read_text()
TUNING = (SKILL / "references/tuning.md").read_text()
RECORD = (SKILL / "assets/deployment-record.md").read_text()


def _section(text: str, heading: str) -> str:
    body = text.split(heading, 1)[1]
    return body.split("\n## ", 1)[0]


def test_skill_declares_its_scope_and_cross_hardware_premise():
    assert (
        (SKILL / "SKILL.md").read_text().startswith("---\nname: gpustack-model-ops\n")
    )
    assert "GPU, NPU, CPU, or multi-worker" in TEXT
    assert "not already proven in this environment" in TEXT
    assert "Do not start from a copied parameter set." in TEXT
    assert "gpustackctl -> GPUStack" in TEXT


def test_flow_keeps_server_assessment_before_creation_and_layers_verification():
    planning_order = [
        "## 2. Observe hardware, backend, and inventory",
        "## 3. Select a source and an exact weight revision",
        "## 4. Ask Server before choosing parameters",
        "## 5. Review Server results, then apply",
        "## 6. Readiness wait and failure diagnosis",
    ]
    positions = [DEPLOYMENT.index(item) for item in planning_order]
    assert positions == sorted(positions)
    assert (
        TUNING.index("| Plan candidate |")
        < TUNING.index("| Apply |")
        < TUNING.index("| Verify candidate |")
    )
    assert (
        "Deployment workflow order is `deploy plan -> deploy apply --confirm --wait`, "
        "followed by separately authorized `access create` and `models smoke`." in TEXT
    )
    for reference in (
        "deployment.md",
        "models-and-logs.md",
        "tuning.md",
        "../assets/deployment-record.md",
    ):
        assert f"]({reference})" in TEXT
    for invariant in (
        'data.status == "ready"',
        "empty `data.blockers`",
        "write_outcome_unknown",
        "Configuration match does not prove runtime behavior.",
        "Never use the management key as the inference key.",
    ):
        assert invariant in TEXT


def test_generic_guidance_does_not_publish_hardware_specific_defaults():
    forbidden = (
        "--gpu-memory-utilization=0.9",
        "--tensor-parallel-size=8",
        "--enable-expert-parallel",
        "--max-model-len=131072",
        "v0.30.0rc1",
    )
    for value in forbidden:
        assert value not in TEXT
    assert "one Ascend 910B3 machine" in TEXT
    assert "not defaults for other accelerators" in TEXT


@pytest.mark.parametrize(
    "cause",
    [
        "model_files_downloading",
        "runner_image_pull_failed",
        "runtime_bind_address_unavailable",
        "distributed_store_unreachable",
        "runtime_label_invalid",
        "runtime_readiness_not_reported",
        "scheduler_no_suitable_workers",
        "runtime_configuration_mismatched",
        "runtime_configuration_unknown",
    ],
)
def test_diagnosis_table_distinguishes_runtime_causes(cause):
    assert cause in _section(MODELS, "## Diagnostics table")


def test_parallelism_and_measurement_advice_stays_evidence_bound():
    section = _section(DEPLOYMENT, "## 8. Handle size, parallelism, and topology")
    for phrase in (
        "not from card count alone",
        "Tensor parallelism is a candidate",
        "must be verified, not assumed",
    ):
        assert phrase in section
    measure = _section(TUNING, "## 3. Measure only when the question requires it")
    standalone_example = measure.split("```bash\n", 1)[1].split("```", 1)[0]
    assert "--trials" not in standalone_example
    assert "Attributed comparisons require `--trials 2..10`" in measure
    assert "Preserve every sample." in measure
    assert "not proof that a parameter took effect" in measure


def test_evidence_record_covers_all_acceptance_layers():
    for layer in (
        "Server assessment",
        "Creation",
        "Persisted configuration",
        "Readiness",
        "Runtime activation",
        "Inference on this target",
        "Measurement",
        "Cleanup",
    ):
        assert f"| {layer} |" in RECORD
    assert "credential file references, never key values" in RECORD.lower()
    assert "a claim of quality, capacity or optimal configuration" in RECORD
    assert "](../assets/deployment-record.md)" in TEXT
    assert "`../assets/deployment-record.md`" in TUNING


def test_network_modes_separate_connected_and_isolated_guidance():
    for required in (
        "Agent host",
        "Server",
        "Worker",
        "A connected control host proves nothing about Workers",
        "models files",
        "local_path",
        "Do not claim a source works because the control host can reach it",
        "GPUStack Performance Lab",
        "snippet is a lead",
        "before repeating it",
        "research public sources automatically",
        "Hugging Face",
        "ModelScope",
        "does not fetch or interpret README prose",
        "saved publisher cards",
        "registration does not prove",
        "retrieval date",
        "authorship",
        "does not block a deployment",
    ):
        assert required in TEXT, required
    assert (
        "[hardware-and-network.md](references/hardware-and-network.md)"
        in (SKILL / "SKILL.md").read_text()
    )
    assert "## Observe network paths: Agent host, Server, and Worker" in TEXT
    assert "Without observation, treat private artifact access as unknown" in TEXT
    assert "research public sources automatically when connected" in TEXT
