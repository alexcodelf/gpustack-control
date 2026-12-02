from __future__ import annotations

from copy import deepcopy

from gpustack_ctl.models.configuration_identity import configuration_revision


def _model() -> dict[str, object]:
    return {
        "id": 7,
        "name": "local-tiny",
        "source": "local_path",
        "local_path": "/models/local-tiny",
        "replicas": 2,
        "ready_replicas": 1,
        "state": "starting",
        "updated_at": "2026-09-18T00:00:00Z",
        "backend": "vLLM",
        "backend_parameters": None,
        "categories": ["llm"],
        "cluster_id": 3,
        "placement_strategy": "binpack",
        "distributed_inference_across_workers": False,
        "worker_selector": None,
        "gpu_selector": None,
        "restart_on_error": True,
        "generic_proxy": False,
        "env": None,
        "run_command": None,
        "meta": None,
        "description": None,
    }


def test_readiness_only_changes_do_not_change_configuration_revision() -> None:
    before = configuration_revision(_model())
    after_model = deepcopy(_model())
    after_model.update(
        ready_replicas=2,
        state="running",
        updated_at="2026-09-18T00:01:00Z",
    )

    after = configuration_revision(after_model)

    assert after["hash"] == before["hash"]
    assert after["configuration"] == before["configuration"]
    assert after["missing_fields"] == before["missing_fields"]


def test_tuning_field_changes_configuration_revision() -> None:
    before = configuration_revision(_model())
    tuned_model = deepcopy(_model())
    tuned_model["backend_parameters"] = ["--max-model-len=8192"]

    after = configuration_revision(tuned_model)

    assert after["hash"] != before["hash"]
    assert after["configuration"]["backend_parameters"] == ["--max-model-len=8192"]


def test_unavailable_and_redacted_fields_are_explicitly_recorded() -> None:
    model = {
        "name": "local-tiny",
        "source": "local_path",
        "local_path": "/models/local-tiny",
        "replicas": 1,
        "env": {"API_TOKEN": "redacted-by-server"},
    }

    revision = configuration_revision(model)

    assert "backend" in revision["missing_fields"]
    assert "env" in revision["missing_fields"]
    assert "env" not in revision["configuration"]
    assert revision["complete"] is False
