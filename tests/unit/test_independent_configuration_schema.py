import hashlib
import json
from pathlib import Path

import pytest

from gpustack_ctl.models.configuration_identity import (
    compare_configuration_revisions,
    configuration_revision,
)
from gpustack_ctl.models.configuration_schema import (
    schema_evidence,
    validate_schema_evidence,
)
from gpustack_ctl.models.model_update_payload import MODEL_UPDATE_SCHEMA

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "gpustack_2_3_0_model_schema_projection.json"
)
SERVER_URL = "https://gpu.example"
REVIEWED_FIELDS = ["disaggregation", "gather", "roles"]
EXPECTED_CONFIGURATION = {
    "backend": "vllm",
    "backend_parameters": [],
    "backend_version": None,
    "categories": [],
    "cluster_id": 1,
    "cpu_offloading": None,
    "disaggregation": None,
    "distributable": False,
    "distributed_inference_across_workers": False,
    "env": {},
    "extended_kv_cache": None,
    "gather": None,
    "generic_proxy": False,
    "gpu_selector": None,
    "gpu_type_selector": None,
    "huggingface_filename": None,
    "huggingface_repo_id": None,
    "image_name": None,
    "local_path": "/models/contract-sample",
    "lora_list": None,
    "model_scope_file_path": None,
    "model_scope_model_id": None,
    "name": "contract-sample",
    "native_anthropic_api": False,
    "placement_strategy": "spread",
    "replicas": 1,
    "restart_on_error": True,
    "revision_history_limit": 10,
    "roles": None,
    "scaling_schedule": None,
    "source": "local_path",
    "speculative_config": None,
    "worker_selector": {},
}


@pytest.fixture
def sdk_schema_projection():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_sdk_230_projection_covers_cli_fields(sdk_schema_projection):
    proof = schema_evidence(sdk_schema_projection, SERVER_URL)
    assert proof is not None
    validate_schema_evidence(proof, server_url=SERVER_URL)
    assert proof["not_applicable_fields"] == []
    assert proof["reviewed_fields"] == REVIEWED_FIELDS
    assert set(MODEL_UPDATE_SCHEMA) <= set(proof["schema_fields"]["ModelUpdate"])
    for fields in proof["schema_fields"].values():
        assert {
            "gpu_type_selector",
            "scaling_schedule",
            "revision_history_limit",
        } <= set(fields)


def test_sdk_230_sample_has_independent_canonical_revision(sdk_schema_projection):
    proof = schema_evidence(sdk_schema_projection, SERVER_URL)
    revision = configuration_revision(
        sdk_schema_projection["x-model-sample"], schema=proof
    )
    assert revision["version"] == 3
    assert revision["configuration"] == EXPECTED_CONFIGURATION
    assert (
        revision["hash"]
        == hashlib.sha256(
            json.dumps(
                EXPECTED_CONFIGURATION, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
    )
    assert revision["missing_fields"] == ["description"]
    assert revision["missing_field_reasons"] == {"description": "preserved_current"}
    assert revision["not_applicable_fields"] == []
    assert compare_configuration_revisions(revision, revision) == {
        "status": "matched",
        "fields": [],
    }


@pytest.mark.parametrize("schema_name", ["ModelCreate", "ModelUpdate", "ModelPublic"])
@pytest.mark.parametrize("field", REVIEWED_FIELDS)
def test_changed_reviewed_default_blocks_complete_revision(
    sdk_schema_projection, schema_name, field
):
    properties = sdk_schema_projection["components"]["schemas"][schema_name][
        "properties"
    ]
    properties[field]["default"] = True
    proof = schema_evidence(sdk_schema_projection, SERVER_URL)
    assert proof is not None
    assert field not in proof["reviewed_fields"]
    revision = configuration_revision(
        sdk_schema_projection["x-model-sample"], schema=proof
    )
    assert field not in revision["configuration"]
    assert revision["missing_field_reasons"][field] == "unsupported_server_field"
    assert compare_configuration_revisions(revision, revision) == {
        "status": "unknown",
        "fields": [field],
    }


@pytest.mark.parametrize("field", REVIEWED_FIELDS)
def test_renamed_upstream_reviewed_field_is_not_silently_ignored(
    sdk_schema_projection, field
):
    properties = sdk_schema_projection["components"]["schemas"]["ModelUpdate"][
        "properties"
    ]
    renamed = f"{field}_renamed"
    properties[renamed] = properties.pop(field)
    proof = schema_evidence(sdk_schema_projection, SERVER_URL)
    assert proof is not None
    assert field not in proof["reviewed_fields"]
    revision = configuration_revision(
        sdk_schema_projection["x-model-sample"], schema=proof
    )
    assert revision["missing_field_reasons"][field] == "unsupported_server_field"
    assert revision["missing_field_reasons"][renamed] == "unsupported_server_field"
    assert compare_configuration_revisions(revision, revision) == {
        "status": "unknown",
        "fields": sorted([field, renamed]),
    }


@pytest.mark.parametrize("field", ["name", "source", "replicas", "backend"])
def test_renamed_upstream_core_field_invalidates_schema(sdk_schema_projection, field):
    properties = sdk_schema_projection["components"]["schemas"]["ModelBaseProjection"][
        "properties"
    ]
    properties[f"{field}_renamed"] = properties.pop(field)
    assert schema_evidence(sdk_schema_projection, SERVER_URL) is None


@pytest.mark.parametrize(
    "field", ["gpu_type_selector", "scaling_schedule", "revision_history_limit"]
)
def test_declared_gated_field_requires_observed_value(sdk_schema_projection, field):
    proof = schema_evidence(sdk_schema_projection, SERVER_URL)
    model = sdk_schema_projection["x-model-sample"]
    del model[field]
    revision = configuration_revision(model, schema=proof)
    assert field not in revision["configuration"]
    assert revision["not_applicable_fields"] == []
    assert revision["missing_field_reasons"][field] == "unavailable"
    assert compare_configuration_revisions(revision, revision) == {
        "status": "unknown",
        "fields": [field],
    }
