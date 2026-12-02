from copy import deepcopy

import pytest

from gpustack_ctl.core.errors import ValidationError
from gpustack_ctl.models.configuration_identity import (
    compare_configuration_revisions,
    configuration_revision,
)
from gpustack_ctl.models.configuration_schema import (
    schema_evidence,
    validate_schema_evidence,
)
from tests.unit.configuration_support import (
    legacy_model,
    schema_document,
)


def test_schema_aware_revision_does_not_invent_nulls():
    proof = schema_evidence(schema_document(), "https://gpu.example/v2")
    rev = configuration_revision(legacy_model(), schema=proof)
    assert rev["version"] == 3
    assert "env" in rev["configuration"]
    assert rev["not_applicable_fields"] == [
        "gpu_type_selector",
        "revision_history_limit",
        "scaling_schedule",
    ]
    assert not set(rev["not_applicable_fields"]) & set(rev["configuration"])
    assert not set(rev["not_applicable_fields"]) & set(rev["missing_fields"])
    assert compare_configuration_revisions(rev, rev)["status"] == "matched"


@pytest.mark.parametrize(
    "mutation", ["missing", "union", "cycle", "external", "open", "empty"]
)
def test_incomplete_schema_never_proves_absence(mutation):
    document = schema_document()
    schemas = document["components"]["schemas"]
    if mutation == "missing":
        del schemas["ModelPublic"]
    elif mutation == "union":
        schemas["ModelPublic"] = {"anyOf": [schemas["ModelPublic"]]}
    elif mutation == "cycle":
        schemas["ModelPublic"] = {"$ref": "#/components/schemas/ModelPublic"}
    elif mutation == "external":
        schemas["ModelPublic"] = {"$ref": "https://other.example/schema"}
    elif mutation == "open":
        schemas["ModelPublic"]["additionalProperties"] = True
    else:
        schemas["ModelPublic"]["properties"] = {}
    assert schema_evidence(document, "https://gpu.example") is None
    rev = configuration_revision(legacy_model())
    assert "gpu_type_selector" in rev["missing_fields"]


def test_refs_and_composition_are_resolved():
    document = schema_document()
    schemas = document["components"]["schemas"]
    schemas["ModelPublic"] = {
        "allOf": [
            {"$ref": "#/components/schemas/ModelCreate"},
            {"properties": {"id": {}}},
        ]
    }
    assert schema_evidence(document, "https://gpu.example")[
        "not_applicable_fields"
    ] == ["gpu_type_selector", "revision_history_limit", "scaling_schedule"]


def test_proof_does_not_suppress_observed_or_ordinary_missing_fields():
    proof = schema_evidence(schema_document(), "https://gpu.example")
    model = legacy_model()
    model["scaling_schedule"] = None
    del model["replicas"]
    rev = configuration_revision(model, schema=proof)
    assert rev["missing_field_reasons"]["scaling_schedule"] == "schema_conflict"
    assert rev["missing_field_reasons"]["replicas"] == "unavailable"
    assert compare_configuration_revisions(rev, rev)["status"] == "unknown"


def test_schema_drift_cannot_prove_equal_configuration():
    old = configuration_revision(
        legacy_model(), schema=schema_evidence(schema_document(), "https://gpu.example")
    )
    new = configuration_revision(
        legacy_model(),
        schema=schema_evidence(schema_document(supported=True), "https://gpu.example"),
    )
    assert old["hash"] == new["hash"]
    assert compare_configuration_revisions(old, new)["status"] == "unknown"


def test_unknown_server_field_never_proves_complete_restoration():
    document = schema_document()
    document["components"]["schemas"]["ModelUpdate"]["properties"][
        "future_runtime_option"
    ] = {}
    model = legacy_model()
    model["future_runtime_option"] = {"token": "secret"}
    rev = configuration_revision(
        model, schema=schema_evidence(document, "https://gpu.example")
    )
    assert (
        rev["missing_field_reasons"]["future_runtime_option"]
        == "unsupported_server_field"
    )
    assert compare_configuration_revisions(rev, rev)["status"] == "unknown"
    assert "secret" not in str(rev)


def test_modified_or_cross_server_proof_is_invalid():
    proof = schema_evidence(schema_document(), "https://gpu.example")
    altered = deepcopy(proof)
    altered["not_applicable_fields"].append("env")
    with pytest.raises(ValidationError):
        validate_schema_evidence(altered)
    with pytest.raises(ValidationError):
        validate_schema_evidence(proof, server_url="https://other.example")
