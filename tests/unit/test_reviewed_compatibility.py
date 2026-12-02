import copy
import json

import httpx
import pytest

from gpustack_ctl.core.errors import ValidationError
from gpustack_ctl.models.configuration_identity import (
    compare_configuration_revisions,
    configuration_revision,
)
from gpustack_ctl.models.configuration_schema import schema_evidence
from gpustack_ctl.models.model_update_payload import (
    validate_model_update_patch,
    validate_model_update_request,
)
from gpustack_ctl.models.reviewed_compatibility import NEUTRAL_FIELDS
from tests.unit.configuration_support import legacy_model, schema_document
from tests.unit.control_http_support import invoke
from tests.unit.server_assessment_support import evaluation_response


def test_non_neutral_generic_patch_is_not_restoration_coverage():
    patch = {"future_unmodeled_flag": True}
    doc = reviewed_document()
    for schema in doc["components"]["schemas"].values():
        schema["properties"]["future_unmodeled_flag"] = {
            "type": "boolean",
            "default": False,
        }
    assert (
        validate_model_update_patch(patch, openapi_document=doc, require_openapi=True)
        == patch
    )
    revision = configuration_revision(
        {**legacy_model(), **NEUTRAL_FIELDS, **patch},
        schema=schema_evidence(doc, "http://test-server"),
    )
    assert compare_configuration_revisions(revision, revision)["status"] == "unknown"


def test_native_anthropic_api_boolean_values_are_supported(tmp_path):
    assert validate_model_update_request({"native_anthropic_api": True}) == {
        "native_anthropic_api": True
    }
    assert validate_model_update_request({"native_anthropic_api": False}) == {
        "native_anthropic_api": False
    }
    with pytest.raises(ValidationError):
        validate_model_update_request({"native_anthropic_api": None})
    with pytest.raises(ValidationError):
        validate_model_update_request({"native_anthropic_api": "yes"})

    spec = {
        "name": "demo-anthropic",
        "source": "local_path",
        "local_path": "/models/demo",
        "backend": "vLLM",
        "replicas": 1,
        "native_anthropic_api": True,
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    path.chmod(0o600)

    def handler(request):
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "test"}],
                    "pagination": {"totalPage": 1},
                },
            )
        if request.url.path == "/v2/inference-backends":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "backend_name": "vLLM", "is_built_in": True}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        assert request.url.path == "/v2/model-evaluations"
        return httpx.Response(200, json=evaluation_response(default_spec=spec))

    code, result = invoke(
        ["deploy", "plan", "--spec-file", str(path), "--cluster-id", "1"], handler
    )
    assert code == 0, result
    assert result["data"]["status"] == "ready"
    assert result["data"]["reviewed_spec"]["native_anthropic_api"] is True

    revision = configuration_revision(
        {**legacy_model(), **NEUTRAL_FIELDS, "native_anthropic_api": True},
        schema=schema_evidence(reviewed_document(), "http://test-server"),
    )
    assert revision["configuration"]["native_anthropic_api"] is True
    assert compare_configuration_revisions(revision, revision)["status"] == "matched"


def reviewed_document():
    doc = schema_document()
    fields = {
        "native_anthropic_api": {"type": "boolean", "default": False},
        "roles": {
            "anyOf": [
                {"type": "array", "items": {"$ref": "#/components/schemas/RoleSpec"}},
                {"type": "null"},
            ],
            "default": None,
        },
        "disaggregation": {
            "anyOf": [
                {"$ref": "#/components/schemas/DisaggregationSpec"},
                {"type": "null"},
            ],
            "default": None,
        },
        "gather": {
            "anyOf": [{"$ref": "#/components/schemas/GatherSpec"}, {"type": "null"}],
            "default": None,
        },
    }
    for schema in doc["components"]["schemas"].values():
        schema["properties"].update(copy.deepcopy(fields))
    doc["paths"] = {
        "/v2/models/{id}": {
            "put": {
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/ModelUpdate"}
                        }
                    }
                }
            }
        }
    }
    return doc


@pytest.mark.parametrize("field", list(NEUTRAL_FIELDS))
@pytest.mark.parametrize("value", ["missing", None, False, True, [], {}, 0])
def test_only_reviewed_values_prove_configuration(field, value):
    model = {**legacy_model(), **NEUTRAL_FIELDS}
    if value == "missing":
        del model[field]
    else:
        model[field] = value
    evidence = schema_evidence(reviewed_document(), "http://test-server")
    rev = configuration_revision(model, schema=evidence)
    admitted = value is NEUTRAL_FIELDS[field]
    assert (field in rev["configuration"]) == admitted
    assert (
        compare_configuration_revisions(rev, rev)["status"] == "matched"
    ) == admitted


@pytest.mark.parametrize("field", list(NEUTRAL_FIELDS))
@pytest.mark.parametrize(
    "fault", ["unknown", "type", "default", "read_only", "missing"]
)
def test_changed_schema_does_not_prove_restoration(field, fault):
    doc = reviewed_document()
    prop = doc["components"]["schemas"]["ModelUpdate"]["properties"][field]
    if fault == "unknown":
        doc["components"]["schemas"]["ModelUpdate"]["properties"]["unknown_false"] = {
            "type": "boolean",
            "default": False,
        }
    elif fault == "missing":
        del doc["components"]["schemas"]["ModelPublic"]["properties"][field]
    else:
        prop[{"type": "type", "default": "default", "read_only": "readOnly"}[fault]] = {
            "type": "string",
            "default": True,
            "read_only": True,
        }[fault]
    rev = configuration_revision(
        {**legacy_model(), **NEUTRAL_FIELDS},
        schema=schema_evidence(doc, "http://test-server"),
    )
    assert compare_configuration_revisions(rev, rev)["status"] == "unknown"


@pytest.mark.parametrize("field", list(NEUTRAL_FIELDS))
@pytest.mark.parametrize("neutral", [False, True])
def test_cli_plan_preserves_assessment_and_explicit_defaults(tmp_path, field, neutral):
    spec = {
        "name": "demo",
        "source": "local_path",
        "local_path": "/models/demo",
        "backend": "vLLM",
        "replicas": 1,
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    path.chmod(0o600)
    proposal = {**spec, field: NEUTRAL_FIELDS[field] if neutral else True}

    def handler(request):
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "test"}],
                    "pagination": {"totalPage": 1},
                },
            )
        if request.url.path == "/v2/inference-backends":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "backend_name": "vLLM", "is_built_in": True}],
                    "pagination": {"totalPage": 1, "total": 1},
                },
            )
        assert request.url.path == "/v2/model-evaluations"
        return httpx.Response(200, json=evaluation_response(default_spec=proposal))

    code, result = invoke(
        ["deploy", "plan", "--spec-file", str(path), "--cluster-id", "1"], handler
    )
    assert code == 0
    plan = result["data"]
    assert (plan["status"] == "ready") == neutral
    assert plan["evaluation"]["request"]["model_specs"][0] == spec
    assert plan["reviewed_spec"][field] is proposal[field]


def test_cli_snapshot_and_restore_keep_reviewed_fields(tmp_path):
    model = {
        **legacy_model(),
        **NEUTRAL_FIELDS,
        "created_at": "2026-09-01T00:00:00Z",
        "updated_at": "2026-09-01T00:00:00Z",
    }
    route = {"id": 7, "name": "demo", "targets": 1, "created_at": model["created_at"]}
    targets = [
        {
            "id": 8,
            "route_id": 7,
            "model_id": 10,
            "weight": 100,
            "fallback_status_codes": None,
        }
    ]
    puts = []

    def handler(request):
        if request.method == "PUT":
            puts.append(json.loads(request.content))
            model.update(puts[-1])
            return httpx.Response(200, json=model)
        assert request.method == "GET"
        values = {
            "/openapi.json": reviewed_document(),
            "/v2/models/10": model,
            "/v2/model-routes/7": route,
            "/v2/model-routes": {"items": [route], "pagination": {"totalPage": 1}},
            "/v2/model-route-targets": {
                "items": targets,
                "pagination": {"totalPage": 1},
            },
            "/v2/model-instances": {"items": [], "pagination": {"totalPage": 0}},
        }
        return httpx.Response(200, json=values[request.url.path])

    snapshot = tmp_path / "snapshot.json"
    code, saved = invoke(
        ["models", "snapshot", "create", "--route", "demo", "--save-to", str(snapshot)],
        handler,
    )
    assert code == 0, saved
    assert saved["data"]["snapshot"]["restoration_complete"]
    model["replicas"] = 2
    code, plan = invoke(
        ["models", "restore-plan", "--snapshot-file", str(snapshot)], handler
    )
    assert code == 0, plan
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    path.chmod(0o600)
    code, receipt = invoke(
        ["deploy", "apply", "--plan-file", str(path), "--confirm"], handler
    )
    assert code == 0, receipt
    assert len(puts) == 1
    assert model["replicas"] == 1
    assert all(model[field] is value for field, value in NEUTRAL_FIELDS.items())


@pytest.mark.parametrize("field", ["roles", "disaggregation", "gather"])
def test_server_2_3_implicit_null_default_is_still_reviewed(field):
    """GPUStack v2.3.0 drops the explicit null default; the meaning is unchanged."""
    doc = reviewed_document()
    prop = doc["components"]["schemas"]["ModelUpdate"]["properties"][field]
    del prop["default"]
    evidence = schema_evidence(doc, "http://test-server")
    assert field in evidence["reviewed_fields"]
    rev = configuration_revision({**legacy_model(), **NEUTRAL_FIELDS}, schema=evidence)
    assert rev["configuration"][field] is None
    assert compare_configuration_revisions(rev, rev)["status"] == "matched"


@pytest.mark.parametrize("field", ["roles", "disaggregation", "gather"])
def test_implicit_null_default_still_rejects_a_changed_shape(field):
    doc = reviewed_document()
    prop = doc["components"]["schemas"]["ModelUpdate"]["properties"][field]
    del prop["default"]
    prop["anyOf"] = [{"type": "string"}, {"type": "null"}]
    assert field not in schema_evidence(doc, "http://test-server")["reviewed_fields"]


def test_server_2_3_shared_kv_cache_and_revision_limit_are_reviewed():
    shared = {
        "extended_kv_cache": {"enabled": True, "mode": "shared", "cache_service_id": 7}
    }
    assert (
        validate_model_update_patch(
            shared, openapi_document=reviewed_document(), require_openapi=True
        )
        == shared
    )
    with pytest.raises(ValidationError) as raised:
        validate_model_update_patch(
            {"extended_kv_cache": {"mode": "shared"}},
            openapi_document=reviewed_document(),
            require_openapi=True,
        )
    assert raised.value.details["field"] == "extended_kv_cache.cache_service_id"
    assert validate_model_update_request({"revision_history_limit": 5}) == {
        "revision_history_limit": 5
    }
    schedule = {"enabled": False, "paused": True, "baseline_replicas": 1}
    assert (
        validate_model_update_request({"scaling_schedule": schedule})[
            "scaling_schedule"
        ]["paused"]
        is True
    )
