from __future__ import annotations

import json

import pytest

from gpustack_ctl.models.configuration_policy import backend_parameters_issue
from gpustack_ctl.models.configuration_snapshot import restoration_assessment
from tests.unit.cli_runtime_support import RuntimeService, http_cli, save
from tests.unit.configuration_support import complete_model, schema_document
from tests.unit.recovery_workflow_support import invoke, service, snapshot_for
from tests.unit.test_model_evaluations_cli import SPEC, EvaluationService


@pytest.mark.parametrize(
    "field,baseline,changed",
    [
        ("cpu_offloading", False, True),
        ("categories", ["llm"], ["embedding"]),
        ("restart_on_error", True, False),
        ("distributable", False, True),
        (
            "image_name",
            "registry.example/engine:baseline",
            "registry.example/engine:new",
        ),
        ("extended_kv_cache", {"enabled": False}, {"enabled": True, "mode": "local"}),
        ("revision_history_limit", 10, 5),
    ],
)
def test_complete_snapshot_restores_saved_fields_through_one_apply(
    tmp_path, field, baseline, changed
):
    model = complete_model()
    model[field] = baseline
    document = schema_document(supported=True)
    document["paths"] = {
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
    client, _, calls = service(model, document)
    path = snapshot_for(client, tmp_path)
    snapshot = json.loads(path.read_text())
    assert snapshot["restoration_complete"] is True
    assert snapshot["configuration"][field] == baseline
    model[field] = changed
    plan = tmp_path / "restore.json"
    code, output, _ = invoke(
        client,
        [
            "models",
            "restore-plan",
            "--snapshot-file",
            str(path),
            "--save-to",
            str(plan),
        ],
    )
    assert code == 0, output
    document = json.loads(plan.read_text())
    assert document["changes"] == {field: baseline}
    assert field in document["allowed_fields"]
    code, output, _ = invoke(
        client, ["deploy", "apply", "--plan-file", str(plan), "--confirm"]
    )
    assert code == 0, output
    assert model[field] == baseline
    writes = [call for call in calls if call.method == "PUT"]
    assert len(writes) == 1
    assert json.loads(writes[0].content)[field] == baseline
    assert output["data"]["verification"]["configuration"] == "matched"
    assert (
        output["data"]["verification"]["runtime_configuration"]["status"] == "unknown"
    )


@pytest.mark.parametrize(
    "field,value",
    [("cpu_offloading", False), ("image_name", "registry.example/engine:baseline")],
)
def test_snapshot_restore_fields_do_not_expand_ordinary_tuning(field, value):
    client = RuntimeService()
    code, output, _ = invoke(
        client.client,
        [
            "deploy",
            "plan",
            "--model-id",
            "10",
            "--change-json",
            json.dumps({field: value}),
        ],
    )
    assert code == 2
    assert output["errors"][0]["details"]["reason"] == "change_field_not_allowed"
    assert client.calls == []


def test_complete_snapshot_restores_source_and_explicitly_clears_old_identity(
    tmp_path,
):
    model = complete_model()
    client, _, calls = service(model, schema_document(supported=True))
    path = snapshot_for(client, tmp_path)
    model.update(
        source="huggingface",
        huggingface_repo_id="example/changed-model",
        local_path=None,
    )
    plan = tmp_path / "restore.json"
    code, output, _ = invoke(
        client,
        [
            "models",
            "restore-plan",
            "--snapshot-file",
            str(path),
            "--save-to",
            str(plan),
        ],
    )
    assert code == 0, output
    code, output, _ = invoke(
        client, ["deploy", "apply", "--plan-file", str(plan), "--confirm"]
    )
    assert code == 0, output
    writes = [call for call in calls if call.method == "PUT"]
    assert len(writes) == 1
    payload = json.loads(writes[0].content)
    assert payload["source"] == "local_path"
    assert payload["local_path"] == "/models/demo"
    assert payload["huggingface_repo_id"] is None


@pytest.mark.parametrize(
    "parameters",
    [
        ["--token-timeout", "30"],
        ["--first-token-timeout=30"],
        ["--token-latency 30"],
        ["--chat-template=" + "x" * 560],
    ],
)
def test_plain_parameters_can_be_updated_saved_and_restored(tmp_path, parameters):
    client = RuntimeService()
    code, output, _ = invoke(
        client.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--backend-parameters-json",
            json.dumps(parameters),
            "--yes",
        ],
    )
    assert code == 0, output
    path = snapshot_for(client.client, tmp_path)
    saved = json.loads(path.read_text())
    assert saved["restoration_complete"] is True
    assert saved["configuration"]["backend_parameters"] == parameters
    client.model["backend_parameters"] = []
    client.calls.clear()
    plan = tmp_path / "restore.json"
    code, output, _ = invoke(
        client.client,
        [
            "models",
            "restore-plan",
            "--snapshot-file",
            str(path),
            "--save-to",
            str(plan),
        ],
    )
    assert code == 0, output
    code, output, _ = invoke(
        client.client, ["deploy", "apply", "--plan-file", str(plan), "--confirm"]
    )
    assert code == 0, output
    assert client.model["backend_parameters"] == parameters
    assert sum(call.method == "PUT" for call in client.calls) == 1


@pytest.mark.parametrize("carrier", ["env", "backend_parameters"])
def test_token_timeouts_reach_evaluation_without_credential_projection(
    tmp_path, carrier
):
    fields = (
        {"env": {"FIRST_TOKEN_TIMEOUT": "30", "TOKEN_LATENCY": "1.5"}}
        if carrier == "env"
        else {"backend_parameters": ["--token-timeout", "30"]}
    )
    body = {"cluster_id": 1, "model_specs": [{**SPEC, **fields}]}
    client = EvaluationService()
    code, output, _ = invoke(
        client.client,
        ["deploy", "evaluate", "--body-file", save(tmp_path / "body.json", body)],
    )
    assert code == 0, output
    assert len(client.calls) == 1
    assert json.loads(client.calls[0].content) == body
    runtime = RuntimeService()
    runtime.model.update(fields)
    code, output, _ = invoke(runtime.client, ["models", "status", "--id", "10"])
    assert code == 0, output
    assert output["data"]["model"][carrier] == fields[carrier]


@pytest.mark.parametrize(
    "name", ["api-key-timeout", "session-token-ttl", "token.password"]
)
def test_time_qualifiers_do_not_override_explicit_credential_markers(tmp_path, name):
    marker = "synthetic-private-credential"
    client = RuntimeService()
    client.model["backend_parameters"] = ["--" + name, marker]
    path = snapshot_for(client.client, tmp_path)
    saved = json.loads(path.read_text())
    assert saved["restoration_complete"] is False
    assert saved["missing_field_reasons"]["backend_parameters"] == "redacted_secret"
    assert marker not in path.read_text()


@pytest.mark.parametrize(
    "field", ["description", "run_command", "image_name", "backend_version"]
)
@pytest.mark.parametrize("value", ["", None])
def test_nullable_model_strings_keep_the_exact_value_in_one_sparse_write(field, value):
    client = RuntimeService()
    client.model[field] = "existing"
    code, output, _ = invoke(
        client.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            json.dumps({field: value}),
            "--yes",
        ],
    )
    assert code == 0, output
    writes = [call for call in client.calls if call.method == "PUT"]
    assert len(writes) == 1
    assert json.loads(writes[0].content)[field] == value
    assert client.model[field] == value


@pytest.mark.parametrize("field", ["name", "backend", "source", "local_path"])
def test_required_identity_strings_still_reject_empty_values_before_requests(field):
    client = RuntimeService()
    code, output, _ = invoke(
        client.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            json.dumps({field: ""}),
            "--yes",
        ],
    )
    assert code == 2, output
    assert client.calls == []


def test_native_argument_total_and_count_budgets_still_apply():
    assert backend_parameters_issue(["--x=" + "x" * 8188], "vLLM") is None
    assert (
        backend_parameters_issue(["--x=" + "x" * 8189], "vLLM")
        == "invalid_backend_parameters"
    )
    assert (
        backend_parameters_issue([f"--flag-{index}" for index in range(129)], "vLLM")
        == "invalid_backend_parameters"
    )


def test_environment_recovery_advice_describes_the_current_structure_checks():
    assessment = restoration_assessment(
        {
            "missing_configuration_fields": ["env"],
            "missing_field_reasons": {"env": "invalid_environment"},
        }
    )
    advice = assessment["blockers"][0]["action"]
    assert "OMP_NUM_THREADS" not in advice
    assert "single-line" in advice


@pytest.mark.slow
def test_long_parameter_restoration_crosses_cli_and_http_boundaries(tmp_path):
    client = RuntimeService()
    parameters = ["--chat-template=" + "x" * 560, "--token-timeout", "30"]
    client.model["backend_parameters"] = parameters
    client.model["cpu_offloading"] = False
    with http_cli(tmp_path, client) as (client, cli, _):
        snapshot = tmp_path / "snapshot.json"
        saved = cli(
            "models",
            "snapshot",
            "create",
            "--route",
            "demo",
            "--save-to",
            snapshot,
        )
        assert saved["data"]["snapshot"]["restoration_complete"] is True
        client.model["backend_parameters"] = []
        client.model["cpu_offloading"] = True
        plan = tmp_path / "restore.json"
        cli("models", "restore-plan", "--snapshot-file", snapshot, "--save-to", plan)
        applied = cli("deploy", "apply", "--plan-file", plan, "--confirm")
        assert applied["data"]["verification"]["configuration"] == "matched"
        writes = [call for call in client.wire_calls if call.method == "PUT"]
        assert len(writes) == 1
        assert json.loads(writes[0].content)["backend_parameters"] == parameters
        assert json.loads(writes[0].content)["cpu_offloading"] is False
