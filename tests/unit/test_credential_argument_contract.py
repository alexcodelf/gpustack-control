from __future__ import annotations

import json

import httpx
import pytest

from gpustack_ctl.models.configuration_identity import configuration_digest
from tests.unit.cli_runtime_support import RuntimeService, save
from tests.unit.recovery_workflow_support import invoke, snapshot_for
from tests.unit.test_model_evaluations_cli import SPEC

MARKER = "review-credential-value"


@pytest.fixture(
    params=[
        (flag, style)
        for flag in (
            "--hf-token",
            "--access-token",
            "--openai-api-key",
            "--apikey",
            "--accesskey",
        )
        for style in ("attached", "separated", "combined")
    ]
)
def credential_parameters(request):
    flag, style = request.param
    if style == "attached":
        return [f"{flag}={MARKER}"]
    if style == "combined":
        return [f"{flag} {MARKER}"]
    return [flag, MARKER]


def test_snapshot_excludes_credential_arguments(tmp_path, credential_parameters):
    service = RuntimeService()
    service.model["backend_parameters"] = credential_parameters
    path = snapshot_for(service.client, tmp_path)
    saved = json.loads(path.read_text())
    assert saved["restoration_complete"] is False
    assert saved["missing_field_reasons"]["backend_parameters"] == "redacted_secret"
    assert "backend_parameters" not in saved["configuration"]
    code, output, _ = invoke(
        service.client, ["models", "snapshot", "show", "--snapshot-file", str(path)]
    )
    assert code == 0
    assert MARKER not in path.read_text()
    assert MARKER not in json.dumps(output)
    assert all(call.method == "GET" for call in service.calls)


@pytest.mark.parametrize(
    "command",
    [
        ["models", "list"],
        ["models", "status", "--id", "10"],
        ["models", "update", "--id", "10", "--replicas", "2", "--yes"],
    ],
)
@pytest.mark.parametrize("pretty", [False, True])
def test_public_model_records_omit_credential_arguments(
    command, credential_parameters, pretty
):
    class Models(RuntimeService):
        def handler(self, request):
            if request.method == "GET" and request.url.path == "/v2/models":
                self.calls.append(request)
                return httpx.Response(
                    200,
                    json={
                        "items": [self.model],
                        "pagination": {"totalPage": 1, "total": 1},
                    },
                )
            return super().handler(request)

    service = Models()
    service.model["backend_parameters"] = credential_parameters
    code, output, stderr = invoke(service.client, command, pretty=pretty)
    assert code == 0, output
    assert MARKER not in json.dumps(output) + stderr
    assert service.model["backend_parameters"] == credential_parameters
    if pretty:
        return
    if command[1] == "list":
        records = output["data"]["models"]
    elif command[1] == "status":
        records = [output["data"]["model"]]
    else:
        records = [output["data"][key] for key in ("model_before", "model_after")]
    assert all("backend_parameters" not in record for record in records)


def test_evaluation_refuses_credentials_before_requests(
    tmp_path, credential_parameters
):
    service = RuntimeService()
    path = save(
        tmp_path / "evaluate.json",
        {
            "cluster_id": 1,
            "model_specs": [{**SPEC, "backend_parameters": credential_parameters}],
        },
    )
    code, output, stderr = invoke(
        service.client, ["deploy", "evaluate", "--body-file", path]
    )
    assert code == 2
    assert service.calls == []
    assert MARKER not in json.dumps(output) + stderr


def test_explicit_model_update_keeps_credentials_out_of_its_output(
    credential_parameters,
):
    service = RuntimeService()
    code, output, stderr = invoke(
        service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--yes",
            "--backend-parameters-json",
            json.dumps(credential_parameters),
        ],
    )
    assert code == 0, output
    assert service.model["backend_parameters"] == credential_parameters
    assert MARKER not in json.dumps(output) + stderr
    assert sum(call.method == "PUT" for call in service.calls) == 1


@pytest.mark.parametrize("action", ["show", "restore"])
def test_historical_credential_snapshot_is_rejected_without_rewriting(
    tmp_path, credential_parameters, action
):
    service = RuntimeService()
    path = snapshot_for(service.client, tmp_path)
    snapshot = json.loads(path.read_text())
    snapshot["configuration"]["backend_parameters"] = credential_parameters
    revision = snapshot["configuration_revision"]
    revision["configuration"]["backend_parameters"] = credential_parameters
    revision["hash"] = configuration_digest(revision["configuration"])
    snapshot["configuration_hash"] = revision["hash"]
    snapshot["snapshot_hash"] = configuration_digest(
        {key: value for key, value in snapshot.items() if key != "snapshot_hash"}
    )
    path.write_text(json.dumps(snapshot))
    original = path.read_bytes()
    service.calls.clear()
    command = (
        ["models", "snapshot", "show", "--snapshot-file", str(path)]
        if action == "show"
        else ["models", "restore-plan", "--snapshot-file", str(path)]
    )
    code, output, stderr = invoke(service.client, command)
    assert code == 2
    assert output["errors"][0]["details"]["reason"] == "snapshot_configuration_unsafe"
    assert MARKER not in json.dumps(output) + stderr
    assert path.read_bytes() == original
    assert service.calls == []
