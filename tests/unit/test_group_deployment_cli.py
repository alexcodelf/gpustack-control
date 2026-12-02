import httpx
import pytest

from tests.unit.cli_runtime_support import http_cli, save
from tests.unit.deployment_cli_support import AssessedDeploymentService

pytestmark = pytest.mark.slow

SPEC = {
    "name": "group-demo",
    "source": "local_path",
    "local_path": "/models/demo",
    "backend": "vLLM",
    "replicas": 1,
    "roles": [{"name": "prefill", "replicas": 1}, {"name": "decode", "replicas": 1}],
    "disaggregation": {"mode": "vllm-nixl"},
}


def group_document():
    role = {
        "type": "object",
        "required": ["name"],
        "properties": {
            "name": {"type": "string"},
            "replicas": {"type": "integer", "minimum": 1},
        },
    }
    return {
        "paths": {
            "/v2/model-evaluations": {
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "model_specs": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "roles": {
                                                        "type": "array",
                                                        "items": role,
                                                    },
                                                    "disaggregation": {
                                                        "type": "object",
                                                        "properties": {
                                                            "mode": {"type": "string"}
                                                        },
                                                    },
                                                },
                                            },
                                        }
                                    },
                                }
                            }
                        }
                    }
                }
            }
        }
    }


class GroupService(AssessedDeploymentService):
    def __init__(self, state="running", schema=True):
        super().__init__()
        self.group_state = state
        self.group_schema = schema

    def handler(self, request):
        if request.url.path == "/openapi.json":
            self.calls.append(request)
            document = group_document() if self.group_schema else {"paths": {}}
            if self.group_schema:
                properties = document["paths"]["/v2/model-evaluations"]["post"][
                    "requestBody"
                ]["content"]["application/json"]["schema"]["properties"]["model_specs"][
                    "items"
                ]["properties"]
                document["paths"]["/v2/models"] = {
                    "post": {
                        "requestBody": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": properties,
                                    }
                                }
                            }
                        }
                    }
                }
            return httpx.Response(200, json=document)
        response = super().handler(request)
        if request.method == "POST" and request.url.path == "/v2/models":
            model = self.models[101]
            model.update(
                state=self.group_state,
                stale=False,
                role_status={
                    "prefill": {"desired": 1, "ready": 1},
                    "decode": {
                        "desired": 1,
                        "ready": int(self.group_state == "running"),
                    },
                },
            )
            for role in model["roles"]:
                role.setdefault("env", None)
                role.setdefault("run_command", None)
            return httpx.Response(200, json=model)
        return response


def test_group_plan_apply_preserves_explicit_spec_and_verifies_roles(tmp_path):
    with http_cli(tmp_path, GroupService()) as (service, cli, _):
        plan = cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", SPEC),
            "--cluster-id",
            "1",
        )
        assert plan["data"]["status"] == "ready"
        result = cli(
            "deploy",
            "apply",
            "-f",
            plan["meta"]["plan_file"],
            "--confirm",
            "--wait",
            "--wait-timeout",
            "1",
            "--wait-interval",
            "0.01",
        )
        assert result["data"]["verification"]["configuration"] == "matched"
        assert result["data"]["wait"]["completed"] is True
        assert service.evaluations[0]["model_specs"][0]["roles"] == SPEC["roles"]
        assert (
            len(
                [
                    r
                    for r in service.wire_calls
                    if r.method == "POST" and r.url.path == "/v2/models"
                ]
            )
            == 1
        )


def test_group_schema_missing_never_assesses_or_creates(tmp_path):
    with http_cli(tmp_path, GroupService(schema=False)) as (service, cli, _):
        result = cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", SPEC),
            "--cluster-id",
            "1",
            expected=2,
        )
        assert result["errors"][0]["details"]["reason"] == "group_schema_unavailable"
        assert not any(r.method == "POST" for r in service.wire_calls)


def test_partial_role_group_cannot_pass_on_ready_replica_sum(tmp_path):
    with http_cli(tmp_path, GroupService(state="partial")) as (_, cli, _):
        plan = cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", SPEC),
            "--cluster-id",
            "1",
        )
        result = cli(
            "deploy",
            "apply",
            "-f",
            plan["meta"]["plan_file"],
            "--confirm",
            "--wait",
            "--wait-timeout",
            "0",
            expected=6,
        )
        assert result["errors"][0]["code"] == "wait_timeout"


@pytest.mark.parametrize(
    "change",
    [
        {"roles": [{"name": "decode", "replicas": 0}]},
        {"roles": [{"name": "unknown"}]},
        {"roles": [{"name": []}]},
        {"roles": [{"name": {}}]},
        {"roles": [{"name": "decode", "cpu_only": True}]},
    ],
)
def test_unreviewed_group_input_stops_before_assessment(tmp_path, change):
    with http_cli(tmp_path, GroupService()) as (service, cli, _):
        cli(
            "deploy",
            "plan",
            "--spec-file",
            save(tmp_path / "spec.json", {**SPEC, **change}),
            "--cluster-id",
            "1",
            expected=2,
        )
        assert not any(r.method == "POST" for r in service.wire_calls)
