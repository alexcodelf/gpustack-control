"""Ordinary commands verify explicit updates and retain uncertain creation facts."""

import json

import httpx
import pytest

from tests.unit.cli_runtime_support import RuntimeService, http_cli

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "args,field",
    [
        (["stop", "--id", "10"], "replicas"),
        (["scale", "--id", "10", "--replicas", "2"], "replicas"),
        (
            [
                "update",
                "--id",
                "10",
                "--backend-parameters-json",
                '["--max-model-len=1024"]',
            ],
            "backend_parameters",
        ),
    ],
)
def test_accepted_but_ignored_model_update_is_not_success(tmp_path, args, field):
    class Ignored(RuntimeService):
        def handler(self, request):
            if request.method == "PUT":
                self.calls.append(request)
                return httpx.Response(200, json=self.model)
            return super().handler(request)

    with http_cli(tmp_path, Ignored()) as (service, cli, _):
        result = cli("models", *args, "--yes", expected=1)
        assert result["errors"][0]["details"]["reason"] == "fields_not_persisted"
        assert field in result["errors"][0]["details"]["fields"]
        assert result["data"]["request_outcome"] == "succeeded"
        assert result["data"]["phase"] == "post_write_observation"
        assert sum(r.method == "PUT" for r in service.wire_calls) == 1


@pytest.mark.parametrize("fault", ["lost", "readback_denied"])
def test_model_update_failure_preserves_stage_without_retry(tmp_path, fault):
    class Failed(RuntimeService):
        written = False

        def handler(self, request):
            if (
                request.url.path == "/v2/models/10"
                and self.written
                and request.method == "GET"
                and fault == "readback_denied"
            ):
                self.calls.append(request)
                return httpx.Response(403)
            result = super().handler(request)
            if request.method == "PUT":
                self.written = True
                if fault == "lost":
                    result.extensions["drop_connection"] = True
            return result

    with http_cli(tmp_path, Failed()) as (service, cli, _):
        result = cli("models", "stop", "--yes", "--id", 10, expected=4)
        assert result["data"]["request_outcome"] == (
            "unknown" if fault == "lost" else "succeeded"
        )
        assert result["data"]["phase"] == (
            "write" if fault == "lost" else "post_write_observation"
        )
        assert sum(r.method == "PUT" for r in service.wire_calls) == 1


def test_stop_reports_desired_configuration_not_released_capacity(tmp_path):
    with http_cli(tmp_path) as (service, cli, _):
        result = cli("models", "stop", "--yes", "--id", 10)
        assert result["data"]["model_after"]["replicas"] == 0
        assert len(service.instances) == 1
        assert result["data"]["verification"] == {
            "configuration": "matched",
            "runtime": "not_checked",
            "capacity_released": "not_checked",
            "replica_convergence": "not_checked",
        }
        assert "saved replicas=0" in result["summary"].lower()
        assert "not verified" in result["summary"].lower()
        assert "stopped model" not in result["summary"].lower()
        assert sum(r.method == "PUT" for r in service.wire_calls) == 1


class KeyService(RuntimeService):
    created = None

    def handler(self, request):
        if request.url.path == "/v2/model-routes/7/access":
            self.calls.append(request)
            return httpx.Response(200, json={"items": []})
        if request.url.path == "/v2/api-keys" and request.method == "POST":
            self.calls.append(request)
            self.created = json.loads(request.content)
            response = httpx.Response(200, json={"id": 501})
            response.extensions["drop_connection"] = True
            return response
        return super().handler(request)


@pytest.mark.parametrize("entry", ["access", "api-keys"])
def test_key_create_lost_response_keeps_intent_without_inventing_id(tmp_path, entry):
    with http_cli(tmp_path, KeyService()) as (service, cli, _):
        args = (
            [
                "access",
                "create",
                "--yes",
                "--route",
                "demo",
                "--key-name",
                "bounded-key",
                "--expires-in",
                300,
            ]
            if entry == "access"
            else [
                "api-keys",
                "create",
                "--name",
                "bounded-key",
                "--scope",
                "inference",
                "--yes",
            ]
        )
        result = cli(*args, expected=4)
        assert result["errors"][0]["code"] == "write_outcome_unknown"
        report = result["data"]
        assert report["request_outcome"] == "unknown"
        assert report["intent"]["name"] == "bounded-key"
        assert report["intent"]["scope"] == ["inference"]
        assert report["id"] is None
        assert report["recovery_command"] == "gpustackctl api-keys list --output json"
        assert sum(r.method == "POST" for r in service.wire_calls) == 1
        assert not any(r.method == "DELETE" for r in service.wire_calls)
        assert service.created["name"] == "bounded-key"


@pytest.mark.parametrize("entry", ["smoke", "benchmark"])
def test_management_key_is_rejected_by_every_inference_entry(tmp_path, entry):
    with http_cli(tmp_path) as (service, cli, env):
        key = tmp_path / "management.key"
        key.write_text(env["GPUSTACK_API_KEY"])
        key.chmod(0o600)
        args = ["models", entry, "--route", "demo", "--api-key-file", key]
        if entry == "benchmark":
            prompts = tmp_path / "prompts.txt"
            prompts.write_text("OK\n")
            args += ["--prompts-file", prompts]
        result = cli(*args, expected=6)
        assert (
            result["errors"][0]["details"]["reason"]
            == "restricted_inference_key_required"
        )
        assert result["errors"][0]["details"]["request_count"] == 0
        assert not any(r.method == "POST" for r in service.wire_calls)
