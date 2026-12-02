import json
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.core.errors import DependencyError
from gpustack_ctl.core.read_deadline import ReadDeadlineExpired
from tests.unit.control_http_support import invoke
from tests.unit.result_file_support import result_file_fault


def test_route_creation_reads_back_identity_and_retains_private_evidence(tmp_path):
    calls = []
    route = {
        "id": 7,
        "name": "chat",
        "description": "declared",
        "owner_principal_id": 1,
    }

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.method == "POST":
            assert request.url.path == "/v2/model-routes"
            assert json.loads(request.content) == {
                "name": "chat",
                "description": "declared",
            }
            return httpx.Response(200, json=route)
        assert request.url.path == "/v2/model-routes/7"
        return httpx.Response(200, json=route)

    path = tmp_path / "creation.json"
    code, result = invoke(
        [
            "routes",
            "create",
            "--name",
            "chat",
            "--description",
            "declared",
            "--yes",
            "--result-file",
            str(path),
        ],
        handler,
    )
    assert code == 0
    assert calls == [("POST", "/v2/model-routes"), ("GET", "/v2/model-routes/7")]
    assert result["data"]["resource"]["id"] == 7
    assert result["data"]["request_outcome"] == "succeeded"
    assert result["data"]["observation"]["status"] == "verified"
    saved = json.loads(path.read_text())
    assert saved["data"] == result["data"]
    assert saved["data"]["intent"] == {"name": "chat", "description": "declared"}
    assert path.stat().st_mode & 0o777 == 0o600
    assert "test-key" not in path.read_text()


def test_creation_runtime_failure_retains_unsent_receipt(tmp_path):
    calls = []
    receipt = tmp_path / "runtime-failure.json"
    with patch(
        "gpustack_ctl.resources.write_workflow.validate_read_deadline_runtime",
        side_effect=DependencyError("timer unavailable"),
    ):
        code, result = invoke(
            [
                "routes",
                "create",
                "--name",
                "chat",
                "--yes",
                "--result-file",
                str(receipt),
            ],
            lambda request: calls.append(request),
        )
    assert code == 1
    assert calls == []
    assert result["errors"][0]["code"] == "dependency_error"
    data = result["data"]
    assert data["operation"] == "routes create"
    assert data["phase"] == "preflight"
    assert data["request_outcome"] == "not_sent"
    assert data["id"] is None
    assert data["observation"]["status"] == "not_requested"
    assert data["context"]["server_url"] == "http://test-server"
    assert data["intent"]["name"] == "chat"
    assert json.loads(receipt.read_text())["data"] == data
    assert "test-key" not in receipt.read_text()


@pytest.mark.parametrize(
    "fault,outcome",
    [
        ("lost", "unknown"),
        ("interrupt", "unknown"),
        ("503", "unknown"),
        ("408", "unknown"),
        ("403", "failed"),
        ("empty", "succeeded"),
        ("invalid_json", "succeeded"),
        ("invalid_id", "succeeded"),
        ("list", "succeeded"),
        ("read_forbidden", "succeeded"),
        ("read_lost", "succeeded"),
        ("wrong_id", "succeeded"),
        ("wrong_name", "succeeded"),
        ("wrong_owner", "succeeded"),
    ],
)
def test_route_creation_failure_retains_outcome_without_replay(
    tmp_path, fault, outcome
):
    calls = []
    route = {"id": 7, "name": "chat", "owner_principal_id": 1}

    def handler(request):
        calls.append(request.method)
        if request.method == "POST":
            if fault == "lost":
                raise httpx.ReadTimeout("synthetic-secret", request=request)
            if fault == "interrupt":
                raise KeyboardInterrupt
            if fault in {"403", "408", "503"}:
                return httpx.Response(int(fault), text="synthetic-secret")
            if fault == "invalid_json":
                return httpx.Response(200, text="synthetic-secret")
            response = {
                "empty": {},
                "invalid_id": {**route, "id": True},
                "list": [route],
            }.get(fault, route)
            return httpx.Response(200, json=response)
        if fault == "read_forbidden":
            return httpx.Response(403, text="synthetic-secret")
        if fault == "read_lost":
            raise httpx.ReadTimeout("synthetic-secret", request=request)
        observed = dict(route)
        for condition, field, value in [
            ("wrong_id", "id", 99),
            ("wrong_name", "name", "other"),
            ("wrong_owner", "owner_principal_id", 2),
        ]:
            if fault == condition:
                observed[field] = value
        return httpx.Response(200, json=observed)

    path = tmp_path / "failed.json"
    code, result = invoke(
        ["routes", "create", "--name", "chat", "--yes", "--result-file", str(path)],
        handler,
    )
    assert code != 0
    assert calls.count("POST") == 1
    assert set(calls) <= {"POST", "GET"}
    assert result["data"]["request_outcome"] == outcome
    assert result["errors"][0]["details"]["request_outcome"] == outcome
    if outcome != "succeeded" or fault in {
        "empty",
        "invalid_json",
        "invalid_id",
        "list",
    }:
        assert result["data"]["id"] is None
        assert calls == ["POST"]
    assert json.loads(path.read_text())["data"] == result["data"]
    assert "synthetic-secret" not in path.read_text()


@pytest.mark.parametrize("storage", ["write", "flush", "fsync", "close"])
@pytest.mark.parametrize("lost", [False, True])
def test_route_creation_storage_error_preserves_remote_facts(tmp_path, storage, lost):
    calls = []

    def handler(request):
        calls.append(request.method)
        if request.method == "POST" and lost:
            raise httpx.ReadTimeout("secret", request=request)
        return httpx.Response(200, json={"id": 7, "name": "chat"})

    with result_file_fault(storage):
        code, result = invoke(
            [
                "routes",
                "create",
                "--name",
                "chat",
                "--yes",
                "--result-file",
                str(tmp_path / "result.json"),
            ],
            handler,
        )
    assert code != 0
    assert calls.count("POST") == 1
    assert result["data"]["request_outcome"] == ("unknown" if lost else "succeeded")
    assert result["errors"][0]["code"] == (
        "write_outcome_unknown" if lost else "result_file_write_failed"
    )
    if lost:
        assert "result_file_error" in result["errors"][0]["details"]
    assert "synthetic-storage-secret" not in json.dumps(result)


def test_route_creation_existing_receipt_prevents_requests(tmp_path):
    path = tmp_path / "existing.json"
    path.write_text("original evidence")
    calls = []
    code, _ = invoke(
        ["routes", "create", "--name", "chat", "--yes", "--result-file", str(path)],
        lambda request: calls.append(request),
    )
    assert code != 0
    assert calls == []
    assert path.read_text() == "original evidence"


@pytest.mark.parametrize("preflight", [False, True])
def test_route_creation_deadline_preserves_submission_fact(preflight):
    calls = []

    def handler(request):
        calls.append(request.method)
        return httpx.Response(200, json={"id": 7, "name": "chat"})

    target = "validate_read_deadline_runtime" if preflight else "bounded_read"
    error = DependencyError("timer unavailable") if preflight else ReadDeadlineExpired()
    with patch(f"gpustack_ctl.resources.write_workflow.{target}", side_effect=error):
        code, result = invoke(["routes", "create", "--name", "chat", "--yes"], handler)
    assert code != 0
    assert calls == ([] if preflight else ["POST"])
    if not preflight:
        assert result["data"]["request_outcome"] == "succeeded"
        assert result["errors"][0]["details"]["reason"] == "observation_timeout"
