"""Exercise control commands through the real CLI, adapter and HTTP transport."""

import json
from io import StringIO

import httpx
import pytest

from gpustack_ctl.output import print_pretty
from tests.unit.control_http_support import invoke


def test_empty_model_table_is_printable():
    stream = StringIO()
    print_pretty(
        {
            "ok": True,
            "meta": {"command": "gpustackctl models list"},
            "data": {"models": []},
        },
        stream=stream,
    )
    assert "No deployed models" in stream.getvalue()


@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize(
    "fault", [None, "timeout", "lost", "503", "observe", "mismatch", "interrupt"]
)
def test_fallback_http_roundtrip(clear, fault):
    calls = []
    bodies = []
    desired = None if clear else ["5xx"]
    current = {"id": 7, "route_id": 3, "fallback_status_codes": ["4xx"]}

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.method == "POST":
            bodies.append(json.loads(request.content))
            assert request.url.path == "/v2/model-route-targets/7/set-fallback"
            assert json.loads(request.content) == {"fallback_status_codes": desired}
            if fault == "timeout":
                raise httpx.ReadTimeout("private server error", request=request)
            if fault == "interrupt":
                raise KeyboardInterrupt
            if fault == "503":
                return httpx.Response(503, text="private server error")
            if fault != "mismatch":
                current["fallback_status_codes"] = desired
            if fault == "lost":
                raise httpx.RemoteProtocolError("private server error", request=request)
            return httpx.Response(200, json=current)
        assert request.method == "GET"
        assert request.url.path == "/v2/model-route-targets"
        if any(method == "POST" for method, _ in calls) and fault == "observe":
            return httpx.Response(403, text="private server error")
        return httpx.Response(
            200, json={"items": [current], "pagination": {"page": 1, "totalPage": 1}}
        )

    flags = ["--clear"] if clear else ["--status-code", "5xx"]
    code, result = invoke(
        ["route-targets", "set-fallback", "--id", "7", *flags, "--yes"], handler
    )
    assert sum(method == "POST" for method, _ in calls) == 1
    assert bodies == [{"fallback_status_codes": desired}]
    assert "private server error" not in json.dumps(result)
    if fault:
        assert code != 0
        details = result["errors"][0]["details"]
        assert details["request_outcome"] == (
            "succeeded" if fault in {"observe", "mismatch"} else "unknown"
        )
        assert details["id"] == 7
    else:
        assert code == 0
        assert result["data"]["observation"]["status"] == "verified"
        assert result["data"]["resource"].get("fallback_status_codes") == desired


@pytest.mark.parametrize(
    "flags", [[], ["--status-code", "503"], ["--clear", "--status-code", "5xx"]]
)
def test_fallback_invalid_options_make_no_requests(flags):
    calls = []
    code, _ = invoke(
        ["route-targets", "set-fallback", "--id", "7", *flags, "--yes"],
        lambda request: calls.append(request),
    )
    assert code != 0
    assert not calls


@pytest.mark.parametrize(
    "flags",
    [
        ["--maintenance", "disabled"],
        ["--maintenance-message", "upgrading"],
    ],
)
@pytest.mark.parametrize("fault", [None, "changed", "mismatch", "timeout"])
def test_worker_update_preserves_raw_writable_fields(flags, fault):
    calls = []
    bodies = []
    current = {
        "id": 7,
        "name": "local",
        "labels": {"token": "placement-label"},
        "maintenance": {"enabled": True, "message": "repair"},
    }
    expected = dict(current)
    if flags[0] == "--maintenance":
        expected["maintenance"] = {"enabled": False, "message": "repair"}
    if flags[0] == "--maintenance-message":
        expected["maintenance"] = {"enabled": True, "message": "upgrading"}

    def handler(request):
        calls.append(request.method)
        assert request.url.path == "/v2/workers/7"
        if request.method == "PUT":
            bodies.append(json.loads(request.content))
            assert json.loads(request.content) == {
                key: expected[key] for key in ("name", "labels", "maintenance")
            }
            if fault == "timeout":
                raise httpx.ReadTimeout("timeout", request=request)
            if fault == "mismatch":
                current["name"] = "unexpected-other-name"
            else:
                current.update(expected)
        elif fault == "changed" and calls.count("GET") == 2:
            current["labels"] = {"token": "concurrent-change"}
        return httpx.Response(200, json=current)

    code, result = invoke(["workers", "update", "--id", "7", *flags, "--yes"], handler)
    assert calls.count("PUT") == (0 if fault == "changed" else 1)
    assert bodies == (
        []
        if fault == "changed"
        else [{key: expected[key] for key in ("name", "labels", "maintenance")}]
    )
    if fault:
        assert code != 0
        details = result["errors"][0]["details"]
        if fault != "changed":
            assert details["request_outcome"] == (
                "unknown" if fault == "timeout" else "succeeded"
            )
    else:
        assert code == 0
        assert result["data"]["observation"]["status"] == "verified"
        assert "placement-label" not in json.dumps(result)


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--maintenance-message", "   "],
    ],
)
def test_invalid_worker_update_values_fail_validation_without_requests(flags):
    calls = []
    code, result = invoke(
        ["workers", "update", "--id", "7", *flags, "--yes"],
        lambda request: calls.append(request),
    )
    assert code == 2
    error = result["errors"][0]
    assert error["code"] == "validation_error"
    assert "maintenance" in error["message"]
    assert calls == []


@pytest.mark.parametrize(
    ("flags", "flag_name"),
    [
        (["--labels-json", '{"a":1}'], "--labels-json"),
        (["--new-name", "renamed"], "--new-name"),
    ],
)
def test_pruned_worker_update_flags_are_rejected_by_parser(flags, flag_name):
    calls = []
    code, result = invoke(
        ["workers", "update", "--id", "7", *flags, "--yes"],
        lambda request: calls.append(request),
    )
    assert code == 2
    error = result["errors"][0]
    assert error["code"] == "argument_error"
    assert "unrecognized argument" in error["message"]
    assert flag_name in error["message"]
    assert calls == []


def test_cluster_output_strips_credentials_embedded_in_configuration_urls():
    marker = "FAKE_AUDIT_PASSWORD"
    cluster = {
        "id": 7,
        "name": "local",
        "worker_config": {
            "tools_download_base_url": f"https://probe:{marker}@mirror.invalid/tools",
            "cache_dir": "/srv/cache",
        },
    }

    def handler(request):
        return httpx.Response(200, json=cluster)

    code, result = invoke(["clusters", "get", "--id", "7"], handler)

    assert code == 0
    assert marker not in json.dumps(result)
    assert "/srv/cache" in json.dumps(result)


class _ReadOnlyFleetService:
    """Wire double for retained worker/backend reads; any write fails the test."""

    drop_put_response = False
    drop_delete_response = False
    drop_inference_response = False

    def __init__(self):
        self.calls: list[tuple[str, str]] = []
        self.worker = {
            "id": 7,
            "name": "local",
            "labels": {"zone": "az1"},
            "maintenance": {"enabled": False, "message": None},
        }

    def handler(self, request):
        self.calls.append((request.method, request.url.path))
        if request.method != "GET":
            raise AssertionError(f"unexpected write {request.method} {request.url}")
        if request.url.path == "/v2/workers/7":
            return httpx.Response(200, json=self.worker)
        if request.url.path == "/v2/inference-backends":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": 3,
                            "backend_name": "vLLM",
                            "backend_source": "built_in",
                            "is_built_in": True,
                        }
                    ],
                    "pagination": {"page": 1, "totalPage": 1},
                },
            )
        return httpx.Response(404, json={"message": "not mocked"})


@pytest.mark.slow
def test_retained_fleet_commands_cross_subprocess_and_http(tmp_path):
    from tests.unit.cli_runtime_support import http_cli

    service = _ReadOnlyFleetService()
    with http_cli(tmp_path, service) as (_, cli, _):
        result = cli(
            "workers",
            "update",
            "--id",
            "7",
            "--maintenance",
            "enabled",
            "--maintenance-message",
            "GPU drain",
            "--dry-run",
            "--no-input",
        )
        assert result["data"]["dry_run"] is True
        assert result["data"]["request_outcome"] == "not_sent"
        assert "GPU drain" in json.dumps(result["data"])
        assert all(method == "GET" for method, _ in service.calls)

        result = cli("backends", "list", "--no-input")
        assert [item["backend_name"] for item in result["data"]["items"]] == ["vLLM"]
        assert ("GET", "/v2/inference-backends") in service.calls
        assert all(method == "GET" for method, _ in service.calls)
