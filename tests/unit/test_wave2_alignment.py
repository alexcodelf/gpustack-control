"""Wave 2 regression tests for GPUStack v2.3.0 alignment and read budgets."""

from __future__ import annotations

import json
import time
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from gpustack.schemas.workers import Maintenance, WorkerUpdate

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.core.api_surface import public_api_surface
from gpustack_ctl.core.config import Settings
from gpustack_ctl.resources.worker_management import update_worker
from tests.unit.control_http_support import invoke

# ---------------------------------------------------------------------------
# Task 1: api_surface gpu-devices resource attribution
# ---------------------------------------------------------------------------


def test_api_surface_maps_gpu_devices_to_gpu_devices_collection() -> None:
    surface = public_api_surface()
    entry = next(
        item for item in surface["entries"] if item["command"] == "gpu-devices list/get"
    )
    assert entry["kind"] == "read"
    assert entry["resources"] == ["gpu_devices"]


# ---------------------------------------------------------------------------
# Task 2: workers update --maintenance-message aligned with Maintenance schema
# ---------------------------------------------------------------------------


def test_worker_update_sets_and_clears_maintenance_message_via_cli() -> None:
    current = {
        "id": 7,
        "name": "worker-a",
        "labels": {"rack": "r1"},
        "maintenance": {"enabled": False, "message": None},
    }
    sent_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/workers/7"
        if request.method == "PUT":
            body = json.loads(request.content)
            # Validate against upstream GPUStack 2.3.0 WorkerUpdate schema.
            parsed = WorkerUpdate.model_validate(body)
            assert parsed.maintenance == Maintenance.model_validate(body["maintenance"])
            sent_bodies.append(body)
            current.update(body)
        return httpx.Response(200, json=current)

    # 1. Enable maintenance with an explicit message.
    code, result = invoke(
        [
            "workers",
            "update",
            "--id",
            "7",
            "--maintenance",
            "enabled",
            "--maintenance-message",
            "GPU firmware upgrade",
            "--yes",
        ],
        handler,
    )
    assert code == 0, result
    assert sent_bodies[-1]["maintenance"] == {
        "enabled": True,
        "message": "GPU firmware upgrade",
    }

    # 2. Update only the message while preserving enabled=True.
    code, result = invoke(
        [
            "workers",
            "update",
            "--id",
            "7",
            "--maintenance-message",
            "Replacing NVLink cable",
            "--yes",
        ],
        handler,
    )
    assert code == 0, result
    assert sent_bodies[-1]["maintenance"] == {
        "enabled": True,
        "message": "Replacing NVLink cable",
    }

    # 3. Clear the message with an empty string while preserving enabled=True.
    code, result = invoke(
        [
            "workers",
            "update",
            "--id",
            "7",
            "--maintenance-message",
            "",
            "--yes",
        ],
        handler,
    )
    assert code == 0, result
    assert sent_bodies[-1]["maintenance"] == {
        "enabled": True,
        "message": None,
    }


def test_worker_update_maintenance_message_handles_null_existing_maintenance() -> None:
    current = {
        "id": 7,
        "name": "worker-a",
        "labels": {},
        "maintenance": None,
    }
    sent_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT":
            body = json.loads(request.content)
            WorkerUpdate.model_validate(body)
            sent_bodies.append(body)
            current.update(body)
        return httpx.Response(200, json=current)

    code, result = invoke(
        [
            "workers",
            "update",
            "--id",
            "7",
            "--maintenance-message",
            "Scheduled drain",
            "--yes",
        ],
        handler,
    )
    assert code == 0, result
    assert sent_bodies == [
        {
            "name": "worker-a",
            "labels": {},
            "maintenance": {"enabled": False, "message": "Scheduled drain"},
        }
    ]


def test_worker_update_rejects_whitespace_only_or_non_string_maintenance_message() -> (
    None
):
    calls: list[httpx.Request] = []
    code, result = invoke(
        [
            "workers",
            "update",
            "--id",
            "7",
            "--maintenance-message",
            "   ",
            "--yes",
        ],
        lambda request: calls.append(request),
    )
    assert code == 2
    assert not result["ok"]
    assert not calls

    with pytest.raises(Exception) as caught:
        update_worker(
            None,
            7,
            maintenance=True,
            maintenance_message=123,  # type: ignore[arg-type]
            yes=True,
        )
    assert "maintenance_message" in str(caught.value)


def test_worker_update_coerces_null_labels_and_checks_org_scope() -> None:
    current: dict[str, object] = {
        "id": 7,
        "name": "worker-a",
        "labels": None,
        "maintenance": None,
        "owner_principal_id": 42,
    }
    sent_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/workers/7"
        if request.method == "PUT":
            body = json.loads(request.content)
            WorkerUpdate.model_validate(body)
            sent_bodies.append(body)
            current.update(body)
        return httpx.Response(200, json=current)

    def invoke_with_org(arguments: list[str]) -> tuple[int, dict]:
        stdout, stderr = StringIO(), StringIO()
        clients: list[httpx.Client] = []

        def make_client(settings: Settings) -> SimpleNamespace:
            headers = (
                {"X-Organization-Id": settings.gpustack_organization_id}
                if settings.gpustack_organization_id
                else {}
            )
            http = httpx.Client(
                base_url="http://test-server",
                headers=headers,
                transport=httpx.MockTransport(handler),
            )
            clients.append(http)
            return SimpleNamespace(
                http_client=SimpleNamespace(get_httpx_client=lambda: http)
            )

        try:
            with (
                patch(
                    "gpustack_ctl.core.context.load_settings",
                    return_value=Settings("http://test-server", "test-key"),
                ),
                patch(
                    "gpustack_ctl.core.context.build_client", side_effect=make_client
                ),
                patch("sys.stdin", StringIO()),
                patch("sys.stdout", stdout),
                patch("sys.stderr", stderr),
            ):
                code = main([*arguments, "--output", "json"])
        finally:
            for http in clients:
                http.close()
        return code, json.loads(stdout.getvalue())

    # 1. Upstream "labels": null is coerced to {} on PUT /v2/workers/{id}.
    code, result = invoke_with_org(
        [
            "--organization-id",
            "42",
            "workers",
            "update",
            "--id",
            "7",
            "--maintenance",
            "enabled",
            "--yes",
        ]
    )
    assert code == 0, result
    assert sent_bodies == [
        {
            "name": "worker-a",
            "labels": {},
            "maintenance": {"enabled": True, "message": None},
        }
    ]

    # 2. Organization mismatch (and unverified null owner) is caught upfront before PUT.
    sent_bodies.clear()
    code, err_res = invoke_with_org(
        [
            "--organization-id",
            "99",
            "workers",
            "update",
            "--id",
            "7",
            "--maintenance",
            "disabled",
            "--yes",
        ]
    )
    assert code == 2, err_res
    assert err_res["errors"][0]["details"]["reason"] == "organization_mismatch"
    assert sent_bodies == []

    current["owner_principal_id"] = None
    code, unverified_res = invoke_with_org(
        [
            "--organization-id",
            "42",
            "workers",
            "update",
            "--id",
            "7",
            "--maintenance",
            "disabled",
            "--yes",
        ]
    )
    assert code == 2, unverified_res
    assert (
        unverified_res["errors"][0]["details"]["reason"]
        == "organization_scope_unverified"
    )
    assert sent_bodies == []


# ---------------------------------------------------------------------------
# Task 4: read-timeout wired onto capabilities, access show, routes policy get
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["capabilities"],
        ["access", "show", "--route", "demo"],
        ["routes", "policy", "get", "--id", "7"],
    ],
)
def test_readonly_commands_register_and_enforce_read_timeout(argv: list[str]) -> None:
    assert build_parser().parse_args(argv).read_timeout == 30.0
    calls: list[httpx.Request] = []

    def slow_read(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        time.sleep(0.1)
        return httpx.Response(200, json={"items": []})

    code, result = invoke([*argv, "--read-timeout", "0.02"], slow_read)
    assert code == 4
    assert result["errors"][0]["code"] == "read_timeout"
    assert result["errors"][0]["details"]["complete"] is False
    assert not result["ok"]
    assert calls and all(request.method == "GET" for request in calls)


@pytest.mark.parametrize(
    "argv",
    [
        ["capabilities", "--local"],
        ["access", "show", "--route", "demo"],
        ["routes", "policy", "get", "--id", "7"],
    ],
)
def test_readonly_commands_reject_invalid_read_timeout_before_io(
    argv: list[str],
) -> None:
    calls: list[httpx.Request] = []
    code, result = invoke(
        [*argv, "--read-timeout", "0"],
        lambda request: calls.append(request),
    )
    assert code == 2
    assert not result["ok"]
    assert not calls


def test_capabilities_local_skips_signal_deadline_wrapper() -> None:
    stdout = StringIO()
    with (
        patch("gpustack_ctl.cli.bounded_read") as bounded,
        patch("sys.stdout", stdout),
        patch("sys.stderr", StringIO()),
    ):
        code = main(["capabilities", "--local", "--no-input", "--output", "json"])
    assert code == 0
    bounded.assert_not_called()
    payload = json.loads(stdout.getvalue())
    assert payload["ok"] is True
    assert payload["data"]["scope"]["local"] is True
    entries = payload["data"]["environment"]["capabilities"]["cli"]["api_surface"][
        "entries"
    ]
    gpu_entry = next(e for e in entries if e["command"] == "gpu-devices list/get")
    assert gpu_entry["resources"] == ["gpu_devices"]


@pytest.mark.parametrize(
    "argv",
    [
        ["access", "create", "--route", "demo"],
        ["access", "revoke", "--id", "7"],
        ["routes", "policy", "set", "--id", "7", "--policy", "public"],
    ],
)
def test_write_subcommands_do_not_accept_read_timeout(argv: list[str]) -> None:
    calls: list[httpx.Request] = []
    code, _ = invoke(
        [*argv, "--yes", "--read-timeout", "1"],
        lambda request: calls.append(request),
    )
    assert code == 2
    assert not calls
