"""Read-only command budgets never wrap writes or return partial inventories."""

import time

import httpx
import pytest

from gpustack_ctl.cli import build_parser
from tests.unit.control_http_support import invoke


@pytest.mark.parametrize(
    "group",
    ["api-keys", "route-targets", "workers", "gpu-devices", "routes", "clusters"],
)
@pytest.mark.parametrize("command", ["list", "get"])
def test_inventory_commands_share_explicit_read_budget(group, command):
    args = [group, command, *(["--id", "7"] if command == "get" else [])]
    assert build_parser().parse_args(args).read_timeout == 30.0
    calls = []

    def slow_read(request):
        calls.append(request)
        time.sleep(0.1)
        return httpx.Response(200, json={"items": []})

    code, result = invoke([*args, "--read-timeout", "0.02"], slow_read)
    assert code == 4
    assert result["errors"][0]["code"] == "read_timeout"
    assert result["errors"][0]["details"]["complete"] is False
    assert not result["ok"]
    assert all(r.method == "GET" for r in calls)


@pytest.mark.parametrize("seconds", ["0", "-1", "nan", "inf", "bad"])
@pytest.mark.parametrize(
    "args",
    [
        ["api-keys", "list"],
        ["routes", "list"],
        ["routes", "get", "--id", "7"],
        ["clusters", "list"],
        ["clusters", "get", "--id", "7"],
    ],
)
def test_invalid_read_budget_is_rejected_before_io(seconds, args):
    calls = []
    code, result = invoke(
        [*args, "--read-timeout", seconds],
        lambda request: calls.append(request),
    )
    assert code == 2
    assert not result["ok"]
    assert not calls


@pytest.mark.parametrize(
    "args",
    [
        ["api-keys", "get", "--id", "1"],
        ["routes", "list"],
        ["clusters", "list"],
    ],
)
def test_budget_covers_all_pages_without_partial_success(args):
    calls = []

    def pages(request):
        calls.append(request)
        page = int(request.url.params.get("page", "1"))
        time.sleep(0.12)
        return httpx.Response(
            200,
            json={
                "items": [{"id": page}],
                "pagination": {"page": page, "perPage": 1, "totalPage": 3, "total": 3},
            },
        )

    code, result = invoke([*args, "--read-timeout", "0.2"], pages)
    assert code == 4
    assert result["errors"][0]["code"] == "read_timeout"
    assert result["errors"][0]["details"]["complete"] is False
    assert len(calls) == 2
    assert not result["data"]


def test_worker_get_uses_exact_endpoint_instead_of_collection():
    calls = []

    def worker(request):
        calls.append((request.method, request.url.path))
        if request.url.path == "/v2/workers/7":
            return httpx.Response(
                200, json={"id": 7, "name": "worker-seven", "token": "secret"}
            )
        return httpx.Response(403)

    code, result = invoke(["workers", "get", "--id", "7"], worker)
    assert code == 0
    assert result["data"]["resource"]["id"] == 7
    assert "secret" not in str(result)
    assert calls == [("GET", "/v2/workers/7")]


@pytest.mark.parametrize(
    "args",
    [
        ["api-keys", "delete", "--id", "7"],
        ["routes", "create", "--name", "new-route"],
        ["routes", "update", "--id", "7", "--name", "new-name"],
        ["routes", "delete", "--id", "7"],
        ["workers", "update", "--id", "7", "--maintenance", "enabled"],
        ["route-targets", "update", "--id", "7", "--weight", "10"],
        ["route-targets", "delete", "--id", "7"],
    ],
)
def test_read_deadline_option_is_not_accepted_for_writes(args):
    calls = []
    code, _ = invoke(
        [*args, "--yes", "--read-timeout", "1"],
        lambda request: calls.append(request),
    )
    assert code == 2
    assert not calls


@pytest.mark.parametrize("response_id", [None, 8, True, "7"])
def test_worker_get_rejects_unverified_response_identity(response_id):
    code, result = invoke(
        ["workers", "get", "--id", "7"],
        lambda request: httpx.Response(200, json={"id": response_id}),
    )
    assert code == 4
    assert result["errors"][0]["code"] == "worker_identity_unverified"
    assert not result["data"]


def test_watch_stream_is_not_killed_by_read_timeout():
    import json
    from io import StringIO
    from types import SimpleNamespace
    from unittest.mock import patch

    from gpustack_ctl.cli import main
    from gpustack_ctl.core.config import Settings

    class SlowIdleWatchStream(httpx.SyncByteStream):
        def __iter__(self):
            time.sleep(0.08)
            raise httpx.ReadTimeout("idle watch stream")

    def slow_watch_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/workers"
        assert request.url.params.get("watch") == "true"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=SlowIdleWatchStream(),
            request=request,
        )

    stdout, stderr = StringIO(), StringIO()
    with httpx.Client(
        base_url="http://test-server",
        transport=httpx.MockTransport(slow_watch_handler),
    ) as http:
        client = SimpleNamespace(
            http_client=SimpleNamespace(get_httpx_client=lambda: http)
        )
        with (
            patch(
                "gpustack_ctl.core.context.load_settings",
                return_value=Settings("http://test-server", "test-key"),
            ),
            patch("gpustack_ctl.core.context.build_client", return_value=client),
            patch("sys.stdin", StringIO()),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
        ):
            code = main(
                [
                    "workers",
                    "list",
                    "--watch",
                    "--read-timeout",
                    "0.02",
                    "--watch-timeout",
                    "0.5",
                    "--output",
                    "jsonl",
                ]
            )
    assert code == 0, stdout.getvalue() + stderr.getvalue()
    events = [
        json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()
    ]
    assert not any(
        event.get("data", {}).get("code") == "read_timeout" for event in events
    )
    end_events = [event for event in events if event.get("type") == "end"]
    assert len(end_events) == 1
    assert end_events[0]["data"]["reason"] == "watch_timeout"
