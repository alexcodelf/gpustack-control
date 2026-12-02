import copy
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.core.read_deadline import ReadDeadlineExpired
from tests.unit.control_http_support import invoke


@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "peer_not_cleared",
        "membership",
        "configuration",
        "lost",
        "later_page",
        "missing",
        "peer_changed",
        "same_codes",
    ],
)
def test_fallback_covers_route_effects(clear, fault):
    selected = ["5xx"] if fault == "same_codes" else ["4xx"] if clear else None
    targets = [
        {
            "id": 6,
            "route_id": 3,
            "model_id": 1,
            "weight": 0,
            "fallback_status_codes": ["5xx"],
        },
        {
            "id": 7,
            "route_id": 3,
            "model_id": 2,
            "weight": 0,
            "fallback_status_codes": selected,
        },
    ]
    writes = []
    scans = 0

    def handler(request):
        nonlocal scans
        if request.method == "POST":
            writes.append(request.url.path)
            if fault == "lost":
                raise httpx.ReadTimeout("secret", request=request)
            if not clear and fault not in {"peer_not_cleared", "same_codes"}:
                targets[0]["fallback_status_codes"] = None
            targets[1]["fallback_status_codes"] = None if clear else ["5xx"]
            if fault == "peer_changed":
                targets[0]["weight"] = 10
            return httpx.Response(200, json=targets[1])
        assert request.url.path == "/v2/model-route-targets"
        if "route_id" not in request.url.params:
            return httpx.Response(
                200,
                json={
                    "items": copy.deepcopy(targets),
                    "pagination": {"page": 1, "totalPage": 1},
                },
            )
        page = int(request.url.params.get("page", 1))
        if page == 1:
            scans += 1
        observed = copy.deepcopy(targets)
        if scans >= 2 and not writes:
            if fault == "membership":
                observed.append({"id": 8, "route_id": 3, "model_id": 3, "weight": 0})
            if fault == "configuration":
                observed[0]["weight"] = 2
        if writes and fault == "missing":
            observed = observed[1:]
        if writes and fault == "later_page" and page == 2:
            return httpx.Response(403, text="secret")
        return httpx.Response(
            200,
            json={
                "items": observed[page - 1 : page],
                "pagination": {"page": page, "totalPage": len(observed)},
            },
        )

    flags = ["--clear"] if clear else ["--status-code", "5xx"]
    code, result = invoke(
        ["route-targets", "set-fallback", "--id", "7", *flags, "--yes"], handler
    )
    success = fault in {None, "same_codes"} or (clear and fault == "peer_not_cleared")
    assert (code == 0) == success
    assert len(writes) == (0 if fault in {"membership", "configuration"} else 1)
    data = result["data"]
    assert data["route_id"] == 3
    assert len(data["observed_before"]) == 2
    if success:
        assert data["observation"]["status"] == "verified"
        assert len(data["observed_targets"]) == 2
    elif writes:
        assert data["request_outcome"] == (
            "unknown" if fault == "lost" else "succeeded"
        )
        if fault == "later_page":
            assert len(data["observed_targets"]) == 1


@pytest.mark.parametrize("expire_at", [1, 2, 3])
def test_fallback_observation_budget_is_not_reset_per_page(expire_at):
    writes = []
    budgets = []
    target = {"id": 7, "route_id": 3, "fallback_status_codes": None}

    def handler(request):
        if request.method == "POST":
            writes.append(request)
            target["fallback_status_codes"] = ["5xx"]
            return httpx.Response(200, json=target)
        return httpx.Response(
            200, json={"items": [target], "pagination": {"totalPage": 1}}
        )

    def bounded(seconds, operation):
        budgets.append(seconds)
        if len(budgets) == expire_at:
            raise ReadDeadlineExpired()
        return operation()

    with patch(
        "gpustack_ctl.resources.route_target_management.bounded_read",
        side_effect=bounded,
    ):
        code, result = invoke(
            [
                "route-targets",
                "set-fallback",
                "--id",
                "7",
                "--status-code",
                "5xx",
                "--yes",
            ],
            handler,
        )
    assert code != 0
    assert budgets == [10.0] * expire_at
    assert len(writes) == (1 if expire_at == 3 else 0)
    assert result["data"]["request_outcome"] == (
        "succeeded" if expire_at == 3 else "not_sent"
    )


def test_concurrent_overwritten_assignment_is_not_claimed_as_prevented():
    targets = [
        {"id": 6, "route_id": 3, "fallback_status_codes": None},
        {"id": 7, "route_id": 3, "fallback_status_codes": None},
    ]
    writes = []

    def handler(request):
        if request.method == "POST":
            writes.append(request)
            # A writer commits after preflight. Server then overwrites that
            # intermediate value, so CLI cannot observe or prove it absent.
            targets[0]["fallback_status_codes"] = ["4xx"]
            targets[0]["fallback_status_codes"] = None
            targets[1]["fallback_status_codes"] = ["5xx"]
            return httpx.Response(200, json=targets[1])
        return httpx.Response(
            200, json={"items": copy.deepcopy(targets), "pagination": {"totalPage": 1}}
        )

    code, result = invoke(
        ["route-targets", "set-fallback", "--id", "7", "--status-code", "5xx", "--yes"],
        handler,
    )
    assert code == 0
    assert len(writes) == 1
    assert result["data"]["observation"]["status"] == "verified"
