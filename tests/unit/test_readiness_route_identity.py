from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gpustack_ctl.core.errors import APIError, DependencyError, WaitTimeoutError
from gpustack_ctl.deploy.deploy_executor import apply_deployment_plan
from gpustack_ctl.deploy.deployment_readiness import (
    lookup_route_info,
    wait_for_deployment_readiness,
)
from gpustack_ctl.deploy.readiness_observation import _route_ready
from tests.unit.test_deploy_apply import FakeClient, _build_plan


def target(route_id=93, name="expected", model_id=61, state="active"):
    return {
        "id": route_id + model_id,
        "route_id": route_id,
        "route_name": name,
        "model_id": model_id,
        "state": state,
    }


def lookup(targets, **kwargs):
    adapter = SimpleNamespace(list_items=lambda *args, **kw: targets)
    return lookup_route_info(
        adapter, model_id=61, default_route_name="expected", **kwargs
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("state", ["active", "unavailable", None])
def test_readiness_counts_only_expected_route_and_model(reverse, state):
    expected = target(state=state)
    targets = [expected, target(94, "unrelated"), target(model_id=99)]
    if reverse:
        targets.reverse()
    route, warning, observed = lookup(targets)
    assert observed and warning is None
    assert (route["name"], route["route_id"]) == ("expected", 93)
    assert route["target_count"] == 1
    assert route["targets"][0]["model_id"] == 61
    assert _route_ready(route) is (state == "active")


@pytest.mark.parametrize(
    "targets",
    [
        [target(94, "unrelated")],
        [target(model_id=99)],
        [{**target(), "route_id": None}],
        [{**target(), "route_name": None}],
        [{**target(), "model_id": None}],
    ],
)
def test_missing_expected_target_cannot_be_ready(targets):
    route, _, _ = lookup(targets)
    assert not _route_ready(route)
    assert route["targets"] == []


@pytest.mark.parametrize("reverse", [False, True])
def test_same_name_different_route_owners_are_ambiguous(reverse):
    targets = [
        {**target(), "owner_principal_id": 1},
        {**target(94), "owner_principal_id": 2},
    ]
    if reverse:
        targets.reverse()
    route, warning, observed = lookup(targets)
    assert not observed and not _route_ready(route)
    assert route["route_id"] is None
    assert warning["code"] == "route_target_identity_ambiguous"


def test_explicit_route_id_disambiguates_and_filters_model():
    route, warning, observed = lookup(
        [target(94), target(model_id=99), target(state="unavailable")],
        expected_route_id=93,
    )
    assert observed and warning is None
    assert route["route_id"] == 93 and route["target_count"] == 1
    assert not _route_ready(route)


@pytest.mark.parametrize("error", [APIError("unavailable"), DependencyError("missing")])
def test_route_summary_cannot_prove_model_target_readiness(error):
    def unavailable(*args, **kwargs):
        raise error

    adapter = SimpleNamespace(
        list_items=unavailable,
        list_items_json=lambda *args, **kwargs: [
            {"id": 93, "name": "expected", "targets": 2, "ready_targets": 1}
        ],
    )
    route, warning, observed = lookup_route_info(
        adapter, model_id=61, default_route_name="expected"
    )
    assert route["route_id"] == 93
    assert warning is not None
    assert not observed and not _route_ready(route)


@pytest.mark.parametrize("lookup_lost", [False, True])
def test_wait_pins_identity_and_requires_current_target_evidence(lookup_lost):
    model = {"id": 61, "replicas": 1, "ready_replicas": 1}

    def list_targets(*args, **kwargs):
        if lookup_lost:
            raise APIError("target lookup unavailable")
        return [target(94)]

    adapter = SimpleNamespace(
        list_items=list_targets,
        list_items_json=lambda *args, **kw: [
            {"id": 93, "name": "expected", "targets": 2, "ready_targets": 1}
        ],
        get_item=lambda *args, **kw: model,
    )
    original = lookup_route_info
    expected_ids = []

    def observe(adapter, **kwargs):
        expected_ids.append(kwargs["expected_route_id"])
        if len(expected_ids) == 1:
            return lookup([target(state="unavailable")])
        return original(adapter, **kwargs)

    with (
        patch(
            "gpustack_ctl.deploy.deployment_readiness.adapt_client",
            return_value=adapter,
        ),
        patch(
            "gpustack_ctl.deploy.deployment_readiness.lookup_route_info",
            side_effect=observe,
        ),
        patch(
            "gpustack_ctl.deploy.deployment_readiness.list_model_instances",
            return_value=[],
        ),
        patch(
            "gpustack_ctl.deploy.deployment_readiness._final_diagnostics",
            return_value=({}, None),
        ),
    ):
        with pytest.raises(WaitTimeoutError) as exc:
            wait_for_deployment_readiness(
                object(),
                initial_model=model,
                model_id=61,
                expected_replicas=1,
                default_route_name="expected",
                timeout_seconds=0.02,
                interval_seconds=0.001,
            )
    assert len(expected_ids) > 1
    assert expected_ids[0] is None
    assert all(value == 93 for value in expected_ids[1:])
    wait = exc.value.details["wait"]
    assert wait["route_lookup_observed"] is (not lookup_lost)
    assert wait["route_ready"] is (None if lookup_lost else False)


@pytest.mark.parametrize("ready", [False, True])
def test_deploy_apply_wait_is_scoped_to_planned_route(ready):
    plan = _build_plan()
    name = plan["reviewed_spec"]["name"]
    client = FakeClient(
        ready_after_model_gets=0,
        route_targets=[
            target(94, "unrelated", model_id=100),
            target(93, name, model_id=100, state="active" if ready else "unavailable"),
        ],
    )
    kwargs = dict(
        raw_plan_payload=plan,
        wait=True,
        wait_timeout_seconds=0,
        wait_interval_seconds=0.001,
        confirmed=True,
        expected_url="http://gpu.example",
    )
    if ready:
        result, _ = apply_deployment_plan(client, **kwargs)
        assert result["wait"]["completed"] is True
        assert result["route"]["route_id"] == 93
        assert result["route"]["target_count"] == 1
    else:
        with pytest.raises(WaitTimeoutError) as exc:
            apply_deployment_plan(client, **kwargs)
        assert exc.value.details["wait"]["route_ready"] is False
        assert exc.value.details["route"]["route_id"] == 93
