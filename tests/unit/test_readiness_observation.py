from __future__ import annotations

from gpustack_ctl.deploy.readiness_observation import observe_readiness


def test_observe_readiness_requires_model_and_route_readiness() -> None:
    observation = observe_readiness(
        {"replicas": 1, "ready_replicas": 1},
        {"target_count": 1, "ready_target_count": 1},
        expected_replicas=1,
        route_lookup_observed=True,
    )

    assert observation.ready
    assert observation.as_progress_fields() == {
        "model_ready": True,
        "route_ready": True,
        "route_lookup_observed": True,
    }


def test_observe_readiness_preserves_unknown_route_observation() -> None:
    observation = observe_readiness(
        {"replicas": 1, "ready_replicas": 1},
        {"target_count": 0, "ready_target_count": None},
        expected_replicas=1,
        route_lookup_observed=False,
    )

    assert observation.model_ready
    assert observation.route_ready is None
    assert not observation.ready


def test_observe_readiness_accepts_active_target_when_count_is_derived() -> None:
    observation = observe_readiness(
        {"replicas": 1, "ready_replicas": 1},
        {"target_count": 1, "targets": [{"state": "active"}]},
        expected_replicas=1,
        route_lookup_observed=True,
    )

    assert observation.ready
