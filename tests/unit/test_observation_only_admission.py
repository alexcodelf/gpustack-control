"""A continuation without pending writes requires only observation resources."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize("replicas", [1, 2])
def test_observation_only_is_a_restriction_not_permission_to_delete(tmp_path, replicas):
    from tests.unit.recovery_workflow_support import invoke
    from tests.unit.rollout_support import Service

    service = Service(replicas)
    _, _, journal = service.prepare(tmp_path)
    before = journal.read_bytes()
    service.calls.clear()
    code, result, _ = invoke(
        service.client,
        [
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            str(journal),
            "--observation-only",
            "--confirm",
            "--allow-downtime",
            "--api-key-stdin",
        ],
        key="scoped-test",
    )
    assert code == 6
    assert (
        result["errors"][0]["details"]["reason"]
        == "rollout_observation_only_has_pending_writes"
    )
    assert journal.read_bytes() == before
    assert not any(r.method in {"POST", "PUT", "DELETE"} for r in service.calls)
