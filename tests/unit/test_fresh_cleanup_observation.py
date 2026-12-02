"""Automatic cascade cleanup must not be mislabeled an explicit command pass."""

from types import SimpleNamespace
from unittest.mock import Mock

from tests.live.fresh_cli_cases import cleanup_keys_and_routes


def test_cascaded_route_is_observed_absent_without_delete_or_pass(monkeypatch):
    route = {"id": 71, "name": "gpustackctl-fresh-test-model"}
    run = SimpleNamespace(
        state={"owned": {"routes": {"model": route}}, "facts": {}},
        data=Mock(side_effect=AssertionError("No GET on an already absent route")),
        case=Mock(side_effect=AssertionError("Absence is not a positive command case")),
        persist=Mock(),
    )
    monkeypatch.setattr("tests.live.fresh_cli_cases.get_items", lambda *_: [])
    cleanup_keys_and_routes(run)
    assert route["deleted"] is True
    run.data.assert_not_called()
    run.case.assert_not_called()
    assert (
        run.state["facts"]["cleanup_observations"][0]["explicit_delete_executed"]
        is False
    )
