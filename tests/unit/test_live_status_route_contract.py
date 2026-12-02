"""Live status assertions follow route identity, not inventory ordering."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from tests.live import test_cli_live_smoke as live_smoke

MATCH = {"route_id": 31, "route_name": "selected", "targets": [{"model_id": 30}]}
OTHER = {"route_id": 28, "route_name": "other", "targets": [{"model_id": 30}]}


@pytest.mark.parametrize(
    "routes,valid",
    [
        ([MATCH], True),
        ([OTHER, MATCH], True),
        ([MATCH, OTHER], True),
        ([OTHER], False),
        ([{**MATCH, "route_id": 32}], False),
        ([{**MATCH, "route_name": "other"}], False),
        ([MATCH, MATCH], False),
        ([{**MATCH, "targets": [{"model_id": 99}]}], False),
        ([{**MATCH, "targets": []}], False),
    ],
)
def test_live_status_checks_selected_route_identity_and_model_binding(routes, valid):
    case = live_smoke.LiveCLISmokeTests(methodName="runTest")
    payload = {
        "meta": {"command": "gpustackctl models status"},
        "data": {
            "routes": routes,
            "model": {"id": 30, "replicas": 1},
            "instance_summary": {"count": 1},
        },
    }
    with (
        patch.object(case, "_require_live_route", return_value="selected"),
        patch.object(case, "_run_cli_json", return_value=payload) as invoke,
        patch.object(case, "_get_route", return_value={"id": 31, "name": "selected"}),
    ):
        if valid:
            case.test_models_status()
        else:
            with pytest.raises(AssertionError):
                case.test_models_status()
    invoke.assert_called_once_with("models", "status", "--route", "selected")
