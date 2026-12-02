"""Incomplete recovery evidence does not forbid ordinary observation or scaling."""

from copy import deepcopy

import pytest

from tests.unit.cli_runtime_support import http_cli

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "external",
    [
        {"meta": {"owner": "platform-team"}},
        {"env": {"SERVICE_TOKEN": "scope-test-private-value"}},
    ],
)
def test_existing_configuration_has_operation_specific_limits(tmp_path, external):
    with http_cli(tmp_path) as (service, cli, _):
        service.model.update(deepcopy(external))
        observed = cli("models", "status", "--id", 10)
        assert observed["ok"] is True
        snapshot = cli(
            "models",
            "snapshot",
            "create",
            "--route",
            "demo",
            "--save-to",
            tmp_path / "snapshot.json",
        )
        saved = snapshot["data"]["snapshot"]
        assert saved["restoration_complete"] is False
        assert set(external) <= set(saved["missing_configuration_fields"])
        refused = cli(
            "models",
            "restore-plan",
            "--snapshot-file",
            tmp_path / "snapshot.json",
            expected=6,
        )
        assert refused["ok"] is False
        assert all(request.method == "GET" for request in service.wire_calls)
        service.wire_calls.clear()
        scaled = cli("models", "scale", "--yes", "--id", 10, "--replicas", 2)
        assert scaled["ok"] is True
        assert service.model["replicas"] == 2
        assert all(service.model[field] == value for field, value in external.items())
        writes = [request for request in service.wire_calls if request.method != "GET"]
        assert len(writes) == 1 and writes[0].method == "PUT"
        assert b"scope-test-private-value" not in writes[0].content


def test_unreviewed_backend_parameter_no_longer_blocks_observation_or_recovery(
    tmp_path,
):
    """An engine flag the CLI has not reviewed is configuration, not a defect."""
    with http_cli(tmp_path) as (service, cli, _):
        service.model.update(
            deepcopy({"backend_parameters": ["--unknown-runtime-option=enabled"]})
        )
        observed = cli("models", "status", "--id", 10)
        assert observed["ok"] is True
        snapshot = cli(
            "models",
            "snapshot",
            "create",
            "--route",
            "demo",
            "--save-to",
            tmp_path / "snapshot.json",
        )
        saved = snapshot["data"]["snapshot"]
        assert saved["restoration_complete"] is True
        assert saved["configuration"]["backend_parameters"] == [
            "--unknown-runtime-option=enabled"
        ]
        plan = cli(
            "models",
            "restore-plan",
            "--snapshot-file",
            tmp_path / "snapshot.json",
        )
        assert plan["ok"] is True
