from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from gpustack_ctl.core.errors import ValidationError
from gpustack_ctl.models.configuration_snapshot import (
    SNAPSHOT_VERSION,
    create_snapshot,
    load_snapshot,
    validate_snapshot,
)


def _model() -> dict:
    return {
        "id": 10,
        "name": "demo",
        "source": "local_path",
        "local_path": "/models/demo",
        "replicas": 1,
        "backend": "vllm",
        "cluster_id": 2,
    }


def _target():
    return (
        _model(),
        {
            "server_url": "https://gpu.example",
            "organization_id": "team-a",
            "requested_organization_id": "team-a",
            "model_id": 10,
            "model_name": "demo",
            "route_id": 7,
            "route_name": "demo",
            "effective_name": "team-a/demo",
            "cluster_id": 2,
            "target_ids": [8],
        },
        [],
    )


def test_snapshot_round_trip_is_private_and_non_overwriting(tmp_path: Path):
    destination = tmp_path / "snapshot.json"
    with patch(
        "gpustack_ctl.models.configuration_snapshot.read_snapshot_target",
        return_value=_target(),
    ):
        result, warnings = create_snapshot(
            object(),
            route_name="demo",
            model_id=10,
            server_url="https://gpu.example/api",
            organization_id="team-a",
            path=str(destination),
        )
    assert [warning["code"] for warning in warnings] == ["snapshot_not_restorable"]
    loaded = load_snapshot(str(destination))
    assert loaded["snapshot_id"].startswith("snapshot-")
    assert loaded["configuration_revision"]["hash"] == loaded["configuration_hash"]
    assert destination.stat().st_mode & 0o077 == 0
    with patch(
        "gpustack_ctl.models.configuration_snapshot.read_snapshot_target",
        return_value=_target(),
    ):
        with pytest.raises(ValidationError) as caught:
            create_snapshot(
                object(),
                route_name="demo",
                model_id=10,
                server_url="https://gpu.example",
                organization_id="team-a",
                path=str(destination),
            )
    assert caught.value.details["reason"] == "snapshot_exists"
    assert result["remote_write"] is False


def test_snapshot_tampering_unknown_version_and_hash_are_rejected(tmp_path: Path):
    destination = tmp_path / "snapshot.json"
    with patch(
        "gpustack_ctl.models.configuration_snapshot.read_snapshot_target",
        return_value=_target(),
    ):
        create_snapshot(
            object(),
            route_name="demo",
            model_id=10,
            server_url="https://gpu.example",
            organization_id=None,
            path=str(destination),
        )
    payload = json.loads(destination.read_text())
    payload["configuration"]["replicas"] = 9
    destination.write_text(json.dumps(payload))
    with pytest.raises(ValidationError) as caught:
        load_snapshot(str(destination))
    assert caught.value.details["reason"] in {
        "snapshot_configuration_revision_invalid",
        "snapshot_configuration_hash_mismatch",
        "snapshot_hash_mismatch",
    }

    payload = json.loads(destination.read_text())
    payload["snapshot_version"] = SNAPSHOT_VERSION + 1
    destination.write_text(json.dumps(payload))
    with pytest.raises(ValidationError) as caught:
        validate_snapshot(payload)
    assert caught.value.details["reason"] == "unsupported_snapshot_version"


def test_snapshot_reports_missing_external_fields_without_replaying_them(
    tmp_path: Path,
):
    model = {**_model(), "description": "human note", "env": {"TOKEN": "secret"}}
    with patch(
        "gpustack_ctl.models.configuration_snapshot.read_snapshot_target",
        return_value=(model, _target()[1], []),
    ):
        result, _ = create_snapshot(
            object(),
            route_name="demo",
            model_id=10,
            server_url="https://gpu.example",
            organization_id=None,
            path=str(tmp_path / "snapshot.json"),
        )
    snapshot = result["snapshot"]
    assert "env" in snapshot["missing_configuration_fields"]
    # A credential-named variable is withheld as a secret, not replayed.
    assert snapshot["missing_field_reasons"]["env"] == "redacted_secret"
    assert "description" in snapshot["preserved_configuration_fields"]
    assert "description" not in snapshot["missing_configuration_fields"]
    assert "env" not in snapshot["configuration"]
    assert snapshot["restoration_complete"] is False
