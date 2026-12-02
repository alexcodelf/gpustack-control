"""Retired route mutation must not appear in current execution handoffs."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

from gpustack_ctl.cli import main
from gpustack_ctl.core.config import Settings
from tests.unit.test_deploy_apply import FakeClient, _build_plan

ROOT = Path(__file__).resolve().parents[2]


def test_accepted_create_with_missing_id_keeps_facts_and_only_current_steps():
    client = FakeClient()
    original_create = client.models.create

    def create_without_id(payload):
        response = original_create(payload)
        response.pop("id")
        return response

    client.models.create = create_without_id
    output = StringIO()
    with (
        patch(
            "gpustack_ctl.core.context.load_settings",
            return_value=Settings("http://gpu.example", "key"),
        ),
        patch("gpustack_ctl.core.context.build_client", return_value=client),
        patch("sys.stdin", StringIO()),
        patch("sys.stdout", output),
        patch("sys.stderr", StringIO()),
    ):
        code = main(
            [
                "deploy",
                "apply",
                "--plan-json",
                json.dumps(_build_plan()),
                "--confirm",
                "--output",
                "json",
            ]
        )
    result = json.loads(output.getvalue())
    assert code == 4, result
    assert result["errors"][0]["code"] == "write_observation_failed"
    detail = result["errors"][0]["details"]
    assert detail["request_outcome"] == "succeeded"
    assert detail["partial_success"] is True
    assert detail["created_resources"]["model"].get("id") is None
    assert detail["reconciliation"]["model"]["id"] == 100
    assert client.models.create_calls == 1
    assert len(client.models.created_items) == 1
    assert client.models.deleted_ids == []
    assert detail["incomplete_steps"] == [
        "create_response_confirmation",
        "configuration_verification",
        "route_observation",
    ]
    assert "route_mutation" not in json.dumps(result)


@pytest.mark.parametrize(
    "name",
    [
        "specs/agent-control-mvp.md",
        "specs/gpustack-cli-mvp-spec.md",
        "specs/gpustack-cli-mvp-spec.zh-CN.md",
    ],
)
def test_current_architecture_lists_configuration_readback_not_retired_route_mutation(
    name,
):
    text = (ROOT / "docs" / name).read_text()
    assert "deployment_route_mutation.py" not in text
    assert "creation_verification.py" in text
    assert (ROOT / "src/gpustack_ctl/deploy/creation_verification.py").is_file()
