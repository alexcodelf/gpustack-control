"""The default plan location and its API-surface wiring."""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from stat import S_IMODE

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gpustack_ctl.cli import build_parser
from gpustack_ctl.core.config import (
    default_state_dir,
    resolve_state_path,
    state_category_dir,
)
from gpustack_ctl.core.errors import ConfigError
from gpustack_ctl.deploy.planner.contracts import compute_plan_hash
from gpustack_ctl.output import emit
from tests.unit.cli_runtime_support import RuntimeService, http_cli
from tests.unit.deployment_cli_support import AssessedDeploymentService


class DefaultStateDirectoryTests(unittest.TestCase):
    def test_dotdir_under_home_and_env_override(self) -> None:
        self.assertEqual(
            default_state_dir({"HOME": "/home/example"}),
            Path("/home/example/.gpustackctl"),
        )
        self.assertEqual(
            default_state_dir(
                {"HOME": "/home/example", "GPUSTACKCTL_STATE_DIR": "/srv/state"}
            ),
            Path("/srv/state"),
        )

    def test_category_directory_is_private(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env = {"GPUSTACKCTL_STATE_DIR": directory}
            plans = state_category_dir("plans", env=env)
            self.assertTrue(plans.is_dir())
            self.assertEqual(S_IMODE(plans.stat().st_mode), 0o700)

    def test_omitted_path_gets_a_timestamped_name_in_the_state_dir(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env = {"GPUSTACKCTL_STATE_DIR": directory}
            moment = datetime(2026, 10, 12, 5, 44, 12, 345678, tzinfo=UTC)
            path = Path(
                resolve_state_path(
                    None, category="plans", stem="deployment-plan", env=env, now=moment
                )
            )
            self.assertEqual(path.name, "deployment-plan-20261012T054412345678Z.json")
            self.assertEqual(path.parent, Path(directory) / "plans")

    def test_same_second_runs_do_not_collide(self) -> None:
        # The name must stay unique even when two runs share a wall-clock second,
        # because save_change_plan refuses to overwrite an existing file.
        with tempfile.TemporaryDirectory() as directory:
            env = {"GPUSTACKCTL_STATE_DIR": directory}
            first = datetime(2026, 10, 12, 5, 44, 12, 1, tzinfo=UTC)
            second = datetime(2026, 10, 12, 5, 44, 12, 2, tzinfo=UTC)
            one = resolve_state_path(
                None, category="plans", stem="deployment-plan", env=env, now=first
            )
            two = resolve_state_path(
                None, category="plans", stem="deployment-plan", env=env, now=second
            )
            self.assertNotEqual(one, two)

    def test_explicit_paths_are_used_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env = {"GPUSTACKCTL_STATE_DIR": directory}
            for value in (
                "plan.json",
                "/tmp/elsewhere/plan.json",
                "nested/plan.json",
                " plan.json ",
            ):
                self.assertEqual(
                    resolve_state_path(value, category="plans", stem="x", env=env),
                    value,
                )


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize(
    ("service_type", "arguments"),
    [
        (
            AssessedDeploymentService,
            [
                "--source",
                "local_path",
                "--model",
                "/models/demo",
                "--cluster-id",
                "1",
                "--backend",
                "vllm",
            ],
        ),
        (RuntimeService, ["--model-id", "10", "--change-json", '{"replicas": 2}']),
    ],
)
def test_saved_plan_location_is_printed_and_can_be_applied(
    tmp_path, monkeypatch, service_type, arguments, explicit
):
    state = tmp_path / "state"
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(state))
    destination = tmp_path / " plan.json "
    save_arguments = ["--save-to", str(destination)] if explicit else []
    with http_cli(tmp_path, service_type()) as (_, cli, _):
        result = cli("deploy", "plan", *arguments, *save_arguments)
        saved = Path(result["meta"]["plan_file"])
        assert saved.is_file()
        assert S_IMODE(saved.stat().st_mode) == 0o600
        assert saved == destination if explicit else saved.parent == state / "plans"
        assert "plan_file" not in result["data"]
        assert compute_plan_hash(result["data"]) == result["data"]["plan_hash"]
        output = StringIO()
        emit(result, pretty=True, stream=output)
        assert f"plan_file: {saved}" in output.getvalue()
        applied = cli("deploy", "apply", "--plan-file", saved, "--confirm")
        assert applied["ok"] is True


def test_unavailable_default_directory_is_a_config_error_before_requests(
    tmp_path, monkeypatch
):
    state = tmp_path / "occupied"
    state.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(state))
    with http_cli(tmp_path, AssessedDeploymentService()) as (service, cli, _):
        result = cli(
            "deploy",
            "plan",
            "--source",
            "local_path",
            "--model",
            "/models/demo",
            "--cluster-id",
            "1",
            "--backend",
            "vllm",
            expected=3,
        )
        error = result["errors"][0]
        assert error["code"] == "config_error"
        assert error["details"]["reason"] == "state_directory_unavailable"
        assert error["details"]["path"] == str(state / "plans")
        assert error["details"]["os_error"]
        assert service.wire_calls == []


def test_state_directory_permission_failure_is_reported(tmp_path, monkeypatch):
    def deny_permissions(fd, mode):
        raise PermissionError("permission denied")

    monkeypatch.setattr("gpustack_ctl.core.config.os.fchmod", deny_permissions)
    with pytest.raises(ConfigError) as caught:
        state_category_dir("plans", env={"GPUSTACKCTL_STATE_DIR": str(tmp_path)})
    assert caught.value.details["reason"] == "state_directory_unavailable"
    assert caught.value.details["path"] == str(tmp_path / "plans")


class PlanArgumentWiringTests(unittest.TestCase):
    """A default path must not remove the ability to pass an explicit one."""

    def _parse(self, argv: list[str]):
        return build_parser().parse_args(argv)

    def test_deploy_plan_accepts_save_to_and_preserves_headless_default(self) -> None:
        explicit = self._parse(
            ["deploy", "plan", "--candidate-id", "catalog:1", "--save-to", "p.json"]
        )
        self.assertEqual(explicit.save_to, "p.json")
        omitted = self._parse(["deploy", "plan", "--candidate-id", "catalog:1"])
        self.assertIsNone(omitted.save_to)

    def test_rollout_plan_save_to_is_optional(self) -> None:
        node = build_parser()
        children = node._subparsers._group_actions[0].choices
        rollout = children["models"]._subparsers._group_actions[0].choices["rollout"]
        plan = rollout._subparsers._group_actions[0].choices["plan"]
        action = plan._option_string_actions["--save-to"]
        self.assertFalse(action.required)


if __name__ == "__main__":
    unittest.main()
