"""Check current runnable documentation, including complete plan/apply examples."""

from __future__ import annotations

import io
import json
import re
import shlex
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from gpustack_ctl.cli import build_parser
from gpustack_ctl.core.config import Settings, save_config_profile
from gpustack_ctl.core.errors import ArgumentError
from tests.unit.cli_runtime_support import http_cli
from tests.unit.deployment_cli_support import AssessedDeploymentService

ROOT = Path(__file__).resolve().parents[2]
CURRENT_DOCS = [
    "README.md",
    "README.zh-CN.md",
    "docs/guides/quickstart.md",
    "docs/guides/quickstart.zh-CN.md",
    "docs/guides/model-ops-guide.md",
    "docs/specs/agent-control-mvp.md",
    "docs/specs/gpustack-cli-mvp-spec.md",
    "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
    "docs/contracts/cli-command-contract.md",
    "docs/contracts/cli-command-contract.zh-CN.md",
    "skills/gpustack-model-ops/references/installation.md",
    "skills/gpustack-model-ops/references/api-boundary.md",
    "skills/gpustack-model-ops/references/execution.md",
    "skills/gpustack-model-ops/references/hardware-and-network.md",
    "skills/gpustack-model-ops/references/deployment.md",
    "skills/gpustack-model-ops/references/models-and-logs.md",
    "skills/gpustack-model-ops/references/access.md",
    "skills/gpustack-model-ops/references/tuning.md",
    "skills/gpustack-model-ops/references/maintenance.md",
    "docs/specs/deployment-observation-spec.md",
    "docs/specs/deployment-observation-spec.zh-CN.md",
    "docs/specs/model-evaluation.md",
    "docs/specs/model-evaluation.zh-CN.md",
]
# Uppercase placeholders in runnable recipes are substituted with realistic values
# so the line is parsed instead of skipped. Lines with unknown placeholders are
# still skipped, so extend this map when a document introduces a new one.
EXAMPLE_VALUES = {
    "MODEL_ID": "10",
    "CLUSTER_ID": "1",
    "WORKER_ID": "3",
    "INSTANCE_ID": "42",
    "FILE_ID": "5",
    "ROUTE_ID": "8",
    "TARGET_ID": "12",
    "PROVIDER_ID": "2",
    "KEY_ID": "7",
    "API_KEY_ID": "7",
    "BACKEND": "vllm",
    "ROUTE": "review-route",
    "NAME": "dev",
    "QUERY": "Qwen/Qwen3-8B",
    "ABSOLUTE_PATH": "/data/models/Qwen3-8B",
    "PLAN": "plan.json",
    "PLAN_FILE": "plan.json",
    "BASELINE": "baseline-snapshot.json",
    "SNAPSHOT_FILE": "baseline-snapshot.json",
    "RECEIPT": "runtime-receipt.json",
    "ROLLOUT": "rollout.json",
}


def shell_blocks(path):
    text = (
        (ROOT / path)
        .read_text(encoding="utf-8")
        .split("## Historical Stage Evidence", 1)[0]
    )
    for match in re.finditer(r"```(?:sh|bash)\n(.*?)```", text, re.S):
        yield match.group(1), text[: match.start()].rstrip().endswith("Wrong:")


def commands(block):
    for line in block.replace("\\\n", " ").splitlines():
        if not line.strip().startswith("gpustackctl "):
            continue
        # Usage grammar is not a runnable recipe. Explicit Wrong: examples are tested separately.
        if "..." in line or re.search(r"<[^>]+>|\[--|\((?:--|[A-Z])", line):
            continue
        args = shlex.split(line, comments=True)[1:]
        if any(
            re.fullmatch(r"[A-Z][A-Z0-9_]*", arg) and arg not in EXAMPLE_VALUES
            for arg in args
        ):
            continue
        args = [EXAMPLE_VALUES.get(arg, arg) for arg in args]
        for token in ("|", ">", "<", ">>", "&&"):
            if token in args:
                args = args[: args.index(token)]
        yield args


@pytest.mark.parametrize("path", CURRENT_DOCS)
def test_current_runnable_examples_match_public_parser_and_effect_preconditions(path):
    root = build_parser()
    count = 0
    for block, negative in shell_blocks(path):
        for argv in commands(block):
            count += 1
            if negative:
                with pytest.raises(ArgumentError):
                    root.parse_args(argv)
                continue
            if "--help" in argv or "--version" in argv:
                with redirect_stdout(io.StringIO()), pytest.raises(SystemExit) as error:
                    root.parse_args(argv)
                assert error.value.code == 0
                continue
            args = root.parse_args(argv)
            assert hasattr(args, "handler"), (path, argv)
            # A change plan may take its model ID from --baseline-snapshot;
            # a new deployment plan must name its cluster.
            if (
                args.command_path == ("deploy", "plan")
                and args.model_id is None
                and args.baseline_snapshot is None
            ):
                assert args.cluster is not None, (path, argv)
            if args.command_path == ("deploy", "apply"):
                assert args.confirm, (path, argv)
            assert "--selection" not in argv
    assert count > 0, path


@pytest.mark.parametrize(
    "path",
    [
        "docs/specs/agent-control-mvp.md",
        "docs/specs/gpustack-cli-mvp-spec.md",
        "docs/specs/gpustack-cli-mvp-spec.zh-CN.md",
        "docs/contracts/cli-command-contract.md",
        "docs/contracts/cli-command-contract.zh-CN.md",
    ],
)
def test_documented_plan_apply_workflow_runs_against_loopback_only(path, tmp_path):
    block = next(
        block
        for block, negative in shell_blocks(path)
        if not negative
        and "deploy plan" in block
        and "deploy apply" in block
        and "--save-to" in block
        and "--result-file" in block
    )
    service = AssessedDeploymentService()
    results = []
    receipt_path = None
    with http_cli(tmp_path, service) as (_, cli, env):
        save_config_profile(
            profile="dev",
            settings=Settings(env["GPUSTACK_URL"], env["GPUSTACK_API_KEY"]),
            path=tmp_path / "gpustackctl/config.toml",
        )
        for argv in commands(block):
            args = build_parser().parse_args(argv)
            if args.command_path not in {("deploy", "plan"), ("deploy", "apply")}:
                continue  # The model/cluster is selected before this deployment workflow.
            argv = list(argv)
            for flag in ("--save-to", "--plan-file", "--result-file"):
                if flag in argv:
                    index = argv.index(flag) + 1
                    argv[index] = str(tmp_path / Path(argv[index]).name)
            if args.command_path == ("deploy", "apply"):
                receipt_path = Path(argv[argv.index("--result-file") + 1])
                argv.extend(["--wait-timeout", "2", "--wait-interval", "0.01"])
            results.append(cli(*argv))
    assert len(results) == 2
    planned, applied = results
    assert planned["data"]["status"] == "ready"
    assert applied["data"]["verification"]["configuration"] == "matched"
    assert applied["data"]["wait"]["completed"] is True
    assert receipt_path is not None
    assert json.loads(receipt_path.read_text())["data"] == applied["data"]
    writes = [r for r in service.wire_calls if r.method != "GET"]
    assert [r.url.path for r in writes].count("/v2/models") == 1
    assert all(r.url.path in {"/v2/model-evaluations", "/v2/models"} for r in writes)
