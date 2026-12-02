"""Run one explicit phase of fresh real-machine CLI acceptance.

Use a new private run directory for a from-zero run. Reusing the directory
continues that same run; it never imports any earlier run's pass records.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from tests.live.fresh_benchmark_case import benchmark_case
from tests.live.fresh_cli_cases import (
    cleanup_keys_and_routes,
    infrastructure_boundaries,
    inventory,
    local_configuration,
    route_and_key_creation,
)
from tests.live.fresh_cli_support import FreshRun, atomic_json
from tests.live.fresh_incident_recovery import recover_failed_candidate
from tests.live.fresh_model_cases import (
    deploy,
    model_and_target_operations,
    plan_for_deployment,
    prepare,
    snapshot_and_runtime,
    stop_and_delete,
)
from tests.live.fresh_postflight import postflight
from tests.live.fresh_readonly_runtime_cases import readonly_runtime_cases
from tests.live.fresh_result_audit import verify_run, write_junit
from tests.live.fresh_runtime_cases import (
    launch_cancel,
    runtime_change,
    scale_roundtrip,
)

PHASES = {
    "local": (local_configuration, set()),
    "inventory": (inventory, set()),
    "route-key": (route_and_key_creation, {"writes"}),
    "prepare-model": (prepare, {"assessment"}),
    "plan-only": (plan_for_deployment, {"assessment"}),
    "deploy-model": (deploy, {"writes", "assessment"}),
    "model-ops": (model_and_target_operations, {"writes", "inference"}),
    "benchmark-only": (benchmark_case, {"inference"}),
    "snapshot-runtime": (snapshot_and_runtime, set()),
    "readonly-runtime": (readonly_runtime_cases, set()),
    "runtime-change": (runtime_change, {"writes", "inference"}),
    "incident-recovery": (recover_failed_candidate, {"writes", "inference"}),
    "scale": (scale_roundtrip, {"writes"}),
    "launch-cancel": (launch_cancel, {"assessment"}),
    "infrastructure": (infrastructure_boundaries, set()),
    "cleanup-model": (stop_and_delete, {"writes"}),
    "cleanup-control": (cleanup_keys_and_routes, {"writes"}),
    "postflight": (postflight, set()),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cli-bin", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--expected-server", required=True)
    parser.add_argument("--phase", choices=(*PHASES, "audit"), required=True)
    for name in ("assessment", "writes", "inference"):
        parser.add_argument("--allow-" + name, action="store_true")
    args = parser.parse_args(argv)
    required = PHASES[args.phase][1] if args.phase != "audit" else set()
    missing = [name for name in required if not getattr(args, "allow_" + name)]
    if missing:
        parser.error(
            "Phase effects require explicit "
            + ", ".join("--allow-" + name for name in sorted(missing))
        )
    root = Path(__file__).resolve().parents[2]
    run = FreshRun(root, args.run_dir, args.cli_bin)
    if run.values["GPUSTACK_URL"].rstrip("/") != args.expected_server.rstrip("/"):
        parser.error(
            "The configured Server differs from the explicitly selected target"
        )
    python = run.cli.with_name("python")
    verified = subprocess.run(
        [
            str(python),
            "-I",
            str(root / "scripts/verify_wheel_install.py"),
            str(args.wheel.resolve()),
            "--source-root",
            str(root / "src"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if verified.returncode:
        parser.error(
            "Installed candidate identity verification failed; inspect the selected installation"
        )
    identity = json.loads(verified.stdout)
    previous = run.state.get("installation", {}).get("wheel_sha256")
    if previous and identity["wheel_sha256"] != previous:
        parser.error("The candidate changed; start a new run instead of mixing builds")
    run.state["installation"] = {
        k: identity[k]
        for k in ("wheel_sha256", "python", "platform", "runtime_python_files")
    }
    atomic_json(run.directory / "installation-current.json", identity)
    run.persist()
    first_case = len(run.state["cases"])
    if args.phase != "audit":
        try:
            PHASES[args.phase][0](run)
        finally:
            # Always retain auditable partial results, including test failures.
            report = verify_run(run.directory)
            write_junit(run.directory, report)
    else:
        report = verify_run(run.directory)
        write_junit(run.directory, report)
    print(
        json.dumps(
            {
                "run_id": report["run_id"],
                "phase": args.phase,
                "counts": report["counts"],
                "actual_invocations": report["actual_invocations"],
            },
            indent=2,
        )
    )
    if args.phase == "audit":
        return (
            0
            if report["counts"].get("passed", 0) == report["public_commands"]
            and report.get("postflight", {}).get("passed")
            else 1
        )
    results = run.state["cases"][first_case:]
    return (
        1
        if any(case["status"] == "failed" for case in results)
        else 2
        if any(case["status"] in {"blocked", "partial"} for case in results)
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
