"""A bounded real benchmark with validated one-prompt-per-line input."""

from __future__ import annotations

import json
import os
from typing import Any

from gpustack_ctl.inference.benchmark import load_prompts_file
from tests.live.fresh_cli_support import Blocked, FreshRun, require


def benchmark_case(run: FreshRun) -> None:
    def measure() -> dict[str, Any]:
        run.owned("models", "model")
        route = run.owned("routes", "model")
        key = run.state["facts"].get("inference_key_file")
        if not key:
            raise Blocked("No verified inference credential")
        ordinal = len(list(run.directory.glob("benchmark*.json"))) + 1
        prompts = run.directory / f"prompts-{ordinal}.txt"
        descriptor = os.open(prompts, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            stream.write("Reply with OK.\n")
        inputs, digest = load_prompts_file(str(prompts))
        require(
            inputs == ["Reply with OK."],
            "Prompt dataset must contain exactly one intended prompt",
        )
        result_path = run.directory / f"benchmark-{ordinal}.json"
        data = run.data(
            "models",
            "benchmark",
            "--route",
            route["name"],
            "--api-key-file",
            key,
            "--prompts-file",
            prompts,
            "--iterations",
            "1",
            "--concurrency",
            "1",
            "--warmup",
            "0",
            "--max-tokens",
            "32",
            "--timeout",
            "30",
            "--max-duration",
            "40",
            "--result-file",
            result_path,
            "--require-success",
            effect="inference",
            timeout=70,
        )
        require(
            result_path.is_file() and result_path.stat().st_mode & 0o077 == 0,
            "Private benchmark report missing",
        )
        report = json.loads(result_path.read_text())
        require(
            report["load"]["dataset_digest"] == digest
            and report["load"]["prompt_count"] == 1,
            "Dataset attribution differs",
        )
        require(
            report["counts"]["planned"]
            == report["counts"]["sent"]
            == report["counts"]["succeeded"]
            == 1,
            "Benchmark request counts differ from input",
        )
        require(
            report["counts"]["warmup_sent"] == 0 and report["counts"]["failed"] == 0,
            "Unexpected warmup or failed request",
        )
        require(
            len(report["samples"]) == 1 and report["samples"][0]["success"] is True,
            "No single successful measurement sample",
        )
        require(
            report["benchmark_success"] is True
            and data["benchmark_id"] == report["benchmark_id"],
            "Native report/response mismatch",
        )
        require(
            report["route"]["route_id"] == route["id"],
            "Benchmark targeted another route",
        )
        return {
            "benchmark_id": report["benchmark_id"],
            "samples": 1,
            "sent": 1,
            "dataset_digest": digest,
            "route_id": route["id"],
            "performance_claim": False,
        }

    run.case(
        "models benchmark",
        "One real measured request, exact dataset/counts and persisted native report",
        measure,
    )
