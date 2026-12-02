"""Audit fresh raw evidence independently of a caller's passed counters."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from gpustack_ctl.core.api_surface import CLI_WRITE_RESTRICTIONS
from tests.live.fresh_case_catalog import CASES
from tests.live.fresh_cli_support import atomic_json, require


def verify_run(
    directory: Path, restrictions: Mapping[str, str] = CLI_WRITE_RESTRICTIONS
) -> dict[str, Any]:
    """Audit one run directory.

    ``restrictions`` maps a command to the reason the CLI refuses it locally.
    Only those commands can be reported as ``locally_blocked``.
    """
    state = json.loads((directory / "run.json").read_text())
    require(state["history_reused"] is False, "Historical results were imported")
    require(
        set(state["commands"]) == set(CASES),
        "Case catalog and command inventory differ",
    )
    checked_calls = []
    payloads = {}
    for number, call in enumerate(state["calls"], 1):
        require(call["id"] == number, "Call sequence has a gap or duplicate")
        if call["status"] != "returned":
            checked_calls.append({"id": number, "status": call["status"]})
            continue
        path = directory / call["file"]
        require(
            path.resolve().is_relative_to(directory.resolve()),
            "Evidence path escaped run directory",
        )
        raw = json.loads(path.read_text())
        require(
            raw["argv"] == call["argv"] and raw["exit_code"] == call["exit_code"],
            "Call result/argv was changed",
        )
        require(
            raw["started_at"] >= state["started_at"], "Evidence predates the fresh run"
        )
        require(
            raw["payload"].get("ok") == call.get("ok"),
            "Envelope differs from recorded result",
        )
        payloads[number] = raw["payload"]
        checked_calls.append(
            {
                "id": number,
                "file": call["file"],
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    corrected_cases: set[int] = set()
    for correction in state.get("test_corrections", []):
        old_id, new_id = correction["original_case"], correction["fresh_retest_case"]
        require(
            type(old_id) is int
            and type(new_id) is int
            and 0 < old_id < new_id <= len(state["cases"]),
            "Invalid test correction reference",
        )
        old, new = state["cases"][old_id - 1], state["cases"][new_id - 1]
        require(
            old["command"] == new["command"] == correction["command"]
            and old["status"] == "failed"
            and new["status"] == "passed",
            "Test correction lacks a fresh passing retest",
        )
        require(bool(correction.get("reason")), "Test correction needs an explanation")
        corrected_cases.add(old_id)
    rows = []
    for command, contract in CASES.items():
        row = state["commands"][command]
        ids = row["cases"]
        case = state["cases"][ids[-1] - 1] if ids else None
        if row["status"] in {"passed", "partial", "locally_blocked"}:
            require(
                case is not None and case["status"] == row["status"],
                "Reported pass lacks a corresponding case",
            )
            words = command.split()
            own_calls = [
                state["calls"][i - 1]
                for i in case["call_ids"]
                if state["calls"][i - 1]["argv"][: len(words)] == words
            ]
            require(own_calls, "Passed case never invoked its own command")
            if row["status"] == "passed":
                require(
                    all(
                        c.get("exit_code") == 0 and c.get("ok") is True
                        for c in own_calls
                    ),
                    "A failed invocation was counted as a pass",
                )
            if row["status"] == "locally_blocked":
                require(
                    all(
                        c.get("status") == "returned"
                        and c.get("exit_code") != 0
                        and c.get("ok") is False
                        for c in own_calls
                    ),
                    "A local refusal lacks a failed native invocation",
                )
                require(
                    all(
                        _is_local_refusal(
                            command, c["argv"], payloads[c["id"]], restrictions
                        )
                        for c in own_calls
                    ),
                    "A local refusal lacks verified native local refusal evidence",
                )
            require(case.get("proof") is not None, "Passed case has no assertion proof")
        unresolved = [
            i
            for i in ids
            if state["cases"][i - 1]["status"] == "failed" and i not in corrected_cases
        ]
        effective_status = (
            "partial" if row["status"] == "passed" and unresolved else row["status"]
        )
        reason = case.get("reason") if case else "Not executed"
        if effective_status == "partial" and unresolved:
            reason = (
                "A later scenario passed, but earlier positive scenarios remain unverified: "
                + "; ".join(
                    state["cases"][i - 1].get("reason", "failure") for i in unresolved
                )
            )
        rows.append(
            {
                "command": command,
                **contract,
                "status": effective_status,
                "latest_case_status": row["status"],
                "all_case_ids": ids,
                "unresolved_failed_case_ids": unresolved,
                "scope": row.get("scope"),
                "case_id": ids[-1] if ids else None,
                "reason": reason,
                "proof": case.get("proof") if case else None,
                "call_ids": case["call_ids"] if case else [],
            }
        )
    counts = dict(Counter(row["status"] for row in rows))
    report = {
        "run_id": state["run_id"],
        "started_at": state["started_at"],
        "server": state["server"],
        "installation": state.get("installation"),
        "history_reused": False,
        "counts": counts,
        "public_commands": len(rows),
        "actual_invocations": len(state["calls"]),
        "postflight": state["facts"].get("postflight"),
        "rows": rows,
        "raw_evidence": checked_calls,
        "test_corrections": state.get("test_corrections", []),
    }
    atomic_json(directory / "verified-results.json", report)
    atomic_json(directory / "command-coverage.json", rows)
    return report


def _is_local_refusal(
    command: str,
    argv: list[str],
    payload: dict[str, Any],
    restrictions: Mapping[str, str] = CLI_WRITE_RESTRICTIONS,
) -> bool:
    if command not in restrictions:
        return False
    errors = payload.get("errors")
    if not isinstance(errors, list) or len(errors) != 1:
        return False
    error = errors[0]
    if not isinstance(error, dict) or error.get("code") != "validation_error":
        return False
    details = error.get("details")
    if not isinstance(details, dict) or "status_code" in details:
        return False
    data = payload.get("data") or {}
    if not isinstance(data, dict) or data.get("request_outcome") not in {
        None,
        "not_sent",
    }:
        return False
    if details.get("request_outcome") != "not_sent":
        return False
    if details.get("reason") != restrictions[command]:
        return False
    identifier = details.get("id")
    if identifier is not None:
        if type(identifier) is not int or identifier <= 0:
            return False
        requested_id = None
        for index, arg in enumerate(argv):
            if arg == "--id" and index + 1 < len(argv):
                requested_id = argv[index + 1]
            elif arg.startswith("--id="):
                requested_id = arg.split("=", 1)[1]
        if requested_id != str(identifier):
            return False
    return True


def write_junit(directory: Path, report: dict[str, Any]) -> None:
    counts = report["counts"]
    suite = ElementTree.Element(
        "testsuite",
        {
            "name": "fresh-real-machine-command-acceptance",
            "tests": str(report["public_commands"]),
            "failures": str(counts.get("failed", 0)),
            "errors": "0",
            "skipped": str(
                sum(
                    counts.get(k, 0)
                    for k in ("blocked", "not_run", "partial", "locally_blocked")
                )
            ),
        },
    )
    for row in report["rows"]:
        test = ElementTree.SubElement(
            suite, "testcase", {"classname": row["phase"], "name": row["command"]}
        )
        if row["status"] == "failed":
            ElementTree.SubElement(
                test, "failure", {"message": row["reason"] or "Assertion failed"}
            )
        elif row["status"] != "passed":
            ElementTree.SubElement(
                test, "skipped", {"message": row["reason"] or row["status"]}
            )
        ElementTree.SubElement(test, "system-out").text = json.dumps(
            {
                "run_id": report["run_id"],
                "call_ids": row["call_ids"],
                "proof": row["proof"],
            },
            ensure_ascii=False,
        )
    path = directory / "fresh-command-results.xml"
    path.write_bytes(
        ElementTree.tostring(suite, encoding="utf-8", xml_declaration=True)
    )
    path.chmod(0o600)
