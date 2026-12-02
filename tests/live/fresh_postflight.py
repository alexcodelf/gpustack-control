"""Read-only postflight: verify owned cleanup and preserve shared-state limits."""

from __future__ import annotations

from typing import Any

from tests.live.fresh_cli_cases import get_items
from tests.live.fresh_cli_support import FreshRun, now, require


def postflight(run: FreshRun) -> dict[str, Any]:
    baseline = run.state["facts"].get("baseline_ids")
    require(isinstance(baseline, dict), "Fresh baseline was not captured")
    report: dict[str, Any] = {
        "started_at": now(),
        "inventories": {},
        "original_models": [],
        "residual_resources": [],
        "passed": False,
    }
    for group, kind in (
        ("models", "models"),
        ("routes", "routes"),
        ("route-targets", "targets"),
        ("api-keys", "keys"),
        ("workers", "workers"),
        ("clusters", "clusters"),
    ):
        values = get_items(run, group)
        observed = {value["id"] for value in values}
        before = set(baseline[kind])
        report["inventories"][kind] = {
            "before_ids": sorted(before),
            "after_ids": sorted(observed),
            "added_ids": sorted(observed - before),
            "missing_ids": sorted(before - observed),
            "equal": observed == before,
        }
        for label, resource in run.state["owned"].get(kind, {}).items():
            if resource["id"] in observed:
                report["residual_resources"].append(
                    {"resource": kind, "label": label, "id": resource["id"]}
                )
    for before in run.state["facts"].get("original_model_status", []):
        identifier = before["model"]["id"]
        current = run.data("models", "status", "--id", identifier)
        before_hash = before.get("identity", {}).get("configuration_hash")
        after_hash = current.get("identity", {}).get("configuration_hash")
        before_instances = sorted(i["id"] for i in before["instances"])
        after_instances = sorted(i["id"] for i in current["instances"])
        report["original_models"].append(
            {
                "model_id": identifier,
                "before_configuration_hash": before_hash,
                "after_configuration_hash": after_hash,
                "observed_configuration_unchanged": bool(before_hash)
                and before_hash == after_hash,
                "replicas_unchanged": before["model"]["replicas"]
                == current["model"]["replicas"],
                "ready_replicas_unchanged": before["model"].get("ready_replicas")
                == current["model"].get("ready_replicas"),
                "before_instance_ids": before_instances,
                "after_instance_ids": after_instances,
                "instance_ids_unchanged": before_instances == after_instances,
            }
        )
    report["passed"] = (
        not report["residual_resources"]
        and all(r["equal"] for r in report["inventories"].values())
        and all(
            r["observed_configuration_unchanged"]
            and r["replicas_unchanged"]
            and r["ready_replicas_unchanged"]
            and r["instance_ids_unchanged"]
            for r in report["original_models"]
        )
    )
    report["finished_at"] = now()
    report["limits"] = (
        "Checks visible resource IDs, observed configuration projections, replicas and instance generations. Does not prove absence of transient load or latency impact on shared hardware."
    )
    ordinal = len(list(run.directory.glob("postflight*.json"))) + 1
    filename = "postflight.json" if ordinal == 1 else f"postflight-{ordinal}.json"
    run.save(filename, report)
    run.state["facts"]["postflight"] = report
    run.state["facts"]["postflight_file"] = filename
    run.persist()
    require(report["passed"], "Cleanup or original-resource comparison requires review")
    # Remove only private credentials created in this run, after their revocation
    # and remote cleanup were confirmed. Evidence never includes these files.
    for folder in (run.directory / "secrets", run.directory / "config"):
        if folder.is_dir():
            for path in folder.rglob("*"):
                if path.is_file() and not path.is_symlink():
                    path.unlink()
    run.state["facts"]["private_test_credentials_removed"] = True
    run.persist()
    return report
