"""Explicit per-command real-machine cases, run sequentially under supervision.

Each phase consumes only this run's fresh observations. Temporary writes are
limited to IDs established by successful creation receipts from this run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.live.fresh_cli_support import Blocked, FreshRun, require


def get_items(run: FreshRun, group: str) -> list[dict[str, Any]]:
    data = run.data(group, "list")
    values = data["models" if group == "models" else "items"]
    require(isinstance(values, list), f"{group} inventory is not a list")
    require(
        len({item["id"] for item in values}) == len(values), "Duplicate inventory IDs"
    )
    return values


def local_configuration(run: FreshRun) -> None:
    clean = {k: v for k, v in run.env.items() if not k.startswith("GPUSTACK_")}

    def configure() -> dict[str, Any]:
        for profile in ("fresh-a", "fresh-b"):
            data = run.data(
                "configure",
                "--profile",
                profile,
                "--url",
                run.values["GPUSTACK_URL"],
                "--api-key-stdin",
                stdin_text=run.values["GPUSTACK_API_KEY"],
                env=clean,
            )
            require(data["profile"] == profile, "Wrong saved profile")
            path = Path(data["config_file"])
            require(
                path.is_relative_to(run.directory),
                "Configuration escaped the run directory",
            )
            require(
                path.stat().st_mode & 0o077 == 0, "Configuration file is not private"
            )
            require(
                run.values["GPUSTACK_API_KEY"] not in json.dumps(data),
                "Configuration response exposes a key",
            )
        return {"profiles": ["fresh-a", "fresh-b"], "private_file": True}

    run.case(
        "configure",
        "Save two isolated profiles using stdin credentials",
        configure,
        scope="local",
    )

    def listing() -> dict[str, Any]:
        data = run.data("config", "list", env=clean)
        require(
            {p["name"] for p in data["profiles"]} == {"fresh-a", "fresh-b"},
            "Wrong profile inventory",
        )
        return {"profiles": len(data["profiles"])}

    run.case(
        "config list", "List only this run's local profiles", listing, scope="local"
    )

    def select() -> dict[str, Any]:
        data = run.data("config", "use", "fresh-a", env=clean)
        require(
            data["default_profile"] == "fresh-a" and data["remote_write"] is False,
            "Profile switch failed",
        )
        observed = run.data("config", "get", env=clean)
        require(observed["profile"] == "fresh-a", "Profile selection did not persist")
        return {"selected": "fresh-a", "remote_write": False}

    run.case(
        "config use",
        "Switch profile and read back the persisted selection",
        select,
        scope="local",
    )

    def effective() -> dict[str, Any]:
        data = run.data("config", "get", env=clean)
        require(
            data["profile"] == "fresh-a" and data["values"]["api_key_set"],
            "Effective profile is wrong",
        )
        require(
            data["values"]["url"].rstrip("/") == run.values["GPUSTACK_URL"].rstrip("/"),
            "Wrong effective URL",
        )
        return {"profile": data["profile"], "url": data["values"]["url"]}

    run.case(
        "config get",
        "Verify effective URL, profile and redacted credential presence",
        effective,
        scope="local",
    )


def inventory(run: FreshRun) -> None:
    require(
        "baseline_ids" not in run.state["facts"],
        "Start a new run rather than replacing its baseline",
    )
    inventories: dict[str, list[dict[str, Any]]] = {}
    for group in (
        "clusters",
        "workers",
        "gpu-devices",
        "models",
        "routes",
        "route-targets",
        "api-keys",
    ):

        def listing(group: str = group) -> dict[str, Any]:
            values = get_items(run, group)
            inventories[group] = values
            return {"count": len(values), "ids": [i["id"] for i in values]}

        run.case(
            group + " list", "Fresh complete visible inventory with unique IDs", listing
        )
    require(len(inventories) == 7, "Incomplete fresh baseline")
    run.state["facts"]["baseline_ids"] = {
        {"route-targets": "targets", "api-keys": "keys"}.get(group, group): [
            i["id"] for i in values
        ]
        for group, values in inventories.items()
    }
    run.save("baseline-inventory.json", inventories)
    run.state["facts"]["inventory"] = inventories
    run.persist()
    for group in (
        "clusters",
        "workers",
        "gpu-devices",
        "routes",
        "route-targets",
        "api-keys",
    ):

        def detail(group: str = group) -> dict[str, Any]:
            if not inventories[group]:
                raise Blocked(f"No visible {group} fixture")
            identifier = inventories[group][0]["id"]
            value = run.data(group, "get", "--id", identifier)["resource"]
            require(value["id"] == identifier, "GET returned a different identity")
            require(
                "value" not in value if group == "api-keys" else True,
                "Key metadata contains a secret",
            )
            return {"id": identifier}

        run.case(group + " get", "Read a freshly discovered exact resource ID", detail)

    def capabilities() -> dict[str, Any]:
        data = run.data("capabilities", timeout=90)
        require(
            data["write_probe"]["performed"] is False,
            "Capability probe performed a write",
        )
        require(bool(data["versions"]["server"]), "Server version evidence missing")
        run.state["facts"]["capabilities"] = data
        run.persist()
        return {
            "version": data["versions"]["server"],
            "environment_status": data["environment"]["status"],
        }

    run.case(
        "capabilities",
        "Observe Server capabilities and separate permission evidence",
        capabilities,
    )

    def files() -> dict[str, Any]:
        data = run.data("models", "files", "--ready-only", "--limit", "200")
        require(isinstance(data["items"], list), "Model file inventory missing")
        run.state["facts"]["model_files"] = data["items"]
        run.persist()
        return {"count": len(data["items"])}

    run.case("models files", "Read current ready model-file records", files)

    def statuses() -> dict[str, Any]:
        observed = []
        for model in inventories["models"]:
            data = run.data("models", "status", "--id", model["id"])
            require(
                data["model"]["id"] == model["id"],
                "Status identity differs from selection",
            )
            observed.append(data)
        require(bool(observed), "No model available for status test")
        run.state["facts"]["original_model_status"] = observed
        ready = next(
            (d for d in observed if d["lifecycle_state"] == "ready" and d["routes"]),
            None,
        )
        if ready:
            run.state["facts"]["read_model"] = ready["model"]["id"]
            run.state["facts"]["read_route"] = ready["routes"][0]["route_name"]
            run.state["facts"]["read_route_id"] = ready["routes"][0]["route_id"]
        run.persist()
        return {"ids": [d["model"]["id"] for d in observed]}

    run.case(
        "models status",
        "Read all pre-existing model identities and retain before state",
        statuses,
    )

    def ready_id() -> int:
        value = run.state["facts"].get("read_model")
        if value is None:
            raise Blocked("No ready existing model for read-only observation")
        return value

    def wait() -> dict[str, Any]:
        identifier = ready_id()
        data = run.data(
            "models",
            "wait",
            "--id",
            identifier,
            "--wait-timeout",
            "8",
            "--wait-interval",
            "1",
            timeout=30,
        )
        require(
            data.get("completed") is True
            or data.get("wait", {}).get("completed") is True,
            "Wait did not confirm readiness",
        )
        return {"model_id": identifier, "ready": True}

    run.case("models wait", "Bounded observation of an already-ready exact model", wait)

    def logs() -> dict[str, Any]:
        identifier = ready_id()
        data = run.data("models", "logs", "--id", identifier, "--tail", "5")
        require(data["model"]["id"] == identifier, "Wrong log model")
        require(
            data["logs"]["line_count"] > 0 and bool(data["logs"]["text"]),
            "No actual log content",
        )
        return {"model_id": identifier, "lines": data["logs"]["line_count"]}

    run.case("models logs", "Fetch bounded actual instance logs, not --help", logs)

    def access() -> dict[str, Any]:
        ready_id()
        name = run.state["facts"]["read_route"]
        data = run.data("access", "show", "--route", name)
        require(data["route"]["name"] == name, "Access points at another route")
        require(
            data["access"]["access_url"].rstrip("/").endswith("/v1"),
            "Invalid inference base URL",
        )
        return {"route": name}

    run.case(
        "access show",
        "Read actual route connection information without creating credentials",
        access,
    )

    def policy() -> dict[str, Any]:
        ready_id()
        identifier = run.state["facts"]["read_route_id"]
        data = run.data("routes", "policy", "get", "--id", identifier)["resource"]
        require(
            isinstance(data.get("access_policy"), str)
            and isinstance(data.get("principals"), list),
            "Incomplete policy response",
        )
        return {"route_id": identifier, "policy": data["access_policy"]}

    run.case(
        "routes policy get", "Read policy on a currently observed route ID", policy
    )


def route_and_key_creation(run: FreshRun) -> None:
    def create_route() -> dict[str, Any]:
        resource = run.data(
            "routes",
            "create",
            "--name",
            run.prefix + "-route",
            "--description",
            "fresh acceptance",
            "--yes",
            effect="write",
        )["resource"]
        run.remember("routes", "control", resource)
        observed = run.data("routes", "get", "--id", resource["id"])["resource"]
        require(
            observed["name"] == resource["name"]
            and observed["description"] == "fresh acceptance",
            "Route create readback mismatch",
        )
        return {"route_id": resource["id"]}

    run.case(
        "routes create",
        "Create a new empty uniquely named test route and read it back",
        create_route,
    )

    def update_route() -> dict[str, Any]:
        route = run.owned("routes", "control")
        run.data(
            "routes",
            "update",
            "--id",
            route["id"],
            "--description",
            "fresh updated",
            "--yes",
            effect="write",
        )
        resource = run.data("routes", "get", "--id", route["id"])["resource"]
        require(
            resource["name"] == route["name"]
            and resource["description"] == "fresh updated",
            "Route update was not persisted",
        )
        return {"route_id": route["id"], "description": resource["description"]}

    run.case(
        "routes update",
        "Modify only the temporary route and verify saved description",
        update_route,
    )

    def policy() -> dict[str, Any]:
        route = run.owned("routes", "control")
        run.data(
            "routes",
            "policy",
            "set",
            "--id",
            route["id"],
            "--policy",
            "allowed_principals",
            "--principals-json",
            "[]",
            "--yes",
            effect="write",
        )
        resource = run.data("routes", "policy", "get", "--id", route["id"])["resource"]
        require(
            resource["access_policy"] == "allowed_principals"
            and resource["principals"] == [],
            "Policy write mismatch",
        )
        return {"route_id": route["id"], "policy": resource["access_policy"]}

    run.case(
        "routes policy set",
        "Restrict the empty temporary route and separately read policy",
        policy,
    )

    def create_key() -> dict[str, Any]:
        route = run.owned("routes", "control")
        resource = run.data(
            "api-keys",
            "create",
            "--name",
            run.prefix + "-key",
            "--scope",
            "inference",
            "--allowed-model-name",
            route["name"],
            "--expires-in",
            "600",
            "--yes",
            effect="write",
        )["resource"]
        run.remember("keys", "control", resource)
        require(
            resource["scope"] == ["inference"]
            and resource["allowed_model_names"] == [route["name"]],
            "Key scope differs",
        )
        require(
            bool(resource.get("expires_at")) and bool(resource.get("value")),
            "Missing expiration or one-time credential",
        )
        observed = run.data("api-keys", "get", "--id", resource["id"])["resource"]
        require(
            observed["scope"] == resource["scope"]
            and observed["allowed_model_names"] == resource["allowed_model_names"],
            "Key restrictions not persisted",
        )
        return {"key_id": resource["id"], "scope": resource["scope"]}

    run.case(
        "api-keys create",
        "Create a short-lived inference-only key scoped to the new route",
        create_key,
    )

    def update_key() -> dict[str, Any]:
        key = run.owned("keys", "control")
        run.data(
            "api-keys",
            "update",
            "--id",
            key["id"],
            "--description",
            "fresh key update",
            "--yes",
            effect="write",
        )
        observed = run.data("api-keys", "get", "--id", key["id"])["resource"]
        require(
            observed["description"] == "fresh key update"
            and observed["scope"] == ["inference"],
            "Key description/scope mismatch",
        )
        return {"key_id": key["id"]}

    run.case(
        "api-keys update",
        "Update temporary key metadata without widening scope",
        update_key,
    )


def cleanup_keys_and_routes(run: FreshRun) -> None:
    for label, key in list(run.state["owned"].get("keys", {}).items()):
        if key.get("deleted"):
            continue
        group, verb = ("api-keys", "delete")

        def remove_key(
            label: str = label,
            key: dict[str, Any] = key,
            group: str = group,
            verb: str = verb,
        ) -> dict[str, Any]:
            observed = run.data("api-keys", "get", "--id", key["id"])["resource"]
            require(observed["name"] == key["name"], "Key ownership drift")
            run.data(group, verb, "--id", key["id"], "--yes", effect="write")
            require(
                key["id"] not in {k["id"] for k in get_items(run, "api-keys")},
                "Deleted key still visible",
            )
            run.state["owned"]["keys"][label]["deleted"] = True
            run.persist()
            return {"key_id": key["id"], "absent": True}

        run.case(
            group + " " + verb,
            "Delete this run's key once and verify absence",
            remove_key,
        )
    for label, route in list(run.state["owned"].get("routes", {}).items()):
        if route.get("deleted"):
            continue

        # Model deletion can cascade its auto-created route. Observed absence is
        # cleanup evidence, not a successful explicit routes-delete invocation.
        visible = {item["id"] for item in get_items(run, "routes")}
        if route["id"] not in visible:
            route["deleted"] = True
            run.state["facts"].setdefault("cleanup_observations", []).append(
                {
                    "resource": "routes",
                    "id": route["id"],
                    "status": "already_absent",
                    "explicit_delete_executed": False,
                }
            )
            run.persist()
            continue

        def remove_route(
            label: str = label, route: dict[str, Any] = route
        ) -> dict[str, Any]:
            observed = run.data("routes", "get", "--id", route["id"])["resource"]
            require(observed["name"] == route["name"], "Route ownership drift")
            require(
                not run.data("route-targets", "list", "--route-id", route["id"])[
                    "items"
                ],
                "Temporary route is not empty",
            )
            run.data("routes", "delete", "--id", route["id"], "--yes", effect="write")
            require(
                route["id"] not in {r["id"] for r in get_items(run, "routes")},
                "Deleted route still visible",
            )
            run.state["owned"]["routes"][label]["deleted"] = True
            run.persist()
            return {"route_id": route["id"], "absent": True}

        run.case(
            "routes delete",
            "Delete an owned empty route once and check absence",
            remove_route,
        )


def infrastructure_boundaries(run: FreshRun) -> None:
    run.block(
        "workers update",
        "Only shared existing Worker fixtures are available. A separately authorized disposable Worker and restoration plan are required before testing --maintenance / --maintenance-message updates; no fake ID/404 is counted as a positive case.",
    )
