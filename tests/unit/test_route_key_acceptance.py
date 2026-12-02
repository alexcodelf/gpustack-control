"""Prove isolated live-case assertions and cleanup without a real service."""

import json
from copy import deepcopy

import pytest

from tests.live.route_key_acceptance import run_route_key_case


class Service:
    def __init__(self, fault=None):
        self.fault = fault
        self.routes = {1: {"id": 1, "name": "existing-route"}}
        self.keys = {2: {"id": 2, "name": "existing-key"}}
        self.calls = []
        self.policy = {"access_policy": "public", "principals": []}

    def invoke(self, *args):
        args = list(map(str, args))
        self.calls.append(args)
        command, action = args[:2]
        assert command in {"routes", "api-keys", "route-targets"}

        def option(flag):
            return args[args.index(flag) + 1]

        def ok(data):
            return 0, {"ok": True, "data": deepcopy(data)}

        if command == "route-targets":
            return ok({"items": []})
        store = self.routes if command == "routes" else self.keys
        if action == "list":
            return ok({"items": list(store.values())})
        if action == "create":
            item = {
                "id": 101 if command == "routes" else 201,
                "name": option("--name"),
                "created_at": "test-time",
            }
            if command == "routes":
                item["description"] = option("--description")
                item["effective_name"] = "team/" + item["name"]
            else:
                item.update(
                    scope=[option("--scope")],
                    allowed_model_names=[option("--allowed-model-name")],
                    expires_at="test-expiry",
                    value="SECRET-NOT-FOR-REPORTS",
                )
            store[item["id"]] = item
            if self.fault == command + "_create_lost":
                return 4, {"ok": False, "errors": [{"code": "write_outcome_unknown"}]}
            return ok({"resource": item})
        identifier = int(option("--id"))
        assert identifier not in {1, 2}, "Never mutate or delete pre-existing resources"
        if action == "get":
            return ok({"resource": store[identifier]})
        if action == "update":
            if self.fault != command + "_ignored":
                store[identifier]["description"] = option("--description")
            return ok({"resource": store[identifier]})
        if action == "policy":
            if args[2] == "set":
                self.policy = {
                    "access_policy": option("--policy"),
                    "principals": json.loads(option("--principals-json")),
                }
            return ok({"resource": self.policy})
        if action == "delete":
            store.pop(identifier)
            if self.fault == command + "_delete_lost":
                return 4, {"ok": False, "errors": [{"code": "write_outcome_unknown"}]}
            return ok({"resource": {"deleted": True}})
        raise AssertionError(args)


def test_successful_route_key_case_preserves_existing_resources_and_secrets(tmp_path):
    service = Service()
    path = tmp_path / "evidence.json"
    result = run_route_key_case(service.invoke, evidence_path=path)
    assert result["passed"], result
    assert set(service.routes) == {1} and set(service.keys) == {2}
    assert "SECRET-NOT-FOR-REPORTS" not in path.read_text()
    assert path.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(
    "fault",
    [
        "routes_create_lost",
        "api-keys_create_lost",
        "routes_ignored",
        "api-keys_ignored",
        "routes_delete_lost",
        "api-keys_delete_lost",
    ],
)
def test_failure_cannot_pass_or_replay_writes_and_independent_cleanup_runs(
    tmp_path, fault
):
    service = Service(fault)
    result = run_route_key_case(
        service.invoke, evidence_path=tmp_path / "evidence.json"
    )
    assert not result["passed"] and result["errors"]
    for command in ("routes", "api-keys"):
        for action in ("create", "delete"):
            assert sum(args[:2] == [command, action] for args in service.calls) <= 1
    assert 1 in service.routes and 2 in service.keys
    if fault == "api-keys_delete_lost":
        assert set(service.routes) == {1}
    if "create_lost" in fault:
        assert any(
            item["status"] == "ownership_unknown"
            for item in result["residual_resources"]
        )
