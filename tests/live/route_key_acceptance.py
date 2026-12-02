"""Isolated route/key lifecycle case. No existing model or route is modified.

The caller supplies an authorized installed-CLI invoker and a private evidence
path. Keys are short-lived and restricted to the case's new, empty route. This
case performs no inference and does not claim deployment/runtime acceptance.
"""

from __future__ import annotations

from uuid import uuid4

from gpustack_ctl.core.redaction import redact_sensitive_fields
from tests.live.deployment_acceptance import save_evidence


def run_route_key_case(invoke, *, evidence_path):
    name = "gpustackctl-case-" + uuid4().hex[:16]
    report = {
        "name": name,
        "scope": "isolated-route-key-lifecycle",
        "operations": [],
        "owned": {},
        "errors": [],
        "residual_resources": [],
        "passed": False,
    }
    save_evidence(evidence_path, report, create=True)
    attempted = set()
    owned = report["owned"]
    deleted = set()
    before = {}

    def persist():
        save_evidence(evidence_path, report)

    def check(condition, message):
        if not condition:
            raise AssertionError(message)

    def call(*args):
        entry = {"command": list(map(str, args)), "status": "intent"}
        report["operations"].append(entry)
        persist()
        try:
            code, payload = invoke(*args)
        except Exception as error:
            entry.update(status="unknown", error=type(error).__name__)
            persist()
            raise
        entry.update(status="returned", exit_code=code, ok=payload.get("ok"))
        if code or payload.get("ok") is not True:
            entry["errors"] = redact_sensitive_fields(payload.get("errors", []))
            persist()
            raise AssertionError(
                "CLI operation failed; inspect retained operation evidence"
            )
        persist()
        return payload["data"]

    def remember(kind, resource):
        identifier = resource.get("id")
        check(
            type(identifier) is int
            and identifier > 0
            and identifier not in before[kind],
            "Creation did not establish a new resource identity",
        )
        check(resource.get("name") == name, "Creation name mismatch")
        owned[kind] = {
            "id": identifier,
            "name": name,
            "created_at": resource.get("created_at"),
        }
        persist()
        return identifier

    def same_identity(kind, item):
        expected = owned[kind]
        return (
            item.get("id") == expected["id"]
            and item.get("name") == expected["name"]
            and (
                expected["created_at"] is None
                or item.get("created_at") == expected["created_at"]
            )
        )

    def cleanup(kind, command):
        if kind not in owned:
            if kind in attempted:
                report["residual_resources"].append(
                    {"resource": kind, "status": "ownership_unknown"}
                )
            return
        if kind in deleted:
            return
        identifier = owned[kind]["id"]
        try:
            current = call(command, "get", "--id", identifier)["resource"]
            check(same_identity(kind, current), "Cleanup identity drift")
            if kind == "routes":
                check(
                    not call("route-targets", "list", "--route-id", identifier)[
                        "items"
                    ],
                    "The temporary route acquired targets; do not delete it",
                )
            # Exactly one deletion. An uncertain deletion is never retried.
            call(command, "delete", "--id", identifier, "--yes")
            check(
                identifier
                not in {item["id"] for item in call(command, "list")["items"]},
                "Deleted resource is still visible",
            )
            deleted.add(kind)
        except Exception as error:
            report["residual_resources"].append(
                {"resource": kind, "id": identifier, "status": "cleanup_unverified"}
            )
            report["errors"].append(
                {"stage": "cleanup_" + kind, "error": type(error).__name__}
            )
        persist()

    try:
        for kind, command in (("routes", "routes"), ("keys", "api-keys")):
            items = call(command, "list")["items"]
            check(
                not any(item.get("name") == name for item in items),
                "Name already exists",
            )
            before[kind] = {item["id"] for item in items}
        attempted.add("routes")
        route = call(
            "routes",
            "create",
            "--name",
            name,
            "--description",
            "isolated live test",
            "--yes",
        )["resource"]
        route_id = remember("routes", route)
        observed = call("routes", "get", "--id", route_id)["resource"]
        check(same_identity("routes", observed), "Created route readback mismatch")
        check(
            not call("route-targets", "list", "--route-id", route_id)["items"],
            "Route is not empty",
        )
        call(
            "routes",
            "update",
            "--id",
            route_id,
            "--description",
            "isolated update verified",
            "--yes",
        )
        observed = call("routes", "get", "--id", route_id)["resource"]
        check(
            same_identity("routes", observed)
            and observed.get("description") == "isolated update verified",
            "Route update did not persist",
        )
        call(
            "routes",
            "policy",
            "set",
            "--id",
            route_id,
            "--policy",
            "allowed_principals",
            "--principals-json",
            "[]",
            "--yes",
        )
        policy = call("routes", "policy", "get", "--id", route_id)["resource"]
        check(
            policy.get("access_policy") == "allowed_principals"
            and policy.get("principals") == [],
            "Route policy did not persist",
        )
        effective_name = observed.get("effective_name") or name
        attempted.add("keys")
        key = call(
            "api-keys",
            "create",
            "--name",
            name,
            "--scope",
            "inference",
            "--allowed-model-name",
            effective_name,
            "--expires-in",
            "120",
            "--yes",
        )["resource"]
        key_id = remember("keys", key)
        check(
            key.get("scope") == ["inference"]
            and key.get("allowed_model_names") == [effective_name],
            "Created key restrictions mismatch",
        )
        check(bool(key.get("expires_at")), "Created key must expire")
        call(
            "api-keys",
            "update",
            "--id",
            key_id,
            "--description",
            "isolated update verified",
            "--yes",
        )
        observed_key = call("api-keys", "get", "--id", key_id)["resource"]
        check(
            same_identity("keys", observed_key)
            and observed_key.get("description") == "isolated update verified"
            and observed_key.get("scope") == ["inference"]
            and observed_key.get("allowed_model_names") == [effective_name],
            "Key update readback mismatch",
        )
    except Exception as error:
        report["errors"].append(
            {
                "stage": "exercise",
                "error": type(error).__name__,
                "reason": str(error)
                if isinstance(error, AssertionError)
                else "operation_failed",
            }
        )
    finally:
        cleanup("keys", "api-keys")
        cleanup("routes", "routes")
        report["passed"] = not report["errors"] and not report["residual_resources"]
        persist()
    return report
