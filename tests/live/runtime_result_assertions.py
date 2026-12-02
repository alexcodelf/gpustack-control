"""Cross-check native verification receipts against this test's exact plan.

This checks recorded facts, not authenticity. Fresh CLI observations and the
same-run original plan are supplied by the live case; old passes are never inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tests.live.fresh_cli_support import require


def check_verification(
    data: Mapping[str, Any], plan: Mapping[str, Any]
) -> dict[str, Any]:
    kind = plan["plan_kind"]
    require(kind in {"model_change", "restore"}, "Unexpected verification plan kind")
    success_field = "restore_success" if kind == "restore" else "runtime_success"
    require(
        data.get(success_field) is True
        and data.get("verification_phase") == "completed",
        "Native verification has not completed for this plan kind",
    )
    require(
        data.get("plan_id") == plan["plan_id"]
        and data.get("plan_hash") == plan["plan_hash"],
        "Verification refers to another plan",
    )
    expected = plan["target_identity"]
    require(
        all(
            data.get("identity", {}).get(k) == expected[k]
            for k in ("server_url", "model_id", "route_id")
        ),
        "Verification refers to another deployment",
    )
    configuration = data.get("configuration", {})
    require(
        configuration.get("status") == "matched"
        and configuration.get("revision", {}).get("configuration")
        == plan["configuration_after"],
        "Persisted configuration is not the reviewed target configuration",
    )
    require(
        data.get("remote_write") is False
        and data.get("remote_consumption_unknown") is False
        and type(data.get("inference_request_count")) is int
        and data["inference_request_count"] == 1,
        "Verification write or inference accounting is incomplete",
    )
    smoke = data.get("smoke", {})
    require(
        smoke.get("smoke_success") is True
        and type(smoke.get("request_count")) is int
        and smoke["request_count"] == 1
        and smoke.get("http_status") == 200
        and type(smoke.get("response_content_length")) is int
        and smoke["response_content_length"] > 0
        and smoke.get("route", {}).get("route_id") == expected["route_id"],
        "No nonempty successful inference on the reviewed route",
    )
    required_fields = {
        "max-model-len",
        "gpu-memory-utilization",
        "max-num-seqs",
        "max-num-batched-tokens",
        "enforce-eager",
    }
    if "speculative_config" in plan["configuration_after"]:
        required_fields.add("speculative_config")
    generations = []
    for name in ("runtime_configuration", "final_runtime_configuration"):
        runtime = data.get(name, {})
        require(
            runtime.get("status") == "matched", "Runtime settings remain unverified"
        )
        binding = runtime.get("binding", {})
        require(
            binding.get("configuration_revision_hash")
            == plan["configuration_after_revision"]["hash"]
            and all(
                binding.get("identity", {}).get(k) == expected[k]
                for k in ("server_url", "model_id", "route_id")
            ),
            "Runtime evidence is not bound to the reviewed deployment and configuration",
        )
        instances = runtime.get("instances", [])
        require(
            len(instances) == plan["configuration_after"]["replicas"]
            and bool(instances),
            "Runtime evidence lacks the complete instance set",
        )
        current = []
        for instance in instances:
            checks = instance.get("checks", [])
            require(
                instance.get("status") == "matched"
                and {c.get("field") for c in checks} == required_fields
                and len(checks) == len(required_fields)
                and all(c.get("status") == "matched" for c in checks),
                "Required native parameters have not all been observed",
            )
            generation = instance["generation"]
            require(
                type(generation.get("id")) is int
                and generation["id"] > 0
                and generation.get("model_id") == expected["model_id"],
                "Runtime evidence has an invalid instance identity",
            )
            current.append(dict(generation))
        require(
            len({g["id"] for g in current}) == len(current), "Duplicate instance proof"
        )
        generations.append(sorted(current, key=lambda item: item["id"]))
    require(
        generations[0] == generations[1],
        "Instance generation changed during verification",
    )
    return {
        success_field: True,
        "plan_id": plan["plan_id"],
        "model_id": expected["model_id"],
        "configuration": "matched",
        "runtime": "matched",
        "instance_ids": [g["id"] for g in generations[0]],
        "inference_request_count": 1,
        "environment_process_effect": "not_verified",
    }
