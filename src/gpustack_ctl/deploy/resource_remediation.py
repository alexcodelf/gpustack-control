"""Read-only remediation evidence for deployment resource pressure."""

from __future__ import annotations

import shlex
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import CLIError
from ..core.redaction import (
    public_text_or_none,
)
from ..core.value_utils import (
    get_field,
    int_or_none,
    jsonable,
    string_or_none,
)

VRAM_PRESSURE_CODES = {
    "known_model_weights_exceed_available_vram",
    "low_vram_headroom",
    "scheduler_no_suitable_workers",
    "insufficient_vram",
}
ACTIVE_INSTANCE_STATES = {
    "analyzing",
    "downloading",
    "initializing",
    "running",
    "scheduled",
    "starting",
}


def build_resource_remediation(
    client: Any,
    *,
    target_cluster: dict[str, Any],
    available_vram_bytes: int | None,
    required_vram_floor_bytes: int | None,
    reason_codes: set[str],
    replan_command: str | None = None,
) -> dict[str, Any]:
    """Describe explicit resource actions without mutating running models."""

    if not reason_codes.intersection(VRAM_PRESSURE_CODES):
        return {}

    cluster_id = int_or_none(target_cluster.get("id"), coerce=True)
    if cluster_id is None:
        return {
            "status": "unavailable",
            "reason": "target_cluster_identity_unavailable",
            "requires_confirmation": True,
            "automatic_stop": False,
        }

    try:
        candidates = _collect_stop_candidates(client, cluster_id=cluster_id)
    except CLIError as exc:
        return {
            "status": "unavailable",
            "reason": "running_model_inventory_unavailable",
            "details": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            },
            "target_cluster": _cluster_identity(target_cluster),
            "requires_confirmation": True,
            "automatic_stop": False,
        }

    commands = [
        f"gpustackctl models list --state ready --cluster-id {cluster_id}",
        *(candidate["stop_command"] for candidate in candidates),
    ]
    if replan_command:
        commands.append(replan_command)
    return {
        "status": "action_required",
        "reason_codes": sorted(reason_codes.intersection(VRAM_PRESSURE_CODES)),
        "target_cluster": _cluster_identity(target_cluster),
        "available_vram_bytes": available_vram_bytes,
        "required_vram_floor_bytes": required_vram_floor_bytes,
        "capacity_decision": "server_evaluation_required",
        "evidence_source": "scheduler_diagnostics_and_instance_claims",
        "stop_candidates": candidates,
        "requires_confirmation": True,
        "automatic_stop": False,
        "replan_required_after_action": True,
        "replan_command": replan_command,
        "suggested_commands": commands,
    }


def build_replan_command(requested: dict[str, Any]) -> str | None:
    """Reconstruct the supported deploy-plan inputs for a fresh resource snapshot."""

    source = string_or_none(requested.get("source"), coerce=True)
    if source == "catalog":
        model_set_id = int_or_none(requested.get("model_set_id"), coerce=True)
        model_set_name = string_or_none(requested.get("model_set_name"), coerce=True)
        if model_set_id is None or model_set_name is None:
            return None
        parts = [
            "gpustackctl",
            "deploy",
            "plan",
            "--source",
            "catalog",
            "--model-set-id",
            str(model_set_id),
            "--model-set-name",
            model_set_name,
        ]
        catalog_spec_index = int_or_none(
            requested.get("catalog_spec_index"), coerce=True
        )
        if catalog_spec_index is not None and catalog_spec_index >= 0:
            parts.extend(("--catalog-spec-index", str(catalog_spec_index)))
    else:
        model = string_or_none(requested.get("model"), coerce=True)
        if source is None or model is None:
            return None
        parts = [
            "gpustackctl",
            "deploy",
            "plan",
            "--source",
            source,
            "--model",
            model,
        ]

    for option, field in (
        ("--cluster-id", "cluster"),
        ("--backend", "backend"),
        ("--replicas", "replicas"),
        ("--distributed-across-workers", "distributed_across_workers"),
        ("--placement-strategy", "scheduling_preference"),
    ):
        value = requested.get(field)
        if value is None or (field in {"cluster", "backend"} and value == ""):
            continue
        parts.extend((option, str(value)))
    return " ".join(shlex.quote(part) for part in parts)


def _collect_stop_candidates(client: Any, *, cluster_id: int) -> list[dict[str, Any]]:
    adapter = adapt_client(client)
    models = adapter.list_items("models", resource_name="models", paginate=True)
    candidates: list[dict[str, Any]] = []
    for model in models:
        if int_or_none(get_field(model, "cluster_id"), coerce=True) != cluster_id:
            continue
        replicas = int_or_none(get_field(model, "replicas"), coerce=True) or 0
        if replicas <= 0:
            continue
        model_id = int_or_none(get_field(model, "id"), coerce=True)
        if model_id is None:
            continue
        instances = adapter.list_items(
            "model_instances",
            resource_name="model instances",
            params={"model_id": model_id},
            paginate=True,
        )
        active_instances = [
            item
            for item in instances
            if (
                string_or_none(get_field(item, "state"), coerce=True, allow_enum=True)
                or ""
            ).lower()
            in ACTIVE_INSTANCE_STATES
        ]
        if not active_instances:
            continue
        reclaimable = _sum_vram_claims(active_instances)
        states = sorted(
            {
                state
                for item in active_instances
                if (
                    state := string_or_none(
                        get_field(item, "state"), coerce=True, allow_enum=True
                    )
                )
            }
        )
        candidates.append(
            {
                "model_id": model_id,
                "model_name": public_text_or_none(get_field(model, "name")),
                "replicas": replicas,
                "ready_replicas": int_or_none(
                    get_field(model, "ready_replicas"), coerce=True
                ),
                "instance_states": states,
                "observed_vram_claim_bytes": reclaimable,
                "stop_command": f"gpustackctl models stop --id {model_id}",
                "restore_command": (
                    f"gpustackctl models scale --id {model_id} --replicas {replicas}"
                ),
            }
        )
    candidates.sort(key=lambda item: item["model_id"])
    return candidates


def _sum_vram_claims(instances: list[Any]) -> int | None:
    claims: list[int] = []
    for instance in instances:
        claim = jsonable(get_field(instance, "computed_resource_claim"))
        if not isinstance(claim, dict):
            continue
        vram = claim.get("vram")
        if not isinstance(vram, dict):
            continue
        for value in vram.values():
            normalized = int_or_none(value, coerce=True)
            if normalized is not None and normalized >= 0:
                claims.append(normalized)
    return sum(claims) if claims else None


def _cluster_identity(cluster: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": int_or_none(cluster.get("id"), coerce=True),
        "name": public_text_or_none(cluster.get("name")),
    }
