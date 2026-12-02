"""The GPUStack API surface exposed through the CLI and its Skills."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

CLI_WRITE_RESTRICTIONS: dict[str, str] = {}

# Keep this list at the same level as the public command families. It describes
# the API boundary without pretending to be a second client or workflow engine.
_ENTRIES: tuple[dict[str, Any], ...] = (
    {
        "command": "capabilities",
        "kind": "read",
        "resources": [
            "openapi",
            "clusters",
            "workers",
            "inference_backends",
            "models",
            "model_files",
            "model_routes",
            "api_keys",
        ],
    },
    {
        "command": "config check",
        "kind": "read",
        "resources": ["openapi", "clusters", "users", "organizations", "api_keys"],
    },
    {
        "command": "config whoami",
        "kind": "read",
        "resources": ["users", "organizations", "api_keys"],
    },
    {
        "command": "status",
        "kind": "read",
        "resources": ["clusters", "workers", "gpu_devices", "models", "model_routes"],
    },
    {
        "command": "deploy",
        "kind": "mixed",
        "resources": [
            "clusters",
            "model_sets",
            "model_files",
            "inference_backends",
            "model_evaluations",
            "models",
            "model_routes",
            "model_route_targets",
        ],
    },
    {
        "command": "deploy evaluate",
        "kind": "evaluation",
        "resources": ["model_evaluations"],
    },
    {
        "command": "deploy plan",
        "kind": "mixed",
        "resources": [
            "models",
            "model_routes",
            "model_route_targets",
            "clusters",
            "model_evaluations",
            "inference_backends",
            "model_sets",
        ],
    },
    {
        "command": "deploy apply",
        "kind": "write",
        "resources": [
            "models",
            "model_routes",
            "model_route_targets",
            "model_evaluations",
            "clusters",
            "inference_backends",
        ],
    },
    {
        "command": "models list/status/wait/logs",
        "kind": "read",
        "resources": [
            "models",
            "model_instances",
            "model_routes",
            "model_route_targets",
        ],
    },
    {
        "command": "models files",
        "kind": "read",
        "resources": ["model_files"],
    },
    {
        "command": "models file-get",
        "kind": "read",
        "resources": ["model_files"],
    },
    {
        "command": "models file-reset",
        "kind": "write",
        "resources": ["model_files"],
    },
    {
        "command": "instances list/get",
        "kind": "read",
        "resources": ["model_instances"],
    },
    {
        "command": "instances log-options",
        "kind": "read",
        "resources": ["model_instances"],
    },
    {
        "command": "models resolve/inspect",
        "kind": "read",
        "resources": ["model_sets", "model_files"],
    },
    {
        "command": "models catalog/pd-modes/draft-models/my-models",
        "kind": "read",
        "resources": [
            "model_sets",
            "pd_modes",
            "draft_models",
            "my_models",
        ],
    },
    {
        "command": "models scale/update/stop/restart/delete",
        "kind": "write",
        "resources": ["models", "model_instances", "model_route_targets"],
    },
    {
        "command": "routes list/get",
        "kind": "read",
        "resources": ["model_routes"],
    },
    {
        "command": "routes create/update/delete",
        "kind": "write",
        "resources": ["model_routes", "model_route_targets", "model_providers"],
    },
    {
        "command": "routes policy get",
        "kind": "read",
        "resources": ["model_routes"],
    },
    {
        "command": "routes policy set",
        "kind": "write",
        "resources": ["model_routes"],
    },
    {
        "command": "route-targets list/get",
        "kind": "read",
        "resources": ["model_route_targets"],
    },
    {
        "command": "route-targets update/delete/set-fallback",
        "kind": "write",
        "resources": ["model_route_targets"],
    },
    {
        "command": "model-providers list/get",
        "kind": "read",
        "resources": ["model_providers"],
    },
    {
        "command": "api-keys list/get",
        "kind": "read",
        "resources": ["api_keys"],
    },
    {
        "command": "api-keys create/update/delete",
        "kind": "write",
        "resources": ["api_keys"],
    },
    {
        "command": "access create/show",
        "kind": "mixed",
        "resources": [
            "api_keys",
            "models",
            "model_routes",
            "model_route_targets",
            "model_providers",
        ],
    },
    {
        "command": "clusters list/get",
        "kind": "read",
        "resources": ["clusters"],
    },
    {
        "command": "clusters topology",
        "kind": "read",
        "resources": ["clusters"],
    },
    {
        "command": "clusters access",
        "kind": "read",
        "resources": ["clusters"],
    },
    {
        "command": "workers list/get/update",
        "kind": "mixed",
        "resources": ["workers"],
    },
    {
        "command": "gpu-devices list/get",
        "kind": "read",
        "resources": ["gpu_devices"],
    },
    {
        "command": "backends list/get",
        "kind": "read",
        "resources": ["inference_backends"],
    },
    {
        "command": "backends catalog",
        "kind": "read",
        "resources": ["inference_backends"],
    },
    {
        "command": "models snapshot create",
        "kind": "read",
        "resources": ["openapi", "models", "model_routes", "model_route_targets"],
    },
    {
        "command": "models restore-plan",
        "kind": "read",
        "resources": ["openapi", "models", "model_routes", "model_route_targets"],
    },
    {
        "command": "models rollout status",
        "kind": "read",
        "resources": [
            "models",
            "model_instances",
            "model_routes",
            "model_route_targets",
        ],
    },
    {
        "command": "models rollout plan",
        "kind": "read",
        "resources": [
            "models",
            "model_instances",
            "model_routes",
            "model_route_targets",
            "openapi",
        ],
    },
    {
        "command": "models rollout apply",
        "kind": "mixed",
        "resources": [
            "models",
            "model_instances",
            "model_routes",
            "model_route_targets",
            "inference",
        ],
    },
    {
        "command": "models runtime observe",
        "kind": "read",
        "resources": [
            "openapi",
            "models",
            "model_instances",
            "model_routes",
            "model_route_targets",
        ],
    },
    {
        "command": "models runtime verify",
        "kind": "inference",
        "resources": [
            "models",
            "model_instances",
            "model_routes",
            "model_route_targets",
            "inference",
            "openapi",
        ],
    },
    {
        "command": "models restore-verify",
        "kind": "inference",
        "resources": [
            "openapi",
            "model_instances",
            "models",
            "model_routes",
            "model_route_targets",
            "inference",
        ],
    },
    {
        "command": "models benchmark",
        "kind": "inference",
        "resources": [
            "openapi",
            "models",
            "model_routes",
            "model_route_targets",
            "inference",
        ],
    },
    {
        "command": "models smoke",
        "kind": "inference",
        "resources": ["inference"],
    },
)


def _expand_surface_entry_commands(command_spec: str) -> tuple[str, ...]:
    """Expand compact slash-grouped command labels into concrete command paths."""
    parts = command_spec.split()
    if not parts or "/" not in parts[-1]:
        return (command_spec,)
    prefix = " ".join(parts[:-1])
    return tuple(f"{prefix} {leaf}".strip() for leaf in parts[-1].split("/") if leaf)


def public_api_surface() -> dict[str, Any]:
    """Return a JSON-safe API map for capability output and Skills."""

    return {
        "management_prefix": "/v2",
        "inference_prefix": "/v1",
        "execution_restrictions": {
            command: {"status": "blocked", "reason": reason}
            for command, reason in CLI_WRITE_RESTRICTIONS.items()
        },
        "release_certification": {
            "status": "unknown",
            "reason": "not_assessed_by_capabilities",
        },
        "entries": [
            {
                "command": entry["command"],
                "kind": entry["kind"],
                "resources": list(entry["resources"]),
            }
            for entry in _ENTRIES
        ],
    }


def filter_public_api_surface(
    surface: dict[str, Any], commands: Sequence[str]
) -> dict[str, Any]:
    """Return a filtered copy of ``surface`` scoped to ``commands``."""
    matched = frozenset(commands)
    return {
        "management_prefix": surface.get("management_prefix", "/v2"),
        "inference_prefix": surface.get("inference_prefix", "/v1"),
        "execution_restrictions": {
            command: dict(info)
            for command, info in surface.get("execution_restrictions", {}).items()
            if command in matched
        },
        "release_certification": dict(
            surface.get(
                "release_certification",
                {"status": "unknown", "reason": "not_assessed_by_capabilities"},
            )
        ),
        "entries": [
            {
                "command": entry["command"],
                "kind": entry["kind"],
                "resources": list(entry["resources"]),
            }
            for entry in surface.get("entries", ())
            if any(
                cmd in matched
                for cmd in _expand_surface_entry_commands(entry["command"])
            )
        ],
    }
