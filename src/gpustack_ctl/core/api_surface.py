"""The GPUStack API surface exposed through the CLI and its Skills."""

from __future__ import annotations

from typing import Any

CLI_WRITE_RESTRICTIONS: dict[str, str] = {}
_CERT = {"status": "unknown", "reason": "not_assessed_by_capabilities"}
_RAW = """capabilities|read|openapi clusters workers inference_backends models model_files model_routes api_keys;config check|read|openapi clusters users organizations api_keys;config whoami|read|users organizations api_keys;status|read|clusters workers gpu_devices models model_routes;deploy|mixed|clusters model_sets model_files inference_backends model_evaluations models model_routes model_route_targets;deploy evaluate|evaluation|model_evaluations;deploy plan|mixed|models model_routes model_route_targets clusters model_evaluations inference_backends model_sets
deploy apply|write|models model_routes model_route_targets model_evaluations clusters inference_backends;models list/status/wait/logs|read|models model_instances model_routes model_route_targets;models files|read|model_files;models file-get|read|model_files;models file-reset|write|model_files;instances list/get|read|model_instances;instances log-options|read|model_instances;models resolve/inspect|read|model_sets model_files;models catalog/pd-modes/draft-models/my-models|read|model_sets pd_modes draft_models my_models
models scale/update/stop/restart/delete|write|models model_instances model_route_targets;routes list/get|read|model_routes;routes create/update/delete|write|model_routes model_route_targets model_providers;routes policy get|read|model_routes;routes policy set|write|model_routes;route-targets list/get|read|model_route_targets;route-targets update/delete/set-fallback|write|model_route_targets;model-providers list/get|read|model_providers;api-keys list/get|read|api_keys;api-keys create/update/delete|write|api_keys
access create/show|mixed|api_keys models model_routes model_route_targets model_providers;clusters list/get|read|clusters;clusters topology|read|clusters;clusters access|read|clusters;workers list/get/update|mixed|workers;gpu-devices list/get|read|gpu_devices;backends list/get|read|inference_backends;backends catalog|read|inference_backends;models snapshot create|read|openapi models model_routes model_route_targets;models restore-plan|read|openapi models model_routes model_route_targets
models rollout status|read|models model_instances model_routes model_route_targets;models rollout plan|read|models model_instances model_routes model_route_targets openapi;models rollout apply|mixed|models model_instances model_routes model_route_targets inference;models runtime observe|read|openapi models model_instances model_routes model_route_targets;models runtime verify|inference|models model_instances model_routes model_route_targets inference openapi
models restore-verify|inference|openapi model_instances models model_routes model_route_targets inference;models benchmark|inference|openapi models model_routes model_route_targets inference;models smoke|inference|inference"""
_ENTRIES = tuple(
    (c, k, r.split())
    for ln in _RAW.splitlines()
    for it in ln.split(";")
    for c, k, r in (it.split("|"),)
)


def _expand_surface_entry_commands(command_spec: str) -> tuple[str, ...]:
    """Expand slash-grouped command labels into concrete command paths."""
    parts = command_spec.split()
    if not parts or "/" not in parts[-1]:
        return (command_spec,)
    pfx = " ".join(parts[:-1])
    return tuple(f"{pfx} {leaf}".strip() for leaf in parts[-1].split("/") if leaf)


def _mk(mp: str, ip: str, rs: Any, ct: Any, es: Any) -> dict[str, Any]:
    return {
        "management_prefix": mp,
        "inference_prefix": ip,
        "execution_restrictions": rs,
        "release_certification": ct,
        "entries": es,
    }


def public_api_surface() -> dict[str, Any]:
    """Return a JSON-safe API map for capability output and Skills."""
    w = CLI_WRITE_RESTRICTIONS.items()
    rs = {c: {"status": "blocked", "reason": r} for c, r in w}
    es = [{"command": c, "kind": k, "resources": list(r)} for c, k, r in _ENTRIES]
    return _mk("/v2", "/v1", rs, dict(_CERT), es)


def filter_public_api_surface(surface: Any, commands: Any) -> dict[str, Any]:
    """Return a copy of surface filtered to matching commands."""
    matched = frozenset(commands)
    er = surface.get("execution_restrictions", {})
    rs = {c: dict(i) for c, i in er.items() if c in matched}
    es = [
        {"command": e["command"], "kind": e["kind"], "resources": list(e["resources"])}
        for e in surface.get("entries", ())
        if any(c in matched for c in _expand_surface_entry_commands(e["command"]))
    ]
    mp = surface.get("management_prefix", "/v2")
    ip = surface.get("inference_prefix", "/v1")
    return _mk(mp, ip, rs, dict(surface.get("release_certification", _CERT)), es)
