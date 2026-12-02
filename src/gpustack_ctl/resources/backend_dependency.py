"""Bind deployment plans to the Server's visible backend configuration."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.errors import (
    CLIError,
    PlanExpiredError,
    PlanInvalidError,
    UserActionRequiredError,
)
from ..core.value_utils import int_or_none
from ..models.configuration_identity import configuration_digest
from .backends import display_backend_name

_RECORD_METADATA = frozenset(
    {
        "id",
        "backend_name",
        "owner_principal_id",
        "created_at",
        "updated_at",
        "deleted_at",
        "description",
        "icon",
        "common_parameters",
        "source_name",
        "source_type",
        "version_configs",
        "built_in_version_configs",
        "framework_index_map",
    }
)


_NON_FALLBACK_MERGE_FIELDS = frozenset(
    {
        "backend_name",
        "owner_principal_id",
        "version_configs",
        "built_in_version_configs",
        "id",
        "created_at",
        "updated_at",
        "deleted_at",
    }
)


def _resolve_target_org_id(
    requested_org_id: str | None,
    cluster_owner_principal_id: int | None,
) -> tuple[int | None, bool]:
    """Resolve effective model owner org (requested header takes precedence)."""
    if requested_org_id is not None:
        org_id = int_or_none(requested_org_id, coerce=True)
        if org_id is None or org_id <= 0:
            return None, False
        return org_id, True
    if cluster_owner_principal_id is not None:
        if (
            type(cluster_owner_principal_id) is not int
            or cluster_owner_principal_id <= 0
        ):
            return None, False
        return cluster_owner_principal_id, True
    return None, True


def _merge_platform_and_org_rows(
    platform_row: dict[str, Any], org_row: dict[str, Any]
) -> dict[str, Any]:
    """Merge uncollapsed Platform and Org rows matching GPUStack 2.3.0 semantics."""
    merged = deepcopy(org_row)
    for key, platform_value in platform_row.items():
        if key in _NON_FALLBACK_MERGE_FIELDS:
            continue
        if merged.get(key) is None and platform_value is not None:
            merged[key] = deepcopy(platform_value)
    for flag in ("enabled", "is_built_in"):
        org_flag = org_row.get(flag)
        platform_flag = platform_row.get(flag)
        if (org_flag is not None and type(org_flag) is not bool) or (
            platform_flag is not None and type(platform_flag) is not bool
        ):
            continue
        if org_flag is not None or platform_flag is not None:
            merged[flag] = bool(org_flag) or bool(platform_flag)
    for map_field in ("version_configs", "built_in_version_configs"):
        p_map = platform_row.get(map_field)
        o_map = org_row.get(map_field)
        if (p_map is not None and not isinstance(p_map, dict)) or (
            o_map is not None and not isinstance(o_map, dict)
        ):
            raise ValueError(f"invalid {map_field}")
        if p_map is not None or o_map is not None:
            merged[map_field] = {
                **deepcopy(p_map or {}),
                **deepcopy(o_map or {}),
            }
    return merged


def _select_backend_row(
    matches: list[dict[str, Any]],
    requested_org_id: str | None,
    *,
    cluster_owner_principal_id: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
    """Resolve effective backend row (and optional platform base row when merged)."""
    if not matches:
        return None
    target_org_id, valid_target = _resolve_target_org_id(
        requested_org_id, cluster_owner_principal_id
    )
    if not valid_target:
        return None
    if len(matches) == 1:
        row = matches[0]
        if target_org_id is not None and "owner_principal_id" in row:
            owner = row.get("owner_principal_id")
            if owner is not None and (type(owner) is not int or owner != target_org_id):
                return None
        return row, None
    for row in matches:
        if "owner_principal_id" not in row:
            return None
        owner = row.get("owner_principal_id")
        if owner is not None and (type(owner) is not int or owner <= 0):
            return None
    platform_matches = [row for row in matches if row.get("owner_principal_id") is None]
    if len(platform_matches) > 1:
        return None
    platform_row = platform_matches[0] if platform_matches else None
    if target_org_id is not None:
        org_matches = [
            row for row in matches if row.get("owner_principal_id") == target_org_id
        ]
        if len(org_matches) > 1:
            return None
        org_row = org_matches[0] if org_matches else None
        if org_row is not None and platform_row is not None:
            return org_row, platform_row
        if org_row is not None:
            return org_row, None
        if platform_row is not None:
            return platform_row, None
        return None
    if platform_row is not None:
        return platform_row, None
    return None


def _custom_unseeded_record(target: str) -> dict[str, Any]:
    """Bind the built-in Custom backend when the Server does not seed a DB row."""
    return {
        "target": target,
        "status": "bound",
        "identity": {
            "id": None,
            "backend_name": "Custom",
            "owner_principal_id": None,
            "created_at": None,
            "scope_status": "unseeded",
        },
        "resolved_version": None,
        "configuration_hash": configuration_digest({}),
        "field_hashes": {},
        "image_identity": "digest_unknown",
    }


def _explode_version(version: str | None) -> list[int | list[int]]:
    """Split a version string into comparable numeric/prerelease segments."""
    if version is None:
        return []
    normalized = version.replace("-", ".").replace("_", ".").replace("+", ".")
    parts: list[int | list[int]] = []
    for token in normalized.split("."):
        if token.isascii() and token.isdigit():
            parts.append(int(token))
            continue
        if token.startswith("alpha"):
            parts.append([-3, *[ord(ch) for ch in token[5:]]])
        elif token.startswith("beta"):
            parts.append([-2, *[ord(ch) for ch in token[4:]]])
        elif token.startswith("rc"):
            parts.append([-1, *[ord(ch) for ch in token[2:]]])
        else:
            parts.append([ord(ch) for ch in token])
    return parts


def _compare_versions(v1: str | None, v2: str | None) -> int:
    """Compare two version strings matching GPUStack 2.3.0 compare_versions."""
    left = (v1 or "").removeprefix("v")
    right = (v2 or "").removeprefix("v")
    if left == right:
        return 0
    parts1 = _explode_version(left)
    parts2 = _explode_version(right)
    diff = len(parts1) - len(parts2)
    if diff > 0:
        parts2.extend([0] * diff)
    elif diff < 0:
        parts1.extend([0] * (-diff))
    for p1, p2 in zip(parts1, parts2, strict=False):
        if isinstance(p1, list) != isinstance(p2, list):
            p1, p2 = (p1, [p2]) if isinstance(p1, list) else ([p1], p2)
        if p1 < p2:
            return -1
        if p1 > p2:
            return 1
    return 0


def resolve_target_version(
    *,
    version_configs: Mapping[str, Any],
    default_version: str | None = None,
    is_built_in: bool = False,
    version: str | None = None,
) -> str | None:
    """Resolve the effective backend version matching GPUStack 2.3.0 semantics."""
    target_version = version or default_version
    if target_version in version_configs:
        return target_version
    if version_configs and not is_built_in:
        try:
            version_list = list(version_configs.keys())
            latest_version = version_list[0]
            for candidate in version_list[1:]:
                if _compare_versions(candidate, latest_version) > 0:
                    latest_version = candidate
            return latest_version
        except Exception:
            sorted_versions = sorted(version_configs.keys())
            return sorted_versions[-1] if sorted_versions else None
    return None


def observe_backend_dependency(
    client: Any,
    spec: Mapping[str, Any],
    *,
    cluster_owner_principal_id: int | None = None,
) -> dict[str, Any]:
    """Hash raw configuration so new Server fields remain covered."""
    adapter = adapt_client(client)
    rows = adapter.list_items_json(
        "inference_backends",
        resource_name="inference backends",
        params={"include_deprecated": True},
        paginate=True,
    )
    requested_org_id = adapter.requested_organization_id()
    targets = [("model", spec)]
    targets.extend(
        (
            f"roles.{role['name']}",
            {
                **spec,
                **{key: value for key, value in role.items() if value is not None},
            },
        )
        for role in spec.get("roles") or []
    )
    records = []
    for target, settings in targets:
        name = settings.get("backend")
        matches = [row for row in rows if row.get("backend_name") == name]
        if not matches:
            alias = display_backend_name(name)
            matches = [
                row
                for row in rows
                if display_backend_name(row.get("backend_name")) == alias
            ]
        if not matches and display_backend_name(name) == "Custom":
            records.append(_custom_unseeded_record(target))
            continue
        selected_rows = _select_backend_row(
            matches,
            requested_org_id,
            cluster_owner_principal_id=cluster_owner_principal_id,
        )
        if selected_rows is None:
            raise UserActionRequiredError(
                "The deployment backend is not uniquely visible; inspect its scope before planning.",
                details={"reason": "backend_dependency_unverified", "target": target},
            )
        primary_row, platform_base = selected_rows
        try:
            row = (
                _merge_platform_and_org_rows(platform_base, primary_row)
                if platform_base is not None
                else primary_row
            )
            # Resolution needs version keys, not the Server's schema for their
            # values. New Server fields stay in the raw configuration hash.
            versions = row.get("version_configs") or {}
            built_in_versions = row.get("built_in_version_configs") or {}
            if not isinstance(versions, dict) or not isinstance(
                built_in_versions, dict
            ):
                raise ValueError("invalid version map")
            backend_name = row.get("backend_name")
            is_built_in = row.get("is_built_in", False)
            default_version = row.get("default_version")
            requested_target = settings.get("backend_version")
            if (
                not isinstance(backend_name, str)
                or type(is_built_in) is not bool
                or (
                    default_version is not None and not isinstance(default_version, str)
                )
                or (
                    requested_target is not None
                    and not isinstance(requested_target, str)
                )
            ):
                raise ValueError("invalid backend metadata")
            all_version_keys = {**built_in_versions, **versions}
            if any(not isinstance(key, str) for key in all_version_keys):
                raise ValueError("invalid version key")
            version = resolve_target_version(
                version_configs=all_version_keys,
                default_version=default_version,
                is_built_in=is_built_in,
                version=requested_target,
            )
        except (TypeError, ValueError):
            raise UserActionRequiredError(
                "The backend version cannot be resolved from the visible record.",
                details={"reason": "backend_dependency_unverified", "target": target},
            ) from None
        values = {
            key: value for key, value in row.items() if key not in _RECORD_METADATA
        }
        environment = settings.get("env")
        defaults = values.get("default_env")
        if isinstance(environment, Mapping) and isinstance(defaults, dict):
            remaining = {
                key: value for key, value in defaults.items() if key not in environment
            }
            if remaining:
                values["default_env"] = remaining
            else:
                values.pop("default_env", None)
        elif isinstance(environment, Mapping) and defaults is None:
            values.pop("default_env", None)
        requested_version = settings.get("backend_version")
        version_key = version or requested_version or row.get("default_version")
        if requested_version and (
            version == requested_version or requested_version in built_in_versions
        ):
            values.pop("default_version", None)
        selected = versions.get(version_key)
        selected_builtin = built_in_versions.get(version_key)
        if settings.get("run_command") or (
            requested_version
            and isinstance(selected, dict)
            and selected.get("run_command")
            and selected.get("built_in_frameworks") is None
        ):
            values.pop("default_run_command", None)
        if (isinstance(selected, dict) and selected.get("entrypoint")) or (
            isinstance(selected_builtin, dict) and selected_builtin.get("entrypoint")
        ):
            values.pop("default_entrypoint", None)
        for field, config in (
            ("version_config", selected),
            ("built_in_version_config", selected_builtin),
        ):
            config = deepcopy(config)
            if isinstance(config, dict):
                for override in ("image_name", "run_command"):
                    if settings.get(override):
                        config.pop(override, None)
                frameworks = config.get("built_in_frameworks")
                if isinstance(frameworks, list) and all(
                    isinstance(item, str) for item in frameworks
                ):
                    config["built_in_frameworks"] = sorted(frameworks)
            values[field] = config
        identity: dict[str, Any] = {
            **{
                key: primary_row.get(key)
                for key in (
                    "id",
                    "backend_name",
                    "owner_principal_id",
                    "created_at",
                )
            },
            "scope_status": "declared"
            if "owner_principal_id" in primary_row
            else "unknown",
        }
        if platform_base is not None:
            identity["platform_identity"] = {
                key: platform_base.get(key)
                for key in (
                    "id",
                    "backend_name",
                    "owner_principal_id",
                    "created_at",
                )
            }
        records.append(
            {
                "target": target,
                "status": "bound",
                "identity": identity,
                "resolved_version": version,
                "configuration_hash": configuration_digest(values),
                "field_hashes": {
                    key: configuration_digest({key: value})
                    for key, value in sorted(values.items())
                },
                "image_identity": "digest_unknown",
            }
        )
    return {"status": "bound", "records": records}


def validate_backend_dependency(planned: Any) -> None:
    if (
        not isinstance(planned, dict)
        or planned.get("status") != "bound"
        or not isinstance(planned.get("records"), list)
        or not planned["records"]
        or any(
            not isinstance(record, dict)
            or not isinstance(record.get("target"), str)
            or record.get("status") != "bound"
            or not isinstance(record.get("identity"), dict)
            or not isinstance(record.get("field_hashes"), dict)
            for record in planned["records"]
        )
    ):
        raise PlanInvalidError(
            "This plan has no backend dependency evidence; generate a new plan.",
            details={"reason": "backend_dependency_missing"},
        )


def recheck_backend_dependency(
    client: Any,
    spec: Mapping[str, Any],
    planned: Any,
    *,
    cluster_owner_principal_id: int | None = None,
) -> dict[str, Any]:
    validate_backend_dependency(planned)
    try:
        current = observe_backend_dependency(
            client,
            spec,
            cluster_owner_principal_id=cluster_owner_principal_id,
        )
    except CLIError as cause:
        raise UserActionRequiredError(
            "Backend dependencies could not be re-observed; no deployment was created.",
            details={
                "reason": "backend_dependency_unverified",
                "replan_required": True,
            },
        ) from cause
    if planned != current:
        changed = set()
        before = {record["target"]: record for record in planned["records"]}
        after = {record["target"]: record for record in current["records"]}
        for target in before.keys() | after.keys():
            old, new = before.get(target, {}), after.get(target, {})
            old_hashes, new_hashes = (
                old.get("field_hashes", {}),
                new.get("field_hashes", {}),
            )
            changed.update(
                f"{target}.{field}"
                for field in old_hashes.keys() | new_hashes.keys()
                if old_hashes.get(field) != new_hashes.get(field)
            )
            changed.update(
                f"{target}.{field}"
                for field in ("identity", "status", "resolved_version")
                if old.get(field) != new.get(field)
            )
        raise PlanExpiredError(
            "Backend configuration changed after planning; generate a new plan.",
            details={
                "reason": "backend_dependency_changed",
                "replan_required": True,
                "changed_fields": sorted(changed),
            },
        )
    return current
