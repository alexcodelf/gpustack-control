"""Shared resource ID/name resolution and dry-run preview helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from ..clients.gpustack_adapter import adapt_client
from ..core.control_input import ASCII_INT_RE
from ..core.errors import UserActionRequiredError, ValidationError
from ..core.redaction import (
    is_sensitive_label_key,
    redact_sensitive_fields,
    scrub_log_text,
)
from ..core.value_utils import jsonable


def _extract_candidate_summary(
    item: dict[str, Any], *, name_field: str
) -> dict[str, Any]:
    entry: dict[str, Any] = {"id": item.get("id")}
    if name_field in item:
        entry[name_field] = item.get(name_field)
    for extra in (
        "effective_name",
        "owner_principal_id",
        "cluster_id",
        "backend_source",
    ):
        if extra in item and extra != name_field:
            entry[extra] = item.get(extra)
    return redact_sensitive_fields(entry)


def _lookup_exact_name_matches(
    client: Any,
    *,
    collection: str,
    resource_label: str,
    raw_name: str,
    name_field: str,
    list_params: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    adapter = adapt_client(client)
    resource_name = f"{resource_label}s"
    base_params = dict(list_params or {})
    items = adapter.list_items_json(
        collection,
        resource_name=resource_name,
        params={**base_params, "search": raw_name},
        paginate=True,
    )
    matches = [
        item
        for item in items
        if isinstance(item, dict) and item.get(name_field) == raw_name
    ]
    if not matches and collection == "model_routes" and "/" in raw_name:
        suffix = raw_name.rsplit("/", 1)[-1]
        if suffix:
            suffix_items = adapter.list_items_json(
                collection,
                resource_name=resource_name,
                params={**base_params, "search": suffix},
                paginate=True,
            )
            matches = [
                item
                for item in suffix_items
                if isinstance(item, dict) and item.get("effective_name") == raw_name
            ]
    return matches


def resolve_resource_id(
    client: Any,
    args: Any,
    *,
    collection: str,
    resource_label: str,
    resource_slug: str,
    id_dest: str = "id",
    name_field: str = "name",
    list_params: dict[str, Any] | None = None,
) -> int:
    """Resolve an explicit ID, exact name, or positional ID_OR_NAME to a positive int."""
    explicit_id = getattr(args, id_dest, None)
    if explicit_id is not None:
        if type(explicit_id) is not int or explicit_id <= 0:
            raise ValidationError(
                f"{resource_label} id must be a positive integer",
                details={"id": explicit_id, "request_outcome": "not_sent"},
            )
        return explicit_id

    selector_name = getattr(args, "selector_name", None)
    if selector_name is not None:
        raw_name = selector_name.strip() if isinstance(selector_name, str) else ""
        if not raw_name:
            raise ValidationError(
                f"{resource_label} name must not be empty.",
                details={
                    "reason": f"{resource_slug}_name_empty",
                    "request_outcome": "not_sent",
                },
            )
    else:
        raw_selector = getattr(args, "resource_selector", None)
        raw = raw_selector.strip() if isinstance(raw_selector, str) else ""
        if not raw:
            raise ValidationError(
                f"{resource_label} id or name must not be empty.",
                details={"request_outcome": "not_sent"},
            )
        if ASCII_INT_RE.fullmatch(raw):
            number = int(raw)
            if number <= 0:
                raise ValidationError(
                    f"{resource_label} id must be a positive integer",
                    details={"id": number, "request_outcome": "not_sent"},
                )
            return number
        raw_name = raw

    matches = _lookup_exact_name_matches(
        client,
        collection=collection,
        resource_label=resource_label,
        raw_name=raw_name,
        name_field=name_field,
        list_params=list_params,
    )
    if not matches:
        raise ValidationError(
            f"GPUStack {resource_label} {raw_name!r} was not found.",
            details={
                "reason": f"{resource_slug}_not_found",
                "name": raw_name,
                "request_outcome": "not_sent",
            },
        )
    if len(matches) > 1:
        candidates = [
            _extract_candidate_summary(item, name_field=name_field) for item in matches
        ]
        sorted_ids = sorted(
            {
                item_id
                for item in matches
                if type(item_id := item.get("id")) is int and item_id > 0
            }
        )
        candidates.sort(
            key=lambda entry: entry["id"] if type(entry.get("id")) is int else 0
        )
        raise UserActionRequiredError(
            f"Multiple {resource_label}s matched exact name {raw_name!r}; re-run with --id using one of {sorted_ids}.",
            details={
                "reason": f"{resource_slug}_name_ambiguous",
                "name": raw_name,
                "candidate_ids": sorted_ids,
                "candidates": candidates,
                "request_outcome": "not_sent",
            },
        )

    matched_id = matches[0].get("id")
    if type(matched_id) is not int or matched_id <= 0:
        raise ValidationError(
            f"GPUStack {resource_label} record is missing a positive integer id.",
            details={
                "reason": f"{resource_slug}_identity_invalid",
                "name": raw_name,
                "request_outcome": "not_sent",
            },
        )
    return matched_id


def redact_diff_value(value: Any, *, redact_urls: bool = False) -> Any:
    """Redact sensitive keys, inline secrets, and credentialed URLs for diff previews."""
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            out_key = (
                scrub_log_text(key_str, preserve_url_locations=True)
                if redact_urls
                else key_str
            )
            if item is not None and (
                redact_sensitive_fields({key_str: "probe"}) == {}
                or is_sensitive_label_key(key_str)
            ):
                redacted[out_key] = "[REDACTED]"
            elif item is not None and redact_sensitive_fields({key_str: item}) == {}:
                if isinstance(item, dict):
                    redacted[out_key] = redact_diff_value(item, redact_urls=redact_urls)
                else:
                    redacted[out_key] = "[REDACTED]"
            else:
                redacted[out_key] = redact_diff_value(item, redact_urls=redact_urls)
        return redacted
    if isinstance(value, list):
        return [redact_diff_value(item, redact_urls=redact_urls) for item in value]
    if redact_urls and isinstance(value, str):
        return scrub_log_text(value, preserve_url_locations=True)
    return value


def build_update_dry_run_preview(
    *,
    operation: str,
    item_id: int,
    before_raw: dict[str, Any],
    after_raw: dict[str, Any],
    fields: Iterable[str],
    public_before: dict[str, Any],
    public_after: dict[str, Any],
    equal_fn: Callable[[str, Any, Any], bool] | None = None,
    redact_urls: bool = False,
    planned_request: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct the standard dry-run preview envelope for resource update commands."""
    diff: list[dict[str, Any]] = []
    for field in fields:
        raw_b = before_raw.get(field)
        raw_a = after_raw.get(field)
        same = (
            equal_fn(field, raw_b, raw_a)
            if equal_fn is not None
            else jsonable(raw_b) == jsonable(raw_a)
        )
        if same:
            continue
        diff.append(
            {
                "field": field,
                "before": redact_diff_value(jsonable(raw_b), redact_urls=redact_urls),
                "after": redact_diff_value(jsonable(raw_a), redact_urls=redact_urls),
            }
        )
    preview: dict[str, Any] = {
        "operation": operation,
        "id": item_id,
        "dry_run": True,
        "remote_write": False,
        "phase": "dry_run",
        "request_outcome": "not_sent",
        "has_changes": bool(diff),
        "changed_fields": [entry["field"] for entry in diff],
        "diff": diff,
        "before": public_before,
        "after": public_after,
    }
    if planned_request is not None:
        preview["planned_request"] = planned_request
    return preview
