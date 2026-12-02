"""Summarize what one model update actually changes.

A sparse update request names fields, but the request alone does not show the
before value or whether a collection was replaced wholesale. This module reads
the observed before and after records and reports the difference per field, so
an operator can see which entries a replacement removed.
"""

from __future__ import annotations

from typing import Any


def _as_items(value: Any) -> list[Any] | None:
    """Return collection members, or None when the value is not a collection."""
    if isinstance(value, list):
        return list(value)
    if isinstance(value, dict):
        return list(value.keys())
    return None


def _added_and_removed(
    before: Any,
    after: Any,
) -> tuple[list[Any], list[Any]] | None:
    before_items = _as_items(before)
    after_items = _as_items(after)
    if before is None and after_items is not None:
        before_items = []
    if after is None and before_items is not None:
        after_items = []
    if before_items is None or after_items is None:
        return None
    return (
        [item for item in after_items if item not in before_items],
        [item for item in before_items if item not in after_items],
    )


def summarize_update_changes(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    changed_fields: list[str],
    public_before: dict[str, Any] | None = None,
    public_after: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe each requested field as added, removed or replaced.

    A field reported as unchanged is still listed: the request named it, and a
    same-value write is worth distinguishing from a real change.
    Compare observed values before projecting display values. Projected fields
    retain the change flag but omit collection members and their counts.
    """
    entries: list[dict[str, Any]] = []
    removed_total = 0
    added_total = 0
    public_before = before if public_before is None else public_before
    public_after = after if public_after is None else public_after
    for field in changed_fields:
        before_value = before.get(field)
        after_value = after.get(field)
        displayed_before = public_before.get(field)
        displayed_after = public_after.get(field)
        entry: dict[str, Any] = {
            "field": field,
            "before": displayed_before,
            "after": displayed_after,
            "changed": before_value != after_value,
        }
        projected = before_value != displayed_before or after_value != displayed_after
        if projected:
            entry["values_projected"] = True
        difference = (
            None if projected else _added_and_removed(displayed_before, displayed_after)
        )
        if difference is not None:
            added, removed = difference
            entry["added"] = added
            entry["removed"] = removed
            added_total += len(added)
            removed_total += len(removed)
        entries.append(entry)
    return {
        "fields": entries,
        "changed_count": sum(1 for entry in entries if entry["changed"]),
        "added_entry_count": added_total,
        "removed_entry_count": removed_total,
    }


def describe_update_changes(summary: dict[str, Any]) -> str:
    """Build a one-line summary for the command result line."""
    parts = [entry["field"] for entry in summary["fields"] if entry["changed"]]
    unchanged = len(summary["fields"]) - len(parts)
    described = ", ".join(parts) if parts else "no field value changed"
    if unchanged:
        described += f"; {unchanged} requested field(s) already matched"
    removed = summary["removed_entry_count"]
    if removed:
        label = "entry" if removed == 1 else "entries"
        described += f"; removed {removed} collection {label}"
    return described
