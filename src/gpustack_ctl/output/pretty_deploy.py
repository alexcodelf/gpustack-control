"""Pretty renderers for deployment, planning, evaluation, and restoration plans."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TextIO

from ..core.redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)
from ..core.update_summary import (
    describe_update_changes,
    summarize_update_changes,
)
from .rendering import (
    as_dict as _as_dict,
)
from .rendering import (
    as_list as _as_list,
)
from .rendering import (
    format_bytes as _format_bytes,
)
from .rendering import (
    print_issue_section as _print_issue_section,
)
from .rendering import (
    stringify_scalar as _stringify_scalar,
)
from .rendering import (
    table_value as _table_value,
)
from .rendering import (
    write_heading as _write_heading,
)
from .rendering import (
    write_key_values as _write_key_values,
)
from .rendering import (
    write_line as _write_line,
)
from .rendering import (
    write_server_plan_review,
)
from .rendering import (
    write_table as _write_rendering_table,
)


def _format_resource_claim(claim: dict[str, Any]) -> str | None:
    parts: list[str] = []
    for key in ("ram", "vram"):
        val = claim.get(key)
        formatted = _format_bytes(val)
        if formatted is not None:
            parts.append(f"{key}={formatted}")
    for key, val in claim.items():
        if key not in {"ram", "vram"} and val not in (None, "", [], {}):
            parts.append(f"{key}={_stringify_scalar(val)}")
    return ", ".join(parts) if parts else None


def _write_evaluation_demands(stream: TextIO, result: dict[str, Any]) -> None:
    demand_rows: list[tuple[str, Any]] = []
    claim = _as_dict(result.get("resource_claim"))
    if claim:
        summary = _format_resource_claim(claim)
        if summary:
            demand_rows.append(("resource_claim", summary))
    by_cluster = _as_dict(result.get("resource_claim_by_cluster_id"))
    for cluster_id, entry in by_cluster.items():
        entry_dict = _as_dict(entry)
        if entry_dict:
            summary = _format_resource_claim(entry_dict)
            if summary:
                demand_rows.append((f"cluster_{cluster_id}", summary))
    _write_key_values(stream, "Resource demand", demand_rows)

    role_demands_by_cluster = _as_dict(
        result.get("role_resource_demands_by_cluster_id")
    )
    if role_demands_by_cluster:
        table_rows: list[list[str]] = []
        for cluster_id, items in role_demands_by_cluster.items():
            for item in _as_list(items):
                role_dict = _as_dict(item)
                if not role_dict:
                    continue
                table_rows.append(
                    [
                        _table_value(cluster_id),
                        _table_value(role_dict.get("role")),
                        _table_value(role_dict.get("replicas")),
                        _table_value(role_dict.get("placeable")),
                        _format_bytes(role_dict.get("ram")) or "-",
                        _format_bytes(role_dict.get("vram")) or "-",
                    ]
                )
        if table_rows:
            _write_heading(stream, "Role resource demands:")
            _write_rendering_table(
                stream,
                ("CLUSTER", "ROLE", "REPLICAS", "PLACEABLE", "RAM", "VRAM"),
                table_rows,
                protect_columns=("CLUSTER", "ROLE"),
            )
            return

    role_claims = [
        item
        for item in _as_list(result.get("role_resource_claims"))
        if isinstance(item, dict)
    ]
    if role_claims:
        _write_heading(stream, "Role resource claims:")
        _write_rendering_table(
            stream,
            ("ROLE", "REPLICAS", "RAM", "VRAM"),
            [
                [
                    _table_value(item.get("role")),
                    _table_value(item.get("replicas")),
                    _format_bytes(item.get("ram")) or "-",
                    _format_bytes(item.get("vram")) or "-",
                ]
                for item in role_claims
            ],
            protect_columns=("ROLE",),
        )


def _write_evaluation_blockers(stream: TextIO, raw_blockers: Any) -> None:
    items = _as_list(raw_blockers)
    if not items:
        return
    dict_items = [item for item in items if isinstance(item, dict)]
    str_items = [item for item in items if isinstance(item, str) and item.strip()]
    if dict_items and not str_items:
        _print_issue_section(stream, "Blockers", dict_items)
        return
    _write_heading(stream, "Blockers:")
    for item in items:
        if isinstance(item, dict):
            code = item.get("code")
            prefix = f"[{code}] " if code else ""
            _write_line(stream, f"- {prefix}{item.get('message', 'Blocked.')}")
        elif item not in (None, ""):
            _write_line(stream, f"- {_stringify_scalar(item)}")


def _write_evaluation_next_hints(stream: TextIO, data: dict[str, Any]) -> None:
    hints: list[str] = []
    for field in ("next", "next_actions", "suggested_commands"):
        raw = data.get(field)
        if isinstance(raw, str) and raw.strip():
            hints.append(raw.strip())
            continue
        for item in _as_list(raw):
            if isinstance(item, str) and item.strip():
                hints.append(item.strip())
            elif isinstance(item, dict):
                cmd = item.get("command")
                desc = item.get("description")
                if isinstance(cmd, str) and cmd.strip():
                    hints.append(f"{cmd.strip()} ({desc})" if desc else cmd.strip())
                elif isinstance(desc, str) and desc.strip():
                    hints.append(desc.strip())
    if not hints:
        return
    _write_heading(stream, "Next:")
    for hint in hints:
        _write_line(stream, f"- {hint}")


def print_pretty_evaluation(payload: dict[str, Any], *, stream: TextIO) -> None:
    """Render a Server deployment evaluation report."""
    data = _as_dict(payload.get("data"))
    evaluation = _as_dict(data.get("evaluation"))
    request_dict = _as_dict(data.get("request")) or _as_dict(evaluation.get("request"))
    result_dict = _as_dict(data.get("result")) or _as_dict(evaluation.get("result"))
    results_list = [
        item for item in _as_list(data.get("results")) if isinstance(item, dict)
    ]
    context_dict = _as_dict(data.get("context")) or _as_dict(evaluation.get("context"))
    freshness_dict = _as_dict(data.get("freshness")) or _as_dict(
        evaluation.get("freshness")
    )

    _write_line(stream, payload.get("summary") or "Model evaluation")
    _write_line(
        stream, "Server assessment — not a deployment approval or resource reservation."
    )

    cluster_id = (
        data.get("cluster_id")
        if data.get("cluster_id") is not None
        else request_dict.get("cluster_id")
    )
    cluster_name = (
        data.get("cluster_name")
        or request_dict.get("cluster_name")
        or context_dict.get("cluster_name")
    )
    compatible = (
        result_dict.get("compatible")
        if "compatible" in result_dict
        else data.get("compatible")
    )
    reason = (
        data.get("reason")
        or result_dict.get("reason")
        or result_dict.get("error_message")
    )
    status_value = data.get("status")
    verdict_key = (
        "status" if not payload.get("ok") or status_value == "unknown" else "verdict"
    )
    _write_key_values(
        stream,
        "Assessment",
        [
            (verdict_key, status_value),
            ("compatible", compatible),
            ("reason", reason),
            ("cluster_id", cluster_id),
            ("cluster_name", cluster_name),
            ("spec_count", data.get("spec_count")),
            ("compatible_count", data.get("compatible_count")),
            ("incompatible_count", data.get("incompatible_count")),
            ("error_count", data.get("error_count")),
            ("phase", data.get("phase")),
            ("request_outcome", data.get("request_outcome")),
            ("evaluation_requests", data.get("evaluation_requests")),
            ("remote_execution_unknown", data.get("remote_execution_unknown")),
            ("deployment_mutation", data.get("deployment_mutation")),
            ("inference_requests", data.get("inference_requests")),
            ("result_redacted", data.get("result_redacted")),
            ("context", context_dict),
            ("freshness", freshness_dict),
        ],
        multiline=True,
    )
    _write_key_values(
        stream,
        "Submitted request",
        list(request_dict.items()),
        multiline=True,
    )
    _write_evaluation_demands(stream, result_dict)

    demand_keys = {
        "resource_claim",
        "resource_claim_by_cluster_id",
        "role_resource_claims",
        "role_resource_claims_by_cluster_id",
        "role_resource_demands_by_cluster_id",
    }
    _write_key_values(
        stream,
        "Server result (defaults are proposals)",
        [(key, val) for key, val in result_dict.items() if key not in demand_keys],
        multiline=True,
    )

    if len(results_list) > 1:
        _write_heading(stream, "Per-spec results:")
        spec_rows: list[list[str]] = []
        for idx, entry in enumerate(results_list, start=1):
            claim = _as_dict(entry.get("resource_claim"))
            msgs = [
                str(msg)
                for msg in (
                    *_as_list(entry.get("compatibility_messages")),
                    *_as_list(entry.get("scheduling_messages")),
                )
                if msg
            ]
            if entry.get("error_message"):
                msgs.insert(0, str(entry["error_message"]))
            verdict_cell = (
                "error"
                if entry.get("error") is True
                else (
                    "compatible" if entry.get("compatible") is True else "incompatible"
                )
            )
            spec_rows.append(
                [
                    f"#{idx}",
                    verdict_cell,
                    _format_bytes(claim.get("ram")) or "-",
                    _format_bytes(claim.get("vram")) or "-",
                    "; ".join(msgs) or "-",
                ]
            )
        _write_rendering_table(
            stream,
            ("SPEC", "VERDICT", "RAM", "VRAM", "MESSAGE"),
            spec_rows,
            protect_columns=("SPEC", "VERDICT"),
        )

    _write_evaluation_blockers(stream, data.get("blockers"))
    _write_evaluation_next_hints(stream, data)
    _print_issue_section(stream, "Errors", payload.get("errors"))
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def print_change_summary_fields(stream: TextIO, fields: list[dict[str, Any]]) -> None:
    """Render structured field diffs for change plans and model updates."""
    for entry in fields:
        name = _stringify_scalar(entry.get("field"))
        before_val = entry.get("before")
        after_val = entry.get("after")
        removed = _as_list(entry.get("removed"))
        added = _as_list(entry.get("added"))
        if not entry.get("changed"):
            _write_line(stream, f"- {name}: unchanged (value already matched)")
            continue
        if entry.get("values_projected"):
            _write_line(stream, f"- {name}: changed (full values hidden)")
            continue
        is_mapping_diff = (
            isinstance(before_val, dict)
            and (isinstance(after_val, dict) or after_val is None)
        ) or (before_val is None and isinstance(after_val, dict))
        if is_mapping_diff:
            before_map = _as_dict(before_val)
            after_map = _as_dict(after_val)
            updated_keys = [
                key
                for key in after_map
                if key in before_map and before_map[key] != after_map[key]
            ]
            _write_line(
                stream,
                f"- {name}: replaced ({len(after_map)} entries)"
                f"{f', {len(removed)} removed' if removed else ''}"
                f"{f', {len(added)} added' if added else ''}"
                f"{f', {len(updated_keys)} updated' if updated_keys else ''}",
            )
            for key in removed:
                _write_line(stream, f"    removed: {_table_value(key)}")
            for key in added:
                _write_line(
                    stream,
                    f"    added: {_table_value(key)}={_table_value(after_map.get(key))}",
                )
            for key in updated_keys:
                _write_line(
                    stream,
                    f"    {_table_value(key)}: {_table_value(before_map[key])} -> {_table_value(after_map[key])}",
                )
            continue
        if removed or added:
            _write_line(
                stream,
                f"- {name}: replaced ({len(_as_list(after_val))} entries)"
                f"{f', {len(removed)} removed' if removed else ''}"
                f"{f', {len(added)} added' if added else ''}",
            )
        else:
            _write_line(
                stream,
                f"- {name}: {_table_value(before_val)} -> {_table_value(after_val)}",
            )
        for item in removed:
            _write_line(stream, f"    removed: {_table_value(item)}")
        for item in added:
            _write_line(stream, f"    added: {_table_value(item)}")


def _print_pretty_apply(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    if data.get("dry_run") is True:
        planned = _as_dict(data.get("planned_request"))
        raw_body = (
            planned.get("payload") if "payload" in planned else planned.get("body")
        )
        redacted_body = (
            scrub_inline_secrets(
                redact_url_credentials(
                    redact_sensitive_fields(raw_body), preserve_locations=True
                ),
                preserve_url_locations=True,
            )
            if raw_body is not None
            else None
        )
        _write_line(
            stream,
            payload.get("summary")
            or "Dry-run preview for deployment plan; no changes were written.",
        )
        _write_line(stream, "[DRY RUN] No changes written to Server.")
        _write_key_values(
            stream,
            "Operation",
            [
                ("operation", data.get("operation") or "deploy apply"),
                ("plan_id", data.get("plan_id")),
                ("phase", "dry_run"),
                ("request_outcome", data.get("request_outcome") or "not_sent"),
            ],
        )
        if planned or data.get("plan_kind") is not None:
            req_rows: list[tuple[str, Any]] = [
                ("method", planned.get("method")),
                ("path", planned.get("path")),
                ("plan_kind", data.get("plan_kind")),
            ]
            if redacted_body not in (None, "", [], {}):
                req_rows.append(("body", redacted_body))
            _write_key_values(stream, "Planned request", req_rows, multiline=True)
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return
    _write_line(stream, payload.get("summary") or "Plan applied.")
    _write_key_values(
        stream,
        "Saved receipt",
        [("result_file", _as_dict(payload.get("meta")).get("result_file"))],
    )
    _write_key_values(
        stream,
        "Operation",
        [
            (key, data.get(key))
            for key in ("plan_id", "plan_hash", "phase", "request_outcome")
        ],
    )
    for key, title, fields in (
        (
            "identity",
            "Identity",
            (
                "server_url",
                "organization_id",
                "requested_organization_id",
                "model_id",
                "model_name",
                "route_id",
                "route_name",
                "cluster_id",
            ),
        ),
        ("model", "Model", ("id", "name", "replicas", "ready_replicas", "backend")),
        (
            "route",
            "Route",
            ("id", "route_id", "name", "effective_name", "ready", "ready_targets"),
        ),
        (
            "verification",
            "Verification",
            (
                "configuration",
                "runtime",
                "source",
                "observed_at",
                "checked_fields",
                "missing_fields",
                "mismatched_fields",
            ),
        ),
        (
            "wait",
            "Readiness",
            ("requested", "completed", "model_ready", "route_ready", "attempts"),
        ),
    ):
        values = _as_dict(data.get(key))
        _write_key_values(
            stream, title, [(field, values.get(field)) for field in fields]
        )
    for action in _as_list(data.get("next_actions")):
        command = _as_dict(action).get("command")
        if command:
            _write_line(stream, f"Next ({_as_dict(action).get('action')}): {command}")
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_deploy_plan(
    payload: dict[str, Any], *, stream: TextIO, include_summary: bool = True
) -> None:
    data = _as_dict(payload.get("data"))
    if data.get("plan_kind") == "deployment":
        write_server_plan_review(stream, data)
    else:
        if include_summary:
            _write_line(
                stream, payload.get("summary") or "Model change plan generated."
            )
        has_config_pair = isinstance(
            data.get("configuration_before"), dict
        ) or isinstance(data.get("configuration_after"), dict)
        change_summary: dict[str, Any] | None = None
        summary_line: str | None = None
        if has_config_pair:
            before_cfg = _as_dict(data.get("configuration_before"))
            after_cfg = _as_dict(data.get("configuration_after"))
            raw_changes = _as_dict(data.get("changes"))
            changed_fields = list(raw_changes.keys()) or [
                key for key in after_cfg if before_cfg.get(key) != after_cfg.get(key)
            ]
            change_summary = summarize_update_changes(
                before_cfg, after_cfg, changed_fields=changed_fields
            )
            if changed_fields or data.get("status") == "no_changes":
                summary_line = describe_update_changes(change_summary)
        reviewed_rows: list[tuple[str, Any]] = [
            (field, data.get(field))
            for field in (
                "plan_id",
                "plan_hash",
                "plan_kind",
                "status",
                "expires_at",
            )
        ]
        if summary_line is not None:
            reviewed_rows.append(("change_summary", summary_line))
        elif not has_config_pair and data.get("changes"):
            reviewed_rows.append(("changes", data.get("changes")))
        _write_key_values(stream, "Reviewed change", reviewed_rows)
        target = _as_dict(data.get("target_identity"))
        if target:
            effective_name = target.get("effective_name")
            route_name = target.get("route_name")
            _write_key_values(
                stream,
                "Target identity",
                [
                    ("model_id", target.get("model_id")),
                    ("model_name", target.get("model_name")),
                    ("route_id", target.get("route_id")),
                    ("route_name", route_name),
                    (
                        "effective_name",
                        effective_name if effective_name != route_name else None,
                    ),
                    ("cluster_id", target.get("cluster_id")),
                ],
            )
        summary_fields = (
            [
                item
                for item in _as_list(change_summary.get("fields"))
                if isinstance(item, dict)
            ]
            if change_summary is not None
            else []
        )
        if summary_fields:
            _write_heading(stream, "Changes:")
            print_change_summary_fields(stream, summary_fields)
        effect = _as_dict(data.get("change_effect"))
        impact = _as_dict(data.get("change_impact"))
        if effect or impact:
            routes = [
                _as_dict(route)
                for route in _as_list(impact.get("routes"))
                if isinstance(route, dict)
            ]
            affected_routes = (
                ", ".join(
                    f"{r.get('effective_name') or r.get('name')} (id={_stringify_scalar(r.get('id'))})"
                    for r in routes
                )
                if routes
                else None
            )
            targets = _as_list(impact.get("targets"))
            _write_key_values(
                stream,
                "Change impact",
                [
                    ("change_effect", effect.get("category")),
                    (
                        "instance_replacement_required",
                        effect.get("instance_replacement_required"),
                    ),
                    ("verification_scope", effect.get("verification_scope")),
                    ("affected_routes", affected_routes),
                    ("route_targets", len(targets) if targets else None),
                ],
            )
        follow_up = _as_dict(data.get("follow_up"))
        if follow_up:
            runtime_ver = _as_dict(follow_up.get("runtime_verification"))
            unsupported = [
                _stringify_scalar(field)
                for field in _as_list(runtime_ver.get("unsupported_fields"))
            ]
            _write_key_values(
                stream,
                "Follow-up",
                [
                    ("instance_replacement", follow_up.get("instance_replacement")),
                    ("candidate_verification", follow_up.get("candidate_verification")),
                    ("route_attribution", follow_up.get("route_attribution")),
                    ("runtime_verification", runtime_ver.get("status")),
                    (
                        "unsupported_runtime_fields",
                        ", ".join(unsupported) if unsupported else None,
                    ),
                    ("recovery", follow_up.get("recovery")),
                ],
            )
    _write_key_values(
        stream,
        "Saved plan",
        [("plan_file", _as_dict(payload.get("meta")).get("plan_file"))],
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


def _print_pretty_restore_plan(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    _write_line(
        stream,
        payload.get("summary") or "Restoration plan generated; no remote write.",
    )
    _write_key_values(stream, "Plan file", [("path", data.get("plan_file"))])
    _print_pretty_deploy_plan(
        {**payload, "data": _as_dict(data.get("plan"))},
        stream=stream,
        include_summary=False,
    )


def _print_pretty_launch_deploy(payload: dict[str, Any], *, stream: TextIO) -> None:
    data = _as_dict(payload.get("data"))
    if data.get("dry_run") is True:
        _write_line(
            stream,
            payload.get("summary")
            or "Dry-run preview for deployment; no changes were written.",
        )
        _write_line(stream, "[DRY RUN] No changes written to Server.")
        planned = _as_dict(data.get("planned_request"))
        plan = _as_dict(data.get("plan"))
        _write_key_values(
            stream,
            "Planned request",
            [
                ("method", planned.get("method")),
                ("path", planned.get("path")),
                ("plan_status", plan.get("status")),
                (
                    "cluster",
                    _as_dict(plan.get("cluster")).get("name")
                    or _as_dict(plan.get("cluster")).get("id"),
                ),
            ],
        )
        _print_issue_section(stream, "Warnings", payload.get("warnings"))
        return
    route = _as_dict(data.get("route"))
    next_steps = _as_dict(data.get("next_steps"))
    _write_line(stream, payload.get("summary") or "Deployment is ready.")
    _write_key_values(
        stream,
        "Route",
        [
            ("name", route.get("name")),
            ("effective_name", route.get("effective_name")),
            ("ready_targets", route.get("ready_targets")),
        ],
    )
    _write_key_values(
        stream,
        "Next step",
        [("access_create", next_steps.get("access_create"))],
    )
    _print_issue_section(stream, "Warnings", payload.get("warnings"))


PRETTY_RENDERERS: dict[str, Callable[..., None]] = {
    "deploy": _print_pretty_launch_deploy,
    "deploy apply": _print_pretty_apply,
    "deploy evaluate": print_pretty_evaluation,
    "deploy plan": _print_pretty_deploy_plan,
    "models restore-plan": _print_pretty_restore_plan,
}
