"""Shared argparse registration and validation helpers for control commands."""

from __future__ import annotations

import argparse
import re
from contextlib import suppress
from typing import Any

from . import redaction as _red
from .errors import ArgumentError, UserActionRequiredError, ValidationError
from .value_utils import strict_json_loads

ASCII_INT_RE = re.compile(r"[+-]?[0-9]+")
_SORT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")
_DRY_H = "Preview observed before/after changes and preflight checks without sending a write; --yes/--confirm is not required."
_CNF_H = "Confirm this explicit write (--confirm is accepted as an alias), including on a TTY; never bypasses authorization or safety checks."
_CNF_E = "Writes require explicit --yes (or --confirm), including on a TTY; review the target and changes first."
_RCPT_H = "Successful apply receipt with a source_plan_file reference; reads the original private plan."
_ARCPT_H = (
    "Successful apply receipt paired with --plan-file; cannot accompany --receipt-file."
)


def _pos(val: str, lbl: str) -> int:
    n = 0
    with suppress(ValueError):
        n = int(val)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"{lbl} must be a positive integer")
    return n


def positive_int(value: str) -> int:
    """Parse a positive integer CLI argument."""
    return _pos(value, "value")


def positive_id(value: str) -> int:
    """Parse a positive integer resource ID argument."""
    return _pos(value, "id")


def _pos_or_flag(
    p: Any, pos: str, fl: str, req: bool, meta: str, h: str, vt: Any = None
) -> None:
    sel = p.add_mutually_exclusive_group(required=req)
    kw: dict[str, Any] = {"type": vt} if vt is not None else {}
    sel.add_argument(
        pos, nargs="?", default=argparse.SUPPRESS, metavar=meta, help=h, **kw
    )
    sel.add_argument(fl, **({"dest": pos, **kw} if vt is not None else {}))


def register_resource_id(
    parser: Any, *, dest: str = "id", value_type: Any = positive_id
) -> None:
    """Accept one exact ID, positionally or through --id."""
    h = "Exact resource ID; --id accepts the same value."
    _pos_or_flag(parser, dest, "--id", True, "ID", h, value_type)


def make_positional_selector_action(id_dest: str) -> type[argparse.Action]:
    """Route numeric positional selectors to id_dest and reject non-positive ints."""

    class _PositionalSelectorAction(argparse.Action):
        def __call__(self, p: Any, ns: Any, vals: Any, opt: str | None = None) -> None:
            if vals is not None:
                if ASCII_INT_RE.fullmatch(raw := str(vals).strip()):
                    if (n := int(raw)) <= 0:
                        raise argparse.ArgumentError(
                            self, "id must be a positive integer"
                        )
                    setattr(ns, id_dest, n)
                else:
                    setattr(ns, self.dest, vals)

    return _PositionalSelectorAction


def register_resource_selector(
    parser: Any, *, id_dest: str = "id", allow_name_flag: bool = True
) -> None:
    """Accept one numeric ID or exact name, positionally or via flags."""
    sel = parser.add_mutually_exclusive_group(required=True)
    kw: dict[str, Any] = {
        "nargs": "?",
        "default": argparse.SUPPRESS,
        "action": make_positional_selector_action(id_dest),
    }
    h = "Numeric resource ID or exact resource name."
    sel.add_argument("resource_selector", metavar="ID_OR_NAME", help=h, **kw)
    h = "Exact numeric resource ID."
    sel.add_argument("--id", dest=id_dest, type=positive_id, help=h)
    if allow_name_flag:
        sel.add_argument("--name", dest="selector_name", help="Exact resource name.")


def register_dry_run_option(parser: Any) -> None:
    """Register --dry-run to preview update diffs without sending a write."""
    parser.add_argument("--dry-run", action="store_true", help=_DRY_H)


def register_output_path_flag(
    parser: Any,
    *,
    primary: str,
    aliases: Any,
    dest: str,
    required: bool = False,
    metavar: str = "PATH",
    help: str | None = None,
) -> None:
    """Register one output-path flag and mutually exclusive aliases sharing dest."""
    grp = parser.add_mutually_exclusive_group(required=required)
    kw: dict[str, Any] = {"dest": dest, "metavar": metavar}
    if help is not None:
        kw["help"] = help
    grp.add_argument(primary, **kw)
    for a in aliases:
        grp.add_argument(a, dest=dest, metavar=metavar, help=f"Alias for {primary}.")


def _scrub(val: Any) -> Any:
    s = _red.redact_sensitive_fields(val)
    u = _red.redact_url_credentials(s, preserve_locations=True)
    return _red.scrub_inline_secrets(u)


def build_dry_run_preview(
    *, operation: str, method: str, path: str, payload: Any = None, details: Any = None
) -> dict[str, Any]:
    """Construct a redacted dry-run preview payload without mutating state."""
    pl = {"method": method.upper(), "path": path}
    pl["payload"] = None if payload is None else _scrub(payload)
    base = {"operation": operation, "dry_run": True, "remote_write": False}
    req = {"phase": "dry_run", "request_outcome": "not_sent", "planned_request": pl}
    return {**base, **req, **(details or {})}


def register_route_argument(parser: Any, *, required: bool = True) -> None:
    """Accept one exact route name positionally or through --route."""
    h = "Exact route name; --route accepts the same value."
    _pos_or_flag(parser, "route", "--route", required, "ROUTE", h)


def register_apply_evidence(parser: Any) -> None:
    """Register plan and apply-receipt flags for verification commands."""
    parser.set_defaults(apply_evidence_input=True)
    inp = parser.add_mutually_exclusive_group(required=True)
    inp.add_argument("--receipt-file", "-f", help=_RCPT_H)
    h = "Explicit private plan for the two-file input."
    inp.add_argument("--plan-file", help=h)
    parser.add_argument("--apply-result-file", help=_ARCPT_H)


def validate_apply_evidence(
    plan_file: Any, receipt_file: Any, linked_receipt_file: Any
) -> None:
    """Verify mutually exclusive plan/receipt verification inputs."""
    if linked_receipt_file is not None:
        if plan_file is not None or receipt_file is not None:
            m = "Choose --receipt-file or --plan-file with --apply-result-file."
            raise ArgumentError(m, details={"reason": "apply_evidence_conflict"})
    elif plan_file is None or receipt_file is None:
        m = "--plan-file requires --apply-result-file; alternatively use --receipt-file."
        raise ArgumentError(m, details={"reason": "apply_evidence_incomplete"})


def parse_json_argument(value: str | bytes, *, option: str) -> Any:
    """Parse strict JSON CLI input without echoing secret values on failure."""
    try:
        return strict_json_loads(value)
    except (ValueError, UnicodeError, RecursionError):
        m = f"{option} must contain valid JSON without duplicate keys or non-finite numbers."
        raise ValidationError(m, details={"option": option}) from None


def register_write_confirmation(parser: Any, *, help_text: str | None = None) -> None:
    """Register --yes/--confirm and mark a parser as a remote write."""
    parser.set_defaults(confirmation="yes")
    h = help_text or _CNF_H
    parser.add_argument("--yes", "--confirm", dest="yes", action="store_true", help=h)


def confirm_change(*, yes: bool, url: str, operation: str, changes: Any) -> None:
    """Require explicit --yes/--confirm before performing a write."""
    if not yes:
        det = {"reason": "confirmation_required", "url": url, "operation": operation}
        det["changes"] = _scrub(changes)
        raise UserActionRequiredError(_CNF_E, details=det)


def validate_sort_by(
    sort_by: Any,
    *,
    allowed_fields: Any = None,
    resource_label: str = "resource",
    field_pattern: Any = None,
) -> str | None:
    """Validate comma-separated --sort-by field names against optional rules."""
    if sort_by is None:
        return None
    pat = _SORT_RE if field_pattern is None else field_pattern
    al = list(allowed_fields) if allowed_fields is not None else None
    aset = frozenset(al) if al is not None else None

    def _fail(msg: str, field: Any = None) -> ValidationError:
        d: dict[str, Any] = {"reason": "invalid_sort_by", "sort_by": sort_by}
        d["request_outcome"] = "not_sent"
        if al is not None:
            d["allowed_fields"] = al
        if field is not None:
            d["field"] = field
        return ValidationError(msg, details=d)

    if not isinstance(sort_by, str) or not sort_by.strip():
        m = "--sort-by must be a non-empty comma-separated list of sortable fields."
        raise _fail(m)
    for raw in sort_by.split(","):
        if not raw:
            raise _fail("--sort-by must not contain empty field entries.")
        f = raw[1:] if raw.startswith("-") else raw
        bad_c = any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in raw)
        if bad_c or not f or not pat.fullmatch(f):
            m = f"Invalid sort field {raw!r} on {resource_label}."
            raise _fail(m, raw if bad_c else f)
        if aset is not None and f not in aset:
            raise _fail(f"Field {f!r} is not sortable on {resource_label}.", f)
    return sort_by


def validate_log_tail(tail: int) -> None:
    """Validate log --tail (-1 reads the full log; 0 and other negatives fail)."""
    if type(tail) is not int or (tail <= 0 and tail != -1):
        m = "Log tail must be a positive integer or -1 for the whole log."
        raise ValidationError(m, details={"tail": tail})
