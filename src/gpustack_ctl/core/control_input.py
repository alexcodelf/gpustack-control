from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from typing import Any

from .errors import ArgumentError, UserActionRequiredError, ValidationError
from .redaction import (
    redact_sensitive_fields,
    redact_url_credentials,
    scrub_inline_secrets,
)
from .value_utils import strict_json_loads

ASCII_INT_RE = re.compile(r"[+-]?[0-9]+")


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def positive_id(value: str) -> int:
    try:
        return positive_int(value)
    except argparse.ArgumentTypeError as exc:
        raise argparse.ArgumentTypeError("id must be a positive integer") from exc


def register_resource_id(
    parser: argparse.ArgumentParser, *, dest: str = "id", value_type: Any = positive_id
) -> None:
    """Accept one exact ID, positionally or through the explicit flag."""
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument(
        dest,
        nargs="?",
        default=argparse.SUPPRESS,
        type=value_type,
        metavar="ID",
        help="Exact resource ID; --id accepts the same value.",
    )
    selector.add_argument("--id", dest=dest, type=value_type)


def make_positional_selector_action(id_dest: str) -> type[argparse.Action]:
    """Route numeric positional selectors to id_dest and reject non-positive ints."""

    class _PositionalSelectorAction(argparse.Action):
        def __call__(
            self,
            parser: argparse.ArgumentParser,
            namespace: argparse.Namespace,
            values: Any,
            option_string: str | None = None,
        ) -> None:
            if values is None:
                return
            raw = str(values).strip()
            if ASCII_INT_RE.fullmatch(raw):
                number = int(raw)
                if number <= 0:
                    raise argparse.ArgumentError(self, "id must be a positive integer")
                setattr(namespace, id_dest, number)
                return
            setattr(namespace, self.dest, values)

    return _PositionalSelectorAction


def register_resource_selector(
    parser: argparse.ArgumentParser,
    *,
    id_dest: str = "id",
    allow_name_flag: bool = True,
) -> None:
    """Accept one numeric ID or exact name, positionally or via explicit flags."""
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument(
        "resource_selector",
        nargs="?",
        default=argparse.SUPPRESS,
        action=make_positional_selector_action(id_dest),
        metavar="ID_OR_NAME",
        help="Numeric resource ID or exact resource name.",
    )
    selector.add_argument(
        "--id",
        dest=id_dest,
        type=positive_id,
        help="Exact numeric resource ID.",
    )
    if allow_name_flag:
        selector.add_argument(
            "--name",
            dest="selector_name",
            help="Exact resource name.",
        )


def register_dry_run_option(parser: argparse.ArgumentParser) -> None:
    """Register --dry-run to preview observed update diffs without writing."""
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Preview observed before/after changes and preflight checks without "
            "sending a write; --yes/--confirm is not required."
        ),
    )


def register_output_path_flag(
    parser: Any,
    *,
    primary: str,
    aliases: Sequence[str],
    dest: str,
    required: bool = False,
    metavar: str = "PATH",
    help: str | None = None,
) -> None:
    """Register one output-path flag and mutually exclusive aliases sharing `dest`."""
    group = parser.add_mutually_exclusive_group(required=required)
    primary_kwargs: dict[str, Any] = {
        "dest": dest,
        "metavar": metavar,
    }
    if help is not None:
        primary_kwargs["help"] = help
    group.add_argument(primary, **primary_kwargs)
    for alias in aliases:
        group.add_argument(
            alias,
            dest=dest,
            metavar=metavar,
            help=f"Alias for {primary}.",
        )


def build_dry_run_preview(
    *,
    operation: str,
    method: str,
    path: str,
    payload: Any = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a uniform, redacted dry-run preview payload without mutating state."""
    redacted_payload = (
        scrub_inline_secrets(
            redact_url_credentials(
                redact_sensitive_fields(payload), preserve_locations=True
            )
        )
        if payload is not None
        else None
    )
    return {
        "operation": operation,
        "dry_run": True,
        "remote_write": False,
        "phase": "dry_run",
        "request_outcome": "not_sent",
        "planned_request": {
            "method": method.upper(),
            "path": path,
            "payload": redacted_payload,
        },
        **(details or {}),
    }


def register_route_argument(
    parser: argparse.ArgumentParser, *, required: bool = True
) -> None:
    """Accept one exact route name without inferring a deployment name or ID."""
    selector = parser.add_mutually_exclusive_group(required=required)
    selector.add_argument(
        "route",
        nargs="?",
        default=argparse.SUPPRESS,
        metavar="ROUTE",
        help="Exact route name; --route accepts the same value.",
    )
    selector.add_argument("--route")


def register_apply_evidence(parser: argparse.ArgumentParser) -> None:
    parser.set_defaults(apply_evidence_input=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--receipt-file",
        "-f",
        help="Successful apply receipt with a source_plan_file reference; reads the original private plan.",
    )
    inputs.add_argument(
        "--plan-file", help="Explicit private plan for the two-file input."
    )
    parser.add_argument(
        "--apply-result-file",
        help="Successful apply receipt paired with --plan-file; cannot accompany --receipt-file.",
    )


def validate_apply_evidence(
    plan_file: str | None,
    receipt_file: str | None,
    linked_receipt_file: str | None,
) -> None:
    if linked_receipt_file is not None:
        if plan_file is not None or receipt_file is not None:
            raise ArgumentError(
                "Choose --receipt-file or --plan-file with --apply-result-file.",
                details={"reason": "apply_evidence_conflict"},
            )
    elif plan_file is None or receipt_file is None:
        raise ArgumentError(
            "--plan-file requires --apply-result-file; alternatively use --receipt-file.",
            details={"reason": "apply_evidence_incomplete"},
        )


def parse_json_argument(value: str | bytes, *, option: str) -> Any:
    """Reject ambiguous JSON consistently without echoing potentially secret input."""
    try:
        return strict_json_loads(value)
    except (ValueError, UnicodeError, RecursionError):
        raise ValidationError(
            f"{option} must contain valid JSON without duplicate keys or non-finite numbers.",
            details={"option": option},
        ) from None


def register_write_confirmation(
    parser: argparse.ArgumentParser, *, help_text: str | None = None
) -> None:
    """Declare an ordinary remote write and its explicit confirmation together."""
    parser.set_defaults(confirmation="yes")
    parser.add_argument(
        "--yes",
        "--confirm",
        dest="yes",
        action="store_true",
        help=help_text
        or "Confirm this explicit write (--confirm is accepted as an alias), including on a TTY; never bypasses authorization or safety checks.",
    )


def confirm_change(
    *, yes: bool, url: str, operation: str, changes: dict[str, Any]
) -> None:
    if yes:
        return
    raise UserActionRequiredError(
        "Writes require explicit --yes (or --confirm), including on a TTY; review the target and changes first.",
        details={
            "reason": "confirmation_required",
            "url": url,
            "operation": operation,
            "changes": scrub_inline_secrets(
                redact_url_credentials(
                    redact_sensitive_fields(changes), preserve_locations=True
                )
            ),
        },
    )


_DEFAULT_SORT_FIELD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")


def validate_sort_by(
    sort_by: Any,
    *,
    allowed_fields: Sequence[str] | None = None,
    resource_label: str = "resource",
    field_pattern: re.Pattern[str] | None = None,
) -> str | None:
    """Validate comma-separated ``--sort-by`` field names against optional rules."""
    if sort_by is None:
        return None
    effective_pattern = (
        _DEFAULT_SORT_FIELD_RE if field_pattern is None else field_pattern
    )
    allowed_list = list(allowed_fields) if allowed_fields is not None else None
    allowed_set = frozenset(allowed_list) if allowed_list is not None else None

    def _details(**extra: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "reason": "invalid_sort_by",
            "sort_by": sort_by,
            "request_outcome": "not_sent",
            **extra,
        }
        if allowed_list is not None:
            payload["allowed_fields"] = allowed_list
        return payload

    if not isinstance(sort_by, str) or not sort_by.strip():
        raise ValidationError(
            "--sort-by must be a non-empty comma-separated list of sortable fields.",
            details=_details(),
        )
    normalized_parts: list[str] = []
    for raw_part in sort_by.split(","):
        if not raw_part:
            raise ValidationError(
                "--sort-by must not contain empty field entries.",
                details=_details(),
            )
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw_part):
            raise ValidationError(
                f"Invalid sort field {raw_part!r} on {resource_label}.",
                details=_details(field=raw_part),
            )
        part = raw_part
        field_name = part[1:] if part.startswith("-") else part
        if not field_name or not effective_pattern.fullmatch(field_name):
            raise ValidationError(
                f"Invalid sort field {part!r} on {resource_label}.",
                details=_details(field=field_name),
            )
        if allowed_set is not None and field_name not in allowed_set:
            raise ValidationError(
                f"Field {field_name!r} is not sortable on {resource_label}.",
                details=_details(field=field_name),
            )
        normalized_parts.append(part)
    return ",".join(normalized_parts)


def validate_log_tail(tail: int) -> None:
    """-1 reads the whole log, as the Server does; 0 and other negatives do not."""

    if type(tail) is not int or (tail <= 0 and tail != -1):
        raise ValidationError(
            "Log tail must be a positive integer or -1 for the whole log.",
            details={"tail": tail},
        )
