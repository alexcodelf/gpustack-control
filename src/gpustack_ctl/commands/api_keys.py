from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..core.control_input import (
    register_dry_run_option,
    register_resource_selector,
    register_write_confirmation,
)
from ..core.read_deadline import register_read_timeout

if TYPE_CHECKING:
    from ..core.context import CLIContext


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    parser = subparsers.add_parser(
        "api-keys", help="Manage API keys.", parents=list(parents)
    )

    children = parser.add_subparsers(dest="subcommand", required=True)
    p = children.add_parser(
        "list", help="List key metadata without secret values.", parents=list(parents)
    )
    p.add_argument(
        "--user-id",
        help="Filter keys by owner user ID, or '*' for platform-admin cross-user listing.",
    )
    p.add_argument(
        "--search",
        help="Filter keys by name substring.",
    )
    p.add_argument(
        "--sort-by",
        metavar="FIELDS",
        help="Comma-separated sort fields with optional leading '-' for descending order.",
    )
    register_read_timeout(p)
    p.set_defaults(handler=handle_list, requires_settings=True)
    p = children.add_parser(
        "get",
        help="Read one key's metadata; secrets are not retrievable.",
        parents=list(parents),
    )
    register_resource_selector(p, allow_name_flag=True)
    register_read_timeout(p)
    p.set_defaults(handler=handle_get, requires_settings=True)
    p = children.add_parser(
        "create",
        help="Create an explicitly scoped key and reveal its secret once.",
        parents=list(parents),
    )
    p.add_argument("--name", required=True)
    p.add_argument("--description")
    p.add_argument("--scope", action="append", required=True)
    p.add_argument("--allowed-model-name", action="append")
    p.add_argument("--expires-in", type=int)
    register_dry_run_option(p)
    register_write_confirmation(p)
    p.set_defaults(handler=handle_create, requires_settings=True)
    p = children.add_parser(
        "update",
        help="Update key description or restrictions; names are immutable.",
        parents=list(parents),
    )
    register_resource_selector(p, allow_name_flag=False)
    p.add_argument("--description")
    p.add_argument("--scope", action="append")
    p.add_argument("--allowed-model-name", action="append")
    p.add_argument(
        "--clear",
        action="append",
        choices=("description", "allowed_model_names"),
        help="Clear an optional field (description or allowed_model_names); repeatable.",
    )
    register_dry_run_option(p)
    register_write_confirmation(p)
    p.set_defaults(handler=handle_update, requires_settings=True)
    p = children.add_parser(
        "delete",
        help="Delete a key and revoke its consumers' access.",
        parents=list(parents),
    )
    register_resource_selector(p, allow_name_flag=True)
    register_dry_run_option(p)
    register_write_confirmation(p)
    p.set_defaults(handler=handle_delete, requires_settings=True)


def _resolve_api_key_id(client: Any, args: Namespace) -> int:
    from ..resources.resource_selector import resolve_resource_id

    return resolve_resource_id(
        client,
        args,
        collection="api_keys",
        resource_label="API key",
        resource_slug="api_key",
        list_params={"user_id": "*"},
    )


def handle_list(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.api_key_management import list_keys

    client = context.client_builder(context.settings)
    return render_success(
        summary="Listed API keys.",
        data=list_keys(
            client,
            user_id=args.user_id,
            search=args.search,
            sort_by=getattr(args, "sort_by", None),
        ),
    )


def handle_get(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.api_key_management import get_key

    client = context.client_builder(context.settings)
    key_id = _resolve_api_key_id(client, args)
    return render_success(
        summary=f"Retrieved API key {key_id}.",
        data={"resource": get_key(client, key_id)},
    )


def handle_create(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..core.errors import UserActionRequiredError
    from ..core.redaction import scrub_public_text
    from ..output import render_success
    from ..resources.api_key_management import create_key

    dry_run = bool(getattr(args, "dry_run", False))
    yes = bool(getattr(args, "yes", False))
    public_name = scrub_public_text(args.name)
    payload = {
        "name": args.name,
        **({"description": args.description} if args.description is not None else {}),
        "scope": args.scope,
        "allowed_model_names": args.allowed_model_name,
        "expires_in": args.expires_in,
    }
    if dry_run:
        return render_success(
            summary=f"Dry-run preview for creating API key {public_name}; no changes were written.",
            data=create_key(None, payload, yes=False, dry_run=True),
        )
    if not yes:
        raise UserActionRequiredError("API key creation requires --yes.")
    return render_success(
        summary=f"Created API key {public_name}.",
        data={
            "resource": create_key(
                context.client_builder(context.settings),
                payload,
                yes,
            )
        },
    )


def handle_update(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..core.errors import UserActionRequiredError, ValidationError
    from ..output import render_success
    from ..resources.api_key_management import update_key, validate_key_update_payload

    dry_run = bool(getattr(args, "dry_run", False))
    yes = bool(getattr(args, "yes", False))
    clears = list(dict.fromkeys(getattr(args, "clear", None) or []))
    conflicts: list[str] = []
    if "description" in clears and args.description is not None:
        conflicts.append("description")
    if "allowed_model_names" in clears and args.allowed_model_name is not None:
        conflicts.append("allowed_model_names")
    if conflicts:
        raise ValidationError(
            "Cannot set and --clear the same API key field in one update.",
            details={
                "reason": "conflicting_clear_fields",
                "fields": conflicts,
                "request_outcome": "not_sent",
            },
        )
    payload: dict[str, Any] = {
        k: v
        for k, v in {
            "description": args.description,
            "scope": args.scope,
            "allowed_model_names": args.allowed_model_name,
        }.items()
        if v is not None
    }
    for field in clears:
        payload[field] = None
    if not payload:
        raise ValidationError("api key update requires at least one field")
    if not dry_run and not yes:
        raise UserActionRequiredError("API key update requires --yes.")
    validate_key_update_payload(payload)
    client = context.client_builder(context.settings)
    key_id = _resolve_api_key_id(client, args)
    result = update_key(client, key_id, payload, yes, dry_run=dry_run)
    if dry_run:
        return render_success(
            summary=f"Dry-run preview for API key {key_id}; no changes were written.",
            data=result,
        )
    return render_success(
        summary=f"Updated API key {key_id}.",
        data={"resource": result},
    )


def handle_delete(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..core.errors import UserActionRequiredError
    from ..output import render_success
    from ..resources.api_key_management import delete_key

    dry_run = bool(getattr(args, "dry_run", False))
    yes = bool(getattr(args, "yes", False))
    if not dry_run and not yes:
        raise UserActionRequiredError("API key deletion requires --yes.")
    client = context.client_builder(context.settings)
    key_id = _resolve_api_key_id(client, args)
    result = delete_key(client, key_id, yes, dry_run=dry_run)
    if dry_run:
        return render_success(
            summary=f"Dry-run preview for deleting API key {key_id}; no changes were written.",
            data=result,
        )
    return render_success(
        summary=f"Deleted API key {key_id}.",
        data={"resource": result},
    )
