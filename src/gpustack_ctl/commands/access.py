"""Access and API key subcommands."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..core.control_input import (
    register_route_argument,
    register_write_confirmation,
)
from ..core.read_deadline import register_read_timeout

if TYPE_CHECKING:
    from ..core.context import CLIContext


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    parser = subparsers.add_parser(
        "access",
        help="Create and inspect route access information.",
        parents=list(parents),
    )

    children = parser.add_subparsers(dest="subcommand", required=True)

    create_parser = children.add_parser(
        "create",
        help="Create a scoped inference API key for a route.",
        parents=list(parents),
    )
    register_route_argument(create_parser)
    register_write_confirmation(create_parser)
    create_parser.add_argument("--key-name")
    create_parser.add_argument("--description")
    create_parser.add_argument(
        "--expires-in", type=int, help="Key lifetime in seconds; 0 requests no expiry."
    )
    create_parser.set_defaults(handler=handle_create, requires_settings=True)

    show_parser = children.add_parser(
        "show",
        help="Show access snippets for an existing route.",
        parents=list(parents),
    )
    register_route_argument(show_parser)
    api_key_value = show_parser.add_mutually_exclusive_group()
    api_key_value.add_argument("--api-key-value")
    api_key_value.add_argument(
        "--api-key-file", help="Private file containing the key to include in snippets."
    )
    api_key_value.add_argument(
        "--api-key-stdin",
        "--api-key-value-stdin",
        dest="api_key_value_stdin",
        action="store_true",
        help="Read the raw API key from stdin instead of exposing it in argv.",
    )
    register_read_timeout(show_parser)
    show_parser.set_defaults(handler=handle_show, requires_settings=True)


def handle_create(args: Namespace, context: CLIContext) -> dict:
    from ..core.errors import ArgumentError, UserActionRequiredError
    from ..core.redaction import scrub_public_text
    from ..output import render_success
    from ..resources.access_management import create_route_access

    if args.expires_in is not None and args.expires_in < 0:
        raise ArgumentError(
            "API key expiry must be zero or greater.",
            details={"expires_in": args.expires_in},
        )
    if not args.yes:
        raise UserActionRequiredError("Inference key creation requires --yes.")
    client = context.client_builder(context.settings)
    result, warnings = create_route_access(
        client,
        management_base_url=context.settings.gpustack_url or "",
        route_name=args.route,
        key_name=args.key_name,
        description=args.description,
        expires_in=args.expires_in,
    )
    route_name = scrub_public_text(result["route"]["name"])
    return render_success(
        summary=f"Generated access info for route {route_name}.",
        data=result,
        warnings=warnings,
    )


def handle_show(args: Namespace, context: CLIContext) -> dict:
    from ..core.redaction import scrub_public_text
    from ..output import render_success
    from ..resources.access_management import AccessShowOptions, show_route_access

    client = context.client_builder(context.settings)
    result, warnings = show_route_access(
        client,
        management_base_url=context.settings.gpustack_url or "",
        options=AccessShowOptions(
            route_name=args.route, api_key_value=_api_key_value(args)
        ),
    )
    route_name = scrub_public_text(result["route"]["name"])
    return render_success(
        summary=f"Generated access info for route {route_name}.",
        data=result,
        warnings=warnings,
    )


def _api_key_value(args: Namespace) -> str | None:
    from ..core.credential_input import read_credential

    return read_credential(
        value=args.api_key_value,
        path=getattr(args, "api_key_file", None),
        use_stdin=args.api_key_value_stdin,
    )
