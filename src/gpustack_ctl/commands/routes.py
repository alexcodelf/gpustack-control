"""Model Route management and explicit access-policy commands."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..core.control_input import (
    register_dry_run_option,
    register_output_path_flag,
    register_resource_selector,
    register_write_confirmation,
)
from ..core.read_deadline import register_read_timeout

if TYPE_CHECKING:
    from ..core.context import CLIContext


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    parser = subparsers.add_parser(
        "routes", help="Inspect and manage Model Routes.", parents=list(parents)
    )

    children = parser.add_subparsers(dest="subcommand", required=True)
    list_parser = children.add_parser(
        "list", help="List Model Routes.", parents=list(parents)
    )
    list_parser.add_argument("--name", help="Exact model route name filter.")
    list_parser.add_argument("--search")
    list_parser.add_argument(
        "--categories",
        action="append",
        help="Filter by route category; repeatable.",
    )
    list_parser.add_argument(
        "--sort-by",
        metavar="FIELDS",
        help="Comma-separated sort fields with optional leading '-' for descending order.",
    )
    register_read_timeout(list_parser)
    list_parser.set_defaults(handler=handle_list, requires_settings=True)
    get_parser = children.add_parser(
        "get", help="Show one Model Route.", parents=list(parents)
    )
    register_resource_selector(get_parser, id_dest="route_id", allow_name_flag=True)
    register_read_timeout(get_parser)
    get_parser.set_defaults(handler=handle_get, requires_settings=True)
    create_parser = children.add_parser(
        "create", help="Create a Model Route.", parents=list(parents)
    )
    create_parser.add_argument("--name", required=True)
    create_parser.add_argument("--description")
    create_parser.add_argument("--categories", action="append")
    create_parser.add_argument("--meta-json")
    create_parser.add_argument("--generic-proxy", action="store_true", default=None)
    create_parser.add_argument(
        "--plugins-json",
        help="JSON object of route plugin configs (least-load, session-affinity, decision-service).",
    )
    register_output_path_flag(
        create_parser,
        primary="--result-file",
        aliases=("--output-file",),
        dest="result_file",
        help="Save private creation evidence to a new file.",
    )
    register_dry_run_option(create_parser)
    register_write_confirmation(create_parser)
    create_parser.set_defaults(handler=handle_create, requires_settings=True)
    update_parser = children.add_parser(
        "update", help="Update a Model Route.", parents=list(parents)
    )
    register_resource_selector(update_parser, id_dest="route_id", allow_name_flag=False)
    update_parser.add_argument(
        "--new-name",
        "--name",
        dest="name",
        metavar="NEW_NAME",
        help="New route name.",
    )
    update_parser.add_argument("--description")
    update_parser.add_argument("--categories", action="append")
    update_parser.add_argument("--meta-json")
    update_parser.add_argument("--generic-proxy", choices=("true", "false"))
    update_parser.add_argument(
        "--plugins-json",
        help="JSON object of route plugin configs (lb, least-load, session-affinity, decision-service); set a plugin value to null to remove it.",
    )
    update_parser.add_argument(
        "--targets-json",
        help="Replace all targets; [] explicitly removes every binding.",
    )
    register_dry_run_option(update_parser)
    register_write_confirmation(update_parser)
    update_parser.set_defaults(handler=handle_update, requires_settings=True)
    delete_parser = children.add_parser(
        "delete", help="Delete a Model Route.", parents=list(parents)
    )
    register_resource_selector(delete_parser, id_dest="route_id", allow_name_flag=True)
    register_dry_run_option(delete_parser)
    register_write_confirmation(delete_parser)
    delete_parser.set_defaults(handler=handle_delete, requires_settings=True)
    policy = children.add_parser(
        "policy",
        help="Read or change route access policy and principal grants.",
        parents=list(parents),
    ).add_subparsers(dest="policy_action", required=True)
    p = policy.add_parser(
        "get",
        help="Read route access policy and principal grants, not client snippets.",
        parents=list(parents),
    )
    register_resource_selector(p, id_dest="route_id", allow_name_flag=True)
    register_read_timeout(p)
    p.set_defaults(
        handler=handle_policy_get,
        requires_settings=True,
    )
    p = policy.add_parser(
        "set",
        help="Set an explicit route access policy and optional grants.",
        parents=list(parents),
    )
    register_resource_selector(p, id_dest="route_id", allow_name_flag=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--principals-json")
    register_dry_run_option(p)
    register_write_confirmation(p)
    p.set_defaults(
        handler=handle_policy_set,
        requires_settings=True,
    )


def _resolve_route_id(client: Any, args: Namespace) -> int:
    from ..resources.resource_selector import resolve_resource_id

    return resolve_resource_id(
        client,
        args,
        collection="model_routes",
        resource_label="model route",
        resource_slug="route",
        id_dest="route_id",
    )


def _meta(raw: str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    from ..core.control_input import parse_json_argument
    from ..core.errors import ValidationError

    value = parse_json_argument(raw, option="--meta-json")
    if not isinstance(value, dict):
        raise ValidationError("--meta-json must be a JSON object")
    return value


def _plugins(raw: str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    from ..core.control_input import parse_json_argument
    from ..core.errors import ValidationError

    value = parse_json_argument(raw, option="--plugins-json")
    if not isinstance(value, dict):
        raise ValidationError("--plugins-json must be a JSON object")
    return value


def handle_list(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.route_management import list_routes

    client = context.client_builder(context.settings)
    result = list_routes(
        client,
        search=args.search,
        name=getattr(args, "name", None),
        categories=args.categories,
        sort_by=getattr(args, "sort_by", None),
    )
    return render_success(summary=f"Listed {result['count']} route(s).", data=result)


def handle_get(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..output import render_success
    from ..resources.route_management import get_route

    client = context.client_builder(context.settings)
    route_id = _resolve_route_id(client, args)
    route = get_route(client, route_id=route_id)
    return render_success(
        summary=f"Retrieved route {route_id}.", data={"resource": route}
    )


def handle_create(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..core.context import environment_identity
    from ..core.errors import UserActionRequiredError
    from ..core.redaction import scrub_public_text
    from ..output import render_success
    from ..resources.route_management import create_route
    from ..runtime.operation_records import private_result_file, write_operation_result

    dry_run = bool(getattr(args, "dry_run", False))
    yes = bool(getattr(args, "yes", False))
    public_name = scrub_public_text(args.name)
    meta = _meta(args.meta_json)
    plugins = _plugins(getattr(args, "plugins_json", None))
    if dry_run:
        result = create_route(
            None,
            name=args.name,
            description=args.description,
            categories=args.categories,
            meta=meta,
            generic_proxy=args.generic_proxy,
            plugins=plugins,
            yes=False,
            dry_run=True,
        )
        return render_success(
            summary=f"Dry-run preview for creating route {public_name}; no changes were written.",
            data=result,
        )
    if not yes:
        raise UserActionRequiredError("Route creation requires --yes.")
    with private_result_file(args.result_file) as stream:
        result = create_route(
            context.client_builder(context.settings),
            name=args.name,
            description=args.description,
            categories=args.categories,
            meta=meta,
            generic_proxy=args.generic_proxy,
            plugins=plugins,
            yes=yes,
            context=environment_identity(context.settings),
        )
        output = render_success(
            summary=f"Created and verified route {public_name}.", data=result
        )
        write_operation_result(stream, output)
    return output


def handle_update(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..core.control_input import parse_json_argument
    from ..core.errors import UserActionRequiredError, ValidationError
    from ..output import render_success
    from ..resources.route_management import (
        update_route,
        validate_route_update_inputs,
    )

    dry_run = bool(getattr(args, "dry_run", False))
    yes = bool(getattr(args, "yes", False))
    meta = _meta(args.meta_json)
    plugins = _plugins(getattr(args, "plugins_json", None))
    targets = None
    if args.targets_json is not None:
        targets = parse_json_argument(args.targets_json, option="--targets-json")
        if not isinstance(targets, list):
            raise ValidationError(
                "--targets-json must be an array; use [] to remove all targets."
            )
    generic_proxy = None if args.generic_proxy is None else args.generic_proxy == "true"
    validate_route_update_inputs(
        name=args.name,
        description=args.description,
        categories=args.categories,
        meta=meta,
        generic_proxy=generic_proxy,
        targets=targets,
        plugins=plugins,
    )
    if not dry_run and not yes:
        raise UserActionRequiredError("Route update requires --yes.")
    client = context.client_builder(context.settings)
    route_id = _resolve_route_id(client, args)
    route = update_route(
        client,
        route_id=route_id,
        name=args.name,
        description=args.description,
        categories=args.categories,
        meta=meta,
        generic_proxy=generic_proxy,
        targets=targets,
        plugins=plugins,
        url=context.settings.gpustack_url or "",
        yes=yes,
        dry_run=dry_run,
    )
    summary = (
        f"Dry-run preview for route {route_id}; no changes were written."
        if dry_run
        else f"Updated route {route_id}."
    )
    return render_success(summary=summary, data=route)


def handle_delete(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..core.errors import UserActionRequiredError
    from ..output import render_success
    from ..resources.route_management import delete_route

    dry_run = bool(getattr(args, "dry_run", False))
    yes = bool(getattr(args, "yes", False))
    if not dry_run and not yes:
        raise UserActionRequiredError("Route deletion requires --yes.")
    client = context.client_builder(context.settings)
    route_id = _resolve_route_id(client, args)
    result = delete_route(client, route_id=route_id, yes=yes, dry_run=dry_run)
    if dry_run:
        return render_success(
            summary=f"Dry-run preview for deleting route {route_id}; no changes were written.",
            data=result,
        )
    return render_success(
        summary=f"Deleted route {route_id}.", data={"resource": result}
    )


def _policy_view(payload: Any, route_id: int) -> dict[str, Any]:
    from ..core.errors import ValidationError
    from ..core.redaction import (
        redact_sensitive_fields,
        redact_url_credentials,
        scrub_inline_secrets,
    )

    if not isinstance(payload, dict):
        raise ValidationError("Route policy response must be an object.")
    # principals is the complete grant surface; items is the legacy USER-only view.
    return {
        "id": route_id,
        **{
            key: scrub_inline_secrets(
                redact_url_credentials(
                    redact_sensitive_fields(payload[key]),
                    preserve_locations=True,
                ),
                preserve_url_locations=True,
            )
            for key in ("access_policy", "principals")
            if key in payload
        },
    }


def handle_policy_get(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..clients.gpustack_adapter import adapt_client
    from ..output import render_success

    client = context.client_builder(context.settings)
    route_id = _resolve_route_id(client, args)
    adapter = adapt_client(client)
    result = _policy_view(
        adapter.get_json(f"/v2/model-routes/{route_id}/access"), route_id
    )
    return render_success(
        summary=f"Read access policy for route {route_id}.",
        data={"resource": result},
    )


def handle_policy_set(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..clients.gpustack_adapter import adapt_client
    from ..core.control_input import build_dry_run_preview, parse_json_argument
    from ..core.errors import CLIError, UserActionRequiredError, ValidationError
    from ..output import render_success
    from ..resources.route_identity import require_route_write_scope
    from ..resources.write_workflow import run_write

    dry_run = bool(getattr(args, "dry_run", False))
    yes = bool(getattr(args, "yes", False))
    if args.policy not in {"public", "authed", "allowed_principals"}:
        raise ValidationError("policy must be public, authed, or allowed_principals")
    principals = None
    if args.principals_json is not None:
        principals = parse_json_argument(
            args.principals_json, option="--principals-json"
        )
        if not isinstance(principals, list) or any(
            not isinstance(p, dict)
            or set(p) != {"principal_type", "principal_id"}
            or not isinstance(p["principal_type"], str)
            or p["principal_type"] not in {"user", "org", "group"}
            or not isinstance(p["principal_id"], int)
            or isinstance(p["principal_id"], bool)
            or p["principal_id"] <= 0
            for p in principals
        ):
            raise ValidationError(
                "principals-json must contain principal_type (user, org, or group) and positive principal_id"
            )
    if not dry_run and not yes:
        raise UserActionRequiredError("Route access update requires --yes.")
    body = {"access_policy": args.policy}
    if principals is not None:
        body["principals"] = principals
    expected_principals = (
        list({(p["principal_type"], p["principal_id"]): p for p in principals}.values())
        if principals is not None
        else None
    )
    client = context.client_builder(context.settings)
    route_id = _resolve_route_id(client, args)
    adapter = adapt_client(client)
    if adapter.requested_organization_id() is not None:
        route = adapter.get_item_json(
            "model_routes", route_id, resource_name="model route"
        )
        require_route_write_scope(adapter, route, route_id=route_id)
    path = f"/v2/model-routes/{route_id}/access"
    if dry_run:
        return render_success(
            summary=f"Dry-run preview for route {route_id} access policy; no changes were written.",
            data=build_dry_run_preview(
                operation="routes policy set",
                method="POST",
                path=path,
                payload=body,
                details={"id": route_id},
            ),
        )

    def matches(observed):
        if observed.get("access_policy") != args.policy:
            return False
        if expected_principals is None:
            return True
        actual = observed.get("principals")
        if not isinstance(actual, list) or len(actual) != len(expected_principals):
            return False
        remaining = list(actual)
        for expected in expected_principals:
            match = next(
                (
                    item
                    for item in remaining
                    if isinstance(item, dict)
                    and all(
                        type(item.get(key)) is type(value) and item.get(key) == value
                        for key, value in expected.items()
                    )
                ),
                None,
            )
            if match is None:
                return False
            remaining.remove(match)
        return not remaining

    try:
        result = run_write(
            yes=args.yes,
            url=context.settings.gpustack_url or "",
            operation="routes policy set",
            resource="routes",
            item_id=route_id,
            changes=body,
            write=lambda: adapter.post_json(path, body),
            observe=lambda: _policy_view(adapter.get_json(path), route_id),
            verify=matches,
        )
    except CLIError as error:
        command = f"gpustackctl routes policy get --id {route_id} --output json"
        error.details["recovery_command"] = command
        error.data["recovery_command"] = command
        raise
    return render_success(
        summary=f"Updated and verified access policy for route {route_id}.",
        data=result,
    )
