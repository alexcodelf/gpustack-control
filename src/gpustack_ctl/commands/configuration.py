"""Configuration profile commands."""

from __future__ import annotations

import sys
from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING, Any

from ..core.control_input import register_dry_run_option, register_write_confirmation
from ..core.read_deadline import register_read_timeout

if TYPE_CHECKING:
    from ..core.context import CLIContext


def handle_config_check(
    args: Namespace,
    context: CLIContext,
    *,
    check_tenant: bool | None = None,
    check_probes: bool | None = None,
) -> dict[str, Any]:
    from ..resources.config_check import run_config_check

    return run_config_check(
        args,
        context,
        check_tenant=check_tenant,
        check_probes=check_probes,
    )


def handle_config_whoami(args: Namespace, context: CLIContext) -> dict[str, Any]:
    from ..resources.config_check import run_config_whoami

    return run_config_whoami(args, context)


def register(subparsers: Any, *, parents: tuple[ArgumentParser, ...]) -> None:
    configure_parser = subparsers.add_parser(
        "configure",
        help="Save GPUStack connection settings to a local profile.",
        parents=list(parents),
    )
    configure_parser.set_defaults(
        handler=handle_configure,
        requires_settings=False,
    )
    configure_parser.add_argument(
        "--url", help="GPUStack service root URL to store; no connection is made."
    )
    credentials = configure_parser.add_mutually_exclusive_group()
    credentials.add_argument(
        "--api-key",
        help="Explicit key value; prefer --api-key-file or --api-key-stdin to avoid exposing secrets in argv.",
    )
    credentials.add_argument(
        "--api-key-file",
        help="Read a UTF-8 key from a private regular file (maximum 8192 bytes).",
    )
    credentials.add_argument(
        "--api-key-stdin",
        action="store_true",
        help="Read a single key from piped stdin, never from a TTY (maximum 8192 bytes).",
    )
    configure_parser.add_argument(
        "--no-default",
        action="store_true",
        help="Save the profile without making it the default profile.",
    )
    configure_parser.add_argument(
        "--check",
        action="store_true",
        help="Verify local config and read-only GPUStack management connectivity after saving.",
    )
    configure_parser.add_argument(
        "--check-tenant",
        action="store_true",
        help="Verify connectivity and probe caller identity and organization scope (read-only) after saving.",
    )
    register_read_timeout(configure_parser)

    config_parser = subparsers.add_parser(
        "config",
        help="Inspect local profiles and select the default connection profile.",
        parents=list(parents),
    )

    children = config_parser.add_subparsers(dest="subcommand", required=True)

    get_parser = children.add_parser(
        "get",
        help="Show the selected effective configuration without revealing secrets.",
        parents=list(parents),
    )
    get_parser.set_defaults(
        handler=handle_config_get,
        requires_settings=False,
    )

    check_parser = children.add_parser(
        "check",
        help="Check local configuration and read-only GPUStack management connectivity.",
        parents=list(parents),
    )
    check_parser.add_argument(
        "--check-tenant",
        action="store_true",
        help="Probe caller identity, organization memberships, and effective X-Organization-Id scope (read-only).",
    )
    check_parser.add_argument(
        "--probes",
        action="store_true",
        help="Also probe unauthenticated /healthz, /readyz, and /version server endpoints.",
    )
    register_read_timeout(check_parser)
    check_parser.set_defaults(
        handler=handle_config_check,
        requires_settings=False,
    )

    whoami_parser = children.add_parser(
        "whoami",
        help="Show caller identity, visible organizations, and effective organization scope (read-only).",
        parents=list(parents),
    )
    register_read_timeout(whoami_parser)
    whoami_parser.set_defaults(
        handler=handle_config_whoami,
        requires_settings=True,
    )

    list_parser = children.add_parser(
        "list",
        help="List configured profiles without revealing secrets.",
        parents=list(parents),
    )
    list_parser.set_defaults(
        handler=handle_config_list,
        requires_settings=False,
    )

    use_parser = children.add_parser(
        "use",
        help="Select an existing local default profile; never change Server defaults.",
        parents=list(parents),
    )
    use_parser.add_argument(
        "target_profile",
        metavar="PROFILE",
        help="Existing profile to use by default in later commands.",
    )
    use_parser.set_defaults(handler=handle_config_use, requires_settings=False)
    clear_parser = children.add_parser(
        "clear-key",
        help="Remove one profile's locally saved key; never revoke it on Server.",
        parents=list(parents),
    )
    clear_parser.add_argument("target_profile", metavar="PROFILE")
    register_dry_run_option(clear_parser)
    register_write_confirmation(clear_parser)
    clear_parser.set_defaults(handler=handle_clear_key, requires_settings=False)

    delete_parser = children.add_parser(
        "delete",
        help="Remove one local profile from config.toml; never revoke keys on Server.",
        parents=list(parents),
    )
    delete_parser.add_argument("target_profile", metavar="PROFILE")
    register_dry_run_option(delete_parser)
    register_write_confirmation(delete_parser)
    delete_parser.set_defaults(handler=handle_config_delete, requires_settings=False)


def handle_config_delete(args: Namespace, context: CLIContext) -> dict:
    from ..core.config import (
        delete_config_profile,
        load_config,
        select_config_profile,
    )
    from ..core.control_input import build_dry_run_preview
    from ..core.errors import ArgumentError
    from ..output import render_success

    if args.profile is not None and args.profile != args.target_profile:
        raise ArgumentError(
            "Remove the conflicting --profile; config delete selects PROFILE explicitly."
        )
    if getattr(args, "dry_run", False):
        document = load_config()
        select_config_profile(document, profile=args.target_profile)
        remaining = sorted(k for k in document.profiles if k != args.target_profile)
        default_profile = document.default_profile
        if default_profile == args.target_profile:
            default_profile = (
                "default"
                if "default" in remaining
                else (remaining[0] if len(remaining) == 1 else None)
            )
        from ..core.redaction import scrub_public_text

        public_profile = scrub_public_text(args.target_profile)
        return render_success(
            summary=f"Dry-run preview for deleting local profile {public_profile}; no changes were written.",
            data=build_dry_run_preview(
                operation="config delete",
                method="LOCAL_WRITE",
                path=str(document.path),
                payload={"profile": args.target_profile, "delete": True},
                details={
                    "config_file": str(document.path),
                    "profile": args.target_profile,
                    "deleted": True,
                    "default_profile": default_profile,
                    "remaining_profiles": remaining,
                    "remote_revocation": "not_requested",
                },
            ),
        )
    from ..core.redaction import scrub_public_text

    document = delete_config_profile(args.target_profile)
    public_profile = scrub_public_text(args.target_profile)
    return render_success(
        summary=f"Deleted local profile {public_profile}.",
        data={
            "config_file": str(document.path),
            "profile": args.target_profile,
            "deleted": True,
            "default_profile": document.default_profile,
            "remaining_profiles": sorted(document.profiles),
            "remote_write": False,
            "remote_revocation": "not_requested",
        },
        warnings=[
            {
                "code": "environment_overrides_preserved",
                "message": "Environment credentials still apply; remote keys and backups are unchanged.",
                "details": {},
            }
        ],
    )


def handle_clear_key(args: Namespace, context: CLIContext) -> dict:
    from ..core.config import (
        clear_config_key,
        load_config,
        select_config_profile,
    )
    from ..core.control_input import build_dry_run_preview
    from ..core.errors import ArgumentError
    from ..output import render_success

    if args.profile is not None and args.profile != args.target_profile:
        raise ArgumentError(
            "Remove the conflicting --profile; clear-key selects PROFILE explicitly."
        )
    if getattr(args, "dry_run", False):
        from ..core.redaction import scrub_public_text

        document = load_config()
        _, selected = select_config_profile(document, profile=args.target_profile)
        changed = selected is not None and selected.api_key is not None
        public_profile = scrub_public_text(args.target_profile)
        return render_success(
            summary=f"Dry-run preview for clearing locally saved key on profile {public_profile}; no changes were written.",
            data=build_dry_run_preview(
                operation="config clear-key",
                method="LOCAL_WRITE",
                path=str(document.path),
                payload={"profile": args.target_profile, "clear_api_key": True},
                details={
                    "config_file": str(document.path),
                    "profile": args.target_profile,
                    "changed": changed,
                    "api_key_set": False,
                    "remote_revocation": "not_requested",
                },
            ),
        )
    from ..core.redaction import scrub_public_text

    document, changed = clear_config_key(args.target_profile)
    public_profile = scrub_public_text(args.target_profile)
    return render_success(
        summary=f"Cleared locally saved key for profile {public_profile}."
        if changed
        else f"Profile {public_profile} has no saved key.",
        data={
            "config_file": str(document.path),
            "profile": args.target_profile,
            "changed": changed,
            "api_key_set": False,
            "remote_write": False,
            "remote_revocation": "not_requested",
        },
        warnings=[
            {
                "code": "environment_overrides_preserved",
                "message": "Environment credentials still apply; remote keys and backups are unchanged.",
                "details": {},
            }
        ],
    )


def handle_config_use(args: Namespace, context: CLIContext) -> dict:
    from ..core.config import use_config_profile
    from ..core.errors import ArgumentError
    from ..output import render_success

    if args.profile is not None and args.profile != args.target_profile:
        raise ArgumentError(
            "config use takes its target from PROFILE; remove the conflicting --profile."
        )
    from ..core.redaction import scrub_public_text

    document = use_config_profile(args.target_profile)
    return render_success(
        summary=f"Selected local default profile {scrub_public_text(document.default_profile)}.",
        data={
            "config_file": str(document.path),
            "default_profile": document.default_profile,
            "profile": document.default_profile,
            "profile_values": _public_profile_values(
                document.profiles[document.default_profile]
            ),
            "remote_write": False,
        },
        warnings=[
            {
                "code": "environment_overrides_preserved",
                "message": "Environment variables still override profile values; inspect config get before remote operations.",
                "details": {},
            }
        ],
    )


def handle_configure(args: Namespace, context: CLIContext) -> dict:
    from ..core.config import Settings, save_config_profile
    from ..core.credential_input import read_credential
    from ..core.errors import ArgumentError, CLIError
    from ..output import render_success

    interactive = sys.stdin.isatty() and not getattr(args, "no_input", False)
    key = read_credential(
        value=args.api_key, path=args.api_key_file, use_stdin=args.api_key_stdin
    )
    url = args.url.strip() if args.url else None
    missing = [
        option for option, value in (("--url", url), ("--api-key", key)) if not value
    ]
    if missing and not interactive:
        raise ArgumentError(
            "configure requires explicit connection inputs with --no-input or outside a TTY; use --api-key-file or --api-key-stdin for the key.",
            details={"missing": missing},
        )
    # A complete explicit request must never wait for optional profile/tenant input.
    prompting = interactive and bool(missing)
    profile = _profile_arg(args) or (
        _prompt("Save as profile [default]: ", "default") if prompting else "default"
    )
    organization_id = _organization_id_arg(args)
    if prompting and organization_id is None:
        organization_id = _prompt("Organization ID (optional): ", required=False)
    settings = Settings(
        gpustack_url=url or _prompt("GPUStack URL: "),
        gpustack_api_key=key
        or read_credential(value=_prompt("API Key: ", secret=True)),
        gpustack_organization_id=organization_id,
    )
    document = save_config_profile(
        profile=profile,
        settings=settings,
        make_default=not bool(getattr(args, "no_default", False)),
    )
    saved_profile = document.profiles[profile]
    saved_data = {
        "config_file": str(document.path),
        "profile": profile,
        "default_profile": document.default_profile,
        "values": _public_profile_values(saved_profile),
    }
    from ..core.redaction import scrub_public_text

    public_profile = scrub_public_text(profile)
    check_tenant = bool(getattr(args, "check_tenant", False))
    if not getattr(args, "check", False) and not check_tenant:
        return render_success(
            summary=f"Saved gpustackctl profile {public_profile}.",
            data=saved_data,
        )
    check_ns = Namespace(
        profile=profile,
        organization_id=organization_id,
        check_tenant=check_tenant,
        read_timeout=getattr(args, "read_timeout", None),
    )
    try:
        check_result = handle_config_check(
            check_ns,
            context,
            check_tenant=check_tenant,
        )
    except CLIError as exc:
        if not isinstance(exc.data, dict):
            exc.data = {}
        exc.data["saved_profile"] = saved_data
        raise
    return render_success(
        summary=f"Saved and verified gpustackctl profile {public_profile}.",
        data={
            **saved_data,
            "check": check_result["data"],
        },
        warnings=check_result.get("warnings", []),
    )


def handle_config_get(args: Namespace, context: CLIContext) -> dict:
    import os
    from dataclasses import replace

    from ..core.config import (
        default_config_path,
        is_pure_env_override,
        load_config,
        load_settings,
    )
    from ..core.errors import ConfigError
    from ..core.urls import public_config_url
    from ..output import render_success

    requested_profile = _profile_arg(args)
    warnings: list[dict[str, Any]] = []
    if is_pure_env_override(profile=requested_profile):
        settings = load_settings(profile=None)
        try:
            document = load_config()
            config_file = str(document.path)
            config_exists = document.exists
            default_profile = document.default_profile
            selected_profile = (
                document.profiles.get(settings.profile)
                if settings.profile is not None
                else None
            )
        except ConfigError as exc:
            config_path = default_config_path()
            config_file = str(exc.details.get("path") or config_path)
            config_exists = os.path.lexists(config_path)
            default_profile = None
            selected_profile = None
            reason = str(exc.details.get("reason") or "config_file_warning")
            warn_details = dict(exc.details)
            if reason == "config_credentials_not_private":
                warn_details.setdefault(
                    "suggested_commands", [f"chmod 600 {config_file}"]
                )
            warnings.append(
                {
                    "code": reason,
                    "message": exc.message,
                    "details": warn_details,
                }
            )
    else:
        document = load_config()
        settings = load_settings(profile=requested_profile, document=document)
        config_file = str(document.path)
        config_exists = document.exists
        default_profile = document.default_profile
        selected_profile = (
            document.profiles.get(settings.profile)
            if settings.profile is not None
            else None
        )
    profile_name = settings.profile
    organization_id = _organization_id_arg(args)
    if organization_id is not None:
        settings = replace(
            settings,
            gpustack_organization_id=organization_id,
            sources={
                **settings.sources,
                "organization_id": "argument:--organization-id",
            },
        )
    return render_success(
        summary="Loaded gpustackctl configuration.",
        data={
            "config_file": config_file,
            "config_exists": config_exists,
            "profile": profile_name,
            "default_profile": default_profile,
            "values": {
                "url": public_config_url(settings.gpustack_url),
                "api_key_set": settings.gpustack_api_key is not None,
                "organization_id": settings.gpustack_organization_id,
            },
            "profile_values": _public_profile_values(selected_profile),
            "sources": settings.sources,
        },
        warnings=warnings,
    )


def handle_config_list(args: Namespace, context: CLIContext) -> dict:
    from ..core.config import load_config_for_listing
    from ..output import render_success

    document, warning = load_config_for_listing()
    profiles = [
        {
            "name": name,
            "default": name == document.default_profile,
            **_public_profile_values(profile),
        }
        for name, profile in sorted(document.profiles.items())
    ]
    return render_success(
        summary=f"Found {len(profiles)} gpustackctl profile(s).",
        data={
            "config_file": str(document.path),
            "config_exists": document.exists,
            "default_profile": document.default_profile,
            "profiles": profiles,
        },
        warnings=[warning] if warning is not None else [],
    )


def _profile_arg(args: Namespace) -> str | None:
    profile = getattr(args, "profile", None)
    return profile.strip() if isinstance(profile, str) and profile.strip() else None


def _organization_id_arg(args: Namespace) -> str | None:
    organization_id = getattr(args, "organization_id", None)
    if organization_id is None:
        return None
    return str(organization_id)


def _prompt(
    prompt: str,
    default: str | None = None,
    *,
    required: bool = True,
    secret: bool = False,
) -> str | None:
    import getpass

    from ..core.errors import ValidationError

    try:
        if secret:
            value = getpass.getpass(prompt, stream=sys.stderr)
        else:
            print(prompt, end="", file=sys.stderr, flush=True)
            value = input()
    except EOFError as exc:
        raise ValidationError(
            "configure requires non-interactive flags when stdin is unavailable.",
            details={"prompt": prompt.strip()},
        ) from exc
    text = value.strip() or default
    if required and not text:
        raise ValidationError(
            "configure received an empty required value.",
            details={"prompt": prompt.strip()},
        )
    return text


def _public_profile_values(profile: Any) -> dict[str, Any]:
    from ..core.urls import public_config_url

    if profile is None:
        return {
            "url": None,
            "api_key_set": False,
            "organization_id": None,
        }
    return {
        "url": public_config_url(profile.url),
        "api_key_set": profile.api_key is not None,
        "organization_id": profile.organization_id,
    }
