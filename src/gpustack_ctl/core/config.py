"""Runtime configuration loading and validation."""

from __future__ import annotations

import errno
import os
import re
import secrets
import stat
import tomllib
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .errors import CLIError, ConfigError
from .urls import derive_public_server_base, validate_server_url

CONFIG_DIR_NAME = "gpustackctl"
CONFIG_FILE_NAME = "config.toml"
MAX_CONFIG_BYTES = 1_000_000
PROFILE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
ASCII_DIGITS_RE = re.compile(r"^0*[1-9][0-9]*$")


@dataclass(slots=True)
class Settings:
    """Runtime settings required to talk to GPUStack."""

    gpustack_url: str | None
    gpustack_api_key: str | None = field(repr=False)
    gpustack_organization_id: str | None = None
    profile: str | None = field(default=None, compare=False)
    sources: dict[str, str] = field(default_factory=dict, compare=False, repr=False)

    def with_profile_fallback(self, profile: ConfigProfile | None) -> Settings:
        """Fill missing optional settings from a selected profile."""

        if profile is None:
            return self
        return replace(
            self,
            gpustack_organization_id=self.gpustack_organization_id
            or profile.organization_id,
        )


@dataclass(frozen=True, slots=True)
class ConfigProfile:
    """Connection settings stored in one named local profile."""

    url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    organization_id: str | None = None


@dataclass(frozen=True, slots=True)
class ConfigDocument:
    """Parsed local configuration file."""

    path: Path
    exists: bool
    default_profile: str | None
    profiles: dict[str, ConfigProfile]


def is_pure_env_override(
    env: Mapping[str, str] | None = None,
    *,
    profile: str | None = None,
) -> bool:
    """Return True when GPUSTACK_URL and GPUSTACK_API_KEY are set with no profile selected."""
    source = os.environ if env is None else env
    return (
        profile is None
        and env_string(source, "GPUSTACK_PROFILE") is None
        and env_string(source, "GPUSTACK_URL") is not None
        and env_string(source, "GPUSTACK_API_KEY") is not None
    )


def load_settings(
    env: Mapping[str, str] | None = None,
    *,
    profile: str | None = None,
    config_path: str | Path | None = None,
    document: ConfigDocument | None = None,
) -> Settings:
    """Read GPUStack settings from config profiles and environment overrides."""

    source = os.environ if env is None else env
    env_profile = env_string(source, "GPUSTACK_PROFILE")
    if profile is not None:
        profile_name: str | None = _profile_name(profile)
        profile_source: str | None = "argument:--profile"
    elif env_profile is not None:
        profile_name = _profile_name(env_profile)
        profile_source = "environment:GPUSTACK_PROFILE"
    else:
        profile_name = None
        profile_source = None
    pure_env_override = document is None and is_pure_env_override(
        source, profile=profile_name
    )
    if pure_env_override:
        try:
            document = load_config(env=source, path=config_path)
            selected_profile_name, selected_profile = select_config_profile(
                document, profile=None
            )
        except ConfigError:
            document = None
            selected_profile_name, selected_profile = None, None
    else:
        if document is None:
            document = load_config(env=source, path=config_path)
        selected_profile_name, selected_profile = select_config_profile(
            document, profile=profile_name
        )
    if profile_source is None:
        if selected_profile_name is None:
            profile_source = "unset"
        elif document is not None and document.default_profile == selected_profile_name:
            profile_source = "config:default_profile"
        else:
            profile_source = "config:profile"
    override_url = env_string(source, "GPUSTACK_URL")
    if (
        override_url
        and selected_profile
        and selected_profile.api_key
        and not env_string(source, "GPUSTACK_API_KEY")
        and (
            not selected_profile.url
            or derive_public_server_base(override_url)
            != derive_public_server_base(selected_profile.url)
        )
    ):
        raise ConfigError(
            "GPUSTACK_URL selects a different Server; supply its own GPUSTACK_API_KEY or use its profile.",
            details={
                "reason": "credential_server_mismatch",
                "profile": selected_profile_name,
            },
        )
    sources = {"profile": profile_source}
    for field_name, variable in (
        ("url", "GPUSTACK_URL"),
        ("api_key", "GPUSTACK_API_KEY"),
        ("organization_id", "GPUSTACK_ORGANIZATION_ID"),
    ):
        if env_string(source, variable):
            sources[field_name] = f"environment:{variable}"
        elif selected_profile and getattr(selected_profile, field_name):
            sources[field_name] = f"profile:{selected_profile_name}"
        else:
            sources[field_name] = "unset"
    return Settings(
        gpustack_url=env_string(source, "GPUSTACK_URL")
        or (selected_profile.url if selected_profile else None),
        gpustack_api_key=env_string(source, "GPUSTACK_API_KEY")
        or (selected_profile.api_key if selected_profile else None),
        gpustack_organization_id=env_string(source, "GPUSTACK_ORGANIZATION_ID"),
        profile=selected_profile_name,
        sources=sources,
    ).with_profile_fallback(selected_profile)


def default_config_path(env: Mapping[str, str] | None = None) -> Path:
    """Return the local profile config path."""

    source = os.environ if env is None else env
    xdg_config_home = env_string(source, "XDG_CONFIG_HOME")
    if xdg_config_home:
        base = Path(xdg_config_home).expanduser()
    else:
        home = env_string(source, "HOME")
        base = Path(home).expanduser() / ".config" if home else Path.home() / ".config"
    return base / CONFIG_DIR_NAME / CONFIG_FILE_NAME


def default_state_dir(env: Mapping[str, str] | None = None) -> Path:
    """Return the private directory for plans, receipts and snapshots.

    Follows the ``~/.kube`` and ``~/.aws`` convention: a dotdir under the user's
    home directory. It is deliberately separate from the connection profile,
    which stays on the XDG config path. ``GPUSTACKCTL_STATE_DIR`` overrides the
    location, which callers and tests use to keep writes inside a sandbox.
    """

    source = os.environ if env is None else env
    override = env_string(source, "GPUSTACKCTL_STATE_DIR")
    if override:
        return Path(override).expanduser()
    home = env_string(source, "HOME")
    base = Path(home).expanduser() if home else Path.home()
    return base / f".{CONFIG_DIR_NAME}"


def _ensure_private_dir(target: Path) -> None:
    """Create a user-owned 0o700 directory without following symlinks."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with suppress(FileExistsError):
        os.mkdir(target, 0o700)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(target, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISDIR(info.st_mode):
            raise OSError(f"{target} is not a directory")
        if info.st_uid != os.getuid():
            raise PermissionError(f"{target} is not owned by the current user")
        os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


def state_category_dir(
    category: str,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Create and return one private state subdirectory such as ``plans``."""

    root = default_state_dir(env)
    directory = root / category
    try:
        _ensure_private_dir(root)
        _ensure_private_dir(directory)
    except OSError as exc:
        raise ConfigError(
            "Cannot prepare the private state directory; check GPUSTACKCTL_STATE_DIR and directory permissions.",
            details={
                "reason": "state_directory_unavailable",
                "path": str(directory),
                "os_error": str(exc),
            },
        ) from exc
    return directory


def resolve_state_path(
    value: str | None,
    *,
    category: str,
    stem: str,
    env: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> str:
    """Return the private destination for a saved plan, receipt or snapshot.

    An omitted or blank ``value`` writes into the default state directory with a
    UTC-timestamped name, so repeated runs never collide or overwrite. Any
    explicit path, relative or absolute, is used exactly as given.
    """

    if value is not None and value.strip():
        return value
    moment = now or datetime.now(UTC)
    stamp = moment.strftime("%Y%m%dT%H%M%S%fZ")
    return str(state_category_dir(category, env=env) / f"{stem}-{stamp}.json")


def _read_config_file(path: Path) -> tuple[bytes, os.stat_result]:
    """Validate parent safety and read a regular config file once without following symlinks."""
    if not path.name:
        raise ValueError("configuration path is empty")
    parent_fd = _open_safe_config_parent(path.parent)
    try:
        fd = os.open(
            path.name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=parent_fd,
        )
    finally:
        os.close(parent_fd)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("configuration is not a regular file")
        content = stream.read(MAX_CONFIG_BYTES + 1)
    if len(content) > MAX_CONFIG_BYTES:
        raise ValueError("configuration exceeds size limit")
    return content, info


def _load_config_document(
    *,
    env: Mapping[str, str] | None = None,
    path: str | Path | None = None,
    allow_non_private: bool = False,
) -> tuple[ConfigDocument, dict[str, Any] | None]:
    """Read the local profile config file, optionally returning a privacy warning."""

    config_path = (
        Path(path).expanduser() if path is not None else default_config_path(env)
    )
    try:
        content, info = _read_config_file(config_path)
        raw = tomllib.loads(content.decode("utf-8"))
    except FileNotFoundError:
        return (
            ConfigDocument(
                path=config_path,
                exists=False,
                default_profile=None,
                profiles={},
            ),
            None,
        )
    except ConfigError:
        raise
    except (OSError, ValueError, UnicodeError, CLIError):
        raise ConfigError(
            "Configuration must be a regular UTF-8 TOML file of at most 1000000 bytes; links and special files are not accepted.",
            details={"path": str(config_path), "reason": "config_input_invalid"},
        ) from None

    if not isinstance(raw, dict):
        raise ConfigError(
            "gpustackctl config file must contain a TOML document.",
            details={"path": str(config_path)},
        )
    default_profile = _optional_string(
        raw.get("default_profile"),
        field="default_profile",
        path=config_path,
    )
    profiles_payload = raw.get("profiles", {})
    if profiles_payload is None:
        profiles_payload = {}
    if not isinstance(profiles_payload, dict):
        raise ConfigError(
            "gpustackctl config profiles must be a TOML table.",
            details={"path": str(config_path), "field": "profiles"},
        )
    profiles: dict[str, ConfigProfile] = {}
    for name, payload in profiles_payload.items():
        profile_name = _profile_name(name)
        if not isinstance(payload, dict):
            raise ConfigError(
                "gpustackctl config profile must be a TOML table.",
                details={
                    "path": str(config_path),
                    "profile": profile_name or str(name),
                },
            )
        profiles[profile_name] = ConfigProfile(
            url=_optional_string(payload.get("url"), field="url", path=config_path),
            api_key=_optional_string(
                payload.get("api_key"), field="api_key", path=config_path
            ),
            organization_id=_optional_string(
                payload.get("organization_id"),
                field="organization_id",
                path=config_path,
                coerce_int=True,
            ),
        )

    warning: dict[str, Any] | None = None
    if any(profile.api_key for profile in profiles.values()):
        try:
            require_safe_config_parent(config_path.parent)
            if info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_nlink != 1:
                raise ValueError("configuration file is not private")
        except (OSError, ValueError, CLIError):
            details: dict[str, Any] = {
                "reason": "config_credentials_not_private",
                "path": str(config_path),
            }
            if info.st_mode & 0o077:
                details["mode"] = f"0{stat.S_IMODE(info.st_mode):03o}"
            message = (
                "Credential configuration must be private (0600), owned by this user, "
                "with one link and a non-shared parent. Fix permissions before retrying. "
                f"Run 'chmod 600 {config_path}' before retrying."
            )
            if not allow_non_private:
                raise ConfigError(message, details=details) from None
            warning = {
                "code": "config_credentials_not_private",
                "message": message,
                "details": {
                    **details,
                    "suggested_commands": [f"chmod 600 {config_path}"],
                },
            }
    if default_profile is not None and default_profile not in profiles:
        if not allow_non_private:
            raise ConfigError(
                "gpustackctl config default_profile does not reference an existing profile.",
                details={
                    "path": str(config_path),
                    "default_profile": default_profile,
                    "profiles": sorted(profiles),
                },
            )
        if warning is None:
            warning = {
                "code": "config_default_profile_missing",
                "message": "gpustackctl config default_profile does not reference an existing profile.",
                "details": {
                    "path": str(config_path),
                    "default_profile": default_profile,
                    "profiles": sorted(profiles),
                },
            }

    return (
        ConfigDocument(
            path=config_path,
            exists=True,
            default_profile=default_profile,
            profiles=profiles,
        ),
        warning,
    )


def load_config(
    *,
    env: Mapping[str, str] | None = None,
    path: str | Path | None = None,
) -> ConfigDocument:
    """Read the local profile config file if present."""

    document, _ = _load_config_document(env=env, path=path, allow_non_private=False)
    return document


def load_config_for_listing(
    *,
    env: Mapping[str, str] | None = None,
    path: str | Path | None = None,
) -> tuple[ConfigDocument, dict[str, Any] | None]:
    """Read profiles for non-secret inspection, returning a warning instead of failing on 0644."""

    return _load_config_document(env=env, path=path, allow_non_private=True)


def select_config_profile(
    document: ConfigDocument,
    *,
    profile: str | None = None,
) -> tuple[str | None, ConfigProfile | None]:
    """Select a profile from a config document using stable defaults."""

    if profile is not None:
        if profile not in document.profiles:
            raise ConfigError(
                "gpustackctl config profile was not found.",
                details={
                    "path": str(document.path),
                    "profile": profile,
                    "profiles": sorted(document.profiles),
                },
            )
        return profile, document.profiles[profile]

    if not document.profiles:
        return None, None

    profile_name = document.default_profile
    if profile_name is None and "default" in document.profiles:
        profile_name = "default"
    if profile_name is None and len(document.profiles) == 1:
        profile_name = next(iter(document.profiles))
    if profile_name is None:
        raise ConfigError(
            "gpustackctl config file has profiles but no default_profile.",
            details={"path": str(document.path), "profiles": sorted(document.profiles)},
        )
    return profile_name, document.profiles[profile_name]


def save_config_profile(
    *,
    profile: str,
    settings: Settings,
    make_default: bool = True,
    env: Mapping[str, str] | None = None,
    path: str | Path | None = None,
) -> ConfigDocument:
    """Persist one profile to the local config file."""

    profile_name = _profile_name(profile)
    validate_settings(settings)
    _require_safe_config_destination(
        Path(path).expanduser() if path is not None else default_config_path(env)
    )
    document = load_config(env=env, path=path)
    profiles = dict(document.profiles)
    profiles[profile_name] = ConfigProfile(
        url=settings.gpustack_url,
        api_key=settings.gpustack_api_key,
        organization_id=settings.gpustack_organization_id,
    )
    default_profile = profile_name if make_default else document.default_profile
    if default_profile is None:
        default_profile = profile_name

    new_document = ConfigDocument(
        path=document.path,
        exists=True,
        default_profile=default_profile,
        profiles=profiles,
    )
    _write_config_document(new_document)
    return new_document


def use_config_profile(
    profile: str,
    *,
    env: Mapping[str, str] | None = None,
    path: str | Path | None = None,
) -> ConfigDocument:
    """Switch the local default without replacing any profile or using environment credentials."""
    name = _profile_name(profile)
    destination = (
        Path(path).expanduser() if path is not None else default_config_path(env)
    )
    _require_safe_config_destination(destination)
    document = load_config(env=env, path=destination)
    select_config_profile(document, profile=name)
    if document.default_profile == name:
        return document
    document = replace(document, default_profile=name)
    _write_config_document(document)
    return document


def clear_config_key(
    profile: str,
    *,
    env: Mapping[str, str] | None = None,
    path: str | Path | None = None,
) -> tuple[ConfigDocument, bool]:
    """Remove one stored key without reading environment credentials or revoking remotely."""
    name = _profile_name(profile)
    document = load_config(env=env, path=path)
    _, selected = select_config_profile(document, profile=name)
    if selected is None:
        raise ConfigError(
            "gpustackctl config profile was not found.",
            details={
                "path": str(document.path),
                "profile": name,
                "profiles": sorted(document.profiles),
            },
        )
    if selected.api_key is None:
        return document, False
    profiles = {**document.profiles, name: replace(selected, api_key=None)}
    document = replace(document, profiles=profiles)
    _write_config_document(document)
    return document, True


def delete_config_profile(
    profile: str,
    *,
    env: Mapping[str, str] | None = None,
    path: str | Path | None = None,
) -> ConfigDocument:
    """Remove one local profile without revoking remote credentials."""
    name = _profile_name(profile)
    destination = (
        Path(path).expanduser() if path is not None else default_config_path(env)
    )
    _require_safe_config_destination(destination)
    document = load_config(env=env, path=destination)
    select_config_profile(document, profile=name)
    remaining = {k: v for k, v in document.profiles.items() if k != name}
    default_profile = document.default_profile
    if default_profile == name:
        if "default" in remaining:
            default_profile = "default"
        elif len(remaining) == 1:
            default_profile = next(iter(remaining))
        else:
            default_profile = None
    new_document = ConfigDocument(
        path=document.path,
        exists=True,
        default_profile=default_profile,
        profiles=remaining,
    )
    _write_config_document(new_document)
    return new_document


def validate_settings(settings: Settings) -> None:
    """Validate settings before building the upstream client."""

    url = _required_string(settings.gpustack_url, "GPUSTACK_URL")
    _required_string(settings.gpustack_api_key, "GPUSTACK_API_KEY")
    try:
        validate_server_url(url)
    except ValueError:
        raise ConfigError(
            "GPUSTACK_URL must be an absolute http(s) service URL with a valid host and port, without user information, query, fragment or whitespace. Supply credentials separately.",
            details={"field": "GPUSTACK_URL", "reason": "server_url_invalid"},
        ) from None
    organization_id = settings.gpustack_organization_id
    if organization_id is not None and not ASCII_DIGITS_RE.fullmatch(organization_id):
        raise ConfigError(
            "GPUSTACK_ORGANIZATION_ID must be a positive numeric string when provided.",
            details={"value": organization_id},
        )


def _required_string(value: str | None, name: str) -> str:
    text = env_string({name: value} if value is not None else {}, name)
    if text is None:
        raise ConfigError(
            f"Missing required connection setting {name}. "
            "Run 'gpustackctl configure', select a configured profile with "
            f"'--profile NAME', or set {name}.",
            details={"missing": name},
        )
    return text


def env_string(env: Mapping[str, str | None], key: str) -> str | None:
    value = env.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _profile_name(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(
            "Config profile name must be a non-empty string.",
            details={"profile": value},
        )
    profile = value.strip()
    if not PROFILE_NAME_PATTERN.match(profile):
        raise ConfigError(
            "Config profile name may only contain letters, numbers, dot, underscore, and hyphen.",
            details={"profile": profile},
        )
    return profile


def _optional_string(
    value: Any,
    *,
    field: str,
    path: Path,
    coerce_int: bool = False,
) -> str | None:
    if value is None:
        return None
    if coerce_int and isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if not isinstance(value, str):
        raise ConfigError(
            "gpustackctl config field must be a string.",
            details={"path": str(path), "field": field},
        )
    text = value.strip()
    return text or None


def _unsafe_parent_error() -> ConfigError:
    return ConfigError(
        "Configuration parent must be an owned directory without group or other write access; symlinks are not accepted.",
        details={"reason": "unsafe_config_parent"},
    )


def _open_safe_config_parent(
    directory: Path | str, *, dir_fd: int | None = None
) -> int:
    """Open an existing directory without following symlinks and verify ownership and mode."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = (
            os.open(directory, flags)
            if dir_fd is None
            else os.open(directory, flags, dir_fd=dir_fd)
        )
    except FileNotFoundError:
        raise
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise _unsafe_parent_error() from None
        raise
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid()
            or (info.st_mode & 0o022) != 0
        ):
            raise _unsafe_parent_error()
    except BaseException:
        os.close(fd)
        raise
    return fd


def _prepare_safe_config_parent(directory: Path) -> int:
    """Validate an existing parent directory or create missing segments safely."""
    try:
        return _open_safe_config_parent(directory)
    except FileNotFoundError:
        pass
    missing: list[str] = []
    current = directory
    while True:
        if current == current.parent:
            base_linfo = os.lstat(current)
            break
        missing.append(current.name)
        current = current.parent
        try:
            base_linfo = os.lstat(current)
            break
        except FileNotFoundError:
            continue
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise _unsafe_parent_error() from None
            raise

    if stat.S_ISLNK(base_linfo.st_mode):
        if base_linfo.st_uid != 0:
            raise _unsafe_parent_error()
        base_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    else:
        if not stat.S_ISDIR(base_linfo.st_mode):
            raise _unsafe_parent_error()
        if base_linfo.st_uid != 0 and (
            base_linfo.st_uid != os.getuid() or (base_linfo.st_mode & 0o022) != 0
        ):
            raise _unsafe_parent_error()
        if (
            base_linfo.st_uid == 0
            and (base_linfo.st_mode & 0o022) != 0
            and not (base_linfo.st_mode & stat.S_ISVTX)
        ):
            raise _unsafe_parent_error()
        base_flags = (
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_DIRECTORY", 0)
        )

    try:
        cur_fd = os.open(current, base_flags)
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise _unsafe_parent_error() from None
        raise
    try:
        for segment in reversed(missing):
            if not segment:
                raise _unsafe_parent_error()
            with suppress(FileExistsError):
                os.mkdir(segment, 0o700, dir_fd=cur_fd)
            next_fd = _open_safe_config_parent(segment, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
    except BaseException:
        os.close(cur_fd)
        raise
    return cur_fd


def require_safe_config_parent(directory: Path) -> None:
    os.close(_open_safe_config_parent(directory))


def _require_safe_config_destination(
    path: Path, *, parent_fd: int | None = None
) -> None:
    if parent_fd is None:
        try:
            owned_fd = _open_safe_config_parent(path.parent)
        except FileNotFoundError:
            return
        try:
            _require_safe_config_destination(path, parent_fd=owned_fd)
        finally:
            os.close(owned_fd)
        return
    try:
        info = os.lstat(path.name, dir_fd=parent_fd)
    except FileNotFoundError:
        return
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
    ):
        raise ConfigError(
            "Configuration destination must be a regular file owned by this user with one link.",
            details={"reason": "unsafe_config_destination"},
        )


def _write_config_document(document: ConfigDocument) -> None:
    if not document.path.name:
        raise _unsafe_parent_error()
    parent_fd = _prepare_safe_config_parent(document.path.parent)
    tmp_name: str | None = None
    tmp_fd: int | None = None
    try:
        _require_safe_config_destination(document.path, parent_fd=parent_fd)
        content = _render_config_document(document)
        if len(content.encode("utf-8")) > MAX_CONFIG_BYTES:
            raise ConfigError(
                "The saved configuration would exceed the input size limit.",
                details={"reason": "config_size_limit"},
            )
        tmp_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        for _ in range(16):
            candidate = f".config-{secrets.token_hex(8)}.tmp"
            try:
                tmp_fd = os.open(candidate, tmp_flags, 0o600, dir_fd=parent_fd)
                tmp_name = candidate
                break
            except FileExistsError:
                continue
        if tmp_fd is None or tmp_name is None:
            raise OSError("unable to allocate temporary configuration file")
        os.fchmod(tmp_fd, 0o600)
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as stream:
            tmp_fd = None
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if os.rename in os.supports_dir_fd:
            os.rename(
                tmp_name,
                document.path.name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
            )
        else:
            parent_info = os.fstat(parent_fd)
            current_parent = os.lstat(document.path.parent)
            if (current_parent.st_dev, current_parent.st_ino) != (
                parent_info.st_dev,
                parent_info.st_ino,
            ):
                raise _unsafe_parent_error()
            os.replace(document.path.parent / tmp_name, document.path)
        tmp_name = None
    finally:
        if tmp_fd is not None:
            with suppress(OSError):
                os.close(tmp_fd)
        if tmp_name is not None:
            with suppress(OSError):
                os.unlink(tmp_name, dir_fd=parent_fd)
        os.close(parent_fd)


def _render_config_document(document: ConfigDocument) -> str:
    lines: list[str] = []
    if document.default_profile:
        lines.append(f"default_profile = {_toml_string(document.default_profile)}")
        lines.append("")
    for profile_name in sorted(document.profiles):
        profile = document.profiles[profile_name]
        lines.append(f"[profiles.{_toml_string(profile_name)}]")
        if profile.url is not None:
            lines.append(f"url = {_toml_string(profile.url)}")
        if profile.organization_id is not None:
            lines.append(f"organization_id = {_toml_string(profile.organization_id)}")
        if profile.api_key is not None:
            lines.append(f"api_key = {_toml_string(profile.api_key)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _toml_string(value: str) -> str:
    out: list[str] = []
    for char in value:
        code = ord(char)
        if char == "\\":
            out.append("\\\\")
        elif char == '"':
            out.append('\\"')
        elif char == "\b":
            out.append("\\b")
        elif char == "\t":
            out.append("\\t")
        elif char == "\n":
            out.append("\\n")
        elif char == "\f":
            out.append("\\f")
        elif char == "\r":
            out.append("\\r")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04x}")
        else:
            out.append(char)
    return '"' + "".join(out) + '"'
