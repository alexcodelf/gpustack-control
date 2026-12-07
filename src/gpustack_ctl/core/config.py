"""Runtime configuration loading, validation, and private file persistence."""

from __future__ import annotations

import errno
import os
import re
import stat
import tomllib
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .errors import ConfigError
from .value_utils import derive_public_server_base, validate_server_url

CONFIG_DIR_NAME, CONFIG_FILE_NAME = "gpustackctl", "config.toml"
MAX_CONFIG_BYTES = 1_000_000
PROFILE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
ASCII_DIGITS_RE = re.compile(r"^0*[1-9][0-9]*$")
_NF = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_DIRECTORY", 0)
_TESC = {c: f"\\{k}" for c, k in zip('\\"\b\t\n\f\r', '\\"btnfr', strict=True)}
_PFIELDS = ("url", "api_key", "organization_id", "inference_api_key_file")
_M_PRIV = "Credential configuration must be private (0600), owned by this user, with one link and a non-shared parent. Fix permissions before retrying."
_M_UPAR = "Configuration parent must be an owned directory without group or other write access; symlinks are not accepted."
_M_UDST = "Configuration destination must be a regular file owned by this user with one hard link."
_M_TOML = "Configuration must be a regular UTF-8 TOML file of at most 1000000 bytes; links and special files are not accepted."
_M_SDIR = "Cannot prepare the private state directory; check GPUSTACKCTL_STATE_DIR and directory permissions."
_M_SRV = "GPUSTACK_URL selects a different Server; supply its own GPUSTACK_API_KEY or use its profile."
_M_URL = "GPUSTACK_URL must be an absolute http(s) service URL with a valid host and port, without user information, query, fragment or whitespace. Supply credentials separately."


@dataclass(slots=True)
class Settings:
    """Runtime settings required to talk to GPUStack."""

    gpustack_url: str | None
    gpustack_api_key: str | None = field(repr=False)
    gpustack_organization_id: str | None = None
    profile: str | None = field(default=None, compare=False)
    sources: dict[str, str] = field(default_factory=dict, compare=False, repr=False)
    gpustack_inference_api_key_file: str | None = None


@dataclass(frozen=True, slots=True)
class ConfigProfile:
    """Connection settings stored in one named local profile."""

    url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    organization_id: str | None = None
    inference_api_key_file: str | None = None


@dataclass(frozen=True, slots=True)
class ConfigDocument:
    """Parsed local configuration file."""

    path: Path
    exists: bool
    default_profile: str | None
    profiles: dict[str, ConfigProfile]


def _err(msg: str, **details: Any) -> ConfigError:
    return ConfigError(msg, details=details)


def env_string(env: Any, key: str) -> str | None:
    """Return a stripped non-empty environment value or None."""
    return str(val).strip() or None if (val := env.get(key)) is not None else None


def is_pure_env_override(env: Any = None, *, profile: str | None = None) -> bool:
    """Return True when URL and API key come from env with no profile."""
    s = os.environ if env is None else env
    ok = env_string(s, "GPUSTACK_URL") and env_string(s, "GPUSTACK_API_KEY")
    return bool(profile is None and not env_string(s, "GPUSTACK_PROFILE") and ok)


def load_settings(env: Any = None, *, profile: Any = None, **kw: Any) -> Settings:
    """Read GPUStack settings from config profiles and environment overrides."""
    s = os.environ if env is None else env
    ep = env_string(s, "GPUSTACK_PROFILE")
    pn = _profile_name(profile or ep) if (profile or ep) else None
    psrc = "argument:--profile" if profile else (ep and "environment:GPUSTACK_PROFILE")
    d0, sel_n, sel = kw.get("document"), None, None
    pure = d0 is None and is_pure_env_override(s, profile=pn)
    try:
        doc = load_config(env=s, path=kw.get("config_path")) if d0 is None else d0
        sel_n, sel = select_config_profile(doc, profile=None if pure else pn)
    except ConfigError:
        if not pure:
            raise
        doc = None
    if not psrc:
        df = doc and doc.default_profile == sel_n
        psrc = "unset" if sel_n is None else f"config:{'default_' if df else ''}profile"
    url, key, org, inf_file_env = (
        env_string(s, f"GPUSTACK_{f.upper()}") for f in _PFIELDS
    )
    b = derive_public_server_base
    same_srv = not url
    if url and sel and sel.url:
        with suppress(ValueError):
            same_srv = b(url) == b(sel.url)
    if url and sel and sel.api_key and not key and not same_srv:
        raise _err(_M_SRV, reason="credential_server_mismatch", profile=sel_n)
    sel_org = sel.organization_id if sel and same_srv else None
    sel_inf = sel.inference_api_key_file if sel and same_srv else None
    srcs = {"profile": psrc}
    for fn, ev in zip(_PFIELDS[:2], (url, key), strict=True):
        pf = f"profile:{sel_n}" if sel and getattr(sel, fn) else "unset"
        srcs[fn] = f"environment:GPUSTACK_{fn.upper()}" if ev else pf
    srcs["organization_id"] = (
        "environment:GPUSTACK_ORGANIZATION_ID"
        if org
        else (f"profile:{sel_n}" if sel_org else "unset")
    )
    if inf_file_env:
        srcs["inference_api_key_file"] = "environment:GPUSTACK_INFERENCE_API_KEY_FILE"
    elif sel_inf:
        srcs["inference_api_key_file"] = f"profile:{sel_n}"
    else:
        srcs["inference_api_key_file"] = "unset"
    u, k = url or (sel.url if sel else None), key or (sel.api_key if sel else None)
    inf_f = inf_file_env or sel_inf
    return Settings(
        u,
        k,
        org or sel_org,
        sel_n,
        srcs,
        inf_f,
    )


def default_config_path(env: Any = None) -> Path:
    """Return the local profile config path."""
    s = os.environ if env is None else env
    if xdg := env_string(s, "XDG_CONFIG_HOME"):
        return Path(xdg).expanduser() / CONFIG_DIR_NAME / CONFIG_FILE_NAME
    b = Path(h).expanduser() if (h := env_string(s, "HOME")) else Path.home()
    return b / ".config" / CONFIG_DIR_NAME / CONFIG_FILE_NAME


def default_state_dir(env: Any = None) -> Path:
    """Return the private directory for saved plans, receipts, and snapshots."""
    s = os.environ if env is None else env
    if ovr := env_string(s, "GPUSTACKCTL_STATE_DIR"):
        return Path(ovr).expanduser()
    b = Path(h).expanduser() if (h := env_string(s, "HOME")) else Path.home()
    return b / f".{CONFIG_DIR_NAME}"


def state_category_dir(category: str, *, env: Any = None) -> Path:
    """Create and return one private state subdirectory such as plans."""
    d = (root := default_state_dir(env)) / category
    try:
        for target in (root, d):
            target.parent.mkdir(parents=True, exist_ok=True)
            with suppress(FileExistsError):
                os.mkdir(target, 0o700)
            fd = os.open(target, _NF)
            try:
                i = os.fstat(fd)
                if not stat.S_ISDIR(i.st_mode) or i.st_uid != os.getuid():
                    raise PermissionError(f"{target} is unsafe")
                os.fchmod(fd, 0o700)
            finally:
                os.close(fd)
    except OSError as exc:
        r = "state_directory_unavailable"
        raise _err(_M_SDIR, reason=r, path=str(d), os_error=str(exc)) from exc
    return d


def resolve_state_path(value: Any, *, category: str, stem: str, **kw: Any) -> str:
    """Return an explicit destination or a timestamped path under state dir."""
    if value is not None and value.strip():
        return value
    stamp = (kw.get("now") or datetime.now(UTC)).strftime("%Y%m%dT%H%M%S%fZ")
    return str(state_category_dir(category, env=kw.get("env")) / f"{stem}-{stamp}.json")


def _read_config_file(path: Path) -> tuple[bytes, os.stat_result]:
    if not path.name:
        raise ValueError("empty")
    pfd = _open_safe_parent(path.parent)
    try:
        ro = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(path.name, ro, dir_fd=pfd)
    finally:
        os.close(pfd)
    with os.fdopen(fd, "rb") as st:
        if not stat.S_ISREG((i := os.fstat(st.fileno())).st_mode):
            raise ValueError("not regular")
        data = st.read(MAX_CONFIG_BYTES + 1)
    if len(data) > MAX_CONFIG_BYTES:
        raise ValueError("too large")
    return data, i


def _load_doc(env: Any = None, path: Any = None, allow: bool = False) -> Any:
    p = Path(path).expanduser() if path is not None else default_config_path(env)
    ps = str(p)
    try:
        data, info = _read_config_file(p)
        raw = tomllib.loads(data.decode("utf-8"))
    except FileNotFoundError:
        return ConfigDocument(p, False, None, {}), None
    except (OSError, ValueError, UnicodeError):
        raise _err(_M_TOML, path=ps, reason="config_input_invalid") from None
    if not isinstance(raw, dict):
        raise _err("Config file must contain a TOML document.", path=ps)

    def _opt(v: Any, fld: str, cint: bool = False) -> str | None:
        if cint and type(v) is int:
            return str(v)
        if v is not None and not isinstance(v, str):
            raise _err("Config field must be a string.", path=ps, field=fld)
        return v.strip() or None if v is not None else None

    def_p = _opt(raw.get("default_profile"), "default_profile")
    profs_raw = raw.get("profiles") or {}
    if not isinstance(profs_raw, dict):
        raise _err("Config profiles must be a TOML table.", path=ps, field="profiles")
    profs: dict[str, ConfigProfile] = {}
    for name, body in profs_raw.items():
        pn = _profile_name(name)
        if not isinstance(body, dict):
            raise _err("Config profile must be a TOML table.", path=ps, profile=pn)
        vals = (_opt(body.get(f), f, f == "organization_id") for f in _PFIELDS)
        profs[pn] = ConfigProfile(*vals)
    warn: Any = None

    def _warn(c: str, msg: str, det: dict[str, Any]) -> None:
        nonlocal warn
        det["path"] = ps
        if not allow:
            raise ConfigError(msg, details=det) from None
        warn = warn or {"code": c, "message": msg, "details": det}

    priv_bad = info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_nlink != 1
    if priv_bad and any(x.api_key for x in profs.values()):
        det: dict[str, Any] = {"reason": "config_credentials_not_private"}
        if info.st_mode & 0o077:
            det["mode"] = f"0{stat.S_IMODE(info.st_mode):03o}"
        if allow:
            det["suggested_commands"] = [f"chmod 600 {ps}"]
        msg = f"{_M_PRIV} Run 'chmod 600 {ps}' before retrying."
        _warn("config_credentials_not_private", msg, det)
    if def_p is not None and def_p not in profs:
        det = {"default_profile": def_p, "profiles": sorted(profs)}
        _warn("config_default_profile_missing", "Missing default_profile target.", det)
    return ConfigDocument(p, True, def_p, profs), warn


def load_config(*, env: Any = None, path: Any = None) -> ConfigDocument:
    """Read the local profile config file if present."""
    return _load_doc(env, path, False)[0]


def load_config_for_listing(*, env: Any = None, path: Any = None) -> Any:
    """Read profiles for listing, returning a warning instead of failing."""
    return _load_doc(env, path, True)


def select_config_profile(document: Any, *, profile: str | None = None) -> Any:
    """Select a profile from a config document using stable defaults."""
    ps, profs = sorted(document.profiles), document.profiles
    if profile is not None:
        if profile not in profs:
            m = "Config profile was not found."
            raise _err(m, path=str(document.path), profile=profile, profiles=ps)
        return profile, profs[profile]
    if not profs:
        return None, None
    only = ps[0] if len(ps) == 1 else None
    fb = "default" if "default" in profs else only
    if not (name := document.default_profile or fb):
        m = "Config file has profiles but no default_profile."
        raise _err(m, path=str(document.path), profiles=ps)
    return name, profs[name]


def _load_mut(p: str, env: Any, path: Any, chk: bool = True, sel: bool = False) -> Any:
    dest = Path(path).expanduser() if path is not None else default_config_path(env)
    name = _profile_name(p)
    if chk:
        _require_safe_dest(dest)
    doc = load_config(env=env, path=dest)
    s = select_config_profile(doc, profile=name)[1] if sel else None
    return (name, doc, s) if sel else (name, doc)


def save_config_profile(*, profile: str, settings: Settings, make_default=True, **kw):
    """Persist one profile to the local config file."""
    validate_settings(settings)
    pn, doc = _load_mut(profile, kw.get("env"), kw.get("path"))
    u, k = settings.gpustack_url, settings.gpustack_api_key
    pr = ConfigProfile(
        u,
        k,
        settings.gpustack_organization_id,
        settings.gpustack_inference_api_key_file,
    )
    dp = pn if make_default or doc.default_profile is None else doc.default_profile
    return _write_doc(ConfigDocument(doc.path, True, dp, {**doc.profiles, pn: pr}))


def use_config_profile(profile: str, *, env: Any = None, path: Any = None) -> Any:
    """Switch the local default profile without replacing profiles or reading env."""
    pn, doc, _ = _load_mut(profile, env, path, sel=True)
    if doc.default_profile == pn:
        return doc
    return _write_doc(replace(doc, default_profile=pn))


def clear_config_key(profile: str, *, env: Any = None, path: Any = None) -> Any:
    """Remove one stored API key locally without revoking it remotely."""
    pn, doc, sel = _load_mut(profile, env, path, chk=False, sel=True)
    if sel is None or sel.api_key is None:
        return doc, False
    ndoc = replace(doc, profiles={**doc.profiles, pn: replace(sel, api_key=None)})
    return _write_doc(ndoc), True


def delete_config_profile(profile: str, *, env: Any = None, path: Any = None) -> Any:
    """Remove one local profile without revoking remote credentials."""
    pn, doc, _ = _load_mut(profile, env, path, sel=True)
    rem = {k: v for k, v in doc.profiles.items() if k != pn}
    fb = "default" if "default" in rem else (next(iter(rem)) if len(rem) == 1 else None)
    dp = fb if doc.default_profile == pn else doc.default_profile
    return _write_doc(ConfigDocument(doc.path, True, dp, rem))


def validate_settings(settings: Settings) -> None:
    """Validate required connection settings before building a client."""
    for name in ("GPUSTACK_URL", "GPUSTACK_API_KEY"):
        val = getattr(settings, name.lower())
        if val is None or not str(val).strip():
            m = f"Missing required connection setting {name}. Run 'gpustackctl configure', select a configured profile with '--profile NAME', or set {name}."
            raise _err(m, missing=name)
    try:
        validate_server_url(settings.gpustack_url or "")
    except ValueError:
        raise _err(_M_URL, field="GPUSTACK_URL", reason="server_url_invalid") from None
    org = settings.gpustack_organization_id
    if org is not None and not ASCII_DIGITS_RE.fullmatch(org):
        raise _err("GPUSTACK_ORGANIZATION_ID must be a positive integer.", value=org)
    inf_f = settings.gpustack_inference_api_key_file
    if inf_f is not None and (
        not isinstance(inf_f, str)
        or not inf_f.strip()
        or any(c in inf_f for c in "\n\r\x00")
    ):
        raise _err(
            "GPUSTACK_INFERENCE_API_KEY_FILE must be a non-empty single-line path.",
            field="GPUSTACK_INFERENCE_API_KEY_FILE",
            reason="inference_api_key_file_invalid",
        )


def _profile_name(val: Any) -> str:
    if not isinstance(val, str) or not (p := val.strip()):
        raise _err("Config profile name must be a non-empty string.", profile=val)
    if not PROFILE_NAME_PATTERN.match(p):
        raise _err("Config profile name allows letters, digits, ., _, -.", profile=p)
    return p


def _open_safe_parent(d, dir_fd=None, root_ok=False, create=False) -> int:
    try:
        kw = {"dir_fd": dir_fd} if dir_fd is not None else {}
        fl, lnk = _NF, False
        if root_ok and stat.S_ISLNK((st := os.lstat(d, **kw)).st_mode):
            if st.st_uid != 0:
                raise _err(_M_UPAR, reason="unsafe_config_parent")
            fl, lnk = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0), True
        fd = os.open(d, fl, **kw)
        try:
            if not lnk:
                i = os.fstat(fd)
                u, m = i.st_uid, i.st_mode
                ok_r = root_ok and u == 0 and (not m & 0o022 or bool(m & stat.S_ISVTX))
                ok = (u == os.getuid() and not m & 0o022) or ok_r
                if not stat.S_ISDIR(m) or not ok:
                    raise _err(_M_UPAR, reason="unsafe_config_parent")
        except BaseException:
            os.close(fd)
            raise
        return fd
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise _err(_M_UPAR, reason="unsafe_config_parent") from None
        if exc.errno != errno.ENOENT or not create:
            raise
        if d == d.parent or not d.name:
            raise _err(_M_UPAR, reason="unsafe_config_parent") from None
        pfd = _open_safe_parent(d.parent, root_ok=True, create=True)
        try:
            with suppress(FileExistsError):
                os.mkdir(d.name, 0o700, dir_fd=pfd)
            return _open_safe_parent(d.name, pfd)
        finally:
            os.close(pfd)


def require_safe_config_parent(directory: Path) -> None:
    """Verify that directory is owned by the caller without group/world write bits."""
    os.close(_open_safe_parent(directory))


def _require_safe_dest(path: Path, parent_fd: int | None = None) -> None:
    with suppress(FileNotFoundError):
        pfd = _open_safe_parent(path.parent) if parent_fd is None else parent_fd
        try:
            i = os.lstat(path.name, dir_fd=pfd)
            bad = not stat.S_ISREG(i.st_mode) or i.st_uid != os.getuid()
            if bad or i.st_nlink != 1:
                raise _err(_M_UDST, reason="unsafe_config_destination")
        finally:
            if parent_fd is None:
                os.close(pfd)


def _write_doc(doc: ConfigDocument) -> ConfigDocument:
    if not doc.path.name:
        raise _err(_M_UPAR, reason="unsafe_config_parent")
    dp = doc.default_profile
    lines = [f"default_profile = {_toml_string(dp)}", ""] if dp else []
    for pn, pr in sorted(doc.profiles.items()):
        lines.append(f"[profiles.{_toml_string(pn)}]")
        for k in _PFIELDS:
            if (v := getattr(pr, k)) is not None:
                lines.append(f"{k} = {_toml_string(v)}")
        lines.append("")
    content = "\n".join(lines).rstrip() + "\n"
    if len(content.encode("utf-8")) > MAX_CONFIG_BYTES:
        raise _err("Config exceeds input size limit.", reason="config_size_limit")
    pfd, tmp_name = _open_safe_parent(doc.path.parent, create=True), None
    try:
        _require_safe_dest(doc.path, pfd)
        fl = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        cand = f".config-{os.urandom(12).hex()}.tmp"
        fd = os.open(cand, fl, 0o600, dir_fd=pfd)
        tmp_name = cand
        with os.fdopen(fd, "w", encoding="utf-8") as st:
            os.fchmod(st.fileno(), 0o600)
            st.write(content)
            st.flush()
            os.fsync(st.fileno())
        os.rename(tmp_name, doc.path.name, src_dir_fd=pfd, dst_dir_fd=pfd)
        tmp_name = None
    finally:
        if tmp_name is not None:
            with suppress(OSError):
                os.unlink(tmp_name, dir_fd=pfd)
        os.close(pfd)
    return doc


def _toml_string(value: str) -> str:
    out = []
    for c in value:
        h = f"\\u{ord(c):04x}" if ord(c) < 0x20 or ord(c) == 0x7F else c
        out.append(_TESC.get(c, h))
    return f'"{"".join(out)}"'
