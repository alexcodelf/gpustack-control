"""Bounded local input shared by configuration, credentials and operation records."""

from __future__ import annotations

import base64
import binascii
import errno
import os
import re
import stat
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from .errors import ValidationError

MAX_RECORD_BYTES = 8_000_000


def _is_safe_credential_dir(info: os.stat_result, allowed_uids: set[int]) -> bool:
    """Return True when a directory is owned by root or caller without group/world write bits."""
    return (
        stat.S_ISDIR(info.st_mode)
        and info.st_uid in allowed_uids
        and (info.st_mode & 0o022) == 0
    )


def _resolve_k8s_secret_target(entry: Path, allowed_uids: set[int]) -> Path:
    """Validate a Kubernetes atomic-writer symlink chain and return its backing file path."""
    raw_link = os.readlink(entry)
    if not raw_link or "\\" in raw_link or raw_link.startswith("/"):
        raise ValidationError(
            "Credential symlink target is outside the allowed Secret mount layout.",
            details={"reason": "credential_input_invalid"},
        )
    raw_segments = raw_link.split("/")
    parts = PurePosixPath(raw_link).parts
    if (
        len(parts) < 2
        or parts[0] != "..data"
        or len(raw_segments) != len(parts)
        or any(segment in {"", ".", ".."} for segment in parts[1:])
    ):
        raise ValidationError(
            "Credential symlink must point to a relative subpath under ..data.",
            details={"reason": "credential_input_invalid"},
        )

    mount_dir = entry.parent
    mount_info = os.stat(mount_dir)
    if not _is_safe_credential_dir(mount_info, allowed_uids):
        raise ValidationError(
            "Credential mount directory permissions or ownership are unsafe.",
            details={"reason": "credential_input_invalid"},
        )

    data_link = mount_dir / "..data"
    data_linfo = os.lstat(data_link)
    if not stat.S_ISLNK(data_linfo.st_mode):
        raise ValidationError(
            "Credential mount ..data entry must be a symbolic link.",
            details={"reason": "credential_input_invalid"},
        )
    data_target = os.readlink(data_link)
    if (
        not data_target.startswith("..")
        or data_target == ".."
        or "/" in data_target
        or "\\" in data_target
    ):
        raise ValidationError(
            "Credential mount ..data target must name a sibling directory.",
            details={"reason": "credential_input_invalid"},
        )

    backing_dir = mount_dir / data_target
    backing_dir_info = os.lstat(backing_dir)
    if not _is_safe_credential_dir(backing_dir_info, allowed_uids):
        raise ValidationError(
            "Credential backing directory permissions or ownership are unsafe.",
            details={"reason": "credential_input_invalid"},
        )

    current_dir = backing_dir
    for segment in parts[1:-1]:
        current_dir = current_dir / segment
        if not _is_safe_credential_dir(os.lstat(current_dir), allowed_uids):
            raise ValidationError(
                "Credential backing subdirectory permissions or ownership are unsafe.",
                details={"reason": "credential_input_invalid"},
            )

    return backing_dir.joinpath(*parts[1:])


def _read_opened_credential(
    target: Path,
    *,
    max_bytes: int,
    allow_private_writable: bool,
    allowed_uids: set[int],
) -> bytes:
    """Open one credential file without following symlinks and read bounded bytes."""
    fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        stream = os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise
    with stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValidationError(
                "Credential input must be a regular file with one link.",
                details={"reason": "credential_input_invalid"},
            )
        if allow_private_writable:
            is_private = info.st_uid == os.getuid() and (info.st_mode & 0o077) == 0
            is_readonly_secret = False
            if not is_private:
                pinfo = os.stat(target.parent)
                is_readonly_secret = (
                    info.st_uid in allowed_uids
                    and (info.st_mode & 0o222) == 0
                    and _is_safe_credential_dir(pinfo, allowed_uids)
                )
            if not is_private and not is_readonly_secret:
                raise ValidationError(
                    "Credential file permissions or parent directory permissions are unsafe.",
                    details={"reason": "credential_input_invalid"},
                )
        elif info.st_uid not in allowed_uids or (info.st_mode & 0o222) != 0:
            raise ValidationError(
                "Mounted credential file must be read-only and owned by root or caller.",
                details={"reason": "credential_input_invalid"},
            )
        content = stream.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ValueError("credential too large")
    return content


def read_credential_file_bytes(path: str | Path, *, max_bytes: int = 8192) -> bytes:
    """Read one private regular credential file or controlled Kubernetes Secret mount."""
    entry = Path(path).expanduser()
    linfo = os.lstat(entry)
    allowed_uids = {os.getuid(), 0}
    if not stat.S_ISLNK(linfo.st_mode):
        return _read_opened_credential(
            entry,
            max_bytes=max_bytes,
            allow_private_writable=True,
            allowed_uids=allowed_uids,
        )
    backing_file = _resolve_k8s_secret_target(entry, allowed_uids)
    return _read_opened_credential(
        backing_file,
        max_bytes=max_bytes,
        allow_private_writable=False,
        allowed_uids=allowed_uids,
    )


def read_record_bytes_with_privacy(
    path: str | Path,
    *,
    require_private: bool = False,
    max_bytes: int = MAX_RECORD_BYTES,
) -> tuple[bytes, bool]:
    """Open without following links or waiting for a FIFO writer; return (bytes, is_private)."""
    fd = os.open(Path(path).expanduser(), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        is_private = (
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.getuid()
            and (info.st_mode & 0o077) == 0
            and info.st_nlink == 1
        )
        if not stat.S_ISREG(info.st_mode) or (require_private and not is_private):
            raise ValidationError(
                "Verification input must be a regular file; private inputs must be owned with one link.",
                details={
                    "reason": "verification_record_not_private"
                    if require_private
                    else "verification_record_not_regular"
                },
            )
        content = stream.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ValueError("record too large")
    return content, is_private


def read_record_bytes(
    path: str | Path,
    *,
    require_private: bool = False,
    max_bytes: int = MAX_RECORD_BYTES,
) -> bytes:
    """Open without following links or waiting for a FIFO writer; inspect the opened file."""
    content, _ = read_record_bytes_with_privacy(
        path, require_private=require_private, max_bytes=max_bytes
    )
    return content


def read_stdin_bytes(*, max_bytes: int = MAX_RECORD_BYTES) -> bytes:
    """Read an explicit pipe with a byte limit; the producer must close it to signal EOF."""
    if sys.stdin.isatty():
        raise ValueError("stdin requires a pipe, not a terminal")
    binary = getattr(sys.stdin, "buffer", None)
    content = (
        binary.read(max_bytes + 1)
        if binary is not None
        else sys.stdin.read(max_bytes + 1).encode("utf-8")
    )
    if len(content) > max_bytes:
        raise ValueError("stdin input too large")
    return content


def read_record_or_stdin_bytes_with_privacy(
    path: str | Path,
    *,
    allow_stdin: bool = True,
    require_private: bool = False,
    max_bytes: int = MAX_RECORD_BYTES,
) -> tuple[bytes, bool | None]:
    """Read one bounded regular file or piped stdin ('-') and report privacy status."""
    if str(path) == "-":
        if not allow_stdin:
            raise ValidationError(
                "Standard input '-' is not supported for this input; use a saved file path."
            )
        return read_stdin_bytes(max_bytes=max_bytes), None
    return read_record_bytes_with_privacy(
        path, require_private=require_private, max_bytes=max_bytes
    )


def read_record_or_stdin_bytes(
    path: str | Path,
    *,
    allow_stdin: bool = True,
    require_private: bool = False,
    max_bytes: int = MAX_RECORD_BYTES,
) -> bytes:
    """Read one bounded regular file or piped stdin when '-' is given."""
    content, _ = read_record_or_stdin_bytes_with_privacy(
        path,
        allow_stdin=allow_stdin,
        require_private=require_private,
        max_bytes=max_bytes,
    )
    return content


def _has_user_credentials_in_url(text: str) -> bool:
    from .redaction import URL_TEXT_RE

    for match in URL_TEXT_RE.finditer(text):
        try:
            parts = urlsplit(match.group())
        except ValueError:
            return True
        if parts.username is not None or parts.password is not None:
            return True
    return False


_TIER2_CARRIER_KEYS = frozenset(
    {
        "args",
        "arguments",
        "auth",
        "authentication",
        "backend_parameters",
        "cache_config",
        "command",
        "connection",
        "default_backend_param",
        "default_env",
        "dsn",
        "endpoint",
        "entrypoint",
        "env",
        "environment",
        "files",
        "header",
        "headers",
        "image_credentials",
        "injected_backend_parameters",
        "l2_storages",
        "parameters",
        "params",
        "proxy",
        "proxy_url",
        "run_command",
        "uri",
        "url",
        "worker_config",
    }
)
_TIER2_CARRIER_TOKENS = frozenset(
    {
        "args",
        "arguments",
        "auth",
        "credentials",
        "env",
        "environment",
        "header",
        "headers",
        "parameters",
    }
)
_TIER2_LITERAL_CARRIER_MAP_KEYS = frozenset(
    {
        "auth",
        "authentication",
        "default_env",
        "env",
        "environment",
        "files",
        "header",
        "headers",
    }
)
_TIER2_PROSE_KEYS = frozenset(
    {
        "comment",
        "comments",
        "content",
        "description",
        "digest",
        "display_name",
        "label",
        "message",
        "messages",
        "name",
        "note",
        "notes",
        "prompt",
        "prompts",
        "reason",
        "summary",
        "title",
    }
)
_TIER2_ARGV_KEYS = frozenset(
    {
        "args",
        "arguments",
        "backend_parameters",
        "command",
        "default_backend_param",
        "injected_backend_parameters",
        "parameters",
        "run_command",
    }
)
_BEARER_CANDIDATE = re.compile(r"\bBearer\s+(\S+)", re.I)
_BEARER_PROSE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)
_BASIC_OR_TOKEN_CANDIDATE = re.compile(r"\b(Basic|Token)\s+(\S+)", re.I)
_TIER2_SECRET_TOKEN_PREFIXES = (
    "sk-",
    "pk-",
    "rk-",
    "hf_",
    "ghp-",
    "ghp_",
    "gho-",
    "gho_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "gsk-",
    "akia",
)


def _normalize_tier2_field_name(key: str) -> str:
    from .redaction import CAMEL_BOUNDARY_RE

    if key.isupper():
        return key.lower().replace("-", "_")
    return CAMEL_BOUNDARY_RE.sub("_", key).lower().replace("-", "_")


def _is_basic_base64_credentials(token: str) -> bool:
    if len(token) < 8 or len(token) % 4 != 0:
        return False
    try:
        decoded = base64.b64decode(token.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError, binascii.Error):
        return False
    try:
        decoded_text = decoded.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return ":" in decoded_text and all(
        ch == "\t" or 0x20 <= ord(ch) <= 0x7E for ch in decoded_text
    )


def _has_bearer_credential_in_text(text: str) -> bool:
    for match in _BEARER_CANDIDATE.finditer(text):
        token = match.group(1).strip("\"'").rstrip(".,:;)]}\"'")
        if token and token.lower() not in _BEARER_PROSE_STOPWORDS:
            return True
    return False


def _has_high_confidence_basic_or_token(text: str) -> bool:
    for match in _BASIC_OR_TOKEN_CANDIDATE.finditer(text):
        scheme = match.group(1).lower()
        token = match.group(2).strip("\"'").rstrip(".,:;)]}\"'")
        if not token:
            continue
        if token.lower().startswith(_TIER2_SECRET_TOKEN_PREFIXES):
            return True
        if scheme == "basic" and _is_basic_base64_credentials(token):
            return True
    return False


def _string_has_tier2_secrets(text: str, *, in_carrier: bool) -> bool:
    from .redaction import (
        CONFIG_LINE_KV_RE,
        DIGEST_AUTH_SCHEME_RE,
        EXPLICIT_AUTH_HEADER_RE,
        KV_ASSIGNMENT_RE,
        PRIVATE_KEY_MARKER_RE,
        has_credential_arguments,
        has_inline_auth_scheme,
        has_sensitive_flag_assignment,
        is_sensitive_field,
        rhs_has_sensitive_value,
    )

    if (
        PRIVATE_KEY_MARKER_RE.search(text)
        or _has_user_credentials_in_url(text)
        or EXPLICIT_AUTH_HEADER_RE.search(text)
        or DIGEST_AUTH_SCHEME_RE.search(text)
        or _has_bearer_credential_in_text(text)
        or _has_high_confidence_basic_or_token(text)
    ):
        return True
    if not in_carrier:
        return False
    if (
        has_inline_auth_scheme(text)
        or has_credential_arguments(text)
        or has_sensitive_flag_assignment(text, check_urls=True)
        or rhs_has_sensitive_value(text.strip(), check_urls=True)
    ):
        return True
    kv = KV_ASSIGNMENT_RE.match(text.strip())
    if kv and is_sensitive_field(kv.group(1)):
        return True
    if "\n" in text or "\r" in text:
        for line in text.splitlines():
            line_kv = CONFIG_LINE_KV_RE.match(line)
            if line_kv and is_sensitive_field(line_kv.group(1)):
                return True
    return False


def _api_tokens_contain_secrets(value: Any) -> bool:
    if isinstance(value, list):
        for entry in value:
            if isinstance(entry, str):
                return True
            if isinstance(entry, Mapping):
                if "input" in entry:
                    return True
                if _object_contains_secrets(entry, in_carrier=False):
                    return True
            elif _object_contains_secrets(entry, in_carrier=False):
                return True
        return False
    if isinstance(value, Mapping):
        if "input" in value:
            return True
        return _object_contains_secrets(value, in_carrier=False)
    return _object_contains_secrets(value, in_carrier=True)


def _object_contains_secrets(
    value: Any,
    *,
    in_carrier: bool = False,
    in_literal_carrier_map: bool = False,
) -> bool:
    from .redaction import (
        has_credential_arguments,
        has_sensitive_file_content,
        is_sensitive_field,
        is_sensitive_file_path,
    )

    if isinstance(value, Mapping):
        for key, item in value.items():
            key_str = str(key)
            if _has_user_credentials_in_url(key_str):
                return True
            norm_k = _normalize_tier2_field_name(key_str)
            if norm_k == "api_tokens":
                if _api_tokens_contain_secrets(item):
                    return True
                continue
            if norm_k == "files" and isinstance(item, Mapping):
                for file_key, file_val in item.items():
                    if is_sensitive_file_path(str(file_key)) or (
                        has_sensitive_file_content(file_val)
                    ):
                        return True
                continue
            if is_sensitive_field(norm_k):
                return True
            if norm_k in _TIER2_ARGV_KEYS and has_credential_arguments(item):
                return True
            if in_literal_carrier_map:
                child_in_carrier = True
            elif norm_k in _TIER2_PROSE_KEYS:
                child_in_carrier = False
            elif norm_k in _TIER2_CARRIER_KEYS or bool(
                set(norm_k.split("_")).intersection(_TIER2_CARRIER_TOKENS)
            ):
                child_in_carrier = True
            else:
                child_in_carrier = in_carrier
            child_literal_map = (
                norm_k in _TIER2_LITERAL_CARRIER_MAP_KEYS and isinstance(item, Mapping)
            )
            if _object_contains_secrets(
                item,
                in_carrier=child_in_carrier,
                in_literal_carrier_map=child_literal_map,
            ):
                return True
        return False
    if isinstance(value, (list, tuple)):
        if in_carrier and has_credential_arguments(list(value)):
            return True
        return any(
            _object_contains_secrets(item, in_carrier=in_carrier) for item in value
        )
    if isinstance(value, str):
        return _string_has_tier2_secrets(value, in_carrier=in_carrier)
    return False


def object_contains_secrets(value: Any) -> bool:
    """Return True when a parsed JSON/YAML structure contains secret-bearing fields or tokens."""
    return _object_contains_secrets(value, in_carrier=False)


def enforce_private_if_secret_bearing(
    value: Any,
    *,
    path: str | Path | None,
    is_private: bool | None,
) -> None:
    """Reject non-private (e.g. 0644) Tier 2 input files when secrets are detected."""
    if is_private is None or is_private:
        return
    if object_contains_secrets(value):
        path_text = str(path) if path is not None else "<path>"
        raise ValidationError(
            "Secret-bearing input file must use private permissions (0600); "
            f"run 'chmod 600 {path_text}' before retrying.",
            details={
                "reason": "verification_record_not_private",
                "path": path_text,
                "suggested_commands": [f"chmod 600 {path_text}"],
            },
        )


def _verify_private_file_metadata(
    info: os.stat_result,
    role: str,
    *,
    expected_identity: tuple[int, int] | None = None,
) -> tuple[int, int]:
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != os.getuid()
        or (info.st_mode & 0o077) != 0
    ):
        raise OSError(f"unexpected {role} file metadata")
    identity = (info.st_dev, info.st_ino)
    if expected_identity is not None and identity != expected_identity:
        raise OSError(f"{role} file changed before atomic replace")
    return identity


def _validate_private_parent(
    parent: Path,
    *,
    label: str,
    unavailable_reason: str,
    unsafe_reason: str,
    details: dict[str, Any],
) -> bool:
    try:
        info = os.lstat(parent)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise ValidationError(
            f"Cannot inspect directory for {label}; choose a writable path.",
            details={**details, "reason": unavailable_reason},
        ) from exc
    if stat.S_ISLNK(info.st_mode):
        if info.st_uid != 0:
            raise ValidationError(
                f"{label} parent directory cannot be a user-owned symbolic link.",
                details={**details, "reason": unsafe_reason},
            )
        try:
            resolved = os.stat(parent)
        except OSError as exc:
            raise ValidationError(
                f"Cannot inspect directory for {label}; choose a writable path.",
                details={**details, "reason": unavailable_reason},
            ) from exc
        if not stat.S_ISDIR(resolved.st_mode):
            raise ValidationError(
                f"Cannot create directory for {label}; choose a writable path.",
                details={**details, "reason": unavailable_reason},
            )
        return True
    if not stat.S_ISDIR(info.st_mode):
        raise ValidationError(
            f"Cannot create directory for {label}; choose a writable path.",
            details={**details, "reason": unavailable_reason},
        )
    return True


@dataclass(slots=True)
class PrivateFileReservation:
    """Handle for an exclusively reserved 0600 file and its staging temporary file."""

    dest: Path
    stream: Any
    temp_path: str
    _dest_identity: tuple[int, int]
    _tmp_identity: tuple[int, int]
    replaced: bool = False

    def commit(self, *, close_stream: bool = True) -> None:
        """Flush, fsync, verify destination and temp inodes, and atomically replace."""
        self.stream.flush()
        os.fsync(self.stream.fileno())
        if close_stream and not self.stream.closed:
            self.stream.close()
        _verify_private_file_metadata(
            os.lstat(self.dest), "destination", expected_identity=self._dest_identity
        )
        _verify_private_file_metadata(
            os.lstat(self.temp_path), "temporary", expected_identity=self._tmp_identity
        )
        os.replace(self.temp_path, self.dest)
        self.replaced = True


@contextmanager
def reserve_private_file(
    path: str | Path,
    *,
    mode: str = "wb",
    encoding: str | None = None,
    create_parents: bool = True,
    label: str = "output file",
    exists_reason: str = "destination_exists",
    unavailable_reason: str = "destination_unavailable",
    unsafe_reason: str = "destination_unsafe",
    invalid_path_reason: str | None = "invalid_output_path",
    reject_stdio: bool = True,
    error_details: Mapping[str, Any] | None = None,
    unlink_dest_on_abort: bool = True,
) -> Iterator[PrivateFileReservation]:
    """Reserve a private 0600 regular file exclusively and stage atomic replacement."""
    extra = dict(error_details) if error_details else {}
    if not isinstance(path, (str, Path)):
        raise ValidationError(
            f"{label} cannot be empty.",
            details={**extra, "reason": invalid_path_reason or unavailable_reason},
        )
    raw_path = str(path)
    stripped = raw_path.strip()
    if not stripped:
        raise ValidationError(
            f"{label} cannot be empty.",
            details={**extra, "reason": invalid_path_reason or unavailable_reason},
        )
    if reject_stdio and stripped == "-":
        raise ValidationError(
            f"{label} must name a local file path, not stdout.",
            details={**extra, "reason": invalid_path_reason or unavailable_reason},
        )

    dest = Path(raw_path).expanduser()
    path_details = {**extra, "path": str(dest)}
    if dest.exists() or os.path.lexists(dest):
        raise ValidationError(
            f"{label} destination already exists; choose a new path.",
            details={**path_details, "reason": exists_reason},
        )

    parent_exists = _validate_private_parent(
        dest.parent,
        label=label,
        unavailable_reason=unavailable_reason,
        unsafe_reason=unsafe_reason,
        details=path_details,
    )
    if not parent_exists:
        if not create_parents:
            raise ValidationError(
                f"Cannot inspect directory for {label}; choose a writable path.",
                details={**path_details, "reason": unavailable_reason},
            )
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ValidationError(
                f"Cannot create directory for {label}; choose a writable path.",
                details={**path_details, "reason": unavailable_reason},
            ) from exc
        if not _validate_private_parent(
            dest.parent,
            label=label,
            unavailable_reason=unavailable_reason,
            unsafe_reason=unsafe_reason,
            details=path_details,
        ):
            raise ValidationError(
                f"Cannot inspect directory for {label}; choose a writable path.",
                details={**path_details, "reason": unavailable_reason},
            )

    dest_created = False
    dest_fd: int | None = None
    dest_identity: tuple[int, int] | None = None
    tmp_fd: int | None = None
    tmp_path: str | None = None
    tmp_stream: Any = None
    reservation: PrivateFileReservation | None = None
    try:
        dest_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        dest_fd = os.open(dest, dest_flags, 0o600)
        dest_created = True
        dest_identity = _verify_private_file_metadata(os.fstat(dest_fd), "destination")
        os.close(dest_fd)
        dest_fd = None
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent
        )
        os.fchmod(tmp_fd, 0o600)
        tmp_identity = _verify_private_file_metadata(os.fstat(tmp_fd), "temporary")
        tmp_stream = (
            os.fdopen(tmp_fd, mode)
            if encoding is None
            else os.fdopen(tmp_fd, mode, encoding=encoding)
        )
        tmp_fd = None
        reservation = PrivateFileReservation(
            dest=dest,
            stream=tmp_stream,
            temp_path=tmp_path,
            _dest_identity=dest_identity,
            _tmp_identity=tmp_identity,
        )
    except FileExistsError as exc:
        if dest_fd is not None:
            with suppress(OSError):
                os.close(dest_fd)
        raise ValidationError(
            f"{label} destination already exists; choose a new path.",
            details={**path_details, "reason": exists_reason},
        ) from exc
    except OSError as exc:
        if dest_fd is not None:
            with suppress(OSError):
                os.close(dest_fd)
        if tmp_fd is not None:
            with suppress(OSError):
                os.close(tmp_fd)
        if tmp_path is not None:
            with suppress(OSError):
                os.unlink(tmp_path)
        if dest_created:
            with suppress(OSError):
                if dest_identity is not None:
                    _verify_private_file_metadata(
                        os.lstat(dest),
                        "destination",
                        expected_identity=dest_identity,
                    )
                os.unlink(dest)
        raise ValidationError(
            f"Cannot create {label} file; choose a writable path.",
            details={**path_details, "reason": unavailable_reason},
        ) from exc

    try:
        yield reservation
    finally:
        if tmp_stream is not None and not tmp_stream.closed:
            with suppress(OSError):
                tmp_stream.close()
        if not reservation.replaced:
            if tmp_path is not None:
                with suppress(OSError):
                    os.unlink(tmp_path)
            if dest_created and unlink_dest_on_abort:
                with suppress(OSError):
                    _verify_private_file_metadata(
                        os.lstat(dest),
                        "destination",
                        expected_identity=dest_identity,
                    )
                    os.unlink(dest)


def write_private_file_atomic(
    path: str | Path,
    content: str | bytes,
    *,
    encoding: str = "utf-8",
    create_parents: bool = True,
    label: str = "output file",
    exists_reason: str = "destination_exists",
    unavailable_reason: str = "destination_unavailable",
    unsafe_reason: str = "destination_unsafe",
    invalid_path_reason: str | None = "invalid_output_path",
    error_details: Mapping[str, Any] | None = None,
) -> Path:
    """Create a new private 0600 file atomically without overwriting existing paths."""
    is_bytes = isinstance(content, (bytes, bytearray))
    with reserve_private_file(
        path,
        mode="wb" if is_bytes else "w",
        encoding=None if is_bytes else encoding,
        create_parents=create_parents,
        label=label,
        exists_reason=exists_reason,
        unavailable_reason=unavailable_reason,
        unsafe_reason=unsafe_reason,
        invalid_path_reason=invalid_path_reason,
        reject_stdio=True,
        error_details=error_details,
    ) as reservation:
        reservation.stream.write(bytes(content) if is_bytes else content)
        try:
            reservation.commit()
        except OSError as exc:
            raise ValidationError(
                f"Unable to finish writing {label}.",
                details={
                    **(dict(error_details) if error_details else {}),
                    "path": str(reservation.dest),
                    "reason": unavailable_reason,
                },
            ) from exc
        return reservation.dest


def overwrite_private_file_atomic(
    path: str | Path,
    content: str | bytes,
    *,
    encoding: str = "utf-8",
    label: str = "output file",
    unavailable_reason: str = "destination_unavailable",
    unsafe_reason: str = "destination_unsafe",
    sync_parent: bool = False,
    error_details: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write or replace a private 0600 file via a staged temp file."""
    extra = dict(error_details) if error_details else {}
    dest = Path(path).expanduser()
    path_details = {**extra, "path": str(dest)}
    if not _validate_private_parent(
        dest.parent,
        label=label,
        unavailable_reason=unavailable_reason,
        unsafe_reason=unsafe_reason,
        details=path_details,
    ):
        raise ValidationError(
            f"Cannot inspect directory for {label}; choose a writable path.",
            details={**path_details, "reason": unavailable_reason},
        )
    is_bytes = isinstance(content, (bytes, bytearray))
    tmp_fd: int | None = None
    tmp_path: str | None = None
    try:
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent
        )
        os.fchmod(tmp_fd, 0o600)
        tmp_identity = _verify_private_file_metadata(os.fstat(tmp_fd), "temporary")
        stream = (
            os.fdopen(tmp_fd, "wb")
            if is_bytes
            else os.fdopen(tmp_fd, "w", encoding=encoding)
        )
        tmp_fd = None
        with stream:
            stream.write(bytes(content) if is_bytes else content)
            stream.flush()
            os.fsync(stream.fileno())
        _verify_private_file_metadata(
            os.lstat(tmp_path), "temporary", expected_identity=tmp_identity
        )
        os.replace(tmp_path, dest)
        tmp_path = None
        if sync_parent:
            try:
                dir_fd = os.open(dest.parent, os.O_RDONLY)
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.EPERM):
                    raise
            else:
                try:
                    os.fsync(dir_fd)
                except OSError as exc:
                    if exc.errno not in (errno.EINVAL, errno.EPERM):
                        raise
                finally:
                    os.close(dir_fd)
    except OSError as exc:
        if tmp_fd is not None:
            with suppress(OSError):
                os.close(tmp_fd)
        raise ValidationError(
            f"Unable to finish writing {label}.",
            details={**path_details, "reason": unavailable_reason},
        ) from exc
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                os.unlink(tmp_path)
    return dest
