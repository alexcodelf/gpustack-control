"""Bounded local input for credentials, structured records, and atomic private writes."""

from __future__ import annotations

import errno
import os
import shlex
import stat
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

from .errors import ArgumentError, CLIError, ValidationError
from .redaction import object_contains_secrets

MAX_RECORD_BYTES = 8_000_000
MAX_CREDENTIAL_BYTES = 8192
_CRED_MSG = "Credential input must be one nonempty token of at most 8192 bytes; files must be private regular files or read-only mounted secret files in non-writable directories. TTY stdin is not a credential pipe."
_PRIV_ERR = "Verification input must be a regular file; private inputs must be owned with one link."


def _verr(msg: str, det: Mapping[str, Any], rsn: str) -> ValidationError:
    return ValidationError(msg, details={**det, "reason": rsn})


def _cerr(msg: str) -> Any:
    raise ValidationError(msg, details={"reason": "credential_input_invalid"})


def _safe_dir(i: os.stat_result, uids: set[int]) -> bool:
    is_d = stat.S_ISDIR(i.st_mode)
    return is_d and i.st_uid in uids and (i.st_mode & 0o022) == 0


def _resolve_k8s_secret(entry: Path, uids: set[int]) -> Path:
    raw = os.readlink(entry)
    ps = PurePosixPath(raw).parts
    ok_p = raw and "\\" not in raw and not raw.startswith("/") and len(ps) >= 2
    bad_p = not ok_p or ps[0] != "..data" or len(raw.split("/")) != len(ps)
    if bad_p or any(s in {"", ".", ".."} for s in ps[1:]):
        _cerr("Credential symlink must point to a relative subpath under ..data.")
    mdir = entry.parent
    if not _safe_dir(os.stat(mdir), uids):
        _cerr("Credential mount directory permissions or ownership are unsafe.")
    if not stat.S_ISLNK(os.lstat(mdir / "..data").st_mode):
        _cerr("Credential mount ..data entry must be a symbolic link.")
    dt = os.readlink(mdir / "..data")
    if not dt.startswith("..") or dt == ".." or "/" in dt or "\\" in dt:
        _cerr("Credential mount ..data target must name a sibling directory.")
    cur = mdir / dt
    for s in ("", *ps[1:-1]):
        cur = cur / s if s else cur
        if not _safe_dir(os.lstat(cur), uids):
            _cerr("Credential backing directory permissions or ownership are unsafe.")
    return cur / ps[-1]


def _open_ro(path: Path) -> Any:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise


def _cred_fail(cause: str, **extra: Any) -> NoReturn:
    det: dict[str, Any] = {"reason": "credential_input_invalid", "cause": cause}
    for k, v in extra.items():
        if v is not None:
            det[k] = v
    raise ValidationError(_CRED_MSG, details=det)


def read_credential_file_bytes(path: str | Path, *, max_bytes: int = 8192) -> bytes:
    """Read one private regular credential file or Kubernetes Secret mount."""
    entry, uids = Path(path).expanduser(), {os.getuid(), 0}
    try:
        st_entry = os.lstat(entry)
    except OSError as exc:
        _cred_fail("missing_file", path=str(entry), os_error=type(exc).__name__)
    link = stat.S_ISLNK(st_entry.st_mode)
    if link:
        try:
            tgt = _resolve_k8s_secret(entry, uids)
        except OSError as exc:
            c = (
                "symlink_rejected"
                if exc.errno == errno.ELOOP
                else "missing_file"
                if exc.errno == errno.ENOENT
                else "unreadable_file"
            )
            _cred_fail(c, path=str(entry), os_error=type(exc).__name__)
    else:
        tgt = entry
    try:
        cm = _open_ro(tgt)
    except OSError as exc:
        c = "symlink_rejected" if exc.errno == errno.ELOOP else "unreadable_file"
        _cred_fail(c, path=str(entry), os_error=type(exc).__name__)
    with cm as st:
        i = os.fstat(st.fileno())
        if not stat.S_ISREG(i.st_mode) or i.st_nlink != 1:
            _cred_fail("not_regular_file", path=str(entry))
        ro = i.st_uid in uids and (i.st_mode & 0o222) == 0
        priv = i.st_uid == os.getuid() and (i.st_mode & 0o077) == 0
        if link and not ro:
            m = "Mounted credential file must be read-only and owned by root or caller."
            raise ValidationError(
                m,
                details={
                    "reason": "credential_input_invalid",
                    "cause": "unsafe_permissions",
                    "path": str(entry),
                    "mode": oct(stat.S_IMODE(i.st_mode)),
                },
            )
        if not link and not priv and not (ro and _safe_dir(os.stat(tgt.parent), uids)):
            p_str = str(entry)
            raise ValidationError(
                "Credential file permissions or parent directory permissions are unsafe.",
                details={
                    "reason": "credential_input_invalid",
                    "cause": "unsafe_permissions",
                    "path": p_str,
                    "mode": oct(stat.S_IMODE(i.st_mode)),
                    "suggested_commands": [f"chmod 600 {shlex.quote(p_str)}"],
                },
            )
        data = st.read(max_bytes + 1)
    if len(data) > max_bytes:
        _cred_fail("too_large", path=str(entry))
    return data


def read_credential(
    *, value: str | None = None, path: str | None = None, use_stdin: bool = False
) -> str | None:
    """Read one token from value, private file, or piped stdin without echoing."""
    if sum((value is not None, path is not None, use_stdin)) > 1:
        m = "Choose only one credential input: explicit value, private file or piped stdin."
        raise ArgumentError(m)
    if value is None and path is None and not use_stdin:
        return None
    src = "file" if path is not None else "stdin" if use_stdin else "value"
    p_str = str(Path(path).expanduser()) if path is not None else None
    try:
        if path is not None:
            value = read_credential_file_bytes(path, max_bytes=8192).decode("utf-8")
        elif use_stdin:
            value = read_stdin_bytes(max_bytes=MAX_CREDENTIAL_BYTES).decode("utf-8")
        value = (value or "").strip() if value is not None else ""
        if not value:
            raise ValueError("empty_or_whitespace")
        if len(value.encode("utf-8")) > MAX_CREDENTIAL_BYTES:
            raise ValueError("too_large")
        if any(not c.isprintable() or c.isspace() for c in value):
            raise ValueError("invalid_characters")
    except (OSError, UnicodeError, ValueError, CLIError) as exc:
        det: dict[str, Any] = {"reason": "credential_input_invalid", "source": src}
        if p_str is not None:
            det["path"] = p_str
        msg = _CRED_MSG
        if isinstance(exc, CLIError) and isinstance(exc.details, dict):
            for k in ("cause", "mode", "suggested_commands", "os_error"):
                if k in exc.details:
                    det[k] = exc.details[k]
            if cmds := exc.details.get("suggested_commands"):
                msg = f"{_CRED_MSG} Run '{cmds[0]}' if permissions are too open."
        elif isinstance(exc, ValueError):
            s = str(exc)
            if "pipe, not a terminal" in s:
                det["cause"] = "tty_stdin"
            elif "too large" in s:
                det["cause"] = "too_large"
            elif s in {"empty_or_whitespace", "invalid_characters"}:
                det["cause"] = s
            else:
                det["cause"] = "invalid_credential"
        elif isinstance(exc, UnicodeError):
            det["cause"] = "invalid_utf8"
        elif isinstance(exc, OSError):
            det["cause"] = (
                "symlink_rejected" if exc.errno == errno.ELOOP else "io_error"
            )
            det["os_error"] = type(exc).__name__
        raise ArgumentError(msg, details=det) from None
    return value


def read_record_bytes_with_privacy(
    path: str | Path, require_private: bool = False, max_bytes: int = 8_000_000
) -> tuple[bytes, bool]:
    """Open a regular file without following symlinks; return (bytes, is_private)."""
    p = Path(path).expanduser()
    with _open_ro(p) as st:
        i = os.fstat(st.fileno())
        reg = stat.S_ISREG(i.st_mode)
        own = i.st_uid == os.getuid() and (i.st_mode & 0o077) == 0
        priv = reg and own and i.st_nlink == 1
        if not reg or (require_private and not priv):
            rp = "verification_record_not_private"
            r = rp if require_private else "verification_record_not_regular"
            p_str = str(p)
            det: dict[str, Any] = {
                "path": p_str,
                "mode": oct(stat.S_IMODE(i.st_mode)),
            }
            msg = _PRIV_ERR
            if require_private and reg:
                cmd = f"chmod 600 {shlex.quote(p_str)}"
                det["suggested_commands"] = [cmd]
                msg = f"{_PRIV_ERR} Run '{cmd}' and retry."
            raise _verr(msg, det, r)
        data = st.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("record too large")
    return data, priv


def read_record_bytes(path: str | Path, **kw: Any) -> bytes:
    """Open a regular file without following symlinks and read bounded bytes."""
    return read_record_bytes_with_privacy(path, **kw)[0]


def read_stdin_bytes(*, max_bytes: int = MAX_RECORD_BYTES) -> bytes:
    """Read piped stdin with a byte cap."""
    if sys.stdin.isatty():
        raise ValueError("stdin requires a pipe, not a terminal")
    b = getattr(sys.stdin, "buffer", None)
    data = b.read(max_bytes + 1) if b else sys.stdin.read(max_bytes + 1).encode("utf-8")
    if len(data) > max_bytes:
        raise ValueError("stdin input too large")
    return data


def read_record_or_stdin_bytes_with_privacy(
    path: str | Path, allow_stdin: bool = True, **kw: Any
) -> tuple[bytes, bool | None]:
    """Read one bounded regular file or piped stdin ('-') and report privacy."""
    if str(path) == "-":
        if not allow_stdin:
            m = "Standard input '-' is not supported for this input; use a saved file path."
            raise ValidationError(m)
        return read_stdin_bytes(max_bytes=kw.get("max_bytes", MAX_RECORD_BYTES)), None
    return read_record_bytes_with_privacy(path, **kw)


def read_record_or_stdin_bytes(path: str | Path, **kw: Any) -> bytes:
    """Read one bounded regular file or piped stdin ('-')."""
    return read_record_or_stdin_bytes_with_privacy(path, **kw)[0]


def enforce_private_if_secret_bearing(
    value: Any, path: str | Path | None = None, is_private: bool | None = None
) -> None:
    """Reject non-private input files when secrets are detected."""
    if is_private is None or is_private or not object_contains_secrets(value):
        return
    pt = str(path) if path is not None else "<path>"
    cmd = f"chmod 600 {pt}"
    m = f"Secret-bearing input file must use private permissions (0600); run '{cmd}' before retrying."
    d = {"path": pt, "suggested_commands": [cmd]}
    raise _verr(m, d, "verification_record_not_private")


def _chk_meta(i: os.stat_result, role: str, exp: Any = None) -> tuple[int, int]:
    ok = stat.S_ISREG(i.st_mode) and i.st_nlink == 1 and i.st_uid == os.getuid()
    if not ok or (i.st_mode & 0o077) != 0:
        raise OSError(f"unexpected {role} file metadata")
    ident = (i.st_dev, i.st_ino)
    if exp is not None and ident != exp:
        raise OSError(f"{role} file changed before atomic replace")
    return ident


def _ensure_parent(
    p: Path, create: bool, lbl: str, kw: Mapping[str, Any], det: Any
) -> None:
    un_r = kw.get("unavailable_reason", "destination_unavailable")
    us_r = kw.get("unsafe_reason", "destination_unsafe")
    mk_err = f"Cannot create directory for {lbl}; choose a writable path."
    if create and not os.path.lexists(p):
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise _verr(mk_err, det, un_r) from exc
    try:
        info = os.lstat(p)
        if stat.S_ISLNK(info.st_mode):
            if info.st_uid != 0:
                m = f"{lbl} parent directory cannot be a user-owned symbolic link."
                raise _verr(m, det, us_r)
            info = os.stat(p)
    except ValidationError:
        raise
    except OSError as exc:
        m = f"Cannot inspect directory for {lbl}; choose a writable path."
        raise _verr(m, det, un_r) from exc
    if not stat.S_ISDIR(info.st_mode):
        raise _verr(mk_err, det, un_r)


def _stage_temp(dest: Path, mode: str, enc: str | None) -> tuple[str, Any, Any]:
    tfd, tp = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    try:
        os.fchmod(tfd, 0o600)
        tid = _chk_meta(os.fstat(tfd), "temporary")
        st = os.fdopen(tfd, mode) if enc is None else os.fdopen(tfd, mode, encoding=enc)
        return tp, tid, st
    except BaseException:
        for fn, arg in ((os.close, tfd), (os.unlink, tp)):
            with suppress(OSError):
                fn(arg)
        raise


def _commit(st: Any, tp: str, tid: Any, dest: Path, did: Any, close: bool) -> None:
    st.flush()
    os.fsync(st.fileno())
    if close and not st.closed:
        st.close()
    if did is not None:
        _chk_meta(os.lstat(dest), "destination", did)
    _chk_meta(os.lstat(tp), "temporary", tid)
    os.replace(tp, dest)


@dataclass(slots=True)
class PrivateFileReservation:
    """Handle for an exclusively reserved 0600 file and its staging temporary file."""

    dest: Path
    stream: Any
    temp_path: str
    _dest_id: tuple[int, int]
    _tmp_id: tuple[int, int]
    replaced: bool = False

    def commit(self, *, close_stream: bool = True) -> None:
        """Flush, fsync, verify destination and temp inodes, and replace."""
        s = self
        _commit(s.stream, s.temp_path, s._tmp_id, s.dest, s._dest_id, close_stream)
        self.replaced = True


@contextmanager
def reserve_private_file(
    path: str | Path, *, mode: str = "wb", encoding: str | None = None, **kw: Any
) -> Iterator[PrivateFileReservation]:
    """Reserve a private 0600 regular file exclusively and stage atomic replacement."""
    lbl = kw.get("label", "output file")
    ex_r = kw.get("exists_reason", "destination_exists")
    un_r = kw.get("unavailable_reason", "destination_unavailable")
    inv = kw.get("invalid_path_reason", "invalid_output_path")
    bad_r, extra = (un_r if inv is None else inv), dict(kw.get("error_details") or {})
    raw_p = str(path) if isinstance(path, (str, Path)) else ""
    st = raw_p.strip()
    if not st or (kw.get("reject_stdio", True) and st == "-"):
        tl = (
            "must name a local file path, not stdout."
            if st == "-"
            else "cannot be empty."
        )
        raise _verr(f"{lbl} {tl}", extra, bad_r)
    if any(c in raw_p for c in "\n\r\x00"):
        raise _verr(f"{lbl} destination must be a single-line file path.", extra, bad_r)
    dest = Path(st).expanduser()
    pd = {**extra, "path": str(dest)}
    ex_m = f"{lbl} destination already exists; choose a new path."
    if dest.exists() or os.path.lexists(dest):
        raise _verr(ex_m, pd, ex_r)
    _ensure_parent(dest.parent, kw.get("create_parents", True), lbl, kw, pd)
    created, dfd, did, tp, ts = False, None, None, None, None
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        dfd = os.open(dest, flags, 0o600)
        created, did = True, _chk_meta(os.fstat(dfd), "destination")
        os.close(dfd)
        dfd = None
        tp, tid, ts = _stage_temp(dest, mode, encoding)
        res = PrivateFileReservation(dest, ts, tp, did, tid)
    except OSError as exc:
        if dfd is not None:
            with suppress(OSError):
                os.close(dfd)
        if created:
            with suppress(OSError):
                _chk_meta(os.lstat(dest), "destination", did)
                os.unlink(dest)
        if isinstance(exc, FileExistsError):
            raise _verr(ex_m, pd, ex_r) from exc
        m = f"Cannot create {lbl} file; choose a writable path."
        raise _verr(m, pd, un_r) from exc
    try:
        yield res
    finally:
        if ts is not None and not ts.closed:
            with suppress(OSError):
                ts.close()
        if not res.replaced:
            if tp is not None:
                with suppress(OSError):
                    os.unlink(tp)
            if created and kw.get("unlink_dest_on_abort", True):
                with suppress(OSError):
                    _chk_meta(os.lstat(dest), "destination", did)
                    os.unlink(dest)


def write_private_file_atomic(
    path: str | Path, content: str | bytes, *, encoding: str = "utf-8", **kw: Any
) -> Path:
    """Create a new private 0600 file atomically without overwriting existing paths."""
    is_b = isinstance(content, (bytes, bytearray))
    m, enc = ("wb", None) if is_b else ("w", encoding)
    with reserve_private_file(path, mode=m, encoding=enc, **kw) as res:
        res.stream.write(bytes(content) if is_b else content)
        try:
            res.commit()
        except OSError as exc:
            lbl = kw.get("label", "output file")
            un_r = kw.get("unavailable_reason", "destination_unavailable")
            det = {**dict(kw.get("error_details") or {}), "path": str(res.dest)}
            raise _verr(f"Unable to finish writing {lbl}.", det, un_r) from exc
        return res.dest


def overwrite_private_file_atomic(
    path: str | Path, content: str | bytes, *, encoding: str = "utf-8", **kw: Any
) -> Path:
    """Atomically write or replace a private 0600 file via a staged temp file."""
    dest, lbl = Path(path).expanduser(), kw.get("label", "output file")
    un_r = kw.get("unavailable_reason", "destination_unavailable")
    pd = {**dict(kw.get("error_details") or {}), "path": str(dest)}
    _ensure_parent(dest.parent, False, lbl, kw, pd)
    tp = None
    try:
        is_b = isinstance(content, (bytes, bytearray))
        m, enc = ("wb", None) if is_b else ("w", encoding)
        tp, tid, st = _stage_temp(dest, m, enc)
        with st:
            st.write(bytes(content) if is_b else content)
            _commit(st, tp, tid, dest, None, False)
        tp = None
        if kw.get("sync_parent", False):
            try:
                dfd = os.open(dest.parent, os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.EPERM):
                    raise
    except OSError as exc:
        raise _verr(f"Unable to finish writing {lbl}.", pd, un_r) from exc
    finally:
        if tp is not None:
            with suppress(OSError):
                os.unlink(tp)
    return dest
