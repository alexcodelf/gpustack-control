"""Private CLI result files, plan/receipt handoff, and locked rollout records."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import stat
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..core import control_input as _ci
from ..core import errors as _er
from ..core import file_input as _fi
from ..core.file_input import MAX_RECORD_BYTES, read_record_bytes
from ..core.value_utils import strict_json_loads
from ..deploy.planner.contracts import compute_plan_hash, extract_plan_document
from ..output import render_error
from ..output.follow_up import attach_follow_up

D, S, B, P = dict[str, Any], str | None, bool, str | Path
_G1 = "identity configuration_revision source_plan_id source_plan_hash changed_fields replicas old_instances affected_targets strategy max_unavailable downtime_possible downtime_ack_required created_at expires_at"
_G2 = "version spec spec_hash record_hash phase deletions replacements last_error"
_G3 = "pending intent accepted gone rejected"
_G4 = "exists_reason unavailable_reason unsafe_reason invalid_path_reason"
_SP_K, _REC_K = frozenset(_G1.split()), frozenset(_G2.split())
_DEL_S, _PV_K = frozenset(_G3.split()), tuple(_G4.split())
_HEX64, _SNAP = re.compile(r"[0-9a-f]{64}"), re.compile(r"snapshot-[0-9a-f]{32}")
_M_SV = "The command result could not be saved; preserve the returned evidence before any further operation."
_RF_KW = dict.fromkeys(_PV_K, "result_file_unavailable")
_RF_KW |= {"mode": "w", "encoding": "utf-8", "label": "private result"}
_RF_KW |= {"reject_stdio": True, "unlink_dest_on_abort": False}
_ERR = "Rollout record is invalid or unavailable."
_REC_EX = (KeyError, TypeError, ValueError, AttributeError, _er.UserActionRequiredError)


def _ve(msg: str, rsn: S = None) -> _er.ValidationError:
    return _er.ValidationError(msg, details={"reason": rsn} if rsn else None)


def _re(rsn: str) -> _er.ValidationError:
    return _ve(_ERR, rsn)


def _req(ok: bool) -> None:
    if not ok:
        raise ValueError


def _ints(d: Any, *ks: str) -> bool:
    return isinstance(d, dict) and all(type(d.get(k)) is int for k in ks)


def _hex(d: dict, k: str, p: re.Pattern[str]) -> bool:
    return isinstance(v := d.get(k), str) and p.fullmatch(v) is not None


def _abs(p: P) -> Path:
    return Path(p).expanduser().absolute()


@dataclass
class _ResultFile:
    stream: Any
    path: str
    temp_path: S = None
    replaced: B = False
    evidence: dict = field(default_factory=dict)
    warnings: list[dict] = field(default_factory=list)
    _reservation: _fi.PrivateFileReservation | None = field(default=None, repr=False)

    def failure(self, reason: str) -> _er.CLIError:
        d = {"reason": reason, "report_available": bool(self.evidence)}
        d["result_file"] = self.path
        kw = dict(details=d, data=self.evidence, warnings=self.warnings)
        return _er.CLIError(code="result_file_write_failed", message=_M_SV, **kw)

    def close(self) -> None:
        try:
            self.stream.close()
        except OSError as exc:
            raise self.failure("result_file_close_failed") from exc
        finally:
            if self.temp_path and not self.replaced:
                with suppress(OSError):
                    os.unlink(self.temp_path)


def _read_json_dict(fn, path, msg, rsn, nmsg, nrsn, **kw):
    try:
        val = strict_json_loads(fn(path, **kw))
    except (OSError, UnicodeError, ValueError, RecursionError, TypeError) as exc:
        det: dict[str, Any] = {"path": str(path), "cause": type(exc).__name__}
        if rsn:
            det["reason"] = rsn
        raise _er.ValidationError(msg, details=det) from None
    if not isinstance(val, dict):
        det_t: dict[str, Any] = {"path": str(path)}
        if nrsn:
            det_t["reason"] = nrsn
        raise _er.ValidationError(nmsg, details=det_t)
    return val


def load_verification_record(
    path, *, require_private=False, max_bytes=MAX_RECORD_BYTES
):
    """Read one bounded local artifact; stdin is reserved for restricted keys."""
    if path == "-":
        m = "Use a saved plan and receipt file; stdin is reserved for the inference key."
        raise _er.ValidationError(m)
    kw = {"require_private": require_private, "max_bytes": max_bytes}
    args = (read_record_bytes, path, "Unable to read the verification record.")
    em = "Verification records must be JSON objects."
    return _read_json_dict(*args, "restore_record_invalid", em, None, **kw)


def load_user_json_record(path: str, **o) -> D:
    """Read one bounded JSON object from a local file or piped stdin ('-')."""
    as_, rp = o.get("allow_stdin", True), o.get("require_private", True)
    rsn = o.get("reason", "restore_record_invalid")
    msg = o.get("message", "Unable to read the JSON record.")
    if path == "-" and not as_:
        s0 = "Standard input '-' is not supported for this input;"
        raise _ve(f"{s0} use a saved file path.", rsn)
    kw = {"allow_stdin": as_, "require_private": rp}
    kw["max_bytes"] = o.get("max_bytes", MAX_RECORD_BYTES)
    args = (_fi.read_record_or_stdin_bytes, path, msg, rsn)
    return _read_json_dict(*args, "JSON input must be a JSON object.", rsn, **kw)


def extract_apply_receipt(record: dict) -> dict:
    """Unwrap an apply receipt envelope or return a bare receipt object."""
    if "ok" not in record:
        return record
    ok, data = record.get("ok"), record.get("data")
    if isinstance(data, dict) and (
        ok is True
        or (
            ok is False
            and data.get("write_performed") is True
            and data.get("request_outcome") == "succeeded"
            and isinstance(data.get("plan_id"), str)
            and isinstance(data.get("plan_hash"), str)
        )
    ):
        return data
    m = "A successful apply receipt is required."
    raise _ve(m, "restore_receipt_incomplete")


def load_plan_and_receipt(plan_file, receipt_file, *, linked_receipt_file=None):
    """Read private inputs in order; callers still verify their association."""
    _ci.validate_apply_evidence(plan_file, receipt_file, linked_receipt_file)
    rcpt = None
    if linked_receipt_file:
        doc = load_verification_record(linked_receipt_file, require_private=True)
        rcpt = extract_apply_receipt(doc)
        if rcpt.get("request_outcome") != "succeeded":
            m = "An unknown or failed write cannot supply follow-up evidence."
            raise _ve(m, "apply_receipt_not_succeeded")
        pf = rcpt.get("source_plan_file")
        if not isinstance(pf, str) or not Path(pf).is_absolute():
            m = "This receipt has no absolute source plan reference; use --plan-file with --apply-result-file."
            raise _ve(m, "receipt_plan_reference_missing")
        plan_file = pf
    plan_raw = load_verification_record(plan_file, require_private=True)
    plan = extract_plan_document(plan_raw)
    if rcpt is None:
        doc = load_verification_record(receipt_file, require_private=True)
        return plan, extract_apply_receipt(doc)
    h = plan.get("plan_hash")
    bad = h != compute_plan_hash(plan) or h != rcpt.get("plan_hash")
    if bad or plan.get("plan_id") != rcpt.get("plan_id"):
        m = "The source plan no longer matches this apply receipt."
        raise _ve(m, "receipt_plan_mismatch")
    return plan, rcpt


@contextmanager
def reserve_result_file(path: S, *, create_parents: B = True):
    """Reserve a private new file before effects; callers choose document format."""
    if path is None:
        yield None
        return
    with _fi.reserve_private_file(path, create_parents=create_parents, **_RF_KW) as res:
        dest = str(res.dest.absolute())
        rf = _ResultFile(res.stream, dest, res.temp_path, _reservation=res)
        try:
            yield rf
        except BaseException as exc:
            try:
                rf.close()
            except _er.CLIError as se:
                if isinstance(exc, _er.CLIError):
                    exc.details.setdefault("result_file_error", se.details)
            raise
        rf.close()


@contextmanager
def private_result_file(path: S):
    """Reserve destination before effects and retain the operation's error envelope."""
    with reserve_result_file(path) as rf:
        try:
            yield rf
        except _er.CLIError as exc:
            try:
                write_operation_result(rf, render_error(exc))
            except _er.CLIError as se:
                exc.details["result_file_error"] = se.details
            raise


def write_operation_result(result_file: _ResultFile | None, payload: dict) -> None:
    """Write a command envelope to a reserved private result file."""
    if result_file is not None:
        payload.setdefault("meta", {}).setdefault("result_file", result_file.path)
        payload["meta"] = attach_follow_up(payload)["meta"]
    ev, wn = payload.get("data", {}), payload.get("warnings", [])
    write_result_document(result_file, payload, evidence=ev, warnings=wn)


def write_result_document(result_file, document, *, evidence, warnings=None):
    """Persist an envelope or report atomically, retaining evidence on failure."""
    if result_file is None:
        return
    result_file.evidence, result_file.warnings = evidence, warnings or []
    r = "result_file_write_failed"
    try:
        txt = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
        has_tmp = result_file._reservation or result_file.temp_path
        if not result_file.replaced and has_tmp:
            st = result_file.stream
            st.seek(0)
            st.write(txt)
            st.truncate()
            if result_file._reservation is not None:
                result_file._reservation.commit(close_stream=False)
            else:
                st.flush()
                os.fsync(st.fileno())
                os.replace(result_file.temp_path, result_file.path)
            result_file.replaced = True
        else:
            kw = dict(label="private result", unavailable_reason=r, unsafe_reason=r)
            _fi.overwrite_private_file_atomic(result_file.path, txt, **kw)
    except (OSError, ValueError, TypeError, _er.ValidationError) as exc:
        raise result_file.failure(r) from exc


def _digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _gen(i, mid):
    ts = datetime.fromisoformat(i["created_at"].replace("Z", "+00:00"))
    _req(_ints(i, "id", "model_id", "worker_id", "restart_count"))
    _req(i["model_id"] == mid and min(i["id"], i["worker_id"]) > 0)
    _req(i["restart_count"] >= 0 and ts.tzinfo is not None)
    return i["id"]


def validate_record(record: Any) -> None:
    """Validate structure, digests, and generation invariants of a rollout journal."""
    try:
        r = record
        _req(isinstance(r, dict) and set(r) == _REC_K)
        ver, err, p = r["version"], r["last_error"], r["spec"]
        _req(type(ver) is int and ver in {1, 2} and isinstance(p, dict))
        _req(err is None or (isinstance(err, str) and len(err) <= 1024))
        _req(set(p) == (_SP_K | ({"purpose", "recovery"} if ver == 2 else set())))
        sph, ident = p["source_plan_hash"], p["identity"]
        dels, reps, rc = r["deletions"], r["replacements"], p.get("recovery")
        t0 = datetime.fromisoformat(p["created_at"])
        t1 = datetime.fromisoformat(p["expires_at"])
        tgts, old, cf = p["affected_targets"], p["old_instances"], p["changed_fields"]
        hx = _hex
        if ver == 2:
            _req((purp := p["purpose"]) in {"update", "recovery"})
            if purp == "update":
                _req(rc is None)
            else:
                ss = {"snapshot_id", "snapshot_hash"}
                _req(isinstance(rc, dict) and set(rc) == ss)
                _req(hx(rc, "snapshot_id", _SNAP) and hx(rc, "snapshot_hash", _HEX64))
                _req(p["downtime_ack_required"] is True)
        _req(hx(p, "source_plan_hash", _HEX64) and p["strategy"] == "serial")
        spid_ok = p["source_plan_id"] == f"plan-{sph[:12]}"
        _req(spid_ok and _ints(p, "max_unavailable", "replicas"))
        dack = p["downtime_ack_required"]
        _req(p["max_unavailable"] == 1 and p["downtime_possible"] is True)
        _req(type(dack) is bool and t0.tzinfo is not None and t1.tzinfo is not None)
        _req(0 < (t1 - t0).total_seconds() <= 86400)
        cr = p["configuration_revision"]
        _req(_ints(cr, "version") and cr["version"] in {1, 2, 3})
        cfg, mf = cr.get("configuration"), cr.get("missing_fields")
        mfr = cr.get("missing_field_reasons")
        _req(isinstance(cfg, dict) and isinstance(mf, list) and isinstance(mfr, dict))
        _req(all(isinstance(f, str) for f in [*mf, *cfg]))
        _req(cr.get("hash") == _digest(cfg))
        _req(all(mfr.get(f) == "preserved_current" for f in mf))
        mid = ident["model_id"]
        ids, rids = [_gen(i, mid) for i in old], [_gen(i, mid) for i in reps]
        _req(_ints(ident, "model_id", "route_id", "cluster_id"))
        _req(isinstance(cf, list) and all(isinstance(k, str) for k in cf))
        _req(isinstance(tgts, list) and bool(tgts))
        for t in tgts:
            _req(_ints(t, "id", "model_id", "route_id") and t["model_id"] == mid)
        _req(isinstance(dels, dict) and isinstance(reps, list))
        _req(isinstance(old, list) and 1 <= len(old) <= 256)
        wo_h = {k: v for k, v in r.items() if k != "record_hash"}
        _req(r["spec_hash"] == _digest(p) and r["record_hash"] == _digest(wo_h))
        _req(len(set(ids)) == len(ids) and p["replicas"] == len(ids))
        _req(set(dels) == {str(i) for i in ids})
        ph, dv = r["phase"], dels.values()
        _req(all(v in _DEL_S for v in dv) and ph in {"planned", "running", "complete"})
        _req(len(rids) == sum(v == "gone" for v in dv))
        _req(sum(v in {"intent", "accepted", "rejected"} for v in dv) <= 1)
        _req(ph != "planned" or set(dv) == {"pending"})
        _req(len(set(rids)) == len(rids) and not any(x in ids for x in rids))
        _req(ph != "complete" or (set(dv) == {"gone"} and len(rids) == p["replicas"]))
    except _REC_EX:
        raise _re("rollout_record_invalid") from None


def observation_only(record: D) -> bool:
    """Return True when a validated journal has no pending deletions."""
    return "pending" not in record["deletions"].values()


def _write_rollout(path: P, rec: D, *, create: B) -> D:
    rec["record_hash"] = _digest({k: v for k, v in rec.items() if k != "record_hash"})
    validate_record(rec)
    r = "rollout_record_create_failed" if create else "rollout_record_write_failed"
    try:
        wp, ow = _fi.write_private_file_atomic, _fi.overwrite_private_file_atomic
        ow_kw = {"unavailable_reason": r, "unsafe_reason": r, "sync_parent": True}
        kw = dict.fromkeys(_PV_K, r) if create else ow_kw
        txt = json.dumps(rec, sort_keys=True, allow_nan=False)
        (wp if create else ow)(_abs(path), txt, label="rollout record", **kw)
    except (OSError, _er.ValidationError, ValueError, TypeError):
        raise _re(r) from None
    return rec


def create_rollout_record(path: str, spec: D) -> D:
    """Create and atomically write a new private rollout journal."""
    dels = {str(i["id"]): "pending" for i in spec["old_instances"]}
    ver = 2 if "purpose" in spec else 1
    rec = {"version": ver, "spec": spec, "spec_hash": _digest(spec), "phase": "planned"}
    rec |= {"deletions": dels, "replacements": [], "last_error": None}
    return _write_rollout(path, rec, create=True)


def _priv(m):
    reg = stat.S_ISREG(m.st_mode) and (m.st_mode & 0o077) == 0
    return reg and m.st_uid == os.getuid() and m.st_nlink == 1


def _read_rollout(path):
    p_str = str(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as st:
            st_m = os.fstat(st.fileno())
            if not _priv(st_m):
                cmd = f"chmod 600 {shlex.quote(p_str)}"
                raise _er.ValidationError(
                    f"{_ERR} File {p_str} must have 0600 permissions; run '{cmd}'.",
                    details={
                        "reason": "rollout_record_not_private",
                        "path": p_str,
                        "mode": oct(stat.S_IMODE(st_m.st_mode)),
                        "suggested_commands": [cmd],
                    },
                )
            raw = st.read(2_000_001)
        _req(len(raw) <= 2_000_000)
        rec = json.loads(raw)
    except (OSError, ValueError, RecursionError) as exc:
        raise _er.ValidationError(
            f"{_ERR} ({p_str})",
            details={
                "reason": "rollout_record_read_failed",
                "path": p_str,
                "os_error": type(exc).__name__,
            },
        ) from None
    validate_record(rec)
    return rec


def load_rollout_record(path: str) -> D:
    """Inspect validated local rollout state; execution rereads it under the lock."""
    return _read_rollout(_abs(path))


def save_rollout_record(path: P, record: D) -> D:
    """Seal, validate, and atomically overwrite a private rollout journal."""
    return _write_rollout(path, record, create=False)


class RolloutStore:
    """Locked rollout journal wrapper supporting atomic saves."""

    def __init__(self, path: Path, record: D):
        self.path, self.record = path, record

    def save(self) -> None:
        save_rollout_record(self.path, self.record)


@contextmanager
def locked_rollout(path: str):
    """Acquire an exclusive non-blocking lock on the rollout journal."""
    dest, fd = _abs(path), None
    try:
        try:
            import fcntl

            flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
            fd = os.open(f"{dest}.lock", flags, 0o600)
            if not _priv(os.fstat(fd)):
                raise _re("rollout_lock_not_private")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            store = RolloutStore(dest, _read_rollout(dest))
        except ImportError:
            raise _re("rollout_lock_unsupported") from None
        except BlockingIOError:
            m, d = "Another process owns this rollout.", {"reason": "rollout_busy"}
            raise _er.UserActionRequiredError(m, details=d) from None
        except OSError:
            raise _re("rollout_record_io_failed") from None
        yield store
    finally:
        if fd is not None:
            with suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with suppress(OSError):
                os.close(fd)
