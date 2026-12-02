"""Private, locked, write-ahead records for one fixed instance replacement set."""

from __future__ import annotations

import json
import os
import re
import stat
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from ..core.errors import UserActionRequiredError, ValidationError
from ..core.file_input import overwrite_private_file_atomic, write_private_file_atomic
from ..models.configuration_identity import (
    compare_configuration_revisions,
    configuration_digest,
)


def _error(reason: str) -> ValidationError:
    return ValidationError(
        "Rollout record is invalid or unavailable.", details={"reason": reason}
    )


def validate_record(record: Any) -> None:
    try:
        if (
            not isinstance(record, dict)
            or type(record.get("version")) is not int
            or record["version"] not in {1, 2}
        ):
            raise ValueError
        if set(record) != {
            "version",
            "spec",
            "spec_hash",
            "record_hash",
            "phase",
            "deletions",
            "replacements",
            "last_error",
        }:
            raise ValueError
        if record["last_error"] is not None and (
            not isinstance(record["last_error"], str)
            or len(record["last_error"]) > 1024
        ):
            raise ValueError
        spec = record["spec"]
        required_spec = {
            "identity",
            "configuration_revision",
            "source_plan_id",
            "source_plan_hash",
            "changed_fields",
            "replicas",
            "old_instances",
            "affected_targets",
            "strategy",
            "max_unavailable",
            "downtime_possible",
            "downtime_ack_required",
            "created_at",
            "expires_at",
        }
        if record["version"] == 2:
            required_spec |= {"purpose", "recovery"}
        if not isinstance(spec, dict) or set(spec) != required_spec:
            raise ValueError
        if record["version"] == 2:
            if spec["purpose"] not in {"update", "recovery"}:
                raise ValueError
            if spec["purpose"] == "update":
                if spec["recovery"] is not None:
                    raise ValueError
            else:
                recovery = spec["recovery"]
                if (
                    not isinstance(recovery, dict)
                    or set(recovery) != {"snapshot_id", "snapshot_hash"}
                    or not isinstance(recovery["snapshot_id"], str)
                    or re.fullmatch(r"snapshot-[0-9a-f]{32}", recovery["snapshot_id"])
                    is None
                    or not isinstance(recovery["snapshot_hash"], str)
                    or re.fullmatch(r"[0-9a-f]{64}", recovery["snapshot_hash"]) is None
                    or spec["downtime_ack_required"] is not True
                ):
                    raise ValueError
        if (
            not isinstance(spec["source_plan_hash"], str)
            or re.fullmatch(r"[0-9a-f]{64}", spec["source_plan_hash"]) is None
            or spec["source_plan_id"] != "plan-" + spec["source_plan_hash"][:12]
            or spec["strategy"] != "serial"
            or type(spec["max_unavailable"]) is not int
            or spec["max_unavailable"] != 1
            or spec["downtime_possible"] is not True
            or type(spec["downtime_ack_required"]) is not bool
        ):
            raise ValueError
        created, expires = (
            datetime.fromisoformat(spec[k]) for k in ("created_at", "expires_at")
        )
        if (
            created.tzinfo is None
            or expires.tzinfo is None
            or not 0 < (expires - created).total_seconds() <= 3600
        ):
            raise ValueError
        if (
            compare_configuration_revisions(
                spec["configuration_revision"], spec["configuration_revision"]
            )["status"]
            != "matched"
        ):
            raise ValueError
        if not isinstance(spec["identity"], dict) or any(
            type(spec["identity"].get(k)) is not int
            for k in ("model_id", "route_id", "cluster_id")
        ):
            raise ValueError
        if (
            not isinstance(spec["changed_fields"], list)
            or any(not isinstance(k, str) for k in spec["changed_fields"])
            or not isinstance(spec["affected_targets"], list)
            or not spec["affected_targets"]
            or not isinstance(record["deletions"], dict)
            or not isinstance(record["replacements"], list)
        ):
            raise ValueError
        for target in spec["affected_targets"]:
            if (
                not isinstance(target, dict)
                or any(
                    type(target.get(k)) is not int
                    for k in ("id", "model_id", "route_id")
                )
                or target["model_id"] != spec["identity"]["model_id"]
            ):
                raise ValueError
        if record["spec_hash"] != configuration_digest(spec):
            raise ValueError
        if record["record_hash"] != configuration_digest(
            {k: v for k, v in record.items() if k != "record_hash"}
        ):
            raise ValueError
        if (
            not isinstance(spec["old_instances"], list)
            or not 1 <= len(spec["old_instances"]) <= 32
        ):
            raise ValueError
        from .runtime_configuration import instance_generation

        generations = [instance_generation(item) for item in spec["old_instances"]]
        ids = [item["id"] for item in generations]
        if (
            len(set(ids)) != len(ids)
            or type(spec["replicas"]) is not int
            or spec["replicas"] != len(ids)
        ):
            raise ValueError
        if any(
            item["model_id"] != spec["identity"]["model_id"] for item in generations
        ):
            raise ValueError
        if set(record["deletions"]) != {str(i) for i in ids}:
            raise ValueError
        if any(
            value not in {"pending", "intent", "accepted", "gone", "rejected"}
            for value in record["deletions"].values()
        ):
            raise ValueError
        if record["phase"] not in {"planned", "running", "complete"}:
            raise ValueError
        replacements = [instance_generation(i) for i in record["replacements"]]
        if (
            any(i["model_id"] != spec["identity"]["model_id"] for i in replacements)
            or len(replacements)
            != sum(v == "gone" for v in record["deletions"].values())
            or sum(
                v in {"intent", "accepted", "rejected"}
                for v in record["deletions"].values()
            )
            > 1
            or (
                record["phase"] == "planned"
                and set(record["deletions"].values()) != {"pending"}
            )
        ):
            raise ValueError
        if len({i["id"] for i in replacements}) != len(replacements) or any(
            i["id"] in ids for i in replacements
        ):
            raise ValueError
        if record["phase"] == "complete" and (
            set(record["deletions"].values()) != {"gone"}
            or len(replacements) != spec["replicas"]
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError, AttributeError, UserActionRequiredError):
        raise _error("rollout_record_invalid") from None


def observation_only(record: dict[str, Any]) -> bool:
    """A validated journal with no pending deletion cannot schedule a new mutation."""
    return "pending" not in record["deletions"].values()


def _seal(record: dict[str, Any]) -> dict[str, Any]:
    record["record_hash"] = configuration_digest(
        {k: v for k, v in record.items() if k != "record_hash"}
    )
    return record


def create_rollout_record(path: str, spec: dict[str, Any]) -> dict[str, Any]:
    record = _seal(
        {
            "version": 2 if "purpose" in spec else 1,
            "spec": spec,
            "spec_hash": configuration_digest(spec),
            "phase": "planned",
            "deletions": {str(i["id"]): "pending" for i in spec["old_instances"]},
            "replacements": [],
            "last_error": None,
        }
    )
    validate_record(record)
    destination = Path(path).expanduser().absolute()
    try:
        serialized = json.dumps(record, sort_keys=True, allow_nan=False)
        write_private_file_atomic(
            destination,
            serialized,
            label="rollout record",
            exists_reason="rollout_record_create_failed",
            unavailable_reason="rollout_record_create_failed",
            unsafe_reason="rollout_record_create_failed",
            invalid_path_reason="rollout_record_create_failed",
        )
    except (OSError, ValidationError, ValueError, TypeError):
        raise _error("rollout_record_create_failed") from None
    return record


def _read(path: Path) -> dict[str, Any]:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            metadata = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_mode & 0o077
                or metadata.st_uid != os.getuid()
                or metadata.st_nlink != 1
            ):
                raise _error("rollout_record_not_private")
            raw = stream.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError
        record = json.loads(raw)
    except (OSError, ValueError, RecursionError):
        raise _error("rollout_record_read_failed") from None
    validate_record(record)
    return record


def load_rollout_record(path: str) -> dict[str, Any]:
    """Inspect validated local policy; execution rereads it under the journal lock."""
    return _read(Path(path).expanduser().absolute())


class RolloutStore:
    def __init__(self, path: Path, record: dict[str, Any]):
        self.path = path
        self.record = record

    def save(self) -> None:
        _seal(self.record)
        validate_record(self.record)
        try:
            serialized = json.dumps(self.record, sort_keys=True, allow_nan=False)
            overwrite_private_file_atomic(
                self.path,
                serialized,
                label="rollout record",
                unavailable_reason="rollout_record_write_failed",
                unsafe_reason="rollout_record_write_failed",
                sync_parent=True,
            )
        except (OSError, ValidationError, ValueError, TypeError):
            raise _error("rollout_record_write_failed") from None


@contextmanager
def locked_rollout(path: str):
    try:
        from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
    except ImportError:
        raise _error("rollout_lock_unsupported") from None
    destination = Path(path).expanduser().absolute()
    fd = None
    try:
        try:
            fd = os.open(
                str(destination) + ".lock",
                os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK,
                0o600,
            )
            metadata = os.fstat(fd)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_mode & 0o077
                or metadata.st_uid != os.getuid()
                or metadata.st_nlink != 1
            ):
                raise _error("rollout_lock_not_private")
            try:
                flock(fd, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                raise UserActionRequiredError(
                    "Another process owns this rollout.",
                    details={"reason": "rollout_busy"},
                ) from None
            store = RolloutStore(destination, _read(destination))
        except OSError:
            raise _error("rollout_record_io_failed") from None
        yield store
    finally:
        if fd is not None:
            with suppress(OSError):
                flock(fd, LOCK_UN)
            with suppress(OSError):
                os.close(fd)
