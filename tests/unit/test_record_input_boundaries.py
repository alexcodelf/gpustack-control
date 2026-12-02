"""Malformed local inputs must finish before any GPUStack operation can begin."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from tests.unit.cli_runtime_support import http_cli
from tests.unit.rollout_support import Service

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "command", ["rollout status", "runtime verify", "restore-verify", "runtime observe"]
)
def test_fifo_record_is_rejected_without_waiting_for_a_writer(tmp_path, command):
    fifo = tmp_path / "record.json"
    os.mkfifo(fifo, 0o600)
    if command == "rollout status":
        args = ["--rollout-file", str(fifo)]
    elif command == "runtime observe":
        args = ["--snapshot-file", str(fifo), "--timeout", "0.1"]
    else:
        args = ["--plan-file", str(fifo), "--apply-result-file", str(fifo)]
    with http_cli(tmp_path) as (service, _, environment):
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "gpustack_ctl",
                    "models",
                    *command.split(),
                    *args,
                    "--output",
                    "json",
                ],
                env=environment,
                capture_output=True,
                text=True,
                timeout=3,
            )
        except subprocess.TimeoutExpired:
            pytest.fail("Local record opening waited for a FIFO writer")
        assert result.returncode == 2, result.stdout + result.stderr
        payload = json.loads(result.stdout)
        assert payload["ok"] is False
        assert payload["errors"][0]["code"] == "validation_error"
        assert not service.calls


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing", "restore_record_invalid"),
        ("invalid_json", "restore_record_invalid"),
        ("invalid_encoding", "restore_record_invalid"),
        ("oversized", "restore_record_invalid"),
        ("array", None),
        ("public_mode", "verification_record_not_private"),
        ("symlink", "restore_record_invalid"),
        ("hardlink", "verification_record_not_private"),
    ],
)
def test_runtime_observe_rejects_local_record_before_server_access(
    tmp_path, fault, reason
):
    path = tmp_path / "record.json"
    path.write_text("{}", encoding="utf-8")
    path.chmod(0o600)
    if fault == "missing":
        path.unlink()
    elif fault == "invalid_json":
        path.write_text("{")
    elif fault == "invalid_encoding":
        path.write_bytes(b"\xff")
    elif fault == "oversized":
        path.write_bytes(b" " * 8_000_001)
    elif fault == "array":
        path.write_text("[]")
    elif fault == "public_mode":
        path.chmod(0o644)
    elif fault == "symlink":
        source = path
        path = tmp_path / "link.json"
        path.symlink_to(source)
    elif fault == "hardlink":
        os.link(path, tmp_path / "other.json")

    with http_cli(tmp_path) as (service, cli, _):
        result = cli(
            "models", "runtime", "observe", "--snapshot-file", path, expected=2
        )
        assert result["errors"][0]["code"] == "validation_error"
        assert result["errors"][0]["details"].get("reason") == reason
        assert result["data"] == {}
        assert service.wire_calls == []


def test_hardlinked_rollout_lock_is_rejected_before_server_access(tmp_path):
    service = Service()
    _, _, journal = service.prepare(tmp_path)
    lock = tmp_path / "original.lock"
    lock.write_text("")
    lock.chmod(0o600)
    os.link(lock, str(journal) + ".lock")
    from tests.unit.recovery_workflow_support import invoke

    service.calls.clear()
    code, payload, _ = invoke(
        service.client,
        [
            "models",
            "rollout",
            "apply",
            "--rollout-file",
            str(journal),
            "--confirm",
            "--allow-downtime",
            "--api-key-stdin",
        ],
        key="scoped-test",
    )
    assert code == 2, payload
    assert payload["errors"][0]["details"]["reason"] == "rollout_lock_not_private"
    assert not service.calls


def test_load_user_json_record_supports_stdin_while_verification_stays_strict(
    tmp_path, monkeypatch
):
    import io

    from gpustack_ctl.core.errors import ValidationError
    from gpustack_ctl.runtime.operation_records import (
        load_user_json_record,
        load_verification_record,
    )

    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b'{"replicas": 2}')))
    assert load_user_json_record("-") == {"replicas": 2}

    with pytest.raises(ValidationError):
        load_user_json_record("-", allow_stdin=False)

    with pytest.raises(ValidationError):
        load_verification_record("-", require_private=True)

    public_json = tmp_path / "public.json"
    public_json.write_text('{"replicas": 2}', encoding="utf-8")
    public_json.chmod(0o644)
    with pytest.raises(ValidationError) as private_err:
        load_user_json_record(str(public_json), require_private=True)
    assert private_err.value.details["reason"] == "verification_record_not_private"
    assert load_user_json_record(str(public_json), require_private=False) == {
        "replicas": 2
    }

    class _TTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdin", _TTY('{"replicas": 2}'))
    with pytest.raises(ValidationError):
        load_user_json_record("-")

    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"[1, 2]")))
    with pytest.raises(ValidationError):
        load_user_json_record("-")


def test_reserve_private_file_rejects_user_symlink_parent_and_swapped_destination(
    tmp_path,
):
    from gpustack_ctl.core.errors import ValidationError
    from gpustack_ctl.core.file_input import reserve_private_file

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    user_link = tmp_path / "user-link"
    user_link.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(ValidationError) as unsafe_err:
        with reserve_private_file(
            user_link / "out.json", unsafe_reason="unsafe_parent"
        ):
            pytest.fail("user symlink parent must not reserve")
    assert unsafe_err.value.details["reason"] == "unsafe_parent"

    dest = tmp_path / "reserved.json"
    with pytest.raises(OSError):
        with reserve_private_file(dest, mode="w", encoding="utf-8") as reservation:
            reservation.stream.write("hello")
            os.unlink(dest)
            (tmp_path / "replacement.json").write_text("target", encoding="utf-8")
            dest.symlink_to(tmp_path / "replacement.json")
            reservation.commit()
    assert (tmp_path / "replacement.json").read_text(encoding="utf-8") == "target"
    assert [p.name for p in sorted(tmp_path.iterdir())] == [
        "real",
        "replacement.json",
        "reserved.json",
        "user-link",
    ]
