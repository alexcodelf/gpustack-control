"""Unit and HTTP-CLI tests for `models update --dry-run` and credential file layouts."""

from __future__ import annotations

import errno
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.commands.access import _api_key_value
from gpustack_ctl.core.credential_input import MAX_CREDENTIAL_BYTES, read_credential
from gpustack_ctl.core.errors import ArgumentError, ValidationError
from gpustack_ctl.core.exit_codes import ExitCode
from gpustack_ctl.core.file_input import read_credential_file_bytes, read_record_bytes
from gpustack_ctl.inference.inference_smoke import load_inference_key
from tests.unit.cli_runtime_support import RuntimeService
from tests.unit.recovery_workflow_support import invoke


class DryRunUpdateService(RuntimeService):
    """HTTP test double that exposes model fields, OpenAPI schemas, and PUT calls."""

    def __init__(self, *, allow_future_field: bool = False) -> None:
        super().__init__()
        self.allow_future_field = allow_future_field
        self.model["description"] = "original description"
        self.model["backend_parameters"] = ["--a=1", "--b=2"]
        self.model["owner_principal_id"] = 1

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/openapi.json":
            self.calls.append(request)
            properties: dict[str, object] = {
                "scaling_schedule": {"type": "object"},
            }
            if self.allow_future_field:
                properties["future_setting"] = {"type": "boolean"}
            return httpx.Response(
                200,
                json={
                    "paths": {
                        "/v2/models/{id}": {
                            "put": {
                                "requestBody": {
                                    "content": {
                                        "application/json": {
                                            "schema": {"properties": properties}
                                        }
                                    }
                                }
                            }
                        }
                    }
                },
            )
        if path == "/v2/models/10" and request.method == "PUT":
            self.calls.append(request)
            raise AssertionError("PUT must not be sent during --dry-run")
        return super().handler(request)


def _create_k8s_secret_mount(
    base_dir: Path,
    *,
    key_name: str = "api-key",
    rel_subpath: str | None = None,
    token: bytes = b"k8s-secret-token\n",
    file_mode: int = 0o444,
    mount_mode: int = 0o755,
    backing_mode: int = 0o755,
    ts_name: str = "..2026_11_22_16_15_00.123456789",
) -> tuple[Path, Path, Path]:
    """Create a realistic kubelet atomic-writer Secret mount tree."""
    mount_dir = base_dir / "secret-mount"
    mount_dir.mkdir(parents=True, exist_ok=True)
    backing_dir = mount_dir / ts_name
    backing_dir.mkdir()
    subpath = rel_subpath or key_name
    backing_file = backing_dir / subpath
    backing_file.parent.mkdir(parents=True, exist_ok=True)
    backing_file.write_bytes(token)
    backing_file.chmod(file_mode)
    if backing_file.parent != backing_dir:
        backing_file.parent.chmod(backing_mode)
    backing_dir.chmod(backing_mode)

    data_link = mount_dir / "..data"
    data_link.symlink_to(ts_name)
    key_link = mount_dir / key_name
    key_link.symlink_to(f"..data/{subpath}")
    mount_dir.chmod(mount_mode)
    return key_link, mount_dir, backing_file


def test_models_update_dry_run_succeeds_without_yes_and_sends_zero_puts():
    service = DryRunUpdateService()
    code, result, stderr = invoke(
        service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--description",
            "preview description",
            "--backend-parameter=--a=1",
        ],
    )
    assert code == int(ExitCode.USER_ACTION_REQUIRED), result
    assert result["errors"][0]["details"]["reason"] == (
        "confirmation_required_before_dispatch"
    )

    service.calls.clear()
    code, result, stderr = invoke(
        service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--description",
            "preview description",
            "--backend-parameter=--a=1",
            "--dry-run",
        ],
    )
    assert code == 0, (result, stderr)
    assert result["ok"] is True
    assert (
        result["summary"] == "Dry-run preview for model demo; no changes were written."
    )
    data = result["data"]
    assert data["id"] == 10
    assert data["dry_run"] is True
    assert data["remote_write"] is False
    assert data["phase"] == "dry_run"
    assert data["request_outcome"] == "not_sent"
    assert data["changed_fields"] == ["backend_parameters", "description"]
    assert data["model_before"]["description"] == "original description"
    assert data["model_after"]["description"] == "preview description"
    assert data["model_before"]["backend_parameters"] == ["--a=1", "--b=2"]
    assert data["model_after"]["backend_parameters"] == ["--a=1"]
    assert data["verification"] == {
        "configuration": "not_written",
        "runtime": "not_checked",
        "capacity_released": "not_checked",
    }
    summary_fields = {
        entry["field"]: entry for entry in data["change_summary"]["fields"]
    }
    assert summary_fields["description"]["changed"] is True
    assert summary_fields["backend_parameters"]["removed"] == ["--b=2"]
    assert not any(req.method == "PUT" for req in service.calls)
    assert service.model["description"] == "original description"


def test_models_update_dry_run_conflicts_with_wait_before_client():
    service = DryRunUpdateService()
    with ThreadPoolExecutor(max_workers=1) as executor:
        with patch(
            "gpustack_ctl.core.context.build_client",
            side_effect=AssertionError("client must not be built"),
        ):
            code, result, _ = executor.submit(
                invoke,
                service.client,
                [
                    "models",
                    "update",
                    "--id",
                    "10",
                    "--description",
                    "preview",
                    "--dry-run",
                    "--wait",
                ],
            ).result(timeout=5)
    assert code == int(ExitCode.ARGUMENT_ERROR), result
    assert result["ok"] is False
    err = result["errors"][0]
    assert err["code"] == "validation_error"
    assert err["details"]["reason"] == "dry_run_conflicts_with_wait"
    assert err["details"]["request_outcome"] == "not_sent"
    assert service.calls == []


def test_models_update_dry_run_enforces_scope_and_capabilities_before_stop():
    scoped_service = DryRunUpdateService()
    scoped_service.client.http_client.get_httpx_client().headers[
        "X-Organization-Id"
    ] = "99"
    code, result, _ = invoke(
        scoped_service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--description",
            "wrong-org",
            "--dry-run",
        ],
    )
    assert code == int(ExitCode.PLAN_INVALID), result
    assert result["errors"][0]["details"]["reason"] == "organization_mismatch"
    assert not any(req.method == "PUT" for req in scoped_service.calls)

    cap_service = DryRunUpdateService(allow_future_field=False)
    code, result, _ = invoke(
        cap_service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--patch-json",
            '{"future_setting": true}',
            "--dry-run",
        ],
    )
    assert code == int(ExitCode.ARGUMENT_ERROR), result
    assert result["errors"][0]["code"] == "validation_error"
    assert result["errors"][0]["details"]["fields"] == ["future_setting"]
    assert not any(req.method == "PUT" for req in cap_service.calls)

    sched_service = DryRunUpdateService()
    sched_service.model["scaling_schedule"] = {"enabled": True, "rules": []}
    code, result, _ = invoke(
        sched_service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--replicas",
            "2",
            "--dry-run",
        ],
    )
    assert code == int(ExitCode.ARGUMENT_ERROR), result
    assert (
        result["errors"][0]["details"]["reason"]
        == "replicas_managed_by_scaling_schedule"
    )
    assert not any(req.method == "PUT" for req in sched_service.calls)


def test_models_update_dry_run_pretty_output_renders_banner_and_diff():
    service = DryRunUpdateService()
    code, output, stderr = invoke(
        service.client,
        [
            "models",
            "update",
            "--id",
            "10",
            "--description",
            "preview description",
            "--backend-parameter=--a=1",
            "--dry-run",
        ],
        pretty=True,
    )
    assert code == 0, (output, stderr)
    assert stderr == ""
    assert "Dry-run preview for model demo; no changes were written." in output
    assert "[DRY RUN] No changes written to Server." in output
    assert "Changes:" in output
    assert "description: original description -> preview description" in output
    assert "removed: --b=2" in output
    assert "configuration: not_written" in output
    assert "runtime: not_checked" in output
    assert "capacity_released: not_checked" in output
    assert not any(req.method == "PUT" for req in service.calls)


def test_models_update_dry_run_redacts_env_and_supports_route_and_patch():
    service = DryRunUpdateService(allow_future_field=True)
    service.model["env"] = {"API_TOKEN": "secret-before"}
    code, result, _ = invoke(
        service.client,
        [
            "models",
            "update",
            "--route",
            "demo",
            "--env-json",
            '{"API_TOKEN": "secret-after"}',
            "--patch-json",
            '{"future_setting": true}',
            "--dry-run",
            "--yes",
        ],
    )
    assert code == 0, result
    rendered = json.dumps(result)
    assert "secret-before" not in rendered
    assert "secret-after" not in rendered
    assert result["data"]["model_after"]["future_setting"] is True
    assert result["data"]["remote_write"] is False
    fields = {
        item["field"]: item for item in result["data"]["change_summary"]["fields"]
    }
    assert fields["env"]["values_projected"] is True
    assert fields["future_setting"]["after"] is True
    assert not any(req.method == "PUT" for req in service.calls)


@pytest.mark.parametrize("mode", [0o444, 0o440, 0o400])
def test_readonly_regular_and_k8s_secret_files_work_across_readers(tmp_path, mode):
    parent = tmp_path / f"dir-{mode:o}"
    parent.mkdir()
    parent.chmod(0o755)
    regular = parent / "token"
    regular.write_bytes(b"readonly-secret-token\n")
    regular.chmod(mode)

    k8s_key, _, _ = _create_k8s_secret_mount(
        tmp_path / f"k8s-{mode:o}",
        file_mode=mode,
        token=b"k8s-mounted-token\n",
    )

    for target, expected in (
        (regular, "readonly-secret-token"),
        (k8s_key, "k8s-mounted-token"),
    ):
        assert read_credential(path=str(target)) == expected
        assert load_inference_key(key_file=str(target), env={})[0] == expected
        assert (
            _api_key_value(
                SimpleNamespace(
                    api_key_file=str(target),
                    api_key_value_stdin=False,
                    api_key_value=None,
                )
            )
            == expected
        )


def test_k8s_nested_subpath_secret_and_cli_smoke_invocation(tmp_path):
    key_link, _, _ = _create_k8s_secret_mount(
        tmp_path,
        key_name="api-key",
        rel_subpath="nested/sub/api-key",
        token=b"scoped-test\n",
        file_mode=0o440,
    )
    assert read_credential(path=str(key_link)) == "scoped-test"

    service = RuntimeService()
    service.model["categories"] = ["llm"]
    code, result, stderr = invoke(
        service.client,
        ["models", "smoke", "--route", "demo", "--api-key-file", str(key_link)],
    )
    assert code == 0, (result, stderr)
    assert result["data"]["credential_source"] == "file"


def test_root_owned_readonly_mount_simulation_is_accepted(tmp_path):
    key_link, _, backing_file = _create_k8s_secret_mount(
        tmp_path, file_mode=0o444, token=b"root-owned-secret\n"
    )
    real_stat = os.stat
    real_lstat = os.lstat
    real_fstat = os.fstat

    def as_root_stat(info: os.stat_result) -> os.stat_result:
        values = list(info)
        values[4] = 0
        return os.stat_result(values)

    with (
        patch(
            "gpustack_ctl.core.file_input.os.stat",
            side_effect=lambda p: as_root_stat(real_stat(p)),
        ),
        patch(
            "gpustack_ctl.core.file_input.os.lstat",
            side_effect=lambda p: as_root_stat(real_lstat(p)),
        ),
        patch(
            "gpustack_ctl.core.file_input.os.fstat",
            side_effect=lambda fd: as_root_stat(real_fstat(fd)),
        ),
    ):
        assert read_credential(path=str(key_link)) == "root-owned-secret"
        assert read_credential(path=str(backing_file)) == "root-owned-secret"


@pytest.mark.parametrize(
    "case",
    [
        "writable_regular_0644",
        "writable_parent_dir_regular",
        "writable_k8s_secret_0644",
        "writable_k8s_secret_0600",
        "writable_k8s_mount_dir",
        "writable_k8s_backing_dir",
        "writable_k8s_nested_dir",
        "arbitrary_symlink",
        "traversal_dotdot",
        "traversal_nested_dotdot",
        "traversal_dot_segment",
        "traversal_trailing_slash",
        "traversal_backslash",
        "traversal_absolute",
        "data_link_only",
        "data_points_outside_rel",
        "data_points_outside_abs",
        "data_points_dotdot",
        "data_points_non_dotdot_dir",
        "data_is_directory",
        "chained_backing_dir_symlink",
        "chained_backing_file_symlink",
        "chained_nested_dir_symlink",
        "hardlink_inside_k8s",
        "regular_fifo",
        "fifo_inside_k8s",
        "directory_inside_k8s",
        "oversized_inside_k8s",
    ],
)
def test_unsafe_k8s_and_readonly_credential_layouts_fail_closed(tmp_path, case):
    secret = b"never-leak-this-secret"
    if case == "writable_regular_0644":
        parent = tmp_path / "ro"
        parent.mkdir()
        parent.chmod(0o755)
        target = parent / "key"
        target.write_bytes(secret)
        target.chmod(0o644)
    elif case == "writable_parent_dir_regular":
        parent = tmp_path / "rw"
        parent.mkdir()
        target = parent / "key"
        target.write_bytes(secret)
        target.chmod(0o444)
        parent.chmod(0o777)
    elif case == "arbitrary_symlink":
        raw = tmp_path / "raw"
        raw.write_bytes(secret)
        raw.chmod(0o444)
        target = tmp_path / "link"
        target.symlink_to(raw)
    elif case == "writable_k8s_secret_0644":
        target, _, _ = _create_k8s_secret_mount(tmp_path, file_mode=0o644, token=secret)
    elif case == "writable_k8s_secret_0600":
        target, _, _ = _create_k8s_secret_mount(tmp_path, file_mode=0o600, token=secret)
    elif case == "writable_k8s_mount_dir":
        target, mount_dir, _ = _create_k8s_secret_mount(tmp_path, token=secret)
        mount_dir.chmod(0o777)
    elif case == "writable_k8s_backing_dir":
        target, _, backing_file = _create_k8s_secret_mount(tmp_path, token=secret)
        backing_file.parent.chmod(0o775)
    elif case == "writable_k8s_nested_dir":
        target, _, backing_file = _create_k8s_secret_mount(
            tmp_path, rel_subpath="nested/key", token=secret
        )
        backing_file.parent.chmod(0o775)
    elif case in {
        "traversal_dotdot",
        "traversal_nested_dotdot",
        "traversal_dot_segment",
        "traversal_trailing_slash",
        "traversal_backslash",
        "traversal_absolute",
        "data_link_only",
    }:
        target, mount_dir, _ = _create_k8s_secret_mount(tmp_path, token=secret)
        escape = tmp_path / "escape"
        escape.write_bytes(secret)
        escape.chmod(0o444)
        target.unlink()
        link_map = {
            "traversal_dotdot": "..data/..",
            "traversal_nested_dotdot": "..data/nested/../../escape",
            "traversal_dot_segment": "..data/./api-key",
            "traversal_trailing_slash": "..data/api-key/",
            "traversal_backslash": "..data\\api-key",
            "traversal_absolute": str(escape),
            "data_link_only": "..data",
        }
        target.symlink_to(link_map[case])
    elif case in {
        "data_points_outside_rel",
        "data_points_outside_abs",
        "data_points_dotdot",
        "data_points_non_dotdot_dir",
    }:
        target, mount_dir, _ = _create_k8s_secret_mount(tmp_path, token=secret)
        outside = tmp_path / "outside"
        outside.mkdir()
        outside.chmod(0o755)
        (outside / "api-key").write_bytes(secret)
        (outside / "api-key").chmod(0o444)
        normal = mount_dir / "regular_dir"
        normal.mkdir()
        normal.chmod(0o755)
        (normal / "api-key").write_bytes(secret)
        (normal / "api-key").chmod(0o444)
        data_link = mount_dir / "..data"
        data_link.unlink()
        data_map = {
            "data_points_outside_rel": "../outside",
            "data_points_outside_abs": str(outside),
            "data_points_dotdot": "..",
            "data_points_non_dotdot_dir": "regular_dir",
        }
        data_link.symlink_to(data_map[case])
    elif case == "data_is_directory":
        target, mount_dir, _ = _create_k8s_secret_mount(tmp_path, token=secret)
        data_link = mount_dir / "..data"
        data_link.unlink()
        data_link.mkdir()
        (data_link / "api-key").write_bytes(secret)
        (data_link / "api-key").chmod(0o444)
    elif case == "chained_backing_dir_symlink":
        target, mount_dir, _ = _create_k8s_secret_mount(tmp_path, token=secret)
        real_dir = tmp_path / "real-dir"
        real_dir.mkdir()
        real_dir.chmod(0o755)
        (real_dir / "api-key").write_bytes(secret)
        (real_dir / "api-key").chmod(0o444)
        chain = mount_dir / "..chain"
        chain.symlink_to(real_dir)
        data_link = mount_dir / "..data"
        data_link.unlink()
        data_link.symlink_to("..chain")
    elif case == "chained_backing_file_symlink":
        target, _, backing_file = _create_k8s_secret_mount(tmp_path, token=secret)
        other = tmp_path / "other"
        other.write_bytes(secret)
        other.chmod(0o444)
        backing_file.unlink()
        backing_file.symlink_to(other)
    elif case == "chained_nested_dir_symlink":
        target, mount_dir, _ = _create_k8s_secret_mount(
            tmp_path, rel_subpath="nested/api-key", token=secret
        )
        outside = tmp_path / "outside-nested"
        outside.mkdir()
        outside.chmod(0o755)
        (outside / "api-key").write_bytes(secret)
        (outside / "api-key").chmod(0o444)
        nested_dir = next(mount_dir.glob("..2026*")) / "nested"
        (nested_dir / "api-key").unlink()
        nested_dir.rmdir()
        nested_dir.symlink_to(outside)
    elif case == "hardlink_inside_k8s":
        target, _, backing_file = _create_k8s_secret_mount(tmp_path, token=secret)
        os.link(backing_file, tmp_path / "hardlink")
    elif case == "regular_fifo":
        parent = tmp_path / "fifo-dir"
        parent.mkdir()
        parent.chmod(0o755)
        target = parent / "key"
        os.mkfifo(target, 0o444)
    elif case == "fifo_inside_k8s":
        target, _, backing_file = _create_k8s_secret_mount(tmp_path, token=secret)
        backing_file.unlink()
        os.mkfifo(backing_file, 0o444)
    elif case == "directory_inside_k8s":
        target, _, backing_file = _create_k8s_secret_mount(tmp_path, token=secret)
        backing_file.unlink()
        backing_file.mkdir()
        backing_file.chmod(0o555)
    elif case == "oversized_inside_k8s":
        target, _, _ = _create_k8s_secret_mount(
            tmp_path, token=b"x" * (MAX_CREDENTIAL_BYTES + 1)
        )
    else:  # pragma: no cover - defensive exhaustiveness
        raise AssertionError(case)

    with pytest.raises(ArgumentError) as caught:
        read_credential(path=str(target))
    assert caught.value.details["reason"] == "credential_input_invalid"
    assert secret.decode("utf-8") not in str(caught.value)


def test_read_record_bytes_remains_strict_for_k8s_and_readonly_files(tmp_path):
    k8s_key, _, backing_file = _create_k8s_secret_mount(tmp_path, file_mode=0o444)
    with pytest.raises((OSError, ValidationError)):
        read_record_bytes(k8s_key, require_private=True)
    with pytest.raises(ValidationError) as caught:
        read_record_bytes(backing_file, require_private=True)
    assert caught.value.details["reason"] == "verification_record_not_private"


def test_read_credential_file_bytes_expands_tilde_and_closes_fd_on_error(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    k8s_key, _, backing_file = _create_k8s_secret_mount(
        tmp_path, file_mode=0o444, token=b"home-token\n"
    )
    rel = Path("~") / k8s_key.relative_to(tmp_path)
    assert read_credential_file_bytes(rel, max_bytes=8192) == b"home-token\n"

    opened_fds: list[int] = []
    real_open = os.open

    def tracking_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        opened_fds.append(fd)
        return fd

    backing_file.chmod(0o644)
    with patch("gpustack_ctl.core.file_input.os.open", side_effect=tracking_open):
        with pytest.raises(ValidationError):
            read_credential_file_bytes(k8s_key, max_bytes=8192)
    assert opened_fds
    for fd in opened_fds:
        with pytest.raises(OSError) as closed_err:
            os.fstat(fd)
        assert closed_err.value.errno == errno.EBADF
