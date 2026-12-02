"""Comprehensive M1 usability, safety, config, projection, and schema tests."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import jsonschema
import pytest

from gpustack_ctl.cli import build_parser, main
from gpustack_ctl.core.config import Settings, save_config_profile
from gpustack_ctl.core.errors import DependencyError, ValidationError
from gpustack_ctl.core.exit_codes import ExitCode
from gpustack_ctl.core.file_input import (
    overwrite_private_file_atomic,
    write_private_file_atomic,
)
from gpustack_ctl.core.read_deadline import bounded_read, validate_read_deadline_runtime
from gpustack_ctl.deploy.change_plan import validate_change_plan
from gpustack_ctl.deploy.deployment_identity import same_org_scope
from gpustack_ctl.output.projection import project_response, render_value_only


def _clear_gpustack_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in list(os.environ):
        if key.startswith(("GPUSTACK_", "GPUSTACKCTL_")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("GPUSTACKCTL_STATE_DIR", str(tmp_path / "state"))


# --- M1.2 Confirmation aliases & TTY [y/N] prompt ---


def test_interactive_tty_prompt_y_proceeds_and_n_cancels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_gpustack_env(monkeypatch, tmp_path)
    cfg = tmp_path / "xdg" / "gpustackctl" / "config.toml"
    save_config_profile(
        profile="dev",
        settings=Settings("https://gpustack.example", "secret-key"),
        path=cfg,
    )
    monkeypatch.setattr("gpustack_ctl.cli._stream_is_tty", lambda _s: True)

    # Cancel on 'n' -> Exit 6 with cancelled=True, stdout stays clean JSON, zero HTTP calls
    monkeypatch.setattr("sys.stdin", io.StringIO("n\n"))
    with patch("gpustack_ctl.core.context.build_client", side_effect=AssertionError):
        code_cancel = main(
            ["models", "scale", "--id", "10", "--replicas", "2", "--output", "json"]
        )
    assert code_cancel == int(ExitCode.USER_ACTION_REQUIRED)
    out_cancel = capsys.readouterr()
    assert "Proceed? [y/N]:" in out_cancel.err
    err_payload = json.loads(out_cancel.out)
    assert err_payload["errors"][0]["details"]["cancelled"] is True

    # Cancel on EOF -> Exit 6
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    code_eof = main(
        ["models", "scale", "--id", "10", "--replicas", "2", "--output", "json"]
    )
    assert code_eof == int(ExitCode.USER_ACTION_REQUIRED)
    capsys.readouterr()

    # --no-input on TTY skips prompt -> Exit 6
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
    code_no_input = main(
        [
            "models",
            "scale",
            "--id",
            "10",
            "--replicas",
            "2",
            "--no-input",
            "--output",
            "json",
        ]
    )
    assert code_no_input == int(ExitCode.USER_ACTION_REQUIRED)
    no_input_out = capsys.readouterr()
    assert "Proceed? [y/N]:" not in no_input_out.err

    # 'y' proceeds into handler (config delete --dry-run false -> actual local delete)
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
    save_config_profile(
        profile="extra",
        settings=Settings("https://gpustack.example", "secret-key-2"),
        make_default=False,
        path=cfg,
    )
    code_yes = main(["config", "delete", "extra", "--output", "json"])
    assert code_yes == 0
    yes_out = capsys.readouterr()
    assert "Proceed? [y/N]:" in yes_out.err
    assert json.loads(yes_out.out)["data"]["deleted"] is True


# --- M1.3 Write validation ordering & --dry-run ---


def test_unconfigured_write_without_yes_reports_exit_6_not_exit_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_gpustack_env(monkeypatch, tmp_path)
    code = main(["models", "delete", "--id", "10", "--no-input", "--output", "json"])
    assert code == int(ExitCode.USER_ACTION_REQUIRED)
    payload = json.loads(capsys.readouterr().out)
    assert payload["errors"][0]["code"] == "user_action_required"

    rollout = tmp_path / "rollout.json"
    rollout.write_text("{}", encoding="utf-8")
    rollout.chmod(0o600)
    code_rollout = main(
        [
            "models",
            "rollout",
            "apply",
            "-f",
            str(rollout),
            "--no-input",
            "--output",
            "json",
        ]
    )
    assert code_rollout == int(ExitCode.USER_ACTION_REQUIRED)
    assert (
        json.loads(capsys.readouterr().out)["errors"][0]["code"]
        == "user_action_required"
    )


def test_dry_run_on_config_rollout_and_deploy_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_gpustack_env(monkeypatch, tmp_path)
    cfg = tmp_path / "xdg" / "gpustackctl" / "config.toml"
    save_config_profile(
        profile="dev",
        settings=Settings("https://gpustack.example", "secret-key"),
        path=cfg,
    )

    # config clear-key --dry-run
    assert main(["config", "clear-key", "dev", "--dry-run", "--output", "json"]) == 0
    clear_res = json.loads(capsys.readouterr().out)
    assert clear_res["data"]["dry_run"] is True
    assert clear_res["data"]["remote_write"] is False
    assert clear_res["data"]["request_outcome"] == "not_sent"
    assert clear_res["data"]["planned_request"]["method"] == "LOCAL_WRITE"
    assert "secret-key" in cfg.read_text(encoding="utf-8")

    # config delete --dry-run
    assert main(["config", "delete", "dev", "--dry-run", "--output", "json"]) == 0
    del_res = json.loads(capsys.readouterr().out)
    assert del_res["data"]["dry_run"] is True
    assert del_res["data"]["planned_request"]["method"] == "LOCAL_WRITE"
    assert "dev" in cfg.read_text(encoding="utf-8")

    # models rollout apply --dry-run (works without settings!)
    from tests.unit.rollout_support import Service as RolloutService

    _, _, rollout_path = RolloutService().prepare(tmp_path)
    assert (
        main(
            [
                "models",
                "rollout",
                "apply",
                "-f",
                str(rollout_path),
                "--dry-run",
                "--output",
                "json",
            ]
        )
        == 0
    )
    rollout_preview = json.loads(capsys.readouterr().out)["data"]
    assert rollout_preview["dry_run"] is True
    assert rollout_preview["request_outcome"] == "not_sent"
    assert len(rollout_preview["planned_deletions"]) >= 1

    # deploy apply --dry-run on a valid plan
    from tests.unit.test_deploy_apply import _build_plan

    plan = _build_plan()
    plan_url = plan["environment"]["url"]
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    plan_path.chmod(0o600)
    monkeypatch.setenv("GPUSTACK_URL", plan_url)
    monkeypatch.setenv("GPUSTACK_API_KEY", "secret-key")
    monkeypatch.delenv("GPUSTACK_ORGANIZATION_ID", raising=False)
    assert (
        main(
            [
                "deploy",
                "apply",
                "--plan-file",
                str(plan_path),
                "--dry-run",
                "--output",
                "json",
            ]
        )
        == 0
    )
    deploy_preview = json.loads(capsys.readouterr().out)["data"]
    assert deploy_preview["dry_run"] is True
    assert deploy_preview["request_outcome"] == "not_sent"
    assert deploy_preview["planned_request"]["method"] == "POST"
    assert deploy_preview["planned_request"]["path"] == "/v2/models"


# --- M1.4 Env-var config & -f privacy ---


def test_env_var_override_unblocks_config_get_list_check_on_0644_and_missing_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_gpustack_env(monkeypatch, tmp_path)
    cfg_dir = tmp_path / "xdg" / "gpustackctl"
    cfg_dir.mkdir(parents=True, mode=0o700)
    cfg = cfg_dir / "config.toml"
    # Both 0644 and missing default_profile across 2 profiles
    cfg.write_text(
        '[profiles."a"]\nurl = "https://a.example"\napi_key = "k-a"\n\n'
        '[profiles."b"]\nurl = "https://b.example"\napi_key = "k-b"\n',
        encoding="utf-8",
    )
    cfg.chmod(0o644)

    monkeypatch.setenv("GPUSTACK_URL", "https://env.example")
    monkeypatch.setenv("GPUSTACK_API_KEY", "env-secret-key")

    # config list succeeds with 0644 warning
    assert main(["config", "list", "--output", "json"]) == 0
    list_res = json.loads(capsys.readouterr().out)
    assert len(list_res["data"]["profiles"]) == 2
    assert list_res["warnings"][0]["code"] == "config_credentials_not_private"
    assert (
        f"chmod 600 {cfg}" in list_res["warnings"][0]["details"]["suggested_commands"]
    )
    assert "k-a" not in json.dumps(list_res)

    # config get succeeds with warning
    assert main(["config", "get", "--output", "json"]) == 0
    get_res = json.loads(capsys.readouterr().out)
    assert get_res["data"]["values"]["url"] == "https://env.example"
    assert get_res["warnings"][0]["code"] == "config_credentials_not_private"

    # config check continues past 0644 config_file warning
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={"openapi": "3.1.0", "paths": {}})
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={"items": [{"id": 1}], "pagination": {"page": 1, "totalPage": 1}},
            )
        return httpx.Response(404)

    http_client = httpx.Client(
        base_url="https://env.example", transport=httpx.MockTransport(handler)
    )
    client = SimpleNamespace(
        http_client=SimpleNamespace(
            get_httpx_client=lambda: http_client,
            close=http_client.close,
        ),
        base_url="https://env.example",
    )
    with patch("gpustack_ctl.core.context.build_client", return_value=client):
        assert main(["config", "check", "--output", "json"]) == 0
    check_res = json.loads(capsys.readouterr().out)
    assert check_res["data"]["healthy"] is True
    assert check_res["data"]["checks"][0]["status"] == "warning"
    assert any("chmod 600" in w["message"] for w in check_res["warnings"])

    # Without env override, malformed TOML config check must NOT suggest config get
    monkeypatch.delenv("GPUSTACK_URL")
    monkeypatch.delenv("GPUSTACK_API_KEY")
    cfg.write_text("bad = [\n", encoding="utf-8")
    cfg.chmod(0o600)
    assert main(["config", "check", "--output", "json"]) == int(ExitCode.CONFIG_ERROR)
    bad_check = json.loads(capsys.readouterr().out)
    assert (
        "gpustackctl config get"
        not in bad_check["errors"][0]["details"]["suggested_commands"]
    )


def test_tier1_snapshot_show_and_plan_file_enforce_0600(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    snap = tmp_path / "snap.json"
    snap.write_text('{"snapshot_version": 3}', encoding="utf-8")
    snap.chmod(0o644)
    assert (
        main(["models", "snapshot", "show", "-f", str(snap), "--output", "json"]) == 2
    )
    err = json.loads(capsys.readouterr().out)["errors"][0]
    assert err["details"]["reason"] == "verification_record_not_private"


# --- M1.6 --jq ergonomics ---


def test_jq_extended_pipelines_filters_and_pretty_compact() -> None:
    payload = {
        "ok": True,
        "data": {
            "items": [
                {"name": "qwen3-8b", "state": "ready", "replicas": 2},
                {"name": "llama-70b", "state": "stopped", "replicas": 0},
            ],
            "meta_map": {"b": 2, "a": 1},
        },
        "errors": [],
        "meta": {},
    }
    assert project_response(payload, path=".") == payload
    assert project_response(payload, path=".data.items | length") == 2
    assert project_response(payload, path=".data.meta_map | keys") == ["a", "b"]
    assert project_response(payload, path=".data.meta_map | keys_unsorted") == [
        "b",
        "a",
    ]
    assert project_response(payload, path=".data.meta_map | values") == [2, 1]
    assert project_response(payload, path=".data.items | type") == "array"
    assert project_response(payload, path=".data.items | first | .name") == "qwen3-8b"
    assert project_response(payload, path=".data.items | last | .name") == "llama-70b"
    assert project_response(
        payload,
        path='.data.items[] | select(.state == "ready" and .replicas >= 2) | .name',
    ) == ["qwen3-8b"]
    assert project_response(
        payload,
        path='.data.items[] | select(.name | startswith("llama")) | .state',
    ) == ["stopped"]
    assert project_response(payload, path='.data.missing? // "fallback"') == "fallback"
    assert project_response(payload, path=".data.items[5]?.name?") is None

    rendered_pretty = render_value_only({"b": 2, "a": 1}, pretty=True)
    assert "\n" in rendered_pretty
    rendered_compact = render_value_only({"b": 2, "a": 1}, compact=True)
    assert rendered_compact == '{"a":1,"b":2}'


def test_cli_jq_with_pretty_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_gpustack_env(monkeypatch, tmp_path)
    monkeypatch.setenv("GPUSTACK_URL", "https://env.example")
    monkeypatch.setenv("GPUSTACK_API_KEY", "env-key")
    assert main(["config", "get", "--jq", ".data.values", "--pretty"]) == 0
    out = capsys.readouterr().out
    assert "\n" in out.strip()
    assert json.loads(out)["url"] == "https://env.example"


# --- M1.7 Schema compaction, flag aliases & ExitCode help ---


def test_capabilities_local_schema_compaction_and_full_schema(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["capabilities", "--local", "--schema", "--compact", "--no-input"]) == 0
    compact_raw = capsys.readouterr().out
    assert len(compact_raw.encode("utf-8")) < 150_000
    compact_payload = json.loads(compact_raw)
    cli = compact_payload["data"]["environment"]["capabilities"]["cli"]
    assert len(cli["commands"]) == 81
    for entry in cli["commands"]:
        jsonschema.Draft202012Validator.check_schema(entry["arguments_schema"])
        assert "options" not in entry

    # --pretty works in compact mode via fallback
    assert main(["capabilities", "--local", "--schema", "--pretty", "--no-input"]) == 0
    pretty_out = capsys.readouterr().out
    assert "models smoke" in pretty_out
    assert "--max-tokens" in pretty_out

    # --full-schema restores full options array
    assert (
        main(
            [
                "capabilities",
                "--local",
                "--schema",
                "--full-schema",
                "--output",
                "json",
                "--no-input",
            ]
        )
        == 0
    )
    full_payload = json.loads(capsys.readouterr().out)
    assert full_payload["data"]["scope"]["full_schema"] is True
    assert (
        "options"
        in full_payload["data"]["environment"]["capabilities"]["cli"]["commands"][0]
    )

    # --full-schema without --local --schema fails with capability_query_conflict
    assert main(["capabilities", "--local", "--full-schema", "--output", "json"]) == 2
    assert (
        json.loads(capsys.readouterr().out)["errors"][0]["details"]["reason"]
        == "capability_query_conflict"
    )


def test_output_path_aliases_parse_to_canonical_dests(tmp_path: Path) -> None:
    parser = build_parser()
    assert parser.parse_args(
        [
            "deploy",
            "plan",
            "--source",
            "catalog",
            "--model-set-id",
            "1",
            "--cluster-id",
            "1",
            "--output-file",
            str(tmp_path / "p.json"),
        ]
    ).save_to == str(tmp_path / "p.json")
    assert parser.parse_args(
        ["models", "logs", "demo", "--output-file", str(tmp_path / "l.log")]
    ).download_to == str(tmp_path / "l.log")
    assert parser.parse_args(
        ["models", "logs", "demo", "--save-to", str(tmp_path / "l2.log")]
    ).download_to == str(tmp_path / "l2.log")
    assert parser.parse_args(
        [
            "deploy",
            "apply",
            "--plan-json",
            "{}",
            "--output-file",
            str(tmp_path / "r.json"),
        ]
    ).result_file == str(tmp_path / "r.json")

    help_text = " ".join(build_parser().format_help().split())
    for code in ExitCode:
        assert f"{int(code)} " in help_text


# --- M1.8 R1 Core Residuals ---


def test_r1_residuals_org_scope_read_deadline_and_atomic_private_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gpustack_ctl.deploy.planner.contracts import compute_plan_hash
    from tests.unit.configuration_support import _model
    from tests.unit.test_deployment_change import _client as change_client
    from tests.unit.test_review_configuration_regressions import plan_for

    assert same_org_scope("0042", "42") is True
    plan = plan_for(change_client(_model()))
    plan["environment"]["organization_id"] = "0042"
    plan["plan_hash"] = compute_plan_hash(plan)
    plan["plan_id"] = f"plan-{plan['plan_hash'][:12]}"
    validate_change_plan(
        plan,
        expected_url=plan["environment"]["url"],
        expected_organization_id="42",
    )
    # Verify SIGALRM / ITIMER_REAL missing triggers DependencyError
    import signal

    monkeypatch.delattr(signal, "SIGALRM", raising=False)
    with pytest.raises(DependencyError) as exc:
        validate_read_deadline_runtime()
    assert exc.value.details["reason"] == "read_deadline_unavailable"

    # Non-POSIX fallback in bounded_read (scoped so os.name is restored before Path calls)
    with monkeypatch.context() as scoped:
        scoped.setattr("gpustack_ctl.core.read_deadline.os.name", "nt")
        assert bounded_read(5.0, lambda: "ok") == "ok"

    # Private atomic write & overwrite helpers enforce 0600
    target = tmp_path / "private.json"
    write_private_file_atomic(target, '{"a":1}\n')
    assert target.stat().st_mode & 0o077 == 0
    with pytest.raises(ValidationError):
        write_private_file_atomic(target, '{"a":2}\n')
    overwrite_private_file_atomic(target, '{"a":3}\n', sync_parent=True)
    assert target.read_text(encoding="utf-8") == '{"a":3}\n'
    assert target.stat().st_mode & 0o077 == 0


def test_conflicting_output_path_aliases_and_invalid_json_flag_beat_unconfigured_exit_3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _clear_gpustack_env(monkeypatch, tmp_path)
    conflict_cases = [
        ["models", "logs", "demo", "--download-to", "a", "--output-file", "b"],
        [
            "deploy",
            "plan",
            "--source",
            "catalog",
            "--model-set-id",
            "1",
            "--cluster-id",
            "1",
            "--save-to",
            "a",
            "--output-file",
            "b",
        ],
        [
            "routes",
            "create",
            "--name",
            "r",
            "--targets-json",
            "[]",
            "--result-file",
            "a",
            "--output-file",
            "b",
        ],
    ]
    for argv in conflict_cases:
        code = main([*argv, "--no-input", "--output", "json"])
        assert code == int(ExitCode.ARGUMENT_ERROR)
        payload = json.loads(capsys.readouterr().out)
        assert payload["errors"][0]["code"] == "argument_error"

    code = main(
        [
            "models",
            "update",
            "m1",
            "--patch-json",
            "{bad",
            "--yes",
            "--no-input",
            "--output",
            "json",
        ]
    )
    assert code == int(ExitCode.ARGUMENT_ERROR)
    payload = json.loads(capsys.readouterr().out)
    assert payload["errors"][0]["code"] == "validation_error"


def test_object_contains_secrets_avoids_false_positives_and_catches_real_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from gpustack_ctl.core.file_input import (
        enforce_private_if_secret_bearing,
        object_contains_secrets,
    )
    from gpustack_ctl.core.redaction import (
        has_inline_auth_scheme,
        is_sensitive_field,
        redact_error_payload,
        redact_sensitive_fields,
        redact_url_credentials,
    )

    benign = {
        "description": "Basic configuration for Qwen model",
        "notes": "Token auth is disabled for local testing",
        "digest": "Digest of baseline metrics; Bearer of good news; Token v1.0",
        "env": {
            "VLLM_MAX_TOKEN": "1024",
            "max_token": 2048,
            "min_token": 1,
            "num_token": 16,
            "prompt_token": 512,
            "output_token": 256,
            "input_token": 128,
            "completion_token": 64,
            "context_token": 4096,
            "window_token": 2048,
        },
        "api_tokens": [{"hash": "a" * 64}],
    }
    assert object_contains_secrets(benign) is False
    assert redact_sensitive_fields(benign) == benign

    for prose in (
        "Basic Qwen2.5 setup",
        "Basic 2026 guide",
        "Token 4096 context",
        "Basic UTF-8 encoding",
        "Basic Python3 tutorial",
        "Basic 2-node cluster",
        "Token auth-v2 is disabled",
        "Basic configuration for Qwen model",
        "Token auth is disabled for local testing",
        "Digest of baseline metrics; Bearer of good news; Token v1.0",
    ):
        assert (
            object_contains_secrets(
                {
                    "description": prose,
                    "notes": prose,
                    "summary": prose,
                    "name": prose,
                    "prompts": [prose],
                }
            )
            is False
        ), prose

    eval_ok = tmp_path / "benign_eval.yaml"
    eval_ok.write_text(
        "cluster_id: 1\n"
        "model_specs:\n"
        "  - source: huggingface\n"
        "    huggingface_repo_id: Qwen/Qwen2.5-7B-Instruct\n"
        "    backend: vLLM\n"
        "    description: Basic Qwen2.5 setup\n",
        encoding="utf-8",
    )
    eval_ok.chmod(0o644)
    enforce_private_if_secret_bearing(benign, path=eval_ok, is_private=False)

    # Minor Finding 2: sensitive modifiers override safe token qualifiers
    for key in (
        "INPUT_API_TOKEN",
        "MAX_AUTH_TOKEN",
        "MAX_ACCESS_TOKEN",
        "OUTPUT_HF_TOKEN",
    ):
        assert is_sensitive_field(key), key
        assert object_contains_secrets({"env": {key: "secret-value-1"}}) is True
        assert redact_sensitive_fields({"env": {key: "secret-value-1"}}) == {}
    assert is_sensitive_field("VLLM_MAX_TOKEN") is False

    for key in (
        "api_token",
        "hf_token",
        "auth_token",
        "access_token",
        "secret_token",
        "bearer_token",
        "token",
    ):
        secret_obj = {"env": {key: "secret-value-1"}}
        assert object_contains_secrets(secret_obj) is True
        assert redact_sensitive_fields(secret_obj) == {}

    # Strict redaction zero FN
    for secret_text in (
        "Bearer mysecret",
        "Bearer deadbeef",
        "Bearer cafe",
        "Bearer abc",
        "Bearer X1",
        "Token mysecrettoken",
        "Token my-secret-token",
        "Basic adminpass",
        "Authorization: Bearer sk-123456",
    ):
        assert has_inline_auth_scheme(secret_text), secret_text
        assert redact_url_credentials(secret_text) == "[REDACTED_CREDENTIAL]", (
            secret_text
        )
        assert redact_error_payload({"message": secret_text}) == {
            "message": "[REDACTED_CREDENTIAL]"
        }, secret_text
        assert (
            redact_sensitive_fields({"cache_config": {"env": {"AUTH": secret_text}}})
            == {}
        )
        assert redact_sensitive_fields({"arguments": ["--header", secret_text]}) == {}
        assert (
            redact_sensitive_fields({"backend_parameters": ["--header", secret_text]})
            == {}
        )

    # Tier 2 zero FN
    for obj in (
        {"note": "Bearer mysecret"},
        {"description": "Authorization: Bearer sk-123456"},
        {"env": {"CUSTOM": "Bearer mysecret"}},
        {"env": {"CUSTOM": "Basic adminpass"}},
        {"headers": {"X-Auth": "Token my-secret-token"}},
        {"header": "Basic dXNlcjpwYXNz"},
        {"header": 'Digest username="alice", nonce="123"'},
        {"arguments": ["--header", "Bearer abc"]},
        {"backend_parameters": ["--header", "Basic adminpass"]},
        {"env": {"INPUT_API_TOKEN": "secret"}},
        {"description": "Basic dXNlcjpwYXNz"},
        {"description": "Token sk-123456"},
    ):
        assert object_contains_secrets(obj) is True, obj

    assert redact_url_credentials("Basic dXNlcjpwYXNz") == "[REDACTED_CREDENTIAL]"
    assert redact_url_credentials("Token abc123def") == "[REDACTED_CREDENTIAL]"
    assert redact_sensitive_fields(
        {
            "cache_config": {
                "env": {
                    "LOG_LEVEL": "INFO",
                    "AUTH_HDR": "Authorization: Bearer sk-123456",
                    "BASIC_HDR": "Basic dXNlcjpwYXNz",
                    "TOKEN_HDR": "Token abc123def",
                }
            }
        }
    ) == {"cache_config": {"env": {"LOG_LEVEL": "INFO"}}}
    with pytest.raises(ValidationError) as exc:
        enforce_private_if_secret_bearing(
            {"description": "Authorization: Bearer sk-123456"},
            path=eval_ok,
            is_private=False,
        )
    assert exc.value.details["reason"] == "verification_record_not_private"

    # End-to-end `deploy evaluate -f eval.yaml` with benign prose description in 0644 YAML
    _clear_gpustack_env(monkeypatch, tmp_path)
    monkeypatch.setenv("GPUSTACK_URL", "https://gpustack.example")
    monkeypatch.setenv("GPUSTACK_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/clusters":
            return httpx.Response(
                200,
                json={
                    "items": [{"id": 1, "name": "default"}],
                    "pagination": {"page": 1, "totalPage": 1},
                },
            )
        if request.url.path == "/v2/clusters/1":
            return httpx.Response(200, json={"id": 1, "name": "default"})
        if request.url.path == "/v2/model-evaluations":
            body = json.loads(request.content)
            assert body["model_specs"][0]["description"] == "Basic Qwen2.5 setup"
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "compatible": True,
                            "compatibility_messages": [],
                            "scheduling_messages": [],
                            "error": False,
                            "error_message": None,
                            "resource_claim": None,
                            "resource_claim_by_cluster_id": None,
                            "default_spec": body["model_specs"][0],
                        }
                    ]
                },
            )
        return httpx.Response(404, json={"message": "not found"})

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(base_url="https://gpustack.example", transport=transport)
    client = SimpleNamespace(
        http_client=SimpleNamespace(
            get_httpx_client=lambda: http_client,
            close=http_client.close,
        ),
        base_url="https://gpustack.example",
    )
    with patch("gpustack_ctl.core.context.build_client", return_value=client):
        code = main(["deploy", "evaluate", "-f", str(eval_ok), "--output", "json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["data"]["status"] == "compatible"

    # Challenge A & C: mid-string Basic/Token redaction and --env=KEY=VALUE argv flags
    assert (
        redact_url_credentials("401 Basic dXNlcjpwYXNz") == "401 [REDACTED_CREDENTIAL]"
    )
    assert redact_url_credentials("401 Basic adminpass") == "401 [REDACTED_CREDENTIAL]"
    assert redact_error_payload({"message": "Failed with Token my-secret-token"}) == {
        "message": "Failed with [REDACTED_CREDENTIAL]"
    }
    assert redact_error_payload({"message": "Failed with Token sk-123456"}) == {
        "message": "Failed with [REDACTED_CREDENTIAL]"
    }
    assert (
        redact_sensitive_fields({"backend_parameters": ["--env=API_KEY=secret"]}) == {}
    )
    assert object_contains_secrets({"arguments": ["--env=HF_TOKEN=hf_123"]}) is True
    assert (
        object_contains_secrets({"backend_parameters": ["--env=API_KEY=secret"]})
        is True
    )
    assert (
        object_contains_secrets(
            {"arguments": ["--env=VLLM_MAX_TOKEN=1024", "--dtype=bfloat16"]}
        )
        is False
    )


def test_validate_sort_by_rejects_leading_trailing_whitespace_and_control_chars() -> (
    None
):
    from gpustack_ctl.core.control_input import validate_sort_by

    for bad in ("name\t", " name", "name ", "name\n", "name\x7f", "- name"):
        with pytest.raises(ValidationError) as exc:
            validate_sort_by(bad, allowed_fields=["name", "id"])
        assert exc.value.details["reason"] == "invalid_sort_by"
        assert exc.value.details["request_outcome"] == "not_sent"


def test_capabilities_local_schema_command_filter_is_compact_by_default(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "capabilities",
                "--local",
                "--schema",
                "--command",
                "models",
                "--output",
                "json",
                "--no-input",
            ]
        )
        == 0
    )
    compact_raw = capsys.readouterr().out
    assert len(compact_raw.encode("utf-8")) < 100 * 1024
    compact_payload = json.loads(compact_raw)
    compact_cmds = compact_payload["data"]["environment"]["capabilities"]["cli"][
        "commands"
    ]
    assert compact_cmds
    assert all("options" not in entry for entry in compact_cmds)

    assert (
        main(
            [
                "capabilities",
                "--local",
                "--schema",
                "--command",
                "models",
                "--full-schema",
                "--output",
                "json",
                "--no-input",
            ]
        )
        == 0
    )
    full_payload = json.loads(capsys.readouterr().out)
    full_cmds = full_payload["data"]["environment"]["capabilities"]["cli"]["commands"]
    assert full_cmds
    assert all("options" in entry for entry in full_cmds)
