"""Regression tests for CLI UX improvements uncovered during live dogfooding."""

from __future__ import annotations

import json
from io import StringIO
from unittest.mock import patch

import pytest

from gpustack_ctl.cli import _suggest_for_error, build_parser, main
from gpustack_ctl.commands.completion import completion_words
from gpustack_ctl.core.errors import APIError, UserActionRequiredError, ValidationError
from gpustack_ctl.deploy.wait_progress import build_diagnostics_progress_entry
from gpustack_ctl.models.configuration_snapshot import read_snapshot_target
from gpustack_ctl.models.observation_output import WaitProgress, _instance_line
from gpustack_ctl.output import emit, render_error
from gpustack_ctl.output.projection import project_response
from gpustack_ctl.output.rendering import wide_output_scope, write_table
from gpustack_ctl.runtime.runtime_evidence import analyze_runtime_evidence

pytestmark = pytest.mark.slow


class _FakeTTY(StringIO):
    def __init__(self, *, columns: int = 80) -> None:
        super().__init__()
        self.columns = columns

    def isatty(self) -> bool:
        return True


def test_wait_timeout_pretty_collapses_consecutive_identical_progress_entries():
    progress = (
        [{"phase": "downloading", "message": "Model files are still downloading."}] * 3
        + [{"phase": "starting", "message": "Model runtime is starting."}] * 56
        + [{"phase": "timeout", "message": "Waiting for deployment readiness."}]
    )
    payload = render_error(
        APIError(
            "Timed out waiting for model.",
            code="wait_timeout",
            details={
                "model": {"id": 10, "name": "demo", "replicas": 1, "ready_replicas": 0},
                "route": {"name": "demo", "target_count": 1, "ready_target_count": 0},
                "wait": {
                    "attempts": 60,
                    "timeout_seconds": 120,
                    "model_ready": False,
                    "route_ready": False,
                },
                "progress": progress,
            },
        ),
        meta={"command": "gpustackctl models wait"},
    )
    # JSON retains the full uncollapsed array.
    assert len(payload["errors"][0]["details"]["progress"]) == 60

    stream = StringIO()
    emit(payload, pretty=True, stream=stream)
    rendered = stream.getvalue()
    assert "- downloading (x3): Model files are still downloading.\n" in rendered
    assert "- starting (x56): Model runtime is starting.\n" in rendered
    assert "- timeout: Waiting for deployment readiness.\n" in rendered
    assert rendered.count("Model runtime is starting.") == 1


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish", "powershell"])
def test_completion_accepts_positional_shell_and_global_flags(shell, capsys):
    assert main(["completion", shell]) == 0
    positional_out = capsys.readouterr().out
    assert main(["completion", "--shell", shell]) == 0
    flag_out = capsys.readouterr().out
    assert positional_out == flag_out
    assert main(["completion", shell, "--no-input"]) == 0
    assert capsys.readouterr().out == flag_out


@pytest.mark.parametrize(
    "argv",
    [
        ["completion"],
        ["completion", "words"],
        ["completion", "tcsh"],
        ["completion", "bash", "zsh"],
        ["completion", "--shell", "bash", "zsh"],
    ],
)
def test_completion_rejects_missing_unknown_or_conflicting_shells(argv, capsys):
    assert main([*argv, "-o", "json"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["errors"][0]["code"] == "argument_error"


def test_completion_offers_public_shell_names_for_positional():
    parser = build_parser(prog="gpustackctl")
    assert completion_words(parser, ["completion", ""]) == [
        "bash",
        "fish",
        "powershell",
        "zsh",
    ]
    assert completion_words(parser, ["completion", "z"]) == ["zsh"]


def test_snapshot_show_accepts_positional_or_flag_and_rejects_conflict(capsys):
    parser = build_parser()
    pos = parser.parse_args(["models", "snapshot", "show", "baseline.json"])
    short = parser.parse_args(["models", "snapshot", "show", "-f", "baseline.json"])
    long = parser.parse_args(
        ["models", "snapshot", "show", "--snapshot-file", "baseline.json"]
    )
    assert vars(pos) == vars(short) == vars(long)
    assert (
        main(["models", "snapshot", "show", "a.json", "-f", "b.json", "-o", "json"])
        == 2
    )
    assert json.loads(capsys.readouterr().out)["errors"][0]["code"] == "argument_error"


def test_id_and_timeout_aliases_match_canonical_dests(capsys):
    parser = build_parser()
    assert vars(
        parser.parse_args(["deploy", "plan", "--id", "10", "-f", "changes.json"])
    ) == vars(
        parser.parse_args(["deploy", "plan", "--model-id", "10", "-f", "changes.json"])
    )
    assert vars(
        parser.parse_args(["models", "snapshot", "create", "demo", "--id", "10"])
    ) == vars(
        parser.parse_args(["models", "snapshot", "create", "demo", "--model-id", "10"])
    )
    assert vars(
        parser.parse_args(["models", "wait", "demo", "--timeout", "120"])
    ) == vars(parser.parse_args(["models", "wait", "demo", "--wait-timeout", "120"]))
    assert vars(
        parser.parse_args(["models", "restart", "demo", "--timeout", "900", "--yes"])
    ) == vars(
        parser.parse_args(
            ["models", "restart", "demo", "--wait-timeout", "900", "--yes"]
        )
    )

    with patch("gpustack_ctl.cli.create_context") as create:
        assert main(["models", "snapshot", "create", "-o", "json"]) == 2
        create.assert_not_called()
    assert json.loads(capsys.readouterr().out)["errors"][0]["code"] == "argument_error"


def test_snapshot_create_resolves_single_route_from_model_id_and_rejects_ambiguity(
    tmp_path,
):
    from tests.unit.cli_runtime_support import RuntimeService, http_cli

    with http_cli(tmp_path, RuntimeService()) as (service, cli, _):
        snap_path = tmp_path / "by-id.json"
        created = cli(
            "models",
            "snapshot",
            "create",
            "--id",
            str(service.model["id"]),
            "--save-to",
            str(snap_path),
        )
        assert (
            created["data"]["snapshot"]["identity"]["model_id"] == service.model["id"]
        )
        assert created["data"]["snapshot"]["identity"]["route_name"] == "demo"

        shown = cli("models", "snapshot", "show", str(snap_path))
        assert shown["data"]["snapshot"]["identity"]["model_id"] == service.model["id"]

    class _AmbiguousAdapter:
        def list_items_json(self, resource, **_kwargs):
            assert resource == "model_route_targets"
            return [
                {"id": 301, "route_id": 201, "model_id": 10},
                {"id": 302, "route_id": 202, "model_id": 10},
            ]

    with (
        patch(
            "gpustack_ctl.models.configuration_snapshot.adapt_client",
            return_value=_AmbiguousAdapter(),
        ),
        pytest.raises(UserActionRequiredError) as excinfo,
    ):
        read_snapshot_target(
            object(),
            route_name=None,
            model_id=10,
            server_url="https://gpu.example",
            organization_id=None,
        )
    assert excinfo.value.details["reason"] == "snapshot_route_ambiguous"


def test_wide_option_disables_narrow_tty_table_truncation(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    full_name = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
    narrow_tty = _FakeTTY(columns=48)
    write_table(
        narrow_tty,
        headers=("ID", "NAME", "VENDOR"),
        rows=[("worker:cuda:0", full_name, "nvidia")],
    )
    assert "..." in narrow_tty.getvalue()

    wide_tty = _FakeTTY(columns=48)
    with wide_output_scope(True):
        write_table(
            wide_tty,
            headers=("ID", "NAME", "VENDOR"),
            rows=[("worker:cuda:0", full_name, "nvidia")],
        )
    rendered = wide_tty.getvalue()
    assert full_name in rendered
    assert "..." not in rendered

    parser = build_parser()
    assert parser.parse_args(["--wide", "gpu-devices", "list"]).wide is True
    assert parser.parse_args(["gpu-devices", "list", "--wide"]).wide is True


def test_jq_missing_field_includes_bounded_available_keys():
    envelope = {
        "ok": True,
        "data": {"models": [], "count": 0, "filters": {}},
        "errors": [],
        "meta": {},
    }
    with pytest.raises(ValidationError) as excinfo:
        project_response(envelope, path=".data.items")
    assert excinfo.value.details["reason"] == "missing_field"
    assert excinfo.value.details["available_keys"] == ["count", "filters", "models"]
    assert "available_keys_truncated" not in excinfo.value.details

    large_envelope = {
        "ok": True,
        "data": {f"k{idx:02d}": idx for idx in range(25)},
        "errors": [],
        "meta": {},
    }
    with pytest.raises(ValidationError) as large_exc:
        project_response(large_envelope, path=".data.absent")
    assert len(large_exc.value.details["available_keys"]) == 20
    assert large_exc.value.details["available_keys_truncated"] is True


def test_cold_start_progress_labels_files_and_defers_unpropagated_readiness():
    assert (
        _instance_line({"id": 7, "state": "downloading", "download_progress": 15.0})
        == "  instance 7: downloading 15.00%"
    )
    assert (
        _instance_line({"id": 297, "state": "starting", "download_progress": 100.0})
        == "  instance 297: starting (files 100.00%)"
    )
    stream = StringIO()
    with WaitProgress("plain", pretty=True, stream=stream, label="wait") as display:
        display(
            {
                "phase": "starting",
                "elapsed_seconds": 10,
                "download_progress": 100.0,
                "ready_replicas": 0,
                "expected_replicas": 1,
                "instances": [
                    {"id": 297, "state": "starting", "download_progress": 100.0}
                ],
            }
        )
    text = stream.getvalue()
    assert "100.00% (files)" in text
    assert "instance 297: starting (files 100.00%)" in text

    # Early container provisioning and weight loading without engine/server completion
    # stays in 'starting' instead of claiming unpropagated readiness.
    early_logs = "\n".join(
        [
            "Model files are ready.",
            "Creating vLLM container workload: demo-inst",
            "Finished provisioning model instance demo-inst",
            "Model loading took 0.94 GiB memory and 1.2 seconds",
        ]
    )
    selected = {"id": 297, "state": "starting", "download_progress": 100.0}
    early_analysis = analyze_runtime_evidence(
        log_text=early_logs, selected_instance=selected
    )
    assert early_analysis["probable_causes"] == []
    diag_entry = build_diagnostics_progress_entry(
        attempt=3,
        elapsed_seconds=10.0,
        diagnostics={"selected_instance": selected, "analysis": early_analysis},
    )
    assert diag_entry is not None
    assert diag_entry["phase"] == "starting"

    # Once engine initialization / server startup completes, unpropagated readiness fires.
    ready_logs = early_logs + "\nApplication startup complete."
    ready_analysis = analyze_runtime_evidence(
        log_text=ready_logs, selected_instance=selected
    )
    assert [c["code"] for c in ready_analysis["probable_causes"]] == [
        "runtime_readiness_not_reported"
    ]


@pytest.mark.parametrize(
    ("noun", "expected"),
    [
        ("model-files", ["models files"]),
        ("model_files", ["models files"]),
        ("model-instances", ["instances", "models status", "models logs"]),
        ("model_instances", ["instances", "models status", "models logs"]),
        ("model-evaluations", ["deploy evaluate"]),
        ("model-routes", ["routes"]),
        ("model-route-targets", ["route-targets"]),
    ],
)
def test_top_level_resource_nouns_suggest_canonical_commands(noun, expected, capsys):
    root = build_parser()
    found = _suggest_for_error(
        f"argument command: invalid choice: '{noun}' (choose from deploy, models)",
        root,
    )
    assert found == (expected, True)
    assert main([noun, "list", "-o", "json"]) == 2
    summary = json.loads(capsys.readouterr().out)["summary"]
    assert f"did you mean {' or '.join(expected)}?" in summary


def test_runtime_synced_meta_max_model_len_reconciles_only_configured_length():
    from gpustack_ctl.models.configuration_identity import (
        compare_configuration_revisions,
        configuration_revision,
    )
    from tests.unit.configuration_support import RUNTIME_METADATA, complete_model

    base = complete_model()
    base.update(
        backend="vLLM",
        backend_parameters=["--enforce-eager", "--max-model-len=8192"],
        meta={**RUNTIME_METADATA, "max_model_len": 4096},
    )
    expected = configuration_revision(base)

    # Worker serve_manager updates model.meta['max_model_len'] once the 8192 instance runs.
    synced_model = dict(base)
    synced_model["meta"] = {**RUNTIME_METADATA, "max_model_len": 8192}
    observed = configuration_revision(synced_model)

    assert compare_configuration_revisions(expected, observed) == {
        "status": "mismatched",
        "fields": ["meta"],
    }
    assert compare_configuration_revisions(
        expected, observed, allow_runtime_meta_sync=True
    ) == {"status": "matched", "fields": []}

    # Any value other than configured --max-model-len or any provenance drift still fails.
    wrong_len = dict(base)
    wrong_len["meta"] = {**RUNTIME_METADATA, "max_model_len": 16384}
    assert compare_configuration_revisions(
        expected, configuration_revision(wrong_len), allow_runtime_meta_sync=True
    ) == {"status": "mismatched", "fields": ["meta"]}

    tampered = dict(base)
    tampered["meta"] = {
        **RUNTIME_METADATA,
        "gpustack_control_selection": "fallback",
        "max_model_len": 8192,
    }
    assert compare_configuration_revisions(
        expected, configuration_revision(tampered), allow_runtime_meta_sync=True
    ) == {"status": "mismatched", "fields": ["meta"]}


def test_dogfood_json_flag_hint_and_jq_object_literal_error(capsys):
    assert main(["models", "list", "--json", "-o", "json"]) == 2
    err = json.loads(capsys.readouterr().out)
    assert "--output json" in err["summary"]

    assert (
        main(
            [
                "capabilities",
                "--local",
                "--jq",
                "{id: .data.environment.capabilities}",
                "--output",
                "json",
            ]
        )
        == 2
    )
    jq_err = json.loads(capsys.readouterr().out)
    assert "object-literal" in jq_err["summary"].lower() or "{...}" in jq_err["summary"]


def test_dogfood_sort_by_only_exposed_on_order_by_supported_list_commands():
    root = build_parser()

    def _find(path):
        p = root
        for part in path:
            sub = next(a for a in p._actions if type(a).__name__ == "_SubParsersAction")
            p = sub.choices[part]
        return p

    for path in (
        ("instances", "list"),
        ("backends", "list"),
        ("models", "catalog"),
        ("models", "pd-modes"),
        ("models", "draft-models"),
    ):
        leaf = _find(path)
        assert "--sort-by" not in leaf._option_string_actions, path

    for path in (
        ("models", "list"),
        ("models", "files"),
        ("models", "my-models"),
        ("routes", "list"),
        ("route-targets", "list"),
        ("model-providers", "list"),
        ("api-keys", "list"),
        ("clusters", "list"),
        ("workers", "list"),
        ("gpu-devices", "list"),
    ):
        leaf = _find(path)
        assert "--sort-by" in leaf._option_string_actions, path


def test_dogfood_instances_list_model_mutex_returns_argument_error(capsys):
    assert (
        main(["instances", "list", "--model", "demo", "--model-id", "5", "-o", "json"])
        == 2
    )
    err = json.loads(capsys.readouterr().out)
    assert err["errors"][0]["code"] == "argument_error"
