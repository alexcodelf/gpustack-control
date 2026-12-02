from argparse import Namespace
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from gpustack_ctl.cli import main
from tests.unit.cli_runtime_support import RuntimeService, http_cli

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("selector", [["--id", "10"], ["demo"]])
def test_wait_uses_observed_route_when_deployment_name_differs(tmp_path, selector):
    service = RuntimeService()
    service.model["name"] = "deployment"
    if selector == ["demo"]:
        selector = ["deployment"]

    def handler(request):
        if request.url.path == "/v2/models":
            return httpx.Response(
                200,
                json={
                    "items": [service.model],
                    "pagination": {
                        "page": 1,
                        "perPage": 100,
                        "total": 1,
                        "totalPage": 1,
                    },
                },
            )
        return service.handler(request)

    with http_cli(tmp_path, SimpleNamespace(handler=handler)) as (_, cli, _):
        result = cli("models", "wait", *selector, "--wait-timeout", "0")
    assert result["data"]["route"]["route_id"] == 7
    assert result["data"]["route"]["name"] == "demo"


def test_projection_of_null_is_value_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("GPUSTACK_URL", raising=False)
    monkeypatch.delenv("GPUSTACK_API_KEY", raising=False)
    assert main(["config", "get", "--output", "json", "--jq", ".data.profile"]) == 0
    assert capsys.readouterr().out == "\n"


def test_invalid_projection_stops_before_dispatch(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    with patch("gpustack_ctl.cli.create_context") as context:
        assert (
            main(["config", "get", "--output", "json", "--jq", ".data | unknown_func"])
            == 2
        )
        context.assert_not_called()
    assert "unsupported_path" in capsys.readouterr().out


def test_missing_projection_preserves_completed_write(capsys):
    from gpustack_ctl.output import render_success

    payload = render_success(
        summary="Created route.",
        data={"id": 42, "remote_write": True},
        meta={"result_file": "/private/receipt.json"},
    )
    ctx = SimpleNamespace(settings=None, pretty=False)
    with (
        patch("gpustack_ctl.cli.create_context", return_value=ctx),
        patch("gpustack_ctl.cli.routes.handle_create", return_value=payload) as write,
    ):
        assert (
            main(
                [
                    "routes",
                    "create",
                    "--name",
                    "demo",
                    "--yes",
                    "--output",
                    "json",
                    "--jq",
                    ".data.absent",
                ]
            )
            == 2
        )
        write.assert_called_once()
    import json

    result = json.loads(capsys.readouterr().out)
    assert result["data"] == payload["data"]
    assert result["errors"][0]["details"]["operation_completed"] is True
    assert (
        result["errors"][0]["details"]["operation_meta"]["result_file"]
        == "/private/receipt.json"
    )


def test_restart_handler_delegates_to_model_workflow(capsys):
    from gpustack_ctl.commands.models import handle_restart

    args = Namespace(
        model_id=7,
        name=None,
        route=None,
        wait_timeout=1,
        wait_interval=0.001,
        progress="quiet",
    )
    ctx = SimpleNamespace(
        settings=None, pretty=False, client_builder=lambda _: object()
    )
    data = {
        "restart": {
            "previous_replicas": 3,
            "stopped": {"model_after": {"replicas": 0}},
            "resumed": {"model_after": {"name": "demo", "replicas": 3}},
            "readiness": {"wait": {"completed": True}},
        }
    }
    with (
        patch(
            "gpustack_ctl.commands.models.restart_model", return_value=(data, [])
        ) as run,
        patch("gpustack_ctl.commands.models.WaitProgress", return_value=nullcontext()),
    ):
        payload = handle_restart(args, ctx)
    assert payload["ok"] is True
    assert payload["data"] == data
    assert "replicas=3" in payload["summary"]
    assert "progress_callback" in run.call_args.kwargs


def test_models_benchmark_supports_progress_for_single_and_trials(monkeypatch):
    import io

    from gpustack_ctl.cli import build_parser
    from gpustack_ctl.commands.models import handle_benchmark
    from gpustack_ctl.core.config import Settings
    from gpustack_ctl.models.observation_output import WaitProgress

    parsed = build_parser().parse_args(
        ["models", "benchmark", "demo", "-f", "prompts.txt", "--progress", "plain"]
    )
    assert parsed.progress == "plain"

    ctx = SimpleNamespace(
        settings=Settings("https://demo.invalid", None, None),
        pretty=False,
        client_builder=lambda _: object(),
    )

    single_report = {
        "run_status": "succeeded",
        "counts": {"planned": 1, "succeeded": 1, "failed": 0, "cancelled": 0},
        "benchmark_success": True,
        "termination_reason": "completed",
    }
    captured_entries: list[dict] = []

    class RecordingWaitProgress(WaitProgress):
        def __call__(self, entry: dict) -> None:
            captured_entries.append(dict(entry))
            super().__call__(entry)

    def fake_run_benchmark(client, *, on_progress=None, **kwargs):
        assert on_progress is not None
        on_progress("Inspecting route demo")
        on_progress("Warmup 1 sample")
        on_progress("Benchmarking 1 iteration (1 request, concurrency=1)")
        on_progress("Verifying deployment configuration")
        return dict(single_report), []

    single_args = Namespace(
        route="demo",
        prompts_file="prompts.txt",
        iterations=1,
        concurrency=1,
        warmup=1,
        max_tokens=16,
        timeout=10.0,
        max_response_bytes=None,
        max_duration=30.0,
        require_success=False,
        result_file=None,
        api_key_stdin=False,
        api_key_file=None,
        snapshot_file=None,
        runtime_plan_file=None,
        runtime_receipt_file=None,
        apply_result_file=None,
        rollout_file=None,
        trials=1,
        trial_seconds=30.0,
        cache_policy="uncontrolled",
        allow_sample_failures=False,
        progress="quiet",
    )

    stream = io.StringIO()
    with (
        patch(
            "gpustack_ctl.inference.benchmark.load_prompts_file",
            return_value=(["hello"], "sha256:abc"),
        ),
        patch(
            "gpustack_ctl.commands.models.load_inference_key",
            return_value=("secret", "flag"),
        ),
        patch("gpustack_ctl.commands.models.run_benchmark", fake_run_benchmark),
        patch(
            "gpustack_ctl.commands.models.WaitProgress",
            lambda mode, **kw: RecordingWaitProgress(mode, stream=stream, **kw),
        ),
    ):
        payload = handle_benchmark(single_args, ctx)

    assert payload["ok"] is True
    assert [e["phase"] for e in captured_entries] == [
        "inspecting",
        "warmup",
        "benchmarking",
        "verifying",
    ]

    # Legacy patched run_benchmark without on_progress must also still work cleanly.
    def legacy_run_benchmark(client, **kwargs):
        assert "on_progress" not in kwargs
        return dict(single_report), []

    with (
        patch(
            "gpustack_ctl.inference.benchmark.load_prompts_file",
            return_value=(["hello"], "sha256:abc"),
        ),
        patch(
            "gpustack_ctl.commands.models.load_inference_key",
            return_value=("secret", "flag"),
        ),
        patch("gpustack_ctl.commands.models.run_benchmark", legacy_run_benchmark),
        patch("gpustack_ctl.commands.models.WaitProgress", return_value=nullcontext()),
    ):
        assert handle_benchmark(single_args, ctx)["ok"] is True

    # Trials path also receives on_progress.
    trial_entries: list[dict] = []

    class RecordingTrialsWaitProgress(WaitProgress):
        def __call__(self, entry: dict) -> None:
            trial_entries.append(dict(entry))
            super().__call__(entry)

    def fake_run_trials(client, *, on_progress=None, **kwargs):
        assert on_progress is not None
        on_progress("Trial 1/2: observing runtime")
        on_progress("Trial 1/2: measuring runtime")
        return {"trial_success": True, "trials": []}, []

    trials_args = Namespace(
        **{**vars(single_args), "snapshot_file": "snap.json", "trials": 2}
    )
    with (
        patch(
            "gpustack_ctl.commands.models.load_verification_record",
            return_value={"identity": {"route_name": "demo"}},
        ),
        patch("gpustack_ctl.models.configuration_snapshot.validate_snapshot"),
        patch(
            "gpustack_ctl.inference.benchmark.load_prompts_file",
            return_value=(["hello"], "sha256:abc"),
        ),
        patch(
            "gpustack_ctl.commands.models.load_inference_key",
            return_value=("secret", "flag"),
        ),
        patch("gpustack_ctl.commands.models.run_trials", fake_run_trials),
        patch(
            "gpustack_ctl.commands.models.WaitProgress",
            lambda mode, **kw: RecordingTrialsWaitProgress(mode, stream=stream, **kw),
        ),
    ):
        trial_payload = handle_benchmark(trials_args, ctx)

    assert trial_payload["ok"] is True
    assert [e["phase"] for e in trial_entries] == [
        "trial-1-observing",
        "trial-1-measuring",
    ]


def test_models_files_reuses_single_client():
    from gpustack_ctl.commands._models_files import handle_files

    client = object()
    build_calls = 0

    def builder(_settings):
        nonlocal build_calls
        build_calls += 1
        return client

    adapter = SimpleNamespace(
        list_items_json=lambda *_a, **_kw: [
            {"id": 1, "worker_id": 2, "state": "ready", "resolved_paths": ["/m"]}
        ]
    )
    list_clients: list[object] = []

    def fake_list_deployed(passed_client):
        list_clients.append(passed_client)
        return {"models": []}, []

    ctx = SimpleNamespace(settings=None, pretty=False, client_builder=builder)
    args = Namespace(limit=20, search=None, worker_id=None, ready_only=False)
    with (
        patch(
            "gpustack_ctl.clients.gpustack_adapter.adapt_client", return_value=adapter
        ),
        patch(
            "gpustack_ctl.models.model_management.list_deployed_models",
            fake_list_deployed,
        ),
    ):
        payload = handle_files(args, ctx)

    assert payload["ok"] is True
    assert build_calls == 1
    assert list_clients == [client]


def test_models_logs_download_none_destination_raises_validation_error():
    from gpustack_ctl.commands.models import handle_logs
    from gpustack_ctl.core.errors import ValidationError

    ctx = SimpleNamespace(
        settings=None, pretty=False, client_builder=lambda _: object()
    )
    args = Namespace(
        download_to="out.log",
        source="stdout",
        worker_id=None,
        container=None,
        previous=False,
        follow=False,
        grep=None,
        grep_context=0,
        offset=None,
        limit=None,
        tail=None,
    )
    with patch(
        "gpustack_ctl.commands.models.validate_log_download_options",
        return_value=(None, "stdout"),
    ):
        with pytest.raises(ValidationError) as exc_info:
            handle_logs(args, ctx)
    assert exc_info.value.details["reason"] == "invalid_download_path"
