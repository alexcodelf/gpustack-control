"""Startup evidence is bounded, generation-bound, and never inferred from ready."""

from __future__ import annotations

import json
from contextlib import suppress
from types import SimpleNamespace

import httpx
import pytest

from gpustack_ctl.clients.gpustack_adapter import adapt_client
from gpustack_ctl.core.errors import CLIError
from gpustack_ctl.models.configuration_identity import configuration_revision
from gpustack_ctl.models.configuration_schema import schema_evidence
from gpustack_ctl.models.configuration_snapshot import create_snapshot
from gpustack_ctl.runtime.runtime_observation import (
    observe_current_runtime,
    read_runtime_evidence,
)
from gpustack_ctl.runtime.vllm_runtime import parse_startup
from tests.unit.configuration_support import (
    RUNTIME_PARAMETERS,
    legacy_model,
    schema_document,
    startup_logs,
)
from tests.unit.recovery_workflow_support import invoke, service

CONFIG = {"backend": "vLLM", "backend_parameters": RUNTIME_PARAMETERS}
INSTANCE = {
    "id": 20,
    "model_id": 10,
    "worker_id": 1,
    "created_at": "2026-09-25T00:00:00Z",
    "restart_count": 0,
    "pid": 20,
    "last_restart_time": None,
}


@pytest.mark.parametrize(
    "text,reason",
    [
        ("regular generation logs", "runtime_startup_record_missing"),
        (
            "unexpected format Initializing a V1 LLM engine (v0.28.0) with config: max_seq_len=262144",
            "runtime_startup_format_unrecognized",
        ),
        (
            startup_logs(262144) + startup_logs(262144),
            "runtime_startup_record_ambiguous",
        ),
    ],
)
def test_diagnostics_distinguish_missing_format_and_ambiguous(text, reason):
    result = parse_startup(CONFIG, text)
    assert result["status"] == "unknown"
    assert result["reason"] == reason


def test_missing_startup_gets_at_most_one_larger_window():
    calls = []

    def read(instance_id, *, tail, max_bytes):
        calls.append((instance_id, tail, max_bytes))
        return "generation log" if tail == 2000 else startup_logs(262144)

    result = read_runtime_evidence(
        SimpleNamespace(read_runtime_logs=read), CONFIG, [INSTANCE]
    )
    assert [c[1] for c in calls] == [2000, 10000]
    assert calls[1][2] == 2000000 - len("generation log")
    assert result[0]["generation"]["id"] == 20
    assert result[0]["log_observation"]["requests"] == 2
    assert result[0]["status"] == "matched"


@pytest.mark.parametrize(
    "first", [startup_logs(262144), startup_logs(131072), startup_logs(262144) * 2]
)
def test_match_mismatch_or_ambiguous_boot_never_triggers_second_window(first):
    calls = []

    def read(*args, **kwargs):
        calls.append(kwargs)
        return first

    with suppress(CLIError):
        read_runtime_evidence(
            SimpleNamespace(read_runtime_logs=read), CONFIG, [INSTANCE]
        )
    assert len(calls) == 1


def test_denied_logs_never_switch_target_or_retry():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(403)

    http = httpx.Client(
        base_url="https://gpu.example", transport=httpx.MockTransport(handler)
    )
    adapter = adapt_client(
        SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
    )
    with pytest.raises(CLIError) as caught:
        read_runtime_evidence(adapter, CONFIG, [INSTANCE])
    assert caught.value.details["reason"] == "runtime_log_request_failed"
    assert len(calls) == 1
    assert calls[0].url.params["previous"] == "false"


def test_runtime_log_byte_limit_rejects_before_parsing():
    http = httpx.Client(
        base_url="https://gpu.example",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, text="x" * 101)
        ),
    )
    adapter = adapt_client(
        SimpleNamespace(http_client=SimpleNamespace(get_httpx_client=lambda: http))
    )
    with pytest.raises(CLIError) as caught:
        adapter.read_runtime_logs(20, tail=2000, max_bytes=100)
    assert caught.value.details["reason"] == "runtime_log_byte_limit"


def test_new_generation_during_observation_is_not_proven(monkeypatch):
    import gpustack_ctl.runtime.runtime_observation as module

    model = legacy_model()
    model.update(
        backend="vLLM",
        backend_parameters=RUNTIME_PARAMETERS,
        replicas=1,
        ready_replicas=1,
    )
    revision = configuration_revision(
        model, schema=schema_evidence(schema_document(), "https://gpu.example")
    )
    instance = {**INSTANCE, "state": "running"}
    observations = iter(
        [(model, [instance]), (model, [{**instance, "restart_count": 1}])]
    )
    monkeypatch.setattr(
        module, "observe_target", lambda *args, **kwargs: next(observations)
    )
    monkeypatch.setattr(module, "read_runtime_evidence", lambda *args, **kwargs: [])
    with pytest.raises(CLIError) as caught:
        observe_current_runtime(object(), identity={"model_id": 10}, revision=revision)
    assert caught.value.details["reason"] == "runtime_generation_changed"


@pytest.mark.parametrize("change", ["timestamp", "generation", "binding", "checks"])
def test_only_acquisition_metadata_is_excluded_from_fresh_comparison(change):
    from copy import deepcopy

    from gpustack_ctl.runtime.runtime_configuration import same_runtime_observation

    before = {
        "binding": {"configuration_revision_hash": "a"},
        "instances": [
            {
                "generation": dict(INSTANCE),
                "checks": [{"field": "max-model-len", "status": "matched"}],
                "log_observation": {"observed_at": "first", "windows": []},
            }
        ],
    }
    after = deepcopy(before)
    if change == "timestamp":
        after["instances"][0]["log_observation"] = {
            "observed_at": "later",
            "windows": [1],
        }
    elif change == "generation":
        after["instances"][0]["generation"]["restart_count"] = 1
    elif change == "binding":
        after["binding"]["configuration_revision_hash"] = "b"
    else:
        after["instances"][0]["checks"][0]["status"] = "unknown"
    assert same_runtime_observation(before, after) is (change == "timestamp")


def test_runtime_result_destination_failure_prevents_remote_reads(tmp_path):
    model = legacy_model()
    model.update(backend="vLLM", backend_parameters=RUNTIME_PARAMETERS)
    client, _, calls = service(model, schema_document())
    snapshot = tmp_path / "snapshot.json"
    create_snapshot(
        client,
        route_name="demo",
        model_id=10,
        server_url="https://gpu.example",
        organization_id=None,
        path=str(snapshot),
    )
    destination = tmp_path / "runtime.json"
    destination.write_text("existing")
    calls.clear()
    code, _, _ = invoke(
        client,
        [
            "models",
            "runtime",
            "observe",
            "--snapshot-file",
            str(snapshot),
            "--result-file",
            str(destination),
        ],
    )
    assert code != 0
    assert destination.read_text() == "existing"
    assert not calls


@pytest.mark.parametrize(
    "extra,unverified",
    [
        ([], []),
        (["--enable-prefix-caching"], ["enable-prefix-caching"]),
        (["--enable-prefix-caching", "--seed=42"], ["enable-prefix-caching", "seed"]),
        (["--native-option", "value", "--seed", "42"], ["native-option", "seed"]),
        (["--native-option", "-0.25"], ["native-option"]),
        (["--native-option", "value", "--max-model-len", "262144"], ["native-option"]),
    ],
)
def test_fresh_observation_is_saved_not_reused_and_env_scope_is_explicit(
    tmp_path, extra, unverified
):
    model = legacy_model()
    model.update(
        backend="vLLM",
        backend_parameters=[*extra, *RUNTIME_PARAMETERS[1:]]
        if "--max-model-len" in extra
        else [*extra, *RUNTIME_PARAMETERS],
        env={"OMP_NUM_THREADS": "1"},
        replicas=1,
        ready_replicas=1,
    )
    client, _, calls = service(model, schema_document())
    snapshot = tmp_path / "snapshot.json"
    create_snapshot(
        client,
        route_name="demo",
        model_id=10,
        server_url="https://gpu.example",
        organization_id=None,
        path=str(snapshot),
    )
    destination = tmp_path / "runtime.json"
    code, result, _ = invoke(
        client,
        [
            "models",
            "runtime",
            "observe",
            "--snapshot-file",
            str(snapshot),
            "--result-file",
            str(destination),
        ],
    )
    assert code == 0
    proof = result["data"]["runtime_configuration"]
    assert proof["unverified_runtime_fields"] == ["env.OMP_NUM_THREADS"] + [
        "backend_parameters." + name for name in unverified
    ]
    assert proof["status"] == "matched"
    assert proof["scope"] == "explicit_vllm_backend_parameters_and_speculation"
    checked = {
        check["field"]
        for instance in proof["instances"]
        for check in instance["checks"]
    }
    assert "enable-prefix-caching" not in checked
    assert "seed" not in checked
    assert "max-model-len" in checked
    assert "native-option" not in checked
    from gpustack_ctl.models.configuration_snapshot import load_snapshot
    from gpustack_ctl.runtime.runtime_configuration import runtime_evidence_matches

    baseline = load_snapshot(str(snapshot))
    assert runtime_evidence_matches(
        proof,
        identity=baseline["identity"],
        revision=baseline["configuration_revision"],
    )
    assert destination.stat().st_mode & 0o077 == 0
    saved = json.loads(destination.read_text())
    assert saved["data"]["runtime_configuration"] == proof
    assert all(c.method == "GET" for c in calls)
