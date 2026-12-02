"""Native serialization, lifecycle operations and runtime proof are distinct."""

from __future__ import annotations

import json

import pytest

from tests.unit.cli_runtime_support import save
from tests.unit.recovery_workflow_support import invoke
from tests.unit.rollout_support import Service


@pytest.mark.parametrize(
    "backend,parameters,reason",
    [
        ("vLLM", ["--max-model-len=131072", "--tool-call-parser=hermes"], None),
        (
            "SGLang",
            [
                "--context-length=131072",
                "--mem-fraction-static=0.8",
                "--tool-call-parser=qwen3_coder",
            ],
            None,
        ),
        (
            "vLLM",
            ["--tool-call-parser=unreviewed_parser"],
            None,
        ),
        ("SGLang", ["--api-key=do-not-print-me"], "redacted_secret"),
    ],
)
def test_snapshot_reports_coverage_without_mislabeling_backend_support(
    tmp_path, backend, parameters, reason
):
    service = Service()
    service.model.update(backend=backend, backend_parameters=parameters)
    path = tmp_path / "baseline.json"
    code, result, _ = invoke(
        service.client,
        ["models", "snapshot", "create", "--route", "demo", "--save-to", str(path)],
    )
    assert code == 0, result
    snapshot = result["data"]["snapshot"]
    assert snapshot["missing_field_reasons"].get("backend_parameters") == reason
    if reason is None:
        assert snapshot["configuration"]["backend_parameters"] == parameters
    else:
        assert not snapshot["restoration_complete"]
        assert "backend_parameters" not in snapshot["configuration"]
    if reason is None:
        assert snapshot["configuration"]["backend_parameters"] == parameters
    assert "do-not-print-me" not in json.dumps(result)
    assert all(r.method == "GET" for r in service.calls)


def test_sglang_rollout_plan_does_not_claim_vllm_runtime_verification(tmp_path):
    service = Service()
    service.model.update(
        backend="SGLang", backend_parameters=["--context-length=131072"]
    )
    baseline = tmp_path / "baseline.json"
    code, value, _ = invoke(
        service.client,
        ["models", "snapshot", "create", "--route", "demo", "--save-to", str(baseline)],
    )
    assert code == 0
    code, value, _ = invoke(
        service.client, ["models", "restore-plan", "--snapshot-file", str(baseline)]
    )
    assert code == 0, value
    assert value["data"]["plan"]["change_effect"]["verification_scope"] is None
    plan = save(tmp_path / "plan.json", value)
    code, value, _ = invoke(
        service.client, ["deploy", "apply", "--plan-file", plan, "--confirm"]
    )
    assert code == 0, value
    receipt = save(tmp_path / "apply.json", value)
    service.calls.clear()
    code, result, _ = invoke(
        service.client,
        [
            "models",
            "rollout",
            "plan",
            "--plan-file",
            plan,
            "--apply-result-file",
            receipt,
            "--save-to",
            str(tmp_path / "rollout.json"),
        ],
    )
    assert code == 0, result
    assert result["data"]["remote_write"] is False
    assert all(r.method == "GET" for r in service.calls)
    code, result, _ = invoke(
        service.client,
        ["models", "runtime", "observe", "--snapshot-file", str(baseline)],
    )
    assert code == 6, result
    assert (
        result["errors"][0]["details"]["reason"] == "runtime_verification_unsupported"
    )


def test_unreviewed_option_survives_snapshot_for_its_own_backend(tmp_path):
    """An unknown engine flag is configuration, not an error to repair."""
    service = Service()
    service.model.update(
        backend="vLLM",
        backend_parameters=["--enable-prefix-caching", "--max-model-len=8192"],
    )
    path = tmp_path / "baseline.json"
    code, result, _ = invoke(
        service.client,
        ["models", "snapshot", "create", "--route", "demo", "--save-to", str(path)],
    )
    assert code == 0, result
    snapshot = result["data"]["snapshot"]
    assert snapshot["restoration_complete"] is True
    assert snapshot["configuration"]["backend_parameters"] == [
        "--enable-prefix-caching",
        "--max-model-len=8192",
    ]


@pytest.mark.parametrize("backend", ["vLLM", "SGLang", "vllm-a2-custom", "xLLM-custom"])
def test_snapshot_restores_native_options_without_inferring_backend_support(
    tmp_path, backend
):
    parameters = [
        "--max-model-len",
        "8192",
        "--native-option",
        "original value",
        "--reasoning-parser",
        "new_engine_parser",
        "--kv-cache-dtype=new_engine_dtype",
    ]
    service = Service()
    service.model.update(backend=backend, backend_parameters=list(parameters))
    path = tmp_path / "baseline.json"
    code, result, _ = invoke(
        service.client,
        ["models", "snapshot", "create", "--route", "demo", "--save-to", str(path)],
    )
    assert code == 0, result
    snapshot = result["data"]["snapshot"]
    assert snapshot["restoration_complete"] is True
    assert snapshot["configuration"]["backend_parameters"] == parameters
    service.model["backend_parameters"] = ["--native-option=changed"]
    plan_path = tmp_path / "restore.json"
    code, result, _ = invoke(
        service.client,
        [
            "models",
            "restore-plan",
            "--snapshot-file",
            str(path),
            "--save-to",
            str(plan_path),
        ],
    )
    assert code == 0, result
    code, result, _ = invoke(
        service.client,
        ["deploy", "apply", "--plan-file", str(plan_path), "--confirm"],
    )
    assert code == 0, result
    assert result["data"]["verification"]["configuration"] == "matched"
    assert service.model["backend_parameters"] == parameters
    writes = [request for request in service.calls if request.method == "PUT"]
    assert len(writes) == 1
    assert json.loads(writes[0].content)["backend_parameters"] == parameters
    if backend != "vLLM":
        service.calls.clear()
        code, result, _ = invoke(
            service.client,
            ["models", "runtime", "observe", "--snapshot-file", str(path)],
        )
        assert code == 6, result
        assert (
            result["errors"][0]["details"]["reason"]
            == "runtime_verification_unsupported"
        )
        assert all(request.method == "GET" for request in service.calls)
