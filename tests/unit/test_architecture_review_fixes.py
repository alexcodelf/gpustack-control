"""Regression checks through the CLI paths identified in the architecture review."""

from __future__ import annotations

import json
import os

import httpx
import pytest

from tests.unit.recovery_workflow_support import invoke
from tests.unit.test_inference_backend_cli import (
    CUSTOM_ROW,
    BackendService,
)

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("action", ["list", "get"])
def test_backend_opaque_values_never_enter_output_or_failure_receipts(action):
    marker = "synthetic-sensitive-value"
    row = {
        **CUSTOM_ROW,
        "default_run_command": "serve --api-key=" + marker,
        "default_backend_param": ["--token", marker],
        "default_env": {"OPAQUE_SETTING": marker},
    }
    service = BackendService(rows=[row])
    command = [action] if action == "list" else [action, "7"]
    code, output, _ = invoke(service.client, ["backends", *command])
    assert code == 0, output
    assert marker not in json.dumps(output)


@pytest.mark.parametrize("models_denied", [False, True])
def test_file_cli_preserves_worker_facts_and_unknown_references(
    tmp_path, models_denied
):
    from tests.unit.cli_runtime_support import RuntimeService, http_cli

    class Files(RuntimeService):
        def handler(self, request):
            if request.url.path == "/v2/model-files":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 9,
                                "source": "local_path",
                                "local_path": "/models/demo",
                                "worker_id": 7,
                                "resolved_paths": ["/models/demo"],
                                "size": 1024,
                                "state": "ready",
                            },
                            {
                                "id": 11,
                                "source": "local_path",
                                "worker_id": 7,
                                "resolved_paths": ["/models/other"],
                                "size": 2048,
                                "state": "ready",
                            },
                        ],
                        "pagination": {"page": 1, "totalPage": 1, "total": 2},
                    },
                )
            if request.url.path == "/v2/models":
                if models_denied:
                    return httpx.Response(403)
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 10,
                                "name": "demo",
                                "source": "local_path",
                                "local_path": "/models/demo",
                                "replicas": 1,
                            }
                        ],
                        "pagination": {"page": 1, "totalPage": 1, "total": 1},
                    },
                )
            return super().handler(request)

    with http_cli(tmp_path, Files()) as (_, cli, _):
        result = cli("models", "files", "--ready-only", "--limit", "1")
    assert result["data"]["truncated"] is True
    assert result["data"]["matching_count"] == 2
    assert result["data"]["disk_use"]["total_bytes"] == 1024
    assert result["data"]["disk_use"]["scope"] == "returned_records_only"
    file = result["data"]["items"][0]
    assert file["worker_id"] == 7
    assert "worker_name" not in file
    assert file["state"] == "ready"
    assert file["resolved_paths"] == ["/models/demo"]
    assert file["reference_status"] == "unknown"
    assert file["referenced_model_count"] is None
    assert result["data"]["disk_use"]["unreferenced_bytes"] == 0
    assert result["data"]["disk_use"]["unknown_reference_bytes"] == 1024
    if models_denied:
        assert result["warnings"][0]["code"] == "model_file_references_unavailable"


def test_file_local_path_reference_needs_worker_identity():
    from gpustack.schemas.model_files import ModelFilePublic

    from gpustack_ctl.models.model_file_observation import model_file_record
    from gpustack_ctl.models.model_file_usage import summarise_file_usage

    record = ModelFilePublic(
        id=1,
        local_path="/models/demo",
        source="local_path",
        worker_id=7,
        resolved_paths=["/models/demo"],
        size=1024,
        created_at="2026-10-27T00:00:00Z",
        updated_at="2026-10-27T00:00:00Z",
    )
    file = model_file_record(record.model_dump(mode="json"))
    models = [
        {
            "id": 4,
            "name": "demo",
            "source": "local_path",
            "local_path": "/models/demo",
            "replicas": 1,
            "worker_selector": {"worker-name": "chosen"},
        }
    ]
    observed = summarise_file_usage([file], models)[0]
    assert observed["reference_status"] == "unknown"
    assert observed["referenced_model_count"] is None
    assert observed["referenced_by"] == []


def test_file_usage_proves_absence_for_a_disjoint_local_model_path():
    from gpustack_ctl.models.model_file_usage import summarise_file_usage

    file = {
        "source": "huggingface",
        "huggingface_repo_id": "org/model",
        "path": "/cache/huggingface/org/model",
        "worker_id": 7,
    }
    local = {
        "id": 10,
        "source": "local_path",
        "local_path": "/mounted/models",
        "replicas": 1,
    }
    result = summarise_file_usage([file], [local])[0]
    assert result["referenced_model_count"] == 0
    assert result["reference_status"] == "observed"


@pytest.mark.parametrize(
    "url", ["https://[::1]:8443/gpu", "https://gpu.example/path;literal"]
)
def test_follow_up_environment_assignments_execute_without_double_quoting(url):
    import shlex
    import subprocess

    from gpustack_ctl.output.follow_up import attach_follow_up

    output = attach_follow_up(
        {
            "data": {
                "recovery_command": f"GPUSTACK_URL={shlex.quote(url)} gpustackctl models status --id 1"
            }
        },
        prefix=("gpustackctl", "--profile", "test profile"),
    )
    command = output["meta"]["follow_up"]["actions"][0]["command"]
    result = subprocess.run(
        [
            "/bin/sh",
            "-c",
            'gpustackctl() { printf "%s\\n" "$GPUSTACK_URL" "$@"; }; ' + command,
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    assert result.stdout.splitlines() == [
        url,
        "--profile",
        "test profile",
        "models",
        "status",
        "--id",
        "1",
    ]


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="Hosted CI runs Bash-only shell checks.",
)
def test_fish_generated_script_keeps_empty_current_word(tmp_path):
    import shlex
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    from gpustack_ctl.commands.completion import SCRIPTS

    if shutil.which("fish") is None:
        pytest.skip("fish is not installed")
    script = tmp_path / "completion.fish"
    script.write_text(
        SCRIPTS["fish"]
        + '\nfunction commandline\n if test "$argv[1]" = "-opc"\n  printf "%s\\n" gpustackctl models\n else\n  printf ""\n end\nend\nfunction gpustackctl\n '
        + shlex.quote(sys.executable)
        + " -m gpustack_ctl $argv\nend\n__gpustackctl_complete\n"
    )
    result = subprocess.run(
        ["fish", str(script)],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert "status" in result.stdout.splitlines()
    assert "logs" in result.stdout.splitlines()


@pytest.mark.parametrize(
    "extra",
    [
        {"roles": [{"name": "decode"}]},
        {"lora_list": [{"source": "local_path", "local_path": "/models/adapter"}]},
        {
            "speculative_config": {
                "draft_model": {"source": "local_path", "local_path": "/models/draft"}
            }
        },
    ],
)
def test_file_counts_remain_unknown_for_unresolved_auxiliary_models(extra):
    from gpustack_ctl.models.model_file_usage import summarise_file_usage

    file = {
        "source": "huggingface",
        "huggingface_repo_id": "org/model",
        "path": "/cache/model",
    }
    model = {
        "source": "huggingface",
        "huggingface_repo_id": "org/model",
        "replicas": 1,
        **extra,
    }
    assert summarise_file_usage([file], [model])[0]["referenced_model_count"] is None


def test_disjoint_local_path_proves_absence_but_unknown_path_stays_unknown():
    from gpustack_ctl.models.model_file_usage import summarise_file_usage

    hub = {
        "source": "huggingface",
        "huggingface_repo_id": "org/a",
        "path": "/c/hf/org/a",
    }
    disjoint = {
        "source": "local_path",
        "local_path": "/mnt/other",
        "replicas": 1,
    }
    assert summarise_file_usage([hub], [disjoint])[0]["reference_status"] == "observed"
    no_path = {"source": "local_path", "replicas": 1}
    assert summarise_file_usage([hub], [no_path])[0]["reference_status"] == "unknown"


@pytest.mark.parametrize(
    "record,expected",
    [
        ({"local_path": "/mnt/demo", "worker_id": 7}, None),
        ({"resolved_paths": ["/mnt/demo"], "worker_id": 7}, None),
        ({"local_path": "/mnt/other", "worker_id": 7}, False),
        ({"worker_id": 7}, None),
    ],
)
def test_local_reference_uses_every_recorded_location(record, expected):
    from gpustack_ctl.models.model_file_usage import _local_reference

    model = {
        "source": "local_path",
        "local_path": "/mnt/demo",
        "worker_selector": {"worker-name": "w"},
    }
    assert _local_reference(model, record) is expected


def test_public_env_omits_credential_urls_but_keeps_other_values():
    from gpustack_ctl.models.model_observation import normalize_model_status

    secret = "https://hub.example/mirror?access_token=synthetic"
    status = normalize_model_status(
        {"id": 1, "name": "x", "env": {"HF_ENDPOINT": secret, "PLAIN": "ok"}}
    )
    assert status["env"] == {"HF_ENDPOINT": "https://hub.example", "PLAIN": "ok"}
    assert "synthetic" not in str(status)


def test_status_configuration_revision_does_not_publish_a_credential_url():
    from tests.unit.cli_runtime_support import RuntimeService
    from tests.unit.recovery_workflow_support import invoke

    service = RuntimeService()
    service.model["env"] = {
        "HF_ENDPOINT": "https://hub.example/m?access_token=synthetic"
    }
    code, result, _ = invoke(service.client, ["models", "status", "--id", "10"])
    assert code == 0
    revision = result["data"]["identity"]["configuration_revision"]
    from gpustack_ctl.models.configuration_identity import (
        compare_configuration_revisions,
        configuration_digest,
    )

    assert "env" not in revision["configuration"]
    assert revision["missing_field_reasons"]["env"] == "redacted_secret"
    assert revision["complete"] is False
    assert revision["hash"] == configuration_digest(revision["configuration"])
    assert result["data"]["identity"]["configuration_hash"] == revision["hash"]
    compared = compare_configuration_revisions(revision, revision)
    assert compared["status"] == "unknown"
    assert "env" in compared["fields"]
    assert "configuration_hash" not in compared["fields"]


def test_evaluation_publishes_omitted_environment_field_names(tmp_path):
    from copy import deepcopy

    from tests.unit.cli_runtime_support import http_cli
    from tests.unit.test_model_evaluations_cli import (
        RESULT,
        EvaluationService,
        evaluate,
    )

    response = deepcopy(RESULT)
    response["default_spec"]["env"] = {
        "HF_ENDPOINT": "https://hub.example/m?access_token=synthetic",
        "PLAIN": "ok",
    }
    with http_cli(tmp_path, EvaluationService({"results": [response]})) as (_, cli, _):
        result = evaluate(cli, tmp_path)
    published = result["data"]["result"]["default_spec"]
    assert published["env"] == {"PLAIN": "ok"}
    assert published["env_omitted_fields"] == ["HF_ENDPOINT"]


@pytest.mark.parametrize(
    "env,expected",
    [
        ({"CUSTOM_VAR": "value"}, None),
        ({"CUSTOM_VAR": "line1\nline2"}, "invalid_environment"),
        ({"CUSTOM_VAR": "line1\x00line2"}, "invalid_environment"),
        ({"BAD=NAME": "value"}, "invalid_environment"),
        ({"OMP_NUM_THREADS": "4"}, None),
    ],
)
def test_open_environment_names_keep_structural_limits(env, expected):
    from gpustack_ctl.models.configuration_policy import environment_issue

    assert environment_issue(env) == expected


@pytest.mark.parametrize(
    "parameters,expected",
    [
        (["--enable-prefix-caching"], None),
        (["--data-parallel-size=8"], None),
        (["--seed=42"], None),
        (["--tool-parser-plugin=/tmp/plugin.py"], "unsafe_value"),
        (["--api-key=synthetic"], "redacted_secret"),
        (["--max-model-len"], None),
    ],
)
def test_unknown_engine_flags_are_kept_but_credentials_are_not(parameters, expected):
    from gpustack_ctl.models.configuration_policy import backend_parameters_issue

    assert backend_parameters_issue(parameters, "vLLM") == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        ("https://h/token/hf_SECRET/x", "https://h"),
        ("https://u:p@h:8080/p?x=1", "https://h:8080"),
        ("https://hf-mirror.com/Qwen/Qwen3-8B", "https://hf-mirror.com"),
        ("Bearer synthetic-token", "[REDACTED_CREDENTIAL]"),
        ("plain-value", "plain-value"),
    ],
)
def test_public_url_projection_keeps_only_scheme_and_host(value, expected):
    from gpustack_ctl.core.redaction import redact_url_credentials

    assert redact_url_credentials(value) == expected


def test_a_url_shaped_key_is_masked_like_a_value():
    from gpustack_ctl.core.redaction import redact_url_credentials

    masked = redact_url_credentials({"https://u:p@h/x": "v"})
    assert list(masked) == ["https://h"]


@pytest.mark.parametrize("scheme", ["Bearer", "Basic", "Token", "Digest"])
def test_authorization_values_are_masked_in_status_and_update(scheme):
    from tests.unit.cli_runtime_support import RuntimeService

    service = RuntimeService()
    value = f"{scheme} synthetic-auth-value"
    service.model["description"] = value
    service.model["env"] = {"CUSTOM": value}
    code, status, _ = invoke(service.client, ["models", "status", "--id", "10"])
    assert code == 0
    assert status["data"]["model"]["env"]["CUSTOM"] == "[REDACTED_CREDENTIAL]"
    code, updated, _ = invoke(
        service.client, ["models", "update", "--id", "10", "--replicas", "2", "--yes"]
    )
    assert code == 0
    assert updated["data"]["model_after"]["description"] == "[REDACTED_CREDENTIAL]"
    assert "synthetic-auth-value" not in json.dumps([status, updated])
    assert service.model["env"] == {"CUSTOM": value}
    assert service.model["description"] == value


def test_update_projects_url_values_and_keys_without_changing_the_request():
    from tests.unit.cli_runtime_support import RuntimeService

    service = RuntimeService()
    url = "https://u:p@hub.example:8080/token/synthetic-path?token=synthetic-query"
    service.model["description"] = url
    service.model["meta"] = {url: url}
    code, output, _ = invoke(
        service.client, ["models", "update", "--id", "10", "--replicas", "2", "--yes"]
    )
    assert code == 0
    assert output["data"]["model_after"]["description"] == "https://hub.example:8080"
    assert output["data"]["model_before"]["meta"] == {
        "https://hub.example:8080": "https://hub.example:8080"
    }
    assert "synthetic-" not in json.dumps(output)
    assert service.model["description"] == url
    assert service.model["meta"] == {url: url}


def test_evaluation_masks_a_url_shaped_environment_key(tmp_path):
    from copy import deepcopy

    from tests.unit.cli_runtime_support import http_cli
    from tests.unit.test_model_evaluations_cli import (
        RESULT,
        EvaluationService,
        evaluate,
    )

    response = deepcopy(RESULT)
    response["default_spec"]["env"] = {"https://u:p@hub.example/private-path": "value"}
    with http_cli(tmp_path, EvaluationService({"results": [response]})) as (_, cli, _):
        output = evaluate(cli, tmp_path)
    public = output["data"]["result"]
    assert public["default_spec"]["env_omitted_fields"] == ["https://hub.example"]
    assert "private-path" not in json.dumps(output)


def test_snapshot_and_restore_display_keep_private_url_values(tmp_path):
    from tests.unit.cli_runtime_support import RuntimeService
    from tests.unit.recovery_workflow_support import snapshot_for

    service = RuntimeService()
    url = "https://mirror.example/model/private-path"
    service.model["env"] = {"HF_ENDPOINT": url}
    path = snapshot_for(service.client, tmp_path)
    saved = json.loads(path.read_text())
    assert saved["configuration"]["env"] == {"HF_ENDPOINT": url}
    code, shown, _ = invoke(
        service.client, ["models", "snapshot", "show", "--snapshot-file", str(path)]
    )
    assert code == 0
    assert shown["meta"]["configuration_values_projected"] is True
    assert shown["data"]["snapshot"]["configuration"]["env"] == {
        "HF_ENDPOINT": "https://mirror.example"
    }
    service.model["env"] = {"HF_ENDPOINT": "https://mirror.example/changed-path"}
    plan_path = tmp_path / "restore.json"
    code, planned, _ = invoke(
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
    assert code == 0
    assert "private-path" not in json.dumps(planned)
    private_plan = json.loads(plan_path.read_text())
    assert private_plan["changes"]["env"] == {"HF_ENDPOINT": url}
    assert json.loads(path.read_text())["configuration"]["env"] == {"HF_ENDPOINT": url}
